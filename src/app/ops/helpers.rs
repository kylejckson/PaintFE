impl PaintFEApp {
    pub(crate) fn can_undo_action(&self) -> bool {
        if self.settings.undo_tool_adjustments
            && self.tools_panel.active_tool == crate::components::tools::Tool::Liquify
            && self.tools_panel.liquify_state.history.limited
        {
            return false;
        }
        self.active_project().is_some_and(|p| p.history.can_undo())
            || self.paste_overlay.is_some()
            || self.tools_panel.magic_wand_has_session()
            || self.tools_panel.has_active_tool_preview()
            || (self.settings.undo_tool_adjustments && self.tools_panel.can_undo_adjustment())
    }

    pub(crate) fn can_redo_action(&self) -> bool {
        if self.settings.undo_tool_adjustments
            && self.tools_panel.active_tool == crate::components::tools::Tool::Liquify
            && self.tools_panel.liquify_state.history.limited
        {
            return false;
        }
        self.active_project().is_some_and(|p| p.history.can_redo())
            || (self.settings.undo_tool_adjustments
                && (!self.paste_transform_redo.is_empty()
                    || self.tools_panel.can_redo_adjustment()))
    }

    pub(crate) fn perform_undo(&mut self) {
        self.tools_panel.cancel_pending_deformation_commit();
        if self.settings.undo_tool_adjustments {
            if self.tools_panel.active_tool == crate::components::tools::Tool::Liquify
                && self.tools_panel.liquify_state.history.limited
            {
                return;
            }
            if let Some(overlay) = self.paste_overlay.as_mut()
                && let Some(prev) = self.paste_transform_undo.pop()
            {
                self.paste_transform_redo.push(overlay.transform());
                overlay.set_transform(prev);
                return;
            }
            if let Some(project) = self.projects.get_mut(self.active_project_index)
                && self.tools_panel.undo_adjustment(&mut project.canvas_state)
            {
                return;
            }
        }
        if self.is_move_pixels_active && self.paste_overlay.is_some() {
            self.cancel_paste_overlay();
            return;
        }
        self.finish_pending_paint_stroke();
        self.finish_magic_wand_selection();
        self.commit_pending_tool_history();
        self.cancel_straighten();
        if self.paste_overlay.is_some() {
            self.cancel_paste_overlay();
        }
        if let Some(project) = self.projects.get_mut(self.active_project_index) {
            self.tools_panel
                .cancel_active_tool(&mut project.canvas_state);
            let offset = project.history.undo_view_offset(1);
            project.history.undo(&mut project.canvas_state);
            self.offset_canvas_view(offset);
        }
    }

    pub(crate) fn perform_redo(&mut self) {
        self.finish_magic_wand_selection();
        self.tools_panel.cancel_pending_deformation_commit();
        if self.settings.undo_tool_adjustments {
            if self.tools_panel.active_tool == crate::components::tools::Tool::Liquify
                && self.tools_panel.liquify_state.history.limited
            {
                return;
            }
            if let Some(overlay) = self.paste_overlay.as_mut()
                && let Some(next) = self.paste_transform_redo.pop()
            {
                self.paste_transform_undo.push(overlay.transform());
                overlay.set_transform(next);
                return;
            }
            if let Some(project) = self.projects.get_mut(self.active_project_index)
                && self.tools_panel.redo_adjustment(&mut project.canvas_state)
            {
                return;
            }
        }
        if self.is_move_pixels_active && self.paste_overlay.is_some() {
            return;
        }
        self.commit_pending_tool_history();
        self.cancel_straighten();
        if self.paste_overlay.is_some() {
            self.cancel_paste_overlay();
        }
        if let Some(project) = self.projects.get_mut(self.active_project_index) {
            self.tools_panel
                .cancel_active_tool(&mut project.canvas_state);
            let offset = project.history.redo_view_offset();
            project.history.redo(&mut project.canvas_state);
            self.offset_canvas_view(offset);
        }
    }
    /// Spawn a filter job on a background thread.
    ///
    /// `description`: undo entry label (e.g. "Gaussian Blur").
    /// `layer_idx`: which layer to operate on.
    /// `original_pixels`: clone of layer pixels before the filter.
    /// `original_flat`: pre-flattened RGBA for the filter function.
    /// `filter_fn`: closure that takes the flat image and returns the processed image.
    ///
    /// The closure runs on `rayon::spawn`; when done it sends a `FilterResult`
    /// back via the channel.  The main thread polls the channel in `update()`.
    fn spawn_filter_job(
        &mut self,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        filter_fn: impl FnOnce(&image::RgbaImage) -> image::RgbaImage + Send + 'static,
    ) {
        self.spawn_filter_job_internal(
            current_time,
            description,
            layer_idx,
            original_pixels,
            original_flat,
            0,
            None,
            move |image| Ok(filter_fn(image)),
        );
    }

    /// Spawn a live-preview filter job. The token is incremented so any in-flight
    /// job from a previous slider position is automatically discarded on arrival.
    fn spawn_preview_job(
        &mut self,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        filter_fn: impl FnOnce(&image::RgbaImage) -> image::RgbaImage + Send + 'static,
    ) {
        self.spawn_cancellable_preview_job(
            current_time,
            description,
            layer_idx,
            original_pixels,
            original_flat,
            move |image, _cancel| filter_fn(image),
        );
    }

    fn spawn_cancellable_preview_job(
        &mut self,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        filter_fn: impl FnOnce(&image::RgbaImage, &std::sync::atomic::AtomicBool) -> image::RgbaImage
        + Send
        + 'static,
    ) {
        let Some(project_id) = self.active_project().map(|p| p.id) else {
            return;
        };
        // Cancel any in-flight preview job before spawning the new one
        self.filter_cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.filter_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel = std::sync::Arc::clone(&self.filter_cancel);
        self.preview_job_token = self.preview_job_token.wrapping_add(1);
        let filter_cancel = cancel.clone();
        let job = PreviewJob {
            project_id,
            current_time,
            description,
            layer_idx,
            original_pixels,
            original_flat,
            token: self.preview_job_token,
            cancel,
            filter: Box::new(move |image| Ok(filter_fn(image, &filter_cancel))),
        };
        if self.preview_job_running {
            // Replacing this slot drops the superseded image and closure immediately.
            self.pending_preview = Some(job);
        } else {
            self.start_preview_job(job);
        }
    }

    fn start_preview_job(&mut self, job: PreviewJob) {
        self.preview_job_running = true;
        self.spawn_filter_job_for_project(
            job.project_id,
            job.current_time,
            job.description,
            job.layer_idx,
            job.original_pixels,
            job.original_flat,
            job.token,
            Some(job.cancel),
            job.filter,
        );
    }

    fn finish_preview_job(&mut self) {
        self.preview_job_running = false;
        if let Some(job) = self.pending_preview.take()
            && job.token == self.preview_job_token
            && !job.cancel.load(std::sync::atomic::Ordering::Relaxed)
            && self.projects.iter().any(|p| p.id == job.project_id)
        {
            self.start_preview_job(job);
        }
    }

    fn cancel_preview_jobs(&mut self) {
        self.filter_cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.pending_preview = None;
        self.preview_job_token = self.preview_job_token.wrapping_add(1).max(1);
    }

    fn spawn_filter_job_with_token(
        &mut self,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        preview_token: u64,
        filter_fn: impl FnOnce(&image::RgbaImage) -> image::RgbaImage + Send + 'static,
    ) {
        self.spawn_filter_job_internal(
            current_time,
            description,
            layer_idx,
            original_pixels,
            original_flat,
            preview_token,
            None,
            move |image| Ok(filter_fn(image)),
        );
    }

    fn spawn_fallible_filter_job(
        &mut self,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        filter_fn: impl FnOnce(&image::RgbaImage) -> Result<image::RgbaImage, String> + Send + 'static,
    ) {
        self.spawn_filter_job_internal(
            current_time,
            description,
            layer_idx,
            original_pixels,
            original_flat,
            0,
            None,
            filter_fn,
        );
    }

    fn spawn_filter_job_internal(
        &mut self,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        preview_token: u64,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        filter_fn: impl FnOnce(&image::RgbaImage) -> Result<image::RgbaImage, String> + Send + 'static,
    ) {
        let Some(project_id) = self.active_project().map(|project| project.id) else {
            return;
        };
        self.spawn_filter_job_for_project(
            project_id,
            current_time,
            description,
            layer_idx,
            original_pixels,
            original_flat,
            preview_token,
            cancel,
            filter_fn,
        );
    }

    fn spawn_filter_job_for_project(
        &mut self,
        project_id: uuid::Uuid,
        current_time: f64,
        description: crate::components::history::HistoryLabel,
        layer_idx: usize,
        original_pixels: TiledImage,
        original_flat: image::RgbaImage,
        preview_token: u64,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        filter_fn: impl FnOnce(&image::RgbaImage) -> Result<image::RgbaImage, String> + Send + 'static,
    ) {
        let revision = (preview_token == 0)
            .then(|| {
                self.projects
                    .iter()
                    .find(|p| p.id == project_id)
                    .map(|p| p.save_revision())
            })
            .flatten();
        let cancel = cancel
            .unwrap_or_else(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
        if preview_token == 0 {
            self.operation_cancel = cancel.clone();
        }
        let result_cancel = cancel.clone();
        let sender = self.filter_sender.clone();
        if self.pending_filter_jobs == 0 {
            self.filter_ops_start_time = Some(current_time);
        }
        self.filter_status_description = description.title.clone();
        self.pending_filter_jobs += 1;
        crate::par_compat::spawn(move || {
            let result_flat = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // Check cancellation before starting expensive work
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok(original_pixels.clone());
                }
                let processed = filter_fn(&original_flat)?;
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok(original_pixels.clone());
                }
                Ok(TiledImage::from_rgba_image(&processed))
            }));
            match result_flat {
                Ok(Ok(processed)) => {
                    let _ = sender.send(FilterResult {
                        revision,
                        cancel: result_cancel,
                        project_id,
                        layer_idx,
                        original_pixels,
                        result_pixels: processed,
                        error: None,
                        description,
                        preview_token,
                    });
                }
                Ok(Err(error)) => {
                    crate::log_err!("Filter '{}': {}", description, error);
                    let _ = sender.send(FilterResult {
                        revision,
                        cancel: result_cancel,
                        project_id,
                        layer_idx,
                        original_pixels: original_pixels.clone(),
                        result_pixels: original_pixels,
                        description,
                        preview_token,
                        error: Some(error),
                    });
                }
                Err(panic_info) => {
                    // Panic in filter — revert to original (no-op: don't send)
                    let msg = if let Some(s) = panic_info.downcast_ref::<&str>() {
                        s.to_string()
                    } else if let Some(s) = panic_info.downcast_ref::<String>() {
                        s.to_string()
                    } else {
                        "unknown panic payload".to_string()
                    };
                    crate::log_err!("Filter '{}' panicked: {}", description, msg);
                    let _ = sender.send(FilterResult {
                        revision,
                        cancel: result_cancel,
                        project_id,
                        layer_idx,
                        original_pixels: original_pixels.clone(),
                        result_pixels: original_pixels,
                        error: Some(msg),
                        description,
                        preview_token,
                    });
                }
            }
        });
    }

    fn offset_canvas_view(&mut self, offset: egui::Vec2) {
        if offset != egui::Vec2::ZERO {
            let (zoom, pan) = self.canvas.view_state();
            self.canvas.set_view_state(zoom, pan + offset * zoom);
        }
    }

    fn crop_to_selection_in_place(&mut self) {
        let Some(project) = self.active_project_mut() else {
            return;
        };
        let state = &mut project.canvas_state;
        if state.selection_all {
            return;
        }
        let Some((x0, y0, x1, y1)) = state.selection_mask_bounds() else {
            return;
        };
        let offset = egui::vec2(
            (x0 as f32 + x1 as f32 + 1.0 - state.width as f32) * 0.5,
            (y0 as f32 + y1 as f32 + 1.0 - state.height as f32) * 0.5,
        );
        let mut command = SnapshotCommand::new(HistoryAction::Crop.label("Crop to Selection"), state)
            .with_view_offset(offset);
        state.ensure_all_text_layers_rasterized();
        for layer in &mut state.layers {
            if layer.is_text_layer() {
                layer.content = crate::canvas::LayerContent::Raster;
            }
        }
        crate::ops::adjustments::crop_to_selection(state);
        command.set_after(state);
        project.history.push(Box::new(command));
        project.mark_dirty();
        self.offset_canvas_view(offset);
    }

    /// Perform a canvas operation with full-snapshot undo.
    /// The closure receives `&mut CanvasState` and should apply the operation.
    fn do_snapshot_op(
        &mut self,
        description: crate::components::history::HistoryLabel,
        op: impl FnOnce(&mut CanvasState),
    ) {
        if let Some(project) = self.active_project_mut() {
            // Rasterize all text layers before any canvas-wide destructive op
            project.canvas_state.ensure_all_text_layers_rasterized();
            for layer in &mut project.canvas_state.layers {
                if layer.is_text_layer() {
                    layer.content = crate::canvas::LayerContent::Raster;
                }
            }
            let mut cmd = SnapshotCommand::new(description, &project.canvas_state);
            op(&mut project.canvas_state);
            cmd.set_after(&project.canvas_state);
            project.history.push(Box::new(cmd));
            project.mark_dirty();
        }
    }

    fn cut_selection_with_history(&mut self, transparent_cutout: bool) -> bool {
        self.finish_pending_paint_stroke();
        let Some(project) = self.active_project_mut() else {
            return false;
        };
        let Some(mut command) =
            crate::components::history::CutSelectionCommand::new(&project.canvas_state)
        else {
            return false;
        };

        let idx = project.canvas_state.active_layer_index;
        if project
            .canvas_state
            .layers
            .get(idx)
            .is_some_and(|layer| layer.is_text_layer())
        {
            project.canvas_state.force_rasterize_text_layer(idx);
            if let Some(layer) = project.canvas_state.layers.get_mut(idx) {
                layer.content = crate::canvas::LayerContent::Raster;
            }
        }

        if !crate::ops::clipboard::cut_selection(&mut project.canvas_state, transparent_cutout) {
            return false;
        }
        command.set_after(&project.canvas_state);
        project.history.push(Box::new(command));
        project.mark_dirty();
        true
    }

    fn can_rotate_selection(&self) -> bool {
        (self.paste_overlay.is_some() || self.active_project().is_some_and(|p| {
            p.canvas_state.selection_mask_bounds().is_some()
        })) && self.straighten_session.is_none()
            && self.active_project().is_some_and(|project| {
                let state = &project.canvas_state;
                !state.edit_layer_mask
                    && state.layers.get(state.active_layer_index)
                        .is_some_and(|layer| !layer.is_text_layer())
            })
    }

    fn rotate_selection_or_canvas(&mut self, turns: i32) -> bool {
        if self.paste_overlay.is_none() {
            self.finish_pending_line_edit();
        }
        let selected = self.active_project().is_some_and(|p| p.canvas_state.has_selection());
        if self.paste_overlay.is_none() && selected && !self.begin_move_pixels_overlay(true) {
            return false;
        }
        if let Some(overlay) = self.paste_overlay.as_mut() {
            self.paste_transform_undo.push(overlay.transform());
            self.paste_transform_redo.clear();
            overlay.set_rotation(overlay.rotation + turns as f32 * std::f32::consts::FRAC_PI_2);
            return true;
        }
        let (action, label) = match turns {
            1 => (HistoryAction::RotateCw, "Rotate 90 deg CW"),
            -1 => (HistoryAction::RotateCcw, "Rotate 90 deg CCW"),
            _ => (HistoryAction::Rotate180, "Rotate 180 deg"),
        };
        self.do_snapshot_op(action.label(label), |state| match turns {
            1 => crate::ops::transform::rotate_canvas_90cw(state),
            -1 => crate::ops::transform::rotate_canvas_90ccw(state),
            _ => crate::ops::transform::rotate_canvas_180(state),
        });
        true
    }

    fn begin_move_pixels_overlay(&mut self, selection_rotation: bool) -> bool {
        if self.paste_overlay.is_some() || self.straighten_session.is_some()
            || (selection_rotation && !self.can_rotate_selection()) {
            return false;
        }
        let Some(project) = self.active_project_mut() else {
            return false;
        };
        let before = CanvasSnapshot::capture(&project.canvas_state);
        let Some(mut overlay) = crate::ops::clipboard::extract_to_overlay(&mut project.canvas_state, selection_rotation) else {
            return false;
        };
        overlay.remember_initial_transform();
        overlay.interpolation = self.tools_panel.move_interpolation;
        overlay.anti_aliasing = self.tools_panel.move_anti_aliasing;
        self.paste_overlay = Some(overlay);
        self.move_pixels_before = Some(before);
        self.is_move_pixels_active = true;
        true
    }

    /// Explicit commits preserve a move's selection. Implicit commits clear it.
    fn commit_paste_overlay(&mut self, leave_selected: bool) {
        if self.paste_overlay.as_ref().zip(self.active_project()).is_some_and(|(overlay, project)| {
            overlay.selection_rotation_would_clip(project.canvas_state.width, project.canvas_state.height)
        }) {
            if !leave_selected {
                self.cancel_paste_overlay();
            }
            return;
        }
        let Some(overlay) = self.paste_overlay.take() else { return };
        self.paste_transform_undo.clear();
        self.paste_transform_redo.clear();
        let move_before = self.move_pixels_before.take();
        self.is_move_pixels_active = false;
        let keep_selection = leave_selected && (overlay.selection_rotation
            || move_before.is_some() || self.settings.select_after_paste);
        self.pending_selection_reassert = self.active_project_mut().and_then(|project| {
            Self::apply_paste_transform(project, overlay, move_before, keep_selection, false)
        });
    }

    fn apply_paste_transform(
        project: &mut Project,
        overlay: crate::ops::clipboard::PasteOverlay,
        move_before: Option<CanvasSnapshot>,
        keep_selection: bool,
        crop: bool,
    ) -> Option<image::GrayImage> {
        let state = &mut project.canvas_state;
        let label = if overlay.selection_rotation {
            HistoryAction::RotateCw.label("Rotate Selection")
        } else if move_before.is_some() {
            HistoryAction::MovePixels.label("Move Pixels")
        } else {
            HistoryAction::Paste.label("Paste")
        };
        let (width, height) = (state.width, state.height);
        let selection = if crop || (keep_selection && (move_before.is_none() || overlay.selection_rotation)) {
            Some(overlay.solid_bounds_selection_mask(width, height))
        } else if keep_selection && move_before.as_ref().is_some_and(|before| {
            before.selection_mask.is_some() || before.selection_all
        }) {
            Some(overlay.transformed_selection_mask(width, height))
        } else {
            None
        };
        if !crop && overlay.is_at_initial_transform() && let Some(before) = &move_before {
            // A move that returns to its starting position must preserve the
            // original edge alpha exactly, including a feathered selection.
            before.restore_into(state);
            return state.selection_mask.clone();
        }
        let before = move_before.unwrap_or_else(|| CanvasSnapshot::capture(state));
        if state.layers.is_empty() {
            state.layers.push(crate::canvas::Layer::new(
                "Pasted Layer".to_string(),
                width,
                height,
                image::Rgba([0, 0, 0, 0]),
            ));
            state.active_layer_index = 0;
            state.gpu_layers_invalid = true;
        }
        state.clear_preview_state();
        overlay.commit(state);
        state.clear_selection();
        state.selection_mask = selection.filter(|mask| mask.as_raw().iter().any(|&coverage| coverage != 0));
        state.invalidate_selection_overlay();
        let after = CanvasSnapshot::capture(state);
        project.history.push(Box::new(SnapshotCommand::from_snapshots(label, before, after)));
        project.mark_dirty();
        keep_selection.then(|| project.canvas_state.selection_mask.clone()).flatten()
    }

    /// Cancel the active paste overlay.
    /// If MovePixels is active, restore the pre-extraction snapshot without pushing history.
    fn cancel_paste_overlay(&mut self) {
        self.paste_overlay = None;
        self.paste_transform_undo.clear();
        self.paste_transform_redo.clear();
        if self.is_move_pixels_active {
            let before = self.move_pixels_before.take();
            if let Some(project) = self.active_project_mut() {
                if let Some(before) = before {
                    before.restore_into(&mut project.canvas_state);
                }
                project.canvas_state.clear_preview_state();
            }
            self.is_move_pixels_active = false;
        } else if let Some(project) = self.active_project_mut() {
            project.canvas_state.clear_preview_state();
            project.canvas_state.mark_dirty(None);
        }
    }

    fn finish_pending_paint_stroke(&mut self) {
        self.commit_pending_tool_history();
        let primary = self.colors_panel.get_primary_color_f32();
        if let Some(project) = self.projects.get_mut(self.active_project_index) {
            self.tools_panel
                .finish_paint_for_action(&mut project.canvas_state, primary);
        }
        self.commit_pending_tool_history();
    }
    fn finish_pending_line_edit(&mut self) {
        self.finish_pending_paint_stroke();
        // Save and document transitions must capture the resolved pixels,
        // including when the rotation preview has lifted them off the layer.
        if self.paste_overlay.as_ref().is_some_and(|overlay| overlay.selection_rotation) {
            self.commit_paste_overlay(false);
        }
        if let Some(project) = self.projects.get_mut(self.active_project_index) {
            self.tools_panel
                .commit_pending_line_edit(&mut project.canvas_state);
        }
        self.commit_pending_tool_history();
    }

    fn finish_magic_wand_selection(&mut self) {
        if !self.tools_panel.magic_wand_has_session() {
            return;
        }
        if let Some(project) = self.projects.get_mut(self.active_project_index) {
            self.tools_panel.finalize_magic_wand_session(&mut project.canvas_state);
            self.commit_pending_tool_history();
        }
    }

    fn commit_pending_tool_history(&mut self) {
        let pending_cmds: Vec<_> = self
            .tools_panel
            .pending_history_commands
            .drain(..)
            .collect();
        for cmd in pending_cmds {
            if let Some(project) = self.active_project_mut() {
                project.history.push(cmd);
                project.mark_dirty();
            }
        }

        if let Some(stroke_event) = self.tools_panel.take_stroke_event()
            && let Some(project) = self.active_project_mut()
        {
            match stroke_event.target {
                crate::components::tools::StrokeTarget::LayerPixels => {
                    let after_patch = history::PixelPatch::capture(
                        &project.canvas_state,
                        stroke_event.layer_index,
                        stroke_event.bounds.expand(10.0),
                    );

                    if let Some(before_patch) = stroke_event.before_snapshot {
                        let command = history::BrushCommand::new(
                            stroke_event.description,
                            before_patch,
                            after_patch,
                        );
                        project.history.push(Box::new(command));
                        project.mark_dirty();
                    }
                }
                crate::components::tools::StrokeTarget::LayerMask => {
                    if let Some(layer) = project.canvas_state.layers.get(stroke_event.layer_index) {
                        let command = history::LayerMaskCommand::new(
                            stroke_event.description,
                            stroke_event.layer_index,
                            stroke_event.before_mask,
                            layer.mask.clone(),
                            stroke_event.before_mask_enabled,
                            layer.mask_enabled,
                        );
                        project.history.push(Box::new(command));
                        project.mark_dirty();
                    }
                }
            }
        }
    }

    /// Same as do_snapshot_op, but only captures the active layer (not all layers).
    /// Much more memory-efficient for single-layer operations.
    fn do_layer_snapshot_op(
        &mut self,
        description: crate::components::history::HistoryLabel,
        op: impl FnOnce(&mut CanvasState),
    ) {
        if let Some(project) = self.active_project_mut() {
            // Auto-rasterize the active text layer before any destructive single-layer op
            let idx = project.canvas_state.active_layer_index;
            if idx < project.canvas_state.layers.len()
                && project.canvas_state.layers[idx].is_text_layer()
            {
                project.canvas_state.ensure_all_text_layers_rasterized();
                project.canvas_state.layers[idx].content = crate::canvas::LayerContent::Raster;
            }
            let mut cmd = SingleLayerSnapshotCommand::new(description, &project.canvas_state);
            op(&mut project.canvas_state);
            cmd.set_after(&project.canvas_state);
            project.history.push(Box::new(cmd));
            project.mark_dirty();
        }
    }

    fn select_all_canvas(&mut self) {
        self.finish_pending_paint_stroke();
        self.finish_magic_wand_selection();
        let secondary = self.colors_panel.get_secondary_color_f32();
        let project_idx = self.active_project_index;

        if self.paste_overlay.is_some() {
            self.commit_paste_overlay(false);
        }

        let tools_panel = &mut self.tools_panel;
        if let Some(project) = self.projects.get_mut(project_idx) {
            tools_panel.commit_active_tool_preview(&mut project.canvas_state, secondary);

            let w = project.canvas_state.width;
            let h = project.canvas_state.height;
            let sel_before = project.canvas_state.selection_mask.clone();
            let sel_before_all = project.canvas_state.selection_all;

            if sel_before_all {
                return;
            }

            project.canvas_state.selection_mask = None;
            project.canvas_state.selection_all = true;
            project.canvas_state.invalidate_selection_overlay();
            project.canvas_state.selection_overlay_bounds =
                (w > 0 && h > 0).then_some((0, 0, w - 1, h - 1));
            project.history.push(Box::new(SelectionCommand::new_all(
                HistoryAction::SelectAll.label("Select All"),
                sel_before,
                sel_before_all,
            )));
        }
    }

    /// Like `do_layer_snapshot_op`, but splits the borrow so the closure can also
    /// access the GPU renderer for compute-shader operations.
    fn do_gpu_snapshot_op(
        &mut self,
        description: crate::components::history::HistoryLabel,
        op: impl FnOnce(&mut CanvasState, &crate::gpu::GpuRenderer),
    ) {
        let active_idx = self.active_project_index;
        if let Some(project) = self.projects.get_mut(active_idx) {
            // Auto-rasterize the active text layer before any destructive GPU op
            let idx = project.canvas_state.active_layer_index;
            if idx < project.canvas_state.layers.len()
                && project.canvas_state.layers[idx].is_text_layer()
            {
                project.canvas_state.ensure_all_text_layers_rasterized();
                project.canvas_state.layers[idx].content = crate::canvas::LayerContent::Raster;
            }
            let mut cmd = SingleLayerSnapshotCommand::new(description, &project.canvas_state);
            op(&mut project.canvas_state, &self.canvas.gpu_renderer);
            cmd.set_after(&project.canvas_state);
            project.history.push(Box::new(cmd));
            project.mark_dirty();
        }
    }

    /// Downscale an image for fast low-res live preview.
    /// Returns (downscaled_image, scale_factor).  If the image is already small
    /// enough the original is returned with factor 1.0.
    fn make_preview_image(flat: &RgbaImage, max_edge: u32) -> (RgbaImage, f32) {
        let (w, h) = (flat.width(), flat.height());
        let longest = w.max(h);
        if longest <= max_edge {
            return (flat.clone(), 1.0);
        }
        let scale = max_edge as f32 / longest as f32;
        let nw = ((w as f32 * scale).round() as u32).max(1);
        let nh = ((h as f32 * scale).round() as u32).max(1);
        let small = image::imageops::resize(flat, nw, nh, image::imageops::FilterType::Triangle);
        (small, scale)
    }

    /// Upscale a processed preview back to the original layer dimensions then
    /// write it into the layer for on-screen display.
    fn apply_preview_to_layer(
        state: &mut CanvasState,
        layer_idx: usize,
        preview: &RgbaImage,
        orig_w: u32,
        orig_h: u32,
    ) {
        if layer_idx >= state.layers.len() {
            return;
        }
        let upscaled = if preview.width() == orig_w && preview.height() == orig_h {
            preview.clone()
        } else {
            image::imageops::resize(
                preview,
                orig_w,
                orig_h,
                image::imageops::FilterType::Triangle,
            )
        };
        state.layers[layer_idx].pixels = TiledImage::from_rgba_image(&upscaled);
        state.mark_dirty(None);
    }

    /// Apply a low‑res effect preview: runs the effect on `preview_flat_small`,
    /// then upscales to the original layer dimensions.
    /// `effect_fn` receives the small image and returns the processed result.
    fn apply_lowres_preview<F>(
        state: &mut CanvasState,
        layer_idx: usize,
        preview_small: &RgbaImage,
        orig_flat: Option<&RgbaImage>,
        effect_fn: F,
    ) where
        F: FnOnce(&RgbaImage) -> RgbaImage,
    {
        let result = effect_fn(preview_small);
        let (orig_w, orig_h) = orig_flat
            .map(|f| (f.width(), f.height()))
            .unwrap_or((preview_small.width(), preview_small.height()));
        Self::apply_preview_to_layer(state, layer_idx, &result, orig_w, orig_h);
    }

    /// Compute a low-res preview (run effect on the small image then upscale)
    /// but do NOT write it to the layer.  Returns the upscaled result so the
    /// caller can drive progressive reveal.
    fn compute_lowres_preview<F>(
        preview_small: &RgbaImage,
        orig_flat: Option<&RgbaImage>,
        effect_fn: F,
    ) -> RgbaImage
    where
        F: FnOnce(&RgbaImage) -> RgbaImage,
    {
        let result = effect_fn(preview_small);
        let (orig_w, orig_h) = orig_flat
            .map(|f| (f.width(), f.height()))
            .unwrap_or((preview_small.width(), preview_small.height()));
        if result.width() == orig_w && result.height() == orig_h {
            result
        } else {
            image::imageops::resize(
                &result,
                orig_w,
                orig_h,
                image::imageops::FilterType::Triangle,
            )
        }
    }

    /// Apply an effect at full resolution and commit it to the layer.
    /// Used when the user clicks OK.
    fn apply_fullres_effect<F>(
        state: &mut CanvasState,
        layer_idx: usize,
        original_flat: &RgbaImage,
        effect_fn: F,
    ) where
        F: FnOnce(&RgbaImage) -> RgbaImage,
    {
        if layer_idx >= state.layers.len() {
            return;
        }
        // Convert text layer to raster so the effect isn't overwritten by re-rasterization
        if state.layers[layer_idx].is_text_layer() {
            state.layers[layer_idx].content = crate::canvas::LayerContent::Raster;
        }
        let result = effect_fn(original_flat);
        state.layers[layer_idx].pixels = TiledImage::from_rgba_image(&result);
        state.mark_dirty(None);
    }
}
