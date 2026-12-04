impl PaintFEApp {
    fn update_runtime_lifecycle_async(&mut self, ctx: &egui::Context) {
        if self.theme.polish != self.settings.ui_polish
            || self.theme.density != self.settings.ui_density
        {
            self.theme.polish = self.settings.ui_polish.clone();
            self.theme.density = self.settings.ui_density;
            self.theme.apply(ctx);
        }
        crate::ui::polish::configure(ctx, &self.settings.ui_polish);
        self.apply_workspace_command(ctx);
        // --- Dynamic window title: "PaintFE - <project name>[*]" ---
        {
            let title = if let Some(project) = self.projects.get(self.active_project_index) {
                let dirty = if project.is_dirty { "*" } else { "" };
                format!("PaintFE - {}{}", project.name, dirty)
            } else {
                "PaintFE".to_string()
            };
            // Only send when it changed: every ViewportCommand requests a
            // repaint in egui 0.35, so an unconditional send each frame keeps
            // the app redrawing forever (100% CPU while idle).
            if self.last_viewport_title.as_deref() != Some(title.as_str()) {
                self.last_viewport_title = Some(title.clone());
                ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
            }
        }

        // --- Intercept OS window-close button ---
        // If the user hasn't yet confirmed the exit dialog, cancel the close and show it.
        if ctx.input(|i| i.viewport().close_requested()) {
            self.finish_pending_line_edit();
            let current_time = ctx.input(|i| i.time);
            self.persist_window_state_if_changed(current_time, true);
            if !self.save_jobs.is_empty() {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                if !self.force_exit && self.save_sequence.is_none() && self.save_warning.is_none() {
                    self.pending_exit = true;
                }
            } else if self.save_sequence.is_some()
                || self.save_warning.is_some()
                || self.save_file_dialog.open
            {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            } else if self.force_exit {
                // Already confirmed — let eframe proceed with the close.
            } else if self.settings.confirm_on_exit {
                let dirty_count = self.projects.iter().filter(|p| p.is_dirty).count();
                if dirty_count > 0 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                    self.pending_exit = true;
                }
            }
        }

        // --- Sync icon colors with theme (catches settings window, menu toggle, etc.) ---
        let is_dark = matches!(self.theme.mode, crate::theme::ThemeMode::Dark);
        self.assets.update_theme(ctx, is_dark);

        // --- Sync OS window chrome (title bar) with app theme on Windows/macOS ---
        let system_theme = if is_dark {
            egui::SystemTheme::Dark
        } else {
            egui::SystemTheme::Light
        };
        // Gated on change like the title above — viewport commands repaint.
        if self.last_viewport_theme != Some(system_theme) {
            self.last_viewport_theme = Some(system_theme);
            ctx.send_viewport_cmd(egui::ViewportCommand::SetTheme(system_theme));
        }

        // --- First frame startup file processing ---
        if self.first_frame {
            self.first_frame = false;

            if self.settings.persist_window_maximized {
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
            }

            // Open files passed as positional arguments (e.g. right-click → "Open with PaintFE")
            let files = std::mem::take(&mut self.pending_startup_files);
            let current_time = ctx.input(|i| i.time);
            for path in files {
                self.open_file_by_path(path, current_time);
            }
        }

        if !self.document_modal_open()
            && let Some(receiver) = self.clipboard_paste_receiver.as_ref()
            && let Ok(payload) = receiver.try_recv()
        {
            self.clipboard_paste_receiver = None;
            let cursor = self.pending_clipboard_cursor.take();
            if let Some(payload) = payload {
                self.apply_clipboard_payload(payload, cursor);
            }
        }

        // --- Single-instance IPC: open files sent from other PaintFE invocations ---
        {
            let current_time = ctx.input(|i| i.time);
            let mut activate = false;
            while self.deferred_ipc_files.len() < 64
                && let Ok(path) = self.ipc_receiver.try_recv()
            {
                self.deferred_ipc_files.push_back(path);
                activate = true;
            }
            if activate {
                if ctx.input(|i| i.viewport().minimized == Some(true)) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            }
            while !self.document_modal_open()
                && let Some(path) = self.deferred_ipc_files.pop_front()
            {
                self.open_file_by_path(path, current_time);
            }
        }

        // --- Auto-save tick ---
        // Saves every open project as a .autosave.pfe in the platform data dir.
        // Controlled by settings.auto_save_minutes (0 = disabled).
        {
            let interval_secs = (self.settings.auto_save_minutes as u64) * 60;
            if interval_secs > 0 && self.last_autosave.elapsed().as_secs() >= interval_secs {
                self.last_autosave = crate::time_compat::Instant::now();
                if let Some(dir) = crate::io::autosave_dir() {
                    let _ = std::fs::create_dir_all(&dir);
                    for project in &self.projects {
                        // Sanitize project name into a safe filename component
                        let safe_name: String = project
                            .name
                            .chars()
                            .map(|c| {
                                if c.is_alphanumeric() || c == '-' || c == '_' {
                                    c
                                } else {
                                    '_'
                                }
                            })
                            .collect();
                        let path = dir.join(format!("{}.autosave.pfe", safe_name));
                        let pfe_data = crate::io::build_pfe(&project.canvas_state);
                        let proj_name = project.name.clone();
                        crate::par_compat::spawn(move || {
                            match crate::io::write_pfe(&pfe_data, &path) {
                                Ok(()) => {
                                    crate::logger::write(
                                        "INFO",
                                        &format!(
                                            "Auto-save OK  \"{}\"  →  {}",
                                            proj_name,
                                            path.display()
                                        ),
                                    );
                                }
                                Err(e) => {
                                    crate::logger::write(
                                        "ERROR",
                                        &format!("Auto-save FAILED for \"{}\": {}", proj_name, e),
                                    );
                                }
                            }
                        });
                    }
                }
            }
        }

        self.poll_layer_batch(ctx);
        #[cfg(not(target_arch = "wasm32"))]
        self.poll_layer_export();

        // --- Poll async filter results ---
        while let Ok(result) = self.filter_receiver.try_recv() {
            self.pending_filter_jobs = self.pending_filter_jobs.saturating_sub(1);
            if result.preview_token != 0 {
                self.finish_preview_job();
            }
            if self.pending_filter_jobs == 0 {
                self.filter_ops_start_time = None;
                self.filter_status_description.clear();
            }
            if result.description.action == HistoryAction::RemoveBackground {
                self.background_removal_pending = false;
            }
            if result.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            // Discard stale live-preview results (token mismatch = superseded by newer job)
            if result.preview_token != 0 && result.preview_token != self.preview_job_token {
                continue;
            }
            if let Some(error) = result.error {
                self.filter_error = Some(format!("{}: {}", result.description, error));
                continue;
            }
            if let Some(project) = self
                .projects
                .iter_mut()
                .find(|project| project.id == result.project_id)
            {
                if result
                    .revision
                    .is_some_and(|revision| project.save_revision() != revision)
                {
                    continue;
                }
                let idx = result.layer_idx;
                if idx < project.canvas_state.layers.len() {
                    if result.preview_token != 0 {
                        project.canvas_state.layers[idx].pixels = result.result_pixels;
                        project.canvas_state.mark_dirty(None);
                        continue;
                    }
                    // Swap original back for "before" snapshot, then install result
                    project.canvas_state.layers[idx].pixels = result.original_pixels;
                    let mut cmd = SingleLayerSnapshotCommand::new_for_layer(
                        result.description,
                        &project.canvas_state,
                        idx,
                    );
                    project.canvas_state.layers[idx].pixels = result.result_pixels;
                    cmd.set_after(&project.canvas_state);
                    project.history.push(Box::new(cmd));
                    project.canvas_state.mark_dirty(None);
                    project.mark_dirty();
                }
            }
        }

        // --- Poll async canvas-wide operation results (resize image/canvas) ---
        while let Ok(result) = self.canvas_op_receiver.try_recv() {
            self.pending_filter_jobs = self.pending_filter_jobs.saturating_sub(1);
            if self.pending_filter_jobs == 0 {
                self.filter_ops_start_time = None;
                self.filter_status_description.clear();
            }
            if result.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            if let Some(error) = result.error {
                self.filter_error = Some(error);
                continue;
            }
            if let Some(project) = self
                .projects
                .iter_mut()
                .find(|p| p.id == result.project_id && p.save_revision() == result.revision)
            {
                let state = &mut project.canvas_state;
                // Restore before-state so SnapshotCommand captures it correctly
                result.before.restore_into(state);
                let mut cmd = SnapshotCommand::new(result.description, state);
                // Apply result layers
                for (i, tiled) in result.result_layers.into_iter().enumerate() {
                    if i < state.layers.len() {
                        state.layers[i].content = crate::canvas::LayerContent::Raster;
                        state.layers[i].pixels = tiled;
                        state.layers[i].invalidate_lod();
                        state.layers[i].gpu_generation += 1;
                    }
                }
                state.guides = result.guides;
                state.width = result.new_width;
                state.height = result.new_height;
                state.composite_cache = None;
                state.clear_preview_state();
                state.mark_dirty(None);
                cmd.set_after(state);
                project.history.push(Box::new(cmd));
                project.mark_dirty();
            }
        }

        // Request a repaint while filter jobs are pending so polling stays active
        if self.pending_filter_jobs > 0 {
            ctx.request_repaint();
        }

        // --- Poll async script results ---
        while let Ok(msg) = self.script_receiver.try_recv() {
            match msg {
                ScriptMessage::Completed {
                    project_index: _,
                    layer_idx,
                    original_pixels,
                    result_pixels,
                    width,
                    height,
                    console_output,
                    elapsed_ms,
                    canvas_ops,
                } => {
                    self.script_editor.is_running = false;
                    self.script_editor.progress = None;
                    // Clear spinner status
                    self.pending_filter_jobs = self.pending_filter_jobs.saturating_sub(1);
                    if self.pending_filter_jobs == 0 {
                        self.filter_ops_start_time = None;
                        self.filter_status_description.clear();
                    }
                    for line in console_output {
                        self.script_editor.add_console_line(
                            line,
                            crate::components::script_editor::ConsoleLineKind::Output,
                        );
                    }
                    self.script_editor.add_console_line(
                        format!("Completed in {}ms", elapsed_ms),
                        crate::components::script_editor::ConsoleLineKind::Info,
                    );
                    if self
                        .script_editor
                        .cancel_flag
                        .load(std::sync::atomic::Ordering::Relaxed)
                    {
                        self.restore_script_original();
                    }
                    // Apply result to canvas with undo — route to the project that spawned the script
                    if let Some((project_id, _, _, revision)) = self.script_original_pixels.as_ref()
                        && !self
                            .script_editor
                            .cancel_flag
                            .load(std::sync::atomic::Ordering::Relaxed)
                        && let Some(project) = self
                            .projects
                            .iter_mut()
                            .find(|p| p.id == *project_id && p.edit_revision == *revision)
                        && layer_idx < project.canvas_state.layers.len()
                    {
                        // Restore original pixels so snapshot captures the true before-state
                        project.canvas_state.layers[layer_idx].pixels = original_pixels;

                        if canvas_ops.is_empty() {
                            // Layer-only script: lightweight single-layer snapshot
                            let mut cmd = SingleLayerSnapshotCommand::new_for_layer(
                                HistoryAction::Script.label("Script".to_string()),
                                &project.canvas_state,
                                layer_idx,
                            );
                            let result_tiled =
                                TiledImage::from_raw_rgba(width, height, &result_pixels);
                            project.canvas_state.layers[layer_idx].pixels = result_tiled;
                            cmd.set_after(&project.canvas_state);
                            project.history.push(Box::new(cmd));
                        } else {
                            // Canvas-wide transform: full snapshot (dimensions may change)
                            let mut cmd = SnapshotCommand::new(
                                HistoryAction::Script.label("Script".to_string()),
                                &project.canvas_state,
                            );

                            // Apply result to active layer
                            let result_tiled =
                                TiledImage::from_raw_rgba(width, height, &result_pixels);
                            project.canvas_state.layers[layer_idx].pixels = result_tiled;

                            // Replay canvas ops on all other layers via shared helper
                            // (also updates state.width / state.height to final dims)
                            apply_canvas_ops(&mut project.canvas_state, layer_idx, &canvas_ops);

                            project.canvas_state.composite_cache = None;
                            project.canvas_state.clear_preview_state();
                            cmd.set_after(&project.canvas_state);
                            project.history.push(Box::new(cmd));
                        }

                        project.canvas_state.mark_dirty(None);
                        project.mark_dirty();
                    }
                    self.script_original_pixels = None;
                }
                ScriptMessage::Error {
                    error,
                    console_output,
                } => {
                    self.script_editor.is_running = false;
                    self.script_editor.progress = None;
                    // Clear spinner status
                    self.pending_filter_jobs = self.pending_filter_jobs.saturating_sub(1);
                    if self.pending_filter_jobs == 0 {
                        self.filter_ops_start_time = None;
                        self.filter_status_description.clear();
                    }
                    for line in console_output {
                        self.script_editor.add_console_line(
                            line,
                            crate::components::script_editor::ConsoleLineKind::Output,
                        );
                    }
                    // Show error with tips
                    let friendly = error.friendly_message();
                    for err_line in friendly.lines() {
                        self.script_editor.add_console_line(
                            err_line.to_string(),
                            crate::components::script_editor::ConsoleLineKind::Error,
                        );
                    }
                    self.restore_script_original();
                    // Highlight the error line in the code editor
                    self.script_editor.error_line = error.line;
                    // Auto-expand console so user sees the error
                    self.script_editor.console_expanded = true;
                }
                ScriptMessage::ConsoleOutput(line) => {
                    self.script_editor.add_console_line(
                        line,
                        crate::components::script_editor::ConsoleLineKind::Output,
                    );
                }
                ScriptMessage::Progress(p) => {
                    self.script_editor.progress = Some(p);
                }
                ScriptMessage::Preview {
                    project_index: _,
                    pixels,
                    width,
                    height,
                } => {
                    if self.script_editor.live_preview
                        && !self
                            .script_editor
                            .cancel_flag
                            .load(std::sync::atomic::Ordering::Relaxed)
                        && let Some((project_id, layer_idx, _, revision)) =
                            self.script_original_pixels.as_ref()
                        && let Some(project) = self
                            .projects
                            .iter_mut()
                            .find(|p| p.id == *project_id && p.edit_revision == *revision)
                    {
                        let layer_idx = *layer_idx;
                        if layer_idx < project.canvas_state.layers.len() {
                            let preview_tiled = TiledImage::from_raw_rgba(width, height, &pixels);
                            project.canvas_state.layers[layer_idx].pixels = preview_tiled;
                            project.canvas_state.mark_dirty(None);
                        }
                    }
                }
            }
        }
        if self.script_editor.is_running {
            ctx.request_repaint();
        }

        // --- Poll files selected via the browser file picker (web only) ---
        #[cfg(target_arch = "wasm32")]
        self.poll_web_open_picker();

        // --- Poll async IO results (image load / save) ---
        // Keep completed loads queued while a dialog owns the current document.
        let mut deferred_loads = Vec::new();
        while let Ok(result) = self.io_receiver.try_recv() {
            if self.document_modal_open() && !matches!(result, IoResult::SaveFinished { .. }) {
                deferred_loads.push(result);
                continue;
            }
            self.pending_io_ops = self.pending_io_ops.saturating_sub(1);
            if self.pending_io_ops == 0 {
                self.io_ops_start_time = None;
            }
            let recent_path = match &result {
                IoResult::ImageLoaded { path, .. }
                | IoResult::AnimatedLoaded { path, .. }
                | IoResult::AnimatedFramesLoaded { path, .. }
                | IoResult::PfeLoaded { path, .. }
                | IoResult::ImportedProject { path, .. } => Some(path.clone()),
                _ => None,
            };
            if let Some(path) = recent_path {
                let path = Self::normalize_open_path(&path)
                    .to_string_lossy()
                    .into_owned();
                self.settings.recent_files.retain(|old| old != &path);
                self.settings.recent_files.insert(0, path);
                self.settings.recent_files.truncate(20);
                self.settings.save();
            }
            match result {
                IoResult::BytesDecoded { decoded, name_hint } => {
                    self.finish_image_from_bytes(decoded, name_hint)
                }
                IoResult::ImageLoaded {
                    resolution,
                    tiled,
                    pixel_format,
                    deep_pixels,
                    hdr_metadata,
                    width,
                    height,
                    path,
                    format,
                } => {
                    self.pending_open_paths
                        .remove(&Self::normalize_open_path(&path));
                    let mut canvas_state = CanvasState::new(width, height);
                    canvas_state.resolution = resolution;
                    if let Some(layer) = canvas_state.layers.first_mut() {
                        layer.pixels = tiled;
                        layer.pixel_format = pixel_format;
                        layer.deep_pixels = deep_pixels;
                        layer.hdr_metadata = hdr_metadata;
                    }
                    canvas_state.composite_cache = None;
                    canvas_state.mark_dirty(None);

                    let file_handler = FileHandler {
                        current_path: (!(cfg!(target_arch = "wasm32")
                            && crate::io::is_heif_path(&path)))
                        .then(|| path.clone()),
                        last_export_options: crate::io::export::ExportOptions {
                            format,
                            ..Default::default()
                        },
                    };
                    let project = Project::from_file(path, canvas_state, file_handler);
                    self.projects.push(project);
                    self.persist_active_project_view();
                    self.active_project_index = self.projects.len() - 1;
                    self.restore_active_project_view();
                    self.maybe_close_initial_blank();
                }
                IoResult::ImportReady {
                    bytes,
                    path,
                    width,
                    height,
                } => {
                    self.pending_import_queue.push(PendingImport {
                        bytes: std::sync::Arc::new(bytes),
                        name: path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        source_path: Some(path),
                        width,
                        height,
                    });
                }
                IoResult::LoadFailed { path, error } => {
                    let name = path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Image".into());
                    if let Some(path) = path {
                        self.pending_open_paths
                            .remove(&Self::normalize_open_path(&path));
                    }
                    self.report_open_error(&name, &error);
                    log_info!("FileIO: load failed — {}", error);
                    eprintln!("Failed to open image: {}", error);
                }
                IoResult::SaveFinished { project_id, result } => {
                    self.finish_save(project_id, result)
                }
                IoResult::AnimatedLoaded {
                    resolution,
                    tiled,
                    width,
                    height,
                    path,
                    format,
                    fps,
                    frame_count: _,
                } => {
                    self.pending_open_paths
                        .remove(&Self::normalize_open_path(&path));
                    log_info!(
                        "FileIO: animated loaded — path={:?} format={:?} fps={}",
                        path,
                        format,
                        fps
                    );
                    let mut canvas_state = CanvasState::new(width, height);
                    canvas_state.resolution = resolution;
                    if let Some(layer) = canvas_state.layers.first_mut() {
                        layer.pixels = tiled;
                        layer.name = "Frame 1".to_string();
                    }
                    canvas_state.composite_cache = None;
                    canvas_state.mark_dirty(None);

                    let file_handler = FileHandler {
                        current_path: Some(path.clone()),
                        last_export_options: crate::io::export::ExportOptions {
                            format,
                            quality: 90,
                            tiff_compression: TiffCompression::None,
                            webp_lossless: true,
                            animated: true,
                            animation_fps: fps,
                            gif_colors: 256,
                            gif_dither: true,
                            ..Default::default()
                        },
                    };
                    let mut project = Project::from_file(path, canvas_state, file_handler);
                    project.was_animated = true;
                    project.animation_fps = fps;
                    self.projects.push(project);
                    self.persist_active_project_view();
                    self.active_project_index = self.projects.len() - 1;
                    self.restore_active_project_view();
                    self.maybe_close_initial_blank();
                }
                IoResult::AnimatedFramesLoaded { path, frames } => {
                    // Find the project that was created by the AnimatedLoaded handler
                    if let Some(project) = self
                        .projects
                        .iter_mut()
                        .find(|p| p.path.as_deref() == Some(path.as_path()))
                    {
                        for (tiled, name) in frames {
                            let layer = Layer {
                                runtime_id: uuid::Uuid::new_v4(),
                                name,
                                visible: true,
                                folder_id: None,
                                opacity: 1.0,
                                blend_mode: BlendMode::Normal,
                                pixels: tiled,
                                mask: None,
                                mask_enabled: true,
                                lod_cache: None,
                                gpu_generation: 0,
                                content: crate::canvas::LayerContent::Raster,
                                pixel_format: crate::canvas::PixelFormat::RgbaU8,
                                hdr_metadata: crate::canvas::HdrMetadata::default(),
                                source_metadata: crate::canvas::ImageMetadata::default(),
                                webp_frame_compression:
                                    crate::canvas::WebpFrameCompression::default(),
                                deep_pixels: None,
                            };
                            project.canvas_state.layers.push(layer);
                        }
                        project.canvas_state.composite_cache = None;
                        project.canvas_state.mark_dirty(None);
                        self.canvas.gpu_clear_layers();
                    }
                }
                IoResult::PfeLoaded {
                    mut canvas_state,
                    path,
                } => {
                    self.pending_open_paths
                        .remove(&Self::normalize_open_path(&path));
                    log_info!("FileIO: pfe loaded — path={:?}", path);
                    canvas_state.composite_cache = None;
                    canvas_state.mark_dirty(None);

                    let file_handler = FileHandler {
                        current_path: Some(path.clone()),
                        last_export_options: crate::io::export::ExportOptions {
                            format: SaveFormat::Pfe,
                            quality: 90,
                            tiff_compression: TiffCompression::None,
                            webp_lossless: true,
                            animated: false,
                            animation_fps: 10.0,
                            gif_colors: 256,
                            gif_dither: true,
                            ..Default::default()
                        },
                    };
                    let project = Project::from_file(path, canvas_state, file_handler);
                    self.projects.push(project);
                    self.persist_active_project_view();
                    self.active_project_index = self.projects.len() - 1;
                    self.restore_active_project_view();
                    self.maybe_close_initial_blank();
                }
                IoResult::ImportedProject {
                    mut canvas_state,
                    path,
                    notice,
                } => {
                    self.pending_open_paths
                        .remove(&Self::normalize_open_path(&path));
                    log_info!("FileIO: project imported from {:?}", path);
                    canvas_state.composite_cache = None;
                    canvas_state.mark_dirty(None);

                    // Retain the source path for the tab and duplicate-open
                    // detection, but leave the save target empty so Ctrl+S opens Save As.
                    let file_handler = FileHandler::new();
                    let project = Project::from_file(path, canvas_state, file_handler);
                    self.projects.push(project);
                    self.persist_active_project_view();
                    self.active_project_index = self.projects.len() - 1;
                    self.restore_active_project_view();
                    self.maybe_close_initial_blank();
                    if let Some(notice) = notice {
                        self.filter_error = Some(notice);
                    }
                }
            }
        }
        for result in deferred_loads {
            let _ = self.io_sender.send(result);
        }
        if self.force_exit && self.save_jobs.is_empty() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.pending_io_ops > 0 {
            ctx.request_repaint();
        }

        // --- Drag-and-Drop: open dropped image files as new projects ---
        {
            let shortcut_paste_present = ctx.input(|i| {
                i.events.iter().any(|e| {
                    matches!(
                        e,
                        egui::Event::Key {
                            key: egui::Key::V,
                            pressed: true,
                            modifiers,
                            ..
                        } if modifiers.command || modifiers.ctrl
                    )
                })
            });
            if !shortcut_paste_present && !self.document_modal_open() {
                let dropped: Vec<egui::DroppedFile> = ctx.input(|i| i.raw.dropped_files.clone());
                for file in dropped {
                    if let Some(path) = file.path.clone() {
                        if path.is_file() {
                            self.queue_import_or_open(path, ctx.input(|i| i.time));
                            continue;
                        }

                        // Some Linux/Wayland stacks can surface a dropped URI-like
                        // string in the path field (e.g. file:///...).
                        let parsed = Self::parse_file_uri_list(&path.to_string_lossy());
                        if !parsed.is_empty() {
                            for path in parsed {
                                self.queue_import_or_open(path, ctx.input(|i| i.time));
                            }
                            continue;
                        }
                    }

                    if !file.name.is_empty() {
                        let parsed = Self::parse_file_uri_list(&file.name);
                        if !parsed.is_empty() {
                            for path in parsed {
                                self.queue_import_or_open(path, ctx.input(|i| i.time));
                            }
                            continue;
                        }

                        let named_path = PathBuf::from(file.name.clone());
                        if named_path.is_file() {
                            self.queue_import_or_open(named_path, ctx.input(|i| i.time));
                            continue;
                        }
                    }

                    if let Some(bytes) = file.bytes.as_ref() {
                        let name_hint = if file.name.is_empty() {
                            "Dropped Image.png".to_string()
                        } else {
                            file.name.clone()
                        };
                        // Byte payloads (web / URI drops) are images: queue the
                        // same per-file import dialog.
                        self.pending_import_queue.push(PendingImport {
                            bytes: std::sync::Arc::new(bytes.to_vec()),
                            name: name_hint,
                            source_path: None,
                            width: 0,
                            height: 0,
                        });
                    }
                }
            }
        }

        // Some Linux/Wayland desktop flows surface file drags as text/uri-list
        // paste events instead of dropped file paths.
        self.handle_file_uri_paste_events(ctx);

        // Determine if a modal dialog is open — block all shortcuts and canvas interaction.
        let modal_open = self.filter_error.is_some()
            || self.save_file_dialog.open
            || self.new_file_dialog.open
            || !matches!(self.active_dialog, ActiveDialog::None)
            || self.pending_paste_request.is_some()
            || !self.pending_import_queue.is_empty()
            || self.pending_oversized_import.is_some()
            || self.pending_exit
            || self.pending_close_index.is_some()
            || self.save_warning.is_some()
            || self.save_sequence.is_some();

        let _global_probe = ctx.input(|i| {
            let cmd = i.modifiers.ctrl || i.modifiers.command;
            let c_down = i.key_down(egui::Key::C);
            let x_down = i.key_down(egui::Key::X);
            let v_down = i.key_down(egui::Key::V);
            let enter_down = i.key_down(egui::Key::Enter);
            let escape_down = i.key_down(egui::Key::Escape);
            let events_len = i.events.len();
            let copy_evt = i.events.iter().any(|e| matches!(e, egui::Event::Copy));
            let cut_evt = i.events.iter().any(|e| matches!(e, egui::Event::Cut));
            let paste_evt = i.events.iter().any(|e| matches!(e, egui::Event::Paste(_)));
            (
                cmd,
                c_down,
                x_down,
                v_down,
                enter_down,
                escape_down,
                events_len,
                copy_evt,
                cut_evt,
                paste_evt,
                i.pointer.hover_pos().is_some(),
            )
        });
        let _vk_probe = crate::windows_key_probe::snapshot();
        let _linux_probe = crate::linux_key_probe::snapshot();

        // Pre-claim canvas focus when the text tool is actively editing text.
        // This must happen BEFORE any context-bar or panel widgets render (they render
        // before the CentralPanel canvas).  Without this, DragValues in the text tool
        // options bar (letter spacing, scale, etc.) can enter text-edit mode and consume
        // Event::Text keystokes before handle_input ever sees them.
        if !modal_open
            && self.tools_panel.text_state.is_editing
            && !self.tools_panel.text_state.font_popup_open
            && let Some(canvas_id) = self.canvas.canvas_widget_id
        {
            ctx.memory_mut(|m| m.request_focus(canvas_id));
        }

        // Wheel zoom is handled in input_shortcuts.rs (single owner: discrete
        // zoom ladder on plain wheel, free zoom on Alt+wheel).
    }
}
