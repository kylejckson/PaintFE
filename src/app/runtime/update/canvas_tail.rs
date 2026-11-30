impl PaintFEApp {
    fn show_runtime_canvas_tail(
        &mut self,
        ctx: &egui::Context,
        root_ui: &mut egui::Ui,
        modal_open: bool,
    ) {
        let modal_open = modal_open || self.document_modal_open();
        if let Some(mask) = self.pending_selection_reassert.take()
            && let Some(project) = self.active_project_mut()
        {
            project.canvas_state.selection_mask = Some(mask);
            project.canvas_state.invalidate_selection_overlay();
            project.canvas_state.mark_dirty(None);
            ctx.request_repaint();
        }

        let has_project = !self.projects.is_empty();
        let live_window_resize = crate::windows_key_probe::is_live_resize();
        let was_live_window_resize = ctx.data_mut(|d| {
            let id = egui::Id::new("paintfe_live_window_resize");
            let was = d.get_temp::<bool>(id).unwrap_or(false);
            d.insert_temp(id, live_window_resize);
            was
        });
        if was_live_window_resize && !live_window_resize {
            ctx.request_repaint();
        }

        self.tools_panel.record_tool_adjustments = self.settings.undo_tool_adjustments;
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::new("tablet_pressure_enabled"),
                self.settings.tablet_pressure_enabled,
            )
        });
        let mut start_straighten = false;
        let mut commit_straighten = false;
        let mut cancel_straighten = false;
        let mut apply_selection_rotation = false;
        let mut cancel_selection_rotation = false;
        let document_size = self.active_project().map(|project| {
            (project.canvas_state.width, project.canvas_state.height)
        });
        let mut shelf_ui_rect = egui::Rect::NOTHING;
        let appearance = self.settings.tool_shelf.clone();
        let docked = appearance.docked;
        let viewport_rect = root_ui.available_rect_before_wrap();
        let (top, left, right) = if docked {
            (0.0, 0.0, 0.0)
        } else {
            (appearance.top, appearance.left, appearance.right)
        };
        let shelf_anchor = viewport_rect.min + egui::vec2(left, top);
        let shelf_style = crate::ui::tool_shelf::ShelfStyle::resolve(
            root_ui,
            &self.theme,
            &appearance,
            self.settings.tool_shelf_rounding,
        );
        let mut show_shelf = |ui: &mut egui::Ui| {
            if modal_open || !has_project {
                ui.disable();
            }
            let bar_w = if docked {
                viewport_rect.width()
            } else {
                (viewport_rect.width() - left - right).max(0.0)
            };
            ui.set_width(bar_w);
            let shelf_frame = shelf_style.frame;
            let content_w = (bar_w - shelf_frame.total_margin().sum().x).max(0.0);
            let shelf_inner = shelf_frame.show(ui, |ui| {
                // The painted frame must reserve the blank space as well.
                ui.set_width(content_w);
                // Context bar label styling
                ui.style_mut().override_font_id = Some(egui::FontId::proportional(
                    crate::theme::Theme::FONT_LABEL * self.theme.polish.text_scale,
                ));
                ui.visuals_mut().override_text_color = Some(self.theme.text_color);
                if docked {
                    ui.spacing_mut().scroll.floating = true;
                }
                egui::ScrollArea::horizontal()
                    .id_salt("tool_options_scroll")
                    .max_height(if docked {
                        shelf_style.row_height + shelf_style.scroll_space
                    } else {
                        f32::INFINITY
                    })
                    .auto_shrink([false, !docked])
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            if docked {
                                ui.set_height(shelf_style.row_height);
                            }
                            if !has_project {
                                ui.disable();
                            }
                            if let Some(session) = self.straighten_session.as_mut() {
                                crate::signal_widgets::tool_shelf_tag(
                                    ui,
                                    &crate::t!("ui.straighten"),
                                    self.theme.accent,
                                    &self.theme,
                                );
                                ui.label(crate::t!("ctx.text.effects.gradient.angle"));
                                ui.add(
                                    crate::ui::controls::Numeric::new(&mut session.angle_degrees)
                                        .speed(0.1)
                                        .range(-180.0..=180.0)
                                        .suffix("°"),
                                );
                                ui.label(crate::t!("ui.interpolation"));
                                egui::ComboBox::from_id_salt("straighten_interpolation")
                                    .selected_text(session.interpolation.label())
                                    .width(100.0)
                                    .show_ui(ui, |ui| {
                                        for interpolation in [
                                            crate::ops::transform::Interpolation::Nearest,
                                            crate::ops::transform::Interpolation::Bilinear,
                                        ] {
                                            ui.selectable_value(
                                                &mut session.interpolation,
                                                interpolation,
                                                interpolation.label(),
                                            );
                                        }
                                    });
                                // Quick actions — inline with the rest of the controls.
                                if ui.button(crate::t!("common.reset")).clicked() {
                                    session.angle_degrees = 0.0;
                                }
                                if ui.button(crate::t!("settings.keybinds.apply")).clicked() {
                                    commit_straighten = true;
                                }
                                if ui.button(crate::t!("common.cancel")).clicked() {
                                    cancel_straighten = true;
                                }
                            } else if let Some(ref mut overlay) = self.paste_overlay {
                                // --- Paste overlay context bar ---
                                crate::signal_widgets::tool_shelf_tag(
                                    ui,
                                    &if overlay.selection_rotation {
                                        crate::t!("ctx.rotate_selection")
                                    } else {
                                        crate::t!("ui.paste")
                                    },
                                    self.theme.accent,
                                    &self.theme,
                                );
                                ui.add_space(6.0);

                                // Filter mode
                                ui.label(crate::t!("ui.filter_2"));
                                let current_interp = overlay.interpolation;
                                egui::ComboBox::from_id_salt("ctx_paste_filter")
                                    .selected_text(current_interp.label())
                                    .width(110.0)
                                    .show_ui(ui, |ui| {
                                        for interp in crate::ops::transform::Interpolation::all() {
                                            if ui
                                                .selectable_label(
                                                    *interp == current_interp,
                                                    interp.label(),
                                                )
                                                .clicked()
                                            {
                                                overlay.interpolation = *interp;
                                                self.tools_panel.move_interpolation = *interp;
                                            }
                                        }
                                    });

                                ui.add_space(4.0);

                                // Anti-aliasing toggle
                                if ui
                                    .checkbox(
                                        &mut overlay.anti_aliasing,
                                        crate::t!("ui.anti_aliasing"),
                                    )
                                    .changed()
                                {
                                    self.tools_panel.move_anti_aliasing = overlay.anti_aliasing;
                                }

                                ui.add_space(4.0);

                                if overlay.selection_rotation {
                                    ui.label(crate::t!("ctx.text.effects.gradient.angle"));
                                    let mut angle = crate::ops::clipboard::normalize_rotation(overlay.rotation).to_degrees();
                                    if ui.add(crate::ui::controls::Numeric::angle(&mut angle)).changed() {
                                        overlay.set_rotation(angle.to_radians());
                                    }
                                    let clips = document_size.is_some_and(|(w, h)| {
                                        overlay.selection_rotation_would_clip(w, h)
                                    });
                                    if clips {
                                        ui.weak(crate::t!("menu.canvas.selection_rotation_outside"));
                                    }
                                    apply_selection_rotation = ui.add_enabled(
                                        !clips, egui::Button::new(crate::t!("settings.keybinds.apply"))
                                    ).clicked();
                                    cancel_selection_rotation = ui.button(crate::t!("common.cancel")).clicked();
                                }

                                // Position info
                                let (content_w, content_h) = overlay.content_size();
                                ui.label(crate::i18n::format_translation(
                                    "ui.x_0_y_1_w_2_h_3_rot_4",
                                    &[
                                        (
                                            "0",
                                            format!(
                                                "{:.0}",
                                                overlay.center.x
                                                    - content_w as f32 * overlay.scale_x / 2.0
                                            ),
                                        ),
                                        (
                                            "1",
                                            format!(
                                                "{:.0}",
                                                overlay.center.y
                                                    - content_h as f32 * overlay.scale_y / 2.0
                                            ),
                                        ),
                                        ("2", format!("{:.0}", content_w as f32 * overlay.scale_x)),
                                        ("3", format!("{:.0}", content_h as f32 * overlay.scale_y)),
                                        ("4", format!("{:.1}", overlay.rotation.to_degrees())),
                                    ],
                                ));

                                ui.add_space(4.0);

                                // Quick action — inline with the rest of the controls.
                                if ui
                                    .button(crate::t!("common.reset"))
                                    .on_hover_text(crate::t!("ui.reset_all_transforms_and_crop"))
                                    .clicked()
                                {
                                    overlay.rotation = 0.0;
                                    overlay.scale_x = 1.0;
                                    overlay.scale_y = 1.0;
                                    overlay.anchor_offset = egui::Vec2::ZERO;
                                    overlay.reset_crop();
                                }
                            } else {
                                let ctx_primary = self.colors_panel.get_primary_color();
                                let ctx_secondary = self.colors_panel.get_secondary_color();
                                start_straighten = self.tools_panel.show_context_bar(
                                    ui,
                                    &self.assets,
                                    ctx_primary,
                                    ctx_secondary,
                                    &self.theme,
                                    &self.settings,
                                );
                            }
                        });
                    });
            });
            shelf_ui_rect = shelf_inner.response.rect;
            if docked {
                let radius = f32::from(shelf_frame.corner_radius.nw);
                let inset = radius.max(0.5).min(shelf_ui_rect.width() * 0.5);
                let y = shelf_ui_rect.top() + 0.5;
                ui.painter().line_segment(
                    [
                        egui::pos2(shelf_ui_rect.left() + inset, y),
                        egui::pos2(shelf_ui_rect.right() - inset, y),
                    ],
                    egui::Stroke::new(1., shelf_style.separator),
                );
            }
        };
        if docked {
            egui::Panel::top("docked_tool_options")
                .exact_size(shelf_style.height())
                .resizable(false)
                .frame(egui::Frame::NONE)
                .show(root_ui, |_| {});
        }
        ctx.data_mut(|data| {
            let key = egui::Id::new("paintfe_docked_canvas_paint_rect");
            if docked {
                data.insert_temp(key, viewport_rect);
            } else {
                data.remove::<egui::Rect>(key);
            }
        });
        egui::Area::new(egui::Id::new(if docked { "docked_tool_shelf_strip" } else { "tool_shelf_strip" }))
            .order(egui::Order::Middle)
            .fixed_pos(shelf_anchor)
            .constrain(false)
            .movable(false)
            .show(ctx, &mut show_shelf);
        self.remember_ui_cursor_rect(shelf_ui_rect);
        ctx.data_mut(|data| {
            data.insert_temp(egui::Id::new("paintfe_tool_shelf_rect"), shelf_ui_rect);
        });
        if start_straighten {
            self.start_straighten();
        }
        if commit_straighten {
            self.commit_straighten();
        }
        if cancel_straighten {
            self.cancel_straighten();
        }

        if apply_selection_rotation {
            self.commit_paste_overlay(true);
        }
        if cancel_selection_rotation {
            self.cancel_paste_overlay();
        }

        // Process pending brush tip actions from context bar
        if self.tools_panel.pending_open_add_brush_tip {
            self.tools_panel.pending_open_add_brush_tip = false;
            // Build category list from assets
            let cats: Vec<String> = self
                .assets
                .brush_tip_categories()
                .iter()
                .map(|c| c.name.clone())
                .collect();
            let mut dlg = crate::ui::dialogs::core::AddBrushTipDialog::new(&cats);
            dlg.brush_icon_texture = self
                .assets
                .get_texture(crate::config::icons::Icon::Brush)
                .cloned();
            dlg.open_dialog();
            self.active_dialog = crate::ui::dialogs::core::ActiveDialog::AddBrushTip(dlg);
        }

        if let Some(tip_name) = self.tools_panel.pending_delete_brush_tip.take() {
            // If currently using this tip, reset to Circle
            if !self.tools_panel.properties.brush_tip.is_circle()
                && let crate::components::tools::BrushTip::Image(ref name) =
                    self.tools_panel.properties.brush_tip
                && name == &tip_name
            {
                self.tools_panel.properties.brush_tip = crate::components::tools::BrushTip::Circle;
            }
            self.assets.remove_brush_tip(&tip_name);
            // Also remove from persisted settings
            self.settings
                .custom_brush_tips
                .retain(|(n, _, _)| n != &tip_name);
            self.settings.save();
        }

        if self.tools_panel.pending_open_add_shape {
            self.tools_panel.pending_open_add_shape = false;
            let cats: Vec<String> = self
                .assets
                .custom_shape_categories()
                .iter()
                .map(|c| c.name.clone())
                .collect();
            let mut dlg = crate::ui::dialogs::core::AddShapeDialog::new(&cats);
            dlg.open_dialog();
            self.active_dialog = crate::ui::dialogs::core::ActiveDialog::AddShape(dlg);
        }

        if let Some(shape_name) = self.tools_panel.pending_delete_shape.take() {
            if self.tools_panel.shapes_state.selected_custom_shape.as_ref() == Some(&shape_name) {
                self.tools_panel.shapes_state.selected_custom_shape = None;
                self.tools_panel.shapes_state.selected_custom_shape_data = None;
            }
            self.assets.remove_custom_shape(&shape_name);
            self.settings
                .custom_shapes
                .retain(|(n, _, _)| n != &shape_name);
            self.settings.save();
        }

        // Process pending selection modification from context bar
        if self.tools_panel.pending_sel_modify.is_some() {
            self.finish_magic_wand_selection();
        }
        if let Some(op) = self.tools_panel.pending_sel_modify.take()
            && let Some(project) = self.active_project_mut()
            && project.canvas_state.has_selection()
        {
            use crate::components::tools::SelectionModifyOp;
            let state = &mut project.canvas_state;
            let before = state.selection_mask.clone();
            let before_all = state.selection_all;
            let action = match op {
                SelectionModifyOp::Feather(r) => {
                    crate::ops::adjustments::feather_selection(state, r);
                    "Feather Selection"
                }
                SelectionModifyOp::Expand(r) => {
                    crate::ops::adjustments::expand_selection(state, r);
                    "Expand Selection"
                }
                SelectionModifyOp::Contract(r) => {
                    crate::ops::adjustments::contract_selection(state, r);
                    "Contract Selection"
                }
            };
            if before != state.selection_mask || before_all != state.selection_all {
                project.history.push(Box::new(crate::components::history::SelectionCommand::new_states(
                    crate::components::history::HistoryAction::RectangleSelect.label(action),
                    before, before_all, state.selection_mask.clone(), state.selection_all,
                )));
            }
        }

        // --- Full-Screen Canvas (CentralPanel fills remaining space) ---
        let canvas_bg_top = self.theme.canvas_bg_top;
        let canvas_bg_bottom = self.theme.canvas_bg_bottom;

        #[allow(deprecated)]
        egui::CentralPanel::default()
            .frame(egui::Frame {
                fill: egui::Color32::TRANSPARENT,
                ..Default::default()
            })
            .show(root_ui, |ui| {
                // Draw subtle gradient background over the solid fill
                let rect = ui.max_rect();
                let painter = ui.painter();

                crate::ui::tool_shelf::paint_workspace_background(painter, rect, canvas_bg_top, canvas_bg_bottom);

                let ui_blocks_canvas_input = self.update_ui_pointer_capture(ctx);
                let pointer_over_blocking_ui = self.pointer_over_cursor_blocking_ui(ctx);
                if let Some(project) = self.projects.get_mut(self.active_project_index) {
                    let primary_color_f32 = self.colors_panel.get_primary_color_f32();
                    let secondary_color_f32 = self.colors_panel.get_secondary_color_f32();
                    // Push theme accent colours into canvas for selection rendering.
                    self.canvas.selection_stroke = self.theme.accent;
                    self.canvas.selection_outline_opacity = self.settings.selection_outline_opacity;
                    self.canvas.selection_fill = {
                        let [r, g, b, _] = self.theme.accent.to_array();
                        egui::Color32::from_rgba_unmultiplied(r, g, b, 25)
                    };
                    self.canvas.selection_contrast = match self.theme.mode {
                        crate::theme::ThemeMode::Dark => egui::Color32::BLACK,
                        crate::theme::ThemeMode::Light => egui::Color32::WHITE,
                    };
                    // Set tool icon cursor texture for the canvas overlay.
                    {
                        use crate::assets::Icon;
                        use crate::components::tools::Tool;
                        let icon_for_cursor: Option<Icon> = match self.tools_panel.active_tool {
                            Tool::Pencil => Some(Icon::Pencil),
                            Tool::Fill => Some(Icon::Fill),
                            Tool::ColorPicker => Some(Icon::ColorPicker),
                            Tool::Zoom => Some(Icon::Zoom),
                            Tool::Pan => Some(Icon::Pan),
                            _ => None,
                        };
                        self.canvas.tool_cursor_icon =
                            icon_for_cursor.and_then(|ic| self.assets.get_texture(ic).cloned());
                        self.canvas.tool_cursor_from_pack =
                            icon_for_cursor.is_some_and(|ic| self.assets.is_pack_icon(ic));
                    }
                    ctx.data_mut(|d| {
                        d.insert_persisted(
                            egui::Id::new("paintfe_selection_stripe_color"),
                            self.settings.selection_stripe_color,
                        );
                        d.insert_persisted(
                            egui::Id::new("paintfe_selection_stripe_alpha"),
                            self.settings.selection_stripe_alpha,
                        );
                    });
                    crate::ui::guides::begin(ctx, project.id);
                    let render_profile = crate::ui::perf::Scope::new(7);
                    self.canvas.show_with_state(
                        ui,
                        &mut project.canvas_state,
                        Some(&mut self.tools_panel),
                        primary_color_f32,
                        secondary_color_f32,
                        canvas_bg_bottom,
                        self.paste_overlay.as_mut(),
                        self.straighten_session.as_ref().map(|session| {
                            (session.generation, &session.preview, session.angle_degrees)
                        }),
                        modal_open || self.straighten_session.is_some(),
                        &self.settings,
                        self.pending_filter_jobs,
                        self.pending_io_ops,
                        self.theme.accent,
                        self.filter_ops_start_time,
                        self.io_ops_start_time,
                        &self.filter_status_description,
                        pointer_over_blocking_ui,
                        ui_blocks_canvas_input,
                        live_window_resize,
                    );
                    if project.needs_initial_fit
                        && self
                            .canvas
                            .last_canvas_rect
                            .is_some_and(|rect| rect.width() > 1.0 && rect.height() > 1.0)
                    {
                        self.canvas.fit_to_window((
                            project.canvas_state.width,
                            project.canvas_state.height,
                        ));
                        let (zoom, pan) = self.canvas.view_state();
                        let zoom = zoom.min(1.0);
                        self.canvas.set_view_state(zoom, pan);
                        project.view_zoom = zoom;
                        project.view_pan_offset = pan;
                        project.needs_initial_fit = false;
                        ctx.request_repaint();
                    }
                    drop(render_profile);
                    if let (Some(session), Some(rect)) = (
                        self.straighten_session.as_mut(),
                        self.canvas.last_image_rect,
                    ) {
                        let pointer = ctx.input(|i| i.pointer.interact_pos());
                        let pressed = ctx.input(|i| i.pointer.primary_pressed());
                        let down = ctx.input(|i| i.pointer.primary_down());
                        let released = ctx.input(|i| i.pointer.primary_released());
                        if pressed && pointer.is_some_and(|p| rect.contains(p)) {
                            let p = pointer.unwrap();
                            let c = rect.center();
                            session.drag_start = Some((p, session.angle_degrees));
                            let _ = c;
                        }
                        if down
                            && let (Some((start, start_angle)), Some(current)) =
                                (session.drag_start, pointer)
                        {
                            let center = rect.center();
                            let a0 = (start.y - center.y).atan2(start.x - center.x);
                            let a1 = (current.y - center.y).atan2(current.x - center.x);
                            let mut degrees = start_angle + (a1 - a0).to_degrees();
                            if ctx.input(|i| i.modifiers.shift) {
                                degrees = degrees.round();
                            }
                            session.angle_degrees = degrees.clamp(-180.0, 180.0);
                            ctx.request_repaint();
                        }
                        if released {
                            session.drag_start = None;
                        }
                    }
                    if let Some(overlay) = self.paste_overlay.as_mut()
                        && let Some((before, _after)) = overlay.pending_transform_checkpoint.take()
                    {
                        self.paste_transform_undo.push(before);
                        self.paste_transform_redo.clear();
                    }

                    // Handle paste overlay context menu results.
                    if let Some(action) = self.canvas.paste_context_action.take() {
                        match action {
                            crate::canvas::PasteAction::Commit
                            | crate::canvas::PasteAction::CommitAndSelect
                            | crate::canvas::PasteAction::CommitAndCrop => {
                                if self.paste_overlay.as_ref().is_some_and(|overlay| {
                                    overlay.selection_rotation_would_clip(
                                        project.canvas_state.width, project.canvas_state.height,
                                    ) || (overlay.selection_rotation
                                        && action == crate::canvas::PasteAction::CommitAndCrop)
                                }) {
                                    return;
                                }
                                // Commit the overlay as one undoable operation.
                                let select_mask = self.paste_overlay.as_ref().map(|overlay| {
                                    overlay.solid_bounds_selection_mask(
                                        project.canvas_state.width,
                                        project.canvas_state.height,
                                    )
                                });
                                let select_bounds =
                                    self.paste_overlay.as_ref().and_then(|overlay| {
                                        overlay.transformed_bounds(
                                            project.canvas_state.width,
                                            project.canvas_state.height,
                                        )
                                    });
                                let selection_rotation = self.paste_overlay.as_ref().is_some_and(|overlay| overlay.selection_rotation);
                                let mut committed_history = None;
                                if let Some(overlay) = self.paste_overlay.take() {
                                    self.paste_transform_undo.clear();
                                    self.paste_transform_redo.clear();
                                    let desc = if overlay.selection_rotation {
                                        HistoryAction::RotateCw.label("Rotate Selection")
                                    } else if self.is_move_pixels_active {
                                        HistoryAction::MovePixels.label("Move Pixels")
                                    } else {
                                        HistoryAction::Paste.label("Paste")
                                    };
                                    let move_before = if self.is_move_pixels_active {
                                        self.move_pixels_before.take()
                                    } else {
                                        None
                                    };
                                    let mut cmd = move_before
                                        .map(|before| (desc.clone(), before))
                                        .or_else(|| {
                                            Some((
                                                desc,
                                                crate::components::history::CanvasSnapshot::capture(
                                                    &project.canvas_state,
                                                ),
                                            ))
                                        });
                                    project.canvas_state.clear_preview_state();
                                    overlay.commit(&mut project.canvas_state);
                                    committed_history = cmd.take();
                                    project.mark_dirty();
                                }
                                self.is_move_pixels_active = false;

                                // Selection after commit: "Commit & Select" always
                                // leaves the pasted region selected; plain Commit
                                // honours the "Select the pasted image after pasting"
                                // preference (off by default). "Commit & Crop" needs
                                // the mask only to define the crop bounds.
                                let needs_mask =
                                    action == crate::canvas::PasteAction::CommitAndCrop;
                                let keep_selection = action
                                    == crate::canvas::PasteAction::CommitAndSelect
                                    || (action == crate::canvas::PasteAction::Commit
                                        && (selection_rotation || self.settings.select_after_paste));
                                project.canvas_state.selection_mask =
                                    if needs_mask || keep_selection {
                                        select_mask
                                    } else {
                                        None
                                    };
                                if let Some(mask) = project.canvas_state.selection_mask.as_mut()
                                    && let Some((x0, y0, x1, y1)) = select_bounds
                                {
                                    for y in y0..y1 {
                                        for x in x0..x1 {
                                            mask.put_pixel(x, y, image::Luma([255u8]));
                                        }
                                    }
                                }
                                project.canvas_state.invalidate_selection_overlay();
                                project.canvas_state.mark_dirty(None);
                                if let Some((desc, before)) = committed_history {
                                    let after = crate::components::history::CanvasSnapshot::capture(&project.canvas_state);
                                    project.history.push(Box::new(SnapshotCommand::from_snapshots(desc, before, after)));
                                }
                                if needs_mask {
                                    // Second undo step: crop the canvas to the (possibly
                                    // trimmed) pasted bounds. Mirrors do_snapshot_op.
                                    project.canvas_state.ensure_all_text_layers_rasterized();
                                    for layer in &mut project.canvas_state.layers {
                                        if layer.is_text_layer() {
                                            layer.content = crate::canvas::LayerContent::Raster;
                                        }
                                    }
                                    let mut cmd = SnapshotCommand::new(
                                        HistoryAction::Crop.label("Crop to Selection".to_string()),
                                        &project.canvas_state,
                                    );
                                    crate::ops::adjustments::crop_to_selection(
                                        &mut project.canvas_state,
                                    );
                                    cmd.set_after(&project.canvas_state);
                                    project.history.push(Box::new(cmd));
                                    project.mark_dirty();
                                } else if keep_selection {
                                    self.pending_selection_reassert =
                                        project.canvas_state.selection_mask.clone();
                                }
                            }
                            crate::canvas::PasteAction::Cancel => {
                                // Cancel.
                                self.paste_overlay = None;
                                self.paste_transform_undo.clear();
                                self.paste_transform_redo.clear();
                                if self.is_move_pixels_active {
                                    if let Some(before) = self.move_pixels_before.take() {
                                        before.restore_into(&mut project.canvas_state);
                                    }
                                    self.is_move_pixels_active = false;
                                }
                                project.canvas_state.clear_preview_state();
                                project.canvas_state.mark_dirty(None);
                            }
                        }
                    }
                }
            });

        // --- Floating Panels ---
        // Detect screen size changes ONCE before any panel renders,
        // so all panels see the same change flag.
        let screen_rect = ctx
            .input(|i| i.viewport().inner_rect)
            .unwrap_or_else(|| ctx.content_rect());
        // Native viewport rectangles include the desktop origin. Persist the
        // extent, not the bottom-right coordinate, or each restart adds the
        // window position to its dimensions (including on secondary monitors).
        let screen_w = screen_rect.width();
        let screen_h = screen_rect.height();
        let initial_layout_pass = self.last_screen_size.0 <= 0.0 || self.last_screen_size.1 <= 0.0;
        let screen_size_changed = initial_layout_pass
            || ((screen_w - self.last_screen_size.0).abs() > 0.5
                || (screen_h - self.last_screen_size.1).abs() > 0.5);

        self.is_pointer_over_layers_panel = false;
        crate::ui::workspace::begin_frame(
            ctx,
            &self.settings.workspace,
            &[
                ("Tools", self.window_visibility.tools),
                ("Layers", self.window_visibility.layers),
                ("History", self.window_visibility.history),
                ("Colors", self.window_visibility.colors),
                ("Palette", self.window_visibility.palette),
                ("ScriptEditor", self.window_visibility.script_editor),
            ],
        );
        self.show_floating_tools_panel(ctx, screen_size_changed);
        self.show_floating_layers_panel(ctx, screen_size_changed);
        self.show_floating_history_panel(ctx, screen_size_changed);
        self.show_floating_colors_panel(ctx, screen_size_changed);
        self.show_floating_palette_panel(ctx, screen_size_changed);
        self.show_floating_script_editor(ctx, screen_size_changed);
        crate::ui::workspace::color_sections(
            ctx,
            self.colors_panel.is_expanded(),
            self.colors_panel.section_mask(),
        );
        self.remember_keyboard_owners(ctx);
        self.publish_ui_cursor_blocking_rects();
        if self.palette_reposition_settle_frames > 0 {
            self.palette_reposition_settle_frames -= 1;
        }

        // Persist last non-trivial window content size for next launch.
        let is_maximized = ctx.input(|i| i.viewport().maximized).unwrap_or(false);
        self.settings.persist_window_maximized = is_maximized;
        if !is_maximized && !live_window_resize {
            if screen_w >= 640.0 && screen_h >= 480.0 {
                self.settings.persist_window_width = screen_w;
                self.settings.persist_window_height = screen_h;
            }
            if let Some(outer_rect) = ctx.input(|i| i.viewport().outer_rect) {
                self.settings.persist_window_pos = Some((outer_rect.min.x, outer_rect.min.y));
            }
        }
        let current_time = ctx.input(|i| i.time);
        self.persist_window_state_if_changed(
            current_time,
            was_live_window_resize && !live_window_resize,
        );

        // --- Tool Hint (bottom-left status text) ---
        // Subtle text showing what the current tool does, visible at the bottom-left.
        {
            let hint = &self.tools_panel.tool_hint;
            if !hint.is_empty() {
                let screen_rect = ctx.content_rect();
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("tool_hint_overlay"),
                ));
                let text_color = match self.theme.mode {
                    crate::theme::ThemeMode::Dark => egui::Color32::from_white_alpha(60),
                    crate::theme::ThemeMode::Light => egui::Color32::from_black_alpha(80),
                };
                let font = egui::FontId::proportional(11.0);
                let pos = egui::pos2(10.0, screen_rect.max.y - 22.0);
                painter.text(pos, egui::Align2::LEFT_CENTER, hint, font, text_color);
            }
        }

        // Update last_screen_size AFTER all panels have used the flag
        self.last_screen_size = (screen_w, screen_h);

        self.commit_pending_tool_history();

        // --- Auto-rasterize text layers when destructive tools attempt to paint on them ---
        if let Some(layer_idx) = self.tools_panel.pending_auto_rasterize.take() {
            let active_idx = self.active_project_index;
            if active_idx < self.projects.len()
                && layer_idx < self.projects[active_idx].canvas_state.layers.len()
                && self.projects[active_idx].canvas_state.layers[layer_idx].is_text_layer()
            {
                {
                    let project = &mut self.projects[active_idx];
                    // Snapshot before rasterization for undo
                    let mut cmd =
                        crate::components::history::SingleLayerSnapshotCommand::new_for_layer(
                            HistoryAction::RasterizeText.label("Rasterize Text Layer".to_string()),
                            &project.canvas_state,
                            layer_idx,
                        );
                    // Rasterize in place — convert Text→Raster, pixels are already up-to-date
                    project.canvas_state.layers[layer_idx].content =
                        crate::canvas::LayerContent::Raster;
                    // Clear canvas-level text editing marker for this layer
                    if project.canvas_state.text_editing_layer == Some(layer_idx) {
                        project.canvas_state.text_editing_layer = None;
                        project.canvas_state.clear_preview_state();
                    }
                    // Capture after state
                    cmd.set_after(&project.canvas_state);
                    project.history.push(Box::new(cmd));
                    project.mark_dirty();
                } // `project` borrow ends here — allows split-borrow below
                // Cancel any stale text editing session (different field from projects)
                self.tools_panel
                    .cancel_text_editing(&mut self.projects[active_idx].canvas_state);
            }
        }

        self.dispatch_pending_tool_jobs(ctx);

        // --- Continuous Repaint While Painting ---
        // Request repaint during active brush/eraser strokes for smooth 60fps.
        // This ensures we don't miss mouse input events and get jittery results.
    }
}

impl PaintFEApp {
    fn dispatch_pending_tool_jobs(&mut self, ctx: &egui::Context) {
        // --- Async Color Removal ---
        // Check if a color removal was requested and dispatch via spawn_filter_job
        if let Some(req) = self.tools_panel.take_pending_color_removal()
            && let Some(project) = self.projects.get(self.active_project_index)
        {
            let idx = req.layer_idx;
            if idx < project.canvas_state.layers.len() {
                let original_pixels = project.canvas_state.layers[idx].pixels.clone();
                let original_flat = original_pixels.to_rgba_image();
                let current_time = ctx.input(|i| i.time);
                self.spawn_filter_job(
                    current_time,
                    HistoryAction::ColorRemover.label("Color Remover".to_string()),
                    idx,
                    original_pixels,
                    original_flat,
                    move |img| {
                        let changes = crate::ops::color_removal::compute_color_removal(
                            img,
                            req.click_x,
                            req.click_y,
                            req.tolerance,
                            req.smoothness,
                            req.contiguous,
                            req.selection_mask.as_ref(),
                        );
                        let mut result = img.clone();
                        crate::ops::color_removal::apply_color_removal(&mut result, &changes);
                        result
                    },
                );
            }
        }

        // --- Async Content-Aware Inpaint (Balanced / High Quality) ---
        if let Some(req) = self.tools_panel.take_pending_inpaint()
            && let Some(project) = self.projects.get(self.active_project_index)
        {
            let idx = req.layer_idx;
            if idx < project.canvas_state.layers.len() {
                let original_pixels = project.canvas_state.layers[idx].pixels.clone();
                let original_flat = req.original_flat;
                let hole_mask = req.hole_mask;
                let patch_size = req.patch_size;
                let iterations = req.iterations;
                let current_time = ctx.input(|i| i.time);
                self.spawn_filter_job(
                    current_time,
                    HistoryAction::ContentAwareBrush.label("Content-Aware Brush".to_string()),
                    idx,
                    original_pixels,
                    original_flat,
                    move |img| {
                        crate::ops::inpaint::fill_region_patchmatch(
                            img, &hole_mask, patch_size, iterations,
                        )
                    },
                );
            }
        }
    }
}
