impl ToolsPanel {
    pub fn show_context_bar(
        &mut self,
        ui: &mut egui::Ui,
        assets: &Assets,
        primary_color: Color32,
        secondary_color: Color32,
        theme: &crate::theme::Theme,
        settings: &crate::config::settings::AppSettings,
    ) -> bool {
        if !matches!(self.active_tool, Tool::Brush | Tool::Eraser) {
            self.brush_browser_open = false;
        }
        let incoming = &settings.brush_browser;
        let changed = ui
            .ctx()
            .data(|data| {
                data.get_temp::<crate::brushes::BrowserSettings>(egui::Id::new(
                    "brush_browser_config",
                ))
            })
            .as_ref()
            != Some(incoming);
        if changed {
            self.brush_browser.copy_appearance(incoming);
            ui.ctx().data_mut(|data| {
                data.insert_temp(egui::Id::new("brush_browser_config"), incoming.clone())
            });
        }
        // Reserve the tallest icon/control before any tool-specific content is laid out.
        let row_height = ui.text_style_height(&egui::TextStyle::Body).max(20.0)
            + ui.spacing().button_padding.y * 2.0
            + 2.0;
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), row_height),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_height(row_height);
                // Tool name tag badge (Signal Grid style)
                crate::signal_widgets::tool_shelf_tag(
                    ui,
                    &self.active_tool_name().to_uppercase(),
                    ui.visuals().widgets.active.bg_stroke.color,
                    theme,
                );
                ui.add_space(6.0);

                // Rebuild tip mask cache for brush/eraser tools
                // Called both before AND after tool options UI so picker changes
                // take effect in the same frame (picker runs inside show_*_options).
                match self.active_tool {
                    Tool::Brush | Tool::Eraser | Tool::Line => {
                        self.rebuild_tip_mask(assets);
                    }
                    _ => {}
                }

                match self.active_tool {
                    Tool::Brush | Tool::Pencil => {
                        self.show_brush_options(ui, assets, settings);
                    }
                    Tool::Line => {
                        self.show_line_options(ui, assets);
                    }
                    Tool::Eraser => {
                        self.show_eraser_options(ui, assets, settings);
                    }
                    _ => {}
                }
                // Re-run rebuild_tip_mask after options UI so that picker changes
                // (tip/size/hardness) take effect this frame, not next frame.
                match self.active_tool {
                    Tool::Brush | Tool::Eraser | Tool::Line => {
                        self.rebuild_tip_mask(assets);
                    }
                    _ => {}
                }
                match self.active_tool {
                    // Already handled above
                    Tool::Brush | Tool::Pencil | Tool::Line | Tool::Eraser => {}
                    Tool::RectangleSelect | Tool::EllipseSelect => {
                        self.show_selection_options(ui);
                    }
                    Tool::MovePixels => {
                        self.show_move_options(ui);
                    }
                    Tool::MoveSelection => {
                        ui.label(t!("ui.resize_method"));
                        ui.checkbox(&mut self.selection_resize_aa, t!("ui.anti_aliasing"));
                    }
                    Tool::MagicWand => {
                        self.show_magic_wand_options(ui);
                    }
                    Tool::Fill => {
                        self.show_fill_options(ui);
                    }
                    Tool::ColorPicker => {
                        // Hint only ÔÇö no options
                    }
                    Tool::Lasso => {
                        self.show_lasso_options(ui);
                    }
                    Tool::Zoom => {
                        // Toggle button for zoom direction (touch-friendly)
                        let label = if self.zoom_tool_state.zoom_out_mode {
                            "\u{1F50D}\u{2796} Zoom Out"
                        } else {
                            "\u{1F50D}\u{2795} Zoom In"
                        };
                        if ui
                            .selectable_label(self.zoom_tool_state.zoom_out_mode, label)
                            .clicked()
                        {
                            self.zoom_tool_state.zoom_out_mode =
                                !self.zoom_tool_state.zoom_out_mode;
                        }
                        // Removed inline label ÔÇö zoom hint is in tool_hint
                    }
                    Tool::Pan => {
                        // Hint only ÔÇö no options
                    }
                    Tool::PerspectiveCrop => {
                        self.show_perspective_crop_options(ui);
                    }
                    Tool::Gradient => {
                        self.show_gradient_options(ui, assets, primary_color, secondary_color);
                    }
                    Tool::Liquify => {
                        self.show_liquify_options(ui);
                    }
                    Tool::MeshWarp => {
                        self.show_mesh_warp_options(ui);
                    }
                    Tool::ColorRemover => {
                        self.show_color_remover_options(ui);
                    }
                    Tool::Smudge => {
                        self.show_smudge_options(ui);
                    }
                    Tool::Text => {
                        self.show_text_options(ui, assets);
                    }
                    Tool::Shapes => {
                        self.show_shapes_options(ui, assets);
                    }
                    Tool::CloneStamp => {
                        self.show_clone_stamp_options(ui, assets);
                    }
                    Tool::ContentAwareBrush => {
                        self.show_content_aware_options(ui);
                    }
                }
                if matches!(self.active_tool, Tool::Brush | Tool::Pencil | Tool::Fill) {
                    ui.separator();
                    ui.label(t!("ctx.colour_alpha_label").replace(
                        "{0}",
                        &format!("{:.0}", f32::from(primary_color.a()) * 100.0 / 255.0),
                    ))
                    .on_hover_text(t!("ctx.colour_alpha_tooltip"));
                }
                false
            },
        )
        .inner
    }

    fn show_move_options(&mut self, ui: &mut egui::Ui) {
        ui.label(crate::t!("ui.filter_2")).on_hover_text(crate::t!("ui.paste_filter_hint"));
        let current = self.move_interpolation;
        egui::ComboBox::from_id_salt("move_tool_filter")
            .selected_text(crate::i18n::translate_english(&current.label()))
            .width(110.0)
            .show_ui(ui, |ui| {
                for interp in crate::ops::transform::Interpolation::all() {
                    ui.selectable_value(
                        &mut self.move_interpolation,
                        *interp,
                        crate::i18n::translate_english(&interp.label()),
                    );
                }
            });
        ui.checkbox(&mut self.move_anti_aliasing, crate::t!("ui.anti_aliasing"))
            .on_hover_text(crate::t!("ui.paste_aa_hint"));
    }

    /// Show brush tip picker dropdown (grid popup with categories, matching shapes tool pattern)
    /// Size widget with +/- buttons, drag value, and preset dropdown.
    /// The DragValue and dropdown arrow are merged into a single bordered control.
    fn show_size_widget(&mut self, ui: &mut egui::Ui, combo_id: &str, assets: &Assets) {
        ui.label(t!("ctx.size"));
        let popup_id = ui.make_persistent_id(combo_id);

        if crate::ui::controls::stepper(ui, false).clicked() {
            self.properties.size =
                (self.properties.size - crate::ui::numeric::step(ui, 1.0)).max(1.0);
        }

        // Merged DragValue + dropdown arrow in one frame
        let inactive = ui.visuals().widgets.inactive;
        let frame_resp = egui::Frame::NONE
            .fill(inactive.bg_fill)
            .stroke(inactive.bg_stroke)
            .corner_radius(inactive.corner_radius)
            .inner_margin(egui::Margin::same(0))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                // Make inner widgets frameless ÔÇö the outer Frame provides the border
                let vis = ui.visuals_mut();
                vis.widgets.inactive.bg_fill = Color32::TRANSPARENT;
                vis.widgets.inactive.bg_stroke = egui::Stroke::NONE;
                vis.widgets.hovered.bg_fill = Color32::TRANSPARENT;
                vis.widgets.hovered.bg_stroke = egui::Stroke::NONE;
                vis.widgets.active.bg_fill = Color32::TRANSPARENT;
                vis.widgets.active.bg_stroke = egui::Stroke::NONE;

                let dv_resp = ui.add(
                    crate::ui::controls::Numeric::new(&mut self.properties.size)
                        .speed(0.5)
                        .range(1.0..=999.0)
                        .width_for("999.0px")
                        .suffix("px"),
                );
                let dv_rect = dv_resp.rect;
                let dv_height = dv_rect.height();
                dv_resp.on_hover_text(t!("ctx.size_drag_tooltip"));

                // Thin internal divider
                let sep_x = ui.cursor().left();
                ui.painter().vline(
                    sep_x,
                    dv_rect.top() + 3.0..=dv_rect.bottom() - 3.0,
                    egui::Stroke::new(1.0, inactive.bg_stroke.color.linear_multiply(0.4)),
                );

                if let Some(tex) = assets.get_texture(Icon::DropDown) {
                    let sized = egui::load::SizedTexture::from_handle(tex);
                    let img =
                        egui::Image::from_texture(sized).fit_to_exact_size(egui::vec2(12.0, 12.0));
                    ui.add(egui::Button::image(img).min_size(egui::vec2(14.0, dv_height)))
                } else {
                    ui.add(
                        egui::Button::new(egui::RichText::new("\u{25BE}").size(9.0))
                            .min_size(egui::vec2(14.0, dv_height)),
                    )
                }
            });

        let arrow_resp = frame_resp.inner;
        if arrow_resp.clicked() {
            egui::Popup::toggle_id(ui.ctx(), popup_id);
        }
        // Anchor popup below the whole merged control, not just the arrow
        egui::Popup::new(
            popup_id,
            ui.ctx().clone(),
            egui::PopupAnchor::from(&frame_resp.response),
            ui.layer_id(),
        )
        .open_memory(None::<egui::SetOpenCommand>)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(80.0);
            for &preset in BRUSH_SIZE_PRESETS.iter() {
                let label = format!("{:.0} px", preset);
                let response =
                    ui.selectable_label((self.properties.size - preset).abs() < 0.1, &label);
                #[cfg(test)]
                ui.ctx().data_mut(|data| {
                    data.insert_temp(
                        egui::Id::new(("brush_size_preset", preset.to_bits())),
                        response.rect,
                    )
                });
                if response.clicked() {
                    self.properties.size = preset;
                    egui::Popup::close_id(ui.ctx(), popup_id);
                }
            }
        });
        if crate::ui::controls::stepper(ui, true).clicked() {
            self.properties.size =
                (self.properties.size + crate::ui::numeric::step(ui, 1.0)).min(999.0);
        }
    }

    /// Show text font-size widget: merged DragValue + dropdown (same as brush size).
    fn show_text_size_widget(&mut self, ui: &mut egui::Ui, combo_id: &str, assets: &Assets) {
        ui.label(t!("ctx.size"));
        let popup_id = ui.make_persistent_id(combo_id);

        if crate::ui::controls::stepper(ui, false).clicked() {
            self.text_state.font_size =
                (self.text_state.font_size - crate::ui::numeric::step(ui, 1.0)).max(6.0);
            self.text_state.preview_dirty = true;
            self.text_state.glyph_cache.clear();
            self.text_state.pending_ctx_style_update =
                Some(TextStyleUpdate::FontSize(self.text_state.font_size));
            self.text_state.ctx_bar_style_dirty = true;
        }

        let inactive = ui.visuals().widgets.inactive;
        let frame_resp = egui::Frame::NONE
            .fill(inactive.bg_fill)
            .stroke(inactive.bg_stroke)
            .corner_radius(inactive.corner_radius)
            .inner_margin(egui::Margin::same(0))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                let vis = ui.visuals_mut();
                vis.widgets.inactive.bg_fill = Color32::TRANSPARENT;
                vis.widgets.inactive.bg_stroke = egui::Stroke::NONE;
                vis.widgets.hovered.bg_fill = Color32::TRANSPARENT;
                vis.widgets.hovered.bg_stroke = egui::Stroke::NONE;
                vis.widgets.active.bg_fill = Color32::TRANSPARENT;
                vis.widgets.active.bg_stroke = egui::Stroke::NONE;

                let dv_resp = ui.add(
                    crate::ui::controls::Numeric::new(&mut self.text_state.font_size)
                        .speed(0.5)
                        .range(6.0..=f32::MAX)
                        .suffix("px"),
                );
                if dv_resp.changed() {
                    self.text_state.preview_dirty = true;
                    self.text_state.glyph_cache.clear();
                    self.text_state.pending_ctx_style_update =
                        Some(TextStyleUpdate::FontSize(self.text_state.font_size));
                    self.text_state.ctx_bar_style_dirty = true;
                }
                let dv_rect = dv_resp.rect;
                let dv_height = dv_rect.height();
                dv_resp.on_hover_text(t!("ctx.size_drag_tooltip"));

                let sep_x = ui.cursor().left();
                ui.painter().vline(
                    sep_x,
                    dv_rect.top() + 3.0..=dv_rect.bottom() - 3.0,
                    egui::Stroke::new(1.0, inactive.bg_stroke.color.linear_multiply(0.4)),
                );

                if let Some(tex) = assets.get_texture(Icon::DropDown) {
                    let sized = egui::load::SizedTexture::from_handle(tex);
                    let img =
                        egui::Image::from_texture(sized).fit_to_exact_size(egui::vec2(12.0, 12.0));
                    ui.add(egui::Button::image(img).min_size(egui::vec2(14.0, dv_height)))
                } else {
                    ui.add(
                        egui::Button::new(egui::RichText::new("\u{25BE}").size(9.0))
                            .min_size(egui::vec2(14.0, dv_height)),
                    )
                }
            });

        let arrow_resp = frame_resp.inner;
        if arrow_resp.clicked() {
            egui::Popup::toggle_id(ui.ctx(), popup_id);
        }
        egui::Popup::new(
            popup_id,
            ui.ctx().clone(),
            egui::PopupAnchor::from(&frame_resp.response),
            ui.layer_id(),
        )
        .open_memory(None::<egui::SetOpenCommand>)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(80.0);
            for &preset in TEXT_SIZE_PRESETS.iter() {
                let label = format!("{:.0} px", preset);
                if ui
                    .selectable_label((self.text_state.font_size - preset).abs() < 0.1, &label)
                    .clicked()
                {
                    self.text_state.font_size = preset;
                    self.text_state.preview_dirty = true;
                    self.text_state.glyph_cache.clear();
                    self.text_state.pending_ctx_style_update =
                        Some(TextStyleUpdate::FontSize(self.text_state.font_size));
                    self.text_state.ctx_bar_style_dirty = true;
                    egui::Popup::close_id(ui.ctx(), popup_id);
                }
            }
        });
        if crate::ui::controls::stepper(ui, true).clicked() {
            self.text_state.font_size += crate::ui::numeric::step(ui, 1.0);
            self.text_state.preview_dirty = true;
            self.text_state.glyph_cache.clear();
            self.text_state.pending_ctx_style_update =
                Some(TextStyleUpdate::FontSize(self.text_state.font_size));
            self.text_state.ctx_bar_style_dirty = true;
        }
    }

    /// Show brush-specific options (size, hardness, blend mode)
    /// For Pencil tool, skip size and hardness since it always paints single pixels
    fn show_brush_options(
        &mut self,
        ui: &mut egui::Ui,
        assets: &Assets,
        settings: &crate::config::settings::AppSettings,
    ) {
        // Brush tip picker (skip for Pencil ÔÇö always pixel)
        if self.active_tool != Tool::Pencil {
            self.show_brush_tip_picker(ui, assets);
            ui.separator();
        }

        // Size - skip for Pencil tool since it always paints single pixels
        if self.active_tool != Tool::Pencil {
            self.show_size_widget(ui, "ctx_brush_size", assets);

            ui.separator();
        }

        // Hardness - skip for Pencil tool since it always paints single pixels and Line tool
        if self.active_tool != Tool::Pencil && self.active_tool != Tool::Line {
            ui.label(t!("ctx.hardness"));
            let mut hardness_pct = (self.properties.hardness * 100.0).round();
            if ui
                .add(
                    crate::ui::controls::Numeric::new(&mut hardness_pct)
                        .speed(1.0)
                        .range(0.0..=100.0)
                        .suffix("%"),
                )
                .on_hover_text(t!("ctx.hardness_brush_tooltip"))
                .changed()
            {
                self.properties.hardness = hardness_pct / 100.0;
            }

            ui.separator();
        }

        if self.show_inline_brush_controls(settings) {
            self.show_brush_strength_controls(ui, true);
            ui.separator();
        }
        // Blend Mode
        ui.label(t!("ctx.blend"));
        crate::ui::blend_mode::picker(
            ui,
            "ctx_blend_mode",
            &mut self.properties.blending_mode,
            90.,
        );

        ui.separator();

        if self.active_tool != Tool::Pencil {
            // Anti-aliasing toggle (compact "AA" matching Text tool)
            let aa_resp = ui.selectable_label(self.properties.anti_aliased, t!("ctx.anti_alias"));
            if aa_resp.clicked() {
                self.properties.anti_aliased = !self.properties.anti_aliased;
            }
            aa_resp.on_hover_text(t!("ctx.anti_alias_tooltip"));
        }

        // Brush Mode (Normal/Dodge/Burn/Sponge) - only for Brush tool (disabled for now)
        if self.active_tool == Tool::Brush {
            ui.separator();
            ui.label(crate::t!("settings.interface.mode"));
            let current_bm = self.properties.brush_mode;
            egui::ComboBox::from_id_salt("ctx_brush_mode")
                .selected_text(crate::i18n::translate_english(current_bm.label()))
                .width(75.0)
                .show_ui(ui, |ui| {
                    for mode in [BrushMode::Normal, BrushMode::Uniform, BrushMode::BuildUp] {
                        if ui
                            .selectable_label(
                                mode == current_bm,
                                crate::i18n::translate_english(mode.label()),
                            )
                            .clicked()
                        {
                            self.properties.brush_mode = mode;
                        }
                    }
                })
                .response
                .on_hover_text(format!(
                    "{}\n{}",
                    crate::i18n::translate_english(current_bm.label()),
                    crate::t!("tools.brush.mode_hint")
                ));
        }

        if self.active_tool == Tool::Pencil {
            return;
        }
        // Dynamics popup: Scatter, Color Jitter
        ui.separator();
        let dyn_active = self.properties.scatter > 0.01
            || self.properties.hue_jitter > 0.01
            || self.properties.brightness_jitter > 0.01
            || (settings.tablet_pressure_enabled
                && (self.properties.pressure_size || self.properties.pressure_opacity))
            || self.properties.opacity < 1.0
            || self.properties.flow < 1.0
            || self.properties.brush_engine
                != self
                    .brush_paintbrush
                    .map_or_else(Default::default, |tip| tip.settings());
        let dyn_popup_id = ui.make_persistent_id("brush_dyn_popup");
        let label = format!(
            "{}\n{}: {:.0}%\n{}: {:.0}%",
            crate::t!("tools.brush.settings"),
            crate::i18n::translate_english("Opacity"),
            self.properties.opacity * 100.,
            crate::t!("ui.flow"),
            self.properties.flow * 100.
        );
        let dyn_resp = assets.icon_button_with_label(
            ui,
            Icon::UiBrushDynamics,
            egui::Vec2::splat(20.0),
            &label,
        );
        if dyn_active {
            let dot = egui::pos2(dyn_resp.rect.max.x - 3.5, dyn_resp.rect.min.y + 3.5);
            ui.painter()
                .circle_filled(dot, 2.5, ui.visuals().hyperlink_color);
        }
        if dyn_resp.clicked() {
            egui::Popup::toggle_id(ui.ctx(), dyn_popup_id);
        }
        egui::Popup::new(
            dyn_popup_id,
            ui.ctx().clone(),
            egui::PopupAnchor::from(&dyn_resp),
            ui.layer_id(),
        )
        .open_memory(None::<egui::SetOpenCommand>)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            crate::ui::controls::without_wheel_adjustment(ui, |ui| {
                ui.set_min_width(260.0);
                egui::ScrollArea::vertical()
                    .id_salt("brush_settings_scroll")
                    .max_height((ui.ctx().content_rect().height() * 0.75).max(120.))
                    .show(ui, |ui| {
                        ui.label(crate::ui::dialogs::title_text(
                            ui.ctx(),
                            &crate::ui::dialogs::DialogColors::from_ctx(ui.ctx()),
                            &crate::t!("tools.brush.settings"),
                        ));
                        egui::Grid::new("brush_strength_popup")
                            .num_columns(2)
                            .show(ui, |ui| {
                                self.show_brush_strength_controls(ui, false);
                            });
                        self.show_brush_engine_controls(ui, settings.tablet_pressure_enabled);
                        ui.separator();
                        egui::Grid::new("brush_dynamics_popup")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(crate::t!("ui.scatter"));
                                let mut scatter_pct = (self.properties.scatter * 200.0).round();
                                if ui
                                    .add(
                                        crate::ui::controls::Slider::new(
                                            &mut scatter_pct,
                                            0.0..=200.0,
                                        )
                                        .double_click_reset_to(0.0)
                                        .suffix("%")
                                        .max_decimals(0),
                                    )
                                    .changed()
                                {
                                    self.properties.scatter = scatter_pct / 200.0;
                                }
                                ui.end_row();
                                ui.label(crate::t!("ui.hue_jitter"));
                                let mut hj_pct = (self.properties.hue_jitter * 100.0).round();
                                if ui
                                    .add(
                                        crate::ui::controls::Slider::new(&mut hj_pct, 0.0..=100.0)
                                            .double_click_reset_to(0.0)
                                            .suffix("%")
                                            .max_decimals(0),
                                    )
                                    .changed()
                                {
                                    self.properties.hue_jitter = hj_pct / 100.0;
                                }
                                ui.end_row();
                                ui.label(crate::t!("ui.brightness"));
                                let mut bj_pct =
                                    (self.properties.brightness_jitter * 100.0).round();
                                if ui
                                    .add(
                                        crate::ui::controls::Slider::new(&mut bj_pct, 0.0..=100.0)
                                            .double_click_reset_to(0.0)
                                            .suffix("%")
                                            .max_decimals(0),
                                    )
                                    .changed()
                                {
                                    self.properties.brightness_jitter = bj_pct / 100.0;
                                }
                                ui.end_row();

                                if settings.tablet_pressure_enabled {
                                    self.show_brush_pressure_rows(ui);
                                }
                            });
                    });
            });
        });

        // Spacing slider (only for image tips, not circle)
        if !self.properties.brush_tip.is_circle() && self.active_tool != Tool::Pencil {
            ui.separator();
            ui.label(t!("ctx.spacing"));
            let mut spacing_pct = (self.properties.spacing * 100.0).round();
            if ui
                .add(
                    crate::ui::controls::Numeric::new(&mut spacing_pct)
                        .speed(1.0)
                        .range(1.0..=200.0)
                        .suffix("%"),
                )
                .on_hover_text(t!("ctx.spacing_tooltip"))
                .changed()
            {
                self.properties.spacing = spacing_pct / 100.0;
            }

            // Rotation controls
            self.show_tip_rotation_controls(ui);
        }
    }

    fn show_brush_pressure_rows(&mut self, ui: &mut egui::Ui) {
        // Pen pressure sensitivity
        ui.separator();
        ui.separator();
        ui.end_row();

        ui.label(crate::t!("ui.pen_pressure"));
        ui.label("");
        ui.end_row();

        ui.checkbox(&mut self.properties.pressure_size, crate::t!("ui.size"))
            .on_hover_text(crate::t!("ui.pen_pressure_controls_brush_size"));
        let mut min_size_pct = (self.properties.pressure_min_size * 100.0).round();
        if ui
            .add_enabled(
                self.properties.pressure_size,
                crate::ui::controls::Slider::new(&mut min_size_pct, 1.0..=100.0)
                    .double_click_reset_to(10.0)
                    .suffix("% min")
                    .max_decimals(0),
            )
            .on_hover_text(crate::t!("ui.minimum_brush_size_at_zero_pressure"))
            .changed()
        {
            self.properties.pressure_min_size = min_size_pct / 100.0;
        }
        ui.end_row();

        ui.checkbox(&mut self.properties.pressure_opacity, crate::t!("ui.flow"))
            .on_hover_text(crate::t!("tools.brush.flow_help"));
        let mut min_opacity_pct = (self.properties.pressure_min_opacity * 100.0).round();
        if ui
            .add_enabled(
                self.properties.pressure_opacity,
                crate::ui::controls::Slider::new(&mut min_opacity_pct, 1.0..=100.0)
                    .double_click_reset_to(10.0)
                    .suffix("% min")
                    .max_decimals(0),
            )
            .on_hover_text(crate::t!("ui.minimum_opacity_at_zero_pressure"))
            .changed()
        {
            self.properties.pressure_min_opacity = min_opacity_pct / 100.0;
        }
        ui.end_row();
    }

    fn show_brush_strength_controls(&mut self, ui: &mut egui::Ui, compact: bool) {
        if !matches!(self.active_tool, Tool::Brush | Tool::Eraser) {
            return;
        }
        let eraser = self.active_tool == Tool::Eraser;
        let flow_default = self.brush_paintbrush.map_or(100., |tip| tip.flow() * 100.);
        for (key, value, help) in [
            (
                "Opacity",
                &mut self.properties.opacity,
                "tools.brush.opacity_help",
            ),
            ("Flow", &mut self.properties.flow, "tools.brush.flow_help"),
        ] {
            if eraser && key == "Opacity" {
                continue;
            }
            ui.label(crate::i18n::translate_english(key));
            let mut percent = *value * 100.;
            let response = if compact {
                ui.add(
                    crate::ui::controls::Numeric::percentage(&mut percent)
                        .id_salt(("brush_strength", compact, key))
                        .width_for("100.0%"),
                )
            } else {
                ui.add(
                    crate::ui::controls::Slider::new(&mut percent, 0.0..=100.0)
                        .id_salt(("brush_strength", compact, key))
                        .double_click_reset_to(if key == "Flow" { flow_default } else { 100. })
                        .suffix("%")
                        .max_decimals(1),
                )
            };
            if response
                .on_hover_text(crate::i18n::translate(if eraser {
                    "tools.brush.eraser_flow_help"
                } else {
                    help
                }))
                .changed()
            {
                *value = percent / 100.;
            }
            if !compact {
                ui.end_row();
            }
        }
    }

    /// Show rotation controls for non-circle brush tips.
    /// Provides a fixed-angle slider OR a random-range double-slider, plus a checkbox to toggle.
    fn show_tip_rotation_controls(&mut self, ui: &mut egui::Ui) {
        ui.separator();

        // Always show "Angle:" label first
        ui.label(t!("ctx.angle"));

        if self.properties.tip_random_rotation {
            // --- Random rotation mode: range controls ---
            let mut lo = self.properties.tip_rotation_range.0;
            let mut hi = self.properties.tip_rotation_range.1;

            // Min handle
            if ui
                .add(
                    crate::ui::controls::Numeric::new(&mut lo)
                        .speed(1.0)
                        .range(0.0..=360.0)
                        .suffix(" deg"),
                )
                .changed()
                && lo > hi
            {
                hi = lo;
            }

            // Painted range bar
            let bar_width = 100.0;
            let bar_height = 14.0;
            let (bar_rect, _bar_resp) = ui
                .allocate_exact_size(egui::Vec2::new(bar_width, bar_height), egui::Sense::hover());

            // Background track
            let track_color = ui.visuals().widgets.inactive.bg_fill;
            ui.painter().rect_filled(bar_rect, 3.0, track_color);

            // Highlighted portion
            let frac_lo = lo / 360.0;
            let frac_hi = hi / 360.0;
            let fill_left = bar_rect.left() + frac_lo * bar_width;
            let fill_right = bar_rect.left() + frac_hi * bar_width;
            if fill_right > fill_left + 1.0 {
                let fill_rect = egui::Rect::from_min_max(
                    egui::Pos2::new(fill_left, bar_rect.top()),
                    egui::Pos2::new(fill_right, bar_rect.bottom()),
                );
                let accent = ui.visuals().hyperlink_color;
                let fill_color =
                    egui::Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 140);
                ui.painter().rect_filled(fill_rect, 3.0, fill_color);
            }

            // Handle markers at the edges of the range
            let handle_r = 4.0;
            let handle_color = ui.visuals().text_color();
            ui.painter().circle_filled(
                egui::Pos2::new(fill_left, bar_rect.center().y),
                handle_r,
                handle_color,
            );
            ui.painter().circle_filled(
                egui::Pos2::new(fill_right, bar_rect.center().y),
                handle_r,
                handle_color,
            );

            // Max handle
            if ui
                .add(
                    crate::ui::controls::Numeric::new(&mut hi)
                        .speed(1.0)
                        .range(0.0..=360.0)
                        .suffix(" deg"),
                )
                .changed()
                && hi < lo
            {
                lo = hi;
            }

            self.properties.tip_rotation_range = (lo, hi);
            // In random mode, the cursor doesn't show a specific rotation
            self.active_tip_rotation_deg = 0.0;
        } else {
            // --- Fixed rotation mode: single angle value ---
            ui.add(
                crate::ui::controls::Numeric::new(&mut self.properties.tip_rotation)
                    .speed(1.0)
                    .range(0.0..=359.0)
                    .suffix(" deg"),
            )
            .on_hover_text(t!("ctx.rotation_tooltip"));
            if !self.properties.brush_engine.follow_direction {
                self.active_tip_rotation_deg = self.properties.tip_rotation;
            }
        }

        // Random checkbox ÔÇö to the right of the angle controls
        let rnd_resp = ui.selectable_label(self.properties.tip_random_rotation, t!("ctx.random"));
        if rnd_resp.clicked() {
            self.properties.tip_random_rotation = !self.properties.tip_random_rotation;
        }
        rnd_resp.on_hover_text(t!("ctx.random_tooltip"));
    }

    /// Show line tool-specific options (size, cap style, pattern, blend mode)
    fn show_line_options(&mut self, ui: &mut egui::Ui, assets: &Assets) {
        // Size
        self.show_size_widget(ui, "ctx_line_size", assets);

        ui.separator();

        // Line Pattern
        ui.label(t!("ctx.pattern"));
        let current_pattern = self.line_state.line_tool.options.pattern;
        egui::ComboBox::from_id_salt("ctx_line_pattern")
            .selected_text(crate::i18n::translate_english(&current_pattern.label()))
            .width(70.0)
            .show_ui(ui, |ui| {
                for &pattern in LinePattern::all() {
                    if ui
                        .selectable_label(
                            pattern == current_pattern,
                            crate::i18n::translate_english(&pattern.label()),
                        )
                        .clicked()
                    {
                        self.line_state.line_tool.options.pattern = pattern;
                    }
                }
            });

        ui.separator();

        // End Shape
        ui.label(t!("ctx.ends"));
        let current_end_shape = self.line_state.line_tool.options.end_shape;
        egui::ComboBox::from_id_salt("ctx_line_end_shape")
            .selected_text(crate::i18n::translate_english(&current_end_shape.label()))
            .width(60.0)
            .show_ui(ui, |ui| {
                for &shape in LineEndShape::all() {
                    if ui
                        .selectable_label(
                            shape == current_end_shape,
                            crate::i18n::translate_english(&shape.label()),
                        )
                        .clicked()
                    {
                        self.line_state.line_tool.options.end_shape = shape;
                    }
                }
            });

        // Arrow Side (only visible when Arrow is selected)
        if self.line_state.line_tool.options.end_shape == LineEndShape::Arrow {
            let current_arrow_side = self.line_state.line_tool.options.arrow_side;
            egui::ComboBox::from_id_salt("ctx_line_arrow_side")
                .selected_text(crate::i18n::translate_english(&current_arrow_side.label()))
                .width(55.0)
                .show_ui(ui, |ui| {
                    for &side in ArrowSide::all() {
                        if ui
                            .selectable_label(
                                side == current_arrow_side,
                                crate::i18n::translate_english(&side.label()),
                            )
                            .clicked()
                        {
                            self.line_state.line_tool.options.arrow_side = side;
                        }
                    }
                });
        }

        ui.separator();

        // Anti-aliasing toggle (matches brush/eraser style)
        let aa_resp = ui.selectable_label(
            self.line_state.line_tool.options.anti_alias,
            t!("ctx.anti_alias"),
        );
        if aa_resp.clicked() {
            self.line_state.line_tool.options.anti_alias =
                !self.line_state.line_tool.options.anti_alias;
        }
        aa_resp.on_hover_text(t!("ctx.anti_alias_tooltip"));

        ui.separator();

        // Blend Mode
        ui.label(t!("ctx.blend"));
        crate::ui::blend_mode::picker(
            ui,
            "ctx_line_blend_mode",
            &mut self.properties.blending_mode,
            90.,
        );
        if self.line_state.line_tool.stage == LineStage::Editing {
            ui.separator();
            if ui.button(t!("settings.keybinds.apply")).clicked() {
                self.injected_enter_pressed = true;
            }
            if ui.button(t!("common.cancel")).clicked() {
                self.injected_escape_pressed = true;
            }
        }
    }

    /// Show eraser-specific options (size, hardness - opacity from color alpha)
    fn show_eraser_options(
        &mut self,
        ui: &mut egui::Ui,
        assets: &Assets,
        settings: &crate::config::settings::AppSettings,
    ) {
        // Brush tip picker
        self.show_brush_tip_picker(ui, assets);
        ui.separator();

        // Size
        self.show_size_widget(ui, "ctx_eraser_size", assets);

        ui.separator();

        // Hardness
        ui.label(t!("ctx.hardness"));
        let mut hardness_pct = (self.properties.hardness * 100.0).round();
        if ui
            .add(
                crate::ui::controls::Numeric::new(&mut hardness_pct)
                    .speed(1.0)
                    .range(0.0..=100.0)
                    .suffix("%"),
            )
            .on_hover_text(t!("ctx.hardness_eraser_tooltip"))
            .changed()
        {
            self.properties.hardness = hardness_pct / 100.0;
        }

        ui.separator();

        // Anti-aliasing toggle (compact "AA" matching Text tool)
        let aa_resp = ui.selectable_label(self.properties.anti_aliased, t!("ctx.anti_alias"));
        if aa_resp.clicked() {
            self.properties.anti_aliased = !self.properties.anti_aliased;
        }
        aa_resp.on_hover_text(t!("ctx.anti_alias_tooltip"));

        if self.show_inline_brush_controls(settings) {
            self.show_brush_strength_controls(ui, true);
            ui.separator();
        }

        // Dynamics popup for eraser: Scatter only
        ui.separator();
        let dyn_active_eraser = self.properties.scatter > 0.01
            || self.properties.flow < 1.
            || self.properties.brush_engine
                != self
                    .brush_paintbrush
                    .map_or_else(Default::default, |tip| tip.settings());
        let dyn_popup_id_e = ui.make_persistent_id("eraser_dyn_popup");
        let dyn_resp_e = assets.icon_button_with_label(
            ui,
            Icon::UiBrushDynamics,
            egui::Vec2::splat(20.0),
            &crate::t!("tools.brush.settings"),
        );
        if dyn_active_eraser {
            let dot_e = egui::pos2(dyn_resp_e.rect.max.x - 3.5, dyn_resp_e.rect.min.y + 3.5);
            ui.painter()
                .circle_filled(dot_e, 2.5, ui.visuals().hyperlink_color);
        }
        if dyn_resp_e.clicked() {
            egui::Popup::toggle_id(ui.ctx(), dyn_popup_id_e);
        }
        egui::Popup::new(
            dyn_popup_id_e,
            ui.ctx().clone(),
            egui::PopupAnchor::from(&dyn_resp_e),
            ui.layer_id(),
        )
        .open_memory(None::<egui::SetOpenCommand>)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            crate::ui::controls::without_wheel_adjustment(ui, |ui| {
                ui.set_min_width(260.0);
                egui::ScrollArea::vertical()
                    .id_salt("eraser_settings_scroll")
                    .max_height((ui.ctx().content_rect().height() * 0.75).max(120.))
                    .show(ui, |ui| {
                        ui.label(crate::ui::dialogs::title_text(
                            ui.ctx(),
                            &crate::ui::dialogs::DialogColors::from_ctx(ui.ctx()),
                            &crate::t!("tools.brush.settings"),
                        ));
                        egui::Grid::new("eraser_strength_popup")
                            .num_columns(2)
                            .show(ui, |ui| self.show_brush_strength_controls(ui, false));
                        self.show_brush_engine_controls(ui, settings.tablet_pressure_enabled);
                        egui::Grid::new("eraser_dynamics_popup")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(crate::t!("ui.scatter"));
                                let mut scatter_pct = (self.properties.scatter * 200.0).round();
                                if ui
                                    .add(
                                        crate::ui::controls::Slider::new(
                                            &mut scatter_pct,
                                            0.0..=200.0,
                                        )
                                        .double_click_reset_to(0.0)
                                        .suffix("%")
                                        .max_decimals(0),
                                    )
                                    .changed()
                                {
                                    self.properties.scatter = scatter_pct / 200.0;
                                }
                                ui.end_row();
                                if settings.tablet_pressure_enabled {
                                    self.show_brush_pressure_rows(ui);
                                }
                            });
                    });
            });
        });

        ui.separator();

        // Show current eraser opacity from color alpha
        let opacity_pct = (self.properties.color.a() as f32 / 255.0 * 100.0).round();
        ui.label(t!("ctx.opacity_label").replace("{0}", &format!("{:.0}", opacity_pct)))
            .on_hover_text(t!("ctx.eraser_opacity_tooltip"));

        // Spacing slider (only for image tips)
        if !self.properties.brush_tip.is_circle() {
            ui.separator();
            ui.label(t!("ctx.spacing"));
            let mut spacing_pct = (self.properties.spacing * 100.0).round();
            if ui
                .add(
                    crate::ui::controls::Numeric::new(&mut spacing_pct)
                        .speed(1.0)
                        .range(1.0..=200.0)
                        .suffix("%"),
                )
                .on_hover_text(t!("ctx.spacing_tooltip"))
                .changed()
            {
                self.properties.spacing = spacing_pct / 100.0;
            }

            // Rotation controls (shared helper)
            self.show_tip_rotation_controls(ui);
        }
    }

    /// Show selection-tool-specific options (mode dropdown)
    fn show_selection_options(&mut self, ui: &mut egui::Ui) {
        ui.label(t!("ctx.mode"));
        let current = self.selection_state.mode;
        egui::ComboBox::from_id_salt("ctx_sel_mode")
            .selected_text(crate::i18n::translate_english(&current.label()))
            .width(90.0)
            .show_ui(ui, |ui| {
                for &mode in SelectionMode::all() {
                    if ui
                        .selectable_label(
                            mode == current,
                            crate::i18n::translate_english(&mode.label()),
                        )
                        .clicked()
                    {
                        self.selection_state.mode = mode;
                    }
                }
            });

        if self.active_tool == Tool::RectangleSelect {
            ui.separator();

            ui.label(crate::t!("ui.aspect_ratio"));
            ui.add(
                egui::TextEdit::singleline(&mut self.selection_state.aspect_ratio_input)
                    .desired_width(72.0)
                    .hint_text("3:4"),
            )
            .on_hover_text(crate::t!(
                "ui.lock_rectangular_selections_to_width_height_use_image_for_the_canvas_r"
            ));
            egui::ComboBox::from_id_salt("rectangle_selection_aspect_presets")
                .selected_text("")
                .width(20.0)
                .show_ui(ui, |ui| {
                    for ratio in ["1:1", "3:4", "4:3", "16:9", "9:16", "21:9", "3:2", "5:4", "1.85:1", "2.35:1"] {
                        if ui.selectable_label(self.selection_state.aspect_ratio_input == ratio, ratio).clicked() {
                            self.selection_state.aspect_ratio_input = ratio.to_owned();
                        }
                    }
                });
            if let Err(error) =
                parse_selection_aspect_ratio(&self.selection_state.aspect_ratio_input)
            {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
        }

        ui.separator();

        self.show_sel_modify_controls(ui);

        ui.separator();
        ui.label(t!("ctx.selection_hint"));
    }

    /// Show lasso-tool-specific options (mode dropdown)
    fn show_lasso_options(&mut self, ui: &mut egui::Ui) {
        ui.label(t!("ctx.mode"));
        let current = self.lasso_state.mode;
        egui::ComboBox::from_id_salt("ctx_lasso_mode")
            .selected_text(crate::i18n::translate_english(&current.label()))
            .width(90.0)
            .show_ui(ui, |ui| {
                for &mode in SelectionMode::all() {
                    if ui
                        .selectable_label(
                            mode == current,
                            crate::i18n::translate_english(&mode.label()),
                        )
                        .clicked()
                    {
                        self.lasso_state.mode = mode;
                    }
                }
            });
        ui.separator();
        self.show_sel_modify_controls(ui);
        ui.separator();
        ui.label(t!("ctx.lasso_hint"));
    }

    /// Inline Feather / Expand / Contract controls for all selection tool context bars.
    fn show_sel_modify_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(crate::t!("ui.modify"));
        ui.add(
            crate::ui::controls::Numeric::new(&mut self.sel_modify_radius)
                .range(1.0..=200.0)
                .speed(0.5)
                .suffix("px")
                .max_decimals(0),
        )
        .on_hover_text(crate::t!("ui.radius_in_pixels_for_feather_expand_contract"));
        if ui
            .button(crate::t!("liquify_mode.expand"))
            .on_hover_text(crate::t!("ui.grow_selection_by_radius"))
            .clicked()
        {
            self.pending_sel_modify = Some(SelectionModifyOp::Expand(
                self.sel_modify_radius.round() as i32,
            ));
        }
        if ui
            .button(crate::t!("liquify_mode.contract"))
            .on_hover_text(crate::t!("ui.shrink_selection_by_radius"))
            .clicked()
        {
            self.pending_sel_modify = Some(SelectionModifyOp::Contract(
                self.sel_modify_radius.round() as i32,
            ));
        }
        if ui
            .button(crate::t!("ui.feather"))
            .on_hover_text(crate::t!("ui.blur_soften_selection_edge_by_radius"))
            .clicked()
        {
            self.pending_sel_modify = Some(SelectionModifyOp::Feather(self.sel_modify_radius));
        }
    }

    /// Show perspective crop options
    fn show_perspective_crop_options(&mut self, ui: &mut egui::Ui) {
        if self.perspective_crop_state.active {
            ui.label(t!("ctx.perspective_crop_active"));
            if ui.button(t!("ctx.apply")).clicked() {
                // Set a flag ÔÇö actual cropping happens in handle_input
                // which has canvas_state access
            }
            if ui.button(t!("ctx.cancel")).clicked() {
                self.perspective_crop_state.active = false;
            }
        } else {
            ui.label(t!("ctx.perspective_crop_inactive"));
        }
    }

    fn show_clone_stamp_options(&mut self, ui: &mut egui::Ui, assets: &Assets) {
        ui.label(t!("ui.tip"));
        egui::ComboBox::from_id_salt("clone_tip")
            .selected_text(self.clone_stamp_state.tip.label())
            .show_ui(ui, |ui| {
                for tip in [CloneTip::Circle, CloneTip::Square, CloneTip::Oval, CloneTip::Diamond] {
                    ui.selectable_value(&mut self.clone_stamp_state.tip, tip, tip.label());
                }
            });
        ui.separator();
        self.show_size_widget(ui, "clone_size", assets);
        ui.separator();

        // Hardness
        ui.label(t!("ctx.hardness"));
        let mut hardness_pct = self.properties.hardness * 100.0;
        if ui
            .add(
                crate::ui::controls::Numeric::new(&mut hardness_pct)
                    .range(0.0..=100.0)
                    .speed(0.5)
                    .suffix("%"),
            )
            .changed()
        {
            self.properties.hardness = hardness_pct / 100.0;
        }
        ui.separator();

        // Source indicator
        if let Some(src) = self.clone_stamp_state.source {
            ui.label(
                t!("ctx.clone_stamp.source")
                    .replace("{0}", &format!("{:.0}", src.x))
                    .replace("{1}", &format!("{:.0}", src.y)),
            );
        } else {
            ui.label(t!("ctx.clone_stamp.set_source"));
        }
    }

    fn show_content_aware_options(&mut self, ui: &mut egui::Ui) {
        use crate::ops::inpaint::ContentAwareQuality;

        // Size
        ui.label(t!("ctx.size"));
        ui.add(
            crate::ui::controls::Numeric::new(&mut self.properties.size)
                .range(1.0..=256.0)
                .speed(0.5)
                .suffix("px"),
        );
        ui.separator();

        // Hardness
        ui.label(t!("ctx.hardness"));
        let mut hardness_pct = self.properties.hardness * 100.0;
        if ui
            .add(
                crate::ui::controls::Numeric::new(&mut hardness_pct)
                    .range(0.0..=100.0)
                    .speed(0.5)
                    .suffix("%"),
            )
            .changed()
        {
            self.properties.hardness = hardness_pct / 100.0;
        }
        ui.separator();

        // Quality dropdown
        ui.label(crate::t!("ui.quality"));
        let cur_q = self.content_aware_state.quality;
        egui::ComboBox::from_id_salt("ca_quality")
            .selected_text(crate::i18n::translate_english(cur_q.label()))
            .width(100.0)
            .show_ui(ui, |ui| {
                for &q in ContentAwareQuality::all() {
                    if ui
                        .selectable_label(q == cur_q, crate::i18n::translate_english(q.label()))
                        .clicked()
                    {
                        self.content_aware_state.quality = q;
                    }
                }
            });
        ui.separator();

        // Sample radius (Instant only)
        if cur_q == ContentAwareQuality::Instant {
            ui.label(t!("ctx.content_aware.sample"));
            ui.add(
                crate::ui::controls::Numeric::new(&mut self.content_aware_state.sample_radius)
                    .range(10.0..=150.0)
                    .speed(0.5)
                    .suffix("px"),
            );
            ui.separator();
        }

        // Patch size (Balanced / HQ only)
        if cur_q.is_async() {
            ui.label(crate::t!("ui.patch"));
            ui.add(
                crate::ui::controls::Numeric::new(&mut self.content_aware_state.patch_size)
                    .range(3_u32..=11_u32)
                    .speed(0.5)
                    .suffix("px"),
            );
            // Keep patch_size odd
            if self.content_aware_state.patch_size.is_multiple_of(2) {
                self.content_aware_state.patch_size += 1;
            }
            ui.separator();
        }

        if cur_q == ContentAwareQuality::Instant {
            ui.label(t!("ctx.content_aware.hint"));
        } else {
            ui.label(crate::t!("ui.paint_to_preview_then_release_to_run_inpaint"));
        }
    }

    /// Draw a custom tolerance slider with +/- buttons, wide track, and vertical handle.
    /// Returns `Some(new_value)` if changed, `None` otherwise.
    fn tolerance_slider(ui: &mut egui::Ui, id_salt: &str, value: f32, default: f32) -> Option<f32> {
        let mut next = value;
        ui.add(
            crate::ui::controls::Slider::new(&mut next, 0.0..=100.0)
                .double_click_reset_to(default)
                .id_salt(id_salt)
                .step_by(1.0)
                .suffix("%")
                .fixed_decimals(0)
                .steppers(true),
        )
        .on_hover_text(t!("ctx.tolerance_tooltip"))
        .changed()
        .then_some(next)
    }

    fn show_magic_wand_options(&mut self, ui: &mut egui::Ui) {
        ui.label(t!("ctx.tolerance"));
        if let Some(new_tolerance) =
            Self::tolerance_slider(ui, "mw_tol", self.magic_wand_state.tolerance, DEFAULT_WAND_TOLERANCE)
        {
            self.magic_wand_state.tolerance = new_tolerance;
            self.magic_wand_state.tolerance_changed_at = Some(Instant::now());
            self.magic_wand_state.preview_pending = true;
            // Instant re-threshold ÔÇö no debounce needed with distance-map approach
            ui.ctx().request_repaint();
        }

        ui.separator();

        let old_aa = self.magic_wand_state.anti_aliased;
        let aa_resp = ui.selectable_label(self.magic_wand_state.anti_aliased, t!("ctx.anti_alias"));
        if aa_resp.clicked() {
            self.magic_wand_state.anti_aliased = !self.magic_wand_state.anti_aliased;
        }
        aa_resp.on_hover_text(t!("ctx.anti_alias_tooltip"));
        if self.magic_wand_state.anti_aliased != old_aa {
            self.magic_wand_state.tolerance_changed_at = Some(Instant::now());
            self.magic_wand_state.preview_pending = true;
            ui.ctx().request_repaint();
        }

        ui.separator();

        ui.label(crate::t!("ui.compare"));
        let prev_distance_mode = self.magic_wand_state.distance_mode;
        egui::ComboBox::from_id_salt("ctx_magic_wand_distance_mode")
            .selected_text(crate::i18n::translate_english(
                self.magic_wand_state.distance_mode.label(),
            ))
            .width(120.0)
            .show_ui(ui, |ui| {
                for &mode in WandDistanceMode::all() {
                    if ui
                        .selectable_label(
                            mode == self.magic_wand_state.distance_mode,
                            crate::i18n::translate_english(mode.label()),
                        )
                        .clicked()
                    {
                        self.magic_wand_state.distance_mode = mode;
                    }
                }
            })
            .response.on_hover_text(crate::t!("ctx.wand_compare_help"));
        if self.magic_wand_state.distance_mode != prev_distance_mode {
            self.invalidate_wand_distance_maps(false);
            ui.ctx().request_repaint();
        }

        ui.separator();

        ui.label(crate::t!("ui.connectivity"));
        let prev_connectivity = self.magic_wand_state.connectivity;
        egui::ComboBox::from_id_salt("ctx_magic_wand_connectivity")
            .selected_text(crate::i18n::translate_english(
                self.magic_wand_state.connectivity.label(),
            ))
            .width(120.0)
            .show_ui(ui, |ui| {
                for &mode in FloodConnectivity::all() {
                    if ui
                        .selectable_label(
                            mode == self.magic_wand_state.connectivity,
                            crate::i18n::translate_english(mode.label()),
                        )
                        .clicked()
                    {
                        self.magic_wand_state.connectivity = mode;
                    }
                }
            });
        if self.magic_wand_state.connectivity != prev_connectivity {
            self.invalidate_wand_distance_maps(true);
            ui.ctx().request_repaint();
        }

        ui.separator();

        ui.label(t!("ctx.mode"));
        let current = self.selection_state.mode;
        egui::ComboBox::from_id_salt("ctx_magic_wand_mode")
            .selected_text(crate::i18n::translate_english(&current.label()))
            .width(90.0)
            .show_ui(ui, |ui| {
                for &mode in SelectionMode::all() {
                    if ui
                        .selectable_label(
                            mode == current,
                            crate::i18n::translate_english(&mode.label()),
                        )
                        .clicked()
                    {
                        self.selection_state.mode = mode;
                    }
                }
            });

        ui.separator();
        self.show_sel_modify_controls(ui);
    }

    fn show_fill_options(&mut self, ui: &mut egui::Ui) {
        ui.label(t!("ctx.tolerance"));
        if let Some(new_val) = Self::tolerance_slider(ui, "fill_tol", self.fill_state.tolerance, 5.0) {
            self.fill_state.tolerance = new_val;
            self.fill_state.tolerance_changed_at = Some(Instant::now());
            self.fill_state.recalc_pending = true;
            ui.ctx().request_repaint();
        }

        ui.separator();

        let old_aa = self.fill_state.anti_aliased;
        let aa_resp = ui.selectable_label(self.fill_state.anti_aliased, t!("ctx.anti_alias"));
        if aa_resp.clicked() {
            self.fill_state.anti_aliased = !self.fill_state.anti_aliased;
        }
        aa_resp.on_hover_text(t!("ctx.anti_alias_tooltip"));
        if self.fill_state.anti_aliased != old_aa {
            // Anti-alias setting changed, trigger preview refresh
            self.fill_state.tolerance_changed_at = Some(Instant::now());
            self.fill_state.recalc_pending = true;
            ui.ctx().request_repaint();
        }
    }

    pub fn show_properties_toolbar(&mut self, ui: &mut egui::Ui, assets: &Assets) {
        // Size
        self.show_size_widget(ui, "brush_size_presets", assets);

        ui.separator();

        // Hardness as percentage
        ui.label(t!("ctx.hardness"));
        let mut hardness_pct = (self.properties.hardness * 100.0).round();
        if ui
            .add(
                crate::ui::controls::Numeric::new(&mut hardness_pct)
                    .speed(1.0)
                    .range(0.0..=100.0)
                    .suffix("%"),
            )
            .on_hover_text(t!("ctx.hardness_brush_tooltip"))
            .changed()
        {
            self.properties.hardness = hardness_pct / 100.0;
        }

        ui.separator();

        // Blend Mode Dropdown (for brush painting)
        ui.label(t!("ctx.blend"));
        crate::ui::blend_mode::picker(
            ui,
            "tool_blend_mode",
            &mut self.properties.blending_mode,
            90.,
        );
    }
}

#[cfg(test)]
mod size_preset_tests {
    use super::*;
    #[test]
    fn large_size_presets_can_be_selected_from_the_real_popup() {
        let ctx = egui::Context::default();
        let mut assets = Assets::new();
        assets.init(&ctx);
        for preset in [256.0_f32, 512.] {
            let mut tools = ToolsPanel::default();
            let mut draw = |events| {
                ctx.run_ui(
                    egui::RawInput {
                        events,
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(800., 800.),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        egui::Popup::open_id(ui.ctx(), ui.make_persistent_id("size_test"));
                        tools.show_size_widget(ui, "size_test", &assets);
                    },
                )
            };
            let _ = draw(vec![]);
            let _ = draw(vec![]);
            let rect = ctx
                .data(|data| {
                    data.get_temp::<egui::Rect>(egui::Id::new((
                        "brush_size_preset",
                        preset.to_bits(),
                    )))
                })
                .unwrap();
            assert!(rect.intersects(ctx.content_rect()));
            let point = rect.center();
            let pointer = |pressed| egui::Event::PointerButton {
                pos: point,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            let _ = draw(vec![egui::Event::PointerMoved(point), pointer(true)]);
            let _ = draw(vec![pointer(false)]);
            assert_eq!(tools.properties.size, preset);
            assert_eq!(tools.pressure_size(), preset);
        }
    }
}
