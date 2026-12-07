//! Shared menu dismissal and row geometry.
pub fn config() -> egui::containers::menu::MenuConfig {
    egui::containers::menu::MenuConfig::new()
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .style(|style: &mut egui::Style| {
            egui::containers::menu::menu_style(style);
            style.spacing.item_spacing.y = 0.0;
        })
}

/// Tracks only this bar's root menus. A context menu or combo box cannot start hover navigation.
pub struct TopMenus {
    active_id: egui::Id,
    hovering_switches: bool,
}

impl TopMenus {
    pub fn new(ui: &egui::Ui) -> Self {
        let active_id = ui.id().with("open_root_menu");
        let previous = ui.ctx().data(|data| data.get_temp::<egui::Id>(active_id));
        Self {
            active_id,
            hovering_switches: previous.is_some_and(|id| egui::Popup::is_id_open(ui.ctx(), id))
                && !ui.input(|input| input.key_pressed(egui::Key::Escape)),
        }
    }

    pub fn button(
        &self,
        ui: &mut egui::Ui,
        title: impl Into<egui::WidgetText>,
        contents: impl FnOnce(&mut egui::Ui),
    ) -> egui::Response {
        let response = ui.button(title);
        let id = egui::Popup::default_response_id(&response);
        let menu_config = config();
        let mut popup = egui::Popup::menu(&response)
            .close_behavior(menu_config.close_behavior)
            .style(menu_config.style.clone())
            .info(egui::UiStackInfo::new(egui::UiKind::Menu).with_tag_value(
                egui::containers::menu::MenuConfig::MENU_CONFIG_TAG,
                menu_config,
            ));
        if self.hovering_switches
            && response.enabled()
            && !response.clicked()
            && !egui::Popup::is_id_open(ui.ctx(), id)
            && ui.input(|input| {
                !input.pointer.any_down()
                    && input.pointer.delta() != egui::Vec2::ZERO
                    && input
                        .pointer
                        .hover_pos()
                        .is_some_and(|pos| response.interact_rect.contains(pos))
            })
        {
            popup = popup.open_memory(Some(true.into()));
        }
        popup.show(|ui| scrollable(ui, contents));
        if egui::Popup::is_id_open(ui.ctx(), id) {
            ui.ctx()
                .data_mut(|data| data.insert_temp(self.active_id, id));
        }
        response
    }
}

pub fn context_menu(
    response: &egui::Response,
    contents: impl FnOnce(&mut egui::Ui),
) -> Option<egui::InnerResponse<()>> {
    egui::Popup::context_menu(response)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            scrollable(ui, contents);
        })
}

pub fn submenu(
    ui: &mut egui::Ui,
    title: impl Into<egui::WidgetText>,
    contents: impl FnOnce(&mut egui::Ui),
) {
    ui.menu_button(title, |ui| scrollable(ui, contents));
}

fn scrollable(ui: &mut egui::Ui, contents: impl FnOnce(&mut egui::Ui)) {
    let height = (ui.ctx().content_rect().height() * 0.8 - 28.0).max(40.0);
    let horizontal_margin = ui.spacing().scroll.content_margin.sum().x;
    let scroll = egui::ScrollArea::vertical()
        .id_salt("menu_scroll")
        .max_height(height)
        .auto_shrink([true, true])
        .show_viewport(ui, |ui, viewport| {
            // The scroll area rounds both edges independently. Do not feed that
            // scaled width back into the popup alignment on the next frame.
            ui.set_max_width((viewport.width() - horizontal_margin).max(0.0));
            contents(ui);
        });
    let max = (scroll.content_size.y - scroll.inner_rect.height()).max(0.0);
    if max > 0.5 {
        let mut state = scroll.state;
        let step = scroll.inner_rect.height() * 0.6;
        ui.horizontal(|ui| {
            if ui
                .add_enabled(state.offset.y > 0.5, egui::Button::new("▲"))
                .clicked()
            {
                state.offset.y = (state.offset.y - step).max(0.0);
            }
            if ui
                .add_enabled(state.offset.y < max - 0.5, egui::Button::new("▼"))
                .clicked()
            {
                state.offset.y = (state.offset.y + step).min(max);
            }
        });
        state.store(ui.ctx(), scroll.id);
    }
}

pub fn row_size(ui: &egui::Ui, width: f32, height: f32) -> egui::Vec2 {
    // A popup's sizing pass starts with a generous guessed area, not its content width.
    let width = if ui.is_sizing_pass() {
        width
    } else {
        width.max(ui.available_width())
    };
    egui::vec2(width, height.max(26.0))
}

#[cfg(test)]
mod tests {
    #[test]
    fn issue_267_short_menu_viewport_scrolls_to_later_items() {
        let ctx = egui::Context::default();
        let mut first_row_top = 0.0;
        let render = |events, top: &mut f32| {
            let _ = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(420.0, 240.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    super::scrollable(ui, |ui| {
                        for index in 0..35 {
                            let row = ui.label(format!("Menu item {index}"));
                            if index == 0 {
                                *top = row.rect.top();
                            }
                        }
                    });
                },
            );
        };
        render(vec![], &mut first_row_top);
        let start = first_row_top;
        render(
            vec![
                egui::Event::PointerMoved(egui::pos2(36.0, 75.0)),
                egui::Event::MouseWheel {
                    phase: egui::TouchPhase::Move,
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, -140.0),
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut first_row_top,
        );
        render(vec![], &mut first_row_top);
        assert!(first_row_top < start);
    }

    use super::*;
    use crate::config::{brushes::Assets, icons::Icon};

    #[test]
    fn issue_267_context_menu_stays_still_near_window_edges() {
        for (scale, x) in [(1.0, 600.0), (1.25, 396.3), (1.5, 385.0), (1.75, 380.0)] {
            let ctx = egui::Context::default();
            ctx.set_pixels_per_point(scale);
            let pos = egui::pos2(x, 260.0);
            let press = |pressed| egui::Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Secondary,
                modifiers: egui::Modifiers::NONE,
            };
            let frame = |events| {
                let mut row = None;
                let _ = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(640.0, 360.0),
                        )),
                        events,
                        ..Default::default()
                    },
                    |ui| {
                        let trigger = ui.interact(
                            ui.max_rect(),
                            egui::Id::new("layer"),
                            egui::Sense::click(),
                        );
                        context_menu(&trigger, |ui| {
                            let size = row_size(ui, 248.25, 26.0);
                            row = Some(ui.allocate_exact_size(size, egui::Sense::click()).0);
                            for index in 0..16 {
                                let _ = ui.button(format!("Action {index}"));
                            }
                        });
                    },
                );
                row
            };
            frame(vec![]);
            frame(vec![egui::Event::PointerMoved(pos), press(true)]);
            frame(vec![press(false)]);
            let left_edges: Vec<_> = (0..12)
                .map(|_| frame(vec![]).expect("popup is open").left())
                .collect();
            assert!(
                left_edges[5..]
                    .windows(2)
                    .all(|pair| (pair[0] - pair[1]).abs() < 0.01),
                "context menu oscillated at scale {scale}, x={x}: {left_edges:?}"
            );
        }
    }

    #[test]
    fn root_menus_switch_on_hover_only_when_this_bar_has_an_open_menu() {
        let ctx = egui::Context::default();
        let menus = ["File", "Canvas", "Help"];
        let frame = |events| {
            let mut positions = [egui::Pos2::ZERO; 3];
            let mut open = None;
            let _ = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(500.0, 300.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    egui::MenuBar::new().config(config()).ui(ui, |ui| {
                        let roots = TopMenus::new(ui);
                        for (index, label) in menus.into_iter().enumerate() {
                            let response = ui
                                .add_enabled_ui(index != 1, |ui| {
                                    roots.button(ui, label, |ui| {
                                        ui.label("Example entry");
                                        ui.menu_button("Nested menu", |ui| {
                                            ui.label("Child");
                                        });
                                    })
                                })
                                .inner;
                            positions[index] = response.rect.center();
                            if egui::Popup::is_id_open(
                                ui.ctx(),
                                egui::Popup::default_response_id(&response),
                            ) {
                                open = Some(label);
                            }
                        }
                    });
                },
            );
            (positions, open)
        };
        let ([file, disabled, help], _) = frame(Vec::new());
        let move_to = |pos| frame(vec![egui::Event::PointerMoved(pos)]).1;
        let press = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        };

        assert_eq!(move_to(help), None);
        let unrelated = egui::Id::new("different_popup");
        egui::Popup::open_id(&ctx, unrelated);
        assert_eq!(move_to(file), None);
        egui::Popup::close_id(&ctx, unrelated);
        frame(vec![press(file, true)]);
        assert_eq!(frame(vec![press(file, false)]).1, Some("File"));
        assert_eq!(move_to(disabled), Some("File"));
        assert_eq!(move_to(help), Some("Help"));
        assert_eq!(move_to(file), Some("File"));
        assert_eq!(frame(vec![]).1, Some("File"));
        let outside = egui::pos2(300., 200.);
        frame(vec![
            egui::Event::PointerMoved(outside),
            press(outside, true),
        ]);
        assert_eq!(frame(vec![press(outside, false)]).1, None);
        assert_eq!(move_to(help), None);
    }

    #[derive(Default)]
    struct Menu {
        button: Option<egui::Rect>,
        disabled: Option<egui::Rect>,
        action: Option<egui::Rect>,
        fired: usize,
        visible: bool,
    }
    fn frame(ctx: &egui::Context, menu: &mut Menu, events: Vec<egui::Event>) {
        menu.visible = false;
        let assets = Assets::new();
        let _ = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(900.0, 700.0),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                egui::MenuBar::new().config(config()).ui(ui, |ui| {
                    menu.button = Some(
                        ui.menu_button("File", |ui| {
                            menu.visible = true;
                            ui.set_min_width(220.0);
                            menu.disabled = Some(
                                assets
                                    .menu_item_enabled(ui, Icon::Brush, "Unavailable", false)
                                    .rect,
                            );
                            let response = assets.menu_item(ui, Icon::Brush, "Run action");
                            menu.action = Some(response.rect);
                            if response.clicked() {
                                menu.fired += 1;
                                ui.close();
                            }
                        })
                        .response
                        .rect,
                    );
                });
            },
        );
    }
    fn click(ctx: &egui::Context, menu: &mut Menu, pos: egui::Pos2) {
        frame(
            ctx,
            menu,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        frame(
            ctx,
            menu,
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        frame(ctx, menu, Vec::new());
    }
    #[test]
    fn disabled_entries_and_frame_margin_keep_menu_open_full_rows_activate_and_outside_closes() {
        for dark in [false, true] {
            let ctx = egui::Context::default();
            ctx.set_visuals(if dark {
                egui::Visuals::dark()
            } else {
                egui::Visuals::light()
            });
            let mut menu = Menu::default();
            frame(&ctx, &mut menu, Vec::new());
            let pos = menu.button.unwrap().center();
            click(&ctx, &mut menu, pos);
            assert!(menu.visible);
            let disabled = menu.disabled.unwrap();
            let action = menu.action.unwrap();
            assert!(disabled.height() >= 26.0);
            assert!(
                (disabled.bottom() - action.top()).abs() < 0.1,
                "unresponsive gap between rows"
            );
            assert!(action.width() >= 220.0);
            assert!(
                action.width() < 300.0,
                "menu expanded to the default popup area: {action:?}"
            );
            click(&ctx, &mut menu, disabled.center());
            assert!(menu.visible, "disabled item closed menu");
            click(
                &ctx,
                &mut menu,
                disabled.left_center() - egui::vec2(1.0, 0.0),
            );
            assert!(menu.visible, "inside frame margin closed menu");
            click(
                &ctx,
                &mut menu,
                action.right_center() - egui::vec2(2.0, 0.0),
            );
            assert_eq!(menu.fired, 1, "right side of full row did not activate");
            assert!(!menu.visible);
            let pos = menu.button.unwrap().center();
            click(&ctx, &mut menu, pos);
            click(&ctx, &mut menu, egui::pos2(800.0, 600.0));
            assert!(!menu.visible, "outside click did not dismiss menu");
        }
    }
}
