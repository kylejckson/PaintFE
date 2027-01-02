use super::*;
use crate::components::dialogs::SaveAction;

fn app() -> PaintFEApp {
    crate::i18n::init();
    let cc = eframe::CreationContext::_new_kittest(egui::Context::default());
    let mut app = PaintFEApp::new(&cc, Vec::new(), mpsc::channel().1);
    app.projects = vec![Project::new_untitled(1, 4, 4)];
    app.active_project_index = 0;
    app
}

fn action(path: PathBuf, format: SaveFormat) -> SaveAction {
    SaveAction {
        path,
        options: crate::io::export::ExportOptions {
            format,
            ..Default::default()
        },
    }
}

#[test]
fn quick_save_preserves_hidden_rgb_in_lossless_raster_files() {
    use crate::canvas::CHUNK_SIZE;
    use image::{Rgba, RgbaImage};

    let mut app = app();
    let root = directory();
    let input = root.join("source.png");
    let mut source = RgbaImage::new(2 * CHUNK_SIZE + 1, 1);
    source.put_pixel(0, 0, Rgba([12, 34, 56, 128]));
    source.put_pixel(1, 0, Rgba([220, 35, 25, 0]));
    source.put_pixel(2, 0, Rgba([80, 60, 40, 0]));
    source.put_pixel(CHUNK_SIZE, 0, Rgba([25, 35, 220, 0]));
    source.save(&input).unwrap();
    let mut state = crate::io::load_image_sync(&input).unwrap();

    // Export current pixels, including an explicit clear of imported hidden RGB.
    let clear = Rgba([0; 4]);
    state.layers[0].pixels.put_pixel(2, 0, clear);
    source.put_pixel(2, 0, clear);
    assert!(state.layers[0].pixels.get_chunk(2, 0).is_none());
    app.projects[0].canvas_state = state;

    for format in [SaveFormat::Png, SaveFormat::Webp] {
        let path = root.join(format!("export.{}", format.extension()));
        app.projects[0].file_handler.current_path = Some(path.clone());
        app.projects[0].file_handler.last_export_options.format = format;
        app.handle_save(0.0);
        wait(&mut app, &egui::Context::default());
        let decoded = image::open(path).unwrap().to_rgba8();
        assert_eq!(decoded.dimensions(), source.dimensions());
        for (x, y, expected) in source.enumerate_pixels() {
            assert_eq!(decoded.get_pixel(x, y), expected, "{format:?} ({x}, {y})");
        }
    }

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn single_raster_save_uses_compositing_when_needed() {
    use crate::io::export::{ExportOptions, png};
    use image::Rgba;

    fn exported_pixel(state: &CanvasState, options: ExportOptions) -> Rgba<u8> {
        let crate::io::PreparedExportImage::Rgba8(image) =
            crate::io::prepare_raster_save(state, options)
        else {
            panic!("expected 8-bit RGBA");
        };
        *image.get_pixel(0, 0)
    }

    let mut state = CanvasState::new(1, 1);
    let png = ExportOptions::default();
    let hidden_red = Rgba([220, 35, 25, 0]);
    state.layers[0].pixels.put_pixel(0, 0, hidden_red);
    for options in [
        ExportOptions {
            format: SaveFormat::Jpeg,
            ..png
        },
        ExportOptions {
            format: SaveFormat::Webp,
            webp_lossless: false,
            ..png
        },
        ExportOptions {
            png: png::PngOptions {
                mode: png::Mode::Rgb,
                ..png.png
            },
            ..png
        },
    ] {
        assert_eq!(exported_pixel(&state, options), Rgba([0; 4]));
    }

    let red = Rgba([220, 35, 25, 255]);
    state.layers[0].pixels.put_pixel(0, 0, red);
    state.layers[0].opacity = 0.5;
    assert_eq!(exported_pixel(&state, png), Rgba([220, 35, 25, 127]));

    state.layers[0].opacity = 1.0;
    state.layers[0].visible = false;
    assert_eq!(exported_pixel(&state, png), Rgba([0; 4]));

    state.layers[0].visible = true;
    state.layers[0].mask = Some(TiledImage::new_filled(1, 1, Rgba([0, 0, 0, 255])));
    assert_eq!(exported_pixel(&state, png), Rgba([0; 4]));

    state.layers[0].mask = None;
    let blue = Rgba([25, 35, 220, 255]);
    state.preview_layer = Some(TiledImage::new_filled(1, 1, blue));
    assert_eq!(exported_pixel(&state, png), blue);

    state.preview_layer = None;
    state.layers.push(Layer::new("Blue".into(), 1, 1, blue));
    assert_eq!(exported_pixel(&state, png), blue);
}

#[test]
fn png_colour_alpha_and_palette_losses_use_the_same_options_as_the_save_job() {
    let mut app = app();
    app.projects[0].canvas_state.layers[0]
        .pixels
        .put_pixel(0, 0, image::Rgba([40, 120, 220, 127]));
    app.projects[0].canvas_state.mark_dirty(None);
    let mut png = action(directory().join("output.png"), SaveFormat::Png);
    assert!(app.projects[0].save_losses(&png).is_empty());
    png.png.mode = crate::io::export::png::Mode::Gray;
    let losses = app.projects[0].save_losses(&png);
    assert!(losses.contains(&crate::t!("export.loss_color")));
    assert!(losses.contains(&crate::t!("save.loss_alpha")));
    png.png.mode = crate::io::export::png::Mode::Indexed;
    assert!(
        app.projects[0]
            .save_losses(&png)
            .contains(&crate::t!("export.loss_palette"))
    );
}

#[test]
fn export_that_drops_dpi_keeps_resolution_aware_save_target() {
    let mut app = app();
    let root = directory();
    let original = root.join("original.png");
    let copy = root.join("copy.bmp");
    let project = &mut app.projects[0];
    project.file_handler.current_path = Some(original.clone());
    project.file_handler.last_export_options.format = SaveFormat::Png;
    project.canvas_state.resolution = crate::io::resolution::Resolution::from_dpi(300.0, 300.0);
    project.mark_dirty();
    let id = project.id;
    app.request_save(
        PendingSave {
            project_id: id,
            action: action(copy.clone(), SaveFormat::Bmp),
            update_path: true,
        },
        0.0,
    );
    assert!(
        app.save_warning
            .as_ref()
            .unwrap()
            .losses
            .contains(&crate::t!("resolution.save_loss"))
    );
    assert!(!copy.exists());
    app.resolve_save_warning(1, 0.0);
    wait(&mut app, &egui::Context::default());
    assert!(copy.exists());
    assert!(app.projects[0].is_dirty);
    assert_eq!(
        app.projects[0].file_handler.current_path.as_ref(),
        Some(&original)
    );
}

#[test]
fn gif_zero_threshold_warns_before_discarding_binary_transparency() {
    let mut app = app();
    app.projects[0].canvas_state.layers[0]
        .pixels
        .put_pixel(0, 0, image::Rgba([40, 120, 220, 0]));
    app.projects[0].canvas_state.mark_dirty(None);
    let mut gif = action(directory().join("output.gif"), SaveFormat::Gif);
    assert!(
        !app.projects[0]
            .save_losses(&gif)
            .contains(&crate::t!("save.loss_alpha"))
    );
    gif.gif_alpha_threshold = 0;
    assert!(
        app.projects[0]
            .save_losses(&gif)
            .contains(&crate::t!("save.loss_alpha"))
    );
    gif.gif_alpha_threshold = 128;
    assert!(
        !app.projects[0]
            .save_losses(&gif)
            .contains(&crate::t!("save.loss_alpha"))
    );
}

fn layered(app: &mut PaintFEApp) {
    let layer = Layer::new("Second".into(), 4, 4, image::Rgba([200, 50, 20, 255]));
    app.projects[0].canvas_state.layers.push(layer);
    app.projects[0].mark_dirty();
}

fn directory() -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target/save-safety-tests")
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn wait(app: &mut PaintFEApp, ctx: &egui::Context) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !app.save_jobs.is_empty() {
        assert!(std::time::Instant::now() < deadline, "Save timed out");
        app.update_runtime_lifecycle_async(ctx);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn quick_save_warns_before_touching_original_and_cancel_preserves_it() {
    let mut app = app();
    layered(&mut app);
    let path = directory().join("source.png");
    std::fs::write(&path, b"original").unwrap();
    app.projects[0].file_handler.current_path = Some(path.clone());
    app.handle_save(0.0);
    assert!(app.save_warning.is_some());
    assert!(app.save_jobs.is_empty());
    assert_eq!(std::fs::read(&path).unwrap(), b"original");
    app.resolve_save_warning(2, 0.0);
    assert!(app.projects[0].is_dirty);
    assert!(app.save_warning.is_none());
    assert_eq!(std::fs::read(path).unwrap(), b"original");
}

#[test]
fn save_as_uses_the_same_loss_check() {
    let mut app = app();
    layered(&mut app);
    let path = directory().join("export.png");
    let request = PendingSave {
        project_id: app.projects[0].id,
        action: action(path.clone(), SaveFormat::Png),
        update_path: true,
    };
    app.request_save(request, 0.0);
    assert!(app.save_warning.is_some());
    assert!(!path.exists());
}

#[test]
fn project_is_recommended_for_layered_save_as_and_warning_choice() {
    let mut app = app();
    layered(&mut app);
    app.open_save_as_for_project(0);
    assert_eq!(app.save_file_dialog.format(), SaveFormat::Pfe);
    app.save_file_dialog.open = false;
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(directory().join("image.png"), SaveFormat::Png),
            update_path: true,
        },
        0.0,
    );
    app.resolve_save_warning(0, 0.0);
    assert!(app.save_file_dialog.open);
    assert_eq!(app.save_file_dialog.format(), SaveFormat::Pfe);
    assert!(app.save_jobs.is_empty());
}

#[test]
fn pfe_save_keeps_layers_and_clears_dirty_only_after_completion() {
    let mut app = app();
    layered(&mut app);
    app.projects[0].canvas_state.layers[1].ensure_mask();
    app.projects[0].canvas_state.layers[1]
        .mask
        .as_mut()
        .unwrap()
        .put_pixel(0, 0, image::Rgba([0, 0, 0, 128]));
    let mut text = Layer::new_text("Editable text".into(), 4, 4);
    if let crate::canvas::LayerContent::Text(data) = &mut text.content {
        data.blocks[0].runs[0].text = "Still editable".into();
        data.mark_dirty();
    }
    app.projects[0].canvas_state.layers.push(text);
    let ctx = egui::Context::default();
    let path = directory().join("layers.pfe");
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(path.clone(), SaveFormat::Pfe),
            update_path: true,
        },
        0.0,
    );
    assert!(app.projects[0].is_dirty);
    assert!(app.save_warning.is_none());
    wait(&mut app, &ctx);
    assert!(!app.projects[0].is_dirty);
    let reopened = crate::io::load_pfe(&path).unwrap();
    assert_eq!(reopened.layers.len(), 3);
    assert_eq!(
        reopened.layers[1].mask.as_ref().unwrap().get_pixel(0, 0)[3],
        128
    );
    let crate::canvas::LayerContent::Text(text) = &reopened.layers[2].content else {
        panic!("Text was flattened");
    };
    assert_eq!(text.flat_text(), "Still editable");
    assert_eq!(
        app.projects[0].file_handler.current_path.as_ref(),
        Some(&path)
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn psd_save_as_preserves_layers_and_supports_quick_save() {
    let mut app = app();
    layered(&mut app);
    let layer = &mut app.projects[0].canvas_state.layers[1];
    layer.name = "Ink 🖌 層".into();
    layer.blend_mode = BlendMode::Multiply;
    layer.opacity = 128.0 / 255.0;
    layer.visible = false;
    layer.ensure_mask();
    layer
        .mask
        .as_mut()
        .unwrap()
        .put_pixel(0, 0, image::Rgba([0, 0, 0, 128]));
    layer.mask_enabled = false;
    let ctx = egui::Context::default();
    let path = directory().join("layers.psd");
    app.save_file_dialog.set_from_path(&path);
    assert_eq!(app.save_file_dialog.format(), SaveFormat::Psd);
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(path.clone(), SaveFormat::Psd),
            update_path: true,
        },
        0.0,
    );
    assert!(app.save_warning.is_none());
    wait(&mut app, &ctx);
    assert!(!app.projects[0].is_dirty);
    assert_eq!(
        app.projects[0].file_handler.current_path.as_ref(),
        Some(&path)
    );
    let import = crate::io::psd::load(&path).unwrap();
    assert!(import.fallback.is_none());
    assert_eq!(import.canvas.layers.len(), 2);
    let layer = &import.canvas.layers[1];
    assert_eq!(layer.name, "Ink 🖌 層");
    assert_eq!(layer.blend_mode, BlendMode::Multiply);
    assert_eq!(layer.opacity, 128.0 / 255.0);
    assert!(!layer.visible);
    assert!(!layer.mask_enabled);
    assert_eq!(layer.mask.as_ref().unwrap().get_pixel(0, 0)[3], 128);

    app.projects[0].canvas_state.layers[1]
        .pixels
        .put_pixel(2, 2, image::Rgba([1, 2, 3, 4]));
    app.projects[0].mark_dirty();
    app.handle_save(0.0);
    assert!(app.save_warning.is_none());
    wait(&mut app, &ctx);
    assert!(!app.projects[0].is_dirty);
    let reopened = crate::io::psd::load(&path).unwrap();
    assert_eq!(
        *reopened.canvas.layers[1].pixels.get_pixel(2, 2),
        image::Rgba([1, 2, 3, 4])
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn lossy_psd_export_warns_and_keeps_the_editable_save_target() {
    let mut app = app();
    layered(&mut app);
    let root = directory();
    let project_path = root.join("original.pfe");
    let output = root.join("flattened.psd");
    let project = &mut app.projects[0];
    project.file_handler.current_path = Some(project_path.clone());
    project.file_handler.last_export_options.format = SaveFormat::Pfe;
    project.canvas_state.layers[1].blend_mode = BlendMode::Overwrite;
    let expected = project.canvas_state.composite_committed();

    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(output.clone(), SaveFormat::Psd),
            update_path: true,
        },
        0.0,
    );
    assert!(app.save_warning.is_some());
    assert!(!output.exists());
    app.resolve_save_warning(1, 0.0);
    wait(&mut app, &egui::Context::default());
    assert_eq!(
        app.projects[0].file_handler.current_path.as_ref(),
        Some(&project_path)
    );
    assert!(app.projects[0].is_dirty);
    let import = crate::io::psd::load(&output).unwrap();
    assert_eq!(import.canvas.layers.len(), 1);
    assert_eq!(import.canvas.composite(), expected);
}

#[test]
fn flattening_writes_image_but_keeps_editable_document_dirty_and_intact() {
    let mut app = app();
    layered(&mut app);
    let ctx = egui::Context::default();
    let path = directory().join("flat.png");
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(path.clone(), SaveFormat::Png),
            update_path: true,
        },
        0.0,
    );
    app.resolve_save_warning(1, 0.0);
    wait(&mut app, &ctx);
    assert!(image::open(path).is_ok());
    assert_eq!(app.projects[0].canvas_state.layers.len(), 2);
    assert!(app.projects[0].is_dirty);
}

#[test]
fn image_export_does_not_replace_existing_pfe_save_target() {
    let mut app = app();
    layered(&mut app);
    let ctx = egui::Context::default();
    let directory = directory();
    let project = directory.join("project.pfe");
    app.projects[0].file_handler.current_path = Some(project.clone());
    app.projects[0].file_handler.last_export_options.format = SaveFormat::Pfe;
    app.projects[0].path = Some(project.clone());
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(directory.join("flat.png"), SaveFormat::Png),
            update_path: true,
        },
        0.0,
    );
    app.resolve_save_warning(1, 0.0);
    wait(&mut app, &ctx);
    assert_eq!(
        app.projects[0].file_handler.current_path.as_ref(),
        Some(&project)
    );
    assert_eq!(
        app.projects[0].file_handler.last_export_options.format,
        SaveFormat::Pfe
    );
    assert!(app.projects[0].is_dirty);
}

#[test]
fn newer_edits_stay_dirty_after_successful_background_save() {
    let mut app = app();
    app.projects[0].mark_dirty();
    let ctx = egui::Context::default();
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(directory().join("saved.pfe"), SaveFormat::Pfe),
            update_path: true,
        },
        0.0,
    );
    app.projects[0].mark_dirty();
    wait(&mut app, &ctx);
    assert!(app.projects[0].is_dirty);
}

#[test]
fn background_save_tracks_document_identity_across_tab_reordering() {
    let mut app = app();
    app.projects[0].mark_dirty();
    let id = app.projects[0].id;
    let path = directory().join("correct.pfe");
    let ctx = egui::Context::default();
    app.request_save(
        PendingSave {
            project_id: id,
            action: action(path.clone(), SaveFormat::Pfe),
            update_path: true,
        },
        0.0,
    );
    let mut other = Project::new_untitled(2, 4, 4);
    other.mark_dirty();
    app.projects.insert(0, other);
    wait(&mut app, &ctx);
    assert!(app.projects[0].is_dirty);
    assert!(app.projects[0].path.is_none());
    assert_eq!(app.projects[1].id, id);
    assert_eq!(app.projects[1].path.as_ref(), Some(&path));
    assert!(!app.projects[1].is_dirty);
}

#[test]
fn failed_save_keeps_document_open_dirty_and_exit_cancelled() {
    let mut app = app();
    app.projects[0].mark_dirty();
    let ctx = egui::Context::default();
    app.projects[0].file_handler.current_path = Some(directory().join("missing/target.pfe"));
    app.projects[0].file_handler.last_export_options.format = SaveFormat::Pfe;
    app.begin_save_sequence(vec![app.projects[0].id], true, false);
    app.advance_save_sequence(&ctx);
    wait(&mut app, &ctx);
    assert!(app.save_sequence.is_none());
    assert!(!app.force_exit);
    assert!(app.filter_error.is_some());
    assert!(app.projects[0].is_dirty);
}

#[test]
fn close_waits_for_save_then_removes_only_the_saved_document() {
    let mut app = app();
    app.projects[0].mark_dirty();
    let ctx = egui::Context::default();
    app.projects[0].file_handler.current_path = Some(directory().join("close.pfe"));
    app.projects[0].file_handler.last_export_options.format = SaveFormat::Pfe;
    app.begin_save_sequence(vec![app.projects[0].id], false, true);
    app.advance_save_sequence(&ctx);
    assert_eq!(app.projects.len(), 1);
    assert!(!app.save_jobs.is_empty());
    wait(&mut app, &ctx);
    assert!(app.projects.is_empty());
}

#[test]
fn exit_waits_for_every_write_and_checks_all_documents() {
    let mut app = app();
    let ctx = egui::Context::default();
    let root = directory();
    app.projects.push(Project::new_untitled(2, 4, 4));
    for (i, p) in app.projects.iter_mut().enumerate() {
        p.mark_dirty();
        p.file_handler.current_path = Some(root.join(format!("{i}.pfe")));
        p.file_handler.last_export_options.format = SaveFormat::Pfe;
    }
    app.begin_save_sequence(app.projects.iter().map(|p| p.id).collect(), true, false);
    for _ in 0..2 {
        app.advance_save_sequence(&ctx);
        assert!(!app.force_exit);
        wait(&mut app, &ctx);
    }
    assert!(!app.force_exit);
    app.advance_save_sequence(&ctx);
    assert!(app.force_exit);
    assert!(root.join("0.pfe").exists());
    assert!(root.join("1.pfe").exists());
}

#[test]
fn exit_flattening_requires_confirmation_and_success_before_closing() {
    let mut app = app();
    layered(&mut app);
    let ctx = egui::Context::default();
    app.projects[0].file_handler.current_path = Some(directory().join("flat.png"));
    app.begin_save_sequence(vec![app.projects[0].id], true, false);
    app.advance_save_sequence(&ctx);
    assert!(app.save_warning.is_some());
    assert!(!app.force_exit);
    assert!(app.save_jobs.is_empty());
    app.resolve_save_warning(1, 0.0);
    assert!(!app.force_exit);
    wait(&mut app, &ctx);
    assert!(app.projects[0].is_dirty);
    app.advance_save_sequence(&ctx);
    assert!(app.force_exit);
}

#[test]
fn save_all_cancellation_does_not_save_later_documents() {
    let mut app = app();
    layered(&mut app);
    let ctx = egui::Context::default();
    app.projects[0].file_handler.current_path = Some(directory().join("first.png"));
    let mut second = Project::new_untitled(2, 4, 4);
    second.mark_dirty();
    app.projects.push(second);
    app.handle_save_all(0.0);
    app.advance_save_sequence(&ctx);
    assert!(app.save_warning.is_some());
    app.resolve_save_warning(2, 0.0);
    app.advance_save_sequence(&ctx);
    assert!(app.save_sequence.is_none());
    assert!(!app.save_file_dialog.open);
}

#[test]
fn save_all_includes_clean_untitled_but_skips_clean_saved_documents() {
    let mut app = app();
    let ctx = egui::Context::default();
    assert!(!app.projects[0].is_dirty);
    let id = app.projects[0].id;
    let mut saved = Project::new_untitled(2, 4, 4);
    saved.path = Some(directory().join("unchanged.png"));
    assert!(!saved.needs_save());
    app.projects.push(saved);
    app.handle_save_all(0.0);
    assert_eq!(app.save_sequence.as_ref().unwrap().remaining.len(), 1);
    app.advance_save_sequence(&ctx);
    assert_eq!(app.save_sequence.as_ref().unwrap().waiting, Some(id));
    assert!(app.save_file_dialog.open);
    assert!(!app.projects[0].is_dirty);
}

#[test]
fn same_document_cannot_start_two_overlapping_writes() {
    let mut app = app();
    app.projects[0].mark_dirty();
    let ctx = egui::Context::default();
    app.projects[0].file_handler.current_path = Some(directory().join("same.png"));
    app.handle_save(0.0);
    app.handle_save(0.0);
    assert_eq!(app.save_jobs.len(), 1);
    assert_eq!(app.pending_io_ops, 1);
    wait(&mut app, &ctx);
}

#[test]
fn single_layer_masks_and_opacity_are_editable_information_too() {
    let mut app = app();
    let save = action(PathBuf::from("image.png"), SaveFormat::Png);
    assert!(app.projects[0].save_losses(&save).is_empty());
    app.projects[0].canvas_state.layers[0].ensure_mask();
    assert!(!app.projects[0].save_losses(&save).is_empty());
    app.projects[0].canvas_state.layers[0].mask = None;
    app.projects[0].canvas_state.layers[0].opacity = 0.5;
    assert!(!app.projects[0].save_losses(&save).is_empty());
}

#[test]
fn jpeg_alpha_and_animation_losses_are_detected() {
    let mut app = app();
    app.projects[0].canvas_state.layers[0].pixels = TiledImage::new(4, 4);
    app.projects[0].canvas_state.mark_dirty(None);
    assert!(
        !app.projects[0]
            .save_losses(&action(PathBuf::from("alpha.jpg"), SaveFormat::Jpeg))
            .is_empty()
    );
    app.projects[0].was_animated = true;
    assert!(
        !app.projects[0]
            .save_losses(&action(PathBuf::from("still.png"), SaveFormat::Png))
            .is_empty()
    );
}

#[test]
fn atomic_write_failure_preserves_destination_and_removes_temporary_file() {
    let root = directory();
    let destination = root.join("destination.pfe");
    std::fs::create_dir(&destination).unwrap();
    std::fs::write(destination.join("original"), b"keep").unwrap();
    let app = app();
    let result = write_save_atomically(
        &action(destination.clone(), SaveFormat::Pfe),
        SavePayload::Project(crate::io::build_pfe(&app.projects[0].canvas_state)),
    );
    assert!(result.is_err());
    assert_eq!(
        std::fs::read(destination.join("original")).unwrap(),
        b"keep"
    );
    assert_eq!(std::fs::read_dir(root).unwrap().count(), 1);
}

#[test]
fn failed_encoding_does_not_truncate_an_existing_image() {
    let path = directory().join("original.png");
    std::fs::write(&path, b"original bytes").unwrap();
    let result = write_save_atomically(
        &action(path.clone(), SaveFormat::Bmp),
        SavePayload::Frames(vec![], vec![], None),
    );
    assert!(result.is_err());
    assert_eq!(std::fs::read(path).unwrap(), b"original bytes");
}

#[test]
fn single_editable_text_layer_requires_project_save() {
    let mut app = app();
    app.projects[0].canvas_state.layers[0] = Layer::new_text("Text".into(), 4, 4);
    assert!(
        !app.projects[0]
            .save_losses(&action(PathBuf::from("text.png"), SaveFormat::Png))
            .is_empty()
    );
    assert!(
        app.projects[0]
            .save_losses(&action(PathBuf::from("text.pfe"), SaveFormat::Pfe))
            .is_empty()
    );
}

#[test]
fn high_depth_warns_for_eight_bit_export_but_not_sixteen_bit_png() {
    let mut app = app();
    let state = &mut app.projects[0].canvas_state;
    state.layers[0].deep_pixels = Some(crate::experimental::DeepRgbaBuffer::U16(vec![
        32000;
        4 * 4 * 4
    ]));
    state.layers[0].pixel_format = crate::canvas::PixelFormat::RgbaU16;
    assert!(
        app.projects[0]
            .save_losses(&action(PathBuf::from("deep.png"), SaveFormat::Png))
            .is_empty()
    );
    assert!(
        !app.projects[0]
            .save_losses(&action(PathBuf::from("deep.webp"), SaveFormat::Webp))
            .is_empty()
    );
}

#[test]
fn png_loss_warnings_detect_sub_eight_bit_colour_and_alpha_changes() {
    let mut app = app();
    let layer = &mut app.projects[0].canvas_state.layers[0];
    layer.deep_pixels = Some(crate::experimental::DeepRgbaBuffer::U16(
        [32000, 32001, 32000, 65534].repeat(16),
    ));
    layer.pixel_format = crate::canvas::PixelFormat::RgbaU16;
    layer.pixels = crate::canvas::TiledImage::from_rgba_image(
        &layer.deep_pixels.as_ref().unwrap().to_rgba8(4, 4).unwrap(),
    );
    let mut png = action(PathBuf::from("deep.png"), SaveFormat::Png);
    png.png.mode = crate::io::export::png::Mode::Rgb;
    assert!(
        app.projects[0]
            .save_losses(&png)
            .contains(&crate::t!("save.loss_alpha"))
    );
    png.png.mode = crate::io::export::png::Mode::GrayAlpha;
    assert!(
        app.projects[0]
            .save_losses(&png)
            .contains(&crate::t!("export.loss_color"))
    );
    png.png.mode = crate::io::export::png::Mode::Automatic;
    png.png.depth = crate::io::export::png::Depth::Eight;
    assert!(
        app.projects[0]
            .save_losses(&png)
            .contains(&crate::t!("save.loss_depth"))
    );
}

#[test]
fn warning_escape_cancels_and_enter_defaults_to_project_in_both_themes() {
    for mode in [
        crate::theme::ThemeMode::Light,
        crate::theme::ThemeMode::Dark,
    ] {
        let mut app = app();
        layered(&mut app);
        let ctx = egui::Context::default();
        app.theme.mode = mode;
        app.theme.apply(&ctx);
        app.request_save(
            PendingSave {
                project_id: app.projects[0].id,
                action: action(directory().join("image.png"), SaveFormat::Png),
                update_path: true,
            },
            0.0,
        );
        let frame = |app: &mut PaintFEApp, key: Option<egui::Key>| {
            let events = key
                .map(|key| {
                    vec![egui::Event::Key {
                        key,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    }]
                })
                .unwrap_or_default();
            let _ = ctx.run_ui(
                egui::RawInput {
                    events,
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1000.0, 800.0),
                    )),
                    ..Default::default()
                },
                |_| app.show_save_warning(&ctx),
            );
        };
        frame(&mut app, None);
        frame(&mut app, Some(egui::Key::Escape));
        assert!(app.save_warning.is_none());
        assert!(app.save_jobs.is_empty());
        app.request_save(
            PendingSave {
                project_id: app.projects[0].id,
                action: action(directory().join("image.png"), SaveFormat::Png),
                update_path: true,
            },
            0.0,
        );
        frame(&mut app, None);
        frame(&mut app, Some(egui::Key::Enter));
        assert!(app.save_file_dialog.open);
        assert_eq!(app.save_file_dialog.format(), SaveFormat::Pfe);
        assert!(app.save_jobs.is_empty());
    }
}

#[test]
fn close_and_exit_are_cancelled_if_document_changes_during_the_write() {
    for exit in [false, true] {
        let mut app = app();
        app.projects[0].mark_dirty();
        let ctx = egui::Context::default();
        app.projects[0].file_handler.current_path = Some(directory().join("before-edit.pfe"));
        app.projects[0].file_handler.last_export_options.format = SaveFormat::Pfe;
        app.begin_save_sequence(vec![app.projects[0].id], exit, !exit);
        app.advance_save_sequence(&ctx);
        app.projects[0].mark_dirty();
        wait(&mut app, &ctx);
        assert_eq!(app.projects.len(), 1);
        assert!(app.projects[0].is_dirty);
        assert!(!app.force_exit);
        assert!(app.save_sequence.is_none());
        assert!(app.filter_error.is_some());
    }
}

#[test]
fn warning_tab_and_enter_can_explicitly_choose_image_export() {
    let mut app = app();
    layered(&mut app);
    let ctx = egui::Context::default();
    let path = directory().join("keyboard.png");
    app.request_save(
        PendingSave {
            project_id: app.projects[0].id,
            action: action(path.clone(), SaveFormat::Png),
            update_path: true,
        },
        0.0,
    );
    for key in [
        None,
        None,
        Some(egui::Key::Tab),
        None,
        Some(egui::Key::Enter),
    ] {
        let events = key
            .map(|key| {
                vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }]
            })
            .unwrap_or_default();
        let _ = ctx.run_ui(
            egui::RawInput {
                events,
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1000.0, 800.0),
                )),
                ..Default::default()
            },
            |_| app.show_save_warning(&ctx),
        );
    }
    assert!(app.save_warning.is_none());
    assert!(!app.save_file_dialog.open);
    assert_eq!(app.save_jobs.len(), 1);
    wait(&mut app, &ctx);
    assert!(path.exists());
}

#[test]
fn native_close_waits_for_inflight_write_even_when_exit_confirmation_is_disabled() {
    let mut app = app();
    let ctx = egui::Context::default();
    app.settings.confirm_on_exit = false;
    app.projects[0].mark_dirty();
    let id = app.projects[0].id;
    app.save_jobs.insert(
        id,
        SaveJob {
            request: PendingSave {
                project_id: id,
                action: action(PathBuf::from("pending.png"), SaveFormat::Png),
                update_path: false,
            },
            revision: app.projects[0].save_revision(),
            editable_loss: false,
        },
    );
    let mut input = egui::RawInput::default();
    input
        .viewports
        .get_mut(&egui::ViewportId::ROOT)
        .unwrap()
        .events
        .push(egui::ViewportEvent::Close);
    let output = ctx.run_ui(input, |_| app.update_runtime_lifecycle_async(&ctx));
    assert!(
        output.viewport_output[&egui::ViewportId::ROOT]
            .commands
            .iter()
            .any(|cmd| matches!(cmd, egui::ViewportCommand::CancelClose))
    );
    assert!(!app.force_exit);
    assert!(app.pending_exit);
}

#[test]
fn issue_206_image_save_warns_about_guides_but_project_save_preserves_them() {
    let mut app = app();
    let p = &mut app.projects[0];
    p.canvas_state
        .guides
        .add(crate::canvas::guides::Axis::Horizontal, 2.0, 4, 4);
    let before = p.canvas_state.composite();
    assert!(
        p.save_losses(&action(PathBuf::from("guide.png"), SaveFormat::Png))
            .contains(&crate::t!("guides.save_loss"))
    );
    assert!(
        p.save_losses(&action(PathBuf::from("guide.pfe"), SaveFormat::Pfe))
            .is_empty()
    );
    assert_eq!(p.canvas_state.composite(), before);
    assert!(matches!(
        crate::io::build_pfe(&p.canvas_state),
        crate::io::PfeData::V5(_)
    ));
}

#[test]
fn issue_206_quick_save_and_save_as_include_pending_line_pixels() {
    let (mut app, _) = super::issue_tests::issue_206_line_fixture();
    let ctx = egui::Context::default();
    let path = directory().join("line.png");
    app.projects[0].file_handler.current_path = Some(path.clone());
    app.handle_save(0.0);
    wait(&mut app, &ctx);
    assert_eq!(
        image::open(&path).unwrap().to_rgba8().get_pixel(3, 3)[0],
        255
    );
    assert_eq!(app.projects[0].history.undo_count(), 1);
    assert!(app.save_warning.is_none());
    let (mut app, _) = super::issue_tests::issue_206_line_fixture();
    app.open_save_as_for_project(0);
    assert_eq!(
        app.projects[0].canvas_state.layers[0]
            .pixels
            .get_pixel(3, 3)[0],
        255
    );
    assert_eq!(app.projects[0].history.undo_count(), 1);
    assert!(app.save_file_dialog.open);
}

#[test]
fn oversized_webp_is_recoverable_and_does_not_replace_or_leave_temporary_files() {
    let directory = directory();
    let path = directory.join("original.webp");
    std::fs::write(&path, b"original").unwrap();
    let image = image::RgbaImage::new(16384, 1);
    for lossless in [true, false] {
        let mut request = action(path.clone(), SaveFormat::Webp);
        request.webp_lossless = lossless;
        let result = write_save_atomically(
            &request,
            SavePayload::Image(crate::io::PreparedExportImage::Rgba8(image.clone()), None),
        );
        assert!(result.unwrap_err().contains("16383"));
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
    }
    std::fs::remove_dir_all(directory).unwrap();
}
