fn layer_png_stem(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_control() || "<>:\"/\\|?*".contains(c) {
                '_'
            } else {
                c
            }
        })
        .take(80)
        .collect();
    let clean = clean.trim_matches(|c| c == '.' || c == ' ');
    if clean.is_empty() {
        return "Layer".to_string();
    }
    let device = clean
        .split('.')
        .next()
        .unwrap_or(clean)
        .trim_end()
        .to_ascii_uppercase();
    let numbered_device = device
        .strip_prefix("COM")
        .or_else(|| device.strip_prefix("LPT"))
        .is_some_and(|suffix| {
            matches!(
                suffix,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        });
    if numbered_device
        || matches!(
            device.as_str(),
            "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
        )
    {
        return format!("_{clean}");
    }
    clean.to_string()
}

fn reserve_layer_png(folder: &std::path::Path, stem: &str) -> std::io::Result<std::path::PathBuf> {
    for number in 1..=10_000 {
        let name = if number == 1 {
            format!("{stem}.png")
        } else {
            format!("{stem} ({number}).png")
        };
        let path = folder.join(name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "No unused layer file name",
    ))
}

fn write_layer_png(
    path: &std::path::Path,
    mut layer: crate::canvas::Layer,
    resolution: Option<crate::io::resolution::Resolution>,
) -> Result<(), String> {
    use crate::io::PreparedExportImage;
    let opacity = layer.opacity.clamp(0.0, 1.0);
    let (width, height) = (layer.pixels.width(), layer.pixels.height());
    let image = match layer.deep_pixels.take() {
        Some(crate::experimental::DeepRgbaBuffer::U16(mut pixels)) => {
            for (index, pixel) in pixels.chunks_exact_mut(4).enumerate() {
                let mask =
                    layer.apply_mask_alpha_at(index as u32 % width, index as u32 / width, 255);
                pixel[3] =
                    (f32::from(pixel[3]) * opacity * (f32::from(mask) / 255.0)).round() as u16;
            }
            PreparedExportImage::Rgba16 {
                width,
                height,
                pixels,
            }
        }
        _ => {
            let mut pixels = layer.to_masked_rgba_image();
            if opacity < 1.0 {
                for pixel in pixels.pixels_mut() {
                    pixel[3] = (f32::from(pixel[3]) * opacity).round() as u8;
                }
            }
            PreparedExportImage::Rgba8(pixels)
        }
    };
    crate::io::export::write_atomically(path, "png", |temporary| {
        crate::io::export::write_with_resolution(image, temporary, Default::default(), resolution)
    })
}

impl PaintFEApp {
    fn export_layers_as_png(&mut self, ctx: &egui::Context, ids: &[uuid::Uuid]) {
        use crate::services::file_dialogs::{self, Purpose};
        if self.layer_export_receiver.is_some() {
            return;
        }
        let Some(project) = self.active_project() else {
            return;
        };
        let state = &project.canvas_state;
        let layers: Vec<_> = ids
            .iter()
            .filter_map(|id| state.layers.iter().find(|layer| layer.runtime_id == *id))
            .collect();
        if layers.len() != ids.len()
            || layers.is_empty()
            || layers.iter().any(|layer| layer.is_adjustment_layer())
        {
            return;
        }
        let multiple = layers.len() > 1;
        let picker = file_dialogs::dialog(Purpose::Documents, project.path.as_deref());
        let destination = if multiple {
            picker
                .set_title(crate::t!("layer.export_png_folder"))
                .pick_folder()
        } else {
            picker
                .add_filter("PNG", &["png"])
                .set_file_name(format!("{}.png", layer_png_stem(&layers[0].name)))
                .save_file()
        };
        let Some(destination) = destination else {
            return;
        };
        if !multiple
            && !destination
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        {
            self.filter_error = Some("Choose a file name ending in .png.".to_string());
            return;
        }
        let resolution = state.resolution;
        let layers: Vec<_> = layers
            .into_iter()
            .map(crate::components::history::LayerSnapshot::capture)
            .collect();
        let (sender, receiver) = std::sync::mpsc::channel();
        self.layer_export_receiver = Some(receiver);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = (|| {
                for (index, layer) in layers.into_iter().enumerate() {
                    let path = if multiple {
                        reserve_layer_png(&destination, &layer_png_stem(&layer.name)).map_err(
                            |error| {
                                format!(
                                    "{index} layers saved. Could not save {}: {error}",
                                    layer.name
                                )
                            },
                        )?
                    } else {
                        destination.clone()
                    };
                    if let Err(error) = write_layer_png(&path, layer.to_layer(), resolution) {
                        if multiple {
                            let _ = std::fs::remove_file(&path);
                        }
                        return Err(format!(
                            "{index} layers saved. Could not save {}: {error}",
                            path.display()
                        ));
                    }
                }
                Ok(())
            })();
            let _ = sender.send(result);
            ctx.request_repaint();
        });
    }

    fn poll_layer_export(&mut self) {
        use std::sync::mpsc::TryRecvError;
        let Some(receiver) = &self.layer_export_receiver else {
            return;
        };
        match receiver.try_recv() {
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                self.filter_error = Some("Layer export stopped unexpectedly.".to_string())
            }
            Ok(Err(error)) => self.filter_error = Some(error),
            Ok(Ok(())) => {}
        }
        self.layer_export_receiver = None;
    }
}

#[cfg(test)]
#[test]
fn issue_267_layer_png_preserves_alpha_and_avoids_overwrites() {
    let dir = std::env::temp_dir().join(format!("paintfe-layer-export-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    assert_eq!(layer_png_stem(" ../a:b "), "_a_b");
    assert_eq!(layer_png_stem("CON"), "_CON");
    let existing = reserve_layer_png(&dir, "Grass").unwrap();
    std::fs::write(&existing, "existing file").unwrap();
    let output = reserve_layer_png(&dir, "Grass").unwrap();
    assert_eq!(output.file_name().unwrap(), "Grass (2).png");
    let mut layer =
        crate::canvas::Layer::new("Grass".to_string(), 2, 1, image::Rgba([6, 20, 40, 255]));
    layer.opacity = 0.5;
    layer.ensure_mask();
    layer.mask_enabled = true;
    layer
        .mask
        .as_mut()
        .unwrap()
        .put_pixel(0, 0, image::Rgba([0, 0, 0, 255]));
    write_layer_png(&output, layer, None).unwrap();
    let exported = image::open(&output).unwrap().to_rgba8();
    assert_eq!(exported.get_pixel(0, 0)[3], 0);
    assert_eq!(exported.get_pixel(1, 0).0, [6, 20, 40, 128]);
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "existing file");
    std::fs::remove_dir_all(dir).unwrap();
}
