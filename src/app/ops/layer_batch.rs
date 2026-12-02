#[derive(Clone, Copy, PartialEq)]
enum LayerBatchEffect {
    Invert,
    Brightness(f32, f32),
    Hue(f32, f32, f32),
    Blur(f32),
}

impl LayerBatchEffect {
    fn title(self) -> String {
        match self {
            Self::Invert => crate::t!("menu.color.invert_colors"),
            Self::Brightness(..) => crate::t!("dialog.brightness_contrast"),
            Self::Hue(..) => crate::t!("dialog.hue_saturation"),
            Self::Blur(_) => crate::t!("dialog.gaussian_blur"),
        }
    }

    fn icon(self) -> &'static str {
        match self {
            Self::Invert | Self::Brightness(..) => "☀",
            Self::Hue(..) => "🎨",
            Self::Blur(_) => "💧",
        }
    }

    fn action(self) -> HistoryAction {
        match self {
            Self::Invert => HistoryAction::InvertColors,
            Self::Brightness(..) => HistoryAction::BrightnessContrast,
            Self::Hue(..) => HistoryAction::HueSaturation,
            Self::Blur(_) => HistoryAction::GaussianBlur,
        }
    }

    fn padding(self) -> u32 {
        match self {
            Self::Blur(sigma) => (sigma * 3.0).ceil() as u32,
            _ => 0,
        }
    }

    fn identity(self) -> bool {
        matches!(
            self,
            Self::Brightness(0.0, 0.0) | Self::Hue(0.0, 0.0, 0.0) | Self::Blur(0.0)
        )
    }
}

#[derive(Clone, Copy)]
struct BatchRegion {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

impl BatchRegion {
    fn from_mask(size: (u32, u32), mask: Option<&image::GrayImage>) -> Option<Self> {
        let (width, height) = size;
        let Some(mask) = mask else {
            return Some(Self {
                left: 0,
                top: 0,
                right: width,
                bottom: height,
            });
        };
        let mut region = Self {
            left: width,
            top: height,
            right: 0,
            bottom: 0,
        };
        for (y, row) in mask.as_raw().chunks_exact(width as usize).enumerate() {
            let Some(left) = row.iter().position(|&coverage| coverage != 0) else {
                continue;
            };
            let right = row.iter().rposition(|&coverage| coverage != 0).unwrap();
            region.left = region.left.min(left as u32);
            region.top = region.top.min(y as u32);
            region.right = region.right.max(right as u32 + 1);
            region.bottom = region.bottom.max(y as u32 + 1);
        }
        (region.left < region.right && region.top < region.bottom).then_some(region)
    }

    fn padded(self, pad: u32, size: (u32, u32)) -> Self {
        Self {
            left: self.left.saturating_sub(pad),
            top: self.top.saturating_sub(pad),
            right: self.right.saturating_add(pad).min(size.0),
            bottom: self.bottom.saturating_add(pad).min(size.1),
        }
    }
}

struct BatchTarget {
    id: uuid::Uuid,
    generation: u64,
    name: String,
    pixels: TiledImage,
}

struct BatchInput {
    project: uuid::Uuid,
    revision: (u64, u64),
    size: (u32, u32),
    mask: Option<std::sync::Arc<image::GrayImage>>,
    targets: Vec<BatchTarget>,
    hidden: usize,
}

struct LayerBatchDialog {
    input: BatchInput,
    effect: LayerBatchEffect,
    preview_target: usize,
    preview_job: Option<mpsc::Receiver<image::RgbaImage>>,
    preview_key: Option<(usize, LayerBatchEffect)>,
    preview_texture: Option<egui::TextureHandle>,
}

struct LayerBatchJob {
    project: uuid::Uuid,
    revision: (u64, u64),
    total: usize,
    completed: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    receiver: mpsc::Receiver<Result<LayerBatchOutput, String>>,
}

enum LayerBatchOutput {
    Effect(LayerBatchCommand),
    Merge {
        sources: Vec<(uuid::Uuid, u64)>,
        pixels: TiledImage,
    },
}

struct BatchChange {
    id: uuid::Uuid,
    generation: u64,
    before: TiledImage,
    after: TiledImage,
    changed_tiles: usize,
}

struct LayerBatchCommand {
    label: crate::components::history::HistoryLabel,
    region: Option<BatchRegion>,
    changes: Vec<BatchChange>,
}

impl LayerBatchCommand {
    fn apply(&self, state: &mut CanvasState, after: bool) {
        for change in &self.changes {
            if let Some(layer) = state
                .layers
                .iter_mut()
                .find(|layer| layer.runtime_id == change.id)
            {
                layer.pixels = if after { &change.after } else { &change.before }.clone();
                layer.gpu_generation = layer.gpu_generation.wrapping_add(1);
                layer.invalidate_lod();
            }
        }
        if let Some(region) = self.region {
            let rect = egui::Rect::from_min_max(
                egui::pos2(region.left as f32, region.top as f32),
                egui::pos2(region.right as f32, region.bottom as f32),
            );
            state.mark_render_dirty(Some(rect));
            state.request_commit_composite_flush(rect);
        }
    }
}

impl crate::components::history::Command for LayerBatchCommand {
    fn undo(&self, state: &mut CanvasState) {
        self.apply(state, false);
    }
    fn redo(&self, state: &mut CanvasState) {
        self.apply(state, true);
    }
    fn description(&self) -> String {
        self.label.title.clone()
    }
    fn action(&self) -> HistoryAction {
        self.label.action
    }
    fn memory_size(&self) -> usize {
        self.changes
            .iter()
            .map(|change| change.changed_tiles * 64 * 64 * 4 * 2)
            .sum()
    }
}

fn batch_coverage(old: image::Rgba<u8>, new: image::Rgba<u8>, coverage: u8) -> image::Rgba<u8> {
    if coverage == 255 || old == new {
        return new;
    }
    let weight = f32::from(coverage) / 255.0;
    let old_alpha = f32::from(old[3]) * (1.0 - weight);
    let new_alpha = f32::from(new[3]) * weight;
    let alpha = old_alpha + new_alpha;
    if alpha == 0.0 {
        return old;
    }
    image::Rgba(std::array::from_fn(|index| {
        if index == 3 {
            alpha.round() as u8
        } else {
            ((f32::from(old[index]) * old_alpha + f32::from(new[index]) * new_alpha) / alpha)
                .round() as u8
        }
    }))
}

fn batch_blur(source: &TiledImage, bounds: BatchRegion, sigma: f32) -> image::RgbaImage {
    let width = bounds.right - bounds.left;
    let height = bounds.bottom - bounds.top;
    let mut pixels = image::RgbaImage::from_raw(
        width,
        height,
        source.extract_region_rgba(bounds.left, bounds.top, width, height),
    )
    .expect("valid source region");
    for pixel in pixels.pixels_mut() {
        for channel in 0..3 {
            pixel[channel] = ((u16::from(pixel[channel]) * u16::from(pixel[3]) + 127) / 255) as u8;
        }
    }
    crate::ops::filters::parallel_gaussian_blur_pub(&pixels, sigma)
}

fn process_batch_pixels(
    source: &TiledImage,
    region: BatchRegion,
    mask: Option<&image::GrayImage>,
    effect: LayerBatchEffect,
    cancel: &std::sync::atomic::AtomicBool,
) -> Option<(TiledImage, usize)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut output = source.clone();
    if effect.identity() {
        return Some((output, 0));
    }
    if cancel.load(Relaxed) {
        return None;
    }
    let bounds = region.padded(effect.padding(), (source.width(), source.height()));
    let blur = match effect {
        LayerBatchEffect::Blur(sigma) => Some(batch_blur(source, bounds, sigma)),
        _ => None,
    };
    let brightness = match effect {
        LayerBatchEffect::Brightness(b, c) => {
            crate::ops::adjustments::brightness_contrast_transform(b, c)
        }
        _ => crate::ops::adjustments::brightness_contrast_transform(0.0, 0.0),
    };
    let hue = match effect {
        LayerBatchEffect::Hue(h, s, l) => {
            crate::ops::adjustments::hue_saturation_transform(h, s, l)
        }
        _ => crate::ops::adjustments::hue_saturation_transform(0.0, 0.0, 0.0),
    };
    let mut changed_tiles = 0;
    const TILE: u32 = 64;
    for tile_y in region.top / TILE..region.bottom.div_ceil(TILE) {
        if cancel.load(Relaxed) {
            return None;
        }
        for tile_x in region.left / TILE..region.right.div_ceil(TILE) {
            if blur.is_none() && source.get_chunk(tile_x, tile_y).is_none() {
                continue;
            }
            let mut changed = false;
            for y in region.top.max(tile_y * TILE)..region.bottom.min((tile_y + 1) * TILE) {
                for x in region.left.max(tile_x * TILE)..region.right.min((tile_x + 1) * TILE) {
                    let coverage = mask.map_or(255, |mask| mask.get_pixel(x, y)[0]);
                    if coverage == 0 {
                        continue;
                    }
                    let base = *source.get_pixel(x, y);
                    let [r, g, b, a] = base.0.map(f32::from);
                    let adjusted = match effect {
                        LayerBatchEffect::Invert => {
                            image::Rgba([255 - base[0], 255 - base[1], 255 - base[2], base[3]])
                        }
                        LayerBatchEffect::Brightness(..) | LayerBatchEffect::Hue(..) => {
                            let (r, g, b, a) = if matches!(effect, LayerBatchEffect::Brightness(..))
                            {
                                brightness(r, g, b, a)
                            } else {
                                hue(r, g, b, a)
                            };
                            image::Rgba(
                                [r, g, b, a].map(|channel| channel.round().clamp(0.0, 255.0) as u8),
                            )
                        }
                        LayerBatchEffect::Blur(_) => {
                            let pixel = blur
                                .as_ref()
                                .unwrap()
                                .get_pixel(x - bounds.left, y - bounds.top);
                            if pixel[3] == 0 {
                                image::Rgba([base[0], base[1], base[2], 0])
                            } else {
                                let straight = |channel| {
                                    (f32::from(channel) * 255.0 / f32::from(pixel[3]))
                                        .round()
                                        .min(255.0) as u8
                                };
                                image::Rgba([
                                    straight(pixel[0]),
                                    straight(pixel[1]),
                                    straight(pixel[2]),
                                    pixel[3],
                                ])
                            }
                        }
                    };
                    let pixel = batch_coverage(base, adjusted, coverage);
                    if base != pixel {
                        output.put_pixel(x, y, pixel);
                        changed = true;
                    }
                }
            }
            changed_tiles += usize::from(changed);
        }
    }
    Some((output, changed_tiles))
}

fn run_layer_batch(
    input: BatchInput,
    effect: LayerBatchEffect,
    cancel: &std::sync::atomic::AtomicBool,
    completed: &std::sync::atomic::AtomicUsize,
    ctx: &egui::Context,
    label: crate::components::history::HistoryLabel,
) -> Result<LayerBatchCommand, String> {
    use std::sync::atomic::Ordering::Relaxed;
    let region = BatchRegion::from_mask(input.size, input.mask.as_deref());
    let mut result = LayerBatchCommand {
        label,
        region,
        changes: Vec::new(),
    };
    let Some(region) = region.filter(|_| !effect.identity()) else {
        return Ok(result);
    };
    let read = region.padded(effect.padding(), input.size);
    let columns = region.right.div_ceil(64) - region.left / 64;
    let rows = region.bottom.div_ceil(64) - region.top / 64;
    let retained =
        u64::from(columns) * u64::from(rows) * (64 * 64 * 4) * input.targets.len() as u64;
    let scratch = if effect.padding() == 0 {
        0
    } else {
        u64::from(read.right - read.left) * u64::from(read.bottom - read.top) * 24
    };
    let budget = if cfg!(target_arch = "wasm32") { 2 } else { 256 } * 1024 * 1024;
    if retained + scratch + input.mask.as_ref().map_or(0, |mask| mask.len() as u64) > budget {
        return Err(crate::t!("layer.batch_memory"));
    }
    for target in input.targets {
        if cancel.load(Relaxed) {
            break;
        }
        let Some((after, changed_tiles)) = process_batch_pixels(
            &target.pixels,
            region,
            input.mask.as_deref(),
            effect,
            cancel,
        ) else {
            break;
        };
        if changed_tiles != 0 {
            result.changes.push(BatchChange {
                id: target.id,
                generation: target.generation,
                before: target.pixels,
                after,
                changed_tiles,
            });
        }
        completed.fetch_add(1, Relaxed);
        ctx.request_repaint();
    }
    Ok(result)
}

struct BatchPreviewLayer {
    pixels: TiledImage,
    mask: Option<TiledImage>,
    mask_enabled: bool,
    visible: bool,
    opacity: f32,
    blend_mode: crate::canvas::BlendMode,
    content: crate::canvas::LayerContent,
}

fn render_batch_preview(
    size: (u32, u32),
    layers: Vec<BatchPreviewLayer>,
    effect_index: usize,
    selection: Option<&image::GrayImage>,
    effect: LayerBatchEffect,
) -> image::RgbaImage {
    let total_pixels = if cfg!(target_arch = "wasm32") {
        250_000
    } else {
        4_000_000
    };
    let pixel_budget = total_pixels / layers.len().max(1);
    let long_edge = (pixel_budget as f32).sqrt().min(320.0);
    let scale = (long_edge / size.0.max(size.1) as f32).min(1.0);
    let width = ((size.0 as f32 * scale).round() as u32).max(1);
    let height = ((size.1 as f32 * scale).round() as u32).max(1);
    let x_at = |x| (u64::from(x) * u64::from(size.0) / u64::from(width)) as u32;
    let y_at = |y| (u64::from(y) * u64::from(size.1) / u64::from(height)) as u32;
    let sample = |source: &TiledImage| {
        TiledImage::from_rgba_image(&image::RgbaImage::from_fn(width, height, |x, y| {
            *source.get_pixel(x_at(x), y_at(y))
        }))
    };
    let mask = selection.map(|selection| {
        image::GrayImage::from_fn(width, height, |x, y| *selection.get_pixel(x_at(x), y_at(y)))
    });
    let mut preview = CanvasState::new(width, height);
    preview.layers.clear();
    for (index, layer) in layers.into_iter().enumerate() {
        let mut output =
            crate::canvas::Layer::new(String::new(), width, height, image::Rgba([0; 4]));
        output.pixels = sample(&layer.pixels);
        output.mask = layer.mask.as_ref().map(sample);
        output.mask_enabled = layer.mask_enabled;
        output.visible = layer.visible;
        output.opacity = layer.opacity;
        output.blend_mode = layer.blend_mode;
        output.content = layer.content;
        if index == effect_index
            && let Some(region) = BatchRegion::from_mask((width, height), mask.as_ref())
        {
            let resized_effect = match effect {
                LayerBatchEffect::Blur(sigma) => LayerBatchEffect::Blur(sigma * scale),
                _ => effect,
            };
            let cancel = std::sync::atomic::AtomicBool::new(false);
            if let Some((pixels, _)) = process_batch_pixels(
                &output.pixels,
                region,
                mask.as_ref(),
                resized_effect,
                &cancel,
            ) {
                output.pixels = pixels;
            }
        }
        preview.layers.push(output);
    }
    preview.composite_committed()
}

impl PaintFEApp {
    fn try_start_layer_batch(
        &mut self,
        ctx: &egui::Context,
        action: crate::config::keybindings::BindableAction,
    ) -> bool {
        use crate::config::keybindings::BindableAction;
        let effect = match action {
            BindableAction::ColorInvertColors => LayerBatchEffect::Invert,
            BindableAction::ColorBrightnessContrast => LayerBatchEffect::Brightness(0.0, 0.0),
            BindableAction::ColorHueSaturation => LayerBatchEffect::Hue(0.0, 0.0, 0.0),
            BindableAction::FilterGaussianBlur => LayerBatchEffect::Blur(0.0),
            _ => return false,
        };
        let Some(project) = self.active_project() else {
            return false;
        };
        let state = &project.canvas_state;
        if state.layer_action_targets(state.active_layer_index).len() < 2 {
            return false;
        }
        // Finish deferred canvas edits before capturing the source revision and pixels.
        self.finish_pending_line_edit();
        self.finish_magic_wand_selection();
        self.commit_pending_tool_history();
        let Some(project) = self.active_project() else {
            return true;
        };
        let state = &project.canvas_state;
        let targets = state.layer_action_targets(state.active_layer_index);
        if state.edit_layer_mask
            || targets.iter().any(|&index| {
                let layer = &state.layers[index];
                !matches!(layer.content, crate::canvas::LayerContent::Raster)
                    || layer.pixel_format != crate::canvas::PixelFormat::RgbaU8
                    || layer.deep_pixels.is_some()
            })
        {
            self.filter_error = Some(crate::t!("layer.batch_raster_only"));
            return true;
        }
        let preview_target = targets
            .iter()
            .position(|&index| index == state.active_layer_index)
            .unwrap_or(0);
        let input = BatchInput {
            project: project.id,
            revision: project.save_revision(),
            size: (state.width, state.height),
            mask: if state.selection_all {
                None
            } else {
                state.selection_mask.clone().map(std::sync::Arc::new)
            },
            hidden: targets
                .iter()
                .filter(|&&index| !state.layer_effectively_visible(index))
                .count(),
            targets: targets
                .into_iter()
                .map(|index| {
                    let layer = &state.layers[index];
                    BatchTarget {
                        id: layer.runtime_id,
                        generation: layer.gpu_generation,
                        name: layer.name.clone(),
                        pixels: layer.pixels.clone(),
                    }
                })
                .collect(),
        };
        if matches!(effect, LayerBatchEffect::Invert) {
            self.start_layer_batch_job(ctx, input, effect);
        } else {
            self.layer_batch_dialog = Some(LayerBatchDialog {
                input,
                effect,
                preview_target,
                preview_job: None,
                preview_key: None,
                preview_texture: None,
            });
            self.active_dialog = ActiveDialog::LayerBatch;
        }
        true
    }

    fn start_layer_batch_job(
        &mut self,
        ctx: &egui::Context,
        input: BatchInput,
        effect: LayerBatchEffect,
    ) {
        let title = effect.title();
        let label = effect.action().label(title.clone());
        self.spawn_layer_batch(
            ctx,
            input.project,
            input.revision,
            input.targets.len(),
            title,
            move |cancel, completed, ctx| {
                run_layer_batch(input, effect, cancel, completed, ctx, label)
                    .map(LayerBatchOutput::Effect)
            },
        );
    }

    fn start_selected_merge(&mut self, ctx: &egui::Context, ids: Vec<uuid::Uuid>) {
        use crate::components::layers::LayersPanel;
        self.finish_pending_line_edit();
        self.finish_magic_wand_selection();
        self.commit_pending_tool_history();
        let Some(project) = self.active_project() else {
            return;
        };
        let state = &project.canvas_state;
        let Some(indices) = ids
            .iter()
            .map(|id| {
                state
                    .layers
                    .iter()
                    .position(|layer| layer.runtime_id == *id)
            })
            .collect::<Option<Vec<_>>>()
        else {
            return;
        };
        if !LayersPanel::can_merge_selected(state, &indices) {
            return;
        }
        let sources: Vec<_> = indices
            .iter()
            .map(|&index| {
                let layer = &state.layers[index];
                (layer.runtime_id, layer.gpu_generation)
            })
            .collect();
        let tiles: usize = indices
            .iter()
            .map(|&index| state.layers[index].pixels.chunk_count())
            .sum();
        let canvas_tiles = state.width.div_ceil(64) as usize * state.height.div_ceil(64) as usize;
        let budget = if cfg!(target_arch = "wasm32") { 2 } else { 256 } * 1024 * 1024;
        if tiles.min(canvas_tiles) * 64 * 64 * 4 > budget {
            self.filter_error = Some(crate::t!("layer.batch_memory"));
            return;
        }
        let layers: Vec<_> = indices
            .iter()
            .map(|&index| state.layers[index].pixels.clone())
            .collect();
        self.spawn_layer_batch(
            ctx,
            project.id,
            project.save_revision(),
            sources.len(),
            crate::t!("layer.merge_selected"),
            move |cancel, completed, ctx| {
                let pixels = LayersPanel::render_selected_merge(layers.into_iter(), cancel, || {
                    completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    ctx.request_repaint();
                })
                .ok_or_else(|| crate::t!("layer.batch_failed"))?;
                Ok(LayerBatchOutput::Merge { sources, pixels })
            },
        );
    }

    fn spawn_layer_batch(
        &mut self,
        ctx: &egui::Context,
        project: uuid::Uuid,
        revision: (u64, u64),
        total: usize,
        title: String,
        work: impl FnOnce(
            &std::sync::atomic::AtomicBool,
            &std::sync::atomic::AtomicUsize,
            &egui::Context,
        ) -> Result<LayerBatchOutput, String>
        + Send
        + 'static,
    ) {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize},
        };
        let completed = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = mpsc::channel();
        self.layer_batch_job = Some(LayerBatchJob {
            project,
            revision,
            total,
            completed: completed.clone(),
            cancel: cancel.clone(),
            receiver,
        });
        self.pending_filter_jobs += 1;
        self.filter_ops_start_time = Some(ctx.input(|input| input.time));
        self.operation_cancel = cancel.clone();
        self.filter_status_description = title;
        let ctx = ctx.clone();
        crate::par_compat::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                work(&cancel, &completed, &ctx)
            }))
            .unwrap_or_else(|_| Err(crate::t!("layer.batch_failed")));
            let _ = sender.send(result);
            ctx.request_repaint();
        });
    }

    fn poll_layer_batch(&mut self, ctx: &egui::Context) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(job) = &self.layer_batch_job else {
            return;
        };
        let result = match job.receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => {
                self.filter_status_description = crate::t!("layer.batch_progress")
                    .replace("{done}", &job.completed.load(Relaxed).to_string())
                    .replace("{count}", &job.total.to_string());
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => Err(crate::t!("layer.batch_failed")),
        };
        let job = self.layer_batch_job.take().unwrap();
        self.pending_filter_jobs = self.pending_filter_jobs.saturating_sub(1);
        if self.pending_filter_jobs == 0 {
            self.filter_ops_start_time = None;
            self.filter_status_description.clear();
        }
        if job.cancel.load(Relaxed) {
            return;
        }
        let Some(project) = self
            .projects
            .iter_mut()
            .find(|project| project.id == job.project)
        else {
            return;
        };
        if project.save_revision() != job.revision {
            self.filter_error = Some(crate::t!("layer.batch_changed"));
            return;
        }
        let matching_layer = |id, generation| {
            project
                .canvas_state
                .layers
                .iter()
                .position(|layer| layer.runtime_id == id && layer.gpu_generation == generation)
        };
        match result {
            Err(error) => self.filter_error = Some(error),
            Ok(LayerBatchOutput::Effect(result)) => {
                if result
                    .changes
                    .iter()
                    .any(|change| matching_layer(change.id, change.generation).is_none())
                {
                    self.filter_error = Some(crate::t!("layer.batch_changed"));
                } else if !result.changes.is_empty() {
                    result.apply(&mut project.canvas_state, true);
                    project.history.push(Box::new(result));
                    project.mark_dirty();
                }
            }
            Ok(LayerBatchOutput::Merge { sources, pixels }) => {
                let targets = sources
                    .into_iter()
                    .map(|(id, generation)| matching_layer(id, generation))
                    .collect::<Option<Vec<_>>>();
                if let Some(targets) = targets
                    && crate::components::layers::LayersPanel::can_merge_selected(
                        &project.canvas_state,
                        &targets,
                    )
                {
                    self.layers_panel.complete_selected_merge(
                        &mut project.canvas_state,
                        &mut project.history,
                        &targets,
                        pixels,
                    );
                    project.mark_dirty();
                } else {
                    self.filter_error = Some(crate::t!("layer.batch_changed"));
                }
            }
        }
    }

    fn queue_layer_batch_preview(&self, ctx: &egui::Context, dialog: &mut LayerBatchDialog) {
        if dialog.preview_job.is_some()
            || dialog.preview_key == Some((dialog.preview_target, dialog.effect))
        {
            return;
        }
        let Some(project) = self
            .projects
            .iter()
            .find(|project| project.id == dialog.input.project)
        else {
            return;
        };
        let state = &project.canvas_state;
        let target = dialog.input.targets[dialog.preview_target].id;
        let Some(target_index) = state
            .layers
            .iter()
            .position(|layer| layer.runtime_id == target)
        else {
            return;
        };
        let isolate_target = project.was_animated || !state.layer_effectively_visible(target_index);
        let mut effect_index = 0;
        let layers = state
            .layers
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                if isolate_target {
                    *index == target_index
                } else {
                    state.layer_effectively_visible(*index)
                }
            })
            .map(|(index, layer)| {
                if index == target_index {
                    effect_index = if isolate_target {
                        0
                    } else {
                        (0..index)
                            .filter(|&i| state.layer_effectively_visible(i))
                            .count()
                    };
                }
                BatchPreviewLayer {
                    pixels: layer.pixels.clone(),
                    mask: layer.mask.clone(),
                    mask_enabled: layer.mask_enabled,
                    visible: true,
                    opacity: layer.opacity,
                    blend_mode: layer.blend_mode,
                    content: match &layer.content {
                        crate::canvas::LayerContent::Adjustment(_) => layer.content.clone(),
                        _ => crate::canvas::LayerContent::Raster,
                    },
                }
            })
            .collect();
        let (sender, receiver) = mpsc::channel();
        dialog.preview_key = Some((dialog.preview_target, dialog.effect));
        dialog.preview_job = Some(receiver);
        let size = dialog.input.size;
        let selection = dialog.input.mask.clone();
        let effect = dialog.effect;
        let ctx = ctx.clone();
        crate::par_compat::spawn(move || {
            let image =
                render_batch_preview(size, layers, effect_index, selection.as_deref(), effect);
            let _ = sender.send(image);
            ctx.request_repaint();
        });
    }

    fn process_layer_batch_dialog(
        &mut self,
        ctx: &egui::Context,
        active: &mut ActiveDialog,
    ) -> bool {
        use crate::ui::dialogs::core::{
            dialog_footer_with_reset, dialog_slider, paint_dialog_header,
        };
        if !matches!(active, ActiveDialog::LayerBatch) {
            return false;
        }
        let Some(mut dialog) = self.layer_batch_dialog.take() else {
            return true;
        };
        if self
            .active_project()
            .is_none_or(|project| project.id != dialog.input.project)
        {
            return true;
        }
        if let Some(receiver) = &dialog.preview_job {
            match receiver.try_recv() {
                Ok(image) => {
                    dialog.preview_job = None;
                    if dialog.preview_key == Some((dialog.preview_target, dialog.effect)) {
                        let pixels = egui::ColorImage::from_rgba_unmultiplied(
                            [image.width() as usize, image.height() as usize],
                            image.as_raw(),
                        );
                        if let Some(texture) = &mut dialog.preview_texture {
                            texture.set(pixels, egui::TextureOptions::LINEAR);
                        } else {
                            dialog.preview_texture = Some(ctx.load_texture(
                                "batch layer preview",
                                pixels,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => dialog.preview_job = None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        let colors = crate::ops::dialogs::DialogColors::from_ctx(ctx);
        let mut apply = false;
        let mut cancel = false;
        crate::ui::polish::window(ctx, "dialog_batch_layers")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .default_pos(egui::pos2(ctx.content_rect().center().x - 185.0, 60.0))
            .show(ctx, |ui| {
                ui.set_min_width(350.0);
                cancel =
                    paint_dialog_header(ui, &colors, dialog.effect.icon(), &dialog.effect.title());
                ui.label(
                    crate::t!("layer.batch_apply_count")
                        .replace("{count}", &dialog.input.targets.len().to_string()),
                );
                if dialog.input.hidden != 0 {
                    ui.label(
                        crate::t!("layer.batch_hidden")
                            .replace("{count}", &dialog.input.hidden.to_string()),
                    );
                }
                egui::Grid::new("batch_effect_values")
                    .num_columns(2)
                    .show(ui, |ui| {
                        let mut add_slider = |key, label: String, value: &mut f32, range| {
                            ui.label(label);
                            ui.push_id(key, |ui| dialog_slider(ui, value, range, 1.0, "", 0, 0.0));
                            ui.end_row();
                        };
                        match &mut dialog.effect {
                            LayerBatchEffect::Brightness(brightness, contrast) => {
                                add_slider(
                                    "brightness",
                                    crate::t!("ui.brightness"),
                                    brightness,
                                    -100.0..=100.0,
                                );
                                add_slider(
                                    "contrast",
                                    crate::t!("ui.contrast"),
                                    contrast,
                                    -100.0..=100.0,
                                );
                            }
                            LayerBatchEffect::Hue(hue, saturation, lightness) => {
                                add_slider("hue", crate::t!("ui.hue"), hue, -180.0..=180.0);
                                add_slider(
                                    "saturation",
                                    crate::t!("ui.saturation"),
                                    saturation,
                                    -100.0..=100.0,
                                );
                                add_slider(
                                    "lightness",
                                    crate::t!("ui.lightness"),
                                    lightness,
                                    -100.0..=100.0,
                                );
                            }
                            LayerBatchEffect::Blur(sigma) => {
                                add_slider("radius", crate::t!("ui.radius"), sigma, 0.0..=100.0)
                            }
                            LayerBatchEffect::Invert => {}
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label(crate::t!("layer.batch_preview"));
                    egui::ComboBox::from_id_salt("batch_preview_layer")
                        .selected_text(&dialog.input.targets[dialog.preview_target].name)
                        .width(180.0)
                        .show_ui(ui, |ui| {
                            for (index, target) in dialog.input.targets.iter().enumerate() {
                                ui.selectable_value(
                                    &mut dialog.preview_target,
                                    index,
                                    &target.name,
                                );
                            }
                        });
                });
                if let Some(texture) = &dialog.preview_texture {
                    let size = texture.size_vec2();
                    ui.image((
                        texture.id(),
                        size * (180.0 / size.y).min(300.0 / size.x).min(1.0),
                    ));
                } else {
                    ui.spinner();
                }
                let (ok, close, reset) = dialog_footer_with_reset(ui, &colors);
                apply = ok;
                cancel |= close;
                if reset {
                    dialog.effect = match dialog.effect {
                        LayerBatchEffect::Brightness(..) => LayerBatchEffect::Brightness(0.0, 0.0),
                        LayerBatchEffect::Hue(..) => LayerBatchEffect::Hue(0.0, 0.0, 0.0),
                        LayerBatchEffect::Blur(_) => LayerBatchEffect::Blur(0.0),
                        LayerBatchEffect::Invert => LayerBatchEffect::Invert,
                    };
                }
            });
        if !cancel && apply {
            self.start_layer_batch_job(ctx, dialog.input, dialog.effect);
        } else if !cancel {
            self.queue_layer_batch_preview(ctx, &mut dialog);
            self.layer_batch_dialog = Some(dialog);
            self.active_dialog = ActiveDialog::LayerBatch;
        }
        true
    }
}

#[cfg(test)]
mod layer_batch_tests {
    use super::*;
    use crate::app::history_tests::{app, context};

    fn select_layers(app: &mut PaintFEApp) {
        let state = &mut app.projects[0].canvas_state;
        *state = CanvasState::new(8, 8);
        for (name, color) in [
            ("Selected", [20, 40, 60, 255]),
            ("Unselected", [100, 35, 42, 200]),
        ] {
            state.layers.push(crate::canvas::Layer::new(
                name.into(),
                8,
                8,
                image::Rgba(color),
            ));
        }
        state.layers[0].pixels = TiledImage::new_filled(8, 8, image::Rgba([10, 30, 50, 255]));
        state.layers[1].visible = false;
        state.layers[1].blend_mode = crate::canvas::BlendMode::Multiply;
        state.layers[1].opacity = 0.4;
        state.layers[1].ensure_mask();
        state.selected_layer_ids = state.layers[..2]
            .iter()
            .map(|layer| layer.runtime_id)
            .collect();
    }

    fn finish(app: &mut PaintFEApp, ctx: &egui::Context) {
        let began = std::time::Instant::now();
        while app.layer_batch_job.is_some() {
            assert!(began.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(2));
            app.poll_layer_batch(ctx);
        }
    }

    #[test]
    fn layer_batch_dispatch_respects_feathered_mask_and_supports_one_undo() {
        use crate::config::keybindings::BindableAction;
        let mut app = app();
        let ctx = context();
        select_layers(&mut app);
        let mut mask = image::GrayImage::new(8, 8);
        mask.put_pixel(3, 3, image::Luma([255]));
        mask.put_pixel(4, 3, image::Luma([128]));
        app.projects[0].canvas_state.selection_mask = Some(mask.clone());
        assert!(app.execute_menu_command(&ctx, BindableAction::ColorInvertColors));
        finish(&mut app, &ctx);
        let project = &mut app.projects[0];
        let layers = &project.canvas_state.layers;
        assert_eq!(layers[0].pixels.get_pixel(3, 3).0, [245, 225, 205, 255]);
        assert_eq!(layers[0].pixels.get_pixel(4, 3).0, [128, 128, 128, 255]);
        assert_eq!(layers[0].pixels.get_pixel(5, 3).0, [10, 30, 50, 255]);
        assert_eq!(layers[1].pixels.get_pixel(3, 3).0, [235, 215, 195, 255]);
        assert!(!layers[1].visible && layers[1].mask.is_some());
        assert_eq!(layers[1].opacity, 0.4);
        assert_eq!(layers[2].pixels.get_pixel(3, 3).0, [100, 35, 42, 200]);
        assert_eq!(project.canvas_state.selection_mask, Some(mask));
        assert_eq!(project.history.undo_count(), 1);
        project.history.undo(&mut project.canvas_state);
        assert_eq!(
            project.canvas_state.layers[1].pixels.get_pixel(3, 3).0,
            [20, 40, 60, 255]
        );
        project.history.redo(&mut project.canvas_state);
        assert_eq!(
            project.canvas_state.layers[1].pixels.get_pixel(3, 3).0,
            [235, 215, 195, 255]
        );
    }

    #[test]
    fn layer_batch_cancel_revision_conflict_and_unsupported_targets_are_atomic() {
        use crate::config::keybindings::BindableAction;
        let mut app = app();
        let ctx = context();
        select_layers(&mut app);
        for cancel in [true, false] {
            assert!(app.execute_menu_command(&ctx, BindableAction::ColorInvertColors));
            if cancel {
                app.operation_cancel
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                app.projects[0].mark_dirty();
            }
            finish(&mut app, &ctx);
            assert_eq!(app.projects[0].history.undo_count(), 0);
            assert_eq!(
                app.projects[0].canvas_state.layers[0]
                    .pixels
                    .get_pixel(0, 0)
                    .0,
                [10, 30, 50, 255]
            );
            if !cancel {
                assert!(app.filter_error.take().is_some());
            }
        }
        app.projects[0].canvas_state.layers[1] =
            crate::canvas::Layer::new_text("Text".into(), 8, 8);
        let state = &mut app.projects[0].canvas_state;
        state.selected_layer_ids = state.layers[..2]
            .iter()
            .map(|layer| layer.runtime_id)
            .collect();
        assert!(app.execute_menu_command(&ctx, BindableAction::ColorInvertColors));
        assert!(app.layer_batch_job.is_none() && app.filter_error.is_some());
    }

    #[test]
    fn layer_batch_blur_reads_neighbours_and_never_writes_outside_mask() {
        let mut source = TiledImage::new(8, 8);
        source.put_pixel(2, 3, image::Rgba([255, 0, 0, 255]));
        let mut mask = image::GrayImage::new(8, 8);
        mask.put_pixel(3, 3, image::Luma([255]));
        let region = BatchRegion::from_mask((8, 8), Some(&mask)).unwrap();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let (pixels, tiles) = process_batch_pixels(
            &source,
            region,
            Some(&mask),
            LayerBatchEffect::Blur(1.0),
            &cancel,
        )
        .unwrap();
        assert_eq!(tiles, 1);
        assert_eq!(pixels.get_pixel(2, 3), source.get_pixel(2, 3));
        assert!(pixels.get_pixel(3, 3)[0] >= 250 && pixels.get_pixel(3, 3)[3] > 0);
        assert_eq!(pixels.get_pixel(4, 3), source.get_pixel(4, 3));
    }
    #[test]
    fn layer_batch_brightness_and_hue_use_the_selected_pixels() {
        let source = TiledImage::new_filled(4, 4, image::Rgba([200, 0, 0, 255]));
        let mut mask = image::GrayImage::new(4, 4);
        mask.put_pixel(1, 1, image::Luma([255]));
        let region = BatchRegion::from_mask((4, 4), Some(&mask)).unwrap();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        for (effect, expected) in [
            (LayerBatchEffect::Brightness(20.0, 0.0), [220, 20, 20, 255]),
            (LayerBatchEffect::Hue(120.0, 0.0, 0.0), [0, 200, 0, 255]),
        ] {
            let (result, tiles) =
                process_batch_pixels(&source, region, Some(&mask), effect, &cancel).unwrap();
            assert_eq!(tiles, 1);
            assert_eq!(result.get_pixel(1, 1).0, expected);
            assert_eq!(result.get_pixel(1, 2), source.get_pixel(1, 2));
        }
    }

    #[test]
    fn layer_batch_worker_merge_cancels_cleanly_and_undo_restores_layer_ids() {
        let mut app = app();
        let ctx = context();
        let project = &mut app.projects[0];
        project.canvas_state = CanvasState::new(640, 512);
        let state = &mut project.canvas_state;
        state.layers.push(crate::canvas::Layer::new(
            "Top".into(),
            640,
            512,
            image::Rgba([15, 86, 135, 128]),
        ));
        let ids: Vec<_> = state.layers.iter().map(|layer| layer.runtime_id).collect();
        state.selected_layer_ids = ids.iter().copied().collect();
        let expected = CanvasState::blend_pixel_static(
            *state.layers[0].pixels.get_pixel(260, 200),
            *state.layers[1].pixels.get_pixel(260, 200),
            crate::canvas::BlendMode::Normal,
            1.0,
        );
        for cancel in [true, false] {
            app.handle_layer_app_action(
                &ctx,
                crate::components::layers::LayerAppAction::MergeSelected(ids.clone()),
            );
            assert!(app.layer_batch_job.is_some());
            if cancel {
                app.operation_cancel
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            finish(&mut app, &ctx);
            let project = &app.projects[0];
            assert_eq!(
                project.canvas_state.layers.len(),
                if cancel { 2 } else { 1 }
            );
            assert_eq!(project.history.undo_count(), usize::from(!cancel));
        }
        let project = &mut app.projects[0];
        assert_eq!(
            *project.canvas_state.layers[0].pixels.get_pixel(260, 200),
            expected
        );
        project.history.undo(&mut project.canvas_state);
        assert_eq!(
            project
                .canvas_state
                .layers
                .iter()
                .map(|layer| layer.runtime_id)
                .collect::<Vec<_>>(),
            ids
        );
    }
}
