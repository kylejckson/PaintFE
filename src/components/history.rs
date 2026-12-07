use eframe::egui;
use egui::Rect;
use image::Rgba;
use std::collections::VecDeque;
use std::sync::Arc;

use crate::assets::{Assets, Icon};
mod action;
pub use action::{HistoryAction, HistoryLabel};
#[cfg(test)]
mod tests;
use crate::canvas::{CanvasState, LayerContent, LayerFolder, TiledImage};

// ============================================================================
// COMMAND TRAIT
// ============================================================================

/// Trait for undoable/redoable commands.
pub trait Command: Send + Sync {
    fn undo(&self, canvas: &mut CanvasState);
    fn redo(&self, canvas: &mut CanvasState);
    fn description(&self) -> String;
    fn memory_size(&self) -> usize;
    fn action(&self) -> HistoryAction;
    fn view_offset(&self) -> egui::Vec2 {
        egui::Vec2::ZERO
    }
    /// Optional display metadata; commands without it retain their original descriptions.
    fn presentation(&self) -> Option<HistoryPresentation> {
        Some(HistoryPresentation::for_command(self))
    }
}

pub(crate) struct VisibilityBatchCommand {
    pub label: HistoryLabel,
    pub commands: Vec<LayerOpCommand>,
}

impl Command for VisibilityBatchCommand {
    fn undo(&self, canvas: &mut CanvasState) {
        for command in self.commands.iter().rev() {
            command.undo(canvas);
        }
    }

    fn redo(&self, canvas: &mut CanvasState) {
        for command in &self.commands {
            command.redo(canvas);
        }
    }

    fn description(&self) -> String {
        self.label.title.clone()
    }

    fn memory_size(&self) -> usize {
        self.commands.iter().map(Command::memory_size).sum()
    }

    fn action(&self) -> HistoryAction {
        self.label.action
    }
}

#[derive(Clone, Debug)]
pub struct HistoryPresentation {
    pub action: HistoryAction,
    pub title: String,
    pub icon: Icon,
    pub detail: Option<String>,
}

#[cfg(test)]
mod refinement_tests {
    use super::*;
    #[test]
    fn presentation_tracks_revert_and_redo_without_changing_commands() {
        let mut history = HistoryManager::new(20);
        let mut canvas = CanvasState::new(2, 2);
        for label in [
            HistoryAction::Brush.label("Brush Stroke"),
            HistoryAction::Fill.label("Fill"),
            HistoryAction::RectangleSelect.label("Rectangle Selection"),
        ] {
            history.push(Box::new(MarkerCommand::new(label)));
        }
        assert_eq!(history.presentation_history()[0].icon, Icon::RectSelect);
        history.undo_to(2, &mut canvas);
        assert_eq!(history.presentation_history()[0].title, "Brush Stroke");
        assert_eq!(history.redo_count(), 2);
        history.redo(&mut canvas);
        assert_eq!(history.presentation_history()[0].icon, Icon::Fill);
        history.push(Box::new(MarkerCommand::new(
            crate::components::history::HistoryAction::Custom.label("Custom operation"),
        )));
        assert_eq!(history.redo_count(), 0);
        assert_eq!(history.presentation_history()[0].icon, Icon::Info);
    }
}

impl HistoryPresentation {
    fn for_command(command: &(impl Command + ?Sized)) -> Self {
        Self {
            action: command.action(),
            title: command.description(),
            icon: command.action().icon(),
            detail: None,
        }
    }
}

pub struct MarkerCommand {
    desc: HistoryLabel,
}

impl MarkerCommand {
    pub fn new(desc: HistoryLabel) -> Self {
        Self { desc }
    }
}

impl Command for MarkerCommand {
    fn action(&self) -> HistoryAction {
        self.desc.action
    }
    fn undo(&self, _canvas: &mut CanvasState) {}
    fn redo(&self, _canvas: &mut CanvasState) {}
    fn description(&self) -> String {
        self.desc.title.clone()
    }
    fn memory_size(&self) -> usize {
        std::mem::size_of::<Self>() + self.desc.title.len()
    }
}

// ============================================================================
// BRUSH COMMAND - Memory-efficient patch-based undo for drawing
// ============================================================================

/// A rectangular patch of pixel data for efficient undo/redo.
#[derive(Clone)]
pub struct PixelPatch {
    pub layer_index: usize,
    pub rect: Rect,
    pub pixels: Vec<Rgba<u8>>,
    pub width: u32,
    pub height: u32,
}

impl PixelPatch {
    pub fn capture(canvas: &CanvasState, layer_index: usize, rect: Rect) -> Self {
        let layer = match canvas.layers.get(layer_index) {
            Some(l) => l,
            None => {
                eprintln!(
                    "PixelPatch::capture: layer index {} out of bounds ({})",
                    layer_index,
                    canvas.layers.len()
                );
                return Self {
                    layer_index,
                    rect,
                    pixels: Vec::new(),
                    width: 0,
                    height: 0,
                };
            }
        };

        // Clamp rect to canvas bounds
        let min_x = (rect.min.x.floor() as u32).min(canvas.width);
        let min_y = (rect.min.y.floor() as u32).min(canvas.height);
        let max_x = (rect.max.x.ceil() as u32).min(canvas.width);
        let max_y = (rect.max.y.ceil() as u32).min(canvas.height);

        let width = max_x.saturating_sub(min_x);
        let height = max_y.saturating_sub(min_y);

        let mut pixels = Vec::with_capacity((width * height) as usize);

        for y in min_y..max_y {
            for x in min_x..max_x {
                pixels.push(*layer.pixels.get_pixel(x, y));
            }
        }

        Self {
            layer_index,
            rect: Rect::from_min_max(
                egui::pos2(min_x as f32, min_y as f32),
                egui::pos2(max_x as f32, max_y as f32),
            ),
            pixels,
            width,
            height,
        }
    }

    pub fn from_image(
        image: &TiledImage,
        layer_index: usize,
        rect: Rect,
        canvas_width: u32,
        canvas_height: u32,
    ) -> Self {
        // Clamp rect to image bounds
        let min_x = (rect.min.x.floor() as u32).min(canvas_width);
        let min_y = (rect.min.y.floor() as u32).min(canvas_height);
        let max_x = (rect.max.x.ceil() as u32).min(canvas_width);
        let max_y = (rect.max.y.ceil() as u32).min(canvas_height);

        let width = max_x.saturating_sub(min_x);
        let height = max_y.saturating_sub(min_y);

        let mut pixels = Vec::with_capacity((width * height) as usize);

        for y in min_y..max_y {
            for x in min_x..max_x {
                if x < image.width() && y < image.height() {
                    pixels.push(*image.get_pixel(x, y));
                } else {
                    pixels.push(Rgba([0, 0, 0, 0]));
                }
            }
        }

        Self {
            layer_index,
            rect: Rect::from_min_max(
                egui::pos2(min_x as f32, min_y as f32),
                egui::pos2(max_x as f32, max_y as f32),
            ),
            pixels,
            width,
            height,
        }
    }

    pub fn apply(&self, canvas: &mut CanvasState) {
        if self.layer_index >= canvas.layers.len() {
            eprintln!("PixelPatch: layer index {} out of bounds", self.layer_index);
            return;
        }

        let layer = &mut canvas.layers[self.layer_index];

        let min_x = self.rect.min.x as u32;
        let min_y = self.rect.min.y as u32;

        let mut idx = 0;
        for y in 0..self.height {
            for x in 0..self.width {
                let canvas_x = min_x + x;
                let canvas_y = min_y + y;

                if canvas_x < canvas.width && canvas_y < canvas.height && idx < self.pixels.len() {
                    layer.pixels.put_pixel(canvas_x, canvas_y, self.pixels[idx]);
                }
                idx += 1;
            }
        }

        // Invalidate GPU texture cache so the renderer re-uploads the restored pixels.
        layer.sync_deep_pixels_from_preview_region(
            min_x,
            min_y,
            min_x + self.width,
            min_y + self.height,
        );
        layer.invalidate_lod();
        layer.gpu_generation += 1;

        // Mark the affected area as dirty for re-rendering
        canvas.mark_dirty(Some(self.rect));
    }

    pub fn memory_size(&self) -> usize {
        self.pixels.len() * 4 // 4 bytes per RGBA pixel
    }
}

pub struct BrushCommand {
    description: HistoryLabel,
    /// The pixels before the modification (for undo)
    before_patch: PixelPatch,
    /// The pixels after the modification (for redo) - optional, can be recalculated
    after_patch: Option<PixelPatch>,
}

impl BrushCommand {
    pub fn new(
        description: HistoryLabel,
        before_patch: PixelPatch,
        after_patch: PixelPatch,
    ) -> Self {
        Self {
            description,
            before_patch,
            after_patch: Some(after_patch),
        }
    }

    /// Create a brush command storing only the before patch (redo recaptures)
    pub fn with_before_only(description: HistoryLabel, before_patch: PixelPatch) -> Self {
        Self {
            description,
            before_patch,
            after_patch: None,
        }
    }
}

impl Command for BrushCommand {
    fn action(&self) -> HistoryAction {
        self.description.action
    }
    fn undo(&self, canvas: &mut CanvasState) {
        self.before_patch.apply(canvas);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        if let Some(ref after) = self.after_patch {
            after.apply(canvas);
        } else {
            // If no after patch stored, apply before_patch to maintain consistency
            // This can happen if capture failed â€” log and apply best effort
            eprintln!(
                "BrushCommand: no after_patch for redo, re-applying before_patch to maintain state"
            );
            self.before_patch.apply(canvas);
        }
    }

    fn description(&self) -> String {
        self.description.title.clone()
    }

    fn presentation(&self) -> Option<HistoryPresentation> {
        let mut entry = HistoryPresentation::for_command(self);
        entry.detail = Some(format!(
            "{} Ã— {} px bounds",
            self.before_patch.width, self.before_patch.height
        ));
        Some(entry)
    }

    fn memory_size(&self) -> usize {
        self.before_patch.memory_size() + self.after_patch.as_ref().map_or(0, |p| p.memory_size())
    }
}

/// Undo/redo for mask painting strokes (stores mask image before/after).
pub struct LayerMaskCommand {
    description: HistoryLabel,
    layer_index: usize,
    before_mask: Option<TiledImage>,
    after_mask: Option<TiledImage>,
    before_enabled: bool,
    after_enabled: bool,
}

impl LayerMaskCommand {
    pub fn new(
        description: HistoryLabel,
        layer_index: usize,
        before_mask: Option<TiledImage>,
        after_mask: Option<TiledImage>,
        before_enabled: bool,
        after_enabled: bool,
    ) -> Self {
        Self {
            description,
            layer_index,
            before_mask,
            after_mask,
            before_enabled,
            after_enabled,
        }
    }
}

impl Command for LayerMaskCommand {
    fn action(&self) -> HistoryAction {
        self.description.action
    }
    fn undo(&self, canvas: &mut CanvasState) {
        if let Some(layer) = canvas.layers.get_mut(self.layer_index) {
            layer.mask = self.before_mask.clone();
            layer.mask_enabled = self.before_enabled;
        }
        canvas.mark_dirty(None);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        if let Some(layer) = canvas.layers.get_mut(self.layer_index) {
            layer.mask = self.after_mask.clone();
            layer.mask_enabled = self.after_enabled;
        }
        canvas.mark_dirty(None);
    }

    fn description(&self) -> String {
        self.description.title.clone()
    }

    fn memory_size(&self) -> usize {
        self.before_mask.as_ref().map_or(0, |m| m.memory_bytes())
            + self.after_mask.as_ref().map_or(0, |m| m.memory_bytes())
    }
}

// ============================================================================
// LAYER OPERATION COMMAND - For layer add/delete/reorder/opacity changes
// ============================================================================

/// Types of layer operations that can be undone/redone
#[derive(Clone)]
pub enum LayerOperation {
    /// A layer was added at the given index
    Add {
        index: usize,
        runtime_id: uuid::Uuid,
        name: String,
        width: u32,
        height: u32,
        folder_id: Option<u64>,
    },
    /// A layer was deleted (stores the full layer data for restore)
    Delete {
        index: usize,
        runtime_id: uuid::Uuid,
        blend_mode: crate::canvas::BlendMode,
        pixels: TiledImage,
        mask: Option<TiledImage>,
        mask_enabled: bool,
        name: String,
        visible: bool,
        folder_id: Option<u64>,
        opacity: f32,
        content: LayerContent,
        pixel_format: crate::canvas::PixelFormat,
        hdr_metadata: crate::canvas::HdrMetadata,
        source_metadata: crate::canvas::ImageMetadata,
        webp_frame_compression: crate::canvas::WebpFrameCompression,
        deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
    },
    /// Layer was moved from one index to another
    Move { from_index: usize, to_index: usize },
    /// Layer opacity was changed
    Opacity {
        index: usize,
        old_opacity: f32,
        new_opacity: f32,
    },
    /// Layer visibility was toggled
    Visibility { index: usize, was_visible: bool },
    /// Layer was renamed
    Rename {
        index: usize,
        old_name: String,
        new_name: String,
    },
    /// Layer was duplicated (stores the new layer's data for undo)
    Duplicate {
        source_index: usize,
        new_index: usize,
        runtime_id: uuid::Uuid,
        pixels: TiledImage,
        mask: Option<TiledImage>,
        mask_enabled: bool,
        name: String,
        visible: bool,
        folder_id: Option<u64>,
        opacity: f32,
        blend_mode: crate::canvas::BlendMode,
        content: LayerContent,
        pixel_format: crate::canvas::PixelFormat,
        hdr_metadata: crate::canvas::HdrMetadata,
        source_metadata: crate::canvas::ImageMetadata,
        webp_frame_compression: crate::canvas::WebpFrameCompression,
        deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
    },
}

/// Command for layer structure operations
pub struct LayerOpCommand {
    operation: LayerOperation,
    action: HistoryAction,
}

impl LayerOpCommand {
    pub fn new(operation: LayerOperation) -> Self {
        let action = match &operation {
            LayerOperation::Add { .. } => HistoryAction::AddLayer,
            LayerOperation::Delete { .. } => HistoryAction::DeleteLayer,
            LayerOperation::Move {
                from_index,
                to_index,
            } => {
                if to_index > from_index {
                    HistoryAction::MoveLayer
                } else {
                    HistoryAction::MoveLayerDown
                }
            }
            LayerOperation::Opacity { .. } => HistoryAction::LayerOpacity,
            LayerOperation::Visibility { was_visible, .. } => {
                if *was_visible {
                    HistoryAction::HideLayer
                } else {
                    HistoryAction::ShowLayer
                }
            }
            LayerOperation::Rename { .. } => HistoryAction::RenameLayer,
            LayerOperation::Duplicate { .. } => HistoryAction::DuplicateLayer,
        };
        Self::new_for_action(action, operation)
    }

    pub fn new_for_action(action: HistoryAction, operation: LayerOperation) -> Self {
        Self { operation, action }
    }
}

impl Command for LayerOpCommand {
    fn action(&self) -> HistoryAction {
        self.action
    }

    fn undo(&self, canvas: &mut CanvasState) {
        use crate::canvas::Layer;

        match &self.operation {
            LayerOperation::Add { index, .. } => {
                // Undo add = remove the layer
                if *index < canvas.layers.len() {
                    canvas.layers.remove(*index);
                    if canvas.layers.is_empty() {
                        canvas.active_layer_index = 0;
                    } else if canvas.active_layer_index >= canvas.layers.len() {
                        canvas.active_layer_index = canvas.layers.len() - 1;
                    }
                }
            }
            LayerOperation::Delete {
                index,
                runtime_id,
                blend_mode,
                pixels,
                mask,
                mask_enabled,
                name,
                visible,
                opacity,
                content,
                pixel_format,
                hdr_metadata,
                source_metadata,
                webp_frame_compression,
                deep_pixels,
                folder_id,
            } => {
                // Undo delete = restore the layer
                let mut layer = Layer::new(
                    name.clone(),
                    pixels.width(),
                    pixels.height(),
                    Rgba([0, 0, 0, 0]),
                );
                layer.runtime_id = *runtime_id;
                layer.blend_mode = *blend_mode;
                layer.pixels = pixels.clone();
                layer.mask = mask.clone();
                layer.mask_enabled = *mask_enabled;
                layer.visible = *visible;
                layer.folder_id = *folder_id;
                layer.opacity = *opacity;
                layer.content = content.clone();
                layer.pixel_format = *pixel_format;
                layer.hdr_metadata = hdr_metadata.clone();
                layer.source_metadata = source_metadata.clone();
                layer.webp_frame_compression = *webp_frame_compression;
                layer.deep_pixels = deep_pixels.clone();

                let insert_idx = (*index).min(canvas.layers.len());
                canvas.layers.insert(insert_idx, layer);
            }
            LayerOperation::Move {
                from_index,
                to_index,
            } => {
                // Undo move = move back
                if *to_index < canvas.layers.len() {
                    let layer = canvas.layers.remove(*to_index);
                    let insert_idx = (*from_index).min(canvas.layers.len());
                    canvas.layers.insert(insert_idx, layer);
                }
            }
            LayerOperation::Opacity {
                index, old_opacity, ..
            } => {
                if *index < canvas.layers.len() {
                    canvas.layers[*index].opacity = *old_opacity;
                }
            }
            LayerOperation::Visibility { index, was_visible } => {
                if *index < canvas.layers.len() {
                    canvas.layers[*index].visible = *was_visible;
                }
            }
            LayerOperation::Rename {
                index, old_name, ..
            } => {
                if *index < canvas.layers.len() {
                    canvas.layers[*index].name = old_name.clone();
                }
            }
            LayerOperation::Duplicate { new_index, .. } => {
                // Undo duplicate = remove the duplicated layer
                if *new_index < canvas.layers.len() {
                    canvas.layers.remove(*new_index);
                    if canvas.layers.is_empty() {
                        canvas.active_layer_index = 0;
                    } else if canvas.active_layer_index >= canvas.layers.len() {
                        canvas.active_layer_index = canvas.layers.len() - 1;
                    }
                }
            }
        }

        canvas.mark_dirty(None);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        use crate::canvas::Layer;

        match &self.operation {
            LayerOperation::Add {
                index,
                runtime_id,
                name,
                width,
                height,
                folder_id,
            } => {
                // Redo add = add the layer again with its original identity.
                let mut layer = if self.action == HistoryAction::AddTextLayer {
                    Layer::new_text(name.clone(), *width, *height)
                } else {
                    Layer::new(name.clone(), *width, *height, Rgba([0, 0, 0, 0]))
                };
                layer.runtime_id = *runtime_id;
                layer.folder_id = *folder_id;
                let insert_idx = (*index).min(canvas.layers.len());
                canvas.layers.insert(insert_idx, layer);
            }
            LayerOperation::Delete { index, .. } => {
                // Redo delete = remove the layer again
                if *index < canvas.layers.len() {
                    canvas.layers.remove(*index);
                    if canvas.layers.is_empty() {
                        canvas.active_layer_index = 0;
                    } else if canvas.active_layer_index >= canvas.layers.len() {
                        canvas.active_layer_index = canvas.layers.len() - 1;
                    }
                }
            }
            LayerOperation::Move {
                from_index,
                to_index,
            } => {
                // Redo move = move again
                if *from_index < canvas.layers.len() {
                    let layer = canvas.layers.remove(*from_index);
                    let insert_idx = (*to_index).min(canvas.layers.len());
                    canvas.layers.insert(insert_idx, layer);
                }
            }
            LayerOperation::Opacity {
                index, new_opacity, ..
            } => {
                if *index < canvas.layers.len() {
                    canvas.layers[*index].opacity = *new_opacity;
                }
            }
            LayerOperation::Visibility { index, was_visible } => {
                if *index < canvas.layers.len() {
                    canvas.layers[*index].visible = !was_visible;
                }
            }
            LayerOperation::Rename {
                index, new_name, ..
            } => {
                if *index < canvas.layers.len() {
                    canvas.layers[*index].name = new_name.clone();
                }
            }
            LayerOperation::Duplicate {
                runtime_id,
                blend_mode,
                new_index,
                pixels,
                mask,
                mask_enabled,
                name,
                visible,
                opacity,
                content,
                pixel_format,
                hdr_metadata,
                source_metadata,
                webp_frame_compression,
                deep_pixels,
                folder_id,
                ..
            } => {
                // Redo duplicate = restore the duplicated layer
                let mut layer = Layer::new(
                    name.clone(),
                    pixels.width(),
                    pixels.height(),
                    Rgba([0, 0, 0, 0]),
                );
                layer.runtime_id = *runtime_id;
                layer.blend_mode = *blend_mode;
                layer.pixels = pixels.clone();
                layer.mask = mask.clone();
                layer.mask_enabled = *mask_enabled;
                layer.visible = *visible;
                layer.folder_id = *folder_id;
                layer.opacity = *opacity;
                layer.content = content.clone();
                layer.pixel_format = *pixel_format;
                layer.hdr_metadata = hdr_metadata.clone();
                layer.source_metadata = source_metadata.clone();
                layer.webp_frame_compression = *webp_frame_compression;
                layer.deep_pixels = deep_pixels.clone();
                let insert_idx = (*new_index).min(canvas.layers.len());
                canvas.layers.insert(insert_idx, layer);
                canvas.active_layer_index = insert_idx;
            }
        }

        canvas.mark_dirty(None);
    }

    fn description(&self) -> String {
        match &self.operation {
            LayerOperation::Add { name, .. } => format!("Add Layer: {}", name),
            LayerOperation::Delete { name, .. } => format!("Delete Layer: {}", name),
            LayerOperation::Move {
                from_index,
                to_index,
            } => {
                format!("Move Layer {from_index} \u{2192} {to_index}")
            }
            LayerOperation::Opacity {
                index, new_opacity, ..
            } => {
                format!("Layer {} Opacity: {:.0}%", index, new_opacity * 100.0)
            }
            LayerOperation::Visibility { index, was_visible } => {
                if *was_visible {
                    format!("Hide Layer {}", index)
                } else {
                    format!("Show Layer {}", index)
                }
            }
            LayerOperation::Rename {
                old_name, new_name, ..
            } => {
                format!("Rename: {old_name} \u{2192} {new_name}")
            }
            LayerOperation::Duplicate { name, .. } => {
                format!("Duplicate: {}", name)
            }
        }
    }

    fn memory_size(&self) -> usize {
        match &self.operation {
            LayerOperation::Delete {
                pixels, mask, name, ..
            } => pixels.memory_bytes() + mask.as_ref().map_or(0, |m| m.memory_bytes()) + name.len(),
            LayerOperation::Duplicate {
                pixels, mask, name, ..
            } => pixels.memory_bytes() + mask.as_ref().map_or(0, |m| m.memory_bytes()) + name.len(),
            LayerOperation::Add { name, .. } => name.len(),
            LayerOperation::Rename {
                old_name, new_name, ..
            } => old_name.len() + new_name.len(),
            _ => std::mem::size_of::<LayerOperation>(),
        }
    }
}

// ============================================================================
// HISTORY MANAGER - Manages undo/redo stacks with memory limits
// ============================================================================

/// Undo/redo history manager with memory limits.
pub struct HistoryManager {
    identity: u64,
    revision: u64,
    next_entry: u64,
    undo_ids: VecDeque<u64>,
    redo_ids: VecDeque<u64>,
    undo_stack: VecDeque<Box<dyn Command>>,
    redo_stack: VecDeque<Box<dyn Command>>,
    max_history_size: usize,
    /// Optional memory cap in bytes.
    max_memory_bytes: Option<usize>,
    /// Running memory total across both stacks.
    total_memory: usize,
}

impl Default for HistoryManager {
    fn default() -> Self {
        Self::new(50)
    }
}

impl HistoryManager {
    pub fn new(max_history_size: usize) -> Self {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            identity: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            revision: 0,
            next_entry: 0,
            undo_ids: VecDeque::new(),
            redo_ids: VecDeque::new(),
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            max_history_size,
            max_memory_bytes: Some(100 * 1024 * 1024), // 100 MB default limit
            total_memory: 0,
        }
    }

    pub fn push(&mut self, command: Box<dyn Command>) {
        self.revision = self.revision.wrapping_add(1);
        self.next_entry = self.next_entry.wrapping_add(1);
        self.undo_ids.push_back(self.next_entry);
        self.redo_ids.clear();
        // Clear redo stack when a new action is performed
        for cmd in self.redo_stack.drain(..) {
            self.total_memory = self.total_memory.saturating_sub(cmd.memory_size());
        }

        // Add the new command
        self.total_memory += command.memory_size();
        self.undo_stack.push_back(command);

        // Prune old commands if we exceed the limit
        self.prune();
    }

    pub fn undo(&mut self, canvas: &mut CanvasState) -> Option<String> {
        if let Some(command) = self.undo_stack.pop_back() {
            self.revision = self.revision.wrapping_add(1);
            self.redo_ids
                .push_back(self.undo_ids.pop_back().expect("history entry identity"));
            let description = command.description();
            command.undo(canvas);
            self.redo_stack.push_back(command);
            Some(description)
        } else {
            None
        }
    }

    pub fn redo(&mut self, canvas: &mut CanvasState) -> Option<String> {
        if let Some(command) = self.redo_stack.pop_back() {
            self.revision = self.revision.wrapping_add(1);
            self.undo_ids
                .push_back(self.redo_ids.pop_back().expect("history entry identity"));
            let description = command.description();
            command.redo(canvas);
            self.undo_stack.push_back(command);
            Some(description)
        } else {
            None
        }
    }

    pub(crate) fn undo_view_offset(&self, count: usize) -> egui::Vec2 {
        -self
            .undo_stack
            .iter()
            .rev()
            .take(count)
            .fold(egui::Vec2::ZERO, |sum, command| sum + command.view_offset())
    }

    pub(crate) fn redo_view_offset(&self) -> egui::Vec2 {
        self.redo_stack
            .back()
            .map_or(egui::Vec2::ZERO, |command| command.view_offset())
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_description(&self) -> Option<String> {
        self.undo_stack.back().map(|c| c.description())
    }

    pub fn redo_description(&self) -> Option<String> {
        self.redo_stack.back().map(|c| c.description())
    }

    /// Get all undo descriptions (most recent first)
    pub fn undo_history(&self) -> Vec<String> {
        self.undo_stack
            .iter()
            .rev()
            .map(|c| c.description())
            .collect()
    }

    pub fn presentation_history(&self) -> Vec<HistoryPresentation> {
        self.undo_stack
            .iter()
            .rev()
            .map(|c| {
                c.presentation()
                    .unwrap_or_else(|| HistoryPresentation::for_command(c.as_ref()))
            })
            .collect()
    }

    /// Get the current memory usage of the history (O(1) via cached total)
    pub fn memory_usage(&self) -> usize {
        self.total_memory
    }

    /// Prune old commands to stay within limits
    fn prune(&mut self) {
        // Prune by count
        while self.undo_stack.len() > self.max_history_size {
            if let Some(removed) = self.undo_stack.pop_front() {
                self.undo_ids.pop_front();
                self.total_memory = self.total_memory.saturating_sub(removed.memory_size());
            }
        }

        // Prune by memory if limit is set
        if let Some(max_bytes) = self.max_memory_bytes {
            while self.total_memory > max_bytes && self.undo_stack.len() > 1 {
                if let Some(removed) = self.undo_stack.pop_front() {
                    self.undo_ids.pop_front();
                    self.total_memory = self.total_memory.saturating_sub(removed.memory_size());
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.undo_ids.clear();
        self.redo_ids.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.total_memory = 0;
    }

    /// Undo to position `index` in undo_history() (0 = most recent).
    pub fn undo_to(&mut self, index: usize, canvas: &mut CanvasState) {
        // index is how many undos we need to do
        for _ in 0..index {
            if self.can_undo() {
                self.undo(canvas);
            } else {
                break;
            }
        }
    }

    pub fn undo_count(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_count(&self) -> usize {
        self.redo_stack.len()
    }
}

// ============================================================================
// SNAPSHOT COMMAND â€” full-canvas undo for heavy operations (resize, blur, etc.)
// ============================================================================

/// Stores a complete canvas snapshot for undo/redo of destructive operations.
pub struct SnapshotCommand {
    description: HistoryLabel,
    before: CanvasSnapshot,
    after: Option<CanvasSnapshot>,
    view_offset: egui::Vec2,
}

/// A lightweight snapshot of the canvas state (layers + dimensions).
#[derive(Clone)]
pub struct CanvasSnapshot {
    pub guides: crate::canvas::guides::Guides,
    pub resolution: Option<crate::io::resolution::Resolution>,
    pub width: u32,
    pub height: u32,
    pub layers: Vec<LayerSnapshot>,
    pub layer_folders: Vec<LayerFolder>,
    pub next_layer_folder_id: u64,
    pub active_layer_index: usize,
    pub selected_layer_ids: std::collections::HashSet<uuid::Uuid>,
    pub selection_mask: Option<image::GrayImage>,
    pub selection_all: bool,
}

#[derive(Clone)]
pub struct LayerSnapshot {
    pub runtime_id: uuid::Uuid,
    pub name: String,
    pub visible: bool,
    pub folder_id: Option<u64>,
    pub opacity: f32,
    pub blend_mode: crate::canvas::BlendMode,
    pub pixels: TiledImage,
    pub mask: Option<TiledImage>,
    pub mask_enabled: bool,
    pub content: LayerContent,
    pub pixel_format: crate::canvas::PixelFormat,
    pub hdr_metadata: crate::canvas::HdrMetadata,
    pub source_metadata: crate::canvas::ImageMetadata,
    pub webp_frame_compression: crate::canvas::WebpFrameCompression,
    pub deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
}

impl LayerSnapshot {
    pub(crate) fn capture(l: &crate::canvas::Layer) -> Self {
        Self {
            runtime_id: l.runtime_id,
            name: l.name.clone(),
            visible: l.visible,
            folder_id: l.folder_id,
            opacity: l.opacity,
            blend_mode: l.blend_mode,
            pixels: l.pixels.clone(),
            mask: l.mask.clone(),
            mask_enabled: l.mask_enabled,
            content: l.content.clone(),
            pixel_format: l.pixel_format,
            hdr_metadata: l.hdr_metadata.clone(),
            source_metadata: l.source_metadata.clone(),
            webp_frame_compression: l.webp_frame_compression,
            deep_pixels: l.deep_pixels.clone(),
        }
    }

    pub(crate) fn to_layer(&self) -> crate::canvas::Layer {
        let mut layer = crate::canvas::Layer::new(
            self.name.clone(),
            self.pixels.width(),
            self.pixels.height(),
            Rgba([0, 0, 0, 0]),
        );
        layer.runtime_id = self.runtime_id;
        layer.pixels = self.pixels.clone();
        layer.visible = self.visible;
        layer.folder_id = self.folder_id;
        layer.opacity = self.opacity;
        layer.blend_mode = self.blend_mode;
        layer.mask = self.mask.clone();
        layer.mask_enabled = self.mask_enabled;
        layer.content = self.content.clone();
        layer.pixel_format = self.pixel_format;
        layer.hdr_metadata = self.hdr_metadata.clone();
        layer.source_metadata = self.source_metadata.clone();
        layer.webp_frame_compression = self.webp_frame_compression;
        layer.deep_pixels = self.deep_pixels.clone();
        layer
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.pixels.memory_bytes()
            + self.mask.as_ref().map_or(0, TiledImage::memory_bytes)
            + self.deep_pixels.as_ref().map_or(0, |pixels| match pixels {
                crate::experimental::DeepRgbaBuffer::U8(values) => values.len(),
                crate::experimental::DeepRgbaBuffer::U16(values)
                | crate::experimental::DeepRgbaBuffer::F16(values) => values.len() * 2,
                crate::experimental::DeepRgbaBuffer::F32(values) => values.len() * 4,
            })
            + self.name.len()
    }
}

impl CanvasSnapshot {
    pub fn capture(state: &CanvasState) -> Self {
        Self {
            guides: state.guides.clone(),
            resolution: state.resolution,
            width: state.width,
            height: state.height,
            active_layer_index: state.active_layer_index,
            selected_layer_ids: state.selected_layer_ids.clone(),
            selection_mask: state.selection_mask.clone(),
            selection_all: state.selection_all,
            layer_folders: state.layer_folders.clone(),
            next_layer_folder_id: state.next_layer_folder_id,
            layers: state.layers.iter().map(LayerSnapshot::capture).collect(),
        }
    }

    pub fn restore_into(&self, state: &mut CanvasState) {
        state.guides = self.guides.clone();
        state.resolution = self.resolution;
        state.width = self.width;
        state.height = self.height;
        state.active_layer_index = self.active_layer_index;
        state
            .selected_layer_ids
            .clone_from(&self.selected_layer_ids);
        state.layer_folders = self.layer_folders.clone();
        state.next_layer_folder_id = self.next_layer_folder_id;
        state.gpu_layers_invalid = true;
        state.layers.clear();
        state
            .layers
            .extend(self.layers.iter().map(LayerSnapshot::to_layer));
        state.selection_mask = self.selection_mask.clone();
        state.selection_all = self.selection_all;
        state.composite_cache = None;
        state.clear_preview_state();
        state.invalidate_selection_overlay();
        state.selection_overlay_texture = None;
        state.mark_dirty(None);
    }

    fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.pixels.memory_bytes() + layer.name.len())
            .sum()
    }
}

impl SnapshotCommand {
    /// Create a snapshot command. Call BEFORE performing the operation.
    /// After the operation, call `set_after()`.
    pub fn new(description: HistoryLabel, state: &CanvasState) -> Self {
        Self {
            description,
            before: CanvasSnapshot::capture(state),
            after: None,
            view_offset: egui::Vec2::ZERO,
        }
    }

    /// Capture the "after" state. Call this AFTER the operation completes.
    pub fn set_after(&mut self, state: &CanvasState) {
        self.after = Some(CanvasSnapshot::capture(state));
    }

    pub fn from_snapshots(
        description: HistoryLabel,
        before: CanvasSnapshot,
        after: CanvasSnapshot,
    ) -> Self {
        Self {
            description,
            before,
            after: Some(after),
            view_offset: egui::Vec2::ZERO,
        }
    }

    pub(crate) fn with_view_offset(mut self, offset: egui::Vec2) -> Self {
        self.view_offset = offset;
        self
    }
}

impl Command for SnapshotCommand {
    fn view_offset(&self) -> egui::Vec2 {
        self.view_offset
    }

    fn action(&self) -> HistoryAction {
        self.description.action
    }
    fn undo(&self, canvas: &mut CanvasState) {
        self.before.restore_into(canvas);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        if let Some(ref after) = self.after {
            after.restore_into(canvas);
        }
    }

    fn description(&self) -> String {
        self.description.title.clone()
    }

    fn memory_size(&self) -> usize {
        self.before.memory_bytes() + self.after.as_ref().map_or(0, |a| a.memory_bytes())
    }
}

// ============================================================================
// SINGLE-LAYER SNAPSHOT â€” efficient undo for single-layer operations
// ============================================================================

/// Captures only the active layer's pixels and metadata before/after an
/// operation. For a 5-layer 4K image, this stores ~66MB instead of ~330MB.
pub struct SingleLayerSnapshotCommand {
    description: HistoryLabel,
    layer_index: usize,
    before_pixels: TiledImage,
    after_pixels: Option<TiledImage>,
    before_mask: Option<TiledImage>,
    after_mask: Option<TiledImage>,
    before_mask_enabled: bool,
    after_mask_enabled: bool,
    before_opacity: f32,
    after_opacity: f32,
    before_blend_mode: crate::canvas::BlendMode,
    after_blend_mode: crate::canvas::BlendMode,
    before_content: LayerContent,
    after_content: LayerContent,
    before_pixel_format: crate::canvas::PixelFormat,
    after_pixel_format: crate::canvas::PixelFormat,
    before_hdr_metadata: crate::canvas::HdrMetadata,
    after_hdr_metadata: crate::canvas::HdrMetadata,
    before_source_metadata: crate::canvas::ImageMetadata,
    after_source_metadata: crate::canvas::ImageMetadata,
    before_webp_frame_compression: crate::canvas::WebpFrameCompression,
    after_webp_frame_compression: crate::canvas::WebpFrameCompression,
    before_deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
    after_deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
}

impl SingleLayerSnapshotCommand {
    /// Create before performing the operation. Call `set_after()` when done.
    pub fn new(description: HistoryLabel, state: &CanvasState) -> Self {
        Self::new_for_layer(description, state, state.active_layer_index)
    }

    /// Create for a specific layer index (when the active layer may differ from
    /// the layer being modified, e.g., dialog commits store layer_idx at open time).
    pub fn new_for_layer(description: HistoryLabel, state: &CanvasState, layer_idx: usize) -> Self {
        let safe_idx = if state.layers.is_empty() {
            0
        } else {
            layer_idx.min(state.layers.len() - 1)
        };
        let (
            before_pixels,
            before_mask,
            before_mask_enabled,
            before_opacity,
            before_blend_mode,
            before_content,
            before_pixel_format,
            before_hdr_metadata,
            before_source_metadata,
            before_webp_frame_compression,
            before_deep_pixels,
        ) = if let Some(layer) = state.layers.get(safe_idx) {
            (
                layer.pixels.clone(),
                layer.mask.clone(),
                layer.mask_enabled,
                layer.opacity,
                layer.blend_mode,
                layer.content.clone(),
                layer.pixel_format,
                layer.hdr_metadata.clone(),
                layer.source_metadata.clone(),
                layer.webp_frame_compression,
                layer.deep_pixels.clone(),
            )
        } else {
            (
                TiledImage::new(1, 1),
                None,
                true,
                1.0,
                crate::canvas::BlendMode::Normal,
                LayerContent::Raster,
                crate::canvas::PixelFormat::RgbaU8,
                crate::canvas::HdrMetadata::default(),
                crate::canvas::ImageMetadata::default(),
                crate::canvas::WebpFrameCompression::default(),
                None,
            )
        };
        Self {
            description,
            layer_index: safe_idx,
            before_pixels,
            after_pixels: None,
            before_mask,
            after_mask: None,
            before_mask_enabled,
            after_mask_enabled: before_mask_enabled,
            before_opacity,
            after_opacity: before_opacity,
            before_blend_mode,
            after_blend_mode: before_blend_mode,
            before_content: before_content.clone(),
            after_content: before_content,
            before_pixel_format,
            after_pixel_format: before_pixel_format,
            before_hdr_metadata: before_hdr_metadata.clone(),
            after_hdr_metadata: before_hdr_metadata,
            before_source_metadata: before_source_metadata.clone(),
            after_source_metadata: before_source_metadata,
            before_webp_frame_compression,
            after_webp_frame_compression: before_webp_frame_compression,
            before_deep_pixels: before_deep_pixels.clone(),
            after_deep_pixels: before_deep_pixels,
        }
    }

    /// Capture the layer's state after the operation.
    pub fn set_after(&mut self, state: &CanvasState) {
        if let Some(layer) = state.layers.get(self.layer_index) {
            self.after_pixels = Some(layer.pixels.clone());
            self.after_mask = layer.mask.clone();
            self.after_mask_enabled = layer.mask_enabled;
            self.after_opacity = layer.opacity;
            self.after_blend_mode = layer.blend_mode;
            self.after_content = layer.content.clone();
            self.after_pixel_format = layer.pixel_format;
            self.after_hdr_metadata = layer.hdr_metadata.clone();
            self.after_source_metadata = layer.source_metadata.clone();
            self.after_webp_frame_compression = layer.webp_frame_compression;
            self.after_deep_pixels = layer.deep_pixels.clone();
        }
    }
}

impl Command for SingleLayerSnapshotCommand {
    fn action(&self) -> HistoryAction {
        self.description.action
    }
    fn undo(&self, canvas: &mut CanvasState) {
        if let Some(layer) = canvas.layers.get_mut(self.layer_index) {
            layer.pixels = self.before_pixels.clone();
            layer.mask = self.before_mask.clone();
            layer.mask_enabled = self.before_mask_enabled;
            layer.opacity = self.before_opacity;
            layer.blend_mode = self.before_blend_mode;
            layer.content = self.before_content.clone();
            layer.pixel_format = self.before_pixel_format;
            layer.hdr_metadata = self.before_hdr_metadata.clone();
            layer.source_metadata = self.before_source_metadata.clone();
            layer.webp_frame_compression = self.before_webp_frame_compression;
            layer.deep_pixels = self.before_deep_pixels.clone();
        }
        canvas.mark_dirty(None);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        if let Some(ref after) = self.after_pixels
            && let Some(layer) = canvas.layers.get_mut(self.layer_index)
        {
            layer.pixels = after.clone();
            layer.mask = self.after_mask.clone();
            layer.mask_enabled = self.after_mask_enabled;
            layer.opacity = self.after_opacity;
            layer.blend_mode = self.after_blend_mode;
            layer.content = self.after_content.clone();
            layer.pixel_format = self.after_pixel_format;
            layer.hdr_metadata = self.after_hdr_metadata.clone();
            layer.source_metadata = self.after_source_metadata.clone();
            layer.webp_frame_compression = self.after_webp_frame_compression;
            layer.deep_pixels = self.after_deep_pixels.clone();
        }
        canvas.mark_dirty(None);
    }

    fn description(&self) -> String {
        self.description.title.clone()
    }

    fn memory_size(&self) -> usize {
        self.before_pixels.memory_bytes()
            + self.before_mask.as_ref().map_or(0, |m| m.memory_bytes())
            + self.after_pixels.as_ref().map_or(0, |p| p.memory_bytes())
            + self.after_mask.as_ref().map_or(0, |m| m.memory_bytes())
    }
}

// ============================================================================
// TEXT LAYER EDIT COMMAND â€” ultra-light undo for text layer vector data
// ============================================================================

/// Lightweight undo command for text layer edits.
/// Stores only vector data (TextLayerData, typically 1â€“50 KB) instead of
/// rasterized pixels (~66 MB for a single 4K layer). ~1000Ã— more efficient.
pub struct TextLayerEditCommand {
    description: HistoryLabel,
    layer_index: usize,
    before: crate::ops::text_layer::TextLayerData,
    after: Option<crate::ops::text_layer::TextLayerData>,
}

impl TextLayerEditCommand {
    /// Create before the text edit operation. Call `set_after()` when done.
    pub fn new(description: HistoryLabel, layer_index: usize, state: &CanvasState) -> Self {
        let before = if let Some(layer) = state.layers.get(layer_index)
            && let LayerContent::Text(ref td) = layer.content
        {
            td.clone()
        } else {
            crate::ops::text_layer::TextLayerData::default()
        };
        Self {
            description,
            layer_index,
            before,
            after: None,
        }
    }

    /// Create from an already-captured TextLayerData snapshot.
    pub fn new_from(
        description: HistoryLabel,
        layer_index: usize,
        before: crate::ops::text_layer::TextLayerData,
    ) -> Self {
        Self {
            description,
            layer_index,
            before,
            after: None,
        }
    }

    /// Capture the text layer's state after the edit.
    pub fn set_after(&mut self, state: &CanvasState) {
        if let Some(layer) = state.layers.get(self.layer_index)
            && let LayerContent::Text(ref td) = layer.content
        {
            self.after = Some(td.clone());
        }
    }

    /// Set the "after" state from an already-captured TextLayerData.
    pub fn set_after_from(&mut self, after: crate::ops::text_layer::TextLayerData) {
        self.after = Some(after);
    }
}

impl Command for TextLayerEditCommand {
    fn action(&self) -> HistoryAction {
        self.description.action
    }
    fn undo(&self, canvas: &mut CanvasState) {
        if let Some(layer) = canvas.layers.get_mut(self.layer_index) {
            layer.content = LayerContent::Text(self.before.clone());
            // Mark dirty so rasterization is triggered before next composite
            if let LayerContent::Text(ref mut td) = layer.content {
                td.mark_dirty();
            }
            layer.invalidate_lod();
            layer.gpu_generation += 1;
        }
        canvas.mark_dirty(None);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        if let Some(ref after) = self.after
            && let Some(layer) = canvas.layers.get_mut(self.layer_index)
        {
            layer.content = LayerContent::Text(after.clone());
            if let LayerContent::Text(ref mut td) = layer.content {
                td.mark_dirty();
            }
            layer.invalidate_lod();
            layer.gpu_generation += 1;
        }
        canvas.mark_dirty(None);
    }

    fn description(&self) -> String {
        self.description.title.clone()
    }

    fn memory_size(&self) -> usize {
        // Estimate: struct overhead + serialized sizes of TextLayerData
        // TextLayerData is mostly Vec<TextBlock> with string data â€” typically 1-50KB
        let before_size = self
            .before
            .blocks
            .iter()
            .map(|b| b.runs.iter().map(|r| r.text.len() + 100).sum::<usize>() + 200)
            .sum::<usize>()
            + 200;
        let after_size = self.after.as_ref().map_or(0, |a| {
            a.blocks
                .iter()
                .map(|b| b.runs.iter().map(|r| r.text.len() + 100).sum::<usize>() + 200)
                .sum::<usize>()
                + 200
        });
        before_size + after_size
    }
}

// ============================================================================
// SELECTION COMMAND - Undo/redo for selection mask changes
// ============================================================================

/// Command that stores the selection-mask state before and after an operation.
/// The `Arc<image::GrayImage>` wrapper lets before/after share heap storage cheaply.
pub struct SelectionCommand {
    description: HistoryLabel,
    before: Option<Arc<image::GrayImage>>,
    after: Option<Arc<image::GrayImage>>,
    before_all: bool,
    after_all: bool,
}

impl SelectionCommand {
    pub fn new(
        description: HistoryLabel,
        before: Option<image::GrayImage>,
        after: Option<image::GrayImage>,
    ) -> Self {
        Self::new_states(description, before, false, after, false)
    }

    pub fn new_states(
        description: HistoryLabel,
        before: Option<image::GrayImage>,
        before_all: bool,
        after: Option<image::GrayImage>,
        after_all: bool,
    ) -> Self {
        Self {
            description,
            before: before.map(Arc::new),
            after: after.map(Arc::new),
            before_all,
            after_all,
        }
    }

    pub fn new_all(
        description: HistoryLabel,
        before: Option<image::GrayImage>,
        before_all: bool,
    ) -> Self {
        Self::new_states(description, before, before_all, None, true)
    }
}

impl Command for SelectionCommand {
    fn action(&self) -> HistoryAction {
        self.description.action
    }
    fn undo(&self, canvas: &mut CanvasState) {
        canvas.selection_mask = self.before.as_ref().map(|a| (**a).clone());
        canvas.selection_all = self.before_all;
        canvas.invalidate_selection_overlay();
    }

    fn redo(&self, canvas: &mut CanvasState) {
        canvas.selection_mask = self.after.as_ref().map(|a| (**a).clone());
        canvas.selection_all = self.after_all;
        canvas.invalidate_selection_overlay();
    }

    fn description(&self) -> String {
        self.description.title.clone()
    }

    fn memory_size(&self) -> usize {
        fn mask_size(m: &Option<Arc<image::GrayImage>>) -> usize {
            m.as_ref()
                .map(|a| (a.width() * a.height()) as usize)
                .unwrap_or(0)
        }
        mask_size(&self.before) + mask_size(&self.after)
    }
}

// ============================================================================
// CUT SELECTION COMMAND - one layer plus semantic selection state
// ============================================================================

pub struct CutSelectionCommand {
    layer_index: usize,
    before_pixels: TiledImage,
    after_pixels: Option<TiledImage>,
    before_content: LayerContent,
    after_content: Option<LayerContent>,
    before_selection: Option<image::GrayImage>,
    before_selection_all: bool,
}

impl CutSelectionCommand {
    pub fn new(state: &CanvasState) -> Option<Self> {
        let layer = state.layers.get(state.active_layer_index)?;
        Some(Self {
            layer_index: state.active_layer_index,
            before_pixels: layer.pixels.clone(),
            after_pixels: None,
            before_content: layer.content.clone(),
            after_content: None,
            before_selection: state.selection_mask.clone(),
            before_selection_all: state.selection_all,
        })
    }

    pub fn set_after(&mut self, state: &CanvasState) {
        if let Some(layer) = state.layers.get(self.layer_index) {
            self.after_pixels = Some(layer.pixels.clone());
            self.after_content = Some(layer.content.clone());
        }
    }
}

impl Command for CutSelectionCommand {
    fn action(&self) -> HistoryAction {
        HistoryAction::Cut
    }
    fn undo(&self, canvas: &mut CanvasState) {
        if let Some(layer) = canvas.layers.get_mut(self.layer_index) {
            layer.pixels = self.before_pixels.clone();
            layer.content = self.before_content.clone();
        }
        canvas.selection_mask = self.before_selection.clone();
        canvas.selection_all = self.before_selection_all;
        canvas.invalidate_selection_overlay();
        canvas.mark_dirty(None);
    }

    fn redo(&self, canvas: &mut CanvasState) {
        if let (Some(layer), Some(pixels)) = (
            canvas.layers.get_mut(self.layer_index),
            self.after_pixels.as_ref(),
        ) {
            layer.pixels = pixels.clone();
            if let Some(content) = self.after_content.as_ref() {
                layer.content = content.clone();
            }
        }
        canvas.clear_selection();
        canvas.mark_dirty(None);
    }

    fn description(&self) -> String {
        "Cut Selection".to_owned()
    }

    fn memory_size(&self) -> usize {
        self.before_pixels.memory_bytes()
            + self
                .after_pixels
                .as_ref()
                .map_or(0, TiledImage::memory_bytes)
            + self
                .before_selection
                .as_ref()
                .map_or(0, |mask| mask.as_raw().len())
    }
}

// ============================================================================
// HISTORY PANEL - UI for displaying history
// ============================================================================

#[derive(Default)]
pub struct HistoryPanel {
    show_memory_info: bool,
    cached_key: Option<(u64, u64)>,
    cached_entries: Vec<HistoryPresentation>,
    latest_id: Option<u64>,
    insertion_start: Option<f64>,
}

impl HistoryPanel {
    pub fn show(&mut self, ui: &mut egui::Ui, history: &HistoryManager) {
        ui.horizontal(|ui| {
            ui.label(crate::i18n::format_translation(
                "ui.undo_0_redo_1",
                &[
                    ("0", format!("{}", history.undo_count())),
                    ("1", format!("{}", history.redo_count())),
                ],
            ));

            if ui
                .small_button("â„¹")
                .on_hover_text(crate::t!("ui.show_memory_info"))
                .clicked()
            {
                self.show_memory_info = !self.show_memory_info;
            }
        });

        if self.show_memory_info {
            let mem_usage = history.memory_usage();
            let mem_mb = mem_usage as f64 / (1024.0 * 1024.0);
            ui.label(crate::i18n::format_translation(
                "ui.memory_0_mb",
                &[("0", format!("{:.2}", mem_mb))],
            ));
        }

        // Show recent history entries
        egui::ScrollArea::vertical().show(ui, |ui| {
            let history_items = history.undo_history();

            if history_items.is_empty() {
                ui.label(crate::t!("ui.no_history"));
            } else {
                for (i, desc) in history_items.iter().enumerate() {
                    let label = if i == 0 {
                        format!("â–¶ {}", crate::i18n::translate_english(desc)) // Current state indicator
                    } else {
                        format!("  {}", crate::i18n::translate_english(desc))
                    };
                    ui.label(label);
                }
            }
        });
    }

    /// Show with mutable history (for interactive undo in the panel)
    pub fn show_interactive(
        &mut self,
        ui: &mut egui::Ui,
        history: &mut HistoryManager,
        assets: &Assets,
        theme: &crate::theme::Theme,
    ) -> Option<usize> {
        let mut requested_revert = None;
        let now = ui.input(|i| i.time);
        let key = (history.identity, history.revision);
        if self.cached_key != Some(key) {
            let latest = history.undo_ids.back().copied();
            let same_document = self.cached_key.is_some_and(|k| k.0 == key.0);
            let inserted =
                same_document && latest.is_some_and(|id| self.latest_id.is_none_or(|old| id > old));
            self.insertion_start = (inserted
                && theme.history_animations
                && crate::ui::polish::duration(ui.ctx(), crate::ui::polish::MotionKind::Rows)
                    > 0.0)
                .then_some(now);
            self.cached_entries = history.presentation_history();
            self.cached_key = Some(key);
            self.latest_id = latest;
        }
        if crate::ui::polish::duration(ui.ctx(), crate::ui::polish::MotionKind::Rows) == 0.0 {
            self.insertion_start = None;
        }
        let progress = self.insertion_start.map_or(1.0, |start| {
            ((now - start)
                / crate::ui::polish::duration(ui.ctx(), crate::ui::polish::MotionKind::Rows)
                    .max(0.001) as f64)
                .clamp(0.0, 1.0) as f32
        });
        let progress = 1.0 - (1.0 - progress).powi(3);
        if progress < 1.0 && theme.history_animations {
            ui.ctx().request_repaint();
        } else {
            self.insertion_start = None;
        }
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let items = &self.cached_entries;
                if items.is_empty() {
                    ui.add_space(5.0);
                    ui.label(
                        egui::RichText::new(crate::t!("ui.history_will_appear_here_as_you_edit"))
                            .size(11.0)
                            .color(theme.text_muted),
                    );
                    ui.add_space(10.0);
                    let placeholder_height =
                        ((ui.available_height() - 2.0 * ui.spacing().item_spacing.y) / 3.0)
                            .clamp(32.0, 46.0);
                    for (i, icon) in [Icon::Brush, Icon::Fill, Icon::RectSelect]
                        .into_iter()
                        .enumerate()
                    {
                        Self::card(
                            ui,
                            assets,
                            theme,
                            &HistoryPresentation {
                                action: HistoryAction::Custom,
                                title: String::new(),
                                icon,
                                detail: None,
                            },
                            false,
                            Some(i),
                            placeholder_height,
                            1.0,
                        );
                    }
                } else {
                    let mut revert = None;
                    let at_top = ui.cursor().min.y >= ui.clip_rect().top() - 1.0;
                    let insertion = if at_top && theme.history_animations {
                        progress
                    } else {
                        1.0
                    };
                    ui.add_space(-(1.0 - insertion) * (46.0 + ui.spacing().item_spacing.y));
                    for (i, entry) in items.iter().enumerate() {
                        let response = Self::card(
                            ui,
                            assets,
                            theme,
                            entry,
                            i == 0,
                            None,
                            46.0,
                            if i == 0 { insertion } else { 1.0 },
                        );
                        if i > 0 && response.clicked() {
                            revert = Some(i);
                        }
                        if i > 0 {
                            response.on_hover_text(crate::t!("ui.click_to_revert_to_this_state"));
                        }
                    }
                    if let Some(index) = revert {
                        requested_revert = Some(index);
                    }
                }
            });
        requested_revert
    }

    fn card(
        ui: &mut egui::Ui,
        assets: &Assets,
        theme: &crate::theme::Theme,
        entry: &HistoryPresentation,
        current: bool,
        skeleton: Option<usize>,
        height: f32,
        visibility: f32,
    ) -> egui::Response {
        let empty = skeleton.is_some();
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), height),
            if empty {
                egui::Sense::hover()
            } else {
                egui::Sense::click()
            },
        );
        if !ui.is_rect_visible(rect) {
            return response;
        }
        let mut painter = ui.painter().clone();
        painter.multiply_opacity(visibility);
        let p = &painter;
        let opacity = if empty {
            theme.history_placeholder_opacity
        } else {
            1.0
        };
        let rail_x = rect.left() + 7.0;
        p.line_segment(
            [
                egui::pos2(rail_x, rect.top()),
                egui::pos2(rail_x, rect.bottom() + ui.spacing().item_spacing.y),
            ],
            egui::Stroke::new(
                1.0,
                theme.separator_color.gamma_multiply(if empty {
                    (opacity * 2.5).min(1.0)
                } else {
                    1.0
                }),
            ),
        );
        let dot = egui::pos2(rail_x, rect.center().y);
        p.circle_filled(
            dot,
            4.0,
            if current {
                theme.accent
            } else {
                theme.border_color.gamma_multiply(if empty {
                    (opacity * 2.5).min(1.0)
                } else {
                    1.0
                })
            },
        );
        let card = egui::Rect::from_min_max(rect.min + egui::vec2(19.0, 0.0), rect.max);
        let fill = if current {
            theme.accent_faint
        } else if response.hovered() && !empty {
            theme.button_hover
        } else {
            theme.bg2
        };
        p.rect_filled(
            card,
            theme.history_rounding as u8,
            fill.gamma_multiply(if empty {
                (opacity * 2.0).min(1.0)
            } else {
                0.65
            }),
        );
        let badge = egui::Rect::from_center_size(
            egui::pos2(card.left() + 21.0, card.center().y),
            egui::Vec2::splat((height - 12.0).min(28.0)),
        );
        p.rect_filled(
            badge,
            theme.badge_rounding as u8,
            (if current || skeleton == Some(0) {
                theme.accent_faint
            } else {
                theme.bg3
            })
            .gamma_multiply(if empty { (opacity * 3.0).min(1.0) } else { 1.0 }),
        );
        if let Some(texture) = assets.get_texture(entry.icon) {
            p.image(
                texture.id(),
                badge.shrink(4.0),
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE.gamma_multiply(opacity),
            );
        } else if !empty {
            p.text(
                badge.center(),
                egui::Align2::CENTER_CENTER,
                entry.icon.emoji(),
                egui::FontId::proportional(14.0),
                theme.text_color,
            );
        }
        let text_left = badge.right() + 9.0;
        if empty {
            for (dy, width) in [(-7.0, 0.8), (8.0, 0.43)] {
                let bar = egui::Rect::from_min_size(
                    egui::pos2(text_left, card.center().y + dy),
                    egui::vec2(((card.right() - text_left - 10.0) * width).max(0.0), 7.0),
                );
                p.rect_filled(
                    bar,
                    theme.widget_rounding.min(4.0) as u8,
                    theme.text_muted.gamma_multiply(opacity),
                );
            }
        } else {
            let width = (card.right() - text_left - 9.0).max(1.0);
            let title_y = if entry.detail.is_some() {
                card.center().y - 6.0
            } else {
                card.center().y
            };
            let mut job = egui::text::LayoutJob::simple(
                crate::i18n::translate_english(&entry.title),
                egui::FontId::proportional(11.0),
                theme.text_color,
                width,
            );
            job.wrap.max_rows = 1;
            job.wrap.break_anywhere = true;
            let galley = p.layout_job(job);
            p.galley(
                egui::pos2(text_left, title_y - galley.size().y / 2.0),
                galley,
                theme.text_color,
            );
            if let Some(detail) = &entry.detail {
                let mut job = egui::text::LayoutJob::simple(
                    detail.clone(),
                    egui::FontId::proportional(9.0),
                    theme.text_muted,
                    width,
                );
                job.wrap.max_rows = 1;
                job.wrap.break_anywhere = true;
                let galley = p.layout_job(job);
                p.galley(
                    egui::pos2(text_left, card.center().y + 1.0),
                    galley,
                    theme.text_muted,
                );
            }
        }
        if current {
            p.rect_stroke(
                card,
                theme.history_rounding as u8,
                egui::Stroke::new(0.8, theme.accent),
                egui::StrokeKind::Inside,
            );
        }
        response
    }
}

#[cfg(test)]
mod mega_pass_history_tests {
    use super::*;

    #[test]
    fn identities_survive_pruning_undo_and_redo() {
        let mut history = HistoryManager::new(2);
        let mut canvas = CanvasState::new(2, 2);
        for _ in 0..3 {
            history.push(Box::new(MarkerCommand::new(
                crate::components::history::HistoryAction::Brush.label("Brush Stroke"),
            )));
        }
        assert_eq!(
            history.undo_ids.iter().copied().collect::<Vec<_>>(),
            vec![2, 3]
        );
        let revision = history.revision;
        history.undo(&mut canvas);
        assert_eq!(history.undo_ids.back(), Some(&2));
        assert_eq!(history.redo_ids.back(), Some(&3));
        history.redo(&mut canvas);
        assert_eq!(history.undo_ids.back(), Some(&3));
        assert!(history.revision > revision);
        history.undo(&mut canvas);
        history.push(Box::new(MarkerCommand::new(
            crate::components::history::HistoryAction::Fill.label("Fill"),
        )));
        assert_eq!(history.undo_ids.back(), Some(&4));
        assert!(history.redo_ids.is_empty());
        history.clear();
        assert!(history.undo_ids.is_empty());
    }

    #[test]
    fn insertion_animation_runs_at_history_limit_and_then_stops() {
        let ctx = egui::Context::default();
        let mut panel = HistoryPanel::default();
        let mut history = HistoryManager::new(2);
        let mut canvas = CanvasState::new(2, 2);
        let assets = Assets::default();
        let theme = crate::theme::Theme::default();
        let mut draw = |time, panel: &mut HistoryPanel, history: &mut HistoryManager| {
            let _ = ctx.run_ui(
                egui::RawInput {
                    time: Some(time),
                    ..Default::default()
                },
                |ui| {
                    if let Some(index) = panel.show_interactive(ui, history, &assets, &theme) {
                        history.undo_to(index, &mut canvas);
                    }
                },
            );
        };
        history.push(Box::new(MarkerCommand::new(
            crate::components::history::HistoryAction::Brush.label("Brush Stroke"),
        )));
        history.push(Box::new(MarkerCommand::new(
            crate::components::history::HistoryAction::Fill.label("Fill"),
        )));
        draw(0.0, &mut panel, &mut history);
        assert!(panel.insertion_start.is_none());
        history.push(Box::new(MarkerCommand::new(
            crate::components::history::HistoryAction::Brush.label("Brush Stroke"),
        )));
        draw(0.1, &mut panel, &mut history);
        assert!(panel.insertion_start.is_some());
        assert_eq!(panel.cached_entries.len(), 2);
        draw(0.3, &mut panel, &mut history);
        assert!(panel.insertion_start.is_none());
    }

    #[test]
    fn switching_documents_has_a_distinct_cache_identity() {
        assert_ne!(
            HistoryManager::new(2).identity,
            HistoryManager::new(2).identity
        );
    }
}
