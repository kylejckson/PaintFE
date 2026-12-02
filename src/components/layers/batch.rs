use crate::components::history::{Command, HistoryLabel, LayerSnapshot};

struct LayerStackPosition {
    active: usize,
    selected: HashSet<uuid::Uuid>,
    folders: Vec<crate::canvas::LayerFolder>,
    editing_mask: bool,
}

impl LayerStackPosition {
    fn capture(state: &CanvasState) -> Self {
        Self {
            active: state.active_layer_index,
            selected: state.selected_layer_ids.clone(),
            folders: state.layer_folders.clone(),
            editing_mask: state.edit_layer_mask,
        }
    }

    fn restore(&self, state: &mut CanvasState) {
        state.active_layer_index = self.active;
        state.selected_layer_ids.clone_from(&self.selected);
        state.layer_folders.clone_from(&self.folders);
        state.edit_layer_mask = self.editing_mask;
        state.text_editing_layer = None;
        state.clear_preview_state();
        state.gpu_layers_invalid = true;
        state.mark_dirty(None);
    }
}

struct LayerStackBatchCommand {
    label: HistoryLabel,
    before: LayerStackPosition,
    after: LayerStackPosition,
    removed: Vec<(usize, LayerSnapshot)>,
    inserted: Vec<(usize, LayerSnapshot)>,
}

impl LayerStackBatchCommand {
    fn replace(
        state: &mut CanvasState,
        remove: &[(usize, LayerSnapshot)],
        insert: &[(usize, LayerSnapshot)],
        position: &LayerStackPosition,
    ) {
        for (index, layer) in remove.iter().rev() {
            debug_assert_eq!(state.layers[*index].runtime_id, layer.runtime_id);
            state.layers.remove(*index);
        }
        for (index, layer) in insert {
            state.layers.insert(*index, layer.to_layer());
        }
        position.restore(state);
    }
}

impl Command for LayerStackBatchCommand {
    fn undo(&self, state: &mut CanvasState) {
        Self::replace(state, &self.inserted, &self.removed, &self.before);
    }

    fn redo(&self, state: &mut CanvasState) {
        Self::replace(state, &self.removed, &self.inserted, &self.after);
    }

    fn description(&self) -> String {
        self.label.title.clone()
    }
    fn action(&self) -> HistoryAction {
        self.label.action
    }
    fn memory_size(&self) -> usize {
        self.removed
            .iter()
            .chain(&self.inserted)
            .map(|(_, layer)| layer.memory_bytes())
            .sum()
    }
}

impl LayersPanel {
    pub(crate) fn duplicate_target_layers(
        &mut self,
        row: usize,
        state: &mut CanvasState,
        history: &mut HistoryManager,
    ) {
        let targets = state.layer_action_targets(row);
        if targets.len() <= 1 {
            self.duplicate_layer(row, state, history);
            return;
        }
        let before = LayerStackPosition::capture(state);
        let insert = targets.last().unwrap() + 1;
        let copies: Vec<_> = targets
            .iter()
            .map(|&index| Self::clone_layer_for_duplicate(&state.layers[index]))
            .collect();
        state.selected_layer_ids = copies.iter().map(|layer| layer.runtime_id).collect();
        let primary = targets.iter().position(|&index| index == row).unwrap_or(0);
        state.layers.splice(insert..insert, copies);
        for folder in &mut state.layer_folders {
            if let Some(anchor) = &mut folder.insert_above_layer
                && *anchor >= insert
            {
                *anchor += targets.len();
            }
        }
        state.active_layer_index = insert + primary;
        state.edit_layer_mask = false;
        let inserted = (insert..insert + targets.len())
            .map(|index| (index, LayerSnapshot::capture(&state.layers[index])))
            .collect();
        let command = LayerStackBatchCommand {
            label: HistoryAction::DuplicateLayer.label("Duplicate Layers"),
            before,
            after: LayerStackPosition::capture(state),
            removed: Vec::new(),
            inserted,
        };
        self.finish_layer_stack_batch(state, history, command);
    }

    fn delete_target_layers(
        &mut self,
        row: usize,
        state: &mut CanvasState,
        history: &mut HistoryManager,
    ) {
        let targets = state.layer_action_targets(row);
        if targets.len() <= 1 {
            self.delete_layer(row, state, history);
            return;
        }
        let before = LayerStackPosition::capture(state);
        let removed = targets
            .iter()
            .map(|&index| (index, LayerSnapshot::capture(&state.layers[index])))
            .collect();
        self.remove_batch_rows(state, &targets);
        state.active_layer_index = row
            .saturating_sub(targets.partition_point(|&index| index < row))
            .min(state.layers.len().saturating_sub(1));
        state.selected_layer_ids.clear();
        if let Some(layer) = state.layers.get(state.active_layer_index) {
            state.selected_layer_ids.insert(layer.runtime_id);
        }
        state.edit_layer_mask = false;
        let command = LayerStackBatchCommand {
            label: HistoryAction::DeleteLayer.label("Delete Layers"),
            before,
            after: LayerStackPosition::capture(state),
            removed,
            inserted: Vec::new(),
        };
        self.finish_layer_stack_batch(state, history, command);
    }

    fn remove_batch_rows(&mut self, state: &mut CanvasState, indices: &[usize]) {
        for folder in &mut state.layer_folders {
            if let Some(anchor) = &mut folder.insert_above_layer {
                *anchor -= indices.partition_point(|&index| index < *anchor);
            }
        }
        for &index in indices.iter().rev() {
            state.layers.remove(index);
        }
        state.text_editing_layer = None;
        state.clear_preview_state();
        self.pending_deleted_layer = indices.first().copied();
    }

    fn finish_layer_stack_batch(
        &mut self,
        state: &mut CanvasState,
        history: &mut HistoryManager,
        command: LayerStackBatchCommand,
    ) {
        self.thumbnail_cache.clear();
        self.pending_gpu_clear = true;
        state.gpu_layers_invalid = true;
        state.mark_dirty(None);
        history.push(Box::new(command));
    }

    fn set_selected_visibility(
        &self,
        targets: &[usize],
        visible: bool,
        state: &mut CanvasState,
        history: &mut HistoryManager,
    ) {
        let label = if visible {
            HistoryAction::ShowLayer.label("Show Layers")
        } else {
            HistoryAction::HideLayer.label("Hide Layers")
        };
        let mut commands = Vec::new();
        for &index in targets {
            let layer = &mut state.layers[index];
            if layer.visible != visible {
                let was_visible = layer.visible;
                layer.visible = visible;
                commands.push(LayerOpCommand::new(LayerOperation::Visibility {
                    index,
                    was_visible,
                }));
            }
        }
        if commands.len() == 1 && targets.len() == 1 {
            history.push(Box::new(commands.pop().unwrap()));
        } else if !commands.is_empty() {
            history.push(Box::new(
                crate::components::history::VisibilityBatchCommand { label, commands },
            ));
        }
        self.mark_full_dirty(state);
    }

    pub(crate) fn can_merge_selected(state: &CanvasState, targets: &[usize]) -> bool {
        targets.len() > 1
            && targets.windows(2).all(|pair| pair[1] == pair[0] + 1)
            && targets.iter().all(|&index| {
                let layer = &state.layers[index];
                matches!(layer.content, LayerContent::Raster)
                    && state.layer_effectively_visible(index)
                    && layer.folder_id == state.layers[targets[0]].folder_id
                    && layer.opacity == 1.0
                    && layer.blend_mode == BlendMode::Normal
                    && layer.mask.is_none()
                    && layer.pixel_format == crate::canvas::PixelFormat::RgbaU8
                    && layer.deep_pixels.is_none()
            })
    }

    fn request_merge_target_layers(
        &mut self,
        row: usize,
        state: &mut CanvasState,
        history: &mut HistoryManager,
    ) {
        let targets = state.layer_action_targets(row);
        let tiles: usize = targets
            .iter()
            .skip(1)
            .map(|&index| state.layers[index].pixels.chunk_count())
            .sum();
        if targets.len() > 1 && tiles > 64 {
            if Self::can_merge_selected(state, &targets) {
                self.pending_app_action = Some(LayerAppAction::MergeSelected(
                    targets
                        .iter()
                        .map(|&index| state.layers[index].runtime_id)
                        .collect(),
                ));
            }
        } else {
            self.merge_target_layers(row, state, history);
        }
    }

    pub(crate) fn render_selected_merge(
        mut layers: impl Iterator<Item = TiledImage>,
        cancel: &std::sync::atomic::AtomicBool,
        mut layer_finished: impl FnMut(),
    ) -> Option<TiledImage> {
        let mut result = layers.next()?;
        layer_finished();
        for top in layers {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            for (tile_x, tile_y) in top.chunk_keys() {
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                let Some(tile) = top.get_chunk(tile_x, tile_y) else {
                    continue;
                };
                let base = result.ensure_chunk_mut(tile_x, tile_y);
                for (base_pixel, top_pixel) in base.pixels_mut().zip(tile.pixels()) {
                    if top_pixel[3] != 0 {
                        *base_pixel = CanvasState::blend_pixel_static(
                            *base_pixel,
                            *top_pixel,
                            BlendMode::Normal,
                            1.0,
                        );
                    }
                }
            }
            layer_finished();
        }
        Some(result)
    }

    fn merge_target_layers(
        &mut self,
        row: usize,
        state: &mut CanvasState,
        history: &mut HistoryManager,
    ) {
        let targets = state.layer_action_targets(row);
        if targets.len() <= 1 {
            self.merge_down(row, state, history);
            return;
        }
        if !Self::can_merge_selected(state, &targets) {
            return;
        }
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let sources = targets
            .iter()
            .map(|&index| state.layers[index].pixels.clone());
        if let Some(result) = Self::render_selected_merge(sources, &cancel, || {}) {
            self.complete_selected_merge(state, history, &targets, result);
        }
    }

    pub(crate) fn complete_selected_merge(
        &mut self,
        state: &mut CanvasState,
        history: &mut HistoryManager,
        targets: &[usize],
        result: TiledImage,
    ) {
        let before = LayerStackPosition::capture(state);
        let removed = targets
            .iter()
            .map(|&index| (index, LayerSnapshot::capture(&state.layers[index])))
            .collect();
        let bottom_index = targets[0];
        state.layers[bottom_index].pixels = result;
        self.remove_batch_rows(state, &targets[1..]);
        state.active_layer_index = bottom_index;
        state.edit_layer_mask = false;
        state.selected_layer_ids = [state.layers[bottom_index].runtime_id]
            .into_iter()
            .collect();
        let command = LayerStackBatchCommand {
            label: HistoryAction::MergeDown.label("Merge Selected Layers"),
            before,
            after: LayerStackPosition::capture(state),
            removed,
            inserted: vec![(
                bottom_index,
                LayerSnapshot::capture(&state.layers[bottom_index]),
            )],
        };
        self.finish_layer_stack_batch(state, history, command);
    }
}

#[cfg(test)]
mod batch_stack_tests {
    use super::*;

    fn fixture() -> CanvasState {
        let mut state = CanvasState::new(8, 8);
        state.layers[0].name = "Bottom".into();
        for (name, colour) in [
            ("One", [70, 90, 120, 200]),
            ("Two", [150, 20, 70, 150]),
            ("Three", [210, 80, 120, 255]),
        ] {
            state
                .layers
                .push(Layer::new(name.into(), 8, 8, Rgba(colour)));
        }
        state.active_layer_index = 1;
        state
    }

    fn select(state: &mut CanvasState, indices: &[usize]) {
        state.active_layer_index = indices[0];
        state.selected_layer_ids = indices
            .iter()
            .map(|&index| state.layers[index].runtime_id)
            .collect();
    }

    #[test]
    fn batch_stack_duplicate_reorder_visibility_and_delete_keep_identity_and_folder() {
        let mut state = fixture();
        let mut panel = LayersPanel::default();
        let mut history = HistoryManager::new(20);
        panel.add_layer_folder(&mut state, &mut history);
        let folder = state.layer_folders[0].id;
        state.layers[1].folder_id = Some(folder);
        state.layers[1].ensure_mask();
        state.layers[1].opacity = 0.5;
        state.layers[1].blend_mode = BlendMode::Multiply;
        select(&mut state, &[1, 3]);
        let initial_history = history.undo_count();
        panel.duplicate_target_layers(1, &mut state, &mut history);
        assert_eq!(history.undo_count(), initial_history + 1);
        assert_eq!(state.layers[4].folder_id, Some(folder));
        assert_eq!(state.layers[4].blend_mode, BlendMode::Multiply);
        assert!(state.layers[4].mask.is_some());
        assert_eq!(state.layers[5].name, "Three copy");
        assert_ne!(state.layers[1].runtime_id, state.layers[4].runtime_id);
        let ids = state.selected_layer_ids.clone();
        history.undo(&mut state);
        history.redo(&mut state);
        assert_eq!(state.selected_layer_ids, ids);

        let group = state.layer_action_targets(state.active_layer_index);
        let indices = panel
            .move_layer_group(group, 0, Some(folder), &mut state, &mut history)
            .unwrap();
        assert_eq!(indices, vec![0, 1]);
        assert_eq!(
            state.layer_action_targets(state.active_layer_index),
            indices
        );
        assert!(
            indices
                .iter()
                .all(|&index| state.layers[index].folder_id == Some(folder))
        );
        state.layers[0].visible = false;
        panel.set_selected_visibility(&indices, false, &mut state, &mut history);
        assert!(!state.layers[0].visible && !state.layers[1].visible);
        history.undo(&mut state);
        assert!(!state.layers[0].visible && state.layers[1].visible);

        panel.delete_target_layers(0, &mut state, &mut history);
        assert!(
            !state
                .layers
                .iter()
                .any(|layer| ids.contains(&layer.runtime_id))
        );
        history.undo(&mut state);
        assert_eq!(state.selected_layer_ids, ids);
        assert_eq!(state.layers[1].folder_id, Some(folder));
    }

    #[test]
    fn batch_stack_merge_validates_and_preserves_composite_and_undo() {
        let mut state = fixture();
        let mut panel = LayersPanel::default();
        let mut history = HistoryManager::new(20);
        select(&mut state, &[0, 2]);
        assert!(!LayersPanel::can_merge_selected(&state, &[0, 2]));
        panel.merge_target_layers(0, &mut state, &mut history);
        assert_eq!(history.undo_count(), 0);
        select(&mut state, &[0, 1, 2]);
        state.layers[1].ensure_mask();
        assert!(!LayersPanel::can_merge_selected(&state, &[0, 1, 2]));
        state.layers[1].mask = None;
        state.layers[3].visible = false;
        let before = state.composite_committed();
        let selection = state.selected_layer_ids.clone();
        panel.merge_target_layers(0, &mut state, &mut history);
        assert_eq!(state.layers.len(), 2);
        assert_eq!(before, state.composite_committed());
        assert_eq!(history.undo_count(), 1);
        history.undo(&mut state);
        assert_eq!(state.layers.len(), 4);
        assert_eq!(state.selected_layer_ids, selection);
        history.redo(&mut state);
        assert_eq!(state.layers.len(), 2);
    }
}
