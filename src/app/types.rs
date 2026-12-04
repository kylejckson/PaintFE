struct PreviewJob {
    project_id: uuid::Uuid,
    current_time: f64,
    description: crate::components::history::HistoryLabel,
    layer_idx: usize,
    original_pixels: TiledImage,
    original_flat: image::RgbaImage,
    token: u64,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    filter: Box<dyn FnOnce(&image::RgbaImage) -> Result<image::RgbaImage, String> + Send>,
}

pub struct FilterResult {
    pub revision: Option<(u64, u64)>,
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub error: Option<String>,
    /// Stable identity, so closing/reordering tabs cannot redirect this result.
    pub project_id: uuid::Uuid,
    /// Index of the layer that was processed.
    pub layer_idx: usize,
    /// The original pixels before the filter (for undo snapshot).
    pub original_pixels: TiledImage,
    /// The processed full-resolution pixels.
    pub result_pixels: TiledImage,
    /// Human-readable name for the undo history entry.
    pub description: crate::components::history::HistoryLabel,
    /// Non-zero for live-preview jobs; result is discarded when token != current preview_job_token.
    pub preview_token: u64,
}

/// Result delivered from a background canvas-wide operation (resize image/canvas).
/// Unlike `FilterResult` which targets a single layer, this carries all layers.
pub struct CanvasOpResult {
    pub project_id: uuid::Uuid,
    pub revision: (u64, u64),
    pub error: Option<String>,
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub guides: crate::canvas::guides::Guides,
    /// Snapshot of the canvas state before the operation (for undo).
    pub before: crate::components::history::CanvasSnapshot,
    /// The processed layers (one `TiledImage` per layer, in order).
    pub result_layers: Vec<TiledImage>,
    /// New canvas dimensions after the operation.
    pub new_width: u32,
    pub new_height: u32,
    /// Human-readable name for the undo history entry.
    pub description: crate::components::history::HistoryLabel,
}

// ============================================================================
// ASYNC IO PIPELINE — background image loading / saving
// ============================================================================

/// Action from the Filter > Custom context menu
enum CustomScriptAction {
    Run(usize),
    Edit(usize),
    Delete(usize),
}

struct PendingPasteRequest {
    image: RgbaImage,
    target_project_id: uuid::Uuid,
    cursor_canvas: Option<(f32, f32)>,
    source_center: Option<egui::Pos2>,
    use_source_center: bool,
    overwrite_transparent_pixels: bool,
    overwrite_mask: Option<image::GrayImage>,
}

/// A dropped image awaiting the user's choice in the per-file import dialog.
#[derive(Clone)]
struct PendingImport {
    bytes: std::sync::Arc<Vec<u8>>,
    name: String,
    /// Native source, retained for normal document opening and Save As defaults.
    source_path: Option<PathBuf>,
    /// Image dimensions when known (0 × 0 = not decoded yet).
    width: u32,
    height: u32,
}

/// Non-destructive session state for interactive whole-canvas straightening.
struct StraightenSession {
    project_id: uuid::Uuid,
    preview: RgbaImage,
    angle_degrees: f32,
    interpolation: crate::ops::transform::Interpolation,
    drag_start: Option<(egui::Pos2, f32)>,
    generation: u64,
}

/// Result delivered from a background IO thread.
pub enum IoResult {
    BytesDecoded {
        decoded: image::DynamicImage,
        name_hint: Option<String>,
    },
    ImportReady {
        bytes: Vec<u8>,
        path: PathBuf,
        width: u32,
        height: u32,
    },
    /// An image file was decoded and tiled, ready to become a new project.
    ImageLoaded {
        resolution: Option<crate::io::resolution::Resolution>,
        tiled: TiledImage,
        pixel_format: crate::canvas::PixelFormat,
        deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
        hdr_metadata: crate::canvas::HdrMetadata,
        width: u32,
        height: u32,
        path: std::path::PathBuf,
        format: SaveFormat,
    },
    /// Image decoding failed.
    LoadFailed {
        path: Option<std::path::PathBuf>,
        error: String,
    },
    /// Save results target a stable document identity; metadata remains in save_jobs.
    SaveFinished {
        project_id: uuid::Uuid,
        result: Result<(), String>,
    },
    /// Animated file opened: first frame loaded as a project with this ID,
    /// remaining frames arrive separately.
    AnimatedLoaded {
        resolution: Option<crate::io::resolution::Resolution>,
        tiled: TiledImage,
        width: u32,
        height: u32,
        path: std::path::PathBuf,
        format: SaveFormat,
        fps: f32,
        frame_count: u32,
    },
    /// Additional animation frames decoded in background — append as layers
    /// to the project matching `path`.
    AnimatedFramesLoaded {
        path: std::path::PathBuf,
        frames: Vec<(TiledImage, String)>, // (pixels, layer_name)
    },
    /// A .pfe project file was loaded in background — carries full multi-layer state.
    PfeLoaded {
        canvas_state: CanvasState,
        path: std::path::PathBuf,
    },
    /// An imported project. Its original path is not a save target.
    ImportedProject {
        canvas_state: CanvasState,
        path: std::path::PathBuf,
        notice: Option<String>,
    },
}

pub struct PaintFEApp {
    // Multi-Document State
    projects: Vec<Project>,
    active_project_index: usize,
    untitled_counter: usize,

    // Shared Canvas Renderer
    canvas: Canvas,

    // Shared File Handler (for dialogs)
    file_handler: FileHandler,

    // UI Components
    tools_panel: tools::ToolsPanel,
    layers_panel: layers::LayersPanel,
    colors_panel: colors::ColorsPanel,
    palette_panel: palette::PalettePanel,
    history_panel: history::HistoryPanel,

    // Dialogs
    new_file_dialog: NewFileDialog,
    save_file_dialog: SaveFileDialog,
    settings_window: SettingsWindow,
    guide_dialog_open: bool,
    /// Web only: first-run welcome/beta-disclaimer popup, shown once per
    /// browser (dismissal persisted to localStorage).
    #[cfg(target_arch = "wasm32")]
    show_welcome_popup: bool,

    // Assets & Settings
    assets: Assets,
    settings: AppSettings,

    // Theme & Floating Windows
    theme: Theme,
    window_visibility: WindowVisibility,

    // Modal dialog system (at most one open at a time)
    active_dialog: ActiveDialog,

    // Paste overlay (floating pasted image being manipulated)
    paste_overlay: Option<PasteOverlay>,
    straighten_session: Option<StraightenSession>,
    next_straighten_generation: u64,
    pending_paste_request: Option<PendingPasteRequest>,
    /// Per-file queue of dropped images awaiting the import dialog.
    pending_import_queue: Vec<PendingImport>,
    /// When checked in the import dialog, the choice applies to the whole queue.
    import_apply_to_all: bool,
    /// Retained while an oversized import pauses an apply-to-all batch.
    import_batch_choice: Option<usize>,
    /// Oversized "add as layer" import awaiting the expand/keep/cancel choice.
    pending_oversized_import: Option<PendingImport>,
    clipboard_paste_receiver:
        Option<mpsc::Receiver<Option<crate::ops::clipboard::ClipboardImageForPaste>>>,
    pending_clipboard_cursor: Option<(f32, f32)>,
    paste_transform_undo: Vec<crate::ops::clipboard::PasteOverlayTransform>,
    paste_transform_redo: Vec<crate::ops::clipboard::PasteOverlayTransform>,
    move_pixels_before: Option<crate::components::history::CanvasSnapshot>,

    // Move-selection drag state (tracks screen-space mouse for translating the mask)
    move_sel_dragging: bool,
    move_sel_last_canvas: Option<(i32, i32)>,
    move_sel_handle: Option<crate::ops::shapes::ShapeHandle>,
    move_sel_start_mask: Option<image::GrayImage>,
    move_sel_start_bounds: Option<(u32, u32, u32, u32)>,
    move_sel_preserved_ratio: Option<f32>,
    move_sel_ratio_lock_active: bool,
    pending_selection_reassert: Option<image::GrayImage>,

    // Floating panel edge tracking: store offset from screen edge so panels
    // move with window resizes while still being user-draggable.
    layers_panel_right_offset: Option<(f32, f32)>, // (offset_from_right, y)
    layers_panel_size: Option<(f32, f32)>,
    history_panel_right_offset: Option<(f32, f32)>, // (offset_from_right, offset_from_bottom)
    history_panel_size: Option<(f32, f32)>,
    colors_panel_pos: Option<(f32, f32)>, // (x, offset_from_bottom)
    palette_panel_size: Option<(f32, f32)>,
    palette_panel_pos: Option<(f32, f32)>, // (x, y)
    tools_panel_size: Option<(f32, f32)>,
    tools_panel_pos: Option<(f32, f32)>, // (x, y) absolute
    last_screen_size: (f32, f32),
    ui_cursor_blocking_rects: Vec<egui::Rect>,
    ui_cursor_blocking_rects_next: Vec<egui::Rect>,
    ui_pointer_capture_active: bool,

    // True while a MovePixels overlay is active.
    is_move_pixels_active: bool,
    // True when pointer is currently over the floating Layers window.
    is_pointer_over_layers_panel: bool,

    // Async filter pipeline
    filter_sender: mpsc::Sender<FilterResult>,
    filter_receiver: mpsc::Receiver<FilterResult>,
    layer_batch_dialog: Option<LayerBatchDialog>,
    layer_batch_job: Option<LayerBatchJob>,
    /// When > 0, a background filter job is in progress; show spinner.
    pending_filter_jobs: usize,
    background_removal_pending: bool,
    filter_error: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    layer_export_receiver: Option<std::sync::mpsc::Receiver<Result<(), String>>>,
    /// Time when filter operations started (for elapsed time display)
    filter_ops_start_time: Option<f64>,
    /// Human-readable description of the currently running filter operation.
    filter_status_description: String,
    /// Monotonically-increasing token; preview jobs carrying an older token are discarded on receipt.
    preview_job_token: u64,
    /// Cancellation flag for the current preview job; set to true before spawning a new one.
    filter_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    operation_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    preview_job_running: bool,
    pending_preview: Option<PreviewJob>,

    // Async canvas-wide operation pipeline (resize image/canvas)
    canvas_op_sender: mpsc::Sender<CanvasOpResult>,
    canvas_op_receiver: mpsc::Receiver<CanvasOpResult>,

    // Async IO pipeline (background image load / save)
    io_sender: mpsc::Sender<IoResult>,
    io_receiver: mpsc::Receiver<IoResult>,
    /// When > 0, a background IO job is in progress; show spinner.
    pending_io_ops: usize,
    /// Time when IO operations started (for elapsed time display)
    io_ops_start_time: Option<f64>,
    /// Whether ONNX Runtime is available (both DLL and model configured + DLL probed OK)
    onnx_available: bool,
    /// Coalesced asynchronous runtime/model availability checks.
    onnx_availability: crate::ops::ai::AvailabilityProbe,

    // Script editor
    script_editor: script_editor::ScriptEditorPanel,
    script_right_offset: Option<(f32, f32)>,
    script_sender: mpsc::Sender<ScriptMessage>,
    script_receiver: mpsc::Receiver<ScriptMessage>,
    /// Custom script effects registered in Filter > Custom
    custom_scripts: Vec<script_editor::CustomScriptEffect>,
    /// Backup of layer pixels before script execution (for restore on error)
    script_original_pixels: Option<(uuid::Uuid, usize, TiledImage, u64)>,
    plugin_modal_open: bool,

    /// Project index pending close confirmation (unsaved-changes dialog)
    pending_close_index: Option<usize>,

    /// True when we are showing the "exit with unsaved projects?" dialog.
    pending_exit: bool,
    /// True after the user confirmed "Exit without Saving" — suppresses the dialog on the
    /// next close_requested so the OS close actually goes through.
    force_exit: bool,

    save_sequence: Option<SaveSequence>,
    save_warning: Option<SaveWarning>,
    save_dialog_target: Option<uuid::Uuid>,
    save_jobs: std::collections::HashMap<uuid::Uuid, SaveJob>,

    /// Instant of the last auto-save tick (used to measure the interval).
    last_autosave: crate::time_compat::Instant,

    /// True only on the very first update() call — used to send a reliable Maximized command.
    first_frame: bool,

    /// Last window title sent to the viewport. Viewport commands request a
    /// repaint in egui 0.35, so they must only be sent when the value changes —
    /// otherwise every frame schedules the next one and the app never idles.
    last_viewport_title: Option<String>,
    /// Last OS theme sent to the viewport (see `last_viewport_title`).
    last_viewport_theme: Option<egui::SystemTheme>,

    // Single-instance IPC: file paths sent from other PaintFE invocations
    ipc_receiver: mpsc::Receiver<PathBuf>,
    deferred_ipc_files: std::collections::VecDeque<PathBuf>,
    /// File paths to open on the first update() frame (from positional CLI args).
    pending_startup_files: Vec<PathBuf>,
    /// Paths currently being opened asynchronously so duplicate drop events
    /// cannot spawn duplicate projects before the first load completes.
    pending_open_paths: HashSet<PathBuf>,
    /// True when startup files have been queued and the initial blank project
    /// should be auto-closed once the first real file finishes loading.
    close_initial_blank: bool,

    prev_ctrl_c_down: bool,
    prev_ctrl_x_down: bool,
    prev_ctrl_v_down: bool,
    prev_enter_down: bool,
    prev_escape_down: bool,
    prev_vk_c_press_count: u64,
    prev_vk_x_press_count: u64,
    prev_vk_v_press_count: u64,
    prev_vk_enter_press_count: u64,
    prev_vk_escape_press_count: u64,
    palette_reposition_settle_frames: u8,
    palette_startup_target_pos: Option<(f32, f32)>,
    last_tool_settings_fingerprint: u64,
    last_window_state_fingerprint: u64,
    last_window_state_observed_fingerprint: u64,
    window_state_dirty: bool,
    last_window_state_change_time: f64,
    last_paste_trigger_time: f64,
}

/// Discover a system CJK font at runtime (for Japanese, Korean, Chinese support).
/// Returns `(font_name, font_bytes)` if found.
pub(crate) fn discover_system_cjk_font(language: &str) -> Option<(String, Vec<u8>)> {
    // Common CJK font paths to try, ordered by quality/coverage
    let candidates: &[(&str, &[&str])] = &[
        #[cfg(target_os = "windows")]
        (
            "system_cjk",
            &[
                // Noto Sans CJK (if user installed it)
                "C:\\Windows\\Fonts\\NotoSansCJK-Regular.ttc",
                "C:\\Windows\\Fonts\\NotoSansCJKsc-Regular.otf",
                // Microsoft YaHei (best quality CJK on Windows, covers CJK Unified)
                "C:\\Windows\\Fonts\\msyh.ttc",
                "C:\\Windows\\Fonts\\msyh.ttf",
                // Yu Gothic (good JP coverage)
                "C:\\Windows\\Fonts\\YuGothR.ttc",
                "C:\\Windows\\Fonts\\YuGothM.ttc",
                // Malgun Gothic (Korean)
                "C:\\Windows\\Fonts\\malgun.ttf",
                // SimSun (Chinese fallback, older but widely available)
                "C:\\Windows\\Fonts\\simsun.ttc",
                // MS Gothic (JP fallback)
                "C:\\Windows\\Fonts\\msgothic.ttc",
                // Meiryo (JP)
                "C:\\Windows\\Fonts\\meiryo.ttc",
            ],
        ),
        #[cfg(target_os = "linux")]
        (
            "system_cjk",
            &[
                // Noto Sans CJK (most common on Linux)
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/OTF/NotoSansCJK-Regular.ttc",
                // WenQuanYi (common Chinese font on Linux)
                "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
                "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                // Droid Sans Fallback
                "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
                "/usr/share/fonts/droid/DroidSansFallbackFull.ttf",
            ],
        ),
        #[cfg(target_os = "macos")]
        (
            "system_cjk",
            &[
                // STHeiti — Apple's Traditional Chinese system font (best TC coverage)
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
                // Songti — Apple's serif Chinese font (good TC fallback)
                "/System/Library/Fonts/Supplemental/Songti.ttc",
                // Hiragino Sans — Japanese system font (good kanji coverage)
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                // Hiragino Gothic — Japanese (fallback)
                "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
                "/System/Library/Fonts/HiraginoSans-W3.ttc",
                // Arial Unicode — last resort
                "/Library/Fonts/Arial Unicode.ttf",
            ],
        ),
    ];

    for (name, paths) in candidates {
        for path in *paths {
            if let Ok(data) = std::fs::read(path)
                && data.len() > 100
            {
                // Check the requested script instead of accepting an unrelated CJK font.
                #[cfg(not(target_arch = "wasm32"))]
                if !crate::services::optional_packs::font_covers(&data, language) {
                    continue;
                }
                #[cfg(target_arch = "wasm32")]
                let _ = language;
                return Some((name.to_string(), data));
            }
        }
    }
    None
}
