use crate::config::keybindings::KeyBindings;
use crate::theme::{AccentColors, ThemeMode, ThemeOverrides, ThemePreset, UiDensity};
use egui::Color32;
use std::path::PathBuf;

/// Zoom filter mode for canvas rendering
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZoomFilterMode {
    /// Smooth (LINEAR) - better for zoomed out, may show edge artifacts on transparency
    Linear,
    /// Sharp (NEAREST) - pixel-perfect, no artifacts
    Nearest,
}

impl ZoomFilterMode {
    pub fn name(&self) -> String {
        match self {
            ZoomFilterMode::Linear => t!("zoom_filter_mode.linear"),
            ZoomFilterMode::Nearest => t!("zoom_filter_mode.nearest"),
        }
    }

    pub fn all() -> &'static [ZoomFilterMode] {
        &[ZoomFilterMode::Linear, ZoomFilterMode::Nearest]
    }
}

/// Canvas ruler appearance. Missing colors inherit the current theme.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RulerSettings {
    pub monospace: bool,
    pub font_size: f32,
    pub compact_vertical: bool,
    pub vertical_scale: f32,
    pub minor_ticks: bool,
    pub text_color: Option<[u8; 3]>,
    pub tick_color: Option<[u8; 3]>,
    pub background_color: Option<[u8; 3]>,
    pub opacity: f32,
    pub background_opacity: f32,
}
impl Default for RulerSettings {
    fn default() -> Self {
        Self {
            monospace: true,
            font_size: 9.0,
            compact_vertical: true,
            vertical_scale: 0.8,
            minor_ticks: true,
            text_color: None,
            tick_color: None,
            background_color: None,
            opacity: 1.0,
            background_opacity: 0.75,
        }
    }
}
impl RulerSettings {
    pub fn normalize(&mut self) {
        self.font_size = if self.font_size.is_finite() {
            self.font_size.clamp(8.0, 24.0)
        } else {
            9.0
        };
        self.vertical_scale = if self.vertical_scale.is_finite() {
            self.vertical_scale.clamp(0.6, 1.0)
        } else {
            0.8
        };
        for (opacity, default) in [
            (&mut self.opacity, 1.0),
            (&mut self.background_opacity, 0.75),
        ] {
            *opacity = if opacity.is_finite() {
                opacity.clamp(0.0, 1.0)
            } else {
                default
            };
        }
    }
    pub fn font(&self) -> egui::FontId {
        egui::FontId::new(
            self.font_size,
            if self.monospace {
                egui::FontFamily::Monospace
            } else {
                egui::FontFamily::Proportional
            },
        )
    }
    pub fn vertical_font(&self) -> egui::FontId {
        let mut font = self.font();
        if self.compact_vertical {
            font.size = (font.size * self.vertical_scale).max(6.0);
        }
        font
    }
}

/// Appearance of the horizontal tool-options bar. Kept separate from keybindings.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ToolShelfSettings {
    pub docked: bool,
    /// None uses the layout default (90% floating, 100% docked).
    pub opacity: Option<f32>,
    pub top_separator: Option<[u8; 3]>,
    pub separator_opacity: f32,
    pub top: f32,
    pub left: f32,
    pub right: f32,
    pub link_sides: bool,
    pub padding_x: f32,
    pub padding_y: f32,
}

impl Default for ToolShelfSettings {
    fn default() -> Self {
        Self {
            docked: false,
            opacity: None,
            top_separator: None,
            separator_opacity: 1.0,
            top: 8.0,
            left: 12.0,
            right: 12.0,
            link_sides: true,
            padding_x: 10.0,
            padding_y: 5.0,
        }
    }
}

impl ToolShelfSettings {
    pub fn effective_opacity(&self) -> f32 {
        self.opacity
            .unwrap_or(if self.docked { 1.0 } else { 0.9 })
            .clamp(0.0, 1.0)
    }

    pub fn normalize(&mut self) {
        self.separator_opacity = if self.separator_opacity.is_finite() {
            self.separator_opacity.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let defaults = Self::default();
        for (value, fallback) in [
            (&mut self.top, defaults.top),
            (&mut self.left, defaults.left),
            (&mut self.right, defaults.right),
            (&mut self.padding_x, defaults.padding_x),
            (&mut self.padding_y, defaults.padding_y),
        ] {
            *value = if value.is_finite() {
                value.clamp(0.0, 64.0)
            } else {
                fallback
            };
        }
        self.opacity = self
            .opacity
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 1.0));
        if self.link_sides {
            self.right = self.left;
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ToolsPaletteSettings {
    pub hidden: Vec<String>,
    pub mode: String,
    pub columns: usize,
    pub animate_resize: bool,
}
impl Default for ToolsPaletteSettings {
    fn default() -> Self {
        Self {
            hidden: Vec::new(),
            mode: "auto".into(),
            columns: 3,
            animate_resize: true,
        }
    }
}
impl ToolsPaletteSettings {
    pub fn normalize(&mut self) {
        self.columns = self.columns.clamp(1, 26);
        if !matches!(self.mode.as_str(), "auto" | "column" | "row" | "grid") {
            self.mode = "auto".into();
        }
        self.hidden.sort();
        self.hidden.dedup();
    }
}

/// Application settings that persist across sessions
#[derive(Clone, Debug)]
pub struct AppSettings {
    pub dialog_preferences: crate::ui::dialogs::remember::DialogPreferences,
    pub ui_polish: crate::ui::polish::PolishSettings,
    pub glass: crate::ui::glass::GlassSettings,
    pub automation: crate::services::automation_config::AutomationSettings,
    pub workspace: crate::ui::workspace::WorkspaceSettings,
    pub workspace_profiles: Vec<crate::ui::workspace::WorkspaceLayout>,
    /// Theme mode (Light or Dark)
    pub theme_mode: ThemeMode,
    /// Active accent preset
    pub theme_preset: ThemePreset,
    /// Custom accent colors (used when preset == Custom)
    pub custom_accent: AccentColors,
    /// Preferred GPU adapter name (e.g. \"NVIDIA RTX 3080\")
    pub preferred_gpu: String,
    /// Pixel grid display mode
    pub pixel_grid_mode: PixelGridMode,
    /// Pixel grid outline color (dual-stroke black outline)
    pub pixel_grid_outline_color: Color32,
    /// Pixel grid center color (dual-stroke white center)
    pub pixel_grid_center_color: Color32,
    /// Pixel grid opacity multiplier (1.0 = configured colors at full strength).
    pub pixel_grid_opacity: f32,
    /// Draw the pixel grid as dashed lines instead of solid dual strokes.
    pub pixel_grid_dashed: bool,
    /// Selection outline (marching ants / border) opacity multiplier.
    pub selection_outline_opacity: f32,
    pub selection_stripe_color: Color32,
    pub selection_stripe_alpha: u8,
    /// Preset colors shown for layer folders.
    pub folder_color_palette: [Color32; 8],
    /// Maximum number of undo steps
    pub max_undo_steps: usize,
    pub middle_click_close_tabs: bool,
    pub tooltip_delay: f32,
    /// None follows the current theme's subtle text color.
    pub resize_grip_color: Option<Color32>,
    pub resize_grip_opacity: f32,
    pub ruler: RulerSettings,
    pub last_export_format: String,
    pub export_options: std::collections::BTreeMap<String, crate::io::export::ExportOptions>,
    pub last_export_directory: String,
    pub recent_files: Vec<String>,
    /// Auto-save interval in minutes (0 = disabled)
    pub auto_save_minutes: u32,
    /// Neon glow mode – accent-colored shadows in dark theme
    pub neon_mode: bool,
    /// Zoom filter mode for canvas rendering
    pub zoom_filter_mode: ZoomFilterMode,
    /// Checkerboard brightness multiplier (1.0 = default, 0.5 = darker, 1.5 = lighter)
    pub checkerboard_brightness: f32,
    /// Low-latency presentation: prefer low-latency present modes (Immediate /
    /// Mailbox) over vsync queueing and queue at most one frame. Trades possible
    /// screen tearing for visibly snappier input response. Applied at startup.
    pub low_latency_present: bool,
    pub frame_rate_detect_screen: bool,
    pub frame_rate_limit: u32,
    /// Animate selection marching ants (faster scroll). When off, selections
    /// render a static pattern and the app can go fully idle with a selection
    /// active.
    pub animated_selection_ants: bool,
    /// Path to the active custom icon pack (empty = selected bundled style).
    pub icon_pack_path: String,
    pub bundled_icon_style: crate::config::icon_packs::BundledIconStyle,
    /// Invert generic pack icons in dark mode when the pack has no dark
    /// variant for an icon (theme-specific variants are never inverted).
    pub icon_pack_invert_mismatch: bool,
    /// Leave the pasted region selected after committing a paste.
    pub select_after_paste: bool,

    // AI / ONNX Runtime settings
    /// Path to onnxruntime.dll / libonnxruntime.so
    pub onnx_runtime_path: String,
    pub heic_library_path: String,
    /// Path to BiRefNet .onnx model file
    pub birefnet_model_path: String,
    pub onnx_graph_optimization: crate::ops::ai::GraphOptimization,
    pub onnx_cpu_memory_arena: bool,

    // Experimental Paint.NET legacy plugin compatibility.
    pub paintdotnet_plugins_enabled: bool,

    // Debug panel settings
    pub show_debug_panel: bool,
    pub show_tool_info: bool,
    pub debug_show_canvas_size: bool,
    pub debug_show_zoom: bool,
    pub info_font_size: f32,
    pub info_opacity: f32,
    pub info_text_color: Option<[u8; 3]>,
    pub info_background_color: Option<[u8; 3]>,
    pub debug_show_fps: bool,
    pub debug_show_gpu: bool,
    pub debug_show_operations: bool,

    // Keybindings
    pub keybindings: KeyBindings,

    // Localisation
    /// Language code (e.g. "en", "es", "fr"). Empty string = auto-detect system language.
    pub language: String,

    // Startup canvas
    /// Default canvas width for new untitled projects.
    pub default_canvas_width: u32,
    /// Default canvas height for new untitled projects.
    pub default_canvas_height: u32,
    /// Whether to create a blank canvas on startup (false = app starts empty).
    pub create_canvas_on_startup: bool,

    // Behaviour
    /// Show a save-confirmation dialog when the user exits with unsaved projects.
    pub confirm_on_exit: bool,

    // Main window size persistence
    pub persist_window_width: f32,
    pub persist_window_height: f32,
    pub persist_window_pos: Option<(f32, f32)>,

    // Floating widget persistence
    pub persist_tools_visible: bool,
    pub persist_layers_visible: bool,
    pub persist_history_visible: bool,
    pub persist_colors_visible: bool,
    pub persist_palette_visible: bool,
    pub persist_script_editor_visible: bool,
    pub persist_tools_panel_pos: Option<(f32, f32)>,
    pub persist_layers_panel_right_offset: Option<(f32, f32)>,
    pub persist_layers_panel_size: Option<(f32, f32)>,
    pub persist_history_panel_right_offset: Option<(f32, f32)>,
    pub persist_history_panel_size: Option<(f32, f32)>,
    pub persist_colors_panel_left_offset: Option<(f32, f32)>,
    pub persist_colors_panel_pos: Option<(f32, f32)>,
    pub persist_colors_panel_size: Option<(f32, f32)>,
    pub persist_palette_panel_size: Option<(f32, f32)>,
    pub persist_palette_panel_pos: Option<(f32, f32)>,
    pub persist_palette_panel_left_offset: Option<(f32, f32)>,
    pub persist_palette_panel_right_offset: Option<(f32, f32)>,
    pub persist_palette_recent_colors: String,
    pub persist_script_right_offset: Option<(f32, f32)>,
    pub persist_colors_panel_expanded: bool,
    pub persist_colors_section_mask: u8,

    // Dialog option persistence
    pub persist_new_file_lock_aspect: bool,
    pub persist_resize_lock_aspect: bool,

    // Tool option persistence
    pub persisted_active_tool: String,
    pub persisted_brush_size: f32,
    pub persisted_brush_hardness: f32,
    pub persisted_brush_flow: f32,
    pub persisted_brush_opacity: f32,
    pub persisted_brush_spacing: f32,
    pub persisted_brush_scatter: f32,
    pub persisted_brush_hue_jitter: f32,
    pub persisted_brush_brightness_jitter: f32,
    pub persisted_brush_anti_aliased: bool,
    pub persisted_pressure_size: bool,
    pub persisted_pressure_opacity: bool,
    pub persisted_pressure_min_size: f32,
    pub persisted_pressure_min_opacity: f32,
    pub persisted_brush_mode: String,
    pub persisted_selection_mode: crate::canvas::SelectionMode,
    pub persisted_lasso_mode: crate::canvas::SelectionMode,
    pub persisted_brush_tip: String,
    pub persisted_brush_engine: crate::brushes::BrushEngineSettings,
    /// Custom brush tips persisted across restarts: (name, category, base64_png_data)
    pub custom_brush_tips: Vec<(String, String, String)>,
    /// Custom vector shapes persisted across restarts: (name, category, base64_svg_path_data)
    pub custom_shapes: Vec<(String, String, String)>,
    pub persisted_fill_tolerance: f32,
    pub persisted_fill_anti_aliased: bool,
    pub persisted_fill_global: bool,
    pub persisted_wand_tolerance: f32,
    pub persisted_wand_anti_aliased: bool,
    pub persisted_wand_global: bool,
    pub persisted_color_remover_tolerance: f32,
    pub persisted_color_remover_smoothness: u32,
    pub persisted_color_remover_contiguous: bool,
    pub persisted_smudge_strength: f32,
    pub persisted_shapes_fill_mode: String,
    pub persisted_shapes_anti_alias: bool,
    pub persisted_shapes_corner_radius: f32,
    pub persisted_move_interpolation: String,
    pub persisted_move_anti_aliasing: bool,
    pub persisted_selection_resize_aa: bool,
    /// Stroke stabilization strength (0.0 = raw pointer path, 0.9 = heavy).
    pub persisted_stroke_stabilization: f32,

    // --- Advanced Customization (Phase 10) ---
    // --- Text tool persistence ---
    /// Persisted font family for the text tool.
    pub persisted_text_font_family: String,

    // --- Clipboard behaviour ---
    /// When true, pasting cuts out transparent pixels (holes) from the destination layer.
    pub clipboard_copy_transparent_cutout: bool,

    // --- Window state ---
    /// Whether the main window was maximized on last exit.
    pub persist_window_maximized: bool,

    // --- Advanced Customization (Phase 10) ---
    /// Master toggle — when false, all overrides are ignored.
    pub advanced_customization: bool,
    /// UI density (Compact / Normal / Spacious).
    pub ui_density: UiDensity,
    /// Show subtle grid texture on canvas background.
    pub canvas_grid_visible: bool,
    /// Grid texture opacity (0.0–1.0).
    pub canvas_grid_opacity: f32,
    /// Glow intensity multiplier (0.0–2.0, default 1.0).
    pub glow_intensity: f32,
    /// Shadow strength multiplier (0.0–2.0, default 1.0).
    pub shadow_strength: f32,
    /// Widget rounding override (px).
    pub history_rounding: Option<f32>,
    pub history_placeholder_opacity: Option<f32>,
    pub history_animations: Option<bool>,
    pub widget_rounding: Option<f32>,
    /// Window rounding override (px).
    pub window_rounding: Option<f32>,
    /// Menu rounding override (px).
    pub menu_rounding: Option<f32>,
    /// Tool shelf corner radius override (px).
    pub tool_shelf_rounding: Option<f32>,
    pub tool_shelf: ToolShelfSettings,
    pub tools_show_colors: bool,
    pub tools_palette: ToolsPaletteSettings,
    pub escape_deselect: bool,
    pub enter_deselect: bool,
    pub undo_tool_adjustments: bool,
    pub tablet_pressure_enabled: bool,
    pub show_advanced_brush_controls: bool,
    pub brush_preset_controls: bool,
    pub brush_browser: crate::brushes::BrowserSettings,
    pub brush_saved_presets: std::collections::BTreeMap<String, crate::brushes::SavedPreset>,
    pub painting_tool_settings:
        std::collections::BTreeMap<String, crate::brushes::PaintingToolSettings>,
    pub paste_at_source_position: bool,
    pub paste_keep_visible: bool,
    pub legacy_clipboard_shortcuts: bool,
    pub persist_tools_panel_size: Option<(f32, f32)>,
    pub tool_button_rounding: Option<f32>,
    /// Badge corner radius override (px).
    pub badge_rounding: Option<f32>,
    /// Tab corner radius override (px).
    pub tab_rounding: Option<f32>,
    /// Corner radius for the new dialog cards (import / unsaved / oversized).
    pub dialog_rounding: Option<f32>,

    // Theme color overrides (None = use preset default)
    pub ov_bg_color: Option<Color32>,
    pub ov_panel_bg: Option<Color32>,
    pub ov_window_bg: Option<Color32>,
    pub ov_bg2: Option<Color32>,
    pub ov_bg3: Option<Color32>,
    pub ov_text_color: Option<Color32>,
    pub ov_text_muted: Option<Color32>,
    pub ov_text_faint: Option<Color32>,
    pub ov_border_color: Option<Color32>,
    pub ov_border_lit: Option<Color32>,
    pub ov_separator_color: Option<Color32>,
    pub ov_button_bg: Option<Color32>,
    pub ov_button_hover: Option<Color32>,
    pub ov_button_active: Option<Color32>,
    pub ov_floating_window_bg: Option<Color32>,
    pub ov_tool_shelf_bg: Option<Color32>,
    pub ov_tool_shelf_border: Option<Color32>,
    pub ov_toolbar_bg: Option<Color32>,
    pub ov_menu_bg: Option<Color32>,
    pub ov_icon_button_bg: Option<Color32>,
    pub ov_icon_button_active: Option<Color32>,
    pub ov_icon_button_disabled: Option<Color32>,
    pub ov_text_input_bg: Option<Color32>,
    pub ov_stepper_button_bg: Option<Color32>,
    pub ov_canvas_bg_top: Option<Color32>,
    pub ov_canvas_bg_bottom: Option<Color32>,
    pub ov_glow_accent: Option<Color32>,
    pub ov_accent3: Option<Color32>,
    pub ov_accent4: Option<Color32>,
}

impl Default for AppSettings {
    fn default() -> Self {
        let preset = ThemePreset::Signal;
        Self {
            dialog_preferences: Default::default(),
            ui_polish: crate::ui::polish::PolishSettings::default(),
            glass: Default::default(),
            automation: Default::default(),
            workspace: crate::ui::workspace::WorkspaceSettings::default(),
            workspace_profiles: Vec::new(),
            // Web has no persisted settings file (no real filesystem), so
            // `default()` runs fresh every session — making this the
            // effective permanent default there. Desktop keeps Light as
            // its long-standing default; web starts in Dark instead.
            #[cfg(target_arch = "wasm32")]
            theme_mode: ThemeMode::Dark,
            #[cfg(not(target_arch = "wasm32"))]
            theme_mode: ThemeMode::Light,
            theme_preset: preset,
            custom_accent: preset.accent_colors(),
            preferred_gpu: "Auto".to_string(),
            pixel_grid_mode: PixelGridMode::Auto,
            pixel_grid_outline_color: Color32::from_black_alpha(90),
            pixel_grid_center_color: Color32::from_white_alpha(100),
            pixel_grid_opacity: 0.5,
            pixel_grid_dashed: true,
            selection_outline_opacity: 0.7,
            selection_stripe_color: Color32::from_rgba_premultiplied(255, 255, 255, 255),
            selection_stripe_alpha: 22,
            folder_color_palette: AppSettings::default_folder_color_palette(),
            max_undo_steps: 50,
            auto_save_minutes: 0,
            neon_mode: false,
            zoom_filter_mode: ZoomFilterMode::Linear,
            checkerboard_brightness: 1.0,
            low_latency_present: true,
            frame_rate_detect_screen: true,
            frame_rate_limit: 60,
            animated_selection_ants: true,
            icon_pack_path: String::new(),
            bundled_icon_style: crate::config::icon_packs::BundledIconStyle::Luminous,
            icon_pack_invert_mismatch: true,
            select_after_paste: false,
            middle_click_close_tabs: true,
            tooltip_delay: 0.5,
            resize_grip_color: None,
            resize_grip_opacity: 0.5,
            ruler: RulerSettings::default(),
            last_export_format: "png".into(),
            export_options: Default::default(),
            last_export_directory: String::new(),
            recent_files: Vec::new(),
            onnx_runtime_path: String::new(),
            heic_library_path: String::new(),
            birefnet_model_path: String::new(),
            onnx_graph_optimization: Default::default(),
            onnx_cpu_memory_arena: false,
            paintdotnet_plugins_enabled: false,

            show_debug_panel: true,
            show_tool_info: true,
            debug_show_canvas_size: true,
            debug_show_zoom: true,
            info_font_size: 12.0,
            info_opacity: 1.0,
            info_text_color: None,
            info_background_color: None,
            debug_show_fps: false,
            debug_show_gpu: false,
            debug_show_operations: true,

            keybindings: KeyBindings::default(),

            language: String::new(), // empty = auto-detect on first boot

            default_canvas_width: 800,
            default_canvas_height: 600,
            create_canvas_on_startup: true,

            confirm_on_exit: true,

            persist_window_width: 1280.0,
            persist_window_height: 720.0,
            persist_window_pos: None,

            persist_tools_visible: true,
            persist_layers_visible: true,
            persist_history_visible: false,
            persist_colors_visible: false,
            persist_palette_visible: false,
            persist_script_editor_visible: false,
            persist_tools_panel_pos: None,
            persist_layers_panel_right_offset: None,
            persist_layers_panel_size: None,
            persist_history_panel_right_offset: None,
            persist_history_panel_size: None,
            persist_colors_panel_left_offset: None,
            persist_colors_panel_pos: None,
            persist_colors_panel_size: None,
            persist_palette_panel_size: None,
            persist_palette_panel_pos: None,
            persist_palette_panel_left_offset: None,
            persist_palette_panel_right_offset: None,
            persist_palette_recent_colors: String::new(),
            persist_script_right_offset: None,
            persist_colors_panel_expanded: false,
            persist_colors_section_mask: 1,

            persist_new_file_lock_aspect: true,
            persist_resize_lock_aspect: true,

            persisted_active_tool: "brush".to_string(),
            persisted_brush_size: 10.0,
            persisted_brush_hardness: 0.75,
            persisted_brush_flow: 1.0,
            persisted_brush_opacity: 1.0,
            persisted_brush_spacing: 0.01,
            persisted_brush_scatter: 0.0,
            persisted_brush_hue_jitter: 0.0,
            persisted_brush_brightness_jitter: 0.0,
            persisted_brush_anti_aliased: true,
            persisted_pressure_size: false,
            persisted_pressure_opacity: false,
            persisted_pressure_min_size: 0.1,
            persisted_pressure_min_opacity: 0.1,
            persisted_brush_mode: "normal".to_string(),
            persisted_selection_mode: Default::default(),
            persisted_lasso_mode: Default::default(),
            persisted_brush_tip: String::new(),
            persisted_brush_engine: Default::default(),
            custom_brush_tips: Vec::new(),
            custom_shapes: Vec::new(),
            persisted_fill_tolerance: 5.0,
            persisted_fill_anti_aliased: true,
            persisted_fill_global: false,
            persisted_wand_tolerance: crate::components::tools::DEFAULT_WAND_TOLERANCE,
            persisted_wand_anti_aliased: true,
            persisted_wand_global: false,
            persisted_color_remover_tolerance: 5.0,
            persisted_color_remover_smoothness: 3,
            persisted_color_remover_contiguous: true,
            persisted_smudge_strength: 0.6,
            persisted_shapes_fill_mode: "filled".to_string(),
            persisted_shapes_anti_alias: true,
            persisted_shapes_corner_radius: 10.0,
            persisted_move_interpolation: "bilinear".to_string(),
            persisted_move_anti_aliasing: true,
            persisted_selection_resize_aa: true,
            persisted_stroke_stabilization: 0.0,

            // Advanced Customization defaults
            persisted_text_font_family: String::new(),
            clipboard_copy_transparent_cutout: true,
            persist_window_maximized: false,

            // Advanced Customization defaults
            advanced_customization: false,
            ui_density: UiDensity::Normal,
            canvas_grid_visible: true,
            canvas_grid_opacity: 0.4,
            glow_intensity: 1.0,
            shadow_strength: 1.0,
            history_rounding: None,
            history_placeholder_opacity: None,
            history_animations: None,
            widget_rounding: None,
            window_rounding: None,
            menu_rounding: None,
            tool_shelf_rounding: None,
            tool_shelf: ToolShelfSettings::default(),
            tools_show_colors: true,
            tools_palette: ToolsPaletteSettings::default(),
            escape_deselect: true,
            enter_deselect: false,
            undo_tool_adjustments: false,
            tablet_pressure_enabled: true,
            show_advanced_brush_controls: false,
            brush_preset_controls: true,
            brush_browser: Default::default(),
            brush_saved_presets: Default::default(),
            painting_tool_settings: Default::default(),
            paste_at_source_position: true,
            paste_keep_visible: true,
            legacy_clipboard_shortcuts: true,
            persist_tools_panel_size: None,
            tool_button_rounding: None,
            badge_rounding: None,
            tab_rounding: None,
            dialog_rounding: None,
            ov_bg_color: None,
            ov_panel_bg: None,
            ov_window_bg: None,
            ov_bg2: None,
            ov_bg3: None,
            ov_text_color: None,
            ov_text_muted: None,
            ov_text_faint: None,
            ov_border_color: None,
            ov_border_lit: None,
            ov_separator_color: None,
            ov_button_bg: None,
            ov_button_hover: None,
            ov_button_active: None,
            ov_floating_window_bg: None,
            ov_tool_shelf_bg: None,
            ov_tool_shelf_border: None,
            ov_toolbar_bg: None,
            ov_menu_bg: None,
            ov_icon_button_bg: None,
            ov_icon_button_active: None,
            ov_icon_button_disabled: None,
            ov_text_input_bg: None,
            ov_stepper_button_bg: None,
            ov_canvas_bg_top: None,
            ov_canvas_bg_bottom: None,
            ov_glow_accent: None,
            ov_accent3: None,
            ov_accent4: None,
        }
    }
}

impl AppSettings {
    pub fn default_folder_color_palette() -> [Color32; 8] {
        [
            Color32::from_rgb(79, 140, 255),
            Color32::from_rgb(32, 181, 126),
            Color32::from_rgb(238, 184, 48),
            Color32::from_rgb(238, 108, 77),
            Color32::from_rgb(169, 120, 255),
            Color32::from_rgb(236, 105, 170),
            Color32::from_rgb(80, 185, 214),
            Color32::from_rgb(142, 151, 166),
        ]
    }

    /// Shared portable/profile path, resolved before startup logging.
    pub(crate) fn settings_path() -> Option<PathBuf> {
        Some(crate::services::storage::settings_path())
    }

    /// Serialize a Color32 as "r,g,b,a"
    fn color_to_str(c: Color32) -> String {
        if c.a() == 0 && c != Color32::TRANSPARENT {
            return format!("additive:{},{},{}", c.r(), c.g(), c.b());
        }
        let [r, g, b, a] = c.to_srgba_unmultiplied();
        format!("{r},{g},{b},{a}")
    }

    /// Parse a Color32 from "r,g,b,a"
    fn str_to_color(s: &str) -> Option<Color32> {
        if let Some(rgb) = s.strip_prefix("additive:") {
            let channels: Vec<_> = rgb
                .split(',')
                .map(|value| value.trim().parse::<u8>().ok())
                .collect::<Option<Vec<_>>>()?;
            if let [r, g, b] = channels.as_slice() {
                return Some(Color32::from_rgba_premultiplied(*r, *g, *b, 0));
            }
            return None;
        }
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() == 4 {
            let r = parts[0].trim().parse::<u8>().ok()?;
            let g = parts[1].trim().parse::<u8>().ok()?;
            let b = parts[2].trim().parse::<u8>().ok()?;
            let a = parts[3].trim().parse::<u8>().ok()?;
            Some(Color32::from_rgba_unmultiplied(r, g, b, a))
        } else {
            None
        }
    }

    /// Serialize an optional Color32 as "r,g,b,a" or empty string.
    fn opt_color_to_str(c: Option<Color32>) -> String {
        match c {
            Some(c) => Self::color_to_str(c),
            None => String::new(),
        }
    }

    /// Deserialize an optional Color32 from "r,g,b,a" (empty/invalid → None).
    fn str_to_opt_color(s: &str) -> Option<Color32> {
        if s.is_empty() {
            None
        } else {
            Self::str_to_color(s)
        }
    }

    fn opt_pair_to_str(v: Option<(f32, f32)>) -> String {
        match v {
            Some((a, b)) => format!("{a},{b}"),
            None => String::new(),
        }
    }

    fn str_to_opt_pair(s: &str) -> Option<(f32, f32)> {
        let (a, b) = s.split_once(',')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    }

    fn clear_theme_colour_overrides(&mut self) {
        self.ov_bg_color = None;
        self.ov_panel_bg = None;
        self.ov_window_bg = None;
        self.ov_bg2 = None;
        self.ov_bg3 = None;
        self.ov_text_color = None;
        self.ov_text_muted = None;
        self.ov_text_faint = None;
        self.ov_border_color = None;
        self.ov_border_lit = None;
        self.ov_separator_color = None;
        self.ov_button_bg = None;
        self.ov_button_hover = None;
        self.ov_button_active = None;
        self.ov_floating_window_bg = None;
        self.ov_tool_shelf_bg = None;
        self.ov_tool_shelf_border = None;
        self.ov_toolbar_bg = None;
        self.ov_menu_bg = None;
        self.ov_icon_button_bg = None;
        self.ov_icon_button_active = None;
        self.ov_icon_button_disabled = None;
        self.ov_text_input_bg = None;
        self.ov_stepper_button_bg = None;
        self.ov_canvas_bg_top = None;
        self.ov_canvas_bg_bottom = None;
        self.ov_glow_accent = None;
        self.ov_accent3 = None;
        self.ov_accent4 = None;
    }

    /// Restore advanced appearance controls from the same defaults as a new profile.
    pub fn reset_theme_overrides(&mut self) {
        self.clear_theme_colour_overrides();
        let defaults = Self::default();
        self.history_rounding = defaults.history_rounding;
        self.history_placeholder_opacity = defaults.history_placeholder_opacity;
        self.history_animations = defaults.history_animations;
        self.widget_rounding = defaults.widget_rounding;
        self.window_rounding = defaults.window_rounding;
        self.menu_rounding = defaults.menu_rounding;
        self.tool_shelf_rounding = defaults.tool_shelf_rounding;
        self.tool_button_rounding = defaults.tool_button_rounding;
        self.dialog_rounding = defaults.dialog_rounding;
        self.glow_intensity = defaults.glow_intensity;
        self.shadow_strength = defaults.shadow_strength;
        self.canvas_grid_visible = defaults.canvas_grid_visible;
        self.canvas_grid_opacity = defaults.canvas_grid_opacity;
        self.ui_density = defaults.ui_density;
        self.badge_rounding = defaults.badge_rounding;
        self.tab_rounding = defaults.tab_rounding;
    }

    /// Restore Signal appearance without resetting documents, tools or permissions.
    pub fn reset_signal_theme(&mut self) {
        self.reset_theme_overrides();
        let defaults = Self::default();
        self.theme_mode = ThemeMode::Light;
        self.theme_preset = ThemePreset::Signal;
        self.custom_accent = ThemePreset::Signal.accent_colors();
        self.advanced_customization = defaults.advanced_customization;
        self.neon_mode = defaults.neon_mode;
        self.glass = defaults.glass;
        self.ui_polish = defaults.ui_polish;
        self.brush_browser.copy_appearance(&defaults.brush_browser);
        self.ruler = defaults.ruler;
        self.tool_shelf.opacity = defaults.tool_shelf.opacity;
        self.tool_shelf.top_separator = defaults.tool_shelf.top_separator;
        self.tool_shelf.separator_opacity = defaults.tool_shelf.separator_opacity;
        self.resize_grip_color = defaults.resize_grip_color;
        self.resize_grip_opacity = defaults.resize_grip_opacity;
        self.info_text_color = defaults.info_text_color;
        self.info_background_color = defaults.info_background_color;
        self.info_opacity = defaults.info_opacity;
        self.info_font_size = defaults.info_font_size;
    }

    /// An explicit mode switch adopts its palette while retaining glass and layout.
    pub fn set_theme_mode(&mut self, mode: ThemeMode) {
        if self.theme_mode == mode {
            return;
        }
        self.theme_mode = mode;
        self.clear_theme_colour_overrides();
        self.info_text_color = None;
        self.info_background_color = None;
        self.resize_grip_color = None;
        self.ruler.text_color = None;
        self.ruler.tick_color = None;
        self.ruler.background_color = None;
        self.tool_shelf.top_separator = None;
        for surface in [
            &mut self.glass.panels,
            &mut self.glass.headers,
            &mut self.glass.menus,
            &mut self.glass.toolbars,
            &mut self.glass.buttons,
        ] {
            surface.tint = None;
        }
    }

    /// Build overrides, returning an empty set when advanced customisation is off.
    pub fn build_theme_overrides(&self) -> ThemeOverrides {
        if !self.advanced_customization {
            return ThemeOverrides::empty();
        }
        ThemeOverrides {
            bg_color: self.ov_bg_color,
            panel_bg: self.ov_panel_bg,
            window_bg: self.ov_window_bg,
            bg2: self.ov_bg2,
            bg3: self.ov_bg3,
            text_color: self.ov_text_color,
            text_muted: self.ov_text_muted,
            text_faint: self.ov_text_faint,
            border_color: self.ov_border_color,
            border_lit: self.ov_border_lit,
            separator_color: self.ov_separator_color,
            button_bg: self.ov_button_bg,
            button_hover: self.ov_button_hover,
            button_active: self.ov_button_active,
            floating_window_bg: self.ov_floating_window_bg,
            tool_shelf_bg: self.ov_tool_shelf_bg,
            tool_shelf_border: self.ov_tool_shelf_border,
            toolbar_bg: self.ov_toolbar_bg,
            menu_bg: self.ov_menu_bg,
            icon_button_bg: self.ov_icon_button_bg,
            icon_button_active: self.ov_icon_button_active,
            icon_button_disabled: self.ov_icon_button_disabled,
            text_input_bg: self.ov_text_input_bg,
            stepper_button_bg: self.ov_stepper_button_bg,
            canvas_bg_top: self.ov_canvas_bg_top,
            canvas_bg_bottom: self.ov_canvas_bg_bottom,
            glow_accent: self.ov_glow_accent,
            accent3: self.ov_accent3,
            accent4: self.ov_accent4,
            history_rounding: self.history_rounding,
            history_placeholder_opacity: self.history_placeholder_opacity,
            history_animations: self.history_animations,
            widget_rounding: self.widget_rounding,
            window_rounding: self.window_rounding,
            menu_rounding: self.menu_rounding,
            tool_shelf_rounding: self.tool_shelf_rounding,
            tool_button_rounding: self.tool_button_rounding,
            badge_rounding: self.badge_rounding,
            tab_rounding: self.tab_rounding,
            dialog_rounding: self.dialog_rounding,
            glow_intensity: Some(self.glow_intensity),
            shadow_strength: Some(self.shadow_strength),
        }
    }

    /// Export all theme-related settings as a shareable plain-text string.
    pub fn export_theme_to_string(&self) -> String {
        let effective_accent = if self.theme_preset == ThemePreset::Custom {
            self.custom_accent
        } else {
            self.theme_preset.accent_colors()
        };
        let mode_str = match self.theme_mode {
            ThemeMode::Light => "light",
            ThemeMode::Dark => "dark",
        };
        let preset_str = match self.theme_preset {
            ThemePreset::Blue => "blue",
            ThemePreset::Orange => "orange",
            ThemePreset::Purple => "purple",
            ThemePreset::Red => "red",
            ThemePreset::Green => "green",
            ThemePreset::Lime => "lime",
            ThemePreset::Nebula => "nebula",
            ThemePreset::Ember => "ember",
            ThemePreset::Sakura => "sakura",
            ThemePreset::Glacier => "glacier",
            ThemePreset::Midnight => "midnight",
            ThemePreset::Signal => "signal",
            ThemePreset::Custom => "custom",
        };
        let density_str = match self.ui_density {
            UiDensity::Compact => "compact",
            UiDensity::Normal => "normal",
            UiDensity::Spacious => "spacious",
        };
        let mut content = format!(
            "# PaintFE Theme\n\
             theme_mode={mode_str}\n\
             theme_preset={preset_str}\n\
             accent_light_normal={}\n\
             accent_light_faint={}\n\
             accent_light_strong={}\n\
             accent_dark_normal={}\n\
             accent_dark_faint={}\n\
             accent_dark_strong={}\n\
             neon_mode={}\n\
             advanced_customization={}\n\
             ui_density={density_str}\n\
             glow_intensity={}\n\
             shadow_strength={}\n",
            Self::color_to_str(effective_accent.light_normal),
            Self::color_to_str(effective_accent.light_faint),
            Self::color_to_str(effective_accent.light_strong),
            Self::color_to_str(effective_accent.dark_normal),
            Self::color_to_str(effective_accent.dark_faint),
            Self::color_to_str(effective_accent.dark_strong),
            self.neon_mode,
            self.advanced_customization,
            self.glow_intensity,
            self.shadow_strength,
        );
        content.push_str(&format!(
            "canvas_grid_visible={}\ncanvas_grid_opacity={}\n",
            self.canvas_grid_visible, self.canvas_grid_opacity
        ));
        if let Ok(value) = serde_json::to_string(&self.glass) {
            content.push_str(&format!("glass={value}\n"));
        }
        if let Ok(value) = serde_json::to_string(&self.ui_polish) {
            content.push_str(&format!("ui_polish={value}\n"));
        }
        if let Some(v) = self.history_rounding {
            content.push_str(&format!("history_rounding={v}\n"));
        }
        if let Some(v) = self.history_animations {
            content.push_str(&format!("history_animations={v}\n"));
        }
        if let Some(v) = self.history_placeholder_opacity {
            content.push_str(&format!("history_placeholder_opacity={v}\n"));
        }
        if let Some(v) = self.widget_rounding {
            content.push_str(&format!("widget_rounding={v}\n"));
        }
        if let Some(v) = self.window_rounding {
            content.push_str(&format!("window_rounding={v}\n"));
        }
        if let Some(v) = self.menu_rounding {
            content.push_str(&format!("menu_rounding={v}\n"));
        }
        if let Ok(value) = serde_json::to_string(&self.ruler) {
            content.push_str(&format!("ruler={value}\n"));
        }
        if let Ok(value) = serde_json::to_string(&self.tool_shelf) {
            content.push_str(&format!("tool_shelf={value}\n"));
        }
        content.push_str(&format!("tools_show_colors={}\n", self.tools_show_colors));
        if let Some(v) = self.tool_shelf_rounding {
            content.push_str(&format!("tool_shelf_rounding={v}\n"));
        }
        if let Some(v) = self.tool_button_rounding {
            content.push_str(&format!("tool_button_rounding={v}\n"));
        }
        for (key, value) in [
            ("badge_rounding", self.badge_rounding),
            ("tab_rounding", self.tab_rounding),
            ("dialog_rounding", self.dialog_rounding),
        ] {
            if let Some(v) = value {
                content.push_str(&format!("{key}={v}\n"));
            }
        }
        let ov_fields: &[(&str, Option<Color32>)] = &[
            ("ov_bg_color", self.ov_bg_color),
            ("ov_panel_bg", self.ov_panel_bg),
            ("ov_window_bg", self.ov_window_bg),
            ("ov_bg2", self.ov_bg2),
            ("ov_bg3", self.ov_bg3),
            ("ov_text_color", self.ov_text_color),
            ("ov_text_muted", self.ov_text_muted),
            ("ov_text_faint", self.ov_text_faint),
            ("ov_border_color", self.ov_border_color),
            ("ov_border_lit", self.ov_border_lit),
            ("ov_separator_color", self.ov_separator_color),
            ("ov_button_bg", self.ov_button_bg),
            ("ov_button_hover", self.ov_button_hover),
            ("ov_button_active", self.ov_button_active),
            ("ov_floating_window_bg", self.ov_floating_window_bg),
            ("ov_tool_shelf_bg", self.ov_tool_shelf_bg),
            ("ov_tool_shelf_border", self.ov_tool_shelf_border),
            ("ov_toolbar_bg", self.ov_toolbar_bg),
            ("ov_menu_bg", self.ov_menu_bg),
            ("ov_icon_button_bg", self.ov_icon_button_bg),
            ("ov_icon_button_active", self.ov_icon_button_active),
            ("ov_icon_button_disabled", self.ov_icon_button_disabled),
            ("ov_text_input_bg", self.ov_text_input_bg),
            ("ov_stepper_button_bg", self.ov_stepper_button_bg),
            ("ov_canvas_bg_top", self.ov_canvas_bg_top),
            ("ov_canvas_bg_bottom", self.ov_canvas_bg_bottom),
            ("ov_glow_accent", self.ov_glow_accent),
            ("ov_accent3", self.ov_accent3),
            ("ov_accent4", self.ov_accent4),
        ];
        for (key, val) in ov_fields {
            if let Some(c) = val {
                content.push_str(&format!("{}={}\n", key, Self::color_to_str(*c)));
            }
        }
        let mut browser = crate::brushes::BrowserSettings::default();
        browser.copy_appearance(&self.brush_browser);
        content.push_str(&format!(
            "brush_browser_appearance={}\n",
            serde_json::to_string(&browser).unwrap()
        ));
        content
    }

    /// Import theme-related settings from a plain-text string.
    /// Only updates theme fields; non-theme settings are untouched.
    pub fn import_theme_from_string(&mut self, content: &str) {
        let mut map = std::collections::HashMap::new();
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((key, val)) = line.split_once('=') {
                map.insert(key.trim().to_string(), val.trim().to_string());
            }
        }
        if let Some(value) = map.get("brush_browser_appearance")
            && let Ok(browser) = serde_json::from_str::<crate::brushes::BrowserSettings>(value)
        {
            self.brush_browser.copy_appearance(&browser);
        }
        if let Some(value) = map
            .get("canvas_grid_visible")
            .and_then(|value| value.parse::<bool>().ok())
        {
            self.canvas_grid_visible = value;
        }
        if let Some(value) = map
            .get("canvas_grid_opacity")
            .and_then(|value| value.parse::<f32>().ok())
            .filter(|value| value.is_finite())
        {
            self.canvas_grid_opacity = value.clamp(0.0, 1.0);
        }
        if let Some(value) = map.get("glass")
            && let Ok(mut glass) = serde_json::from_str::<crate::ui::glass::GlassSettings>(value)
        {
            glass.sanitize();
            self.glass = glass;
        }
        if let Some(value) = map.get("ui_polish") {
            if let Ok(mut polish) = serde_json::from_str::<crate::ui::polish::PolishSettings>(value)
            {
                polish.sanitize();
                self.ui_polish = polish;
            }
        } else if map.get("history_animations").is_some_and(|v| v == "false") {
            self.ui_polish.row_motion = false;
        }
        if let Some(v) = map.get("theme_mode") {
            self.theme_mode = match v.as_str() {
                "light" => ThemeMode::Light,
                "dark" => ThemeMode::Dark,
                _ => self.theme_mode,
            };
        }
        if let Some(v) = map.get("theme_preset") {
            self.theme_preset = match v.as_str() {
                "blue" => ThemePreset::Blue,
                "orange" => ThemePreset::Orange,
                "purple" => ThemePreset::Purple,
                "red" => ThemePreset::Red,
                "green" => ThemePreset::Green,
                "lime" => ThemePreset::Lime,
                "nebula" => ThemePreset::Nebula,
                "ember" => ThemePreset::Ember,
                "sakura" => ThemePreset::Sakura,
                "glacier" => ThemePreset::Glacier,
                "midnight" => ThemePreset::Midnight,
                "signal" => ThemePreset::Signal,
                "custom" => ThemePreset::Custom,
                _ => self.theme_preset,
            };
        }
        if let Some(v) = map.get("accent_light_normal")
            && let Some(c) = Self::str_to_color(v)
        {
            self.custom_accent.light_normal = c;
        }
        if let Some(v) = map.get("accent_light_faint")
            && let Some(c) = Self::str_to_color(v)
        {
            self.custom_accent.light_faint = c;
        }
        if let Some(v) = map.get("accent_light_strong")
            && let Some(c) = Self::str_to_color(v)
        {
            self.custom_accent.light_strong = c;
        }
        if let Some(v) = map.get("accent_dark_normal")
            && let Some(c) = Self::str_to_color(v)
        {
            self.custom_accent.dark_normal = c;
        }
        if let Some(v) = map.get("accent_dark_faint")
            && let Some(c) = Self::str_to_color(v)
        {
            self.custom_accent.dark_faint = c;
        }
        if let Some(v) = map.get("accent_dark_strong")
            && let Some(c) = Self::str_to_color(v)
        {
            self.custom_accent.dark_strong = c;
        }
        if let Some(v) = map.get("neon_mode") {
            self.neon_mode = v == "true";
        }
        if let Some(v) = map.get("advanced_customization") {
            self.advanced_customization = v == "true";
        }
        if let Some(v) = map.get("ui_density") {
            self.ui_density = match v.as_str() {
                "compact" => UiDensity::Compact,
                "normal" => UiDensity::Normal,
                "spacious" => UiDensity::Spacious,
                _ => self.ui_density,
            };
        }
        if let Some(v) = map.get("glow_intensity")
            && let Ok(f) = v.parse::<f32>()
        {
            self.glow_intensity = f;
        }
        if let Some(v) = map.get("shadow_strength")
            && let Ok(f) = v.parse::<f32>()
        {
            self.shadow_strength = f;
        }
        if let Some(v) = map.get("history_rounding") {
            self.history_rounding = v.parse::<f32>().ok().map(|v| v.clamp(0.0, 24.0));
        }
        if let Some(v) = map.get("history_animations") {
            self.history_animations = v.parse().ok();
        }
        if let Some(v) = map.get("history_placeholder_opacity") {
            self.history_placeholder_opacity = v.parse::<f32>().ok().map(|v| v.clamp(0.0, 1.0));
        }
        if let Some(v) = map.get("widget_rounding") {
            self.widget_rounding = v.parse::<f32>().ok();
        }
        if let Some(v) = map.get("window_rounding") {
            self.window_rounding = v.parse::<f32>().ok();
        }
        if let Some(v) = map.get("menu_rounding") {
            self.menu_rounding = v.parse::<f32>().ok();
        }
        if let Some(v) = map.get("tool_shelf")
            && let Ok(mut shelf) = serde_json::from_str::<ToolShelfSettings>(v)
        {
            shelf.normalize();
            self.tool_shelf = shelf;
        }
        if let Some(value) = map.get("ruler")
            && let Ok(mut ruler) = serde_json::from_str::<RulerSettings>(value)
        {
            ruler.normalize();
            self.ruler = ruler;
        }
        if let Some(v) = map.get("tools_show_colors") {
            self.tools_show_colors = *v == "true";
        }
        if let Some(v) = map.get("tool_shelf_rounding") {
            self.tool_shelf_rounding = v.parse::<f32>().ok();
        }
        if let Some(v) = map.get("tool_button_rounding") {
            self.tool_button_rounding = v.parse::<f32>().ok();
        }
        macro_rules! import_ov {
            ($key:expr, $field:ident) => {
                if let Some(v) = map.get($key) {
                    self.$field = Self::str_to_color(v);
                }
            };
        }
        for (key, target) in [
            ("badge_rounding", &mut self.badge_rounding),
            ("tab_rounding", &mut self.tab_rounding),
            ("dialog_rounding", &mut self.dialog_rounding),
        ] {
            if let Some(v) = map.get(key) {
                *target = v
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 24.0));
            }
        }
        import_ov!("ov_bg_color", ov_bg_color);
        import_ov!("ov_panel_bg", ov_panel_bg);
        import_ov!("ov_window_bg", ov_window_bg);
        import_ov!("ov_bg2", ov_bg2);
        import_ov!("ov_bg3", ov_bg3);
        import_ov!("ov_text_color", ov_text_color);
        import_ov!("ov_text_muted", ov_text_muted);
        import_ov!("ov_text_faint", ov_text_faint);
        import_ov!("ov_border_color", ov_border_color);
        import_ov!("ov_border_lit", ov_border_lit);
        import_ov!("ov_separator_color", ov_separator_color);
        import_ov!("ov_button_bg", ov_button_bg);
        import_ov!("ov_button_hover", ov_button_hover);
        import_ov!("ov_button_active", ov_button_active);
        import_ov!("ov_floating_window_bg", ov_floating_window_bg);
        import_ov!("ov_tool_shelf_bg", ov_tool_shelf_bg);
        import_ov!("ov_tool_shelf_border", ov_tool_shelf_border);
        import_ov!("ov_toolbar_bg", ov_toolbar_bg);
        import_ov!("ov_menu_bg", ov_menu_bg);
        import_ov!("ov_icon_button_bg", ov_icon_button_bg);
        import_ov!("ov_icon_button_active", ov_icon_button_active);
        import_ov!("ov_icon_button_disabled", ov_icon_button_disabled);
        import_ov!("ov_text_input_bg", ov_text_input_bg);
        import_ov!("ov_stepper_button_bg", ov_stepper_button_bg);
        import_ov!("ov_canvas_bg_top", ov_canvas_bg_top);
        import_ov!("ov_canvas_bg_bottom", ov_canvas_bg_bottom);
        import_ov!("ov_glow_accent", ov_glow_accent);
        import_ov!("ov_accent3", ov_accent3);
        import_ov!("ov_accent4", ov_accent4);

        if self.theme_preset != ThemePreset::Custom {
            self.custom_accent = self.theme_preset.accent_colors();
        }
    }

    /// Wait for queued saves before an explicit process exit or migration.
    /// Ordinary UI frames should queue `save` instead of waiting here.
    pub fn flush_pending_saves() -> Result<(), String> {
        crate::config::persistence::drain()
    }

    /// Save asynchronously on native; browser storage remains synchronous.
    pub fn save(&self) {
        let _scope = crate::ui::perf::Scope::new(3);
        #[cfg(not(target_arch = "wasm32"))]
        let Some(path) = Self::settings_path() else {
            return;
        };
        let effective_accent = if self.theme_preset == ThemePreset::Custom {
            self.custom_accent
        } else {
            self.theme_preset.accent_colors()
        };
        let mode_str = match self.theme_mode {
            ThemeMode::Light => "light",
            ThemeMode::Dark => "dark",
        };
        let preset_str = match self.theme_preset {
            ThemePreset::Blue => "blue",
            ThemePreset::Orange => "orange",
            ThemePreset::Purple => "purple",
            ThemePreset::Red => "red",
            ThemePreset::Green => "green",
            ThemePreset::Lime => "lime",
            ThemePreset::Nebula => "nebula",
            ThemePreset::Ember => "ember",
            ThemePreset::Sakura => "sakura",
            ThemePreset::Glacier => "glacier",
            ThemePreset::Midnight => "midnight",
            ThemePreset::Signal => "signal",
            ThemePreset::Custom => "custom",
        };
        let grid_str = match self.pixel_grid_mode {
            PixelGridMode::Auto => "auto",
            PixelGridMode::AlwaysOn => "on",
            PixelGridMode::AlwaysOff => "off",
        };
        let filter_str = match self.zoom_filter_mode {
            ZoomFilterMode::Linear => "linear",
            ZoomFilterMode::Nearest => "nearest",
        };
        let content = format!(
            "theme_mode={mode_str}\n\
             theme_preset={preset_str}\n\
             preferred_gpu={}\n\
             pixel_grid_mode={grid_str}\n\
             pixel_grid_outline_color={}\n\
             pixel_grid_center_color={}\n\
              pixel_grid_opacity={}\n\
              pixel_grid_dashed={}\n\
              selection_outline_opacity={}\n\
             selection_stripe_color={}\n\
             selection_stripe_alpha={}\n\
             max_undo_steps={}\n\
             auto_save_minutes={}\n\
             accent_light_normal={}\n\
             accent_light_faint={}\n\
             accent_light_strong={}\n\
             accent_dark_normal={}\n\
             accent_dark_faint={}\n\
             accent_dark_strong={}\n\
             neon_mode={}\n\
             zoom_filter_mode={filter_str}\n\
             checkerboard_brightness={}\n\
              low_latency_present={}\n\
              animated_selection_ants={}\n\
              icon_pack_path={}\n\
              bundled_icon_style={}\n\
              icon_pack_invert_mismatch={}\n\
              select_after_paste={}\n\
             onnx_runtime_path={}\n\
             birefnet_model_path={}\n\
             paintdotnet_plugins_enabled={}\n\
             language={}\n\
             language_tag_version=2\n\
             default_canvas_width={}\n\
             default_canvas_height={}\n\
             create_canvas_on_startup={}\n\
             confirm_on_exit={}\n",
            self.preferred_gpu,
            Self::color_to_str(self.pixel_grid_outline_color),
            Self::color_to_str(self.pixel_grid_center_color),
            self.pixel_grid_opacity,
            self.pixel_grid_dashed,
            self.selection_outline_opacity,
            Self::color_to_str(self.selection_stripe_color),
            self.selection_stripe_alpha,
            self.max_undo_steps,
            self.auto_save_minutes,
            Self::color_to_str(effective_accent.light_normal),
            Self::color_to_str(effective_accent.light_faint),
            Self::color_to_str(effective_accent.light_strong),
            Self::color_to_str(effective_accent.dark_normal),
            Self::color_to_str(effective_accent.dark_faint),
            Self::color_to_str(effective_accent.dark_strong),
            self.neon_mode,
            self.checkerboard_brightness,
            self.low_latency_present,
            self.animated_selection_ants,
            crate::services::storage::encode_resource_path(&self.icon_pack_path),
            self.bundled_icon_style.key(),
            self.icon_pack_invert_mismatch,
            self.select_after_paste,
            crate::services::storage::encode_resource_path(&self.onnx_runtime_path),
            crate::services::storage::encode_resource_path(&self.birefnet_model_path),
            self.paintdotnet_plugins_enabled,
            self.language,
            self.default_canvas_width,
            self.default_canvas_height,
            self.create_canvas_on_startup,
            self.confirm_on_exit,
        );
        // Append keybinding lines
        let mut content = content;
        content.push_str(&format!(
            "heic_library_path={}\n",
            serde_json::to_string(&crate::services::storage::encode_resource_path(
                &self.heic_library_path
            ))
            .unwrap()
        ));
        content.push_str(&format!(
            "frame_rate_detect_screen={}\nframe_rate_limit={}\n",
            self.frame_rate_detect_screen,
            self.frame_rate_limit.clamp(15, 360)
        ));
        content.push_str(&format!("show_debug_panel={}\n", self.show_debug_panel));
        content.push_str(&format!("show_tool_info={}\n", self.show_tool_info));
        content.push_str(&format!(
            "debug_show_canvas_size={}\n",
            self.debug_show_canvas_size
        ));
        content.push_str(&format!("debug_show_zoom={}\n", self.debug_show_zoom));
        content.push_str(&format!("debug_show_fps={}\n", self.debug_show_fps));
        content.push_str(&format!("debug_show_gpu={}\n", self.debug_show_gpu));
        content.push_str(&format!(
            "debug_show_operations={}\n",
            self.debug_show_operations
        ));
        content.push_str(&format!("info_font_size={}\n", self.info_font_size));
        content.push_str(&format!("info_opacity={}\n", self.info_opacity));
        for (key, color) in [
            ("info_text_color", self.info_text_color),
            ("info_background_color", self.info_background_color),
        ] {
            if let Some(color) = color {
                content.push_str(&format!(
                    "{key}={}\n",
                    serde_json::to_string(&color).unwrap()
                ));
            }
        }
        content.push_str(&format!(
            "onnx_cpu_memory_arena={}\nonnx_graph_optimization={}\n",
            self.onnx_cpu_memory_arena,
            serde_json::to_string(&self.onnx_graph_optimization).unwrap()
        ));
        content.push_str(&format!(
            "middle_click_close_tabs={}\n",
            self.middle_click_close_tabs
        ));
        for (key, value) in [
            ("ui_polish", serde_json::to_string(&self.ui_polish)),
            ("glass", serde_json::to_string(&self.glass)),
            ("automation", serde_json::to_string(&self.automation)),
            ("ruler", serde_json::to_string(&self.ruler)),
            ("tooltip_delay", serde_json::to_string(&self.tooltip_delay)),
            (
                "resize_grip_color",
                serde_json::to_string(&self.resize_grip_color.map(|c| [c.r(), c.g(), c.b()])),
            ),
            (
                "resize_grip_opacity",
                serde_json::to_string(&self.resize_grip_opacity),
            ),
            (
                "last_export_format",
                serde_json::to_string(&self.last_export_format),
            ),
            (
                "last_export_directory",
                serde_json::to_string(&self.last_export_directory),
            ),
            (
                "export_options",
                serde_json::to_string(&self.export_options),
            ),
            ("recent_files", serde_json::to_string(&self.recent_files)),
            (
                "dialog_preferences",
                serde_json::to_string(&self.dialog_preferences),
            ),
            (
                "persist_colors_panel_size",
                serde_json::to_string(&self.persist_colors_panel_size),
            ),
            ("workspace", serde_json::to_string(&self.workspace)),
            (
                "workspace_profiles",
                serde_json::to_string(&self.workspace_profiles),
            ),
        ] {
            if let Ok(value) = value {
                content.push_str(&format!("{key}={value}\n"));
            }
        }

        content.push_str(&format!(
            "persist_window_width={}\n",
            self.persist_window_width
        ));
        content.push_str(&format!(
            "persist_window_height={}\n",
            self.persist_window_height
        ));
        content.push_str(&format!(
            "persist_window_pos={}\n",
            Self::opt_pair_to_str(self.persist_window_pos)
        ));
        content.push_str(&format!(
            "persist_tools_visible={}\n",
            self.persist_tools_visible
        ));
        content.push_str(&format!(
            "persist_layers_visible={}\n",
            self.persist_layers_visible
        ));
        content.push_str(&format!(
            "persist_history_visible={}\n",
            self.persist_history_visible
        ));
        content.push_str(&format!(
            "persist_colors_visible={}\n",
            self.persist_colors_visible
        ));
        content.push_str(&format!(
            "persist_palette_visible={}\n",
            self.persist_palette_visible
        ));
        content.push_str(&format!(
            "persist_script_editor_visible={}\n",
            self.persist_script_editor_visible
        ));
        content.push_str(&format!("escape_deselect={}\n", self.escape_deselect));
        content.push_str(&format!("enter_deselect={}\n", self.enter_deselect));
        content.push_str(&format!(
            "undo_tool_adjustments={}\n",
            self.undo_tool_adjustments
        ));
        content.push_str(&format!(
            "brush_browser={}\n",
            serde_json::to_string(&self.brush_browser).unwrap()
        ));
        content.push_str(&format!(
            "painting_tool_settings={}\n",
            serde_json::to_string(&self.painting_tool_settings).unwrap()
        ));
        content.push_str(&format!(
            "brush_saved_presets={}\n",
            serde_json::to_string(&self.brush_saved_presets).unwrap()
        ));
        content.push_str(&format!(
            "brush_preset_controls={}\n",
            self.brush_preset_controls
        ));
        content.push_str(&format!(
            "persisted_brush_engine={}\n",
            serde_json::to_string(&self.persisted_brush_engine.sanitized()).unwrap()
        ));
        content.push_str(&format!(
            "show_advanced_brush_controls={}\n",
            self.show_advanced_brush_controls
        ));
        content.push_str(&format!(
            "tablet_pressure_enabled={}\n",
            self.tablet_pressure_enabled
        ));
        content.push_str(&format!(
            "paste_at_source_position={}\n",
            self.paste_at_source_position
        ));
        content.push_str(&format!("paste_keep_visible={}\n", self.paste_keep_visible));
        content.push_str(&format!(
            "legacy_clipboard_shortcuts={}\n",
            self.legacy_clipboard_shortcuts
        ));
        content.push_str(&format!(
            "persist_tools_panel_size={}\n",
            Self::opt_pair_to_str(self.persist_tools_panel_size)
        ));
        content.push_str(&format!(
            "persist_tools_panel_pos={}\n",
            Self::opt_pair_to_str(self.persist_tools_panel_pos)
        ));
        content.push_str(&format!(
            "persist_layers_panel_right_offset={}\n",
            Self::opt_pair_to_str(self.persist_layers_panel_right_offset)
        ));
        content.push_str(&format!(
            "persist_layers_panel_size={}\n",
            Self::opt_pair_to_str(self.persist_layers_panel_size)
        ));
        content.push_str(&format!(
            "persist_history_panel_right_offset={}\n",
            Self::opt_pair_to_str(self.persist_history_panel_right_offset)
        ));
        content.push_str(&format!(
            "persist_history_panel_size={}\n",
            Self::opt_pair_to_str(self.persist_history_panel_size)
        ));
        content.push_str(&format!(
            "persist_colors_panel_left_offset={}\n",
            Self::opt_pair_to_str(self.persist_colors_panel_left_offset)
        ));
        content.push_str(&format!(
            "persist_palette_panel_size={}\n",
            Self::opt_pair_to_str(self.persist_palette_panel_size)
        ));
        content.push_str(&format!(
            "persist_palette_panel_pos={}\n",
            Self::opt_pair_to_str(self.persist_palette_panel_pos)
        ));
        content.push_str(&format!(
            "persist_palette_panel_left_offset={}\n",
            Self::opt_pair_to_str(self.persist_palette_panel_left_offset)
        ));
        content.push_str(&format!(
            "persist_palette_panel_right_offset={}\n",
            Self::opt_pair_to_str(self.persist_palette_panel_right_offset)
        ));
        content.push_str(&format!(
            "persist_palette_recent_colors={}\n",
            self.persist_palette_recent_colors
        ));
        content.push_str(&format!(
            "persist_script_right_offset={}\n",
            Self::opt_pair_to_str(self.persist_script_right_offset)
        ));
        content.push_str(&format!(
            "persist_colors_panel_pos={}\n",
            Self::opt_pair_to_str(self.persist_colors_panel_pos)
        ));
        content.push_str(&format!(
            "persist_colors_section_mask={}\n",
            self.persist_colors_section_mask
        ));
        content.push_str(&format!(
            "persist_colors_panel_expanded={}\n",
            self.persist_colors_panel_expanded
        ));
        content.push_str(&format!(
            "persist_new_file_lock_aspect={}\n",
            self.persist_new_file_lock_aspect
        ));
        content.push_str(&format!(
            "persist_resize_lock_aspect={}\n",
            self.persist_resize_lock_aspect
        ));
        content.push_str(&format!(
            "persisted_active_tool={}\n",
            self.persisted_active_tool
        ));
        content.push_str(&format!(
            "persisted_brush_size={}\n",
            self.persisted_brush_size
        ));
        content.push_str(&format!(
            "persisted_brush_hardness={}\n",
            self.persisted_brush_hardness
        ));
        content.push_str(&format!(
            "persisted_brush_opacity={}\n",
            self.persisted_brush_opacity
        ));
        content.push_str(&format!(
            "persisted_brush_flow={}\n",
            self.persisted_brush_flow
        ));
        content.push_str(&format!(
            "persisted_brush_spacing={}\n",
            self.persisted_brush_spacing
        ));
        content.push_str(&format!(
            "persisted_brush_scatter={}\n",
            self.persisted_brush_scatter
        ));
        content.push_str(&format!(
            "persisted_brush_hue_jitter={}\n",
            self.persisted_brush_hue_jitter
        ));
        content.push_str(&format!(
            "persisted_brush_brightness_jitter={}\n",
            self.persisted_brush_brightness_jitter
        ));
        content.push_str(&format!(
            "persisted_brush_anti_aliased={}\n",
            self.persisted_brush_anti_aliased
        ));
        content.push_str(&format!(
            "persisted_pressure_size={}\n",
            self.persisted_pressure_size
        ));
        content.push_str(&format!(
            "persisted_pressure_opacity={}\n",
            self.persisted_pressure_opacity
        ));
        content.push_str(&format!(
            "persisted_pressure_min_size={}\n",
            self.persisted_pressure_min_size
        ));
        content.push_str(&format!(
            "persisted_pressure_min_opacity={}\n",
            self.persisted_pressure_min_opacity
        ));
        content.push_str(&format!(
            "persisted_brush_mode={}\n",
            self.persisted_brush_mode
        ));
        content.push_str(&format!(
            "persisted_selection_mode={}\npersisted_lasso_mode={}\n",
            self.persisted_selection_mode.settings_key(),
            self.persisted_lasso_mode.settings_key(),
        ));
        content.push_str(&format!(
            "persisted_brush_tip={}\n",
            self.persisted_brush_tip
        ));
        // Save custom brush tips (name, category, base64 png)
        for (name, cat, b64) in &self.custom_brush_tips {
            content.push_str(&format!("custom_brush_tip={},{},{}\n", name, cat, b64));
        }
        for (name, cat, b64) in &self.custom_shapes {
            content.push_str(&format!("custom_shape={},{},{}\n", name, cat, b64));
        }
        content.push_str(&format!(
            "persisted_fill_tolerance={}\n",
            self.persisted_fill_tolerance
        ));
        content.push_str(&format!(
            "persisted_fill_anti_aliased={}\n",
            self.persisted_fill_anti_aliased
        ));
        content.push_str(&format!(
            "persisted_fill_global={}\n",
            self.persisted_fill_global
        ));
        content.push_str(&format!(
            "persisted_wand_tolerance={}\n",
            self.persisted_wand_tolerance
        ));
        content.push_str(&format!(
            "persisted_wand_anti_aliased={}\n",
            self.persisted_wand_anti_aliased
        ));
        content.push_str(&format!(
            "persisted_wand_global={}\n",
            self.persisted_wand_global
        ));
        content.push_str(&format!(
            "persisted_color_remover_tolerance={}\n",
            self.persisted_color_remover_tolerance
        ));
        content.push_str(&format!(
            "persisted_color_remover_smoothness={}\n",
            self.persisted_color_remover_smoothness
        ));
        content.push_str(&format!(
            "persisted_color_remover_contiguous={}\n",
            self.persisted_color_remover_contiguous
        ));
        content.push_str(&format!(
            "persisted_smudge_strength={}\n",
            self.persisted_smudge_strength
        ));
        content.push_str(&format!(
            "persisted_shapes_fill_mode={}\n",
            self.persisted_shapes_fill_mode
        ));
        content.push_str(&format!(
            "persisted_shapes_anti_alias={}\n",
            self.persisted_shapes_anti_alias
        ));
        content.push_str(&format!(
            "persisted_shapes_corner_radius={}\n",
            self.persisted_shapes_corner_radius
        ));
        content.push_str(&format!(
            "persisted_move_interpolation={}\n",
            self.persisted_move_interpolation
        ));
        content.push_str(&format!(
            "persisted_move_anti_aliasing={}\n",
            self.persisted_move_anti_aliasing
        ));
        content.push_str(&format!(
            "persisted_selection_resize_aa={}\n",
            self.persisted_selection_resize_aa
        ));
        content.push_str(&format!(
            "persisted_stroke_stabilization={}\n",
            self.persisted_stroke_stabilization
        ));
        content.push_str(&format!(
            "persisted_text_font_family={}\n",
            self.persisted_text_font_family
        ));
        content.push_str(&format!(
            "clipboard_copy_transparent_cutout={}\n",
            self.clipboard_copy_transparent_cutout
        ));
        content.push_str(&format!(
            "persist_window_maximized={}\n",
            self.persist_window_maximized
        ));
        for (idx, color) in self.folder_color_palette.iter().enumerate() {
            content.push_str(&format!(
                "folder_color_{}={}\n",
                idx,
                Self::color_to_str(*color)
            ));
        }
        for line in self.keybindings.to_config_lines() {
            content.push_str(&line);
            content.push('\n');
        }
        // Append advanced customization settings
        let density_str = match self.ui_density {
            UiDensity::Compact => "compact",
            UiDensity::Normal => "normal",
            UiDensity::Spacious => "spacious",
        };
        content.push_str(&format!(
            "advanced_customization={}\n",
            self.advanced_customization
        ));
        content.push_str(&format!("ui_density={density_str}\n"));
        content.push_str(&format!(
            "canvas_grid_visible={}\n",
            self.canvas_grid_visible
        ));
        content.push_str(&format!(
            "canvas_grid_opacity={}\n",
            self.canvas_grid_opacity
        ));
        content.push_str(&format!("glow_intensity={}\n", self.glow_intensity));
        content.push_str(&format!("shadow_strength={}\n", self.shadow_strength));
        if let Some(v) = self.history_rounding {
            content.push_str(&format!("history_rounding={v}\n"));
        }
        if let Some(v) = self.history_animations {
            content.push_str(&format!("history_animations={v}\n"));
        }
        if let Some(v) = self.history_placeholder_opacity {
            content.push_str(&format!("history_placeholder_opacity={v}\n"));
        }
        if let Some(v) = self.widget_rounding {
            content.push_str(&format!("widget_rounding={v}\n"));
        }
        if let Some(v) = self.window_rounding {
            content.push_str(&format!("window_rounding={v}\n"));
        }
        if let Some(v) = self.menu_rounding {
            content.push_str(&format!("menu_rounding={v}\n"));
        }
        if let Ok(value) = serde_json::to_string(&self.tool_shelf) {
            content.push_str(&format!("tool_shelf={value}\n"));
        }
        content.push_str(&format!("tools_show_colors={}\n", self.tools_show_colors));
        content.push_str(&format!(
            "tools_palette={}\n",
            serde_json::to_string(&self.tools_palette).unwrap()
        ));
        if let Some(v) = self.tool_shelf_rounding {
            content.push_str(&format!("tool_shelf_rounding={v}\n"));
        }
        if let Some(v) = self.tool_button_rounding {
            content.push_str(&format!("tool_button_rounding={v}\n"));
        }
        if let Some(v) = self.badge_rounding {
            content.push_str(&format!("badge_rounding={v}\n"));
        }
        if let Some(v) = self.tab_rounding {
            content.push_str(&format!("tab_rounding={v}\n"));
        }
        if let Some(v) = self.dialog_rounding {
            content.push_str(&format!("dialog_rounding={v}\n"));
        }
        // Color overrides — skip lines for None values (saves space)
        let ov_fields: &[(&str, Option<Color32>)] = &[
            ("ov_bg_color", self.ov_bg_color),
            ("ov_panel_bg", self.ov_panel_bg),
            ("ov_window_bg", self.ov_window_bg),
            ("ov_bg2", self.ov_bg2),
            ("ov_bg3", self.ov_bg3),
            ("ov_text_color", self.ov_text_color),
            ("ov_text_muted", self.ov_text_muted),
            ("ov_text_faint", self.ov_text_faint),
            ("ov_border_color", self.ov_border_color),
            ("ov_border_lit", self.ov_border_lit),
            ("ov_separator_color", self.ov_separator_color),
            ("ov_button_bg", self.ov_button_bg),
            ("ov_button_hover", self.ov_button_hover),
            ("ov_button_active", self.ov_button_active),
            ("ov_floating_window_bg", self.ov_floating_window_bg),
            ("ov_tool_shelf_bg", self.ov_tool_shelf_bg),
            ("ov_tool_shelf_border", self.ov_tool_shelf_border),
            ("ov_toolbar_bg", self.ov_toolbar_bg),
            ("ov_menu_bg", self.ov_menu_bg),
            ("ov_icon_button_bg", self.ov_icon_button_bg),
            ("ov_icon_button_active", self.ov_icon_button_active),
            ("ov_icon_button_disabled", self.ov_icon_button_disabled),
            ("ov_text_input_bg", self.ov_text_input_bg),
            ("ov_stepper_button_bg", self.ov_stepper_button_bg),
            ("ov_canvas_bg_top", self.ov_canvas_bg_top),
            ("ov_canvas_bg_bottom", self.ov_canvas_bg_bottom),
            ("ov_glow_accent", self.ov_glow_accent),
            ("ov_accent3", self.ov_accent3),
            ("ov_accent4", self.ov_accent4),
        ];
        for (key, val) in ov_fields {
            if let Some(c) = val {
                content.push_str(&format!("{}={}\n", key, Self::color_to_str(*c)));
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        crate::config::persistence::request(path, content);
        #[cfg(target_arch = "wasm32")]
        crate::config::persistence::request(std::path::PathBuf::from("web-settings"), content);
    }

    /// Load settings from disk (returns default if file missing or corrupt)
    pub fn load() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let content = {
            let Some(path) = Self::settings_path() else {
                return Self::default();
            };
            let Ok(content) = std::fs::read_to_string(&path) else {
                return Self::default();
            };
            content
        };
        #[cfg(target_arch = "wasm32")]
        let Some(content) = crate::web_storage::load_settings() else {
            return Self::default();
        };

        let mut s = Self::default();
        for line in content.lines() {
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim();
            let val = val.trim();
            match key {
                "heic_library_path" => {
                    s.heic_library_path = serde_json::from_str(val).unwrap_or_default()
                }
                "show_debug_panel" => {
                    s.show_debug_panel = val.parse().unwrap_or(s.show_debug_panel)
                }
                "show_tool_info" => s.show_tool_info = val.parse().unwrap_or(s.show_tool_info),
                "debug_show_canvas_size" => {
                    s.debug_show_canvas_size = val.parse().unwrap_or(s.debug_show_canvas_size)
                }
                "debug_show_zoom" => s.debug_show_zoom = val.parse().unwrap_or(s.debug_show_zoom),
                "debug_show_fps" => s.debug_show_fps = val.parse().unwrap_or(s.debug_show_fps),
                "debug_show_gpu" => s.debug_show_gpu = val.parse().unwrap_or(s.debug_show_gpu),
                "debug_show_operations" => {
                    s.debug_show_operations = val.parse().unwrap_or(s.debug_show_operations)
                }
                "glass" => {
                    if let Ok(mut v) = serde_json::from_str::<crate::ui::glass::GlassSettings>(val)
                    {
                        v.sanitize();
                        s.glass = v;
                    }
                }
                "automation" => {
                    if let Ok(v) = serde_json::from_str(val) {
                        s.automation = v;
                    }
                }
                "ui_polish" => {
                    if let Ok(mut value) =
                        serde_json::from_str::<crate::ui::polish::PolishSettings>(val)
                    {
                        value.sanitize();
                        s.ui_polish = value;
                    }
                }
                "workspace" => {
                    if let Ok(mut value) =
                        serde_json::from_str::<crate::ui::workspace::WorkspaceSettings>(val)
                    {
                        value.sanitize();
                        s.workspace = value;
                    }
                }
                "workspace_profiles" => {
                    if let Ok(mut profiles) =
                        serde_json::from_str::<Vec<crate::ui::workspace::WorkspaceLayout>>(val)
                    {
                        profiles.retain_mut(|p| p.validate().is_ok());
                        profiles.truncate(32);
                        s.workspace_profiles = profiles;
                    }
                }

                "theme_mode" => {
                    s.theme_mode = match val {
                        "dark" => ThemeMode::Dark,
                        _ => ThemeMode::Light,
                    };
                }
                "theme_preset" => {
                    s.theme_preset = match val {
                        "blue" => ThemePreset::Blue,
                        "orange" => ThemePreset::Orange,
                        "purple" => ThemePreset::Purple,
                        "red" => ThemePreset::Red,
                        "green" => ThemePreset::Green,
                        "lime" => ThemePreset::Lime,
                        "nebula" => ThemePreset::Nebula,
                        "ember" => ThemePreset::Ember,
                        "sakura" => ThemePreset::Sakura,
                        "glacier" => ThemePreset::Glacier,
                        "midnight" => ThemePreset::Midnight,
                        "signal" => ThemePreset::Signal,
                        "custom" => ThemePreset::Custom,
                        _ => ThemePreset::Blue,
                    };
                }
                "gpu_acceleration" => {}
                "preferred_gpu" => {
                    s.preferred_gpu = val.to_string();
                }
                "pixel_grid_mode" => {
                    s.pixel_grid_mode = match val {
                        "on" => PixelGridMode::AlwaysOn,
                        "off" => PixelGridMode::AlwaysOff,
                        _ => PixelGridMode::Auto,
                    };
                }
                "pixel_grid_opacity" => {
                    s.pixel_grid_opacity = val.parse().unwrap_or(0.5);
                }
                "pixel_grid_dashed" => {
                    s.pixel_grid_dashed = val == "true";
                }
                "selection_outline_opacity" => {
                    s.selection_outline_opacity = val.parse().unwrap_or(0.7);
                }
                "pixel_grid_outline_color" => {
                    s.pixel_grid_outline_color =
                        Self::str_to_color(val).unwrap_or(Color32::from_black_alpha(90));
                }
                "pixel_grid_center_color" => {
                    s.pixel_grid_center_color =
                        Self::str_to_color(val).unwrap_or(Color32::from_white_alpha(100));
                }
                "selection_stripe_color" => {
                    s.selection_stripe_color = Self::str_to_color(val)
                        .unwrap_or(Color32::from_rgba_premultiplied(255, 255, 255, 255));
                }
                "selection_stripe_alpha" => {
                    s.selection_stripe_alpha = val.parse().unwrap_or(22);
                }
                key if key.starts_with("folder_color_") => {
                    if let Ok(idx) = key.trim_start_matches("folder_color_").parse::<usize>()
                        && idx < s.folder_color_palette.len()
                        && let Some(color) = Self::str_to_color(val)
                    {
                        s.folder_color_palette[idx] = color;
                    }
                }
                "max_undo_steps" => {
                    s.max_undo_steps = val.parse().unwrap_or(50);
                }
                "auto_save_minutes" => {
                    s.auto_save_minutes = val.parse().unwrap_or(0);
                }
                "accent_light_normal" => {
                    if let Some(c) = Self::str_to_color(val) {
                        s.custom_accent.light_normal = c;
                    }
                }
                "accent_light_faint" => {
                    if let Some(c) = Self::str_to_color(val) {
                        s.custom_accent.light_faint = c;
                    }
                }
                "accent_light_strong" => {
                    if let Some(c) = Self::str_to_color(val) {
                        s.custom_accent.light_strong = c;
                    }
                }
                "accent_dark_normal" => {
                    if let Some(c) = Self::str_to_color(val) {
                        s.custom_accent.dark_normal = c;
                    }
                }
                "accent_dark_faint" => {
                    if let Some(c) = Self::str_to_color(val) {
                        s.custom_accent.dark_faint = c;
                    }
                }
                "accent_dark_strong" => {
                    if let Some(c) = Self::str_to_color(val) {
                        s.custom_accent.dark_strong = c;
                    }
                }
                "neon_mode" => {
                    s.neon_mode = val == "true";
                }
                "zoom_filter_mode" => {
                    s.zoom_filter_mode = match val {
                        "nearest" => ZoomFilterMode::Nearest,
                        _ => ZoomFilterMode::Linear,
                    };
                }
                "checkerboard_brightness" => {
                    s.checkerboard_brightness = val.parse().unwrap_or(1.0);
                }
                "frame_rate_detect_screen" => s.frame_rate_detect_screen = val == "true",
                "frame_rate_limit" => {
                    s.frame_rate_limit = val.parse::<u32>().unwrap_or(60).clamp(15, 360)
                }
                "low_latency_present" => {
                    s.low_latency_present = val == "true";
                }
                "animated_selection_ants" => {
                    s.animated_selection_ants = val == "true";
                }
                "icon_pack_path" => {
                    s.icon_pack_path = val.to_string();
                }
                "bundled_icon_style" => {
                    s.bundled_icon_style = if val == "classic" {
                        crate::config::icon_packs::BundledIconStyle::Classic
                    } else {
                        crate::config::icon_packs::BundledIconStyle::Luminous
                    };
                }
                "icon_pack_invert_mismatch" => {
                    s.icon_pack_invert_mismatch = val == "true";
                }
                "middle_click_close_tabs" => {
                    s.middle_click_close_tabs = val == "true";
                }
                "tooltip_delay" => {
                    if let Ok(delay) = val.parse::<f32>()
                        && delay.is_finite()
                    {
                        s.tooltip_delay = delay.clamp(0.0, 3.0);
                    }
                }
                "ruler" => {
                    if let Ok(mut ruler) = serde_json::from_str::<RulerSettings>(val) {
                        ruler.normalize();
                        s.ruler = ruler;
                    }
                }
                "resize_grip_color" => {
                    if let Ok(value) = serde_json::from_str::<Option<[u8; 3]>>(val) {
                        s.resize_grip_color = value.map(|[r, g, b]| Color32::from_rgb(r, g, b));
                    }
                }
                "resize_grip_opacity" => {
                    if let Ok(value) = val.parse::<f32>()
                        && value.is_finite()
                    {
                        s.resize_grip_opacity = value.clamp(0.0, 1.0);
                    }
                }
                "last_export_format" => {
                    if let Ok(value) = serde_json::from_str(val) {
                        s.last_export_format = value;
                    }
                }
                "export_options" => {
                    if let Ok(mut options) = serde_json::from_str::<
                        std::collections::BTreeMap<String, crate::io::export::ExportOptions>,
                    >(val)
                    {
                        options.retain(|key, value| {
                            key == value.format.extension() && value.validate().is_ok()
                        });
                        s.export_options = options;
                    }
                }
                "last_export_directory" => {
                    if let Ok(value) = serde_json::from_str(val) {
                        s.last_export_directory = value;
                    }
                }
                "dialog_preferences" => {
                    if let Ok(value) = serde_json::from_str(val) {
                        s.dialog_preferences = value;
                    }
                }
                "recent_files" => {
                    if let Ok(value) = serde_json::from_str::<Vec<String>>(val) {
                        s.recent_files = value.into_iter().take(20).collect();
                    }
                }
                "select_after_paste" => {
                    s.select_after_paste = val == "true";
                }
                "info_opacity" => {
                    s.info_opacity = val
                        .parse::<f32>()
                        .ok()
                        .filter(|n| n.is_finite())
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                }
                "info_text_color" => {
                    s.info_text_color = serde_json::from_str(val).ok();
                }
                "info_background_color" => {
                    s.info_background_color = serde_json::from_str(val).ok();
                }
                "info_font_size" => {
                    s.info_font_size = val
                        .parse::<f32>()
                        .ok()
                        .filter(|n| n.is_finite())
                        .unwrap_or(12.0)
                        .clamp(10.0, 24.0);
                }
                "onnx_runtime_path" => {
                    s.onnx_runtime_path = val.to_string();
                }
                "onnx_cpu_memory_arena" => {
                    s.onnx_cpu_memory_arena = val == "true";
                }
                "onnx_graph_optimization" => {
                    s.onnx_graph_optimization = serde_json::from_str(val).unwrap_or_default();
                }
                "birefnet_model_path" => {
                    s.heic_library_path =
                        crate::services::storage::decode_resource_path(&s.heic_library_path);
                    s.birefnet_model_path = val.to_string();
                }
                "paintdotnet_plugins_enabled" => {
                    s.paintdotnet_plugins_enabled = val == "true";
                }
                "language" => {
                    s.language = val.to_string();
                }
                "confirm_on_exit" => {
                    s.confirm_on_exit = val == "true";
                }
                "persist_window_width" => {
                    s.persist_window_width = val.parse().unwrap_or(1280.0);
                }
                "persist_window_height" => {
                    s.persist_window_height = val.parse().unwrap_or(720.0);
                }
                "persist_window_pos" => {
                    s.persist_window_pos = Self::str_to_opt_pair(val);
                }
                "persist_tools_visible" => {
                    s.persist_tools_visible = val == "true";
                }
                "persist_layers_visible" => {
                    s.persist_layers_visible = val == "true";
                }
                "persist_history_visible" => {
                    s.persist_history_visible = val == "true";
                }
                "persist_colors_visible" => {
                    s.persist_colors_visible = val == "true";
                }
                "persist_palette_visible" => {
                    s.persist_palette_visible = val == "true";
                }
                "persist_script_editor_visible" => {
                    s.persist_script_editor_visible = val == "true";
                }
                "persist_tools_panel_pos" => {
                    s.persist_tools_panel_pos = Self::str_to_opt_pair(val);
                }
                "persist_layers_panel_right_offset" => {
                    s.persist_layers_panel_right_offset = Self::str_to_opt_pair(val);
                }
                "persist_layers_panel_size" => {
                    s.persist_layers_panel_size = Self::str_to_opt_pair(val);
                }
                "persist_history_panel_right_offset" => {
                    s.persist_history_panel_right_offset = Self::str_to_opt_pair(val);
                }
                "persist_history_panel_size" => {
                    s.persist_history_panel_size = Self::str_to_opt_pair(val);
                }
                "persist_colors_panel_left_offset" => {
                    s.persist_colors_panel_left_offset = Self::str_to_opt_pair(val);
                }
                "persist_palette_panel_size" => {
                    s.persist_palette_panel_size = Self::str_to_opt_pair(val);
                }
                "persist_palette_panel_pos" => {
                    s.persist_palette_panel_pos = Self::str_to_opt_pair(val);
                }
                "persist_palette_panel_left_offset" => {
                    s.persist_palette_panel_left_offset = Self::str_to_opt_pair(val);
                }
                "persist_palette_panel_right_offset" => {
                    s.persist_palette_panel_right_offset = Self::str_to_opt_pair(val);
                }
                "persist_palette_recent_colors" => {
                    s.persist_palette_recent_colors = val.to_string();
                }
                "persist_script_right_offset" => {
                    s.persist_script_right_offset = Self::str_to_opt_pair(val);
                }
                "persist_colors_panel_pos" => {
                    s.persist_colors_panel_pos = Self::str_to_opt_pair(val);
                }
                "persist_colors_panel_size" => {
                    s.persist_colors_panel_size = serde_json::from_str::<Option<(f32, f32)>>(val)
                        .ok()
                        .flatten()
                        .filter(|(w, h)| {
                            w.is_finite() && h.is_finite() && *w >= 150.0 && *h >= 210.0
                        });
                }
                "persist_colors_section_mask" => {
                    s.persist_colors_section_mask = val.parse::<u8>().unwrap_or(1) & 7;
                }
                "persist_colors_panel_expanded" => {
                    s.persist_colors_panel_expanded = val == "true";
                }
                "persist_new_file_lock_aspect" => {
                    s.persist_new_file_lock_aspect = val == "true";
                }
                "persist_resize_lock_aspect" => {
                    s.persist_resize_lock_aspect = val == "true";
                }
                "persisted_active_tool" => {
                    s.persisted_active_tool = val.to_string();
                }
                "persisted_brush_size" => {
                    s.persisted_brush_size = val.parse().unwrap_or(10.0);
                }
                "persisted_brush_hardness" => {
                    s.persisted_brush_hardness = val.parse().unwrap_or(0.75);
                }
                "persisted_stroke_stabilization" => {
                    s.persisted_stroke_stabilization = val.parse().unwrap_or(0.0);
                }
                "persisted_brush_opacity" => {
                    s.persisted_brush_opacity = val.parse::<f32>().unwrap_or(1.0).clamp(0.0, 1.0);
                }
                "persisted_brush_flow" => {
                    s.persisted_brush_flow = val.parse().unwrap_or(1.0);
                }
                "persisted_brush_spacing" => {
                    s.persisted_brush_spacing = val.parse().unwrap_or(0.01);
                }
                "persisted_brush_scatter" => {
                    s.persisted_brush_scatter = val.parse().unwrap_or(0.0);
                }
                "persisted_brush_hue_jitter" => {
                    s.persisted_brush_hue_jitter = val.parse().unwrap_or(0.0);
                }
                "persisted_brush_brightness_jitter" => {
                    s.persisted_brush_brightness_jitter = val.parse().unwrap_or(0.0);
                }
                "persisted_brush_anti_aliased" => {
                    s.persisted_brush_anti_aliased = val == "true";
                }
                "persisted_pressure_size" => {
                    s.persisted_pressure_size = val == "true";
                }
                "persisted_pressure_opacity" => {
                    s.persisted_pressure_opacity = val == "true";
                }
                "persisted_pressure_min_size" => {
                    s.persisted_pressure_min_size = val.parse().unwrap_or(0.1);
                }
                "persisted_pressure_min_opacity" => {
                    s.persisted_pressure_min_opacity = val.parse().unwrap_or(0.1);
                }
                "persisted_brush_mode" => {
                    s.persisted_brush_mode = val.to_string();
                }
                "persisted_selection_mode" => {
                    s.persisted_selection_mode =
                        crate::canvas::SelectionMode::from_settings_key(val);
                }
                "persisted_lasso_mode" => {
                    s.persisted_lasso_mode = crate::canvas::SelectionMode::from_settings_key(val);
                }
                "persisted_brush_tip" => {
                    s.persisted_brush_tip = val.to_string();
                }
                "custom_brush_tip" => {
                    // Format: name,category,base64data
                    if let Some((rest, b64)) = val.rsplit_once(',')
                        && let Some((name, cat)) = rest.split_once(',')
                    {
                        s.custom_brush_tips.push((
                            name.to_string(),
                            cat.to_string(),
                            b64.to_string(),
                        ));
                    }
                }
                "custom_shape" => {
                    if let Some((rest, b64)) = val.rsplit_once(',')
                        && let Some((name, cat)) = rest.split_once(',')
                    {
                        s.custom_shapes
                            .push((name.to_string(), cat.to_string(), b64.to_string()));
                    }
                }
                "persisted_fill_tolerance" => {
                    s.persisted_fill_tolerance = val.parse().unwrap_or(5.0);
                }
                "persisted_fill_anti_aliased" => {
                    s.persisted_fill_anti_aliased = val == "true";
                }
                "persisted_fill_global" => {
                    s.persisted_fill_global = val == "true";
                }
                "persisted_wand_tolerance" => {
                    s.persisted_wand_tolerance = val.parse().unwrap_or(crate::components::tools::DEFAULT_WAND_TOLERANCE);
                }
                "persisted_wand_anti_aliased" => {
                    s.persisted_wand_anti_aliased = val == "true";
                }
                "persisted_wand_global" => {
                    s.persisted_wand_global = val == "true";
                }
                "persisted_color_remover_tolerance" => {
                    s.persisted_color_remover_tolerance = val.parse().unwrap_or(5.0);
                }
                "persisted_color_remover_smoothness" => {
                    s.persisted_color_remover_smoothness = val.parse().unwrap_or(3);
                }
                "persisted_color_remover_contiguous" => {
                    s.persisted_color_remover_contiguous = val == "true";
                }
                "persisted_smudge_strength" => {
                    s.persisted_smudge_strength = val.parse().unwrap_or(0.6);
                }
                "persisted_shapes_fill_mode" => {
                    s.persisted_shapes_fill_mode = val.to_string();
                }
                "persisted_shapes_anti_alias" => {
                    s.persisted_shapes_anti_alias = val == "true";
                }
                "persisted_shapes_corner_radius" => {
                    s.persisted_shapes_corner_radius = val.parse().unwrap_or(10.0);
                }
                "persisted_move_interpolation" => {
                    s.persisted_move_interpolation = val.to_string();
                }
                "persisted_move_anti_aliasing" => {
                    s.persisted_move_anti_aliasing = val == "true";
                }
                "persisted_selection_resize_aa" => {
                    s.persisted_selection_resize_aa = val == "true";
                }
                "persisted_text_font_family" => {
                    s.persisted_text_font_family = val.to_string();
                }
                "clipboard_copy_transparent_cutout" => {
                    s.clipboard_copy_transparent_cutout = val == "true";
                }
                "persist_window_maximized" => {
                    s.persist_window_maximized = val == "true";
                }
                "default_canvas_width" => {
                    s.default_canvas_width = val.parse().unwrap_or(800u32).clamp(1, 65535);
                }
                "default_canvas_height" => {
                    s.default_canvas_height = val.parse().unwrap_or(600u32).clamp(1, 65535);
                }
                "create_canvas_on_startup" => {
                    s.create_canvas_on_startup = val == "true";
                }
                // Advanced customization fields
                "advanced_customization" => {
                    s.advanced_customization = val == "true";
                }
                "ui_density" => {
                    s.ui_density = match val {
                        "compact" => UiDensity::Compact,
                        "spacious" => UiDensity::Spacious,
                        _ => UiDensity::Normal,
                    };
                }
                "canvas_grid_visible" => {
                    s.canvas_grid_visible = val == "true";
                }
                "canvas_grid_opacity" => {
                    s.canvas_grid_opacity = val.parse().unwrap_or(0.4);
                }
                "glow_intensity" => {
                    s.glow_intensity = val.parse().unwrap_or(1.0);
                }
                "shadow_strength" => {
                    s.shadow_strength = val.parse().unwrap_or(1.0);
                }
                "history_rounding" => {
                    s.history_rounding = val.parse::<f32>().ok().map(|v| v.clamp(0.0, 24.0));
                }
                "history_animations" => {
                    s.history_animations = val.parse().ok();
                }
                "history_placeholder_opacity" => {
                    s.history_placeholder_opacity =
                        val.parse::<f32>().ok().map(|v| v.clamp(0.0, 1.0));
                }
                "widget_rounding" => {
                    s.widget_rounding = val.parse().ok();
                }
                "window_rounding" => {
                    s.window_rounding = val.parse().ok();
                }
                "menu_rounding" => {
                    s.menu_rounding = val.parse().ok();
                }
                "tool_shelf" => {
                    if let Ok(mut shelf) = serde_json::from_str::<ToolShelfSettings>(val) {
                        shelf.normalize();
                        s.tool_shelf = shelf;
                    }
                }
                "tools_palette" => {
                    if let Ok(mut value) = serde_json::from_str::<ToolsPaletteSettings>(val) {
                        value.normalize();
                        s.tools_palette = value;
                    }
                }
                "tools_show_colors" => s.tools_show_colors = val == "true",
                "escape_deselect" => s.escape_deselect = val == "true",
                "enter_deselect" => s.enter_deselect = val == "true",
                "undo_tool_adjustments" => s.undo_tool_adjustments = val == "true",
                "tablet_pressure_enabled" => s.tablet_pressure_enabled = val == "true",
                "brush_browser" => {
                    if let Ok(value) = serde_json::from_str(val) {
                        s.brush_browser = value;
                    }
                }
                "painting_tool_settings" => {
                    if let Ok(value) = serde_json::from_str(val) {
                        s.painting_tool_settings = value;
                    }
                }
                "brush_saved_presets" => {
                    if let Ok(value) = serde_json::from_str(val) {
                        s.brush_saved_presets = value;
                    }
                }
                "brush_preset_controls" => s.brush_preset_controls = val == "true",
                "persisted_brush_engine" => {
                    if let Ok(engine) =
                        serde_json::from_str::<crate::brushes::BrushEngineSettings>(val)
                    {
                        s.persisted_brush_engine = engine.sanitized();
                    }
                }
                "show_advanced_brush_controls" => s.show_advanced_brush_controls = val == "true",
                "paste_at_source_position" => s.paste_at_source_position = val == "true",
                "paste_keep_visible" => s.paste_keep_visible = val == "true",
                "legacy_clipboard_shortcuts" => s.legacy_clipboard_shortcuts = val == "true",
                "persist_tools_panel_size" => {
                    s.persist_tools_panel_size = Self::str_to_opt_pair(val)
                }
                "tool_shelf_rounding" => {
                    s.tool_shelf_rounding = val.parse().ok();
                }
                "tool_button_rounding" => {
                    s.tool_button_rounding = val.parse().ok();
                }
                "badge_rounding" => {
                    s.badge_rounding = val.parse().ok();
                }
                "tab_rounding" => {
                    s.tab_rounding = val.parse().ok();
                }
                "dialog_rounding" => {
                    s.dialog_rounding = val.parse().ok();
                }
                // Color overrides
                "ov_bg_color" => {
                    s.ov_bg_color = Self::str_to_opt_color(val);
                }
                "ov_panel_bg" => {
                    s.ov_panel_bg = Self::str_to_opt_color(val);
                }
                "ov_window_bg" => {
                    s.ov_window_bg = Self::str_to_opt_color(val);
                }
                "ov_bg2" => {
                    s.ov_bg2 = Self::str_to_opt_color(val);
                }
                "ov_bg3" => {
                    s.ov_bg3 = Self::str_to_opt_color(val);
                }
                "ov_text_color" => {
                    s.ov_text_color = Self::str_to_opt_color(val);
                }
                "ov_text_muted" => {
                    s.ov_text_muted = Self::str_to_opt_color(val);
                }
                "ov_text_faint" => {
                    s.ov_text_faint = Self::str_to_opt_color(val);
                }
                "ov_border_color" => {
                    s.ov_border_color = Self::str_to_opt_color(val);
                }
                "ov_border_lit" => {
                    s.ov_border_lit = Self::str_to_opt_color(val);
                }
                "ov_separator_color" => {
                    s.ov_separator_color = Self::str_to_opt_color(val);
                }
                "ov_button_bg" => {
                    s.ov_button_bg = Self::str_to_opt_color(val);
                }
                "ov_button_hover" => {
                    s.ov_button_hover = Self::str_to_opt_color(val);
                }
                "ov_button_active" => {
                    s.ov_button_active = Self::str_to_opt_color(val);
                }
                "ov_floating_window_bg" => {
                    s.ov_floating_window_bg = Self::str_to_opt_color(val);
                }
                "ov_tool_shelf_bg" => {
                    s.ov_tool_shelf_bg = Self::str_to_opt_color(val);
                }
                "ov_tool_shelf_border" => {
                    s.ov_tool_shelf_border = Self::str_to_opt_color(val);
                }
                "ov_toolbar_bg" => {
                    s.ov_toolbar_bg = Self::str_to_opt_color(val);
                }
                "ov_menu_bg" => {
                    s.ov_menu_bg = Self::str_to_opt_color(val);
                }
                "ov_icon_button_bg" => {
                    s.ov_icon_button_bg = Self::str_to_opt_color(val);
                }
                "ov_icon_button_active" => {
                    s.ov_icon_button_active = Self::str_to_opt_color(val);
                }
                "ov_icon_button_disabled" => {
                    s.ov_icon_button_disabled = Self::str_to_opt_color(val);
                }
                "ov_text_input_bg" => {
                    s.ov_text_input_bg = Self::str_to_opt_color(val);
                }
                "ov_stepper_button_bg" => {
                    s.ov_stepper_button_bg = Self::str_to_opt_color(val);
                }
                "ov_canvas_bg_top" => {
                    s.ov_canvas_bg_top = Self::str_to_opt_color(val);
                }
                "ov_canvas_bg_bottom" => {
                    s.ov_canvas_bg_bottom = Self::str_to_opt_color(val);
                }
                "ov_glow_accent" => {
                    s.ov_glow_accent = Self::str_to_opt_color(val);
                }
                "ov_accent3" => {
                    s.ov_accent3 = Self::str_to_opt_color(val);
                }
                "ov_accent4" => {
                    s.ov_accent4 = Self::str_to_opt_color(val);
                }
                _ => {
                    // Parse keybinding lines: keybind.ActionName=combo
                    if let Some(action_name) = key.strip_prefix("keybind.") {
                        s.keybindings.load_config_line(action_name, val);
                    }
                }
            }
        }

        if !content
            .lines()
            .any(|line| line.trim_start().starts_with("ui_polish="))
            && s.history_animations == Some(false)
        {
            s.ui_polish.row_motion = false;
        }

        if !content
            .lines()
            .any(|line| line.starts_with("tools_palette="))
            && let Some((width, _)) = s.persist_tools_panel_size
        {
            s.tools_palette.columns = ((width - 20. + 6.) / 32.).round().clamp(1., 25.) as usize;
        }

        let language_tag_version = content
            .lines()
            .filter_map(|line| line.split_once('='))
            .find(|(key, _)| key.trim() == "language_tag_version")
            .and_then(|(_, value)| value.trim().parse::<u32>().ok())
            .unwrap_or(1);
        s.language = crate::i18n::migrate_saved_language(&s.language, language_tag_version);

        // Corruption detection: if language field looks like a number, the
        // settings file was saved with the old misaligned argument order.
        // Reset to defaults to avoid cascading corruption.
        if s.language.parse::<f64>().is_ok() {
            return Self::default();
        }

        // If not custom, override accent with preset colors
        if s.theme_preset != ThemePreset::Custom {
            s.custom_accent = s.theme_preset.accent_colors();
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            s.icon_pack_path = crate::services::storage::decode_resource_path(&s.icon_pack_path);
            s.onnx_runtime_path =
                crate::services::storage::decode_resource_path(&s.onnx_runtime_path);
            s.birefnet_model_path =
                crate::services::storage::decode_resource_path(&s.birefnet_model_path);
        }
        s
    }
}

#[cfg(test)]
mod refinement_tests {
    use super::*;

    #[test]
    fn ruler_theme_roundtrip_legacy_and_invalid_settings_are_safe() {
        let source = AppSettings {
            ruler: RulerSettings {
                monospace: false,
                font_size: 24.0,
                compact_vertical: false,
                vertical_scale: 0.7,
                minor_ticks: false,
                text_color: Some([30, 100, 200]),
                opacity: 0.5,
                background_opacity: 0.25,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut target = AppSettings::default();
        target.import_theme_from_string(&source.export_theme_to_string());
        assert_eq!(target.ruler, source.ruler);
        target.import_theme_from_string("ruler=malformed\n");
        assert_eq!(target.ruler, source.ruler);
        target.import_theme_from_string("ruler={\"font_size\":100,\"opacity\":-1}\n");
        assert_eq!(target.ruler.font_size, 24.0);
        assert_eq!(target.ruler.opacity, 0.0);
        assert_eq!(target.ruler.background_opacity, 0.75);
        assert!(target.ruler.compact_vertical);
        assert_eq!(target.ruler.vertical_scale, 0.8);
        assert!(target.ruler.minor_ticks);
        assert!(!crate::canvas::guides::Guides::default().rulers);
    }

    #[test]
    fn preferences_roundtrip_preserves_tab_and_onnx_options() {
        let settings = AppSettings {
            undo_tool_adjustments: true,
            tablet_pressure_enabled: false,
            brush_browser: crate::brushes::BrowserSettings {
                compact: false,
                preview_size: 36.,
                selection: Some(Color32::from_rgba_premultiplied(12, 20, 30, 80)),
                favourites: vec!["Round Paint".into()],
                category: "Favourites".into(),
                ..Default::default()
            },
            show_advanced_brush_controls: true,
            brush_preset_controls: false,
            persisted_brush_engine: crate::brushes::BrushEngineSettings {
                smoothing: 0.7,
                density: 0.9,
                ..Default::default()
            },
            ruler: RulerSettings {
                monospace: false,
                font_size: 18.0,
                text_color: Some([40, 150, 220]),
                tick_color: Some([220, 90, 30]),
                background_color: Some([15, 25, 35]),
                opacity: 0.8,
                background_opacity: 0.6,
                ..Default::default()
            },
            show_debug_panel: false,
            show_tool_info: false,
            debug_show_canvas_size: false,
            debug_show_zoom: false,
            debug_show_fps: true,
            debug_show_gpu: true,
            debug_show_operations: false,
            heic_library_path: "D:/codec test/libheif.dll".into(),
            info_font_size: 18.0,
            info_opacity: 0.65,
            info_text_color: Some([12, 34, 56]),
            info_background_color: Some([210, 220, 230]),
            middle_click_close_tabs: false,
            tooltip_delay: 0.0,
            last_export_format: "webp".into(),
            last_export_directory: "saved exports".into(),
            export_options: std::collections::BTreeMap::from([(
                "png".into(),
                crate::io::export::ExportOptions {
                    png: crate::io::export::png::PngOptions {
                        mode: crate::io::export::png::Mode::GrayAlpha,
                        compression: crate::io::export::png::Compression::Smaller,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )]),
            recent_files: vec!["first.png".into(), "second.pfe".into()],
            persist_colors_panel_size: Some((150.0, 210.0)),
            persist_tools_panel_size: Some((420.0, 170.0)),
            tools_show_colors: false,
            tools_palette: ToolsPaletteSettings {
                hidden: vec!["brush".into(), "wand".into()],
                mode: "grid".into(),
                columns: 6,
                animate_resize: false,
            },
            escape_deselect: false,
            enter_deselect: true,
            persisted_selection_mode: crate::canvas::SelectionMode::Add,
            persisted_lasso_mode: crate::canvas::SelectionMode::Intersect,
            paste_at_source_position: false,
            paste_keep_visible: false,
            legacy_clipboard_shortcuts: false,
            tool_shelf: ToolShelfSettings {
                docked: true,
                opacity: Some(0.4),
                top_separator: Some([10, 120, 230]),
                separator_opacity: 0.35,
                ..Default::default()
            },
            onnx_graph_optimization: crate::ops::ai::GraphOptimization::Basic,
            onnx_cpu_memory_arena: true,
            ..Default::default()
        };
        settings.save();
        crate::config::persistence::drain().unwrap();
        let restored = AppSettings::load();
        assert_eq!(restored.ruler, settings.ruler);
        assert!(!restored.show_debug_panel);
        assert!(!restored.show_tool_info);
        assert!(!restored.debug_show_canvas_size);
        assert!(!restored.debug_show_zoom);
        assert!(restored.debug_show_fps);
        assert!(restored.debug_show_gpu);
        assert!(!restored.debug_show_operations);
        assert_eq!(restored.heic_library_path, settings.heic_library_path);
        assert_eq!(restored.info_font_size, 18.0);
        assert_eq!(restored.info_opacity, 0.65);
        assert_eq!(restored.info_text_color, Some([12, 34, 56]));
        assert_eq!(restored.info_background_color, Some([210, 220, 230]));
        assert!(!restored.middle_click_close_tabs);
        assert_eq!(restored.tooltip_delay, 0.0);
        assert_eq!(restored.last_export_format, "webp");
        assert_eq!(restored.last_export_directory, "saved exports");
        assert_eq!(restored.export_options, settings.export_options);
        assert!(restored.undo_tool_adjustments);
        assert!(!restored.tablet_pressure_enabled);
        assert_eq!(restored.brush_browser, settings.brush_browser);
        assert!(restored.show_advanced_brush_controls);
        assert!(!restored.brush_preset_controls);
        assert_eq!(
            restored.persisted_brush_engine,
            settings.persisted_brush_engine
        );
        assert_eq!(restored.recent_files, ["first.png", "second.pfe"]);
        assert_eq!(restored.persist_colors_panel_size, Some((150.0, 210.0)));
        assert_eq!(restored.persist_tools_panel_size, Some((420.0, 170.0)));
        assert!(!restored.tools_show_colors);
        assert_eq!(restored.tools_palette, settings.tools_palette);
        assert_eq!(restored.tool_shelf.top_separator, Some([10, 120, 230]));
        assert_eq!(restored.tool_shelf.separator_opacity, 0.35);
        assert!(!restored.escape_deselect);
        assert!(restored.enter_deselect);
        assert_eq!(
            restored.persisted_selection_mode,
            settings.persisted_selection_mode
        );
        assert_eq!(restored.persisted_lasso_mode, settings.persisted_lasso_mode);
        assert!(!restored.paste_at_source_position);
        assert!(!restored.paste_keep_visible);
        assert!(!restored.legacy_clipboard_shortcuts);
        assert!(restored.tool_shelf.docked);
        assert_eq!(restored.tool_shelf.opacity, Some(0.4));
        assert!(restored.onnx_cpu_memory_arena);
        assert_eq!(
            restored.onnx_graph_optimization,
            crate::ops::ai::GraphOptimization::Basic
        );
        AppSettings::default().save();
        crate::config::persistence::drain().unwrap();
    }

    #[test]
    fn theme_roundtrip_retains_new_widget_geometry_and_history_opacity() {
        let original = AppSettings {
            advanced_customization: true,
            history_rounding: Some(17.0),
            history_placeholder_opacity: Some(0.35),
            badge_rounding: Some(8.0),
            tab_rounding: Some(3.0),
            ..Default::default()
        };
        let mut imported = AppSettings::default();
        imported.import_theme_from_string(&original.export_theme_to_string());
        assert_eq!(imported.history_rounding, Some(17.0));
        assert_eq!(imported.history_placeholder_opacity, Some(0.35));
        assert_eq!(imported.badge_rounding, Some(8.0));
        assert_eq!(imported.tab_rounding, Some(3.0));
        let mut theme = crate::theme::Theme::default();
        theme.apply_overrides(&imported.build_theme_overrides());
        assert_eq!(theme.history_rounding, 17.0);
        assert_eq!(theme.history_placeholder_opacity, 0.35);
    }
}

/// Pixel grid display modes
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PixelGridMode {
    /// Show grid only when zoomed in enough
    Auto,
    /// Always show grid
    AlwaysOn,
    /// Never show grid
    AlwaysOff,
}

impl PixelGridMode {
    pub fn name(&self) -> String {
        match self {
            PixelGridMode::Auto => t!("pixel_grid_mode.auto"),
            PixelGridMode::AlwaysOn => t!("pixel_grid_mode.always_on"),
            PixelGridMode::AlwaysOff => t!("pixel_grid_mode.always_off"),
        }
    }

    pub fn all() -> &'static [PixelGridMode] {
        &[
            PixelGridMode::Auto,
            PixelGridMode::AlwaysOn,
            PixelGridMode::AlwaysOff,
        ]
    }
}

#[cfg(test)]
mod mega_pass_settings_tests {
    use super::*;
    #[test]
    fn history_animation_preference_roundtrips_theme_export() {
        let original = AppSettings {
            advanced_customization: true,
            history_animations: Some(false),
            ..Default::default()
        };
        let mut imported = AppSettings::default();
        imported.import_theme_from_string(&original.export_theme_to_string());
        assert_eq!(imported.history_animations, Some(false));
        let mut theme = crate::theme::Theme::default();
        theme.apply_overrides(&imported.build_theme_overrides());
        assert!(!theme.history_animations);
    }
}

#[cfg(test)]
mod polish_tests {
    use super::*;
    #[test]
    fn theme_import_preserves_workspace_and_roundtrips_polish() {
        let mut source = AppSettings::default();
        source.ui_polish.mode = crate::ui::polish::MotionMode::Expressive;
        source.ui_polish.icon_gap = 6.0;
        let mut target = AppSettings::default();
        target.workspace.snapping = false;
        let workspace = target.workspace.clone();
        let text = source.export_theme_to_string();
        assert!(!text.contains("workspace="));
        assert!(!text.contains("workspace_profiles="));
        target.import_theme_from_string(&text);
        assert_eq!(target.ui_polish, source.ui_polish);
        assert_eq!(target.workspace, workspace);
    }
    #[test]
    fn legacy_theme_motion_migrates_and_malformed_json_is_ignored() {
        let mut settings = AppSettings::default();
        settings.import_theme_from_string("history_animations=false\n");
        assert!(!settings.ui_polish.row_motion);
        let before = settings.ui_polish.clone();
        settings.import_theme_from_string("ui_polish={broken\n");
        assert_eq!(settings.ui_polish, before);
    }
}

#[cfg(test)]
mod tool_shelf_tests {
    use super::*;
    #[test]
    fn shelf_theme_roundtrip_keeps_layout_and_does_not_change_escape_binding() {
        let source = AppSettings {
            tools_show_colors: false,
            tool_shelf_rounding: Some(4.0),
            tool_shelf: ToolShelfSettings {
                docked: true,
                opacity: Some(0.35),
                left: 6.0,
                right: 19.0,
                link_sides: false,
                padding_x: 14.0,
                padding_y: 2.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut target = AppSettings::default();
        target.import_theme_from_string(&source.export_theme_to_string());
        assert_eq!(source.tool_shelf, target.tool_shelf);
        assert_eq!(target.tool_shelf_rounding, Some(4.0));
        assert!(!target.tools_show_colors);
        assert!(target.escape_deselect);
    }
    #[test]
    fn shelf_defaults_legacy_import_and_invalid_values_are_safe() {
        let mut settings = AppSettings::default();
        assert_eq!(settings.tool_shelf.effective_opacity(), 0.9);
        settings.tool_shelf.docked = true;
        assert_eq!(settings.tool_shelf.effective_opacity(), 1.0);
        settings.import_theme_from_string("tool_shelf={broken\n");
        assert!(settings.tool_shelf.docked);
        let mut shelf = ToolShelfSettings {
            top: f32::NAN,
            left: -100.0,
            right: 1000.0,
            padding_x: f32::INFINITY,
            opacity: Some(f32::NAN),
            ..Default::default()
        };
        shelf.normalize();
        assert_eq!(shelf.top, 8.0);
        assert_eq!(shelf.left, 0.0);
        assert_eq!(shelf.right, 0.0);
        assert_eq!(shelf.padding_x, 10.0);
        assert_eq!(shelf.opacity, None);
    }
}

#[cfg(test)]
mod colour_persistence_tests {
    use super::*;
    #[test]
    fn translucent_and_additive_colours_do_not_fade_across_repeated_serialisation() {
        for alpha in [0, 1, 36, 90, 128, 254, 255] {
            let original = Color32::from_rgba_unmultiplied(228, 177, 94, alpha);
            let mut colour = original;
            for _ in 0..8 {
                colour = AppSettings::str_to_color(&AppSettings::color_to_str(colour)).unwrap();
            }
            assert_eq!(colour, original, "alpha {alpha}");
        }
        let original = Color32::from_rgba_premultiplied(90, 40, 10, 0);
        assert_eq!(
            AppSettings::str_to_color(&AppSettings::color_to_str(original)),
            Some(original)
        );
        assert_eq!(
            AppSettings::str_to_color("90,40,10,0"),
            Some(Color32::TRANSPARENT)
        );
    }
}
