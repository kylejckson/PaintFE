use crate::components::dialogs::TiffCompression;
#[cfg(target_arch = "wasm32")]
use crate::web_fs::File;
use image::ImageEncoder;
use image::codecs::bmp::BmpEncoder;
use image::codecs::tga::TgaEncoder;
use image::{DynamicImage, ImageError, Rgba, RgbaImage};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::canvas::{
    BlendMode, CHUNK_SIZE, CanvasState, Layer, LayerContent, PixelFormat, TiledImage,
    WebpFrameCompression,
};
use crate::components::dialogs::SaveFormat;
use crate::experimental::{DeepRgbaBuffer, f16_bits_to_f32, reinhard_tone_map_rgba};
pub mod avif;
pub mod export;
pub mod heic;
pub mod jxl;
mod pfe_masks;
#[cfg(not(target_arch = "wasm32"))]
pub mod psd;
pub mod resolution;

pub fn is_heif_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "heic" | "heif" | "hif"))
}

pub fn register_codecs() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        jxl::register();
        avif::register();
    });
}

/// Unlike image::load_from_memory, ImageReader's format guessing consults custom
/// codec hooks. Use this for document, layer, clipboard and preview image bytes.
pub fn decode_image_bytes(bytes: &[u8]) -> image::ImageResult<DynamicImage> {
    use image::ImageDecoder as _;
    register_codecs();
    if heic::is_heif(bytes) {
        return heic::decode(bytes);
    }
    if avif::is_avif(bytes) {
        return avif::decode(std::io::Cursor::new(bytes));
    }
    let decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()?
        .into_decoder()?;
    let (width, height) = decoder.dimensions();
    validate_open_dimensions(width, height)
        .map_err(|message| ImageError::IoError(std::io::Error::other(message)))?;
    decode_oriented(decoder)
}

fn decode_oriented(mut decoder: impl image::ImageDecoder) -> image::ImageResult<DynamicImage> {
    // Read metadata before consuming the decoder. Broken optional metadata
    // should not prevent otherwise readable photos from opening.
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut pixels = DynamicImage::from_decoder(decoder)?;
    pixels.apply_orientation(orientation);
    Ok(pixels)
}

/// Decode once: custom decoders may already decode pixels to discover dimensions.
pub fn decode_image_path(path: &Path) -> image::ImageResult<DynamicImage> {
    use image::ImageDecoder as _;
    register_codecs();
    if is_heif_path(path) {
        use std::io::Read;
        let mut bytes = Vec::new();
        File::open(path)?
            .take(256 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        return heic::decode(&bytes);
    }
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("avif"))
    {
        return avif::decode(BufReader::new(File::open(path)?));
    }
    let decoder = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    validate_open_dimensions(decoder.dimensions().0, decoder.dimensions().1)
        .map_err(|e| ImageError::IoError(std::io::Error::other(e)))?;
    decode_oriented(decoder)
}

/// Minimum frame delay in milliseconds for animated images.
const MIN_FRAME_DELAY_MS: u16 = 10;

/// Common RAW camera file extensions (lowercase).
pub const RAW_EXTENSIONS: &[&str] = &[
    "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "dng", "orf", "rw2", "pef", "raf", "raw",
    "rwl", "srw", "x3f", "3fr", "fff", "iiq", "mrw", "mef", "mos", "kdc", "dcr", "erf",
];

/// Shared picker catalogue. Opening JPEG XL is built in and never depends on packs.
pub const IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "jxl", "avif", "heic", "heif", "hif", "webp", "bmp", "tga", "gif", "ico",
    "tiff", "tif",
];
pub fn document_extensions() -> Vec<&'static str> {
    ["pfe", "pdn"]
        .into_iter()
        .chain((!cfg!(target_arch = "wasm32")).then_some("psd"))
        .chain(IMAGE_EXTENSIONS.iter().copied())
        .chain(RAW_EXTENSIONS.iter().copied())
        .collect()
}

/// Check if a file extension is a known RAW format.
pub fn is_raw_extension(ext: &str) -> bool {
    RAW_EXTENSIONS.contains(&ext.to_lowercase().as_str())
}

/// Decode a RAW camera file to an sRGB RgbaImage.
/// Uses rawloader for decoding and imagepipe for demosaicing + colour processing.
/// Not available on web — imagepipe/rawloader are native-only (require a C
/// toolchain and are not wasm-portable).
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_raw_image(path: &Path) -> Result<RgbaImage, String> {
    // Use imagepipe to handle the full decode + demosaicing + color pipeline
    let mut pipeline =
        imagepipe::Pipeline::new_from_file(path).map_err(|e| format!("RAW decode error: {}", e))?;

    let srgb = pipeline
        .output_8bit(None)
        .map_err(|e| format!("RAW processing error: {}", e))?;

    let width = srgb.width;
    let height = srgb.height;
    validate_open_dimensions(width as u32, height as u32)?;

    // srgb.data is Vec<u8> in RGB (3 bytes per pixel) — convert to RGBA
    let pixel_count = width * height;
    if srgb.data.len() < pixel_count * 3 {
        return Err(format!(
            "RAW buffer too short: expected {} bytes, got {}",
            pixel_count * 3,
            srgb.data.len()
        ));
    }
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for i in 0..pixel_count {
        rgba.push(srgb.data[i * 3]);
        rgba.push(srgb.data[i * 3 + 1]);
        rgba.push(srgb.data[i * 3 + 2]);
        rgba.push(255);
    }

    RgbaImage::from_raw(width as u32, height as u32, rgba)
        .ok_or_else(|| "Failed to create image from RAW data".to_string())
}

#[cfg(target_arch = "wasm32")]
pub fn decode_raw_image(_path: &Path) -> Result<RgbaImage, String> {
    Err("RAW camera file decoding is not available in the web version".to_string())
}

// ============================================================================
// PFE PROJECT FILE FORMAT
// ============================================================================

/// Magic header for the flat legacy format (v0)
const PFE_MAGIC_V0: &str = "PFE0";
/// Magic header for the tiled sparse format (v1)
const PFE_MAGIC_V1: &str = "PFE1";
/// Magic header for the tiled format with text layer support (v2)
const PFE_MAGIC_V2: &str = "PFE2";
/// Magic header for experimental metadata, adjustment and format support (v3)
const PFE_MAGIC_V3: &str = "PFE3";

/// V0 (legacy) serializable project file structure
#[derive(Serialize, Deserialize)]
struct ProjectFileV0 {
    magic: String,
    width: u32,
    height: u32,
    active_layer_index: usize,
    layers: Vec<LayerDataV0>,
}

/// V0 (legacy) serializable layer data — flat pixel buffer
#[derive(Serialize, Deserialize)]
struct LayerDataV0 {
    name: String,
    visible: bool,
    opacity: f32,
    blend_mode: u8,
    pixels: Vec<u8>,
}

/// V1 serializable project file — sparse tiled format
#[derive(Serialize, Deserialize)]
pub(crate) struct ProjectFileV1 {
    magic: String,
    width: u32,
    height: u32,
    active_layer_index: usize,
    layers: Vec<LayerDataV1>,
}

/// V1 serializable layer data — sparse chunks
#[derive(Serialize, Deserialize)]
struct LayerDataV1 {
    name: String,
    visible: bool,
    opacity: f32,
    blend_mode: u8,
    chunks: Vec<ChunkData>,
}

/// A single serialisable chunk (64×64 × 4 bytes = 16 384 bytes of pixel data)
#[derive(Serialize, Deserialize)]
struct ChunkData {
    cx: u32,
    cy: u32,
    pixels: Vec<u8>,
}

/// V2 serializable project file — sparse tiled format with text layer support.
/// Always includes rasterized chunks for backward compatibility (V1 readers).
#[derive(Serialize, Deserialize)]
pub(crate) struct ProjectFileV2 {
    magic: String,
    width: u32,
    height: u32,
    active_layer_index: usize,
    layers: Vec<LayerDataV2>,
}

/// V2 serializable layer data — sparse chunks + optional serialized text data.
#[derive(Serialize, Deserialize)]
struct LayerDataV2 {
    name: String,
    visible: bool,
    opacity: f32,
    blend_mode: u8,
    /// 0 = Raster, 1 = Text
    layer_type: u8,
    /// Rasterized chunks — always present for backward compatibility.
    chunks: Vec<ChunkData>,
    /// Serialized `TextLayerData` (bincode). Only present when `layer_type == 1`.
    text_data: Option<Vec<u8>>,
}

/// V3 serializable project file — experimental feature payloads.
#[derive(Serialize, Deserialize)]
pub(crate) struct ProjectFileV3 {
    magic: String,
    width: u32,
    height: u32,
    active_layer_index: usize,
    #[serde(default)]
    folders: Vec<crate::canvas::LayerFolder>,
    #[serde(default = "default_next_layer_folder_id")]
    next_layer_folder_id: u64,
    layers: Vec<LayerDataV3>,
}

fn default_next_layer_folder_id() -> u64 {
    1
}

/// V3 layer data with backward-compatible raster chunks plus experimental metadata.
#[derive(Serialize, Deserialize)]
struct LayerDataV3 {
    name: String,
    visible: bool,
    #[serde(default)]
    folder_id: Option<u64>,
    opacity: f32,
    blend_mode: u8,
    /// 0 = Raster, 1 = Text, 2 = Adjustment
    layer_type: u8,
    chunks: Vec<ChunkData>,
    content_data: Option<Vec<u8>>,
    pixel_format: crate::canvas::PixelFormat,
    hdr_metadata: crate::canvas::HdrMetadata,
    source_metadata: crate::canvas::ImageMetadata,
    #[serde(default)]
    webp_frame_compression: crate::canvas::WebpFrameCompression,
    deep_pixels: Option<crate::experimental::DeepRgbaBuffer>,
}

/// Error type for PFE file operations
#[derive(Debug)]
pub enum PfeError {
    Io(std::io::Error),
    Serialize(String),
    InvalidFormat(String),
}

impl std::fmt::Display for PfeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PfeError::Io(e) => write!(f, "I/O error: {}", e),
            PfeError::Serialize(e) => write!(f, "Serialization error: {}", e),
            PfeError::InvalidFormat(e) => write!(f, "Invalid format: {}", e),
        }
    }
}

impl From<std::io::Error> for PfeError {
    fn from(e: std::io::Error) -> Self {
        PfeError::Io(e)
    }
}

impl From<Box<bincode::ErrorKind>> for PfeError {
    fn from(e: Box<bincode::ErrorKind>) -> Self {
        PfeError::Serialize(e.to_string())
    }
}

/// Save a CanvasState as a .pfe project file.
/// Selects the oldest format that preserves the document's supported content.
pub fn save_pfe(state: &CanvasState, path: &Path) -> Result<(), PfeError> {
    let data = build_pfe(state);
    write_pfe(&data, path)
}

/// Version-independent PFE project data, selected from the document's content.
pub enum PfeData {
    V1(ProjectFileV1),
    V2(ProjectFileV2),
    V3(ProjectFileV3),
    V4(pfe_masks::ProjectFileV4),
    V5(pfe_guides::ProjectFileV5),
    V6(pfe_guides::ProjectFileV6),
}

/// Build a serializable PFE project, selecting a version based on content.
/// Safe to call on the main thread, then move the result to a background thread.
pub fn build_pfe(state: &CanvasState) -> PfeData {
    if let Some(resolution) = state.resolution {
        return PfeData::V6(pfe_guides::build_v6(state, resolution));
    }
    if !state.guides.items.is_empty() {
        return PfeData::V5(pfe_guides::build(state));
    }
    if state.layers.iter().any(|layer| layer.mask.is_some()) {
        return PfeData::V4(pfe_masks::build(state));
    }
    let has_layer_folders =
        !state.layer_folders.is_empty() || state.layers.iter().any(|l| l.folder_id.is_some());
    let has_experimental_layers = state.layers.iter().any(|l| {
        !matches!(
            l.content,
            crate::canvas::LayerContent::Raster | crate::canvas::LayerContent::Text(_)
        ) || l.pixel_format != crate::canvas::PixelFormat::RgbaU8
            || l.hdr_metadata.enabled
            || !l.source_metadata.png_text_chunks.is_empty()
            || !l.source_metadata.raw_png_chunks.is_empty()
            || l.source_metadata.source_format.is_some()
            || l.webp_frame_compression != crate::canvas::WebpFrameCompression::default()
            || l.deep_pixels.is_some()
    });
    let has_text_layers = state
        .layers
        .iter()
        .any(|l| matches!(l.content, crate::canvas::LayerContent::Text(_)));
    if has_experimental_layers || has_layer_folders {
        PfeData::V3(build_pfe_v3(state))
    } else if has_text_layers {
        PfeData::V2(build_pfe_v2(state))
    } else {
        PfeData::V1(build_pfe_v1(state))
    }
}

/// Write a pre-built PFE project to disk. Safe to call on a background thread.
pub fn write_pfe(data: &PfeData, path: &Path) -> Result<(), PfeError> {
    match data {
        PfeData::V1(project) => write_pfe_v1(project, path),
        PfeData::V2(project) => write_pfe_v2(project, path),
        PfeData::V3(project) => write_pfe_v3(project, path),
        PfeData::V4(project) => pfe_masks::write(project, path),
        PfeData::V5(project) => pfe_guides::write(project, path),
        PfeData::V6(project) => pfe_guides::write_v6(project, path),
    }
}

/// Build the serializable PFE v1 project data from canvas state.
/// This copies pixel data from TiledImage chunks — safe to call on the main
/// thread, then move the result to a background thread for serialization.
pub fn build_pfe_v1(state: &CanvasState) -> ProjectFileV1 {
    let layers: Vec<LayerDataV1> = state
        .layers
        .iter()
        .map(|layer| {
            let chunks: Vec<ChunkData> = layer
                .pixels
                .chunk_keys()
                .map(|(cx, cy)| {
                    let chunk_img = layer.pixels.get_chunk(cx, cy).unwrap();
                    ChunkData {
                        cx,
                        cy,
                        pixels: chunk_img.as_raw().clone(),
                    }
                })
                .collect();

            LayerDataV1 {
                name: layer.name.clone(),
                visible: layer.visible,
                opacity: layer.opacity,
                blend_mode: layer.blend_mode.to_u8(),
                chunks,
            }
        })
        .collect();

    ProjectFileV1 {
        magic: PFE_MAGIC_V1.to_string(),
        width: state.width,
        height: state.height,
        active_layer_index: state.active_layer_index,
        layers,
    }
}

/// Serialize + write a pre-built ProjectFileV1 to disk.
/// Safe to call on a background thread.
pub fn write_pfe_v1(project: &ProjectFileV1, path: &Path) -> Result<(), PfeError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    bincode::serialize_into(&mut writer, &project)?;
    writer.flush()?;
    Ok(())
}

/// Build the serializable PFE v2 project data from canvas state.
/// V2 includes text layer vector data alongside rasterized chunks.
/// Safe to call on the main thread, then move the result to a background thread.
pub fn build_pfe_v2(state: &CanvasState) -> ProjectFileV2 {
    use crate::canvas::LayerContent;

    let layers: Vec<LayerDataV2> = state
        .layers
        .iter()
        .map(|layer| {
            let chunks: Vec<ChunkData> = layer
                .pixels
                .chunk_keys()
                .map(|(cx, cy)| {
                    let chunk_img = layer.pixels.get_chunk(cx, cy).unwrap();
                    ChunkData {
                        cx,
                        cy,
                        pixels: chunk_img.as_raw().clone(),
                    }
                })
                .collect();

            let (layer_type, text_data) = match &layer.content {
                LayerContent::Raster => (0u8, None),
                LayerContent::Text(td) => {
                    // Serialize TextLayerData with bincode
                    let serialized = bincode::serialize(td).ok();
                    (1u8, serialized)
                }
                LayerContent::Adjustment(_) => (0u8, None),
            };

            LayerDataV2 {
                name: layer.name.clone(),
                visible: layer.visible,
                opacity: layer.opacity,
                blend_mode: layer.blend_mode.to_u8(),
                layer_type,
                chunks,
                text_data,
            }
        })
        .collect();

    ProjectFileV2 {
        magic: PFE_MAGIC_V2.to_string(),
        width: state.width,
        height: state.height,
        active_layer_index: state.active_layer_index,
        layers,
    }
}

/// Serialize + write a pre-built ProjectFileV2 to disk.
/// Safe to call on a background thread.
pub fn write_pfe_v2(project: &ProjectFileV2, path: &Path) -> Result<(), PfeError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    bincode::serialize_into(&mut writer, &project)?;
    writer.flush()?;
    Ok(())
}

/// Build the experimental v3 project data from canvas state.
pub fn build_pfe_v3(state: &CanvasState) -> ProjectFileV3 {
    use crate::canvas::LayerContent;

    let layers: Vec<LayerDataV3> = state
        .layers
        .iter()
        .map(|layer| {
            let chunks: Vec<ChunkData> = layer
                .pixels
                .chunk_keys()
                .map(|(cx, cy)| {
                    let chunk_img = layer.pixels.get_chunk(cx, cy).unwrap();
                    ChunkData {
                        cx,
                        cy,
                        pixels: chunk_img.as_raw().clone(),
                    }
                })
                .collect();

            let (layer_type, content_data) = match &layer.content {
                LayerContent::Raster => (0u8, None),
                LayerContent::Text(td) => (1u8, bincode::serialize(td).ok()),
                LayerContent::Adjustment(adj) => (2u8, bincode::serialize(adj).ok()),
            };

            LayerDataV3 {
                name: layer.name.clone(),
                visible: layer.visible,
                folder_id: layer.folder_id,
                opacity: layer.opacity,
                blend_mode: layer.blend_mode.to_u8(),
                layer_type,
                chunks,
                content_data,
                pixel_format: layer.pixel_format,
                hdr_metadata: layer.hdr_metadata.clone(),
                source_metadata: layer.source_metadata.clone(),
                webp_frame_compression: layer.webp_frame_compression,
                deep_pixels: layer.deep_pixels.clone(),
            }
        })
        .collect();

    ProjectFileV3 {
        magic: PFE_MAGIC_V3.to_string(),
        width: state.width,
        height: state.height,
        active_layer_index: state.active_layer_index,
        folders: state.layer_folders.clone(),
        next_layer_folder_id: state.next_layer_folder_id,
        layers,
    }
}

pub fn write_pfe_v3(project: &ProjectFileV3, path: &Path) -> Result<(), PfeError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    bincode::serialize_into(&mut writer, &project)?;
    writer.flush()?;
    Ok(())
}

/// Load a .pfe project file (supports V0 through V4).
pub fn load_pfe(path: &Path) -> Result<CanvasState, PfeError> {
    let raw = std::fs::read(path)?;
    load_pfe_from_bytes(&raw)
}

/// Load a .pfe project directly from bytes — used on web, where opened files
/// only ever come with in-memory bytes (via the browser file picker or drag
/// & drop), never a real filesystem path.
pub fn load_pfe_from_bytes(raw: &[u8]) -> Result<CanvasState, PfeError> {
    if raw.len() < 12 {
        return Err(PfeError::InvalidFormat("File too small".into()));
    }

    // bincode encodes a String as: 8-byte length prefix + UTF-8 data.
    // Our magic strings are 4 chars, so bytes 8..12 hold the magic.
    let magic = std::str::from_utf8(&raw[8..12]).unwrap_or("");

    match magic {
        "PFE4" => pfe_masks::load(raw),
        "PFE5" => pfe_guides::load(raw),
        "PFE6" => pfe_guides::load_v6(raw),
        PFE_MAGIC_V3 => load_pfe_v3(raw),
        PFE_MAGIC_V2 => load_pfe_v2(raw),
        PFE_MAGIC_V1 => load_pfe_v1(raw),
        PFE_MAGIC_V0 => load_pfe_v0(raw),
        _ => Err(PfeError::InvalidFormat(format!(
            "Unknown magic '{}'",
            magic
        ))),
    }
}

/// Maximum supported canvas dimension in pixels (per axis).
/// Prevents memory exhaustion from crafted project files.
pub const MAX_OPEN_IMAGE_DIM: u32 = 25_000;
const MAX_CANVAS_DIM: u32 = MAX_OPEN_IMAGE_DIM;
/// Maximum number of layers in a project file.
const MAX_LAYERS: usize = 256;

pub fn validate_open_dimensions(width: u32, height: u32) -> Result<(), String> {
    crate::canvas::TiledImage::validate_dimensions(width, height)?;
    if width == 0 || height == 0 {
        return Err("Image dimensions cannot be zero".to_string());
    }
    if width > MAX_OPEN_IMAGE_DIM || height > MAX_OPEN_IMAGE_DIM {
        return Err(format!(
            "Image size {}x{} exceeds maximum allowed {}x{}",
            width, height, MAX_OPEN_IMAGE_DIM, MAX_OPEN_IMAGE_DIM
        ));
    }
    Ok(())
}

// ============================================================================
// SYNCHRONOUS IMAGE LOADER (CLI / headless mode)
// ============================================================================

/// Autosave directory within the active portable or user-profile data root.
pub fn autosave_dir() -> Option<std::path::PathBuf> {
    Some(crate::services::storage::data_dir().join("autosave"))
}

// ============================================================================

fn metadata_for_path(path: &Path) -> crate::canvas::ImageMetadata {
    let mut meta = crate::canvas::ImageMetadata {
        source_format: path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase()),
        source_name: path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string()),
        ..Default::default()
    };

    if meta.source_format.as_deref() != Some("png") {
        return meta;
    }
    let Ok(bytes) = std::fs::read(path) else {
        return meta;
    };
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 12 || &bytes[..8] != PNG_SIG {
        return meta;
    }

    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let typ_start = pos + 4;
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len);
        let chunk_end = data_end.saturating_add(4);
        if chunk_end > bytes.len() {
            break;
        }
        let chunk_type = &bytes[typ_start..typ_start + 4];
        if matches!(chunk_type, b"tEXt" | b"iTXt" | b"zTXt") {
            meta.raw_png_chunks.push(bytes[pos..chunk_end].to_vec());
            if chunk_type == b"tEXt" {
                let data = &bytes[data_start..data_end];
                if let Some(split) = data.iter().position(|&b| b == 0) {
                    let key = String::from_utf8_lossy(&data[..split]).to_string();
                    let value = String::from_utf8_lossy(&data[split + 1..]).to_string();
                    meta.png_text_chunks.push((key, value));
                }
            }
        }
        if chunk_type == b"IEND" {
            break;
        }
        pos = chunk_end;
    }

    meta
}

pub(crate) fn dynamic_image_to_rgba_and_deep(
    img: DynamicImage,
) -> (
    RgbaImage,
    crate::canvas::PixelFormat,
    Option<crate::experimental::DeepRgbaBuffer>,
    crate::canvas::HdrMetadata,
) {
    match &img {
        DynamicImage::ImageRgba16(buf) => (
            img.to_rgba8(),
            crate::canvas::PixelFormat::RgbaU16,
            Some(crate::experimental::DeepRgbaBuffer::U16(
                buf.as_raw().clone(),
            )),
            crate::canvas::HdrMetadata::default(),
        ),
        DynamicImage::ImageRgb16(buf) => {
            let mut deep = Vec::with_capacity(buf.as_raw().len() / 3 * 4);
            for px in buf.pixels() {
                deep.extend_from_slice(&[px[0], px[1], px[2], u16::MAX]);
            }
            (
                img.to_rgba8(),
                crate::canvas::PixelFormat::RgbaU16,
                Some(crate::experimental::DeepRgbaBuffer::U16(deep)),
                crate::canvas::HdrMetadata::default(),
            )
        }
        DynamicImage::ImageLuma16(buf) => {
            let mut deep = Vec::with_capacity(buf.as_raw().len() * 4);
            for px in buf.pixels() {
                let v = px[0];
                deep.extend_from_slice(&[v, v, v, u16::MAX]);
            }
            (
                img.to_rgba8(),
                crate::canvas::PixelFormat::RgbaU16,
                Some(crate::experimental::DeepRgbaBuffer::U16(deep)),
                crate::canvas::HdrMetadata::default(),
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let mut deep = Vec::with_capacity(buf.as_raw().len() / 2 * 4);
            for px in buf.pixels() {
                let v = px[0];
                deep.extend_from_slice(&[v, v, v, px[1]]);
            }
            (
                img.to_rgba8(),
                crate::canvas::PixelFormat::RgbaU16,
                Some(crate::experimental::DeepRgbaBuffer::U16(deep)),
                crate::canvas::HdrMetadata::default(),
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let raw = buf.as_raw().clone();
            let max = raw.iter().copied().fold(0.0_f32, f32::max);
            (
                img.to_rgba8(),
                crate::canvas::PixelFormat::RgbaF32,
                Some(crate::experimental::DeepRgbaBuffer::F32(raw)),
                crate::canvas::HdrMetadata {
                    enabled: max > 1.0,
                    max_luminance_nits: (max > 1.0).then_some(max * 100.0),
                    reference_white_nits: Some(100.0),
                    transfer_function: Some("linear-f32".to_string()),
                },
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let mut deep = Vec::with_capacity(buf.as_raw().len() / 3 * 4);
            for px in buf.pixels() {
                deep.extend_from_slice(&[px[0], px[1], px[2], 1.0]);
            }
            let max = deep.iter().copied().fold(0.0_f32, f32::max);
            (
                img.to_rgba8(),
                crate::canvas::PixelFormat::RgbaF32,
                Some(crate::experimental::DeepRgbaBuffer::F32(deep)),
                crate::canvas::HdrMetadata {
                    enabled: max > 1.0,
                    max_luminance_nits: (max > 1.0).then_some(max * 100.0),
                    reference_white_nits: Some(100.0),
                    transfer_function: Some("linear-f32".to_string()),
                },
            )
        }
        _ => (
            img.to_rgba8(),
            crate::canvas::PixelFormat::RgbaU8,
            None,
            crate::canvas::HdrMetadata::default(),
        ),
    }
}

/// Synchronously load any supported image into a single-layer [`CanvasState`].
///
/// Supported inputs:
/// - `.pfe` — PaintFE native project (layers preserved, format returned as-is)
/// - `.pdn` — Paint.NET project (read-only import with raster layers preserved)
/// - RAW camera files (CR2, NEF, ARW, DNG, etc.) — decoded to 8-bit sRGB RGBA
/// - All standard raster formats supported by the `image` crate (PNG, JPEG, WEBP, BMP, …)
pub fn load_image_sync(path: &Path) -> Result<CanvasState, String> {
    register_codecs();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    // Native project file — layers and metadata preserved
    if ext == "pfe" {
        return load_pfe(path).map_err(|e| format!("{:?}", e));
    }
    if ext == "pdn" {
        #[cfg(not(target_arch = "wasm32"))]
        return crate::pdn::load_pdn(path);
        #[cfg(target_arch = "wasm32")]
        return Err("Paint.NET project import is unavailable in the browser".to_string());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if ext == "psd" {
        let import = psd::load(path)?;
        if let Some(reason) = import.fallback {
            eprintln!("{}\n{reason}", crate::t!("psd.composite_notice"));
        }
        return Ok(import.canvas);
    }

    // Decode to display RGBA while preserving high-depth payload when available.
    let (img, pixel_format, deep_pixels, hdr_metadata) = if is_raw_extension(&ext) {
        (
            decode_raw_image(path)?,
            crate::canvas::PixelFormat::RgbaU8,
            None,
            crate::canvas::HdrMetadata::default(),
        )
    } else {
        dynamic_image_to_rgba_and_deep(decode_image_path(path).map_err(|e| e.to_string())?)
    };

    let w = img.width();
    let h = img.height();
    validate_open_dimensions(w, h)?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Background")
        .to_string();

    let layer = Layer {
        runtime_id: uuid::Uuid::new_v4(),
        name,
        visible: true,
        folder_id: None,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        pixels: TiledImage::from_rgba_image(&img),
        mask: None,
        mask_enabled: true,
        lod_cache: None,
        gpu_generation: 0,
        content: crate::canvas::LayerContent::Raster,
        pixel_format,
        hdr_metadata,
        source_metadata: metadata_for_path(path),
        webp_frame_compression: WebpFrameCompression::default(),
        deep_pixels,
    };

    Ok(CanvasState {
        resolution: resolution::read_path(path),
        width: w,
        height: h,
        layers: vec![layer],
        layer_folders: Vec::new(),
        next_layer_folder_id: 1,
        active_layer_index: 0,
        selected_layer_ids: Default::default(),
        edit_layer_mask: false,
        composite_cache: None,
        dirty_rect: None,
        commit_composite_flush_rect: None,
        preview_clear_pending: false,
        preview_texture_replaces_composite: false,
        show_pixel_grid: true,
        guides: crate::canvas::guides::Guides::default(),
        show_guidelines: false,
        mirror_mode: crate::canvas::MirrorMode::None,
        mirror_axes: [None; 2],
        show_wrap_preview: false,
        preview_layer: None,
        preview_blend_mode: BlendMode::Normal,
        preview_force_composite: false,
        preview_is_eraser: false,
        preview_replaces_layer: false,
        preview_targets_mask: false,
        preview_mask_reveal: false,
        dirty_generation: 0,
        gpu_layers_invalid: true,
        selection_mask: None,
        selection_all: false,
        lod_composite_cache: None,
        lod_generation: 0,
        preview_dirty_rect: None,
        preview_texture_cache: None,
        preview_generation: 0,
        preview_stroke_bounds: None,
        preview_flat_buffer: Vec::new(),
        preview_flat_ready: false,
        preview_downscale: 1,
        composite_cpu_buffer: Vec::new(),
        composite_cpu_buffer_back: Vec::new(),
        region_extract_buf: Vec::new(),
        composite_above_buffer: Vec::new(),
        preview_premul_cache: Vec::new(),
        preview_cache_rect: None,
        preview_tile_textures: std::collections::BTreeMap::new(),
        selection_overlay_texture: None,
        selection_overlay_generation: 0,
        selection_overlay_built_generation: 0,
        selection_overlay_anim_offset: -1.0,
        selection_overlay_bounds: None,
        selection_transform_preview_bounds: None,
        fill_commit_overlays: Vec::new(),
        selection_border_h_segs: Vec::new(),
        selection_border_v_segs: Vec::new(),
        selection_border_built_generation: u64::MAX,
        cmyk_preview: false,
        text_coverage_buf: Vec::new(),
        text_glyph_cache: Default::default(),
        text_editing_layer: None,
        canvas_widget_id: None,
    })
}

/// Load a v3 tiled project file with experimental feature support.
fn load_pfe_v3(raw: &[u8]) -> Result<CanvasState, PfeError> {
    canvas_from_pfe_v3(bincode::deserialize(raw)?)
}

fn canvas_from_pfe_v3(project: ProjectFileV3) -> Result<CanvasState, PfeError> {
    use crate::canvas::{AdjustmentLayerData, LayerContent};

    validate_open_dimensions(project.width, project.height).map_err(PfeError::InvalidFormat)?;
    if project.layers.len() > MAX_LAYERS {
        return Err(PfeError::InvalidFormat(format!(
            "Project contains {} layers, which exceeds the maximum of {}",
            project.layers.len(),
            MAX_LAYERS
        )));
    }

    let expected_chunk_bytes = (CHUNK_SIZE * CHUNK_SIZE * 4) as usize;
    let mut layers = Vec::with_capacity(project.layers.len());

    for ld in project.layers {
        let mut tiled = TiledImage::new(project.width, project.height);
        for cd in ld.chunks {
            if cd.pixels.len() != expected_chunk_bytes {
                return Err(PfeError::InvalidFormat(format!(
                    "Chunk ({},{}) in layer '{}' has {} bytes, expected {}",
                    cd.cx,
                    cd.cy,
                    ld.name,
                    cd.pixels.len(),
                    expected_chunk_bytes,
                )));
            }
            let chunk_img =
                RgbaImage::from_raw(CHUNK_SIZE, CHUNK_SIZE, cd.pixels).ok_or_else(|| {
                    PfeError::InvalidFormat(format!(
                        "Failed to reconstruct chunk ({},{}) for layer '{}'",
                        cd.cx, cd.cy, ld.name
                    ))
                })?;
            tiled.set_chunk(cd.cx, cd.cy, chunk_img);
        }

        let content = match ld.layer_type {
            1 => ld
                .content_data
                .as_ref()
                .and_then(|b| bincode::deserialize::<crate::ops::text_layer::TextLayerData>(b).ok())
                .map(|mut td| {
                    td.raster_generation = 1;
                    td.next_block_id = td.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
                    LayerContent::Text(td)
                })
                .unwrap_or(LayerContent::Raster),
            2 => ld
                .content_data
                .as_ref()
                .and_then(|b| bincode::deserialize::<AdjustmentLayerData>(b).ok())
                .map(LayerContent::Adjustment)
                .unwrap_or(LayerContent::Raster),
            _ => LayerContent::Raster,
        };

        layers.push(Layer {
            runtime_id: uuid::Uuid::new_v4(),
            name: ld.name,
            visible: ld.visible,
            folder_id: ld.folder_id,
            opacity: ld.opacity,
            blend_mode: BlendMode::from_u8(ld.blend_mode),
            pixels: tiled,
            mask: None,
            mask_enabled: true,
            lod_cache: None,
            gpu_generation: 0,
            content,
            pixel_format: ld.pixel_format,
            hdr_metadata: ld.hdr_metadata,
            source_metadata: ld.source_metadata,
            webp_frame_compression: ld.webp_frame_compression,
            deep_pixels: ld.deep_pixels,
        });
    }

    if layers.is_empty() {
        return Err(PfeError::InvalidFormat("Project contains no layers".into()));
    }

    let active = project.active_layer_index.min(layers.len() - 1);
    Ok(CanvasState {
        resolution: None,
        width: project.width,
        height: project.height,
        layers,
        layer_folders: project.folders,
        next_layer_folder_id: project.next_layer_folder_id,
        active_layer_index: active,
        selected_layer_ids: Default::default(),
        edit_layer_mask: false,
        composite_cache: None,
        dirty_rect: None,
        commit_composite_flush_rect: None,
        preview_clear_pending: false,
        preview_texture_replaces_composite: false,
        show_pixel_grid: true,
        guides: crate::canvas::guides::Guides::default(),
        show_guidelines: false,
        mirror_mode: crate::canvas::MirrorMode::None,
        mirror_axes: [None; 2],
        show_wrap_preview: false,
        preview_layer: None,
        preview_blend_mode: BlendMode::Normal,
        preview_force_composite: false,
        preview_is_eraser: false,
        preview_replaces_layer: false,
        preview_targets_mask: false,
        preview_mask_reveal: false,
        dirty_generation: 0,
        gpu_layers_invalid: true,
        selection_mask: None,
        selection_all: false,
        lod_composite_cache: None,
        lod_generation: 0,
        preview_dirty_rect: None,
        preview_texture_cache: None,
        preview_generation: 0,
        preview_stroke_bounds: None,
        preview_flat_buffer: Vec::new(),
        preview_flat_ready: false,
        preview_downscale: 1,
        composite_cpu_buffer: Vec::new(),
        composite_cpu_buffer_back: Vec::new(),
        region_extract_buf: Vec::new(),
        composite_above_buffer: Vec::new(),
        preview_premul_cache: Vec::new(),
        preview_cache_rect: None,
        preview_tile_textures: std::collections::BTreeMap::new(),
        selection_overlay_texture: None,
        selection_overlay_generation: 0,
        selection_overlay_built_generation: 0,
        selection_overlay_anim_offset: -1.0,
        selection_overlay_bounds: None,
        selection_transform_preview_bounds: None,
        fill_commit_overlays: Vec::new(),
        selection_border_h_segs: Vec::new(),
        selection_border_v_segs: Vec::new(),
        selection_border_built_generation: u64::MAX,
        cmyk_preview: false,
        text_coverage_buf: Vec::new(),
        text_glyph_cache: Default::default(),
        text_editing_layer: None,
        canvas_widget_id: None,
    })
}

/// Load a v2 tiled project file with text layer support
fn load_pfe_v2(raw: &[u8]) -> Result<CanvasState, PfeError> {
    use crate::canvas::LayerContent;

    let project: ProjectFileV2 = bincode::deserialize(raw)?;

    validate_open_dimensions(project.width, project.height).map_err(PfeError::InvalidFormat)?;
    if project.layers.len() > MAX_LAYERS {
        return Err(PfeError::InvalidFormat(format!(
            "Project contains {} layers, which exceeds the maximum of {}",
            project.layers.len(),
            MAX_LAYERS
        )));
    }

    let expected_chunk_bytes = (CHUNK_SIZE * CHUNK_SIZE * 4) as usize;

    let mut layers = Vec::with_capacity(project.layers.len());
    for ld in project.layers {
        let mut tiled = TiledImage::new(project.width, project.height);
        for cd in ld.chunks {
            if cd.pixels.len() != expected_chunk_bytes {
                return Err(PfeError::InvalidFormat(format!(
                    "Chunk ({},{}) in layer '{}' has {} bytes, expected {}",
                    cd.cx,
                    cd.cy,
                    ld.name,
                    cd.pixels.len(),
                    expected_chunk_bytes,
                )));
            }
            let chunk_img =
                RgbaImage::from_raw(CHUNK_SIZE, CHUNK_SIZE, cd.pixels).ok_or_else(|| {
                    PfeError::InvalidFormat(format!(
                        "Failed to reconstruct chunk ({},{}) for layer '{}'",
                        cd.cx, cd.cy, ld.name
                    ))
                })?;
            tiled.set_chunk(cd.cx, cd.cy, chunk_img);
        }

        // Reconstruct LayerContent from layer_type + text_data
        let content = if ld.layer_type == 1 {
            if let Some(text_bytes) = ld.text_data {
                match bincode::deserialize::<crate::ops::text_layer::TextLayerData>(&text_bytes) {
                    Ok(mut td) => {
                        // Re-initialize transient state after deserialization
                        td.cache_generation = 1;
                        td.raster_generation = 1; // pixels are already up-to-date from chunks
                        // Rebuild next_block_id from max existing id
                        td.next_block_id = td.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
                        LayerContent::Text(td)
                    }
                    Err(e) => {
                        eprintln!(
                            "Warning: failed to deserialize text data for layer '{}': {}. Treating as raster.",
                            ld.name, e
                        );
                        LayerContent::Raster
                    }
                }
            } else {
                // layer_type says Text but no text_data — treat as raster
                LayerContent::Raster
            }
        } else {
            LayerContent::Raster
        };

        layers.push(Layer {
            runtime_id: uuid::Uuid::new_v4(),
            name: ld.name,
            visible: ld.visible,
            folder_id: None,
            opacity: ld.opacity,
            blend_mode: BlendMode::from_u8(ld.blend_mode),
            pixels: tiled,
            mask: None,
            mask_enabled: true,
            lod_cache: None,
            gpu_generation: 0,
            content,
            pixel_format: crate::canvas::PixelFormat::RgbaU8,
            hdr_metadata: crate::canvas::HdrMetadata::default(),
            source_metadata: crate::canvas::ImageMetadata::default(),
            webp_frame_compression: WebpFrameCompression::default(),
            deep_pixels: None,
        });
    }

    if layers.is_empty() {
        return Err(PfeError::InvalidFormat("Project contains no layers".into()));
    }

    let active = project.active_layer_index.min(layers.len() - 1);

    Ok(CanvasState {
        resolution: None,
        width: project.width,
        height: project.height,
        layers,
        layer_folders: Vec::new(),
        next_layer_folder_id: 1,
        active_layer_index: active,
        selected_layer_ids: Default::default(),
        edit_layer_mask: false,
        composite_cache: None,
        dirty_rect: None,
        commit_composite_flush_rect: None,
        preview_clear_pending: false,
        preview_texture_replaces_composite: false,
        show_pixel_grid: true,
        guides: crate::canvas::guides::Guides::default(),
        show_guidelines: false,
        mirror_mode: crate::canvas::MirrorMode::None,
        mirror_axes: [None; 2],
        show_wrap_preview: false,
        preview_layer: None,
        preview_blend_mode: BlendMode::Normal,
        preview_force_composite: false,
        preview_is_eraser: false,
        preview_replaces_layer: false,
        preview_targets_mask: false,
        preview_mask_reveal: false,
        dirty_generation: 0,
        gpu_layers_invalid: true,
        selection_mask: None,
        selection_all: false,
        lod_composite_cache: None,
        lod_generation: 0,
        preview_dirty_rect: None,
        preview_texture_cache: None,
        preview_generation: 0,
        preview_stroke_bounds: None,
        preview_flat_buffer: Vec::new(),
        preview_flat_ready: false,
        preview_downscale: 1,
        composite_cpu_buffer: Vec::new(),
        composite_cpu_buffer_back: Vec::new(),
        region_extract_buf: Vec::new(),
        composite_above_buffer: Vec::new(),
        preview_premul_cache: Vec::new(),
        preview_cache_rect: None,
        preview_tile_textures: std::collections::BTreeMap::new(),
        selection_overlay_texture: None,
        selection_overlay_generation: 0,
        selection_overlay_built_generation: 0,
        selection_overlay_anim_offset: -1.0,
        selection_overlay_bounds: None,
        selection_transform_preview_bounds: None,
        fill_commit_overlays: Vec::new(),
        selection_border_h_segs: Vec::new(),
        selection_border_v_segs: Vec::new(),
        selection_border_built_generation: u64::MAX,
        cmyk_preview: false,
        text_coverage_buf: Vec::new(),
        text_glyph_cache: Default::default(),
        text_editing_layer: None,
        canvas_widget_id: None,
    })
}

/// Load a v1 tiled project file
fn load_pfe_v1(raw: &[u8]) -> Result<CanvasState, PfeError> {
    let project: ProjectFileV1 = bincode::deserialize(raw)?;

    validate_open_dimensions(project.width, project.height).map_err(PfeError::InvalidFormat)?;
    if project.layers.len() > MAX_LAYERS {
        return Err(PfeError::InvalidFormat(format!(
            "Project contains {} layers, which exceeds the maximum of {}",
            project.layers.len(),
            MAX_LAYERS
        )));
    }

    let expected_chunk_bytes = (CHUNK_SIZE * CHUNK_SIZE * 4) as usize;

    let mut layers = Vec::with_capacity(project.layers.len());
    for ld in project.layers {
        let mut tiled = TiledImage::new(project.width, project.height);
        for cd in ld.chunks {
            if cd.pixels.len() != expected_chunk_bytes {
                return Err(PfeError::InvalidFormat(format!(
                    "Chunk ({},{}) in layer '{}' has {} bytes, expected {}",
                    cd.cx,
                    cd.cy,
                    ld.name,
                    cd.pixels.len(),
                    expected_chunk_bytes,
                )));
            }
            let chunk_img =
                RgbaImage::from_raw(CHUNK_SIZE, CHUNK_SIZE, cd.pixels).ok_or_else(|| {
                    PfeError::InvalidFormat(format!(
                        "Failed to reconstruct chunk ({},{}) for layer '{}'",
                        cd.cx, cd.cy, ld.name
                    ))
                })?;
            tiled.set_chunk(cd.cx, cd.cy, chunk_img);
        }

        layers.push(Layer {
            runtime_id: uuid::Uuid::new_v4(),
            name: ld.name,
            visible: ld.visible,
            folder_id: None,
            opacity: ld.opacity,
            blend_mode: BlendMode::from_u8(ld.blend_mode),
            pixels: tiled,
            mask: None,
            mask_enabled: true,
            lod_cache: None,
            gpu_generation: 0,
            content: crate::canvas::LayerContent::Raster,
            pixel_format: crate::canvas::PixelFormat::RgbaU8,
            hdr_metadata: crate::canvas::HdrMetadata::default(),
            source_metadata: crate::canvas::ImageMetadata::default(),
            webp_frame_compression: WebpFrameCompression::default(),
            deep_pixels: None,
        });
    }

    if layers.is_empty() {
        return Err(PfeError::InvalidFormat("Project contains no layers".into()));
    }

    let active = project.active_layer_index.min(layers.len() - 1);

    Ok(CanvasState {
        resolution: None,
        width: project.width,
        height: project.height,
        layers,
        layer_folders: Vec::new(),
        next_layer_folder_id: 1,
        active_layer_index: active,
        selected_layer_ids: Default::default(),
        edit_layer_mask: false,
        composite_cache: None,
        dirty_rect: None,
        commit_composite_flush_rect: None,
        preview_clear_pending: false,
        preview_texture_replaces_composite: false,
        show_pixel_grid: true,
        guides: crate::canvas::guides::Guides::default(),
        show_guidelines: false,
        mirror_mode: crate::canvas::MirrorMode::None,
        mirror_axes: [None; 2],
        show_wrap_preview: false,
        preview_layer: None,
        preview_blend_mode: BlendMode::Normal,
        preview_force_composite: false,
        preview_is_eraser: false,
        preview_replaces_layer: false,
        preview_targets_mask: false,
        preview_mask_reveal: false,
        dirty_generation: 0,
        gpu_layers_invalid: true,
        selection_mask: None,
        selection_all: false,
        lod_composite_cache: None,
        lod_generation: 0,
        preview_dirty_rect: None,
        preview_texture_cache: None,
        preview_generation: 0,
        preview_stroke_bounds: None,
        preview_flat_buffer: Vec::new(),
        preview_flat_ready: false,
        preview_downscale: 1,
        composite_cpu_buffer: Vec::new(),
        composite_cpu_buffer_back: Vec::new(),
        region_extract_buf: Vec::new(),
        composite_above_buffer: Vec::new(),
        preview_premul_cache: Vec::new(),
        preview_cache_rect: None,
        preview_tile_textures: std::collections::BTreeMap::new(),
        selection_overlay_texture: None,
        selection_overlay_generation: 0,
        selection_overlay_built_generation: 0,
        selection_overlay_anim_offset: -1.0,
        selection_overlay_bounds: None,
        selection_transform_preview_bounds: None,
        fill_commit_overlays: Vec::new(),
        selection_border_h_segs: Vec::new(),
        selection_border_v_segs: Vec::new(),
        selection_border_built_generation: u64::MAX,
        cmyk_preview: false,
        text_coverage_buf: Vec::new(),
        text_glyph_cache: Default::default(),
        text_editing_layer: None,
        canvas_widget_id: None,
    })
}

/// Load a legacy v0 flat project file and convert to tiled
fn load_pfe_v0(raw: &[u8]) -> Result<CanvasState, PfeError> {
    let project: ProjectFileV0 = bincode::deserialize(raw)?;

    validate_open_dimensions(project.width, project.height).map_err(PfeError::InvalidFormat)?;
    if project.layers.len() > MAX_LAYERS {
        return Err(PfeError::InvalidFormat(format!(
            "Project contains {} layers, which exceeds the maximum of {}",
            project.layers.len(),
            MAX_LAYERS
        )));
    }

    let expected_pixel_count = (project.width as usize) * (project.height as usize) * 4;

    let mut layers = Vec::with_capacity(project.layers.len());
    for layer_data in project.layers {
        if layer_data.pixels.len() != expected_pixel_count {
            return Err(PfeError::InvalidFormat(format!(
                "Layer '{}' has {} bytes, expected {} ({}x{}x4)",
                layer_data.name,
                layer_data.pixels.len(),
                expected_pixel_count,
                project.width,
                project.height,
            )));
        }

        let flat = RgbaImage::from_raw(project.width, project.height, layer_data.pixels)
            .ok_or_else(|| {
                PfeError::InvalidFormat(format!(
                    "Failed to reconstruct pixels for layer '{}'",
                    layer_data.name
                ))
            })?;

        layers.push(Layer {
            runtime_id: uuid::Uuid::new_v4(),
            name: layer_data.name,
            visible: layer_data.visible,
            folder_id: None,
            opacity: layer_data.opacity,
            blend_mode: BlendMode::from_u8(layer_data.blend_mode),
            pixels: TiledImage::from_rgba_image(&flat),
            mask: None,
            mask_enabled: true,
            lod_cache: None,
            gpu_generation: 0,
            content: crate::canvas::LayerContent::Raster,
            pixel_format: crate::canvas::PixelFormat::RgbaU8,
            hdr_metadata: crate::canvas::HdrMetadata::default(),
            source_metadata: crate::canvas::ImageMetadata::default(),
            webp_frame_compression: WebpFrameCompression::default(),
            deep_pixels: None,
        });
    }

    if layers.is_empty() {
        return Err(PfeError::InvalidFormat("Project contains no layers".into()));
    }

    let active = project.active_layer_index.min(layers.len() - 1);

    Ok(CanvasState {
        resolution: None,
        width: project.width,
        height: project.height,
        layers,
        layer_folders: Vec::new(),
        next_layer_folder_id: 1,
        active_layer_index: active,
        selected_layer_ids: Default::default(),
        edit_layer_mask: false,
        composite_cache: None,
        dirty_rect: None,
        commit_composite_flush_rect: None,
        preview_clear_pending: false,
        preview_texture_replaces_composite: false,
        show_pixel_grid: true,
        guides: crate::canvas::guides::Guides::default(),
        show_guidelines: false,
        mirror_mode: crate::canvas::MirrorMode::None,
        mirror_axes: [None; 2],
        show_wrap_preview: false,
        preview_layer: None,
        preview_blend_mode: BlendMode::Normal,
        preview_force_composite: false,
        preview_is_eraser: false,
        preview_replaces_layer: false,
        preview_targets_mask: false,
        preview_mask_reveal: false,
        dirty_generation: 0,
        gpu_layers_invalid: true,
        selection_mask: None,
        selection_all: false,
        lod_composite_cache: None,
        lod_generation: 0,
        preview_dirty_rect: None,
        preview_texture_cache: None,
        preview_generation: 0,
        preview_stroke_bounds: None,
        preview_flat_buffer: Vec::new(),
        preview_flat_ready: false,
        preview_downscale: 1,
        composite_cpu_buffer: Vec::new(),
        composite_cpu_buffer_back: Vec::new(),
        region_extract_buf: Vec::new(),
        composite_above_buffer: Vec::new(),
        preview_premul_cache: Vec::new(),
        preview_cache_rect: None,
        preview_tile_textures: std::collections::BTreeMap::new(),
        selection_overlay_texture: None,
        selection_overlay_generation: 0,
        selection_overlay_built_generation: 0,
        selection_overlay_anim_offset: -1.0,
        selection_overlay_bounds: None,
        selection_transform_preview_bounds: None,
        fill_commit_overlays: Vec::new(),
        selection_border_h_segs: Vec::new(),
        selection_border_v_segs: Vec::new(),
        selection_border_built_generation: u64::MAX,
        cmyk_preview: false,
        text_coverage_buf: Vec::new(),
        text_glyph_cache: Default::default(),
        text_editing_layer: None,
        canvas_widget_id: None,
    })
}

// ============================================================================
// THREAD-SAFE IMAGE ENCODING
// ============================================================================

#[derive(Clone, Debug)]
pub enum PreparedExportImage {
    Rgba8(RgbaImage),
    Rgba16 {
        width: u32,
        height: u32,
        pixels: Vec<u16>,
    },
    RgbaF32 {
        width: u32,
        height: u32,
        pixels: Vec<f32>,
    },
}

impl PreparedExportImage {
    pub(crate) fn has_alpha(&self) -> bool {
        match self {
            Self::Rgba8(image) => image.pixels().any(|p| p[3] != 255),
            Self::Rgba16 { pixels, .. } => pixels.chunks_exact(4).any(|p| p[3] != 65535),
            Self::RgbaF32 { pixels, .. } => pixels
                .chunks_exact(4)
                .any(|p| !p[3].is_finite() || p[3] < 1.0),
        }
    }
    pub(crate) fn has_color(&self) -> bool {
        match self {
            Self::Rgba8(image) => image.pixels().any(|p| p[0] != p[1] || p[1] != p[2]),
            Self::Rgba16 { pixels, .. } => {
                pixels.chunks_exact(4).any(|p| p[0] != p[1] || p[1] != p[2])
            }
            Self::RgbaF32 { pixels, .. } => {
                pixels.chunks_exact(4).any(|p| p[0] != p[1] || p[1] != p[2])
            }
        }
    }
    fn rgba8(&self) -> RgbaImage {
        match self {
            PreparedExportImage::Rgba8(image) => image.clone(),
            PreparedExportImage::Rgba16 {
                width,
                height,
                pixels,
            } => {
                let data = pixels
                    .iter()
                    .map(|&v| ((v as u32 + 128) / 257) as u8)
                    .collect();
                RgbaImage::from_raw(*width, *height, data)
                    .unwrap_or_else(|| RgbaImage::new(*width, *height))
            }
            PreparedExportImage::RgbaF32 {
                width,
                height,
                pixels,
            } => {
                let mut data = Vec::with_capacity(pixels.len());
                for px in pixels.chunks_exact(4) {
                    let mapped = if px[0] > 1.0 || px[1] > 1.0 || px[2] > 1.0 {
                        reinhard_tone_map_rgba([px[0], px[1], px[2], px[3]], 1.0)
                    } else {
                        Rgba([
                            (px[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                            (px[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                            (px[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                            (px[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                        ])
                    };
                    data.extend_from_slice(&mapped.0);
                }
                RgbaImage::from_raw(*width, *height, data)
                    .unwrap_or_else(|| RgbaImage::new(*width, *height))
            }
        }
    }
}

pub(crate) fn prepare_raster_save(
    state: &CanvasState,
    options: export::ExportOptions,
) -> PreparedExportImage {
    // Blending with a transparent background discards RGB at zero alpha.
    // Export the stored pixels when no layer compositing is needed.
    let preserves_rgba = match options.format {
        SaveFormat::Png => matches!(
            options.png.mode,
            export::png::Mode::Automatic | export::png::Mode::Rgba
        ),
        SaveFormat::Webp => options.webp_lossless,
        _ => false,
    };
    if preserves_rgba
        && let [layer] = state.layers.as_slice()
        && state.layer_effectively_visible(0)
        && matches!(layer.content, LayerContent::Raster)
        && layer.pixel_format == PixelFormat::RgbaU8
        && !layer.hdr_metadata.enabled
        && layer.opacity == 1.0
        && layer.blend_mode == BlendMode::Normal
        && layer.mask.is_none()
        && (state.preview_layer.is_none() || state.preview_clear_pending)
        && (layer.pixels.width, layer.pixels.height) == (state.width, state.height)
    {
        return PreparedExportImage::Rgba8(layer.pixels.to_rgba_image());
    }
    prepare_export_image(state)
}

pub fn prepare_export_image(state: &CanvasState) -> PreparedExportImage {
    if let Some(deep_adjusted) = adjusted_deep_export(state) {
        return deep_adjusted;
    }
    if let Some(deep) = exact_single_layer_deep_export(state) {
        return deep;
    }

    let composite = state.composite();
    if state.layers.iter().enumerate().any(|(idx, layer)| {
        state.layer_effectively_visible(idx)
            && (layer.hdr_metadata.enabled
                || matches!(
                    layer.pixel_format,
                    PixelFormat::RgbaF16 | PixelFormat::RgbaF32
                ))
    }) {
        return PreparedExportImage::RgbaF32 {
            width: composite.width(),
            height: composite.height(),
            pixels: composite
                .as_raw()
                .iter()
                .map(|&v| v as f32 / 255.0)
                .collect(),
        };
    }
    if state.layers.iter().enumerate().any(|(idx, layer)| {
        state.layer_effectively_visible(idx) && layer.pixel_format == PixelFormat::RgbaU16
    }) {
        return PreparedExportImage::Rgba16 {
            width: composite.width(),
            height: composite.height(),
            pixels: composite
                .as_raw()
                .iter()
                .map(|&v| (v as u16) * 257)
                .collect(),
        };
    }
    PreparedExportImage::Rgba8(composite)
}

fn adjusted_deep_export(state: &CanvasState) -> Option<PreparedExportImage> {
    let visible_layers: Vec<&Layer> = state
        .layers
        .iter()
        .enumerate()
        .filter_map(|(idx, layer)| state.layer_effectively_visible(idx).then_some(layer))
        .collect();
    let base = *visible_layers.first()?;
    if visible_layers.len() < 2
        || !matches!(base.content, LayerContent::Raster)
        || base.opacity < 0.999
        || base.blend_mode != BlendMode::Normal
        || base.mask.is_some()
    {
        return None;
    }
    if !visible_layers
        .iter()
        .skip(1)
        .all(|layer| matches!(layer.content, LayerContent::Adjustment(_)))
    {
        return None;
    }
    let mut pixels = deep_buffer_to_f32(base.deep_pixels.as_ref()?, state.width, state.height)?;
    if base
        .deep_pixels
        .as_ref()?
        .to_rgba8(state.width, state.height)?
        != base.pixels.to_rgba_image()
    {
        return None;
    }

    for layer in visible_layers.iter().skip(1) {
        let LayerContent::Adjustment(adj) = &layer.content else {
            return None;
        };
        for px in pixels.chunks_exact_mut(4) {
            let out = adj.apply_to_f32_with_opacity([px[0], px[1], px[2], px[3]], layer.opacity);
            px.copy_from_slice(&out);
        }
    }

    if base.hdr_metadata.enabled
        || matches!(
            base.pixel_format,
            PixelFormat::RgbaF16 | PixelFormat::RgbaF32
        )
    {
        Some(PreparedExportImage::RgbaF32 {
            width: state.width,
            height: state.height,
            pixels,
        })
    } else if base.pixel_format == PixelFormat::RgbaU16 {
        Some(PreparedExportImage::Rgba16 {
            width: state.width,
            height: state.height,
            pixels: pixels
                .iter()
                .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
                .collect(),
        })
    } else {
        None
    }
}

fn deep_buffer_to_f32(deep: &DeepRgbaBuffer, width: u32, height: u32) -> Option<Vec<f32>> {
    let expected = (width as usize) * (height as usize) * 4;
    match deep {
        DeepRgbaBuffer::U8(values) if values.len() == expected => {
            Some(values.iter().map(|&v| v as f32 / 255.0).collect())
        }
        DeepRgbaBuffer::U16(values) if values.len() == expected => {
            Some(values.iter().map(|&v| v as f32 / 65535.0).collect())
        }
        DeepRgbaBuffer::F16(values) if values.len() == expected => {
            Some(values.iter().map(|&v| f16_bits_to_f32(v)).collect())
        }
        DeepRgbaBuffer::F32(values) if values.len() == expected => Some(values.clone()),
        _ => None,
    }
}

fn exact_single_layer_deep_export(state: &CanvasState) -> Option<PreparedExportImage> {
    let visible_layers: Vec<&Layer> = state
        .layers
        .iter()
        .enumerate()
        .filter_map(|(idx, layer)| state.layer_effectively_visible(idx).then_some(layer))
        .collect();
    let layer = *visible_layers.first()?;
    if visible_layers.len() != 1
        || !matches!(layer.content, LayerContent::Raster)
        || layer.opacity < 0.999
        || layer.blend_mode != BlendMode::Normal
        || layer.mask.is_some()
    {
        return None;
    }

    let deep = layer.deep_pixels.as_ref()?;
    if deep.to_rgba8(state.width, state.height)? != layer.pixels.to_rgba_image() {
        return None;
    }

    match deep {
        DeepRgbaBuffer::U8(pixels) => {
            RgbaImage::from_raw(state.width, state.height, pixels.clone())
                .map(PreparedExportImage::Rgba8)
        }
        DeepRgbaBuffer::U16(pixels) => Some(PreparedExportImage::Rgba16 {
            width: state.width,
            height: state.height,
            pixels: pixels.clone(),
        }),
        DeepRgbaBuffer::F16(pixels) => Some(PreparedExportImage::RgbaF32 {
            width: state.width,
            height: state.height,
            pixels: pixels.iter().map(|&v| f16_bits_to_f32(v)).collect(),
        }),
        DeepRgbaBuffer::F32(pixels) => Some(PreparedExportImage::RgbaF32 {
            width: state.width,
            height: state.height,
            pixels: pixels.clone(),
        }),
    }
}

pub fn encode_prepared_and_write(
    image: PreparedExportImage,
    path: &Path,
    format: SaveFormat,
    quality: u8,
    tiff_compression: TiffCompression,
    webp_lossless: bool,
) -> Result<(), ImageError> {
    if format == SaveFormat::Png {
        let mut writer = BufWriter::new(File::create(path)?);
        export::png::write(&image, Default::default(), &mut writer)
            .map_err(|e| ImageError::IoError(std::io::Error::other(e)))?;
        writer.flush()?;
        return Ok(());
    }
    match (&image, format) {
        (
            PreparedExportImage::Rgba16 {
                width,
                height,
                pixels,
            },
            SaveFormat::Jxl(options),
        ) => {
            let bytes = jxl::encode_rgba16(*width, *height, pixels, quality, options)?;
            let mut writer = BufWriter::new(File::create(path)?);
            writer.write_all(&bytes)?;
            writer.flush()?;
            return Ok(());
        }
        (
            PreparedExportImage::Rgba16 {
                width,
                height,
                pixels,
            },
            SaveFormat::Tiff,
        ) => return write_tiff16(*width, *height, pixels, path, tiff_compression),
        (
            PreparedExportImage::RgbaF32 {
                width,
                height,
                pixels,
            },
            SaveFormat::Tiff,
        ) => return write_tiff_f32(*width, *height, pixels, path, tiff_compression),
        _ => {}
    }

    let rgba8 = image.rgba8();
    encode_and_write(
        &rgba8,
        path,
        format,
        quality,
        tiff_compression,
        webp_lossless,
    )
}

pub fn encode_canvas_state_and_write(
    state: &CanvasState,
    path: &Path,
    format: SaveFormat,
    quality: u8,
    tiff_compression: TiffCompression,
    webp_lossless: bool,
) -> Result<(), ImageError> {
    encode_prepared_and_write(
        prepare_export_image(state),
        path,
        format,
        quality,
        tiff_compression,
        webp_lossless,
    )
}

fn write_tiff16(
    width: u32,
    height: u32,
    pixels: &[u16],
    path: &Path,
    tiff_compression: TiffCompression,
) -> Result<(), ImageError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let err_map = |e: tiff::TiffError| {
        ImageError::IoError(std::io::Error::other(format!("TIFF encode error: {}", e)))
    };
    let mut tiff_enc = tiff::encoder::TiffEncoder::new(&mut writer).map_err(err_map)?;
    match tiff_compression {
        TiffCompression::None => tiff_enc
            .write_image::<tiff::encoder::colortype::RGBA16>(width, height, pixels)
            .map_err(err_map)?,
        TiffCompression::Lzw => tiff_enc
            .write_image_with_compression::<tiff::encoder::colortype::RGBA16, _>(
                width,
                height,
                tiff::encoder::compression::Lzw,
                pixels,
            )
            .map_err(err_map)?,
        TiffCompression::Deflate => tiff_enc
            .write_image_with_compression::<tiff::encoder::colortype::RGBA16, _>(
                width,
                height,
                tiff::encoder::compression::Deflate::default(),
                pixels,
            )
            .map_err(err_map)?,
    }
    Ok(())
}

fn write_tiff_f32(
    width: u32,
    height: u32,
    pixels: &[f32],
    path: &Path,
    tiff_compression: TiffCompression,
) -> Result<(), ImageError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let err_map = |e: tiff::TiffError| {
        ImageError::IoError(std::io::Error::other(format!("TIFF encode error: {}", e)))
    };
    let mut tiff_enc = tiff::encoder::TiffEncoder::new(&mut writer).map_err(err_map)?;
    match tiff_compression {
        TiffCompression::None => tiff_enc
            .write_image::<tiff::encoder::colortype::RGBA32Float>(width, height, pixels)
            .map_err(err_map)?,
        TiffCompression::Lzw => tiff_enc
            .write_image_with_compression::<tiff::encoder::colortype::RGBA32Float, _>(
                width,
                height,
                tiff::encoder::compression::Lzw,
                pixels,
            )
            .map_err(err_map)?,
        TiffCompression::Deflate => tiff_enc
            .write_image_with_compression::<tiff::encoder::colortype::RGBA32Float, _>(
                width,
                height,
                tiff::encoder::compression::Deflate::default(),
                pixels,
            )
            .map_err(err_map)?,
    }
    Ok(())
}

/// Encode and write an image to a file.
/// This is a standalone function (no `&mut self`) so it can be called from
/// background threads via `rayon::spawn`.
pub fn encode_and_write(
    image: &RgbaImage,
    path: &Path,
    format: SaveFormat,
    quality: u8,
    tiff_compression: TiffCompression,
    webp_lossless: bool,
) -> Result<(), ImageError> {
    if format == SaveFormat::Psd {
        return Err(ImageError::IoError(std::io::Error::other(
            "PSD export requires the editable document",
        )));
    }
    if format == SaveFormat::Webp {
        validate_webp_dimensions(image.width(), image.height())?;
    }
    // A missing optional encoder or failed helper must not truncate a previous export.
    if let SaveFormat::Jxl(options) = format {
        let bytes = jxl::encode_rgba8(image, quality, options)?;
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    if format == SaveFormat::Heic {
        let bytes = heic::encode_rgba8(image, quality)?;
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    if format == SaveFormat::Avif {
        let bytes = avif::encode_rgba8(image, quality)?;
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    match format {
        SaveFormat::Png => {
            export::png::write(
                &PreparedExportImage::Rgba8(image.clone()),
                Default::default(),
                &mut writer,
            )
            .map_err(|e| ImageError::IoError(std::io::Error::other(e)))?;
        }
        SaveFormat::Jpeg => {
            export::formats::encode_jpeg(
                image,
                &mut writer,
                quality,
                export::JpegSampling::Full,
                None,
            )
            .map_err(|e| ImageError::IoError(std::io::Error::other(e)))?;
        }
        SaveFormat::Heic => {
            writer.write_all(&heic::encode_rgba8(image, quality)?)?;
        }
        SaveFormat::Avif => {
            writer.write_all(&avif::encode_rgba8(image, quality)?)?;
        }
        SaveFormat::Jxl(options) => {
            writer.write_all(&jxl::encode_rgba8(image, quality, options)?)?;
        }
        SaveFormat::Webp => {
            encode_static_webp(image, &mut writer, quality, webp_lossless)?;
        }
        SaveFormat::Bmp => {
            let encoder = BmpEncoder::new(&mut writer);
            encoder.write_image(
                image.as_raw(),
                image.width(),
                image.height(),
                image::ExtendedColorType::Rgba8,
            )?;
        }
        SaveFormat::Tga => {
            let encoder = TgaEncoder::new(&mut writer);
            encoder.write_image(
                image.as_raw(),
                image.width(),
                image.height(),
                image::ExtendedColorType::Rgba8,
            )?;
        }
        SaveFormat::Ico => {
            // ICO entries limited to 256×256; scale down if needed
            let dyn_img = if image.width() > 256 || image.height() > 256 {
                let scale = 256.0 / image.width().max(image.height()) as f32;
                let new_w = ((image.width() as f32 * scale) as u32).max(1);
                let new_h = ((image.height() as f32 * scale) as u32).max(1);
                let resized = image::imageops::resize(
                    image,
                    new_w,
                    new_h,
                    image::imageops::FilterType::Lanczos3,
                );
                DynamicImage::ImageRgba8(resized)
            } else {
                DynamicImage::ImageRgba8(image.clone())
            };
            dyn_img.write_to(&mut writer, image::ImageFormat::Ico)?;
        }
        SaveFormat::Tiff => {
            let err_map = |e: tiff::TiffError| {
                ImageError::IoError(std::io::Error::other(format!("TIFF encode error: {}", e)))
            };
            let mut tiff_enc = tiff::encoder::TiffEncoder::new(&mut writer).map_err(err_map)?;
            match tiff_compression {
                TiffCompression::None => {
                    tiff_enc
                        .write_image::<tiff::encoder::colortype::RGBA8>(
                            image.width(),
                            image.height(),
                            image.as_raw(),
                        )
                        .map_err(err_map)?;
                }
                TiffCompression::Lzw => {
                    tiff_enc
                        .write_image_with_compression::<tiff::encoder::colortype::RGBA8, _>(
                            image.width(),
                            image.height(),
                            tiff::encoder::compression::Lzw,
                            image.as_raw(),
                        )
                        .map_err(err_map)?;
                }
                TiffCompression::Deflate => {
                    tiff_enc
                        .write_image_with_compression::<tiff::encoder::colortype::RGBA8, _>(
                            image.width(),
                            image.height(),
                            tiff::encoder::compression::Deflate::default(),
                            image.as_raw(),
                        )
                        .map_err(err_map)?;
                }
            }
        }
        SaveFormat::Pfe => {
            unreachable!("PFE format should be handled via save_pfe(), not encode_and_write()");
        }
        SaveFormat::Psd => unreachable!("PSD is handled before opening the destination"),
        SaveFormat::Gif => {
            // Static GIF: quantize to 256 colors and save single frame
            encode_static_gif(image, path)
                .map_err(|e| ImageError::IoError(std::io::Error::other(e)))?;
        }
    }

    writer.flush()?;
    Ok(())
}

fn validate_webp_dimensions(width: u32, height: u32) -> Result<(), ImageError> {
    if width == 0 || height == 0 || width > 16383 || height > 16383 {
        return Err(ImageError::IoError(std::io::Error::other(
            "WebP supports dimensions up to 16383 pixels. Save as PNG, TIFF, JPEG XL or PFE instead.",
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_static_webp<W: Write>(
    image: &RgbaImage,
    writer: &mut W,
    quality: u8,
    lossless: bool,
) -> Result<(), ImageError> {
    validate_webp_dimensions(image.width(), image.height())?;
    let encoder = webp::Encoder::from_rgba(image.as_raw(), image.width(), image.height());
    let bytes = if lossless {
        // libwebp otherwise discards the RGB values of fully transparent pixels.
        let mut config = webp::WebPConfig::new()
            .map_err(|_| ImageError::IoError(std::io::Error::other("WebP config init failed")))?;
        config.lossless = 1;
        config.quality = 75.0;
        config.alpha_compression = 0;
        config.exact = 1;
        encoder.encode_advanced(&config)
    } else {
        encoder.encode_simple(false, quality.clamp(1, 100) as f32)
    }
    .map_err(|error| {
        ImageError::IoError(std::io::Error::other(format!(
            "WebP encoding failed: {error:?}"
        )))
    })?;
    writer.write_all(&bytes)?;
    Ok(())
}

/// Web fallback: the `webp` crate wraps native libwebp (needs a C toolchain,
/// unavailable in the browser sandbox). Use the pure-Rust `image` crate's
/// WebP encoder instead — lossless only, so `quality`/`lossless` are ignored.
#[cfg(target_arch = "wasm32")]
fn encode_static_webp<W: Write>(
    image: &RgbaImage,
    writer: &mut W,
    _quality: u8,
    _lossless: bool,
) -> Result<(), ImageError> {
    let encoder = image::codecs::webp::WebPEncoder::new_lossless(writer);
    encoder.write_image(
        image.as_raw(),
        image.width(),
        image.height(),
        image::ExtendedColorType::Rgba8,
    )
}

// ============================================================================
// FILE HANDLER
// ============================================================================

pub struct FileHandler {
    pub current_path: Option<PathBuf>,
    pub last_export_options: export::ExportOptions,
}

impl Default for FileHandler {
    fn default() -> Self {
        Self::new()
    }
}

impl FileHandler {
    pub fn new() -> Self {
        register_codecs();
        Self {
            current_path: None,
            last_export_options: Default::default(),
        }
    }

    /// Returns true if there's a current file path (file has been saved before)
    pub fn has_current_path(&self) -> bool {
        self.current_path.is_some()
    }

    /// Show native file dialog to pick one or more file paths (without loading them).
    /// Returns a Vec of selected paths — empty if the dialog was cancelled.
    /// Supports multi-select so Linux/Wayland users can open multiple files without drag-and-drop.
    /// Not available on web — use drag & drop to import images instead.
    #[cfg(target_arch = "wasm32")]
    pub fn pick_file_paths(&self) -> Vec<PathBuf> {
        Vec::new()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn pick_file_paths(&self) -> Vec<PathBuf> {
        let paths = crate::services::file_dialogs::dialog(
            crate::services::file_dialogs::Purpose::Documents,
            self.current_path.as_deref(),
        )
        .add_filter(crate::t!("ui.all_supported"), &document_extensions())
        .add_filter("PaintFE Project", &["pfe"])
        .add_filter(crate::t!("ui.paint_net_project_read_only"), &["pdn"])
        .add_filter(crate::t!("psd.filter"), &["psd"])
        .add_filter(crate::t!("ui.images"), IMAGE_EXTENSIONS)
        .add_filter(crate::t!("ui.raw_files"), RAW_EXTENSIONS)
        .add_filter(crate::t!("ui.all_files"), &["*"])
        .pick_files()
        .unwrap_or_default();
        if let Some(path) = paths.first() {
            crate::services::file_dialogs::remember(
                crate::services::file_dialogs::Purpose::Documents,
                path,
            );
        }
        paths
    }

    /// Open an image file using native file dialog
    /// Returns the loaded image and its path on success
    /// Not available on web — use drag & drop to import images instead.
    #[cfg(target_arch = "wasm32")]
    pub fn open_image(&mut self) -> Option<(RgbaImage, PathBuf)> {
        None
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_image(&mut self) -> Option<(RgbaImage, PathBuf)> {
        let path = crate::services::file_dialogs::dialog(
            crate::services::file_dialogs::Purpose::Documents,
            self.current_path.as_deref(),
        )
        .add_filter(crate::t!("ui.all_supported"), &document_extensions())
        .add_filter("PaintFE Project", &["pfe"])
        .add_filter(crate::t!("ui.images"), IMAGE_EXTENSIONS)
        .add_filter(crate::t!("ui.raw_files"), RAW_EXTENSIONS)
        .add_filter(crate::t!("ui.all_files"), &["*"])
        .pick_file()?;

        match decode_image_path(&path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                if let Err(e) = validate_open_dimensions(rgba.width(), rgba.height()) {
                    eprintln!("{}", e);
                    return None;
                }
                self.current_path =
                    (!(cfg!(target_arch = "wasm32") && is_heif_path(&path))).then(|| path.clone());

                // Detect format from extension
                if let Some(ext) = path.extension() {
                    self.last_export_options.format =
                        match ext.to_string_lossy().to_lowercase().as_str() {
                            "png" => SaveFormat::Png,
                            "jpg" | "jpeg" => SaveFormat::Jpeg,
                            "jxl" if cfg!(not(target_arch = "wasm32")) => {
                                SaveFormat::Jxl(Default::default())
                            }
                            "avif" if cfg!(not(target_arch = "wasm32")) => SaveFormat::Avif,
                            "heic" | "heif" | "hif" if cfg!(not(target_arch = "wasm32")) => {
                                SaveFormat::Heic
                            }
                            "webp" => SaveFormat::Webp,
                            "bmp" => SaveFormat::Bmp,
                            "tga" => SaveFormat::Tga,
                            "ico" => SaveFormat::Ico,
                            "tiff" | "tif" => SaveFormat::Tiff,
                            "gif" => SaveFormat::Gif,
                            _ => SaveFormat::Png,
                        };
                }

                Some((rgba, path))
            }
            Err(e) => {
                eprintln!("Failed to open image: {}", e);
                None
            }
        }
    }

    /// Save an image to a specific path with format and quality settings
    pub fn save_image(
        &mut self,
        image: &RgbaImage,
        path: &Path,
        format: SaveFormat,
        quality: u8,
        tiff_compression: TiffCompression,
        webp_lossless: bool,
    ) -> Result<(), ImageError> {
        encode_and_write(
            image,
            path,
            format,
            quality,
            tiff_compression,
            webp_lossless,
        )?;

        // Update state
        self.current_path = Some(path.to_path_buf());
        self.last_export_options.format = format;
        self.last_export_options.quality = quality;
        self.last_export_options.tiff_compression = tiff_compression;
        self.last_export_options.webp_lossless = webp_lossless;

        Ok(())
    }

    /// Quick save to current path with last used settings
    /// Returns Err if no current path is set
    pub fn quick_save(&mut self, image: &RgbaImage) -> Result<(), ImageError> {
        if let Some(path) = &self.current_path.clone() {
            export::write(
                PreparedExportImage::Rgba8(image.clone()),
                path,
                self.last_export_options,
            )
            .map_err(|e| ImageError::IoError(std::io::Error::other(e)))
        } else {
            Err(ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "No file path set for quick save",
            )))
        }
    }

    /// Open an image file and return the data needed to create a Project.
    /// Returns (image, path, file_handler_with_state) on success.
    pub fn open_image_for_project(&mut self) -> Option<(RgbaImage, PathBuf, FileHandler)> {
        let (image, path) = self.open_image()?;

        // Clone the file handler state for the project
        let project_handler = FileHandler {
            current_path: Some(path.clone()),
            last_export_options: self.last_export_options,
        };

        Some((image, path, project_handler))
    }
}

// ============================================================================
// ANIMATION SUPPORT — GIF & APNG
// ============================================================================

/// Information about an animated file detected from its header.
pub struct AnimationInfo {
    pub is_animated: bool,
    pub frame_count: u32,
    pub avg_delay_ms: u16,
}

/// Decode all frames from an animated GIF file.
/// Returns Vec<(frame_rgba, delay_ms)> where each frame is composited
/// according to GIF disposal methods.
pub fn decode_gif_frames(path: &Path) -> Result<Vec<(RgbaImage, u16)>, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open GIF: {}", e))?;
    let mut decoder = gif::DecodeOptions::new();
    decoder.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = decoder
        .read_info(BufReader::new(file))
        .map_err(|e| format!("Failed to read GIF info: {}", e))?;

    let width = decoder.width() as u32;
    let height = decoder.height() as u32;
    validate_open_dimensions(width, height)?;

    let mut frames: Vec<(RgbaImage, u16)> = Vec::new();
    // Running canvas for frame composition (GIF frames can be partial)
    let mut canvas = RgbaImage::from_pixel(width, height, Rgba([0, 0, 0, 0]));
    // Previous canvas state for RestoreToPrevious disposal
    let mut prev_canvas = canvas.clone();

    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|e| format!("GIF frame decode error: {}", e))?
    {
        let frame_x = frame.left as u32;
        let frame_y = frame.top as u32;
        let frame_w = frame.width as u32;
        let frame_h = frame.height as u32;
        let delay_ms = ((frame.delay as u32) * 10).min(65535) as u16; // GIF delay is in centiseconds
        let disposal = frame.dispose;

        // Save canvas before applying frame (for RestoreToPrevious)
        if disposal == gif::DisposalMethod::Previous {
            prev_canvas = canvas.clone();
        }

        // Apply frame pixels onto canvas
        let frame_buf = &frame.buffer;
        for fy in 0..frame_h {
            for fx in 0..frame_w {
                let cx = frame_x + fx;
                let cy = frame_y + fy;
                if cx < width && cy < height {
                    let idx = ((fy * frame_w + fx) * 4) as usize;
                    if idx + 3 < frame_buf.len() {
                        let r = frame_buf[idx];
                        let g = frame_buf[idx + 1];
                        let b = frame_buf[idx + 2];
                        let a = frame_buf[idx + 3];
                        if a > 0 {
                            canvas.put_pixel(cx, cy, Rgba([r, g, b, a]));
                        }
                    }
                }
            }
        }

        // Store the composited frame
        frames.push((canvas.clone(), delay_ms.max(MIN_FRAME_DELAY_MS))); // Min 10ms delay

        // Handle disposal
        match disposal {
            gif::DisposalMethod::Background => {
                // Clear the frame area to transparent
                for fy in 0..frame_h {
                    for fx in 0..frame_w {
                        let cx = frame_x + fx;
                        let cy = frame_y + fy;
                        if cx < width && cy < height {
                            canvas.put_pixel(cx, cy, Rgba([0, 0, 0, 0]));
                        }
                    }
                }
            }
            gif::DisposalMethod::Previous => {
                canvas = prev_canvas.clone();
            }
            _ => {
                // Keep / Any — leave canvas as-is
            }
        }
    }

    if frames.is_empty() {
        return Err("GIF contains no frames".to_string());
    }

    Ok(frames)
}

/// Decode all frames from an animated PNG (APNG) file.
/// Returns Vec<(frame_rgba, delay_ms)>.
pub fn decode_apng_frames(path: &Path) -> Result<Vec<(RgbaImage, u16)>, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open APNG: {}", e))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    // Expand indexed/paletted, grayscale <8-bit, and tRNS chunks to full RGB(A)
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("Failed to read PNG info: {}", e))?;
    let info = reader.info();

    let width = info.width;
    let height = info.height;
    validate_open_dimensions(width, height)?;
    let _color_type = info.color_type;
    let _bit_depth = info.bit_depth;

    // Check if this is actually animated
    let anim_ctrl = info.animation_control().cloned();
    if anim_ctrl.is_none() {
        // Not animated — just decode as single frame
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let out_info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("PNG decode error: {}", e))?;
        let rgba = convert_png_buffer_to_rgba(
            &buf[..out_info.buffer_size()],
            width,
            height,
            out_info.color_type,
            out_info.bit_depth,
        )?;
        return Ok(vec![(rgba, 100)]); // 100ms default
    }

    let num_frames = anim_ctrl.unwrap().num_frames;
    let mut frames = Vec::with_capacity(num_frames as usize);
    let mut canvas = RgbaImage::from_pixel(width, height, Rgba([0, 0, 0, 0]));

    for _ in 0..num_frames {
        let mut buf = vec![0u8; reader.output_buffer_size()];
        match reader.next_frame(&mut buf) {
            Ok(out_info) => {
                let frame_data = &buf[..out_info.buffer_size()];

                // Get frame control info
                let (delay_ms, f_x, f_y, f_w, f_h) = if let Some(fc) = reader.info().frame_control()
                {
                    let delay = if fc.delay_den == 0 {
                        (fc.delay_num as u32 * 10).min(65535) as u16
                    } else {
                        ((fc.delay_num as f64 / fc.delay_den as f64) * 1000.0).min(65535.0) as u16
                    };
                    (
                        delay.max(MIN_FRAME_DELAY_MS),
                        fc.x_offset,
                        fc.y_offset,
                        fc.width,
                        fc.height,
                    )
                } else {
                    (100u16, 0, 0, width, height)
                };

                // Convert frame data to RGBA (use out_info color type after EXPAND transformation)
                let frame_rgba = convert_png_buffer_to_rgba(
                    frame_data,
                    f_w,
                    f_h,
                    out_info.color_type,
                    out_info.bit_depth,
                )?;

                // Composite frame onto canvas
                for fy in 0..f_h {
                    for fx in 0..f_w {
                        let cx = f_x + fx;
                        let cy = f_y + fy;
                        if cx < width && cy < height {
                            let pixel = *frame_rgba.get_pixel(fx, fy);
                            if pixel[3] > 0 {
                                canvas.put_pixel(cx, cy, pixel);
                            }
                        }
                    }
                }

                frames.push((canvas.clone(), delay_ms));
            }
            Err(_) => break,
        }
    }

    if frames.is_empty() {
        return Err("APNG contains no frames".to_string());
    }

    Ok(frames)
}

/// Decode all frames from an animated WebP file.
/// Not available on web — the `webp` crate wraps native libwebp.
#[cfg(target_arch = "wasm32")]
pub fn decode_webp_frames(_path: &Path) -> Result<Vec<(RgbaImage, u16)>, String> {
    Err("Animated WebP is not supported in the web version".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn decode_webp_frames(path: &Path) -> Result<Vec<(RgbaImage, u16)>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read WebP: {}", e))?;
    let mut anim = webp::AnimDecoder::new(&bytes)
        .decode()
        .map_err(|e| format!("WebP animation decode error: {}", e))?;
    if !anim.has_animation() || anim.len() == 0 {
        let img = image::open(path)
            .map_err(|e| format!("WebP decode error: {}", e))?
            .to_rgba8();
        return Ok(vec![(img, 100)]);
    }
    anim.sort_by_time_stamp();

    let mut raw_frames = Vec::with_capacity(anim.len());
    for frame in &anim {
        let img = match frame.get_layout() {
            webp::PixelLayout::Rgba => {
                RgbaImage::from_raw(frame.width(), frame.height(), frame.get_image().to_vec())
                    .ok_or_else(|| "Invalid WebP RGBA frame buffer".to_string())?
            }
            webp::PixelLayout::Rgb => {
                let mut rgba = Vec::with_capacity((frame.width() * frame.height() * 4) as usize);
                for rgb in frame.get_image().chunks_exact(3) {
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
                RgbaImage::from_raw(frame.width(), frame.height(), rgba)
                    .ok_or_else(|| "Invalid WebP RGB frame buffer".to_string())?
            }
        };
        raw_frames.push((img, frame.get_time_ms()));
    }

    let mut frames = Vec::with_capacity(raw_frames.len());
    for i in 0..raw_frames.len() {
        let delay = raw_frames
            .get(i + 1)
            .map(|(_, next)| next.saturating_sub(raw_frames[i].1))
            .unwrap_or_else(|| {
                if i > 0 {
                    raw_frames[i].1.saturating_sub(raw_frames[i - 1].1)
                } else {
                    100
                }
            })
            .clamp(MIN_FRAME_DELAY_MS as i32, u16::MAX as i32) as u16;
        frames.push((raw_frames[i].0.clone(), delay));
    }
    Ok(frames)
}

/// Convert PNG output buffer to RGBA based on color type.
fn convert_png_buffer_to_rgba(
    buf: &[u8],
    width: u32,
    height: u32,
    color_type: png::ColorType,
    _bit_depth: png::BitDepth,
) -> Result<RgbaImage, String> {
    let pixels = width as usize * height as usize;
    match color_type {
        png::ColorType::Rgba => RgbaImage::from_raw(width, height, buf.to_vec())
            .ok_or_else(|| "Failed to create RGBA image from PNG buffer".to_string()),
        png::ColorType::Rgb => {
            if buf.len() < pixels * 3 {
                return Err("RGB buffer too small".to_string());
            }
            let mut rgba = Vec::with_capacity(pixels * 4);
            for chunk in buf[..pixels * 3].chunks_exact(3) {
                rgba.push(chunk[0]);
                rgba.push(chunk[1]);
                rgba.push(chunk[2]);
                rgba.push(255);
            }
            RgbaImage::from_raw(width, height, rgba)
                .ok_or_else(|| "Failed to create RGBA image from RGB PNG buffer".to_string())
        }
        png::ColorType::GrayscaleAlpha => {
            if buf.len() < pixels * 2 {
                return Err("GrayscaleAlpha buffer too small".to_string());
            }
            let mut rgba = Vec::with_capacity(pixels * 4);
            for chunk in buf[..pixels * 2].chunks_exact(2) {
                let g = chunk[0];
                let a = chunk[1];
                rgba.push(g);
                rgba.push(g);
                rgba.push(g);
                rgba.push(a);
            }
            RgbaImage::from_raw(width, height, rgba).ok_or_else(|| {
                "Failed to create RGBA image from GrayscaleAlpha PNG buffer".to_string()
            })
        }
        png::ColorType::Grayscale => {
            if buf.len() < pixels {
                return Err("Grayscale buffer too small".to_string());
            }
            let mut rgba = Vec::with_capacity(pixels * 4);
            for &g in &buf[..pixels] {
                rgba.push(g);
                rgba.push(g);
                rgba.push(g);
                rgba.push(255);
            }
            RgbaImage::from_raw(width, height, rgba)
                .ok_or_else(|| "Failed to create RGBA image from Grayscale PNG buffer".to_string())
        }
        png::ColorType::Indexed => {
            // With EXPAND transformation, indexed PNGs are decoded to RGB or RGBA.
            // If we still reach here, try RGBA first, then RGB.
            if buf.len() >= pixels * 4 {
                RgbaImage::from_raw(width, height, buf[..pixels * 4].to_vec())
                    .ok_or_else(|| "Failed to handle indexed PNG as RGBA".to_string())
            } else if buf.len() >= pixels * 3 {
                let mut rgba = Vec::with_capacity(pixels * 4);
                for chunk in buf[..pixels * 3].chunks_exact(3) {
                    rgba.push(chunk[0]);
                    rgba.push(chunk[1]);
                    rgba.push(chunk[2]);
                    rgba.push(255);
                }
                RgbaImage::from_raw(width, height, rgba)
                    .ok_or_else(|| "Failed to handle indexed PNG as RGB".to_string())
            } else {
                Err(format!(
                    "Indexed PNG buffer too small: {} bytes for {}x{}",
                    buf.len(),
                    width,
                    height
                ))
            }
        }
    }
}

/// Quick-peek a file to detect if it's animated and get frame count.
pub fn detect_animation(path: &Path) -> AnimationInfo {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "gif" => detect_gif_animation(path),
        "png" => detect_png_animation(path),
        "webp" => detect_webp_animation(path),
        _ => AnimationInfo {
            is_animated: false,
            frame_count: 1,
            avg_delay_ms: 100,
        },
    }
}

#[cfg(target_arch = "wasm32")]
fn detect_webp_animation(_path: &Path) -> AnimationInfo {
    AnimationInfo {
        is_animated: false,
        frame_count: 1,
        avg_delay_ms: 100,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_webp_animation(path: &Path) -> AnimationInfo {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(_) => {
            return AnimationInfo {
                is_animated: false,
                frame_count: 1,
                avg_delay_ms: 100,
            };
        }
    };
    let mut anim = match webp::AnimDecoder::new(&bytes).decode() {
        Ok(anim) => anim,
        Err(_) => {
            return AnimationInfo {
                is_animated: false,
                frame_count: 1,
                avg_delay_ms: 100,
            };
        }
    };
    if !anim.has_animation() || anim.len() <= 1 {
        return AnimationInfo {
            is_animated: false,
            frame_count: 1,
            avg_delay_ms: 100,
        };
    }
    anim.sort_by_time_stamp();
    let times: Vec<i32> = (&anim).into_iter().map(|f| f.get_time_ms()).collect();
    let mut total_delay = 0u32;
    let mut delay_count = 0u32;
    for pair in times.windows(2) {
        total_delay += pair[1]
            .saturating_sub(pair[0])
            .max(MIN_FRAME_DELAY_MS as i32) as u32;
        delay_count += 1;
    }
    let avg_delay_ms = total_delay
        .checked_div(delay_count)
        .map(|d| d.max(MIN_FRAME_DELAY_MS as u32) as u16)
        .unwrap_or(100);

    AnimationInfo {
        is_animated: true,
        frame_count: anim.len() as u32,
        avg_delay_ms,
    }
}

fn detect_gif_animation(path: &Path) -> AnimationInfo {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            return AnimationInfo {
                is_animated: false,
                frame_count: 1,
                avg_delay_ms: 100,
            };
        }
    };

    let mut decoder = gif::DecodeOptions::new();
    decoder.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = match decoder.read_info(BufReader::new(file)) {
        Ok(d) => d,
        Err(_) => {
            return AnimationInfo {
                is_animated: false,
                frame_count: 1,
                avg_delay_ms: 100,
            };
        }
    };

    let mut frame_count = 0u32;
    let mut total_delay = 0u32;

    while let Ok(Some(frame)) = decoder.read_next_frame() {
        frame_count += 1;
        total_delay += frame.delay as u32 * 10; // centiseconds to ms
        // Only need to count for detection, but we iterate all frames
        // to get accurate count. For very large GIFs, could stop early.
        if frame_count > 100 {
            // For huge GIFs, extrapolate
            break;
        }
    }

    let avg_delay_ms = total_delay
        .checked_div(frame_count)
        .map(|d| d.max(MIN_FRAME_DELAY_MS as u32) as u16)
        .unwrap_or(100);

    AnimationInfo {
        is_animated: frame_count > 1,
        frame_count,
        avg_delay_ms,
    }
}

fn detect_png_animation(path: &Path) -> AnimationInfo {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            return AnimationInfo {
                is_animated: false,
                frame_count: 1,
                avg_delay_ms: 100,
            };
        }
    };

    let decoder = png::Decoder::new(BufReader::new(file));
    let reader = match decoder.read_info() {
        Ok(r) => r,
        Err(_) => {
            return AnimationInfo {
                is_animated: false,
                frame_count: 1,
                avg_delay_ms: 100,
            };
        }
    };

    if let Some(anim) = reader.info().animation_control() {
        AnimationInfo {
            is_animated: anim.num_frames > 1,
            frame_count: anim.num_frames,
            avg_delay_ms: 100, // Default; APNG delay is per-frame
        }
    } else {
        AnimationInfo {
            is_animated: false,
            frame_count: 1,
            avg_delay_ms: 100,
        }
    }
}

// ============================================================================
// ANIMATION ENCODING
// ============================================================================

/// Encode a single static GIF from an RGBA image.
fn encode_static_gif(image: &RgbaImage, path: &Path) -> Result<(), String> {
    encode_static_gif_with_options(image, path, 256, true)
}
fn encode_static_gif_with_options(
    image: &RgbaImage,
    path: &Path,
    colors: u16,
    dither: bool,
) -> Result<(), String> {
    if image.width() > u16::MAX as u32 || image.height() > u16::MAX as u32 {
        return Err("Image dimensions exceed GIF maximum (65535×65535)".to_string());
    }
    let (w, h) = (image.width() as u16, image.height() as u16);
    let file = File::create(path).map_err(|e| format!("Failed to create GIF file: {}", e))?;

    // Quantize to 256 colors
    let (palette, indexed, transparent) = export::palette::gif(image, usize::from(colors), dither);

    let mut encoder = gif::Encoder::new(BufWriter::new(file), w, h, &palette)
        .map_err(|e| format!("GIF encoder init error: {}", e))?;

    let frame = gif::Frame {
        width: w,
        height: h,
        buffer: std::borrow::Cow::Borrowed(&indexed),
        transparent,
        ..Default::default()
    };
    encoder
        .write_frame(&frame)
        .map_err(|e| format!("GIF write error: {}", e))?;

    Ok(())
}

/// Encode multiple frames as an animated GIF.
/// `frames`: RGBA images for each frame (all must be same dimensions).
/// `fps`: target playback speed.
/// `max_colors`: max palette size (2-256).
/// `dither`: whether to apply Floyd-Steinberg dithering.
pub fn encode_animated_gif(
    frames: &[RgbaImage],
    fps: f32,
    max_colors: u16,
    dither: bool,
    path: &Path,
) -> Result<(), String> {
    encode_animated_gif_options(
        frames,
        fps,
        export::ExportOptions {
            gif_colors: max_colors,
            gif_dither: dither,
            ..Default::default()
        },
        path,
    )
}
pub fn encode_animated_gif_options(
    frames: &[RgbaImage],
    fps: f32,
    options: export::ExportOptions,
    path: &Path,
) -> Result<(), String> {
    let max_colors = options.gif_colors;
    let dither = options.gif_dither;
    if frames.is_empty() {
        return Err("No frames to encode".to_string());
    }

    if frames[0].width() > u16::MAX as u32 || frames[0].height() > u16::MAX as u32 {
        return Err("Image dimensions exceed GIF maximum (65535×65535)".to_string());
    }
    let (w, h) = (frames[0].width() as u16, frames[0].height() as u16);
    if !fps.is_finite()
        || fps <= 0.0
        || w == 0
        || h == 0
        || frames
            .iter()
            .any(|f| f.dimensions() != frames[0].dimensions())
    {
        return Err("Invalid GIF frames or timing".into());
    }
    options.validate()?;
    let delay_cs = ((100.0 / fps).round() as u16).max(1);
    let file = File::create(path).map_err(|e| format!("Failed to create GIF file: {}", e))?;
    let colors = (max_colors as usize).clamp(2, 256);
    let palette_for = |image: &RgbaImage| {
        export::palette::gif_with_options(
            image,
            colors,
            dither,
            options.quantizer,
            options.dither_strength,
            options.gif_alpha_threshold,
        )
    };
    let (global_palette, _, _) = palette_for(&frames[0]);

    let mut encoder = gif::Encoder::new(BufWriter::new(file), w, h, &global_palette)
        .map_err(|e| format!("GIF encoder init error: {}", e))?;

    encoder
        .set_repeat(gif::Repeat::Infinite)
        .map_err(|e| format!("GIF set repeat error: {}", e))?;

    for frame_img in frames {
        // Use per-frame local palette for better color accuracy
        let (local_palette, local_indexed, transparent) = palette_for(frame_img);
        let frame = gif::Frame {
            width: w,
            height: h,
            delay: delay_cs,
            palette: Some(local_palette),
            transparent,
            buffer: std::borrow::Cow::Owned(local_indexed),
            ..Default::default()
        };

        encoder
            .write_frame(&frame)
            .map_err(|e| format!("GIF frame write error: {}", e))?;
    }

    Ok(())
}

/// Encode multiple frames as an animated PNG (APNG).
/// `frames`: RGBA images for each frame (all must be same dimensions).
/// `fps`: target playback speed.
pub fn encode_animated_png(frames: &[RgbaImage], fps: f32, path: &Path) -> Result<(), String> {
    encode_animated_png_with_resolution(frames, fps, path, None)
}

pub(crate) fn encode_animated_png_with_resolution(
    frames: &[RgbaImage],
    fps: f32,
    path: &Path,
    resolution: Option<resolution::Resolution>,
) -> Result<(), String> {
    if frames.is_empty() {
        return Err("No frames to encode".to_string());
    }

    let width = frames[0].width();
    let height = frames[0].height();
    let delay_ms = (1000.0 / fps).round().clamp(1.0, 65535.0) as u16;
    let delay_num = delay_ms;
    let delay_den = 1000u16;

    let file = File::create(path).map_err(|e| format!("Failed to create APNG file: {}", e))?;
    let writer = BufWriter::new(file);

    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_pixel_dims(resolution.map(resolution::Resolution::png_dimensions));
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .set_animated(frames.len() as u32, 0) // 0 = infinite loop
        .map_err(|e| format!("APNG set_animated error: {}", e))?;

    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("APNG header write error: {}", e))?;

    for frame_img in frames {
        writer
            .set_frame_delay(delay_num, delay_den)
            .map_err(|e| format!("APNG set frame delay error: {}", e))?;
        writer
            .set_dispose_op(png::DisposeOp::Background)
            .map_err(|e| format!("APNG set dispose op error: {}", e))?;
        writer
            .write_image_data(frame_img.as_raw())
            .map_err(|e| format!("APNG frame write error: {}", e))?;
    }

    writer
        .finish()
        .map_err(|e| format!("APNG finish error: {}", e))?;

    Ok(())
}

/// Encode multiple frames as animated WebP.
/// Not available on web — the `webp` crate wraps native libwebp.
#[cfg(target_arch = "wasm32")]
pub fn encode_animated_webp(
    _frames: &[RgbaImage],
    _frame_modes: &[WebpFrameCompression],
    _fps: f32,
    _quality: u8,
    _path: &Path,
) -> Result<(), String> {
    Err("Animated WebP export is not supported in the web version".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn encode_animated_webp(
    frames: &[RgbaImage],
    frame_modes: &[WebpFrameCompression],
    fps: f32,
    quality: u8,
    path: &Path,
) -> Result<(), String> {
    if frames.is_empty() {
        return Err("No frames to encode".to_string());
    }
    let width = frames[0].width();
    let height = frames[0].height();
    validate_webp_dimensions(width, height).map_err(|error| error.to_string())?;
    if frames
        .iter()
        .any(|frame| frame.width() != width || frame.height() != height)
    {
        return Err("All WebP animation frames must have the same dimensions".to_string());
    }

    let global_config = webp_frame_config(WebpFrameCompression::Lossless, quality)?;
    let mut encoder = webp::AnimEncoder::new(width, height, &global_config);
    encoder.set_loop_count(0);
    encoder.set_bgcolor([0, 0, 0, 0]);

    let configs: Vec<webp::WebPConfig> = frames
        .iter()
        .enumerate()
        .map(|(idx, _)| {
            let mode = frame_modes
                .get(idx)
                .copied()
                .unwrap_or(WebpFrameCompression::Lossless);
            webp_frame_config(mode, quality)
        })
        .collect::<Result<_, _>>()?;

    let delay_ms = (1000.0 / fps.max(1.0)).round().clamp(1.0, i32::MAX as f32) as i32;
    for (idx, frame) in frames.iter().enumerate() {
        let timestamp = (idx as i32).saturating_mul(delay_ms);
        let anim_frame = webp::AnimFrame::new(
            frame.as_raw(),
            webp::PixelLayout::Rgba,
            width,
            height,
            timestamp,
            Some(&configs[idx]),
        );
        encoder.add_frame(anim_frame);
    }

    let bytes = encoder
        .try_encode()
        .map_err(|e| format!("WebP animation encode error: {:?}", e))?;
    std::fs::write(path, &*bytes).map_err(|e| format!("Failed to write WebP: {}", e))?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn webp_frame_config(mode: WebpFrameCompression, quality: u8) -> Result<webp::WebPConfig, String> {
    let mut config = webp::WebPConfig::new().map_err(|_| "WebP config init failed".to_string())?;
    config.lossless = if mode == WebpFrameCompression::Lossless {
        1
    } else {
        0
    };
    config.quality = quality.clamp(1, 100) as f32;
    config.method = 4;
    config.exact = 1;
    config.alpha_quality = 100;
    Ok(config)
}

/// Quantize an RGBA image to indexed color (palette + indices).
/// Returns (flat_palette_rgb: Vec<u8>, indices: Vec<u8>).
/// The palette is in [R,G,B, R,G,B, ...] format as required by the gif crate.
mod pfe_guides;
