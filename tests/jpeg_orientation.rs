use image::{DynamicImage, Rgb, RgbImage};
use paintfe::io::{decode_image_bytes, decode_image_path, load_image_sync};

#[test]
fn jpeg_orientation_on_disk_and_in_memory() {
    let mut bytes = Vec::new();
    let pixels = RgbImage::from_fn(32, 16, |x, y| Rgb([(x * 7) as u8, (y * 14) as u8, 20]));
    image::codecs::jpeg::JpegEncoder::new(&mut bytes)
        .encode_image(&pixels)
        .unwrap();
    let original = decode_image_bytes(&bytes).unwrap();
    let path = std::env::temp_dir().join(format!("paintfe-{}.jpg", uuid::Uuid::new_v4()));
    for tag in 1..=8 {
        let mut jpeg = bytes.clone();
        let mut header =
            b"\xff\xe1\x00\x22Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        header.extend([tag, 0, 0, 0, 0, 0, 0, 0]);
        jpeg.splice(2..2, header);
        let expected: DynamicImage = match tag {
            1 => original.clone(),
            2 => original.fliph(),
            3 => original.rotate180(),
            4 => original.flipv(),
            5 => original.rotate90().fliph(),
            6 => original.rotate90(),
            7 => original.rotate270().fliph(),
            _ => original.rotate270(),
        };
        std::fs::write(&path, &jpeg).unwrap();
        assert_eq!(decode_image_bytes(&jpeg).unwrap(), expected, "bytes {tag}");
        assert_eq!(decode_image_path(&path).unwrap(), expected, "disk {tag}");
        let canvas = load_image_sync(&path).unwrap();
        assert_eq!(
            (canvas.width, canvas.height),
            (expected.width(), expected.height())
        );
        expected.save(&path).unwrap();
        let reopened = decode_image_path(&path).unwrap();
        assert_eq!(
            (reopened.width(), reopened.height()),
            (expected.width(), expected.height())
        );
    }
    std::fs::remove_file(path).unwrap();
}
