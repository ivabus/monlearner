use anyhow::{Context, Result, anyhow, ensure};
use candle_core::{Device, Tensor};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Rgb, RgbImage, RgbaImage};
use std::io::Cursor;

pub const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_PIXELS: u64 = 50_000_000;
const PRECISION: u32 = 22;
const ROUND: i64 = 1 << (PRECISION - 1);

pub fn decode(bytes: &[u8]) -> Result<RgbImage> {
    ensure!(!bytes.is_empty(), "empty image file");
    ensure!(bytes.len() <= MAX_FILE_BYTES, "image file exceeds 64 MiB");
    if bytes.starts_with(b"\xff\x0a") || bytes.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n") {
        let decoder = jxl_oxide::integration::JxlDecoder::new(Cursor::new(bytes))
            .context("read JPEG XL header")?;
        return decode_standard(decoder);
    }
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    if reader.format() == Some(ImageFormat::Avif) || bytes.get(4..12) == Some(b"ftypavis") {
        let (irot, imir) = validate_avif_headers(bytes)?;
        let image = soundkit_avif::decode_avif(bytes, Some(8)).map_err(|error| anyhow!(error))?;
        check_size(image.width, image.height)?;
        let soundkit_avif::PixelBuffer::U8(data) = image.pixels else {
            return Err(anyhow!("expected 8-bit AVIF pixels"));
        };
        let rgba = RgbaImage::from_raw(image.width, image.height, data)
            .context("invalid AVIF pixel buffer")?;
        let mut dynamic = DynamicImage::ImageRgba8(rgba);
        // Apply ISOBMFF irot (CCW 90 deg steps) then imir (0 = vertical, 1 = horizontal).
        dynamic = match irot {
            Some(1) => dynamic.rotate270(),
            Some(2) => dynamic.rotate180(),
            Some(3) => dynamic.rotate90(),
            _ => dynamic,
        };
        dynamic = match imir {
            Some(0) => dynamic.flipv(),
            Some(1) => dynamic.fliph(),
            _ => dynamic,
        };
        return Ok(composite(dynamic));
    }
    decode_standard(reader.into_decoder().context("read image header")?)
}

const MAX_AVIF_GRID_TILES: u16 = 1024;

fn walk_isobmff_boxes<'a>(
    mut data: &'a [u8],
    mut visit: impl FnMut([u8; 4], &'a [u8]) -> Result<()>,
) -> Result<()> {
    while !data.is_empty() {
        ensure!(data.len() >= 8, "truncated ISOBMFF box header");
        let size32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let kind = [data[4], data[5], data[6], data[7]];
        let (header, total) = match size32 {
            0 => (8usize, data.len()),
            1 => {
                ensure!(data.len() >= 16, "truncated extended ISOBMFF box header");
                let size64 = u64::from_be_bytes(data[8..16].try_into().unwrap());
                let total = usize::try_from(size64).context("ISOBMFF box size overflow")?;
                (16usize, total)
            }
            size => (8usize, size as usize),
        };
        ensure!(
            total >= header && total <= data.len(),
            "invalid ISOBMFF box size"
        );
        visit(kind, &data[header..total])?;
        data = &data[total..];
    }
    Ok(())
}

fn validate_avif_headers(bytes: &[u8]) -> Result<(Option<u8>, Option<u8>)> {
    let mut found_ispe = false;
    let mut irot = None;
    let mut imir = None;
    walk_isobmff_boxes(bytes, |kind, body| {
        if &kind != b"meta" {
            return Ok(());
        }
        ensure!(body.len() >= 4, "truncated AVIF meta box");
        walk_isobmff_boxes(&body[4..], |child, child_body| {
            if &child == b"iprp" {
                walk_isobmff_boxes(child_body, |prop, prop_body| {
                    if &prop == b"ipco" {
                        walk_isobmff_boxes(prop_body, |item, item_body| {
                            if &item == b"ispe" {
                                ensure!(item_body.len() >= 12, "truncated AVIF ispe box");
                                let width = u32::from_be_bytes(item_body[4..8].try_into().unwrap());
                                let height =
                                    u32::from_be_bytes(item_body[8..12].try_into().unwrap());
                                check_size(width, height)?;
                                found_ispe = true;
                            } else if &item == b"irot" && !item_body.is_empty() {
                                irot = Some(item_body[0] & 0x3);
                            } else if &item == b"imir" && !item_body.is_empty() {
                                imir = Some(item_body[0] & 0x1);
                            }
                            Ok(())
                        })?;
                    }
                    Ok(())
                })?;
            } else if &child == b"iref" {
                ensure!(child_body.len() >= 4, "truncated AVIF iref box");
                let version = child_body[0];
                let id_size: usize = match version {
                    0 => 2,
                    1 => 4,
                    _ => return Err(anyhow!("unsupported AVIF iref version {version}")),
                };
                walk_isobmff_boxes(&child_body[4..], |ref_kind, ref_body| {
                    if &ref_kind == b"dimg" {
                        ensure!(
                            ref_body.len() >= id_size + 2,
                            "truncated AVIF dimg reference"
                        );
                        let count = u16::from_be_bytes([ref_body[id_size], ref_body[id_size + 1]]);
                        ensure!(
                            count <= MAX_AVIF_GRID_TILES,
                            "AVIF grid exceeds {MAX_AVIF_GRID_TILES} tiles"
                        );
                        let expected = id_size + 2 + usize::from(count) * id_size;
                        ensure!(ref_body.len() >= expected, "truncated AVIF dimg entries");
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
    })?;
    ensure!(found_ispe, "AVIF is missing image spatial extents (ispe)");
    Ok((irot, imir))
}

fn check_size(width: u32, height: u32) -> Result<()> {
    ensure!(
        width > 0 && height > 0 && u64::from(width) * u64::from(height) <= MAX_PIXELS,
        "image exceeds 50 megapixels"
    );
    Ok(())
}

fn decode_standard(mut decoder: impl ImageDecoder) -> Result<RgbImage> {
    let (width, height) = decoder.dimensions();
    check_size(width, height)?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(512 * 1024 * 1024);
    decoder.set_limits(limits)?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder).context("decode image")?;
    image.apply_orientation(orientation);
    Ok(composite(image))
}

fn composite(image: DynamicImage) -> RgbImage {
    if let DynamicImage::ImageRgb8(rgb) = image {
        return rgb;
    }
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let px = rgba.get_pixel(x, y);
        let alpha = u32::from(px[3]);
        Rgb(std::array::from_fn(|channel| {
            ((u32::from(px[channel]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
        }))
    })
}

struct Coefficients {
    first: u32,
    weights: Vec<i64>,
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((x - 5.0) * x * x + 8.0 * x - 4.0) * -0.5
    } else {
        0.0
    }
}

fn coefficients(input: u32, output: u32) -> Vec<Coefficients> {
    let scale = f64::from(input) / f64::from(output);
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    (0..output)
        .map(|out| {
            let center = (f64::from(out) + 0.5) * scale;
            let first = (center - support + 0.5) as u32;
            let limit = ((center + support + 0.5) as u32).min(input);
            let mut weights: Vec<f64> = (first..limit)
                .map(|src| cubic((f64::from(src) + 0.5 - center) / filter_scale))
                .collect();
            let sum: f64 = weights.iter().sum();
            for weight in &mut weights {
                *weight /= sum;
            }
            Coefficients {
                first,
                weights: weights
                    .into_iter()
                    .map(|weight| (weight * f64::from(1u32 << PRECISION)).round() as i64)
                    .collect(),
            }
        })
        .collect()
}

fn resample(coefficients: &Coefficients, mut pixel: impl FnMut(u32) -> [u8; 3]) -> Rgb<u8> {
    let mut channels = [ROUND; 3];
    for (offset, weight) in coefficients.weights.iter().enumerate() {
        let rgb = pixel(coefficients.first + offset as u32);
        for (acc, sample) in channels.iter_mut().zip(rgb) {
            *acc += i64::from(sample) * weight;
        }
    }
    Rgb(channels.map(|acc| (acc >> PRECISION).clamp(0, 255) as u8))
}

fn resize(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if width == 0 || height == 0 {
        return RgbImage::new(width, height);
    }
    // Pillow BICUBIC rescales and quantizes separately on each axis.
    let horizontal;
    let image = if width == image.width() {
        image
    } else {
        let coeffs = coefficients(image.width(), width);
        horizontal = RgbImage::from_fn(width, image.height(), |x, y| {
            resample(&coeffs[x as usize], |input| image.get_pixel(input, y).0)
        });
        &horizontal
    };
    if height == image.height() {
        return image.clone();
    }
    let coeffs = coefficients(image.height(), height);
    RgbImage::from_fn(width, height, |x, y| {
        resample(&coeffs[y as usize], |input| image.get_pixel(x, input).0)
    })
}

pub fn inputs(image: &RgbImage, size: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let (width, height) = image.dimensions();
    let side = size as u32;
    let side_f64 = f64::from(side);
    let (scaled_width, scaled_height) = if width > height {
        (
            side,
            ((f64::from(height) / f64::from(width) * side_f64).round_ties_even() as u32).max(1),
        )
    } else {
        (
            ((f64::from(width) / f64::from(height) * side_f64).round_ties_even() as u32).max(1),
            side,
        )
    };
    let left = (f64::from(side - scaled_width) / 2.0).round_ties_even() as u32;
    let top = (f64::from(side - scaled_height) / 2.0).round_ties_even() as u32;
    let resized = resize(image, scaled_width, scaled_height);
    let normalized = |fill: [u8; 3], mean: [f32; 3], std: [f32; 3]| {
        let mut pixels = vec![0f32; 3 * size * size];
        for channel in 0..3 {
            let normalize = |value| (f32::from(value) / 255.0 - mean[channel]) / std[channel];
            let plane = &mut pixels[channel * size * size..(channel + 1) * size * size];
            plane.fill(normalize(fill[channel]));
            for (x, y, rgb) in resized.enumerate_pixels() {
                plane[(top + y) as usize * size + (left + x) as usize] = normalize(rgb[channel]);
            }
        }
        Tensor::from_vec(pixels, (3, size, size), device)
    };
    Ok((
        normalized(
            [124, 116, 104],
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        )?,
        normalized([128; 3], [0.5; 3], [0.5; 3])?,
    ))
}

#[cfg(test)]
mod tests {
    use super::decode;

    fn make_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    fn make_full_box(kind: &[u8; 4], version: u8, payload: &[u8]) -> Vec<u8> {
        let mut body = vec![version, 0, 0, 0];
        body.extend_from_slice(payload);
        make_box(kind, &body)
    }

    fn minimal_avif(width: u32, height: u32, dimg_tiles: Option<u16>) -> Vec<u8> {
        let ftyp = make_box(b"ftyp", b"avif\0\0\0\0mif1avif");
        let mut ispe_payload = Vec::new();
        ispe_payload.extend_from_slice(&width.to_be_bytes());
        ispe_payload.extend_from_slice(&height.to_be_bytes());
        let ispe = make_full_box(b"ispe", 0, &ispe_payload);
        let ipco = make_box(b"ipco", &ispe);
        let iprp = make_box(b"iprp", &ipco);
        let mut meta_children = iprp;
        if let Some(tiles) = dimg_tiles {
            let mut dimg_payload = Vec::new();
            dimg_payload.extend_from_slice(&1u16.to_be_bytes());
            dimg_payload.extend_from_slice(&tiles.to_be_bytes());
            for i in 0..tiles {
                dimg_payload.extend_from_slice(&(i + 2).to_be_bytes());
            }
            let dimg = make_box(b"dimg", &dimg_payload);
            meta_children.extend_from_slice(&make_full_box(b"iref", 0, &dimg));
        }
        let meta = make_full_box(b"meta", 0, &meta_children);
        let mut avif = ftyp;
        avif.extend_from_slice(&meta);
        avif
    }

    #[test]
    fn avif_rejects_over_50mp_before_decode() {
        let avif = minimal_avif(10_000, 10_000, None);
        let err = decode(&avif).unwrap_err();
        assert!(err.to_string().contains("50 megapixels"));
    }

    #[test]
    fn avif_rejects_excessive_grid_tiles_before_decode() {
        let avif = minimal_avif(1024, 1024, Some(2000));
        let err = decode(&avif).unwrap_err();
        assert!(err.to_string().contains("AVIF grid exceeds"));
    }
}
