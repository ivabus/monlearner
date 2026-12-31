use anyhow::{Context, Result, anyhow, ensure};
use candle_core::{Device, Tensor};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Rgb, RgbImage, RgbaImage};
use std::{
    collections::{HashMap, VecDeque},
    io::Cursor,
};

pub const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_PIXELS: u64 = 50_000_000;
const MAX_AXIS: u32 = 32_768;
const PRECISION: u32 = 22;
const ROUND: i64 = 1 << (PRECISION - 1);

pub fn decode(bytes: &[u8]) -> Result<RgbImage> {
    ensure!(!bytes.is_empty(), "empty image file");
    ensure!(bytes.len() <= MAX_FILE_BYTES, "image file exceeds 64 MiB");
    if bytes.starts_with(b"\xff\x0a") || bytes.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n") {
        let decoder = jxl_oxide::integration::JxlDecoder::new(Cursor::new(bytes))
            .context("read JPEG XL header")?;
        return decode_standard(decoder, false);
    }
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    if reader.format() == Some(ImageFormat::Avif) || is_avif(bytes) {
        validate_avif_headers(bytes)?;
        let image = std::panic::catch_unwind(|| soundkit_avif::decode_avif(bytes, Some(8)))
            .map_err(|_| anyhow!("AVIF decoder panicked"))?
            .map_err(|error| anyhow!(error))?;
        check_size(image.width, image.height)?;
        let soundkit_avif::PixelBuffer::U8(data) = image.pixels else {
            return Err(anyhow!("expected 8-bit AVIF pixels"));
        };
        let rgba = RgbaImage::from_raw(image.width, image.height, data)
            .context("invalid AVIF pixel buffer")?;
        // soundkit applies the primary item's transforms in association order.
        return Ok(composite(DynamicImage::ImageRgba8(rgba)));
    }
    let jpeg = reader.format() == Some(ImageFormat::Jpeg);
    decode_standard(reader.into_decoder().context("read image header")?, jpeg)
}

const MAX_AVIF_GRID_TILES: u16 = 1024;
const MAX_AVIF_GRID_DEPTH: usize = 64;
const MAX_AVIF_GRID_EVALUATIONS: usize = 4096;

fn validate_avif_grids(grids: &HashMap<u32, Vec<u32>>) -> Result<()> {
    // Topologically visit derived items. Soundkit recursively decodes their tiles,
    // so even an acyclic chain must be bounded to avoid a stack overflow.
    let mut incoming: HashMap<_, usize> = grids.keys().map(|&id| (id, 0)).collect();
    for tile in grids.values().flatten() {
        if let Some(count) = incoming.get_mut(tile) {
            *count += 1;
        }
    }
    let mut ready: VecDeque<_> = incoming
        .iter()
        .filter_map(|(&id, &count)| (count == 0).then_some((id, 1)))
        .collect();
    // A shared grid is decoded once per incoming path, including duplicate edges.
    let mut paths = HashMap::<u32, usize>::new();
    let mut evaluations = 0;
    let mut visited = 0;
    while let Some((id, depth)) = ready.pop_front() {
        ensure!(depth <= MAX_AVIF_GRID_DEPTH, "AVIF grid nesting too deep");
        visited += 1;
        let multiplicity = paths.get(&id).copied().unwrap_or(1);
        for tile in &grids[&id] {
            evaluations += multiplicity;
            ensure!(
                evaluations <= MAX_AVIF_GRID_EVALUATIONS,
                "too many AVIF grid tile evaluations"
            );
            if let Some(count) = incoming.get_mut(tile) {
                *paths.entry(*tile).or_default() += multiplicity;
                *count -= 1;
                if *count == 0 {
                    ready.push_back((*tile, depth + 1));
                }
            }
        }
    }
    ensure!(visited == grids.len(), "cyclic AVIF dimg references");
    Ok(())
}

fn is_avif(bytes: &[u8]) -> bool {
    if bytes.get(4..8) != Some(b"ftyp") {
        return false;
    }
    let Ok((_, body, _)) = isobmff_box(bytes) else {
        return false;
    };
    match body.get(..4) {
        Some(b"avif" | b"avis") => true,
        Some(b"mif1" | b"msf1") => body.get(8..).is_some_and(|brands| {
            brands
                .as_chunks::<4>()
                .0
                .iter()
                .any(|brand| matches!(brand, b"avif" | b"avis"))
        }),
        _ => false,
    }
}

fn isobmff_box(data: &[u8]) -> Result<([u8; 4], &[u8], &[u8])> {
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
    Ok((kind, &data[header..total], &data[total..]))
}

fn walk_isobmff_boxes<'a>(
    mut data: &'a [u8],
    mut visit: impl FnMut([u8; 4], &'a [u8]) -> Result<()>,
) -> Result<()> {
    while !data.is_empty() {
        let (kind, body, rest) = isobmff_box(data)?;
        visit(kind, body)?;
        data = rest;
    }
    Ok(())
}

fn validate_avif_headers(bytes: &[u8]) -> Result<()> {
    let mut found_ispe = false;
    walk_isobmff_boxes(bytes, |kind, body| {
        if &kind != b"meta" {
            return Ok(());
        }
        ensure!(body.len() >= 4, "truncated AVIF meta box");
        let mut grids = HashMap::<u32, Vec<u32>>::new();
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
                        let item_id = |bytes: &[u8]| match id_size {
                            2 => u32::from(u16::from_be_bytes(bytes.try_into().unwrap())),
                            _ => u32::from_be_bytes(bytes.try_into().unwrap()),
                        };
                        let tiles = grids.entry(item_id(&ref_body[..id_size])).or_default();
                        let count = u16::from_be_bytes([ref_body[id_size], ref_body[id_size + 1]]);
                        ensure!(
                            tiles.len() + usize::from(count) <= usize::from(MAX_AVIF_GRID_TILES),
                            "AVIF grid exceeds {MAX_AVIF_GRID_TILES} tiles"
                        );
                        let expected = id_size + 2 + usize::from(count) * id_size;
                        ensure!(ref_body.len() >= expected, "truncated AVIF dimg entries");
                        tiles.extend(
                            ref_body[id_size + 2..expected]
                                .chunks_exact(id_size)
                                .map(item_id),
                        );
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        validate_avif_grids(&grids)
    })?;
    ensure!(found_ispe, "AVIF is missing image spatial extents (ispe)");
    Ok(())
}

fn check_size(width: u32, height: u32) -> Result<()> {
    ensure!(
        (1..=MAX_AXIS).contains(&width) && (1..=MAX_AXIS).contains(&height),
        "image dimensions must be between 1 and {MAX_AXIS} pixels per axis"
    );
    ensure!(
        u64::from(width) * u64::from(height) <= MAX_PIXELS,
        "image exceeds 50 megapixels"
    );
    Ok(())
}

fn xmp_orientation(xmp: &[u8]) -> Option<Orientation> {
    const TAG: &[u8] = b"tiff:Orientation";
    xmp.windows(TAG.len())
        .enumerate()
        .find_map(|(offset, window)| {
            if window != TAG {
                return None;
            }
            let digit = match &xmp[offset + TAG.len()..] {
                [b'=', b'"', digit, ..] | [b'>', digit, ..] => *digit,
                _ => return None,
            };
            Orientation::from_exif(digit.checked_sub(b'0')?)
        })
}

fn decode_standard(mut decoder: impl ImageDecoder, jpeg: bool) -> Result<RgbImage> {
    let (width, height) = decoder.dimensions();
    check_size(width, height)?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(512 * 1024 * 1024);
    decoder.set_limits(limits)?;
    let orientation = if jpeg {
        // orientation() collapses a missing tag and explicit EXIF 1 into the same value.
        decoder
            .exif_metadata()
            .ok()
            .flatten()
            .as_deref()
            .and_then(Orientation::from_exif_chunk)
            .or_else(|| {
                decoder
                    .xmp_metadata()
                    .ok()
                    .flatten()
                    .as_deref()
                    .and_then(xmp_orientation)
            })
    } else {
        decoder.orientation().ok()
    }
    .unwrap_or(Orientation::NoTransforms);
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

pub fn content_box(width: u32, height: u32, side: usize) -> Option<[f64; 4]> {
    let min_dim = u64::from(width.min(height));
    let max_dim = u64::from(width.max(height));
    if max_dim == 0 || min_dim * (side as u64) < max_dim {
        return None;
    }
    let side_f64 = side as f64;
    let scaled_width = (f64::from(width) / max_dim as f64 * side_f64).round_ties_even();
    let scaled_height = (f64::from(height) / max_dim as f64 * side_f64).round_ties_even();
    let left = ((side_f64 - scaled_width) / 2.0).round_ties_even();
    let top = ((side_f64 - scaled_height) / 2.0).round_ties_even();
    let x0 = left / side_f64;
    let y0 = top / side_f64;
    let x1 = (left + scaled_width) / side_f64;
    let y1 = (top + scaled_height) / side_f64;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([x0, y0, x1, y1])
}

pub fn shift_chw(tensor: &Tensor, dy: isize, dx: isize) -> Result<Tensor> {
    if dy == 0 && dx == 0 {
        return Ok(tensor.clone());
    }
    let (channels, height, width) = tensor.dims3()?;
    let data = tensor.flatten_all()?.to_vec1::<f32>()?;
    let mut out = vec![0f32; channels * height * width];
    let h_max = height as isize - 1;
    let w_max = width as isize - 1;
    for c in 0..channels {
        let base = c * height * width;
        for y in 0..height {
            let sy = (y as isize + dy).clamp(0, h_max) as usize;
            let dst_row = base + y * width;
            let src_row = base + sy * width;
            for x in 0..width {
                let sx = (x as isize + dx).clamp(0, w_max) as usize;
                out[dst_row + x] = data[src_row + sx];
            }
        }
    }
    Ok(Tensor::from_vec(out, (channels, height, width), tensor.device())?)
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
    use super::{MAX_AVIF_GRID_DEPTH, MAX_AXIS, check_size, decode, validate_avif_headers};

    #[test]
    fn checks_axis_and_pixel_limits_independently() {
        for (width, height) in [(1, MAX_AXIS), (MAX_AXIS, 1), (10_000, 5_000)] {
            assert!(check_size(width, height).is_ok());
        }
        for (width, height) in [
            (0, 1),
            (1, 0),
            (1, MAX_AXIS + 1),
            (MAX_AXIS + 1, 1),
            (10_000, 5_001),
        ] {
            assert!(check_size(width, height).is_err());
        }
        let avif = minimal_avif(1, MAX_AXIS + 1, &[]);
        assert!(decode(&avif).unwrap_err().to_string().contains("per axis"));
    }

    #[test]
    fn jpeg_uses_xmp_only_without_exif_orientation() {
        fn jpeg(xmp: &str, exif: Option<&str>) -> Vec<u8> {
            let mut image = Vec::new();
            image::codecs::jpeg::JpegEncoder::new(&mut image)
                .encode(&[128; 24], 4, 2, image::ExtendedColorType::Rgb8)
                .unwrap();
            let mut app1 = |payload: &[u8]| {
                let length = ((payload.len() + 2) as u16).to_be_bytes();
                image.splice(2..2, [b"\xff\xe1".as_slice(), &length, payload].concat());
            };
            app1(format!("http://ns.adobe.com/xap/1.0/\0{xmp}").as_bytes());
            if let Some(tiff) = exif {
                app1(&[b"Exif\0\0".as_slice(), &hex::decode(tiff).unwrap()].concat());
            }
            image
        }
        let attribute = r#"<rdf:Description tiff:Orientation="6"/>"#;
        let element = "<tiff:Orientation>8</tiff:Orientation>";
        let no_tag = "49492a0008000000000000000000";
        let normal = "49492a0008000000010012010300010000000100000000000000";
        assert_eq!(decode(&jpeg(attribute, None)).unwrap().dimensions(), (2, 4));
        assert_eq!(
            decode(&jpeg(element, Some(no_tag))).unwrap().dimensions(),
            (2, 4)
        );
        assert_eq!(
            decode(&jpeg(attribute, Some(normal))).unwrap().dimensions(),
            (4, 2)
        );
        assert_eq!(
            decode(&jpeg("tiff:Orientation>9", None))
                .unwrap()
                .dimensions(),
            (4, 2)
        );
    }

    #[test]
    fn avif_compatible_brands_are_scoped_to_ftyp() {
        for (major, compatible) in [(b"mif1", b"avif"), (b"msf1", b"avis")] {
            let mut bytes = minimal_avif(MAX_AXIS + 1, 1, &[]);
            bytes[8..12].copy_from_slice(major);
            bytes[20..24].copy_from_slice(compatible);
            assert!(decode(&bytes).unwrap_err().to_string().contains("per axis"));
            bytes[20..24].copy_from_slice(b"heic");
            bytes.extend_from_slice(compatible);
            assert!(!super::is_avif(&bytes));
        }
    }

    #[test]
    fn avif_limits_cumulative_grid_evaluations() {
        let refs: Vec<_> = (1..=16)
            .flat_map(|id| grid_refs(0, id, &[id + 1, id + 1]))
            .collect();
        let err = decode(&minimal_avif(4, 2, &refs)).unwrap_err();
        assert!(err.to_string().contains("tile evaluations"));
    }

    #[test]
    fn avif_applies_primary_orientation_once() {
        // 4x2 AVIF with a white left half, black right half and a 90° CW irot.
        let mut bytes = hex::decode(concat!(
            "00000020667479706176696600000000617669666d6966316d6961664d413142000000f56d657461",
            "000000000000002168646c7200000000000000007069637400000000000000000000000000000000",
            "0e7069746d0000000000010000001e696c6f6300000000440000010001000000010000011d000000",
            "280000002869696e660000000000010000001a696e6665020000000001000061763031436f6c6f72",
            "000000007469707270000000546970636f0000001469737065000000000000000400000002000000",
            "107069786900000000030808080000000c6176314381000c0000000013636f6c726e636c78000100",
            "0d0006800000000969726f74030000001869706d6100000000000000010001050102830485000000",
            "306d64617412000a0818043b4404341a10321a14c78786650208209e55400000f66f6341c2dccd30",
            "b035accc9d"
        ))
        .unwrap();
        let rotated = decode(&bytes).unwrap();
        assert_eq!(rotated.dimensions(), (2, 4));
        assert!(rotated[(0, 0)][0] > rotated[(0, 3)][0]);
        bytes[8..12].copy_from_slice(b"mif1");
        assert_eq!(decode(&bytes).unwrap(), rotated);
        bytes[248..253].copy_from_slice(b"imir\x01");
        let mirrored = decode(&bytes).unwrap();
        assert_eq!(mirrored.dimensions(), (4, 2));
        assert!(mirrored[(0, 0)][0] < mirrored[(3, 0)][0]);
    }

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

    fn minimal_avif(width: u32, height: u32, extra: &[u8]) -> Vec<u8> {
        let ftyp = make_box(b"ftyp", b"avif\0\0\0\0mif1avif");
        let mut ispe_payload = Vec::new();
        ispe_payload.extend_from_slice(&width.to_be_bytes());
        ispe_payload.extend_from_slice(&height.to_be_bytes());
        let ispe = make_full_box(b"ispe", 0, &ispe_payload);
        let ipco = make_box(b"ipco", &ispe);
        let iprp = make_box(b"iprp", &ipco);
        let mut meta_children = iprp;
        meta_children.extend_from_slice(extra);
        let meta = make_full_box(b"meta", 0, &meta_children);
        let mut avif = ftyp;
        avif.extend_from_slice(&meta);
        avif
    }

    fn grid_refs(version: u8, from: u32, tiles: &[u32]) -> Vec<u8> {
        let start = if version == 0 { 2 } else { 0 };
        let mut payload = from.to_be_bytes()[start..].to_vec();
        payload.extend_from_slice(&(tiles.len() as u16).to_be_bytes());
        for tile in tiles {
            payload.extend_from_slice(&tile.to_be_bytes()[start..]);
        }
        make_full_box(b"iref", version, &make_box(b"dimg", &payload))
    }

    #[test]
    fn avif_checks_grid_graph_before_decode() {
        for refs in [
            grid_refs(0, 1, &[1]),
            [grid_refs(1, 1, &[2, 70_000]), grid_refs(1, 70_000, &[1])].concat(),
        ] {
            let err = decode(&minimal_avif(4, 2, &refs)).unwrap_err();
            assert!(err.to_string().contains("cyclic AVIF dimg"));
        }
        let shared = [grid_refs(0, 1, &[2, 3]), grid_refs(0, 2, &[3])].concat();
        validate_avif_headers(&minimal_avif(4, 2, &shared)).unwrap();
        let chain: Vec<_> = (1..=MAX_AVIF_GRID_DEPTH as u32 + 1)
            .flat_map(|id| grid_refs(0, id, &[id + 1]))
            .collect();
        let err = decode(&minimal_avif(4, 2, &chain)).unwrap_err();
        assert!(err.to_string().contains("nesting too deep"));
    }

    #[test]
    fn avif_mismatched_tile_panic_becomes_decode_error() {
        // Grid 1 pairs a 4x2 AV1 tile with a 1x1 crop of the same tile.
        // Soundkit 0.14 copies the second tile using the first tile's stride.
        let mut info = vec![0, 3];
        info.extend(make_full_box(b"infe", 2, b"\0\x01\0\0grid\0"));
        info.extend(make_full_box(b"infe", 2, b"\0\x02\0\0grid\0"));
        info.extend(make_full_box(b"infe", 2, b"\0\x03\0\0av01\0"));
        let locations = hex::decode(concat!(
            "44000003",
            "00010001000000010000000000000008",
            "00020001000000010000000800000008",
            "00030001000000010000001000000028"
        ))
        .unwrap();
        let data = hex::decode(concat!(
            "0000000100080002",
            "0000000000010001",
            "12000a0818043b4404341a10321a14c78786650208209e55400000f66f6341c2dccd30b035accc9d"
        ))
        .unwrap();
        let meta = [
            make_full_box(b"pitm", 0, &[0, 1]),
            make_full_box(b"iinf", 0, &info),
            make_full_box(b"iloc", 1, &locations),
            make_box(b"idat", &data),
            grid_refs(0, 1, &[3, 2]),
            grid_refs(0, 2, &[3]),
        ]
        .concat();
        let err = decode(&minimal_avif(8, 2, &meta)).unwrap_err();
        assert_eq!(err.to_string(), "AVIF decoder panicked");
    }

    #[test]
    fn avif_rejects_over_50mp_before_decode() {
        let avif = minimal_avif(10_000, 10_000, &[]);
        let err = decode(&avif).unwrap_err();
        assert!(err.to_string().contains("50 megapixels"));
    }

    #[test]
    fn avif_rejects_excessive_grid_tiles_before_decode() {
        let avif = minimal_avif(1024, 1024, &grid_refs(0, 1, &[2; 2000]));
        let err = decode(&avif).unwrap_err();
        assert!(err.to_string().contains("AVIF grid exceeds"));
    }
}
