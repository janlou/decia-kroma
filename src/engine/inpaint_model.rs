// MI-GAN inpaint model (pure Rust, `rten`).
//
// The 8-bit model is embedded gzipped in the binary (assets/migan.onnx.gz, ~6.1 MB).
// On the first start it is unpacked next to the executable as
//   migan.onnx
// Later starts load that file directly, so the unpack cost is paid once.
//
// The model gets a uint8 RGB window [1,3,H,W] and a mask [1,1,H,W] where
//   255 = keep, 0 = fill
// and returns the reconstructed uint8 RGB window.

use flate2::read::GzDecoder;
use image::{Rgb, RgbImage, RgbaImage};
use rten::{Model, Value};
use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

static MODEL_GZ: &[u8] = include_bytes!("../../assets/migan.onnx.gz");

const MODEL_FILE: &str = "migan.onnx";
const MODEL_MIN_BYTES: u64 = 6_000_000;
/// Model input sizes must be a multiple of this (three stride-2 stages + stem).
const GRID: usize = 32;
/// Largest side of one model tile. The window is split into tiles of this size,
/// so the model never needs a resized input.
const TILE: usize = 512;
/// Overlap between neighbouring tiles. Only a tile's interior is stitched.
const OVERLAP: usize = 64;
/// Feather band at the interior edges, used to blend neighbouring tiles.
const FEATHER: usize = 64;
/// Holes smaller than this share of the image stay on the classic fill.
const MIN_HOLE_FRAC: f32 = 0.0015;

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
}

fn model_path() -> Option<PathBuf> {
    exe_dir().map(|d| d.join("assets").join(MODEL_FILE))
}

fn model_file_ok(path: &PathBuf) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() >= MODEL_MIN_BYTES)
        .unwrap_or(false)
}

/// Start-up check: make sure `migan.onnx` exists next to the executable.
/// Cheap when the file is already there.
pub fn ensure_model_ready() -> Result<(), String> {
    let path = match model_path() {
        Some(p) => p,
        None => return Err("Cannot find the executable folder".into()),
    };
    if model_file_ok(&path) {
        return Ok(());
    }
    let mut dec = GzDecoder::new(MODEL_GZ);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw)
        .map_err(|e| format!("Failed to decompress inpaint model: {e}"))?;
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&path, &raw) {
        Ok(()) => Ok(()),
        // Read-only install folder: keep going without the on-disk cache.
        Err(_) => Ok(()),
    }
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let path = model_path()?;
            let bytes = std::fs::read(path).ok()?;
            Model::load(bytes).ok()
        })
        .as_ref()
}

pub fn prewarm() {
    let _ = model();
}

/// True when the hole is big enough that the model gives a clearly better
/// fill than the classic patch synthesis.
pub fn should_use(hole: &[u8], w: u32, h: u32) -> bool {
    let n = (w as usize) * (h as usize);
    if n == 0 || hole.len() < n || w < 64 || h < 64 {
        return false;
    }
    let filled = hole[..n].iter().filter(|&&v| v != 0).count();
    filled as f32 >= n as f32 * MIN_HOLE_FRAC
}

/// Replace every non-zero mask pixel of `img` with the model output.
/// Returns false (and leaves `img` alone) when the model is missing or fails.
pub fn fill(img: &mut RgbaImage, hole: &[u8]) -> bool {
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    if iw < 32 || ih < 32 || hole.len() < iw * ih {
        return false;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (iw, ih, 0usize, 0usize);
    for y in 0..ih {
        for x in 0..iw {
            if hole[y * iw + x] != 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return false;
    }

    // Window = hole bbox plus context, rounded up to the model grid.
    let (bw, bh) = (x1 - x0, y1 - y0);
    let margin = (bw.max(bh) * 2).max(64);
    let wx0 = x0.saturating_sub(margin);
    let wy0 = y0.saturating_sub(margin);
    let wx1 = (x1 + margin).min(iw);
    let wy1 = (y1 + margin).min(ih);
    let (ww, wh) = (wx1 - wx0, wy1 - wy0);
    let cw = round_up(ww, GRID);
    let ch = round_up(wh, GRID);
    // The padded window is centred on the real one.
    let padx = (cw - ww) / 2;
    let pady = (ch - wh) / 2;

    // Crop with edge replication so the grid padding never adds black borders.
    let mut crop = RgbImage::new(cw as u32, ch as u32);
    for y in 0..ch {
        let sy = (wy0 + y).saturating_sub(pady).min(ih - 1);
        for x in 0..cw {
            let sx = (wx0 + x).saturating_sub(padx).min(iw - 1);
            let p = img.get_pixel(sx as u32, sy as u32).0;
            crop.put_pixel(x as u32, y as u32, Rgb([p[0], p[1], p[2]]));
        }
    }

    let mdl = match model() {
        Some(m) => m,
        None => return false,
    };
    let (img_id, mask_id) = match (mdl.node_id("image").ok(), mdl.node_id("mask").ok()) {
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    let out_id = match mdl.output_ids().first() {
        Some(&id) => id,
        None => return false,
    };

    // Native-resolution reconstruction. Each tile is at most TILE px, so the
    // model never sees a resized image. Only tile interiors are stitched, and
    // their overlap is feathered so tile borders do not show.
    let mut full = crop.clone();
    let mut acc = vec![0f32; 3 * cw * ch];
    let mut wsum = vec![0f32; cw * ch];

    for sy0 in tile_starts(ch) {
        for sx0 in tile_starts(cw) {
            let tw = (cw - sx0).min(TILE);
            let th = (ch - sy0).min(TILE);
            let ix0 = if sx0 == 0 { 0 } else { OVERLAP - FEATHER };
            let iy0 = if sy0 == 0 { 0 } else { OVERLAP - FEATHER };
            let ix1 = if sx0 + tw >= cw { tw } else { tw - OVERLAP + FEATHER };
            let iy1 = if sy0 + th >= ch { th } else { th - OVERLAP + FEATHER };

            // Check if this tile's interior actually contains any hole pixel before copying/allocating.
            let mut has_hole = false;
            'scan: for ty in iy0..iy1 {
                let wy = sy0 + ty;
                let gy = (wy0 as i32 + wy as i32 - pady as i32).clamp(0, ih as i32 - 1) as usize;
                for tx in ix0..ix1 {
                    let wx = sx0 + tx;
                    let gx = (wx0 as i32 + wx as i32 - padx as i32).clamp(0, iw as i32 - 1) as usize;
                    if hole[gy * iw + gx] != 0 {
                        has_hole = true;
                        break 'scan;
                    }
                }
            }
            if !has_hole {
                continue;
            }

            let mut t_img = RgbImage::new(tw as u32, th as u32);
            let mut t_mask = vec![255u8; tw * th];
            for ty in 0..th {
                let wy = sy0 + ty;
                let gy = (wy0 as i32 + wy as i32 - pady as i32).clamp(0, ih as i32 - 1) as usize;
                for tx in 0..tw {
                    let wx = sx0 + tx;
                    let gx = (wx0 as i32 + wx as i32 - padx as i32).clamp(0, iw as i32 - 1) as usize;
                    t_img.put_pixel(tx as u32, ty as u32, *crop.get_pixel(wx as u32, wy as u32));
                    if hole[gy * iw + gx] != 0 {
                        t_mask[ty * tw + tx] = 0;
                    }
                }
            }

            let mut rgb = vec![0u8; 3 * tw * th];
            for c in 0..3 {
                for y in 0..th {
                    for x in 0..tw {
                        rgb[c * tw * th + y * tw + x] = t_img.get_pixel(x as u32, y as u32).0[c];
                    }
                }
            }
            let img_val = match Value::from_shape([1usize, 3, th, tw], rgb) {
                Ok(v) => v.into(),
                Err(_) => return false,
            };
            let mask_val = match Value::from_shape([1usize, 1, th, tw], t_mask) {
                Ok(v) => v.into(),
                Err(_) => return false,
            };
            let mut outs = match mdl.run(vec![(img_id, img_val), (mask_id, mask_val)], &[out_id], None) {
                Ok(v) => v,
                Err(_) => return false,
            };
            let res = match outs.pop().and_then(|v| v.into_shape_vec::<u8, 4>().ok()) {
                Some((_, d)) if d.len() == 3 * tw * th => d,
                _ => return false,
            };

            let den = FEATHER as f32 + 0.5;
            for ty in iy0..iy1 {
                for tx in ix0..ix1 {
                    let wx = sx0 + tx;
                    let wy = sy0 + ty;
                    let dx = if wx == 0 || wx + 1 == cw {
                        usize::MAX
                    } else {
                        tx.saturating_sub(ix0).min(ix1 - 1 - tx)
                    };
                    let dy = if wy == 0 || wy + 1 == ch {
                        usize::MAX
                    } else {
                        ty.saturating_sub(iy0).min(iy1 - 1 - ty)
                    };
                    let wx_w = if dx == usize::MAX { 1.0 } else { ((dx as f32 + 0.5) / den).min(1.0) };
                    let wy_w = if dy == usize::MAX { 1.0 } else { ((dy as f32 + 0.5) / den).min(1.0) };
                    let w = wx_w * wy_w;
                    if w <= 0.0 {
                        continue;
                    }
                    let wi = wy * cw + wx;
                    let ti = ty * tw + tx;
                    acc[3 * wi] += res[ti] as f32 * w;
                    acc[3 * wi + 1] += res[tw * th + ti] as f32 * w;
                    acc[3 * wi + 2] += res[2 * tw * th + ti] as f32 * w;
                    wsum[wi] += w;
                }
            }
        }
    }

    for i in 0..cw * ch {
        if wsum[i] <= 0.0 {
            continue;
        }
        let inv = 1.0 / wsum[i];
        full.put_pixel(
            (i % cw) as u32,
            (i / cw) as u32,
            Rgb([
                (acc[3 * i] * inv).round().clamp(0.0, 255.0) as u8,
                (acc[3 * i + 1] * inv).round().clamp(0.0, 255.0) as u8,
                (acc[3 * i + 2] * inv).round().clamp(0.0, 255.0) as u8,
            ]),
        );
    }

    // Composite: only the masked pixels change.
    for y in 0..ch {
        let sy = (wy0 + y).saturating_sub(pady).min(ih - 1);
        for x in 0..cw {
            let sx = (wx0 + x).saturating_sub(padx).min(iw - 1);
            if hole[sy * iw + sx] == 0 {
                continue;
            }
            let o = full.get_pixel(x as u32, y as u32).0;
            let a = img.get_pixel(sx as u32, sy as u32).0[3];
            img.put_pixel(sx as u32, sy as u32, image::Rgba([o[0], o[1], o[2], a]));
        }
    }
    true
}

fn round_up(v: usize, step: usize) -> usize {
    ((v + step - 1) / step) * step
}

/// Starts of TILE-sized tiles covering `[0, len)`. Each start is grid aligned
/// so every tile is a valid model input size.
fn tile_starts(len: usize) -> Vec<usize> {
    if len <= TILE {
        return vec![0];
    }
    let step = TILE - 2 * OVERLAP;
    let mut starts = vec![0usize];
    let mut s = step;
    while s < len - TILE {
        starts.push(s);
        s += step;
    }
    let last = len - TILE;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}
