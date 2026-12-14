// Embedded subject segmentation model.
//
// The 5-bit weights (assets/birefnet_v2.gz, ~21.8 MB) are embedded
// in the binary. On the first start the tool unpacks them to a standard int8 ONNX
// model and writes it next to the executable as
//   birefnet_v2.onnx
// Later starts find that file and load it directly, so the unpack cost is paid once.
// Inference runs with the `rten` crate (pure Rust, no DLL).

use flate2::read::GzDecoder;
use image::{imageops::FilterType, GrayImage, Luma, RgbaImage};
use rten::{Model, Value};
use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

static INT5_GZ: &[u8] = include_bytes!("../../assets/birefnet_v2.gz");

const MODEL_FILE: &str = "birefnet_v2.onnx";
const MODEL_MIN_BYTES: u64 = 20_000_000;
const SIZE: usize = 1024;

pub struct SegmentResult {
    pub mask: GrayImage,
    pub bbox: [u32; 4], // [x, y, w, h]
    pub coverage_pct: u8,
}

static MODEL: OnceLock<Result<Model, String>> = OnceLock::new();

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

/// Start-up check: make sure the int8 model exists next to the executable.
/// Cheap when the file is already there.
pub fn ensure_model_ready() -> Result<(), String> {
    let path = match model_path() {
        Some(p) => p,
        None => return Err("Cannot find the executable folder".into()),
    };
    if model_file_ok(&path) {
        return Ok(());
    }
    let bytes = unpack_int5()?;
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&path, &bytes) {
        Ok(()) => Ok(()),
        // Read-only install folder: keep going without the on-disk cache.
        Err(_) => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// BFN5 container -> int8 ONNX model bytes
// ---------------------------------------------------------------------------

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn u8(&mut self) -> Result<u8, String> {
        if self.p >= self.b.len() {
            return Err("Unexpected end of model container".into());
        }
        let v = self.b[self.p];
        self.p += 1;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        if self.p + 4 > self.b.len() {
            return Err("Unexpected end of model container".into());
        }
        let v = u32::from_le_bytes([
            self.b[self.p],
            self.b[self.p + 1],
            self.b[self.p + 2],
            self.b[self.p + 3],
        ]);
        self.p += 4;
        Ok(v)
    }
    fn u64(&mut self) -> Result<u64, String> {
        if self.p + 8 > self.b.len() {
            return Err("Unexpected end of model container".into());
        }
        let mut a = [0u8; 8];
        a.copy_from_slice(&self.b[self.p..self.p + 8]);
        self.p += 8;
        Ok(u64::from_le_bytes(a))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err("Unexpected end of model container".into());
        }
        let v = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(v)
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn put_tag(out: &mut Vec<u8>, field: u32, wire: u8) {
    put_varint(out, ((field as u64) << 3) | wire as u64);
}

fn put_bytes_field(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    put_tag(out, field, 2);
    put_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// Build a TensorProto message.
fn tensor_proto(dims: &[u64], dtype: u64, name: &str, data: &[u8]) -> Vec<u8> {
    let mut t = Vec::with_capacity(data.len() + 64);
    for d in dims {
        put_tag(&mut t, 1, 0);
        put_varint(&mut t, *d);
    }
    put_tag(&mut t, 2, 0);
    put_varint(&mut t, dtype);
    put_bytes_field(&mut t, 8, name.as_bytes());
    put_bytes_field(&mut t, 9, data);
    t
}

/// Read one protobuf varint from a slice at `pos`. Returns (value, new_pos).
fn read_varint(b: &[u8], mut p: usize) -> Result<(u64, usize), String> {
    let mut v: u64 = 0;
    let mut shift = 0u32;
    loop {
        if p >= b.len() {
            return Err("Bad protobuf model".into());
        }
        let byte = b[p];
        v |= ((byte & 0x7F) as u64) << shift;
        p += 1;
        if byte < 0x80 {
            return Ok((v, p));
        }
        shift += 7;
        if shift > 63 {
            return Err("Bad protobuf model".into());
        }
    }
}

/// Append initializers into the serialized ModelProto held in `graph_blob`
/// (its GraphProto message ends up with the tensors added, which protobuf allows).
fn rebuild_model(graph_blob: &[u8], initializers: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    // Locate ModelProto field 7 (graph) and copy every other field verbatim.
    let mut p = 0usize;
    let mut kept: Vec<u8> = Vec::with_capacity(graph_blob.len());
    let mut graph: Option<&[u8]> = None;
    while p < graph_blob.len() {
        let start = p;
        let (key, np) = read_varint(graph_blob, p)?;
        p = np;
        let field = (key >> 3) as u32;
        let wire = (key & 7) as u8;
        match wire {
            0 => {
                let (_, np) = read_varint(graph_blob, p)?;
                p = np;
            }
            1 => p += 8,
            2 => {
                let (len, np) = read_varint(graph_blob, p)?;
                p = np;
                if field == 7 {
                    if p + len as usize > graph_blob.len() {
                        return Err("Bad protobuf model".into());
                    }
                    graph = Some(&graph_blob[p..p + len as usize]);
                }
                p += len as usize;
            }
            5 => p += 4,
            _ => return Err("Bad protobuf model".into()),
        }
        if p > graph_blob.len() {
            return Err("Bad protobuf model".into());
        }
        if field != 7 {
            kept.extend_from_slice(&graph_blob[start..p]);
        }
    }
    let graph = graph.ok_or("Model has no graph")?;

    let mut new_graph = Vec::with_capacity(graph.len() + 1_000_000);
    new_graph.extend_from_slice(graph);
    for init in initializers {
        put_bytes_field(&mut new_graph, 5, init);
    }

    let mut out = kept;
    put_bytes_field(&mut out, 7, &new_graph);
    Ok(out)
}

fn unpack_bits(packed: &[u8], count: usize) -> Vec<u8> {
    // LSB-first 5-bit packing: value i bits start at bit i*5.
    let mut vals = vec![0u8; count];
    for (i, v) in vals.iter_mut().enumerate() {
        let mut q = 0u8;
        let bit0 = i * 5;
        for b in 0..5 {
            let bit = bit0 + b;
            let set = (packed[bit >> 3] >> (bit & 7)) & 1;
            q |= set << b;
        }
        *v = q;
    }
    vals
}

fn unpack_int5() -> Result<Vec<u8>, String> {
    let mut dec = GzDecoder::new(INT5_GZ);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw)
        .map_err(|e| format!("Failed to decompress int5 model: {e}"))?;

    if raw.len() < 12 || &raw[..4] != b"BFN5" {
        return Err("Invalid BFN5 model header".into());
    }
    let mut c = Cur { b: &raw, p: 4 };
    let version = c.u32()?;
    if version != 1 {
        return Err(format!("Unsupported BFN5 version {version}"));
    }
    let graph_len = c.u32()? as usize;
    let graph_blob = c.take(graph_len)?.to_vec();
    let count = c.u32()? as usize;

    let mut inits: Vec<Vec<u8>> = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = c.u8()?;
        let name_len = c.u32()? as usize;
        let ndim = c.u32()? as usize;
        let name = String::from_utf8(c.take(name_len)?.to_vec())
            .map_err(|_| "Bad tensor name".to_string())?;
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            dims.push(c.u64()?);
        }

        if kind == 0 {
            let dtype = c.u8()?;
            let nbytes = c.u32()? as usize;
            let data = c.take(nbytes)?;
            let onnx_type = match dtype {
                1 => 1, // f32
                2 => 3, // int8
                3 => 7, // int64
                other => return Err(format!("Unknown tensor dtype {other}")),
            };
            inits.push(tensor_proto(&dims, onnx_type, &name, data));
        } else if kind == 1 {
            let nscales = c.u32()? as usize;
            let scale_bytes = c.take(nscales * 4)?;
            let scales: Vec<f32> = scale_bytes
                .chunks_exact(4)
                .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                .collect();
            let packed_len = c.u32()? as usize;
            let packed = c.take(packed_len)?;

            let total: usize = dims.iter().map(|&d| d as usize).product();
            let row_len: usize = if dims.len() > 1 {
                dims[1..].iter().map(|&d| d as usize).product()
            } else {
                total
            };
            let q = unpack_bits(packed, total);
            let mut w = vec![0i8; total];
            for i in 0..total {
                let oc = if row_len > 0 { i / row_len } else { 0 };
                let scale = scales.get(oc).copied().unwrap_or(1.0);
                let v = (q[i] as i32 - 16) as f32 * scale;
                w[i] = v.round().clamp(-128.0, 127.0) as i8;
            }
            let bytes: Vec<u8> = w.iter().map(|&v| v as u8).collect();
            inits.push(tensor_proto(&dims, 3, &name, &bytes));
        } else {
            return Err(format!("Unknown tensor kind {kind}"));
        }
    }

    rebuild_model(&graph_blob, &inits)
}

fn load_model() -> Result<&'static Model, String> {
    let res = MODEL.get_or_init(|| {
        let path = model_path().ok_or("Cannot find the executable folder")?;
        let bytes = if model_file_ok(&path) {
            std::fs::read(&path).map_err(|e| format!("Failed to read {MODEL_FILE}: {e}"))?
        } else {
            let packed = unpack_int5()?;
            let _ = std::fs::write(&path, &packed);
            packed
        };
        Model::load(bytes).map_err(|e| format!("Failed to load subject model: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

/// Runs the embedded subject int8 model with `rten` (pure Rust) and
/// produces a foreground alpha mask, tight bounding box, and coverage %.
pub fn prewarm() {
    let _ = load_model();
}

pub fn segment_subject(img: &RgbaImage) -> Result<SegmentResult, String> {
    let model = load_model()?;
    let (orig_w, orig_h) = img.dimensions();

    let resized = image::imageops::resize(img, SIZE as u32, SIZE as u32, FilterType::Triangle);
    let plane = SIZE * SIZE;
    let mut input_data = vec![0.0f32; 3 * plane];
    for (x, y, px) in resized.enumerate_pixels() {
        let idx = y as usize * SIZE + x as usize;
        for c in 0..3 {
            input_data[c * plane + idx] = px.0[c] as f32 / 255.0;
        }
    }

    let input = Value::from_shape([1usize, 3, SIZE, SIZE], input_data)
        .map_err(|e| format!("Bad model input: {e}"))?;
    let out = model
        .run_one(input.as_view().into(), None)
        .map_err(|e| format!("Subject model inference failed: {e}"))?;
    let (_shape, pred) = out
        .into_shape_vec::<f32, 4>()
        .map_err(|e| format!("Bad model output: {e}"))?;
    if pred.len() < plane {
        return Err("Subject model output is too small".into());
    }

    // The model ends with Sigmoid, so values are already in [0, 1].
    let mut small_mask = GrayImage::new(SIZE as u32, SIZE as u32);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let v = pred[y * SIZE + x].clamp(0.0, 1.0);
            small_mask.put_pixel(x as u32, y as u32, Luma([(v * 255.0).round() as u8]));
        }
    }

    let mut mask = if orig_w as usize == SIZE && orig_h as usize == SIZE {
        small_mask
    } else {
        image::imageops::resize(&small_mask, orig_w, orig_h, FilterType::Triangle)
    };

    guided_refine_mask(img, &mut mask, 5, 0.015);

    let mut min_x = orig_w;
    let mut min_y = orig_h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut fg_count = 0u64;

    for (x, y, p) in mask.enumerate_pixels() {
        if p.0[0] >= 128 {
            fg_count += 1;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }

    let total = (orig_w as u64 * orig_h as u64).max(1);
    let coverage_pct = ((fg_count as f64 / total as f64) * 100.0).round() as u8;
    let bbox = if fg_count > 0 {
        [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]
    } else {
        [0, 0, 0, 0]
    };

    Ok(SegmentResult {
        mask,
        bbox,
        coverage_pct,
    })
}
/// Fast O(N) Box-Filter helper for Guided Image Filtering.
fn box_filter_f32(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut horiz = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];

    // Horizontal pass with sliding window
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for x in 0..=r.min(w - 1) {
            sum += src[row + x];
            cnt += 1;
        }
        for x in 0..w {
            horiz[row + x] = sum / cnt as f32;
            let add_x = x + r + 1;
            if add_x < w {
                sum += src[row + add_x];
                cnt += 1;
            }
            if x >= r {
                sum -= src[row + x - r];
                cnt -= 1;
            }
        }
    }

    // Vertical pass with sliding window
    for x in 0..w {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for y in 0..=r.min(h - 1) {
            sum += horiz[y * w + x];
            cnt += 1;
        }
        for y in 0..h {
            dst[y * w + x] = sum / cnt as f32;
            let add_y = y + r + 1;
            if add_y < h {
                sum += horiz[add_y * w + x];
                cnt += 1;
            }
            if y >= r {
                sum -= horiz[(y - r) * w + x];
                cnt -= 1;
            }
        }
    }
    dst
}

/// Zero-leak RGB Guided Filter: snaps ISNet's soft 320x320 mask edges onto exact
/// full-resolution image boundaries without ever bleeding into surrounding objects.
fn guided_refine_mask(img: &RgbaImage, mask: &mut GrayImage, radius: usize, eps: f32) {
    let (wu, hu) = img.dimensions();
    let w = wu as usize;
    let h = hu as usize;
    if w < 16 || h < 16 {
        return;
    }
    let len = w * h;

    // Use luminance of RGB image as fast single-channel guide in [0, 1]
    let mut guide = Vec::with_capacity(len);
    let mut p = Vec::with_capacity(len);
    for (px, mp) in img.pixels().zip(mask.pixels()) {
        let l = (0.299 * px.0[0] as f32 + 0.587 * px.0[1] as f32 + 0.114 * px.0[2] as f32) / 255.0;
        guide.push(l);
        p.push(mp.0[0] as f32 / 255.0);
    }

    let mean_i = box_filter_f32(&guide, w, h, radius);
    let mean_p = box_filter_f32(&p, w, h, radius);

    let ii: Vec<f32> = guide.iter().map(|&v| v * v).collect();
    let ip: Vec<f32> = guide.iter().zip(p.iter()).map(|(&a, &b)| a * b).collect();
    let mean_ii = box_filter_f32(&ii, w, h, radius);
    let mean_ip = box_filter_f32(&ip, w, h, radius);

    let mut a = vec![0.0f32; len];
    let mut b = vec![0.0f32; len];
    for idx in 0..len {
        let var_i = (mean_ii[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = mean_ip[idx] - mean_i[idx] * mean_p[idx];
        a[idx] = cov_ip / (var_i + eps);
        b[idx] = mean_p[idx] - a[idx] * mean_i[idx];
    }

    let mean_a = box_filter_f32(&a, w, h, radius);
    let mean_b = box_filter_f32(&b, w, h, radius);

    let raw_u8: Vec<u8> = mask.pixels().map(|px| px.0[0]).collect();

    // Apply guided alpha strictly within the narrow transition band of the raw ISNet mask
    for (idx, mp) in mask.pixels_mut().enumerate() {
        let orig_a = p[idx];
        // Never leak into confident background (orig_a < 0.04) or weaken deep interior (orig_a > 0.94)
        if orig_a < 0.04 || orig_a > 0.94 {
            continue;
        }
        let q = (mean_a[idx] * guide[idx] + mean_b[idx]).clamp(0.0, 1.0);
        // Gentle S-curve contrast boost to crisp up edges
        let mut sharp = ((q - 0.5) * 1.4 + 0.5).clamp(0.0, 1.0);
        // Prevent negative-cov guided filter sign flips from turning low-confidence mist/fog (orig_a < 0.45)
        // into solid 255 islands!
        if orig_a < 0.45 {
            sharp = sharp.min((orig_a * 1.55).clamp(0.0, 0.72));
        }
        mp.0[0] = (sharp * 255.0).round() as u8;
    }

    // Bounded local FG-vs-BG KNN matting pass: recovers wispy thin hairs / fur / limb tips
    // within max_dist pixels of mask>=96 strictly when pixels are connected and dramatically
    // closer to confident raw foreground than to surrounding local background.
    recover_thin_boundary_strands(img, mask, &raw_u8);
}

/// Strictly distance-bounded connected matte expansion for crisp thin strands (zero fog/dust blobs).
fn recover_thin_boundary_strands(img: &RgbaImage, mask: &mut GrayImage, raw_model: &[u8]) {
    let (wu, hu) = img.dimensions();
    let w = wu as i32;
    let h = hu as i32;
    if w < 32 || h < 32 {
        return;
    }
    let len = (w * h) as usize;
    let orig: Vec<u8> = mask.pixels().map(|p| p.0[0]).collect();
    let rgb: Vec<[f32; 3]> = img
        .pixels()
        .map(|p| [p.0[0] as f32, p.0[1] as f32, p.0[2] as f32])
        .collect();

    let max_dist: u8 = ((w.max(h) / 44).clamp(14, 28)) as u8;
    let mut dist = vec![u8::MAX; len];
    let mut queue: std::collections::VecDeque<(i32, i32, [f32; 3])> =
        std::collections::VecDeque::new();

    // Seed ONLY from confident solid foreground rim pixels (orig >= 170 AND raw >= 170) whose own
    // color matches nearby solid core FG (raw >= 190). Never seed inside translucent fog/mist (< 170).
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = (y * w + x) as usize;
            if orig[idx] >= 170 && raw_model[idx] >= 170 {
                dist[idx] = 0;
                let on_edge = orig[(y * w + x - 1) as usize] < 170
                    || orig[(y * w + x + 1) as usize] < 170
                    || orig[((y - 1) * w + x) as usize] < 170
                    || orig[((y + 1) * w + x) as usize] < 170;
                if on_edge {
                    let mut best_fg: Option<[f32; 3]> = None;
                    let mut best_d2 = i32::MAX;
                    for oy in -8i32..=8 {
                        let yy = y + oy;
                        if yy < 0 || yy >= h {
                            continue;
                        }
                        for ox in -8i32..=8 {
                            let xx = x + ox;
                            if xx < 0 || xx >= w {
                                continue;
                            }
                            let s_idx = (yy * w + xx) as usize;
                            if raw_model[s_idx] >= 190 {
                                let d2 = ox * ox + oy * oy;
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_fg = Some(rgb[s_idx]);
                                }
                            }
                        }
                    }
                    if let Some(fg_rgb) = best_fg {
                        let sc = rgb[idx];
                        let seed_diff = ((sc[0] - fg_rgb[0]).powi(2)
                            + (sc[1] - fg_rgb[1]).powi(2)
                            + (sc[2] - fg_rgb[2]).powi(2))
                        .sqrt();
                        if seed_diff <= 55.0 {
                            queue.push_back((x, y, fg_rgb));
                        }
                    }
                }
            }
        }
    }

    let mut bg_dists = Vec::with_capacity(48);
    let mut updates: Vec<(usize, u8)> = Vec::new();

    while let Some((cx, cy, fg_rgb)) = queue.pop_front() {
        let cur_d = dist[(cy * w + cx) as usize];
        if cur_d >= max_dist {
            continue;
        }

        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let step = dx.abs().max(dy.abs()) as u8;
                let next_d = cur_d.saturating_add(step);
                if next_d > max_dist {
                    continue;
                }
                let nx = cx + dx;
                let ny = cy + dy;
                if nx < 0 || nx >= w || ny < 0 || ny >= h {
                    continue;
                }
                let n_idx = (ny * w + nx) as usize;
                if dist[n_idx] != u8::MAX || orig[n_idx] >= 180 {
                    continue;
                }

                // Local 3x3 luminance contrast separates sharp strands from flat grey haze/dust
                let mut l_min = 255.0f32;
                let mut l_max = 0.0f32;
                for ly in (ny - 1).max(0)..=(ny + 1).min(h - 1) {
                    for lx in (nx - 1).max(0)..=(nx + 1).min(w - 1) {
                        let lc = rgb[(ly * w + lx) as usize];
                        let lum = 0.299 * lc[0] + 0.587 * lc[1] + 0.114 * lc[2];
                        l_min = l_min.min(lum);
                        l_max = l_max.max(lum);
                    }
                }
                let local_contrast = l_max - l_min;
                if step == 2 && local_contrast < 24.0 {
                    continue;
                }

                let qc = rgb[n_idx];
                let d_fg = ((qc[0] - fg_rgb[0]).powi(2)
                    + (qc[1] - fg_rgb[1]).powi(2)
                    + (qc[2] - fg_rgb[2]).powi(2))
                .sqrt();

                bg_dists.clear();
                let mut bg_best_d = f32::INFINITY;
                let mut bg_sum = [0.0f32; 3];
                for oy in (-24i32..=24).step_by(6) {
                    let yy = ny + oy;
                    if yy < 0 || yy >= h {
                        continue;
                    }
                    for ox in (-24i32..=24).step_by(6) {
                        if ox.abs() < 10 && oy.abs() < 10 {
                            continue;
                        }
                        let xx = nx + ox;
                        if xx < 0 || xx >= w {
                            continue;
                        }
                        let b_idx = (yy * w + xx) as usize;
                        if orig[b_idx] <= 4 {
                            let bc = rgb[b_idx];
                            let d = ((qc[0] - bc[0]).powi(2)
                                + (qc[1] - bc[1]).powi(2)
                                + (qc[2] - bc[2]).powi(2))
                            .sqrt();
                            bg_dists.push(d);
                            bg_sum[0] += bc[0];
                            bg_sum[1] += bc[1];
                            bg_sum[2] += bc[2];
                            if d < bg_best_d {
                                bg_best_d = d;
                            }
                        }
                    }
                }
                if bg_dists.len() < 4 {
                    continue;
                }
                let bg_mean = [
                    bg_sum[0] / bg_dists.len() as f32,
                    bg_sum[1] / bg_dists.len() as f32,
                    bg_sum[2] / bg_dists.len() as f32,
                ];
                bg_dists.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let d_bg = bg_dists[bg_dists.len() / 5];

                // Direct solid FG-color strand match (only this path may advance the BFS wavefront)
                let direct_strand = d_fg < 54.0
                    && d_bg > 40.0
                    && bg_best_d > 26.0
                    && d_fg < d_bg * 0.48
                    && (local_contrast >= 20.0 || (d_fg < 36.0 && d_bg > 65.0));

                if direct_strand {
                    if step == 2 && !(local_contrast >= 26.0 && d_fg < 44.0 && d_bg > 54.0) {
                        continue;
                    }
                    let conf = ((1.0 - (d_fg / (d_fg + d_bg))) * 1.15).clamp(0.40, 1.0);
                    let a = (conf * 255.0).round() as u8;
                    if a > orig[n_idx] {
                        updates.push((n_idx, a));
                    }
                    if conf >= 0.65 {
                        dist[n_idx] = next_d;
                        queue.push_back((nx, ny, fg_rgb));
                    }
                } else if step == 1 && local_contrast >= 28.0 && d_bg > 30.0 && bg_best_d > 24.0 {
                    // Non-propagating 1px anti-aliasing hairline feather (NEVER advances BFS queue)
                    let v = [
                        fg_rgb[0] - bg_mean[0],
                        fg_rgb[1] - bg_mean[1],
                        fg_rgb[2] - bg_mean[2],
                    ];
                    let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    if v2 > 85.0 * 85.0 {
                        let wq = [qc[0] - bg_mean[0], qc[1] - bg_mean[1], qc[2] - bg_mean[2]];
                        let t = (wq[0] * v[0] + wq[1] * v[1] + wq[2] * v[2]) / v2;
                        if (0.28..=0.95).contains(&t) {
                            let px = [wq[0] - t * v[0], wq[1] - t * v[1], wq[2] - t * v[2]];
                            let perp = (px[0] * px[0] + px[1] * px[1] + px[2] * px[2]).sqrt();
                            if perp < 18.0 {
                                let a = (t.clamp(0.30, 0.72) * 255.0).round() as u8;
                                if a > orig[n_idx] {
                                    updates.push((n_idx, a));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let raw = mask.as_mut();
    for (idx, a) in updates {
        if a > raw[idx] {
            raw[idx] = a;
        }
    }
}
