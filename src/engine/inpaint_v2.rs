//! inpaint.rs — headless, dependency-light "content-aware fill" in pure Rust.
//!
//! ```text
//! cargo run --release -- input.jpg output.png  X Y W H  [options]
//! ```
//!
//! Cargo.toml (the only dependency is the `image` crate for file I/O; the whole
//! algorithm below is plain code — no ML models, no OpenCV, no GPU):
//!
//! ```toml
//! [package]
//! name = "inpaint"
//! version = "0.1.0"
//! edition = "2021"
//!
//! [[bin]]
//! name = "inpaint"
//! path = "inpaint.rs"
//!
//! [dependencies]
//! image = { version = "0.25", default-features = false, features = ["png", "jpeg", "webp", "bmp"] }
//!
//! [profile.release]
//! opt-level = 3
//! lto = true
//! codegen-units = 1
//! ```
//!
//! Options:
//! ```text
//!   --grow N          dilate the box by N px before filling (default 3, removes halos/AA fringe)
//!   --mask FILE       extra mask image (luma > 127 = also fill)
//!   --candidates N    independent syntheses, the best energy wins (default 2)
//!   --patch R         patch radius (default 3 => 7x7)
//!   --rotation DEG    max patch rotation adaptation (default 20, 0 = off)
//!   --scale F         max patch scale adaptation, 0.2 => 1/1.2 .. 1.2 (default 0.2, 0 = off)
//!   --mirror          allow mirrored source patches
//!   --no-color-adapt  disable per-patch lighting (bias) adaptation
//!   --no-grain        disable noise/grain matching
//!   --context PX      margin of surrounding pixels used as source (default auto)
//!   --seed N          RNG seed
//!   --threads N       worker threads (default: all cores)
//!   --quiet
//! ```
//!
//! # Algorithm overview
//!
//! 1. **Working window** – only a context window around the hole is processed (fast on huge
//!    images, and sources stay photographically close to the hole => consistent lighting).
//! 2. **CIE-Lab** working space + gradient channels: patches are compared on colour *and*
//!    structure, so edges/lines keep their direction.
//! 3. **Image pyramid** (normalised convolution that ignores the hole) – coarse-to-fine.
//! 4. **Criminisi exemplar-based seed** at the coarsest level (confidence x isophote-strength
//!    priority) so that linear structures entering the hole are *continued* through it.
//! 5. **Wexler/Barnes EM with PatchMatch** at every level: multi-threaded PatchMatch
//!    (propagation + random search) over an *extended* transformation space
//!    (translation, rotation, scale, optional mirror — "Image Melding") with
//!    per-patch lighting adaptation (closed-form weighted bias in Lab, clamped and penalised),
//!    depth-weighted target patches (boundary-first), a mild spatial prior (local sources are
//!    preferred), then a similarity-weighted voting step that re-estimates the hole.
//! 5b. Several independent candidates are synthesised and the lowest energy one is kept.
//! 6. **Seam removal** – the discrepancy between the synthesis and the real pixels in a thin
//!    ring around the hole is propagated inside as a *harmonic membrane* (cascadic
//!    multigrid Laplace solve) — this is equivalent to Poisson/gradient-domain blending and
//!    makes the fill follow the local illumination gradient exactly at the border.
//! 7. **Grain matching** – noise level of the neighbourhood is measured robustly (MAD of a
//!    high-pass) and missing noise is re-injected into the fill so it does not look "plastic".

use image::{Rgba, RgbaImage};
use std::path::Path;
use std::time::Instant;

type V3 = [f32; 3];
type F5 = [f32; 5];

// ============================================================================================
// Public API
// ============================================================================================

#[derive(Clone, Copy, Debug)]
pub struct Bbox {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub grow: i32,
    pub patch_radius: i32,
    pub candidates: usize,
    pub seed: u64,
    pub max_rotation_deg: f32,
    pub scale_range: f32,
    pub mirror: bool,
    pub color_adapt: bool,
    pub grain: bool,
    pub threads: usize,
    pub context: Option<i32>,
    pub gradient_weight: f32,
    pub verbose: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            grow: 3,
            patch_radius: 3,
            candidates: 2,
            seed: 1337,
            max_rotation_deg: 20.0,
            scale_range: 0.2,
            mirror: false,
            color_adapt: true,
            grain: true,
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
            context: None,
            gradient_weight: 1.0,
            verbose: true,
        }
    }
}

/// Fill `bbox` (plus optional extra mask, full image size, `true` = fill) of `img`.
pub fn inpaint_rgba(
    img: &RgbaImage,
    bbox: Bbox,
    extra_mask: Option<&[bool]>,
    p: &Params,
) -> Result<RgbaImage, String> {
    let t0 = Instant::now();
    let (iw, ih) = (img.width() as i32, img.height() as i32);
    let x0 = bbox.x.max(0);
    let y0 = bbox.y.max(0);
    let x1 = (bbox.x + bbox.w).min(iw);
    let y1 = (bbox.y + bbox.h).min(ih);
    if x1 <= x0 || y1 <= y0 {
        return Err("bbox is empty or outside the image".into());
    }
    // hole rectangle (bbox ∪ extra mask bounds)
    let (mut hx0, mut hy0, mut hx1, mut hy1) = (x0, y0, x1, y1);
    if let Some(m) = extra_mask {
        if m.len() != (iw * ih) as usize {
            return Err("mask size differs from image size".into());
        }
        for y in 0..ih {
            for x in 0..iw {
                if m[(y * iw + x) as usize] {
                    hx0 = hx0.min(x);
                    hy0 = hy0.min(y);
                    hx1 = hx1.max(x + 1);
                    hy1 = hy1.max(y + 1);
                }
            }
        }
    }
    let (hw, hh) = (hx1 - hx0, hy1 - hy0);
    let margin = p.context.unwrap_or_else(|| ((hw.max(hh) as f32 * 2.5) as i32).max(96)) + p.grow + 2;
    let cx0 = (hx0 - margin).max(0);
    let cy0 = (hy0 - margin).max(0);
    let cx1 = (hx1 + margin).min(iw);
    let cy1 = (hy1 + margin).min(ih);
    let (cw, ch) = ((cx1 - cx0) as usize, (cy1 - cy0) as usize);

    // crop -> Lab + hole mask
    let lut: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let mut lab = vec![[0f32; 3]; cw * ch];
    let mut hole = vec![false; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let px = img.get_pixel((cx0 as usize + x) as u32, (cy0 as usize + y) as u32).0;
            lab[y * cw + x] = linear_to_lab(lut[px[0] as usize], lut[px[1] as usize], lut[px[2] as usize]);
            let gx = cx0 + x as i32;
            let gy = cy0 + y as i32;
            let in_box = gx >= x0 && gx < x1 && gy >= y0 && gy < y1;
            let in_mask = extra_mask.map_or(false, |m| m[(gy * iw + gx) as usize]);
            hole[y * cw + x] = in_box || in_mask;
        }
    }
    let hole = dilate(&hole, cw, ch, p.grow.max(0));
    let nh = hole.iter().filter(|&&b| b).count();
    if nh == 0 {
        return Ok(img.clone());
    }
    if nh >= cw * ch - 16 {
        return Err("no known pixels around the hole".into());
    }
    let threads = p.threads.max(1);
    if p.verbose {
        eprintln!(
            "[inpaint] window {}x{} at ({},{}), hole {} px, {} threads",
            cw, ch, cx0, cy0, nh, threads
        );
    }

    let levels = build_pyramid(lab, hole.clone(), cw, ch);
    if p.verbose {
        let dims: Vec<String> = levels.iter().map(|l| format!("{}x{}", l.w, l.h)).collect();
        eprintln!("[inpaint] pyramid: {}", dims.join(" > "));
    }

    // --- candidates -------------------------------------------------------------------------
    let ncand = p.candidates.max(1);
    let mut best: Option<Synth> = None;
    for k in 0..ncand {
        let r = match k {
            0 => p.patch_radius,
            1 => p.patch_radius + 1,
            _ => (p.patch_radius - 1).max(2),
        }
        .max(2);
        let seed = p.seed.wrapping_add(k as u64 * 0x9E37_79B9);
        let t = Instant::now();
        let s = synthesize(&levels, p, r, seed, threads);
        if p.verbose {
            eprintln!(
                "[inpaint] candidate {}/{} (patch {}x{}) energy {:.3} in {:.2}s",
                k + 1,
                ncand,
                2 * r + 1,
                2 * r + 1,
                s.energy,
                t.elapsed().as_secs_f32()
            );
        }
        if best.as_ref().map_or(true, |b| s.energy < b.energy) {
            best = Some(s);
        }
    }
    let Some(synth) = best else {
        return Err("Inpaint failed to synthesize any candidate".to_string());
    };

    // --- seam removal + grain ---------------------------------------------------------------
    let mut out_lab = finalize(&levels[0], &synth, threads);
    if p.grain {
        match_grain(&mut out_lab, &levels[0].hole, cw, ch, p.seed ^ 0xA5A5);
    }

    // --- composite -------------------------------------------------------------------------
    let ring = ring_mask(&levels[0].hole, cw, ch, 2);
    let (mut asum, mut an) = (0f32, 0f32);
    for i in 0..cw * ch {
        if ring[i] {
            asum += img.get_pixel((cx0 as usize + i % cw) as u32, (cy0 as usize + i / cw) as u32).0[3] as f32;
            an += 1.0;
        }
    }
    let alpha = if an > 0.0 { (asum / an).round() as u8 } else { 255 };
    let mut out = img.clone();
    for y in 0..ch {
        for x in 0..cw {
            let i = y * cw + x;
            if levels[0].hole[i] {
                let [r, g, b] = lab_to_rgb8(out_lab[i]);
                out.put_pixel((cx0 as usize + x) as u32, (cy0 as usize + y) as u32, Rgba([r, g, b, alpha]));
            }
        }
    }
    if p.verbose {
        eprintln!("[inpaint] done in {:.2}s", t0.elapsed().as_secs_f32());
    }
    Ok(out)
}

// ============================================================================================
// Small utilities
// ============================================================================================

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        if r.0 == 0 {
            r.0 = 0x1234_5678_9ABC_DEF1;
        }
        r.next();
        r.next();
        r
    }
    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / 16_777_216.0
    }
    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
    #[inline]
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn gauss(&mut self) -> f32 {
        let u1 = self.f().max(1e-7);
        let u2 = self.f();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn linear_to_lab(r: f32, g: f32, b: f32) -> V3 {
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.950_47;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b) / 1.088_83;
    let f = |t: f32| if t > 0.008_856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn lab_to_rgb8(lab: V3) -> [u8; 3] {
    let fy = (lab[0].clamp(0.0, 100.0) + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let finv = |t: f32| {
        let t3 = t * t * t;
        if t3 > 0.008_856 {
            t3
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let x = finv(fx) * 0.950_47;
    let y = finv(fy);
    let z = finv(fz) * 1.088_83;
    let r = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let g = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    let b = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;
    let q = |v: f32| (linear_to_srgb(v) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
    [q(r), q(g), q(b)]
}

/// Square (Chebyshev) dilation, separable.
fn dilate(mask: &[bool], w: usize, h: usize, r: i32) -> Vec<bool> {
    if r <= 0 {
        return mask.to_vec();
    }
    let (wi, hi) = (w as i32, h as i32);
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        for x in 0..wi {
            let a = (x - r).max(0) as usize;
            let b = (x + r).min(wi - 1) as usize;
            tmp[y * w + x as usize] = row[a..=b].iter().any(|&v| v);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..hi {
        let a = (y - r).max(0);
        let b = (y + r).min(hi - 1);
        for x in 0..w {
            let mut v = false;
            for yy in a..=b {
                if tmp[yy as usize * w + x] {
                    v = true;
                    break;
                }
            }
            out[y as usize * w + x] = v;
        }
    }
    out
}

/// Known pixels within Chebyshev distance `r` of the hole.
fn ring_mask(hole: &[bool], w: usize, h: usize, r: i32) -> Vec<bool> {
    let d = dilate(hole, w, h, r);
    (0..w * h).map(|i| d[i] && !hole[i]).collect()
}

fn row_range(mask: &[bool], w: usize) -> Option<(usize, usize)> {
    let mut lo = usize::MAX;
    let mut hi = 0;
    for (i, &m) in mask.iter().enumerate() {
        if m {
            let y = i / w;
            lo = lo.min(y);
            hi = hi.max(y);
        }
    }
    if lo == usize::MAX {
        None
    } else {
        Some((lo, hi))
    }
}

/// Run `f(first_row, rows_chunk)` on contiguous row bands of `data` in parallel.
fn par_rows<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    threads: usize,
    y0: usize,
    y1: usize,
    w: usize,
    data: &mut [T],
    f: F,
) {
    if y1 < y0 {
        return;
    }
    let n = y1 - y0 + 1;
    let nb = threads.min(n).max(1);
    let per = (n + nb - 1) / nb;
    let slice = &mut data[y0 * w..(y1 + 1) * w];
    if nb == 1 {
        f(y0, slice);
        return;
    }
    std::thread::scope(|s| {
        for (i, ch) in slice.chunks_mut(per * w).enumerate() {
            let f = &f;
            s.spawn(move || f(y0 + i * per, ch));
        }
    });
}

/// Chamfer distance (in px) from every pixel to the nearest known pixel (0 for known).
fn hole_depth(hole: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1e9f32;
    let mut d: Vec<f32> = hole.iter().map(|&b| if b { inf } else { 0.0 }).collect();
    let (wi, hi) = (w as i32, h as i32);
    let dg = std::f32::consts::SQRT_2;
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) as usize;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(d[i - w] + 1.0);
                if x > 0 {
                    v = v.min(d[i - w - 1] + dg);
                }
                if x + 1 < wi {
                    v = v.min(d[i - w + 1] + dg);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..hi).rev() {
        for x in (0..wi).rev() {
            let i = (y * wi + x) as usize;
            let mut v = d[i];
            if x + 1 < wi {
                v = v.min(d[i + 1] + 1.0);
            }
            if y + 1 < hi {
                v = v.min(d[i + w] + 1.0);
                if x + 1 < wi {
                    v = v.min(d[i + w + 1] + dg);
                }
                if x > 0 {
                    v = v.min(d[i + w - 1] + dg);
                }
            }
            d[i] = v;
        }
    }
    d
}

// ============================================================================================
// Pyramid
// ============================================================================================

struct Level {
    w: usize,
    h: usize,
    lab: Vec<V3>,
    hole: Vec<bool>,
}

fn downsample(l: &Level) -> Level {
    const K: [f32; 4] = [1.0, 3.0, 3.0, 1.0];
    let (w2, h2) = ((l.w + 1) / 2, (l.h + 1) / 2);
    let (wi, hi) = (l.w as i32, l.h as i32);
    let mut lab = vec![[0f32; 3]; w2 * h2];
    let mut hole = vec![false; w2 * h2];
    for j in 0..h2 as i32 {
        for i in 0..w2 as i32 {
            let mut acc = [0f32; 3];
            let mut ws = 0f32;
            for dy in 0..4 {
                let y = 2 * j + dy - 1;
                if y < 0 || y >= hi {
                    continue;
                }
                for dx in 0..4 {
                    let x = 2 * i + dx - 1;
                    if x < 0 || x >= wi {
                        continue;
                    }
                    let k = (y * wi + x) as usize;
                    if l.hole[k] {
                        continue;
                    }
                    let wt = K[dx as usize] * K[dy as usize];
                    for c in 0..3 {
                        acc[c] += wt * l.lab[k][c];
                    }
                    ws += wt;
                }
            }
            let mut is_hole = false;
            for dy in 0..2 {
                for dx in 0..2 {
                    let (x, y) = (2 * i + dx, 2 * j + dy);
                    if x < wi && y < hi && l.hole[(y * wi + x) as usize] {
                        is_hole = true;
                    }
                }
            }
            let o = (j as usize) * w2 + i as usize;
            if ws > 0.0 {
                lab[o] = [acc[0] / ws, acc[1] / ws, acc[2] / ws];
            } else {
                is_hole = true;
            }
            hole[o] = is_hole;
        }
    }
    Level { w: w2, h: h2, lab, hole }
}

fn build_pyramid(lab: Vec<V3>, hole: Vec<bool>, w: usize, h: usize) -> Vec<Level> {
    let mut levels = vec![Level { w, h, lab, hole }];
    loop {
        let Some(l) = levels.last() else {
            break;
        };
        let area = l.hole.iter().filter(|&&b| b).count();
        if (area <= 900 && l.w * l.h <= 40_000) || levels.len() >= 10 || l.w.min(l.h) / 2 < 24 {
            break;
        }
        let n = downsample(l);
        if n.hole.iter().all(|&b| b) {
            break;
        }
        levels.push(n);
    }
    levels
}

// ============================================================================================
// Harmonic (Laplace) solver — cascadic multigrid. Used for the seam membrane and as fallback.
// ============================================================================================

fn gs_sweeps(w: usize, h: usize, free: &[bool], has: &[bool], val: &mut [V3], sweeps: usize, omega: f32) {
    for s in 0..sweeps {
        let rev = s % 2 == 1;
        for yy in 0..h {
            let y = if rev { h - 1 - yy } else { yy };
            for xx in 0..w {
                let x = if rev { w - 1 - xx } else { xx };
                let i = y * w + x;
                if !free[i] {
                    continue;
                }
                let mut acc = [0f32; 3];
                let mut n = 0f32;
                let mut add = |j: usize| {
                    if free[j] || has[j] {
                        for c in 0..3 {
                            acc[c] += val[j][c];
                        }
                        n += 1.0;
                    }
                };
                if x > 0 {
                    add(i - 1);
                }
                if x + 1 < w {
                    add(i + 1);
                }
                if y > 0 {
                    add(i - w);
                }
                if y + 1 < h {
                    add(i + w);
                }
                if n > 0.0 {
                    for c in 0..3 {
                        let avg = acc[c] / n;
                        val[i][c] += omega * (avg - val[i][c]);
                    }
                }
            }
        }
    }
}

/// Solve Δu = 0 on `free` pixels with Dirichlet values on `has` pixels (others ignored).
fn harmonic_solve(w: usize, h: usize, free: &[bool], has: &[bool], val: &mut [V3]) {
    let nfree = free.iter().filter(|&&b| b).count();
    if nfree == 0 {
        return;
    }
    if w <= 8 || h <= 8 || nfree < 48 {
        let (mut acc, mut n) = ([0f32; 3], 0f32);
        for i in 0..w * h {
            if has[i] {
                for c in 0..3 {
                    acc[c] += val[i][c];
                }
                n += 1.0;
            }
        }
        let m = if n > 0.0 { [acc[0] / n, acc[1] / n, acc[2] / n] } else { [0.0; 3] };
        for i in 0..w * h {
            if free[i] {
                val[i] = m;
            }
        }
        gs_sweeps(w, h, free, has, val, 150, 1.6);
        return;
    }
    let (w2, h2) = ((w + 1) / 2, (h + 1) / 2);
    let mut free2 = vec![false; w2 * h2];
    let mut has2 = vec![false; w2 * h2];
    let mut val2 = vec![[0f32; 3]; w2 * h2];
    for j in 0..h2 {
        for i in 0..w2 {
            let mut any_free = false;
            let mut acc = [0f32; 3];
            let mut n = 0f32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let (x, y) = (2 * i + dx, 2 * j + dy);
                    if x >= w || y >= h {
                        continue;
                    }
                    let k = y * w + x;
                    if free[k] {
                        any_free = true;
                    } else if has[k] {
                        for c in 0..3 {
                            acc[c] += val[k][c];
                        }
                        n += 1.0;
                    }
                }
            }
            let o = j * w2 + i;
            if any_free {
                free2[o] = true;
            } else if n > 0.0 {
                has2[o] = true;
                val2[o] = [acc[0] / n, acc[1] / n, acc[2] / n];
            }
        }
    }
    harmonic_solve(w2, h2, &free2, &has2, &mut val2);
    // prolongate (bilinear over valid coarse nodes) into the free fine pixels
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !free[i] {
                continue;
            }
            let fx = (x as f32 + 0.5) / 2.0 - 0.5;
            let fy = (y as f32 + 0.5) / 2.0 - 0.5;
            let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let mut acc = [0f32; 3];
            let mut ws = 0f32;
            for (dx, dy, wt) in [
                (0, 0, (1.0 - tx) * (1.0 - ty)),
                (1, 0, tx * (1.0 - ty)),
                (0, 1, (1.0 - tx) * ty),
                (1, 1, tx * ty),
            ] {
                let (xx, yy) = (x0 + dx, y0 + dy);
                if xx < 0 || yy < 0 || xx >= w2 as i32 || yy >= h2 as i32 {
                    continue;
                }
                let k = yy as usize * w2 + xx as usize;
                if free2[k] || has2[k] {
                    for c in 0..3 {
                        acc[c] += wt * val2[k][c];
                    }
                    ws += wt;
                }
            }
            if ws > 1e-6 {
                val[i] = [acc[0] / ws, acc[1] / ws, acc[2] / ws];
            } else {
                let k = (y / 2).min(h2 - 1) * w2 + (x / 2).min(w2 - 1);
                val[i] = val2[k];
            }
        }
    }
    gs_sweeps(w, h, free, has, val, 40, 1.5);
}

// ============================================================================================
// Gradient features
// ============================================================================================

/// Features of the *known* image: gradients never read hole pixels.
fn grad_known(lab: &[V3], hole: &[bool], w: usize, h: usize) -> Vec<F5> {
    let mut out = vec![[0f32; 5]; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let l = lab[i];
            let pick = |j: usize, fallback: usize| if hole[j] { fallback } else { j };
            let xm = if x > 0 { pick(i - 1, i) } else { i };
            let xp = if x + 1 < w { pick(i + 1, i) } else { i };
            let ym = if y > 0 { pick(i - w, i) } else { i };
            let yp = if y + 1 < h { pick(i + w, i) } else { i };
            let dx = (xp - xm) as f32; // in index units: ±1 or ±2 or 0
            let _ = dx;
            let sx = ((xp % w) as i32 - (xm % w) as i32).max(1) as f32;
            let sy = ((yp / w) as i32 - (ym / w) as i32).max(1) as f32;
            let gx = if xp != xm { (lab[xp][0] - lab[xm][0]) / sx } else { 0.0 };
            let gy = if yp != ym { (lab[yp][0] - lab[ym][0]) / sy } else { 0.0 };
            out[i] = [l[0], l[1], l[2], gx, gy];
        }
    }
    out
}

fn grad_est_region(est: &[V3], w: usize, h: usize, region: &[bool], out: &mut [F5]) {
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !region[i] {
                continue;
            }
            let xm = if x > 0 { i - 1 } else { i };
            let xp = if x + 1 < w { i + 1 } else { i };
            let ym = if y > 0 { i - w } else { i };
            let yp = if y + 1 < h { i + w } else { i };
            let sx = (xp - xm).max(1) as f32;
            let sy = ((yp - ym) / w).max(1) as f32;
            out[i] = [
                est[i][0],
                est[i][1],
                est[i][2],
                (est[xp][0] - est[xm][0]) / sx,
                (est[yp][0] - est[ym][0]) / sy,
            ];
        }
    }
}

// ============================================================================================
// Criminisi exemplar-based seed (coarsest level)
// ============================================================================================

fn criminisi(lvl: &Level, est: &mut [V3], r: i32, threads: usize) -> bool {
    let (w, h) = (lvl.w as i32, lvl.h as i32);
    let hd = dilate(&lvl.hole, lvl.w, lvl.h, r);
    let mut sources: Vec<u32> = Vec::new();
    for y in r..h - r {
        for x in r..w - r {
            let i = (y * w + x) as usize;
            if !hd[i] {
                sources.push(i as u32);
            }
        }
    }
    if sources.is_empty() || w < 2 * r + 1 || h < 2 * r + 1 {
        return false;
    }
    let mut filled: Vec<bool> = lvl.hole.iter().map(|&b| !b).collect();
    let mut conf: Vec<f32> = filled.iter().map(|&f| if f { 1.0 } else { 0.0 }).collect();
    let mut remaining = lvl.hole.iter().filter(|&&b| b).count();
    let Some((by0, by1)) = row_range(&lvl.hole, lvl.w) else {
        return false;
    };
    let (mut bx0, mut bx1) = (w, 0);
    for y in 0..h {
        for x in 0..w {
            if lvl.hole[(y * w + x) as usize] {
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
            }
        }
    }
    let area = ((2 * r + 1) * (2 * r + 1)) as f32;
    let fget = |filled: &Vec<bool>, x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x >= w || y >= h {
            1.0
        } else if filled[(y * w + x) as usize] {
            1.0
        } else {
            0.0
        }
    };

    while remaining > 0 {
        let mut best_p = f32::MIN;
        let mut best_xy = (-1, -1);
        let mut best_c = 0f32;
        for y in by0 as i32..=by1 as i32 {
            for x in bx0..=bx1 {
                let i = (y * w + x) as usize;
                if filled[i] {
                    continue;
                }
                let on_front = (x > 0 && filled[i - 1])
                    || (x + 1 < w && filled[i + 1])
                    || (y > 0 && filled[i - w as usize])
                    || (y + 1 < h && filled[i + w as usize]);
                if !on_front {
                    continue;
                }
                let (cx, cy) = (x.clamp(r, w - 1 - r), y.clamp(r, h - 1 - r));
                let mut c = 0f32;
                for yy in cy - r..=cy + r {
                    for xx in cx - r..=cx + r {
                        c += conf[(yy * w + xx) as usize];
                    }
                }
                c /= area;
                // front normal from the filled mask (Sobel)
                let nx = (fget(&filled, x + 1, y - 1) + 2.0 * fget(&filled, x + 1, y) + fget(&filled, x + 1, y + 1))
                    - (fget(&filled, x - 1, y - 1) + 2.0 * fget(&filled, x - 1, y) + fget(&filled, x - 1, y + 1));
                let ny = (fget(&filled, x - 1, y + 1) + 2.0 * fget(&filled, x, y + 1) + fget(&filled, x + 1, y + 1))
                    - (fget(&filled, x - 1, y - 1) + 2.0 * fget(&filled, x, y - 1) + fget(&filled, x + 1, y - 1));
                let nl = (nx * nx + ny * ny).sqrt();
                // strongest isophote among filled neighbours
                let (mut bgx, mut bgy, mut bm) = (0f32, 0f32, 0f32);
                for yy in (y - 2).max(1)..=(y + 2).min(h - 2) {
                    for xx in (x - 2).max(1)..=(x + 2).min(w - 2) {
                        let k = (yy * w + xx) as usize;
                        if !(filled[k] && filled[k - 1] && filled[k + 1] && filled[k - w as usize] && filled[k + w as usize]) {
                            continue;
                        }
                        let gx = (est[k + 1][0] - est[k - 1][0]) * 0.5;
                        let gy = (est[k + w as usize][0] - est[k - w as usize][0]) * 0.5;
                        let m = gx * gx + gy * gy;
                        if m > bm {
                            bm = m;
                            bgx = gx;
                            bgy = gy;
                        }
                    }
                }
                let d = if nl > 0.0 { ((-bgy) * nx / nl + bgx * ny / nl).abs() } else { 0.0 };
                let prio = c * ((d / 25.0).min(1.0) + 0.05);
                if prio > best_p {
                    best_p = prio;
                    best_xy = (x, y);
                    best_c = c;
                }
            }
        }
        if best_xy.0 < 0 {
            return false;
        }
        let (px, py) = best_xy;
        let (cx, cy) = (px.clamp(r, w - 1 - r), py.clamp(r, h - 1 - r));
        // target patch (known part)
        let mut tp: Vec<(i32, V3)> = Vec::new(); // (patch offset index, colour)
        let pw = 2 * r + 1;
        for oy in -r..=r {
            for ox in -r..=r {
                let k = ((cy + oy) * w + cx + ox) as usize;
                if filled[k] {
                    tp.push(((oy + r) * pw + (ox + r), est[k]));
                }
            }
        }
        // brute-force SSD search over all valid sources (parallel)
        let nb = threads.min(sources.len() / 256 + 1).max(1);
        let per = (sources.len() + nb - 1) / nb;
        let results: Vec<(f32, u32)> = std::thread::scope(|s| {
            let hs: Vec<_> = sources
                .chunks(per)
                .map(|chunk| {
                    let tp = &tp;
                    let est = &*est;
                    s.spawn(move || {
                        let mut best = (f32::INFINITY, 0u32);
                        for &c in chunk {
                            let (sx, sy) = ((c as i32) % w, (c as i32) / w);
                            let mut ssd = 0f32;
                            for &(o, col) in tp.iter() {
                                let (ox, oy) = (o % pw - r, o / pw - r);
                                let sc = est[((sy + oy) * w + sx + ox) as usize];
                                let d0 = sc[0] - col[0];
                                let d1 = sc[1] - col[1];
                                let d2 = sc[2] - col[2];
                                ssd += d0 * d0 + d1 * d1 + d2 * d2;
                                if ssd >= best.0 {
                                    break;
                                }
                            }
                            if ssd < best.0 {
                                best = (ssd, c);
                            }
                        }
                        best
                    })
                })
                .collect();
            hs.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let best = results.into_iter().fold((f32::INFINITY, 0u32), |a, b| if b.0 < a.0 { b } else { a });
        let (sx, sy) = ((best.1 as i32) % w, (best.1 as i32) / w);
        for oy in -r..=r {
            for ox in -r..=r {
                let k = ((cy + oy) * w + cx + ox) as usize;
                if !filled[k] {
                    est[k] = est[((sy + oy) * w + sx + ox) as usize];
                    filled[k] = true;
                    conf[k] = best_c;
                    remaining -= 1;
                }
            }
        }
    }
    true
}

// ============================================================================================
// PatchMatch with transformations + lighting adaptation
// ============================================================================================

#[derive(Clone, Copy)]
struct Match {
    sx: f32,
    sy: f32,
    rot: f32,
    scale: f32,
    flip: bool,
    cost: f32,
    bias: V3,
}

const NONE: Match = Match {
    sx: 0.0,
    sy: 0.0,
    rot: 0.0,
    scale: 1.0,
    flip: false,
    cost: f32::INFINITY,
    bias: [0.0; 3],
};

impl Match {
    #[inline]
    fn ident(&self) -> bool {
        self.rot == 0.0 && self.scale == 1.0 && !self.flip
    }
}

#[inline]
fn mat_of(rot: f32, scale: f32, flip: bool) -> [f32; 4] {
    let (s, c) = rot.sin_cos();
    let f = if flip { -1.0 } else { 1.0 };
    [scale * c * f, -scale * s, scale * s * f, scale * c]
}

struct Ctx<'a> {
    w: i32,
    h: i32,
    r: i32,
    feat_src: &'a [F5],
    feat_tgt: &'a [F5],
    wgt: &'a [f32],
    hole: &'a [bool],
    gw2: f32,
    color_adapt: bool,
    bias_lim: V3,
    bias_pen: f32,
    max_rot: f32,
    ln_scale: f32,
    mirror: bool,
    xf_pen: f32,
    spatial_pen: f32,
    maxdim: f32,
}

/// Cost of mapping the patch centred at (qx,qy) onto the source described by `m`.
fn eval(c: &Ctx, qx: i32, qy: i32, m: &Match) -> Option<(f32, V3)> {
    let ident = m.ident();
    let a = mat_of(m.rot, m.scale, m.flip);
    let (w, h, r) = (c.w, c.h, c.r);
    let mut sw = 0f32;
    let mut sd = [0f32; 3];
    let mut sdd = [0f32; 3];
    let mut gg = 0f32;
    for oy in -r..=r {
        let py = qy + oy;
        if py < 0 || py >= h {
            continue;
        }
        for ox in -r..=r {
            let px = qx + ox;
            if px < 0 || px >= w {
                continue;
            }
            let ti = (py * w + px) as usize;
            let wp = c.wgt[ti];
            let ft = &c.feat_tgt[ti];
            let fs: F5 = if ident {
                let x = m.sx as i32 + ox;
                let y = m.sy as i32 + oy;
                if x < 0 || y < 0 || x >= w || y >= h {
                    return None;
                }
                let i = (y * w + x) as usize;
                if c.hole[i] {
                    return None;
                }
                c.feat_src[i]
            } else {
                let (fxo, fyo) = (ox as f32, oy as f32);
                let fx = m.sx + a[0] * fxo + a[1] * fyo;
                let fy = m.sy + a[2] * fxo + a[3] * fyo;
                let x0f = fx.floor();
                let y0f = fy.floor();
                let x0 = x0f as i32;
                let y0 = y0f as i32;
                if x0 < 0 || y0 < 0 || x0 + 1 >= w || y0 + 1 >= h {
                    return None;
                }
                let i00 = (y0 * w + x0) as usize;
                let i10 = i00 + 1;
                let i01 = i00 + w as usize;
                let i11 = i01 + 1;
                if c.hole[i00] || c.hole[i10] || c.hole[i01] || c.hole[i11] {
                    return None;
                }
                let tx = fx - x0f;
                let ty = fy - y0f;
                let (w00, w10, w01, w11) = ((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty);
                let mut f = [0f32; 5];
                for k in 0..5 {
                    f[k] = w00 * c.feat_src[i00][k] + w10 * c.feat_src[i10][k] + w01 * c.feat_src[i01][k] + w11 * c.feat_src[i11][k];
                }
                let (gx, gy) = (f[3], f[4]);
                f[3] = a[0] * gx + a[2] * gy;
                f[4] = a[1] * gx + a[3] * gy;
                f
            };
            let d = [ft[0] - fs[0], ft[1] - fs[1], ft[2] - fs[2]];
            let (dgx, dgy) = (ft[3] - fs[3], ft[4] - fs[4]);
            sw += wp;
            for k in 0..3 {
                sd[k] += wp * d[k];
                sdd[k] += wp * d[k] * d[k];
            }
            gg += wp * (dgx * dgx + dgy * dgy);
        }
    }
    if sw <= 1e-6 {
        return None;
    }
    let inv = 1.0 / sw;
    let mut bias = [0f32; 3];
    let mut cost = gg * c.gw2;
    let mut pen = 0f32;
    for k in 0..3 {
        let mut b = 0.0;
        if c.color_adapt {
            b = (sd[k] * inv).clamp(-c.bias_lim[k], c.bias_lim[k]);
            let rb = b / c.bias_lim[k];
            pen += rb * rb;
        }
        cost += sdd[k] - 2.0 * b * sd[k] + b * b * sw;
        bias[k] = b;
    }
    cost = cost * inv + c.bias_pen * pen;
    // transformation prior: prefer the untouched source
    if !ident {
        let mut t = 0f32;
        if c.max_rot > 0.0 {
            let q = m.rot / c.max_rot;
            t += q * q;
        }
        if c.ln_scale > 0.0 {
            let q = m.scale.ln() / c.ln_scale;
            t += q * q;
        }
        if m.flip {
            t += 1.0;
        }
        cost += c.xf_pen * (0.3 + t);
    }
    // mild spatial prior: nearby sources share lighting/perspective with the hole
    let (ddx, ddy) = (m.sx - qx as f32, m.sy - qy as f32);
    cost += c.spatial_pen * (ddx * ddx + ddy * ddy).sqrt() / c.maxdim;
    Some((cost, bias))
}

/// Colour of the source sample that corresponds to target offset (ox,oy) of match `m`.
#[inline]
fn sample_color(c: &Ctx, m: &Match, a: &[f32; 4], ox: i32, oy: i32) -> V3 {
    let w = c.w;
    let col = if m.ident() {
        let i = ((m.sy as i32 + oy) * w + m.sx as i32 + ox) as usize;
        let f = &c.feat_src[i];
        [f[0], f[1], f[2]]
    } else {
        let (fxo, fyo) = (ox as f32, oy as f32);
        let fx = m.sx + a[0] * fxo + a[1] * fyo;
        let fy = m.sy + a[2] * fxo + a[3] * fyo;
        let x0f = fx.floor();
        let y0f = fy.floor();
        let x0 = (x0f as i32).clamp(0, w - 2);
        let y0 = (y0f as i32).clamp(0, c.h - 2);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let i00 = (y0 * w + x0) as usize;
        let (i10, i01, i11) = (i00 + 1, i00 + w as usize, i00 + w as usize + 1);
        let mut o = [0f32; 3];
        for k in 0..3 {
            o[k] = (1.0 - tx) * (1.0 - ty) * c.feat_src[i00][k]
                + tx * (1.0 - ty) * c.feat_src[i10][k]
                + (1.0 - tx) * ty * c.feat_src[i01][k]
                + tx * ty * c.feat_src[i11][k];
        }
        o
    };
    [col[0] + m.bias[0], col[1] + m.bias[1], col[2] + m.bias[2]]
}

fn perturb(c: &Ctx, cur: &Match, rad: f32, rng: &mut Rng) -> Match {
    let t = (rad / c.maxdim).min(1.0).max(0.08);
    let mut m = *cur;
    m.sx = cur.sx + rng.range(-rad, rad);
    m.sy = cur.sy + rng.range(-rad, rad);
    if (c.max_rot > 0.0 || c.ln_scale > 0.0 || c.mirror) && rng.f() < 0.5 {
        if c.max_rot > 0.0 {
            m.rot = (cur.rot + rng.range(-1.0, 1.0) * c.max_rot * t).clamp(-c.max_rot, c.max_rot);
            if m.rot.abs() < 0.012 {
                m.rot = 0.0;
            }
        }
        if c.ln_scale > 0.0 {
            let ls = (cur.scale.ln() + rng.range(-1.0, 1.0) * c.ln_scale * t).clamp(-c.ln_scale, c.ln_scale);
            m.scale = if ls.abs() < 0.012 { 1.0 } else { ls.exp() };
        }
        if c.mirror && rng.f() < 0.04 {
            m.flip = !cur.flip;
        }
    }
    if m.ident() {
        m.sx = m.sx.round();
        m.sy = m.sy.round();
    }
    m
}

#[inline]
fn consider(c: &Ctx, x: i32, y: i32, cur: &mut Match, mut cand: Match) {
    if let Some((cost, bias)) = eval(c, x, y, &cand) {
        if cost < cur.cost {
            cand.cost = cost;
            cand.bias = bias;
            *cur = cand;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pm_band(
    c: &Ctx,
    tmask: &[bool],
    valid: &[u32],
    band: &mut [Match],
    row0: i32,
    rows: i32,
    reverse: bool,
    rng: &mut Rng,
) {
    let w = c.w;
    let step = if reverse { 1 } else { -1 };
    for yy in 0..rows {
        let y = if reverse { row0 + rows - 1 - yy } else { row0 + yy };
        for xx in 0..w {
            let x = if reverse { w - 1 - xx } else { xx };
            let qi = (y * w + x) as usize;
            if !tmask[qi] {
                continue;
            }
            let bi = ((y - row0) * w + x) as usize;
            let mut cur = band[bi];
            // refresh cost against the current estimate of the hole
            let mut ok = false;
            if cur.cost.is_finite() {
                if let Some((co, b)) = eval(c, x, y, &cur) {
                    cur.cost = co;
                    cur.bias = b;
                    ok = true;
                }
            }
            if !ok {
                cur = NONE;
                for _ in 0..24 {
                    let v = valid[rng.below(valid.len())] as i32;
                    let cand = Match { sx: (v % w) as f32, sy: (v / w) as f32, ..NONE };
                    consider(c, x, y, &mut cur, cand);
                }
                if !cur.cost.is_finite() {
                    band[bi] = NONE;
                    continue;
                }
            }
            // propagation
            for (nx, ny) in [(x + step, y), (x, y + step)] {
                if nx < 0 || nx >= w || ny < row0 || ny >= row0 + rows {
                    continue;
                }
                let n = band[((ny - row0) * w + nx) as usize];
                if !n.cost.is_finite() {
                    continue;
                }
                let (dx, dy) = ((x - nx) as f32, (y - ny) as f32);
                let a = mat_of(n.rot, n.scale, n.flip);
                let mut cand = n;
                cand.sx = n.sx + a[0] * dx + a[1] * dy;
                cand.sy = n.sy + a[2] * dx + a[3] * dy;
                if cand.ident() {
                    cand.sx = cand.sx.round();
                    cand.sy = cand.sy.round();
                }
                consider(c, x, y, &mut cur, cand);
            }
            // random search around the current best, shrinking radius
            let mut rad = c.maxdim;
            while rad >= 1.0 {
                let cand = perturb(c, &cur, rad, rng);
                consider(c, x, y, &mut cur, cand);
                rad *= 0.5;
            }
            // occasional global jump keeps diversity
            if rng.f() < 0.15 {
                let v = valid[rng.below(valid.len())] as i32;
                let cand = Match { sx: (v % w) as f32, sy: (v / w) as f32, ..NONE };
                consider(c, x, y, &mut cur, cand);
            }
            band[bi] = cur;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pm(
    c: &Ctx,
    tmask: &[bool],
    valid: &[u32],
    nnf: &mut [Match],
    ty0: usize,
    ty1: usize,
    threads: usize,
    iter: usize,
    seed: u64,
) {
    let w = c.w as usize;
    let nrows = ty1 - ty0 + 1;
    let reverse = iter % 2 == 1;
    let nb = threads.min((nrows / 8).max(1));
    let slice = &mut nnf[ty0 * w..(ty1 + 1) * w];
    if nb <= 1 {
        let mut rng = Rng::new(seed);
        pm_band(c, tmask, valid, slice, ty0 as i32, nrows as i32, reverse, &mut rng);
        return;
    }
    let per = (nrows + nb - 1) / nb;
    // shift the band borders between iterations so every border gets propagation
    let first = if (iter / 2) % 2 == 1 { (per / 2).max(1) } else { per };
    std::thread::scope(|s| {
        let mut rest = slice;
        let mut row = ty0;
        let mut take = first;
        let mut bi = 0u64;
        while !rest.is_empty() {
            let rows = take.min(rest.len() / w);
            let tmp = rest;
            let (a, b) = tmp.split_at_mut(rows * w);
            rest = b;
            let r0 = row;
            row += rows;
            take = per;
            bi += 1;
            let sd = seed.wrapping_add(bi * 7919);
            s.spawn(move || {
                let mut rng = Rng::new(sd);
                pm_band(c, tmask, valid, a, r0 as i32, rows as i32, reverse, &mut rng);
            });
        }
    });
}

// ============================================================================================
// Voting (EM "M-step")
// ============================================================================================

#[allow(clippy::too_many_arguments)]
fn compute_votes(
    c: &Ctx,
    nnf: &[Match],
    qw: &[f32],
    mats: &[[f32; 4]],
    want: &[bool],
    threads: usize,
    votes: &mut [[f32; 4]],
) {
    let (w, h, r) = (c.w, c.h, c.r);
    let Some((y0, y1)) = row_range(want, w as usize) else { return };
    par_rows(threads, y0, y1, w as usize, votes, |ys, chunk| {
        for (ri, row) in chunk.chunks_mut(w as usize).enumerate() {
            let y = (ys + ri) as i32;
            for x in 0..w {
                if !want[(y * w + x) as usize] {
                    continue;
                }
                let mut acc = [0f32; 3];
                let mut ws = 0f32;
                for qy in (y - r).max(0)..=(y + r).min(h - 1) {
                    for qx in (x - r).max(0)..=(x + r).min(w - 1) {
                        let qi = (qy * w + qx) as usize;
                        let wq = qw[qi];
                        if wq <= 0.0 {
                            continue;
                        }
                        let col = sample_color(c, &nnf[qi], &mats[qi], x - qx, y - qy);
                        acc[0] += wq * col[0];
                        acc[1] += wq * col[1];
                        acc[2] += wq * col[2];
                        ws += wq;
                    }
                }
                if ws > 0.0 {
                    row[x as usize] = [acc[0] / ws, acc[1] / ws, acc[2] / ws, ws];
                } else {
                    row[x as usize] = [0.0; 4];
                }
            }
        }
    });
}

// ============================================================================================
// Level processing and the coarse-to-fine driver
// ============================================================================================

struct LevelOut {
    est: Vec<V3>,
    nnf: Option<Vec<Match>>,
    votes: Option<Vec<[f32; 4]>>,
    energy: f32,
}

fn build_ctx<'a>(
    p: &Params,
    w: i32,
    h: i32,
    r: i32,
    feat_src: &'a [F5],
    feat_tgt: &'a [F5],
    wgt: &'a [f32],
    hole: &'a [bool],
) -> Ctx<'a> {
    Ctx {
        w,
        h,
        r,
        feat_src,
        feat_tgt,
        wgt,
        hole,
        gw2: p.gradient_weight * p.gradient_weight,
        color_adapt: p.color_adapt,
        bias_lim: [18.0, 7.0, 7.0],
        bias_pen: 25.0,
        max_rot: p.max_rotation_deg.to_radians(),
        ln_scale: (1.0 + p.scale_range.max(0.0)).ln(),
        mirror: p.mirror,
        xf_pen: 6.0,
        spatial_pen: 10.0,
        maxdim: (w.max(h) as f32).max(8.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn process_level(
    lvl: &Level,
    mut est: Vec<V3>,
    nnf_init: Option<Vec<Match>>,
    p: &Params,
    r: i32,
    threads: usize,
    em_iters: usize,
    pm_iters: usize,
    finest: bool,
    seed: u64,
) -> LevelOut {
    let (w, h) = (lvl.w, lvl.h);
    let n = w * h;
    let (wi, hi) = (w as i32, h as i32);
    let hd = dilate(&lvl.hole, w, h, r);
    let mut valid: Vec<u32> = Vec::new();
    for y in r..hi - r {
        for x in r..wi - r {
            let i = (y * wi + x) as usize;
            if !hd[i] {
                valid.push(i as u32);
            }
        }
    }
    if valid.is_empty() {
        return LevelOut { est, nnf: None, votes: None, energy: f32::INFINITY };
    }
    let tmask = hd;
    let Some((ty0, ty1)) = row_range(&tmask, w) else {
        return LevelOut { est, nnf: None, votes: None, energy: f32::INFINITY };
    };

    let depth = hole_depth(&lvl.hole, w, h);
    let wgt: Vec<f32> = (0..n)
        .map(|i| if lvl.hole[i] { 0.78f32.powf(depth[i]).max(0.03) } else { 1.0 })
        .collect();
    let feat_src = grad_known(&lvl.lab, &lvl.hole, w, h);
    let mut feat_tgt = vec![[0f32; 5]; n];
    let all = vec![true; n];
    grad_est_region(&est, w, h, &all, &mut feat_tgt);

    let has_init = nnf_init.is_some();
    let mut nnf = nnf_init.unwrap_or_else(|| vec![NONE; n]);
    for i in 0..n {
        if !tmask[i] {
            nnf[i] = NONE;
        }
    }
    let ring2 = ring_mask(&lvl.hole, w, h, 2);
    let want_final: Vec<bool> = (0..n).map(|i| lvl.hole[i] || ring2[i]).collect();

    // Reconstruct this level from the *upsampled NNF* (sharp, coherent patches) instead of
    // interpolated colours — this is what prevents the blur from propagating up the pyramid.
    if has_init {
        let ctx = build_ctx(p, wi, hi, r, &feat_src, &feat_tgt, &wgt, &lvl.hole);
        let mut qw = vec![0f32; n];
        let mut mats = vec![[1.0, 0.0, 0.0, 1.0]; n];
        for y in 0..hi {
            for x in 0..wi {
                let i = (y * wi + x) as usize;
                if !tmask[i] || !nnf[i].cost.is_finite() {
                    continue;
                }
                match eval(&ctx, x, y, &nnf[i]) {
                    Some((c, _)) => {
                        nnf[i].cost = c;
                        nnf[i].bias = [0.0; 3];
                        qw[i] = 1.0;
                        mats[i] = mat_of(nnf[i].rot, nnf[i].scale, nnf[i].flip);
                    }
                    None => nnf[i] = NONE,
                }
            }
        }
        let mut votes0 = vec![[0f32; 4]; n];
        compute_votes(&ctx, &nnf, &qw, &mats, &lvl.hole, threads, &mut votes0);
        for i in 0..n {
            if lvl.hole[i] && votes0[i][3] > 0.0 {
                est[i] = [votes0[i][0], votes0[i][1], votes0[i][2]];
            }
        }
        drop(ctx);
        grad_est_region(&est, w, h, &tmask, &mut feat_tgt);
    }

    let mut votes_out: Option<Vec<[f32; 4]>> = None;
    let mut votes = vec![[0f32; 4]; n];
    let mut energy = f32::INFINITY;

    for em in 0..em_iters {
        {
            let ctx = build_ctx(p, wi, hi, r, &feat_src, &feat_tgt, &wgt, &lvl.hole);
            for it in 0..pm_iters {
                let s = seed ^ ((em * 131 + it) as u64).wrapping_mul(0x51_7CC1_B727_220A);
                run_pm(&ctx, &tmask, &valid, &mut nnf, ty0, ty1, threads, em * pm_iters + it, s);
            }
            // similarity weights (Wexler): sigma^2 = 75th percentile of the patch costs
            let mut costs: Vec<f32> = (0..n).filter(|&i| tmask[i] && nnf[i].cost.is_finite()).map(|i| nnf[i].cost).collect();
            if costs.is_empty() {
                return LevelOut { est, nnf: None, votes: None, energy: f32::INFINITY };
            }
            let cmin = costs.iter().cloned().fold(f32::INFINITY, f32::min);
            let k75 = (costs.len() * 3) / 4;
            let (_, p75, _) = costs.select_nth_unstable_by(k75, |a, b| a.total_cmp(b));
            let sigma2 = (*p75 - cmin).max(1.0);
            let mut qw = vec![0f32; n];
            let mut mats = vec![[1.0, 0.0, 0.0, 1.0]; n];
            for i in 0..n {
                if tmask[i] && nnf[i].cost.is_finite() {
                    qw[i] = (-(nnf[i].cost - cmin) / (2.0 * sigma2)).exp();
                    mats[i] = mat_of(nnf[i].rot, nnf[i].scale, nnf[i].flip);
                }
            }
            let last = finest && em + 1 == em_iters;
            let want: &[bool] = if last { &want_final } else { &lvl.hole };
            for v in votes.iter_mut() {
                *v = [0.0; 4];
            }
            compute_votes(&ctx, &nnf, &qw, &mats, want, threads, &mut votes);
            // M-step: write the new hole estimate
            for i in 0..n {
                if lvl.hole[i] && votes[i][3] > 0.0 {
                    est[i] = [votes[i][0], votes[i][1], votes[i][2]];
                }
            }
            if last {
                let (mut s, mut cnt) = (0f64, 0f64);
                for i in 0..n {
                    if lvl.hole[i] && nnf[i].cost.is_finite() {
                        s += nnf[i].cost as f64;
                        cnt += 1.0;
                    }
                }
                energy = if cnt > 0.0 { (s / cnt) as f32 } else { f32::INFINITY };
                votes_out = Some(votes.clone());
            }
        }
        grad_est_region(&est, w, h, &tmask, &mut feat_tgt);
    }
    LevelOut { est, nnf: Some(nnf), votes: votes_out, energy }
}

fn upsample_est(coarse: &[V3], cw: usize, ch: usize, fine: &Level) -> Vec<V3> {
    let mut out = fine.lab.clone();
    for y in 0..fine.h {
        for x in 0..fine.w {
            let i = y * fine.w + x;
            if !fine.hole[i] {
                continue;
            }
            let fx = (x as f32 + 0.5) / 2.0 - 0.5;
            let fy = (y as f32 + 0.5) / 2.0 - 0.5;
            let x0 = fx.floor();
            let y0 = fy.floor();
            let (tx, ty) = (fx - x0, fy - y0);
            let sx = |v: f32| (v as i32).clamp(0, cw as i32 - 1) as usize;
            let sy = |v: f32| (v as i32).clamp(0, ch as i32 - 1) as usize;
            let (xa, xb, ya, yb) = (sx(x0), sx(x0 + 1.0), sy(y0), sy(y0 + 1.0));
            for k in 0..3 {
                out[i][k] = (1.0 - tx) * (1.0 - ty) * coarse[ya * cw + xa][k]
                    + tx * (1.0 - ty) * coarse[ya * cw + xb][k]
                    + (1.0 - tx) * ty * coarse[yb * cw + xa][k]
                    + tx * ty * coarse[yb * cw + xb][k];
            }
        }
    }
    out
}

fn upsample_nnf(coarse: &[Match], cw: usize, ch: usize, fw: usize, fh: usize) -> Vec<Match> {
    let mut out = vec![NONE; fw * fh];
    for y in 0..fh {
        for x in 0..fw {
            let cx = (x / 2).min(cw - 1);
            let cy = (y / 2).min(ch - 1);
            let m = coarse[cy * cw + cx];
            if m.cost.is_finite() {
                let mut f = m;
                f.sx = m.sx * 2.0 + (x & 1) as f32;
                f.sy = m.sy * 2.0 + (y & 1) as f32;
                f.cost = 0.0; // placeholder: re-evaluated on first visit
                f.bias = [0.0; 3];
                out[y * fw + x] = f;
            }
        }
    }
    out
}

struct Synth {
    est: Vec<V3>,
    votes: Option<Vec<[f32; 4]>>,
    energy: f32,
}

fn synthesize(levels: &[Level], p: &Params, r: i32, seed: u64, threads: usize) -> Synth {
    let nl = levels.len();
    let mut est: Vec<V3> = Vec::new();
    let mut nnf: Option<(Vec<Match>, usize, usize)> = None;
    let mut last_votes = None;
    let mut energy = f32::INFINITY;
    for li in (0..nl).rev() {
        let lvl = &levels[li];
        let k = nl - 1 - li;
        let finest = li == 0;
        let level_est = if k == 0 {
            let mut e = lvl.lab.clone();
            if !criminisi(lvl, &mut e, r, threads) {
                // no usable exemplar: diffuse instead
                let free = lvl.hole.clone();
                let has: Vec<bool> = lvl.hole.iter().map(|&b| !b).collect();
                harmonic_solve(lvl.w, lvl.h, &free, &has, &mut e);
            }
            e
        } else {
            let prev = &levels[li + 1];
            upsample_est(&est, prev.w, prev.h, lvl)
        };
        let init = nnf.take().map(|(n, pw, ph)| upsample_nnf(&n, pw, ph, lvl.w, lvl.h));
        let em = if finest { 4 } else if k == 0 { 8 } else { 5 };
        let pm = if finest { 3 } else { 4 };
        let out = process_level(lvl, level_est, init, p, r, threads, em, pm, finest, seed.wrapping_add(li as u64 * 977));
        est = out.est;
        nnf = out.nnf.map(|n| (n, lvl.w, lvl.h));
        if finest {
            last_votes = out.votes;
            energy = out.energy;
        }
    }
    if !energy.is_finite() {
        energy = 1e9;
    }
    Synth { est, votes: last_votes, energy }
}

// ============================================================================================
// Seam removal (harmonic membrane == gradient-domain blending) and grain
// ============================================================================================

fn finalize(l0: &Level, s: &Synth, _threads: usize) -> Vec<V3> {
    let (w, h) = (l0.w, l0.h);
    let n = w * h;
    let mut out = s.est.clone();
    let Some(votes) = &s.votes else {
        return out;
    };
    // discrepancy between the synthesis and the real pixels in a thin ring
    let ring = ring_mask(&l0.hole, w, h, 2);
    let mut d = vec![[0f32; 3]; n];
    let mut has = vec![false; n];
    for i in 0..n {
        if ring[i] && votes[i][3] > 0.0 {
            for c in 0..3 {
                d[i][c] = l0.lab[i][c] - votes[i][c];
            }
            has[i] = true;
        }
    }
    // denoise the boundary data (5x5 mean over ring samples) so we transport illumination, not noise
    let mut ds = vec![[0f32; 3]; n];
    let mut has_s = vec![false; n];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let i = (y * w as i32 + x) as usize;
            if !has[i] {
                continue;
            }
            let mut acc = [0f32; 3];
            let mut cnt = 0f32;
            for yy in (y - 2).max(0)..=(y + 2).min(h as i32 - 1) {
                for xx in (x - 2).max(0)..=(x + 2).min(w as i32 - 1) {
                    let k = (yy * w as i32 + xx) as usize;
                    if has[k] {
                        for c in 0..3 {
                            acc[c] += d[k][c];
                        }
                        cnt += 1.0;
                    }
                }
            }
            ds[i] = [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt];
            has_s[i] = true;
        }
    }
    if !has_s.iter().any(|&b| b) {
        return out;
    }
    let free = l0.hole.clone();
    harmonic_solve(w, h, &free, &has_s, &mut ds);
    for i in 0..n {
        if l0.hole[i] {
            for c in 0..3 {
                out[i][c] += ds[i][c];
            }
        }
        out[i][0] = out[i][0].clamp(0.0, 100.0);
        out[i][1] = out[i][1].clamp(-128.0, 127.0);
        out[i][2] = out[i][2].clamp(-128.0, 127.0);
    }
    out
}

fn blur3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let k = [1.0f32, 2.0, 1.0];
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0.0;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as i32 + j as i32 - 1).clamp(0, w as i32 - 1) as usize;
                a += kv * src[y * w + xx];
            }
            tmp[y * w + x] = a * 0.25;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0.0;
            for (j, kv) in k.iter().enumerate() {
                let yy = (y as i32 + j as i32 - 1).clamp(0, h as i32 - 1) as usize;
                a += kv * tmp[yy * w + x];
            }
            out[y * w + x] = a * 0.25;
        }
    }
    out
}

fn mad_sigma(v: &mut Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    for x in v.iter_mut() {
        *x = x.abs();
    }
    let k = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *m / 0.6745
}

/// Re-inject sensor/film grain so the fill has the same high-frequency energy as its surroundings.
fn match_grain(lab: &mut [V3], hole: &[bool], w: usize, h: usize, seed: u64) {
    let (wi, hi) = (w as i32, h as i32);
    let (mut hx0, mut hy0, mut hx1, mut hy1) = (wi, hi, 0, 0);
    for y in 0..hi {
        for x in 0..wi {
            if hole[(y * wi + x) as usize] {
                hx0 = hx0.min(x);
                hy0 = hy0.min(y);
                hx1 = hx1.max(x);
                hy1 = hy1.max(y);
            }
        }
    }
    let m_out = 28;
    let m_in = 4;
    let mut rng = Rng::new(seed);
    // white noise plane shared by channels with independent draws
    for ch in 0..3 {
        let plane: Vec<f32> = lab.iter().map(|v| v[ch]).collect();
        let bl = blur3(&plane, w, h);
        let hf: Vec<f32> = (0..w * h).map(|i| plane[i] - bl[i]).collect();
        let mut ring_s = Vec::new();
        let mut hole_s = Vec::new();
        for y in 0..hi {
            for x in 0..wi {
                let i = (y * wi + x) as usize;
                if hole[i] {
                    hole_s.push(hf[i]);
                } else if x >= hx0 - m_out
                    && x <= hx1 + m_out
                    && y >= hy0 - m_out
                    && y <= hy1 + m_out
                    && !(x >= hx0 - m_in && x <= hx1 + m_in && y >= hy0 - m_in && y <= hy1 + m_in)
                {
                    ring_s.push(hf[i]);
                }
            }
        }
        if ring_s.len() < 64 || hole_s.len() < 64 {
            continue;
        }
        let sr = mad_sigma(&mut ring_s);
        let sh = mad_sigma(&mut hole_s);
        if sr <= sh * 1.1 {
            continue;
        }
        let add = (sr * sr - sh * sh).sqrt();
        let noise: Vec<f32> = (0..w * h).map(|_| rng.gauss()).collect();
        let nb = blur3(&noise, w, h);
        let mut nh: Vec<f32> = (0..w * h).filter(|&i| hole[i]).map(|i| noise[i] - nb[i]).collect();
        let sn = mad_sigma(&mut nh).max(1e-6);
        let scale = add / sn;
        for i in 0..w * h {
            if hole[i] {
                lab[i][ch] += scale * noise[i];
            }
        }
    }
}

// ============================================================================================
// CLI
// ============================================================================================

fn usage() -> ! {
    eprintln!(
        "usage: inpaint <input> <output> <x> <y> <w> <h> [--grow N] [--mask FILE] [--candidates N] [--patch R]\n\
         \x20              [--rotation DEG] [--scale F] [--mirror] [--no-color-adapt] [--no-grain]\n\
         \x20              [--context PX] [--seed N] [--threads N] [--quiet]"
    );
    std::process::exit(2);
}

fn save_image(img: &RgbaImage, path: &Path) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("png").to_ascii_lowercase();
    if ext == "jpg" || ext == "jpeg" {
        let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(f), 97);
        enc.encode_image(&rgb).map_err(|e| e.to_string())
    } else {
        img.save(path).map_err(|e| e.to_string())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 6 {
        usage();
    }
    let num = |s: &str| -> i32 { s.parse::<f32>().unwrap_or_else(|_| usage()).round() as i32 };
    let input = &args[0];
    let output = &args[1];
    let bbox = Bbox { x: num(&args[2]), y: num(&args[3]), w: num(&args[4]), h: num(&args[5]) };
    let mut p = Params::default();
    let mut mask_path: Option<String> = None;
    let mut i = 6;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> String {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| usage())
        };
        match a {
            "--grow" => p.grow = val().parse().unwrap_or_else(|_| usage()),
            "--mask" => mask_path = Some(val()),
            "--candidates" => p.candidates = val().parse().unwrap_or_else(|_| usage()),
            "--patch" => p.patch_radius = val().parse().unwrap_or_else(|_| usage()),
            "--rotation" => p.max_rotation_deg = val().parse().unwrap_or_else(|_| usage()),
            "--scale" => p.scale_range = val().parse().unwrap_or_else(|_| usage()),
            "--mirror" => p.mirror = true,
            "--no-color-adapt" => p.color_adapt = false,
            "--no-grain" => p.grain = false,
            "--context" => p.context = Some(val().parse().unwrap_or_else(|_| usage())),
            "--seed" => p.seed = val().parse().unwrap_or_else(|_| usage()),
            "--threads" => p.threads = val().parse().unwrap_or_else(|_| usage()),
            "--quiet" => p.verbose = false,
            _ => usage(),
        }
        i += 1;
    }
    let img = match image::open(input) {
        Ok(i) => i.to_rgba8(),
        Err(e) => {
            eprintln!("cannot read {}: {}", input, e);
            std::process::exit(1);
        }
    };
    let extra = mask_path.map(|mp| {
        let m = image::open(&mp).unwrap_or_else(|e| {
            eprintln!("cannot read mask {}: {}", mp, e);
            std::process::exit(1);
        });
        let m = m.to_luma8();
        if m.width() != img.width() || m.height() != img.height() {
            eprintln!("mask must have the same size as the image");
            std::process::exit(1);
        }
        m.pixels().map(|p| p.0[0] > 127).collect::<Vec<bool>>()
    });
    match inpaint_rgba(&img, bbox, extra.as_deref(), &p) {
        Ok(out) => {
            if let Err(e) = save_image(&out, Path::new(output)) {
                eprintln!("cannot write {}: {}", output, e);
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("inpaint failed: {}", e);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Diagonal stripes + gradient: the fill must continue the stripes and keep the border seamless.
    #[test]
    fn fills_stripes_without_seam() {
        let (w, h) = (160u32, 120u32);
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let s = (((x + y) / 8) % 2) as f32;
                let v = (60.0 + 120.0 * s + x as f32 * 0.2) as u8;
                img.put_pixel(x, y, Rgba([v, v / 2 + 30, 255 - v, 255]));
            }
        }
        let p = Params { verbose: false, candidates: 1, ..Params::default() };
        let out = inpaint_rgba(&img, Bbox { x: 60, y: 40, w: 40, h: 30 }, None, &p).unwrap();
        let mut err = 0f32;
        for y in 40..70 {
            for x in 60..100 {
                let (a, b) = (img.get_pixel(x, y).0, out.get_pixel(x, y).0);
                err += (a[0] as f32 - b[0] as f32).abs();
            }
        }
        assert!(err / 1200.0 < 40.0, "mean abs error {}", err / 1200.0);
    }
}

// ============================================================================================
// Kroma bridge — glue only. The algorithm above is unchanged.
// ============================================================================================

/// One agent-facing knob for fill quality. Maps to the three v2 knobs that
/// control synthesis cost/scope; the algorithm itself is unchanged.
pub fn params_for_precision(precision: &str) -> Params {
    let mut p = Params {
        verbose: false,
        ..Params::default()
    };
    match precision.trim().to_ascii_lowercase().as_str() {
        "high" | "best" => {
            p.candidates = 8;
            p.context = Some(45);
            p.grow = 6;
        }
        "medium" | "balanced" => {
            p.candidates = 4;
            p.context = Some(96);
            p.grow = 4;
        }
        _ => {
            // low / default: original Params::default(), cheapest path
        }
    }
    p
}

/// Kroma-facing adaptor for the engine's `content_aware_fill(img, hole)` contract.
/// `hole` is a full-size 0/255 mask; v2 expects a bbox plus an optional bool mask.
/// A 1x1 bbox at the first masked pixel is enough — `inpaint_rgba` unions it with
/// the full mask, so exactly the masked pixels are filled.
pub fn content_aware_fill_precise(img: &mut RgbaImage, hole: &[u8], precision: &str) {
    let (w, h) = img.dimensions();
    let wi = w as usize;
    let hi = h as usize;
    if w == 0 || h == 0 || hole.len() < wi * hi {
        return;
    }
    // Sizeable holes: the MI-GAN model reconstructs them far better than patch
    // synthesis. Tiny holes stay on the classic path (just as good, much cheaper).
    if super::inpaint_model::should_use(hole, w, h) && super::inpaint_model::fill(img, hole) {
        return;
    }
    let mut extra = vec![false; wi * hi];
    let mut first = None;
    for (i, &v) in hole.iter().enumerate() {
        if v != 0 {
            extra[i] = true;
            if first.is_none() {
                first = Some((i % wi, i / wi));
            }
        }
    }
    let (fx, fy) = match first {
        Some(p) => p,
        None => return,
    };
    let params = params_for_precision(precision);
    let bbox = Bbox {
        x: fx as i32,
        y: fy as i32,
        w: 1,
        h: 1,
    };
    if let Ok(out) = inpaint_rgba(img, bbox, Some(&extra), &params) {
        *img = out;
    }
}

/// Default (low) path used by background-fill ops that have no precision arg.
pub fn content_aware_fill(img: &mut RgbaImage, hole: &[u8]) {
    content_aware_fill_precise(img, hole, "low");
}
