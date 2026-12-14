use image::{imageops, Rgba, RgbaImage};

#[inline]
fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) * 0.5;
    if (max - min).abs() < 1e-6 {
        return (0.0, 0.0, l);
    }
    let d = max - min;
    let s = if l > 0.5 {
        d / (2.0 - max - min)
    } else {
        d / (max + min)
    };
    let mut h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    (h, s, l)
}

#[inline]
fn hue_to_rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 0.5 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    p
}

#[inline]
fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    if s <= 1e-6 {
        return (l, l, l);
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    (
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    )
}

pub struct AdjustParams {
    pub brightness: f32, // -1..1 (0)
    pub contrast: f32,   // 0..3 (1)
    pub saturation: f32, // 0..3 (1)
    pub exposure: f32,   // -3..3 (0)
    pub warmth: f32,     // -1..1 (0)
    pub vibrance: f32,   // -1..1 (0)
    pub hue: f32,        // -180..180 deg (0)
    pub lightness: f32,  // -1..1 (0)
    pub shadows: f32,    // -1..1 (0)
    pub highlights: f32, // -1..1 (0)
    pub gamma: f32,      // 0.1..4.0 (1)
    pub black_pt: f32,   // 0..250 (0)
    pub white_pt: f32,   // 5..255 (255)
    pub tint: f32,       // -1..1 green-magenta (0)
}

impl Default for AdjustParams {
    fn default() -> Self {
        Self {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            exposure: 0.0,
            warmth: 0.0,
            vibrance: 0.0,
            hue: 0.0,
            lightness: 0.0,
            shadows: 0.0,
            highlights: 0.0,
            gamma: 1.0,
            black_pt: 0.0,
            white_pt: 255.0,
            tint: 0.0,
        }
    }
}

pub fn adjust_advanced(img: &mut RgbaImage, p: &AdjustParams) {
    let exp_mult = 2.0f32.powf(p.exposure);
    let inv_gamma = 1.0 / p.gamma.clamp(0.1, 4.0);
    let bp = p.black_pt.clamp(0.0, 250.0) / 255.0;
    let wp = (p.white_pt.clamp(5.0, 255.0) / 255.0).max(bp + 0.01);
    let lvl_span = wp - bp;

    for px in img.pixels_mut() {
        let mut r = ((px[0] as f32 / 255.0 - bp) / lvl_span).clamp(0.0, 1.0);
        let mut g = ((px[1] as f32 / 255.0 - bp) / lvl_span).clamp(0.0, 1.0);
        let mut b = ((px[2] as f32 / 255.0 - bp) / lvl_span).clamp(0.0, 1.0);

        // Exposure + Brightness
        r = r * exp_mult + p.brightness;
        g = g * exp_mult + p.brightness;
        b = b * exp_mult + p.brightness;

        // Gamma
        if (p.gamma - 1.0).abs() > 1e-4 {
            r = r.clamp(0.0, 1.0).powf(inv_gamma);
            g = g.clamp(0.0, 1.0).powf(inv_gamma);
            b = b.clamp(0.0, 1.0).powf(inv_gamma);
        }

        // Shadows & Highlights recovery
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        if p.shadows.abs() > 1e-4 {
            let s_weight = (1.0 - luma).powi(2);
            let delta = p.shadows * 0.35 * s_weight;
            r += delta;
            g += delta;
            b += delta;
        }
        if p.highlights.abs() > 1e-4 {
            let h_weight = luma.powi(2);
            let delta = p.highlights * 0.35 * h_weight;
            r += delta;
            g += delta;
            b += delta;
        }

        // Contrast
        r = (r - 0.5) * p.contrast + 0.5;
        g = (g - 0.5) * p.contrast + 0.5;
        b = (b - 0.5) * p.contrast + 0.5;

        // Warmth & Tint
        if p.warmth.abs() > 1e-4 {
            r += p.warmth * 0.12;
            b -= p.warmth * 0.12;
        }
        if p.tint.abs() > 1e-4 {
            g -= p.tint * 0.10;
            r += p.tint * 0.05;
            b += p.tint * 0.05;
        }

        r = r.clamp(0.0, 1.0);
        g = g.clamp(0.0, 1.0);
        b = b.clamp(0.0, 1.0);

        // Hue / Lightness / Saturation / Vibrance
        if p.hue.abs() > 1e-3 || p.lightness.abs() > 1e-4 || p.vibrance.abs() > 1e-4 {
            let (mut h, mut s, mut l) = rgb_to_hsl(r, g, b);
            h = (h + p.hue / 360.0).rem_euclid(1.0);
            l = (l + p.lightness * 0.5).clamp(0.0, 1.0);
            if p.vibrance.abs() > 1e-4 {
                // Boost muted colors while protecting near-neutral grays (s ≈ 0) and already-saturated pixels
                let boost = p.vibrance * s * (1.0 - s) * 2.2;
                s = (s + boost).clamp(0.0, 1.0);
            }
            (r, g, b) = hsl_to_rgb(h, s, l);
        }

        if (p.saturation - 1.0).abs() > 1e-4 {
            let lu = 0.299 * r + 0.587 * g + 0.114 * b;
            r = lu + (r - lu) * p.saturation;
            g = lu + (g - lu) * p.saturation;
            b = lu + (b - lu) * p.saturation;
        }

        px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
}

pub fn auto_color(img: &mut RgbaImage, mode: &str) -> Result<(), String> {
    let mut hr = [0u64; 256];
    let mut hg = [0u64; 256];
    let mut hb = [0u64; 256];
    let mut hl = [0u64; 256];
    let total = (img.width() as u64 * img.height() as u64).max(1);

    for px in img.pixels() {
        hr[px[0] as usize] += 1;
        hg[px[1] as usize] += 1;
        hb[px[2] as usize] += 1;
        let l = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32)
            .round()
            .clamp(0.0, 255.0) as usize;
        hl[l] += 1;
    }

    let percentile_bounds = |hist: &[u64; 256], clip_pct: f64| -> (f32, f32) {
        let cut = (total as f64 * clip_pct) as u64;
        let mut acc = 0u64;
        let mut lo = 0usize;
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            if acc >= cut {
                lo = i;
                break;
            }
        }
        acc = 0;
        let mut hi = 255usize;
        for (i, &c) in hist.iter().enumerate().rev() {
            acc += c;
            if acc >= cut {
                hi = i;
                break;
            }
        }
        (lo as f32, (hi.max(lo + 1)) as f32)
    };

    match mode.to_lowercase().as_str() {
        "levels" => {
            let (r0, r1) = percentile_bounds(&hr, 0.005);
            let (g0, g1) = percentile_bounds(&hg, 0.005);
            let (b0, b1) = percentile_bounds(&hb, 0.005);
            for px in img.pixels_mut() {
                px[0] = (((px[0] as f32 - r0) / (r1 - r0)) * 255.0).clamp(0.0, 255.0) as u8;
                px[1] = (((px[1] as f32 - g0) / (g1 - g0)) * 255.0).clamp(0.0, 255.0) as u8;
                px[2] = (((px[2] as f32 - b0) / (b1 - b0)) * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
        "contrast" => {
            let (l0, l1) = percentile_bounds(&hl, 0.005);
            let scale = 255.0 / (l1 - l0);
            for px in img.pixels_mut() {
                for c in 0..3 {
                    px[c] = ((px[c] as f32 - l0) * scale).clamp(0.0, 255.0) as u8;
                }
            }
        }
        "wb" | "white_balance" => {
            // Gray-world white balance
            let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
            for px in img.pixels() {
                sr += px[0] as u64;
                sg += px[1] as u64;
                sb += px[2] as u64;
            }
            let mr = (sr as f32 / total as f32).max(1.0);
            let mg = (sg as f32 / total as f32).max(1.0);
            let mb = (sb as f32 / total as f32).max(1.0);
            let avg = (mr + mg + mb) / 3.0;
            let (kr, kg, kb) = (avg / mr, avg / mg, avg / mb);
            for px in img.pixels_mut() {
                px[0] = (px[0] as f32 * kr).clamp(0.0, 255.0) as u8;
                px[1] = (px[1] as f32 * kg).clamp(0.0, 255.0) as u8;
                px[2] = (px[2] as f32 * kb).clamp(0.0, 255.0) as u8;
            }
        }
        _ => return Err(format!("Unknown auto_color mode '{mode}'; use levels|contrast|wb")),
    }
    Ok(())
}

pub fn replace_color(img: &mut RgbaImage, from: Rgba<u8>, to: Rgba<u8>, tol: f32) {
    let (fh, fs, _) = rgb_to_hsl(from[0] as f32 / 255.0, from[1] as f32 / 255.0, from[2] as f32 / 255.0);
    let (th, ts, tl) = rgb_to_hsl(to[0] as f32 / 255.0, to[1] as f32 / 255.0, to[2] as f32 / 255.0);
    let max_d = tol.max(5.0);

    for px in img.pixels_mut() {
        let dr = px[0] as f32 - from[0] as f32;
        let dg = px[1] as f32 - from[1] as f32;
        let db = px[2] as f32 - from[2] as f32;
        let dist = (dr * dr + dg * dg + db * db).sqrt();
        if dist < max_d * 1.6 {
            let w = (1.0 - (dist / (max_d * 1.6))).clamp(0.0, 1.0);
            let (ph, ps, pl) = rgb_to_hsl(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let new_h = if fs < 0.08 { th } else { (ph + (th - fh) * w).rem_euclid(1.0) };
            let new_s = ps + (ts - ps) * w;
            let new_l = if fs < 0.08 { pl + (tl - pl) * w * 0.5 } else { pl };
            let (nr, ng, nb) = hsl_to_rgb(new_h, new_s, new_l);
            px[0] = (nr * 255.0).round() as u8;
            px[1] = (ng * 255.0).round() as u8;
            px[2] = (nb * 255.0).round() as u8;
        }
    }
}

pub fn apply_cube_lut(img: &mut RgbaImage, path: &str, strength: f32) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read LUT '{path}': {e}"))?;
    let mut size = 0usize;
    let mut table: Vec<[f32; 3]> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("TITLE") || t.starts_with("DOMAIN_") {
            continue;
        }
        if let Some(rest) = t.strip_prefix("LUT_3D_SIZE") {
            size = rest.trim().parse::<usize>().map_err(|_| "Invalid LUT_3D_SIZE".to_string())?;
            continue;
        }
        let parts: Vec<f32> = t.split_whitespace().filter_map(|s| s.parse::<f32>().ok()).collect();
        if parts.len() == 3 {
            table.push([parts[0], parts[1], parts[2]]);
        }
    }
    if size < 2 || table.len() != size * size * size {
        return Err(format!("Invalid .cube 3D LUT '{path}' (size={size}, entries={})", table.len()));
    }
    let s = strength.clamp(0.0, 1.0);
    let max_i = (size - 1) as f32;
    let idx = |r: usize, g: usize, b: usize| -> [f32; 3] { table[(b * size + g) * size + r] };

    for px in img.pixels_mut() {
        let rf = (px[0] as f32 / 255.0) * max_i;
        let gf = (px[1] as f32 / 255.0) * max_i;
        let bf = (px[2] as f32 / 255.0) * max_i;
        let (r0, g0, b0) = ((rf.floor() as usize).min(size - 2), (gf.floor() as usize).min(size - 2), (bf.floor() as usize).min(size - 2));
        let (dr, dg, db) = (rf - r0 as f32, gf - g0 as f32, bf - b0 as f32);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let c000 = idx(r0, g0, b0)[c];
            let c100 = idx(r0 + 1, g0, b0)[c];
            let c010 = idx(r0, g0 + 1, b0)[c];
            let c110 = idx(r0 + 1, g0 + 1, b0)[c];
            let c001 = idx(r0, g0, b0 + 1)[c];
            let c101 = idx(r0 + 1, g0, b0 + 1)[c];
            let c011 = idx(r0, g0 + 1, b0 + 1)[c];
            let c111 = idx(r0 + 1, g0 + 1, b0 + 1)[c];

            let c00 = c000 + (c100 - c000) * dr;
            let c10 = c010 + (c110 - c010) * dr;
            let c01 = c001 + (c101 - c001) * dr;
            let c11 = c011 + (c111 - c011) * dr;
            let c0 = c00 + (c10 - c00) * dg;
            let c1 = c01 + (c11 - c01) * dg;
            out[c] = c0 + (c1 - c0) * db;
        }
        for c in 0..3 {
            let orig = px[c] as f32 / 255.0;
            let blended = orig * (1.0 - s) + out[c] * s;
            px[c] = (blended.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(())
}

pub fn apply_fx(
    img: &RgbaImage,
    kind: &str,
    amount: f32,
    angle: f32,
    color_a: Option<Rgba<u8>>,
    color_b: Option<Rgba<u8>>,
) -> Result<RgbaImage, String> {
    let (w, h) = img.dimensions();
    let mut out = img.clone();

    match kind.to_lowercase().as_str() {
        "sepia" => {
            let s = amount.clamp(0.0, 1.0);
            for px in out.pixels_mut() {
                let (r, g, b) = (px[0] as f32, px[1] as f32, px[2] as f32);
                let sr = (0.393 * r + 0.769 * g + 0.189 * b).min(255.0);
                let sg = (0.349 * r + 0.686 * g + 0.168 * b).min(255.0);
                let sb = (0.272 * r + 0.534 * g + 0.131 * b).min(255.0);
                px[0] = (r * (1.0 - s) + sr * s).round() as u8;
                px[1] = (g * (1.0 - s) + sg * s).round() as u8;
                px[2] = (b * (1.0 - s) + sb * s).round() as u8;
            }
        }
        "invert" | "negative" => {
            for px in out.pixels_mut() {
                px[0] = 255 - px[0];
                px[1] = 255 - px[1];
                px[2] = 255 - px[2];
            }
        }
        "posterize" => {
            let levels = amount.round().clamp(2.0, 32.0);
            let step = 255.0 / (levels - 1.0);
            for px in out.pixels_mut() {
                for c in 0..3 {
                    let q = ((px[c] as f32 / step).round() * step).clamp(0.0, 255.0);
                    px[c] = q as u8;
                }
            }
        }
        "threshold" => {
            let t = amount.clamp(0.0, 255.0);
            for px in out.pixels_mut() {
                let luma = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
                let v = if luma >= t { 255 } else { 0 };
                px[0] = v;
                px[1] = v;
                px[2] = v;
            }
        }
        "duotone" => {
            let dark = color_a.unwrap_or(Rgba([15, 23, 42, 255]));
            let light = color_b.unwrap_or(Rgba([255, 213, 79, 255]));
            for px in out.pixels_mut() {
                let t = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
                for c in 0..3 {
                    px[c] = (dark[c] as f32 * (1.0 - t) + light[c] as f32 * t).round() as u8;
                }
            }
        }
        "pixelate" | "mosaic" => {
            let bs = (amount.round() as u32).clamp(2, 128);
            for by in (0..h).step_by(bs as usize) {
                for bx in (0..w).step_by(bs as usize) {
                    let bw = bs.min(w - bx);
                    let bh = bs.min(h - by);
                    let (mut sr, mut sg, mut sb, mut sa) = (0u64, 0u64, 0u64, 0u64);
                    let cnt = (bw * bh) as u64;
                    for y in by..by + bh {
                        for x in bx..bx + bw {
                            let p = img.get_pixel(x, y).0;
                            sr += p[0] as u64;
                            sg += p[1] as u64;
                            sb += p[2] as u64;
                            sa += p[3] as u64;
                        }
                    }
                    let avg = Rgba([(sr / cnt) as u8, (sg / cnt) as u8, (sb / cnt) as u8, (sa / cnt) as u8]);
                    for y in by..by + bh {
                        for x in bx..bx + bw {
                            out.put_pixel(x, y, avg);
                        }
                    }
                }
            }
        }
        "grain" | "noise" => {
            let str_v = amount.clamp(0.0, 100.0);
            let mut seed = 0x1234_5678u32;
            for px in out.pixels_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = (((seed >> 16) as f32 / 65535.0) - 0.5) * 2.0 * str_v;
                for c in 0..3 {
                    px[c] = (px[c] as f32 + n).clamp(0.0, 255.0).round() as u8;
                }
            }
        }
        "chromatic" => {
            let shift = (amount.round() as i32).clamp(1, 40);
            for y in 0..h {
                for x in 0..w {
                    let rx = (x as i32 + shift).clamp(0, w as i32 - 1) as u32;
                    let bx = (x as i32 - shift).clamp(0, w as i32 - 1) as u32;
                    let r = img.get_pixel(rx, y).0[0];
                    let g = img.get_pixel(x, y).0[1];
                    let b = img.get_pixel(bx, y).0[2];
                    let a = img.get_pixel(x, y).0[3];
                    out.put_pixel(x, y, Rgba([r, g, b, a]));
                }
            }
        }
        "high_pass" => {
            let blurred = imageops::blur(img, amount.max(1.0));
            for (x, y, px) in out.enumerate_pixels_mut() {
                let bp = blurred.get_pixel(x, y).0;
                for c in 0..3 {
                    px[c] = (128.0 + px[c] as f32 - bp[c] as f32).clamp(0.0, 255.0).round() as u8;
                }
            }
        }
        "emboss" => {
            let s = amount.clamp(0.2, 3.0);
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    let p0 = img.get_pixel(x - 1, y - 1).0;
                    let p1 = img.get_pixel(x + 1, y + 1).0;
                    let mut res = [0u8; 4];
                    for c in 0..3 {
                        res[c] = (128.0 + (p1[c] as f32 - p0[c] as f32) * s).clamp(0.0, 255.0) as u8;
                    }
                    res[3] = img.get_pixel(x, y).0[3];
                    out.put_pixel(x, y, Rgba(res));
                }
            }
        }
        "halftone" => {
            let cell = (amount.round() as u32).clamp(4, 32);
            let half = cell as f32 * 0.5;
            out = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
            for by in (0..h).step_by(cell as usize) {
                for bx in (0..w).step_by(cell as usize) {
                    let bw = cell.min(w - bx);
                    let bh = cell.min(h - by);
                    let mut sum_l = 0.0f32;
                    for y in by..by + bh {
                        for x in bx..bx + bw {
                            let p = img.get_pixel(x, y).0;
                            sum_l += (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0;
                        }
                    }
                    let avg_l = sum_l / (bw * bh) as f32;
                    let rad = (1.0 - avg_l).sqrt() * half * 1.15;
                    let cx = bx as f32 + half;
                    let cy = by as f32 + half;
                    for y in by..by + bh {
                        for x in bx..bx + bw {
                            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                            if d <= rad {
                                out.put_pixel(x, y, Rgba([20, 20, 20, 255]));
                            }
                        }
                    }
                }
            }
        }
        "motion_blur" => {
            let dist = (amount.round() as i32).clamp(2, 60);
            let rad = angle.to_radians();
            let dx = rad.cos();
            let dy = rad.sin();
            let samples = dist.min(31) | 1;
            let half = samples / 2;
            for y in 0..h {
                for x in 0..w {
                    let (mut sr, mut sg, mut sb, mut sa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for s in -half..=half {
                        let sx = (x as f32 + s as f32 * dx).round().clamp(0.0, w as f32 - 1.0) as u32;
                        let sy = (y as f32 + s as f32 * dy).round().clamp(0.0, h as f32 - 1.0) as u32;
                        let p = img.get_pixel(sx, sy).0;
                        sr += p[0] as f32;
                        sg += p[1] as f32;
                        sb += p[2] as f32;
                        sa += p[3] as f32;
                    }
                    let n = samples as f32;
                    out.put_pixel(x, y, Rgba([(sr / n) as u8, (sg / n) as u8, (sb / n) as u8, (sa / n) as u8]));
                }
            }
        }
        "radial_blur" => {
            let strength = amount.clamp(0.01, 0.5);
            let cx = w as f32 * 0.5;
            let cy = h as f32 * 0.5;
            let samples = 11i32;
            for y in 0..h {
                for x in 0..w {
                    let vx = x as f32 - cx;
                    let vy = y as f32 - cy;
                    let (mut sr, mut sg, mut sb, mut sa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for s in 0..samples {
                        let t = (s as f32 / (samples - 1) as f32 - 0.5) * strength;
                        let sx = (cx + vx * (1.0 + t)).round().clamp(0.0, w as f32 - 1.0) as u32;
                        let sy = (cy + vy * (1.0 + t)).round().clamp(0.0, h as f32 - 1.0) as u32;
                        let p = img.get_pixel(sx, sy).0;
                        sr += p[0] as f32;
                        sg += p[1] as f32;
                        sb += p[2] as f32;
                        sa += p[3] as f32;
                    }
                    let n = samples as f32;
                    out.put_pixel(x, y, Rgba([(sr / n) as u8, (sg / n) as u8, (sb / n) as u8, (sa / n) as u8]));
                }
            }
        }
        _ => {
            return Err(format!(
                "Unknown fx '{kind}'; use sepia|invert|posterize|threshold|duotone|pixelate|grain|chromatic|high_pass|emboss|halftone|motion_blur|radial_blur"
            ))
        }
    }
    Ok(out)
}
