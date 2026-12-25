use image::{
    imageops::{self, FilterType},
    GrayImage, Luma, Rgba, RgbaImage,
};

/// Dilates a binary/soft mask (>= thresh) by `radius` pixels so anti-aliased subject halos
/// are excluded from background sampling without touching distant areas.
pub fn build_hole_mask(mask: &GrayImage, w: u32, h: u32, thresh: u8, dilate_r: i32) -> Vec<u8> {
    let resized;
    let m = if mask.dimensions() != (w, h) {
        resized = imageops::resize(mask, w, h, FilterType::Triangle);
        &resized
    } else {
        mask
    };

    let len = (w * h) as usize;
    let mut base = vec![0u8; len];
    for y in 0..h {
        for x in 0..w {
            if m.get_pixel(x, y).0[0] >= thresh {
                base[(y * w + x) as usize] = 255;
            }
        }
    }

    if dilate_r <= 0 {
        return base;
    }

    let mut out = base.clone();
    let r2 = dilate_r * dilate_r;
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            if base[(y as u32 * w + x as u32) as usize] == 255 {
                continue;
            }
            'search: for dy in -dilate_r..=dilate_r {
                let ny = y + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -dilate_r..=dilate_r {
                    if dx * dx + dy * dy > r2 {
                        continue;
                    }
                    let nx = x + dx;
                    if nx >= 0
                        && nx < w as i32
                        && base[(ny as u32 * w + nx as u32) as usize] == 255
                    {
                        out[(y as u32 * w + x as u32) as usize] = 255;
                        break 'search;
                    }
                }
            }
        }
    }
    out
}

/// Estimates whether the background surrounding the hole is textured/busy (true)
/// vs. uniform or smooth studio gradient (false).
pub fn is_textured_background(img: &RgbaImage, hole: &[u8]) -> bool {
    let (w, h) = img.dimensions();
    let mut grad_sum = 0u64;
    let mut count = 0u64;
    let step = ((w.max(h)) / 180).max(1) as usize;

    for y in (1..h.saturating_sub(1) as usize).step_by(step) {
        for x in (1..w.saturating_sub(1) as usize).step_by(step) {
            let idx = y * w as usize + x;
            if hole[idx] != 0 || hole[idx + 1] != 0 || hole[idx + w as usize] != 0 {
                continue;
            }
            let p = img.get_pixel(x as u32, y as u32).0;
            let pr = img.get_pixel(x as u32 + 1, y as u32).0;
            let pd = img.get_pixel(x as u32, y as u32 + 1).0;
            let gx = (p[0] as i32 - pr[0] as i32).abs()
                + (p[1] as i32 - pr[1] as i32).abs()
                + (p[2] as i32 - pr[2] as i32).abs();
            let gy = (p[0] as i32 - pd[0] as i32).abs()
                + (p[1] as i32 - pd[1] as i32).abs()
                + (p[2] as i32 - pd[2] as i32).abs();
            grad_sum += (gx + gy) as u64;
            count += 1;
        }
    }

    if count == 0 {
        return false;
    }
    (grad_sum as f32 / count as f32) > 1.5
}

/// Fast harmonic diffusion (used only for explicit fill="smooth").
pub fn harmonic_fill(img: &mut RgbaImage, hole: &[u8], iters: usize) {
    let (w, h) = img.dimensions();
    let wi = w as usize;
    let hi = h as usize;
    let mut buf: Vec<[f32; 3]> = img
        .pixels()
        .map(|p| [p.0[0] as f32, p.0[1] as f32, p.0[2] as f32])
        .collect();

    for y in 0..hi {
        let mut x = 0usize;
        while x < wi {
            if hole[y * wi + x] != 0 {
                let start = x;
                while x < wi && hole[y * wi + x] != 0 {
                    x += 1;
                }
                let end = x;
                let left = if start > 0 {
                    buf[y * wi + start - 1]
                } else if end < wi {
                    buf[y * wi + end]
                } else {
                    buf[y * wi]
                };
                let right = if end < wi { buf[y * wi + end] } else { left };
                let span = (end - start).max(1) as f32;
                for mx in start..end {
                    let t = (mx - start) as f32 / span;
                    for c in 0..3 {
                        buf[y * wi + mx][c] = left[c] * (1.0 - t) + right[c] * t;
                    }
                }
            } else {
                x += 1;
            }
        }
    }

    for _ in 0..iters {
        for y in 1..hi.saturating_sub(1) {
            for x in 1..wi.saturating_sub(1) {
                let idx = y * wi + x;
                if hole[idx] == 0 {
                    continue;
                }
                for c in 0..3 {
                    buf[idx][c] = 0.25
                        * (buf[idx - 1][c]
                            + buf[idx + 1][c]
                            + buf[idx - wi][c]
                            + buf[idx + wi][c]);
                }
            }
        }
    }

    for (i, px) in img.pixels_mut().enumerate() {
        if hole[i] != 0 {
            px.0[0] = buf[i][0].round().clamp(0.0, 255.0) as u8;
            px.0[1] = buf[i][1].round().clamp(0.0, 255.0) as u8;
            px.0[2] = buf[i][2].round().clamp(0.0, 255.0) as u8;
            px.0[3] = 255;
        }
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    #[inline]
    fn gen_range(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u32() % (hi - lo) as u32) as i32
    }
}

#[inline]
fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Stage 1: Absorbs both 1..3px orphaned flyaway hairs and soft translucent strand clusters
/// extending into smooth backgrounds, then seals any enclosed pinholes inside `hole`.
fn absorb_thin_remnants(img: &RgbaImage, base_hole: &[u8]) -> Vec<u8> {
    let (wu, hu) = img.dimensions();
    let w = wu as i32;
    let h = hu as i32;
    let len = (w * h) as usize;
    let mut hole = base_hole.to_vec();
    if w < 32 || h < 32 {
        return hole;
    }

    let rgb: Vec<[f32; 3]> = img
        .pixels()
        .map(|p| [p.0[0] as f32, p.0[1] as f32, p.0[2] as f32])
        .collect();

    let mut lum_grad = vec![0.0f32; len];
    for y in 0..h {
        for x in 0..w {
            let p = rgb[(y * w + x) as usize];
            let pr = rgb[(y * w + (x + 1).min(w - 1)) as usize];
            let pd = rgb[((y + 1).min(h - 1) * w + x) as usize];
            let l = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            let lr = 0.299 * pr[0] + 0.587 * pr[1] + 0.114 * pr[2];
            let ld = 0.299 * pd[0] + 0.587 * pd[1] + 0.114 * pd[2];
            lum_grad[(y * w + x) as usize] = (l - lr).abs() + (l - ld).abs();
        }
    }

    let max_ext = (w.max(h) / 40).clamp(18, 28);
    let max_cluster_ext = (w.max(h) / 10).clamp(32, 64);
    let mut dist = vec![u16::MAX; len];
    let mut queue: std::collections::VecDeque<(i32, i32, [f32; 3])> =
        std::collections::VecDeque::new();

    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let idx = (y * w + x) as usize;
            if base_hole[idx] != 0 {
                continue;
            }
            let touches_hole = base_hole[idx - 1] != 0
                || base_hole[idx + 1] != 0
                || base_hole[idx - w as usize] != 0
                || base_hole[idx + w as usize] != 0;
            if !touches_hole {
                continue;
            }
            let mut sum = [0.0f32; 3];
            let mut cnt = 0usize;
            for oy in (-10..=10).step_by(2) {
                let yy = y + oy;
                if yy < 0 || yy >= h {
                    continue;
                }
                for ox in (-10..=10).step_by(2) {
                    let xx = x + ox;
                    if xx < 0 || xx >= w {
                        continue;
                    }
                    let d2 = ox * ox + oy * oy;
                    if (25..=120).contains(&d2) && base_hole[(yy * w + xx) as usize] != 0 {
                        let p = rgb[(yy * w + xx) as usize];
                        sum[0] += p[0];
                        sum[1] += p[1];
                        sum[2] += p[2];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let fg = [sum[0] / cnt as f32, sum[1] / cnt as f32, sum[2] / cnt as f32];
                dist[idx] = 0;
                queue.push_back((x, y, fg));
            }
        }
    }

    let dirs: [(i32, i32); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
    let mut added: Vec<(i32, i32)> = Vec::new();

    let outer_ring_stats = |nx: i32, ny: i32, qc: [f32; 3]| -> (usize, usize, usize, [f32; 3]) {
        let mut total_clean = 0usize;
        let mut smooth_cnt = 0usize;
        let mut smooth_matches = 0usize;
        let mut c_sum = [0.0f32; 3];
        for oy in (-56i32..=56).step_by(8) {
            let yy = ny + oy;
            if yy < 0 || yy >= h {
                continue;
            }
            for ox in (-56i32..=56).step_by(8) {
                if ox.abs() < 20 && oy.abs() < 20 {
                    continue;
                }
                let xx = nx + ox;
                if xx < 0 || xx >= w {
                    continue;
                }
                let o_idx = (yy * w + xx) as usize;
                if base_hole[o_idx] == 0 {
                    total_clean += 1;
                    if lum_grad[o_idx] < 8.5 {
                        let oc = rgb[o_idx];
                        c_sum[0] += oc[0];
                        c_sum[1] += oc[1];
                        c_sum[2] += oc[2];
                        smooth_cnt += 1;
                        if rgb_dist(qc, oc) < 24.0 {
                            smooth_matches += 1;
                        }
                    }
                }
            }
        }
        if smooth_cnt == 0 {
            (total_clean, 0, 0, qc)
        } else {
            (
                total_clean,
                smooth_cnt,
                smooth_matches,
                [
                    c_sum[0] / smooth_cnt as f32,
                    c_sum[1] / smooth_cnt as f32,
                    c_sum[2] / smooth_cnt as f32,
                ],
            )
        }
    };

    while let Some((cx, cy, fg)) = queue.pop_front() {
        let cur_d = dist[(cy * w + cx) as usize] as i32;
        if cur_d >= max_cluster_ext {
            continue;
        }
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let step = dx.abs().max(dy.abs());
                let next_d = cur_d + step;
                if next_d > max_cluster_ext {
                    continue;
                }
                let nx = cx + dx;
                let ny = cy + dy;
                if nx < 4 || nx >= w - 4 || ny < 4 || ny >= h - 4 {
                    continue;
                }
                let n_idx = (ny * w + nx) as usize;
                if hole[n_idx] != 0 || dist[n_idx] <= next_d as u16 {
                    continue;
                }

                let qc = rgb[n_idx];
                let mut accepted = false;
                if next_d <= max_ext {
                    let mut best_bg: Option<[f32; 3]> = None;
                    let mut best_dq = 0.0f32;
                    for &(ox, oy) in &dirs {
                        for &r in &[2i32, 3, 4] {
                            let ax = nx - ox * r;
                            let ay = ny - oy * r;
                            let bx = nx + ox * r;
                            let by = ny + oy * r;
                            if ax < 0 || ax >= w || ay < 0 || ay >= h || bx < 0 || bx >= w || by < 0 || by >= h {
                                continue;
                            }
                            let a_idx = (ay * w + ax) as usize;
                            let b_idx = (by * w + bx) as usize;
                            if base_hole[a_idx] != 0 || base_hole[b_idx] != 0 {
                                continue;
                            }
                            let ca = rgb[a_idx];
                            let cb = rgb[b_idx];
                            if rgb_dist(ca, cb) > 22.0 {
                                continue;
                            }
                            let avg = [
                                (ca[0] + cb[0]) * 0.5,
                                (ca[1] + cb[1]) * 0.5,
                                (ca[2] + cb[2]) * 0.5,
                            ];
                            let d_q = rgb_dist(qc, avg);
                            if d_q > 22.0 && d_q > best_dq {
                                best_dq = d_q;
                                best_bg = Some(avg);
                            }
                        }
                    }
                    if let Some(bg_avg) = best_bg {
                        let v = [fg[0] - bg_avg[0], fg[1] - bg_avg[1], fg[2] - bg_avg[2]];
                        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                        let d_fg = rgb_dist(qc, fg);
                        let matches_fg = if d_fg < 58.0 {
                            true
                        } else if v2 > 52.0 * 52.0 {
                            let wq = [qc[0] - bg_avg[0], qc[1] - bg_avg[1], qc[2] - bg_avg[2]];
                            let t = (wq[0] * v[0] + wq[1] * v[1] + wq[2] * v[2]) / v2;
                            let perp = ((wq[0] - t * v[0]).powi(2)
                                + (wq[1] - t * v[1]).powi(2)
                                + (wq[2] - t * v[2]).powi(2))
                            .sqrt();
                            (0.20..=1.18).contains(&t) && perp < 24.0
                        } else {
                            false
                        };
                        if matches_fg && (step == 1 || best_dq > 26.0) {
                            let (_, scnt, smatch, _) = outer_ring_stats(nx, ny, qc);
                            if scnt >= 8 && smatch * 5 <= scnt {
                                accepted = true;
                            }
                        }
                    }
                }

                if !accepted {
                    let (tcnt, scnt, smatch, ring_mean) = outer_ring_stats(nx, ny, qc);
                    if tcnt >= 12 && scnt >= (tcnt * 68) / 100 && smatch * 5 <= scnt {
                        let d_ring = rgb_dist(qc, ring_mean);
                        let l_q = 0.299 * qc[0] + 0.587 * qc[1] + 0.114 * qc[2];
                        let l_ring = 0.299 * ring_mean[0] + 0.587 * ring_mean[1] + 0.114 * ring_mean[2];
                        let mut loc_g = 0.0f32;
                        for oy in -2..=2 {
                            for ox in -2..=2 {
                                loc_g = loc_g.max(lum_grad[((ny + oy) * w + (nx + ox)) as usize]);
                            }
                        }
                        if d_ring > 12.0 && l_q < l_ring - 5.5 && (step == 1 && loc_g > 2.4 || loc_g > 5.5) {
                            accepted = true;
                        }
                    }
                }

                if accepted {
                    dist[n_idx] = next_d as u16;
                    hole[n_idx] = 255;
                    added.push((nx, ny));
                    queue.push_back((nx, ny, fg));
                }
            }
        }
    }

    // Detached 1..2px flyaway tips inside smooth outer backgrounds
    for y in 4..h - 4 {
        for x in 4..w - 4 {
            let idx = (y * w + x) as usize;
            if hole[idx] != 0 {
                continue;
            }
            let mut near_rim = false;
            let r_scan = 28i32;
            'rim: for oy in (-r_scan..=r_scan).step_by(4) {
                let yy = y + oy;
                if yy < 0 || yy >= h {
                    continue;
                }
                for ox in (-r_scan..=r_scan).step_by(4) {
                    let xx = x + ox;
                    if xx >= 0 && xx < w && base_hole[(yy * w + xx) as usize] != 0 {
                        near_rim = true;
                        break 'rim;
                    }
                }
            }
            if !near_rim {
                continue;
            }
            let qc = rgb[idx];
            let mut best_dq = 0.0f32;
            for &(ox, oy) in &dirs {
                for &r in &[2i32, 3, 4] {
                    let ax = x - ox * r;
                    let ay = y - oy * r;
                    let bx = x + ox * r;
                    let by = y + oy * r;
                    if ax < 0 || ax >= w || ay < 0 || ay >= h || bx < 0 || bx >= w || by < 0 || by >= h {
                        continue;
                    }
                    let a_idx = (ay * w + ax) as usize;
                    let b_idx = (by * w + bx) as usize;
                    if base_hole[a_idx] == 0 && base_hole[b_idx] == 0 {
                        let ca = rgb[a_idx];
                        let cb = rgb[b_idx];
                        if rgb_dist(ca, cb) < 20.0 {
                            let avg = [
                                (ca[0] + cb[0]) * 0.5,
                                (ca[1] + cb[1]) * 0.5,
                                (ca[2] + cb[2]) * 0.5,
                            ];
                            best_dq = best_dq.max(rgb_dist(qc, avg));
                        }
                    }
                }
            }
            if best_dq > 30.0 {
                let (tcnt, scnt, smatch, _) = outer_ring_stats(x, y, qc);
                if tcnt >= 12 && scnt >= (tcnt * 76) / 100 && smatch * 10 <= scnt {
                    added.push((x, y));
                }
            }
        }
    }

    for &(ax, ay) in &added {
        hole[(ay * w + ax) as usize] = 255;
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = ax + dx;
            let ny = ay + dy;
            if nx >= 0 && nx < w && ny >= 0 && ny < h {
                hole[(ny * w + nx) as usize] = 255;
            }
        }
    }

    // Morphological slit & enclosed pinhole closure
    for _ in 0..2 {
        let snap = hole.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = (y * w + x) as usize;
                if snap[idx] != 0 {
                    continue;
                }
                let mut n_cnt = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if (dx != 0 || dy != 0) && snap[((y + dy) * w + (x + dx)) as usize] != 0 {
                            n_cnt += 1;
                        }
                    }
                }
                if n_cnt >= 5 {
                    hole[idx] = 255;
                }
            }
        }
    }
    let mut visited = vec![false; len];
    let mut ext_q: std::collections::VecDeque<(i32, i32)> = std::collections::VecDeque::new();
    for x in 0..w {
        for y in [0, h - 1] {
            let idx = (y * w + x) as usize;
            if hole[idx] == 0 && !visited[idx] {
                visited[idx] = true;
                ext_q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            let idx = (y * w + x) as usize;
            if hole[idx] == 0 && !visited[idx] {
                visited[idx] = true;
                ext_q.push_back((x, y));
            }
        }
    }
    while let Some((cx, cy)) = ext_q.pop_front() {
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx >= 0 && nx < w && ny >= 0 && ny < h {
                let n_idx = (ny * w + nx) as usize;
                if hole[n_idx] == 0 && !visited[n_idx] {
                    visited[n_idx] = true;
                    ext_q.push_back((nx, ny));
                }
            }
        }
    }
    for i in 0..len {
        if hole[i] == 0 && !visited[i] {
            hole[i] = 255;
        }
    }

    hole
}

#[derive(Clone, Copy)]
struct RgbgDir {
    r: u8,
    g: u8,
    b: u8,
    gx: i16,
    gy: i16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct NnfEntry {
    x: i32,
    y: i32,
    flip: bool,
}

/// Computes RGB + signed directional luminance gradients `(Gx, Gy)` so lighting direction
/// (bright-to-dark vs dark-to-bright) and horizontal reflections match physically.
fn build_rgbg_dir(img: &RgbaImage) -> Vec<RgbgDir> {
    let (wu, hu) = img.dimensions();
    let w = wu as usize;
    let h = hu as usize;
    let mut out = vec![
        RgbgDir {
            r: 0,
            g: 0,
            b: 0,
            gx: 0,
            gy: 0,
        };
        w * h
    ];
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32).0;
            let pr = img.get_pixel((x + 1).min(w - 1) as u32, y as u32).0;
            let pl = img.get_pixel(x.saturating_sub(1) as u32, y as u32).0;
            let pd = img.get_pixel(x as u32, (y + 1).min(h - 1) as u32).0;
            let pu = img.get_pixel(x as u32, y.saturating_sub(1) as u32).0;
            let lr = 0.299 * pr[0] as f32 + 0.587 * pr[1] as f32 + 0.114 * pr[2] as f32;
            let ll = 0.299 * pl[0] as f32 + 0.587 * pl[1] as f32 + 0.114 * pl[2] as f32;
            let ld = 0.299 * pd[0] as f32 + 0.587 * pd[1] as f32 + 0.114 * pd[2] as f32;
            let lu = 0.299 * pu[0] as f32 + 0.587 * pu[1] as f32 + 0.114 * pu[2] as f32;
            out[y * w + x] = RgbgDir {
                r: p[0],
                g: p[1],
                b: p[2],
                gx: (lr - ll).round().clamp(-255.0, 255.0) as i16,
                gy: (ld - lu).round().clamp(-255.0, 255.0) as i16,
            };
        }
    }
    out
}

fn refresh_grad_for_pts(rgbg: &mut [RgbgDir], pts: &[(i32, i32)], w: i32, h: i32) {
    for &(x, y) in pts {
        let idx = (y * w + x) as usize;
        let pr = rgbg[(y * w + (x + 1).min(w - 1)) as usize];
        let pl = rgbg[(y * w + (x - 1).max(0)) as usize];
        let pd = rgbg[((y + 1).min(h - 1) * w + x) as usize];
        let pu = rgbg[((y - 1).max(0) * w + x) as usize];
        let lr = 0.299 * pr.r as f32 + 0.587 * pr.g as f32 + 0.114 * pr.b as f32;
        let ll = 0.299 * pl.r as f32 + 0.587 * pl.g as f32 + 0.114 * pl.b as f32;
        let ld = 0.299 * pd.r as f32 + 0.587 * pd.g as f32 + 0.114 * pd.b as f32;
        let lu = 0.299 * pu.r as f32 + 0.587 * pu.g as f32 + 0.114 * pu.b as f32;
        rgbg[idx].gx = (lr - ll).round().clamp(-255.0, 255.0) as i16;
        rgbg[idx].gy = (ld - lu).round().clamp(-255.0, 255.0) as i16;
    }
}

/// Builds a smooth, edge-aware directional structural prior `[r, g, b, conf]` inside `hole`
/// so PatchMatch bridges continuous gradients (water glare, sky) smoothly while keeping
/// sharp horizons (`conf -> 0`) purely driven by crisp structural gradients.
fn build_structure_guide_coarse(orig: &RgbaImage, clean_hole: &[u8]) -> (u32, u32, Vec<[f32; 4]>) {
    let (wu, hu) = orig.dimensions();
    let max_d = wu.max(hu);
    let (gw, gh) = if max_d > 220 {
        let s = 220.0 / max_d as f32;
        (((wu as f32 * s).round() as u32).max(16), ((hu as f32 * s).round() as u32).max(16))
    } else {
        (wu, hu)
    };

    let mut hole_gray = GrayImage::new(wu, hu);
    for (i, &v) in clean_hole.iter().enumerate() {
        hole_gray.put_pixel((i as u32) % wu, (i as u32) / wu, Luma([v]));
    }

    let g_img = imageops::resize(orig, gw, gh, FilterType::Triangle);
    let g_hole_img = imageops::resize(&hole_gray, gw, gh, FilterType::Triangle);
    let wi = gw as i32;
    let hi = gh as i32;
    let len = (gw * gh) as usize;

    let mut hole = vec![0u8; len];
    let mut guide = vec![[0.0f32; 3]; len];
    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if g_hole_img.get_pixel(x as u32, y as u32).0[0] > 2 {
                hole[idx] = 255;
            }
            let p = g_img.get_pixel(x as u32, y as u32).0;
            guide[idx] = [p[0] as f32, p[1] as f32, p[2] as f32];
        }
    }

    let base_guide = guide.clone();
    let tap_mean = |cx: i32, cy: i32, perp_x: i32, perp_y: i32| -> [f32; 3] {
        let mut s = [0.0f32; 3];
        let mut c = 0.0f32;
        for t in -1..=1 {
            let xx = (cx + perp_x * t).clamp(0, wi - 1);
            let yy = (cy + perp_y * t).clamp(0, hi - 1);
            let idx = (yy * wi + xx) as usize;
            if hole[idx] == 0 || t == 0 {
                s[0] += base_guide[idx][0];
                s[1] += base_guide[idx][1];
                s[2] += base_guide[idx][2];
                c += 1.0;
            }
        }
        [s[0] / c, s[1] / c, s[2] / c]
    };

    let mut hole_pts = Vec::new();
    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if hole[idx] == 0 {
                continue;
            }
            hole_pts.push((x, y));

            let mut lx = x - 1;
            while lx >= 0 && hole[(y * wi + lx) as usize] != 0 {
                lx -= 1;
            }
            let mut rx = x + 1;
            while rx < wi && hole[(y * wi + rx) as usize] != 0 {
                rx += 1;
            }
            let mut uy = y - 1;
            while uy >= 0 && hole[(uy * wi + x) as usize] != 0 {
                uy -= 1;
            }
            let mut dy = y + 1;
            while dy < hi && hole[(dy * wi + x) as usize] != 0 {
                dy += 1;
            }

            let has_l = lx >= 0;
            let has_r = rx < wi;
            let has_u = uy >= 0;
            let has_d = dy < hi;

            let mut col_sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;

            if has_l && has_r {
                let cl = tap_mean(lx, y, 0, 1);
                let cr = tap_mean(rx, y, 0, 1);
                let dl = (x - lx) as f32;
                let dr = (rx - x) as f32;
                let t = dl / (dl + dr);
                let d2 = (cl[0] - cr[0]).powi(2) + (cl[1] - cr[1]).powi(2) + (cl[2] - cr[2]).powi(2);
                let sim = (-d2 / (2.0 * 48.0 * 48.0)).exp();
                let w_h = (sim + 0.18) / (dl + dr + 1.0).powf(1.25);
                for c in 0..3 {
                    col_sum[c] += (cl[c] * (1.0 - t) + cr[c] * t) * w_h;
                }
                w_sum += w_h;
            }
            if has_u && has_d {
                let cu = tap_mean(x, uy, 1, 0);
                let cd = tap_mean(x, dy, 1, 0);
                let du = (y - uy) as f32;
                let dd = (dy - y) as f32;
                let t = du / (du + dd);
                let d2 = (cu[0] - cd[0]).powi(2) + (cu[1] - cd[1]).powi(2) + (cu[2] - cd[2]).powi(2);
                let sim = (-d2 / (2.0 * 48.0 * 48.0)).exp();
                let w_v = (sim + 0.12) / (du + dd + 1.0).powf(1.25);
                for c in 0..3 {
                    col_sum[c] += (cu[c] * (1.0 - t) + cd[c] * t) * w_v;
                }
                w_sum += w_v;
            }
            if w_sum > 0.0 {
                guide[idx] = [col_sum[0] / w_sum, col_sum[1] / w_sum, col_sum[2] / w_sum];
            } else {
                let cands = [
                    (has_l, lx, y, (x - lx).abs(), 0, 1),
                    (has_r, rx, y, (rx - x).abs(), 0, 1),
                    (has_u, x, uy, (y - uy).abs(), 1, 0),
                    (has_d, x, dy, (dy - y).abs(), 1, 0),
                ];
                let mut cs = [0.0f32; 3];
                let mut cw = 0.0f32;
                for &(ok, px, py, d, pxo, pyo) in &cands {
                    if ok {
                        let c_tap = tap_mean(px, py, pxo, pyo);
                        let ww = 1.0 / (d as f32 + 1.0);
                        cs[0] += c_tap[0] * ww;
                        cs[1] += c_tap[1] * ww;
                        cs[2] += c_tap[2] * ww;
                        cw += ww;
                    }
                }
                if cw > 0.0 {
                    guide[idx] = [cs[0] / cw, cs[1] / cw, cs[2] / cw];
                }
            }
        }
    }

    // Edge-preserving Gauss-Seidel passes relax cardinal ray artifacts while keeping horizon edges intact
    let hc_len = hole_pts.len();
    for pass in 0..36 {
        let rev = pass % 2 == 1;
        for k in 0..hc_len {
            let (x, y) = hole_pts[if rev { hc_len - 1 - k } else { k }];
            let idx = (y * wi + x) as usize;
            let c0 = guide[idx];
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x + dx;
                let ny = y + dy;
                if nx >= 0 && nx < wi && ny >= 0 && ny < hi {
                    let cn = guide[(ny * wi + nx) as usize];
                    let d2 = (cn[0] - c0[0]).powi(2) + (cn[1] - c0[1]).powi(2) + (cn[2] - c0[2]).powi(2);
                    let w_e = (-d2 / (2.0 * 32.0 * 32.0)).exp().max(0.02);
                    acc[0] += cn[0] * w_e;
                    acc[1] += cn[1] * w_e;
                    acc[2] += cn[2] * w_e;
                    wsum += w_e;
                }
            }
            if wsum > 0.0 {
                guide[idx] = [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum];
            }
        }
    }

    let mut out = vec![[0.0f32; 4]; len];
    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            let c = guide[idx];
            let c_l = guide[(y * wi + (x - 1).max(0)) as usize];
            let c_r = guide[(y * wi + (x + 1).min(wi - 1)) as usize];
            let c_u = guide[((y - 1).max(0) * wi + x) as usize];
            let c_d = guide[((y + 1).min(hi - 1) * wi + x) as usize];
            let gx = ((c_r[0] - c_l[0]).powi(2) + (c_r[1] - c_l[1]).powi(2) + (c_r[2] - c_l[2]).powi(2)).sqrt() * 0.5;
            let gy = ((c_d[0] - c_u[0]).powi(2) + (c_d[1] - c_u[1]).powi(2) + (c_d[2] - c_u[2]).powi(2)).sqrt() * 0.5;
            let g_mag = gx.max(gy);
            let conf = ((42.0 - g_mag) / 22.0).clamp(0.0, 1.0);
            out[idx] = [c[0], c[1], c[2], conf];
        }
    }

    (gw, gh, out)
}

fn sample_guide_level(gw: u32, gh: u32, guide_coarse: &[[f32; 4]], lw: u32, lh: u32) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; (lw * lh) as usize];
    for y in 0..lh {
        let fy = (y as f32 + 0.5) * (gh as f32 / lh as f32) - 0.5;
        let y0 = (fy.floor() as i32).clamp(0, gh as i32 - 1) as u32;
        let y1 = (y0 + 1).min(gh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..lw {
            let fx = (x as f32 + 0.5) * (gw as f32 / lw as f32) - 0.5;
            let x0 = (fx.floor() as i32).clamp(0, gw as i32 - 1) as u32;
            let x1 = (x0 + 1).min(gw - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let c00 = guide_coarse[(y0 * gw + x0) as usize];
            let c10 = guide_coarse[(y0 * gw + x1) as usize];
            let c01 = guide_coarse[(y1 * gw + x0) as usize];
            let c11 = guide_coarse[(y1 * gw + x1) as usize];
            let idx = (y * lw + x) as usize;
            for c in 0..4 {
                let top = c00[c] * (1.0 - tx) + c10[c] * tx;
                let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
                out[idx][c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    out
}

fn compute_valid_src(hole: &[u8], w: i32, h: i32, pr: i32) -> (Vec<u8>, Vec<(i32, i32)>) {
    let len = (w * h) as usize;
    let mut valid_src = vec![1u8; len];
    for y in 0..h {
        for x in 0..w {
            if x < pr || y < pr || x >= w - pr || y >= h - pr {
                valid_src[(y * w + x) as usize] = 0;
                continue;
            }
            'chk: for dy in -pr..=pr {
                for dx in -pr..=pr {
                    if hole[((y + dy) * w + (x + dx)) as usize] != 0 {
                        valid_src[(y * w + x) as usize] = 0;
                        break 'chk;
                    }
                }
            }
        }
    }
    let valid_coords: Vec<(i32, i32)> = (pr..h - pr)
        .flat_map(|y| (pr..w - pr).map(move |x| (x, y)))
        .filter(|&(x, y)| valid_src[(y * w + x) as usize] != 0)
        .collect();
    (valid_src, valid_coords)
}

/// Computes allowed source elevation window `[y_min, y_max]` per row, automatically
/// widening only on rows where valid background strips are scarce.
fn compute_row_y_bounds(valid_src: &[u8], w: i32, h: i32, pr: i32, max_dy: i32) -> Vec<(i32, i32)> {
    let mut row_counts = vec![0i32; h as usize];
    for y in pr..h - pr {
        let mut c = 0;
        for x in pr..w - pr {
            if valid_src[(y * w + x) as usize] != 0 {
                c += 1;
            }
        }
        row_counts[y as usize] = c;
    }

    let mut bounds = vec![(pr, (h - pr - 1).max(pr)); h as usize];
    for y in 0..h {
        let mut rad = max_dy;
        loop {
            let y0 = (y - rad).max(pr);
            let y1 = (y + rad).min(h - pr - 1);
            let sum: i32 = (y0..=y1).map(|yy| row_counts[yy as usize]).sum();
            if sum >= 6 || rad >= h {
                bounds[y as usize] = (y0, y1.max(y0));
                break;
            }
            rad += (max_dy / 2).max(4);
        }
    }
    bounds
}

/// Signed gradient + structural-guide + spatial-proximity patch distance over `known == 1`,
/// supporting both direct and horizontally mirrored (`flip = true`) source patches.
#[inline]
#[allow(clippy::too_many_arguments)]
fn patch_dist_rgbg_dir(
    rgbg: &[RgbgDir],
    guide: &[[f32; 4]],
    known: &[u8],
    valid_src: &[u8],
    y_bounds: &[(i32, i32)],
    w: i32,
    h: i32,
    ax: i32,
    ay: i32,
    cand: NnfEntry,
    pr: i32,
    guide_weight: i32,
    best_so_far: i32,
) -> i32 {
    let bx = cand.x;
    let by = cand.y;
    if bx < pr || by < pr || bx >= w - pr || by >= h - pr {
        return i32::MAX;
    }
    let (y0, y1) = y_bounds[ay.clamp(0, h - 1) as usize];
    if by < y0 || by > y1 {
        return i32::MAX;
    }
    if valid_src[(by * w + bx) as usize] == 0 {
        return i32::MAX;
    }

    // Gentle spatial & band alignment + confidence-gated structural guide match
    let mut sum = ((ay - by).abs() * 32).min(6000)
        + ((ax - bx).abs() * 6).min(2600);

    if guide_weight > 0 {
        let gc = guide[(ay.clamp(0, h - 1) * w + ax.clamp(0, w - 1)) as usize];
        let eff_gw = (guide_weight as f32 * gc[3]) as i32;
        if eff_gw > 0 {
            let pc = rgbg[(by * w + bx) as usize];
            let dgr = pc.r as f32 - gc[0];
            let dgg = pc.g as f32 - gc[1];
            let dgb = pc.b as f32 - gc[2];
            sum += ((dgr * dgr + dgg * dgg + dgb * dgb) as i32 * eff_gw) / 100;
        }
    }
    if sum >= best_so_far {
        return i32::MAX;
    }

    let mut cnt = 0i32;
    let area = (2 * pr + 1) * (2 * pr + 1);
    for dy in -pr..=pr {
        let ay_c = (ay + dy).clamp(0, h - 1);
        let by_c = by + dy;
        let ay_row = ay_c * w;
        let by_row = by_c * w;
        for dx in -pr..=pr {
            let ax_c = (ax + dx).clamp(0, w - 1);
            let a_idx = (ay_row + ax_c) as usize;
            if known[a_idx] == 0 {
                continue;
            }
            let sdx = if cand.flip { -dx } else { dx };
            let b_idx = (by_row + bx + sdx) as usize;
            let pa = rgbg[a_idx];
            let pb = rgbg[b_idx];
            let dr = pa.r as i32 - pb.r as i32;
            let dg = pa.g as i32 - pb.g as i32;
            let db = pa.b as i32 - pb.b as i32;
            let dgx = if cand.flip {
                pa.gx as i32 + pb.gx as i32
            } else {
                pa.gx as i32 - pb.gx as i32
            };
            let dgy = pa.gy as i32 - pb.gy as i32;
            sum += dr * dr + dg * dg + db * db + (dgx * dgx + dgy * dgy);
            cnt += 1;
            if cnt >= 4 && (sum * area / cnt) >= best_so_far {
                return i32::MAX;
            }
        }
    }
    if cnt == 0 {
        return i32::MAX;
    }
    (sum * area) / cnt
}

/// Coarsest-level Criminisi structure-priority exemplar initialization with `guide` + `hflip`
/// so strong ridges/horizons bridge naturally without copying single-sided cliffs verbatim.
#[allow(clippy::too_many_arguments)]
fn criminisi_patch_init(
    rgbg: &mut [RgbgDir],
    guide: &[[f32; 4]],
    hole: &[u8],
    valid_src: &[u8],
    valid_coords: &[(i32, i32)],
    y_bounds: &[(i32, i32)],
    w: i32,
    h: i32,
    pr: i32,
    rng: &mut Rng,
) -> Vec<NnfEntry> {
    let len = (w * h) as usize;
    let mut known = vec![1u8; len];
    let mut conf = vec![1.0f32; len];
    let mut remaining = 0usize;
    for i in 0..len {
        if hole[i] != 0 {
            known[i] = 0;
            conf[i] = 0.0;
            remaining += 1;
        }
    }

    let mut nnf = vec![NnfEntry { x: 0, y: 0, flip: false }; len];
    for y in 0..h {
        for x in 0..w {
            nnf[(y * w + x) as usize] = NnfEntry { x, y, flip: false };
        }
    }

    let prio_r = pr.max(2);
    while remaining > 0 {
        let mut best_pt: Option<(i32, i32)> = None;
        let mut best_prio = -1.0f32;

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if known[idx] != 0 {
                    continue;
                }
                let touches = (x > 0 && known[idx - 1] != 0)
                    || (x + 1 < w && known[idx + 1] != 0)
                    || (y > 0 && known[idx - w as usize] != 0)
                    || (y + 1 < h && known[idx + w as usize] != 0);
                if !touches {
                    continue;
                }

                let mut c_sum = 0.0f32;
                let mut max_g = 0.0f32;
                for dy in -prio_r..=prio_r {
                    let ny = (y + dy).clamp(0, h - 1);
                    for dx in -prio_r..=prio_r {
                        let nx = (x + dx).clamp(0, w - 1);
                        let n_idx = (ny * w + nx) as usize;
                        if known[n_idx] != 0 {
                            c_sum += conf[n_idx];
                            let p = rgbg[n_idx];
                            let gm = (p.gx.abs() as f32 + p.gy.abs() as f32) * 0.5;
                            max_g = max_g.max(gm);
                        }
                    }
                }
                let area = ((2 * prio_r + 1) * (2 * prio_r + 1)) as f32;
                let prio = (c_sum / area) * (0.1 + max_g / 255.0);
                if prio > best_prio {
                    best_prio = prio;
                    best_pt = Some((x, y));
                }
            }
        }

        let Some((px, py)) = best_pt else {
            break;
        };

        let (y0, y1) = y_bounds[py as usize];
        let rc = valid_coords[(rng.next_u32() as usize) % valid_coords.len()];
        let mut best_cand = NnfEntry {
            x: rc.0,
            y: rc.1,
            flip: false,
        };
        let mut best_d = patch_dist_rgbg_dir(
            rgbg, guide, &known, valid_src, y_bounds, w, h, px, py, best_cand, pr, 150, i32::MAX,
        );

        for (nx, ny) in [(px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)] {
            if nx >= 0 && ny >= 0 && nx < w && ny < h {
                let n_idx = (ny * w + nx) as usize;
                if known[n_idx] != 0 && hole[n_idx] != 0 {
                    let np = nnf[n_idx];
                    let cand = NnfEntry {
                        x: np.x + if np.flip { nx - px } else { px - nx },
                        y: np.y + (py - ny),
                        flip: np.flip,
                    };
                    let d = patch_dist_rgbg_dir(
                        rgbg, guide, &known, valid_src, y_bounds, w, h, px, py, cand, pr, 150,
                        best_d,
                    );
                    if d < best_d {
                        best_d = d;
                        best_cand = cand;
                    }
                }
            }
        }

        for ry in y0..=y1 {
            for rx in pr..w - pr {
                if valid_src[(ry * w + rx) as usize] == 0 {
                    continue;
                }
                let cand = NnfEntry { x: rx, y: ry, flip: false };
                let d = patch_dist_rgbg_dir(
                    rgbg, guide, &known, valid_src, y_bounds, w, h, px, py, cand, pr, 150,
                    best_d,
                );
                if d < best_d {
                    best_d = d;
                    best_cand = cand;
                }
            }
        }

        let mut new_conf = 0.0f32;
        for dy in -pr..=pr {
            let ny = (py + dy).clamp(0, h - 1);
            for dx in -pr..=pr {
                let nx = (px + dx).clamp(0, w - 1);
                let n_idx = (ny * w + nx) as usize;
                if known[n_idx] != 0 {
                    new_conf += conf[n_idx];
                }
            }
        }
        new_conf /= ((2 * pr + 1) * (2 * pr + 1)) as f32;

        for dy in -pr..=pr {
            let ty = py + dy;
            if ty < 0 || ty >= h {
                continue;
            }
            let sy = best_cand.y + dy;
            for dx in -pr..=pr {
                let tx = px + dx;
                if tx < 0 || tx >= w {
                    continue;
                }
                let t_idx = (ty * w + tx) as usize;
                if known[t_idx] == 0 {
                    let sdx = if best_cand.flip { -dx } else { dx };
                    let sx = best_cand.x + sdx;
                    let s_idx = (sy * w + sx) as usize;
                    rgbg[t_idx] = rgbg[s_idx];
                    known[t_idx] = 1;
                    conf[t_idx] = new_conf.max(0.05);
                    nnf[t_idx] = NnfEntry {
                        x: sx,
                        y: sy,
                        flip: best_cand.flip,
                    };
                    remaining = remaining.saturating_sub(1);
                }
            }
        }
    }

    nnf
}

/// Coherent PatchMatch pass with signed directional gradients, `hflip` diversity,
/// smooth structure-guide anchor, and overlapping similarity-weighted patch voting.
#[allow(clippy::too_many_arguments)]
fn run_patchmatch_level(
    img: &mut RgbaImage,
    orig_level: &RgbaImage,
    guide: &[[f32; 4]],
    hole: &[u8],
    src_hole: &[u8],
    pr: i32,
    iters: usize,
    init_nnf: Option<&[NnfEntry]>,
    do_criminisi: bool,
    max_dy_band: i32,
    guide_weight: i32,
) -> Vec<NnfEntry> {
    let (wu, hu) = img.dimensions();
    let w = wu as i32;
    let h = hu as i32;
    let len = (wu * hu) as usize;

    let (valid_src, valid_coords) = compute_valid_src(src_hole, w, h, pr);
    if valid_coords.is_empty() {
        return vec![NnfEntry { x: 0, y: 0, flip: false }; len];
    }

    let y_bounds = compute_row_y_bounds(&valid_src, w, h, pr, max_dy_band);
    let mut rgbg = build_rgbg_dir(img);
    let orig_src = build_rgbg_dir(orig_level);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (wu as u64 * 131 + hu as u64));

    let mut nnf = if do_criminisi {
        criminisi_patch_init(
            &mut rgbg,
            guide,
            hole,
            &valid_src,
            &valid_coords,
            &y_bounds,
            w,
            h,
            pr,
            &mut rng,
        )
    } else {
        vec![NnfEntry { x: 0, y: 0, flip: false }; len]
    };

    let all_known = vec![1u8; len];
    let mut dists = vec![i32::MAX; len];
    let mut hole_pts = Vec::new();

    for y in 0..h {
        let (yb0, yb1) = y_bounds[y as usize];
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if hole[idx] != 0 {
                hole_pts.push((x, y));
                if !do_criminisi {
                    let mut picked = false;
                    if let Some(prev) = init_nnf {
                        let c = prev[idx];
                        if c.x >= pr
                            && c.y >= yb0
                            && c.x < w - pr
                            && c.y <= yb1
                            && valid_src[(c.y * w + c.x) as usize] != 0
                        {
                            nnf[idx] = c;
                            picked = true;
                        }
                    }
                    if !picked {
                        let rc = valid_coords[(rng.next_u32() as usize) % valid_coords.len()];
                        let mut best_c = NnfEntry {
                            x: rc.0,
                            y: rc.1,
                            flip: false,
                        };
                        let mut best_cd = i32::MAX;
                        for _t in 0..16 {
                            let ry = rng.gen_range(yb0, yb1 + 1);
                            let rx = rng.gen_range(pr, w - pr);
                            if valid_src[(ry * w + rx) as usize] != 0 {
                                let cand = NnfEntry {
                                    x: rx,
                                    y: ry,
                                    flip: false,
                                };
                                let d = patch_dist_rgbg_dir(
                                    &rgbg, guide, &all_known, &valid_src, &y_bounds, w, h, x, y,
                                    cand, pr, guide_weight, best_cd,
                                );
                                if d < best_cd {
                                    best_cd = d;
                                    best_c = cand;
                                }
                            }
                        }
                        nnf[idx] = best_c;
                    }
                }
                let c = nnf[idx];
                dists[idx] = patch_dist_rgbg_dir(
                    &rgbg, guide, &all_known, &valid_src, &y_bounds, w, h, x, y, c, pr,
                    guide_weight, i32::MAX,
                );
            } else {
                nnf[idx] = NnfEntry { x, y, flip: false };
            }
        }
    }

    let search_x_cap = (w / 2).max(24);
    for iter in 0..iters {
        let rev = iter % 2 == 1;
        let count = hole_pts.len();
        let is_final_iter = iter + 1 == iters;

        for k in 0..count {
            let (x, y) = hole_pts[if rev { count - 1 - k } else { k }];
            let idx = (y * w + x) as usize;
            let mut best_cand = nnf[idx];
            let mut best_d = dists[idx];

            let step = if rev { 1 } else { -1 };
            let nx = x + step;
            if nx >= 0 && nx < w {
                let n_idx = (y * w + nx) as usize;
                let np = nnf[n_idx];
                let cand = NnfEntry {
                    x: np.x + if np.flip { step } else { -step },
                    y: np.y,
                    flip: np.flip,
                };
                let d = patch_dist_rgbg_dir(
                    &rgbg, guide, &all_known, &valid_src, &y_bounds, w, h, x, y, cand, pr,
                    guide_weight, best_d,
                );
                if d < best_d {
                    best_d = d;
                    best_cand = cand;
                }
            }
            let ny = y + step;
            if ny >= 0 && ny < h {
                let n_idx = (ny * w + x) as usize;
                let np = nnf[n_idx];
                let cand = NnfEntry {
                    x: np.x,
                    y: np.y - step,
                    flip: np.flip,
                };
                let d = patch_dist_rgbg_dir(
                    &rgbg, guide, &all_known, &valid_src, &y_bounds, w, h, x, y, cand, pr,
                    guide_weight, best_d,
                );
                if d < best_d {
                    best_d = d;
                    best_cand = cand;
                }
            }

            let (yb0, yb1) = y_bounds[y as usize];
            let mut rx_rad = search_x_cap;
            let mut ry_rad = max_dy_band.max(8);
            while rx_rad >= 2 || ry_rad >= 2 {
                let rx = rng.gen_range(
                    (best_cand.x - rx_rad).max(pr),
                    (best_cand.x + rx_rad + 1).min(w - pr),
                );
                let ry = rng.gen_range(
                    (best_cand.y - ry_rad).max(yb0),
                    (best_cand.y + ry_rad + 1).min(yb1 + 1),
                );
                let cand = NnfEntry {
                    x: rx,
                    y: ry,
                    flip: false,
                };
                let d = patch_dist_rgbg_dir(
                    &rgbg, guide, &all_known, &valid_src, &y_bounds, w, h, x, y, cand, pr,
                    guide_weight, best_d,
                );
                if d < best_d {
                    best_d = d;
                    best_cand = cand;
                }
                rx_rad /= 2;
                ry_rad /= 2;
            }

            nnf[idx] = best_cand;
            dists[idx] = best_d;
        }

        if is_final_iter {
            // Coherence-Adaptive Final Blend:
            // Keeps razor-sharp textures inside coherent patches and softly feathers ONLY
            // across NNF patch boundaries (`max_jump >= 2`).
            for &(x, y) in &hole_pts {
                let idx = (y * w + x) as usize;
                let c = nnf[idx];
                if valid_src[(c.y * w + c.x) as usize] == 0 {
                    continue;
                }
                let mut max_jump = 0i32;
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx >= 0 && nx < w && ny >= 0 && ny < h {
                        let n_idx = (ny * w + nx) as usize;
                        if hole[n_idx] != 0 {
                            let np = nnf[n_idx];
                            let exp_x = c.x + if c.flip { -dx } else { dx };
                            if c.flip != nnf[n_idx].flip
                                || (np.x - exp_x).abs().max((np.y - (c.y + dy)).abs()) >= 3
                            {
                                max_jump = 3;
                                break;
                            }
                        }
                    }
                }
                if max_jump >= 3 {
                    let mut sum = [0.0f32; 3];
                    let mut wsum = 0.0f32;
                    for dy in -1i32..=1 {
                        let ny = y + dy;
                        if ny < 0 || ny >= h {
                            continue;
                        }
                        for dx in -1i32..=1 {
                            let nx = x + dx;
                            if nx < 0 || nx >= w {
                                continue;
                            }
                            let n_idx = (ny * w + nx) as usize;
                            let (csx, csy) = if hole[n_idx] != 0 {
                                let np = nnf[n_idx];
                                let off_x = if np.flip { dx } else { -dx };
                                ((np.x + off_x).clamp(0, w - 1), (np.y - dy).clamp(0, h - 1))
                            } else {
                                (nx, ny)
                            };
                            let ww = if dx == 0 && dy == 0 {
                                2.4
                            } else if dx.abs() + dy.abs() == 1 {
                                0.55
                            } else {
                                0.20
                            };
                            let nc = orig_src[(csy * w + csx) as usize];
                            sum[0] += nc.r as f32 * ww;
                            sum[1] += nc.g as f32 * ww;
                            sum[2] += nc.b as f32 * ww;
                            wsum += ww;
                        }
                    }
                    rgbg[idx].r = (sum[0] / wsum).round().clamp(0.0, 255.0) as u8;
                    rgbg[idx].g = (sum[1] / wsum).round().clamp(0.0, 255.0) as u8;
                    rgbg[idx].b = (sum[2] / wsum).round().clamp(0.0, 255.0) as u8;
                } else {
                    let oc = orig_src[(c.y * w + c.x) as usize];
                    rgbg[idx].r = oc.r;
                    rgbg[idx].g = oc.g;
                    rgbg[idx].b = oc.b;
                }
            }
            refresh_grad_for_pts(&mut rgbg, &hole_pts, w, h);
            continue;
        }

        // Crisp overlapping 3x3 patch voting during intermediate iterations
        let mut acc_r = vec![0.0f32; len];
        let mut acc_g = vec![0.0f32; len];
        let mut acc_b = vec![0.0f32; len];
        let mut acc_w = vec![0.0f32; len];

        for &(x, y) in &hole_pts {
            let idx = (y * w + x) as usize;
            let c = nnf[idx];
            if valid_src[(c.y * w + c.x) as usize] == 0 {
                continue;
            }
            let wgt = (-((dists[idx] as f32) * 0.002)).exp().max(0.01);
            for dy in -1..=1 {
                let ty = y + dy;
                if ty < 0 || ty >= h {
                    continue;
                }
                let by = c.y + dy;
                for dx in -1..=1 {
                    let tx = x + dx;
                    if tx < 0 || tx >= w {
                        continue;
                    }
                    let t_idx = (ty * w + tx) as usize;
                    if hole[t_idx] == 0 {
                        continue;
                    }
                    let boost = if dx == 0 && dy == 0 { 4.5 } else { 1.0 };
                    let ww = wgt * boost;
                    let sdx = if c.flip { -dx } else { dx };
                    let b_idx = (by * w + (c.x + sdx)) as usize;
                    acc_r[t_idx] += orig_src[b_idx].r as f32 * ww;
                    acc_g[t_idx] += orig_src[b_idx].g as f32 * ww;
                    acc_b[t_idx] += orig_src[b_idx].b as f32 * ww;
                    acc_w[t_idx] += ww;
                }
            }
        }

        for &(x, y) in &hole_pts {
            let idx = (y * w + x) as usize;
            let tw = acc_w[idx];
            if tw > 0.0 {
                rgbg[idx].r = (acc_r[idx] / tw).round().clamp(0.0, 255.0) as u8;
                rgbg[idx].g = (acc_g[idx] / tw).round().clamp(0.0, 255.0) as u8;
                rgbg[idx].b = (acc_b[idx] / tw).round().clamp(0.0, 255.0) as u8;
            }
        }
        refresh_grad_for_pts(&mut rgbg, &hole_pts, w, h);
    }

    for &(x, y) in &hole_pts {
        let p = rgbg[(y * w + x) as usize];
        img.put_pixel(x as u32, y as u32, Rgba([p.r, p.g, p.b, 255]));
    }
    nnf
}

/// Checks if two adjacent hole pixels `(i -> j)` sample contiguous pixels in the same source patch.
#[inline]
fn same_patch_step(a: NnfEntry, b: NnfEntry, dx: i32, dy: i32) -> bool {
    if a.flip != b.flip || a.y + dy != b.y {
        return false;
    }
    let exp_x = a.x + if a.flip { -dx } else { dx };
    b.x == exp_x
}

/// Runs weighted Red-Black / Gauss-Seidel SOR sweeps for `sum_j w_ij (corr_j - corr_i) = rhs_i`.
fn solve_poisson_corr_grid(
    w: i32,
    _h: i32,
    hole_pts: &[(i32, i32)],
    hole: &[u8],
    weights: &[[f32; 4]],
    rhs: &[[f32; 3]],
    corr: &mut [[f32; 3]],
    iters: usize,
    omega: f32,
) {
    let offsets = [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)];
    let hc_len = hole_pts.len();
    for pass in 0..iters {
        let rev = pass % 2 == 1;
        for k in 0..hc_len {
            let (x, y) = hole_pts[if rev { hc_len - 1 - k } else { k }];
            let idx = (y * w + x) as usize;
            let nw = weights[idx];
            let mut n_sum = [0.0f32; 3];
            let mut w_diag = 0.0f32;
            for (m, &(dx, dy)) in offsets.iter().enumerate() {
                let ww = nw[m];
                if ww <= 1e-5 {
                    continue;
                }
                w_diag += ww;
                let nx = x + dx;
                let ny = y + dy;
                let n_idx = (ny * w + nx) as usize;
                if hole[n_idx] != 0 {
                    n_sum[0] += corr[n_idx][0] * ww;
                    n_sum[1] += corr[n_idx][1] * ww;
                    n_sum[2] += corr[n_idx][2] * ww;
                }
            }
            if w_diag > 1e-5 {
                let r = rhs[idx];
                for c in 0..3 {
                    let gs = (n_sum[c] - r[c]) / w_diag;
                    corr[idx][c] = (corr[idx][c] + omega * (gs - corr[idx][c])).clamp(-72.0, 72.0);
                }
            }
        }
    }
}

/// Full 2-Level V-Cycle Noise-Free DC-Step Poisson Integration:
///   Solves `div(w * grad(corr)) = div(w * seam_and_rim_step)` inside `hole` where:
///   - Inside coherent patches (`same_patch_step`): zero forcing (`rhs = 0`), preserving 100% of crisp
///     water sparkles, cloud texture & mountain silhouettes with zero noise or blur!
///   - Across patch seams (`!same_patch_step`): cancels ONLY the 5x5 local mean step difference between
///     Patch B and Patch A (`mean_orig[nj] - mean_orig[ni]`), smoothly eliminating vertical/horizontal
///     brightness cliffs (e.g., bright left water meeting darker right water) without speckle artifacts!
///   - Across outer rims: suppresses foreground/outlier jumps while locking background color seamlessly.
fn poisson_seam_and_rim_integrate(
    img: &mut RgbaImage,
    orig_img: &RgbaImage,
    guide: &[[f32; 4]],
    nnf: &[NnfEntry],
    hole: &[u8],
    fin_sweeps: usize,
) {
    let (wu, hu) = img.dimensions();
    let wi = wu as i32;
    let hi = hu as i32;
    let len = (wu * hu) as usize;

    let synth: Vec<[f32; 3]> = img
        .pixels()
        .map(|p| [p.0[0] as f32, p.0[1] as f32, p.0[2] as f32])
        .collect();
    let orig: Vec<[f32; 3]> = orig_img
        .pixels()
        .map(|p| [p.0[0] as f32, p.0[1] as f32, p.0[2] as f32])
        .collect();

    // Precompute 5x5 local mean on background `orig` (excluding `hole` pixels) and `smooth_lum` on `synth`
    let mut mean_orig = vec![[0.0f32; 3]; len];
    let mut raw_lum = vec![0.0f32; len];
    for i in 0..len {
        let p = synth[i];
        raw_lum[i] = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    }
    let mut smooth_lum = vec![0.0f32; len];
    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            let mut ls = 0.0f32;
            let mut lc = 0.0f32;
            let mut ms = [0.0f32; 3];
            let mut mc = 0.0f32;
            for oy in -2..=2 {
                let yy = (y + oy).clamp(0, hi - 1);
                for ox in -2..=2 {
                    let xx = (x + ox).clamp(0, wi - 1);
                    let n_idx = (yy * wi + xx) as usize;
                    ls += raw_lum[n_idx];
                    lc += 1.0;
                    if hole[n_idx] == 0 && ox.abs() <= 1 && oy.abs() <= 1 {
                        ms[0] += orig[n_idx][0];
                        ms[1] += orig[n_idx][1];
                        ms[2] += orig[n_idx][2];
                        mc += 1.0;
                    }
                }
            }
            smooth_lum[idx] = ls / lc;
            mean_orig[idx] = if mc > 0.0 {
                [ms[0] / mc, ms[1] / mc, ms[2] / mc]
            } else {
                orig[idx]
            };
        }
    }

    let offsets = [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)];
    let mut hole_pts: Vec<(i32, i32)> = Vec::new();
    let mut weights = vec![[0.0f32; 4]; len];
    let mut rhs = vec![[0.0f32; 3]; len];

    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if hole[idx] == 0 {
                continue;
            }
            hole_pts.push((x, y));
            let ni = nnf[idx];
            let l0 = smooth_lum[idx];

            for (m, &(dx, dy)) in offsets.iter().enumerate() {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                    continue;
                }
                let n_idx = (ny * wi + nx) as usize;

                if hole[n_idx] == 0 {
                    // Outer rim: force corr_i -> err_rim = orig[n] - synth[i] smoothly (clamping outliers)
                    let err_rim = [
                        orig[n_idx][0] - synth[idx][0],
                        orig[n_idx][1] - synth[idx][1],
                        orig[n_idx][2] - synth[idx][2],
                    ];
                    let norm = (err_rim[0] * err_rim[0] + err_rim[1] * err_rim[1] + err_rim[2] * err_rim[2]).sqrt();
                    let w_rim = if norm <= 50.0 {
                        1.0
                    } else if norm < 94.0 {
                        ((94.0 - norm) / 44.0).max(0.05)
                    } else {
                        0.05
                    };
                    weights[idx][m] = w_rim;
                    // Discrete equation: sum w_ij (corr_j - corr_i) = rhs_i; here corr_j = err_rim clamped at ghost
                    for c in 0..3 {
                        rhs[idx][c] += w_rim * (-err_rim[c].clamp(-56.0, 56.0));
                    }
                } else {
                    let nj = nnf[n_idx];
                    let is_same = same_patch_step(ni, nj, dx, dy);
                    if is_same {
                        let dl = smooth_lum[n_idx] - l0;
                        weights[idx][m] = (-dl * dl / (2.0 * 26.0 * 26.0)).exp().max(0.05);
                    } else {
                        let si = (ni.y.clamp(0, hi - 1) * wi + ni.x.clamp(0, wi - 1)) as usize;
                        let sj = (nj.y.clamp(0, hi - 1) * wi + nj.x.clamp(0, wi - 1)) as usize;
                        let dc_step = [
                            mean_orig[sj][0] - mean_orig[si][0],
                            mean_orig[sj][1] - mean_orig[si][1],
                            mean_orig[sj][2] - mean_orig[si][2],
                        ];
                        let dg_lum = (0.299 * (guide[n_idx][0] - guide[idx][0])
                            + 0.587 * (guide[n_idx][1] - guide[idx][1])
                            + 0.114 * (guide[n_idx][2] - guide[idx][2]))
                            .abs();
                        if dg_lum > 14.0 {
                            // Likely real horizon edge: attenuate seam flattening so silhouettes remain crisp
                            let dl = smooth_lum[n_idx] - l0;
                            let ww = (-dl * dl / (2.0 * 26.0 * 26.0)).exp().max(0.05);
                            weights[idx][m] = ww;
                        } else {
                            // Artificial illumination step across patch seam: cancel DC jump smoothly!
                            weights[idx][m] = 1.0;
                            for c in 0..3 {
                                let target_g = guide[n_idx][c] - guide[idx][c];
                                rhs[idx][c] += target_g - dc_step[c];
                            }
                        }
                    }
                }
            }
        }
    }

    let mut corr = vec![[0.0f32; 3]; len];

    // Coarse 1/2-scale acceleration grid so global illumination converges across 300px+ holes cleanly
    if wi >= 96 && hi >= 96 {
        let cw = (wi / 2).max(16);
        let ch = (hi / 2).max(16);
        let clen = (cw * ch) as usize;
        let mut c_hole = vec![0u8; clen];
        let mut c_pts: Vec<(i32, i32)> = Vec::new();
        let mut c_rhs = vec![[0.0f32; 3]; clen];
        let mut c_w = vec![[0.0f32; 4]; clen];

        for cy in 0..ch {
            for cx in 0..cw {
                let c_idx = (cy * cw + cx) as usize;
                let mut h_cnt = 0;
                let mut r_sum = [0.0f32; 3];
                let mut w_sum = [0.0f32; 4];
                for oy in 0..2 {
                    let fy = (cy * 2 + oy).min(hi - 1);
                    for ox in 0..2 {
                        let fx = (cx * 2 + ox).min(wi - 1);
                        let f_idx = (fy * wi + fx) as usize;
                        if hole[f_idx] != 0 {
                            h_cnt += 1;
                            for c in 0..3 {
                                r_sum[c] += rhs[f_idx][c];
                            }
                            for m in 0..4 {
                                w_sum[m] += weights[f_idx][m];
                            }
                        }
                    }
                }
                if h_cnt >= 2 {
                    c_hole[c_idx] = 255;
                    c_pts.push((cx, cy));
                    // Restriction scale for coarse grid (balances 2D smooth sources & 1D seam dipoles)
                    let scale = 2.0 / h_cnt as f32;
                    for c in 0..3 {
                        c_rhs[c_idx][c] = r_sum[c] * scale;
                    }
                    for m in 0..4 {
                        c_w[c_idx][m] = (w_sum[m] / h_cnt as f32).max(0.05);
                    }
                }
            }
        }
        // Clear boundary neighbor weights pointing out of bounds on coarse grid
        for &(cx, cy) in &c_pts {
            let c_idx = (cy * cw + cx) as usize;
            for (m, &(dx, dy)) in offsets.iter().enumerate() {
                if cx + dx < 0 || cx + dx >= cw || cy + dy < 0 || cy + dy >= ch {
                    c_w[c_idx][m] = 0.0;
                }
            }
        }
        let mut c_corr = vec![[0.0f32; 3]; clen];
        solve_poisson_corr_grid(cw, ch, &c_pts, &c_hole, &c_w, &c_rhs, &mut c_corr, 90, 1.55);

        for &(x, y) in &hole_pts {
            let fx = (x as f32 * 0.5).clamp(0.0, (cw - 1) as f32);
            let fy = (y as f32 * 0.5).clamp(0.0, (ch - 1) as f32);
            let x0 = fx.floor() as i32;
            let y0 = fy.floor() as i32;
            let x1 = (x0 + 1).min(cw - 1);
            let y1 = (y0 + 1).min(ch - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let idx = (y * wi + x) as usize;
            for c in 0..3 {
                let t0 = c_corr[(y0 * cw + x0) as usize][c] * (1.0 - tx)
                    + c_corr[(y0 * cw + x1) as usize][c] * tx;
                let t1 = c_corr[(y1 * cw + x0) as usize][c] * (1.0 - tx)
                    + c_corr[(y1 * cw + x1) as usize][c] * tx;
                corr[idx][c] = t0 * (1.0 - ty) + t1 * ty;
            }
        }
    }

    solve_poisson_corr_grid(
        wi,
        hi,
        &hole_pts,
        hole,
        &weights,
        &rhs,
        &mut corr,
        fin_sweeps,
        1.45,
    );

    for &(x, y) in &hole_pts {
        let idx = (y * wi + x) as usize;
        let adapted = [
            (synth[idx][0] + corr[idx][0]).clamp(0.0, 255.0),
            (synth[idx][1] + corr[idx][1]).clamp(0.0, 255.0),
            (synth[idx][2] + corr[idx][2]).clamp(0.0, 255.0),
        ];

        let mut min_d = 99i32;
        for dy in -2..=2 {
            let ny = (y + dy).clamp(0, hi - 1);
            for dx in -2..=2 {
                let nx = (x + dx).clamp(0, wi - 1);
                if hole[(ny * wi + nx) as usize] == 0 {
                    min_d = min_d.min(dx.abs().max(dy.abs()));
                }
            }
        }

        let final_rgb = if min_d <= 2 {
            let op = orig[idx];
            let diff = ((adapted[0] - op[0]).powi(2)
                + (adapted[1] - op[1]).powi(2)
                + (adapted[2] - op[2]).powi(2))
            .sqrt();
            let t = (min_d as f32 / 3.0).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let agree = (1.0 - diff / 36.0).clamp(0.0, 1.0);
            let w_orig = (1.0 - s) * agree;
            let w_ad = 1.0 - w_orig;
            [
                (adapted[0] * w_ad + op[0] * w_orig).round() as u8,
                (adapted[1] * w_ad + op[1] * w_orig).round() as u8,
                (adapted[2] * w_ad + op[2] * w_orig).round() as u8,
                255,
            ]
        } else {
            [
                adapted[0].round() as u8,
                adapted[1].round() as u8,
                adapted[2].round() as u8,
                255,
            ]
        };
        img.put_pixel(x as u32, y as u32, Rgba(final_rgb));
    }
}

/// Complete Content-Aware Fill Pipeline:
///   1. Thin-remnant absorption + pinhole closure (`absorb_thin_remnants`)
///   2. Edge-preserving directional structure guide (`build_structure_guide_coarse`)
///   3. Multi-scale coarse-to-fine Criminisi + Signed-Gradient / Mirrored (`hflip`) PatchMatch pyramid
///   4. 2-Level V-Cycle Gradient-Domain Poisson reconstruction at every pyramid level
pub fn content_aware_fill(img: &mut RgbaImage, hole: &[u8]) {
    let (w, h) = img.dimensions();
    if w < 16 || h < 16 || !hole.iter().any(|&v| v != 0) {
        return;
    }

    let orig_img = img.clone();
    let clean_hole = absorb_thin_remnants(&orig_img, hole);
    let (gw, gh, guide_coarse) = build_structure_guide_coarse(&orig_img, &clean_hole);

    let mut hole_gray = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            hole_gray.put_pixel(x, y, Luma([clean_hole[(y * w + x) as usize]]));
        }
    }

    let mut pyr_dims = vec![(w, h)];
    let mut pyr_masks = vec![clean_hole.clone()];
    for _ in 0..3 {
        let Some(&(pw, ph)) = pyr_dims.last() else {
            break;
        };
        if pw.max(ph) <= 220 || pw <= 32 || ph <= 32 {
            break;
        }
        let nw = (pw / 2).max(16);
        let nh = (ph / 2).max(16);
        let m_resized = imageops::resize(&hole_gray, nw, nh, FilterType::Triangle);
        pyr_dims.push((nw, nh));
        pyr_masks.push(
            m_resized
                .pixels()
                .map(|p| if p.0[0] > 2 { 255 } else { 0 })
                .collect(),
        );
    }

    let levels = pyr_dims.len();
    let mut prev_filled: Option<RgbaImage> = None;
    let mut prev_nnf: Option<Vec<NnfEntry>> = None;
    let mut prev_dims = (0u32, 0u32);

    for lvl in (0..levels).rev() {
        let (lw, lh) = pyr_dims[lvl];
        let l_hole = &pyr_masks[lvl];
        let mut l_img = if lvl == 0 {
            orig_img.clone()
        } else {
            imageops::resize(&orig_img, lw, lh, FilterType::Triangle)
        };
        let orig_level = l_img.clone();
        let l_guide = sample_guide_level(gw, gh, &guide_coarse, lw, lh);

        let upsampled_nnf = prev_nnf.as_ref().map(|pnnf| {
            let (pw, ph) = prev_dims;
            let sx = lw as f32 / pw.max(1) as f32;
            let sy = lh as f32 / ph.max(1) as f32;
            let mut out_nnf = vec![NnfEntry { x: 0, y: 0, flip: false }; (lw * lh) as usize];
            for y in 0..lh {
                let py = ((y as f32 / sy).floor() as u32).min(ph - 1);
                let off_y = y as i32 - (py as f32 * sy).round() as i32;
                for x in 0..lw {
                    let px = ((x as f32 / sx).floor() as u32).min(pw - 1);
                    let off_x = x as i32 - (px as f32 * sx).round() as i32;
                    let c = pnnf[(py * pw + px) as usize];
                    let mx = ((c.x as f32 * sx).round() as i32 + if c.flip { -off_x } else { off_x })
                        .clamp(0, lw as i32 - 1);
                    let my = ((c.y as f32 * sy).round() as i32 + off_y).clamp(0, lh as i32 - 1);
                    out_nnf[(y * lw + x) as usize] = NnfEntry {
                        x: mx,
                        y: my,
                        flip: c.flip,
                    };
                }
            }
            out_nnf
        });

        let is_coarsest = prev_filled.is_none();
        if let Some(pf) = &prev_filled {
            let up = imageops::resize(pf, lw, lh, FilterType::Triangle);
            for y in 0..lh {
                for x in 0..lw {
                    let idx = (y * lw + x) as usize;
                    if l_hole[idx] != 0 {
                        if let Some(unnf) = &upsampled_nnf {
                            let c = unnf[idx];
                            if c.x >= 0
                                && c.y >= 0
                                && (c.x as u32) < lw
                                && (c.y as u32) < lh
                                && l_hole[(c.y as u32 * lw + c.x as u32) as usize] == 0
                            {
                                l_img.put_pixel(x, y, *orig_level.get_pixel(c.x as u32, c.y as u32));
                                continue;
                            }
                        }
                        l_img.put_pixel(x, y, *up.get_pixel(x, y));
                    }
                }
            }
        }

        let patch_r = if is_coarsest { 2 } else if lvl >= 2 { 2 } else { 3 };
        let iters = if lvl == 0 { 5 } else { 6 };
        // Tight proportional elevation window (~3.8% of level height) prevents sky/mountain vertical drift
        let max_dy = ((lh as i32) / 26).clamp(5, (lh as i32 / 3).max(5));
        let guide_weight = if lvl >= 2 { 140 } else if lvl == 1 { 90 } else { 55 };

        let nnf = run_patchmatch_level(
            &mut l_img,
            &orig_level,
            &l_guide,
            l_hole,
            l_hole,
            patch_r,
            iters,
            upsampled_nnf.as_deref(),
            is_coarsest,
            max_dy,
            guide_weight,
        );

        if lvl == 0 {
            poisson_seam_and_rim_integrate(&mut l_img, &orig_level, &l_guide, &nnf, l_hole, 64);
        }

        prev_filled = Some(l_img);
        prev_nnf = Some(nnf);
        prev_dims = (lw, lh);
    }

    if let Some(final_img) = prev_filled {
        for (i, px) in img.pixels_mut().enumerate() {
            if clean_hole[i] != 0 {
                let x = (i as u32) % w;
                let y = (i as u32) / w;
                *px = *final_img.get_pixel(x, y);
            }
        }
    }
}
