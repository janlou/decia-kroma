use image::{GrayImage, Luma, RgbaImage};
use std::collections::VecDeque;

pub struct WatermarkResult {
    pub mask: GrayImage,
    pub bbox: [u32; 4],
    pub coverage_pct: u8,
}

#[derive(Clone)]
struct GlyphComp {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    mean_grad: f32,
    bright: bool,
    pixels: Vec<(u32, u32)>,
}

impl GlyphComp {
    fn h(&self) -> u32 {
        self.y1 - self.y0
    }
    fn yc(&self) -> f32 {
        (self.y0 + self.y1) as f32 * 0.5
    }
}

/// Detect rendered text/logo watermarks (including surrounding glow or shadow halos)
/// inside `img`, optionally restricted to `search_region` `[x, y, w, h]`.
pub fn detect_watermark(
    img: &RgbaImage,
    search_region: Option<[u32; 4]>,
) -> Option<WatermarkResult> {
    let (iw, ih) = img.dimensions();
    if iw < 32 || ih < 32 {
        return None;
    }

    let (rx0, ry0, rx1, ry1) = match search_region {
        Some([x, y, w, h]) => {
            let x0 = x.min(iw);
            let y0 = y.min(ih);
            let x1 = (x + w).min(iw);
            let y1 = (y + h).min(ih);
            if x1 <= x0 + 16 || y1 <= y0 + 16 {
                return None;
            }
            (x0 as usize, y0 as usize, x1 as usize, y1 as usize)
        }
        None => (0usize, 0usize, iw as usize, ih as usize),
    };

    let rw = rx1 - rx0;
    let rh = ry1 - ry0;

    // 1. Luminance buffer and 2D integral image for fast O(1) local mean background.
    let mut luma = vec![0f32; rw * rh];
    let mut integ = vec![0f64; (rw + 1) * (rh + 1)];
    for y in 0..rh {
        let mut row_sum = 0.0f64;
        for x in 0..rw {
            let p = img.get_pixel((rx0 + x) as u32, (ry0 + y) as u32).0;
            let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            luma[y * rw + x] = l;
            row_sum += l as f64;
            integ[(y + 1) * (rw + 1) + (x + 1)] = integ[y * (rw + 1) + (x + 1)] + row_sum;
        }
    }

    // Local gradient magnitude.
    let mut grad = vec![0f32; rw * rh];
    for y in 1..rh - 1 {
        for x in 1..rw - 1 {
            let gx = (luma[y * rw + (x + 1)] - luma[y * rw + (x - 1)]).abs();
            let gy = (luma[(y + 1) * rw + x] - luma[(y - 1) * rw + x]).abs();
            grad[y * rw + x] = (gx + gy) * 0.5;
        }
    }

    let rad = (iw.min(ih) as usize / 32).clamp(16, 32);
    let mut bright_bin = vec![0u8; rw * rh];
    let mut dark_bin = vec![0u8; rw * rh];

    for y in 0..rh {
        let y0 = y.saturating_sub(rad);
        let y1 = (y + rad + 1).min(rh);
        for x in 0..rw {
            let x0 = x.saturating_sub(rad);
            let x1 = (x + rad + 1).min(rw);
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let sum = integ[y1 * (rw + 1) + x1]
                - integ[y0 * (rw + 1) + x1]
                - integ[y1 * (rw + 1) + x0]
                + integ[y0 * (rw + 1) + x0];
            let local_mean = (sum / area) as f32;
            let diff = luma[y * rw + x] - local_mean;
            let g = grad[y * rw + x];
            if diff > 32.0 || (diff > 20.0 && g > 28.0) {
                bright_bin[y * rw + x] = 1;
            } else if -diff > 32.0 || (-diff > 20.0 && g > 28.0) {
                dark_bin[y * rw + x] = 1;
            }
        }
    }

    let max_gh = (ih / 7).max(72);
    let max_gw = (iw / 6).max(90);

    let mut comps = Vec::new();
    for (bin, is_bright) in [(&bright_bin, true), (&dark_bin, false)] {
        let mut visited = vec![false; rw * rh];
        let mut q = VecDeque::new();
        for sy in 0..rh {
            for sx in 0..rw {
                let sidx = sy * rw + sx;
                if bin[sidx] == 0 || visited[sidx] {
                    continue;
                }
                visited[sidx] = true;
                q.push_back((sx, sy));
                let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx + 1, sy + 1);
                let mut gsum = 0f32;
                let mut pixels = Vec::new();
                while let Some((cx, cy)) = q.pop_front() {
                    let cidx = cy * rw + cx;
                    gsum += grad[cidx];
                    pixels.push((rx0 as u32 + cx as u32, ry0 as u32 + cy as u32));
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx + 1);
                    y1 = y1.max(cy + 1);

                    for dy in -1i32..=1 {
                        let ny = cy as i32 + dy;
                        if ny < 0 || ny >= rh as i32 {
                            continue;
                        }
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as i32 + dx;
                            if nx < 0 || nx >= rw as i32 {
                                continue;
                            }
                            let nidx = (ny as usize) * rw + (nx as usize);
                            if bin[nidx] != 0 && !visited[nidx] {
                                visited[nidx] = true;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
                let cw = (x1 - x0) as u32;
                let ch = (y1 - y0) as u32;
                let area = pixels.len() as u32;
                if ch >= 9 && ch <= max_gh && cw >= 2 && cw <= max_gw && area >= 12 {
                    let fill = area as f32 / (cw * ch) as f32;
                    let mean_grad = gsum / area as f32;
                    if (0.08..=0.92).contains(&fill) && mean_grad >= 18.0 {
                        comps.push(GlyphComp {
                            x0: rx0 as u32 + x0 as u32,
                            y0: ry0 as u32 + y0 as u32,
                            x1: rx0 as u32 + x1 as u32,
                            y1: ry0 as u32 + y1 as u32,
                            mean_grad,
                            bright: is_bright,
                            pixels,
                        });
                    }
                }
            }
        }
    }

    if comps.len() < 3 {
        return None;
    }

    // Group glyph components into horizontal text lines of matching polarity.
    comps.sort_by(|a, b| a.bright.cmp(&b.bright).then(a.y0.cmp(&b.y0)).then(a.x0.cmp(&b.x0)));

    let mut used = vec![false; comps.len()];
    struct LineCluster {
        indices: Vec<usize>,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        avg_h: f32,
        score: f32,
    }
    let mut lines: Vec<LineCluster> = Vec::new();

    for i in 0..comps.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group = vec![i];
        let mut changed = true;
        while changed {
            changed = false;
            for j in 0..comps.len() {
                if used[j] || comps[j].bright != comps[i].bright {
                    continue;
                }
                let matches = group.iter().any(|&g| {
                    let a = &comps[g];
                    let b = &comps[j];
                    let mh = a.h().max(b.h()) as f32;
                    let nh = a.h().min(b.h()) as f32;
                    let dy = (a.yc() - b.yc()).abs();
                    let hgap = if b.x0 >= a.x1 {
                        b.x0 - a.x1
                    } else if a.x0 >= b.x1 {
                        a.x0 - b.x1
                    } else {
                        0
                    };
                    mh <= nh * 1.8 && dy <= mh * 0.50 && (hgap as f32) <= mh * 1.15
                });
                if matches {
                    used[j] = true;
                    group.push(j);
                    changed = true;
                }
            }
        }

        if group.len() < 4 {
            continue;
        }
        let (mut lx0, mut ly0, mut lx1, mut ly1) = (iw, ih, 0u32, 0u32);
        let mut hsum = 0.0f32;
        let mut gsum = 0.0f32;
        for &idx in &group {
            let c = &comps[idx];
            lx0 = lx0.min(c.x0);
            ly0 = ly0.min(c.y0);
            lx1 = lx1.max(c.x1);
            ly1 = ly1.max(c.y1);
            hsum += c.h() as f32;
            gsum += c.mean_grad;
        }
        let avg_h = hsum / group.len() as f32;
        let line_w = (lx1 - lx0) as f32;
        if line_w < avg_h * 2.5 {
            continue;
        }
        let mut h_var = 0.0f32;
        for &idx in &group {
            let dh = comps[idx].h() as f32 - avg_h;
            h_var += dh * dh;
        }
        let h_cv = (h_var / group.len() as f32).sqrt() / avg_h.max(1.0);
        let consistency = (1.0 - h_cv).clamp(0.2, 1.0);
        let avg_grad = gsum / group.len() as f32;
        let yc = (ly0 + ly1) as f32 * 0.5;
        let margin_bonus = if yc <= ih as f32 * 0.22 || yc >= ih as f32 * 0.78 {
            1.65
        } else {
            1.0
        };
        let score = (group.len() as f32) * (line_w / iw as f32 + 0.15) * consistency * (avg_grad / 30.0).clamp(0.5, 2.5) * margin_bonus;
        lines.push(LineCluster {
            indices: group,
            x0: lx0,
            y0: ly0,
            x1: lx1,
            y1: ly1,
            avg_h,
            score,
        });
    }

    if lines.is_empty() {
        return None;
    }

    lines.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let best = &lines[0];
    let mut selected_indices = best.indices.clone();
    let (mut bx0, mut by0, mut bx1, mut by1) = (best.x0, best.y0, best.x1, best.y1);
    let best_h = best.avg_h;

    // Merge closely stacked watermark sub-lines (e.g., two-line watermark).
    for other in lines.iter().skip(1) {
        let vgap = if other.y0 >= by1 {
            other.y0 - by1
        } else if by0 >= other.y1 {
            by0 - other.y1
        } else {
            0
        };
        let horiz_overlap = other.x1 > bx0 && other.x0 < bx1;
        if horiz_overlap && (vgap as f32) <= best_h * 0.85 && other.score >= best.score * 0.25 {
            selected_indices.extend_from_slice(&other.indices);
            bx0 = bx0.min(other.x0);
            by0 = by0.min(other.y0);
            bx1 = bx1.max(other.x1);
            by1 = by1.max(other.y1);
        }
    }

    // Build glyph-shaped mask dilated just enough to cover glow/drop-shadow halos
    // while preserving surrounding background texture right up to the text edges.
    let pad = (best_h * 0.45).round().clamp(12.0, 20.0) as i32;
    let mx0 = bx0.saturating_sub(pad as u32);
    let my0 = by0.saturating_sub(pad as u32);
    let mx1 = (bx1 + pad as u32).min(iw);
    let my1 = (by1 + pad as u32).min(ih);

    let mut mask = GrayImage::new(iw, ih);
    let mut glyph_bin = vec![0u8; (iw * ih) as usize];
    for &idx in &selected_indices {
        for &(px, py) in &comps[idx].pixels {
            glyph_bin[(py * iw + px) as usize] = 1;
        }
    }

    let r2 = pad * pad;
    let mut area = 0u64;
    for my in my0..my1 {
        let sy0 = (my as i32 - pad).max(0) as u32;
        let sy1 = (my as i32 + pad + 1).min(ih as i32) as u32;
        for mx in mx0..mx1 {
            let sx0 = (mx as i32 - pad).max(0) as u32;
            let sx1 = (mx as i32 + pad + 1).min(iw as i32) as u32;
            let mut hit = false;
            'dilate: for sy in sy0..sy1 {
                let dy = sy as i32 - my as i32;
                let dy2 = dy * dy;
                let row = (sy * iw) as usize;
                for sx in sx0..sx1 {
                    let dx = sx as i32 - mx as i32;
                    if dx * dx + dy2 <= r2 && glyph_bin[row + sx as usize] != 0 {
                        hit = true;
                        break 'dilate;
                    }
                }
            }
            if hit {
                mask.put_pixel(mx, my, Luma([255]));
                area += 1;
            }
        }
    }

    let total = (iw as u64 * ih as u64).max(1);
    let coverage_pct = ((area * 100) / total).min(100) as u8;

    Some(WatermarkResult {
        mask,
        bbox: [mx0, my0, mx1 - mx0, my1 - my0],
        coverage_pct,
    })
}
