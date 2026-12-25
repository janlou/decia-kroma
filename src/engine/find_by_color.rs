use image::{GrayImage, Luma, Rgba, RgbaImage};
use serde::Serialize;
use std::collections::VecDeque;

/// Compact metadata returned by `analyze(find_by_color=...)`.
#[derive(Serialize)]
pub struct ColorMatchInfo {
    pub mask_id: String,
    pub bbox: [u32; 4], // [x, y, w, h]
    pub coverage_pct: f32,
}

/// One detected object: its own full-size mask plus compact metadata.
pub struct ColorHit {
    pub mask: GrayImage,
    pub bbox: [u32; 4],
    pub coverage_pct: f32,
    pub area: usize,
}

/// Common colour names → canonical hex and a sensible default tolerance.
const NAMED_COLORS: &[(&str, &str, f32)] = &[
    ("red", "#CC2020", 70.0),
    ("crimson", "#B01030", 70.0),
    ("orange", "#FF8C00", 80.0),
    ("yellow", "#FFD700", 80.0),
    ("gold", "#D4AF37", 75.0),
    ("green", "#22AA44", 80.0),
    ("lime", "#7CFC00", 80.0),
    ("cyan", "#20C0C0", 80.0),
    ("teal", "#008080", 75.0),
    ("blue", "#2060CC", 80.0),
    ("navy", "#101040", 70.0),
    ("purple", "#8030CC", 80.0),
    ("pink", "#FF40A0", 80.0),
    ("magenta", "#FF00FF", 80.0),
    ("brown", "#8B5A2B", 60.0),
    ("gray", "#808080", 55.0),
    ("grey", "#808080", 55.0),
    ("white", "#FFFFFF", 55.0),
    ("black", "#101010", 55.0),
    ("silver", "#C0C0C0", 55.0),
];

fn hex_color(s: &str) -> Option<Rgba<u8>> {
    let h = s.trim().trim_start_matches('#');
    if h.len() != 6 && h.len() != 8 {
        return None;
    }
    let part = |a: usize, b: usize| u8::from_str_radix(&h[a..b], 16).ok();
    Some(Rgba([
        part(0, 2)?,
        part(2, 4)?,
        part(4, 6)?,
        if h.len() == 8 { part(6, 8)? } else { 255 },
    ]))
}

/// Accepts `#RRGGBB`, `#RRGGBBAA`, or a colour name. Returns (color, tolerance).
pub fn parse_color_spec(spec: &str, tol: Option<f32>) -> Result<(Rgba<u8>, f32), String> {
    let key = spec.trim().to_lowercase();
    if let Some(c) = hex_color(&key) {
        return Ok((c, tol.unwrap_or(40.0)));
    }
    for (name, hex, default_tol) in NAMED_COLORS {
        if key == *name {
            if let Some(c) = hex_color(hex) {
                return Ok((c, tol.unwrap_or(*default_tol)));
            }
        }
    }
    Err(format!(
        "Unknown color '{spec}'; use #RRGGBB or one of: {}",
        NAMED_COLORS.iter().map(|(n, _, _)| *n).collect::<Vec<_>>().join("|")
    ))
}

fn saturation(p: [u8; 4]) -> f32 {
    let max = p[0].max(p[1]).max(p[2]) as f32;
    let min = p[0].min(p[1]).min(p[2]) as f32;
    if max <= 0.0 { 0.0 } else { (max - min) / max }
}

fn hue_deg(p: [u8; 4]) -> f32 {
    let (r, g, b) = (p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    if d <= 0.0001 {
        return 0.0;
    }
    let h = if max == r {
        ((g - b) / d) % 6.0
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h * 60.0).rem_euclid(360.0)
}

/// Locates pixels close to a target color and returns a binary mask plus compact metadata.
/// Same tolerant RGB cutoff as `color::replace_color`, with a hue guard (skipped for
/// achromatic targets) and a short connected expansion for shaded parts of an object.
pub fn find_by_color(img: &RgbaImage, color: Rgba<u8>, tol: f32) -> (GrayImage, [u32; 4], f32) {
    let (w, h) = img.dimensions();
    let mut mask = GrayImage::new(w, h);
    let max_d = tol.max(5.0) * 1.6;
    let use_hue = saturation(color.0) >= 0.12;
    let target_hue = hue_deg(color.0);

    let mut queue: VecDeque<(u32, u32, u16)> = VecDeque::new();
    for (x, y, p) in img.enumerate_pixels() {
        if p.0[3] == 0 {
            continue;
        }
        let dr = p.0[0] as f32 - color.0[0] as f32;
        let dg = p.0[1] as f32 - color.0[1] as f32;
        let db = p.0[2] as f32 - color.0[2] as f32;
        if (dr * dr + dg * dg + db * db).sqrt() >= max_d {
            continue;
        }
        if use_hue {
            let hd = (hue_deg(p.0) - target_hue + 540.0).rem_euclid(360.0) - 180.0;
            if hd.abs() > 15.0 {
                continue;
            }
        }
        mask.put_pixel(x, y, Luma([255]));
        queue.push_back((x, y, 0));
    }

    let loose_d = max_d * 2.0;
    let mut seen = vec![false; w as usize * h as usize];
    for &(x, y, _) in &queue {
        seen[y as usize * w as usize + x as usize] = true;
    }
    while let Some((x, y, depth)) = queue.pop_front() {
        if depth >= 18 {
            continue;
        }
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let ni = ny as usize * w as usize + nx as usize;
                if seen[ni] {
                    continue;
                }
                seen[ni] = true;
                let p = img.get_pixel(nx as u32, ny as u32).0;
                if p[3] == 0 {
                    continue;
                }
                let dr = p[0] as f32 - color.0[0] as f32;
                let dg = p[1] as f32 - color.0[1] as f32;
                let db = p[2] as f32 - color.0[2] as f32;
                if (dr * dr + dg * dg + db * db).sqrt() >= loose_d {
                    continue;
                }
                if use_hue {
                    let hd = (hue_deg(p) - target_hue + 540.0).rem_euclid(360.0) - 180.0;
                    if hd.abs() > 20.0 {
                        continue;
                    }
                }
                mask.put_pixel(nx as u32, ny as u32, Luma([255]));
                queue.push_back((nx as u32, ny as u32, depth + 1));
            }
        }
    }

    let (bbox, coverage_pct, _) = mask_stats(&mask);
    (mask, bbox, coverage_pct)
}

fn mask_stats(mask: &GrayImage) -> ([u32; 4], f32, usize) {
    let (w, h) = mask.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut count = 0usize;
    for (x, y, p) in mask.enumerate_pixels() {
        if p.0[0] >= 128 {
            count += 1;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    let total = (w as u64 * h as u64).max(1) as f64;
    let pct = (((count as f64 / total) * 1000.0).round() / 10.0) as f32;
    let bbox = if count > 0 {
        [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]
    } else {
        [0, 0, 0, 0]
    };
    (bbox, pct, count)
}

/// Morphological closing merges nearby specks so one object is not returned as many hits.
fn closing(mask: &GrayImage, r: i32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let wi = w as usize;
    let hi = h as usize;
    let mut cur: Vec<u8> = mask.pixels().map(|p| p.0[0]).collect();
    for pass in 0..2 {
        let mut next = cur.clone();
        for y in 0..hi {
            for x in 0..wi {
                let mut best = if pass == 0 { 0u8 } else { 255u8 };
                for dy in -r..=r {
                    for dx in -r..=r {
                        let nx = (x as i32 + dx).clamp(0, wi as i32 - 1) as usize;
                        let ny = (y as i32 + dy).clamp(0, hi as i32 - 1) as usize;
                        let v = cur[ny * wi + nx];
                        best = if pass == 0 { best.max(v) } else { best.min(v) };
                    }
                }
                next[y * wi + x] = best;
            }
        }
        cur = next;
    }
    GrayImage::from_vec(w, h, cur).unwrap_or_else(|| GrayImage::new(w, h))
}

/// Returns separate objects above an area threshold, largest first, capped at `max_items`.
/// `include_tiny=true` lowers the threshold to a single pixel (caller still caps the list).
pub fn find_by_color_hits(
    img: &RgbaImage,
    color: Rgba<u8>,
    tol: f32,
    include_tiny: bool,
    max_items: usize,
) -> Vec<ColorHit> {
    let (w, h) = img.dimensions();
    let (full, _, _) = find_by_color(img, color, tol);
    let closed = closing(&full, 2);
    let wi = w as usize;
    let hi = h as usize;
    let vals: Vec<u8> = closed.pixels().map(|p| p.0[0]).collect();
    let min_area = if include_tiny {
        1usize
    } else {
        ((wi * hi) / 2000).max(200)
    };

    let mut visited = vec![false; vals.len()];
    let mut hits: Vec<ColorHit> = Vec::new();
    for i in 0..vals.len() {
        if vals[i] < 128 || visited[i] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        q.push_back(i);
        visited[i] = true;
        while let Some(idx) = q.pop_front() {
            comp.push(idx);
            let x = (idx % wi) as i32;
            let y = (idx / wi) as i32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= wi as i32 || ny >= hi as i32 {
                        continue;
                    }
                    let j = ny as usize * wi + nx as usize;
                    if vals[j] >= 128 && !visited[j] {
                        visited[j] = true;
                        q.push_back(j);
                    }
                }
            }
        }
        if comp.len() < min_area {
            continue;
        }
        let mut m = GrayImage::new(w, h);
        for &idx in &comp {
            m.put_pixel((idx % wi) as u32, (idx / wi) as u32, Luma([255]));
        }
        let (bbox, coverage, area) = mask_stats(&m);
        if bbox[2] == 0 || bbox[3] == 0 {
            continue;
        }
        hits.push(ColorHit { mask: m, bbox, coverage_pct: coverage, area });
    }
    hits.sort_by(|a, b| b.area.cmp(&a.area));
    hits.truncate(max_items.max(1));
    hits
}
