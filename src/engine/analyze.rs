use crate::engine::find_by_color::ColorMatchInfo;
use image::RgbaImage;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Serialize)]
pub struct ColorSwatch {
    pub hex: String,
    pub pct: u8,
}

#[derive(Serialize)]
pub struct SubjectInfo {
    pub mask_id: String,
    pub bbox: [u32; 4], // [x, y, w, h]
    pub coverage_pct: u8,
}

#[derive(Serialize)]
pub struct BgInfo {
    /// Exact corner hex colors: [top_left, top_right, bottom_left, bottom_right]
    pub corners: [String; 4],
    /// True if all 4 corners and border samples are within a tight color tolerance
    pub uniform: bool,
    /// Tight bounding box [x, y, w, h] of pixels differing from border/gradient background
    pub content_bbox: [u32; 4],
}

#[derive(Serialize)]
pub struct ImageAnalysis {
    pub image_id: String,
    pub width: u32,
    pub height: u32,
    pub aspect: String,
    pub has_alpha: bool,
    pub brightness_mean: u8,   // 0..255
    pub contrast_std: u8,      // 0..128
    pub clipped_dark_pct: u8,  // % pixels < 10
    pub clipped_light_pct: u8, // % pixels > 245
    pub sharpness: u32,        // Laplacian variance proxy
    pub top_colors: Vec<ColorSwatch>,
    /// Compact 8x8 grid: each row is 8 chars of '0'-'9' representing edge density (busyness)
    pub edge_grid_8x8: Vec<String>,
    /// Compact 8x8 grid: each row is 8 chars of '0'-'9' representing luminance
    pub luma_grid_8x8: Vec<String>,
    /// Best low-activity corner/zone for placing text or overlays without covering subjects
    pub quiet_zone: String,
    pub bg: BgInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub found: Option<ColorMatchInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subjects: Option<Vec<SubjectInfo>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub watermark: Option<SubjectInfo>,
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

pub fn analyze_rgba(
    image_id: String,
    img: &RgbaImage,
    subject: Option<SubjectInfo>,
) -> ImageAnalysis {
    let (w, h) = img.dimensions();
    let total = (w as u64 * h as u64).max(1);

    let g = gcd(w, h);
    let aspect = format!("{}:{}", w / g, h / g);

    // Subsample for ultra-fast analysis on large images (target ~256px max dim)
    let step = ((w.max(h)) / 256).max(1);
    let mut has_alpha = false;
    let mut sum_luma: f64 = 0.0;
    let mut sum_luma_sq: f64 = 0.0;
    let mut sample_count: u64 = 0;
    let mut dark_count: u64 = 0;
    let mut light_count: u64 = 0;
    let mut color_bins: HashMap<u16, u64> = HashMap::new();

    // 8x8 spatial accumulators
    let mut grid_luma = [0f64; 64];
    let mut grid_edge = [0f64; 64];
    let mut grid_cnt = [0u64; 64];

    let mut lap_sum: f64 = 0.0;
    let mut lap_sq: f64 = 0.0;
    let mut lap_cnt: u64 = 0;

    for y in (0..h).step_by(step as usize) {
        let gy = ((y * 8) / h.max(1)).min(7) as usize;
        for x in (0..w).step_by(step as usize) {
            let gx = ((x * 8) / w.max(1)).min(7) as usize;
            let p = img.get_pixel(x, y).0;
            if p[3] < 255 {
                has_alpha = true;
            }
            let luma = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
            sum_luma += luma;
            sum_luma_sq += luma * luma;
            sample_count += 1;

            if luma < 10.0 {
                dark_count += 1;
            } else if luma > 245.0 {
                light_count += 1;
            }

            // 4-bit per channel quantization for dominant colors
            let bin = (((p[0] >> 4) as u16) << 8)
                | (((p[1] >> 4) as u16) << 4)
                | ((p[2] >> 4) as u16);
            *color_bins.entry(bin).or_insert(0) += 1;

            let idx = gy * 8 + gx;
            grid_luma[idx] += luma;
            grid_cnt[idx] += 1;

            // Simple gradient magnitude for edge density & sharpness
            if x + step < w && y + step < h {
                let pr = img.get_pixel(x + step, y).0;
                let pd = img.get_pixel(x, y + step).0;
                let lr = 0.299 * pr[0] as f64 + 0.587 * pr[1] as f64 + 0.114 * pr[2] as f64;
                let ld = 0.299 * pd[0] as f64 + 0.587 * pd[1] as f64 + 0.114 * pd[2] as f64;
                let grad = (luma - lr).abs() + (luma - ld).abs();
                grid_edge[idx] += grad;

                let lap = 2.0 * luma - lr - ld;
                lap_sum += lap;
                lap_sq += lap * lap;
                lap_cnt += 1;
            }
        }
    }

    let sc = sample_count.max(1) as f64;
    let mean = sum_luma / sc;
    let var = (sum_luma_sq / sc) - (mean * mean);
    let std_dev = var.max(0.0).sqrt();

    let lap_mean = lap_sum / lap_cnt.max(1) as f64;
    let sharpness = ((lap_sq / lap_cnt.max(1) as f64) - lap_mean * lap_mean)
        .max(0.0)
        .round() as u32;

    // Top 5 colors
    let mut bins: Vec<(u16, u64)> = color_bins.into_iter().collect();
    bins.sort_by(|a, b| b.1.cmp(&a.1));
    let top_colors = bins
        .into_iter()
        .take(5)
        .map(|(bin, cnt)| {
            let r = ((bin >> 8) & 0xF) as u8 * 17;
            let g = ((bin >> 4) & 0xF) as u8 * 17;
            let b = (bin & 0xF) as u8 * 17;
            ColorSwatch {
                hex: format!("#{:02X}{:02X}{:02X}", r, g, b),
                pct: ((cnt as f64 / sc) * 100.0).round() as u8,
            }
        })
        .collect();

    // Format 8x8 grids into compact 8-char strings ('0'..'9')
    let mut edge_grid_8x8 = Vec::with_capacity(8);
    let mut luma_grid_8x8 = Vec::with_capacity(8);
    let mut corner_scores = [0f64; 4]; // TL, TR, BL, BR

    for gy in 0..8 {
        let mut e_row = String::with_capacity(8);
        let mut l_row = String::with_capacity(8);
        for gx in 0..8 {
            let idx = gy * 8 + gx;
            let cnt = grid_cnt[idx].max(1) as f64;
            let avg_l = (grid_luma[idx] / cnt) / 255.0;
            let avg_e = ((grid_edge[idx] / cnt) / 80.0).min(1.0);

            let lc = ((avg_l * 9.0).round() as u8).min(9);
            let ec = ((avg_e * 9.0).round() as u8).min(9);
            l_row.push((b'0' + lc) as char);
            e_row.push((b'0' + ec) as char);

            if gy < 2 && gx < 3 {
                corner_scores[0] += avg_e;
            } else if gy < 2 && gx >= 5 {
                corner_scores[1] += avg_e;
            } else if gy >= 6 && gx < 3 {
                corner_scores[2] += avg_e;
            } else if gy >= 6 && gx >= 5 {
                corner_scores[3] += avg_e;
            }
        }
        edge_grid_8x8.push(e_row);
        luma_grid_8x8.push(l_row);
    }

    let corners = ["top_left", "top_right", "bottom_left", "bottom_right"];
    let best_corner_idx = corner_scores
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(1);

    let bg = compute_bg_info(img);

    let _ = total;
    ImageAnalysis {
        image_id,
        width: w,
        height: h,
        aspect,
        has_alpha,
        brightness_mean: mean.round().clamp(0.0, 255.0) as u8,
        contrast_std: std_dev.round().clamp(0.0, 128.0) as u8,
        clipped_dark_pct: ((dark_count as f64 / sc) * 100.0).round() as u8,
        clipped_light_pct: ((light_count as f64 / sc) * 100.0).round() as u8,
        sharpness,
        top_colors,
        edge_grid_8x8,
        luma_grid_8x8,
        quiet_zone: corners[best_corner_idx].to_string(),
        bg,
        found: None,
        subjects: subject.map(|s| vec![s]),
        watermark: None,
    }
}

fn px_hex(p: [u8; 4]) -> String {
    format!("#{:02X}{:02X}{:02X}", p[0], p[1], p[2])
}

fn color_dist(a: [u8; 4], b: [u8; 4]) -> i32 {
    (a[0] as i32 - b[0] as i32)
        .abs()
        .max((a[1] as i32 - b[1] as i32).abs())
        .max((a[2] as i32 - b[2] as i32).abs())
}

fn compute_bg_info(img: &RgbaImage) -> BgInfo {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return BgInfo {
            corners: [
                "#000000".into(),
                "#000000".into(),
                "#000000".into(),
                "#000000".into(),
            ],
            uniform: true,
            content_bbox: [0, 0, 0, 0],
        };
    }

    let tl = img.get_pixel(0, 0).0;
    let tr = img.get_pixel(w - 1, 0).0;
    let bl = img.get_pixel(0, h - 1).0;
    let br = img.get_pixel(w - 1, h - 1).0;

    let max_corner_diff = [
        color_dist(tl, tr),
        color_dist(tl, bl),
        color_dist(tl, br),
        color_dist(tr, br),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let uniform = max_corner_diff <= 6;

    // Row-wise border comparison detects content even on vertical studio gradients
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;
    let thresh = 14;

    for y in 0..h {
        let left = img.get_pixel(0, y).0;
        let right = img.get_pixel(w - 1, y).0;
        for x in 0..w {
            let p = img.get_pixel(x, y).0;
            if p[3] > 0 && (color_dist(p, left) > thresh && color_dist(p, right) > thresh) {
                found = true;
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    let content_bbox = if found {
        [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]
    } else {
        [0, 0, 0, 0]
    };

    BgInfo {
        corners: [px_hex(tl), px_hex(tr), px_hex(bl), px_hex(br)],
        uniform,
        content_bbox,
    }
}
