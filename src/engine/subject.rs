use crate::engine::analyze::analyze_rgba;
use crate::engine::segment::segment_subject;
use image::{imageops, GrayImage, Luma, RgbaImage};

/// Maps the pipe-style `pos` vocabulary to a rough fraction of the full image.
pub fn region_from_pos(pos: &str, w: u32, h: u32) -> Option<[u32; 4]> {
    let (x, y, rw, rh) = match pos.to_lowercase().replace('_', " ").as_str() {
        "center" => (w / 4, h / 4, w / 2, h / 2),
        "left" | "left center" => (0, h / 4, w / 2, h / 2),
        "right" | "right center" => (w / 2, h / 4, w / 2, h / 2),
        "top" | "top center" => (w / 4, 0, w / 2, h / 2),
        "bottom" | "bottom center" => (w / 4, h / 2, w / 2, h / 2),
        "top left" => (0, 0, w / 2, h / 2),
        "top right" => (w / 2, 0, w / 2, h / 2),
        "bottom left" => (0, h / 2, w / 2, h / 2),
        "bottom right" => (w / 2, h / 2, w / 2, h / 2),
        _ => return None,
    };
    Some([x, y, rw, rh])
}

pub fn region_from_quiet_zone(img: &RgbaImage) -> [u32; 4] {
    let (w, h) = img.dimensions();
    let qz = analyze_rgba("tmp".to_string(), img, None).quiet_zone;
    region_from_pos(&qz, w, h).unwrap_or([w / 4, h / 4, w / 2, h / 2])
}

/// Runs the embedded subject model on a crop around the guided region and maps the resulting
/// object mask back to full-image coordinates. This is the internal version of the
/// manual "crop then analyze" loop the agent used to perform by hand.
pub fn locate_in_region(
    img: &RgbaImage,
    region: [u32; 4],
) -> Result<(GrayImage, [u32; 4], u8), String> {
    let (w, h) = img.dimensions();
    let x0 = region[0].min(w.saturating_sub(1));
    let y0 = region[1].min(h.saturating_sub(1));
    let x1 = (x0 + region[2].max(1)).min(w);
    let y1 = (y0 + region[3].max(1)).min(h);
    if x1 <= x0 || y1 <= y0 {
        return Err("Guided region is empty".to_string());
    }

    let margin = ((x1 - x0).max(y1 - y0) / 4).clamp(24, 96);
    let cx = x0.saturating_sub(margin);
    let cy = y0.saturating_sub(margin);
    let cw = (x1 + margin).min(w) - cx;
    let ch = (y1 + margin).min(h) - cy;
    if cw < 32 || ch < 32 {
        return Err("Guided region is too small for subject detection".to_string());
    }

    let crop = imageops::crop_imm(img, cx, cy, cw, ch).to_image();
    let seg = segment_subject(&crop)?;

    let mut full = GrayImage::new(w, h);
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut count = 0u64;
    for (x, y, p) in seg.mask.enumerate_pixels() {
        if p.0[0] >= 110 {
            let fx = cx + x;
            let fy = cy + y;
            if fx < w && fy < h {
                full.put_pixel(fx, fy, Luma([255]));
                count += 1;
                min_x = min_x.min(fx);
                min_y = min_y.min(fy);
                max_x = max_x.max(fx);
                max_y = max_y.max(fy);
            }
        }
    }
    let total = (w as u64 * h as u64).max(1);
    let coverage = ((count as f64 / total as f64) * 100.0).round().min(255.0) as u8;
    let bbox = if count > 0 {
        [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]
    } else {
        [0, 0, 0, 0]
    };
    Ok((full, bbox, coverage))
}
