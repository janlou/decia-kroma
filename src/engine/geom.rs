use crate::engine::ops::{draw_text_opts, measure_text_opts, overlay_rgba, BlendMode, TextAlign, TextDir, TextOptions};
use image::{imageops, GrayImage, Luma, Rgba, RgbaImage};

#[inline]
fn sample_bilinear(img: &RgbaImage, x: f32, y: f32) -> Rgba<u8> {
    let (w, h) = img.dimensions();
    if x < -0.5 || y < -0.5 || x > w as f32 - 0.5 || y > h as f32 - 0.5 {
        return Rgba([0, 0, 0, 0]);
    }
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as u32;
    let y0 = cy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = cx - x0 as f32;
    let dy = cy - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p01 = img.get_pixel(x1, y0).0;
    let p10 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;
    let mut out = [0u8; 4];
    for c in 0..4 {
        let top = p00[c] as f32 * (1.0 - dx) + p01[c] as f32 * dx;
        let bot = p10[c] as f32 * (1.0 - dx) + p11[c] as f32 * dx;
        out[c] = (top * (1.0 - dy) + bot * dy).round().clamp(0.0, 255.0) as u8;
    }
    Rgba(out)
}

pub fn rotate_any(img: &RgbaImage, deg: f32) -> RgbaImage {
    let norm = deg.rem_euclid(360.0);
    if (norm - 0.0).abs() < 1e-3 {
        return img.clone();
    }
    if (norm - 90.0).abs() < 1e-3 {
        return imageops::rotate90(img);
    }
    if (norm - 180.0).abs() < 1e-3 {
        return imageops::rotate180(img);
    }
    if (norm - 270.0).abs() < 1e-3 {
        return imageops::rotate270(img);
    }

    let (w, h) = img.dimensions();
    let rad = deg.to_radians();
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let nw = ((w as f32 * cos_a.abs()) + (h as f32 * sin_a.abs())).ceil() as u32;
    let nh = ((w as f32 * sin_a.abs()) + (h as f32 * cos_a.abs())).ceil() as u32;
    let mut out = RgbaImage::new(nw.max(1), nh.max(1));

    let ocx = w as f32 * 0.5;
    let ocy = h as f32 * 0.5;
    let ncx = nw as f32 * 0.5;
    let ncy = nh as f32 * 0.5;

    for y in 0..nh {
        for x in 0..nw {
            let dx = x as f32 - ncx;
            let dy = y as f32 - ncy;
            let sx = ocx + dx * cos_a + dy * sin_a;
            let sy = ocy - dx * sin_a + dy * cos_a;
            out.put_pixel(x, y, sample_bilinear(img, sx, sy));
        }
    }
    out
}

pub fn skew_image(img: &RgbaImage, skew_x_deg: f32, skew_y_deg: f32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let kx = skew_x_deg.clamp(-60.0, 60.0).to_radians().tan();
    let ky = skew_y_deg.clamp(-60.0, 60.0).to_radians().tan();
    let mut out = RgbaImage::new(w, h);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let det = (1.0 - kx * ky).max(1e-4);

    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let sx = cx + (dx - kx * dy) / det;
            let sy = cy + (dy - ky * dx) / det;
            out.put_pixel(x, y, sample_bilinear(img, sx, sy));
        }
    }
    out
}

fn solve_homography_8(src: [(f32, f32); 4], dst: [(f32, f32); 4]) -> Option<[f32; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (src[i].0 as f64, src[i].1 as f64);
        let (u, v) = (dst[i].0 as f64, dst[i].1 as f64);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let mut pivot = col;
        for row in col + 1..8 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        if a[col][col].abs() < 1e-10 {
            return None;
        }
        let div = a[col][col];
        for c in col..9 {
            a[col][c] /= div;
        }
        for row in 0..8 {
            if row != col {
                let f = a[row][col];
                for c in col..9 {
                    a[row][c] -= f * a[col][c];
                }
            }
        }
    }
    Some([
        a[0][8] as f32,
        a[1][8] as f32,
        a[2][8] as f32,
        a[3][8] as f32,
        a[4][8] as f32,
        a[5][8] as f32,
        a[6][8] as f32,
        a[7][8] as f32,
        1.0,
    ])
}

pub fn perspective_warp(img: &RgbaImage, dst_quad: [(f32, f32); 4]) -> Result<RgbaImage, String> {
    let (w, h) = img.dimensions();
    let src_quad = [
        (0.0, 0.0),
        ((w - 1) as f32, 0.0),
        ((w - 1) as f32, (h - 1) as f32),
        (0.0, (h - 1) as f32),
    ];
    // Inverse homography: dst -> src
    let h_inv = solve_homography_8(dst_quad, src_quad)
        .ok_or_else(|| "Degenerate perspective quad".to_string())?;
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32;
            let fy = y as f32;
            let denom = h_inv[6] * fx + h_inv[7] * fy + h_inv[8];
            if denom.abs() > 1e-5 {
                let sx = (h_inv[0] * fx + h_inv[1] * fy + h_inv[2]) / denom;
                let sy = (h_inv[3] * fx + h_inv[4] * fy + h_inv[5]) / denom;
                out.put_pixel(x, y, sample_bilinear(img, sx, sy));
            }
        }
    }
    Ok(out)
}

pub fn pad_image(
    img: &RgbaImage,
    top: u32,
    right: u32,
    bottom: u32,
    left: u32,
    color: Rgba<u8>,
) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::from_pixel(w + left + right, h + top + bottom, color);
    overlay_rgba(&mut out, img, left as i32, top as i32, 1.0, BlendMode::Normal);
    out
}

pub fn trim_image(img: &RgbaImage, tol: i32) -> RgbaImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return img.clone();
    }
    let corner = img.get_pixel(0, 0).0;
    let is_bg = |p: [u8; 4]| -> bool {
        if corner[3] == 0 {
            p[3] <= tol.max(0) as u8
        } else {
            (p[0] as i32 - corner[0] as i32).abs() <= tol
                && (p[1] as i32 - corner[1] as i32).abs() <= tol
                && (p[2] as i32 - corner[2] as i32).abs() <= tol
                && (p[3] as i32 - corner[3] as i32).abs() <= tol
        }
    };

    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    let mut found = false;
    for y in 0..h {
        for x in 0..w {
            if !is_bg(img.get_pixel(x, y).0) {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if !found {
        return img.clone();
    }
    imageops::crop_imm(img, min_x, min_y, max_x - min_x + 1, max_y - min_y + 1).to_image()
}

pub fn mask_op(mask: &GrayImage, op: &str, radius: f32) -> Result<GrayImage, String> {
    let (w, h) = mask.dimensions();
    match op.to_lowercase().as_str() {
        "invert" => {
            let mut out = mask.clone();
            for p in out.pixels_mut() {
                p.0[0] = 255 - p.0[0];
            }
            Ok(out)
        }
        "feather" => Ok(imageops::blur(mask, radius.max(0.5))),
        "dilate" | "erode" => {
            let r = (radius.round() as i32).clamp(1, 24);
            let is_dilate = op.eq_ignore_ascii_case("dilate");
            let mut out = GrayImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let mut best = if is_dilate { 0u8 } else { 255u8 };
                    for dy in -r..=r {
                        let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
                        for dx in -r..=r {
                            if dx * dx + dy * dy > r * r {
                                continue;
                            }
                            let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                            let v = mask.get_pixel(sx, sy).0[0];
                            best = if is_dilate { best.max(v) } else { best.min(v) };
                        }
                    }
                    out.put_pixel(x, y, Luma([best]));
                }
            }
            Ok(out)
        }
        _ => Err(format!("Unknown mask_op '{op}'; use feather|dilate|erode|invert")),
    }
}

pub fn apply_layer_fx(
    img: &RgbaImage,
    shadow_dx: i32,
    shadow_dy: i32,
    shadow_blur: f32,
    shadow_color: Option<Rgba<u8>>,
    glow_blur: f32,
    glow_color: Option<Rgba<u8>>,
    stroke_w: f32,
    stroke_color: Option<Rgba<u8>>,
) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut canvas = RgbaImage::new(w, h);

    let make_colored_alpha = |col: Rgba<u8>, blur_r: f32, expand_r: i32| -> RgbaImage {
        let mut mask = GrayImage::new(w, h);
        for (x, y, p) in img.enumerate_pixels() {
            mask.put_pixel(x, y, Luma([p.0[3]]));
        }
        if expand_r > 0 {
            if let Ok(dil) = mask_op(&mask, "dilate", expand_r as f32) {
                mask = dil;
            }
        }
        if blur_r > 0.5 {
            mask = imageops::blur(&mask, blur_r);
        }
        let mut layer = RgbaImage::new(w, h);
        let ca = col[3] as f32 / 255.0;
        for (x, y, m) in mask.enumerate_pixels() {
            let a = (m.0[0] as f32 * ca).round().clamp(0.0, 255.0) as u8;
            layer.put_pixel(x, y, Rgba([col[0], col[1], col[2], a]));
        }
        layer
    };

    if let Some(sc) = shadow_color {
        let sh = make_colored_alpha(sc, shadow_blur.max(1.0), 0);
        overlay_rgba(&mut canvas, &sh, shadow_dx, shadow_dy, 1.0, BlendMode::Normal);
    }
    if let Some(gc) = glow_color {
        let gl = make_colored_alpha(gc, glow_blur.max(2.0), 2);
        overlay_rgba(&mut canvas, &gl, 0, 0, 1.0, BlendMode::Normal);
    }
    if let Some(stc) = stroke_color {
        if stroke_w > 0.0 {
            let st = make_colored_alpha(stc, 0.5, stroke_w.round() as i32);
            overlay_rgba(&mut canvas, &st, 0, 0, 1.0, BlendMode::Normal);
        }
    }

    overlay_rgba(&mut canvas, img, 0, 0, 1.0, BlendMode::Normal);
    canvas
}

pub fn blend_px(dst: &mut RgbaImage, x: i32, y: i32, color: Rgba<u8>, cov: f32) {
    let (w, h) = dst.dimensions();
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let sa = (color[3] as f32 / 255.0) * cov.clamp(0.0, 1.0);
    if sa <= 0.001 {
        return;
    }
    let bg = dst.get_pixel(x as u32, y as u32).0;
    let da = bg[3] as f32 / 255.0;
    let oa = sa + da * (1.0 - sa);
    let mut out = [0u8; 4];
    if oa > 0.0 {
        for c in 0..3 {
            let v = (color[c] as f32 * sa + bg[c] as f32 * da * (1.0 - sa)) / oa;
            out[c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out[3] = (oa * 255.0).round().clamp(0.0, 255.0) as u8;
    dst.put_pixel(x as u32, y as u32, Rgba(out));
}

pub fn point_in_poly(px: f32, py: f32, pts: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let n = pts.len();
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-6) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub fn dist_to_segment(px: f32, py: f32, a: (f32, f32), b: (f32, f32)) -> f32 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-6 {
        return ((px - a.0).powi(2) + (py - a.1).powi(2)).sqrt();
    }
    let t = (((px - a.0) * vx + (py - a.1) * vy) / len2).clamp(0.0, 1.0);
    let proj_x = a.0 + t * vx;
    let proj_y = a.1 + t * vy;
    ((px - proj_x).powi(2) + (py - proj_y).powi(2)).sqrt()
}

/// Draw an anti-aliased outer stroke around a (optionally rounded) rectangle.
pub fn draw_rect_stroke(
    dst: &mut RgbaImage,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    radius: u32,
    stroke_color: Rgba<u8>,
    stroke_w: f32,
) {
    if w == 0 || h == 0 || stroke_w <= 0.0 {
        return;
    }
    let hw = w as f32 * 0.5;
    let hh = h as f32 * 0.5;
    let r = (radius as f32).min(hw).min(hh);
    let cx = x as f32 + hw;
    let cy = y as f32 + hh;
    let pad = stroke_w.ceil() as i32 + 2;
    let (dw, dh) = (dst.width() as i32, dst.height() as i32);
    let x0 = (x - pad).max(0);
    let y0 = (y - pad).max(0);
    let x1 = (x + w as i32 + pad).min(dw);
    let y1 = (y + h as i32 + pad).min(dh);

    for py in y0..y1 {
        let qy = (py as f32 + 0.5 - cy).abs() - (hh - r);
        for px in x0..x1 {
            let qx = (px as f32 + 0.5 - cx).abs() - (hw - r);
            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let inside = qx.max(qy).min(0.0);
            let sdf = outside + inside - r;
            // Match Photoshop's OutF stroke: [0, stroke_w] with smooth 1px AA edges
            if sdf >= -0.5 && sdf <= stroke_w + 0.5 {
                let cov_in = (sdf + 0.5).clamp(0.0, 1.0);
                let cov_out = (stroke_w + 0.5 - sdf).clamp(0.0, 1.0);
                let cov = cov_in.min(cov_out);
                if cov > 0.004 {
                    blend_px(dst, px, py, stroke_color, cov);
                }
            }
        }
    }
}

pub fn draw_shape(
    dst: &mut RgbaImage,
    kind: &str,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    fill: Rgba<u8>,
    stroke_color: Option<Rgba<u8>>,
    stroke_w: f32,
    points: u32,
    angle_deg: f32,
) -> Result<(), String> {
    match kind.to_lowercase().as_str() {
        "circle" | "ellipse" => {
            let rx = (w as f32 * 0.5).max(1.0);
            let ry = (if kind == "circle" { w } else { h } as f32 * 0.5).max(1.0);
            let cx = x as f32 + rx;
            let cy = y as f32 + ry;
            let pad = stroke_w.ceil() as i32 + 2;
            for py in (y - pad)..(y + (ry * 2.0) as i32 + pad) {
                for px in (x - pad)..(x + (rx * 2.0) as i32 + pad) {
                    let nx = (px as f32 - cx) / rx;
                    let ny = (py as f32 - cy) / ry;
                    let d = (nx * nx + ny * ny).sqrt();
                    let approx_px = (d - 1.0) * rx.min(ry);
                    if approx_px <= 0.5 {
                        let cov = (0.5 - approx_px).clamp(0.0, 1.0);
                        blend_px(dst, px, py, fill, cov);
                    }
                    if let Some(sc) = stroke_color {
                        if stroke_w > 0.0 && approx_px.abs() <= stroke_w * 0.5 + 0.5 {
                            let cov = (stroke_w * 0.5 + 0.5 - approx_px.abs()).clamp(0.0, 1.0);
                            blend_px(dst, px, py, sc, cov);
                        }
                    }
                }
            }
        }
        "poly" | "star" => {
            let n = points.max(3) as usize;
            let rx = w as f32 * 0.5;
            let ry = h as f32 * 0.5;
            let cx = x as f32 + rx;
            let cy = y as f32 + ry;
            let mut verts = Vec::new();
            let base_ang = (angle_deg - 90.0).to_radians();
            if kind == "star" {
                for i in 0..(n * 2) {
                    let r_mul = if i % 2 == 0 { 1.0 } else { 0.42 };
                    let a = base_ang + (i as f32) * std::f32::consts::PI / n as f32;
                    verts.push((cx + rx * r_mul * a.cos(), cy + ry * r_mul * a.sin()));
                }
            } else {
                for i in 0..n {
                    let a = base_ang + (i as f32) * 2.0 * std::f32::consts::PI / n as f32;
                    verts.push((cx + rx * a.cos(), cy + ry * a.sin()));
                }
            }
            let pad = stroke_w.ceil() as i32 + 2;
            for py in (y - pad)..(y + h as i32 + pad) {
                let fy = py as f32 + 0.5;
                for px in (x - pad)..(x + w as i32 + pad) {
                    let fx = px as f32 + 0.5;
                    let mut min_d = f32::INFINITY;
                    for i in 0..verts.len() {
                        let a = verts[i];
                        let b = verts[(i + 1) % verts.len()];
                        min_d = min_d.min(dist_to_segment(fx, fy, a, b));
                    }
                    let inside = point_in_poly(fx, fy, &verts);
                    let sdf = if inside { -min_d } else { min_d };
                    if sdf <= 0.5 {
                        let cov = (0.5 - sdf).clamp(0.0, 1.0);
                        if cov > 0.004 {
                            blend_px(dst, px, py, fill, cov);
                        }
                    }
                    if let Some(sc) = stroke_color {
                        if stroke_w > 0.0 && min_d <= stroke_w * 0.5 + 0.5 {
                            let cov = (stroke_w * 0.5 + 0.5 - min_d).clamp(0.0, 1.0);
                            if cov > 0.004 {
                                blend_px(dst, px, py, sc, cov);
                            }
                        }
                    }
                }
            }
        }
        "line" | "arrow" => {
            let p0 = (x as f32, y as f32);
            let p1 = ((x + w as i32) as f32, (y + h as i32) as f32);
            let sw = stroke_w.max(3.0);
            let pad = sw.ceil() as i32 + 20;
            let min_x = x.min(x + w as i32) - pad;
            let max_x = x.max(x + w as i32) + pad;
            let min_y = y.min(y + h as i32) - pad;
            let max_y = y.max(y + h as i32) + pad;

            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let d = dist_to_segment(px as f32 + 0.5, py as f32 + 0.5, p0, p1);
                    if d <= sw * 0.5 + 0.5 {
                        let cov = (sw * 0.5 + 0.5 - d).clamp(0.0, 1.0);
                        blend_px(dst, px, py, fill, cov);
                    }
                }
            }
            if kind == "arrow" {
                let ang = (p1.1 - p0.1).atan2(p1.0 - p0.0);
                let head = sw * 3.5;
                let a1 = ang + 2.65;
                let a2 = ang - 2.65;
                let tri = [
                    p1,
                    (p1.0 + head * a1.cos(), p1.1 + head * a1.sin()),
                    (p1.0 + head * a2.cos(), p1.1 + head * a2.sin()),
                ];
                for py in min_y..=max_y {
                    for px in min_x..=max_x {
                        if point_in_poly(px as f32 + 0.5, py as f32 + 0.5, &tri) {
                            blend_px(dst, px, py, fill, 1.0);
                        }
                    }
                }
            }
        }
        "triangle" | "pentagon" | "hexagon" | "octagon" | "diamond" | "rhombus" => {
            let auto_n = match kind.to_lowercase().as_str() {
                "triangle" => 3,
                "diamond" | "rhombus" => 4,
                "pentagon" => 5,
                "hexagon" => 6,
                "octagon" => 8,
                _ => points.max(3),
            };
            return draw_shape(dst, "poly", x, y, w, h, fill, stroke_color, stroke_w, auto_n, angle_deg);
        }
        "ring" | "donut" => {
            let rx = (w as f32 * 0.5).max(1.0);
            let ry = (h as f32 * 0.5).max(1.0);
            let cx = x as f32 + rx;
            let cy = y as f32 + ry;
            let thick = if stroke_w > 0.0 { stroke_w } else { (rx.min(ry) * 0.28).max(3.0) };
            let inner_r = (rx.min(ry) - thick).max(1.0);
            let outer_r = rx.min(ry);
            let pad = 2;
            for py in (y - pad)..(y + h as i32 + pad) {
                for px in (x - pad)..(x + w as i32 + pad) {
                    let nx = (px as f32 - cx) / rx;
                    let ny = (py as f32 - cy) / ry;
                    let d = (nx * nx + ny * ny).sqrt() * outer_r;
                    let cov_out = (outer_r - d + 0.5).clamp(0.0, 1.0);
                    let cov_in = (d - inner_r + 0.5).clamp(0.0, 1.0);
                    let cov = cov_out.min(cov_in);
                    if cov > 0.01 {
                        blend_px(dst, px, py, fill, cov);
                    }
                }
            }
        }
        "pill" | "capsule" => {
            let r = (w.min(h) as f32) * 0.5;
            let pad = stroke_w.ceil() as i32 + 2;
            for py in (y - pad)..(y + h as i32 + pad) {
                let ly = (py - y) as f32;
                let cy = if ly < r { r - ly } else if ly > h as f32 - 1.0 - r { ly - (h as f32 - 1.0 - r) } else { 0.0 };
                for px in (x - pad)..(x + w as i32 + pad) {
                    let lx = (px - x) as f32;
                    let cx = if lx < r { r - lx } else if lx > w as f32 - 1.0 - r { lx - (w as f32 - 1.0 - r) } else { 0.0 };
                    let sdf = if cx > 0.0 && cy > 0.0 {
                        (cx * cx + cy * cy).sqrt() - r
                    } else {
                        let dx = (r - lx).max(lx - (w as f32 - 1.0 - r));
                        let dy = (r - ly).max(ly - (h as f32 - 1.0 - r));
                        dx.max(dy) - r
                    };
                    if sdf <= 0.5 {
                        blend_px(dst, px, py, fill, (0.5 - sdf).clamp(0.0, 1.0));
                    }
                    if let Some(sc) = stroke_color {
                        if stroke_w > 0.0 && sdf.abs() <= stroke_w * 0.5 + 0.5 {
                            blend_px(dst, px, py, sc, (stroke_w * 0.5 + 0.5 - sdf.abs()).clamp(0.0, 1.0));
                        }
                    }
                }
            }
        }
        "heart" => {
            let rx = (w as f32 * 0.5).max(1.0);
            let ry = (h as f32 * 0.5).max(1.0);
            let cx = x as f32 + rx;
            let cy = y as f32 + ry * 1.08;
            let scale = rx.min(ry);
            let pad = stroke_w.ceil() as i32 + 2;
            for py in (y - pad)..(y + h as i32 + pad) {
                let ny = -((py as f32 - cy) / (ry * 0.85));
                for px in (x - pad)..(x + w as i32 + pad) {
                    let nx = (px as f32 - cx) / (rx * 0.85);
                    let a = nx * nx + ny * ny - 1.0;
                    let f = a * a * a - nx * nx * ny * ny * ny;
                    let approx_px = f * scale * 0.35;
                    if approx_px <= 0.5 {
                        blend_px(dst, px, py, fill, (0.5 - approx_px).clamp(0.0, 1.0));
                    }
                    if let Some(sc) = stroke_color {
                        if stroke_w > 0.0 && approx_px.abs() <= stroke_w * 0.5 + 0.5 {
                            blend_px(dst, px, py, sc, (stroke_w * 0.5 + 0.5 - approx_px.abs()).clamp(0.0, 1.0));
                        }
                    }
                }
            }
        }
        "cross" | "plus" => {
            let rx = w as f32 * 0.5;
            let ry = h as f32 * 0.5;
            let cx = x as f32 + rx;
            let cy = y as f32 + ry;
            let arm = (rx.min(ry) * 0.32).max(2.0);
            let rad = angle_deg.to_radians();
            let (ca, sa) = (rad.cos(), rad.sin());
            let pad = 2;
            for py in (y - pad)..(y + h as i32 + pad) {
                for px in (x - pad)..(x + w as i32 + pad) {
                    let dx = px as f32 - cx;
                    let dy = py as f32 - cy;
                    let lx = (dx * ca + dy * sa).abs();
                    let ly = (-dx * sa + dy * ca).abs();
                    let in_h = (lx - rx).max(ly - arm);
                    let in_v = (lx - arm).max(ly - ry);
                    let sdf = in_h.min(in_v);
                    if sdf <= 0.5 {
                        blend_px(dst, px, py, fill, (0.5 - sdf).clamp(0.0, 1.0));
                    }
                }
            }
        }
        _ => return Err(format!("Unknown shape '{kind}'; use rect|circle|ellipse|poly|star|triangle|diamond|pentagon|hexagon|octagon|ring|pill|heart|cross|line|arrow")),
    }
    Ok(())
}

pub fn draw_watermark_grid(
    dst: &mut RgbaImage,
    text: &str,
    size: f32,
    color: Rgba<u8>,
    angle: f32,
    spacing: u32,
    font_path: Option<&str>,
) -> Result<(), String> {
    let opts = TextOptions {
        size,
        color,
        font_path,
        align: TextAlign::Center,
        dir: TextDir::Auto,
        max_w: None,
        tracking: 0.0,
        leading: 0.0,
        stroke_color: None,
        stroke_w: 0.0,
    };
    let (tw, th) = measure_text_opts(text, &opts)?;
    let mut tile = RgbaImage::new(tw + 16, th + 16);
    draw_text_opts(&mut tile, text, 8, 8, &opts)?;
    let rotated = rotate_any(&tile, angle);
    let step = spacing.max(rotated.width() + 20) as i32;
    let (dw, dh) = dst.dimensions();

    for y in (-60..dh as i32 + 60).step_by(step as usize) {
        for x in (-60..dw as i32 + 60).step_by(step as usize) {
            overlay_rgba(dst, &rotated, x, y, 1.0, BlendMode::Normal);
        }
    }
    Ok(())
}

/// Removes bright/white matte halos around transparent cutouts by eroding/decontaminating
/// semi-transparent and 1-2px border pixels using nearby opaque interior colors.
pub fn defringe_alpha(img: &mut RgbaImage, radius: u32, matte_thresh: u8) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let r = radius.clamp(1, 5) as i32;
    let orig = img.clone();

    // Pass 1: Identify pixels touching transparency within `r`
    let has_transparent_neighbor = |x: u32, y: u32| -> bool {
        for dy in -r..=r {
            let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
            for dx in -r..=r {
                let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                if orig.get_pixel(nx, ny).0[3] < 32 {
                    return true;
                }
            }
        }
        false
    };

    for y in 0..h {
        for x in 0..w {
            let p = orig.get_pixel(x, y).0;
            if p[3] == 0 {
                continue;
            }
            let is_fringe = p[3] < 245 || has_transparent_neighbor(x, y);
            if !is_fringe {
                continue;
            }

            // Find nearest solid interior pixel color (alpha >= 245 and not touching transparency)
            let mut best_rgb = None;
            let mut best_d2 = i32::MAX;
            let search = r + 2;
            for dy in -search..=search {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
                for dx in -search..=search {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                    let np = orig.get_pixel(nx, ny).0;
                    if np[3] >= 245 && !has_transparent_neighbor(nx, ny) {
                        let d2 = dx * dx + dy * dy;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_rgb = Some([np[0], np[1], np[2]]);
                        }
                    }
                }
            }

            let luma = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) as u8;
            let out_p = img.get_pixel_mut(x, y);
            if luma >= matte_thresh && p[3] < 230 {
                // Outermost bright semi-transparent halo -> suppress completely
                out_p.0[3] = 0;
            } else if let Some(rgb) = best_rgb {
                // Replace contaminated fringe RGB with clean interior RGB and slightly tighten alpha
                out_p.0[0] = rgb[0];
                out_p.0[1] = rgb[1];
                out_p.0[2] = rgb[2];
                if luma >= matte_thresh {
                    out_p.0[3] = (out_p.0[3] as f32 * 0.5).round() as u8;
                }
            }
        }
    }
}
