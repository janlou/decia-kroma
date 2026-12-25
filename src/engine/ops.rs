use crate::engine::{
    inpaint::{build_hole_mask, harmonic_fill, is_textured_background},
    inpaint_v2::content_aware_fill,
};
use ab_glyph::{Font, FontRef, GlyphId, PxScale, ScaleFont};
use image::{
    imageops::{self, FilterType},
    GrayImage, Rgba, RgbaImage,
};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unicode_bidi::{BidiInfo, Level};

pub fn parse_hex_color(s: &str) -> Result<Rgba<u8>, String> {
    let hex = s.trim().trim_start_matches('#');
    match hex.len() {
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| format!("Invalid color: {s}"))?;
            let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| format!("Invalid color: {s}"))?;
            let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| format!("Invalid color: {s}"))?;
            Ok(Rgba([r, g, b, 255]))
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| format!("Invalid color: {s}"))?;
            let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| format!("Invalid color: {s}"))?;
            let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| format!("Invalid color: {s}"))?;
            let a = u8::from_str_radix(&hex[6..8], 16).map_err(|_| format!("Invalid color: {s}"))?;
            Ok(Rgba([r, g, b, a]))
        }
        _ => Err(format!("Expected #RRGGBB or #RRGGBBAA color, got '{s}'")),
    }
}

#[derive(Clone, Copy)]
pub enum BlendMode {
    Normal,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    HardLight,
    ColorBurn,
    ColorDodge,
    Darken,
    Lighten,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "normal" => Ok(Self::Normal),
            "multiply" => Ok(Self::Multiply),
            "screen" => Ok(Self::Screen),
            "overlay" => Ok(Self::Overlay),
            "soft_light" | "softlight" => Ok(Self::SoftLight),
            "hard_light" | "hardlight" => Ok(Self::HardLight),
            "color_burn" | "colorburn" => Ok(Self::ColorBurn),
            "color_dodge" | "colordodge" => Ok(Self::ColorDodge),
            "darken" => Ok(Self::Darken),
            "lighten" => Ok(Self::Lighten),
            "difference" => Ok(Self::Difference),
            "exclusion" => Ok(Self::Exclusion),
            "hue" => Ok(Self::Hue),
            "saturation" | "sat" => Ok(Self::Saturation),
            "color" => Ok(Self::Color),
            "luminosity" | "luma" => Ok(Self::Luminosity),
            _ => Err(format!("Unknown blend mode: '{s}'")),
        }
    }

    pub fn to_psd_key(self) -> [u8; 4] {
        match self {
            Self::Normal => *b"norm",
            Self::Multiply => *b"mul ",
            Self::Screen => *b"scrn",
            Self::Overlay => *b"over",
            Self::SoftLight => *b"sLit",
            Self::HardLight => *b"hLit",
            Self::ColorBurn => *b"idiv",
            Self::ColorDodge => *b"div ",
            Self::Darken => *b"dark",
            Self::Lighten => *b"lite",
            Self::Difference => *b"diff",
            Self::Exclusion => *b"smud",
            Self::Hue => *b"hue ",
            Self::Saturation => *b"sat ",
            Self::Color => *b"colr",
            Self::Luminosity => *b"lum ",
        }
    }

    pub fn name_from_psd_key(key: &[u8; 4]) -> &'static str {
        match key {
            b"mul " => "multiply",
            b"scrn" => "screen",
            b"over" => "overlay",
            b"sLit" => "soft_light",
            b"hLit" => "hard_light",
            b"idiv" => "color_burn",
            b"div " => "color_dodge",
            b"dark" => "darken",
            b"lite" => "lighten",
            b"diff" => "difference",
            b"smud" => "exclusion",
            b"hue " => "hue",
            b"sat " => "saturation",
            b"colr" => "color",
            b"lum " => "luminosity",
            _ => "normal",
        }
    }

    #[inline]
    fn blend_channel(self, bg: f32, fg: f32) -> f32 {
        match self {
            Self::Normal => fg,
            Self::Multiply => bg * fg,
            Self::Screen => 1.0 - (1.0 - bg) * (1.0 - fg),
            Self::Overlay => {
                if bg < 0.5 {
                    2.0 * bg * fg
                } else {
                    1.0 - 2.0 * (1.0 - bg) * (1.0 - fg)
                }
            }
            Self::HardLight => {
                if fg < 0.5 {
                    2.0 * bg * fg
                } else {
                    1.0 - 2.0 * (1.0 - bg) * (1.0 - fg)
                }
            }
            Self::SoftLight => {
                if fg < 0.5 {
                    bg - (1.0 - 2.0 * fg) * bg * (1.0 - bg)
                } else {
                    let d = if bg <= 0.25 {
                        ((16.0 * bg - 12.0) * bg + 4.0) * bg
                    } else {
                        bg.sqrt()
                    };
                    bg + (2.0 * fg - 1.0) * (d - bg)
                }
            }
            Self::ColorBurn => {
                if fg <= 1e-4 {
                    0.0
                } else {
                    1.0 - ((1.0 - bg) / fg).min(1.0)
                }
            }
            Self::ColorDodge => {
                if fg >= 0.9999 {
                    1.0
                } else {
                    (bg / (1.0 - fg)).min(1.0)
                }
            }
            Self::Darken => bg.min(fg),
            Self::Lighten => bg.max(fg),
            Self::Difference => (bg - fg).abs(),
            Self::Exclusion => bg + fg - 2.0 * bg * fg,
            _ => fg,
        }
    }

    #[inline]
    pub fn blend_rgb(self, bg: [f32; 3], fg: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Hue | Self::Saturation | Self::Color | Self::Luminosity => {
                let lum = |c: [f32; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                let sat = |c: [f32; 3]| c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
                let set_lum = |mut c: [f32; 3], l: f32| -> [f32; 3] {
                    let d = l - lum(c);
                    c[0] += d;
                    c[1] += d;
                    c[2] += d;
                    let l_new = lum(c);
                    let n = c[0].min(c[1]).min(c[2]);
                    let x = c[0].max(c[1]).max(c[2]);
                    if n < 0.0 {
                        for v in &mut c {
                            *v = l_new + ((*v - l_new) * l_new) / (l_new - n + 1e-5);
                        }
                    }
                    if x > 1.0 {
                        for v in &mut c {
                            *v = l_new + ((*v - l_new) * (1.0 - l_new)) / (x - l_new + 1e-5);
                        }
                    }
                    c
                };
                match self {
                    Self::Color => set_lum(fg, lum(bg)),
                    Self::Luminosity => set_lum(bg, lum(fg)),
                    Self::Hue => {
                        let s_bg = sat(bg);
                        let l_bg = lum(bg);
                        let s_fg = sat(fg);
                        if s_fg < 1e-5 {
                            bg
                        } else {
                            let min_fg = fg[0].min(fg[1]).min(fg[2]);
                            let scale = s_bg / s_fg;
                            let adjusted = [
                                (fg[0] - min_fg) * scale,
                                (fg[1] - min_fg) * scale,
                                (fg[2] - min_fg) * scale,
                            ];
                            set_lum(adjusted, l_bg)
                        }
                    }
                    Self::Saturation => {
                        let s_fg = sat(fg);
                        let s_bg = sat(bg);
                        let l_bg = lum(bg);
                        if s_bg < 1e-5 {
                            bg
                        } else {
                            let min_bg = bg[0].min(bg[1]).min(bg[2]);
                            let scale = s_fg / s_bg;
                            let adjusted = [
                                (bg[0] - min_bg) * scale,
                                (bg[1] - min_bg) * scale,
                                (bg[2] - min_bg) * scale,
                            ];
                            set_lum(adjusted, l_bg)
                        }
                    }
                    _ => fg,
                }
            }
            _ => [
                self.blend_channel(bg[0], fg[0]),
                self.blend_channel(bg[1], fg[1]),
                self.blend_channel(bg[2], fg[2]),
            ],
        }
    }
}

pub fn adjust_image(
    img: &mut RgbaImage,
    brightness: f32, // -1.0..1.0 (0 = neutral)
    contrast: f32,   // 0.0..3.0 (1.0 = neutral)
    saturation: f32, // 0.0..3.0 (1.0 = neutral)
    exposure: f32,   // -3.0..3.0 EV (0 = neutral)
    warmth: f32,     // -1.0..1.0 (0 = neutral)
) {
    let exp_mult = 2.0f32.powf(exposure);
    for px in img.pixels_mut() {
        let mut r = (px[0] as f32 / 255.0) * exp_mult + brightness;
        let mut g = (px[1] as f32 / 255.0) * exp_mult + brightness;
        let mut b = (px[2] as f32 / 255.0) * exp_mult + brightness;

        // Contrast around 0.5
        r = (r - 0.5) * contrast + 0.5;
        g = (g - 0.5) * contrast + 0.5;
        b = (b - 0.5) * contrast + 0.5;

        // Warmth (shift R vs B)
        if warmth != 0.0 {
            r += warmth * 0.12;
            b -= warmth * 0.12;
        }

        // Saturation
        if (saturation - 1.0).abs() > 1e-4 {
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            r = luma + (r - luma) * saturation;
            g = luma + (g - luma) * saturation;
            b = luma + (b - luma) * saturation;
        }

        px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
}

pub fn vignette(img: &mut RgbaImage, strength: f32) {
    let (w, h) = img.dimensions();
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let max_dist = (cx * cx + cy * cy).sqrt().max(1.0);
    let s = strength.clamp(0.0, 1.0);

    for (x, y, px) in img.enumerate_pixels_mut() {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let d = (dx * dx + dy * dy).sqrt() / max_dist;
        let factor = (1.0 - s * d * d).clamp(0.0, 1.0);
        px[0] = (px[0] as f32 * factor).round() as u8;
        px[1] = (px[1] as f32 * factor).round() as u8;
        px[2] = (px[2] as f32 * factor).round() as u8;
    }
}

pub fn sharpen(img: &RgbaImage, amount: f32) -> RgbaImage {
    let blurred = imageops::blur(img, 1.2);
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    let k = amount.clamp(0.0, 4.0);
    for (x, y, px) in img.enumerate_pixels() {
        let bp = blurred.get_pixel(x, y);
        let mut res = [0u8; 4];
        for c in 0..3 {
            let orig = px[c] as f32;
            let blur_v = bp[c] as f32;
            res[c] = (orig + k * (orig - blur_v)).clamp(0.0, 255.0).round() as u8;
        }
        res[3] = px[3];
        out.put_pixel(x, y, Rgba(res));
    }
    out
}

pub fn apply_mask_alpha(img: &mut RgbaImage, mask: &GrayImage, threshold: Option<u8>) {
    let (w, h) = img.dimensions();
    let resized_mask;
    let m = if mask.dimensions() != (w, h) {
        resized_mask = imageops::resize(mask, w, h, FilterType::Triangle);
        &resized_mask
    } else {
        mask
    };

    for (x, y, px) in img.enumerate_pixels_mut() {
        let mv = m.get_pixel(x, y).0[0];
        let alpha = match threshold {
            Some(t) => {
                if mv >= t {
                    255
                } else {
                    0
                }
            }
            None => mv,
        };
        px[3] = ((px[3] as u16 * alpha as u16) / 255) as u8;
    }
}

pub fn blur_background_with_mask(img: &RgbaImage, mask: &GrayImage, sigma: f32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let blurred = imageops::blur(img, sigma.max(0.5));
    let resized_mask;
    let m = if mask.dimensions() != (w, h) {
        resized_mask = imageops::resize(mask, w, h, FilterType::Triangle);
        &resized_mask
    } else {
        mask
    };

    let mut out = RgbaImage::new(w, h);
    for (x, y, fg) in img.enumerate_pixels() {
        let bg = blurred.get_pixel(x, y);
        let t = m.get_pixel(x, y).0[0] as f32 / 255.0;
        let mut res = [0u8; 4];
        for c in 0..4 {
            res[c] = (fg[c] as f32 * t + bg[c] as f32 * (1.0 - t)).round() as u8;
        }
        out.put_pixel(x, y, Rgba(res));
    }
    out
}

pub fn overlay_rgba(
    dst: &mut RgbaImage,
    src: &RgbaImage,
    x: i32,
    y: i32,
    opacity: f32,
    mode: BlendMode,
) {
    overlay_rgba_masked(dst, src, x, y, opacity, mode, None);
}

pub fn overlay_rgba_masked(
    dst: &mut RgbaImage,
    src: &RgbaImage,
    x: i32,
    y: i32,
    opacity: f32,
    mode: BlendMode,
    clip_mask: Option<&GrayImage>,
) {
    let (dw, dh) = dst.dimensions();
    let (sw, sh) = src.dimensions();
    let op = opacity.clamp(0.0, 1.0);

    for sy in 0..sh {
        let dy = y + sy as i32;
        if dy < 0 || dy >= dh as i32 {
            continue;
        }
        for sx in 0..sw {
            let dx = x + sx as i32;
            if dx < 0 || dx >= dw as i32 {
                continue;
            }
            let fg = src.get_pixel(sx, sy).0;
            let mask_mul = match clip_mask {
                Some(m) if (dx as u32) < m.width() && (dy as u32) < m.height() => {
                    m.get_pixel(dx as u32, dy as u32).0[0] as f32 / 255.0
                }
                _ => 1.0,
            };
            let fa = (fg[3] as f32 / 255.0) * op * mask_mul;
            if fa <= 0.0 {
                continue;
            }
            let bg = dst.get_pixel(dx as u32, dy as u32).0;
            let ba = bg[3] as f32 / 255.0;

            let bf = [bg[0] as f32 / 255.0, bg[1] as f32 / 255.0, bg[2] as f32 / 255.0];
            let ff = [fg[0] as f32 / 255.0, fg[1] as f32 / 255.0, fg[2] as f32 / 255.0];
            let blended = mode.blend_rgb(bf, ff);

            let mut out = [0u8; 4];
            for c in 0..3 {
                let val = bf[c] * (1.0 - fa) + blended[c] * fa;
                out[c] = (val.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            let oa = fa + ba * (1.0 - fa);
            out[3] = (oa.clamp(0.0, 1.0) * 255.0).round() as u8;
            dst.put_pixel(dx as u32, dy as u32, Rgba(out));
        }
    }
}

pub fn resolve_anchor(
    anchor: &str,
    canvas_w: u32,
    canvas_h: u32,
    item_w: u32,
    item_h: u32,
    margin: i32,
) -> (i32, i32) {
    match anchor.to_lowercase().as_str() {
        "top_left" => (margin, margin),
        "top_right" => (canvas_w as i32 - item_w as i32 - margin, margin),
        "bottom_left" => (margin, canvas_h as i32 - item_h as i32 - margin),
        "bottom_right" => (
            canvas_w as i32 - item_w as i32 - margin,
            canvas_h as i32 - item_h as i32 - margin,
        ),
        "center" => (
            (canvas_w as i32 - item_w as i32) / 2,
            (canvas_h as i32 - item_h as i32) / 2,
        ),
        "top_center" => ((canvas_w as i32 - item_w as i32) / 2, margin),
        "bottom_center" => (
            (canvas_w as i32 - item_w as i32) / 2,
            canvas_h as i32 - item_h as i32 - margin,
        ),
        _ => (margin, margin),
    }
}

/// Clip an RGBA image's alpha channel to a smooth anti-aliased rounded rectangle or circle/ellipse.
pub fn clip_rgba(img: &mut RgbaImage, shape: &str, radius: u32) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let wf = w as f32;
    let hf = h as f32;
    let is_circle = matches!(shape.to_ascii_lowercase().as_str(), "circle" | "ellipse");

    if is_circle {
        let cx = (wf - 1.0) * 0.5;
        let cy = (hf - 1.0) * 0.5;
        let (rx, ry) = if shape.eq_ignore_ascii_case("circle") {
            let r = wf.min(hf) * 0.5;
            (r.max(1.0), r.max(1.0))
        } else {
            ((wf * 0.5).max(1.0), (hf * 0.5).max(1.0))
        };
        let min_r = rx.min(ry);
        for y in 0..h {
            let dy = (y as f32 - cy) / ry;
            for x in 0..w {
                let dx = (x as f32 - cx) / rx;
                let dist_px = (dx * dx + dy * dy).sqrt() * min_r;
                let edge = min_r - dist_px;
                let cov = (edge + 0.5).clamp(0.0, 1.0);
                let px = img.get_pixel_mut(x, y);
                px[3] = ((px[3] as f32) * cov).round().clamp(0.0, 255.0) as u8;
            }
        }
    } else if radius > 0 {
        let r = (radius as f32).min(wf * 0.5).min(hf * 0.5);
        for y in 0..h {
            let py = y as f32;
            let cy = if py < r {
                r - py
            } else if py > hf - 1.0 - r {
                py - (hf - 1.0 - r)
            } else {
                0.0
            };
            for x in 0..w {
                let px_f = x as f32;
                let cx = if px_f < r {
                    r - px_f
                } else if px_f > wf - 1.0 - r {
                    px_f - (wf - 1.0 - r)
                } else {
                    0.0
                };
                if cx > 0.0 && cy > 0.0 {
                    let dist = (cx * cx + cy * cy).sqrt();
                    let cov = (r - dist + 0.5).clamp(0.0, 1.0);
                    let px = img.get_pixel_mut(x, y);
                    px[3] = ((px[3] as f32) * cov).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

pub fn draw_rect(
    dst: &mut RgbaImage,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    color: Rgba<u8>,
    radius: u32,
) {
    let (dw, dh) = dst.dimensions();
    let r = radius.min(w / 2).min(h / 2) as f32;
    let fa = color[3] as f32 / 255.0;
    if fa <= 0.0 {
        return;
    }

    for py in 0..h {
        let dy = y + py as i32;
        if dy < 0 || dy >= dh as i32 {
            continue;
        }
        for px in 0..w {
            let dx = x + px as i32;
            if dx < 0 || dx >= dw as i32 {
                continue;
            }
            let mut cov = 1.0f32;
            if r > 0.0 {
                let cx = if (px as f32) < r {
                    r - px as f32
                } else if (px as f32) > (w as f32 - 1.0 - r) {
                    px as f32 - (w as f32 - 1.0 - r)
                } else {
                    0.0
                };
                let cy = if (py as f32) < r {
                    r - py as f32
                } else if (py as f32) > (h as f32 - 1.0 - r) {
                    py as f32 - (h as f32 - 1.0 - r)
                } else {
                    0.0
                };
                if cx > 0.0 && cy > 0.0 {
                    let dist = (cx * cx + cy * cy).sqrt() - r;
                    cov = (0.5 - dist).clamp(0.0, 1.0);
                    if cov <= 0.0 {
                        continue;
                    }
                }
            }
            let eff_a = fa * cov;
            let bg = dst.get_pixel(dx as u32, dy as u32).0;
            let mut out = [0u8; 4];
            for c in 0..3 {
                let val = bg[c] as f32 * (1.0 - eff_a) + color[c] as f32 * eff_a;
                out[c] = val.clamp(0.0, 255.0).round() as u8;
            }
            let out_a = (color[3] as f32 * cov).round().clamp(0.0, 255.0) as u8;
            out[3] = bg[3].max(out_a);
            dst.put_pixel(dx as u32, dy as u32, Rgba(out));
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

impl TextAlign {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "left" => Ok(Self::Left),
            "center" => Ok(Self::Center),
            "right" => Ok(Self::Right),
            _ => Err(format!("Unknown align '{s}'; expected left|center|right")),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum TextDir {
    Auto,
    Rtl,
    Ltr,
}

impl TextDir {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "rtl" => Ok(Self::Rtl),
            "ltr" => Ok(Self::Ltr),
            _ => Err(format!("Unknown dir '{s}'; expected auto|rtl|ltr")),
        }
    }
}

pub struct TextOptions<'a> {
    pub size: f32,
    pub color: Rgba<u8>,
    pub font_path: Option<&'a str>,
    pub align: TextAlign,
    pub dir: TextDir,
    pub max_w: Option<u32>,
    pub tracking: f32, // 0 = auto, clamped -20..50 px
    pub leading: f32,  // 0 = auto, clamped -40..100 px
    pub stroke_color: Option<Rgba<u8>>,
    pub stroke_w: f32,
}

thread_local! {
    static FONT_WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

pub fn take_font_warnings() -> Vec<String> {
    FONT_WARNINGS.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

fn push_font_warning(msg: String) {
    FONT_WARNINGS.with(|w| {
        let mut v = w.borrow_mut();
        if !v.contains(&msg) {
            v.push(msg);
        }
    });
}

fn collect_font_files(dir: &Path, depth: u8, out: &mut Vec<(String, PathBuf)>) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_font_files(&path, depth - 1, out);
        } else if ft.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "ttf" | "otf" | "ttc") {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    out.push((stem.to_ascii_lowercase(), path));
                }
            }
        }
    }
}

fn os_font_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "windows")]
    {
        dirs.push(PathBuf::from(r"C:\Windows\Fonts"));
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            dirs.push(PathBuf::from(local_app).join("Microsoft").join("Windows").join("Fonts"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/System/Library/Fonts"));
        dirs.push(PathBuf::from("/Library/Fonts"));
        if let Ok(home) = std::env::var("HOME") {
            dirs.push(PathBuf::from(home).join("Library").join("Fonts"));
        }
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        dirs.push(PathBuf::from("/usr/share/fonts"));
        dirs.push(PathBuf::from("/usr/local/share/fonts"));
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home);
            dirs.push(h.join(".local").join("share").join("fonts"));
            dirs.push(h.join(".fonts"));
        }
    }
    dirs
}

fn os_font_index() -> &'static [(String, PathBuf)] {
    static INDEX: OnceLock<Vec<(String, PathBuf)>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut out = Vec::new();
        for dir in os_font_dirs() {
            if dir.is_dir() {
                collect_font_files(&dir, 4, &mut out);
            }
        }
        out
    })
}

fn is_weight_token(t: &str) -> bool {
    matches!(
        t,
        "thin"
            | "extralight"
            | "ultralight"
            | "light"
            | "regular"
            | "normal"
            | "book"
            | "medium"
            | "semibold"
            | "demibold"
            | "bold"
            | "extrabold"
            | "ultrabold"
            | "black"
            | "heavy"
            | "italic"
            | "oblique"
            | "condensed"
            | "narrow"
    )
}

fn tokenize_font_name(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn weight_abbrev(t: &str) -> &'static str {
    match t {
        "bold" => "bd",
        "italic" => "i",
        "light" => "l",
        "black" => "blk",
        "semibold" | "demibold" => "sb",
        _ => "",
    }
}

fn find_similar_os_font(query: &str) -> Option<PathBuf> {
    let q_name = Path::new(query)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(query)
        .to_ascii_lowercase();
    let q_compact: String = q_name.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if q_compact.is_empty() {
        return None;
    }

    let q_tokens = tokenize_font_name(&q_name);
    let mut family_tokens = Vec::new();
    let mut weight_tokens = Vec::new();
    for t in &q_tokens {
        if is_weight_token(t) {
            weight_tokens.push(t.as_str());
        } else {
            family_tokens.push(t.as_str());
        }
    }
    // If query consists only of weight words, treat them as family tokens to avoid blind matches.
    if family_tokens.is_empty() {
        family_tokens = q_tokens.iter().map(|s| s.as_str()).collect();
        weight_tokens.clear();
    }

    let family_compact: String = family_tokens.concat();
    let mut best: Option<(i32, usize, &PathBuf)> = None;

    for (stem, path) in os_font_index() {
        let s_compact: String = stem.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if s_compact.is_empty() {
            continue;
        }
        if stem == &q_name {
            return Some(path.clone());
        }

        let s_tokens = tokenize_font_name(stem);
        let mut score = 0i32;
        let mut matched_family = 0usize;

        if s_compact == q_compact {
            score += 9000;
            matched_family = family_tokens.len();
        } else {
            for &ft in &family_tokens {
                if s_tokens.iter().any(|st| st == ft) {
                    score += 120;
                    matched_family += 1;
                } else if s_compact.contains(ft) || (ft.len() >= 3 && s_tokens.iter().any(|st| st.starts_with(ft))) {
                    score += 70;
                    matched_family += 1;
                }
            }
            if matched_family == 0 {
                if family_compact.len() >= 3 && s_compact.contains(&family_compact) {
                    score += 65;
                    matched_family = 1;
                } else {
                    continue;
                }
            }
            if matched_family == family_tokens.len() {
                score += 60;
            }
        }

        if weight_tokens.is_empty() {
            if s_tokens.iter().any(|st| st == "regular") || s_compact == family_compact {
                score += 20;
            }
        } else {
            for &wt in &weight_tokens {
                let ab = weight_abbrev(wt);
                if s_tokens.iter().any(|st| st == wt)
                    || s_compact.contains(wt)
                    || (!ab.is_empty() && s_compact == format!("{family_compact}{ab}"))
                {
                    score += 35;
                }
            }
        }

        let len_diff = s_compact.len().abs_diff(q_compact.len());
        let replace = match best {
            None => true,
            Some((bs, bd, _)) => score > bs || (score == bs && len_diff < bd),
        };
        if replace {
            best = Some((score, len_diff, path));
        }
    }

    best.map(|(_, _, p)| p.clone())
}

fn try_read_valid_font(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    if FontRef::try_from_slice(&bytes).is_ok() && rustybuzz::Face::from_slice(&bytes, 0).is_some() {
        Some(bytes)
    } else {
        None
    }
}

fn extract_postscript_name(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 12 {
        return None;
    }
    let num_tables = u16::from_be_bytes([bytes[4], bytes[5]]) as usize;
    let mut name_off = 0usize;
    let mut name_len = 0usize;
    for i in 0..num_tables {
        let rec = 12 + i * 16;
        if rec + 16 > bytes.len() {
            return None;
        }
        if &bytes[rec..rec + 4] == b"name" {
            name_off = u32::from_be_bytes([bytes[rec + 8], bytes[rec + 9], bytes[rec + 10], bytes[rec + 11]]) as usize;
            name_len = u32::from_be_bytes([bytes[rec + 12], bytes[rec + 13], bytes[rec + 14], bytes[rec + 15]]) as usize;
            break;
        }
    }
    if name_off == 0 || name_off + 6 > bytes.len() {
        return None;
    }
    let end = name_off.saturating_add(name_len).min(bytes.len());
    let table = &bytes[name_off..end];
    let count = u16::from_be_bytes([table[2], table[3]]) as usize;
    let str_off = u16::from_be_bytes([table[4], table[5]]) as usize;
    let mut fallback: Option<String> = None;
    for i in 0..count {
        let rec = 6 + i * 12;
        if rec + 12 > table.len() {
            break;
        }
        let platform = u16::from_be_bytes([table[rec], table[rec + 1]]);
        let encoding = u16::from_be_bytes([table[rec + 2], table[rec + 3]]);
        let lang = u16::from_be_bytes([table[rec + 4], table[rec + 5]]);
        let name_id = u16::from_be_bytes([table[rec + 6], table[rec + 7]]);
        if name_id != 6 {
            continue;
        }
        let slen = u16::from_be_bytes([table[rec + 8], table[rec + 9]]) as usize;
        let soff = u16::from_be_bytes([table[rec + 10], table[rec + 11]]) as usize;
        let start = str_off + soff;
        let stop = start + slen;
        if stop > table.len() {
            continue;
        }
        let slice = &table[start..stop];
        let decoded = if platform == 3 || platform == 0 {
            let u16s: Vec<u16> = slice
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16(&u16s).ok()
        } else if platform == 1 && encoding == 0 {
            Some(slice.iter().map(|&b| b as char).collect())
        } else {
            None
        };
        if let Some(s) = decoded.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            if platform == 3 && encoding == 1 && lang == 0x0409 {
                return Some(s);
            }
            if fallback.is_none() {
                fallback = Some(s);
            }
        }
    }
    fallback
}

/// Resolve the PostScript font name (`nameID == 6`) and PSD `FontType` (1 = TrueType, 0 = OTF/Type1)
/// using the exact same font resolver used for rasterizing text layers.
pub fn resolve_font_postscript_name(font_hint: Option<&str>) -> Option<(String, u8)> {
    let bytes = load_font_bytes(font_hint).ok()?;
    let ps_name = extract_postscript_name(&bytes)?;
    let font_type = if bytes.starts_with(b"OTTO") { 0 } else { 1 };
    Some((ps_name, font_type))
}

fn load_font_bytes(font_path: Option<&str>) -> Result<Vec<u8>, String> {
    if let Some(p) = font_path {
        let direct = Path::new(p);
        if direct.is_file() {
            let bytes =
                std::fs::read(direct).map_err(|e| format!("Failed to read font '{p}': {e}"))?;
            FontRef::try_from_slice(&bytes).map_err(|e| format!("Invalid font '{p}': {e}"))?;
            rustybuzz::Face::from_slice(&bytes, 0)
                .ok_or_else(|| format!("Unsupported OpenType font '{p}'"))?;
            return Ok(bytes);
        }

        if let Some(matched) = find_similar_os_font(p) {
            if let Some(bytes) = try_read_valid_font(&matched) {
                return Ok(bytes);
            }
        }

        push_font_warning(format!("font '{p}' not found, used default"));
    }

    // Prioritize OS fonts with full Arabic/Persian + Latin coverage (zero internet, zero bloat)
    let candidates = [
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/System/Library/Fonts/GeezaPro.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    ];
    for c in candidates {
        if Path::new(c).is_file() {
            if let Some(bytes) = try_read_valid_font(Path::new(c)) {
                return Ok(bytes);
            }
        }
    }
    for (_, path) in os_font_index() {
        if let Some(bytes) = try_read_valid_font(path) {
            return Ok(bytes);
        }
    }
    Err("No system font found; please specify font=path/to/font.ttf".to_string())
}

#[derive(Clone)]
struct SpanStyle {
    font_idx: usize,
    size: f32,
    color: Rgba<u8>,
    stroke_color: Option<Rgba<u8>>,
    stroke_w: f32,
}

fn tokenize_tag_attrs(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut q_ch = '"';
    for ch in inner.chars() {
        if in_q {
            cur.push(ch);
            if ch == q_ch {
                in_q = false;
            }
        } else if ch == '"' || ch == '\'' {
            in_q = true;
            q_ch = ch;
            cur.push(ch);
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(cur.clone());
                cur.clear();
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn try_parse_open_tag(
    inner: &str,
    parent: &SpanStyle,
    font_cache: &mut Vec<(Option<String>, Vec<u8>)>,
) -> Option<SpanStyle> {
    let tokens = tokenize_tag_attrs(inner.trim());
    if tokens.is_empty() {
        return None;
    }
    let mut next = parent.clone();
    for tok in tokens {
        let eq = tok.find('=')?;
        let k = tok[..eq].trim().to_lowercase();
        let raw_v = tok[eq + 1..].trim();
        let v = if (raw_v.starts_with('"') && raw_v.ends_with('"'))
            || (raw_v.starts_with('\'') && raw_v.ends_with('\''))
        {
            if raw_v.len() >= 2 {
                &raw_v[1..raw_v.len() - 1]
            } else {
                raw_v
            }
        } else {
            raw_v
        };
        match k.as_str() {
            "size" => {
                next.size = v.parse::<f32>().ok()?.clamp(4.0, 1000.0);
            }
            "color" => {
                next.color = parse_hex_color(v).ok()?;
            }
            "stroke_color" => {
                next.stroke_color = Some(parse_hex_color(v).ok()?);
                if next.stroke_w == 0.0 {
                    next.stroke_w = 2.0;
                }
            }
            "stroke_w" => {
                next.stroke_w = v.parse::<f32>().ok()?.clamp(0.0, 50.0);
            }
            "font" => {
                if let Some(idx) = font_cache
                    .iter()
                    .position(|(p, _)| p.as_deref() == Some(v))
                {
                    next.font_idx = idx;
                } else {
                    let bytes = load_font_bytes(Some(v)).ok()?;
                    font_cache.push((Some(v.to_string()), bytes));
                    next.font_idx = font_cache.len() - 1;
                }
            }
            _ => return None, // Unknown key -> treat [...] as literal text
        }
    }
    Some(next)
}

fn parse_rich_text(
    input: &str,
    opts: &TextOptions<'_>,
) -> Result<(String, Vec<(Option<String>, Vec<u8>)>, Vec<SpanStyle>, Vec<usize>), String> {
    let base_bytes = load_font_bytes(opts.font_path)?;
    let mut font_cache = vec![(opts.font_path.map(|s| s.to_string()), base_bytes)];
    let mut styles = vec![SpanStyle {
        font_idx: 0,
        size: opts.size,
        color: opts.color,
        stroke_color: opts.stroke_color,
        stroke_w: opts.stroke_w,
    }];
    let mut stack = vec![0usize];
    let mut plain = String::with_capacity(input.len());
    let mut byte_style = Vec::with_capacity(input.len());

    let mut i = 0usize;
    while i < input.len() {
        let rest = &input[i..];
        if rest.starts_with("[/]") && stack.len() > 1 {
            stack.pop();
            i += 3;
            continue;
        }
        if rest.starts_with('[') {
            if let Some(close_rel) = rest[1..].find(']') {
                let inner = &rest[1..1 + close_rel];
                let after_tag = &rest[2 + close_rel..];
                if after_tag.contains("[/]") {
                    let Some(&top_idx) = stack.last() else {
                        break;
                    };
                    let parent = &styles[top_idx];
                    if let Some(new_style) = try_parse_open_tag(inner, parent, &mut font_cache) {
                        styles.push(new_style);
                        stack.push(styles.len() - 1);
                        i += 2 + close_rel;
                        continue;
                    }
                }
            }
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        let clen = ch.len_utf8();
        let cur_style = stack.last().copied().unwrap_or(0);
        plain.push(ch);
        for _ in 0..clen {
            byte_style.push(cur_style);
        }
        i += clen;
    }

    Ok((plain, font_cache, styles, byte_style))
}

struct ShapedGlyph {
    id: GlyphId,
    x: f32,
    y: f32,
    style_idx: usize,
    font_idx: usize,
}

struct ShapedLine {
    width: f32,
    height: f32,
    ascent: f32,
    glyphs: Vec<ShapedGlyph>,
}

fn ensure_fallback_font(
    plain: &str,
    byte_style: &[usize],
    styles: &[SpanStyle],
    font_cache: &mut Vec<(Option<String>, Vec<u8>)>,
) -> Option<usize> {
    let mut needs_fallback = false;
    let parsed_fonts: Vec<Option<FontRef<'_>>> = font_cache
        .iter()
        .map(|(_, b)| FontRef::try_from_slice(b).ok())
        .collect();
    for (i, ch) in plain.char_indices() {
        if ch.is_whitespace() || ch.is_control() {
            continue;
        }
        let f_idx = styles[byte_style[i]].font_idx;
        if let Some(Some(ref f)) = parsed_fonts.get(f_idx) {
            if f.glyph_id(ch).0 == 0 {
                needs_fallback = true;
                break;
            }
        }
    }
    if !needs_fallback {
        return None;
    }
    drop(parsed_fonts);
    let fb_bytes = load_font_bytes(None).ok()?;
    let idx = font_cache.len();
    font_cache.push((None, fb_bytes));
    Some(idx)
}

fn shape_line_rich(
    line: &str,
    line_styles: &[usize],
    font_cache: &[(Option<String>, Vec<u8>)],
    styles: &[SpanStyle],
    dir: TextDir,
    tracking: f32,
    fallback_font_idx: Option<usize>,
) -> Result<ShapedLine, String> {
    let base_s = &styles[0];
    let base_font = FontRef::try_from_slice(&font_cache[base_s.font_idx].1)
        .map_err(|e| format!("Font error: {e}"))?;
    let base_scaled = base_font.as_scaled(PxScale::from(base_s.size));

    if line.is_empty() {
        return Ok(ShapedLine {
            width: 0.0,
            height: base_scaled.height(),
            ascent: base_scaled.ascent(),
            glyphs: Vec::new(),
        });
    }

    let base_level = match dir {
        TextDir::Auto => None,
        TextDir::Rtl => Some(Level::rtl()),
        TextDir::Ltr => Some(Level::ltr()),
    };

    let bidi = BidiInfo::new(line, base_level);
    let para = &bidi.paragraphs[0];
    let (levels, runs) = bidi.visual_runs(para, para.range.clone());

    let mut cursor_x = 0.0f32;
    let mut glyphs = Vec::new();
    let mut max_h = base_scaled.height();
    let mut max_asc = base_scaled.ascent();
    let trk = tracking.clamp(-20.0, 50.0);

    for run in runs {
        let is_rtl = levels[run.start].is_rtl();

        // Split visual run into contiguous segments sharing the same SpanStyle
        let mut sub_runs: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut s_idx = run.start;
        while s_idx < run.end {
            let st = line_styles[s_idx];
            let mut e_idx = s_idx + 1;
            while e_idx < run.end && line_styles[e_idx] == st {
                e_idx += 1;
            }
            sub_runs.push((s_idx..e_idx, st));
            s_idx = e_idx;
        }
        if is_rtl {
            sub_runs.reverse();
        }

        for (sub_range, st_idx) in sub_runs {
            let st = &styles[st_idx];
            let segment = &line[sub_range];
            let primary_bytes = &font_cache[st.font_idx].1;
            let primary_ab =
                FontRef::try_from_slice(primary_bytes).map_err(|e| format!("Font error: {e}"))?;

            // Split segment into contiguous font runs if any glyph is missing in the primary font.
            let mut font_runs: Vec<(usize, &str)> = Vec::new();
            if let Some(fb_idx) = fallback_font_idx.filter(|&fi| fi != st.font_idx) {
                let mut cur_start = 0usize;
                let mut cur_use_fb: Option<bool> = None;
                for (off, ch) in segment.char_indices() {
                    let use_fb = if ch.is_whitespace() || ch.is_control() {
                        cur_use_fb.unwrap_or(false)
                    } else {
                        primary_ab.glyph_id(ch).0 == 0
                    };
                    match cur_use_fb {
                        None => cur_use_fb = Some(use_fb),
                        Some(prev) if prev != use_fb => {
                            let fi = if prev { fb_idx } else { st.font_idx };
                            font_runs.push((fi, &segment[cur_start..off]));
                            cur_start = off;
                            cur_use_fb = Some(use_fb);
                        }
                        _ => {}
                    }
                }
                if cur_start < segment.len() {
                    let fi = if cur_use_fb.unwrap_or(false) { fb_idx } else { st.font_idx };
                    font_runs.push((fi, &segment[cur_start..]));
                }
                if is_rtl && font_runs.len() > 1 {
                    font_runs.reverse();
                }
            } else {
                font_runs.push((st.font_idx, segment));
            }

            for (use_font_idx, run_text) in font_runs {
                let fbytes = &font_cache[use_font_idx].1;
                let ab_font =
                    FontRef::try_from_slice(fbytes).map_err(|e| format!("Font error: {e}"))?;
                let rb_face = rustybuzz::Face::from_slice(fbytes, 0)
                    .ok_or_else(|| "Invalid OpenType font".to_string())?;
                let scaled = ab_font.as_scaled(PxScale::from(st.size));
                max_h = max_h.max(scaled.height());
                max_asc = max_asc.max(scaled.ascent());

                let scale_factor = st.size / ab_font.height_unscaled().max(1.0);
                let mut buf = rustybuzz::UnicodeBuffer::new();
                buf.push_str(run_text);
                buf.set_direction(if is_rtl {
                    rustybuzz::Direction::RightToLeft
                } else {
                    rustybuzz::Direction::LeftToRight
                });

                let output = rustybuzz::shape(&rb_face, &[], buf);
                for (info, pos) in output.glyph_infos().iter().zip(output.glyph_positions().iter()) {
                    let gx = cursor_x + pos.x_offset as f32 * scale_factor;
                    let gy = -(pos.y_offset as f32 * scale_factor);
                    glyphs.push(ShapedGlyph {
                        id: GlyphId(info.glyph_id as u16),
                        x: gx,
                        y: gy,
                        style_idx: st_idx,
                        font_idx: use_font_idx,
                    });
                    cursor_x += pos.x_advance as f32 * scale_factor + trk;
                }
            }
        }
    }

    Ok(ShapedLine {
        width: cursor_x.max(0.0),
        height: max_h,
        ascent: max_asc,
        glyphs,
    })
}

fn wrap_and_shape_rich(
    plain: &str,
    byte_style: &[usize],
    font_cache: &[(Option<String>, Vec<u8>)],
    styles: &[SpanStyle],
    opts: &TextOptions<'_>,
    fallback_font_idx: Option<usize>,
) -> Result<Vec<ShapedLine>, String> {
    let mut shaped_lines = Vec::new();
    let mut offset = 0usize;

    for raw_line in plain.split('\n') {
        let len = raw_line.len();
        let line_styles = &byte_style[offset..offset + len];
        offset += len + 1; // +1 for '\n'

        let Some(mw) = opts.max_w else {
            shaped_lines.push(shape_line_rich(
                raw_line,
                line_styles,
                font_cache,
                styles,
                opts.dir,
                opts.tracking,
                fallback_font_idx,
            )?);
            continue;
        };

        let mw_f = mw as f32;
        if raw_line.trim().is_empty() {
            shaped_lines.push(shape_line_rich(
                "",
                &[],
                font_cache,
                styles,
                opts.dir,
                opts.tracking,
                fallback_font_idx,
            )?);
            continue;
        }

        // Word-wrap preserving per-byte style indices
        let mut word_ranges = Vec::new();
        let mut w_start = None;
        for (bi, ch) in raw_line.char_indices() {
            if ch.is_whitespace() {
                if let Some(ws) = w_start.take() {
                    word_ranges.push(ws..bi);
                }
            } else if w_start.is_none() {
                w_start = Some(bi);
            }
        }
        if let Some(ws) = w_start {
            word_ranges.push(ws..raw_line.len());
        }

        let mut cur_start = word_ranges[0].start;
        let mut cur_end = word_ranges[0].end;
        for wr in word_ranges.into_iter().skip(1) {
            let candidate = &raw_line[cur_start..wr.end];
            let cand_styles = &line_styles[cur_start..wr.end];
            let test = shape_line_rich(
                candidate,
                cand_styles,
                font_cache,
                styles,
                opts.dir,
                opts.tracking,
                fallback_font_idx,
            )?;
            if test.width > mw_f {
                shaped_lines.push(shape_line_rich(
                    &raw_line[cur_start..cur_end],
                    &line_styles[cur_start..cur_end],
                    font_cache,
                    styles,
                    opts.dir,
                    opts.tracking,
                    fallback_font_idx,
                )?);
                cur_start = wr.start;
                cur_end = wr.end;
            } else {
                cur_end = wr.end;
            }
        }
        shaped_lines.push(shape_line_rich(
            &raw_line[cur_start..cur_end],
            &line_styles[cur_start..cur_end],
            font_cache,
            styles,
            opts.dir,
            opts.tracking,
            fallback_font_idx,
        )?);
    }
    Ok(shaped_lines)
}

pub fn measure_text_opts(content: &str, opts: &TextOptions<'_>) -> Result<(u32, u32), String> {
    let (plain, mut font_cache, styles, byte_style) = parse_rich_text(content, opts)?;
    let fb_idx = ensure_fallback_font(&plain, &byte_style, &styles, &mut font_cache);
    let lines = wrap_and_shape_rich(&plain, &byte_style, &font_cache, &styles, opts, fb_idx)?;
    let max_w = lines.iter().map(|l| l.width).fold(0.0f32, f32::max);
    let leading_adj = opts.leading.clamp(-40.0, 100.0);
    let mut total_h = 0.0f32;
    for (idx, l) in lines.iter().enumerate() {
        if idx + 1 < lines.len() {
            total_h += (l.height * 1.12 + leading_adj).max(l.height * 0.5);
        } else {
            total_h += l.height;
        }
    }
    let max_stroke = styles.iter().map(|s| s.stroke_w).fold(0.0f32, f32::max);
    let pad = (max_stroke * 2.0).ceil() as u32;
    Ok((
        max_w.ceil().max(1.0) as u32 + pad,
        total_h.ceil().max(1.0) as u32 + pad,
    ))
}

fn draw_single_glyph(
    dst: &mut RgbaImage,
    font: &FontRef<'_>,
    scale: PxScale,
    gid: GlyphId,
    gx_pos: f32,
    gy_pos: f32,
    color: Rgba<u8>,
) {
    let (dw, dh) = dst.dimensions();
    let base_alpha = color[3] as f32 / 255.0;
    if base_alpha <= 0.0 {
        return;
    }
    let glyph = gid.with_scale_and_position(scale, ab_glyph::point(gx_pos, gy_pos));
    if let Some(outlined) = font.outline_glyph(glyph) {
        let bounds = outlined.px_bounds();
        outlined.draw(|gx, gy, cov| {
            let px = bounds.min.x as i32 + gx as i32;
            let py = bounds.min.y as i32 + gy as i32;
            if px >= 0 && px < dw as i32 && py >= 0 && py < dh as i32 {
                let a = cov * base_alpha;
                if a > 0.001 {
                    let bg = dst.get_pixel(px as u32, py as u32).0;
                    let mut out = [0u8; 4];
                    for c in 0..3 {
                        let val = bg[c] as f32 * (1.0 - a) + color[c] as f32 * a;
                        out[c] = val.clamp(0.0, 255.0).round() as u8;
                    }
                    out[3] = bg[3].max((a * 255.0).round() as u8);
                    dst.put_pixel(px as u32, py as u32, Rgba(out));
                }
            }
        });
    }
}

pub fn draw_text_opts(
    dst: &mut RgbaImage,
    content: &str,
    x: i32,
    y: i32,
    opts: &TextOptions<'_>,
) -> Result<(), String> {
    let (plain, mut font_cache, styles, byte_style) = parse_rich_text(content, opts)?;
    let fb_idx = ensure_fallback_font(&plain, &byte_style, &styles, &mut font_cache);
    let lines = wrap_and_shape_rich(&plain, &byte_style, &font_cache, &styles, opts, fb_idx)?;
    let block_w = lines.iter().map(|l| l.width).fold(0.0f32, f32::max);
    let leading_adj = opts.leading.clamp(-40.0, 100.0);

    let mut fonts = Vec::with_capacity(font_cache.len());
    for (_, b) in &font_cache {
        fonts.push(FontRef::try_from_slice(b).map_err(|e| format!("Font error: {e}"))?);
    }

    // Pass 1: Strokes (for any glyph whose style has stroke_w > 0)
    let mut cur_y = y as f32;
    for line in &lines {
        let align_dx = match opts.align {
            TextAlign::Left => 0.0,
            TextAlign::Center => (block_w - line.width) * 0.5,
            TextAlign::Right => block_w - line.width,
        };
        let line_x = x as f32 + align_dx;
        let baseline_y = cur_y + line.ascent;

        for g in &line.glyphs {
            let st = &styles[g.style_idx];
            if st.stroke_w > 0.0 {
                if let Some(sc) = st.stroke_color {
                    let scale = PxScale::from(st.size);
                    for i in 0..8 {
                        let angle = (i as f32) * std::f32::consts::FRAC_PI_4;
                        draw_single_glyph(
                            dst,
                            &fonts[g.font_idx],
                            scale,
                            g.id,
                            line_x + g.x + angle.cos() * st.stroke_w,
                            baseline_y + g.y + angle.sin() * st.stroke_w,
                            sc,
                        );
                    }
                }
            }
        }
        cur_y += (line.height * 1.12 + leading_adj).max(line.height * 0.5);
    }

    // Pass 2: Fills
    let mut cur_y = y as f32;
    for line in &lines {
        let align_dx = match opts.align {
            TextAlign::Left => 0.0,
            TextAlign::Center => (block_w - line.width) * 0.5,
            TextAlign::Right => block_w - line.width,
        };
        let line_x = x as f32 + align_dx;
        let baseline_y = cur_y + line.ascent;

        for g in &line.glyphs {
            let st = &styles[g.style_idx];
            draw_single_glyph(
                dst,
                &fonts[g.font_idx],
                PxScale::from(st.size),
                g.id,
                line_x + g.x,
                baseline_y + g.y,
                st.color,
            );
        }
        cur_y += (line.height * 1.12 + leading_adj).max(line.height * 0.5);
    }
    Ok(())
}

pub fn smart_crop(
    img: &RgbaImage,
    target_w: u32,
    target_h: u32,
    focus_center: Option<(u32, u32)>,
) -> RgbaImage {
    let (w, h) = img.dimensions();
    let target_ratio = target_w as f32 / target_h.max(1) as f32;
    let current_ratio = w as f32 / h.max(1) as f32;

    let (crop_w, crop_h) = if current_ratio > target_ratio {
        let cw = ((h as f32) * target_ratio).round() as u32;
        (cw.min(w), h)
    } else {
        let ch = ((w as f32) / target_ratio).round() as u32;
        (w, ch.min(h))
    };

    let (cx, cy) = focus_center.unwrap_or((w / 2, h / 2));
    let x = cx.saturating_sub(crop_w / 2).min(w.saturating_sub(crop_w));
    let y = cy.saturating_sub(crop_h / 2).min(h.saturating_sub(crop_h));

    let cropped = imageops::crop_imm(img, x, y, crop_w, crop_h).to_image();
    imageops::resize(&cropped, target_w, target_h, FilterType::Lanczos3)
}

pub fn make_gradient_canvas_ext(
    w: u32,
    h: u32,
    color_a: Rgba<u8>,
    color_b: Rgba<u8>,
    angle_deg: f32,
    radial: bool,
) -> RgbaImage {
    let mut out = RgbaImage::new(w, h);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let max_r = (cx * cx + cy * cy).sqrt().max(1.0);
    let rad = (angle_deg - 90.0).to_radians();
    let (dx, dy) = (rad.cos(), rad.sin());
    let span = (w as f32 * dx.abs() + h as f32 * dy.abs()).max(1.0);

    for y in 0..h {
        for x in 0..w {
            let t = if radial {
                (((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() / max_r).clamp(0.0, 1.0)
            } else {
                let proj = (x as f32 - cx) * dx + (y as f32 - cy) * dy;
                (proj / span + 0.5).clamp(0.0, 1.0)
            };
            let px = Rgba([
                (color_a[0] as f32 * (1.0 - t) + color_b[0] as f32 * t).round() as u8,
                (color_a[1] as f32 * (1.0 - t) + color_b[1] as f32 * t).round() as u8,
                (color_a[2] as f32 * (1.0 - t) + color_b[2] as f32 * t).round() as u8,
                (color_a[3] as f32 * (1.0 - t) + color_b[3] as f32 * t).round() as u8,
            ]);
            out.put_pixel(x, y, px);
        }
    }
    out
}

fn mask_bbox(mask: &GrayImage, thresh: u8) -> Option<[u32; 4]> {
    let (w, h) = mask.dimensions();
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    let mut found = false;
    for (x, y, p) in mask.enumerate_pixels() {
        if p.0[0] >= thresh {
            found = true;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    if found {
        Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
    } else {
        None
    }
}

pub fn crop_subject_with_mask(img: &RgbaImage, mask: &GrayImage, pad: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let [bx, by, bw, bh] = mask_bbox(mask, 32).unwrap_or([0, 0, w, h]);
    let x0 = bx.saturating_sub(pad);
    let y0 = by.saturating_sub(pad);
    let x1 = (bx + bw + pad).min(w);
    let y1 = (by + bh + pad).min(h);
    imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image()
}

pub fn scale_subject_in_place(
    img: &RgbaImage,
    mask: &GrayImage,
    scale: f32,
    pos: Option<&str>,
    fill: &str,
) -> Result<RgbaImage, String> {
    let (w, h) = img.dimensions();
    let resized_mask;
    let m = if mask.dimensions() != (w, h) {
        resized_mask = imageops::resize(mask, w, h, FilterType::Triangle);
        &resized_mask
    } else {
        mask
    };

    let [bx, by, bw, bh] = mask_bbox(m, 32)
        .ok_or_else(|| "No subject detected to scale".to_string())?;

    // 1. Extract subject cutout with soft alpha from mask, defringe, and premultiply
    let mut cutout = imageops::crop_imm(img, bx, by, bw, bh).to_image();
    for y in 0..bh {
        for x in 0..bw {
            let ma = m.get_pixel(bx + x, by + y).0[0];
            let p = cutout.get_pixel_mut(x, y);
            p.0[3] = ((p.0[3] as u16 * ma as u16) / 255) as u8;
        }
    }
    crate::engine::geom::defringe_alpha(&mut cutout, 2, 220);
    for p in cutout.pixels_mut() {
        let a = p.0[3] as f32 / 255.0;
        if a <= 0.0 {
            p.0 = [0, 0, 0, 0];
        } else {
            p.0[0] = (p.0[0] as f32 * a).round().clamp(0.0, 255.0) as u8;
            p.0[1] = (p.0[1] as f32 * a).round().clamp(0.0, 255.0) as u8;
            p.0[2] = (p.0[2] as f32 * a).round().clamp(0.0, 255.0) as u8;
        }
    }

    // 2. Reconstruct background behind subject according to `fill` mode
    let mut bg = img.clone();
    let fill_lc = fill.trim().to_lowercase();
    let dilate_r = (w.max(h) / 130).clamp(6, 10) as i32;
    let hole = build_hole_mask(m, w, h, 16, dilate_r);

    if fill_lc == "none" || fill_lc == "transparent" {
        for (i, px) in bg.pixels_mut().enumerate() {
            if hole[i] != 0 {
                px.0 = [0, 0, 0, 0];
            }
        }
    } else if fill_lc.starts_with('#') {
        let col = parse_hex_color(&fill_lc)?;
        for (i, px) in bg.pixels_mut().enumerate() {
            if hole[i] != 0 {
                *px = col;
            }
        }
    } else if fill_lc == "smooth" {
        harmonic_fill(&mut bg, &hole, 48);
    } else if fill_lc == "patch" || (fill_lc == "auto" && is_textured_background(img, &hole)) {
        content_aware_fill(&mut bg, &hole);
    } else {
        // Fast studio-gradient / solid row-wise edge interpolation
        for y in 0..h {
            let mut x = 0u32;
            while x < w {
                if m.get_pixel(x, y).0[0] >= 20 {
                    let start = x;
                    while x < w && m.get_pixel(x, y).0[0] >= 20 {
                        x += 1;
                    }
                    let end = x;
                    let left_px = if start > 0 {
                        img.get_pixel(start - 1, y).0
                    } else if end < w {
                        img.get_pixel(end, y).0
                    } else {
                        img.get_pixel(0, y).0
                    };
                    let right_px = if end < w {
                        img.get_pixel(end, y).0
                    } else {
                        left_px
                    };
                    let span = (end - start).max(1) as f32;
                    for mx in start..end {
                        let t = (mx - start) as f32 / span;
                        let interp = Rgba([
                            (left_px[0] as f32 * (1.0 - t) + right_px[0] as f32 * t).round() as u8,
                            (left_px[1] as f32 * (1.0 - t) + right_px[1] as f32 * t).round() as u8,
                            (left_px[2] as f32 * (1.0 - t) + right_px[2] as f32 * t).round() as u8,
                            255,
                        ]);
                        bg.put_pixel(mx, y, interp);
                    }
                } else {
                    x += 1;
                }
            }
        }
    }

    // 3. Scale premultiplied cutout without ringing, then un-premultiply and composite back
    let s = scale.clamp(0.05, 4.0);
    let nw = ((bw as f32 * s).round() as u32).max(1);
    let nh = ((bh as f32 * s).round() as u32).max(1);
    let filter = if s < 1.0 {
        FilterType::Triangle
    } else {
        FilterType::CatmullRom
    };
    let mut scaled_cutout = imageops::resize(&cutout, nw, nh, filter);
    for p in scaled_cutout.pixels_mut() {
        let a = p.0[3];
        if a == 0 {
            p.0 = [0, 0, 0, 0];
        } else if a < 255 {
            let inv = 255.0 / a as f32;
            p.0[0] = (p.0[0] as f32 * inv).round().clamp(0.0, 255.0) as u8;
            p.0[1] = (p.0[1] as f32 * inv).round().clamp(0.0, 255.0) as u8;
            p.0[2] = (p.0[2] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        }
    }

    let (dx, dy) = match pos {
        Some("bottom") | Some("anchor_bottom") => {
            // Keep subject's horizontal center & original bottom edge fixed (shrinks downward)
            let cx = bx as i32 + bw as i32 / 2;
            let orig_bottom = by as i32 + bh as i32;
            (cx - nw as i32 / 2, orig_bottom - nh as i32)
        }
        Some("top") | Some("anchor_top") => {
            let cx = bx as i32 + bw as i32 / 2;
            (cx - nw as i32 / 2, by as i32)
        }
        Some(anchor) => resolve_anchor(anchor, w, h, nw, nh, 24),
        None => {
            // Keep original subject center
            let cx = bx as i32 + bw as i32 / 2;
            let cy = by as i32 + bh as i32 / 2;
            (cx - nw as i32 / 2, cy - nh as i32 / 2)
        }
    };

    overlay_rgba(&mut bg, &scaled_cutout, dx, dy, 1.0, BlendMode::Normal);
    Ok(bg)
}

pub fn replace_background_by_border(
    img: &mut RgbaImage,
    top_color: Rgba<u8>,
    bottom_color: Option<Rgba<u8>>,
    tol: i32,
) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let bot = bottom_color.unwrap_or(top_color);
    let denom_y = h.saturating_sub(1).max(1) as f32;
    let denom_x = w.saturating_sub(1).max(1) as f32;
    let t_low = tol.max(1) as f32;
    let t_high = (tol.max(1) * 2) as f32;

    for y in 0..h {
        let ty = y as f32 / denom_y;
        let target_bg = [
            (top_color[0] as f32 * (1.0 - ty) + bot[0] as f32 * ty).round() as u8,
            (top_color[1] as f32 * (1.0 - ty) + bot[1] as f32 * ty).round() as u8,
            (top_color[2] as f32 * (1.0 - ty) + bot[2] as f32 * ty).round() as u8,
            (top_color[3] as f32 * (1.0 - ty) + bot[3] as f32 * ty).round() as u8,
        ];
        let left = img.get_pixel(0, y).0;
        let right = img.get_pixel(w - 1, y).0;

        for x in 0..w {
            let tx = x as f32 / denom_x;
            let ref_r = left[0] as f32 * (1.0 - tx) + right[0] as f32 * tx;
            let ref_g = left[1] as f32 * (1.0 - tx) + right[1] as f32 * tx;
            let ref_b = left[2] as f32 * (1.0 - tx) + right[2] as f32 * tx;

            let p = img.get_pixel_mut(x, y);
            let dr = (p.0[0] as f32 - ref_r).abs();
            let dg = (p.0[1] as f32 - ref_g).abs();
            let db = (p.0[2] as f32 - ref_b).abs();
            let dist = dr.max(dg).max(db);

            if dist <= t_low {
                p.0 = target_bg;
            } else if dist < t_high {
                let fg_w = ((dist - t_low) / (t_high - t_low)).clamp(0.01, 1.0);
                if target_bg[3] == 0 {
                    // Decontaminate foreground RGB by removing the background matte contribution
                    let ref_rgb = [ref_r, ref_g, ref_b];
                    for c in 0..3 {
                        let unblended = (p.0[c] as f32 - ref_rgb[c] * (1.0 - fg_w)) / fg_w;
                        p.0[c] = unblended.round().clamp(0.0, 255.0) as u8;
                    }
                    p.0[3] = (p.0[3] as f32 * fg_w).round().clamp(0.0, 255.0) as u8;
                } else {
                    for c in 0..3 {
                        p.0[c] = (target_bg[c] as f32 * (1.0 - fg_w) + p.0[c] as f32 * fg_w)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                    p.0[3] = ((target_bg[3] as f32 * (1.0 - fg_w) + p.0[3] as f32 * fg_w)
                        .round()
                        .clamp(0.0, 255.0)) as u8;
                }
            }
        }
    }
}

/// Reads an image from disk and applies EXIF orientation (tags 1..=8) if present.
pub fn open_rgba_oriented(path: &str) -> Result<RgbaImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read '{path}': {e}"))?;
    let mut img = image::load_from_memory(&bytes)
        .map_err(|e| format!("Failed to decode '{path}': {e}"))?
        .to_rgba8();
    let orient = detect_exif_orientation(&bytes).unwrap_or(1);
    img = match orient {
        2 => imageops::flip_horizontal(&img),
        3 => imageops::rotate180(&img),
        4 => imageops::flip_vertical(&img),
        5 => imageops::flip_horizontal(&imageops::rotate90(&img)),
        6 => imageops::rotate90(&img),
        7 => imageops::flip_horizontal(&imageops::rotate270(&img)),
        8 => imageops::rotate270(&img),
        _ => img,
    };
    Ok(img)
}

fn detect_exif_orientation(bytes: &[u8]) -> Option<u16> {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        // JPEG: scan APP1 markers
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            let marker = bytes[i + 1];
            if marker == 0xDA || marker == 0xD9 {
                break; // SOS or EOI
            }
            if marker == 0x00 || (0xD0..=0xD8).contains(&marker) {
                i += 2;
                continue;
            }
            let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if seg_len < 2 || i + 2 + seg_len > bytes.len() {
                break;
            }
            if marker == 0xE1 && seg_len >= 8 && &bytes[i + 4..i + 10] == b"Exif\0\0" {
                if let Some(o) = parse_tiff_orientation(&bytes[i + 10..i + 2 + seg_len]) {
                    return Some(o);
                }
            }
            i += 2 + seg_len;
        }
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let mut i = 12usize;
        while i + 8 <= bytes.len() {
            let chunk_len = u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]) as usize;
            let payload_start = i + 8;
            let payload_end = (payload_start + chunk_len).min(bytes.len());
            if &bytes[i..i + 4] == b"EXIF" && payload_end > payload_start {
                let mut tiff = &bytes[payload_start..payload_end];
                if tiff.starts_with(b"Exif\0\0") {
                    tiff = &tiff[6..];
                }
                if let Some(o) = parse_tiff_orientation(tiff) {
                    return Some(o);
                }
            }
            i = payload_start + chunk_len + (chunk_len & 1);
        }
    }
    None
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<u16> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let b = tiff.get(off..off + 2)?;
        Some(if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b = tiff.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    if read_u16(2)? != 42 {
        return None;
    }
    let ifd0 = read_u32(4)? as usize;
    let count = read_u16(ifd0)? as usize;
    for idx in 0..count {
        let entry = ifd0 + 2 + idx * 12;
        let tag = read_u16(entry)?;
        if tag == 0x0112 {
            let typ = read_u16(entry + 2)?;
            let cnt = read_u32(entry + 4)?;
            if typ == 3 && cnt == 1 {
                return read_u16(entry + 8);
            }
        }
    }
    None
}

/// Fades an image's alpha smoothly to transparent along a direction (`bottom|top|left|right|radial`).
pub fn fade_rgba(img: &mut RgbaImage, dir: &str, start: f32, end: f32) -> Result<(), String> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Ok(());
    }
    let s = start.clamp(0.0, 1.0);
    let e = end.clamp(s + 0.001, 1.0);
    let span = e - s;
    let mode = dir.trim().to_ascii_lowercase();
    match mode.as_str() {
        "bottom" | "top" | "left" | "right" | "radial" => {}
        _ => return Err(format!("Unsupported fade dir '{dir}' (use bottom|top|left|right|radial)")),
    }
    let wf = (w - 1).max(1) as f32;
    let hf = (h - 1).max(1) as f32;
    for y in 0..h {
        let ny = y as f32 / hf;
        for x in 0..w {
            let nx = x as f32 / wf;
            let t = match mode.as_str() {
                "bottom" => ny,
                "top" => 1.0 - ny,
                "right" => nx,
                "left" => 1.0 - nx,
                _ => {
                    let dx = (nx - 0.5) * 2.0;
                    let dy = (ny - 0.5) * 2.0;
                    (dx * dx + dy * dy).sqrt().min(1.0)
                }
            };
            let keep = if t <= s {
                1.0
            } else if t >= e {
                0.0
            } else {
                let u = (t - s) / span;
                1.0 - (u * u * (3.0 - 2.0 * u))
            };
            let p = img.get_pixel_mut(x, y);
            p.0[3] = ((p.0[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

/// Composites `edited` back onto `orig` using `mask` (optionally inverted).
pub fn blend_masked_rgba(orig: &RgbaImage, edited: &mut RgbaImage, mask: &GrayImage, invert: bool) {
    let (w, h) = edited.dimensions();
    let resized_mask;
    let m = if mask.dimensions() == (w, h) {
        mask
    } else {
        resized_mask = imageops::resize(mask, w, h, FilterType::Triangle);
        &resized_mask
    };
    for y in 0..h {
        for x in 0..w {
            let mut a = m.get_pixel(x, y).0[0] as f32 / 255.0;
            if invert {
                a = 1.0 - a;
            }
            if a <= 0.001 {
                *edited.get_pixel_mut(x, y) = *orig.get_pixel(x, y);
            } else if a < 0.999 {
                let o = orig.get_pixel(x, y).0;
                let e = edited.get_pixel(x, y).0;
                let inv = 1.0 - a;
                *edited.get_pixel_mut(x, y) = Rgba([
                    (o[0] as f32 * inv + e[0] as f32 * a).round().clamp(0.0, 255.0) as u8,
                    (o[1] as f32 * inv + e[1] as f32 * a).round().clamp(0.0, 255.0) as u8,
                    (o[2] as f32 * inv + e[2] as f32 * a).round().clamp(0.0, 255.0) as u8,
                    (o[3] as f32 * inv + e[3] as f32 * a).round().clamp(0.0, 255.0) as u8,
                ]);
            }
        }
    }
}

/// Renders a crisp QR code image of `size x size` pixels.
pub fn render_qr_rgba(
    data: &str,
    size: u32,
    fg: Rgba<u8>,
    bg: Rgba<u8>,
    quiet: u32,
    radius: u32,
) -> Result<RgbaImage, String> {
    if data.is_empty() {
        return Err("qr() requires non-empty data".into());
    }
    let code = qrcode::QrCode::new(data.as_bytes())
        .map_err(|e| format!("Failed to encode QR code: {e}"))?;
    let modules = code.width() as u32;
    let total_mods = modules + quiet * 2;
    let out_size = size.max(total_mods);
    let mut img = RgbaImage::from_pixel(out_size, out_size, bg);
    let mod_px = out_size as f32 / total_mods as f32;

    for my in 0..modules {
        let y0 = ((my + quiet) as f32 * mod_px).floor() as u32;
        let y1 = (((my + quiet + 1) as f32 * mod_px).floor() as u32).min(out_size);
        for mx in 0..modules {
            if code[(mx as usize, my as usize)] == qrcode::Color::Dark {
                let x0 = ((mx + quiet) as f32 * mod_px).floor() as u32;
                let x1 = (((mx + quiet + 1) as f32 * mod_px).floor() as u32).min(out_size);
                for py in y0..y1 {
                    for px in x0..x1 {
                        img.put_pixel(px, py, fg);
                    }
                }
            }
        }
    }
    if radius > 0 {
        clip_rgba(&mut img, "rounded", radius);
    }
    Ok(img)
}

/// Standard IEEE 802.3 CRC-32 used by PNG chunks.
fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Detect an embedded ICC color profile in JPEG (`APP2 ICC_PROFILE`), PNG (`iCCP`), or WebP (`ICCP`).
/// Returns the profile name/description when available (e.g. `"Display P3"`, `"Adobe RGB (1998)"`).
pub fn detect_icc_profile(path: &str) -> Option<String> {
    let data = std::fs::read(path).ok()?;
    // PNG iCCP chunk: null-terminated profile name + compression method + zlib data
    if data.len() > 33 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        let mut pos = 8usize;
        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
            let ctype = &data[pos + 4..pos + 8];
            let dstart = pos + 8;
            let dend = dstart.checked_add(len)?;
            if dend + 4 > data.len() {
                break;
            }
            if ctype == b"iCCP" && len > 2 {
                let payload = &data[dstart..dend];
                if let Some(nul) = payload.iter().position(|&b| b == 0) {
                    let name = String::from_utf8_lossy(&payload[..nul]).trim().to_string();
                    return Some(if name.is_empty() { "embedded".to_string() } else { name });
                }
                return Some("embedded".to_string());
            }
            if ctype == b"IDAT" || ctype == b"IEND" {
                break;
            }
            pos = dend + 4;
        }
        return None;
    }
    // JPEG APP2 ICC_PROFILE
    if data.len() > 20 && data[0] == 0xFF && data[1] == 0xD8 {
        let mut pos = 2usize;
        while pos + 4 <= data.len() {
            if data[pos] != 0xFF {
                break;
            }
            let marker = data[pos + 1];
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            let seg_len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
            if seg_len < 2 || pos + 2 + seg_len > data.len() {
                break;
            }
            if marker == 0xE2 && seg_len >= 16 && &data[pos + 4..pos + 16] == b"ICC_PROFILE\0" {
                let prof = &data[pos + 18..pos + 2 + seg_len];
                // Try reading ASCII profile color space signature at offset 16..20 (e.g. "RGB ", "CMYK", "GRAY")
                if prof.len() >= 20 {
                    let cs = String::from_utf8_lossy(&prof[16..20]).trim().to_string();
                    if !cs.is_empty() {
                        return Some(format!("ICC ({cs})"));
                    }
                }
                return Some("ICC".to_string());
            }
            pos += 2 + seg_len;
        }
        return None;
    }
    // WebP ICCP chunk
    if data.len() > 20 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        let mut pos = 12usize;
        while pos + 8 <= data.len() {
            let chunk_len = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
            let dstart = pos + 8;
            let dend = dstart.checked_add(chunk_len)?;
            if dend > data.len() {
                break;
            }
            if &data[pos..pos + 4] == b"ICCP" {
                let prof = &data[dstart..dend];
                if prof.len() >= 20 {
                    let cs = String::from_utf8_lossy(&prof[16..20]).trim().to_string();
                    if !cs.is_empty() {
                        return Some(format!("ICC ({cs})"));
                    }
                }
                return Some("ICC".to_string());
            }
            pos = dend + (chunk_len % 2);
        }
    }
    None
}

/// Read DPI metadata from PNG (`pHYs`) or JPEG (JFIF `APP0`) file headers.
pub fn read_image_dpi(path: &str) -> Option<f32> {
    let data = std::fs::read(path).ok()?;
    // PNG signature
    if data.len() > 33 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        let mut pos = 8usize;
        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
            let ctype = &data[pos + 4..pos + 8];
            let dstart = pos + 8;
            let dend = dstart.checked_add(len)?;
            if dend + 4 > data.len() {
                break;
            }
            if ctype == b"pHYs" && len == 9 {
                let ppm_x = u32::from_be_bytes([
                    data[dstart],
                    data[dstart + 1],
                    data[dstart + 2],
                    data[dstart + 3],
                ]);
                let unit = data[dstart + 8];
                if unit == 1 && ppm_x > 0 {
                    let dpi = ppm_x as f32 * 0.0254;
                    return Some((dpi * 100.0).round() / 100.0);
                }
                return None;
            }
            if ctype == b"IDAT" || ctype == b"IEND" {
                break;
            }
            pos = dend + 4;
        }
        return None;
    }
    // JPEG SOI + APP0 JFIF
    if data.len() > 20 && data[0] == 0xFF && data[1] == 0xD8 {
        let mut pos = 2usize;
        while pos + 4 <= data.len() {
            if data[pos] != 0xFF {
                break;
            }
            let marker = data[pos + 1];
            if marker == 0xDA || marker == 0xD9 {
                break; // SOS or EOI
            }
            let seg_len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
            if seg_len < 2 || pos + 2 + seg_len > data.len() {
                break;
            }
            if marker == 0xE0 && seg_len >= 16 && &data[pos + 4..pos + 9] == b"JFIF\0" {
                let units = data[pos + 11];
                let x_den = u16::from_be_bytes([data[pos + 12], data[pos + 13]]) as f32;
                if x_den > 0.0 {
                    let dpi = match units {
                        1 => x_den,        // dots per inch
                        2 => x_den * 2.54, // dots per cm
                        _ => return None,
                    };
                    return Some((dpi * 100.0).round() / 100.0);
                }
            }
            pos += 2 + seg_len;
        }
    }
    None
}

/// Set or insert the JFIF APP0 DPI header inside an encoded JPEG buffer.
pub fn set_jpeg_dpi(jpeg: Vec<u8>, dpi: f32) -> Vec<u8> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 || !dpi.is_finite() || dpi <= 0.0 {
        return jpeg;
    }
    let dpi_u16 = dpi.round().clamp(1.0, 65535.0) as u16;
    let d_bytes = dpi_u16.to_be_bytes();
    let mut out = jpeg;
    // Update existing APP0 JFIF segment right after SOI if present
    if out.len() >= 20
        && out[2] == 0xFF
        && out[3] == 0xE0
        && &out[6..11] == b"JFIF\0"
    {
        out[13] = 1; // units = dots per inch
        out[14] = d_bytes[0];
        out[15] = d_bytes[1];
        out[16] = d_bytes[0];
        out[17] = d_bytes[1];
        return out;
    }
    // Otherwise insert a minimal 18-byte APP0 JFIF segment after SOI
    let mut with_app0 = Vec::with_capacity(out.len() + 18);
    with_app0.extend_from_slice(&out[0..2]); // FF D8
    with_app0.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00,
        0x01, 0x01, // version 1.1
        0x01, // units = DPI
        d_bytes[0], d_bytes[1], // Xdensity
        d_bytes[0], d_bytes[1], // Ydensity
        0x00, 0x00, // thumbnail w=0, h=0
    ]);
    with_app0.extend_from_slice(&out[2..]);
    with_app0
}

/// Set or replace the PNG `pHYs` chunk inside an encoded PNG buffer.
pub fn set_png_dpi(png: Vec<u8>, dpi: f32) -> Vec<u8> {
    if png.len() < 33 || &png[0..8] != b"\x89PNG\r\n\x1a\n" || !dpi.is_finite() || dpi <= 0.0 {
        return png;
    }
    let ppm = (dpi / 0.0254).round().clamp(1.0, u32::MAX as f32) as u32;
    let ppm_b = ppm.to_be_bytes();
    let phys_data = [
        ppm_b[0], ppm_b[1], ppm_b[2], ppm_b[3],
        ppm_b[0], ppm_b[1], ppm_b[2], ppm_b[3],
        1u8, // meter
    ];
    let crc = png_crc32(b"pHYs", &phys_data);

    let mut out = Vec::with_capacity(png.len() + 21);
    out.extend_from_slice(&png[0..8]); // PNG signature
    let mut pos = 8usize;
    let mut inserted = false;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let chunk_end = match pos.checked_add(12 + len) {
            Some(e) if e <= png.len() => e,
            _ => {
                out.extend_from_slice(&png[pos..]);
                return out;
            }
        };
        if ctype == b"pHYs" {
            // Skip old pHYs chunk; we insert the new one after IHDR
            pos = chunk_end;
            continue;
        }
        out.extend_from_slice(&png[pos..chunk_end]);
        if !inserted && ctype == b"IHDR" {
            out.extend_from_slice(&9u32.to_be_bytes());
            out.extend_from_slice(b"pHYs");
            out.extend_from_slice(&phys_data);
            out.extend_from_slice(&crc.to_be_bytes());
            inserted = true;
        }
        pos = chunk_end;
    }
    if pos < png.len() {
        out.extend_from_slice(&png[pos..]);
    }
    out
}

/// Save an RGBA image to PNG, JPEG, or other supported format with optional DPI metadata.
pub fn save_image_with_dpi(img: &RgbaImage, path: &str, dpi: Option<f32>) -> Result<(), String> {
    let lower = path.to_lowercase();
    if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        let mut buf = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut buf)
            .encode_image(&rgb)
            .map_err(|e| format!("JPEG encode error: {e}"))?;
        if let Some(d) = dpi {
            buf = set_jpeg_dpi(buf, d);
        }
        std::fs::write(path, buf).map_err(|e| format!("Failed to export '{path}': {e}"))
    } else if lower.ends_with(".png") {
        use image::ImageEncoder;
        let mut buf = Vec::new();
        image::codecs::png::PngEncoder::new(&mut buf)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgba8,
            )
            .map_err(|e| format!("PNG encode error: {e}"))?;
        if let Some(d) = dpi {
            buf = set_png_dpi(buf, d);
        }
        std::fs::write(path, buf).map_err(|e| format!("Failed to export '{path}': {e}"))
    } else {
        img.save(path).map_err(|e| format!("Failed to export '{path}': {e}"))
    }
}
