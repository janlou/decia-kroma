use crate::engine::{
    geom::{blend_px, dist_to_segment, point_in_poly},
    ops::{draw_text_opts, measure_text_opts, open_rgba_oriented, TextAlign, TextDir, TextOptions},
};
use image::{imageops::FilterType, Rgba, RgbaImage};
use std::collections::HashMap;

/// A single rasterized named layer emitted from an HTML/CSS tree.
#[derive(Clone)]
pub struct HtmlLayer {
    pub id: String,
    /// Slash-separated nested folder path for PSD `lsct` grouping (e.g. "dashboard/header").
    pub group: Option<String>,
    pub left: i32,
    pub top: i32,
    pub image: RgbaImage,
    pub opacity: u8,
    pub visible: bool,
}

pub struct HtmlRenderResult {
    pub composite: RgbaImage,
    pub layers: Vec<HtmlLayer>,
    pub warnings: Vec<String>,
}

// ---------- CSS Color & Gradient Parsing ----------

fn named_css_color(name: &str) -> Option<[u8; 4]> {
    let c = match name {
        "transparent" => [0, 0, 0, 0],
        "white" => [255, 255, 255, 255],
        "black" => [0, 0, 0, 255],
        "red" => [239, 68, 68, 255],
        "green" => [34, 197, 94, 255],
        "blue" => [59, 130, 246, 255],
        "yellow" => [250, 204, 21, 255],
        "cyan" | "aqua" => [6, 182, 212, 255],
        "magenta" | "fuchsia" => [217, 70, 239, 255],
        "orange" => [249, 115, 22, 255],
        "purple" => [168, 85, 247, 255],
        "pink" => [236, 72, 153, 255],
        "gray" | "grey" => [128, 128, 128, 255],
        "lightgray" | "lightgrey" => [211, 211, 211, 255],
        "darkgray" | "darkgrey" => [64, 64, 64, 255],
        "silver" => [192, 192, 192, 255],
        "gold" => [255, 215, 0, 255],
        "navy" => [15, 23, 42, 255],
        "teal" => [20, 184, 166, 255],
        "lime" => [132, 204, 22, 255],
        "indigo" => [99, 102, 241, 255],
        "violet" => [139, 92, 246, 255],
        "coral" => [255, 127, 80, 255],
        "crimson" => [220, 20, 60, 255],
        "skyblue" => [135, 206, 235, 255],
        "none" => [0, 0, 0, 0],
        _ => return None,
    };
    Some(c)
}

pub fn parse_css_color(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    if let Some(c) = named_css_color(&s) {
        return Some(c);
    }
    if let Some(h) = s.strip_prefix('#') {
        let hex_nibble = |c: u8| -> Option<u8> {
            match c {
                b'0'..=b'9' => Some(c - b'0'),
                b'a'..=b'f' => Some(c - b'a' + 10),
                _ => None,
            }
        };
        let hb = h.as_bytes();
        return match hb.len() {
            3 => {
                let r = hex_nibble(hb[0])?;
                let g = hex_nibble(hb[1])?;
                let b = hex_nibble(hb[2])?;
                Some([r * 17, g * 17, b * 17, 255])
            }
            4 => {
                let r = hex_nibble(hb[0])?;
                let g = hex_nibble(hb[1])?;
                let b = hex_nibble(hb[2])?;
                let a = hex_nibble(hb[3])?;
                Some([r * 17, g * 17, b * 17, a * 17])
            }
            6 => {
                let r = u8::from_str_radix(&h[0..2], 16).ok()?;
                let g = u8::from_str_radix(&h[2..4], 16).ok()?;
                let b = u8::from_str_radix(&h[4..6], 16).ok()?;
                Some([r, g, b, 255])
            }
            8 => {
                let r = u8::from_str_radix(&h[0..2], 16).ok()?;
                let g = u8::from_str_radix(&h[2..4], 16).ok()?;
                let b = u8::from_str_radix(&h[4..6], 16).ok()?;
                let a = u8::from_str_radix(&h[6..8], 16).ok()?;
                Some([r, g, b, a])
            }
            _ => None,
        };
    }
    if let Some(inner) = s.strip_prefix("rgba(").and_then(|t| t.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split(',').map(|p| p.trim()).collect();
        if parts.len() == 4 {
            let r = parse_u8_or_pct(parts[0])?;
            let g = parse_u8_or_pct(parts[1])?;
            let b = parse_u8_or_pct(parts[2])?;
            let af = parts[3].trim_end_matches('%');
            let a = if parts[3].ends_with('%') {
                (af.parse::<f32>().ok()? / 100.0 * 255.0).round().clamp(0.0, 255.0) as u8
            } else {
                (af.parse::<f32>().ok()? * 255.0).round().clamp(0.0, 255.0) as u8
            };
            return Some([r, g, b, a]);
        }
    }
    if let Some(inner) = s.strip_prefix("rgb(").and_then(|t| t.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split(',').map(|p| p.trim()).collect();
        if parts.len() == 3 {
            let r = parse_u8_or_pct(parts[0])?;
            let g = parse_u8_or_pct(parts[1])?;
            let b = parse_u8_or_pct(parts[2])?;
            return Some([r, g, b, 255]);
        }
    }
    None
}

fn parse_u8_or_pct(s: &str) -> Option<u8> {
    if let Some(p) = s.strip_suffix('%') {
        Some((p.parse::<f32>().ok()? / 100.0 * 255.0).round().clamp(0.0, 255.0) as u8)
    } else {
        Some(s.parse::<f32>().ok()?.round().clamp(0.0, 255.0) as u8)
    }
}

#[derive(Clone, Copy)]
enum StopPos {
    Frac(f32),
    Px(f32),
}

#[derive(Clone)]
struct GradStop {
    pos: StopPos,
    color: [u8; 4],
}

#[derive(Clone)]
enum Paint {
    Solid([u8; 4]),
    Linear {
        angle_deg: f32,
        stops: Vec<GradStop>,
    },
    Radial {
        cx_frac: f32,
        cy_frac: f32,
        rx: Option<Dim>,
        ry: Option<Dim>,
        is_circle: bool,
        stops: Vec<GradStop>,
    },
    Conic {
        angle_deg: f32,
        cx_frac: f32,
        cy_frac: f32,
        stops: Vec<GradStop>,
    },
}

impl Paint {
    fn sample(&self, u: f32, v: f32) -> [u8; 4] {
        self.sample_in(u, v, 100.0, 100.0)
    }

    fn sample_in(&self, u: f32, v: f32, w: f32, h: f32) -> [u8; 4] {
        match self {
            Paint::Solid(c) => *c,
            Paint::Linear { angle_deg, stops } => {
                if stops.is_empty() {
                    return [0, 0, 0, 0];
                }
                if stops.len() == 1 {
                    return stops[0].color;
                }
                // CSS convention: 0deg = bottom->top, 90deg = left->right, 180deg = top->bottom
                let rad = angle_deg.to_radians();
                let dx = rad.sin();
                let dy = -rad.cos();
                let proj = (u - 0.5) * dx + (v - 0.5) * dy;
                let span = (dx.abs() + dy.abs()).max(1e-4) * 0.5;
                let t = ((proj / span) * 0.5 + 0.5).clamp(0.0, 1.0);
                let line_len = (w * dx.abs() + h * dy.abs()).max(1.0);
                sample_stops_in(stops, t, line_len)
            }
            Paint::Radial {
                cx_frac,
                cy_frac,
                rx,
                ry,
                is_circle,
                stops,
            } => {
                if stops.is_empty() {
                    return [0, 0, 0, 0];
                }
                if stops.len() == 1 {
                    return stops[0].color;
                }
                let cx = cx_frac * w;
                let cy = cy_frac * h;
                let px = u * w;
                let py = v * h;
                let dx = px - cx;
                let dy = py - cy;
                let (rad_x, rad_y) = match (rx, ry) {
                    (Some(rx_d), Some(ry_d)) => (
                        resolve_dim(*rx_d, w, 0.5 * w).max(1.0),
                        resolve_dim(*ry_d, h, 0.5 * h).max(1.0),
                    ),
                    (Some(rx_d), None) => {
                        let r = resolve_dim(*rx_d, w.min(h), 0.5 * w.min(h)).max(1.0);
                        (r, r)
                    }
                    _ if *is_circle => {
                        // Farthest-corner circle radius so radial vignettes fill the box
                        let fx = cx.max(w - cx);
                        let fy = cy.max(h - cy);
                        let r = (fx * fx + fy * fy).sqrt().max(1.0);
                        (r, r)
                    }
                    _ => (0.5 * w.max(1.0), 0.5 * h.max(1.0)),
                };
                let dist = ((dx / rad_x).powi(2) + (dy / rad_y).powi(2)).sqrt();
                sample_stops_in(stops, dist.clamp(0.0, 1.0), rad_x.max(rad_y))
            }
            Paint::Conic {
                angle_deg,
                cx_frac,
                cy_frac,
                stops,
            } => {
                if stops.is_empty() {
                    return [0, 0, 0, 0];
                }
                if stops.len() == 1 {
                    return stops[0].color;
                }
                let dx = u - cx_frac;
                let dy = v - cy_frac;
                // CSS conic: 0deg = top (12 o'clock), increasing clockwise
                let ang = (dx.atan2(-dy).to_degrees() - angle_deg).rem_euclid(360.0);
                let t = (ang / 360.0).clamp(0.0, 1.0);
                sample_stops_in(stops, t, 360.0)
            }
        }
    }
}

fn resolve_dim(d: Dim, base: f32, default: f32) -> f32 {
    match d {
        Dim::Px(v) => v,
        Dim::Pct(p) => p * base,
        Dim::Auto => default,
    }
}

fn sample_stops_in(stops: &[GradStop], t: f32, span_px: f32) -> [u8; 4] {
    let inv_len = if span_px > 1e-4 { 1.0 / span_px } else { 0.0 };
    let mut resolved: Vec<(f32, [u8; 4])> = Vec::with_capacity(stops.len());
    for s in stops {
        let p = match s.pos {
            StopPos::Frac(f) => f,
            StopPos::Px(px) => (px * inv_len).clamp(0.0, 1.0),
        };
        resolved.push((p, s.color));
    }
    if t <= resolved[0].0 {
        return resolved[0].1;
    }
    for w in resolved.windows(2) {
        if t <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-5);
            let f = ((t - w[0].0) / span).clamp(0.0, 1.0);
            let lerp = |a: u8, b: u8| -> u8 {
                (a as f32 + (b as f32 - a as f32) * f).round().clamp(0.0, 255.0) as u8
            };
            return [
                lerp(w[0].1[0], w[1].1[0]),
                lerp(w[0].1[1], w[1].1[1]),
                lerp(w[0].1[2], w[1].1[2]),
                lerp(w[0].1[3], w[1].1[3]),
            ];
        }
    }
    resolved[resolved.len() - 1].1
}

fn split_css_top_level(input: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_q = false;
    let mut qch = '"';
    for ch in input.chars() {
        if in_q {
            cur.push(ch);
            if ch == qch {
                in_q = false;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_q = true;
                qch = ch;
                cur.push(ch);
            }
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            c if c == delim && depth == 0 => {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    out.push(t);
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim().to_string();
    if !t.is_empty() {
        out.push(t);
    }
    out
}

fn parse_pos_token(tok: &str) -> Option<f32> {
    let t = tok.trim().to_ascii_lowercase();
    match t.as_str() {
        "left" | "top" => Some(0.0),
        "center" => Some(0.5),
        "right" | "bottom" => Some(1.0),
        _ => t
            .strip_suffix('%')
            .and_then(|n| n.trim().parse::<f32>().ok())
            .map(|n| n / 100.0),
    }
}

fn parse_gradient_stops(items: &[String]) -> Vec<GradStop> {
    let mut stops: Vec<(Option<StopPos>, [u8; 4])> = Vec::new();
    for item in items {
        let tokens = split_css_top_level(item, ' ');
        if tokens.is_empty() {
            continue;
        }
        let Some(col) = parse_css_color(&tokens[0]) else {
            continue;
        };
        let pos = tokens.get(1).and_then(|p| {
            let pl = p.to_ascii_lowercase();
            if let Some(pct) = pl.strip_suffix('%').and_then(|n| n.parse::<f32>().ok()) {
                Some(StopPos::Frac((pct / 100.0).clamp(0.0, 1.0)))
            } else if let Some(px) = pl.strip_suffix("px").and_then(|n| n.parse::<f32>().ok()) {
                Some(StopPos::Px(px.max(0.0)))
            } else if let Some(deg) = pl.strip_suffix("deg").and_then(|n| n.parse::<f32>().ok()) {
                Some(StopPos::Frac((deg / 360.0).clamp(0.0, 1.0)))
            } else {
                None
            }
        });
        stops.push((pos, col));
    }
    let n = stops.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n);
    for (i, (pos, color)) in stops.into_iter().enumerate() {
        let p = pos.unwrap_or_else(|| {
            if n == 1 {
                StopPos::Frac(0.0)
            } else {
                StopPos::Frac(i as f32 / (n - 1) as f32)
            }
        });
        out.push(GradStop { pos: p, color });
    }
    // Only sort when all stops are fractional (preserve px grid stop ordering like `1px, transparent 1px`)
    if out.iter().all(|s| matches!(s.pos, StopPos::Frac(_))) {
        out.sort_by(|a, b| {
            let fa = match a.pos { StopPos::Frac(f) => f, StopPos::Px(p) => p };
            let fb = match b.pos { StopPos::Frac(f) => f, StopPos::Px(p) => p };
            fa.total_cmp(&fb)
        });
    }
    out
}

fn parse_paint(raw: &str) -> Option<Paint> {
    let s = raw.trim();
    let lower = s.to_ascii_lowercase();
    if let Some(inner) = lower
        .strip_prefix("linear-gradient(")
        .and_then(|t| t.strip_suffix(')'))
    {
        let parts = split_css_top_level(inner, ',');
        if parts.is_empty() {
            return None;
        }
        let mut angle = 180.0f32;
        let mut start_idx = 0usize;
        let first = parts[0].trim();
        if let Some(deg) = first.strip_suffix("deg") {
            if let Ok(a) = deg.trim().parse::<f32>() {
                angle = a;
                start_idx = 1;
            }
        } else if first.starts_with("to ") {
            angle = match first {
                "to top" => 0.0,
                "to right" => 90.0,
                "to bottom" => 180.0,
                "to left" => 270.0,
                "to top right" | "to right top" => 45.0,
                "to bottom right" | "to right bottom" => 135.0,
                "to bottom left" | "to left bottom" => 225.0,
                "to top left" | "to left top" => 315.0,
                _ => 180.0,
            };
            start_idx = 1;
        }
        let stops = parse_gradient_stops(&parts[start_idx..]);
        if !stops.is_empty() {
            return Some(Paint::Linear {
                angle_deg: angle,
                stops,
            });
        }
    }
    if let Some(inner) = lower
        .strip_prefix("radial-gradient(")
        .and_then(|t| t.strip_suffix(')'))
    {
        let parts = split_css_top_level(inner, ',');
        if parts.is_empty() {
            return None;
        }
        let mut cx_frac = 0.5f32;
        let mut cy_frac = 0.5f32;
        let mut rx: Option<Dim> = None;
        let mut ry: Option<Dim> = None;
        let mut is_circle = false;
        let mut start_idx = 0usize;
        let first = parts[0].trim();
        let is_preamble = first.contains("circle")
            || first.contains("ellipse")
            || first.contains("at ")
            || first.contains("px")
            || (first.contains('%') && parse_css_color(first.split_whitespace().next().unwrap_or("")).is_none());
        if is_preamble {
            let shape_part = if let Some(at_idx) = first.find("at ") {
                let coords: Vec<&str> = first[at_idx + 3..].split_whitespace().collect();
                if let Some(x) = coords.first().and_then(|t| parse_pos_token(t)) {
                    cx_frac = x;
                }
                if let Some(y) = coords.get(1).and_then(|t| parse_pos_token(t)) {
                    cy_frac = y;
                }
                first[..at_idx].trim()
            } else {
                first
            };
            if shape_part.contains("circle") {
                is_circle = true;
            }
            let size_toks: Vec<&str> = shape_part
                .split_whitespace()
                .filter(|t| *t != "circle" && *t != "ellipse" && *t != "closest-side" && *t != "farthest-side" && *t != "closest-corner" && *t != "farthest-corner")
                .collect();
            if let Some(t0) = size_toks.first() {
                let d0 = parse_dim(t0);
                if !matches!(d0, Dim::Auto) {
                    rx = Some(d0);
                    if let Some(t1) = size_toks.get(1) {
                        let d1 = parse_dim(t1);
                        if !matches!(d1, Dim::Auto) {
                            ry = Some(d1);
                        }
                    }
                }
            }
            start_idx = 1;
        }
        let stops = parse_gradient_stops(&parts[start_idx..]);
        if !stops.is_empty() {
            return Some(Paint::Radial {
                cx_frac,
                cy_frac,
                rx,
                ry,
                is_circle,
                stops,
            });
        }
    }
    if let Some(inner) = lower
        .strip_prefix("conic-gradient(")
        .and_then(|t| t.strip_suffix(')'))
    {
        let parts = split_css_top_level(inner, ',');
        if parts.is_empty() {
            return None;
        }
        let mut angle_deg = 0.0f32;
        let mut cx_frac = 0.5f32;
        let mut cy_frac = 0.5f32;
        let mut start_idx = 0usize;
        let first = parts[0].trim();
        if first.starts_with("from ") || first.starts_with("at ") || first.contains(" at ") {
            let (from_part, at_part) = if let Some(at_idx) = first.find("at ") {
                (first[..at_idx].trim(), Some(first[at_idx + 3..].trim()))
            } else {
                (first, None)
            };
            if let Some(ang_raw) = from_part.strip_prefix("from ") {
                let al = ang_raw.trim();
                if let Some(d) = al.strip_suffix("deg").and_then(|n| n.trim().parse::<f32>().ok()) {
                    angle_deg = d;
                } else if let Some(r) = al.strip_suffix("rad").and_then(|n| n.trim().parse::<f32>().ok()) {
                    angle_deg = r.to_degrees();
                } else if let Some(t) = al.strip_suffix("turn").and_then(|n| n.trim().parse::<f32>().ok()) {
                    angle_deg = t * 360.0;
                }
            }
            if let Some(at_s) = at_part {
                let coords: Vec<&str> = at_s.split_whitespace().collect();
                if let Some(x) = coords.first().and_then(|t| parse_pos_token(t)) {
                    cx_frac = x;
                }
                if let Some(y) = coords.get(1).and_then(|t| parse_pos_token(t)) {
                    cy_frac = y;
                }
            }
            start_idx = 1;
        }
        let stops = parse_gradient_stops(&parts[start_idx..]);
        if !stops.is_empty() {
            return Some(Paint::Conic {
                angle_deg,
                cx_frac,
                cy_frac,
                stops,
            });
        }
    }
    parse_css_color(s).map(Paint::Solid)
}

// ---------- Length / Box Shadow / Transform Parsing ----------

#[derive(Clone, Copy, Debug)]
enum Dim {
    Auto,
    Px(f32),
    Pct(f32),
}

fn parse_dim(raw: &str) -> Dim {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" {
        return Dim::Auto;
    }
    if let Some(p) = s.strip_suffix('%') {
        if let Ok(v) = p.trim().parse::<f32>() {
            return Dim::Pct(v / 100.0);
        }
    }
    if let Some(px) = s.strip_suffix("px") {
        if let Ok(v) = px.trim().parse::<f32>() {
            return Dim::Px(v);
        }
    }
    if let Some(rem) = s.strip_suffix("rem") {
        if let Ok(v) = rem.trim().parse::<f32>() {
            return Dim::Px(v * 16.0);
        }
    }
    if let Some(em) = s.strip_suffix("em") {
        if let Ok(v) = em.trim().parse::<f32>() {
            return Dim::Px(v * 16.0);
        }
    }
    if let Ok(v) = s.parse::<f32>() {
        return Dim::Px(v);
    }
    Dim::Auto
}

fn parse_px(raw: &str, base: f32) -> f32 {
    match parse_dim(raw) {
        Dim::Px(v) => v,
        Dim::Pct(p) => p * base,
        Dim::Auto => 0.0,
    }
}

fn parse_quad_dim(raw: &str) -> [Dim; 4] {
    let vals: Vec<Dim> = raw.split_whitespace().map(parse_dim).collect();
    match vals.len() {
        1 => [vals[0], vals[0], vals[0], vals[0]],
        2 => [vals[0], vals[1], vals[0], vals[1]],
        3 => [vals[0], vals[1], vals[2], vals[1]],
        n if n >= 4 => [vals[0], vals[1], vals[2], vals[3]],
        _ => [Dim::Px(0.0); 4],
    }
}

fn resolve_radius(d: Dim, w: f32, h: f32) -> f32 {
    match d {
        Dim::Px(v) => v.max(0.0),
        Dim::Pct(p) => (p * w.min(h)).max(0.0),
        Dim::Auto => 0.0,
    }
}

fn parse_filter_blur(raw: &str) -> f32 {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some(idx) = lower.find("blur(") {
        let after = &lower[idx + 5..];
        if let Some(end) = after.find(')') {
            return parse_px(after[..end].trim(), 0.0).max(0.0);
        }
    }
    0.0
}

fn parse_quad_px(raw: &str, base: f32) -> [f32; 4] {
    let vals: Vec<f32> = raw
        .split_whitespace()
        .map(|t| parse_px(t, base))
        .collect();
    match vals.len() {
        1 => [vals[0], vals[0], vals[0], vals[0]],
        2 => [vals[0], vals[1], vals[0], vals[1]],
        3 => [vals[0], vals[1], vals[2], vals[1]],
        n if n >= 4 => [vals[0], vals[1], vals[2], vals[3]],
        _ => [0.0; 4],
    }
}

#[derive(Clone)]
struct BoxShadow {
    dx: f32,
    dy: f32,
    blur: f32,
    spread: f32,
    color: [u8; 4],
    inset: bool,
}

fn parse_box_shadows(raw: &str) -> Vec<BoxShadow> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("none") {
        return Vec::new();
    }
    let mut out = Vec::new();
    for item in split_css_top_level(s, ',') {
        let mut inset = false;
        let mut nums = Vec::new();
        let mut color = [0, 0, 0, 140];
        for tok in split_css_top_level(&item, ' ') {
            if tok.eq_ignore_ascii_case("inset") {
                inset = true;
            } else if let Some(c) = parse_css_color(&tok) {
                color = c;
            } else {
                nums.push(parse_px(&tok, 0.0));
            }
        }
        if nums.len() >= 2 {
            out.push(BoxShadow {
                dx: nums[0],
                dy: nums[1],
                blur: nums.get(2).copied().unwrap_or(0.0).max(0.0),
                spread: nums.get(3).copied().unwrap_or(0.0),
                color,
                inset,
            });
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Affine2D {
    // maps local (x, y) -> parent (a*x + c*y + e, b*x + d*y + f)
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}

impl Affine2D {
    fn identity() -> Self {
        Self { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 }
    }
    fn is_identity(&self) -> bool {
        (self.a - 1.0).abs() < 1e-4
            && self.b.abs() < 1e-4
            && self.c.abs() < 1e-4
            && (self.d - 1.0).abs() < 1e-4
            && self.e.abs() < 1e-3
            && self.f.abs() < 1e-3
    }
    fn mul(&self, rhs: &Affine2D) -> Affine2D {
        Affine2D {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }
    fn invert(&self) -> Option<Affine2D> {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-6 {
            return None;
        }
        let inv = 1.0 / det;
        Some(Affine2D {
            a: self.d * inv,
            b: -self.b * inv,
            c: -self.c * inv,
            d: self.a * inv,
            e: (self.c * self.f - self.d * self.e) * inv,
            f: (self.b * self.e - self.a * self.f) * inv,
        })
    }
}

fn parse_transform_for(raw: &str, elem_w: f32, elem_h: f32) -> Affine2D {
    let mut m = Affine2D::identity();
    let s = raw.trim();
    let mut pos = 0usize;
    while let Some(rel_open) = s[pos..].find('(') {
        let open = pos + rel_open;
        let Some(rel_close) = s[open + 1..].find(')') else {
            break;
        };
        let close = open + 1 + rel_close;
        let name = s[pos..open].trim().to_ascii_lowercase();
        let args_str = &s[open + 1..close];
        let args: Vec<&str> = args_str.split(',').map(|a| a.trim()).collect();
        let parse_ang = |v: &str| -> f32 {
            let lv = v.to_ascii_lowercase();
            if let Some(d) = lv.strip_suffix("deg") {
                d.trim().parse::<f32>().unwrap_or(0.0).to_radians()
            } else if let Some(r) = lv.strip_suffix("rad") {
                r.trim().parse::<f32>().unwrap_or(0.0)
            } else if let Some(t) = lv.strip_suffix("turn") {
                t.trim().parse::<f32>().unwrap_or(0.0) * std::f32::consts::TAU
            } else {
                lv.parse::<f32>().unwrap_or(0.0).to_radians()
            }
        };
        let step = match name.as_str() {
            "translate" | "translate3d" => {
                let tx = args.first().map(|v| parse_px(v, elem_w)).unwrap_or(0.0);
                let ty = args.get(1).map(|v| parse_px(v, elem_h)).unwrap_or(0.0);
                Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: tx, f: ty }
            }
            "translatex" => {
                let tx = args.first().map(|v| parse_px(v, elem_w)).unwrap_or(0.0);
                Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: tx, f: 0.0 }
            }
            "translatey" => {
                let ty = args.first().map(|v| parse_px(v, elem_h)).unwrap_or(0.0);
                Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: ty }
            }
            "rotate" | "rotatez" => {
                let rad = args.first().map(|v| parse_ang(v)).unwrap_or(0.0);
                let (sn, cs) = rad.sin_cos();
                Affine2D { a: cs, b: sn, c: -sn, d: cs, e: 0.0, f: 0.0 }
            }
            "scale" => {
                let sx = args.first().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
                let sy = args.get(1).and_then(|v| v.parse::<f32>().ok()).unwrap_or(sx);
                Affine2D { a: sx, b: 0.0, c: 0.0, d: sy, e: 0.0, f: 0.0 }
            }
            "scalex" => {
                let sx = args.first().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
                Affine2D { a: sx, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 }
            }
            "scaley" => {
                let sy = args.first().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
                Affine2D { a: 1.0, b: 0.0, c: 0.0, d: sy, e: 0.0, f: 0.0 }
            }
            "skew" => {
                let ax = args.first().map(|v| parse_ang(v)).unwrap_or(0.0);
                let ay = args.get(1).map(|v| parse_ang(v)).unwrap_or(0.0);
                Affine2D { a: 1.0, b: ay.tan(), c: ax.tan(), d: 1.0, e: 0.0, f: 0.0 }
            }
            "skewx" => {
                let ax = args.first().map(|v| parse_ang(v)).unwrap_or(0.0);
                Affine2D { a: 1.0, b: 0.0, c: ax.tan(), d: 1.0, e: 0.0, f: 0.0 }
            }
            "skewy" => {
                let ay = args.first().map(|v| parse_ang(v)).unwrap_or(0.0);
                Affine2D { a: 1.0, b: ay.tan(), c: 0.0, d: 1.0, e: 0.0, f: 0.0 }
            }
            "matrix" if args.len() >= 6 => Affine2D {
                a: args[0].parse().unwrap_or(1.0),
                b: args[1].parse().unwrap_or(0.0),
                c: args[2].parse().unwrap_or(0.0),
                d: args[3].parse().unwrap_or(1.0),
                e: args[4].parse().unwrap_or(0.0),
                f: args[5].parse().unwrap_or(0.0),
            },
            _ => Affine2D::identity(),
        };
        m = m.mul(&step);
        pos = close + 1;
    }
    m
}

// ---------- HTML Entities & DOM Parser ----------

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let ent = &after[..semi];
            let repl = match ent {
                "amp" => Some("&".to_string()),
                "lt" => Some("<".to_string()),
                "gt" => Some(">".to_string()),
                "quot" => Some("\"".to_string()),
                "apos" | "#39" => Some("'".to_string()),
                "nbsp" => Some(" ".to_string()),
                "bull" => Some("•".to_string()),
                "middot" => Some("·".to_string()),
                "mdash" => Some("—".to_string()),
                "ndash" => Some("–".to_string()),
                "rarr" => Some("→".to_string()),
                "larr" => Some("←".to_string()),
                "copy" => Some("©".to_string()),
                "times" => Some("×".to_string()),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => u32::from_str_radix(&ent[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ if ent.starts_with('#') => ent[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ => None,
            };
            if let Some(r) = repl {
                out.push_str(&r);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

#[derive(Clone)]
struct Node {
    tag: String,
    attrs: HashMap<String, String>,
    text: String,
    children: Vec<Node>,
}

fn is_void_tag(tag: &str) -> bool {
    matches!(
        tag,
        "br" | "hr"
            | "img"
            | "meta"
            | "link"
            | "input"
            | "path"
            | "rect"
            | "circle"
            | "ellipse"
            | "line"
            | "polygon"
            | "polyline"
            | "stop"
    )
}

fn parse_attrs(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let k_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'/' {
            i += 1;
        }
        let key = raw[k_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val = if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let v_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let v = raw[v_start..i].to_string();
                if i < bytes.len() {
                    i += 1;
                }
                decode_entities(&v)
            } else {
                let v_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'/' {
                    i += 1;
                }
                decode_entities(&raw[v_start..i])
            }
        } else {
            String::new()
        };
        if !key.is_empty() {
            map.insert(key, val);
        }
    }
    map
}

fn parse_html(input: &str) -> (String, Node) {
    let mut styles = String::new();
    let mut root = Node {
        tag: "__root__".to_string(),
        attrs: HashMap::new(),
        text: String::new(),
        children: Vec::new(),
    };
    let mut stack: Vec<Node> = vec![root.clone()];
    let mut i = 0usize;
    let len = input.len();

    while i < len {
        let Some(lt_rel) = input[i..].find('<') else {
            let txt = decode_entities(&input[i..]);
            if !txt.trim().is_empty() {
                if let Some(top) = stack.last_mut() {
                    top.children.push(Node {
                        tag: "__text__".to_string(),
                        attrs: HashMap::new(),
                        text: txt,
                        children: Vec::new(),
                    });
                }
            }
            break;
        };
        let lt = i + lt_rel;
        if lt > i {
            let txt = decode_entities(&input[i..lt]);
            if !txt.trim().is_empty() {
                if let Some(top) = stack.last_mut() {
                    top.children.push(Node {
                        tag: "__text__".to_string(),
                        attrs: HashMap::new(),
                        text: txt,
                        children: Vec::new(),
                    });
                }
            }
        }
        // Comment
        if input[lt..].starts_with("<!--") {
            if let Some(end_c) = input[lt + 4..].find("-->") {
                i = lt + 4 + end_c + 3;
                continue;
            } else {
                break;
            }
        }
        // Doctype / declaration
        if input[lt..].starts_with("<!") || input[lt..].starts_with("<?") {
            if let Some(gt_rel) = input[lt..].find('>') {
                i = lt + gt_rel + 1;
                continue;
            }
            break;
        }
        // Find '>' respecting quotes
        let mut gt = lt + 1;
        let mut in_q = false;
        let mut qch = '"';
        let bytes = input.as_bytes();
        while gt < len {
            let b = bytes[gt];
            if in_q {
                if b == qch as u8 {
                    in_q = false;
                }
            } else if b == b'"' || b == b'\'' {
                in_q = true;
                qch = b as char;
            } else if b == b'>' {
                break;
            }
            gt += 1;
        }
        if gt >= len {
            break;
        }
        let inner = input[lt + 1..gt].trim();
        i = gt + 1;

        if let Some(closing) = inner.strip_prefix('/') {
            let tag = closing.trim().to_ascii_lowercase();
            // Pop back to matching tag (keeping __root__)
            if let Some(pos) = stack.iter().rposition(|n| n.tag == tag && n.tag != "__root__") {
                while stack.len() > pos {
                    if let Some(node) = stack.pop() {
                        if let Some(parent) = stack.last_mut() {
                            parent.children.push(node);
                        }
                    }
                }
            }
            continue;
        }

        let self_closing = inner.ends_with('/');
        let inner_clean = inner.trim_end_matches('/').trim();
        let name_end = inner_clean
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(inner_clean.len());
        let tag = inner_clean[..name_end].to_ascii_lowercase();
        let attrs_raw = &inner_clean[name_end..];
        let attrs = parse_attrs(attrs_raw);

        if tag == "style" {
            let end_tag = input[i..].to_ascii_lowercase().find("</style>");
            if let Some(rel) = end_tag {
                styles.push_str(&input[i..i + rel]);
                styles.push('\n');
                i += rel + 8;
            }
            continue;
        }
        if tag == "script" {
            let end_tag = input[i..].to_ascii_lowercase().find("</script>");
            if let Some(rel) = end_tag {
                i += rel + 9;
            }
            continue;
        }

        let node = Node {
            tag: tag.clone(),
            attrs,
            text: String::new(),
            children: Vec::new(),
        };
        if self_closing || is_void_tag(&tag) {
            if let Some(parent) = stack.last_mut() {
                parent.children.push(node);
            }
        } else {
            stack.push(node);
        }
    }

    while stack.len() > 1 {
        if let Some(node) = stack.pop() {
            if let Some(parent) = stack.last_mut() {
                parent.children.push(node);
            }
        }
    }
    if let Some(r) = stack.pop() {
        root = r;
    }
    (styles, root)
}

// ---------- CSS Stylesheet Parser & Cascade ----------

struct CssRule {
    selector: String,
    specificity: u32,
    decls: Vec<(String, String)>,
}

fn parse_decls(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for part in split_css_top_level(raw, ';') {
        if let Some(colon) = part.find(':') {
            let k = part[..colon].trim().to_ascii_lowercase();
            let v = part[colon + 1..].trim().to_string();
            if !k.is_empty() && !v.is_empty() {
                out.push((k, v));
            }
        }
    }
    out
}

fn calc_specificity(sel: &str) -> u32 {
    let mut score = 0u32;
    for part in sel.split_whitespace() {
        let mut s = part;
        while let Some(pos) = s.find(|c| c == '#' || c == '.') {
            if pos > 0 && &s[..pos] != "*" {
                score += 1;
            }
            let ch = s.as_bytes()[pos];
            if ch == b'#' {
                score += 100;
            } else {
                score += 10;
            }
            let rest = &s[pos + 1..];
            let next = rest.find(|c| c == '#' || c == '.').unwrap_or(rest.len());
            s = &rest[next..];
        }
        if !s.is_empty() && s != "*" {
            score += 1;
        }
    }
    score
}

fn parse_stylesheet(css: &str) -> Vec<CssRule> {
    // Strip /* ... */ comments
    let mut clean = String::with_capacity(css.len());
    let mut rest = css;
    while let Some(cs) = rest.find("/*") {
        clean.push_str(&rest[..cs]);
        if let Some(ce) = rest[cs + 2..].find("*/") {
            rest = &rest[cs + 2 + ce + 2..];
        } else {
            rest = "";
            break;
        }
    }
    clean.push_str(rest);

    let mut rules = Vec::new();
    let mut pos = 0usize;
    while let Some(open_rel) = clean[pos..].find('{') {
        let open = pos + open_rel;
        let Some(close_rel) = clean[open + 1..].find('}') else {
            break;
        };
        let close = open + 1 + close_rel;
        let sels_raw = clean[pos..open].trim();
        let body = clean[open + 1..close].trim();
        let decls = parse_decls(body);
        if !decls.is_empty() && !sels_raw.starts_with('@') {
            for sel in sels_raw.split(',') {
                let s = sel.trim().to_string();
                if !s.is_empty() {
                    rules.push(CssRule {
                        specificity: calc_specificity(&s),
                        selector: s,
                        decls: decls.clone(),
                    });
                }
            }
        }
        pos = close + 1;
    }
    rules
}

fn matches_simple(node: &Node, sel: &str) -> bool {
    let s = sel.trim();
    if s == "*" {
        return true;
    }
    let mut tag_req: Option<&str> = None;
    let mut id_req: Option<&str> = None;
    let mut cls_reqs: Vec<&str> = Vec::new();

    let mut cur = s;
    if !cur.starts_with('#') && !cur.starts_with('.') {
        let end = cur.find(|c| c == '#' || c == '.').unwrap_or(cur.len());
        tag_req = Some(&cur[..end]);
        cur = &cur[end..];
    }
    while !cur.is_empty() {
        let marker = cur.as_bytes()[0];
        let rest = &cur[1..];
        let end = rest.find(|c| c == '#' || c == '.').unwrap_or(rest.len());
        let name = &rest[..end];
        if marker == b'#' {
            id_req = Some(name);
        } else if marker == b'.' {
            cls_reqs.push(name);
        }
        cur = &rest[end..];
    }
    if let Some(t) = tag_req {
        if !node.tag.eq_ignore_ascii_case(t) {
            return false;
        }
    }
    if let Some(id) = id_req {
        if node.attrs.get("id").map(|s| s.as_str()) != Some(id) {
            return false;
        }
    }
    if !cls_reqs.is_empty() {
        let node_cls = node.attrs.get("class").map(|s| s.as_str()).unwrap_or("");
        for req in cls_reqs {
            if !node_cls.split_whitespace().any(|c| c == req) {
                return false;
            }
        }
    }
    true
}

fn matches_selector(ancestors: &[&Node], node: &Node, sel: &str) -> bool {
    let parts: Vec<&str> = sel.split_whitespace().filter(|p| *p != ">").collect();
    if parts.is_empty() {
        return false;
    }
    if !matches_simple(node, parts[parts.len() - 1]) {
        return false;
    }
    let mut anc_idx = ancestors.len();
    for p in parts[..parts.len() - 1].iter().rev() {
        let mut found = false;
        while anc_idx > 0 {
            anc_idx -= 1;
            if matches_simple(ancestors[anc_idx], p) {
                found = true;
                break;
            }
        }
        if !found {
            return false;
        }
    }
    true
}

fn compute_style(ancestors: &[&Node], node: &Node, rules: &[CssRule], parent: &Style) -> Style {
    let mut matched: Vec<(u32, usize, &[(String, String)])> = Vec::new();
    for (idx, r) in rules.iter().enumerate() {
        if matches_selector(ancestors, node, &r.selector) {
            matched.push((r.specificity, idx, &r.decls));
        }
    }
    matched.sort_by_key(|(sp, idx, _)| (*sp, *idx));

    let mut st = Style::inherit_from(parent, &node.tag);
    for (_, _, decls) in matched {
        for (k, v) in decls {
            st.apply(k, v);
        }
    }
    if let Some(inline) = node.attrs.get("style") {
        for (k, v) in parse_decls(inline) {
            st.apply(&k, &v);
        }
    }
    st
}

#[derive(Clone)]
struct Style {
    display: String, // block | flex | none
    position: String, // static | relative | absolute
    flex_dir: String, // row | column
    justify: String,
    align_items: String,
    flex_wrap: bool,
    flex_grow: f32,
    gap: f32,
    row_gap: f32,
    col_gap: f32,
    width: Dim,
    height: Dim,
    top: Dim,
    right: Dim,
    bottom: Dim,
    left: Dim,
    margin: [f32; 4],  // t, r, b, l
    margin_auto: [bool; 4],
    padding: [f32; 4], // t, r, b, l
    border_w: [f32; 4],
    border_color: [u8; 4],
    border_radius: [Dim; 4],
    bgs: Vec<Paint>, // CSS order: index 0 = topmost layer
    bg_size: Option<(Dim, Dim)>,
    bg_clip_text: bool,
    text_fill_transparent: bool,
    shadows: Vec<BoxShadow>,
    overflow_hidden: bool,
    opacity: f32,
    filter_blur: f32,
    z_index: i32,
    transform_raw: Option<String>,
    // Text inherited props
    color: [u8; 4],
    font_family: Option<String>,
    font_size: f32,
    font_weight: u32,
    text_align: TextAlign,
    text_transform: String,
    line_height: f32,
    letter_spacing: f32,
    text_shadow: Option<(f32, f32, f32, [u8; 4])>,
    dir: TextDir,
}

impl Style {
    fn root() -> Self {
        Self {
            display: "block".to_string(),
            position: "relative".to_string(),
            flex_dir: "row".to_string(),
            justify: "flex-start".to_string(),
            align_items: "stretch".to_string(),
            flex_wrap: false,
            flex_grow: 0.0,
            gap: 0.0,
            row_gap: 0.0,
            col_gap: 0.0,
            width: Dim::Auto,
            height: Dim::Auto,
            top: Dim::Auto,
            right: Dim::Auto,
            bottom: Dim::Auto,
            left: Dim::Auto,
            margin: [0.0; 4],
            margin_auto: [false; 4],
            padding: [0.0; 4],
            border_w: [0.0; 4],
            border_color: [0, 0, 0, 0],
            border_radius: [Dim::Px(0.0); 4],
            bgs: Vec::new(),
            bg_size: None,
            bg_clip_text: false,
            text_fill_transparent: false,
            shadows: Vec::new(),
            overflow_hidden: false,
            opacity: 1.0,
            filter_blur: 0.0,
            z_index: 0,
            transform_raw: None,
            color: [255, 255, 255, 255],
            font_family: None,
            font_size: 16.0,
            font_weight: 400,
            text_align: TextAlign::Left,
            text_transform: String::new(),
            line_height: 0.0,
            letter_spacing: 0.0,
            text_shadow: None,
            dir: TextDir::Auto,
        }
    }

    fn inherit_from(parent: &Style, tag: &str) -> Self {
        let mut st = Self::root();
        st.color = parent.color;
        st.font_family = parent.font_family.clone();
        st.font_size = parent.font_size;
        st.font_weight = parent.font_weight;
        st.text_align = parent.text_align;
        st.text_transform = parent.text_transform.clone();
        st.letter_spacing = parent.letter_spacing;
        st.dir = parent.dir;
        match tag {
            "h1" => {
                st.font_size = 32.0;
                st.font_weight = 700;
            }
            "h2" => {
                st.font_size = 24.0;
                st.font_weight = 700;
            }
            "h3" => {
                st.font_size = 19.0;
                st.font_weight = 700;
            }
            "b" | "strong" => {
                st.font_weight = 700;
            }
            _ => {}
        }
        st
    }

    fn apply(&mut self, k: &str, v: &str) {
        let vl = v.trim().to_ascii_lowercase();
        match k {
            "display" => self.display = vl,
            "position" => self.position = vl,
            "flex-direction" => self.flex_dir = vl,
            "justify-content" => self.justify = vl,
            "align-items" => self.align_items = vl,
            "flex-wrap" => self.flex_wrap = vl == "wrap",
            "flex-grow" => self.flex_grow = vl.parse().unwrap_or(0.0),
            "flex" => {
                if let Some(first) = vl.split_whitespace().next() {
                    if let Ok(g) = first.parse::<f32>() {
                        self.flex_grow = g;
                    }
                }
            }
            "gap" => {
                let parts: Vec<f32> = vl.split_whitespace().map(|t| parse_px(t, 0.0)).collect();
                if parts.len() == 1 {
                    self.gap = parts[0];
                    self.row_gap = parts[0];
                    self.col_gap = parts[0];
                } else if parts.len() >= 2 {
                    self.row_gap = parts[0];
                    self.col_gap = parts[1];
                }
            }
            "row-gap" => self.row_gap = parse_px(&vl, 0.0),
            "column-gap" => self.col_gap = parse_px(&vl, 0.0),
            "width" => self.width = parse_dim(&vl),
            "height" => self.height = parse_dim(&vl),
            "top" => self.top = parse_dim(&vl),
            "right" => self.right = parse_dim(&vl),
            "bottom" => self.bottom = parse_dim(&vl),
            "left" => self.left = parse_dim(&vl),
            "inset" => {
                let q = parse_quad_dim(&vl);
                self.top = q[0];
                self.right = q[1];
                self.bottom = q[2];
                self.left = q[3];
            }
            "margin" => {
                let toks: Vec<&str> = vl.split_whitespace().collect();
                let mut vals = [0.0f32; 4];
                let mut autos = [false; 4];
                let parse_m = |t: &str| -> (f32, bool) {
                    if t == "auto" { (0.0, true) } else { (parse_px(t, 0.0), false) }
                };
                match toks.len() {
                    1 => { let (v, a) = parse_m(toks[0]); vals = [v; 4]; autos = [a; 4]; }
                    2 => {
                        let (v0, a0) = parse_m(toks[0]);
                        let (v1, a1) = parse_m(toks[1]);
                        vals = [v0, v1, v0, v1];
                        autos = [a0, a1, a0, a1];
                    }
                    3 => {
                        let (v0, a0) = parse_m(toks[0]);
                        let (v1, a1) = parse_m(toks[1]);
                        let (v2, a2) = parse_m(toks[2]);
                        vals = [v0, v1, v2, v1];
                        autos = [a0, a1, a2, a1];
                    }
                    n if n >= 4 => {
                        for idx in 0..4 {
                            let (vi, ai) = parse_m(toks[idx]);
                            vals[idx] = vi;
                            autos[idx] = ai;
                        }
                    }
                    _ => {}
                }
                self.margin = vals;
                self.margin_auto = autos;
            }
            "margin-top" => {
                if vl == "auto" { self.margin[0] = 0.0; self.margin_auto[0] = true; }
                else { self.margin[0] = parse_px(&vl, 0.0); self.margin_auto[0] = false; }
            }
            "margin-right" => {
                if vl == "auto" { self.margin[1] = 0.0; self.margin_auto[1] = true; }
                else { self.margin[1] = parse_px(&vl, 0.0); self.margin_auto[1] = false; }
            }
            "margin-bottom" => {
                if vl == "auto" { self.margin[2] = 0.0; self.margin_auto[2] = true; }
                else { self.margin[2] = parse_px(&vl, 0.0); self.margin_auto[2] = false; }
            }
            "margin-left" => {
                if vl == "auto" { self.margin[3] = 0.0; self.margin_auto[3] = true; }
                else { self.margin[3] = parse_px(&vl, 0.0); self.margin_auto[3] = false; }
            }
            "padding" => self.padding = parse_quad_px(&vl, 0.0),
            "padding-top" => self.padding[0] = parse_px(&vl, 0.0),
            "padding-right" => self.padding[1] = parse_px(&vl, 0.0),
            "padding-bottom" => self.padding[2] = parse_px(&vl, 0.0),
            "padding-left" => self.padding[3] = parse_px(&vl, 0.0),
            "border" => {
                if vl == "none" || vl == "0" {
                    self.border_w = [0.0; 4];
                } else {
                    let mut bw = 1.0f32;
                    for tok in split_css_top_level(&vl, ' ') {
                        if let Some(c) = parse_css_color(&tok) {
                            self.border_color = c;
                        } else if tok.ends_with("px") || tok.chars().next().map_or(false, |c| c.is_ascii_digit()) {
                            bw = parse_px(&tok, 0.0);
                        }
                    }
                    self.border_w = [bw; 4];
                }
            }
            "border-width" => self.border_w = parse_quad_px(&vl, 0.0),
            "border-color" => {
                if let Some(c) = parse_css_color(&vl) {
                    self.border_color = c;
                }
            }
            "border-top" => self.apply_side_border(0, &vl),
            "border-right" => self.apply_side_border(1, &vl),
            "border-bottom" => self.apply_side_border(2, &vl),
            "border-left" => self.apply_side_border(3, &vl),
            "border-radius" => self.border_radius = parse_quad_dim(&vl),
            "background" => {
                if vl == "none" || vl == "transparent" {
                    self.bgs.clear();
                } else {
                    let parsed: Vec<Paint> = split_css_top_level(v, ',')
                        .into_iter()
                        .filter_map(|item| parse_paint(&item))
                        .collect();
                    if !parsed.is_empty() {
                        self.bgs = parsed;
                    }
                }
            }
            "background-image" => {
                let trailing_solid = self.bgs.last().and_then(|p| match p {
                    Paint::Solid(c) => Some(Paint::Solid(*c)),
                    _ => None,
                });
                if vl == "none" {
                    self.bgs.clear();
                } else {
                    self.bgs = split_css_top_level(v, ',')
                        .into_iter()
                        .filter_map(|item| parse_paint(&item))
                        .collect();
                }
                if let Some(s) = trailing_solid {
                    self.bgs.push(s);
                }
            }
            "background-color" => {
                if vl == "none" || vl == "transparent" {
                    if matches!(self.bgs.last(), Some(Paint::Solid(_))) {
                        self.bgs.pop();
                    }
                } else if let Some(c) = parse_css_color(&vl) {
                    if matches!(self.bgs.last(), Some(Paint::Solid(_))) {
                        self.bgs.pop();
                    }
                    self.bgs.push(Paint::Solid(c));
                }
            }
            "background-size" => {
                let toks: Vec<&str> = vl.split_whitespace().collect();
                if toks.len() == 1 {
                    let d = parse_dim(toks[0]);
                    if !matches!(d, Dim::Auto) {
                        self.bg_size = Some((d, d));
                    }
                } else if toks.len() >= 2 {
                    let dx = parse_dim(toks[0]);
                    let dy = parse_dim(toks[1]);
                    if !matches!(dx, Dim::Auto) || !matches!(dy, Dim::Auto) {
                        self.bg_size = Some((dx, dy));
                    }
                }
            }
            "background-clip" | "-webkit-background-clip" => {
                self.bg_clip_text = vl == "text";
            }
            "-webkit-text-fill-color" => {
                if vl == "transparent" {
                    self.text_fill_transparent = true;
                } else if let Some(c) = parse_css_color(&vl) {
                    self.color = c;
                    self.text_fill_transparent = false;
                }
            }
            "box-shadow" => self.shadows = parse_box_shadows(v),
            "overflow" | "overflow-x" | "overflow-y" => {
                self.overflow_hidden = vl == "hidden" || vl == "clip";
            }
            "opacity" => self.opacity = vl.parse::<f32>().unwrap_or(1.0).clamp(0.0, 1.0),
            "filter" => {
                if vl == "none" {
                    self.filter_blur = 0.0;
                } else {
                    let b = parse_filter_blur(v);
                    if b > 0.0 {
                        self.filter_blur = b;
                    }
                }
            }
            "z-index" => self.z_index = vl.parse::<i32>().unwrap_or(0),
            "transform" => {
                if vl == "none" {
                    self.transform_raw = None;
                } else {
                    self.transform_raw = Some(v.to_string());
                }
            }
            "color" => {
                if let Some(c) = parse_css_color(&vl) {
                    self.color = c;
                }
            }
            "font-family" => {
                let first = v
                    .split(',')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_matches(|c| c == '"' || c == '\'');
                if !first.is_empty() {
                    self.font_family = Some(first.to_string());
                }
            }
            "font-size" => {
                let sz = parse_px(&vl, self.font_size);
                if sz > 0.0 {
                    self.font_size = sz;
                }
            }
            "font-weight" => {
                self.font_weight = match vl.as_str() {
                    "bold" | "bolder" => 700,
                    "normal" | "lighter" => 400,
                    _ => vl.parse::<u32>().unwrap_or(400),
                };
            }
            "text-align" => {
                self.text_align = match vl.as_str() {
                    "center" => TextAlign::Center,
                    "right" | "end" => TextAlign::Right,
                    _ => TextAlign::Left,
                };
            }
            "text-transform" => self.text_transform = vl,
            "line-height" => {
                if let Ok(mult) = vl.parse::<f32>() {
                    self.line_height = mult * self.font_size;
                } else {
                    self.line_height = parse_px(&vl, self.font_size);
                }
            }
            "letter-spacing" => self.letter_spacing = parse_px(&vl, self.font_size),
            "text-shadow" => {
                let sh = parse_box_shadows(v);
                if let Some(first) = sh.first() {
                    self.text_shadow = Some((first.dx, first.dy, first.blur, first.color));
                }
            }
            "direction" => {
                self.dir = match vl.as_str() {
                    "rtl" => TextDir::Rtl,
                    "ltr" => TextDir::Ltr,
                    _ => TextDir::Auto,
                };
            }
            _ => {}
        }
    }

    fn apply_side_border(&mut self, side: usize, vl: &str) {
        for tok in split_css_top_level(vl, ' ') {
            if let Some(c) = parse_css_color(&tok) {
                self.border_color = c;
            } else if tok.ends_with("px") || tok.chars().next().map_or(false, |c| c.is_ascii_digit()) {
                self.border_w[side] = parse_px(&tok, 0.0);
            }
        }
    }

    fn resolved_font(&self) -> Option<String> {
        let fam = self.font_family.as_deref()?;
        if self.font_weight >= 600 && !fam.to_ascii_lowercase().contains("bold") {
            Some(format!("{fam} Bold"))
        } else {
            Some(fam.to_string())
        }
    }
}

// ---------- Layout Tree ----------

struct LayoutBox {
    tag: String,
    attrs: HashMap<String, String>,
    text: Option<String>,
    style: Style,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    children: Vec<LayoutBox>,
    svg_node: Option<Node>,
}

fn collect_inline_text(node: &Node) -> String {
    let mut out = String::new();
    for ch in &node.children {
        if ch.tag == "__text__" {
            out.push_str(&ch.text);
        } else if ch.tag == "br" {
            out.push('\n');
        } else {
            out.push_str(&collect_inline_text(ch));
        }
    }
    out
}

fn is_pure_text_container(node: &Node) -> bool {
    !node.children.is_empty()
        && node
            .children
            .iter()
            .all(|c| c.tag == "__text__" || c.tag == "br" || c.tag == "b" || c.tag == "strong" || c.tag == "i" || c.tag == "em")
}

fn transform_text(s: &str, mode: &str) -> String {
    match mode {
        "uppercase" => s.to_uppercase(),
        "lowercase" => s.to_lowercase(),
        _ => s.to_string(),
    }
}

fn text_opts_for<'a>(st: &Style, font_buf: &'a Option<String>, max_w: Option<u32>) -> TextOptions<'a> {
    TextOptions {
        size: st.font_size.max(6.0),
        color: Rgba(st.color),
        font_path: font_buf.as_deref(),
        align: st.text_align,
        dir: st.dir,
        max_w,
        tracking: st.letter_spacing,
        leading: if st.line_height > 0.0 {
            st.line_height - st.font_size * 1.12
        } else {
            0.0
        },
        stroke_color: None,
        stroke_w: 0.0,
    }
}

fn build_layout<'a>(
    ancestors: &mut Vec<&'a Node>,
    node: &'a Node,
    rules: &[CssRule],
    parent_st: &Style,
    avail_w: f32,
    avail_h: f32,
    shrink_w: bool,
) -> Option<LayoutBox> {
    if node.tag == "__text__" {
        let txt = transform_text(node.text.trim(), &parent_st.text_transform);
        if txt.is_empty() {
            return None;
        }
        let fbuf = parent_st.resolved_font();
        let max_w = if avail_w > 16.0 { Some(avail_w.floor() as u32) } else { None };
        let opts = text_opts_for(parent_st, &fbuf, max_w);
        let (tw, th) = measure_text_opts(&txt, &opts).unwrap_or((0, parent_st.font_size as u32));
        return Some(LayoutBox {
            tag: "__text__".to_string(),
            attrs: HashMap::new(),
            text: Some(txt),
            style: parent_st.clone(),
            x: 0.0,
            y: 0.0,
            w: tw as f32,
            h: th as f32,
            children: Vec::new(),
            svg_node: None,
        });
    }

    let mut st = compute_style(ancestors, node, rules, parent_st);
    if st.display == "none" {
        return None;
    }
    if let Some(d) = node.attrs.get("dir") {
        st.dir = match d.to_ascii_lowercase().as_str() {
            "rtl" => TextDir::Rtl,
            "ltr" => TextDir::Ltr,
            _ => TextDir::Auto,
        };
    }

    let pad_h = st.padding[1] + st.padding[3];
    let pad_v = st.padding[0] + st.padding[2];
    let bw_h = st.border_w[1] + st.border_w[3];
    let bw_v = st.border_w[0] + st.border_w[2];

    let mut explicit_w = match st.width {
        Dim::Px(v) => Some(v),
        Dim::Pct(p) => Some(avail_w * p),
        Dim::Auto => node
            .attrs
            .get("width")
            .and_then(|s| s.trim_end_matches("px").parse::<f32>().ok()),
    };
    let mut explicit_h = match st.height {
        Dim::Px(v) => Some(v),
        Dim::Pct(p) => Some(avail_h * p),
        Dim::Auto => node
            .attrs
            .get("height")
            .and_then(|s| s.trim_end_matches("px").parse::<f32>().ok()),
    };

    // Absolute positioning: stretch when both opposite edges are set (e.g. `inset: 0`)
    if st.position == "absolute" {
        if explicit_w.is_none() && !matches!(st.left, Dim::Auto) && !matches!(st.right, Dim::Auto) {
            let l = resolve_dim(st.left, avail_w, 0.0);
            let r = resolve_dim(st.right, avail_w, 0.0);
            explicit_w = Some((avail_w - l - r - st.margin[1] - st.margin[3]).max(0.0));
        }
        if explicit_h.is_none() && !matches!(st.top, Dim::Auto) && !matches!(st.bottom, Dim::Auto) {
            let t = resolve_dim(st.top, avail_h, 0.0);
            let b = resolve_dim(st.bottom, avail_h, 0.0);
            explicit_h = Some((avail_h - t - b - st.margin[0] - st.margin[2]).max(0.0));
        }
    }

    let box_w = explicit_w.unwrap_or((avail_w - st.margin[1] - st.margin[3]).max(0.0));
    let inner_w = (box_w - pad_h - bw_h).max(0.0);
    let inner_h = explicit_h.map(|h| (h - pad_v - bw_v).max(0.0)).unwrap_or(avail_h);

    if node.tag == "svg" {
        let w = explicit_w.unwrap_or(inner_w.max(24.0));
        let h = explicit_h.unwrap_or(24.0);
        return Some(LayoutBox {
            tag: "svg".to_string(),
            attrs: node.attrs.clone(),
            text: None,
            style: st,
            x: 0.0,
            y: 0.0,
            w,
            h,
            children: Vec::new(),
            svg_node: Some(node.clone()),
        });
    }

    if is_pure_text_container(node) {
        let raw_txt = collect_inline_text(node);
        let txt = transform_text(raw_txt.trim(), &st.text_transform);
        let fbuf = st.resolved_font();
        let max_w = if inner_w > 16.0 { Some(inner_w.floor() as u32) } else { None };
        let opts = text_opts_for(&st, &fbuf, max_w);
        let (tw, th) = if txt.is_empty() {
            (0, 0)
        } else {
            measure_text_opts(&txt, &opts).unwrap_or((0, st.font_size as u32))
        };
        let w = explicit_w.unwrap_or_else(|| {
            if st.position == "absolute" || shrink_w {
                (tw as f32 + pad_h + bw_h).max(0.0)
            } else {
                box_w
            }
        });
        let h = explicit_h.unwrap_or((th as f32 + pad_v + bw_v).max(0.0));
        return Some(LayoutBox {
            tag: node.tag.clone(),
            attrs: node.attrs.clone(),
            text: if txt.is_empty() { None } else { Some(txt) },
            style: st,
            x: 0.0,
            y: 0.0,
            w,
            h,
            children: Vec::new(),
            svg_node: None,
        });
    }

    // Build children
    let is_parent_flex_row = st.display == "flex" && !st.flex_dir.starts_with("col");
    ancestors.push(node);
    let mut flow_children = Vec::new();
    let mut abs_children = Vec::new();
    for ch in &node.children {
        if let Some(lb) = build_layout(ancestors, ch, rules, &st, inner_w, inner_h, is_parent_flex_row) {
            if lb.style.position == "absolute" {
                abs_children.push(lb);
            } else {
                flow_children.push(lb);
            }
        }
    }
    ancestors.pop();

    // Layout flow children
    let is_flex = st.display == "flex";
    let is_row = is_flex && !st.flex_dir.starts_with("col");
    let mut used_w = 0.0f32;
    let used_h: f32;

    if is_row {
        let gap = st.col_gap;
        let total_gaps = if flow_children.len() > 1 {
            gap * (flow_children.len() - 1) as f32
        } else {
            0.0
        };
        let total_grow: f32 = flow_children.iter().map(|c| c.style.flex_grow.max(0.0)).sum();
        let fixed_sum: f32 = flow_children
            .iter()
            .filter(|c| c.style.flex_grow <= 0.0)
            .map(|c| c.w + c.style.margin[1] + c.style.margin[3])
            .sum();
        let remain = (inner_w - total_gaps - fixed_sum).max(0.0);
        if total_grow > 0.0 {
            for c in &mut flow_children {
                if c.style.flex_grow > 0.0 {
                    let nw = (remain * (c.style.flex_grow / total_grow) - c.style.margin[1] - c.style.margin[3]).max(0.0);
                    c.w = nw;
                }
            }
        }
        let sum_w: f32 = flow_children
            .iter()
            .map(|c| c.w + c.style.margin[1] + c.style.margin[3])
            .sum::<f32>()
            + total_gaps;
        let max_h = flow_children
            .iter()
            .map(|c| c.h + c.style.margin[0] + c.style.margin[2])
            .fold(0.0f32, f32::max);
        let container_h = explicit_h.map(|h| (h - pad_v - bw_v).max(0.0)).unwrap_or(max_h);

        let (mut cx, extra_gap) = match st.justify.as_str() {
            "center" => ((inner_w - sum_w) * 0.5, 0.0),
            "flex-end" | "end" => (inner_w - sum_w, 0.0),
            "space-between" if flow_children.len() > 1 => {
                (0.0, (inner_w - sum_w).max(0.0) / (flow_children.len() - 1) as f32)
            }
            "space-around" if !flow_children.is_empty() => {
                let eg = (inner_w - sum_w).max(0.0) / flow_children.len() as f32;
                (eg * 0.5, eg)
            }
            _ => (0.0, 0.0),
        };
        for c in &mut flow_children {
            let ch_total = c.h + c.style.margin[0] + c.style.margin[2];
            let cy = match st.align_items.as_str() {
                "center" => (container_h - ch_total) * 0.5 + c.style.margin[0],
                "flex-end" | "end" => container_h - ch_total + c.style.margin[0],
                "stretch" => {
                    if matches!(c.style.height, Dim::Auto) {
                        c.h = (container_h - c.style.margin[0] - c.style.margin[2]).max(c.h);
                    }
                    c.style.margin[0]
                }
                _ => c.style.margin[0],
            };
            let dx = st.padding[3] + st.border_w[3] + cx + c.style.margin[3] - c.x;
            let dy = st.padding[0] + st.border_w[0] + cy - c.y;
            shift_box(c, dx, dy);
            cx += c.w + c.style.margin[1] + c.style.margin[3] + gap + extra_gap;
        }
        used_w = sum_w;
        used_h = max_h;
    } else {
        let gap = if is_flex { st.row_gap } else { 0.0 };
        let total_gaps = if flow_children.len() > 1 {
            gap * (flow_children.len() - 1) as f32
        } else {
            0.0
        };
        let sum_h: f32 = flow_children
            .iter()
            .map(|c| c.h + c.style.margin[0] + c.style.margin[2])
            .sum::<f32>()
            + total_gaps;
        let container_h = explicit_h.map(|h| (h - pad_v - bw_v).max(0.0)).unwrap_or(sum_h);

        let (mut cy, extra_gap) = if is_flex {
            let has_auto_v = flow_children.iter().any(|c| c.style.margin_auto[0] || c.style.margin_auto[2]);
            if has_auto_v {
                (0.0, 0.0)
            } else {
                match st.justify.as_str() {
                    "center" => ((container_h - sum_h) * 0.5, 0.0),
                    "flex-end" | "end" => (container_h - sum_h, 0.0),
                    "space-between" if flow_children.len() > 1 => {
                        (0.0, (container_h - sum_h).max(0.0) / (flow_children.len() - 1) as f32)
                    }
                    _ => (0.0, 0.0),
                }
            }
        } else {
            (0.0, 0.0)
        };
        let auto_v_count: usize = if is_flex {
            flow_children.iter().map(|c| c.style.margin_auto[0] as usize + c.style.margin_auto[2] as usize).sum()
        } else {
            0
        };
        let auto_v_each = if auto_v_count > 0 {
            (container_h - sum_h).max(0.0) / auto_v_count as f32
        } else {
            0.0
        };
        for c in &mut flow_children {
            if c.style.margin_auto[0] {
                cy += auto_v_each;
            }
            let cw_total = c.w + c.style.margin[1] + c.style.margin[3];
            let cx = if c.style.margin_auto[1] && c.style.margin_auto[3] {
                (inner_w - cw_total) * 0.5
            } else if c.style.margin_auto[3] {
                inner_w - cw_total
            } else if is_flex {
                match st.align_items.as_str() {
                    "center" => (inner_w - cw_total) * 0.5 + c.style.margin[3],
                    "flex-end" | "end" => inner_w - cw_total + c.style.margin[3],
                    _ => c.style.margin[3],
                }
            } else {
                c.style.margin[3]
            };
            let dx = st.padding[3] + st.border_w[3] + cx - c.x;
            let dy = st.padding[0] + st.border_w[0] + cy + c.style.margin[0] - c.y;
            shift_box(c, dx, dy);
            cy += c.h + c.style.margin[0] + c.style.margin[2] + gap + extra_gap;
            if c.style.margin_auto[2] {
                cy += auto_v_each;
            }
            used_w = used_w.max(cw_total);
        }
        used_h = sum_h;
    }

    let final_w = explicit_w.unwrap_or_else(|| {
        if st.position == "absolute" || shrink_w {
            (used_w + pad_h + bw_h).max(0.0)
        } else {
            box_w
        }
    });
    let final_h = explicit_h.unwrap_or((used_h + pad_v + bw_v).max(0.0));

    // Place absolute children relative to final box
    for c in &mut abs_children {
        let ax = match (c.style.left, c.style.right) {
            (Dim::Px(l), _) => l,
            (Dim::Pct(p), _) => final_w * p,
            (Dim::Auto, Dim::Px(r)) => final_w - c.w - r,
            (Dim::Auto, Dim::Pct(p)) => final_w - c.w - final_w * p,
            _ => 0.0,
        };
        let ay = match (c.style.top, c.style.bottom) {
            (Dim::Px(t), _) => t,
            (Dim::Pct(p), _) => final_h * p,
            (Dim::Auto, Dim::Px(b)) => final_h - c.h - b,
            (Dim::Auto, Dim::Pct(p)) => final_h - c.h - final_h * p,
            _ => 0.0,
        };
        let dx = ax - c.x;
        let dy = ay - c.y;
        shift_box(c, dx, dy);
    }

    let mut all_children = flow_children;
    all_children.extend(abs_children);
    all_children.sort_by_key(|c| c.style.z_index);

    Some(LayoutBox {
        tag: node.tag.clone(),
        attrs: node.attrs.clone(),
        text: None,
        style: st,
        x: 0.0,
        y: 0.0,
        w: final_w,
        h: final_h,
        children: all_children,
        svg_node: None,
    })
}

fn shift_box(b: &mut LayoutBox, dx: f32, dy: f32) {
    b.x += dx;
    b.y += dy;
    for ch in &mut b.children {
        shift_box(ch, dx, dy);
    }
}

// ---------- SDF Primitives & SVG Renderer ----------

fn rounded_rect_sdf(px: f32, py: f32, x: f32, y: f32, w: f32, h: f32, r: f32) -> f32 {
    let hw = w * 0.5;
    let hh = h * 0.5;
    let rr = r.min(hw).min(hh).max(0.0);
    let qx = (px - (x + hw)).abs() - (hw - rr);
    let qy = (py - (y + hh)).abs() - (hh - rr);
    let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    out + inside - rr
}

fn draw_box_shadow(dst: &mut RgbaImage, b: &LayoutBox, sh: &BoxShadow) {
    if sh.inset || sh.color[3] == 0 {
        return;
    }
    let r = resolve_radius(b.style.border_radius[0], b.w, b.h);
    let sx = b.x + sh.dx - sh.spread;
    let sy = b.y + sh.dy - sh.spread;
    let sw = (b.w + sh.spread * 2.0).max(1.0);
    let sh_h = (b.h + sh.spread * 2.0).max(1.0);
    let blur = sh.blur.max(0.5);
    let pad = (blur * 2.2).ceil() as i32 + 2;
    let (dw, dh) = (dst.width() as i32, dst.height() as i32);
    let x0 = (sx.floor() as i32 - pad).max(0);
    let y0 = (sy.floor() as i32 - pad).max(0);
    let x1 = ((sx + sw).ceil() as i32 + pad).min(dw);
    let y1 = ((sy + sh_h).ceil() as i32 + pad).min(dh);

    let inv_blur = 1.0 / (blur * 1.414);
    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        for px in x0..x1 {
            let fx = px as f32 + 0.5;
            let sdf = rounded_rect_sdf(fx, fy, sx, sy, sw, sh_h, r + sh.spread.max(0.0));
            // Smooth error-function-like falloff
            let alpha = 0.5 * (1.0 - (sdf * inv_blur * 1.2).tanh());
            if alpha > 0.004 {
                blend_px(dst, px, py, Rgba(sh.color), alpha);
            }
        }
    }
}

fn sample_bg_stack(b: &LayoutBox, fx: f32, fy: f32, dst: &mut RgbaImage, px: i32, py: i32, cov: f32) {
    let (tile_w, tile_h) = match b.style.bg_size {
        Some((dx, dy)) => (
            resolve_dim(dx, b.w, b.w).max(1.0),
            resolve_dim(dy, b.h, b.h).max(1.0),
        ),
        None => (b.w.max(1.0), b.h.max(1.0)),
    };
    let lx = fx - b.x;
    let ly = fy - b.y;
    let tiled = b.style.bg_size.is_some();
    // CSS order: index 0 is topmost, last element is bottommost
    for bg in b.style.bgs.iter().rev() {
        let (u, v, sw, sh) = if tiled && !matches!(bg, Paint::Solid(_)) {
            ((lx / tile_w).rem_euclid(1.0), (ly / tile_h).rem_euclid(1.0), tile_w, tile_h)
        } else {
            (
                (lx / b.w.max(1.0)).clamp(0.0, 1.0),
                (ly / b.h.max(1.0)).clamp(0.0, 1.0),
                b.w.max(1.0),
                b.h.max(1.0),
            )
        };
        let col = bg.sample_in(u, v, sw, sh);
        if col[3] > 0 {
            blend_px(dst, px, py, Rgba(col), cov);
        }
    }
}

fn draw_box_fill_and_border(dst: &mut RgbaImage, b: &LayoutBox) {
    let r = resolve_radius(b.style.border_radius[0], b.w, b.h);
    let has_bg = !b.style.bgs.is_empty() && !b.style.bg_clip_text;
    let max_bw = b.style.border_w.iter().cloned().fold(0.0f32, f32::max);
    let has_border = max_bw > 0.0 && b.style.border_color[3] > 0;
    if !has_bg && !has_border {
        return;
    }

    let pad = 2;
    let (dw, dh) = (dst.width() as i32, dst.height() as i32);
    let x0 = (b.x.floor() as i32 - pad).max(0);
    let y0 = (b.y.floor() as i32 - pad).max(0);
    let x1 = ((b.x + b.w).ceil() as i32 + pad).min(dw);
    let y1 = ((b.y + b.h).ceil() as i32 + pad).min(dh);
    let uniform_border = (b.style.border_w[0] - b.style.border_w[1]).abs() < 0.01
        && (b.style.border_w[1] - b.style.border_w[2]).abs() < 0.01
        && (b.style.border_w[2] - b.style.border_w[3]).abs() < 0.01;

    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        for px in x0..x1 {
            let fx = px as f32 + 0.5;
            let sdf = rounded_rect_sdf(fx, fy, b.x, b.y, b.w, b.h, r);
            if sdf > 0.5 {
                continue;
            }
            let cov = (0.5 - sdf).clamp(0.0, 1.0);
            if has_bg {
                sample_bg_stack(b, fx, fy, dst, px, py, cov);
            }
            if has_border {
                let on_border = if uniform_border {
                    sdf >= -max_bw - 0.5
                } else {
                    (b.style.border_w[0] > 0.0 && fy - b.y <= b.style.border_w[0] + 0.5)
                        || (b.style.border_w[2] > 0.0 && b.y + b.h - fy <= b.style.border_w[2] + 0.5)
                        || (b.style.border_w[3] > 0.0 && fx - b.x <= b.style.border_w[3] + 0.5)
                        || (b.style.border_w[1] > 0.0 && b.x + b.w - fx <= b.style.border_w[1] + 0.5)
                };
                if on_border {
                    let bcov = if uniform_border {
                        cov.min((sdf + max_bw + 0.5).clamp(0.0, 1.0))
                    } else {
                        cov
                    };
                    if bcov > 0.004 {
                        blend_px(dst, px, py, Rgba(b.style.border_color), bcov);
                    }
                }
            }
        }
    }
}

fn render_svg(dst: &mut RgbaImage, node: &Node, ox: f32, oy: f32, w: f32, h: f32) {
    // Parse viewBox
    let (vx, vy, vw, vh) = if let Some(vb) = node.attrs.get("viewbox") {
        let p: Vec<f32> = vb
            .split(|c: char| c.is_ascii_whitespace() || c == ',')
            .filter_map(|t| t.parse::<f32>().ok())
            .collect();
        if p.len() == 4 && p[2] > 0.0 && p[3] > 0.0 {
            (p[0], p[1], p[2], p[3])
        } else {
            (0.0, 0.0, w.max(1.0), h.max(1.0))
        }
    } else {
        (0.0, 0.0, w.max(1.0), h.max(1.0))
    };
    let sx = w / vw;
    let sy = h / vh;
    let mut defs: HashMap<String, Paint> = HashMap::new();
    collect_svg_defs(node, &mut defs);
    for ch in &node.children {
        render_svg_el(dst, ch, &defs, ox, oy, vx, vy, sx, sy, 1.0);
    }
}

fn collect_svg_defs(node: &Node, defs: &mut HashMap<String, Paint>) {
    if node.tag == "lineargradient" || node.tag == "radialgradient" {
        if let Some(id) = node.attrs.get("id") {
            let mut stops = Vec::new();
            for s in &node.children {
                if s.tag == "stop" {
                    let pos = s
                        .attrs
                        .get("offset")
                        .map(|o| {
                            if let Some(p) = o.strip_suffix('%') {
                                p.parse::<f32>().unwrap_or(0.0) / 100.0
                            } else {
                                o.parse::<f32>().unwrap_or(0.0)
                            }
                        })
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                    let mut col = s
                        .attrs
                        .get("stop-color")
                        .and_then(|c| parse_css_color(c))
                        .unwrap_or([0, 0, 0, 255]);
                    if let Some(op) = s.attrs.get("stop-opacity").and_then(|v| v.parse::<f32>().ok()) {
                        col[3] = (col[3] as f32 * op.clamp(0.0, 1.0)).round() as u8;
                    }
                    if let Some(st) = s.attrs.get("style") {
                        for (k, v) in parse_decls(st) {
                            if k == "stop-color" {
                                if let Some(c) = parse_css_color(&v) {
                                    col = c;
                                }
                            } else if k == "stop-opacity" {
                                if let Ok(op) = v.parse::<f32>() {
                                    col[3] = (col[3] as f32 * op.clamp(0.0, 1.0)).round() as u8;
                                }
                            }
                        }
                    }
                    stops.push(GradStop { pos: StopPos::Frac(pos), color: col });
                }
            }
            if !stops.is_empty() {
                if node.tag == "lineargradient" {
                    let x1 = parse_svg_coord(node.attrs.get("x1").map(|s| s.as_str()).unwrap_or("0%"));
                    let y1 = parse_svg_coord(node.attrs.get("y1").map(|s| s.as_str()).unwrap_or("0%"));
                    let x2 = parse_svg_coord(node.attrs.get("x2").map(|s| s.as_str()).unwrap_or("100%"));
                    let y2 = parse_svg_coord(node.attrs.get("y2").map(|s| s.as_str()).unwrap_or("0%"));
                    let angle_deg = (x2 - x1).atan2(-(y2 - y1)).to_degrees();
                    defs.insert(id.clone(), Paint::Linear { angle_deg, stops });
                } else {
                    let cx_frac = parse_svg_coord(node.attrs.get("cx").map(|s| s.as_str()).unwrap_or("50%"));
                    let cy_frac = parse_svg_coord(node.attrs.get("cy").map(|s| s.as_str()).unwrap_or("50%"));
                    defs.insert(
                        id.clone(),
                        Paint::Radial {
                            cx_frac,
                            cy_frac,
                            rx: None,
                            ry: None,
                            is_circle: false,
                            stops,
                        },
                    );
                }
            }
        }
    }
    for ch in &node.children {
        collect_svg_defs(ch, defs);
    }
}

fn parse_svg_coord(s: &str) -> f32 {
    if let Some(p) = s.strip_suffix('%') {
        p.parse::<f32>().unwrap_or(0.0) / 100.0
    } else {
        s.parse::<f32>().unwrap_or(0.0)
    }
}

fn resolve_svg_paint(raw: Option<&str>, defs: &HashMap<String, Paint>) -> Option<Paint> {
    let s = raw?.trim();
    if s.eq_ignore_ascii_case("none") {
        return None;
    }
    if let Some(inner) = s.strip_prefix("url(#").and_then(|t| t.strip_suffix(')')) {
        return defs.get(inner).cloned();
    }
    parse_css_color(s).map(Paint::Solid)
}

fn render_svg_el(
    dst: &mut RgbaImage,
    node: &Node,
    defs: &HashMap<String, Paint>,
    ox: f32,
    oy: f32,
    vx: f32,
    vy: f32,
    sx: f32,
    sy: f32,
    parent_op: f32,
) {
    if node.tag == "defs" {
        return;
    }
    let op = parent_op
        * node
            .attrs
            .get("opacity")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
    if node.tag == "g" {
        for ch in &node.children {
            render_svg_el(dst, ch, defs, ox, oy, vx, vy, sx, sy, op);
        }
        return;
    }
    let fill = resolve_svg_paint(node.attrs.get("fill").map(|s| s.as_str()), defs)
        .or_else(|| if node.attrs.contains_key("fill") { None } else { Some(Paint::Solid([0, 0, 0, 255])) });
    let stroke = resolve_svg_paint(node.attrs.get("stroke").map(|s| s.as_str()), defs);
    let sw = node
        .attrs
        .get("stroke-width")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.0)
        * sx.min(sy);
    let tx = |x: f32| ox + (x - vx) * sx;
    let ty = |y: f32| oy + (y - vy) * sy;

    match node.tag.as_str() {
        "rect" => {
            let x = tx(node.attrs.get("x").and_then(|v| v.parse().ok()).unwrap_or(0.0));
            let y = ty(node.attrs.get("y").and_then(|v| v.parse().ok()).unwrap_or(0.0));
            let w = node.attrs.get("width").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0) * sx;
            let h = node.attrs.get("height").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0) * sy;
            let r = node.attrs.get("rx").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0) * sx.min(sy);
            let pad = sw.ceil() as i32 + 2;
            for py in (y.floor() as i32 - pad).max(0)..((y + h).ceil() as i32 + pad).min(dst.height() as i32) {
                let fy = py as f32 + 0.5;
                for px in (x.floor() as i32 - pad).max(0)..((x + w).ceil() as i32 + pad).min(dst.width() as i32) {
                    let fx = px as f32 + 0.5;
                    let d = rounded_rect_sdf(fx, fy, x, y, w, h, r);
                    if let Some(ref f) = fill {
                        if d <= 0.5 {
                            let c = f.sample(((fx - x) / w.max(1.0)).clamp(0.0, 1.0), ((fy - y) / h.max(1.0)).clamp(0.0, 1.0));
                            blend_px(dst, px, py, Rgba(c), (0.5 - d).clamp(0.0, 1.0) * op);
                        }
                    }
                    if let Some(ref st) = stroke {
                        if sw > 0.0 && d.abs() <= sw * 0.5 + 0.5 {
                            let c = st.sample(((fx - x) / w.max(1.0)).clamp(0.0, 1.0), ((fy - y) / h.max(1.0)).clamp(0.0, 1.0));
                            blend_px(dst, px, py, Rgba(c), (sw * 0.5 + 0.5 - d.abs()).clamp(0.0, 1.0) * op);
                        }
                    }
                }
            }
        }
        "circle" | "ellipse" => {
            let cx = tx(node.attrs.get("cx").and_then(|v| v.parse().ok()).unwrap_or(0.0));
            let cy = ty(node.attrs.get("cy").and_then(|v| v.parse().ok()).unwrap_or(0.0));
            let (rx, ry) = if node.tag == "circle" {
                let r = node.attrs.get("r").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                (r * sx, r * sy)
            } else {
                (
                    node.attrs.get("rx").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0) * sx,
                    node.attrs.get("ry").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0) * sy,
                )
            };
            if rx <= 0.0 || ry <= 0.0 {
                return;
            }
            let min_r = rx.min(ry);
            let pad = sw.ceil() as i32 + 2;
            for py in ((cy - ry).floor() as i32 - pad).max(0)..((cy + ry).ceil() as i32 + pad).min(dst.height() as i32) {
                let fy = py as f32 + 0.5;
                for px in ((cx - rx).floor() as i32 - pad).max(0)..((cx + rx).ceil() as i32 + pad).min(dst.width() as i32) {
                    let fx = px as f32 + 0.5;
                    let nx = (fx - cx) / rx;
                    let ny = (fy - cy) / ry;
                    let d = ((nx * nx + ny * ny).sqrt() - 1.0) * min_r;
                    let u = ((fx - (cx - rx)) / (rx * 2.0)).clamp(0.0, 1.0);
                    let v = ((fy - (cy - ry)) / (ry * 2.0)).clamp(0.0, 1.0);
                    if let Some(ref f) = fill {
                        if d <= 0.5 {
                            blend_px(dst, px, py, Rgba(f.sample(u, v)), (0.5 - d).clamp(0.0, 1.0) * op);
                        }
                    }
                    if let Some(ref st) = stroke {
                        if sw > 0.0 && d.abs() <= sw * 0.5 + 0.5 {
                            blend_px(dst, px, py, Rgba(st.sample(u, v)), (sw * 0.5 + 0.5 - d.abs()).clamp(0.0, 1.0) * op);
                        }
                    }
                }
            }
        }
        "line" => {
            if let Some(ref st) = stroke {
                let a = (
                    tx(node.attrs.get("x1").and_then(|v| v.parse().ok()).unwrap_or(0.0)),
                    ty(node.attrs.get("y1").and_then(|v| v.parse().ok()).unwrap_or(0.0)),
                );
                let b = (
                    tx(node.attrs.get("x2").and_then(|v| v.parse().ok()).unwrap_or(0.0)),
                    ty(node.attrs.get("y2").and_then(|v| v.parse().ok()).unwrap_or(0.0)),
                );
                let pad = sw.ceil() as i32 + 2;
                let x0 = (a.0.min(b.0).floor() as i32 - pad).max(0);
                let y0 = (a.1.min(b.1).floor() as i32 - pad).max(0);
                let x1 = (a.0.max(b.0).ceil() as i32 + pad).min(dst.width() as i32);
                let y1 = (a.1.max(b.1).ceil() as i32 + pad).min(dst.height() as i32);
                for py in y0..y1 {
                    let fy = py as f32 + 0.5;
                    for px in x0..x1 {
                        let fx = px as f32 + 0.5;
                        let d = dist_to_segment(fx, fy, a, b);
                        if d <= sw * 0.5 + 0.5 {
                            let cov = (sw * 0.5 + 0.5 - d).clamp(0.0, 1.0) * op;
                            blend_px(dst, px, py, Rgba(st.sample(0.5, 0.5)), cov);
                        }
                    }
                }
            }
        }
        "polygon" | "polyline" => {
            let pts_raw = node.attrs.get("points").map(|s| s.as_str()).unwrap_or("");
            let nums: Vec<f32> = pts_raw
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            let verts: Vec<(f32, f32)> = nums
                .chunks_exact(2)
                .map(|c| (tx(c[0]), ty(c[1])))
                .collect();
            if verts.len() >= 2 {
                draw_svg_poly(dst, &verts, node.tag == "polygon", &fill, &stroke, sw, op);
            }
        }
        "path" => {
            if let Some(d_str) = node.attrs.get("d") {
                for (verts, closed) in parse_svg_path(d_str, sx, sy, ox - vx * sx, oy - vy * sy) {
                    if verts.len() >= 2 {
                        draw_svg_poly(dst, &verts, closed, &fill, &stroke, sw, op);
                    }
                }
            }
        }
        _ => {}
    }
}

fn draw_svg_poly(
    dst: &mut RgbaImage,
    verts: &[(f32, f32)],
    closed: bool,
    fill: &Option<Paint>,
    stroke: &Option<Paint>,
    sw: f32,
    op: f32,
) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in verts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let bw = (max_x - min_x).max(1.0);
    let bh = (max_y - min_y).max(1.0);
    let pad = sw.ceil() as i32 + 2;
    let x0 = (min_x.floor() as i32 - pad).max(0);
    let y0 = (min_y.floor() as i32 - pad).max(0);
    let x1 = (max_x.ceil() as i32 + pad).min(dst.width() as i32);
    let y1 = (max_y.ceil() as i32 + pad).min(dst.height() as i32);
    let edge_count = if closed { verts.len() } else { verts.len() - 1 };

    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        let v = ((fy - min_y) / bh).clamp(0.0, 1.0);
        for px in x0..x1 {
            let fx = px as f32 + 0.5;
            let mut min_d = f32::INFINITY;
            for i in 0..edge_count {
                let a = verts[i];
                let b = verts[(i + 1) % verts.len()];
                min_d = min_d.min(dist_to_segment(fx, fy, a, b));
            }
            let u = ((fx - min_x) / bw).clamp(0.0, 1.0);
            if closed {
                if let Some(ref f) = fill {
                    let inside = point_in_poly(fx, fy, verts);
                    let sdf: f32 = if inside { -min_d } else { min_d };
                    if sdf <= 0.5 {
                        let cov = (0.5f32 - sdf).clamp(0.0, 1.0) * op;
                        if cov > 0.004 {
                            blend_px(dst, px, py, Rgba(f.sample(u, v)), cov);
                        }
                    }
                }
            }
            if let Some(ref st) = stroke {
                if sw > 0.0 && min_d <= sw * 0.5 + 0.5 {
                    let cov = (sw * 0.5 + 0.5 - min_d).clamp(0.0, 1.0) * op;
                    if cov > 0.004 {
                        blend_px(dst, px, py, Rgba(st.sample(u, v)), cov);
                    }
                }
            }
        }
    }
}

fn parse_svg_path(d: &str, sx: f32, sy: f32, ox: f32, oy: f32) -> Vec<(Vec<(f32, f32)>, bool)> {
    // Tokenize commands and numbers
    let mut tokens = Vec::new();
    let mut chars = d.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_ascii_whitespace() || ch == ',' {
            chars.next();
        } else if ch.is_ascii_alphabetic() {
            tokens.push(ch.to_string());
            chars.next();
        } else {
            let mut num = String::new();
            if ch == '-' || ch == '+' {
                num.push(ch);
                chars.next();
            }
            let mut seen_dot = false;
            while let Some(&nc) = chars.peek() {
                if nc.is_ascii_digit() {
                    num.push(nc);
                    chars.next();
                } else if nc == '.' && !seen_dot {
                    seen_dot = true;
                    num.push(nc);
                    chars.next();
                } else {
                    break;
                }
            }
            if !num.is_empty() {
                tokens.push(num);
            } else {
                chars.next();
            }
        }
    }

    let mut paths = Vec::new();
    let mut cur: Vec<(f32, f32)> = Vec::new();
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut start_x = 0.0f32;
    let mut start_y = 0.0f32;
    let mut last_ctrl: Option<(f32, f32)> = None;
    let mut last_cmd = ' ';
    let mut cmd = ' ';
    let mut idx = 0usize;
    let push_pt = |list: &mut Vec<(f32, f32)>, x: f32, y: f32| {
        list.push((ox + x * sx, oy + y * sy));
    };
    let next_f = |toks: &[String], i: &mut usize| -> Option<f32> {
        let v = toks.get(*i)?.parse::<f32>().ok()?;
        *i += 1;
        Some(v)
    };

    while idx < tokens.len() {
        if tokens[idx].len() == 1 && tokens[idx].as_bytes()[0].is_ascii_alphabetic() {
            cmd = tokens[idx].as_bytes()[0] as char;
            idx += 1;
        }
        match cmd {
            'M' | 'm' => {
                last_ctrl = None;
                if !cur.is_empty() {
                    paths.push((std::mem::take(&mut cur), false));
                }
                if let (Some(x), Some(y)) = (next_f(&tokens, &mut idx), next_f(&tokens, &mut idx)) {
                    if cmd == 'm' {
                        cx += x;
                        cy += y;
                    } else {
                        cx = x;
                        cy = y;
                    }
                    start_x = cx;
                    start_y = cy;
                    push_pt(&mut cur, cx, cy);
                    last_cmd = cmd;
                    cmd = if cmd == 'm' { 'l' } else { 'L' };
                } else {
                    break;
                }
            }
            'L' | 'l' => {
                last_ctrl = None;
                if let (Some(x), Some(y)) = (next_f(&tokens, &mut idx), next_f(&tokens, &mut idx)) {
                    if cmd == 'l' {
                        cx += x;
                        cy += y;
                    } else {
                        cx = x;
                        cy = y;
                    }
                    push_pt(&mut cur, cx, cy);
                    last_cmd = cmd;
                } else {
                    break;
                }
            }
            'H' | 'h' => {
                last_ctrl = None;
                if let Some(x) = next_f(&tokens, &mut idx) {
                    cx = if cmd == 'h' { cx + x } else { x };
                    push_pt(&mut cur, cx, cy);
                    last_cmd = cmd;
                } else {
                    break;
                }
            }
            'V' | 'v' => {
                last_ctrl = None;
                if let Some(y) = next_f(&tokens, &mut idx) {
                    cy = if cmd == 'v' { cy + y } else { y };
                    push_pt(&mut cur, cx, cy);
                    last_cmd = cmd;
                } else {
                    break;
                }
            }
            'Q' | 'q' => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                ) {
                    let (ax1, ay1, ax2, ay2) = if cmd == 'q' {
                        (cx + x1, cy + y1, cx + x2, cy + y2)
                    } else {
                        (x1, y1, x2, y2)
                    };
                    for s in 1..=10 {
                        let t = s as f32 / 10.0;
                        let mt = 1.0 - t;
                        let px = mt * mt * cx + 2.0 * mt * t * ax1 + t * t * ax2;
                        let py = mt * mt * cy + 2.0 * mt * t * ay1 + t * t * ay2;
                        push_pt(&mut cur, px, py);
                    }
                    last_ctrl = Some((ax1, ay1));
                    last_cmd = cmd;
                    cx = ax2;
                    cy = ay2;
                } else {
                    break;
                }
            }
            'T' | 't' => {
                if let (Some(x2), Some(y2)) = (next_f(&tokens, &mut idx), next_f(&tokens, &mut idx)) {
                    let (ax1, ay1) = match (last_cmd, last_ctrl) {
                        ('Q' | 'q' | 'T' | 't', Some((lx, ly))) => (2.0 * cx - lx, 2.0 * cy - ly),
                        _ => (cx, cy),
                    };
                    let (ax2, ay2) = if cmd == 't' { (cx + x2, cy + y2) } else { (x2, y2) };
                    for s in 1..=10 {
                        let t = s as f32 / 10.0;
                        let mt = 1.0 - t;
                        let px = mt * mt * cx + 2.0 * mt * t * ax1 + t * t * ax2;
                        let py = mt * mt * cy + 2.0 * mt * t * ay1 + t * t * ay2;
                        push_pt(&mut cur, px, py);
                    }
                    last_ctrl = Some((ax1, ay1));
                    last_cmd = cmd;
                    cx = ax2;
                    cy = ay2;
                } else {
                    break;
                }
            }
            'C' | 'c' => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                ) {
                    let (ax1, ay1, ax2, ay2, ax3, ay3) = if cmd == 'c' {
                        (cx + x1, cy + y1, cx + x2, cy + y2, cx + x3, cy + y3)
                    } else {
                        (x1, y1, x2, y2, x3, y3)
                    };
                    for s in 1..=14 {
                        let t = s as f32 / 14.0;
                        let mt = 1.0 - t;
                        let px = mt * mt * mt * cx
                            + 3.0 * mt * mt * t * ax1
                            + 3.0 * mt * t * t * ax2
                            + t * t * t * ax3;
                        let py = mt * mt * mt * cy
                            + 3.0 * mt * mt * t * ay1
                            + 3.0 * mt * t * t * ay2
                            + t * t * t * ay3;
                        push_pt(&mut cur, px, py);
                    }
                    last_ctrl = Some((ax2, ay2));
                    last_cmd = cmd;
                    cx = ax3;
                    cy = ay3;
                } else {
                    break;
                }
            }
            'S' | 's' => {
                if let (Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                    next_f(&tokens, &mut idx),
                ) {
                    let (ax1, ay1) = match (last_cmd, last_ctrl) {
                        ('C' | 'c' | 'S' | 's', Some((lx, ly))) => (2.0 * cx - lx, 2.0 * cy - ly),
                        _ => (cx, cy),
                    };
                    let (ax2, ay2, ax3, ay3) = if cmd == 's' {
                        (cx + x2, cy + y2, cx + x3, cy + y3)
                    } else {
                        (x2, y2, x3, y3)
                    };
                    for s in 1..=14 {
                        let t = s as f32 / 14.0;
                        let mt = 1.0 - t;
                        let px = mt * mt * mt * cx
                            + 3.0 * mt * mt * t * ax1
                            + 3.0 * mt * t * t * ax2
                            + t * t * t * ax3;
                        let py = mt * mt * mt * cy
                            + 3.0 * mt * mt * t * ay1
                            + 3.0 * mt * t * t * ay2
                            + t * t * t * ay3;
                        push_pt(&mut cur, px, py);
                    }
                    last_ctrl = Some((ax2, ay2));
                    last_cmd = cmd;
                    cx = ax3;
                    cy = ay3;
                } else {
                    break;
                }
            }
            'Z' | 'z' => {
                last_ctrl = None;
                if !cur.is_empty() {
                    paths.push((std::mem::take(&mut cur), true));
                }
                cx = start_x;
                cy = start_y;
                last_cmd = cmd;
            }
            _ => {
                idx += 1;
            }
        }
    }
    if !cur.is_empty() {
        paths.push((cur, false));
    }
    paths
}

// ---------- Buffer Compositing & Layer Extraction ----------

fn blur_rgba_fast(img: &mut RgbaImage, sigma_px: f32) {
    let r = (sigma_px * 0.72).round().max(1.0) as usize;
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 || r == 0 {
        return;
    }
    let n = w * h;
    // Convert to premultiplied f32 RGBA so transparent edges don't bleed black
    let mut cur = vec![[0.0f32; 4]; n];
    let mut tmp = vec![[0.0f32; 4]; n];
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32).0;
            let a = p[3] as f32 / 255.0;
            cur[y * w + x] = [p[0] as f32 * a, p[1] as f32 * a, p[2] as f32 * a, a];
        }
    }
    let inv_k = 1.0 / (2 * r + 1) as f32;
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;
    let ri = r as isize;
    // 3 separable box passes approximate Gaussian blur in O(W*H)
    for _ in 0..3 {
        // Horizontal
        for y in 0..h {
            let row = y * w;
            let mut sum = [0.0f32; 4];
            for k in -ri..=ri {
                let px = cur[row + k.clamp(0, max_x) as usize];
                sum[0] += px[0]; sum[1] += px[1]; sum[2] += px[2]; sum[3] += px[3];
            }
            tmp[row] = [sum[0] * inv_k, sum[1] * inv_k, sum[2] * inv_k, sum[3] * inv_k];
            for x in 1..w {
                let rem = cur[row + (x as isize - ri - 1).clamp(0, max_x) as usize];
                let add = cur[row + (x as isize + ri).clamp(0, max_x) as usize];
                sum[0] += add[0] - rem[0];
                sum[1] += add[1] - rem[1];
                sum[2] += add[2] - rem[2];
                sum[3] += add[3] - rem[3];
                tmp[row + x] = [sum[0] * inv_k, sum[1] * inv_k, sum[2] * inv_k, sum[3] * inv_k];
            }
        }
        // Vertical
        for x in 0..w {
            let mut sum = [0.0f32; 4];
            for k in -ri..=ri {
                let px = tmp[k.clamp(0, max_y) as usize * w + x];
                sum[0] += px[0]; sum[1] += px[1]; sum[2] += px[2]; sum[3] += px[3];
            }
            cur[x] = [sum[0] * inv_k, sum[1] * inv_k, sum[2] * inv_k, sum[3] * inv_k];
            for y in 1..h {
                let rem = tmp[(y as isize - ri - 1).clamp(0, max_y) as usize * w + x];
                let add = tmp[(y as isize + ri).clamp(0, max_y) as usize * w + x];
                sum[0] += add[0] - rem[0];
                sum[1] += add[1] - rem[1];
                sum[2] += add[2] - rem[2];
                sum[3] += add[3] - rem[3];
                cur[y * w + x] = [sum[0] * inv_k, sum[1] * inv_k, sum[2] * inv_k, sum[3] * inv_k];
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let p = cur[y * w + x];
            let a = p[3].clamp(0.0, 1.0);
            if a <= 1e-4 {
                img.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 0]));
            } else {
                let inv_a = 1.0 / a;
                img.put_pixel(
                    x as u32,
                    y as u32,
                    Rgba([
                        (p[0] * inv_a).round().clamp(0.0, 255.0) as u8,
                        (p[1] * inv_a).round().clamp(0.0, 255.0) as u8,
                        (p[2] * inv_a).round().clamp(0.0, 255.0) as u8,
                        (a * 255.0).round().clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
    }
}

fn composite_onto(dst: &mut RgbaImage, src: &RgbaImage, opacity: f32) {
    let (w, h) = (dst.width().min(src.width()), dst.height().min(src.height()));
    for y in 0..h {
        for x in 0..w {
            let p = *src.get_pixel(x, y);
            if p[3] > 0 {
                blend_px(dst, x as i32, y as i32, p, opacity);
            }
        }
    }
}

fn apply_affine_to_canvas(src: &RgbaImage, m: &Affine2D, cx: f32, cy: f32) -> RgbaImage {
    let (w, h) = src.dimensions();
    let mut out = RgbaImage::new(w, h);
    let Some(inv) = m.invert() else {
        return src.clone();
    };
    for y in 0..h {
        let dy = y as f32 + 0.5 - cy;
        for x in 0..w {
            let dx = x as f32 + 0.5 - cx;
            let sx = inv.a * dx + inv.c * dy + inv.e + cx - 0.5;
            let sy = inv.b * dx + inv.d * dy + inv.f + cy - 0.5;
            if sx >= 0.0 && sy >= 0.0 && sx < (w as f32 - 1.0) && sy < (h as f32 - 1.0) {
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let p00 = src.get_pixel(x0, y0).0;
                let p10 = src.get_pixel(x0 + 1, y0).0;
                let p01 = src.get_pixel(x0, y0 + 1).0;
                let p11 = src.get_pixel(x0 + 1, y0 + 1).0;
                let mut px = [0u8; 4];
                for c in 0..4 {
                    let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                    let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                    px[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
                }
                if px[3] > 0 {
                    out.put_pixel(x, y, Rgba(px));
                }
            }
        }
    }
    out
}

fn crop_tight_layer(img: &RgbaImage) -> Option<(i32, i32, RgbaImage)> {
    let (w, h) = img.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y).0[3] > 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let bw = x1 - x0;
    let bh = y1 - y0;
    let mut sub = RgbaImage::new(bw, bh);
    for y in 0..bh {
        for x in 0..bw {
            sub.put_pixel(x, y, *img.get_pixel(x0 + x, y0 + y));
        }
    }
    Some((x0 as i32, y0 as i32, sub))
}

fn render_box_self(dst: &mut RgbaImage, b: &LayoutBox) {
    for sh in &b.style.shadows {
        draw_box_shadow(dst, b, sh);
    }
    draw_box_fill_and_border(dst, b);
    if b.tag == "img" {
        if let Some(src_path) = b.attrs.get("src") {
            if let Ok(loaded) = open_rgba_oriented(src_path) {
                let rw = b.w.round().max(1.0) as u32;
                let rh = b.h.round().max(1.0) as u32;
                let resized = image::imageops::resize(&loaded, rw, rh, FilterType::Lanczos3);
                let bx = b.x.round() as i32;
                let by = b.y.round() as i32;
                for y in 0..rh {
                    for x in 0..rw {
                        let p = *resized.get_pixel(x, y);
                        if p[3] > 0 {
                            blend_px(dst, bx + x as i32, by + y as i32, p, 1.0);
                        }
                    }
                }
            }
        }
    }
    if let Some(ref svg) = b.svg_node {
        render_svg(dst, svg, b.x, b.y, b.w, b.h);
    }
    if let Some(ref txt) = b.text {
        let tx = (b.x + b.style.padding[3] + b.style.border_w[3]).round() as i32;
        let ty = (b.y + b.style.padding[0] + b.style.border_w[0]).round() as i32;
        let inner_w = (b.w - b.style.padding[1] - b.style.padding[3] - b.style.border_w[1] - b.style.border_w[3]).max(0.0);
        let max_w = if inner_w > 16.0 { Some(inner_w.floor() as u32) } else { None };
        let fbuf = b.style.resolved_font();
        if let Some((sdx, sdy, sblur, scol)) = b.style.text_shadow {
            let mut sh_opts = text_opts_for(&b.style, &fbuf, max_w);
            sh_opts.color = Rgba(scol);
            if sblur > 0.6 {
                let mut sbuf = RgbaImage::new(dst.width(), dst.height());
                let _ = draw_text_opts(&mut sbuf, txt, tx + sdx.round() as i32, ty + sdy.round() as i32, &sh_opts);
                blur_rgba_fast(&mut sbuf, sblur);
                composite_onto(dst, &sbuf, 1.0);
            } else {
                let _ = draw_text_opts(dst, txt, tx + sdx.round() as i32, ty + sdy.round() as i32, &sh_opts);
            }
        }
        if b.style.bg_clip_text && !b.style.bgs.is_empty() {
            // Rasterize text mask, then fill masked pixels with the background gradient stack
            let mut mask = RgbaImage::new(dst.width(), dst.height());
            let mut m_opts = text_opts_for(&b.style, &fbuf, max_w);
            m_opts.color = Rgba([255, 255, 255, 255]);
            let _ = draw_text_opts(&mut mask, txt, tx, ty, &m_opts);
            let (dw, dh) = (dst.width() as i32, dst.height() as i32);
            let pad = (b.style.font_size * 0.5).ceil() as i32 + 8;
            let x0 = (b.x.floor() as i32 - pad).max(0);
            let y0 = (b.y.floor() as i32 - pad).max(0);
            let x1 = ((b.x + b.w).ceil() as i32 + pad).min(dw);
            let y1 = ((b.y + b.h).ceil() as i32 + pad).min(dh);
            // Measure tight text ink bounds so gradients sweep across the glyphs themselves
            let (mut ix0, mut iy0, mut ix1, mut iy1) = (x1, y1, x0, y0);
            for py in y0..y1 {
                for px in x0..x1 {
                    if mask.get_pixel(px as u32, py as u32).0[3] > 0 {
                        ix0 = ix0.min(px);
                        iy0 = iy0.min(py);
                        ix1 = ix1.max(px + 1);
                        iy1 = iy1.max(py + 1);
                    }
                }
            }
            let gw = (ix1 - ix0).max(1) as f32;
            let gh = (iy1 - iy0).max(1) as f32;
            let gx0 = ix0 as f32;
            let gy0 = iy0 as f32;
            for py in iy0..iy1 {
                let fy = py as f32 + 0.5;
                let v = ((fy - gy0) / gh).clamp(0.0, 1.0);
                for px in ix0..ix1 {
                    let ma = mask.get_pixel(px as u32, py as u32).0[3];
                    if ma > 0 {
                        let cov = ma as f32 / 255.0;
                        let u = ((px as f32 + 0.5 - gx0) / gw).clamp(0.0, 1.0);
                        for bg in b.style.bgs.iter().rev() {
                            let col = bg.sample_in(u, v, gw, gh);
                            if col[3] > 0 {
                                blend_px(dst, px, py, Rgba(col), cov);
                            }
                        }
                    }
                }
            }
        } else if !b.style.text_fill_transparent {
            let opts = text_opts_for(&b.style, &fbuf, max_w);
            let _ = draw_text_opts(dst, txt, tx, ty, &opts);
        }
    }
}

fn is_pure_translate(m: &Affine2D) -> bool {
    (m.a - 1.0).abs() < 1e-4 && m.b.abs() < 1e-4 && m.c.abs() < 1e-4 && (m.d - 1.0).abs() < 1e-4
}

fn render_box_into(b: &mut LayoutBox, dst: &mut RgbaImage) {
    let tf = b
        .style
        .transform_raw
        .as_deref()
        .map(|s| parse_transform_for(s, b.w, b.h))
        .filter(|m| !m.is_identity());
    let pure_tr = tf.as_ref().filter(|m| is_pure_translate(m)).map(|m| (m.e, m.f));
    let non_tr_tf = tf.filter(|m| !is_pure_translate(m));
    let needs_buf = b.style.opacity < 0.999
        || non_tr_tf.is_some()
        || b.style.overflow_hidden
        || b.style.filter_blur > 0.4;
    if let Some((tx, ty)) = pure_tr {
        shift_box(b, tx, ty);
    }
    if !needs_buf {
        render_box_self(dst, b);
        for ch in &mut b.children {
            render_box_into(ch, dst);
        }
        if let Some((tx, ty)) = pure_tr {
            shift_box(b, -tx, -ty);
        }
        return;
    }
    let (w, h) = dst.dimensions();
    let mut tmp = RgbaImage::new(w, h);
    render_box_self(&mut tmp, b);
    for ch in &mut b.children {
        render_box_into(ch, &mut tmp);
    }
    if b.style.overflow_hidden {
        let r = resolve_radius(b.style.border_radius[0], b.w, b.h);
        for y in 0..h {
            let fy = y as f32 + 0.5;
            for x in 0..w {
                let p = tmp.get_pixel_mut(x, y);
                if p[3] > 0 {
                    let sdf = rounded_rect_sdf(x as f32 + 0.5, fy, b.x, b.y, b.w, b.h, r);
                    if sdf > 0.5 {
                        *p = Rgba([0, 0, 0, 0]);
                    } else if sdf > -0.5 {
                        p[3] = (p[3] as f32 * (0.5 - sdf).clamp(0.0, 1.0)).round() as u8;
                    }
                }
            }
        }
    }
    if b.style.filter_blur > 0.4 {
        blur_rgba_fast(&mut tmp, b.style.filter_blur);
    }
    if let Some(ref m) = non_tr_tf {
        tmp = apply_affine_to_canvas(&tmp, m, b.x + b.w * 0.5, b.y + b.h * 0.5);
    }
    composite_onto(dst, &tmp, b.style.opacity);
    if let Some((tx, ty)) = pure_tr {
        shift_box(b, -tx, -ty);
    }
}

fn element_layer_name(b: &LayoutBox) -> Option<String> {
    b.attrs
        .get("data-layer")
        .or_else(|| b.attrs.get("id"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn collect_layers(
    b: &mut LayoutBox,
    w: u32,
    h: u32,
    group_path: &[String],
    out_layers: &mut Vec<HtmlLayer>,
) {
    let my_name = element_layer_name(b);
    let has_named_children = b.children.iter().any(subtree_has_named);

    if let Some(name) = my_name {
        let group = if group_path.is_empty() {
            None
        } else {
            Some(group_path.join("/"))
        };
        if has_named_children {
            // Draw self (and unnamed direct children) inside its own nested folder
            let mut self_group = group_path.to_vec();
            self_group.push(name.clone());
            let mut self_buf = RgbaImage::new(w, h);
            render_box_self(&mut self_buf, b);
            for ch in &mut b.children {
                if !subtree_has_named(ch) {
                    render_box_into(ch, &mut self_buf);
                }
            }
            if let Some((lx, ly, cropped)) = crop_tight_layer(&self_buf) {
                let tf = b
                    .style
                    .transform_raw
                    .as_deref()
                    .map(|s| parse_transform_for(s, b.w, b.h))
                    .filter(|m| !m.is_identity());
                let final_img = if let Some(ref m) = tf {
                    let transformed = apply_affine_to_canvas(&self_buf, m, b.x + b.w * 0.5, b.y + b.h * 0.5);
                    crop_tight_layer(&transformed)
                } else {
                    Some((lx, ly, cropped))
                };
                if let Some((fx, fy, fimg)) = final_img {
                    out_layers.push(HtmlLayer {
                        id: format!("{name}_bg"),
                        group: Some(self_group.join("/")),
                        left: fx,
                        top: fy,
                        image: fimg,
                        opacity: (b.style.opacity * 255.0).round() as u8,
                        visible: true,
                    });
                }
            }
            for ch in &mut b.children {
                if subtree_has_named(ch) {
                    collect_layers(ch, w, h, &self_group, out_layers);
                }
            }
        } else {
            let mut buf = RgbaImage::new(w, h);
            render_box_into(b, &mut buf);
            if let Some((lx, ly, cropped)) = crop_tight_layer(&buf) {
                out_layers.push(HtmlLayer {
                    id: name,
                    group,
                    left: lx,
                    top: ly,
                    image: cropped,
                    opacity: 255, // opacity already applied inside render_box_into
                    visible: true,
                });
            }
        }
        return;
    }

    for ch in &mut b.children {
        collect_layers(ch, w, h, group_path, out_layers);
    }
}

fn subtree_has_named(b: &LayoutBox) -> bool {
    element_layer_name(b).is_some() || b.children.iter().any(subtree_has_named)
}

fn check_overflow(b: &LayoutBox, vw: f32, vh: f32, max_x: &mut f32, max_y: &mut f32) {
    if b.tag != "__root__" && b.tag != "html" && b.tag != "body" && !b.style.overflow_hidden {
        let (bx1, by1) = if let Some(ref tr) = b.style.transform_raw {
            let m = parse_transform_for(tr, b.w, b.h);
            let cx = b.x + b.w * 0.5;
            let cy = b.y + b.h * 0.5;
            let corners = [
                (-b.w * 0.5, -b.h * 0.5),
                (b.w * 0.5, -b.h * 0.5),
                (b.w * 0.5, b.h * 0.5),
                (-b.w * 0.5, b.h * 0.5),
            ];
            let mut mx = f32::NEG_INFINITY;
            let mut my = f32::NEG_INFINITY;
            for (dx, dy) in corners {
                let px = cx + m.a * dx + m.c * dy + m.e;
                let py = cy + m.b * dx + m.d * dy + m.f;
                mx = mx.max(px);
                my = my.max(py);
            }
            (mx, my)
        } else {
            (b.x + b.w, b.y + b.h)
        };
        *max_x = max_x.max(bx1);
        *max_y = max_y.max(by1);
        for ch in &b.children {
            check_overflow(ch, vw, vh, max_x, max_y);
        }
    } else if b.tag == "__root__" || b.tag == "html" || b.tag == "body" {
        for ch in &b.children {
            check_overflow(ch, vw, vh, max_x, max_y);
        }
    }
}

/// Render an HTML/CSS/SVG snippet onto a fixed viewport `(width x height)` with transparent background.
pub fn render_html(
    html: &str,
    width: u32,
    height: u32,
    fallback_layer_id: &str,
    base_group: Option<&str>,
) -> Result<HtmlRenderResult, String> {
    if width == 0 || height == 0 {
        return Err("html() requires a non-empty active canvas".to_string());
    }
    let (css, root_node) = parse_html(html);
    let rules = parse_stylesheet(&css);
    let mut root_st = Style::root();
    root_st.width = Dim::Px(width as f32);
    root_st.height = Dim::Px(height as f32);

    let mut ancestors = Vec::new();
    let Some(mut layout_root) = build_layout(
        &mut ancestors,
        &root_node,
        &rules,
        &root_st,
        width as f32,
        height as f32,
        false,
    ) else {
        return Err("html() produced no renderable elements".to_string());
    };
    layout_root.w = width as f32;
    layout_root.h = height as f32;

    let mut warnings = Vec::new();
    let (mut max_x, mut max_y) = (width as f32, height as f32);
    check_overflow(&layout_root, width as f32, height as f32, &mut max_x, &mut max_y);
    if max_x > width as f32 + 2.0 {
        warnings.push(format!("html overflow_x: +{}px", (max_x - width as f32).round() as i32));
    }
    if max_y > height as f32 + 2.0 {
        warnings.push(format!("html overflow_y: +{}px", (max_y - height as f32).round() as i32));
    }

    let mut composite = RgbaImage::new(width, height);
    render_box_into(&mut layout_root, &mut composite);

    let mut base_path: Vec<String> = base_group
        .map(|g| g.split('/').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect())
        .unwrap_or_default();
    let mut layers = Vec::new();
    if subtree_has_named(&layout_root) {
        collect_layers(&mut layout_root, width, height, &base_path, &mut layers);
    }
    if layers.is_empty() {
        let group = if base_path.is_empty() {
            None
        } else {
            Some(base_path.drain(..).collect::<Vec<_>>().join("/"))
        };
        if let Some((lx, ly, cropped)) = crop_tight_layer(&composite) {
            layers.push(HtmlLayer {
                id: fallback_layer_id.to_string(),
                group,
                left: lx,
                top: ly,
                image: cropped,
                opacity: 255,
                visible: true,
            });
        }
    }

    Ok(HtmlRenderResult {
        composite,
        layers,
        warnings,
    })
}
