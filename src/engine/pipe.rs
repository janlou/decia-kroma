use crate::engine::{
    analyze::analyze_rgba,
    color::{adjust_advanced, apply_cube_lut, apply_fx, auto_color, replace_color, AdjustParams},
    doc::{html_asset_key, DckDocument, DckLayer},
    geom::{
        apply_layer_fx, defringe_alpha, draw_rect_stroke, draw_shape, draw_watermark_grid,
        mask_op, pad_image, perspective_warp, rotate_any, skew_image, trim_image,
    },
    html::render_html,
    inpaint::{build_hole_mask, harmonic_fill},
    inpaint_v2::content_aware_fill_precise,
    ops::{
        adjust_image, apply_mask_alpha, blend_masked_rgba, blur_background_with_mask, clip_rgba,
        crop_subject_with_mask, draw_rect, draw_text_opts, fade_rgba, make_gradient_canvas_ext,
        measure_text_opts, open_rgba_oriented, overlay_rgba_masked, parse_hex_color,
        read_image_dpi, render_qr_rgba, replace_background_by_border, resolve_anchor,
        resolve_font_postscript_name, save_image_with_dpi, scale_subject_in_place, set_jpeg_dpi,
        sharpen, smart_crop, take_font_warnings, vignette, BlendMode, TextAlign, TextDir,
        TextOptions,
    },
    psd::{PsdGlow, PsdLayer, PsdShadow, PsdTextData},
    segment::segment_subject,
    state::Workspace,
};
use image::{
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
    DynamicImage, ImageFormat, Rgba, RgbaImage,
};
use std::collections::HashMap;
use std::io::Cursor;
use std::time::Instant;

pub struct PipeResult {
    pub image_id: String,
    pub width: u32,
    pub height: u32,
    pub steps_executed: usize,
    pub elapsed_ms: u128,
    pub exported_to: Option<String>,
    pub exported_files: Vec<String>,
    pub closed: bool,
    pub warnings: Vec<String>,
}

#[derive(Clone)]
struct ParsedStep {
    name: String,
    positional: Vec<String>,
    named: HashMap<String, String>,
}

fn split_top_level(input: &str, delim: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut quote_char = '"';
    let mut escaped = false;
    let mut depth = 0i32;

    for ch in input.chars() {
        if in_quotes {
            cur.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == quote_char {
                in_quotes = false;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quotes = true;
                quote_char = ch;
                cur.push(ch);
            }
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            c if c == delim && depth == 0 => {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    parts.push(t);
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim().to_string();
    if !t.is_empty() {
        parts.push(t);
    }
    parts
}

fn looks_like_windows_path(s: &str) -> bool {
    let b = s.as_bytes();
    (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/'))
        || s.starts_with("\\\\")
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
        if t.len() >= 2 {
            let inner = &t[1..t.len() - 1];
            let q = t.as_bytes()[0] as char;
            if inner.contains('\\') {
                let is_win_path = looks_like_windows_path(inner);
                let mut out = String::with_capacity(inner.len());
                let mut chars = inner.chars();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next() {
                            Some('n') if !is_win_path => out.push('\n'),
                            Some('r') if !is_win_path => out.push('\r'),
                            Some('t') if !is_win_path => out.push('\t'),
                            Some(x) if x == q || x == '\\' => out.push(x),
                            Some(x) => {
                                out.push('\\');
                                out.push(x);
                            }
                            None => out.push('\\'),
                        }
                    } else {
                        out.push(c);
                    }
                }
                return out;
            }
            return inner.to_string();
        }
    }
    t.to_string()
}

fn is_path_arg(step_name: &str, key: Option<&str>, pos: usize) -> bool {
    match (step_name, key, pos) {
        ("load", Some("path" | "src"), _) | ("load", None, 0) => true,
        ("export", Some("path" | "dest"), _) | ("export", None, 0) => true,
        ("overlay", Some("src" | "path"), _) | ("overlay", None, 0) => true,
        ("lut", Some("path" | "src"), _) | ("lut", None, 0) => true,
        ("html", Some("src" | "path"), _) => true,
        ("collage", Some("srcs" | "paths"), _) | ("collage", None, 0) => true,
        ("split_compare", Some("before" | "after"), _) | ("split_compare", None, 0 | 1) => true,
        _ => false,
    }
}

fn unquote_path(s: &str) -> String {
    let t = s.trim();
    let raw = if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
        if t.len() >= 2 {
            let inner = &t[1..t.len() - 1];
            let q = t.as_bytes()[0] as char;
            if inner.contains('\\') {
                let mut out = String::with_capacity(inner.len());
                let mut chars = inner.chars();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next() {
                            // Never turn \t, \n, \r into control chars in file paths.
                            // Collapse \\ -> \ and unescape matching quote.
                            Some(x) if x == q || x == '\\' => out.push(x),
                            Some(x) => {
                                out.push('\\');
                                out.push(x);
                            }
                            None => out.push('\\'),
                        }
                    } else {
                        out.push(c);
                    }
                }
                out
            } else {
                inner.to_string()
            }
        } else {
            t.to_string()
        }
    } else {
        t.to_string()
    };
    // Strip file:// URI prefix if an agent passes a file URL as a path
    let stripped = if let Some(rest) = raw.strip_prefix("file:///") {
        let b = rest.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            rest.to_string()
        } else {
            format!("/{rest}")
        }
    } else {
        raw
    };
    stripped.trim().to_string()
}

fn parse_step(raw: &str) -> Result<ParsedStep, String> {
    let t = raw.trim();
    let (name, args_str) = if let Some(open) = t.find('(') {
        if !t.ends_with(')') {
            return Err(format!("Missing closing ')' in step: {t}"));
        }
        let n = t[..open].trim().to_lowercase();
        let a = &t[open + 1..t.len() - 1];
        (n, a)
    } else {
        (t.to_lowercase(), "")
    };

    let mut positional = Vec::new();
    let mut named = HashMap::new();

    if !args_str.trim().is_empty() {
        for arg in split_top_level(args_str, ',') {
            let trimmed_arg = arg.trim();
            let is_quoted = (trimmed_arg.starts_with('"') && trimmed_arg.ends_with('"'))
                || (trimmed_arg.starts_with('\'') && trimmed_arg.ends_with('\''));
            if !is_quoted {
                if let Some(eq) = trimmed_arg.find('=') {
                    let k = trimmed_arg[..eq].trim().to_lowercase();
                    let raw_v = &trimmed_arg[eq + 1..];
                    let v = if is_path_arg(&name, Some(&k), 0) {
                        unquote_path(raw_v)
                    } else {
                        unquote(raw_v)
                    };
                    named.insert(k, v);
                    continue;
                }
            }
            let pos = positional.len();
            let v = if is_path_arg(&name, None, pos) {
                unquote_path(trimmed_arg)
            } else {
                unquote(trimmed_arg)
            };
            positional.push(v);
        }
    }

    Ok(ParsedStep {
        name,
        positional,
        named,
    })
}

fn get_arg<'a>(step: &'a ParsedStep, key: &str, pos: usize) -> Option<&'a str> {
    step.named
        .get(key)
        .map(|s| s.as_str())
        .or_else(|| step.positional.get(pos).map(|s| s.as_str()))
}

fn parse_u32(val: &str, name: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|_| format!("Invalid integer for '{name}': '{val}'"))
}

fn parse_i32(val: &str, name: &str) -> Result<i32, String> {
    val.parse::<i32>()
        .map_err(|_| format!("Invalid signed integer for '{name}': '{val}'"))
}

fn parse_f32(val: &str, name: &str) -> Result<f32, String> {
    val.parse::<f32>()
        .map_err(|_| format!("Invalid float for '{name}': '{val}'"))
}

fn matches_layer_target(layer: &DckLayer, target: &str) -> bool {
    let t = target.trim();
    if t == "all" || t == "*" {
        return true;
    }
    t.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .any(|part| layer.id == part || layer.group.as_deref() == Some(part))
}

fn bind_workspace_image(
    ws: &Workspace,
    id: &str,
    current: &mut Option<RgbaImage>,
    current_id: &mut Option<String>,
    used_ws_id: &mut Option<String>,
    active_doc: &mut DckDocument,
) -> Result<(), String> {
    let img = ws.get_image(id)?.clone();
    let (w, h) = img.dimensions();
    let img_png = if ws.docs.contains_key(id) {
        None
    } else {
        encode_rgba_png(&img).ok()
    };
    *current = Some(img);
    // Non-destructive: do NOT overwrite source id unless save(id) is called
    *current_id = None;
    *used_ws_id = Some(id.to_string());
    if let Some(doc) = ws.docs.get(id) {
        *active_doc = doc.clone();
    } else {
        *active_doc = DckDocument::new();
        active_doc.width = w;
        active_doc.height = h;
        let key = format!("__ws__{id}");
        if let Some(png) = img_png {
            active_doc.assets.insert(key.clone(), png);
            active_doc.layers.push(DckLayer {
                id: "L0".to_string(),
                op: "load".to_string(),
                raw: format!("load(\"{key}\")"),
                visible: true,
                group: None,
            });
        }
    }
    Ok(())
}

pub fn execute_pipeline(ws: &mut Workspace, pipeline: &str) -> Result<PipeResult, String> {
    let start = Instant::now();
    let raw_steps = split_top_level(pipeline, '|');
    if raw_steps.is_empty() {
        return Err("Empty pipeline".to_string());
    }

    let mut current: Option<RgbaImage> = None;
    let mut current_id: Option<String> = None;
    let mut used_ws_id: Option<String> = None;
    let mut active_doc = DckDocument::new();
    let mut exported_to: Option<String> = None;
    let mut exported_files: Vec<String> = Vec::new();
    let mut close_after = false;
    let mut warnings: Vec<String> = Vec::new();
    let _ = take_font_warnings();
    let steps_executed = raw_steps.len();

    for raw in raw_steps {
        let step = parse_step(&raw)?;
        let is_source_op = matches!(
            step.name.as_str(),
            "load" | "load_dck" | "use" | "canvas" | "collage" | "split_compare"
        );
        if !is_source_op && current.is_none() && active_doc.layers.is_empty() {
            if ws.images.len() == 1 {
                if let Some(only_id) = ws.images.keys().next().cloned() {
                    bind_workspace_image(
                        ws,
                        &only_id,
                        &mut current,
                        &mut current_id,
                        &mut used_ws_id,
                        &mut active_doc,
                    )?;
                }
            } else if ws.images.is_empty() {
                return Err(
                    "No active image or document in pipeline. Start with load(path) or canvas(w,h)."
                        .to_string(),
                );
            } else {
                let mut ids: Vec<String> = ws.images.keys().cloned().collect();
                ids.sort();
                return Err(format!(
                    "No active image selected in pipeline. Start with use(image_id) — open: {}",
                    ids.join(", ")
                ));
            }
        }
        match step.name.as_str() {
            "load_dck" => {
                let path = get_arg(&step, "path", 0)
                    .ok_or_else(|| "load_dck() requires a .dck file path".to_string())?;
                let loaded = DckDocument::load_from_file(path)?;
                active_doc = loaded;
                current = Some(replay_doc(ws, &mut active_doc)?);
                current_id = None;
                used_ws_id = None;
            }
            "load" => {
                let path = get_arg(&step, "path", 0)
                    .ok_or_else(|| "load() requires a file path".to_string())?;
                used_ws_id = None;
                let lower = path.to_lowercase();
                if lower.ends_with(".dck") || lower.ends_with(".psd") {
                    let loaded = DckDocument::load_from_file(path)?;
                    active_doc = loaded;
                    current = Some(replay_doc(ws, &mut active_doc)?);
                    current_id = None;
                } else {
                    if let Some(d) = read_image_dpi(path) {
                        active_doc.dpi = Some(d);
                    }
                    apply_single_step(
                        ws,
                        &mut current,
                        &mut active_doc,
                        &step,
                        &raw,
                        true,
                        &mut used_ws_id,
                    )?;
                }
            }
            "save_dck" => {
                let _ = current.as_ref().ok_or("No active image for save_dck()")?;
                let path = get_arg(&step, "path", 0)
                    .ok_or_else(|| "save_dck() requires a .dck file path".to_string())?;
                let (psd_layers, comp) = render_psd_layers(ws, &mut active_doc)?;
                let (w, h) = comp.dimensions();
                active_doc.width = w;
                active_doc.height = h;
                active_doc.save_with_psd_layers(path, &psd_layers, &comp)?;
                exported_to = Some(path.to_string());
                exported_files.push(path.to_string());
            }
            "update_layer" => {
                let target_id = get_arg(&step, "id", 0)
                    .ok_or_else(|| "update_layer() requires layer id".to_string())?;
                let mut matched = 0usize;
                for layer in active_doc.layers.iter_mut() {
                    if matches_layer_target(layer, target_id) {
                        if layer.op == "html"
                            && (step.named.contains_key("src") || step.named.contains_key("code"))
                        {
                            let new_html = if let Some(p) = step.named.get("src") {
                                if p.starts_with("html://") {
                                    let bytes = active_doc
                                        .assets
                                        .get(p.as_str())
                                        .ok_or_else(|| format!("Embedded HTML asset '{p}' not found"))?;
                                    String::from_utf8(bytes.clone())
                                        .map_err(|e| format!("Invalid UTF-8 in HTML asset '{p}': {e}"))?
                                } else {
                                    std::fs::read_to_string(p)
                                        .map_err(|e| format!("Failed to read HTML '{p}': {e}"))?
                                }
                            } else {
                                step.named.get("code").cloned().unwrap_or_default()
                            };
                            let key = html_asset_key(&layer.id);
                            active_doc.assets.insert(key.clone(), new_html.into_bytes());
                            if let Some(g) = step.named.get("group") {
                                layer.group = if g.is_empty() { None } else { Some(g.clone()) };
                            }
                            layer.raw = format_html_layer_raw(&layer.id, layer.group.as_deref());
                            matched += 1;
                        } else {
                            let (merged, layer_warns) = merge_step_args(&layer.raw, &step)?;
                            layer.raw = merged;
                            warnings.extend(layer_warns);
                            matched += 1;
                        }
                    }
                }
                if matched == 0 {
                    return Err(format!("Layer or group '{target_id}' not found in document"));
                }
                current = Some(replay_doc(ws, &mut active_doc)?);
            }
            "delete_layer" => {
                let target_id = get_arg(&step, "id", 0)
                    .ok_or_else(|| "delete_layer() requires layer id".to_string())?;
                let before = active_doc.layers.len();
                let removed_html_keys: Vec<String> = active_doc
                    .layers
                    .iter()
                    .filter(|l| matches_layer_target(l, target_id) && l.op == "html")
                    .map(|l| html_asset_key(&l.id))
                    .collect();
                active_doc.layers.retain(|l| !matches_layer_target(l, target_id));
                for k in removed_html_keys {
                    active_doc.assets.remove(&k);
                }
                if active_doc.layers.len() == before {
                    return Err(format!("Layer or group '{target_id}' not found in document"));
                }
                current = Some(replay_doc(ws, &mut active_doc)?);
            }
            "group" => {
                let gname = get_arg(&step, "name", 0)
                    .ok_or_else(|| "group() requires group name".to_string())?
                    .to_string();
                let mut matched = 0usize;
                if let (Some(from_id), Some(to_id)) = (step.named.get("from"), step.named.get("to")) {
                    let s_idx = active_doc
                        .layers
                        .iter()
                        .position(|l| l.id == from_id.as_str())
                        .ok_or_else(|| format!("Layer '{from_id}' not found"))?;
                    let e_idx = active_doc
                        .layers
                        .iter()
                        .position(|l| l.id == to_id.as_str())
                        .ok_or_else(|| format!("Layer '{to_id}' not found"))?;
                    let (lo, hi) = if s_idx <= e_idx { (s_idx, e_idx) } else { (e_idx, s_idx) };
                    for l in &mut active_doc.layers[lo..=hi] {
                        l.group = Some(gname.clone());
                        matched += 1;
                    }
                } else {
                    let target_id = get_arg(&step, "id", 1)
                        .or_else(|| step.named.get("layers").map(|s| s.as_str()))
                        .ok_or_else(|| "group() requires id=\"L1,L2\" or from/to".to_string())?;
                    for l in &mut active_doc.layers {
                        if matches_layer_target(l, target_id) {
                            l.group = Some(gname.clone());
                            matched += 1;
                        }
                    }
                }
                if matched == 0 {
                    return Err("group() matched 0 layers".to_string());
                }
            }
            "move_layer" => {
                let target_id = get_arg(&step, "id", 0)
                    .ok_or_else(|| "move_layer() requires layer id".to_string())?;
                let pos_idx = get_arg(&step, "index", 1)
                    .or_else(|| step.named.get("to").map(|s| s.as_str()))
                    .ok_or_else(|| "move_layer() requires target index".to_string())?;
                let to_idx = parse_u32(pos_idx, "index")? as usize;
                let cur_idx = active_doc
                    .layers
                    .iter()
                    .position(|l| l.id == target_id)
                    .ok_or_else(|| format!("Layer '{target_id}' not found in document"))?;
                let layer = active_doc.layers.remove(cur_idx);
                let insert_at = to_idx.min(active_doc.layers.len());
                active_doc.layers.insert(insert_at, layer);
                current = Some(replay_doc(ws, &mut active_doc)?);
            }
            "align" => {
                let img = current.as_ref().ok_or("No active image for align()")?;
                let (cw, ch) = img.dimensions();

                let mut h_align = step
                    .named
                    .get("h")
                    .or_else(|| step.named.get("x"))
                    .or_else(|| step.positional.first())
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());
                let mut v_align = step
                    .named
                    .get("v")
                    .or_else(|| step.named.get("y"))
                    .or_else(|| step.positional.get(1))
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());

                // Smart fallback if user passed only vertical word as 1st positional arg: align("bottom")
                if v_align.is_none() {
                    if let Some(ref h) = h_align {
                        if matches!(h.as_str(), "top" | "bottom") {
                            v_align = h_align.take();
                        }
                    }
                }

                let (mut gt, mut gr, mut gb, mut gl) = (0i32, 0i32, 0i32, 0i32);
                if let Some(gap_str) = step
                    .named
                    .get("gap")
                    .or_else(|| step.positional.get(2))
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                {
                    let nums: Vec<i32> = gap_str
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|s| !s.is_empty())
                        .map(|s| parse_i32(s, "gap"))
                        .collect::<Result<Vec<_>, _>>()?;
                    match nums.len() {
                        1 => {
                            gt = nums[0];
                            gr = nums[0];
                            gb = nums[0];
                            gl = nums[0];
                        }
                        2 => {
                            gt = nums[0];
                            gb = nums[0];
                            gr = nums[1];
                            gl = nums[1];
                        }
                        4 => {
                            gt = nums[0];
                            gr = nums[1];
                            gb = nums[2];
                            gl = nums[3];
                        }
                        _ => return Err("align() gap accepts 1, 2 (v,h), or 4 (t,r,b,l) values".into()),
                    }
                }
                if let Some(v) = step.named.get("gap_top").or_else(|| step.named.get("top")) {
                    gt = parse_i32(v, "gap_top")?;
                }
                if let Some(v) = step.named.get("gap_right").or_else(|| step.named.get("right")) {
                    gr = parse_i32(v, "gap_right")?;
                }
                if let Some(v) = step.named.get("gap_bottom").or_else(|| step.named.get("bottom")) {
                    gb = parse_i32(v, "gap_bottom")?;
                }
                if let Some(v) = step.named.get("gap_left").or_else(|| step.named.get("left")) {
                    gl = parse_i32(v, "gap_left")?;
                }

                let is_drawable = |op: &str| matches!(op, "text" | "shape" | "rect" | "overlay");
                let id_spec = step.named.get("id").or_else(|| step.named.get("ids")).map(|s| s.trim());
                let target_indices: Vec<usize> = match id_spec {
                    Some("all") | Some("*") => active_doc
                        .layers
                        .iter()
                        .enumerate()
                        .filter(|(_, l)| is_drawable(&l.op))
                        .map(|(i, _)| i)
                        .collect(),
                    Some(list) => {
                        let mut idxs = Vec::new();
                        for want in list.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let mut found_any = false;
                            for (i, l) in active_doc.layers.iter().enumerate() {
                                if l.id == want || (is_drawable(&l.op) && l.group.as_deref() == Some(want)) {
                                    if !idxs.contains(&i) {
                                        idxs.push(i);
                                    }
                                    found_any = true;
                                }
                            }
                            if !found_any {
                                return Err(format!("Layer or group '{want}' not found in document"));
                            }
                        }
                        idxs
                    }
                    None => {
                        let idx = active_doc
                            .layers
                            .iter()
                            .rposition(|l| is_drawable(&l.op))
                            .ok_or_else(|| "No alignable layer found in document".to_string())?;
                        vec![idx]
                    }
                };

                // Measure and compute new coordinates for all target layers in parallel before replaying once.
                let mut updates: Vec<(usize, String)> = Vec::with_capacity(target_indices.len());
                for idx in target_indices {
                    let layer = &active_doc.layers[idx];
                    let mut parsed = parse_step(&layer.raw)?;
                    let (lw, lh) = measure_layer_size(ws, &mut active_doc, &parsed)?;
                    let cur_x = parsed
                        .named
                        .get("x")
                        .and_then(|v| v.parse::<i32>().ok())
                        .unwrap_or(0);
                    let cur_y = parsed
                        .named
                        .get("y")
                        .and_then(|v| v.parse::<i32>().ok())
                        .unwrap_or(0);

                    let new_x = match h_align.as_deref() {
                        Some("left") => gl,
                        Some("center") | Some("middle") => (cw as i32 - lw as i32) / 2 + gl - gr,
                        Some("right") => cw as i32 - lw as i32 - gr,
                        Some(other) => return Err(format!("align() unknown horizontal alignment '{other}'")),
                        None => cur_x + gl - gr,
                    };
                    let new_y = match v_align.as_deref() {
                        Some("top") => gt,
                        Some("center") | Some("middle") => (ch as i32 - lh as i32) / 2 + gt - gb,
                        Some("bottom") => ch as i32 - lh as i32 - gb,
                        Some(other) => return Err(format!("align() unknown vertical alignment '{other}'")),
                        None => cur_y + gt - gb,
                    };

                    let stored_x = if parsed.name == "text" {
                        match parsed
                            .named
                            .get("align")
                            .map(|s| s.to_ascii_lowercase())
                            .as_deref()
                        {
                            Some("center") | Some("middle") => new_x + (lw as i32) / 2,
                            Some("right") => new_x + (lw as i32),
                            _ => new_x,
                        }
                    } else {
                        new_x
                    };

                    parsed.named.remove("pos");
                    parsed.named.insert("x".to_string(), stored_x.to_string());
                    parsed.named.insert("y".to_string(), new_y.to_string());
                    updates.push((idx, format_parsed_step(&parsed.name, &parsed.positional, &parsed.named)));
                }

                for (idx, raw_new) in updates {
                    active_doc.layers[idx].raw = raw_new;
                }
                current = Some(replay_doc(ws, &mut active_doc)?);
            }
            "toggle_layer" => {
                let target_id = get_arg(&step, "id", 0)
                    .ok_or_else(|| "toggle_layer() requires layer id".to_string())?;
                let vis_override = get_arg(&step, "visible", 1).map(|v| v != "false" && v != "0");
                let mut matched = 0usize;
                for layer in active_doc.layers.iter_mut() {
                    if matches_layer_target(layer, target_id) {
                        layer.visible = vis_override.unwrap_or(!layer.visible);
                        matched += 1;
                    }
                }
                if matched == 0 {
                    return Err(format!("Layer or group '{target_id}' not found in document"));
                }
                current = Some(replay_doc(ws, &mut active_doc)?);
            }
            "duplicate_layer" => {
                let target_id = get_arg(&step, "id", 0)
                    .ok_or_else(|| "duplicate_layer() requires layer id".to_string())?;
                let idx = active_doc
                    .layers
                    .iter()
                    .position(|l| l.id == target_id)
                    .ok_or_else(|| format!("Layer '{target_id}' not found in document"))?;
                let mut dup = active_doc.layers[idx].clone();
                dup.id = get_arg(&step, "new_id", 1)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| active_doc.next_layer_id());
                active_doc.layers.insert(idx + 1, dup);
                current = Some(replay_doc(ws, &mut active_doc)?);
            }
            "use" => {
                let id = get_arg(&step, "id", 0)
                    .ok_or_else(|| "use() requires an image id".to_string())?;
                bind_workspace_image(
                    ws,
                    id,
                    &mut current,
                    &mut current_id,
                    &mut used_ws_id,
                    &mut active_doc,
                )?;
            }
            "save" => {
                let img = current.as_ref().ok_or("No active image for save()")?;
                let id = get_arg(&step, "id", 0).map(|s| s.to_string());
                let saved_id = ws.insert_image(id, img.clone());
                let (w, h) = img.dimensions();
                active_doc.width = w;
                active_doc.height = h;
                ws.docs.insert(saved_id.clone(), active_doc.clone());
                current_id = Some(saved_id);
            }
            "export" => {
                let close = step
                    .named
                    .get("close")
                    .map(|v| v == "true" || v == "1")
                    .unwrap_or(false);
                let path_opt = get_arg(&step, "path", 0);
                if path_opt.is_none() && !close {
                    return Err("export() requires output file path or close=true".to_string());
                }
                if let Some(path) = path_opt {
                    let img = current.as_ref().ok_or("No active image for export()")?;
                    let quality = step
                        .named
                        .get("quality")
                        .map(|v| parse_u32(v, "quality"))
                        .transpose()?
                        .map(|q| q.clamp(1, 100) as u8);
                    let max_kb = step
                        .named
                        .get("max_kb")
                        .map(|v| parse_u32(v, "max_kb"))
                        .transpose()?;
                    let dpi_arg = step
                        .named
                        .get("dpi")
                        .map(|v| parse_f32(v, "dpi"))
                        .transpose()?
                        .map(|d| d.clamp(1.0, 10000.0));
                    if let Some(d) = dpi_arg {
                        active_doc.dpi = Some(d);
                    }
                    let eff_dpi = dpi_arg.or(active_doc.dpi);
                    let lower = path.to_lowercase();
                    if lower.ends_with(".dck") {
                        let (psd_layers, comp) = render_psd_layers(ws, &mut active_doc)?;
                        let (w, h) = comp.dimensions();
                        active_doc.width = w;
                        active_doc.height = h;
                        active_doc.save_with_psd_layers(path, &psd_layers, &comp)?;
                    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
                        let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
                        if let Some(target_kb) = max_kb {
                            let target_bytes = (target_kb as usize) * 1024;
                            let (mut lo, mut hi) = (10u8, quality.unwrap_or(95));
                            let mut best_buf = Vec::new();
                            while lo <= hi {
                                let mid = (lo + hi) / 2;
                                let mut buf = Vec::new();
                                JpegEncoder::new_with_quality(&mut buf, mid)
                                    .encode_image(&rgb)
                                    .map_err(|e| format!("JPEG encode error: {e}"))?;
                                if let Some(d) = eff_dpi {
                                    buf = set_jpeg_dpi(buf, d);
                                }
                                if buf.len() <= target_bytes || mid == lo {
                                    best_buf = buf;
                                    if lo == hi {
                                        break;
                                    }
                                    lo = mid + 1;
                                } else {
                                    hi = mid.saturating_sub(1);
                                }
                            }
                            std::fs::write(path, best_buf)
                                .map_err(|e| format!("Failed to export '{path}': {e}"))?;
                        } else {
                            let mut buf = Vec::new();
                            if let Some(q) = quality {
                                JpegEncoder::new_with_quality(&mut buf, q)
                                    .encode_image(&rgb)
                                    .map_err(|e| format!("JPEG encode error: {e}"))?;
                            } else {
                                JpegEncoder::new(&mut buf)
                                    .encode_image(&rgb)
                                    .map_err(|e| format!("JPEG encode error: {e}"))?;
                            }
                            if let Some(d) = eff_dpi {
                                buf = set_jpeg_dpi(buf, d);
                            }
                            std::fs::write(path, buf)
                                .map_err(|e| format!("Failed to export '{path}': {e}"))?;
                        }
                    } else {
                        save_image_with_dpi(img, path, eff_dpi)?;
                    }
                    exported_to = Some(path.to_string());
                    exported_files.push(path.to_string());
                }
                if close {
                    close_after = true;
                }
            }
            _ => {
                let replacing_html = step.name == "html"
                    && step
                        .named
                        .get("id")
                        .map(|id| active_doc.layers.iter().any(|l| l.id == *id && l.op == "html"))
                        .unwrap_or(false);
                apply_single_step(
                    ws,
                    &mut current,
                    &mut active_doc,
                    &step,
                    &raw,
                    true,
                    &mut used_ws_id,
                )?;
                if replacing_html {
                    current = Some(replay_doc(ws, &mut active_doc)?);
                }
            }
        }
    }

    let final_img = current.ok_or("Pipeline produced no image")?;
    let (width, height) = final_img.dimensions();
    let image_id = if close_after {
        if let Some(ref cid) = current_id {
            ws.close_image(cid);
        }
        if let Some(ref uid) = used_ws_id {
            ws.close_image(uid);
        }
        String::new()
    } else {
        active_doc.width = width;
        active_doc.height = height;
        let id = ws.insert_image(current_id, final_img);
        ws.docs.insert(id.clone(), active_doc);
        id
    };

    warnings.extend(take_font_warnings());

    Ok(PipeResult {
        image_id,
        width,
        height,
        steps_executed,
        elapsed_ms: start.elapsed().as_millis(),
        exported_to,
        exported_files,
        closed: close_after,
        warnings,
    })
}

fn encode_rgba_png(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("PNG encode error: {e}"))?;
    Ok(buf.into_inner())
}

fn load_asset_or_file(path: &str, doc: &mut DckDocument) -> Result<RgbaImage, String> {
    if let Some(bytes) = doc.assets.get(path) {
        return image::load_from_memory(bytes)
            .map(|d| d.to_rgba8())
            .map_err(|e| format!("Failed to decode embedded asset '{path}': {e}"));
    }
    let img = open_rgba_oriented(path)?;
    if let Ok(png) = encode_rgba_png(&img) {
        doc.assets.insert(path.to_string(), png);
    }
    Ok(img)
}

fn crop_tight_rgba(img: &RgbaImage) -> (i32, i32, u32, u32, Vec<u8>) {
    let (w, h) = img.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y)[3] > 0 {
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x + 1 > max_x {
                    max_x = x + 1;
                }
                if y + 1 > max_y {
                    max_y = y + 1;
                }
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return (0, 0, 0, 0, Vec::new());
    }
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    let mut rgba = Vec::with_capacity((bw * bh * 4) as usize);
    for y in min_y..max_y {
        for x in min_x..max_x {
            let mut px = img.get_pixel(x, y).0;
            let a = px[3];
            if a > 0 && a < 255 {
                let inv = 255.0 / (a as f32);
                px[0] = (px[0] as f32 * inv).round().clamp(0.0, 255.0) as u8;
                px[1] = (px[1] as f32 * inv).round().clamp(0.0, 255.0) as u8;
                px[2] = (px[2] as f32 * inv).round().clamp(0.0, 255.0) as u8;
            }
            rgba.extend_from_slice(&px);
        }
    }
    (min_x as i32, min_y as i32, bw, bh, rgba)
}

/// Replay a DckDocument while capturing each layer's rasterized pixels for PSD export.
pub fn render_psd_layers(
    ws: &mut Workspace,
    doc: &mut DckDocument,
) -> Result<(Vec<PsdLayer>, RgbaImage), String> {
    let mut composite: Option<RgbaImage> = None;
    let mut psd_layers: Vec<PsdLayer> = Vec::new();
    let mut psd_groups: Vec<Option<String>> = Vec::new();
    let layers = doc.layers.clone();

    for layer in &layers {
        let mut step = parse_step(&layer.raw)?;
        let is_base = matches!(step.name.as_str(), "canvas" | "load" | "collage" | "split_compare");
        let is_additive = matches!(step.name.as_str(), "rect" | "shape" | "text" | "overlay" | "qr" | "html");

        if step.name == "html" {
            let (cw, ch) = composite
                .as_ref()
                .ok_or_else(|| format!("No active canvas for layer '{}'", layer.id))?
                .dimensions();
            let html_src = resolve_html_source(&step, doc, &layer.id)?;
            let base_grp = layer.group.as_deref();
            let rendered = render_html(&html_src, cw, ch, &layer.id, base_grp)?;
            for hl in rendered.layers {
                let (bw, bh) = hl.image.dimensions();
                psd_layers.push(PsdLayer {
                    name: hl.id,
                    left: hl.left,
                    top: hl.top,
                    width: bw,
                    height: bh,
                    rgba: hl.image.into_raw(),
                    opacity: hl.opacity,
                    blend_key: *b"norm",
                    visible: layer.visible && hl.visible,
                    stroke: None,
                    shadow: None,
                    glow: None,
                    text: None,
                    folder_type: None,
                });
                psd_groups.push(hl.group);
            }
            if layer.visible {
                if let Some(ref mut comp) = composite {
                    for y in 0..ch {
                        for x in 0..cw {
                            let p = *rendered.composite.get_pixel(x, y);
                            if p[3] > 0 {
                                crate::engine::geom::blend_px(comp, x as i32, y as i32, p, 1.0);
                            }
                        }
                    }
                }
            }
            continue;
        }

        if is_base {
            if layer.visible {
                let mut no_hint = None;
                apply_single_step(ws, &mut composite, doc, &step, &layer.raw, false, &mut no_hint)?;
                if let Some(ref comp) = composite {
                    let (w, h) = comp.dimensions();
                    let l = PsdLayer {
                        name: layer.id.clone(),
                        left: 0,
                        top: 0,
                        width: w,
                        height: h,
                        rgba: comp.as_raw().clone(),
                        opacity: 255,
                        blend_key: *b"norm",
                        visible: true,
                        stroke: None,
                        shadow: None,
                        glow: None,
                        text: None,
                        folder_type: None,
                    };
                    if psd_layers.is_empty() {
                        psd_layers.push(l);
                        psd_groups.push(layer.group.clone());
                    } else {
                        psd_layers[0] = l;
                        psd_groups[0] = layer.group.clone();
                    }
                }
            } else {
                let mut temp: Option<RgbaImage> = None;
                let mut no_hint = None;
                apply_single_step(ws, &mut temp, doc, &step, &layer.raw, false, &mut no_hint)?;
                if let Some(ref t) = temp {
                    let (w, h) = t.dimensions();
                    psd_layers.push(PsdLayer {
                        name: layer.id.clone(),
                        left: 0,
                        top: 0,
                        width: w,
                        height: h,
                        rgba: t.as_raw().clone(),
                        opacity: 255,
                        blend_key: *b"norm",
                        visible: false,
                        stroke: None,
                        shadow: None,
                        glow: None,
                        text: None,
                        folder_type: None,
                    });
                    psd_groups.push(layer.group.clone());
                }
            }
        } else if is_additive {
            let (cw, ch) = composite
                .as_ref()
                .ok_or_else(|| format!("No active canvas for layer '{}'", layer.id))?
                .dimensions();

            if step.named.get("pos").map(|s| s == "quiet_zone").unwrap_or(false) {
                if let Some(ref comp) = composite {
                    let qz = analyze_rgba("tmp".to_string(), comp, None).quiet_zone;
                    step.named.insert("pos".to_string(), qz);
                }
            }

            let mut psd_opacity = 255u8;
            let mut psd_blend = *b"norm";
            let mut psd_stroke: Option<([u8; 4], f32)> = None;
            let mut layer_step = step.clone();
            if step.name == "overlay" && !step.named.contains_key("mask") {
                if let Some(op_s) = step.named.get("opacity") {
                    if let Ok(op_f) = parse_f32(op_s, "opacity") {
                        psd_opacity = (op_f.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                    layer_step.named.insert("opacity".to_string(), "1.0".to_string());
                }
                if let Some(bl_s) = step.named.get("blend") {
                    if let Ok(bm) = BlendMode::parse(bl_s) {
                        psd_blend = bm.to_psd_key();
                    }
                    layer_step.named.insert("blend".to_string(), "normal".to_string());
                }
                if let (Some(sc_s), Some(sw_s)) =
                    (step.named.get("stroke_color"), step.named.get("stroke_w"))
                {
                    if let (Ok(sc), Ok(sw)) = (parse_hex_color(sc_s), parse_f32(sw_s, "stroke_w")) {
                        if sw > 0.0 {
                            psd_stroke = Some((sc.0, sw));
                            layer_step.named.remove("stroke_color");
                            layer_step.named.remove("stroke_w");
                        }
                    }
                }
            } else if matches!(step.name.as_str(), "rect" | "shape" | "text") {
                let is_ring = step.name == "shape"
                    && get_arg(&step, "type", 0)
                        .or_else(|| step.named.get("kind").map(|s| s.as_str()))
                        .map_or(false, |k| {
                            k.eq_ignore_ascii_case("ring") || k.eq_ignore_ascii_case("donut")
                        });
                if !is_ring {
                    if let (Some(sc_s), Some(sw_s)) =
                        (step.named.get("stroke_color"), step.named.get("stroke_w"))
                    {
                        if let (Ok(sc), Ok(sw)) = (parse_hex_color(sc_s), parse_f32(sw_s, "stroke_w"))
                        {
                            if sw > 0.0 {
                                psd_stroke = Some((sc.0, sw));
                                layer_step.named.remove("stroke_color");
                                layer_step.named.remove("stroke_w");
                            }
                        }
                    }
                }
                if (psd_stroke.is_none() || matches!(step.name.as_str(), "rect" | "shape"))
                    && !step.named.contains_key("bg_color")
                {
                    if let Some(col_s) = step.named.get("color") {
                        if let Ok(c) = parse_hex_color(col_s) {
                            if c[3] < 255 {
                                psd_opacity = c[3];
                                layer_step.named.insert(
                                    "color".to_string(),
                                    format!("#{:02X}{:02X}{:02X}FF", c[0], c[1], c[2]),
                                );
                            }
                        }
                    }
                }
            }

            let mut layer_buf = Some(RgbaImage::new(cw, ch));
            let mut no_hint = None;
            apply_single_step(ws, &mut layer_buf, doc, &layer_step, &layer.raw, false, &mut no_hint)?;
            if let Some(ref lb) = layer_buf {
                let (left, top, bw, bh, rgba) = crop_tight_rgba(lb);
                let psd_text = if step.name == "text" && !step.named.contains_key("bg_color") {
                    let raw_content = get_arg(&step, "text", 0)
                        .or_else(|| step.named.get("content").map(|s| s.as_str()))
                        .unwrap_or("");
                    let content = raw_content.replace("\\n", "\n");
                    if !content.is_empty() && !content.contains("[/]") && bw > 0 && bh > 0 {
                        let size_px = step
                            .named
                            .get("size")
                            .and_then(|v| parse_f32(v, "size").ok())
                            .unwrap_or(36.0)
                            .max(1.0);
                        let dpi = doc.dpi.unwrap_or(72.0).max(1.0) as f64;
                        let size_pt = (size_px as f64) * 72.0 / dpi;
                        let color = step
                            .named
                            .get("color")
                            .and_then(|s| parse_hex_color(s).ok())
                            .map(|c| [c[0], c[1], c[2], if psd_opacity < 255 { 255 } else { c[3] }])
                            .unwrap_or([255, 255, 255, 255]);
                        let align_str = step.named.get("align").map(|s| s.as_str()).unwrap_or(
                            if step.named.contains_key("pos") { "center" } else { "left" }
                        );
                        let justification = match align_str {
                            "right" => 1u8,
                            "center" => 2u8,
                            _ => 0u8,
                        };
                        let tracking_px = step
                            .named
                            .get("tracking")
                            .or_else(|| step.named.get("letter_spacing"))
                            .and_then(|v| parse_f32(v, "tracking").ok())
                            .unwrap_or(0.0);
                        let tracking = ((tracking_px / size_px) * 1000.0).round() as i32;
                        let leading_px = step
                            .named
                            .get("leading")
                            .or_else(|| step.named.get("line_spacing"))
                            .and_then(|v| parse_f32(v, "leading").ok())
                            .unwrap_or(0.0);
                        let leading_pt = if leading_px > 0.0 {
                            (leading_px as f64) * 72.0 / dpi
                        } else {
                            0.0
                        };
                        let is_rtl = match step.named.get("dir").map(|s| s.as_str()) {
                            Some("rtl") => true,
                            Some("ltr") => false,
                            _ => content.chars().any(|c| {
                                matches!(c as u32, 0x0600..=0x06FF | 0x0750..=0x077F | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF)
                            }),
                        };
                        let font_hint = step.named.get("font").map(|s| s.as_str());
                        let (font_ps_name, font_type) = resolve_font_postscript_name(font_hint)
                            .unwrap_or_else(|| ("ArialMT".to_string(), 1));
                        let tx = match justification {
                            1 => (left as f64) + (bw as f64),
                            2 => (left as f64) + (bw as f64) * 0.5,
                            _ => left as f64,
                        };
                        let ty = (top as f64) + (size_px as f64 * 0.80);
                        let bl = (left as f64) - tx;
                        let bt = (top as f64) - ty;
                        let br = bl + (bw as f64);
                        let bb = bt + (bh as f64);
                        Some(PsdTextData {
                            text: content,
                            font_ps_name,
                            font_type,
                            size_pt,
                            color,
                            justification,
                            tx,
                            ty,
                            bounds: [bl, bt, br, bb],
                            tracking,
                            leading_pt,
                            is_rtl,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                psd_layers.push(PsdLayer {
                    name: layer.id.clone(),
                    left,
                    top,
                    width: bw,
                    height: bh,
                    rgba,
                    opacity: psd_opacity,
                    blend_key: psd_blend,
                    visible: layer.visible,
                    stroke: psd_stroke,
                    shadow: None,
                    glow: None,
                    text: psd_text,
                    folder_type: None,
                });
                psd_groups.push(layer.group.clone());
            }

            if layer.visible {
                let mut no_hint = None;
                apply_single_step(ws, &mut composite, doc, &step, &layer.raw, false, &mut no_hint)?;
            }
        } else if layer.visible {
            if step.name == "layer_fx" && psd_layers.len() > 1 {
                if let Some(last_pl) = psd_layers.last_mut() {
                    if let Some(sc_s) = step.named.get("shadow_color") {
                        if let Ok(sc) = parse_hex_color(sc_s) {
                            let sdx = step.named.get("shadow_dx").and_then(|v| parse_i32(v, "shadow_dx").ok()).unwrap_or(6);
                            let sdy = step.named.get("shadow_dy").and_then(|v| parse_i32(v, "shadow_dy").ok()).unwrap_or(6);
                            let sblur = step.named.get("shadow_blur").and_then(|v| parse_f32(v, "shadow_blur").ok()).unwrap_or(8.0);
                            last_pl.shadow = Some(PsdShadow { color: sc.0, dx: sdx, dy: sdy, blur: sblur });
                        }
                    }
                    if let Some(gc_s) = step.named.get("glow_color") {
                        if let Ok(gc) = parse_hex_color(gc_s) {
                            let gblur = step.named.get("glow_blur").and_then(|v| parse_f32(v, "glow_blur").ok()).unwrap_or(10.0);
                            last_pl.glow = Some(PsdGlow { color: gc.0, blur: gblur });
                        }
                    }
                    if let (Some(sc_s), Some(sw_s)) = (step.named.get("stroke_color"), step.named.get("stroke_w")) {
                        if let (Ok(sc), Ok(sw)) = (parse_hex_color(sc_s), parse_f32(sw_s, "stroke_w")) {
                            if sw > 0.0 {
                                last_pl.stroke = Some((sc.0, sw));
                            }
                        }
                    }
                }
            }
            let mut no_hint = None;
            apply_single_step(ws, &mut composite, doc, &step, &layer.raw, false, &mut no_hint)?;
            if let Some(ref comp) = composite {
                if psd_layers.len() <= 1 {
                    let (w, h) = comp.dimensions();
                    let l = PsdLayer {
                        name: psd_layers
                            .first()
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| "Background".to_string()),
                        left: 0,
                        top: 0,
                        width: w,
                        height: h,
                        rgba: comp.as_raw().clone(),
                        opacity: 255,
                        blend_key: *b"norm",
                        visible: true,
                        stroke: None,
                        shadow: None,
                        glow: None,
                        text: None,
                        folder_type: None,
                    };
                    if psd_layers.is_empty() {
                        psd_layers.push(l);
                        psd_groups.push(layer.group.clone());
                    } else {
                        psd_layers[0] = l;
                        psd_groups[0] = layer.group.clone();
                    }
                }
            }
        }
    }

    let comp = composite.ok_or_else(|| "Document has no renderable layers".to_string())?;
    if psd_layers.is_empty() {
        let (w, h) = comp.dimensions();
        psd_layers.push(PsdLayer {
            name: "Background".to_string(),
            left: 0,
            top: 0,
            width: w,
            height: h,
            rgba: comp.as_raw().clone(),
            opacity: 255,
            blend_key: *b"norm",
            visible: true,
            stroke: None,
            shadow: None,
            glow: None,
            text: None,
            folder_type: None,
        });
        psd_groups.push(None);
    }

    // Wrap grouped layers in nested PSD folder dividers (supports '/' paths like "dashboard/header").
    // Bottom-to-top PSD order: </Layer group> (3) opens a folder scope, folder header (1) closes it.
    let mut final_layers: Vec<PsdLayer> = Vec::with_capacity(psd_layers.len() + 16);
    let mut stack: Vec<(String, bool)> = Vec::new(); // (folder_name, any_child_visible)
    for (pl, grp) in psd_layers.into_iter().zip(psd_groups.into_iter()) {
        let target: Vec<&str> = grp
            .as_deref()
            .map(|g| g.split('/').filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let mut common = 0usize;
        while common < stack.len() && common < target.len() && stack[common].0 == target[common] {
            common += 1;
        }
        while stack.len() > common {
            if let Some((gname, gvis)) = stack.pop() {
                if let Some(parent) = stack.last_mut() {
                    parent.1 |= gvis;
                }
                final_layers.push(PsdLayer {
                    name: gname,
                    left: 0,
                    top: 0,
                    width: 0,
                    height: 0,
                    rgba: Vec::new(),
                    opacity: 255,
                    blend_key: *b"pass",
                    visible: gvis,
                    stroke: None,
                    shadow: None,
                    glow: None,
                    text: None,
                    folder_type: Some(1),
                });
            }
        }
        for &seg in &target[common..] {
            final_layers.push(PsdLayer {
                name: "</Layer group>".to_string(),
                left: 0,
                top: 0,
                width: 0,
                height: 0,
                rgba: Vec::new(),
                opacity: 255,
                blend_key: *b"norm",
                visible: true,
                stroke: None,
                shadow: None,
                glow: None,
                text: None,
                folder_type: Some(3),
            });
            stack.push((seg.to_string(), false));
        }
        if let Some(top) = stack.last_mut() {
            top.1 |= pl.visible;
        }
        final_layers.push(pl);
    }
    while let Some((gname, gvis)) = stack.pop() {
        if let Some(parent) = stack.last_mut() {
            parent.1 |= gvis;
        }
        final_layers.push(PsdLayer {
            name: gname,
            left: 0,
            top: 0,
            width: 0,
            height: 0,
            rgba: Vec::new(),
            opacity: 255,
            blend_key: *b"pass",
            visible: gvis,
            stroke: None,
            shadow: None,
            glow: None,
            text: None,
            folder_type: Some(1),
        });
    }
    Ok((final_layers, comp))
}

fn replay_doc(ws: &mut Workspace, doc: &mut DckDocument) -> Result<RgbaImage, String> {
    let mut img: Option<RgbaImage> = None;
    let layers = doc.layers.clone();
    for layer in &layers {
        if !layer.visible {
            continue;
        }
        let step = parse_step(&layer.raw)?;
        let mut no_hint = None;
        apply_single_step(ws, &mut img, doc, &step, &layer.raw, false, &mut no_hint)?;
    }
    img.ok_or_else(|| "Document has no renderable layers".to_string())
}

fn allowed_params_for_op(op: &str) -> Option<&'static [&'static str]> {
    match op {
        "text" => Some(&[
            "text", "content", "pos", "x", "y", "size", "color", "margin", "font", "align",
            "dir", "max_w", "tracking", "letter_spacing", "leading", "line_spacing",
            "stroke_color", "stroke_w", "bg_color", "bg_pad", "bg_radius",
        ]),
        "rect" => Some(&["x", "y", "w", "h", "color", "radius"]),
        "shape" => Some(&[
            "type", "kind", "x", "y", "w", "h", "color", "stroke_color", "stroke_w", "points",
            "angle", "radius",
        ]),
        "overlay" => Some(&[
            "src", "pos", "x", "y", "w", "h", "opacity", "blend", "margin", "mask", "radius",
            "clip", "stroke_color", "stroke_w", "fade", "fade_start", "fade_end",
        ]),
        "clip" => Some(&["shape", "type", "radius"]),
        "fade" => Some(&["dir", "start", "end"]),
        "qr" => Some(&[
            "data", "text", "pos", "x", "y", "size", "w", "color", "bg", "bg_color", "margin",
            "quiet", "radius",
        ]),
        "html" => Some(&["code", "src"]),
        "collage" => Some(&["srcs", "w", "h", "cols", "gap", "pad", "radius", "bg", "color"]),
        "split_compare" => Some(&[
            "before", "after", "pos", "dir", "w", "h", "line_w", "line_color", "label_a",
            "label_b",
        ]),
        "canvas" => Some(&["w", "h", "color", "color_bottom", "angle", "radial", "dpi"]),
        "resize" | "smart_crop" => Some(&["w", "h"]),
        "crop" => Some(&["x", "y", "w", "h"]),
        "crop_subject" => Some(&["pad", "mask"]),
        "scale_subject" => Some(&["scale", "pos", "mask", "fill"]),
        "replace_bg" => Some(&["color", "color_bottom", "tol"]),
        "remove_bg" => Some(&["threshold", "mask"]),
        "blur_bg" => Some(&["sigma", "mask"]),
        "adjust" => Some(&[
            "brightness", "b", "contrast", "c", "saturation", "sat", "exposure", "exp", "warmth",
            "vibrance", "hue", "lightness", "shadows", "highlights", "gamma", "black", "white",
            "tint", "mask", "invert_mask",
        ]),
        "auto_color" => Some(&["mode"]),
        "replace_color" => Some(&["from", "to", "tol", "mask", "invert_mask"]),
        "lut" => Some(&["path", "strength"]),
        "fx" => Some(&["type", "kind", "amount", "angle", "color_a", "color_b", "mask", "invert_mask"]),
        "transform" => Some(&["skew_x", "skew_y", "perspective"]),
        "pad" => Some(&["top", "right", "bottom", "left", "color"]),
        "trim" => Some(&["tol"]),
        "inpaint" => Some(&["x", "y", "w", "h", "box", "mask", "fill", "precision"]),
        "mask_op" => Some(&["mask", "op", "radius"]),
        "defringe" => Some(&["radius", "thresh"]),
        "layer_fx" => Some(&[
            "shadow_dx", "shadow_dy", "shadow_blur", "shadow_color", "glow_blur", "glow_color",
            "stroke_w", "stroke_color",
        ]),
        "watermark" => Some(&["text", "size", "color", "angle", "spacing", "font"]),
        "blur" => Some(&["sigma", "mask", "invert_mask"]),
        "sharpen" => Some(&["amount", "mask", "invert_mask"]),
        "vignette" => Some(&["strength"]),
        "rotate" => Some(&["deg"]),
        "flip" => Some(&["dir"]),
        "load" => Some(&["path"]),
        "grayscale" => Some(&["mask", "invert_mask"]),
        _ => None,
    }
}

fn merge_step_args(
    existing_raw: &str,
    update: &ParsedStep,
) -> Result<(String, Vec<String>), String> {
    let orig = parse_step(existing_raw)?;
    let mut pos = orig.positional.clone();
    let mut named = orig.named.clone();
    let mut warnings = Vec::new();
    let mut applied = 0usize;
    let allowed = allowed_params_for_op(&orig.name);

    // Update primary positional arg if provided as 2nd positional arg
    if let Some(new_val) = update.positional.get(1) {
        if pos.is_empty() {
            pos.push(new_val.clone());
        } else {
            pos[0] = new_val.clone();
        }
        applied += 1;
    }

    for (k, v) in &update.named {
        if k == "id" {
            continue;
        }
        if let Some(valid_keys) = allowed {
            if !valid_keys.contains(&k.as_str()) {
                warnings.push(format!("ignored '{k}' on '{}' layer", orig.name));
                continue;
            }
        }
        named.insert(k.clone(), v.clone());
        applied += 1;
    }

    if applied == 0 && !warnings.is_empty() {
        return Err(format!(
            "No valid parameters for '{}' layer ({})",
            orig.name,
            warnings.join("; ")
        ));
    }

    Ok((format_parsed_step(&orig.name, &pos, &named), warnings))
}

fn format_parsed_step(name: &str, pos: &[String], named: &HashMap<String, String>) -> String {
    let mut args = Vec::new();
    for p in pos {
        args.push(format!("\"{}\"", p.replace('"', "\\\"")));
    }
    for (k, v) in named {
        if v.contains(' ')
            || v.contains(',')
            || v.contains('|')
            || k == "text"
            || k == "content"
            || k == "font"
            || k == "pos"
            || k == "src"
            || k == "path"
        {
            args.push(format!("{k}=\"{}\"", v.replace('"', "\\\"")));
        } else {
            args.push(format!("{k}={v}"));
        }
    }
    format!("{name}({})", args.join(", "))
}

fn measure_layer_size(
    ws: &Workspace,
    doc: &mut DckDocument,
    step: &ParsedStep,
) -> Result<(u32, u32), String> {
    match step.name.as_str() {
        "rect" => {
            let w = step
                .named
                .get("w")
                .or_else(|| step.positional.get(2))
                .map(|v| parse_u32(v, "w"))
                .transpose()?
                .unwrap_or(100);
            let h = step
                .named
                .get("h")
                .or_else(|| step.positional.get(3))
                .map(|v| parse_u32(v, "h"))
                .transpose()?
                .unwrap_or(100);
            Ok((w, h))
        }
        "shape" => {
            let w = step
                .named
                .get("w")
                .or_else(|| step.positional.get(3))
                .map(|v| parse_u32(v, "w"))
                .transpose()?
                .unwrap_or(100);
            let h = step
                .named
                .get("h")
                .or_else(|| step.positional.get(4))
                .map(|v| parse_u32(v, "h"))
                .transpose()?
                .unwrap_or(w);
            Ok((w, h))
        }
        "overlay" => {
            let w_opt = step.named.get("w").map(|v| parse_u32(v, "w")).transpose()?;
            let h_opt = step.named.get("h").map(|v| parse_u32(v, "h")).transpose()?;
            if let (Some(w), Some(h)) = (w_opt, h_opt) {
                return Ok((w, h));
            }
            let src_ref = get_arg(step, "src", 0).unwrap_or("");
            let src_img = if let Ok(existing) = ws.get_image(src_ref) {
                existing.clone()
            } else {
                load_asset_or_file(src_ref, doc)?
            };
            let (sw, sh) = src_img.dimensions();
            Ok((w_opt.unwrap_or(sw), h_opt.unwrap_or(sh)))
        }
        "text" => {
            let content = get_arg(step, "content", 0)
                .or_else(|| step.named.get("text").map(|s| s.as_str()))
                .unwrap_or("");
            let size = step
                .named
                .get("size")
                .map(|v| parse_f32(v, "size"))
                .transpose()?
                .unwrap_or(36.0);
            let font_path = step.named.get("font").map(|s| s.as_str());
            let dir = match step.named.get("dir").map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("rtl") => TextDir::Rtl,
                Some("ltr") => TextDir::Ltr,
                _ => TextDir::Auto,
            };
            let max_w = step.named.get("max_w").map(|v| parse_u32(v, "max_w")).transpose()?;
            let tracking = step
                .named
                .get("tracking")
                .map(|v| parse_f32(v, "tracking"))
                .transpose()?
                .unwrap_or(0.0);
            let leading = step
                .named
                .get("leading")
                .or_else(|| step.named.get("line_spacing"))
                .map(|v| parse_f32(v, "leading"))
                .transpose()?
                .unwrap_or(0.0);
            let opts = TextOptions {
                size,
                color: Rgba([255, 255, 255, 255]),
                font_path,
                align: TextAlign::Left,
                dir,
                max_w,
                tracking,
                leading,
                stroke_color: None,
                stroke_w: 0.0,
            };
            measure_text_opts(content, &opts)
        }
        other => Err(format!("align() cannot measure '{}' layer", other)),
    }
}

fn resolve_subject_mask(
    ws: &mut Workspace,
    img: &RgbaImage,
    mask_arg: Option<&String>,
    ws_subject_hint: Option<&str>,
) -> Result<image::GrayImage, String> {
    if let Some(mid) = mask_arg {
        let lower = mid.trim().to_ascii_lowercase();
        if lower != "subject" && lower != "auto" {
            return Ok(ws.get_mask(mid)?.clone());
        }
    }
    if let Some(uid) = ws_subject_hint {
        if let Some(mask) = ws
            .subject_masks
            .get(uid)
            .and_then(|mid| ws.masks.get(mid))
            .filter(|m| m.dimensions() == img.dimensions())
        {
            return Ok(mask.clone());
        }
    }
    let seg = segment_subject(img)?;
    let m = seg.mask.clone();
    let mid = ws.insert_mask(None, seg.mask);
    if let Some(uid) = ws_subject_hint {
        ws.subject_masks.insert(uid.to_string(), mid);
    }
    Ok(m)
}

fn maybe_blend_with_mask(
    ws: &mut Workspace,
    step: &ParsedStep,
    orig: &RgbaImage,
    edited: &mut RgbaImage,
    ws_subject_hint: Option<&str>,
) -> Result<(), String> {
    let Some(mask_arg) = step.named.get("mask") else {
        return Ok(());
    };
    let mask = resolve_subject_mask(ws, orig, Some(mask_arg), ws_subject_hint)?;
    let invert = step
        .named
        .get("invert_mask")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
        .unwrap_or(false);
    blend_masked_rgba(orig, edited, &mask, invert);
    Ok(())
}

fn apply_single_step(
    ws: &mut Workspace,
    current: &mut Option<RgbaImage>,
    active_doc: &mut DckDocument,
    step: &ParsedStep,
    raw: &str,
    record_layer: bool,
    ws_subject_hint: &mut Option<String>,
) -> Result<(), String> {
    match step.name.as_str() {
            "load" => {
                *ws_subject_hint = None;
                let path = get_arg(&step, "path", 0)
                    .ok_or_else(|| "load() requires a file path".to_string())?;
                let img = load_asset_or_file(path, active_doc)?;
                *current = Some(img);
            }
            "canvas" => {
                let w = parse_u32(
                    get_arg(&step, "w", 0).ok_or("canvas() requires w")?,
                    "w",
                )?;
                let h = parse_u32(
                    get_arg(&step, "h", 1).ok_or("canvas() requires h")?,
                    "h",
                )?;
                if let Some(d_str) = step.named.get("dpi") {
                    let d = parse_f32(d_str, "dpi")?.clamp(1.0, 10000.0);
                    active_doc.dpi = Some(d);
                }
                let color = if let Some(c) = get_arg(&step, "color", 2) {
                    parse_hex_color(c)?
                } else {
                    Rgba([0, 0, 0, 0])
                };
                if let Some(cb) = get_arg(&step, "color_bottom", 3) {
                    let bottom = parse_hex_color(cb)?;
                    let angle = step
                        .named
                        .get("angle")
                        .map(|v| parse_f32(v, "angle"))
                        .transpose()?
                        .unwrap_or(180.0);
                    let radial = step
                        .named
                        .get("radial")
                        .map(|v| v == "true" || v == "1")
                        .unwrap_or(false);
                    *current = Some(make_gradient_canvas_ext(w, h, color, bottom, angle, radial));
                } else {
                    *current = Some(RgbaImage::from_pixel(w, h, color));
                }
            }
            "resize" => {
                let img = current.as_ref().ok_or("No active image for resize()")?;
                let w = parse_u32(
                    get_arg(&step, "w", 0).ok_or("resize() requires w")?,
                    "w",
                )?;
                let h = parse_u32(
                    get_arg(&step, "h", 1).ok_or("resize() requires h")?,
                    "h",
                )?;
                *current = Some(imageops::resize(img, w, h, FilterType::Lanczos3));
            }
            "crop" => {
                let img = current.as_ref().ok_or("No active image for crop()")?;
                let x = parse_u32(get_arg(&step, "x", 0).ok_or("crop() requires x")?, "x")?;
                let y = parse_u32(get_arg(&step, "y", 1).ok_or("crop() requires y")?, "y")?;
                let w = parse_u32(get_arg(&step, "w", 2).ok_or("crop() requires w")?, "w")?;
                let h = parse_u32(get_arg(&step, "h", 3).ok_or("crop() requires h")?, "h")?;
                let (iw, ih) = img.dimensions();
                if x + w > iw || y + h > ih {
                    return Err(format!(
                        "crop({x},{y},{w},{h}) exceeds image bounds ({iw}x{ih})"
                    ));
                }
                *current = Some(imageops::crop_imm(img, x, y, w, h).to_image());
            }
            "smart_crop" => {
                let img = current.as_ref().ok_or("No active image for smart_crop()")?;
                let w = parse_u32(
                    get_arg(&step, "w", 0).ok_or("smart_crop() requires w")?,
                    "w",
                )?;
                let h = parse_u32(
                    get_arg(&step, "h", 1).ok_or("smart_crop() requires h")?,
                    "h",
                )?;
                let seg = segment_subject(img)?;
                let focus = if seg.bbox[2] > 0 && seg.bbox[3] > 0 {
                    Some((
                        seg.bbox[0] + seg.bbox[2] / 2,
                        seg.bbox[1] + seg.bbox[3] / 2,
                    ))
                } else {
                    None
                };
                *current = Some(smart_crop(img, w, h, focus));
            }
            "rotate" => {
                let img = current.as_ref().ok_or("No active image for rotate()")?;
                let deg = parse_f32(
                    get_arg(&step, "deg", 0).ok_or("rotate() requires deg")?,
                    "deg",
                )?;
                *current = Some(rotate_any(img, deg));
            }
            "flip" => {
                let img = current.as_ref().ok_or("No active image for flip()")?;
                let dir = get_arg(&step, "dir", 0).unwrap_or("h").to_lowercase();
                *current = Some(match dir.as_str() {
                    "h" | "horizontal" => imageops::flip_horizontal(img),
                    "v" | "vertical" => imageops::flip_vertical(img),
                    _ => return Err(format!("flip() expects 'h' or 'v', got '{dir}'")),
                });
            }
            "adjust" => {
                let img = current.as_mut().ok_or("No active image for adjust()")?;
                let mut p = AdjustParams::default();
                p.brightness = step
                    .named
                    .get("brightness")
                    .or_else(|| step.named.get("b"))
                    .map(|v| parse_f32(v, "brightness"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.contrast = step
                    .named
                    .get("contrast")
                    .or_else(|| step.named.get("c"))
                    .map(|v| parse_f32(v, "contrast"))
                    .transpose()?
                    .unwrap_or(1.0);
                p.saturation = step
                    .named
                    .get("saturation")
                    .or_else(|| step.named.get("sat"))
                    .map(|v| parse_f32(v, "saturation"))
                    .transpose()?
                    .unwrap_or(1.0);
                p.exposure = step
                    .named
                    .get("exposure")
                    .or_else(|| step.named.get("exp"))
                    .map(|v| parse_f32(v, "exposure"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.warmth = step
                    .named
                    .get("warmth")
                    .map(|v| parse_f32(v, "warmth"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.vibrance = step
                    .named
                    .get("vibrance")
                    .map(|v| parse_f32(v, "vibrance"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.hue = step
                    .named
                    .get("hue")
                    .map(|v| parse_f32(v, "hue"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.lightness = step
                    .named
                    .get("lightness")
                    .map(|v| parse_f32(v, "lightness"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.shadows = step
                    .named
                    .get("shadows")
                    .map(|v| parse_f32(v, "shadows"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.highlights = step
                    .named
                    .get("highlights")
                    .map(|v| parse_f32(v, "highlights"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.gamma = step
                    .named
                    .get("gamma")
                    .map(|v| parse_f32(v, "gamma"))
                    .transpose()?
                    .unwrap_or(1.0);
                p.black_pt = step
                    .named
                    .get("black")
                    .map(|v| parse_f32(v, "black"))
                    .transpose()?
                    .unwrap_or(0.0);
                p.white_pt = step
                    .named
                    .get("white")
                    .map(|v| parse_f32(v, "white"))
                    .transpose()?
                    .unwrap_or(255.0);
                p.tint = step
                    .named
                    .get("tint")
                    .map(|v| parse_f32(v, "tint"))
                    .transpose()?
                    .unwrap_or(0.0);
                let orig_for_mask = step.named.contains_key("mask").then(|| img.clone());
                adjust_advanced(img, &p);
                if let Some(orig) = orig_for_mask.as_ref() {
                    maybe_blend_with_mask(ws, step, orig, img, ws_subject_hint.as_deref())?;
                }
            }
            "auto_color" => {
                let img = current.as_mut().ok_or("No active image for auto_color()")?;
                let mode = get_arg(&step, "mode", 0).unwrap_or("levels");
                auto_color(img, mode)?;
            }
            "replace_color" => {
                let img = current.as_mut().ok_or("No active image for replace_color()")?;
                let from = parse_hex_color(
                    get_arg(&step, "from", 0).ok_or("replace_color() requires from color")?,
                )?;
                let to = parse_hex_color(
                    get_arg(&step, "to", 1).ok_or("replace_color() requires to color")?,
                )?;
                let tol = get_arg(&step, "tol", 2)
                    .map(|v| parse_f32(v, "tol"))
                    .transpose()?
                    .unwrap_or(30.0);
                let orig_for_mask = step.named.contains_key("mask").then(|| img.clone());
                replace_color(img, from, to, tol);
                if let Some(orig) = orig_for_mask.as_ref() {
                    maybe_blend_with_mask(ws, step, orig, img, ws_subject_hint.as_deref())?;
                }
            }
            "lut" => {
                let img = current.as_mut().ok_or("No active image for lut()")?;
                let path = get_arg(&step, "path", 0).ok_or("lut() requires .cube file path")?;
                let strength = get_arg(&step, "strength", 1)
                    .map(|v| parse_f32(v, "strength"))
                    .transpose()?
                    .unwrap_or(1.0);
                apply_cube_lut(img, path, strength)?;
            }
            "fx" => {
                let img = current.as_ref().ok_or("No active image for fx()")?;
                let kind = get_arg(&step, "type", 0)
                    .or_else(|| step.named.get("kind").map(|s| s.as_str()))
                    .ok_or("fx() requires effect type")?;
                let amount = get_arg(&step, "amount", 1)
                    .map(|v| parse_f32(v, "amount"))
                    .transpose()?
                    .unwrap_or(1.0);
                let angle = step
                    .named
                    .get("angle")
                    .map(|v| parse_f32(v, "angle"))
                    .transpose()?
                    .unwrap_or(0.0);
                let color_a = step
                    .named
                    .get("color_a")
                    .map(|s| parse_hex_color(s))
                    .transpose()?;
                let color_b = step
                    .named
                    .get("color_b")
                    .map(|s| parse_hex_color(s))
                    .transpose()?;
                let mut out = apply_fx(img, kind, amount, angle, color_a, color_b)?;
                maybe_blend_with_mask(ws, step, img, &mut out, ws_subject_hint.as_deref())?;
                *current = Some(out);
            }
            "blur" => {
                let img = current.as_ref().ok_or("No active image for blur()")?;
                let sigma = get_arg(&step, "sigma", 0)
                    .map(|v| parse_f32(v, "sigma"))
                    .transpose()?
                    .unwrap_or(3.0);
                let mut out = imageops::blur(img, sigma.max(0.1));
                maybe_blend_with_mask(ws, step, img, &mut out, ws_subject_hint.as_deref())?;
                *current = Some(out);
            }
            "sharpen" => {
                let img = current.as_ref().ok_or("No active image for sharpen()")?;
                let amount = get_arg(&step, "amount", 0)
                    .map(|v| parse_f32(v, "amount"))
                    .transpose()?
                    .unwrap_or(1.0);
                let mut out = sharpen(img, amount);
                maybe_blend_with_mask(ws, step, img, &mut out, ws_subject_hint.as_deref())?;
                *current = Some(out);
            }
            "vignette" => {
                let img = current.as_mut().ok_or("No active image for vignette()")?;
                let strength = get_arg(&step, "strength", 0)
                    .map(|v| parse_f32(v, "strength"))
                    .transpose()?
                    .unwrap_or(0.45);
                vignette(img, strength);
            }
            "grayscale" => {
                let img = current.as_mut().ok_or("No active image for grayscale()")?;
                let orig_for_mask = step.named.contains_key("mask").then(|| img.clone());
                adjust_image(img, 0.0, 1.0, 0.0, 0.0, 0.0);
                if let Some(orig) = orig_for_mask.as_ref() {
                    maybe_blend_with_mask(ws, step, orig, img, ws_subject_hint.as_deref())?;
                }
            }
            "remove_bg" => {
                let mask = {
                    let img = current.as_ref().ok_or("No active image for remove_bg()")?;
                    resolve_subject_mask(
                        ws,
                        img,
                        step.named.get("mask"),
                        ws_subject_hint.as_deref(),
                    )?
                };
                let img = current.as_mut().ok_or("No active image for remove_bg()")?;
                let threshold = get_arg(&step, "threshold", 0)
                    .map(|v| parse_u32(v, "threshold").map(|t| t.min(255) as u8))
                    .transpose()?;
                apply_mask_alpha(img, &mask, threshold);
            }
            "crop_subject" => {
                let mask = {
                    let img = current.as_ref().ok_or("No active image for crop_subject()")?;
                    resolve_subject_mask(
                        ws,
                        img,
                        step.named.get("mask"),
                        ws_subject_hint.as_deref(),
                    )?
                };
                let img = current.as_ref().ok_or("No active image for crop_subject()")?;
                let pad = get_arg(&step, "pad", 0)
                    .map(|v| parse_u32(v, "pad"))
                    .transpose()?
                    .unwrap_or(0);
                *current = Some(crop_subject_with_mask(img, &mask, pad));
                *ws_subject_hint = None;
            }
            "scale_subject" => {
                let mask = {
                    let img = current.as_ref().ok_or("No active image for scale_subject()")?;
                    resolve_subject_mask(
                        ws,
                        img,
                        step.named.get("mask"),
                        ws_subject_hint.as_deref(),
                    )?
                };
                let img = current.as_ref().ok_or("No active image for scale_subject()")?;
                let scale = get_arg(&step, "scale", 0)
                    .map(|v| parse_f32(v, "scale"))
                    .transpose()?
                    .unwrap_or(0.75);
                let pos = step.named.get("pos").map(|s| s.as_str());
                let fill = step.named.get("fill").map(|s| s.as_str()).unwrap_or("auto");
                *current = Some(scale_subject_in_place(img, &mask, scale, pos, fill)?);
                *ws_subject_hint = None;
            }
            "replace_bg" => {
                let img = current.as_mut().ok_or("No active image for replace_bg()")?;
                let color = parse_hex_color(
                    get_arg(&step, "color", 0).ok_or("replace_bg() requires color")?,
                )?;
                let color_bottom = step
                    .named
                    .get("color_bottom")
                    .map(|c| parse_hex_color(c))
                    .transpose()?;
                let tol = step
                    .named
                    .get("tol")
                    .map(|v| parse_i32(v, "tol"))
                    .transpose()?
                    .unwrap_or(16);
                replace_background_by_border(img, color, color_bottom, tol);
            }
            "fade" => {
                let img = current.as_mut().ok_or("No active image for fade()")?;
                let dir = get_arg(&step, "dir", 0).unwrap_or("bottom");
                let start = get_arg(&step, "start", 1)
                    .map(|v| parse_f32(v, "start"))
                    .transpose()?
                    .unwrap_or(0.5);
                let end = get_arg(&step, "end", 2)
                    .map(|v| parse_f32(v, "end"))
                    .transpose()?
                    .unwrap_or(1.0);
                fade_rgba(img, dir, start, end)?;
            }
            "qr" => {
                let img = current.as_mut().ok_or("No active image for qr()")?;
                let data = get_arg(&step, "data", 0)
                    .or_else(|| step.named.get("text").map(|s| s.as_str()))
                    .ok_or("qr() requires data string")?;
                let size = step
                    .named
                    .get("size")
                    .or_else(|| step.named.get("w"))
                    .map(|v| parse_u32(v, "size"))
                    .transpose()?
                    .unwrap_or(180);
                let fg = parse_hex_color(
                    step.named.get("color").map(|s| s.as_str()).unwrap_or("#000000"),
                )?;
                let bg = parse_hex_color(
                    step.named
                        .get("bg")
                        .or_else(|| step.named.get("bg_color"))
                        .map(|s| s.as_str())
                        .unwrap_or("#FFFFFF"),
                )?;
                let margin = step
                    .named
                    .get("margin")
                    .map(|v| parse_i32(v, "margin"))
                    .transpose()?
                    .unwrap_or(24);
                let quiet = step
                    .named
                    .get("quiet")
                    .map(|v| parse_u32(v, "quiet"))
                    .transpose()?
                    .unwrap_or(2);
                let radius = step
                    .named
                    .get("radius")
                    .map(|v| parse_u32(v, "radius"))
                    .transpose()?
                    .unwrap_or(0);
                let qr_img = render_qr_rgba(data, size, fg, bg, quiet, radius)?;
                let (cw, ch) = img.dimensions();
                let (x, y) = if let Some(pos) = step.named.get("pos") {
                    resolve_anchor(pos, cw, ch, qr_img.width(), qr_img.height(), margin)
                } else if step.named.contains_key("x") || step.named.contains_key("y") {
                    let x = step
                        .named
                        .get("x")
                        .map(|v| parse_i32(v, "x"))
                        .transpose()?
                        .unwrap_or(0);
                    let y = step
                        .named
                        .get("y")
                        .map(|v| parse_i32(v, "y"))
                        .transpose()?
                        .unwrap_or(0);
                    (x, y)
                } else {
                    (
                        (cw as i32 - qr_img.width() as i32) / 2,
                        (ch as i32 - qr_img.height() as i32) / 2,
                    )
                };
                overlay_rgba_masked(img, &qr_img, x, y, 1.0, BlendMode::Normal, None);
            }
            "collage" => {
                let srcs_str = get_arg(&step, "srcs", 0).ok_or("collage() requires srcs=\"a.jpg,b.jpg,...\"")?;
                let srcs: Vec<&str> = srcs_str
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                if srcs.is_empty() {
                    return Err("collage() requires at least one source image".into());
                }
                let cols = step
                    .named
                    .get("cols")
                    .map(|v| parse_u32(v, "cols"))
                    .transpose()?
                    .unwrap_or_else(|| if srcs.len() <= 2 { srcs.len() as u32 } else { 2 })
                    .max(1);
                let rows = ((srcs.len() as u32) + cols - 1) / cols;
                let gap = step
                    .named
                    .get("gap")
                    .map(|v| parse_u32(v, "gap"))
                    .transpose()?
                    .unwrap_or(16);
                let pad = step
                    .named
                    .get("pad")
                    .map(|v| parse_u32(v, "pad"))
                    .transpose()?
                    .unwrap_or(gap);
                let radius = step
                    .named
                    .get("radius")
                    .map(|v| parse_u32(v, "radius"))
                    .transpose()?
                    .unwrap_or(12);
                let bg = parse_hex_color(
                    step.named
                        .get("bg")
                        .or_else(|| step.named.get("color"))
                        .map(|s| s.as_str())
                        .unwrap_or("#111827"),
                )?;
                let w = step
                    .named
                    .get("w")
                    .map(|v| parse_u32(v, "w"))
                    .transpose()?
                    .unwrap_or(1200)
                    .max(pad * 2 + cols * 16 + gap * (cols - 1));
                let cell_w = ((w - pad * 2 - gap * (cols - 1)) / cols).max(8);
                let h = step
                    .named
                    .get("h")
                    .map(|v| parse_u32(v, "h"))
                    .transpose()?
                    .unwrap_or(pad * 2 + rows * cell_w + gap * (rows - 1))
                    .max(pad * 2 + rows * 16 + gap * (rows - 1));
                let cell_h = ((h - pad * 2 - gap * (rows - 1)) / rows).max(8);
                let mut out = RgbaImage::from_pixel(w, h, bg);
                for (idx, src) in srcs.iter().enumerate() {
                    let src_img = load_asset_or_file(src, active_doc)?;
                    let mut cell = smart_crop(&src_img, cell_w, cell_h, None);
                    if radius > 0 {
                        clip_rgba(&mut cell, "rounded", radius);
                    }
                    let c = (idx as u32) % cols;
                    let r = (idx as u32) / cols;
                    let cx = (pad + c * (cell_w + gap)) as i32;
                    let cy = (pad + r * (cell_h + gap)) as i32;
                    overlay_rgba_masked(&mut out, &cell, cx, cy, 1.0, BlendMode::Normal, None);
                }
                *current = Some(out);
            }
            "split_compare" => {
                let before_path = get_arg(&step, "before", 0)
                    .ok_or("split_compare() requires before image path")?;
                let after_path = get_arg(&step, "after", 1)
                    .ok_or("split_compare() requires after image path")?;
                let before_img = load_asset_or_file(before_path, active_doc)?;
                let after_img = load_asset_or_file(after_path, active_doc)?;
                let w = step
                    .named
                    .get("w")
                    .map(|v| parse_u32(v, "w"))
                    .transpose()?
                    .unwrap_or_else(|| before_img.width());
                let h = step
                    .named
                    .get("h")
                    .map(|v| parse_u32(v, "h"))
                    .transpose()?
                    .unwrap_or_else(|| before_img.height());
                let b_fit = if before_img.dimensions() == (w, h) {
                    before_img
                } else {
                    smart_crop(&before_img, w, h, None)
                };
                let a_fit = if after_img.dimensions() == (w, h) {
                    after_img
                } else {
                    smart_crop(&after_img, w, h, None)
                };
                let pos = step
                    .named
                    .get("pos")
                    .map(|v| parse_f32(v, "pos"))
                    .transpose()?
                    .unwrap_or(0.5)
                    .clamp(0.05, 0.95);
                let horiz = step
                    .named
                    .get("dir")
                    .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "h" | "horizontal"))
                    .unwrap_or(false);
                let line_w = step
                    .named
                    .get("line_w")
                    .map(|v| parse_u32(v, "line_w"))
                    .transpose()?
                    .unwrap_or(4);
                let line_color = parse_hex_color(
                    step.named
                        .get("line_color")
                        .map(|s| s.as_str())
                        .unwrap_or("#FFFFFF"),
                )?;
                let mut out = b_fit;
                if horiz {
                    let sy = ((h as f32) * pos).round() as u32;
                    for y in sy..h {
                        for x in 0..w {
                            out.put_pixel(x, y, *a_fit.get_pixel(x, y));
                        }
                    }
                    if line_w > 0 {
                        let y0 = sy.saturating_sub(line_w / 2);
                        draw_rect(&mut out, 0, y0 as i32, w, line_w, line_color, 0);
                    }
                } else {
                    let sx = ((w as f32) * pos).round() as u32;
                    for y in 0..h {
                        for x in sx..w {
                            out.put_pixel(x, y, *a_fit.get_pixel(x, y));
                        }
                    }
                    if line_w > 0 {
                        let x0 = sx.saturating_sub(line_w / 2);
                        draw_rect(&mut out, x0 as i32, 0, line_w, h, line_color, 0);
                    }
                }
                for (label_key, is_first) in [("label_a", true), ("label_b", false)] {
                    if let Some(lbl) = step.named.get(label_key) {
                        if !lbl.is_empty() {
                            let opts = TextOptions {
                                size: (w.min(h) as f32 * 0.032).clamp(16.0, 32.0),
                                color: Rgba([255, 255, 255, 255]),
                                font_path: None,
                                align: TextAlign::Left,
                                dir: TextDir::Auto,
                                max_w: None,
                                tracking: 0.0,
                                leading: 0.0,
                                stroke_color: None,
                                stroke_w: 0.0,
                            };
                            let (tw, th) = measure_text_opts(lbl, &opts)?;
                            let pad_x = 14i32;
                            let pad_y = 8i32;
                            let bw = tw + (pad_x as u32) * 2;
                            let bh = th + (pad_y as u32) * 2;
                            let bx = if is_first { 16 } else { (w as i32 - bw as i32 - 16).max(0) };
                            let by = if horiz && !is_first {
                                (h as i32 - bh as i32 - 16).max(0)
                            } else {
                                16
                            };
                            draw_rect(&mut out, bx, by, bw, bh, Rgba([0, 0, 0, 175]), 8);
                            draw_text_opts(&mut out, lbl, bx + pad_x, by + pad_y, &opts)?;
                        }
                    }
                }
                *current = Some(out);
            }
            "clip" => {
                let img = current.as_mut().ok_or("No active image for clip()")?;
                let first = get_arg(&step, "shape", 0).or_else(|| step.named.get("type").map(|s| s.as_str()));
                let (shape, radius) = if let Some(f) = first {
                    if let Ok(r) = f.parse::<u32>() {
                        ("rounded", r)
                    } else {
                        let r = step
                            .named
                            .get("radius")
                            .map(|v| parse_u32(v, "radius"))
                            .transpose()?
                            .unwrap_or(24);
                        (f, r)
                    }
                } else {
                    let r = step
                        .named
                        .get("radius")
                        .map(|v| parse_u32(v, "radius"))
                        .transpose()?
                        .unwrap_or(24);
                    ("rounded", r)
                };
                clip_rgba(img, shape, radius);
            }
            "defringe" => {
                let img = current.as_mut().ok_or("No active image for defringe()")?;
                let radius = get_arg(&step, "radius", 0)
                    .map(|v| parse_u32(v, "radius"))
                    .transpose()?
                    .unwrap_or(1);
                let thresh = get_arg(&step, "thresh", 1)
                    .map(|v| parse_u32(v, "thresh"))
                    .transpose()?
                    .unwrap_or(200)
                    .min(255) as u8;
                defringe_alpha(img, radius, thresh);
            }
            "blur_bg" => {
                let mask = {
                    let img = current.as_ref().ok_or("No active image for blur_bg()")?;
                    resolve_subject_mask(
                        ws,
                        img,
                        step.named.get("mask"),
                        ws_subject_hint.as_deref(),
                    )?
                };
                let img = current.as_ref().ok_or("No active image for blur_bg()")?;
                let sigma = get_arg(&step, "sigma", 0)
                    .map(|v| parse_f32(v, "sigma"))
                    .transpose()?
                    .unwrap_or(10.0);
                *current = Some(blur_background_with_mask(img, &mask, sigma));
            }
            "overlay" => {
                let img = current.as_mut().ok_or("No active image for overlay()")?;
                let src_ref = get_arg(&step, "src", 0)
                    .ok_or_else(|| "overlay() requires src (image id or file path)".to_string())?;
                let mut src_img = if let Ok(existing) = ws.get_image(src_ref) {
                    existing.clone()
                } else {
                    load_asset_or_file(src_ref, active_doc)?
                };

                if let (Some(rw), Some(rh)) = (step.named.get("w"), step.named.get("h")) {
                    let nw = parse_u32(rw, "w")?;
                    let nh = parse_u32(rh, "h")?;
                    src_img = imageops::resize(&src_img, nw, nh, FilterType::Lanczos3);
                }
                let clip_shape = step.named.get("clip").map(|s| s.as_str()).unwrap_or("rounded");
                let clip_radius = step
                    .named
                    .get("radius")
                    .map(|v| parse_u32(v, "radius"))
                    .transpose()?
                    .unwrap_or(0);
                if step.named.contains_key("clip") || clip_radius > 0 {
                    clip_rgba(&mut src_img, clip_shape, clip_radius);
                }

                let (cw, ch) = img.dimensions();
                let (sw, sh) = src_img.dimensions();
                let margin = step
                    .named
                    .get("margin")
                    .map(|v| parse_i32(v, "margin"))
                    .transpose()?
                    .unwrap_or(24);

                let (x, y) = if let Some(pos) = step.named.get("pos") {
                    let anchor = if pos == "quiet_zone" {
                        analyze_rgba("tmp".to_string(), img, None).quiet_zone
                    } else {
                        pos.clone()
                    };
                    resolve_anchor(&anchor, cw, ch, sw, sh, margin)
                } else {
                    let x = step
                        .named
                        .get("x")
                        .map(|v| parse_i32(v, "x"))
                        .transpose()?
                        .unwrap_or(0);
                    let y = step
                        .named
                        .get("y")
                        .map(|v| parse_i32(v, "y"))
                        .transpose()?
                        .unwrap_or(0);
                    (x, y)
                };

                let opacity = step
                    .named
                    .get("opacity")
                    .map(|v| parse_f32(v, "opacity"))
                    .transpose()?
                    .unwrap_or(1.0);
                let blend = step
                    .named
                    .get("blend")
                    .map(|v| BlendMode::parse(v))
                    .transpose()?
                    .unwrap_or(BlendMode::Normal);

                if let Some(fade_dir) = step.named.get("fade") {
                    let f_start = step
                        .named
                        .get("fade_start")
                        .map(|v| parse_f32(v, "fade_start"))
                        .transpose()?
                        .unwrap_or(0.5);
                    let f_end = step
                        .named
                        .get("fade_end")
                        .map(|v| parse_f32(v, "fade_end"))
                        .transpose()?
                        .unwrap_or(1.0);
                    fade_rgba(&mut src_img, fade_dir, f_start, f_end)?;
                }
                let clip_mask = step
                    .named
                    .get("mask")
                    .map(|mid| ws.get_mask(mid).cloned())
                    .transpose()?;
                let mut draw_x = x;
                let mut draw_y = y;
                if let Some(sc_s) = step.named.get("stroke_color") {
                    let sc = parse_hex_color(sc_s)?;
                    let sw = step
                        .named
                        .get("stroke_w")
                        .map(|v| parse_f32(v, "stroke_w"))
                        .transpose()?
                        .unwrap_or(2.0);
                    if sw > 0.0 {
                        let pad = sw.ceil() as u32 + 2;
                        let mut padded = RgbaImage::new(src_img.width() + pad * 2, src_img.height() + pad * 2);
                        imageops::overlay(&mut padded, &src_img, pad as i64, pad as i64);
                        src_img = apply_layer_fx(&padded, 0, 0, 0.0, None, 0.0, None, sw, Some(sc));
                        draw_x -= pad as i32;
                        draw_y -= pad as i32;
                    }
                }
                overlay_rgba_masked(img, &src_img, draw_x, draw_y, opacity, blend, clip_mask.as_ref());
            }
            "transform" => {
                let img = current.as_ref().ok_or("No active image for transform()")?;
                if let Some(p_str) = step.named.get("perspective") {
                    let nums: Vec<f32> = p_str
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|s| !s.is_empty())
                        .filter_map(|s| s.parse::<f32>().ok())
                        .collect();
                    if nums.len() != 8 {
                        return Err("perspective requires 8 numbers: x0,y0,x1,y1,x2,y2,x3,y3".into());
                    }
                    let quad = [
                        (nums[0], nums[1]),
                        (nums[2], nums[3]),
                        (nums[4], nums[5]),
                        (nums[6], nums[7]),
                    ];
                    *current = Some(perspective_warp(img, quad)?);
                } else {
                    let sx = step
                        .named
                        .get("skew_x")
                        .map(|v| parse_f32(v, "skew_x"))
                        .transpose()?
                        .unwrap_or(0.0);
                    let sy = step
                        .named
                        .get("skew_y")
                        .map(|v| parse_f32(v, "skew_y"))
                        .transpose()?
                        .unwrap_or(0.0);
                    *current = Some(skew_image(img, sx, sy));
                }
            }
            "pad" => {
                let img = current.as_ref().ok_or("No active image for pad()")?;
                let top = get_arg(&step, "top", 0)
                    .map(|v| parse_u32(v, "top"))
                    .transpose()?
                    .unwrap_or(20);
                let right = step
                    .named
                    .get("right")
                    .map(|v| parse_u32(v, "right"))
                    .transpose()?
                    .unwrap_or(top);
                let bottom = step
                    .named
                    .get("bottom")
                    .map(|v| parse_u32(v, "bottom"))
                    .transpose()?
                    .unwrap_or(top);
                let left = step
                    .named
                    .get("left")
                    .map(|v| parse_u32(v, "left"))
                    .transpose()?
                    .unwrap_or(right);
                let color = parse_hex_color(
                    step.named
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("#00000000"),
                )?;
                *current = Some(pad_image(img, top, right, bottom, left, color));
            }
            "trim" => {
                let img = current.as_ref().ok_or("No active image for trim()")?;
                let tol = get_arg(&step, "tol", 0)
                    .map(|v| parse_i32(v, "tol"))
                    .transpose()?
                    .unwrap_or(10);
                *current = Some(trim_image(img, tol));
            }
            "inpaint" => {
                let img = current.as_mut().ok_or("No active image for inpaint()")?;
                let fill = step.named.get("fill").map(|s| s.as_str()).unwrap_or("patch");
                let (iw, ih) = img.dimensions();
                let hole = if let Some(mid) = step.named.get("mask") {
                    let m = ws.get_mask(mid)?;
                    build_hole_mask(m, iw, ih, 24, 3)
                } else {
                    let (bx, by, bw, bh) = if let Some(b) = step.named.get("box") {
                        let nums: Vec<u32> = b
                            .split(',')
                            .filter_map(|s| s.trim().parse::<u32>().ok())
                            .collect();
                        if nums.len() != 4 {
                            return Err("inpaint(box=...) requires x,y,w,h".into());
                        }
                        (nums[0], nums[1], nums[2], nums[3])
                    } else {
                        let x = parse_u32(get_arg(&step, "x", 0).ok_or("inpaint() requires x or mask")?, "x")?;
                        let y = parse_u32(get_arg(&step, "y", 1).ok_or("inpaint() requires y")?, "y")?;
                        let w = parse_u32(get_arg(&step, "w", 2).ok_or("inpaint() requires w")?, "w")?;
                        let h = parse_u32(get_arg(&step, "h", 3).ok_or("inpaint() requires h")?, "h")?;
                        (x, y, w, h)
                    };
                    let mut h_vec = vec![0u8; (iw * ih) as usize];
                    for y in by..(by + bh).min(ih) {
                        for x in bx..(bx + bw).min(iw) {
                            h_vec[(y * iw + x) as usize] = 255;
                        }
                    }
                    h_vec
                };
                if fill.eq_ignore_ascii_case("smooth") {
                    harmonic_fill(img, &hole, 48);
                } else {
                    let precision = step
                        .named
                        .get("precision")
                        .map(|s| s.as_str())
                        .unwrap_or("low");
                    content_aware_fill_precise(img, &hole, precision);
                }
            }
            "mask_op" => {
                let mid = get_arg(&step, "mask", 0)
                    .ok_or_else(|| "mask_op() requires mask id".to_string())?;
                let op_name = get_arg(&step, "op", 1).unwrap_or("feather");
                let radius = get_arg(&step, "radius", 2)
                    .map(|v| parse_f32(v, "radius"))
                    .transpose()?
                    .unwrap_or(4.0);
                let orig_m = ws.get_mask(mid)?;
                let new_m = mask_op(orig_m, op_name, radius)?;
                ws.insert_mask(Some(mid.to_string()), new_m);
            }
            "layer_fx" => {
                let img = current.as_ref().ok_or("No active image for layer_fx()")?;
                let sdx = step
                    .named
                    .get("shadow_dx")
                    .map(|v| parse_i32(v, "shadow_dx"))
                    .transpose()?
                    .unwrap_or(6);
                let sdy = step
                    .named
                    .get("shadow_dy")
                    .map(|v| parse_i32(v, "shadow_dy"))
                    .transpose()?
                    .unwrap_or(6);
                let sblur = step
                    .named
                    .get("shadow_blur")
                    .map(|v| parse_f32(v, "shadow_blur"))
                    .transpose()?
                    .unwrap_or(8.0);
                let scol = step
                    .named
                    .get("shadow_color")
                    .map(|s| parse_hex_color(s))
                    .transpose()?;
                let gblur = step
                    .named
                    .get("glow_blur")
                    .map(|v| parse_f32(v, "glow_blur"))
                    .transpose()?
                    .unwrap_or(10.0);
                let gcol = step
                    .named
                    .get("glow_color")
                    .map(|s| parse_hex_color(s))
                    .transpose()?;
                let stw = step
                    .named
                    .get("stroke_w")
                    .map(|v| parse_f32(v, "stroke_w"))
                    .transpose()?
                    .unwrap_or(0.0);
                let stcol = step
                    .named
                    .get("stroke_color")
                    .map(|s| parse_hex_color(s))
                    .transpose()?;
                *current = Some(apply_layer_fx(
                    img, sdx, sdy, sblur, scol, gblur, gcol, stw, stcol,
                ));
            }
            "shape" => {
                let img = current.as_mut().ok_or("No active image for shape()")?;
                let kind = get_arg(&step, "type", 0)
                    .or_else(|| step.named.get("kind").map(|s| s.as_str()))
                    .unwrap_or("rect");
                let x = parse_i32(step.named.get("x").map(|s| s.as_str()).unwrap_or("0"), "x")?;
                let y = parse_i32(step.named.get("y").map(|s| s.as_str()).unwrap_or("0"), "y")?;
                let w = parse_u32(step.named.get("w").ok_or("shape() requires w")?, "w")?;
                let h = step
                    .named
                    .get("h")
                    .map(|v| parse_u32(v, "h"))
                    .transpose()?
                    .unwrap_or(w);
                let color = parse_hex_color(
                    step.named
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("#FFFFFF"),
                )?;
                if kind.eq_ignore_ascii_case("rect") {
                    let radius = step
                        .named
                        .get("radius")
                        .map(|v| parse_u32(v, "radius"))
                        .transpose()?
                        .unwrap_or(0);
                    let sc = step
                        .named
                        .get("stroke_color")
                        .map(|s| parse_hex_color(s))
                        .transpose()?;
                    let sw = step
                        .named
                        .get("stroke_w")
                        .map(|v| parse_f32(v, "stroke_w"))
                        .transpose()?
                        .unwrap_or(if sc.is_some() { 2.0 } else { 0.0 });
                    draw_rect(img, x, y, w, h, color, radius);
                    if let Some(sc_val) = sc {
                        if sw > 0.0 {
                            draw_rect_stroke(img, x, y, w, h, radius, sc_val, sw);
                        }
                    }
                } else {
                    let sc = step
                        .named
                        .get("stroke_color")
                        .map(|s| parse_hex_color(s))
                        .transpose()?;
                    let sw = step
                        .named
                        .get("stroke_w")
                        .map(|v| parse_f32(v, "stroke_w"))
                        .transpose()?
                        .unwrap_or(if sc.is_some() { 2.0 } else { 0.0 });
                    let pts = step
                        .named
                        .get("points")
                        .map(|v| parse_u32(v, "points"))
                        .transpose()?
                        .unwrap_or(5);
                    let ang = step
                        .named
                        .get("angle")
                        .map(|v| parse_f32(v, "angle"))
                        .transpose()?
                        .unwrap_or(0.0);
                    draw_shape(img, kind, x, y, w, h, color, sc, sw, pts, ang)?;
                }
            }
            "watermark" => {
                let img = current.as_mut().ok_or("No active image for watermark()")?;
                let txt = get_arg(&step, "text", 0)
                    .ok_or_else(|| "watermark() requires text".to_string())?;
                let size = step
                    .named
                    .get("size")
                    .map(|v| parse_f32(v, "size"))
                    .transpose()?
                    .unwrap_or(28.0);
                let color = parse_hex_color(
                    step.named
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("#FFFFFF33"),
                )?;
                let angle = step
                    .named
                    .get("angle")
                    .map(|v| parse_f32(v, "angle"))
                    .transpose()?
                    .unwrap_or(-30.0);
                let spacing = step
                    .named
                    .get("spacing")
                    .map(|v| parse_u32(v, "spacing"))
                    .transpose()?
                    .unwrap_or(140);
                let font_path = step.named.get("font").map(|s| s.as_str());
                draw_watermark_grid(img, txt, size, color, angle, spacing, font_path)?;
            }
            "rect" => {
                let img = current.as_mut().ok_or("No active image for rect()")?;
                let x = parse_i32(step.named.get("x").map(|s| s.as_str()).unwrap_or("0"), "x")?;
                let y = parse_i32(step.named.get("y").map(|s| s.as_str()).unwrap_or("0"), "y")?;
                let w = parse_u32(
                    step.named.get("w").ok_or("rect() requires w")?,
                    "w",
                )?;
                let h = parse_u32(
                    step.named.get("h").ok_or("rect() requires h")?,
                    "h",
                )?;
                let color = parse_hex_color(
                    step.named
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("#000000AA"),
                )?;
                let radius = step
                    .named
                    .get("radius")
                    .map(|v| parse_u32(v, "radius"))
                    .transpose()?
                    .unwrap_or(0);
                draw_rect(img, x, y, w, h, color, radius);
            }
            "text" => {
                let img = current.as_mut().ok_or("No active image for text()")?;
                let raw_content = get_arg(&step, "text", 0)
                    .or_else(|| step.named.get("content").map(|s| s.as_str()))
                    .ok_or("text() requires text content")?;
                let content_owned = raw_content.replace("\\n", "\n");
                let content = content_owned.as_str();
                let size = step
                    .named
                    .get("size")
                    .map(|v| parse_f32(v, "size"))
                    .transpose()?
                    .unwrap_or(36.0);
                let color = parse_hex_color(
                    step.named
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("#FFFFFF"),
                )?;
                let font_path = step.named.get("font").map(|s| s.as_str());
                let margin = step
                    .named
                    .get("margin")
                    .map(|v| parse_i32(v, "margin"))
                    .transpose()?
                    .unwrap_or(24);
                let default_align = if step.named.contains_key("pos") {
                    TextAlign::Center
                } else {
                    TextAlign::Left
                };
                let align = step
                    .named
                    .get("align")
                    .map(|s| TextAlign::parse(s))
                    .transpose()?
                    .unwrap_or(default_align);
                let dir = step
                    .named
                    .get("dir")
                    .map(|s| TextDir::parse(s))
                    .transpose()?
                    .unwrap_or(TextDir::Auto);
                let max_w = step
                    .named
                    .get("max_w")
                    .map(|v| parse_u32(v, "max_w"))
                    .transpose()?;
                let tracking = step
                    .named
                    .get("tracking")
                    .or_else(|| step.named.get("letter_spacing"))
                    .map(|v| parse_f32(v, "tracking"))
                    .transpose()?
                    .unwrap_or(0.0);
                let leading = step
                    .named
                    .get("leading")
                    .or_else(|| step.named.get("line_spacing"))
                    .map(|v| parse_f32(v, "leading"))
                    .transpose()?
                    .unwrap_or(0.0);
                let stroke_color = step
                    .named
                    .get("stroke_color")
                    .map(|s| parse_hex_color(s))
                    .transpose()?;
                let stroke_w = step
                    .named
                    .get("stroke_w")
                    .map(|v| parse_f32(v, "stroke_w"))
                    .transpose()?
                    .unwrap_or(if stroke_color.is_some() { 2.0 } else { 0.0 });

                let opts = TextOptions {
                    size,
                    color,
                    font_path,
                    align,
                    dir,
                    max_w,
                    tracking,
                    leading,
                    stroke_color,
                    stroke_w,
                };

                let (cw, ch) = img.dimensions();
                let (tw, th) = measure_text_opts(content, &opts)?;

                let (x, y) = if let Some(pos) = step.named.get("pos") {
                    let anchor = if pos == "quiet_zone" {
                        analyze_rgba("tmp".to_string(), img, None).quiet_zone
                    } else {
                        pos.clone()
                    };
                    resolve_anchor(&anchor, cw, ch, tw, th, margin)
                } else {
                    let raw_x = step
                        .named
                        .get("x")
                        .map(|v| parse_i32(v, "x"))
                        .transpose()?;
                    let x = match raw_x {
                        Some(xv) => match align {
                            TextAlign::Left => xv,
                            TextAlign::Center => xv - (tw as i32) / 2,
                            TextAlign::Right => xv - (tw as i32),
                        },
                        None => margin,
                    };
                    let y = step
                        .named
                        .get("y")
                        .map(|v| parse_i32(v, "y"))
                        .transpose()?
                        .unwrap_or(margin);
                    (x, y)
                };

                if let Some(bg_col_s) = step.named.get("bg_color") {
                    let bg_col = parse_hex_color(bg_col_s)?;
                    let pad = step
                        .named
                        .get("bg_pad")
                        .map(|v| parse_i32(v, "bg_pad"))
                        .transpose()?
                        .unwrap_or_else(|| (size * 0.35).round().max(4.0) as i32);
                    let pad_x = (pad as f32 * 1.35).round() as i32;
                    let bg_rad = step
                        .named
                        .get("bg_radius")
                        .map(|v| parse_u32(v, "bg_radius"))
                        .transpose()?
                        .unwrap_or(10);
                    let rw = (tw as i32 + pad_x * 2).max(1) as u32;
                    let rh = (th as i32 + pad * 2).max(1) as u32;
                    draw_rect(img, x - pad_x, y - pad, rw, rh, bg_col, bg_rad);
                }

                draw_text_opts(img, content, x, y, &opts)?;
            }
            "html" => {
                let img = current.as_mut().ok_or("No active image/canvas for html()")?;
                let (cw, ch) = img.dimensions();
                let lid_owned = step
                    .named
                    .get("id")
                    .cloned()
                    .unwrap_or_else(|| active_doc.next_layer_id());
                let html_src = resolve_html_source(&step, active_doc, &lid_owned)?;
                let base_grp = step.named.get("group").map(|s| s.as_str());
                let rendered = render_html(&html_src, cw, ch, &lid_owned, base_grp)?;
                for y in 0..ch {
                    for x in 0..cw {
                        let p = *rendered.composite.get_pixel(x, y);
                        if p[3] > 0 {
                            crate::engine::geom::blend_px(img, x as i32, y as i32, p, 1.0);
                        }
                    }
                }
                for wmsg in rendered.warnings {
                    crate::engine::ops::push_font_warning(wmsg);
                }
                if record_layer {
                    // Store HTML source inside doc.assets so .dck is 100% self-contained
                    let key = html_asset_key(&lid_owned);
                    active_doc.assets.insert(key, html_src.into_bytes());
                    let grp = step.named.get("group").cloned();
                    let compact_raw = format_html_layer_raw(&lid_owned, grp.as_deref());
                    if let Some(existing) = active_doc
                        .layers
                        .iter_mut()
                        .find(|l| l.id == lid_owned && l.op == "html")
                    {
                        existing.raw = compact_raw;
                        existing.group = grp;
                        existing.visible = true;
                    } else {
                        active_doc.layers.push(DckLayer {
                            id: lid_owned,
                            op: "html".to_string(),
                            raw: compact_raw,
                            visible: true,
                            group: grp,
                        });
                    }
                    return Ok(());
                }
            }
            other => {
                return Err(format!("Unknown pipeline operation: '{other}'"));
            }
    }

    if record_layer {
        let lid = step
            .named
            .get("id")
            .cloned()
            .unwrap_or_else(|| active_doc.next_layer_id());
        active_doc.layers.push(DckLayer {
            id: lid,
            op: step.name.clone(),
            raw: raw.to_string(),
            visible: true,
            group: step.named.get("group").cloned(),
        });
    }
    Ok(())
}

fn format_html_layer_raw(id: &str, group: Option<&str>) -> String {
    let key = html_asset_key(id);
    if let Some(g) = group {
        format!("html(src=\"{key}\",id=\"{id}\",group=\"{g}\")")
    } else {
        format!("html(src=\"{key}\",id=\"{id}\")")
    }
}

fn resolve_html_source(step: &ParsedStep, doc: &DckDocument, layer_id: &str) -> Result<String, String> {
    if let Some(path) = step.named.get("src") {
        if path.starts_with("html://") {
            if let Some(bytes) = doc.assets.get(path.as_str()) {
                return String::from_utf8(bytes.clone())
                    .map_err(|e| format!("Invalid UTF-8 in HTML asset '{path}': {e}"));
            }
        } else {
            return std::fs::read_to_string(path)
                .map_err(|e| format!("Failed to read HTML '{path}': {e}"));
        }
    }
    if let Some(code) = get_arg(step, "code", 0) {
        return Ok(code.to_string());
    }
    let fallback_key = html_asset_key(layer_id);
    if let Some(bytes) = doc.assets.get(&fallback_key) {
        return String::from_utf8(bytes.clone())
            .map_err(|e| format!("Invalid UTF-8 in HTML asset '{fallback_key}': {e}"));
    }
    Err("html() requires code string or src=path".to_string())
}
