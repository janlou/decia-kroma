use crate::engine::{
    analyze::{analyze_rgba, SubjectInfo},
    doc::DckDocument,
    find_by_color::{find_by_color_hits, parse_color_spec, ColorMatchInfo},
    ops::{detect_icc_profile, read_image_dpi, save_image_with_dpi},
    pipe::{execute_pipeline, render_psd_layers},
    segment::segment_subject,
    state::Workspace,
    subject::{locate_in_region, region_from_pos, region_from_quiet_zone},
    watermark::detect_watermark,
};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn ok_response(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn err_response(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_text(text: String, is_error: bool) -> Value {
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": is_error
    })
}

fn tools_schema() -> Value {
    json!({
        "tools": [
            {
                "name": "analyze",
                "description": "Load or inspect an image and return token-optimized metadata: dimensions, exposure/contrast, dominant colors, 8x8 edge/luma grids, quiet_zone, bg {corners, uniform, content_bbox}, and optional subject segmentation mask + bbox. With detect_subject, use detect_color or region/pos to guide detection inside the image so no manual cropping is needed.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Image path (optional if image_id given)" },
                        "image_id": { "type": "string", "description": "Workspace image ID" },
                        "detect_subject": { "type": "boolean", "description": "Detect foreground subject and create mask_id (default: false)" },
                        "detect_watermark": { "type": "boolean", "description": "Detect text/logo watermark (with halo) and create mask_id (default: false)" },
                        "detect_color": { "type": "string", "description": "Hex (#CC3333) or color name (red|blue|green|...); with detect_subject returns per-object masks" },
                        "color_tol": { "type": "number", "description": "Color tolerance (default: auto)" },
                        "region": { "type": "array", "items": { "type": "integer" }, "description": "[x,y,w,h] area hint" },
                        "pos": { "type": "string", "description": "Area hint: center|left|right|top|bottom|top_left|top_right|bottom_left|bottom_right|quiet_zone" },
                        "include_tiny": { "type": "boolean", "description": "Keep sub-0.05% color specks (default: false)" },
                        "max_items": { "type": "integer", "description": "Max returned objects (default: 8, max: 32)" },
                        "include_html": { "type": "boolean", "description": "For .dck/.psd with HTML layers, return embedded HTML source(s) in html_sources (default: false)" },
                        "html_out": { "type": "string", "description": "For .dck/.psd with HTML layers, write the HTML source to this file path (low-token edit workflow)" },
                        "html_layer": { "type": "string", "description": "Optional HTML layer ID to target with include_html/html_out" }
                    }
                }
            },
            {
                "name": "edit",
                "description": "Execute a compact pipe-separated image editing pipeline in memory. Ops: load(path), use(id), update_layer(id,...), delete_layer(id), move_layer(id,index), toggle_layer(id,visible?), duplicate_layer(id,new_id?), group(name,id|from,to), align(h?,v?,gap?,id?), canvas(w,h,color,color_bottom?,angle?,radial?,dpi?), collage(srcs,w?,h?,cols?,gap?,pad?,radius?,bg?), split_compare(before,after,pos?,dir=v|h,w?,h?,line_w?,line_color?,label_a?,label_b?), resize(w,h), crop(x,y,w,h), smart_crop(w,h), crop_subject(pad?,mask?), scale_subject(scale,pos?,mask?,fill=auto|patch|smooth|none|#hex), replace_bg(color,color_bottom?,tol=16), rotate(deg), flip(h|v), clip(shape=circle|rounded,radius?), fade(dir=bottom|top|left|right|radial,start?,end?), transform(skew_x?,skew_y?,perspective?), pad(top,right?,bottom?,left?,color?), trim(tol?), inpaint(x,y,w,h|box|mask,fill=patch|smooth,precision=low|medium|high), adjust(brightness,contrast,sat,exposure,warmth,vibrance,hue,lightness,shadows,highlights,gamma,black,white,tint), auto_color(mode=levels|contrast|wb), replace_color(from,to,tol?), lut(path,strength?), fx(type=sepia|invert|posterize|threshold|duotone|pixelate|grain|chromatic|high_pass|emboss|halftone|motion_blur|radial_blur,amount?,angle?,color_a?,color_b?), blur(sigma), sharpen(amount), vignette(strength), grayscale(), remove_bg(threshold,mask), blur_bg(sigma,mask), defringe(radius=1,thresh=200), mask_op(mask,op=feather|dilate|erode|invert,radius?), layer_fx(shadow_dx?,shadow_dy?,shadow_blur?,shadow_color?,glow_blur?,glow_color?,stroke_w?,stroke_color?), html(code|src,id?,group?), overlay(src,pos|x,y,w,h,opacity,blend,mask?,clip?,radius?,stroke_color?,stroke_w?,fade?,fade_start?,fade_end?), qr(data,pos|x,y,size?,color?,bg?,margin?,quiet?,radius?), shape(type=rect|circle|ellipse|poly|star|triangle|diamond|pentagon|hexagon|octagon|ring|pill|heart|cross|line|arrow,x,y,w,h,color,stroke_color?,stroke_w?,points?,angle?,radius?), rect(x,y,w,h,color,radius), text(content,pos|x,y,size,color,margin,font,align=left|center|right,dir=auto|rtl|ltr,max_w,tracking=0,leading=0,stroke_color,stroke_w,bg_color?,bg_pad?,bg_radius?), watermark(text,size?,color?,angle?,spacing?,font?), save(id), export(path?,quality?,max_kb?,dpi?,close=false). load()/export() auto-handle .dck open-layer files and raster formats. Any layer op accepts id=name. Pass bare font='Name' (auto-resolved from OS fonts; do not scan font dirs).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pipeline": { "type": "string", "description": "Pipe-separated operations, e.g. 'load(\"in.jpg\") | adjust(contrast=1.15, sat=1.1) | text(\"DECIA\", pos=\"quiet_zone\", size=48, color=\"#FFFFFF\") | export(\"out.png\")'" }
                    },
                    "required": ["pipeline"]
                }
            },
            {
                "name": "inspect",
                "description": "List all active in-memory images and masks with their dimensions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            {
                "name": "sample",
                "description": "Sample exact #RRGGBBAA hex colors at pixel coordinates and/or region stats [x,y,w,h].",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_id": { "type": "string", "description": "Workspace image ID" },
                        "path": { "type": "string", "description": "File path if not yet loaded" },
                        "points": { "type": "array", "items": { "type": "array", "items": { "type": "integer" } }, "description": "Array of [x, y] coordinates" },
                        "region": { "type": "array", "items": { "type": "integer" }, "description": "Optional [x, y, w, h] box to compute mean hex & luma min/max" }
                    }
                }
            },
            {
                "name": "export",
                "description": "Export an in-memory image or .dck doc to disk, and/or close it from workspace.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_id": { "type": "string", "description": "Workspace image ID (or 'all' with close=true)" },
                        "path": { "type": "string", "description": "Destination file path (optional when close=true)" },
                        "dpi": { "type": "number", "description": "Optional output DPI/PPI (e.g. 72, 150, 300) written to PSD/DCK, PNG pHYs, or JPEG JFIF" },
                        "close": { "type": "boolean", "description": "Close image/doc from workspace after export, or discard without path (default false)" }
                    },
                    "required": ["image_id"]
                }
            }
        ]
    })
}

fn handle_tool_call(ws: &mut Workspace, name: &str, args: &Value) -> Value {
    match name {
        "analyze" => {
            if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                let lower = path.to_lowercase();
                if lower.ends_with(".dck") || lower.ends_with(".psd") {
                    let include_html = args
                        .get("include_html")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let html_layer = args.get("html_layer").and_then(|v| v.as_str());
                    let html_out = args.get("html_out").and_then(|v| v.as_str());
                    return match DckDocument::load_from_file(path) {
                        Ok(doc) => match doc.to_analysis_with_html(include_html, html_layer, html_out) {
                            Ok(analysis) => match serde_json::to_string(&analysis) {
                                Ok(s) => tool_text(s, false),
                                Err(e) => tool_text(format!("Serialization error: {e}"), true),
                            },
                            Err(e) => tool_text(e, true),
                        },
                        Err(e) => tool_text(e, true),
                    };
                }
            }

            let detect_subject = args
                .get("detect_subject")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let detect_wm = args
                .get("detect_watermark")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let include_tiny = args
                .get("include_tiny")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let max_items = args
                .get("max_items")
                .and_then(|v| v.as_u64())
                .unwrap_or(8)
                .clamp(1, 32) as usize;
            let color_tol = args
                .get("color_tol")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);

            let image_id = if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                match crate::engine::ops::open_rgba_oriented(path) {
                    Ok(rgba) => ws.insert_image(None, rgba),
                    Err(e) => return tool_text(e, true),
                }
            } else if let Some(id) = args.get("image_id").and_then(|v| v.as_str()) {
                id.to_string()
            } else {
                return tool_text("Provide either 'path' or 'image_id'".to_string(), true);
            };

            let img = match ws.get_image(&image_id) {
                Ok(i) => i.clone(),
                Err(e) => return tool_text(e, true),
            };

            // Colour-guided objects are computed once and reused as spatial hints below.
            let mut color_hits = Vec::new();
            let mut found = None;
            if let Some(spec) = args
                .get("detect_color")
                .or_else(|| args.get("find_by_color"))
                .and_then(|v| v.as_str())
            {
                let (color, tol) = match parse_color_spec(spec, color_tol) {
                    Ok(v) => v,
                    Err(e) => return tool_text(format!("detect_color: {e}"), true),
                };
                color_hits = find_by_color_hits(&img, color, tol, include_tiny, max_items);
                if let Some(h) = color_hits.first() {
                    let mask_id = ws.insert_mask(None, h.mask.clone());
                    found = Some(ColorMatchInfo {
                        mask_id,
                        bbox: h.bbox,
                        coverage_pct: h.coverage_pct,
                    });
                }
            }

            let (iw, ih) = img.dimensions();
            let guided_region: Option<[u32; 4]> =
                if let Some(reg) = args.get("region").and_then(|v| v.as_array()) {
                    if reg.len() < 4 {
                        return tool_text("region requires [x,y,w,h]".to_string(), true);
                    }
                    Some([
                        reg[0].as_u64().unwrap_or(0) as u32,
                        reg[1].as_u64().unwrap_or(0) as u32,
                        reg[2].as_u64().unwrap_or(0) as u32,
                        reg[3].as_u64().unwrap_or(0) as u32,
                    ])
                } else if let Some(pos) = args.get("pos").and_then(|v| v.as_str()) {
                    if pos == "quiet_zone" {
                        Some(region_from_quiet_zone(&img))
                    } else {
                        match region_from_pos(pos, iw, ih) {
                            Some(r) => Some(r),
                            None => return tool_text(format!("Unknown pos '{pos}'"), true),
                        }
                    }
                } else {
                    None
                };

            let mut subjects: Vec<SubjectInfo> = Vec::new();
            if detect_subject {
                if !color_hits.is_empty() {
                    // One internal crop + subject pass per color object — no agent-side crop.
                    for h in &color_hits {
                        let (mask, bbox, coverage) = if h.bbox[2] < 8 || h.bbox[3] < 8 {
                            (h.mask.clone(), h.bbox, h.coverage_pct.round().min(255.0) as u8)
                        } else {
                            match locate_in_region(&img, h.bbox) {
                                Ok(v) => v,
                                Err(_) => continue,
                            }
                        };
                        let mask_id = ws.insert_mask(None, mask);
                        subjects.push(SubjectInfo { mask_id, bbox, coverage_pct: coverage });
                    }
                } else if let Some(r) = guided_region {
                    match locate_in_region(&img, r) {
                        Ok((mask, bbox, coverage)) => {
                            let mask_id = ws.insert_mask(None, mask);
                            subjects.push(SubjectInfo { mask_id, bbox, coverage_pct: coverage });
                        }
                        Err(e) => {
                            return tool_text(format!("Guided subject detection failed: {e}"), true)
                        }
                    }
                } else {
                    let cached = ws
                        .subject_masks
                        .get(&image_id)
                        .and_then(|mid| ws.masks.get(mid).map(|m| (mid.clone(), m)));
                    if let Some((mid, mask)) = cached.filter(|(_, m)| m.dimensions() == img.dimensions()) {
                        let (mw, mh) = mask.dimensions();
                        let (mut x0, mut y0, mut x1, mut y1, mut cnt) = (mw, mh, 0u32, 0u32, 0u64);
                        for (i, &v) in mask.as_raw().iter().enumerate() {
                            if v > 127 {
                                let x = (i as u32) % mw;
                                let y = (i as u32) / mw;
                                x0 = x0.min(x);
                                y0 = y0.min(y);
                                x1 = x1.max(x + 1);
                                y1 = y1.max(y + 1);
                                cnt += 1;
                            }
                        }
                        let bbox = if cnt > 0 { [x0, y0, x1 - x0, y1 - y0] } else { [0, 0, 0, 0] };
                        let total = (mw as u64 * mh as u64).max(1);
                        subjects.push(SubjectInfo {
                            mask_id: mid,
                            bbox,
                            coverage_pct: ((cnt * 100) / total).min(100) as u8,
                        });
                    } else {
                        match segment_subject(&img) {
                            Ok(seg) => {
                                let mask_id = ws.insert_mask(None, seg.mask);
                                ws.subject_masks.insert(image_id.clone(), mask_id.clone());
                                subjects.push(SubjectInfo {
                                    mask_id,
                                    bbox: seg.bbox,
                                    coverage_pct: seg.coverage_pct,
                                });
                            }
                            Err(e) => return tool_text(format!("Subject detection failed: {e}"), true),
                        }
                    }
                }
            }

            let raster_dpi = args
                .get("path")
                .and_then(|v| v.as_str())
                .and_then(read_image_dpi)
                .or_else(|| ws.docs.get(&image_id).and_then(|d| d.dpi));
            let raster_icc = args
                .get("path")
                .and_then(|v| v.as_str())
                .and_then(detect_icc_profile);
            let mut analysis = analyze_rgba(image_id, &img, None);
            analysis.found = found;
            analysis.subjects = if subjects.is_empty() { None } else { Some(subjects) };
            if detect_wm {
                if let Some(wm) = detect_watermark(&img, guided_region) {
                    let mask_id = ws.insert_mask(None, wm.mask);
                    analysis.watermark = Some(SubjectInfo {
                        mask_id,
                        bbox: wm.bbox,
                        coverage_pct: wm.coverage_pct,
                    });
                }
            }
            match serde_json::to_value(&analysis) {
                Ok(mut val) => {
                    if let Some(d) = raster_dpi {
                        val["dpi"] = json!(d);
                    }
                    if let Some(icc) = raster_icc {
                        val["icc_profile"] = json!(icc);
                    }
                    tool_text(val.to_string(), false)
                }
                Err(e) => tool_text(format!("Serialization error: {e}"), true),
            }
        }
        "edit" => {
            let pipeline = match args.get("pipeline").and_then(|v| v.as_str()) {
                Some(p) => p,
                None => return tool_text("Missing 'pipeline' string".to_string(), true),
            };
            match execute_pipeline(ws, pipeline) {
                Ok(res) => {
                    let mut out = json!({
                        "width": res.width,
                        "height": res.height,
                        "steps": res.steps_executed,
                        "ms": res.elapsed_ms
                    });
                    if !res.closed && !res.image_id.is_empty() {
                        out["image_id"] = json!(res.image_id);
                    }
                    if res.exported_files.len() > 1 {
                        out["exported_files"] = json!(res.exported_files);
                    } else if let Some(ref p) = res.exported_to {
                        out["exported_to"] = json!(p);
                    }
                    if res.closed {
                        out["closed"] = json!(true);
                    }
                    if !res.warnings.is_empty() {
                        out["warnings"] = json!(res.warnings);
                    }
                    tool_text(out.to_string(), false)
                }
                Err(e) => tool_text(e, true),
            }
        }
        "inspect" => {
            let imgs: Vec<Value> = ws
                .images
                .iter()
                .map(|(k, v)| json!({ "id": k, "w": v.width(), "h": v.height() }))
                .collect();
            let masks: Vec<Value> = ws
                .masks
                .iter()
                .map(|(k, v)| json!({ "id": k, "w": v.width(), "h": v.height() }))
                .collect();
            tool_text(json!({ "images": imgs, "masks": masks }).to_string(), false)
        }
        "sample" => {
            let image_id = if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                match crate::engine::ops::open_rgba_oriented(path) {
                    Ok(rgba) => ws.insert_image(None, rgba),
                    Err(e) => return tool_text(e, true),
                }
            } else if let Some(id) = args.get("image_id").and_then(|v| v.as_str()) {
                id.to_string()
            } else {
                return tool_text("Provide either 'path' or 'image_id'".to_string(), true);
            };
            let img = match ws.get_image(&image_id) {
                Ok(i) => i,
                Err(e) => return tool_text(e, true),
            };
            let (w, h) = img.dimensions();
            let mut pts_out = Vec::new();
            if let Some(arr) = args.get("points").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(pair) = item.as_array() {
                        if pair.len() >= 2 {
                            let x = pair[0].as_u64().unwrap_or(0) as u32;
                            let y = pair[1].as_u64().unwrap_or(0) as u32;
                            if x < w && y < h {
                                let p = img.get_pixel(x, y).0;
                                pts_out.push(format!("#{:02X}{:02X}{:02X}{:02X}", p[0], p[1], p[2], p[3]));
                            } else {
                                pts_out.push("OOB".to_string());
                            }
                        }
                    }
                }
            }
            let region_out = if let Some(reg) = args.get("region").and_then(|v| v.as_array()) {
                if reg.len() >= 4 {
                    let rx = (reg[0].as_u64().unwrap_or(0) as u32).min(w);
                    let ry = (reg[1].as_u64().unwrap_or(0) as u32).min(h);
                    let rw = (reg[2].as_u64().unwrap_or(0) as u32).min(w.saturating_sub(rx));
                    let rh = (reg[3].as_u64().unwrap_or(0) as u32).min(h.saturating_sub(ry));
                    let (mut sr, mut sg, mut sb, mut cnt) = (0u64, 0u64, 0u64, 0u64);
                    let (mut lmin, mut lmax) = (255u8, 0u8);
                    for py in ry..ry + rh {
                        for px in rx..rx + rw {
                            let p = img.get_pixel(px, py).0;
                            sr += p[0] as u64;
                            sg += p[1] as u64;
                            sb += p[2] as u64;
                            cnt += 1;
                            let l = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8;
                            lmin = lmin.min(l);
                            lmax = lmax.max(l);
                        }
                    }
                    let c = cnt.max(1);
                    Some(json!({
                        "mean": format!("#{:02X}{:02X}{:02X}", sr / c, sg / c, sb / c),
                        "luma_min": lmin,
                        "luma_max": lmax
                    }))
                } else {
                    None
                }
            } else {
                None
            };
            let mut out = json!({ "image_id": image_id });
            if !pts_out.is_empty() {
                out["points"] = json!(pts_out);
            }
            if let Some(reg) = region_out {
                out["region"] = reg;
            }
            tool_text(out.to_string(), false)
        }
        "export" => {
            let image_id = match args.get("image_id").and_then(|v| v.as_str()) {
                Some(id) => id,
                None => return tool_text("Missing 'image_id'".to_string(), true),
            };
            let path_opt = args.get("path").and_then(|v| v.as_str());
            let close = args.get("close").and_then(|v| v.as_bool()).unwrap_or(false);
            if path_opt.is_none() && !close {
                return tool_text("Provide 'path' or 'close: true'".to_string(), true);
            }
            if close && path_opt.is_none() && (image_id == "all" || image_id == "*") {
                ws.clear();
                return tool_text(json!({ "closed": "all" }).to_string(), false);
            }
            let dpi_arg = args
                .get("dpi")
                .and_then(|v| v.as_f64())
                .map(|d| (d as f32).clamp(1.0, 10000.0));
            let mut out = json!({});
            if let Some(path) = path_opt {
                let save_res = if path.to_lowercase().ends_with(".dck") {
                    match ws.docs.get(image_id).cloned() {
                        Some(mut doc) => {
                            if let Some(d) = dpi_arg {
                                doc.dpi = Some(d);
                            }
                            match render_psd_layers(ws, &mut doc) {
                                Ok((psd_layers, comp)) => {
                                    let (w, h) = comp.dimensions();
                                    doc.width = w;
                                    doc.height = h;
                                    doc.save_with_psd_layers(path, &psd_layers, &comp)
                                }
                                Err(e) => Err(e),
                            }
                        }
                        None => Err(format!("No open-layer document for '{image_id}'")),
                    }
                } else {
                    let img = match ws.get_image(image_id) {
                        Ok(i) => i,
                        Err(e) => return tool_text(e, true),
                    };
                    let eff_dpi = dpi_arg.or_else(|| ws.docs.get(image_id).and_then(|d| d.dpi));
                    save_image_with_dpi(img, path, eff_dpi)
                };
                if let Err(e) = save_res {
                    return tool_text(format!("Failed to export '{path}': {e}"), true);
                }
                out["exported"] = json!(path);
            }
            if close {
                ws.close_image(image_id);
                out["closed"] = json!(image_id);
            }
            tool_text(out.to_string(), false)
        }
        other => tool_text(format!("Unknown tool: '{other}'"), true),
    }
}

pub fn run_mcp_stdio() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut ws = Workspace::new();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let resp = err_response(Value::Null, -32700, &format!("Parse error: {e}"));
                let _ = writeln!(out, "{}", resp);
                let _ = out.flush();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        // Notifications have no id
        if id.is_none() || id == Some(Value::Null) && method.starts_with("notifications/") {
            continue;
        }
        let req_id = id.unwrap_or(Value::Null);

        let resp = match method {
            "initialize" => ok_response(
                req_id,
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "decia-kroma",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ),
            "ping" => ok_response(req_id, json!({})),
            "tools/list" => ok_response(req_id, tools_schema()),
            "tools/call" => {
                let params = req.get("params").unwrap_or(&Value::Null);
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").unwrap_or(&Value::Null);
                let result = handle_tool_call(&mut ws, tool_name, args);
                ok_response(req_id, result)
            }
            _ => err_response(req_id, -32601, &format!("Method not found: {method}")),
        };

        let _ = writeln!(out, "{}", resp);
        let _ = out.flush();
    }
}
