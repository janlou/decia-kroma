use crate::engine::ops::BlendMode;
use crate::engine::psd::{decode_psd, encode_psd, PsdLayer};
use flate2::read::GzDecoder;
use image::{ImageEncoder, RgbaImage};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;

/// Default document resolution (PPI) matching standard Photoshop documents.
pub const DEFAULT_DPI: f32 = 72.0;

fn default_true() -> bool {
    true
}

#[derive(Clone, Serialize, Deserialize)]
pub struct DckLayer {
    pub id: String,
    pub op: String,
    pub raw: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct DckDocument {
    pub version: u8,
    pub width: u32,
    pub height: u32,
    /// Optional document resolution in DPI/PPI (preserved across PSD/DCK/PNG/JPEG)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpi: Option<f32>,
    pub layers: Vec<DckLayer>,
    /// Optional embedded PNG bytes keyed by original file path for portable .dck files
    #[serde(default)]
    pub assets: HashMap<String, Vec<u8>>,
}

#[derive(Serialize)]
pub struct DckSummaryLayer {
    pub id: String,
    pub op: String,
    pub raw: String,
    pub visible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

pub fn html_asset_key(id: &str) -> String {
    format!("html://{id}")
}

#[derive(Serialize)]
pub struct DckAnalysis {
    pub format: &'static str,
    pub width: u32,
    pub height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dpi: Option<f32>,
    pub layer_count: usize,
    pub has_html: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub html_layers: Vec<String>,
    pub layers: Vec<DckSummaryLayer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html_sources: Option<HashMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html_exported: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html_bytes: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct KromaPsdMeta {
    sig: u64,
    doc: DckDocument,
}

fn compute_psd_sig(w: u32, h: u32, layers: &[PsdLayer]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mix = |hash: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut hash, &w.to_le_bytes());
    mix(&mut hash, &h.to_le_bytes());
    mix(&mut hash, &(layers.len() as u64).to_le_bytes());
    for l in layers {
        mix(&mut hash, &l.left.to_le_bytes());
        mix(&mut hash, &l.top.to_le_bytes());
        mix(&mut hash, &l.width.to_le_bytes());
        mix(&mut hash, &l.height.to_le_bytes());
        mix(&mut hash, &[l.opacity, l.visible as u8]);
        mix(&mut hash, &l.blend_key);
        mix(&mut hash, l.name.as_bytes());
    }
    hash
}

fn encode_rgba_png(rgba: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut buf);
    enc.write_image(rgba, w, h, image::ExtendedColorType::Rgba8)
        .map_err(|e| format!("Failed to encode layer PNG: {e}"))?;
    Ok(buf)
}

impl DckDocument {
    pub fn new() -> Self {
        Self {
            version: 1,
            width: 0,
            height: 0,
            dpi: Some(DEFAULT_DPI),
            layers: Vec::new(),
            assets: HashMap::new(),
        }
    }

    pub fn next_layer_id(&self) -> String {
        let mut idx = self.layers.len();
        loop {
            let candidate = format!("L{idx}");
            if !self.layers.iter().any(|l| l.id == candidate) {
                return candidate;
            }
            idx += 1;
        }
    }

    pub fn save_with_psd_layers(
        &self,
        path: &str,
        psd_layers: &[PsdLayer],
        composite: &RgbaImage,
    ) -> Result<(), String> {
        let (w, h) = composite.dimensions();
        let sig = compute_psd_sig(w, h, psd_layers);
        let meta = KromaPsdMeta {
            sig,
            doc: self.clone(),
        };
        let meta_json =
            serde_json::to_vec(&meta).map_err(|e| format!("Failed to serialize .dck: {e}"))?;
        let psd_bytes = encode_psd(
            w,
            h,
            psd_layers,
            composite.as_raw(),
            self.dpi.or(Some(DEFAULT_DPI)),
            Some(&meta_json),
        )?;
        std::fs::write(path, psd_bytes).map_err(|e| format!("Failed to write '{path}': {e}"))?;
        Ok(())
    }

    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let raw_bytes =
            std::fs::read(path).map_err(|e| format!("Failed to read '{path}': {e}"))?;
        if raw_bytes.starts_with(b"8BPS") {
            let parsed = decode_psd(&raw_bytes)?;
            if let Some(meta_bytes) = parsed.kroma_meta {
                if let Ok(mut meta) = serde_json::from_slice::<KromaPsdMeta>(&meta_bytes) {
                    if meta.sig == compute_psd_sig(parsed.width, parsed.height, &parsed.layers) {
                        if let Some(d) = parsed.dpi {
                            meta.doc.dpi = Some(d);
                        }
                        return Ok(meta.doc);
                    }
                }
            }
            let mut doc = DckDocument {
                version: 1,
                width: parsed.width,
                height: parsed.height,
                dpi: parsed.dpi,
                layers: Vec::new(),
                assets: HashMap::new(),
            };
            doc.layers.push(DckLayer {
                id: "canvas".to_string(),
                op: "canvas".to_string(),
                raw: format!("canvas(w={},h={},color=#00000000)", parsed.width, parsed.height),
                visible: true,
                group: None,
            });
            if parsed.layers.is_empty() {
                let png = encode_rgba_png(&parsed.composite_rgba, parsed.width, parsed.height)?;
                doc.assets.insert("psd://composite".to_string(), png);
                doc.layers.push(DckLayer {
                    id: "L1".to_string(),
                    op: "overlay".to_string(),
                    raw: "overlay(src=\"psd://composite\",x=0,y=0)".to_string(),
                    visible: true,
                    group: None,
                });
            } else {
                let mut folder_for_idx: Vec<Option<String>> = vec![None; parsed.layers.len()];
                let mut stack: Vec<usize> = Vec::new();
                for (idx, layer) in parsed.layers.iter().enumerate() {
                    match layer.folder_type {
                        Some(3) => stack.push(idx),
                        Some(1) | Some(2) => {
                            if let Some(start_idx) = stack.pop() {
                                let gname = layer.name.trim().to_string();
                                for j in (start_idx + 1)..idx {
                                    if parsed.layers[j].folder_type.is_none() && folder_for_idx[j].is_none() {
                                        folder_for_idx[j] = Some(gname.clone());
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                for (idx, layer) in parsed.layers.iter().enumerate() {
                    if layer.folder_type.is_some() || layer.width == 0 || layer.height == 0 {
                        continue;
                    }
                    let asset_key = format!("psd://layer_{idx}");
                    let png = encode_rgba_png(&layer.rgba, layer.width, layer.height)?;
                    doc.assets.insert(asset_key.clone(), png);
                    let mut id = layer.name.trim().to_string();
                    if id.is_empty() || doc.layers.iter().any(|l| l.id == id) {
                        id = format!("L{}", idx + 1);
                    }
                    let op_f = (layer.opacity as f32) / 255.0;
                    let blend = BlendMode::name_from_psd_key(&layer.blend_key);
                    let stroke_args = if let Some((sc, sw)) = layer.stroke {
                        format!(
                            ",stroke_color=#{:02X}{:02X}{:02X}{:02X},stroke_w={sw:.2}",
                            sc[0], sc[1], sc[2], sc[3]
                        )
                    } else {
                        String::new()
                    };
                    doc.layers.push(DckLayer {
                        id,
                        op: "overlay".to_string(),
                        raw: format!(
                            "overlay(src=\"{asset_key}\",x={},y={},opacity={op_f:.4},blend=\"{blend}\"{stroke_args})",
                            layer.left, layer.top
                        ),
                        visible: layer.visible,
                        group: folder_for_idx[idx].clone(),
                    });
                }
            }
            return Ok(doc);
        }

        let mut dec = GzDecoder::new(&raw_bytes[..]);
        let mut data = Vec::new();
        dec.read_to_end(&mut data)
            .map_err(|e| format!("Invalid .dck file '{path}': {e}"))?;
        if !data.starts_with(b"DCK1") {
            return Err(format!("Unsupported .dck header in '{path}'"));
        }
        serde_json::from_slice(&data[4..])
            .map_err(|e| format!("Corrupt .dck payload in '{path}': {e}"))
    }

    pub fn get_html_source(&self, layer: &DckLayer) -> Option<String> {
        let key = html_asset_key(&layer.id);
        if let Some(bytes) = self.assets.get(&key) {
            if let Ok(s) = std::str::from_utf8(bytes) {
                return Some(s.to_string());
            }
        }
        // Fallback for legacy .dck files that stored inline code="..." or src="..." in layer.raw
        if let Some(src_val) = extract_raw_quoted_arg(&layer.raw, "src") {
            if let Some(bytes) = self.assets.get(&src_val) {
                if let Ok(s) = std::str::from_utf8(bytes) {
                    return Some(s.to_string());
                }
            }
            if let Ok(s) = std::fs::read_to_string(&src_val) {
                return Some(s);
            }
        }
        extract_raw_quoted_arg(&layer.raw, "code")
    }

    pub fn to_analysis(&self) -> DckAnalysis {
        self.to_analysis_with_html(false, None, None)
            .unwrap_or_else(|_| DckAnalysis {
                format: "dck",
                width: self.width,
                height: self.height,
                dpi: self.dpi,
                layer_count: self.layers.len(),
                has_html: false,
                html_layers: Vec::new(),
                layers: Vec::new(),
                html_sources: None,
                html_exported: None,
                html_bytes: None,
            })
    }

    pub fn to_analysis_with_html(
        &self,
        include_html: bool,
        html_layer: Option<&str>,
        html_out: Option<&str>,
    ) -> Result<DckAnalysis, String> {
        let html_layers: Vec<String> = self
            .layers
            .iter()
            .filter(|l| l.op == "html")
            .map(|l| l.id.clone())
            .collect();
        let has_html = !html_layers.is_empty();

        let mut html_sources: Option<HashMap<String, String>> = None;
        let mut html_exported: Option<String> = None;
        let mut html_bytes: Option<usize> = None;

        if let Some(out_path) = html_out {
            if !has_html {
                return Err("Document contains no html layers".to_string());
            }
            let target_layer = if let Some(req_id) = html_layer {
                self.layers
                    .iter()
                    .find(|l| l.op == "html" && l.id == req_id)
                    .ok_or_else(|| format!("HTML layer '{req_id}' not found in document"))?
            } else {
                self.layers
                    .iter()
                    .find(|l| l.op == "html")
                    .ok_or_else(|| "Document contains no html layers".to_string())?
            };
            let src = self
                .get_html_source(target_layer)
                .ok_or_else(|| format!("HTML source for layer '{}' is missing", target_layer.id))?;
            if let Some(parent) = std::path::Path::new(out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("Failed to create directory for '{out_path}': {e}"))?;
                }
            }
            std::fs::write(out_path, src.as_bytes())
                .map_err(|e| format!("Failed to write HTML to '{out_path}': {e}"))?;
            html_bytes = Some(src.len());
            html_exported = Some(out_path.to_string());
        }

        if include_html && has_html {
            let mut map = HashMap::new();
            for l in &self.layers {
                if l.op != "html" {
                    continue;
                }
                if let Some(req_id) = html_layer {
                    if l.id != req_id {
                        continue;
                    }
                }
                if let Some(src) = self.get_html_source(l) {
                    map.insert(l.id.clone(), src);
                }
            }
            if !map.is_empty() {
                html_sources = Some(map);
            }
        }

        let layers = self
            .layers
            .iter()
            .map(|l| {
                let compact_raw = if l.op == "html" {
                    let sz = self
                        .assets
                        .get(&html_asset_key(&l.id))
                        .map(|b| b.len())
                        .unwrap_or(l.raw.len());
                    format!("html(id=\"{}\", {sz}B)", l.id)
                } else {
                    l.raw.clone()
                };
                DckSummaryLayer {
                    id: l.id.clone(),
                    op: l.op.clone(),
                    raw: compact_raw,
                    visible: l.visible,
                    group: l.group.clone(),
                }
            })
            .collect();

        Ok(DckAnalysis {
            format: "dck",
            width: self.width,
            height: self.height,
            dpi: self.dpi,
            layer_count: self.layers.len(),
            has_html,
            html_layers,
            layers,
            html_sources,
            html_exported,
            html_bytes,
        })
    }
}

fn extract_raw_quoted_arg(raw: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=");
    let start = raw.find(&needle)? + needle.len();
    let rest = raw[start..].trim_start();
    let q = rest.chars().next()?;
    if q != '"' && q != '\'' {
        return None;
    }
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest[q.len_utf8()..].chars() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == q {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}
