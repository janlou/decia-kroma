use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};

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
}

#[derive(Clone, Serialize, Deserialize)]
pub struct DckDocument {
    pub version: u8,
    pub width: u32,
    pub height: u32,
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
}

#[derive(Serialize)]
pub struct DckAnalysis {
    pub format: &'static str,
    pub width: u32,
    pub height: u32,
    pub layer_count: usize,
    pub layers: Vec<DckSummaryLayer>,
}

impl DckDocument {
    pub fn new() -> Self {
        Self {
            version: 1,
            width: 0,
            height: 0,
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

    pub fn save_to_file(&self, path: &str) -> Result<(), String> {
        let json =
            serde_json::to_vec(self).map_err(|e| format!("Failed to serialize .dck: {e}"))?;
        let file =
            std::fs::File::create(path).map_err(|e| format!("Failed to create '{path}': {e}"))?;
        let mut enc = GzEncoder::new(file, Compression::fast());
        enc.write_all(b"DCK1")
            .and_then(|_| enc.write_all(&json))
            .and_then(|_| enc.finish())
            .map_err(|e| format!("Failed to write '{path}': {e}"))?;
        Ok(())
    }

    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let raw_bytes =
            std::fs::read(path).map_err(|e| format!("Failed to read '{path}': {e}"))?;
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

    pub fn to_analysis(&self) -> DckAnalysis {
        DckAnalysis {
            format: "dck",
            width: self.width,
            height: self.height,
            layer_count: self.layers.len(),
            layers: self
                .layers
                .iter()
                .map(|l| DckSummaryLayer {
                    id: l.id.clone(),
                    op: l.op.clone(),
                    raw: l.raw.clone(),
                    visible: l.visible,
                })
                .collect(),
        }
    }
}
