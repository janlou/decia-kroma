use crate::engine::doc::DckDocument;
use image::{GrayImage, RgbaImage};
use std::collections::HashMap;

/// In-memory workspace holding active image buffers, masks, and open-layer (.dck) documents.
/// This avoids passing raw pixel data through the LLM context.
#[derive(Default)]
pub struct Workspace {
    pub images: HashMap<String, RgbaImage>,
    pub masks: HashMap<String, GrayImage>,
    pub docs: HashMap<String, DckDocument>,
    pub subject_masks: HashMap<String, String>,
    next_img_id: usize,
    next_mask_id: usize,
}

impl Workspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_image(&mut self, id: Option<String>, img: RgbaImage) -> String {
        let key = match id {
            Some(name) if !name.is_empty() => name,
            _ => {
                let k = format!("img_{}", self.next_img_id);
                self.next_img_id += 1;
                k
            }
        };
        self.subject_masks.remove(&key);
        self.images.insert(key.clone(), img);
        key
    }

    pub fn insert_mask(&mut self, id: Option<String>, mask: GrayImage) -> String {
        let key = match id {
            Some(name) if !name.is_empty() => name,
            _ => {
                let k = format!("mask_{}", self.next_mask_id);
                self.next_mask_id += 1;
                k
            }
        };
        self.masks.insert(key.clone(), mask);
        key
    }

    pub fn get_image(&self, id: &str) -> Result<&RgbaImage, String> {
        self.images
            .get(id)
            .ok_or_else(|| format!("Image '{}' not found in workspace", id))
    }

    pub fn get_mask(&self, id: &str) -> Result<&GrayImage, String> {
        self.masks
            .get(id)
            .ok_or_else(|| format!("Mask '{}' not found in workspace", id))
    }

    pub fn close_image(&mut self, id: &str) -> bool {
        let removed_img = self.images.remove(id).is_some();
        let removed_doc = self.docs.remove(id).is_some();
        self.subject_masks.remove(id);
        if self.images.is_empty() && self.docs.is_empty() {
            self.next_img_id = 0;
        }
        removed_img || removed_doc
    }

    pub fn clear(&mut self) {
        self.images.clear();
        self.masks.clear();
        self.docs.clear();
        self.subject_masks.clear();
        self.next_img_id = 0;
        self.next_mask_id = 0;
    }
}
