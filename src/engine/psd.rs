use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use std::io::{Read, Write};

/// Optional PSD Drop Shadow (`DrSh`) effect parameters.
#[derive(Clone, Copy, Debug)]
pub struct PsdShadow {
    pub color: [u8; 4],
    pub dx: i32,
    pub dy: i32,
    pub blur: f32,
}

/// Optional PSD Outer Glow (`OrGl`) effect parameters.
#[derive(Clone, Copy, Debug)]
pub struct PsdGlow {
    pub color: [u8; 4],
    pub blur: f32,
}

/// Optional PSD editable Type Tool (`TySh`) metadata for a single-style text layer.
#[derive(Clone, Debug)]
pub struct PsdTextData {
    pub text: String,
    pub font_ps_name: String,
    /// PSD FontType: 1 = TrueType, 0 = OpenType/Type1
    pub font_type: u8,
    pub size_pt: f64,
    pub color: [u8; 4],
    /// 0 = left, 1 = right, 2 = center
    pub justification: u8,
    pub tx: f64,
    pub ty: f64,
    /// [left, top, right, bottom] relative to (tx, ty)
    pub bounds: [f64; 4],
    /// Thousandths of an em (Photoshop Tracking unit)
    pub tracking: i32,
    /// Leading in points; <= 0.0 uses AutoLeading
    pub leading_pt: f64,
    pub is_rtl: bool,
}

/// A single rasterized layer in a PSD document.
#[derive(Clone)]
pub struct PsdLayer {
    pub name: String,
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
    /// Straight RGBA pixels (length = width * height * 4)
    pub rgba: Vec<u8>,
    pub opacity: u8,
    pub blend_key: [u8; 4],
    pub visible: bool,
    pub stroke: Option<([u8; 4], f32)>,
    pub shadow: Option<PsdShadow>,
    pub glow: Option<PsdGlow>,
    pub text: Option<PsdTextData>,
    /// None = normal layer, Some(1) = open folder, Some(2) = closed folder, Some(3) = </Layer group>
    pub folder_type: Option<u8>,
}

/// Parsed PSD file contents.
pub struct ParsedPsd {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<PsdLayer>,
    /// Merged composite RGBA pixels (length = width * height * 4)
    pub composite_rgba: Vec<u8>,
    /// Document resolution in DPI/PPI from 8BIM 0x03ED (ResolutionInfo), if present
    pub dpi: Option<f32>,
    /// Optional embedded Kroma payload from custom 8BIM resource 4042
    pub kroma_meta: Option<Vec<u8>>,
}

/// Standard Adobe 8BIM Image Resource ID for ResolutionInfo (16 bytes).
const PSD_RES_ID_RESOLUTION: u16 = 0x03ED;
/// Custom 8BIM Image Resource ID (in Adobe's 4000-4999 plug-in range) for embedded Kroma document data.
const KROMA_RES_ID: u16 = 4042;
const KROMA_META_MAGIC: &[u8; 4] = b"DCK1";

/// PackBits RLE encoder for a single scanline (PSD compression = 1).
fn packbits_encode_row(row: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    let n = row.len();
    while i < n {
        // Check for run of >= 3 identical bytes (or 2 at end/before run)
        let mut run_len = 1;
        while i + run_len < n && run_len < 128 && row[i + run_len] == row[i] {
            run_len += 1;
        }
        if run_len >= 3 {
            out.push((257 - run_len) as u8);
            out.push(row[i]);
            i += run_len;
        } else {
            // Literal run: stop before a run of 3+ identical bytes
            let start = i;
            let mut lit_len = 0;
            while i < n && lit_len < 128 {
                let mut same = 1;
                while i + same < n && same < 3 && row[i + same] == row[i] {
                    same += 1;
                }
                if same >= 3 && lit_len > 0 {
                    break;
                }
                if same >= 3 && lit_len == 0 {
                    break;
                }
                i += 1;
                lit_len += 1;
            }
            if lit_len > 0 {
                out.push((lit_len - 1) as u8);
                out.extend_from_slice(&row[start..start + lit_len]);
            }
        }
    }
}

/// PackBits RLE decoder for a single scanline.
fn packbits_decode_row(src: &[u8], pos: &mut usize, expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected_len);
    while out.len() < expected_len {
        if *pos >= src.len() {
            return Err("Unexpected EOF in PackBits RLE stream".into());
        }
        let header = src[*pos] as i8;
        *pos += 1;
        if header >= 0 {
            let count = (header as usize) + 1;
            if *pos + count > src.len() {
                return Err("PackBits literal overrun".into());
            }
            out.extend_from_slice(&src[*pos..*pos + count]);
            *pos += count;
        } else if header != -128 {
            let count = (1 - header as i32) as usize;
            if *pos >= src.len() {
                return Err("PackBits repeat overrun".into());
            }
            let val = src[*pos];
            *pos += 1;
            out.resize(out.len() + count, val);
        }
    }
    Ok(out)
}

/// Encode a single channel plane (w * h bytes) using PSD PackBits RLE (compression = 1).
fn encode_channel_rle(plane: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + h * 2 + plane.len() / 2);
    out.extend_from_slice(&1u16.to_be_bytes()); // compression = 1 (RLE)
    if w == 0 || h == 0 {
        return out;
    }
    let counts_pos = out.len();
    out.resize(counts_pos + h * 2, 0);
    let mut row_buf = Vec::with_capacity(w + 16);
    for y in 0..h {
        row_buf.clear();
        let row = &plane[y * w..(y + 1) * w];
        packbits_encode_row(row, &mut row_buf);
        let rlen = row_buf.len() as u16;
        out[counts_pos + y * 2..counts_pos + y * 2 + 2].copy_from_slice(&rlen.to_be_bytes());
        out.extend_from_slice(&row_buf);
    }
    out
}

/// Encode a PSD file (8BPS v1, 8-bit RGB) with layers, composite image, and optional Kroma metadata.
pub fn encode_psd(
    width: u32,
    height: u32,
    layers: &[PsdLayer],
    composite_rgba: &[u8],
    dpi: Option<f32>,
    kroma_json: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("Cannot encode 0x0 PSD".into());
    }
    let mut out = Vec::with_capacity(65536);

    // 1. File Header (26 bytes)
    out.extend_from_slice(b"8BPS");
    out.extend_from_slice(&1u16.to_be_bytes()); // version 1
    out.extend_from_slice(&[0u8; 6]); // reserved
    out.extend_from_slice(&3u16.to_be_bytes()); // channels = 3 (RGB)
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&8u16.to_be_bytes()); // depth = 8 bits
    out.extend_from_slice(&3u16.to_be_bytes()); // color mode = RGB

    // 2. Color Mode Data
    out.extend_from_slice(&0u32.to_be_bytes());

    // 3. Image Resources (ResolutionInfo 0x03ED + optional Kroma metadata 4042)
    let mut ir_buf = Vec::new();
    if let Some(d) = dpi {
        if d.is_finite() && d > 0.0 {
            let clamped = d.clamp(1.0, 10000.0);
            let fixed_16_16 = (clamped * 65536.0).round() as u32;
            ir_buf.extend_from_slice(b"8BIM");
            ir_buf.extend_from_slice(&PSD_RES_ID_RESOLUTION.to_be_bytes());
            ir_buf.extend_from_slice(&[0u8, 0u8]); // empty Pascal name (even)
            ir_buf.extend_from_slice(&16u32.to_be_bytes()); // block length = 16 bytes
            ir_buf.extend_from_slice(&fixed_16_16.to_be_bytes()); // hRes (Fixed 16.16)
            ir_buf.extend_from_slice(&1u16.to_be_bytes()); // hResUnit = pixels per inch
            ir_buf.extend_from_slice(&1u16.to_be_bytes()); // widthUnit = inches
            ir_buf.extend_from_slice(&fixed_16_16.to_be_bytes()); // vRes (Fixed 16.16)
            ir_buf.extend_from_slice(&1u16.to_be_bytes()); // vResUnit = pixels per inch
            ir_buf.extend_from_slice(&1u16.to_be_bytes()); // heightUnit = inches
        }
    }
    if let Some(json_bytes) = kroma_json {
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(KROMA_META_MAGIC)
            .and_then(|_| gz.write_all(json_bytes))
            .and_then(|_| gz.finish())
            .map_err(|e| format!("Failed to compress Kroma PSD metadata: {e}"))
            .map(|compressed| {
                ir_buf.extend_from_slice(b"8BIM");
                ir_buf.extend_from_slice(&KROMA_RES_ID.to_be_bytes());
                // Pascal name (even length): "" -> 2 zero bytes
                ir_buf.extend_from_slice(&[0u8, 0u8]);
                ir_buf.extend_from_slice(&(compressed.len() as u32).to_be_bytes());
                ir_buf.extend_from_slice(&compressed);
                if compressed.len() % 2 == 1 {
                    ir_buf.push(0);
                }
            })?;
    }
    out.extend_from_slice(&(ir_buf.len() as u32).to_be_bytes());
    out.extend_from_slice(&ir_buf);

    // 4. Layer and Mask Information
    let mut layer_info = Vec::new();
    let layer_count = layers.len() as i16;
    layer_info.extend_from_slice(&layer_count.to_be_bytes());

    let mut all_channel_blobs: Vec<Vec<u8>> = Vec::with_capacity(layers.len() * 4);

    for (idx, layer) in layers.iter().enumerate() {
        let lw = layer.width as usize;
        let lh = layer.height as usize;
        let top = layer.top;
        let left = layer.left;
        let bottom = top + layer.height as i32;
        let right = left + layer.width as i32;

        layer_info.extend_from_slice(&top.to_be_bytes());
        layer_info.extend_from_slice(&left.to_be_bytes());
        layer_info.extend_from_slice(&bottom.to_be_bytes());
        layer_info.extend_from_slice(&right.to_be_bytes());
        layer_info.extend_from_slice(&4u16.to_be_bytes()); // 4 channels: -1 (A), 0 (R), 1 (G), 2 (B)

        // Split RGBA into planar A, R, G, B
        let npix = lw * lh;
        let mut ch_a = vec![0u8; npix];
        let mut ch_r = vec![0u8; npix];
        let mut ch_g = vec![0u8; npix];
        let mut ch_b = vec![0u8; npix];
        for i in 0..npix {
            let p = i * 4;
            if p + 3 < layer.rgba.len() {
                ch_r[i] = layer.rgba[p];
                ch_g[i] = layer.rgba[p + 1];
                ch_b[i] = layer.rgba[p + 2];
                ch_a[i] = layer.rgba[p + 3];
            }
        }

        let planes = [(-1i16, &ch_a), (0i16, &ch_r), (1i16, &ch_g), (2i16, &ch_b)];
        for (cid, plane) in planes {
            let encoded = encode_channel_rle(plane, lw, lh);
            layer_info.extend_from_slice(&cid.to_be_bytes());
            layer_info.extend_from_slice(&(encoded.len() as u32).to_be_bytes());
            all_channel_blobs.push(encoded);
        }

        // Blend mode signature & key
        layer_info.extend_from_slice(b"8BIM");
        layer_info.extend_from_slice(&layer.blend_key);
        let flags: u8 = if layer.visible { 0 } else { 2 };
        layer_info.extend_from_slice(&[layer.opacity, 0, flags, 0]);

        // Extra data field
        let mut extra = Vec::new();
        extra.extend_from_slice(&0u32.to_be_bytes()); // Layer mask data len
        extra.extend_from_slice(&0u32.to_be_bytes()); // Blending ranges len

        // ASCII Pascal name padded to 4 bytes
        let ascii_name: Vec<u8> = layer
            .name
            .chars()
            .take(255)
            .map(|c| if c.is_ascii() && !c.is_ascii_control() { c as u8 } else { b'?' })
            .collect();
        extra.push(ascii_name.len() as u8);
        extra.extend_from_slice(&ascii_name);
        let pascal_len = 1 + ascii_name.len();
        let pad = (4 - (pascal_len % 4)) % 4;
        extra.resize(extra.len() + pad, 0);

        // Tagged block: 'TySh' (Type Tool Object Setting for editable Photoshop text)
        if let Some(ref td) = layer.text {
            let mut tysh = build_tysh_block(td);
            let pad4 = (4 - (tysh.len() % 4)) % 4;
            if pad4 > 0 {
                tysh.resize(tysh.len() + pad4, 0);
            }
            extra.extend_from_slice(b"8BIM");
            extra.extend_from_slice(b"TySh");
            extra.extend_from_slice(&(tysh.len() as u32).to_be_bytes());
            extra.extend_from_slice(&tysh);
        }

        // Tagged block: 'luni' (Unicode UTF-16BE layer name)
        let utf16: Vec<u16> = layer.name.encode_utf16().collect();
        let luni_len = 4 + utf16.len() * 2;
        extra.extend_from_slice(b"8BIM");
        extra.extend_from_slice(b"luni");
        extra.extend_from_slice(&(luni_len as u32).to_be_bytes());
        extra.extend_from_slice(&(utf16.len() as u32).to_be_bytes());
        for u in utf16 {
            extra.extend_from_slice(&u.to_be_bytes());
        }
        if luni_len % 2 == 1 {
            extra.push(0);
        }

        // Tagged block: 'lyid' (Unique layer ID)
        extra.extend_from_slice(b"8BIM");
        extra.extend_from_slice(b"lyid");
        extra.extend_from_slice(&4u32.to_be_bytes());
        extra.extend_from_slice(&((idx as u32) + 1).to_be_bytes());

        // Tagged block: 'lfx2' (Object-based Layer Effects: Stroke / Drop Shadow / Outer Glow)
        if layer.stroke.map_or(false, |(_, sw)| sw > 0.0)
            || layer.shadow.is_some()
            || layer.glow.is_some()
        {
            let lfx2 = build_lfx2_effects_block(layer.stroke, layer.shadow, layer.glow);
            extra.extend_from_slice(b"8BIM");
            extra.extend_from_slice(b"lfx2");
            extra.extend_from_slice(&(lfx2.len() as u32).to_be_bytes());
            extra.extend_from_slice(&lfx2);
            if lfx2.len() % 2 == 1 {
                extra.push(0);
            }
        }

        // Tagged block: 'lsct' (Section Divider Setting for PSD Layer Folders)
        if let Some(ft) = layer.folder_type {
            extra.extend_from_slice(b"8BIM");
            extra.extend_from_slice(b"lsct");
            extra.extend_from_slice(&4u32.to_be_bytes());
            extra.extend_from_slice(&(ft as u32).to_be_bytes());
        }

        layer_info.extend_from_slice(&(extra.len() as u32).to_be_bytes());
        layer_info.extend_from_slice(&extra);
    }

    for blob in all_channel_blobs {
        layer_info.extend_from_slice(&blob);
    }
    if layer_info.len() % 2 == 1 {
        layer_info.push(0);
    }

    let mut layer_and_mask = Vec::with_capacity(8 + layer_info.len());
    layer_and_mask.extend_from_slice(&(layer_info.len() as u32).to_be_bytes());
    layer_and_mask.extend_from_slice(&layer_info);
    layer_and_mask.extend_from_slice(&0u32.to_be_bytes()); // Global layer mask info len

    out.extend_from_slice(&(layer_and_mask.len() as u32).to_be_bytes());
    out.extend_from_slice(&layer_and_mask);

    // 5. Image Data (merged composite RGB, PackBits RLE = 1)
    let w = width as usize;
    let h = height as usize;
    let npix = w * h;
    let mut comp_r = vec![0u8; npix];
    let mut comp_g = vec![0u8; npix];
    let mut comp_b = vec![0u8; npix];
    for i in 0..npix {
        let p = i * 4;
        if p + 2 < composite_rgba.len() {
            comp_r[i] = composite_rgba[p];
            comp_g[i] = composite_rgba[p + 1];
            comp_b[i] = composite_rgba[p + 2];
        }
    }

    out.extend_from_slice(&1u16.to_be_bytes()); // compression = 1 (RLE)
    let counts_pos = out.len();
    let total_rows = h * 3;
    out.resize(counts_pos + total_rows * 2, 0);
    let mut row_buf = Vec::with_capacity(w + 16);
    for (ch_idx, plane) in [&comp_r, &comp_g, &comp_b].iter().enumerate() {
        for y in 0..h {
            row_buf.clear();
            packbits_encode_row(&plane[y * w..(y + 1) * w], &mut row_buf);
            let row_slot = ch_idx * h + y;
            let rlen = row_buf.len() as u16;
            out[counts_pos + row_slot * 2..counts_pos + row_slot * 2 + 2]
                .copy_from_slice(&rlen.to_be_bytes());
            out.extend_from_slice(&row_buf);
        }
    }

    Ok(out)
}

fn read_u16(b: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 2 > b.len() {
        return Err("Unexpected EOF reading u16".into());
    }
    let v = u16::from_be_bytes([b[*pos], b[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_i16(b: &[u8], pos: &mut usize) -> Result<i16, String> {
    if *pos + 2 > b.len() {
        return Err("Unexpected EOF reading i16".into());
    }
    let v = i16::from_be_bytes([b[*pos], b[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(b: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > b.len() {
        return Err("Unexpected EOF reading u32".into());
    }
    let v = u32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_i32(b: &[u8], pos: &mut usize) -> Result<i32, String> {
    if *pos + 4 > b.len() {
        return Err("Unexpected EOF reading i32".into());
    }
    let v = i32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn decode_channel_blob(blob: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 {
        return Ok(Vec::new());
    }
    if blob.len() < 2 {
        return Err("Channel data too short".into());
    }
    let comp = u16::from_be_bytes([blob[0], blob[1]]);
    match comp {
        0 => {
            let expected = w * h;
            if blob.len() < 2 + expected {
                return Err("Raw channel data truncated".into());
            }
            Ok(blob[2..2 + expected].to_vec())
        }
        1 => {
            let mut pos = 2 + h * 2;
            if pos > blob.len() {
                return Err("RLE row table truncated".into());
            }
            let mut out = Vec::with_capacity(w * h);
            for y in 0..h {
                let row_len = u16::from_be_bytes([blob[2 + y * 2], blob[2 + y * 2 + 1]]) as usize;
                let row_end = pos + row_len;
                if row_end > blob.len() {
                    return Err("RLE scanline overrun".into());
                }
                let mut rpos = pos;
                let row = packbits_decode_row(blob, &mut rpos, w)?;
                out.extend_from_slice(&row);
                pos = row_end;
            }
            Ok(out)
        }
        other => Err(format!("Unsupported PSD channel compression mode: {other}")),
    }
}

/// Decode a PSD (8BPS v1, 8-bit RGB/RGBA) file into layers, composite, and optional Kroma metadata.
pub fn decode_psd(data: &[u8]) -> Result<ParsedPsd, String> {
    if data.len() < 26 || &data[0..4] != b"8BPS" {
        return Err("Not a valid PSD (8BPS) file".into());
    }
    let mut pos = 4usize;
    let ver = read_u16(data, &mut pos)?;
    if ver != 1 {
        return Err(format!("Unsupported PSD version: {ver}"));
    }
    pos += 6; // reserved
    let doc_channels = read_u16(data, &mut pos)? as usize;
    let height = read_u32(data, &mut pos)?;
    let width = read_u32(data, &mut pos)?;
    let depth = read_u16(data, &mut pos)?;
    let color_mode = read_u16(data, &mut pos)?;
    // Support 8-bit Grayscale (1), RGB (3), and CMYK (4)
    if depth != 8 || !matches!(color_mode, 1 | 3 | 4) {
        return Err(format!(
            "Unsupported PSD format (depth={depth}, mode={color_mode}); supported: 8-bit Grayscale, RGB, CMYK"
        ));
    }

    // Color Mode Data
    let cm_len = read_u32(data, &mut pos)? as usize;
    pos += cm_len;

    // Image Resources
    let ir_len = read_u32(data, &mut pos)? as usize;
    let ir_end = pos + ir_len;
    if ir_end > data.len() {
        return Err("Truncated PSD Image Resources".into());
    }
    let mut kroma_meta: Option<Vec<u8>> = None;
    let mut dpi: Option<f32> = None;
    while pos + 12 <= ir_end {
        if &data[pos..pos + 4] != b"8BIM" {
            break;
        }
        pos += 4;
        let res_id = read_u16(data, &mut pos)?;
        let name_len = data[pos] as usize;
        pos += 1 + name_len;
        if (1 + name_len) % 2 == 1 {
            pos += 1;
        }
        let block_len = read_u32(data, &mut pos)? as usize;
        let block_end = pos + block_len;
        if block_end > ir_end {
            break;
        }
        if res_id == PSD_RES_ID_RESOLUTION && block_len >= 16 {
            let h_fixed = u32::from_be_bytes([
                data[pos],
                data[pos + 1],
                data[pos + 2],
                data[pos + 3],
            ]);
            let h_unit = u16::from_be_bytes([data[pos + 4], data[pos + 5]]);
            let raw_res = h_fixed as f32 / 65536.0;
            if raw_res.is_finite() && raw_res > 0.0 {
                let ppi = if h_unit == 2 { raw_res * 2.54 } else { raw_res };
                dpi = Some((ppi * 100.0).round() / 100.0);
            }
        } else if res_id == KROMA_RES_ID {
            let mut dec = GzDecoder::new(&data[pos..block_end]);
            let mut raw = Vec::new();
            if dec.read_to_end(&mut raw).is_ok() && raw.starts_with(KROMA_META_MAGIC) {
                kroma_meta = Some(raw[KROMA_META_MAGIC.len()..].to_vec());
            }
        }
        pos = block_end + (block_len % 2);
    }
    pos = ir_end;

    // Layer and Mask Information
    let lm_len = read_u32(data, &mut pos)? as usize;
    let lm_end = pos + lm_len;
    if lm_end > data.len() {
        return Err("Truncated PSD Layer and Mask Info".into());
    }

    let mut layers = Vec::new();
    if lm_len > 4 {
        let li_len = read_u32(data, &mut pos)? as usize;
        let li_end = pos + li_len;
        if li_len > 2 && li_end <= lm_end {
            let lcnt = read_i16(data, &mut pos)?.unsigned_abs() as usize;
            struct LayerMeta {
                top: i32,
                left: i32,
                bottom: i32,
                right: i32,
                channels: Vec<(i16, usize)>,
                blend_key: [u8; 4],
                opacity: u8,
                visible: bool,
                name: String,
                folder_type: Option<u8>,
                stroke: Option<([u8; 4], f32)>,
                shadow: Option<PsdShadow>,
                glow: Option<PsdGlow>,
            }
            let mut metas = Vec::with_capacity(lcnt);
            for i in 0..lcnt {
                let top = read_i32(data, &mut pos)?;
                let left = read_i32(data, &mut pos)?;
                let bottom = read_i32(data, &mut pos)?;
                let right = read_i32(data, &mut pos)?;
                let nch = read_u16(data, &mut pos)? as usize;
                let mut chs = Vec::with_capacity(nch);
                for _ in 0..nch {
                    let cid = read_i16(data, &mut pos)?;
                    let clen = read_u32(data, &mut pos)? as usize;
                    chs.push((cid, clen));
                }
                if &data[pos..pos + 4] != b"8BIM" {
                    return Err(format!("Invalid blend signature on layer {i}"));
                }
                pos += 4;
                let mut blend_key = [0u8; 4];
                blend_key.copy_from_slice(&data[pos..pos + 4]);
                pos += 4;
                let opacity = data[pos];
                let _clip = data[pos + 1];
                let flags = data[pos + 2];
                pos += 4;
                let visible = (flags & 0x02) == 0;

                let extra_len = read_u32(data, &mut pos)? as usize;
                let extra_end = pos + extra_len;
                if extra_end > li_end {
                    return Err("Truncated layer extra data".into());
                }
                let mask_len = read_u32(data, &mut pos)? as usize;
                pos += mask_len;
                let blend_ranges_len = read_u32(data, &mut pos)? as usize;
                pos += blend_ranges_len;

                let nlen = data[pos] as usize;
                let ascii_name = String::from_utf8_lossy(&data[pos + 1..pos + 1 + nlen]).to_string();
                let pascal_len = 1 + nlen;
                let pad = (4 - (pascal_len % 4)) % 4;
                pos += pascal_len + pad;

                let mut unicode_name: Option<String> = None;
                let mut folder_type: Option<u8> = None;
                let mut stroke: Option<([u8; 4], f32)> = None;
                let mut shadow: Option<PsdShadow> = None;
                let mut glow: Option<PsdGlow> = None;
                while pos + 12 <= extra_end {
                    let sig = &data[pos..pos + 4];
                    if sig != b"8BIM" && sig != b"8B64" {
                        break;
                    }
                    let key = &data[pos + 4..pos + 8];
                    let tlen = u32::from_be_bytes([
                        data[pos + 8],
                        data[pos + 9],
                        data[pos + 10],
                        data[pos + 11],
                    ]) as usize;
                    let tstart = pos + 12;
                    let tend = tstart + tlen;
                    if tend > extra_end {
                        break;
                    }
                    if key == b"luni" && tlen >= 4 {
                        let ulen = u32::from_be_bytes([
                            data[tstart],
                            data[tstart + 1],
                            data[tstart + 2],
                            data[tstart + 3],
                        ]) as usize;
                        let max_u = ((tlen - 4) / 2).min(ulen);
                        let mut u16s = Vec::with_capacity(max_u);
                        for k in 0..max_u {
                            let off = tstart + 4 + k * 2;
                            u16s.push(u16::from_be_bytes([data[off], data[off + 1]]));
                        }
                        if let Ok(s) = String::from_utf16(&u16s) {
                            let trimmed = s.trim_end_matches('\0').to_string();
                            if !trimmed.is_empty() {
                                unicode_name = Some(trimmed);
                            }
                        }
                    } else if key == b"lsct" && tlen >= 4 {
                        let ft = u32::from_be_bytes([
                            data[tstart],
                            data[tstart + 1],
                            data[tstart + 2],
                            data[tstart + 3],
                        ]);
                        if matches!(ft, 1 | 2 | 3) {
                            folder_type = Some(ft as u8);
                        }
                    } else if key == b"lfx2" {
                        let fx = parse_lfx2_effects(&data[tstart..tend]);
                        stroke = fx.0;
                        shadow = fx.1;
                        glow = fx.2;
                    }
                    pos = tend + (tlen % 2);
                }
                pos = extra_end;

                metas.push(LayerMeta {
                    top,
                    left,
                    bottom,
                    right,
                    channels: chs,
                    blend_key,
                    opacity,
                    visible,
                    name: unicode_name.unwrap_or(ascii_name),
                    folder_type,
                    stroke,
                    shadow,
                    glow,
                });
            }

            // Decode channel pixel data for each layer
            for meta in metas {
                let lw = (meta.right - meta.left).max(0) as usize;
                let lh = (meta.bottom - meta.top).max(0) as usize;
                let npix = lw * lh;
                let mut ch_r = vec![0u8; npix];
                let mut ch_g = vec![0u8; npix];
                let mut ch_b = vec![0u8; npix];
                let mut ch_k = vec![0u8; npix];
                let mut ch_a = vec![255u8; npix];

                for (cid, clen) in meta.channels {
                    let blob_end = pos + clen;
                    if blob_end > li_end {
                        return Err("Truncated layer channel data".into());
                    }
                    let blob = &data[pos..blob_end];
                    pos = blob_end;
                    if npix > 0 {
                        let decoded = decode_channel_blob(blob, lw, lh)?;
                        match cid {
                            -1 => ch_a = decoded,
                            0 => ch_r = decoded,
                            1 => ch_g = decoded,
                            2 => ch_b = decoded,
                            3 => ch_k = decoded,
                            _ => {}
                        }
                    }
                }

                let mut rgba = vec![0u8; npix * 4];
                match color_mode {
                    1 => {
                        for i in 0..npix {
                            let p = i * 4;
                            let g = ch_r[i];
                            rgba[p] = g;
                            rgba[p + 1] = g;
                            rgba[p + 2] = g;
                            rgba[p + 3] = ch_a[i];
                        }
                    }
                    4 => {
                        for i in 0..npix {
                            let p = i * 4;
                            let [r, g, b] = adobe_cmyk_to_rgb(ch_r[i], ch_g[i], ch_b[i], ch_k[i]);
                            rgba[p] = r;
                            rgba[p + 1] = g;
                            rgba[p + 2] = b;
                            rgba[p + 3] = ch_a[i];
                        }
                    }
                    _ => {
                        for i in 0..npix {
                            let p = i * 4;
                            rgba[p] = ch_r[i];
                            rgba[p + 1] = ch_g[i];
                            rgba[p + 2] = ch_b[i];
                            rgba[p + 3] = ch_a[i];
                        }
                    }
                }

                layers.push(PsdLayer {
                    name: meta.name,
                    left: meta.left,
                    top: meta.top,
                    width: lw as u32,
                    height: lh as u32,
                    rgba,
                    opacity: meta.opacity,
                    blend_key: meta.blend_key,
                    visible: meta.visible,
                    stroke: meta.stroke,
                    shadow: meta.shadow,
                    glow: meta.glow,
                    text: None,
                    folder_type: meta.folder_type,
                });
            }
        }
    }
    pos = lm_end;

    // Image Data (merged composite)
    let w = width as usize;
    let h = height as usize;
    let npix = w * h;
    let mut composite_rgba = vec![255u8; npix * 4];
    if pos + 2 <= data.len() {
        let comp_mode = read_u16(data, &mut pos)?;
        let ch_count = doc_channels.min(if color_mode == 4 { 5 } else { 4 });
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(ch_count);
        match comp_mode {
            0 => {
                for _ in 0..ch_count {
                    if pos + npix <= data.len() {
                        planes.push(data[pos..pos + npix].to_vec());
                        pos += npix;
                    }
                }
            }
            1 => {
                let total_rows = h * doc_channels;
                if pos + total_rows * 2 <= data.len() {
                    let mut row_lens = Vec::with_capacity(total_rows);
                    for _ in 0..total_rows {
                        row_lens.push(read_u16(data, &mut pos)? as usize);
                    }
                    for ch_idx in 0..ch_count {
                        let mut plane = Vec::with_capacity(npix);
                        for y in 0..h {
                            let rlen = row_lens[ch_idx * h + y];
                            let rend = pos + rlen;
                            if rend > data.len() {
                                break;
                            }
                            let mut rpos = pos;
                            let row = packbits_decode_row(data, &mut rpos, w)?;
                            plane.extend_from_slice(&row);
                            pos = rend;
                        }
                        if plane.len() == npix {
                            planes.push(plane);
                        }
                    }
                }
            }
            _ => {}
        }
        if color_mode == 1 && !planes.is_empty() {
            for i in 0..npix {
                let p = i * 4;
                let g = planes[0][i];
                composite_rgba[p] = g;
                composite_rgba[p + 1] = g;
                composite_rgba[p + 2] = g;
                composite_rgba[p + 3] = if planes.len() >= 2 { planes[1][i] } else { 255 };
            }
        } else if color_mode == 4 && planes.len() >= 4 {
            for i in 0..npix {
                let p = i * 4;
                let [r, g, b] = adobe_cmyk_to_rgb(planes[0][i], planes[1][i], planes[2][i], planes[3][i]);
                composite_rgba[p] = r;
                composite_rgba[p + 1] = g;
                composite_rgba[p + 2] = b;
                composite_rgba[p + 3] = if planes.len() >= 5 { planes[4][i] } else { 255 };
            }
        } else if planes.len() >= 3 {
            for i in 0..npix {
                let p = i * 4;
                composite_rgba[p] = planes[0][i];
                composite_rgba[p + 1] = planes[1][i];
                composite_rgba[p + 2] = planes[2][i];
                composite_rgba[p + 3] = if planes.len() >= 4 { planes[3][i] } else { 255 };
            }
        }
    }

    Ok(ParsedPsd {
        width,
        height,
        layers,
        composite_rgba,
        dpi,
        kroma_meta,
    })
}

fn write_desc_key(out: &mut Vec<u8>, key: &[u8]) {
    if key.len() == 4 {
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(key);
    } else {
        out.extend_from_slice(&(key.len() as u32).to_be_bytes());
        out.extend_from_slice(key);
    }
}

fn write_desc_header(out: &mut Vec<u8>, class_id: &[u8], item_count: u32) {
    // Photoshop Descriptor header: 1-code-unit UTF-16 NULL name (00000001 0000)
    out.extend_from_slice(&[0, 0, 0, 1, 0, 0]);
    write_desc_key(out, class_id);
    out.extend_from_slice(&item_count.to_be_bytes());
}

fn write_desc_header_explicit_class(out: &mut Vec<u8>, class_id: &[u8], item_count: u32) {
    out.extend_from_slice(&[0, 0, 0, 1, 0, 0]);
    out.extend_from_slice(&(class_id.len() as u32).to_be_bytes());
    out.extend_from_slice(class_id);
    out.extend_from_slice(&item_count.to_be_bytes());
}

fn write_desc_enum(out: &mut Vec<u8>, key: &[u8], type_id: &[u8], val_id: &[u8]) {
    write_desc_key(out, key);
    out.extend_from_slice(b"enum");
    write_desc_key(out, type_id);
    write_desc_key(out, val_id);
}

fn write_desc_doub(out: &mut Vec<u8>, key: &[u8], val: f64) {
    write_desc_key(out, key);
    out.extend_from_slice(b"doub");
    out.extend_from_slice(&val.to_be_bytes());
}

fn write_desc_untf(out: &mut Vec<u8>, key: &[u8], unit: &[u8; 4], val: f64) {
    write_desc_key(out, key);
    out.extend_from_slice(b"UntF");
    out.extend_from_slice(unit);
    out.extend_from_slice(&val.to_be_bytes());
}

fn write_desc_bool(out: &mut Vec<u8>, key: &[u8], val: bool) {
    write_desc_key(out, key);
    out.extend_from_slice(b"bool");
    out.push(if val { 1 } else { 0 });
}

/// Convert Adobe PSD inverted CMYK bytes (255 = 0% ink, 0 = 100% ink) to sRGB.
fn adobe_cmyk_to_rgb(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    let kf = k as f32 / 255.0;
    let r = (c as f32 / 255.0) * kf;
    let g = (m as f32 / 255.0) * kf;
    let b = (y as f32 / 255.0) * kf;
    [
        (r * 255.0).round().clamp(0.0, 255.0) as u8,
        (g * 255.0).round().clamp(0.0, 255.0) as u8,
        (b * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

fn write_desc_rgbc(out: &mut Vec<u8>, color: [u8; 4]) {
    write_desc_key(out, b"Clr ");
    out.extend_from_slice(b"Objc");
    write_desc_header(out, b"RGBC", 3);
    write_desc_doub(out, b"Rd  ", color[0] as f64);
    write_desc_doub(out, b"Grn ", color[1] as f64);
    write_desc_doub(out, b"Bl  ", color[2] as f64);
}

/// Build a PSD `lfx2` (Object-based Layer Effects) tagged block containing any combination
/// of Stroke (`FrFX`), Drop Shadow (`DrSh`), and Outer Glow (`OrGl`).
pub fn build_lfx2_effects_block(
    stroke: Option<([u8; 4], f32)>,
    shadow: Option<PsdShadow>,
    glow: Option<PsdGlow>,
) -> Vec<u8> {
    let has_stroke = stroke.map_or(false, |(_, sw)| sw > 0.0);
    let count = 2u32 + has_stroke as u32 + shadow.is_some() as u32 + glow.is_some() as u32;
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&16u32.to_be_bytes());
    write_desc_header(&mut out, b"lfx2", count);

    write_desc_untf(&mut out, b"Scl ", b"#Prc", 100.0);
    write_desc_bool(&mut out, b"masterFXSwitch", true);

    if let Some((stroke_color, stroke_w)) = stroke {
        if stroke_w > 0.0 {
            write_desc_key(&mut out, b"FrFX");
            out.extend_from_slice(b"Objc");
            write_desc_header(&mut out, b"FrFX", 7);
            write_desc_bool(&mut out, b"enab", true);
            write_desc_enum(&mut out, b"Styl", b"FStl", b"OutF");
            write_desc_enum(&mut out, b"PntT", b"FrFl", b"SClr");
            write_desc_enum(&mut out, b"Md  ", b"BlnM", b"Nrml");
            write_desc_untf(
                &mut out,
                b"Opct",
                b"#Prc",
                (stroke_color[3] as f64 / 255.0) * 100.0,
            );
            write_desc_untf(&mut out, b"Sz  ", b"#Pxl", stroke_w as f64);
            write_desc_rgbc(&mut out, stroke_color);
        }
    }

    if let Some(sh) = shadow {
        let dist = ((sh.dx as f64).powi(2) + (sh.dy as f64).powi(2)).sqrt();
        // Photoshop shadow angle: direction light comes FROM (opposite of offset)
        let angle_deg = (-sh.dy as f64).atan2(-sh.dx as f64).to_degrees();
        write_desc_key(&mut out, b"DrSh");
        out.extend_from_slice(b"Objc");
        write_desc_header(&mut out, b"DrSh", 9);
        write_desc_bool(&mut out, b"enab", true);
        write_desc_enum(&mut out, b"Md  ", b"BlnM", b"Mltp");
        write_desc_rgbc(&mut out, sh.color);
        write_desc_untf(&mut out, b"Opct", b"#Prc", (sh.color[3] as f64 / 255.0) * 100.0);
        write_desc_bool(&mut out, b"uglg", false);
        write_desc_untf(&mut out, b"lagl", b"#Ang", angle_deg);
        write_desc_untf(&mut out, b"Dstn", b"#Pxl", dist);
        write_desc_untf(&mut out, b"Ckmt", b"#Pxl", 0.0);
        write_desc_untf(&mut out, b"blur", b"#Pxl", (sh.blur * 2.0).max(0.0) as f64);
    }

    if let Some(gl) = glow {
        write_desc_key(&mut out, b"OrGl");
        out.extend_from_slice(b"Objc");
        write_desc_header(&mut out, b"OrGl", 6);
        write_desc_bool(&mut out, b"enab", true);
        write_desc_enum(&mut out, b"Md  ", b"BlnM", b"Scrn");
        write_desc_rgbc(&mut out, gl.color);
        write_desc_untf(&mut out, b"Opct", b"#Prc", (gl.color[3] as f64 / 255.0) * 100.0);
        write_desc_untf(&mut out, b"Ckmt", b"#Pxl", 0.0);
        write_desc_untf(&mut out, b"blur", b"#Pxl", (gl.blur * 2.0).max(0.0) as f64);
    }

    out
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_f64_after(hay: &[u8], tag: &[u8]) -> Option<f64> {
    let idx = find_subslice(hay, tag)?;
    let start = idx + tag.len();
    if start + 8 > hay.len() {
        return None;
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&hay[start..start + 8]);
    Some(f64::from_be_bytes(b))
}

fn read_desc_rgbc(sub: &[u8]) -> Option<[u8; 3]> {
    let clr_idx = find_subslice(sub, b"Clr Objc")?;
    let clr = &sub[clr_idx..];
    let r = read_f64_after(clr, b"Rd  doub").unwrap_or(0.0).round().clamp(0.0, 255.0) as u8;
    let g = read_f64_after(clr, b"Grn doub").unwrap_or(0.0).round().clamp(0.0, 255.0) as u8;
    let b = read_f64_after(clr, b"Bl  doub").unwrap_or(0.0).round().clamp(0.0, 255.0) as u8;
    Some([r, g, b])
}

fn is_fx_enabled(sub: &[u8]) -> bool {
    match find_subslice(sub, b"enabbool") {
        Some(en_idx) => {
            let b_pos = en_idx + b"enabbool".len();
            b_pos < sub.len() && sub[b_pos] != 0
        }
        None => true,
    }
}

/// Slice from `marker` until the next top-level effect tag (so lookups stay inside one effect).
fn effect_slice<'a>(lfx: &'a [u8], marker: &[u8]) -> Option<&'a [u8]> {
    let start = find_subslice(lfx, marker)?;
    let tail = &lfx[start + marker.len()..];
    let mut end = tail.len();
    for other in [b"FrFXObjc", b"DrShObjc", b"OrGlObjc", b"IrShObjc", b"IrGlObjc", b"ebblObjc", b"SoFiObjc", b"GrFlObjc", b"ChFXObjc"] {
        if let Some(pos) = find_subslice(tail, other) {
            if pos < end {
                end = pos;
            }
        }
    }
    Some(&lfx[start..start + marker.len() + end])
}

/// Parse enabled Stroke (`FrFX`), Drop Shadow (`DrSh`), and Outer Glow (`OrGl`) from `lfx2`.
pub fn parse_lfx2_effects(lfx: &[u8]) -> (Option<([u8; 4], f32)>, Option<PsdShadow>, Option<PsdGlow>) {
    if let Some(idx) = find_subslice(lfx, b"masterFXSwitchbool") {
        let b_pos = idx + b"masterFXSwitchbool".len();
        if b_pos < lfx.len() && lfx[b_pos] == 0 {
            return (None, None, None);
        }
    }

    let stroke = effect_slice(lfx, b"FrFXObjc").and_then(|sub| {
        if !is_fx_enabled(sub) {
            return None;
        }
        let sz = read_f64_after(sub, b"Sz  UntF#Pxl")? as f32;
        if sz <= 0.0 {
            return None;
        }
        let opct = read_f64_after(sub, b"OpctUntF#Prc").unwrap_or(100.0);
        let alpha = ((opct / 100.0) * 255.0).round().clamp(0.0, 255.0) as u8;
        let [r, g, b] = read_desc_rgbc(sub)?;
        Some(([r, g, b, alpha], sz))
    });

    let shadow = effect_slice(lfx, b"DrShObjc").and_then(|sub| {
        if !is_fx_enabled(sub) {
            return None;
        }
        let opct = read_f64_after(sub, b"OpctUntF#Prc").unwrap_or(75.0);
        let alpha = ((opct / 100.0) * 255.0).round().clamp(0.0, 255.0) as u8;
        let [r, g, b] = read_desc_rgbc(sub)?;
        let angle_deg = read_f64_after(sub, b"laglUntF#Ang").unwrap_or(120.0);
        let dist = read_f64_after(sub, b"DstnUntF#Pxl").unwrap_or(0.0);
        let blur = (read_f64_after(sub, b"blurUntF#Pxl").unwrap_or(0.0) * 0.5) as f32;
        let rad = angle_deg.to_radians();
        let dx = (-rad.cos() * dist).round() as i32;
        let dy = (-rad.sin() * dist).round() as i32;
        Some(PsdShadow {
            color: [r, g, b, alpha],
            dx,
            dy,
            blur,
        })
    });

    let glow = effect_slice(lfx, b"OrGlObjc").and_then(|sub| {
        if !is_fx_enabled(sub) {
            return None;
        }
        let opct = read_f64_after(sub, b"OpctUntF#Prc").unwrap_or(75.0);
        let alpha = ((opct / 100.0) * 255.0).round().clamp(0.0, 255.0) as u8;
        let [r, g, b] = read_desc_rgbc(sub)?;
        let blur = (read_f64_after(sub, b"blurUntF#Pxl").unwrap_or(0.0) * 0.5) as f32;
        Some(PsdGlow {
            color: [r, g, b, alpha],
            blur,
        })
    });

    (stroke, shadow, glow)
}

/// Append a PDF-style UTF-16BE string with BOM (`(\xfe\xff...)`) and escaped `\`, `(`, `)`, `\r`, `\n`.
fn push_ed_utf16(out: &mut Vec<u8>, s: &str) {
    out.push(b'(');
    out.push(0xFE);
    out.push(0xFF);
    for u in s.encode_utf16() {
        for b in u.to_be_bytes() {
            match b {
                b'\\' | b'(' | b')' => {
                    out.push(b'\\');
                    out.push(b);
                }
                _ => out.push(b),
            }
        }
    }
    out.push(b')');
}

fn push_ed_resources(
    out: &mut Vec<u8>,
    section_name: &str,
    font_ps: &str,
    font_script: u8,
    font_type: u8,
    latin_fallback: Option<&str>,
) {
    out.extend_from_slice(format!("\t/{section_name}\n\t<<\n").as_bytes());
    out.extend_from_slice(b"\t\t/KinsokuSet [\n\t\t<<\n\t\t\t/Name ");
    push_ed_utf16(out, "PhotoshopKinsokuHard");
    out.extend_from_slice(b"\n\t\t\t/NoStart ");
    push_ed_utf16(out, "、。，．・：；？！ー―’”）〕］｝〉》」』】ヽヾゝゞ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ゛゜?!)]},.:;℃℉¢％‰");
    out.extend_from_slice(b"\n\t\t\t/NoEnd ");
    push_ed_utf16(out, "‘“（〔［｛〈《「『【([{￥＄£＠§〒＃");
    out.extend_from_slice(b"\n\t\t\t/Keep ");
    push_ed_utf16(out, "―‥");
    out.extend_from_slice(b"\n\t\t\t/Hanging ");
    push_ed_utf16(out, "、。.,");
    out.extend_from_slice(b"\n\t\t>>\n\t\t<<\n\t\t\t/Name ");
    push_ed_utf16(out, "PhotoshopKinsokuSoft");
    out.extend_from_slice(b"\n\t\t\t/NoStart ");
    push_ed_utf16(out, "、。，．・：；？！’”）〕］｝〉》」』】ヽヾゝゞ々");
    out.extend_from_slice(b"\n\t\t\t/NoEnd ");
    push_ed_utf16(out, "‘“（〔［｛〈《「『【");
    out.extend_from_slice(b"\n\t\t\t/Keep ");
    push_ed_utf16(out, "―‥");
    out.extend_from_slice(b"\n\t\t\t/Hanging ");
    push_ed_utf16(out, "、。.,");
    out.extend_from_slice(b"\n\t\t>>\n\t\t]\n\t\t/MojiKumiSet [\n");
    for i in 1..=4 {
        out.extend_from_slice(b"\t\t<<\n\t\t\t/InternalName ");
        push_ed_utf16(out, &format!("Photoshop6MojiKumiSet{i}"));
        out.extend_from_slice(b"\n\t\t>>\n");
    }
    out.extend_from_slice(
        b"\t\t]\n\t\t/TheNormalStyleSheet 0\n\t\t/TheNormalParagraphSheet 0\n\t\t/ParagraphSheetSet [\n\t\t<<\n\t\t\t/Name ",
    );
    push_ed_utf16(out, "Normal RGB");
    out.extend_from_slice(
        b"\n\t\t\t/DefaultStyleSheet 0\n\t\t\t/Properties\n\t\t\t<<\n\t\t\t\t/Justification 0\n\t\t\t\t/FirstLineIndent 0.0\n\t\t\t\t/StartIndent 0.0\n\t\t\t\t/EndIndent 0.0\n\t\t\t\t/SpaceBefore 0.0\n\t\t\t\t/SpaceAfter 0.0\n\t\t\t\t/AutoHyphenate true\n\t\t\t\t/HyphenatedWordSize 6\n\t\t\t\t/PreHyphen 2\n\t\t\t\t/PostHyphen 2\n\t\t\t\t/ConsecutiveHyphens 8\n\t\t\t\t/Zone 36.0\n\t\t\t\t/WordSpacing [ .8 1.0 1.33 ]\n\t\t\t\t/LetterSpacing [ 0.0 0.0 0.0 ]\n\t\t\t\t/GlyphSpacing [ 1.0 1.0 1.0 ]\n\t\t\t\t/AutoLeading 1.2\n\t\t\t\t/LeadingType 0\n\t\t\t\t/Hanging false\n\t\t\t\t/Burasagari false\n\t\t\t\t/KinsokuOrder 0\n\t\t\t\t/EveryLineComposer false\n\t\t\t>>\n\t\t>>\n\t\t]\n\t\t/StyleSheetSet [\n\t\t<<\n\t\t\t/Name ",
    );
    push_ed_utf16(out, "Normal RGB");
    out.extend_from_slice(
        b"\n\t\t\t/StyleSheetData\n\t\t\t<<\n\t\t\t\t/Font 1\n\t\t\t\t/FontSize 12.0\n\t\t\t\t/FauxBold false\n\t\t\t\t/FauxItalic false\n\t\t\t\t/AutoLeading true\n\t\t\t\t/Leading 0.0\n\t\t\t\t/HorizontalScale 1.0\n\t\t\t\t/VerticalScale 1.0\n\t\t\t\t/Tracking 0\n\t\t\t\t/AutoKerning true\n\t\t\t\t/Kerning 0\n\t\t\t\t/BaselineShift 0.0\n\t\t\t\t/FontCaps 0\n\t\t\t\t/FontBaseline 0\n\t\t\t\t/Underline false\n\t\t\t\t/Strikethrough false\n\t\t\t\t/Ligatures true\n\t\t\t\t/DLigatures false\n\t\t\t\t/BaselineDirection 2\n\t\t\t\t/Tsume 0.0\n\t\t\t\t/StyleRunAlignment 2\n\t\t\t\t/Language 0\n\t\t\t\t/NoBreak false\n\t\t\t\t/FillColor\n\t\t\t\t<<\n\t\t\t\t\t/Type 1\n\t\t\t\t\t/Values [ 1.0 0.0 0.0 0.0 ]\n\t\t\t\t>>\n\t\t\t\t/StrokeColor\n\t\t\t\t<<\n\t\t\t\t\t/Type 1\n\t\t\t\t\t/Values [ 1.0 0.0 0.0 0.0 ]\n\t\t\t\t>>\n\t\t\t\t/FillFlag true\n\t\t\t\t/StrokeFlag false\n\t\t\t\t/FillFirst true\n\t\t\t\t/YUnderline 1\n\t\t\t\t/OutlineWidth 1.0\n\t\t\t\t/CharacterDirection 0\n\t\t\t\t/HindiNumbers false\n\t\t\t\t/Kashida 1\n\t\t\t\t/DiacriticPos 2\n\t\t\t>>\n\t\t>>\n\t\t]\n\t\t/FontSet [\n\t\t<<\n\t\t\t/Name ",
    );
    push_ed_utf16(out, "AdobeInvisFont");
    out.extend_from_slice(
        b"\n\t\t\t/Script 0\n\t\t\t/FontType 0\n\t\t\t/Synthetic 0\n\t\t>>\n\t\t<<\n\t\t\t/Name ",
    );
    push_ed_utf16(out, font_ps);
    out.extend_from_slice(
        format!(
            "\n\t\t\t/Script {font_script}\n\t\t\t/FontType {font_type}\n\t\t\t/Synthetic 0\n\t\t>>\n"
        )
        .as_bytes(),
    );
    if let Some(fb) = latin_fallback {
        out.extend_from_slice(b"\t\t<<\n\t\t\t/Name ");
        push_ed_utf16(out, fb);
        out.extend_from_slice(b"\n\t\t\t/Script 0\n\t\t\t/FontType 1\n\t\t\t/Synthetic 0\n\t\t>>\n");
    }
    out.extend_from_slice(
        b"\t\t]\n\t\t/SuperscriptSize .583\n\t\t/SuperscriptPosition .333\n\t\t/SubscriptSize .583\n\t\t/SubscriptPosition .333\n\t\t/SmallCapSize .7\n\t>>\n",
    );
}

fn build_engine_data(td: &PsdTextData) -> Vec<u8> {
    let text_cr = format!("{}\r", td.text.replace("\r\n", "\r").replace('\n', "\r"));
    let run_len = text_cr.encode_utf16().count();
    let a = (td.color[3] as f64) / 255.0;
    let r = (td.color[0] as f64) / 255.0;
    let g = (td.color[1] as f64) / 255.0;
    let b = (td.color[2] as f64) / 255.0;
    let auto_leading = if td.leading_pt <= 0.0 { "true" } else { "false" };
    let leading_val = if td.leading_pt <= 0.0 { 0.01 } else { td.leading_pt };
    let font_script: u8 = if td.is_rtl { 5 } else { 0 };
    let base_lang: u8 = if td.is_rtl { 14 } else { 0 };
    let char_dir: u8 = if td.is_rtl { 2 } else { 0 };

    // Build one ParagraphSheet run per `\r`-terminated line (required by Photoshop 2023 for multi-line text).
    let mut para_lens: Vec<usize> = Vec::new();
    let mut p_cur = 0usize;
    for ch in text_cr.chars() {
        p_cur += ch.len_utf16();
        if ch == '\r' {
            para_lens.push(p_cur);
            p_cur = 0;
        }
    }
    if p_cur > 0 {
        para_lens.push(p_cur);
    }
    if para_lens.is_empty() {
        para_lens.push(run_len);
    }
    let mut para_array_str = String::new();
    let mut para_lens_str = String::new();
    for plen in &para_lens {
        if !para_lens_str.is_empty() {
            para_lens_str.push(' ');
        }
        para_lens_str.push_str(&plen.to_string());
        para_array_str.push_str(&format!(
            "\t\t\t<<\n\t\t\t\t/ParagraphSheet\n\t\t\t\t<<\n\t\t\t\t\t/DefaultStyleSheet 0\n\t\t\t\t\t/Properties\n\t\t\t\t\t<<\n\t\t\t\t\t\t/Justification {}\n\t\t\t\t\t\t/FirstLineIndent 0.0\n\t\t\t\t\t\t/StartIndent 0.0\n\t\t\t\t\t\t/EndIndent 0.0\n\t\t\t\t\t\t/SpaceBefore 0.0\n\t\t\t\t\t\t/SpaceAfter 0.0\n\t\t\t\t\t\t/AutoHyphenate false\n\t\t\t\t\t\t/HyphenatedWordSize 6\n\t\t\t\t\t\t/PreHyphen 2\n\t\t\t\t\t\t/PostHyphen 2\n\t\t\t\t\t\t/ConsecutiveHyphens 8\n\t\t\t\t\t\t/Zone 36.0\n\t\t\t\t\t\t/WordSpacing [ .8 1.0 1.33 ]\n\t\t\t\t\t\t/LetterSpacing [ 0.0 0.0 0.0 ]\n\t\t\t\t\t\t/GlyphSpacing [ 1.0 1.0 1.0 ]\n\t\t\t\t\t\t/AutoLeading 1.2\n\t\t\t\t\t\t/LeadingType 0\n\t\t\t\t\t\t/Hanging false\n\t\t\t\t\t\t/Burasagari false\n\t\t\t\t\t\t/KinsokuOrder 0\n\t\t\t\t\t\t/EveryLineComposer false\n\t\t\t\t\t>>\n\t\t\t\t>>\n\t\t\t\t/Adjustments\n\t\t\t\t<<\n\t\t\t\t\t/Axis [ 1.0 0.0 1.0 ]\n\t\t\t\t\t/XY [ 0.0 0.0 ]\n\t\t\t\t>>\n\t\t\t>>\n",
            td.justification
        ));
    }

    // Split mixed RTL+Latin text into separate StyleRuns so Persian fonts without Latin glyphs
    // use a clean Latin fallback font (`ArialMT`) in Photoshop too. Spaces immediately before
    // or after Latin words stay in the Latin run so Photoshop preserves the word gap at the
    // RTL/LTR BiDi boundary.
    let chars: Vec<char> = text_cr.chars().collect();
    let has_latin = td.is_rtl && chars.iter().any(|c| c.is_ascii_alphabetic());
    let latin_fallback = if has_latin { Some("ArialMT") } else { None };
    let mut style_runs: Vec<(u8, u8, usize)> = Vec::new(); // (font_idx, lang, utf16_len)
    if has_latin {
        let mut cur_latin: Option<bool> = None;
        let mut cur_u16 = 0usize;
        for (i, &ch) in chars.iter().enumerate() {
            let next_is_latin = chars
                .get(i + 1)
                .map_or(false, |nc| nc.is_ascii_alphabetic() || nc.is_ascii_digit());
            let is_lat = if ch.is_ascii_alphabetic() || ch.is_ascii_digit() {
                true
            } else if ch == ' ' {
                cur_latin.unwrap_or(false) || next_is_latin
            } else if ch == '\r' || ch == '-' || ch == '_' || ch == '.' {
                cur_latin.unwrap_or(false)
            } else {
                false
            };
            let clen = ch.len_utf16();
            match cur_latin {
                None => {
                    cur_latin = Some(is_lat);
                    cur_u16 = clen;
                }
                Some(prev) if prev == is_lat => {
                    cur_u16 += clen;
                }
                Some(prev) => {
                    style_runs.push(if prev { (2, 0, cur_u16) } else { (1, 14, cur_u16) });
                    cur_latin = Some(is_lat);
                    cur_u16 = clen;
                }
            }
        }
        if cur_u16 > 0 {
            let prev = cur_latin.unwrap_or(false);
            style_runs.push(if prev { (2, 0, cur_u16) } else { (1, 14, cur_u16) });
        }
    } else {
        style_runs.push((1, base_lang, run_len));
    }

    let mut style_array_str = String::new();
    let mut style_lens_str = String::new();
    for (fidx, lang, slen) in &style_runs {
        if !style_lens_str.is_empty() {
            style_lens_str.push(' ');
        }
        style_lens_str.push_str(&slen.to_string());
        style_array_str.push_str(&format!(
            "\t\t\t<<\n\t\t\t\t/StyleSheet\n\t\t\t\t<<\n\t\t\t\t\t/StyleSheetData\n\t\t\t\t\t<<\n\t\t\t\t\t\t/Font {fidx}\n\t\t\t\t\t\t/FontSize {:.5}\n\t\t\t\t\t\t/FauxBold false\n\t\t\t\t\t\t/FauxItalic false\n\t\t\t\t\t\t/AutoLeading {auto_leading}\n\t\t\t\t\t\t/Leading {leading_val:.2}\n\t\t\t\t\t\t/HorizontalScale 1.0\n\t\t\t\t\t\t/VerticalScale 1.0\n\t\t\t\t\t\t/Tracking {}\n\t\t\t\t\t\t/AutoKerning true\n\t\t\t\t\t\t/Kerning 0\n\t\t\t\t\t\t/BaselineShift 0.0\n\t\t\t\t\t\t/FontCaps 0\n\t\t\t\t\t\t/FontBaseline 0\n\t\t\t\t\t\t/Underline false\n\t\t\t\t\t\t/Strikethrough false\n\t\t\t\t\t\t/Ligatures true\n\t\t\t\t\t\t/DLigatures false\n\t\t\t\t\t\t/BaselineDirection 1\n\t\t\t\t\t\t/Tsume 0.0\n\t\t\t\t\t\t/StyleRunAlignment 2\n\t\t\t\t\t\t/Language {lang}\n\t\t\t\t\t\t/NoBreak false\n\t\t\t\t\t\t/FillColor\n\t\t\t\t\t\t<<\n\t\t\t\t\t\t\t/Type 1\n\t\t\t\t\t\t\t/Values [ {a:.5} {r:.5} {g:.5} {b:.5} ]\n\t\t\t\t\t\t>>\n\t\t\t\t\t\t/StrokeColor\n\t\t\t\t\t\t<<\n\t\t\t\t\t\t\t/Type 1\n\t\t\t\t\t\t\t/Values [ 1.0 0.0 0.0 0.0 ]\n\t\t\t\t\t\t>>\n\t\t\t\t\t\t/YUnderline 1\n\t\t\t\t\t\t/CharacterDirection {cdir}\n\t\t\t\t\t\t/HindiNumbers false\n\t\t\t\t\t\t/Kashida 1\n\t\t\t\t\t>>\n\t\t\t\t>>\n\t\t\t>>\n",
            td.size_pt,
            td.tracking,
            cdir = if *fidx == 1 { char_dir } else { 0 }
        ));
    }

    let mut out = Vec::with_capacity(9600);
    out.extend_from_slice(b"\n\n<<\n\t/EngineDict\n\t<<\n\t\t/Editor\n\t\t<<\n\t\t\t/Text ");
    push_ed_utf16(&mut out, &text_cr);
    out.extend_from_slice(
        format!(
            "\n\t\t>>\n\t\t/ParagraphRun\n\t\t<<\n\t\t\t/DefaultRunData\n\t\t\t<<\n\t\t\t\t/ParagraphSheet\n\t\t\t\t<<\n\t\t\t\t\t/DefaultStyleSheet 0\n\t\t\t\t\t/Properties\n\t\t\t\t\t<<\n\t\t\t\t\t>>\n\t\t\t\t>>\n\t\t\t\t/Adjustments\n\t\t\t\t<<\n\t\t\t\t\t/Axis [ 1.0 0.0 1.0 ]\n\t\t\t\t\t/XY [ 0.0 0.0 ]\n\t\t\t\t>>\n\t\t\t>>\n\t\t\t/RunArray [\n{para_array_str}\t\t\t]\n\t\t\t/RunLengthArray [ {para_lens_str} ]\n\t\t\t/IsJoinable 1\n\t\t>>\n\t\t/StyleRun\n\t\t<<\n\t\t\t/DefaultRunData\n\t\t\t<<\n\t\t\t\t/StyleSheet\n\t\t\t\t<<\n\t\t\t\t\t/StyleSheetData\n\t\t\t\t\t<<\n\t\t\t\t\t>>\n\t\t\t\t>>\n\t\t\t>>\n\t\t\t/RunArray [\n{style_array_str}\t\t\t]\n\t\t\t/RunLengthArray [ {style_lens_str} ]\n\t\t\t/IsJoinable 2\n\t\t>>\n\t\t/GridInfo\n\t\t<<\n\t\t\t/GridIsOn false\n\t\t\t/ShowGrid false\n\t\t\t/GridSize 18.0\n\t\t\t/GridLeading 22.0\n\t\t\t/GridColor\n\t\t\t<<\n\t\t\t\t/Type 1\n\t\t\t\t/Values [ 0.0 0.0 0.0 1.0 ]\n\t\t\t>>\n\t\t\t/GridLeadingFillColor\n\t\t\t<<\n\t\t\t\t/Type 1\n\t\t\t\t/Values [ 0.0 0.0 0.0 1.0 ]\n\t\t\t>>\n\t\t\t/AlignLineHeightToGridFlags false\n\t\t>>\n\t\t/AntiAlias 4\n\t\t/UseFractionalGlyphWidths true\n\t\t/Rendered\n\t\t<<\n\t\t\t/Version 1\n\t\t\t/Shapes\n\t\t\t<<\n\t\t\t\t/WritingDirection 0\n\t\t\t\t/Children [\n\t\t\t\t<<\n\t\t\t\t\t/ShapeType 0\n\t\t\t\t\t/Procession 0\n\t\t\t\t\t/Lines\n\t\t\t\t\t<<\n\t\t\t\t\t\t/WritingDirection 0\n\t\t\t\t\t\t/Children [ ]\n\t\t\t\t\t>>\n\t\t\t\t\t/Cookie\n\t\t\t\t\t<<\n\t\t\t\t\t\t/Photoshop\n\t\t\t\t\t\t<<\n\t\t\t\t\t\t\t/ShapeType 0\n\t\t\t\t\t\t\t/PointBase [ 0.0 0.0 ]\n\t\t\t\t\t\t\t/Base\n\t\t\t\t\t\t\t<<\n\t\t\t\t\t\t\t\t/ShapeType 0\n\t\t\t\t\t\t\t\t/TransformPoint0 [ 1.0 0.0 ]\n\t\t\t\t\t\t\t\t/TransformPoint1 [ 0.0 1.0 ]\n\t\t\t\t\t\t\t\t/TransformPoint2 [ 0.0 0.0 ]\n\t\t\t\t\t\t\t>>\n\t\t\t\t\t\t>>\n\t\t\t\t\t>>\n\t\t\t\t>>\n\t\t\t\t]\n\t\t\t>>\n\t\t>>\n\t>>\n"
        )
        .as_bytes(),
    );
    push_ed_resources(&mut out, "ResourceDict", &td.font_ps_name, font_script, td.font_type, latin_fallback);
    push_ed_resources(&mut out, "DocumentResources", &td.font_ps_name, font_script, td.font_type, latin_fallback);
    out.extend_from_slice(b">>");
    out
}

fn write_desc_bounds(out: &mut Vec<u8>, key: &[u8], class_id: &[u8], b: [f64; 4]) {
    write_desc_key(out, key);
    out.extend_from_slice(b"Objc");
    write_desc_header(out, class_id, 4);
    write_desc_untf(out, b"Left", b"#Pnt", b[0]);
    write_desc_untf(out, b"Top ", b"#Pnt", b[1]);
    write_desc_untf(out, b"Rght", b"#Pnt", b[2]);
    write_desc_untf(out, b"Btom", b"#Pnt", b[3]);
}

/// Build a Photoshop 2023-compatible `TySh` (Type Tool Object Setting) tagged block.
pub fn build_tysh_block(td: &PsdTextData) -> Vec<u8> {
    let mut out = Vec::with_capacity(10240);
    // Version = 1
    out.extend_from_slice(&1u16.to_be_bytes());
    // Transform matrix: xx, xy, yx, yy, tx, ty
    for v in [1.0f64, 0.0, 0.0, 1.0, td.tx, td.ty] {
        out.extend_from_slice(&v.to_be_bytes());
    }
    // Text version = 50, Descriptor version = 16
    out.extend_from_slice(&50u16.to_be_bytes());
    out.extend_from_slice(&16u32.to_be_bytes());

    // TxLr descriptor with 8 items
    write_desc_header(&mut out, b"TxLr", 8);

    // 1. Txt (TEXT): UTF-16BE with trailing NUL
    let txt_cr = td.text.replace("\r\n", "\r").replace('\n', "\r");
    let mut utf16: Vec<u16> = txt_cr.encode_utf16().collect();
    utf16.push(0);
    write_desc_key(&mut out, b"Txt ");
    out.extend_from_slice(b"TEXT");
    out.extend_from_slice(&(utf16.len() as u32).to_be_bytes());
    for u in utf16 {
        out.extend_from_slice(&u.to_be_bytes());
    }

    // 2. textGridding
    write_desc_enum(&mut out, b"textGridding", b"textGridding", b"None");
    // 3. Ornt
    write_desc_enum(&mut out, b"Ornt", b"Ornt", b"Hrzn");
    // 4. AntA
    write_desc_enum(&mut out, b"AntA", b"Annt", b"antiAliasSharp");
    // 5. bounds
    write_desc_bounds(&mut out, b"bounds", b"bounds", td.bounds);
    // 6. boundingBox
    write_desc_bounds(&mut out, b"boundingBox", b"boundingBox", td.bounds);
    // 7. TextIndex
    write_desc_key(&mut out, b"TextIndex");
    out.extend_from_slice(b"long");
    out.extend_from_slice(&0i32.to_be_bytes());
    // 8. EngineData (tdta)
    let ed = build_engine_data(td);
    write_desc_key(&mut out, b"EngineData");
    out.extend_from_slice(b"tdta");
    out.extend_from_slice(&(ed.len() as u32).to_be_bytes());
    out.extend_from_slice(&ed);

    // Warp version = 1, Descriptor version = 16
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&16u32.to_be_bytes());
    write_desc_header_explicit_class(&mut out, b"warp", 5);
    write_desc_enum(&mut out, b"warpStyle", b"warpStyle", b"warpNone");
    write_desc_doub(&mut out, b"warpValue", 0.0);
    write_desc_doub(&mut out, b"warpPerspective", 0.0);
    write_desc_doub(&mut out, b"warpPerspectiveOther", 0.0);
    write_desc_enum(&mut out, b"warpRotate", b"Ornt", b"Hrzn");

    // left, top, right, bottom (4 x i32 = 0)
    out.extend_from_slice(&[0u8; 16]);
    out
}
