use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use std::io::{Read, Write};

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
    /// Optional embedded Kroma payload from custom 8BIM resource 4042
    pub kroma_meta: Option<Vec<u8>>,
}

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

    // 3. Image Resources (embed Kroma metadata in 8BIM resource 4042 if provided)
    let mut ir_buf = Vec::new();
    if let Some(json_bytes) = kroma_json {
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(KROMA_META_MAGIC)
            .and_then(|_| gz.write_all(json_bytes))
            .and_then(|_| gz.finish())
            .map_err(|e| format!("Failed to compress Kroma PSD metadata: {e}"))
            .map(|compressed| {
                let mut block = Vec::new();
                block.extend_from_slice(b"8BIM");
                block.extend_from_slice(&KROMA_RES_ID.to_be_bytes());
                // Pascal name (even length): "" -> 2 zero bytes
                block.extend_from_slice(&[0u8, 0u8]);
                block.extend_from_slice(&(compressed.len() as u32).to_be_bytes());
                block.extend_from_slice(&compressed);
                if compressed.len() % 2 == 1 {
                    block.push(0);
                }
                ir_buf = block;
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

        // Tagged block: 'lfx2' (Layer Effects Stroke)
        if let Some((sc, sw)) = layer.stroke {
            if sw > 0.0 {
                let lfx2 = build_lfx2_stroke_block(sc, sw);
                extra.extend_from_slice(b"8BIM");
                extra.extend_from_slice(b"lfx2");
                extra.extend_from_slice(&(lfx2.len() as u32).to_be_bytes());
                extra.extend_from_slice(&lfx2);
                if lfx2.len() % 2 == 1 {
                    extra.push(0);
                }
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
    if depth != 8 || color_mode != 3 {
        return Err(format!(
            "Unsupported PSD format (depth={depth}, mode={color_mode}); only 8-bit RGB is supported"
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
        if res_id == KROMA_RES_ID {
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
                        stroke = parse_lfx2_stroke(&data[tstart..tend]);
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
                            _ => {}
                        }
                    }
                }

                let mut rgba = vec![0u8; npix * 4];
                for i in 0..npix {
                    let p = i * 4;
                    rgba[p] = ch_r[i];
                    rgba[p + 1] = ch_g[i];
                    rgba[p + 2] = ch_b[i];
                    rgba[p + 3] = ch_a[i];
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
        let ch_count = doc_channels.min(4);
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
        if planes.len() >= 3 {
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
    out.extend_from_slice(&0u32.to_be_bytes());
    write_desc_key(out, class_id);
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

/// Build a PSD `lfx2` (Object-based Layer Effects) tagged block for a Stroke (`FrFX`).
pub fn build_lfx2_stroke_block(stroke_color: [u8; 4], stroke_w: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&16u32.to_be_bytes());
    write_desc_header(&mut out, b"lfx2", 3);

    write_desc_untf(&mut out, b"Scl ", b"#Prc", 100.0);
    write_desc_bool(&mut out, b"masterFXSwitch", true);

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

    write_desc_key(&mut out, b"Clr ");
    out.extend_from_slice(b"Objc");
    write_desc_header(&mut out, b"RGBC", 3);
    write_desc_doub(&mut out, b"Rd  ", stroke_color[0] as f64);
    write_desc_doub(&mut out, b"Grn ", stroke_color[1] as f64);
    write_desc_doub(&mut out, b"Bl  ", stroke_color[2] as f64);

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

/// Parse an enabled Stroke (`FrFX`) from a PSD `lfx2` tagged block.
pub fn parse_lfx2_stroke(lfx: &[u8]) -> Option<([u8; 4], f32)> {
    if let Some(idx) = find_subslice(lfx, b"masterFXSwitchbool") {
        let b_pos = idx + b"masterFXSwitchbool".len();
        if b_pos < lfx.len() && lfx[b_pos] == 0 {
            return None;
        }
    }
    let frfx_idx = find_subslice(lfx, b"FrFXObjc")?;
    let sub = &lfx[frfx_idx..];
    if let Some(en_idx) = find_subslice(sub, b"enabbool") {
        let b_pos = en_idx + b"enabbool".len();
        if b_pos >= sub.len() || sub[b_pos] == 0 {
            return None;
        }
    }
    let sz = read_f64_after(sub, b"Sz  UntF#Pxl")? as f32;
    if sz <= 0.0 {
        return None;
    }
    let opct = read_f64_after(sub, b"OpctUntF#Prc").unwrap_or(100.0);
    let alpha = ((opct / 100.0) * 255.0).round().clamp(0.0, 255.0) as u8;
    let clr_idx = find_subslice(sub, b"Clr Objc")?;
    let clr = &sub[clr_idx..];
    let r = read_f64_after(clr, b"Rd  doub").unwrap_or(0.0).round().clamp(0.0, 255.0) as u8;
    let g = read_f64_after(clr, b"Grn doub").unwrap_or(0.0).round().clamp(0.0, 255.0) as u8;
    let b = read_f64_after(clr, b"Bl  doub").unwrap_or(0.0).round().clamp(0.0, 255.0) as u8;
    Some(([r, g, b, alpha], sz))
}
