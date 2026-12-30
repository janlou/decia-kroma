<img width="1493" height="640" alt="kroma_by_decia" src="https://github.com/user-attachments/assets/862912c4-2d5f-4687-a26d-1294a6b0f52e" />

# Kroma by Decia

**Kroma** (`v0.1.3`) by Decia is a lightweight, single-binary headless image editing engine and MCP server built in pure Rust for AI agents.

## Key Features

- **Zero-Vision Image Analysis:** Extracts dimensions, DPI, ICC color profile, exposure/contrast stats, dominant color swatches, 8×8 edge/luminance grids, quiet-zone placement, and color/region-guided object localization without sending raw pixels through the LLM context.
- **Smart Subject Isolation & Scaling:** Detects and isolates foreground subjects, supports in-place subject scaling/repositioning, background blur, and background replacement.
- **Context-Aware Background Fill:** Reconstructs backgrounds seamlessly after object removal or subject repositioning.
- **Open-Layer `.dck` Format & Pipe Editing:** Non-destructive, replayable layer pipelines with rich typography (RTL/LTR, automatic mixed-script font fallback, inline style spans), shapes, blend modes, LUTs, color grading, QR codes, and layer effects. Saved as PSD-compatible `.dck` files so layered designs open directly in Photoshop.
- **Wide Format & Color Support:** Read/write `PNG`, `JPEG`, `WebP`, `BMP`, `TIFF`, `GIF`, `ICO`, `PSD`, and `.dck`, with 8-bit Grayscale/RGB/CMYK PSD decoding, full DPI metadata propagation (`pHYs`, JFIF `APP0`, PSD `0x03ED`), and default `72 PPI` documents.
- **Token-Optimized MCP Protocol:** Compact JSON schemas and responses designed to minimize agent token consumption.

## Photoshop Compatibility

`.dck` files use the standard PSD format, preserving layer names, groups, positions, opacity, blend modes, visibility, resolution (`DPI`/`PPI`), live layer effects (**Stroke**, **Drop Shadow**, **Outer Glow** via `lfx2`), and **editable single-style text layers** (`TySh` with PostScript font names, multi-line paragraphs, and mixed-script font splitting). Open them in Photoshop via **File → Open As… → Photoshop**, or rename the extension to `.psd`.

Kroma also embeds its non-destructive pipeline inside the file: reopening an untouched `.dck` restores all editable Kroma parameters, while files modified in Photoshop import the updated layers (`load('design.dck')` or `load('design.psd')`).

## MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `analyze` | Inspect raster images or `.dck` documents, detect subjects, and locate color/region targets. |
| `sample` | Sample exact `#RRGGBBAA` pixel colors and region luminance stats. |
| `edit` | Execute compact pipe-separated image editing pipelines in memory. |
| `inspect` | List active in-memory workspace images and masks. |
| `export` | Export workspace images or `.dck` documents to disk, with optional workspace closing. |

## Showcase

| Before | After | Prompt |
| :---: | :---: | :--- |
| <img src="assets/showcase/grandma.jpg" width="220"/> | <img src="assets/showcase/grandma_edited.jpg" width="220"/> | Make the background behind the subject black and white |
| <img src="assets/showcase/horse.jpg" width="220"/> | <img src="assets/showcase/horse_edited.jpg" width="220"/> | Apply warm cinematic color grading |
| <img src="assets/showcase/horse_type2.jpg" width="220"/> | <img src="assets/showcase/horse_type2_edited.jpg" width="220"/> | Scale the horse down to 50% anchored at the bottom and fill the background |
| <img src="assets/showcase/cat.jpeg" width="220"/> | <img src="assets/showcase/cat_edited.jpg" width="220"/> | Remove the watermark text at the bottom |
| <img src="assets/showcase/red_mug.jpg" width="220"/> | <img src="assets/showcase/red_mug_edited.jpg" width="220"/> | Remove the red mug from the table |
| No input image | <img src="assets/showcase/promo_orbit.jpg" width="220"/> | Create a dreamy twilight landscape in pure code with misty mountains, aurora, and a calm lake |

## Usage

```bash
# Print version
decia-kroma --version

# Start MCP stdio server
decia-kroma

# Analyze an image to compact JSON
decia-kroma analyze photo.jpg --subject

# Run a pipe editing script
decia-kroma run "load('photo.jpg') | auto_color('wb') | blur_bg(12) | export('out.png')"
```

## License

Licensed under the [GNU General Public License v3.0](LICENSE).

## Credits

Embedded vision capabilities are powered by models from:
- [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)
- [Picsart-AI-Research/MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN)
