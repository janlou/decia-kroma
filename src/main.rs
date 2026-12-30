mod engine;
mod mcp;

use engine::{
    analyze::{analyze_rgba, SubjectInfo},
    pipe::execute_pipeline,
    segment::segment_subject,
    state::Workspace,
};
use std::env;

#[allow(dead_code)]
const SKILL_MD: &str = r#"---
name: decia-kroma
description: Headless non-vision image analysis & open-layer (.dck) pipe editing MCP (in-memory IDs img_N, mask_N).
---

TOOLS:
analyze(path?, image_id?, detect_subject?=false, detect_watermark?=false, detect_color?, color_tol?, region?, pos?, include_tiny?=false, max_items?=8, include_html?=false, html_out?, html_layer?) -> .dck:{format,width,height,dpi?,layer_count,has_html,html_layers?,layers:[{id,op,raw,visible}],html_sources?,html_exported?,html_bytes?} | raster:{image_id,width,height,dpi?,aspect,has_alpha,brightness_mean,contrast_std,clipped_dark_pct,clipped_light_pct,sharpness,top_colors,edge_grid_8x8,luma_grid_8x8,quiet_zone,bg:{corners,uniform,content_bbox},found?:S,subjects?:[S],watermark?:S}
S={mask_id,bbox,coverage_pct}; detect_color=#hex|name -> found=color match; +detect_subject -> internal crop->subject mask in full coords; detect_watermark -> text/logo mask incl. halo; region=[x,y,w,h]|pos=center|right|quiet_zone guides detection; include_tiny keeps specks, max_items caps list
sample(image_id?, path?, points?:[[x,y]], region?:[x,y,w,h]) -> {image_id,points:[#RRGGBBAA],region?:{mean,luma_min,luma_max}}
edit(pipeline) -> {width,height,steps,ms,image_id?,exported_to?,exported_files?,closed?,warnings?}
inspect() -> {images:[{id,w,h}],masks:[{id,w,h}]}
export(image_id, path?, dpi?, close?=false) -> {exported?,closed?} (image_id='all' + close=true clears workspace; omit path with close=true to discard)

PIPE_OPS (sep `|`, any op accepts id=name):
IO: load(path) [auto-EXIF] | use(id) | save(id) | export(path?,quality?,max_kb?,dpi?,close=false)
LAYERS: update_layer(id,...) | delete_layer(id) | move_layer(id,index) | toggle_layer(id,visible?) | duplicate_layer(id,new_id?) | group(name,id|from,to) | align(h=left|center|right?,v=top|center|bottom?,gap="t,r,b,l"|N?,id=name|"a,b"|"all"?)  (id also accepts "a,b", group, or "all"; any layer accepts group=name)
CANVAS_GEOM: canvas(w,h,color=#00000000,color_bottom?,angle=180,radial=false,dpi?) | collage(srcs="a,b,...",w=1200,h?,cols=2,gap=16,pad=16,radius=12,bg=#111827) | split_compare(before,after,pos=.5,dir=v|h,w?,h?,line_w=4,line_color=#FFFFFF,label_a?,label_b?) | resize(w,h) | crop(x,y,w,h) | smart_crop(w,h) | crop_subject(pad=0,mask?) | scale_subject(scale=.75,pos?,mask?,fill=auto|patch|smooth|none|#hex) | rotate(deg) | flip(h|v) | clip(shape=circle|rounded,radius=24) | fade(dir=bottom|top|left|right|radial,start=.5,end=1) | transform(skew_x?,skew_y?,perspective="x0,y0,x1,y1,x2,y2,x3,y3") | pad(top,right?,bottom?,left?,color=#00000000) | trim(tol=10) | inpaint(x,y,w,h|box="x,y,w,h"|mask,fill=patch|smooth,precision=low|medium|high)
COLOR_FX: (all color/fx ops accept mask=mask_id|subject,invert_mask=false) adjust(brightness=0,contrast=1,sat=1,exposure=0,warmth=0,vibrance=0,hue=0,lightness=0,shadows=0,highlights=0,gamma=1,black=0,white=255,tint=0) | auto_color(mode=levels|contrast|wb) | replace_color(from,to,tol=30) | lut(path,strength=1) | fx(type=sepia|invert|posterize|threshold|duotone|pixelate|grain|chromatic|high_pass|emboss|halftone|motion_blur|radial_blur,amount=1,angle=0,color_a?,color_b?) | blur(sigma=3) | sharpen(amount=1) | vignette(strength=.45) | grayscale()
BG_MASK: remove_bg(threshold?,mask?) | replace_bg(color,color_bottom?,tol=16) | blur_bg(sigma=10,mask?) | defringe(radius=1,thresh=200) | mask_op(mask,op=feather|dilate|erode|invert,radius=4) | layer_fx(shadow_dx=6,shadow_dy=6,shadow_blur=8,shadow_color?,glow_blur=10,glow_color?,stroke_w=0,stroke_color?)
DRAW: html(code|src,id?,group?) [viewport=canvas WxH, transparent bg, embedded in .dck, id/data-layer auto-splits nested PSD folders; reuse id or update_layer(id,src|code) to replace cleanly] | overlay(src,pos|x,y,w?,h?,opacity=1,blend=normal,margin=24,mask?,clip=circle|rounded?,radius=0,stroke_color?,stroke_w=0,fade=bottom|top|left|right|radial?,fade_start=.5,fade_end=1) | qr(data,pos|x,y,size=180,color=#000000,bg=#FFFFFF,margin=24,quiet=2,radius=0) | shape(type=rect|circle|ellipse|poly|star|triangle|diamond|pentagon|hexagon|octagon|ring|pill|heart|cross|line|arrow,x=0,y=0,w,h?,color=#FFFFFF,stroke_color?,stroke_w=0,points=5,angle=0,radius=0) | rect(x=0,y=0,w,h,color=#000000AA,radius=0) | text(content,pos|x,y,size=36,color=#FFFFFF,margin=24,font?,align=left|center|right,dir=auto|rtl|ltr,max_w?,tracking=0,leading=0,stroke_color?,stroke_w=0,bg_color?,bg_pad?,bg_radius=10) | watermark(text,size=28,color=#FFFFFF33,angle=-30,spacing=140,font?)

TEXT_SPANS: [size=.. color=.. font=.. stroke_color=.. stroke_w=..]..[/] (unclosed/unknown [...] stay literal)
FONT: pass bare name (e.g. font='Segoe UI Bold'); auto-resolved from OS fonts (never search font dirs)
TIP: Batch multi-step edits and multiple export() calls in ONE edit() call (e.g. ...|export("1.jpg")|...|export("2.jpg")) instead of separate turns; analyze() already returns exact .dck/.psd layer IDs & visibility.
POS: quiet_zone|top_left|top_right|bottom_left|bottom_right|center|top_center|bottom_center (scale_subject also supports pos=bottom|top to anchor subject edge)
BLEND: normal|multiply|screen|overlay|soft_light|hard_light|color_burn|color_dodge|darken|lighten|difference|exclusion|hue|sat|color|luminosity

EX:
1. canvas(800,400,#16213E,#0F3460,angle=135)|shape("star",x=650,y=40,w=90,color=#FFD54F,points=5)|text("Sale [size=52 color=#FFD54F font='arial.ttf']50% OFF[/] [2026]",id="title",pos="center")|export("b.dck")|export("b.png")
2. load("b.dck")|update_layer("title",color=#FFFFFF)|fx("grain",amount=8)|export("b_v2.jpg",max_kb=120)
3. load("p.jpg")|auto_color("wb")|adjust(vibrance=.3,shadows=.2)|blur_bg(12)|export("portrait.png")
"#;

fn print_interactive_banner() {
    use std::io::IsTerminal;
    if !std::io::stdin().is_terminal() {
        return;
    }
    let version = env!("CARGO_PKG_VERSION");
    eprintln!();
    eprintln!("  Decia Kroma v{version} — Headless Image Engine");
    eprintln!("  --------------------------------------------------------");
    eprintln!("  Transport : MCP (stdio JSON-RPC) — Ready");
    eprintln!("  Runtime   : Pure-Rust • CPU-parallel • Zero external deps");
    eprintln!("  Tools     : analyze | sample | edit | inspect | export");
    eprintln!("  Formats   : PNG, JPEG, WebP, BMP, TIFF, GIF, ICO, PSD, DCK");
    eprintln!();
    eprintln!("  Note:");
    eprintln!("  Kroma is a headless engine without a graphical UI,");
    eprintln!("  designed for AI agents and programmatic pipelines.");
    eprintln!("  If you launched this manually looking for a visual app,");
    eprintln!("  you can safely close this window and connect Kroma");
    eprintln!("  through an AI agent or MCP-compatible client instead.");
    eprintln!();
}

fn main() {
    // Cap CPU thread pool to avoid 100% core saturation / thermal throttling unless overridden.
    if env::var_os("RAYON_NUM_THREADS").is_none() {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let threads = ((cores * 2) / 3).clamp(2, 8);
        env::set_var("RAYON_NUM_THREADS", threads.to_string());
    }

    let args: Vec<String> = env::args().collect();
    let is_mcp_mode = args.len() <= 1 || args[1] == "mcp";

    if is_mcp_mode {
        print_interactive_banner();
    }

    // First start: build the int8 model next to the exe from the embedded 5-bit one.
    if let Err(e) = engine::segment::ensure_model_ready() {
        eprintln!("Subject model init error: {e}");
    }
    // First start: unpack the embedded inpaint model next to the exe.
    if let Err(e) = engine::inpaint_model::ensure_model_ready() {
        eprintln!("Inpaint model init error: {e}");
    }
    if is_mcp_mode {
        std::thread::spawn(|| {
            engine::segment::prewarm();
            engine::inpaint_model::prewarm();
        });
        mcp::run_mcp_stdio();
        return;
    }

    match args[1].as_str() {
        "analyze" => {
            if args.len() < 3 {
                eprintln!("Usage: decia-kroma analyze <image_path> [--subject]");
                std::process::exit(1);
            }
            let path = &args[2];
            let lower = path.to_lowercase();
            if lower.ends_with(".dck") || lower.ends_with(".psd") {
                match engine::doc::DckDocument::load_from_file(path) {
                    Ok(doc) => {
                        match serde_json::to_string_pretty(&doc.to_analysis()) {
                            Ok(s) => println!("{s}"),
                            Err(e) => {
                                eprintln!("{e}");
                                std::process::exit(1);
                            }
                        }
                        return;
                    }
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1);
                    }
                }
            }
            let with_subject = args.iter().any(|a| a == "--subject");
            let img = match engine::ops::open_rgba_oriented(path) {
                Ok(i) => i,
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            };
            let subject = if with_subject {
                match segment_subject(&img) {
                    Ok(seg) => Some(SubjectInfo {
                        mask_id: "mask_0".to_string(),
                        bbox: seg.bbox,
                        coverage_pct: seg.coverage_pct,
                    }),
                    Err(e) => {
                        eprintln!("Subject segmentation error: {e}");
                        std::process::exit(1);
                    }
                }
            } else {
                None
            };
            let analysis = analyze_rgba("img_0".to_string(), &img, subject);
            match serde_json::to_string_pretty(&analysis) {
                Ok(s) => println!("{s}"),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        "--version" | "-V" | "version" => {
            println!("decia-kroma {}", env!("CARGO_PKG_VERSION"));
        }
        "run" => {
            if args.len() < 3 {
                eprintln!("Usage: decia-kroma run \"<pipeline>\"");
                std::process::exit(1);
            }
            let mut ws = Workspace::new();
            match execute_pipeline(&mut ws, &args[2]) {
                Ok(res) => {
                    println!(
                        "Done in {}ms ({} steps) -> id={}, {}x{}, exported={:?}",
                        res.elapsed_ms,
                        res.steps_executed,
                        res.image_id,
                        res.width,
                        res.height,
                        res.exported_to
                    );
                }
                Err(e) => {
                    eprintln!("Pipeline error: {e}");
                    std::process::exit(1);
                }
            }
        }
        _ => {
            eprintln!("decia-kroma — Headless image engine & MCP server");
            eprintln!("Commands:");
            eprintln!("  decia-kroma --version                  Print version and exit");
            eprintln!("  decia-kroma mcp                      Start MCP stdio server (default)");
            eprintln!("  decia-kroma analyze <path> [--subject]  Analyze image to compact JSON");
            eprintln!("  decia-kroma run \"<pipeline>\"          Execute a pipe editing script");
            std::process::exit(1);
        }
    }
}
