use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/icon/kroma.rc");
    println!("cargo:rerun-if-changed=assets/icon/decia-kroma.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let rc_path = PathBuf::from("assets/icon/kroma.rc");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if target_env == "msvc" {
        let res_file = out_dir.join("kroma.res");
        let mut rc_bins: Vec<PathBuf> = vec![PathBuf::from("rc.exe")];
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files (x86)\Windows Kits\10\bin") {
            let mut dirs: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            dirs.sort();
            for d in dirs.into_iter().rev() {
                let candidate = d.join("x64").join("rc.exe");
                if candidate.is_file() {
                    rc_bins.push(candidate);
                }
            }
        }
        for rc in rc_bins {
            if let Ok(st) = Command::new(&rc)
                .args(["/nologo", "/fo", res_file.to_str().unwrap(), rc_path.to_str().unwrap()])
                .status()
            {
                if st.success() {
                    println!("cargo:rustc-link-arg={}", res_file.display());
                    return;
                }
            }
        }
    }

    let res_obj = out_dir.join("kroma_res.o");
    for tool in ["x86_64-w64-mingw32-windres", "windres"] {
        if let Ok(st) = Command::new(tool)
            .args([
                "-i",
                rc_path.to_str().unwrap(),
                "-O",
                "coff",
                "-o",
                res_obj.to_str().unwrap(),
            ])
            .status()
        {
            if st.success() {
                println!("cargo:rustc-link-arg={}", res_obj.display());
                return;
            }
        }
    }
    println!("cargo:warning=resource compiler not found; building without Windows icon/versioninfo");
}
