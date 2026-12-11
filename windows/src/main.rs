//! Pict2Obj PC: rebuilds the object of a Pict2Obj scan zip on the computer's graphics card.
//! Double-click to open the window; `Pict2Obj-PC --cli scan.zip [rapide|normal|fin|maximum]`
//! runs without a window (tests).
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod align;
mod cache;
mod glb;
mod mesh;
mod mvs;
mod pipeline;
mod poses;
mod scan;
mod sheets;
mod sift;
mod splat;
mod texture;
mod train;
mod ui;
#[cfg(test)]
mod tests;

use pipeline::Preset;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    // Development: pose refinement alone on an unpacked scan folder.
    if args.get(1).map(String::as_str) == Some("--poses") {
        let dir = PathBuf::from(args.get(2).ok_or_else(|| anyhow::anyhow!("usage : --poses dossier_du_scan"))?);
        let scan = scan::load(&dir)?;
        let t = std::time::Instant::now();
        let last = std::sync::Mutex::new(String::new());
        let refined = poses::refine(&scan, &|_f, label| {
            let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
            let head = label.split(':').next().unwrap_or("").to_owned();
            if *l != head {
                eprintln!("[{:6.1} s] {label}", t.elapsed().as_secs_f32());
                *l = head;
            }
        })?;
        println!("{}\nen {:.1} s", refined.outcome.summary(), t.elapsed().as_secs_f32());
        if let Some(out) = args.get(3) {
            std::fs::write(out, serde_json::to_vec_pretty(&refined.to_json())?)?;
        }
        return Ok(());
    }
    // The printable marker sheets (A4 and A3), into a folder (current folder by default).
    if args.get(1).map(String::as_str) == Some("--feuilles") {
        let dir = args.get(2).map_or_else(|| PathBuf::from("."), PathBuf::from);
        for p in sheets::save(&dir)? {
            println!("{}", p.display());
        }
        println!("À imprimer à 100 % (taille réelle, sans « ajuster à la page »).");
        return Ok(());
    }
    if args.get(1).map(String::as_str) == Some("--cli") {
        let zip = PathBuf::from(args.get(2).ok_or_else(|| anyhow::anyhow!("usage : --cli scan.zip [préréglage] [itérations]"))?);
        let preset = match args.get(3).map(|s| s.to_lowercase()).as_deref() {
            Some("rapide") => Preset::Rapide,
            Some("fin") => Preset::Fin,
            Some("maximum") => Preset::Maximum,
            _ => Preset::Normal,
        };
        let mut settings = preset.settings();
        if let Some(steps) = args.get(4).and_then(|s| s.parse().ok()) {
            settings.steps = steps;
        }
        if let Some(res) = args.get(5).and_then(|s| s.parse().ok()) {
            settings.max_resolution = res;
        }
        // Optional 6th argument: "glb" or "splat" to make only that.
        match args.get(6).map(String::as_str) {
            Some("glb") => settings.make_splat = false,
            Some("splat") => {
                settings.make_glb = false;
                settings.make_splat = true;
            }
            Some("les-deux") => settings.make_splat = true,
            _ => {}
        }
        // Optional 7th argument: "precise" for the splat-based shape, "creux" for the silhouette
        // shape with the hollows measured on the photos.
        match args.get(7).map(String::as_str) {
            Some("precise") => settings.fast_shape = false,
            Some("creux") => settings.hollows = true,
            _ => {}
        }
        // Further optional arguments: "tout" (recompute everything), texture=N, triangles=N, grille=N.
        let mut recompute_all = false;
        for a in args.iter().skip(8) {
            let number = |prefix: &str| a.strip_prefix(prefix).and_then(|n| n.parse::<usize>().ok());
            if a == "tout" {
                recompute_all = true;
            } else if let Some(n) = number("texture=") {
                settings.texture = n.clamp(1024, 16384);
            } else if let Some(n) = number("triangles=") {
                settings.triangles = n.clamp(10_000, 2_000_000);
            } else if let Some(n) = number("grille=") {
                settings.grid = n.clamp(64, 640);
            }
        }
        let cancel = AtomicBool::new(false);
        let last = std::sync::Mutex::new(String::new());
        let out = pipeline::run(&zip, settings, recompute_all, &|p| {
            let line = format!("[{:5.1} %] {} — {}", p.fraction * 100.0, p.stage, p.detail);
            let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
            let iteration = p.detail.strip_prefix("Itération ").and_then(|d| d.split_whitespace().next()).and_then(|n| n.parse::<u32>().ok());
            if p.stage != *last || p.fraction >= 1.0 || iteration.is_some_and(|n| n % 500 == 0) {
                eprintln!("{line}");
                *last = p.stage.clone();
            }
        }, &cancel)?;
        println!("{}\nRésultats : {}", out.report, out.folder.display());
        return Ok(());
    }
    // A zip dropped on the .exe icon (or passed by "Ouvrir avec") is preselected.
    let zip = args.get(1).map(PathBuf::from).filter(|p| p.is_file());
    // A missing system library (Linux: libxkbcommon-x11 and the like) panics inside the window
    // toolkit: turn that into the same clear message as any other failure to open the window.
    let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ui::run(zip)))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("la fenêtre s'est arrêtée au démarrage")));
    opened.map_err(|e| anyhow::anyhow!("{e:#}\n{WINDOW_HELP}"))
}

#[cfg(target_os = "linux")]
const WINDOW_HELP: &str = "La fenêtre n'a pas pu s'ouvrir. Si un message plus haut dit qu'une bibliothèque manque \
(par exemple libxkbcommon-x11.so), l'installer :\n  sudo apt install libxkbcommon-x11-0 libx11-xcb1 libxcursor1 libxrandr2 libxi6 mesa-vulkan-drivers\n\
Le calcul marche aussi sans fenêtre (SSH, bureau à distance) :\n  ./Pict2Obj-PC --cli scan.zip [rapide|normal|fin|maximum]";

#[cfg(not(target_os = "linux"))]
const WINDOW_HELP: &str = "La fenêtre n'a pas pu s'ouvrir (bureau à distance sans accélération graphique ?). \
Le calcul marche aussi sans fenêtre : Pict2Obj-PC --cli scan.zip [rapide|normal|fin|maximum]";
