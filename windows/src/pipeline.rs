//! The whole reconstruction: zip → splat (GPU) → cleaned splat + textured mesh → files, and a
//! completed copy of the zip that the phone app can import back.

use crate::scan::{self, Scan};
use crate::{glb, mesh, splat::SplatPly, texture, train};
use anyhow::{Context, Result, bail};
use glam::Vec3;
use serde_json::json;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const CANCELLED: &str = "Calcul annulé";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Settings {
    /// Splat training iterations.
    pub steps: u32,
    /// Photos are reduced to this size (longest side, pixels) for the splat.
    pub max_resolution: u32,
    pub max_splats: u32,
    /// Voxels along the longest side of the box, for the mesh.
    pub grid: usize,
    pub triangles: usize,
    /// Texture atlas size (pixels per side).
    pub texture: usize,
    /// Gaussians kept in the splat sent back to the phone.
    pub phone_splats: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Preset {
    Rapide,
    Normal,
    Fin,
    Maximum,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::Rapide, Preset::Normal, Preset::Fin, Preset::Maximum];

    pub fn label(self) -> &'static str {
        match self {
            Preset::Rapide => "Rapide",
            Preset::Normal => "Normal",
            Preset::Fin => "Fin",
            Preset::Maximum => "Maximum",
        }
    }

    pub fn settings(self) -> Settings {
        let (steps, max_resolution, max_splats, grid, triangles, texture) = match self {
            Preset::Rapide => (7_000, 1600, 1_000_000, 256, 150_000, 4096),
            Preset::Normal => (15_000, 1920, 2_000_000, 384, 300_000, 8192),
            Preset::Fin => (30_000, 2560, 4_000_000, 512, 600_000, 8192),
            Preset::Maximum => (50_000, 4000, 8_000_000, 640, 1_000_000, 16384),
        };
        Settings { steps, max_resolution, max_splats, grid, triangles, texture, phone_splats: 500_000 }
    }
}

pub struct Progress {
    /// 0..1 over the whole job.
    pub fraction: f32,
    pub stage: String,
    pub detail: String,
}

pub struct Outputs {
    pub folder: PathBuf,
    pub glb: PathBuf,
    pub splat: PathBuf,
    pub zip: PathBuf,
    pub report: String,
}

struct Reporter<'a> {
    callback: &'a (dyn Fn(Progress) + Sync),
    cancel: &'a AtomicBool,
}

impl Reporter<'_> {
    fn at(&self, start: f32, span: f32, f: f32, stage: &str, detail: String) {
        (self.callback)(Progress { fraction: start + span * f.clamp(0.0, 1.0), stage: stage.to_owned(), detail });
    }
    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            bail!(CANCELLED);
        }
        Ok(())
    }
}

/// Folder next to the zip for the results: "<nom>_PC", or "<nom>_PC_2"… if it exists.
fn output_folder(zip: &Path) -> PathBuf {
    let parent = zip.parent().unwrap_or(Path::new("."));
    let stem = zip.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "scan".into());
    let mut n = 1;
    loop {
        let name = if n == 1 { format!("{stem}_PC") } else { format!("{stem}_PC_{n}") };
        let candidate = parent.join(name);
        if !candidate.exists() {
            return candidate;
        }
        n += 1;
    }
}

pub fn run(zip: &Path, settings: Settings, callback: &(dyn Fn(Progress) + Sync), cancel: &AtomicBool) -> Result<Outputs> {
    remove_stale_work_dirs();
    let work = std::env::temp_dir().join(format!("pict2obj-pc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).context("Dossier temporaire impossible à créer")?;
    let result = run_in(zip, settings, &work, &Reporter { callback, cancel });
    let _ = fs::remove_dir_all(&work);
    result
}

/// Work folders left by a run that was killed (window closed during a calculation), after a day.
fn remove_stale_work_dirs() {
    let Ok(entries) = fs::read_dir(std::env::temp_dir()) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let old = e
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age.as_secs() > 86_400);
        if name.starts_with("pict2obj-pc-") && old {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

fn run_in(zip: &Path, settings: Settings, work: &Path, r: &Reporter) -> Result<Outputs> {
    let started = Instant::now();
    let mut report = vec![format!("Pict2Obj PC {VERSION} — {}", zip.display()), format!("Réglages : {settings:?}")];

    // 1. Unpack and read the scan.
    r.at(0.0, 0.03, 0.0, "Lecture du zip", String::new());
    let (dir, prefix) = scan::extract_zip(zip, &work.join("scan"), |f| r.at(0.0, 0.03, f, "Lecture du zip", String::new()))?;
    r.check()?;
    let scan = scan::load(&dir)?;
    report.push(format!(
        "{} photos utilisées ({} écartées), feuille à marqueurs : {}",
        scan.frames.len(),
        scan.skipped_frames,
        if scan.sheet_used { "oui" } else { "non" }
    ));
    report.push(if scan.masks.is_empty() {
        "Détourages du téléphone : absents du zip".to_owned()
    } else {
        format!("Détourages du téléphone : {} utilisés pour nettoyer l'objet", scan.masks.len())
    });

    // 2. Splat of the whole scene on the GPU.
    train::write_dataset(&scan)?;
    let t0 = Instant::now();
    let steps = settings.steps.max(100);
    let train_dir = work.join("train");
    fs::create_dir_all(&train_dir)?;
    r.at(0.03, 0.62, 0.0, "Préparation de la carte graphique", "Chargement des photos…".into());
    let scene_ply = train::train(
        &scan,
        &train::TrainOptions { steps, max_resolution: settings.max_resolution, max_splats: settings.max_splats },
        &train_dir,
        "scene.ply",
        |iter, splats| {
            let elapsed = t0.elapsed().as_secs_f32();
            let left = if iter > 50 { elapsed / iter as f32 * steps.saturating_sub(iter) as f32 } else { f32::NAN };
            let eta = if left.is_finite() { format!(", reste ≈ {}", duration(left)) } else { String::new() };
            r.at(
                0.03,
                0.62,
                iter as f32 / steps as f32,
                "Splat 3D sur la carte graphique",
                if splats > 0 {
                    format!("Itération {iter} / {steps}, {splats} gaussiennes{eta}")
                } else {
                    format!("Itération {iter} / {steps}{eta}")
                },
            );
            !r.cancel.load(Ordering::Relaxed)
        },
        |line| r.at(0.03, 0.62, 0.0, "Splat 3D sur la carte graphique", line),
    )?;
    report.push(format!("Splat : {} itérations en {}", steps, duration(t0.elapsed().as_secs_f32())));
    r.check()?;

    // 3. Solid object and mesh.
    let t1 = Instant::now();
    let mut ply = SplatPly::read(&scene_ply)?;
    let gaussians = ply.gaussians()?;
    let cut = support_cut(&scan, &gaussians);
    report.push(format!("Coupe du support à {:.1} mm au-dessus de la feuille", cut * 1000.0));
    let (mut obj, solid) = mesh::build(
        &scan,
        &gaussians,
        &mesh::MeshOptions { resolution: settings.grid, target_triangles: settings.triangles, cut_above_plane: cut },
        &|f, label| r.at(0.65, 0.12, f, "Objet 3D : maillage", label.to_owned()),
    )?;
    report.push(format!(
        "Maillage : grille {} ({:.2} mm), {} triangles en {}",
        settings.grid,
        solid.grid.vs * 1000.0,
        obj.index.len() / 3,
        duration(t1.elapsed().as_secs_f32())
    ));
    r.check()?;

    // 4. Cleaned splat: the object only (no table, sheet or floating specks).
    let diag = scan.object_box.diagonal();
    let total = ply.len();
    let keep: Vec<bool> = gaussians
        .iter()
        .map(|g| scan.plane.height(g.mean) >= cut && g.scale.max_element() < 0.1 * diag && solid.is_near(g.mean))
        .collect();
    ply.retain(|i| keep[i]);
    drop(gaussians);
    report.push(format!("Splat nettoyé : {} gaussiennes gardées sur {}", ply.len(), total));
    if ply.len() < 1000 || obj.index.len() / 3 < 2000 {
        bail!(
            "Objet presque vide ({} gaussiennes, {} triangles) : le splat n'a pas assez appris. \
             Essayer une qualité plus élevée, et vérifier que la boîte de capture entoure bien l'objet.",
            ply.len(),
            obj.index.len() / 3
        );
    }

    // 5. Texture.
    let t2 = Instant::now();
    mesh::compute_normals(&mut obj);
    let tex_frames = scan.texture_frames();
    let textured = texture::build(&obj, &tex_frames, &scan.dir, settings.texture, &|f, label| {
        r.at(0.77, 0.18, f, "Objet 3D : texture", label.to_owned())
    })?;
    r.check()?;
    r.at(0.95, 0.05, 0.0, "Enregistrement", "Compression de la texture…".into());
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 92).encode(
        &textured.atlas,
        textured.atlas_size as u32,
        textured.atlas_size as u32,
        image::ExtendedColorType::Rgb8,
    )?;
    report.push(format!(
        "Texture : {} px depuis {} photos en {}",
        textured.atlas_size,
        tex_frames.len(),
        duration(t2.elapsed().as_secs_f32())
    ));

    // 6. Files: GLB and splat (object standing at the origin), plus the completed zip.
    let origin = scan.object_box.base - scan.plane.normal * scan.plane.height(scan.object_box.base);
    let folder = output_folder(zip);
    fs::create_dir_all(&folder).with_context(|| format!("Impossible de créer {}", folder.display()))?;
    let glb_path = folder.join("objet.glb");
    glb::write(&textured, origin, &jpeg, &glb_path)?;
    let glb_bytes = fs::read(&glb_path)?;

    // Phone copy: world coordinates (like the phone's own model.ply), at most N gaussians.
    let phone_ply = limit_splats(&ply, settings.phone_splats)?;
    let phone_path = work.join("model.ply");
    phone_ply.write(&phone_path)?;
    drop(phone_ply);

    ply.translate(-origin)?;
    let splat_path = folder.join("splat_objet.ply");
    ply.write(&splat_path)?;

    let info = viewpoint(&scan, &obj);
    let settings_json = json!({
        "format": 1,
        "app": format!("Pict2Obj PC {VERSION}"),
        "created": iso_now(),
        "settings": {
            "steps": steps, "max_resolution": settings.max_resolution, "max_splats": settings.max_splats,
            "grid": settings.grid, "triangles": settings.triangles, "texture": settings.texture,
            "phone_splats": settings.phone_splats
        },
        "splats": ply.len(),
        "triangles": obj.index.len() / 3,
        "texture_size": textured.atlas_size,
        "seconds": started.elapsed().as_secs(),
    });
    report.push(format!("Durée totale : {}", duration(started.elapsed().as_secs_f32())));
    let report_text = report.join("\n");
    fs::write(folder.join("rapport.txt"), &report_text)?;

    r.at(0.95, 0.05, 0.5, "Enregistrement", "Zip pour le téléphone…".into());
    let zip_out = folder.join(format!(
        "{}_PC.zip",
        zip.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "scan".into())
    ));
    write_completed_zip(
        zip,
        &zip_out,
        &prefix,
        &[
            ("mesh/objet.glb", glb_bytes),
            ("model/model.ply", fs::read(&phone_path)?),
            ("model/info.json", serde_json::to_vec_pretty(&info)?),
            ("pc/reconstruction.json", serde_json::to_vec_pretty(&settings_json)?),
            ("pc/rapport.txt", report_text.clone().into_bytes()),
        ],
    )?;
    r.at(1.0, 0.0, 1.0, "Terminé", String::new());
    Ok(Outputs { folder, glb: glb_path, splat: splat_path, zip: zip_out, report: report_text })
}

/// Height above the support plane under which everything is removed. The splat's support layer
/// (sheet, table) can sit a few millimetres off the plane given by the markers: find the layer in
/// the gaussians under the box and cut 1.5 mm above its top (2 mm above the plane by default).
fn support_cut(scan: &Scan, gaussians: &[crate::splat::Gaussian]) -> f32 {
    const BIN: f32 = 0.0005;
    const LOW: f32 = -0.015;
    let mut bins = [0usize; 60]; // -15 mm .. +15 mm
    let e = scan.object_box.crop_half_extents(0.15);
    for g in gaussians {
        if g.opacity < 0.5 {
            continue;
        }
        let l = scan.object_box.to_local(g.mean);
        if l.x.abs() > e.x || l.z.abs() > e.z {
            continue;
        }
        let h = scan.plane.height(g.mean);
        let b = ((h - LOW) / BIN).floor();
        if b >= 0.0 && (b as usize) < bins.len() {
            bins[b as usize] += 1;
        }
    }
    let (peak, &count) = bins.iter().enumerate().max_by_key(|(_, c)| **c).unwrap_or((0, &0));
    if count < 200 {
        return 0.002;
    }
    let mut top = peak;
    while top + 1 < bins.len() && bins[top + 1] * 5 >= count {
        top += 1;
    }
    let layer_top = LOW + (top + 1) as f32 * BIN;
    (layer_top + 0.0015).clamp(0.002, 0.012)
}

/// Copy with the `max` most visible gaussians (opacity × size).
fn limit_splats(ply: &SplatPly, max: usize) -> Result<SplatPly> {
    let max = max.max(1);
    if ply.len() <= max {
        return Ok(ply.subset(|_| true));
    }
    let op = ply.index("opacity")?;
    let sc = [ply.index("scale_0")?, ply.index("scale_1")?, ply.index("scale_2")?];
    let score: Vec<f32> = (0..ply.len())
        .map(|i| {
            let r = ply.row(i);
            let o = 1.0 / (1.0 + (-r[op]).exp());
            let size = ((r[sc[0]] + r[sc[1]] + r[sc[2]]) / 3.0).exp();
            let s = o * size;
            if s.is_finite() { s } else { 0.0 }
        })
        .collect();
    let mut order: Vec<usize> = (0..ply.len()).collect();
    order.select_nth_unstable_by(max - 1, |a, b| score[*b].total_cmp(&score[*a]));
    let mut keep = vec![false; ply.len()];
    for &i in &order[..max] {
        keep[i] = true;
    }
    Ok(ply.subset(|i| keep[i]))
}

/// Default viewpoint for the phone's splat viewer (same keys and angles as the phone).
fn viewpoint(scan: &Scan, obj: &mesh::Mesh) -> serde_json::Value {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &obj.position {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let target = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(0.01);
    let distance = radius * 1.3 * 2.0 * 1.2 / 0.85;
    let mut elevations: Vec<f32> = scan
        .frames
        .iter()
        .map(|f| {
            let d = f.eye() - target;
            d.y.atan2((d.x * d.x + d.z * d.z).sqrt()).to_degrees()
        })
        .collect();
    elevations.sort_by(f32::total_cmp);
    let elevation = elevations.get(elevations.len() / 2).copied().unwrap_or(30.0).clamp(3.0, 80.0);
    let d = scan.frames[0].eye() - target;
    let azimuth = d.x.atan2(d.z).to_degrees();
    json!({"target": [target.x, target.y, target.z], "distance": distance, "elevation_deg": elevation, "azimuth_deg": azimuth})
}

/// Copy of the original zip with mesh/, model/ and pc/ replaced by the PC results.
fn write_completed_zip(original: &Path, out: &Path, prefix: &str, files: &[(&str, Vec<u8>)]) -> Result<()> {
    let mut src = zip::ZipArchive::new(fs::File::open(original)?)?;
    let tmp = out.with_extension("zip.part");
    let mut dst = zip::ZipWriter::new(fs::File::create(&tmp)?);
    let replaced = ["mesh/", "model/", "pc/"].map(|d| format!("{prefix}{d}"));
    for i in 0..src.len() {
        let entry = src.by_index_raw(i)?;
        let name = entry.name().map(|n| n.into_owned()).unwrap_or_default();
        if replaced.iter().any(|d| name.starts_with(d.as_str())) {
            continue;
        }
        dst.raw_copy_file(entry)?;
    }
    let stored = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(true);
    let deflated = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated).large_file(true);
    for (path, bytes) in files {
        // GLB (JPEG inside) and PLY floats hardly compress: store them, it is much faster.
        let options = if path.ends_with(".json") || path.ends_with(".txt") { deflated } else { stored };
        dst.start_file(format!("{prefix}{path}"), options)?;
        dst.write_all(bytes)?;
    }
    dst.finish()?;
    fs::rename(&tmp, out)?;
    Ok(())
}

pub fn duration(seconds: f32) -> String {
    let s = seconds.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{} h {:02} min", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{} min {:02} s", s / 60, s % 60)
    } else {
        format!("{s} s")
    }
}

fn iso_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

