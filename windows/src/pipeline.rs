//! The whole reconstruction: zip → splat (GPU) → cleaned splat + textured mesh → files, and a
//! completed copy of the zip that the phone app can import back.

use crate::scan::{self, Scan};
use crate::cache::{self, Cache, Data};
use crate::{align, glb, mesh, poses, splat::SplatPly, texture, train};
use anyhow::{Context, Result, bail};
use glam::Vec3;
use serde_json::json;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Photo alignment passes before the texture (the phone uses 3).
const ALIGN_PASSES: usize = 3;

/// Development: PICT2OBJ_ALIGN_PASSES=N overrides the number of alignment passes.
fn align_passes() -> usize {
    std::env::var("PICT2OBJ_ALIGN_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(ALIGN_PASSES)
}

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
    /// What to produce: the textured 3D object and/or the splat.
    pub make_glb: bool,
    pub make_splat: bool,
    /// Shape of the 3D object from the phone's cut-outs (fast, hollows filled) instead of from
    /// a splat computed on the graphics card (slower, keeps hollows).
    pub fast_shape: bool,
    /// With the silhouette shape: also carve the hollows measured on the photos (« avec creux »).
    pub hollows: bool,
}

impl Settings {
    /// Training actually run. For the 3D object alone the splat only has to give the shape (the
    /// texture comes from the photos), so a shorter training at a smaller size is enough.
    /// Whether the graphics card has to compute a splat at all.
    pub fn needs_training(&self) -> bool {
        self.make_splat || (self.make_glb && !self.fast_shape)
    }

    /// Multi-view depth for the shape « avec creux » (None: not used).
    pub fn hollow_params(&self) -> Option<crate::mvs::Params> {
        (self.make_glb && self.fast_shape && self.hollows)
            .then(|| crate::mvs::Params { map: (self.grid * 3 / 4).clamp(256, 512), neighbours: 6 })
    }

    pub fn training(&self) -> (u32, u32) {
        let steps = self.steps.max(100);
        if self.make_splat {
            (steps, self.max_resolution)
        } else {
            ((steps / 2).clamp(3000.min(steps), 10_000), self.max_resolution.min(1600))
        }
    }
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
        Settings {
            steps,
            max_resolution,
            max_splats,
            grid,
            triangles,
            texture,
            phone_splats: 500_000,
            make_glb: true,
            make_splat: false,
            fast_shape: true,
            hollows: false,
        }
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
    pub glb: Option<PathBuf>,
    pub splat: Option<PathBuf>,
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

/// `recompute_all`: ignore the results kept from the previous run of this zip.
pub fn run(
    zip: &Path,
    settings: Settings,
    recompute_all: bool,
    callback: &(dyn Fn(Progress) + Sync),
    cancel: &AtomicBool,
) -> Result<Outputs> {
    remove_stale_work_dirs();
    let work = std::env::temp_dir().join(format!("pict2obj-pc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).context("Dossier temporaire impossible à créer")?;
    let result = run_in(zip, settings, recompute_all, &work, &Reporter { callback, cancel });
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

fn run_in(zip: &Path, settings: Settings, recompute_all: bool, work: &Path, r: &Reporter) -> Result<Outputs> {
    let started = Instant::now();
    if !settings.make_glb && !settings.make_splat {
        bail!("Rien à faire : cocher l'objet 3D, le splat, ou les deux");
    }
    let mut report = vec![format!("Pict2Obj PC {VERSION} — {}", zip.display()), format!("Réglages : {settings:?}")];

    // 1. Unpack and read the scan.
    r.at(0.0, 0.03, 0.0, "Lecture du zip", String::new());
    let (dir, prefix) = scan::extract_zip(zip, &work.join("scan"), |f| r.at(0.0, 0.03, f, "Lecture du zip", String::new()))?;
    r.check()?;
    let mut scan = scan::load(&dir)?;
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

    if settings.make_glb && settings.fast_shape && scan.masks.is_empty() {
        bail!(
            "Ce zip ne contient pas les détourages du téléphone, nécessaires à la forme « Silhouettes ». \
             Lancer le détourage sur le téléphone avant de partager le zip, ou choisir la forme « Carte graphique »."
        );
    }

    // Results kept from the previous run of this zip: start again at the first changed step.
    // Development: PICT2OBJ_NO_POSES=1 keeps the phone's poses (comparisons), in its own cache.
    let no_poses = std::env::var_os("PICT2OBJ_NO_POSES").is_some();
    let mut keys = cache::keys(&settings);
    if no_poses {
        keys.poses.push_str(" sans");
        keys.splat = keys.splat.map(|k| k + " sans-poses");
        keys.shape.push_str(" sans-poses");
        keys.triangles.push_str(" sans-poses");
    }
    let mut store = Cache::open(zip, recompute_all);
    let mut reused: Vec<&str> = Vec::new();
    let mut store_warning: Option<String> = None;
    let keep = |store: &mut Cache, step: &str, key: &str, file: &str, data: Data, seconds: f32, extra: serde_json::Value| {
        let saved = store.put(step, key, file, data, seconds, extra);
        if let Err(e) = saved {
            let _ = store.forget(step);
            Some(format!("Résultats intermédiaires non gardés ({e:#}) : le prochain calcul repartira de cette étape"))
        } else {
            None
        }
    };

    // 1b. Pose refinement: the photos tied together by their common points (bundle adjustment).
    // The phone's poses are kept for the shape from its cut-outs (see step 3).
    let phone_frames = scan.frames.clone();
    let phone_corrections: Vec<[f32; 2]> = scan.masks.iter().map(|m| m.pose_correction).collect();
    let cached_poses = store
        .get(cache::POSES, &keys.poses)
        .filter(|_| !no_poses)
        .and_then(|path| serde_json::from_slice::<serde_json::Value>(&fs::read(path).ok()?).ok())
        .and_then(|v| poses::Refined::from_json(&v, scan.frames.len()));
    match cached_poses {
        Some((found, summary)) => {
            reused.push("recalage des poses");
            report.push(summary);
            poses::apply(&found, &mut scan);
        }
        None if no_poses => report.push("Recalage des poses : désactivé (PICT2OBJ_NO_POSES)".into()),
        None => {
            let t0 = Instant::now();
            r.at(0.03, 0.04, 0.0, "Recalage des poses", String::new());
            let refined = poses::refine(&scan, &|f, label| r.at(0.03, 0.04, f, "Recalage des poses", label.to_owned()))?;
            report.push(refined.outcome.summary());
            poses::apply(&refined.poses, &mut scan);
            let bytes = serde_json::to_vec_pretty(&refined.to_json())?;
            if let Some(w) = keep(&mut store, cache::POSES, &keys.poses, "poses.json", Data::Bytes(&bytes), t0.elapsed().as_secs_f32(), json!({})) {
                store_warning.get_or_insert(w);
            }
        }
    }
    r.check()?;

    // 2. Splat of the whole scene on the GPU (not needed for a silhouette-shaped GLB alone).
    let scene = match &keys.splat {
        None => None,
        Some(key) => match store.get(cache::SPLAT, key) {
            Some(path) => {
                reused.push("splat");
                Some(path)
            }
            None => {
                let t0 = Instant::now();
                let path = train_splat(&scan, settings, work, r, &mut report)?;
                let seconds = t0.elapsed().as_secs_f32();
                let (steps, res) = settings.training();
                let extra = json!({ "seconds_per_iteration": seconds / steps.max(1) as f32, "resolution": res });
                if let Some(w) = keep(&mut store, cache::SPLAT, key, "splat_scene.ply", Data::Copy(&path), seconds, extra) {
                    store_warning.get_or_insert(w);
                }
                Some(path)
            }
        },
    };
    r.check()?;

    // 3. Solid object and full-detail surface.
    let t1 = Instant::now();
    let (mut ply, gaussians) = match &scene {
        Some(path) => {
            r.at(0.65, 0.02, 0.0, "Objet 3D : forme", "Lecture du splat".into());
            let ply = SplatPly::read(path)?;
            let g = ply.gaussians()?;
            (Some(ply), g)
        }
        None => (None, Vec::new()),
    };
    // Support cut measured in the splat when there is one (the silhouette shape keeps the default
    // cut, so that it does not depend on whether a splat was also made).
    let cut = support_cut(&scan, &gaussians);
    let silhouettes = settings.make_glb && settings.fast_shape;
    let shape_cut = if silhouettes { support_cut(&scan, &[]) } else { cut };
    report.push(format!("Coupe du support à {:.1} mm au-dessus de la feuille", shape_cut * 1000.0));
    report.push(if silhouettes {
        "Forme de l'objet 3D : silhouettes du téléphone (rapide)".to_owned()
    } else if scan.masks.is_empty() {
        "Forme de l'objet 3D : splat (précise)".to_owned()
    } else {
        "Forme de l'objet 3D : silhouettes du téléphone + creux vus par le splat (précise)".to_owned()
    });
    let options = mesh::MeshOptions {
        resolution: settings.grid,
        target_triangles: settings.triangles,
        cut_above_plane: shape_cut,
        hollows: settings.hollow_params(),
    };
    let shape_grid = mesh::shape_resolution(scan.object_box, settings.grid, !scan.masks.is_empty());
    if (shape_grid as f32) < 0.95 * settings.grid as f32 {
        report.push(format!(
            "Grille de la forme limitée à {shape_grid} (0,5 mm) : plus fin, les silhouettes rendent la surface froissée"
        ));
    }
    let cached_shape = store.get(cache::SHAPE, &keys.shape).and_then(|path| {
        let mesh = mesh::Mesh::from_bytes(&fs::read(&path).ok()?)?;
        let solid_bytes = fs::read(store.side_file(cache::SHAPE, "solid")?).ok()?;
        let solid = mesh::Solid::from_bytes(&solid_bytes, scan.object_box, shape_grid)?;
        Some((mesh, solid))
    });
    let (full, solid) = match cached_shape {
        Some(found) => {
            reused.push("forme");
            found
        }
        None => {
            // The phone made its cut-outs with its own poses (framing, clean-up voted across the
            // photos): the shape carved by those cut-outs uses the same poses, or the corrected
            // photos would cut away parts of the object that their cut-outs had trimmed.
            let with_masks = !scan.masks.is_empty();
            let refined_frames = with_masks.then(|| std::mem::replace(&mut scan.frames, phone_frames.clone()));
            let refined_corrections: Vec<[f32; 2]> = scan.masks.iter().map(|m| m.pose_correction).collect();
            if with_masks {
                for (m, pc) in scan.masks.iter_mut().zip(&phone_corrections) {
                    m.pose_correction = *pc;
                }
            }
            let built = mesh::build_shape(
                &scan,
                if silhouettes { None } else { Some(&gaussians) },
                &options,
                &|f, label| r.at(0.67, 0.08, f, "Objet 3D : forme", label.to_owned()),
            );
            if let Some(frames) = refined_frames {
                scan.frames = frames;
            }
            for (m, pc) in scan.masks.iter_mut().zip(refined_corrections) {
                m.pose_correction = pc;
            }
            let (full, solid) = built?;
            let solid_file = "forme_solide.bin";
            let saved = store.put_side_file(cache::SHAPE, solid_file, &solid.to_bytes()).map_err(|e| format!("{e:#}"));
            let warning = match saved {
                Ok(()) => keep(
                    &mut store,
                    cache::SHAPE,
                    &keys.shape,
                    "forme_surface.bin",
                    Data::Bytes(&full.to_bytes()),
                    t1.elapsed().as_secs_f32(),
                    json!({ "solid": solid_file, "grid": settings.grid }),
                ),
                Err(e) => Some(format!("Résultats intermédiaires non gardés ({e})")),
            };
            if let Some(w) = warning {
                store_warning.get_or_insert(w);
            }
            (full, solid)
        }
    };
    r.check()?;

    // 3b. Simplified to the requested number of triangles, and the photo alignment on it.
    let t_tri = Instant::now();
    let cached_tri = store.get(cache::TRIANGLES, &keys.triangles).and_then(|path| {
        let mesh = mesh::Mesh::from_bytes(&fs::read(&path).ok()?)?;
        let shifts: Vec<[f32; 2]> = serde_json::from_value(store.extra(cache::TRIANGLES, "shifts")?.clone()).ok()?;
        let gains: Vec<[f32; 3]> = serde_json::from_value(store.extra(cache::TRIANGLES, "gains")?.clone()).ok()?;
        (gains.len() == shifts.len()).then_some((mesh, shifts, gains))
    });
    let tex_frames = scan.texture_frames();
    let (mut obj, shifts, gains) = match cached_tri {
        Some((mesh, shifts, gains)) if shifts.len() == tex_frames.len() || !settings.make_glb => {
            reused.push("triangles et recalage des photos");
            (mesh, shifts, gains)
        }
        _ => {
            r.at(0.75, 0.02, 0.0, "Objet 3D : forme", "Simplification".into());
            let mut obj = full;
            mesh::finish(&mut obj, options.target_triangles);
            let (shifts, gains) = if settings.make_glb {
                let a = align::align(&obj, &tex_frames, &scan.frames, &scan.masks, &scan.dir, align_passes(), scan.equalize_colors, &|f, label| {
                    r.at(0.77, 0.05, f, "Objet 3D : texture", label.to_owned())
                })?;
                (a.shifts, a.gains)
            } else {
                (Vec::new(), Vec::new())
            };
            r.check()?;
            // Without the GLB no alignment was made: do not keep the step (it would lack it).
            if settings.make_glb
                && let Some(w) = keep(
                    &mut store,
                    cache::TRIANGLES,
                    &keys.triangles,
                    "triangles.bin",
                    Data::Bytes(&obj.to_bytes()),
                    t_tri.elapsed().as_secs_f32(),
                    json!({ "shifts": shifts, "gains": gains }),
                )
            {
                store_warning.get_or_insert(w);
            }
            (obj, shifts, gains)
        }
    };
    report.push(format!(
        "Maillage : grille {} ({:.2} mm), {} triangles en {}",
        shape_grid,
        solid.grid.vs * 1000.0,
        obj.index.len() / 3,
        duration(t1.elapsed().as_secs_f32())
    ));
    if let Some((share, refused)) = solid.hollowed {
        report.push(if refused {
            format!("Creux vus par le splat : {:.0} % de l'objet, invraisemblable, forme des silhouettes gardée", share * 100.0)
        } else {
            format!(
                "Creux vus {} : {:.1} % de la forme des silhouettes retirés",
                if settings.hollow_params().is_some() { "sur les photos" } else { "par le splat" },
                share * 100.0
            )
        });
    }
    if settings.make_glb && std::env::var_os("PICT2OBJ_METRIC").is_some() {
        let d = align::disagreement(&obj, &tex_frames, &scan.frames, &scan.masks, &scan.dir, &shifts);
        report.push(format!("Mesure (dév.) : désaccord des couleurs entre photos {d:.2}"));
        let zero = vec![[0f32; 2]; tex_frames.len()];
        let d0 = align::disagreement(&obj, &tex_frames, &scan.frames, &scan.masks, &scan.dir, &zero);
        report.push(format!("Mesure (dév.) : sans décalage 2D {d0:.2}"));
    }
    if settings.make_glb {
        let mut moves: Vec<f32> = shifts.iter().map(|s| s[0].hypot(s[1])).collect();
        moves.sort_by(f32::total_cmp);
        if let (Some(mid), Some(max)) = (moves.get(moves.len() / 2), moves.last()) {
            report.push(format!("Recalage des photos : décalage médian {mid:.1} px, maximum {max:.1} px"));
        }
        if scan.equalize_colors && !gains.is_empty() {
            let spread = gains.iter().map(|g| (g[0] + g[1] + g[2]) / 3.0).fold((f32::MAX, f32::MIN), |(lo, hi), g| (lo.min(g), hi.max(g)));
            report.push(format!("Couleurs égalisées entre les photos : gains de {:.2} à {:.2}", spread.0, spread.1));
        }
    }
    if obj.index.len() / 3 < 2000 {
        bail!(
            "Objet presque vide ({} triangles). Vérifier que la boîte de capture entoure bien l'objet{}.",
            obj.index.len() / 3,
            if silhouettes { " et que le détourage du téléphone est correct" } else { ", ou choisir une qualité plus élevée" }
        );
    }
    report.push(if reused.is_empty() {
        "Étapes reprises du calcul précédent : aucune (tout est recalculé)".to_owned()
    } else {
        format!("Étapes reprises du calcul précédent : {}", reused.join(", "))
    });
    if let Some(w) = &store_warning {
        report.push(w.clone());
    }
    r.check()?;

    // 4. Cleaned splat: the object only (no table, sheet or floating specks).
    if let Some(ply) = ply.as_mut() {
        let diag = scan.object_box.diagonal();
        let total = ply.len();
        let keep: Vec<bool> = gaussians
            .iter()
            .map(|g| scan.plane.height(g.mean) >= cut && g.scale.max_element() < 0.1 * diag && solid.is_near(g.mean))
            .collect();
        ply.retain(|i| keep[i]);
        report.push(format!("Splat nettoyé : {} gaussiennes gardées sur {}", ply.len(), total));
        if settings.make_splat && ply.len() < 1000 {
            bail!(
                "Splat presque vide ({} gaussiennes) : il n'a pas assez appris. Essayer une qualité plus élevée, \
                 et vérifier que la boîte de capture entoure bien l'objet.",
                ply.len()
            );
        }
    }
    drop(gaussians);
    let (steps, max_resolution) = if settings.needs_training() { settings.training() } else { (0, 0) };

    let origin = scan.object_box.base - scan.plane.normal * scan.plane.height(scan.object_box.base);
    let folder = output_folder(zip);
    fs::create_dir_all(&folder).with_context(|| format!("Impossible de créer {}", folder.display()))?;
    let mut zip_files: Vec<(&str, Vec<u8>)> = Vec::new();

    // 5. Texture and GLB.
    let mut glb_path = None;
    let mut texture_size = 0;
    if settings.make_glb {
        let t2 = Instant::now();
        mesh::compute_normals(&mut obj);
        let mask_of: std::collections::HashMap<&str, &scan::PhoneMask> =
            scan.masks.iter().filter(|m| m.frame < scan.frames.len()).map(|m| (scan.frames[m.frame].file.as_str(), m)).collect();
        let tex_masks: Vec<Option<&scan::PhoneMask>> = tex_frames.iter().map(|f| mask_of.get(f.file.as_str()).copied()).collect();
        let textured = texture::build(&obj, &tex_frames, &shifts, &gains, &tex_masks, &scan.dir, settings.texture, &|f, label| {
            r.at(0.82, 0.13, f, "Objet 3D : texture", label.to_owned())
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
        texture_size = textured.atlas_size;
        report.push(format!(
            "Texture : {} px depuis {} photos en {}",
            textured.atlas_size,
            tex_frames.len(),
            duration(t2.elapsed().as_secs_f32())
        ));
        let path = folder.join("objet.glb");
        glb::write(&textured, origin, &jpeg, &path)?;
        if store_warning.is_none() {
            let _ = store.set_texture_seconds(t2.elapsed().as_secs_f32(), settings.texture);
        }
        zip_files.push(("mesh/objet.glb", fs::read(&path)?));
        glb_path = Some(path);
    }

    // 6. Splat: object standing at the origin for the PC, world coordinates for the phone
    // (like the phone's own model.ply), at most N gaussians.
    let mut splat_path = None;
    if settings.make_splat
        && let Some(ply) = ply.as_mut()
    {
        r.at(0.95, 0.05, 0.2, "Enregistrement", "Splat…".into());
        let phone_ply = limit_splats(ply, settings.phone_splats)?;
        let phone_path = work.join("model.ply");
        phone_ply.write(&phone_path)?;
        drop(phone_ply);
        zip_files.push(("model/model.ply", fs::read(&phone_path)?));
        zip_files.push(("model/info.json", serde_json::to_vec_pretty(&viewpoint(&scan, &obj))?));
        ply.translate(-origin)?;
        let path = folder.join("splat_objet.ply");
        ply.write(&path)?;
        splat_path = Some(path);
    }

    let settings_json = json!({
        "format": 1,
        "app": format!("Pict2Obj PC {VERSION}"),
        "created": iso_now(),
        "settings": {
            "steps": steps, "max_resolution": max_resolution, "max_splats": settings.max_splats,
            "grid": settings.grid, "triangles": settings.triangles, "texture": settings.texture,
            "phone_splats": settings.phone_splats, "glb": settings.make_glb, "splat": settings.make_splat,
            "shape": if silhouettes { "silhouettes" } else { "splat" }
        },
        "splats": ply.as_ref().filter(|_| settings.make_splat).map_or(0, SplatPly::len),
        "triangles": if settings.make_glb { obj.index.len() / 3 } else { 0 },
        "texture_size": texture_size,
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
    zip_files.push(("pc/reconstruction.json", serde_json::to_vec_pretty(&settings_json)?));
    zip_files.push(("pc/rapport.txt", report_text.clone().into_bytes()));
    write_completed_zip(zip, &zip_out, &prefix, &zip_files)?;
    r.at(1.0, 0.0, 1.0, "Terminé", String::new());
    Ok(Outputs { folder, glb: glb_path, splat: splat_path, zip: zip_out, report: report_text })
}

/// Trains the splat of the whole scene; returns the exported .ply.
fn train_splat(scan: &Scan, settings: Settings, work: &Path, r: &Reporter, report: &mut Vec<String>) -> Result<PathBuf> {
    // Developer test only: PICT2OBJ_SCENE_PLY reuses a scene splat (or keeps a copy of the new one).
    let reuse = std::env::var_os("PICT2OBJ_SCENE_PLY").map(PathBuf::from);
    if let Some(path) = reuse.as_ref().filter(|p| p.is_file()) {
        report.push(format!("Splat réutilisé : {}", path.display()));
        return Ok(path.clone());
    }
    let scene_ply = train_splat_on_gpu(scan, settings, work, r, report)?;
    if let Some(path) = reuse {
        fs::copy(&scene_ply, &path).with_context(|| format!("Copie du splat vers {}", path.display()))?;
    }
    Ok(scene_ply)
}

fn train_splat_on_gpu(scan: &Scan, settings: Settings, work: &Path, r: &Reporter, report: &mut Vec<String>) -> Result<PathBuf> {
    train::write_dataset(scan)?;
    let t0 = Instant::now();
    let (steps, max_resolution) = settings.training();
    // Time left from the pace after the start (photo loading and GPU warm-up are slow).
    let pace_start: std::sync::Mutex<Option<(u32, Instant)>> = std::sync::Mutex::new(None);
    let train_dir = work.join("train");
    fs::create_dir_all(&train_dir)?;
    let gpu_line: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    r.at(0.07, 0.58, 0.0, "Préparation de la carte graphique", "Chargement des photos…".into());
    let scene_ply = train::train(
        scan,
        &train::TrainOptions { steps, max_resolution, max_splats: settings.max_splats },
        &train_dir,
        "scene.ply",
        |iter, splats| {
            let warm_up = (steps / 50).max(50);
            let mut start = pace_start.lock().unwrap_or_else(|e| e.into_inner());
            if start.is_none() && iter >= warm_up {
                *start = Some((iter, Instant::now()));
            }
            let left = match *start {
                Some((i0, t)) if iter >= i0 + 50 => {
                    t.elapsed().as_secs_f32() / (iter - i0) as f32 * steps.saturating_sub(iter) as f32
                }
                _ => f32::NAN,
            };
            drop(start);
            let eta = if left.is_finite() { format!(", reste ≈ {}", duration(left)) } else { String::new() };
            r.at(
                0.07,
                0.58,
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
        |line| {
            if line.starts_with("Carte graphique") {
                *gpu_line.lock().unwrap_or_else(|e| e.into_inner()) = Some(line.clone());
            }
            r.at(0.07, 0.58, 0.0, "Splat 3D sur la carte graphique", line)
        },
    );
    if let Some(line) = gpu_line.into_inner().unwrap_or_else(|e| e.into_inner()) {
        report.push(line);
    }
    let scene_ply = scene_ply?;
    report.push(format!(
        "Splat : {} itérations à {} px en {}{}",
        steps,
        max_resolution,
        duration(t0.elapsed().as_secs_f32()),
        if settings.make_splat { "" } else { " (calcul court : forme de l'objet seulement)" }
    ));
    Ok(scene_ply)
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
    // Only the folders produced here replace the phone's (a GLB-only run keeps its splat).
    let mut replaced: Vec<String> = Vec::new();
    for (path, _) in files {
        if let Some((dir, _)) = path.split_once('/') {
            let d = format!("{prefix}{dir}/");
            if !replaced.contains(&d) {
                replaced.push(d);
            }
        }
    }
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

