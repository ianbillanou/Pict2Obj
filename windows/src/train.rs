//! Step 1: Gaussian Splatting of the whole scene on the GPU with Brush (DirectX 12 / Vulkan, any
//! graphics card). The photos are used as they are (no cut-out): the object is cropped afterwards.

use crate::scan::Scan;
use anyhow::{Context, Result, bail};
use brush_process::DataSource;
use brush_process::burn_init_setup;
use brush_process::config::TrainStreamConfig;
use brush_process::create_process_with_device;
use brush_process::message::{ProcessMessage, TrainMessage};
use glam::Vec3;
use serde_json::json;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tokio_stream::StreamExt;

/// The GPU can be set up only once per process (Brush/Burn refuse a second setup): it is
/// kept for every later reconstruction started from the same window.
static DEVICE: tokio::sync::OnceCell<brush_process::ProcessDevice> = tokio::sync::OnceCell::const_new();

pub struct TrainOptions {
    pub steps: u32,
    pub max_resolution: u32,
    pub max_splats: u32,
}

pub const INIT_PLY: &str = "init_points.ply";

/// Writes Brush's transforms.json (only the photos kept) and seed points over the scan folder.
pub fn write_dataset(scan: &Scan) -> Result<()> {
    let frames: Vec<_> = scan
        .frames
        .iter()
        .map(|f| {
            let m = f.c2w.transpose().to_cols_array_2d(); // rows
            json!({
                "file_path": f.file,
                "transform_matrix": m,
                "fl_x": f.fx, "fl_y": f.fy, "cx": f.cx, "cy": f.cy, "w": f.w, "h": f.h,
            })
        })
        .collect();
    let first = &scan.frames[0];
    let doc = json!({
        "fl_x": first.fx, "fl_y": first.fy, "cx": first.cx, "cy": first.cy, "w": first.w, "h": first.h,
        "ply_file_path": INIT_PLY,
        "frames": frames,
    });
    fs::write(scan.dir.join("transforms.json"), serde_json::to_vec_pretty(&doc)?)?;
    write_init_points(scan, &scan.dir.join(INIT_PLY))
}

/// Seeds: many points in the capture box (the object), fewer around it out to the cameras
/// (table, room), so that the background does not have to be grown from the object.
fn write_init_points(scan: &Scan, path: &Path) -> Result<()> {
    let b = &scan.object_box;
    let center = b.center();
    let far = scan.frames.iter().map(|f| (f.eye() - center).length()).fold(0.0f32, f32::max).max(0.3) * 1.5;
    let e = b.crop_half_extents(0.1);
    let mut rng = Lcg(0x5eed);
    let mut points: Vec<(Vec3, [u8; 3])> = Vec::new();
    for _ in 0..30_000 {
        let l = Vec3::new(rng.sym() * e.x, rng.unit() * e.y, rng.sym() * e.z);
        points.push((b.to_world(l), [128, 128, 128]));
    }
    let mut tries = 0;
    while points.len() < 60_000 && tries < 1_000_000 {
        tries += 1;
        let d = Vec3::new(rng.sym(), rng.sym(), rng.sym());
        if d.length_squared() > 1.0 {
            continue;
        }
        let p = center + d * far;
        if !b.contains(p, 0.1) {
            points.push((p, [110, 110, 110]));
        }
    }
    let mut out = Vec::with_capacity(points.len() * 15 + 256);
    write!(
        out,
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        points.len()
    )?;
    for (p, c) in &points {
        for v in [p.x, p.y, p.z] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(c);
    }
    fs::write(path, out)?;
    Ok(())
}

/// Small deterministic random generator (no extra dependency).
struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn sym(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// Trains and exports `<out_dir>/<name>`. `progress(iter, splats)` returns false to cancel.
pub fn train(
    scan: &Scan,
    options: &TrainOptions,
    out_dir: &Path,
    name: &str,
    mut progress: impl FnMut(u32, u32) -> bool + Send,
    mut log: impl FnMut(String) + Send,
) -> Result<PathBuf> {
    let steps = options.steps.max(100);
    let mut config = TrainStreamConfig::default();
    config.train_config.total_train_iters = steps;
    config.train_config.max_splats = options.max_splats.max(10_000);
    config.train_config.growth_stop_iter = config.train_config.growth_stop_iter.min(steps / 2).max(1);
    config.model_config.sh_degree = 3;
    config.load_config.max_resolution = options.max_resolution.max(256);
    config.process_config.export_every = steps;
    config.process_config.eval_every = u32::MAX;
    config.process_config.export_path = out_dir.to_string_lossy().into_owned();
    config.process_config.export_name = name.to_owned();
    let dataset = scan.dir.to_string_lossy().into_owned();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(16 << 20)
        .build()
        .context("Démarrage du moteur impossible")?;
    // Ok(true) = finished, Ok(false) = cancelled by the user.
    let outcome: Result<bool> = runtime.block_on(async move {
        if let Some(line) = gpu_description().await {
            log(line);
        }
        let device = DEVICE.get_or_init(burn_init_setup).await.clone();
        let mut process = create_process_with_device(DataSource::Path(dataset), device, async move |_| Some(config));
        let mut splats = 0u32;
        let mut done = false;
        let mut last_iter = 0u32;
        while let Some(message) = process.stream.next().await {
            match message {
                Ok(ProcessMessage::TrainMessage(TrainMessage::RefineStep { cur_splat_count, .. })) => {
                    splats = cur_splat_count;
                }
                Ok(ProcessMessage::TrainMessage(TrainMessage::TrainStep { iter, .. })) => {
                    if !progress(iter, splats) {
                        return Ok(false);
                    }
                    last_iter = iter;
                }
                Ok(ProcessMessage::TrainMessage(TrainMessage::DoneTraining)) => done = true,
                Ok(ProcessMessage::Warning { error }) => log(format!("Avertissement du moteur : {error}")),
                Ok(_) => {}
                Err(error) => bail!("Le calcul sur la carte graphique a échoué : {error:#}"),
            }
        }
        if !done && last_iter + 1 < steps {
            bail!(
                "Le calcul sur la carte graphique s'est arrêté à l'itération {last_iter} sur {steps}. \
                 Mémoire de la carte graphique insuffisante ? Essayer une qualité plus basse."
            );
        }
        Ok(true)
    });
    if !outcome? {
        bail!(crate::pipeline::CANCELLED);
    }
    let path = out_dir.join(name);
    if !path.is_file() {
        bail!("Le moteur n'a pas écrit le splat ({})", path.display());
    }
    Ok(path)
}

/// The graphics card the computation will most likely run on (the same choice as the engine's:
/// best performance, no window), with a warning when it is a software renderer (llvmpipe,
/// lavapipe, SwiftShader: the processor pretending to be a graphics card, very slow).
async fn gpu_description() -> Option<String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await
        .ok()?;
    let info = adapter.get_info();
    let name = info.name.trim().to_owned();
    let lower = name.to_lowercase();
    let software = info.device_type == wgpu::DeviceType::Cpu || ["llvmpipe", "lavapipe", "swiftshader", "basic render"].iter().any(|s| lower.contains(s));
    Some(if software {
        format!(
            "Carte graphique : {name} ({:?}) — ATTENTION : rendu logiciel par le processeur, très lent. \
             Vérifier le pilote de la carte graphique (sous Linux : paquet mesa-vulkan-drivers).",
            info.backend
        )
    } else {
        format!("Carte graphique : {name} ({:?})", info.backend)
    })
}
