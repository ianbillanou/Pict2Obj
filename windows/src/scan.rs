//! Reads a Pict2Obj scan (zip or folder): photos, per-photo camera, capture box and support plane.
//! Format: docs/scan_format.md.

use anyhow::{Context, Result, bail};
use glam::{Mat4, Vec3, Vec4};
use serde_json::Value;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// One photo with its pinhole camera (OpenGL axes: +X right, +Y up, -Z forward).
#[derive(Clone)]
pub struct Frame {
    pub file: String,
    pub c2w: Mat4,
    pub w2c: Mat4,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub w: u32,
    pub h: u32,
    /// "sheet", "sheet_nearby" or "arcore".
    pub pose_source: String,
    /// Pose corrected by the pose refinement (precise enough for the texture).
    pub refined: bool,
}

impl Frame {
    pub fn eye(&self) -> Vec3 {
        self.c2w.w_axis.truncate()
    }

    /// World point to pixel (u, v) and depth in front of the camera, at `scale` × the photo size.
    #[inline]
    pub fn project(&self, p: Vec3, scale: f32) -> Option<(f32, f32, f32)> {
        let c = self.w2c * Vec4::new(p.x, p.y, p.z, 1.0);
        let depth = -c.z;
        if depth <= 1e-4 {
            return None;
        }
        let u = (self.cx + self.fx * c.x / depth) * scale;
        let v = (self.cy - self.fy * c.y / depth) * scale;
        Some((u, v, depth))
    }
}

/// The capture box drawn on the phone (pavé or dôme), standing on the support.
#[derive(Clone, Copy)]
pub struct ObjectBox {
    pub base: Vec3,
    pub width: f32,
    pub depth: f32,
    pub height: f32,
    pub yaw: f32,
    pub dome: bool,
}

impl ObjectBox {
    pub fn to_local(&self, p: Vec3) -> Vec3 {
        let v = p - self.base;
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(v.x * c + v.z * s, v.y, -v.x * s + v.z * c)
    }

    pub fn to_world(&self, l: Vec3) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        self.base + Vec3::new(l.x * c - l.z * s, l.y, l.x * s + l.z * c)
    }

    /// Half extents of the cropping volume in box-local axes (x, height, z), with `margin`
    /// (fraction) plus 1 cm, because the box drawn on the phone is only approximate.
    pub fn crop_half_extents(&self, margin: f32) -> Vec3 {
        let pad = 0.01;
        Vec3::new(
            self.width * 0.5 * (1.0 + margin) + pad,
            self.height * (1.0 + margin) + pad,
            self.depth * 0.5 * (1.0 + margin) + pad,
        )
    }

    /// Inside the enlarged box (y measured from the base, not limited below: the plane does that).
    pub fn contains(&self, p: Vec3, margin: f32) -> bool {
        let l = self.to_local(p);
        let e = self.crop_half_extents(margin);
        if self.dome {
            let r = e.x.max(e.z);
            l.y <= e.y && (l.x * l.x + l.z * l.z).sqrt() <= r
        } else {
            l.x.abs() <= e.x && l.z.abs() <= e.z && l.y <= e.y
        }
    }

    pub fn center(&self) -> Vec3 {
        self.base + Vec3::Y * (self.height * 0.5)
    }

    pub fn diagonal(&self) -> f32 {
        Vec3::new(self.width, self.height, self.depth).length().max(1e-3)
    }
}

/// The support (table or printed sheet) as a plane: `height(p)` > 0 above it.
#[derive(Clone, Copy)]
pub struct Plane {
    pub point: Vec3,
    pub normal: Vec3,
}

impl Plane {
    pub fn height(&self, p: Vec3) -> f32 {
        (p - self.point).dot(self.normal)
    }
}

/// The phone's cut-out of one photo (when the phone already ran its own cut-out): alpha mask in
/// "studio" view pixels, and the photo → view mapping.
pub struct PhoneMask {
    pub frame: usize,
    pub photo_to_view: [f32; 9],
    pub pose_correction: [f32; 2],
    pub size: usize,
    pub alpha: Vec<u8>,
}

impl PhoneMask {
    /// Mask value (0..255) at a photo pixel, or None outside the view.
    pub fn at(&self, u: f32, v: f32) -> Option<u8> {
        let (u, v) = (u + self.pose_correction[0], v + self.pose_correction[1]);
        let a = &self.photo_to_view;
        let x = a[0] * u + a[1] * v + a[2];
        let y = a[3] * u + a[4] * v + a[5];
        if !(x >= 0.0 && y >= 0.0 && x < self.size as f32 && y < self.size as f32) {
            return None;
        }
        Some(self.alpha[y as usize * self.size + x as usize])
    }

    /// Mask value at a pixel of the photo's content (the projected pixel plus its shift).
    pub fn at_content(&self, x: f32, y: f32) -> Option<u8> {
        self.at(x - self.pose_correction[0], y - self.pose_correction[1])
    }
}

pub struct Scan {
    pub dir: PathBuf,
    pub masks: Vec<PhoneMask>,
    pub frames: Vec<Frame>,
    pub object_box: ObjectBox,
    pub plane: Plane,
    pub sheet_used: bool,
    pub skipped_frames: usize,
    /// Even out brightness and colour between the photos (the phone's choice for this scan).
    pub equalize_colors: bool,
}

impl Scan {
    /// Frames whose pose is precise enough to colour the mesh (printed-sheet or refined poses
    /// when there are enough of them, otherwise all of them).
    pub fn texture_frames(&self) -> Vec<&Frame> {
        let precise: Vec<&Frame> = self.frames.iter().filter(|f| f.pose_source == "sheet" || f.refined).collect();
        if self.sheet_used && precise.len() >= 12 { precise } else { self.frames.iter().collect() }
    }
}

fn f32_of(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

fn mat4_of(v: &Value) -> Option<Mat4> {
    let rows = v.as_array()?;
    if rows.len() < 3 {
        return None;
    }
    let mut m = [[0f32; 4]; 4];
    m[3] = [0.0, 0.0, 0.0, 1.0];
    for (r, row) in rows.iter().take(4).enumerate() {
        let row = row.as_array()?;
        if row.len() < 4 {
            return None;
        }
        for (c, x) in row.iter().take(4).enumerate() {
            m[r][c] = f32_of(x)?;
        }
    }
    let mat = Mat4::from_cols_array_2d(&m).transpose(); // rows → glam's column-major
    mat.is_finite().then_some(mat)
}

fn vec3_of(v: &Value) -> Option<Vec3> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some(Vec3::new(f32_of(&a[0])?, f32_of(&a[1])?, f32_of(&a[2])?))
}

/// Unpacks transforms.json and images/ of a scan zip into `dest`. Returns the scan folder and
/// its path inside the zip ("scan_…/" or "" when the files are at the top).
pub fn extract_zip(zip_path: &Path, dest: &Path, mut progress: impl FnMut(f32)) -> Result<(PathBuf, String)> {
    let file = fs::File::open(zip_path).with_context(|| format!("Impossible d'ouvrir {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file).context("Ce fichier n'est pas un zip valide")?;
    let mut root: Option<(PathBuf, String)> = None;
    let total = archive.len().max(1);
    for i in 0..archive.len() {
        progress(i as f32 / total as f32);
        let mut entry = archive.by_index(i)?;
        let Some(name) = entry.enclosed_name() else { continue };
        let file_name = name.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let parent_name = name.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or("");
        let studio_mask = parent_name == "studio" && (file_name == "views.json" || (file_name.starts_with("mask_") && file_name.ends_with(".png")));
        let wanted = file_name == "transforms.json" || studio_mask || (parent_name == "images" && !entry.is_dir());
        if !wanted {
            continue;
        }
        let out = dest.join(&name);
        if file_name == "transforms.json" {
            let depth = name.components().count();
            let better = root.as_ref().is_none_or(|(r, _)| r.components().count() > dest.components().count() + depth - 1);
            if better {
                let prefix: String = name
                    .parent()
                    .map(|p| p.components().map(|c| format!("{}/", c.as_os_str().to_string_lossy())).collect())
                    .unwrap_or_default();
                root = Some((out.parent().unwrap_or(dest).to_path_buf(), prefix));
            }
        }
        if let Some(p) = out.parent() {
            fs::create_dir_all(p)?;
        }
        let mut f = fs::File::create(&out)?;
        io::copy(&mut entry, &mut f)?;
    }
    progress(1.0);
    root.context("Pas de transforms.json dans le zip : est-ce bien un scan Pict2Obj ?")
}

pub fn load(dir: &Path) -> Result<Scan> {
    let text = fs::read_to_string(dir.join("transforms.json")).context("transforms.json illisible")?;
    let json: Value = serde_json::from_str(&text).context("transforms.json invalide")?;
    let meta = &json["pict2obj"];
    let sheet_used = meta["sheet"]["used"].as_bool().unwrap_or(false);

    let b = &meta["box"];
    let base = vec3_of(&b["base_center"]).context("Boîte de capture absente du scan")?;
    let dome = b["shape"].as_str() == Some("dome");
    let mut object_box = ObjectBox {
        base,
        width: f32_of(&b["width"]).unwrap_or(0.0),
        depth: f32_of(&b["depth"]).unwrap_or(0.0),
        height: f32_of(&b["height"]).unwrap_or(0.0),
        yaw: f32_of(&b["yaw_deg"]).unwrap_or(0.0).to_radians(),
        dome,
    };
    if dome && let Some(r) = f32_of(&b["radius"]) {
        object_box.width = 2.0 * r;
        object_box.depth = 2.0 * r;
        object_box.height = r;
    }
    let sizes = [object_box.width, object_box.depth, object_box.height];
    if sizes.iter().any(|s| !s.is_finite() || *s < 0.005 || *s > 5.0) {
        bail!("Boîte de capture invalide dans le scan ({sizes:?} m)");
    }

    let mut plane = Plane { point: base, normal: Vec3::Y };
    if sheet_used && let Some(m) = mat4_of(&meta["sheet"]["world_from_sheet"]) {
        let n = m.y_axis.truncate();
        if n.length() > 0.5 && n.normalize().y > 0.8 {
            plane = Plane { point: m.w_axis.truncate(), normal: n.normalize() };
        }
    }

    let frames_json = json["frames"].as_array().context("Aucune photo dans transforms.json")?;
    let mut frames = Vec::new();
    let mut skipped = 0;
    for f in frames_json {
        let source = f["pose_source"].as_str().unwrap_or("arcore").to_owned();
        if sheet_used && source == "arcore" {
            skipped += 1;
            continue;
        }
        let num = |k: &str| f32_of(&f[k]).or_else(|| f32_of(&json[k]));
        let (Some(file), Some(c2w), Some(fx), Some(fy), Some(cx), Some(cy), Some(w), Some(h)) = (
            f["file_path"].as_str(),
            mat4_of(&f["transform_matrix"]),
            num("fl_x"),
            num("fl_y"),
            num("cx"),
            num("cy"),
            num("w"),
            num("h"),
        ) else {
            skipped += 1;
            continue;
        };
        let ok = fx > 1.0 && fy > 1.0 && w >= 16.0 && h >= 16.0 && cx.is_finite() && cy.is_finite();
        let path = dir.join(file);
        if !ok || !path.is_file() || c2w.determinant().abs() < 1e-6 {
            skipped += 1;
            continue;
        }
        frames.push(Frame {
            file: file.to_owned(),
            c2w,
            w2c: c2w.inverse(),
            fx,
            fy,
            cx,
            cy,
            w: w as u32,
            h: h as u32,
            pose_source: source,
            refined: false,
        });
    }
    if frames.len() < 8 {
        bail!("Seulement {} photos utilisables dans ce scan (il en faut au moins 8)", frames.len());
    }
    let masks = load_masks(dir, &frames);
    let equalize_colors = meta["equalize_colors"].as_bool().unwrap_or(true);
    Ok(Scan { dir: dir.to_path_buf(), masks, frames, object_box, plane, sheet_used, skipped_frames: skipped, equalize_colors })
}

/// Phone cut-outs from studio/ (optional: absent from zips of scans never cut out on the phone).
fn load_masks(dir: &Path, frames: &[Frame]) -> Vec<PhoneMask> {
    let studio = dir.join("studio");
    let Ok(text) = fs::read_to_string(studio.join("views.json")) else { return Vec::new() };
    let Ok(json) = serde_json::from_str::<Value>(&text) else { return Vec::new() };
    let Some(size) = json["size"].as_u64().map(|s| s as usize).filter(|s| (64..=8192).contains(s)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for v in json["views"].as_array().into_iter().flatten() {
        let (Some(index), Some(mask)) = (v["frame_index"].as_u64(), v["mask"].as_str()) else { continue };
        let file = format!("images/frame_{index:03}.jpg");
        let Some(frame) = frames.iter().position(|f| f.file == file) else { continue };
        let Some(a) = v["photo_to_view"].as_array().filter(|a| a.len() >= 6) else { continue };
        let mut photo_to_view = [0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for (k, x) in a.iter().take(9).enumerate() {
            photo_to_view[k] = f32_of(x).unwrap_or(photo_to_view[k]);
        }
        let pc = &v["pose_correction"];
        let pose_correction = [f32_of(&pc[0]).unwrap_or(0.0), f32_of(&pc[1]).unwrap_or(0.0)];
        let Ok(img) = image::open(studio.join(mask)) else { continue };
        let img = img.into_rgba8();
        if img.width() as usize != size || img.height() as usize != size {
            continue;
        }
        let alpha = img.pixels().map(|p| p[3]).collect();
        out.push(PhoneMask { frame, photo_to_view, pose_correction, size, alpha });
    }
    // Too few cut-outs to vote with: ignore them.
    if out.len() < 8 { Vec::new() } else { out }
}
