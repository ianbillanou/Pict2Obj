//! Pose refinement (bundle adjustment): the same points of the object and of the printed sheet,
//! found in several photos, are triangulated, then the photos whose pose was NOT measured on the
//! sheet's markers (placed from neighbouring photos, or ARCore's) are moved so that each point
//! falls back on itself in every photo. The photos measured on the markers stay fixed: they are
//! precise to a few pixels and hold the place and scale (checked on held-out markers: freeing
//! them, or the focal, made them worse). A photo whose correction is doubtful keeps its original
//! pose, and nothing changes when the whole does not improve.

use crate::scan::{Frame, Scan};
use crate::sift::{self, Feature};
use anyhow::Result;
use glam::{DMat3, DMat4, DVec3, Mat4};
use rayon::prelude::*;
use std::collections::HashMap;

/// Pixel unit of the errors: a pixel of a 4000-wide photo of the S24 (focal ≈ 2700 px).
const REF_FOCAL: f64 = 2700.0;
/// Photos are reduced to about this width to find the points.
const WORK_WIDTH: u32 = 2000;
const MAX_FEATURES: usize = 6000;
/// Photos looking at the object from directions closer than this are compared.
const PAIR_ANGLE_DEG: f32 = 35.0;
/// Distance (reference pixels) from the line predicted by the original poses.
const BAND_PX: f32 = 30.0;
const RATIO: f32 = 0.8;
/// How far a movable pose may stray from where it started, by where it came from (1 reference
/// pixel of error weighs as much as this rotation in degrees or movement in metres). Without
/// any sheet photo to hold the whole, these ties keep it in place.
fn prior(pose_source: &str) -> (f64, f64) {
    match pose_source {
        "sheet_nearby" => (1.0, 0.01),
        _ => (2.0, 0.03),
    }
}
const HUBER_PX: f64 = 2.0;
/// A photo keeps its refined pose only within these limits.
const MAX_ROT_DEG: f64 = 2.0;
const MAX_MOVE_M: f64 = 0.02;
const MIN_OBS: usize = 12;
const MAX_PHOTO_ERR_PX: f64 = 4.0;

pub struct Outcome {
    /// Photos whose pose was corrected (index in scan.frames).
    pub refined: Vec<bool>,
    /// Photos that could be moved (those not measured on the sheet's markers).
    pub movable: usize,
    pub error_before: f64,
    pub error_after: f64,
    pub points: usize,
    pub median_move_mm: f64,
    pub median_turn_deg: f64,
}

impl Outcome {
    pub fn summary(&self) -> String {
        let n = self.refined.iter().filter(|r| **r).count();
        if n == 0 {
            return if self.movable == 0 {
                "Recalage des poses : toutes les photos sont placées par la feuille, rien à corriger".to_owned()
            } else {
                format!(
                    "Recalage des poses : poses d'origine gardées ({} photos placées sans la feuille, {} points communs)",
                    self.movable, self.points
                )
            };
        }
        format!(
            "Recalage des poses : {} photos corrigées sur {} placées sans la feuille (déplacement médian {:.1} mm, \
             rotation {:.2}°), écart entre photos {:.1} → {:.1} px, {} points communs",
            n, self.movable, self.median_move_mm, self.median_turn_deg, self.error_before, self.error_after, self.points,
        )
    }
}

/// Refined poses: per photo (c2w, fx, fy) for those that changed.
pub struct Refined {
    pub poses: Poses,
    pub outcome: Outcome,
}

/// Pose of each photo after refinement (None: unchanged): camera-to-world, fx, fy.
pub type Poses = Vec<Option<(Mat4, f32, f32)>>;

/// Applies refined poses to the scan. The phone's 2D corrections of the cut-outs were made for
/// the old poses: they are dropped for the corrected photos.
pub fn apply(poses: &Poses, scan: &mut Scan) {
    for (i, p) in poses.iter().enumerate() {
        let (Some((c2w, fx, fy)), Some(f)) = (p, scan.frames.get_mut(i)) else { continue };
        f.c2w = *c2w;
        f.w2c = c2w.inverse();
        f.fx = *fx;
        f.fy = *fy;
            f.refined = true;
        }
        for m in &mut scan.masks {
            if poses.get(m.frame).is_some_and(Option::is_some) {
                m.pose_correction = [0.0, 0.0];
            }
        }
}

impl Refined {

    pub fn to_json(&self) -> serde_json::Value {
        let poses: Vec<serde_json::Value> = self
            .poses
            .iter()
            .map(|p| match p {
                Some((m, fx, fy)) => serde_json::json!({ "c2w": m.to_cols_array(), "fx": fx, "fy": fy }),
                None => serde_json::Value::Null,
            })
            .collect();
        serde_json::json!({ "poses": poses, "summary": self.outcome.summary() })
    }

    /// Reads back `to_json` for a scan with `frames` photos.
    pub fn from_json(v: &serde_json::Value, frames: usize) -> Option<(Poses, String)> {
        let list = v["poses"].as_array()?;
        if list.len() != frames {
            return None;
        }
        let mut poses = Vec::with_capacity(frames);
        for p in list {
            if p.is_null() {
                poses.push(None);
                continue;
            }
            let a: Vec<f32> = p["c2w"].as_array()?.iter().map(|x| x.as_f64().map(|x| x as f32)).collect::<Option<_>>()?;
            if a.len() != 16 {
                return None;
            }
            let m = Mat4::from_cols_slice(&a);
            let (fx, fy) = (p["fx"].as_f64()? as f32, p["fy"].as_f64()? as f32);
            if !m.is_finite() || m.determinant().abs() < 1e-6 || !(fx > 1.0 && fy > 1.0) {
                return None;
            }
            poses.push(Some((m, fx, fy)));
        }
        Some((poses, v["summary"].as_str().unwrap_or("").to_owned()))
    }
}

struct Photo {
    features: Vec<Feature>,
    /// Feature positions in the photo's own pixels (transforms.json size).
    pts: Vec<[f32; 2]>,
    /// Grid of features for the guided matching.
    grid: Grid,
}

struct Grid {
    cell: f32,
    cols: usize,
    rows: usize,
    cells: Vec<Vec<u32>>,
}

impl Grid {
    fn new(pts: &[[f32; 2]], w: u32, h: u32, cell: f32) -> Grid {
        let cols = ((w as f32 / cell).ceil() as usize).max(1);
        let rows = ((h as f32 / cell).ceil() as usize).max(1);
        let mut cells = vec![Vec::new(); cols * rows];
        for (i, p) in pts.iter().enumerate() {
            let (c, r) = ((p[0] / cell) as usize, (p[1] / cell) as usize);
            if c < cols && r < rows {
                cells[r * cols + c].push(i as u32);
            }
        }
        Grid { cell, cols, rows, cells }
    }
}

fn load_photo(scan: &Scan, f: &Frame) -> Option<Photo> {
    let img = image::open(scan.dir.join(&f.file)).ok()?.into_luma8();
    let (w0, h0) = img.dimensions();
    let k = ((w0 as f32 / WORK_WIDTH as f32).round() as u32).max(1);
    let (w, h) = ((w0 / k) as usize, (h0 / k) as usize);
    if w < 64 || h < 64 {
        return None;
    }
    let raw = img.as_raw();
    let mut gray = vec![0f32; w * h];
    let norm = 1.0 / (255.0 * (k * k) as f32);
    for y in 0..h {
        for x in 0..w {
            let mut s = 0u32;
            for dy in 0..k as usize {
                let row = (y * k as usize + dy) * w0 as usize;
                for dx in 0..k as usize {
                    s += raw[row + x * k as usize + dx] as u32;
                }
            }
            gray[y * w + x] = s as f32 * norm;
        }
    }
    let features = sift::detect(&gray, w, h, MAX_FEATURES);
    // Photo pixels: the image file may differ in size from transforms.json's w × h.
    let (sx, sy) = (f.w as f32 / w0 as f32 * k as f32, f.h as f32 / h0 as f32 * k as f32);
    let pts: Vec<[f32; 2]> = features.iter().map(|ft| [(ft.x + 0.5) * sx - 0.5, (ft.y + 0.5) * sy - 0.5]).collect();
    let grid = Grid::new(&pts, f.w, f.h, 32.0 * f.w as f32 / 4000.0 + 8.0);
    Some(Photo { features, pts, grid })
}

/// Camera of one photo in double precision.
#[derive(Clone, Copy)]
struct Cam {
    r: DMat3,
    t: DVec3,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl Cam {
    fn of(f: &Frame) -> Cam {
        let w2c = f.w2c.as_dmat4();
        Cam { r: DMat3::from_mat4(w2c), t: w2c.w_axis.truncate(), fx: f.fx as f64, fy: f.fy as f64, cx: f.cx as f64, cy: f.cy as f64 }
    }
    fn eye(&self) -> DVec3 {
        -(self.r.transpose() * self.t)
    }
    /// Direction (world) of the ray through pixel (u, v).
    fn ray(&self, u: f64, v: f64) -> DVec3 {
        let d = DVec3::new((u - self.cx) / self.fx, -(v - self.cy) / self.fy, -1.0);
        (self.r.transpose() * d).normalize()
    }
    fn project(&self, p: DVec3) -> Option<[f64; 2]> {
        let c = self.r * p + self.t;
        let z = -c.z;
        (z > 1e-4).then(|| [self.cx + self.fx * c.x / z, self.cy - self.fy * c.y / z])
    }
}

fn skew(v: DVec3) -> DMat3 {
    DMat3::from_cols(DVec3::new(0.0, v.z, -v.y), DVec3::new(-v.z, 0.0, v.x), DVec3::new(v.y, -v.x, 0.0))
}

fn exp_so3(w: DVec3) -> DMat3 {
    let a = w.length();
    if a < 1e-12 {
        return DMat3::IDENTITY + skew(w);
    }
    DMat3::from_axis_angle(w / a, a)
}

fn log_so3(r: DMat3) -> DVec3 {
    let c = ((r.x_axis.x + r.y_axis.y + r.z_axis.z - 1.0) * 0.5).clamp(-1.0, 1.0);
    let a = c.acos();
    let v = DVec3::new(r.y_axis.z - r.z_axis.y, r.z_axis.x - r.x_axis.z, r.x_axis.y - r.y_axis.x);
    if a < 1e-9 {
        return v * 0.5;
    }
    v * (a / (2.0 * a.sin().max(1e-12)))
}

/// Closest point to several rays (least squares), or None when they are nearly parallel.
fn triangulate(rays: &[(DVec3, DVec3)]) -> Option<DVec3> {
    let mut a = DMat3::ZERO;
    let mut b = DVec3::ZERO;
    for (o, d) in rays {
        let m = DMat3::IDENTITY - DMat3::from_cols(*d * d.x, *d * d.y, *d * d.z);
        a += m;
        b += m * *o;
    }
    (a.determinant().abs() > 1e-9).then(|| a.inverse() * b).filter(|p| p.is_finite())
}

struct Obs {
    cam: usize,
    point: usize,
    uv: [f64; 2],
}

pub fn refine(scan: &Scan, progress: &(dyn Fn(f32, &str) + Sync)) -> Result<Refined> {
    let n = scan.frames.len();
    let cams0: Vec<Cam> = scan.frames.iter().map(Cam::of).collect();
    let unchanged = |points: usize, err: f64| Refined {
        poses: vec![None; n],
        outcome: Outcome {
            refined: vec![false; n],
            movable: scan.frames.iter().filter(|f| f.pose_source != "sheet").count(),
            error_before: err,
            error_after: err,
            points,
            median_move_mm: 0.0,
            median_turn_deg: 0.0,
        },
    };

    // 1. Key points of every photo.
    let done = std::sync::atomic::AtomicUsize::new(0);
    let photos: Vec<Option<Photo>> = scan
        .frames
        .par_iter()
        .map(|f| {
            let p = load_photo(scan, f);
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            progress(0.5 * k as f32 / n as f32, &format!("Points remarquables : photo {k}/{n}"));
            p
        })
        .collect();

    // 2. Pairs of photos seeing the object from close directions, matched along the line that
    // the original poses predict (inside a sphere around the object and the sheet).
    let center = scan.object_box.center().as_dvec3();
    let radius = (0.5 * scan.object_box.diagonal() as f64) * 2.5 + 0.05;
    let dirs: Vec<DVec3> = cams0.iter().map(|c| (center - c.eye()).normalize_or_zero()).collect();
    let cos_max = (PAIR_ANGLE_DEG.to_radians() as f64).cos();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|&(i, j)| dirs[i].dot(dirs[j]) >= cos_max && photos[i].is_some() && photos[j].is_some())
        .collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let matches: Vec<(usize, usize, Vec<(u32, u32)>)> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let m = match_pair(&cams0, &photos, &scan.frames, i, j, center, radius);
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k % 50 == 0 {
                progress(0.5 + 0.2 * k as f32 / pairs.len().max(1) as f32, &format!("Points communs : paire {k}/{}", pairs.len()));
            }
            (i, j, m)
        })
        .collect();

    // 3. Tracks: the same point across photos (union of matches; a track holding two points of
    // the same photo is ambiguous and dropped).
    let offsets: Vec<usize> = photos
        .iter()
        .scan(0usize, |acc, p| {
            let o = *acc;
            *acc += p.as_ref().map_or(0, |p| p.features.len());
            Some(o)
        })
        .collect();
    let total: usize = photos.iter().map(|p| p.as_ref().map_or(0, |p| p.features.len())).sum();
    let mut parent: Vec<u32> = (0..total as u32).collect();
    fn find(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for (i, j, m) in &matches {
        for (a, b) in m {
            let ra = find(&mut parent, (offsets[*i] + *a as usize) as u32);
            let rb = find(&mut parent, (offsets[*j] + *b as usize) as u32);
            if ra != rb {
                parent[ra as usize] = rb;
            }
        }
    }
    let mut groups: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    for (cam, p) in photos.iter().enumerate() {
        let Some(p) = p else { continue };
        for k in 0..p.features.len() {
            let g = (offsets[cam] + k) as u32;
            let root = find(&mut parent, g);
            groups.entry(root).or_default().push((cam, k as u32));
        }
    }
    drop(matches);
    let mut obs: Vec<Obs> = Vec::new();
    let mut points: Vec<DVec3> = Vec::new();
    for members in groups.values() {
        if members.len() < 3 || members.len() > n {
            continue;
        }
        let mut cams: Vec<usize> = members.iter().map(|m| m.0).collect();
        cams.sort_unstable();
        cams.dedup();
        if cams.len() != members.len() {
            continue;
        }
        let rays: Vec<(DVec3, DVec3)> = members
            .iter()
            .map(|&(c, k)| {
                let p = photos[c].as_ref().expect("member of a loaded photo").pts[k as usize];
                (cams0[c].eye(), cams0[c].ray(p[0] as f64, p[1] as f64))
            })
            .collect();
        let Some(x) = triangulate(&rays) else { continue };
        if (x - center).length() > radius {
            continue;
        }
        let pi = points.len();
        let mut ok = true;
        let mut these = Vec::new();
        for &(c, k) in members {
            let p = photos[c].as_ref().expect("member of a loaded photo").pts[k as usize];
            let uv = [p[0] as f64, p[1] as f64];
            match cams0[c].project(x) {
                Some(q) if ((q[0] - uv[0]).hypot(q[1] - uv[1]) * REF_FOCAL / cams0[c].fx) < 2.0 * BAND_PX as f64 => {
                    these.push(Obs { cam: c, point: pi, uv })
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            points.push(x);
            obs.extend(these);
        }
    }
    drop(groups);
    drop(photos);
    progress(0.75, &format!("Ajustement : {} points", points.len()));
    if points.len() < 50 {
        return Ok(unchanged(points.len(), f64::NAN));
    }

    // 4. Bundle adjustment. The photos measured on the sheet's markers stay where they are (they
    // are already precise to a few pixels, and they hold the scale); the others are moved.
    let var: Vec<Option<usize>> = {
        let mut next = 0;
        scan.frames
            .iter()
            .map(|f| {
                (f.pose_source != "sheet").then(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect()
    };
    let free = var.iter().filter(|v| v.is_some()).count();
    if free == 0 {
        return Ok(unchanged(points.len(), f64::NAN));
    }
    let prior = scan.frames.iter().map(|f| prior(&f.pose_source)).collect();
    let mut ba = Ba { cams0: cams0.clone(), cams: cams0.clone(), var, prior, points, obs };
    ba.retriangulate();
    let error_before = median(&ba.errors());
    for round in 0..4 {
        ba.solve(30);
        progress(0.75 + 0.06 * (round + 1) as f32, &format!("Ajustement : tour {}/4", round + 1));
        if round == 3 {
            break;
        }
        let err = ba.errors();
        let limit = (3.0 * median(&err)).max(4.0);
        let keep: Vec<bool> = err.iter().map(|e| *e < limit).collect();
        ba.retain(&keep);
        if ba.points.len() < 50 {
            return Ok(unchanged(ba.points.len(), error_before));
        }
    }

    // 5. Checks, per photo and as a whole, before anything is used.
    let after = ba.errors();
    let mut per_cam: Vec<Vec<f64>> = vec![Vec::new(); n];
    for (o, e) in ba.obs.iter().zip(&after) {
        per_cam[o.cam].push(*e);
    }
    // The same points re-triangulated with the original poses: the fair "before".
    let error_same = {
        let mut b = ba.copy_with_cams(cams0.clone());
        b.retriangulate();
        median(&b.errors())
    };
    let error_after = median(&after);
    let mut poses = vec![None; n];
    let mut refined = vec![false; n];
    let mut moves = Vec::new();
    let mut turns = Vec::new();
    let improves = error_after.is_finite() && error_same.is_finite() && error_after < error_same;
    if improves {
        for c in 0..n {
            let errs = &per_cam[c];
            if ba.var[c].is_none() || errs.len() < MIN_OBS || median(errs) > MAX_PHOTO_ERR_PX {
                continue;
            }
            let (c0, c1) = (&ba.cams0[c], &ba.cams[c]);
            let turn = log_so3(c1.r * c0.r.transpose()).length().to_degrees();
            let moved = (c1.eye() - c0.eye()).length();
            if turn > MAX_ROT_DEG || moved > MAX_MOVE_M {
                continue;
            }
            let w2c = DMat4::from_cols(c1.r.x_axis.extend(0.0), c1.r.y_axis.extend(0.0), c1.r.z_axis.extend(0.0), c1.t.extend(1.0));
            let c2w = w2c.inverse().as_mat4();
            if !c2w.is_finite() {
                continue;
            }
            poses[c] = Some((c2w, scan.frames[c].fx, scan.frames[c].fy));
            refined[c] = true;
            moves.push(moved * 1000.0);
            turns.push(turn);
        }
    }
    progress(1.0, "Recalage des poses terminé");
    let points = ba.points.len();
    Ok(Refined {
        poses,
        outcome: Outcome {
            refined,
            movable: free,
            error_before: error_same,
            error_after: if improves { error_after } else { error_same },
            points,
            median_move_mm: median(&moves),
            median_turn_deg: median(&turns),
        },
    })
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// Matches of photo i in photo j: for each point of i, the candidates of j near the segment of
/// its line of sight inside the sphere; nearest descriptor, ratio test, one-to-one.
fn match_pair(cams: &[Cam], photos: &[Option<Photo>], frames: &[Frame], i: usize, j: usize, center: DVec3, radius: f64) -> Vec<(u32, u32)> {
    let (Some(a), Some(b)) = (&photos[i], &photos[j]) else { return Vec::new() };
    let (ci, cj) = (&cams[i], &cams[j]);
    let band = BAND_PX * (cj.fx / REF_FOCAL) as f32;
    let (wj, hj) = (frames[j].w as f32, frames[j].h as f32);
    let mut best_for_b: HashMap<u32, (u32, u32)> = HashMap::new();
    let eye = ci.eye();
    let mut seen: Vec<u32> = Vec::new();
    for (ka, pa) in a.pts.iter().enumerate() {
        let d = ci.ray(pa[0] as f64, pa[1] as f64);
        // Ray ∩ sphere.
        let oc = eye - center;
        let bq = oc.dot(d);
        let disc = bq * bq - (oc.length_squared() - radius * radius);
        if disc <= 0.0 {
            continue;
        }
        let s = disc.sqrt();
        let (t0, t1) = ((-bq - s).max(0.01), -bq + s);
        if t1 <= t0 {
            continue;
        }
        let (Some(p0), Some(p1)) = (cj.project(eye + d * t0), cj.project(eye + d * t1)) else { continue };
        let (p0, p1) = ([p0[0] as f32, p0[1] as f32], [p1[0] as f32, p1[1] as f32]);
        let seg = [p1[0] - p0[0], p1[1] - p0[1]];
        let len = (seg[0] * seg[0] + seg[1] * seg[1]).sqrt();
        if !len.is_finite() || len > 4.0 * (wj + hj) {
            continue;
        }
        // Cells along the segment.
        seen.clear();
        let g = &b.grid;
        let steps = (len / g.cell).ceil() as usize + 1;
        let reach = (band / g.cell).ceil() as i64;
        for s in 0..=steps {
            let f = s as f32 / steps as f32;
            let (x, y) = (p0[0] + seg[0] * f, p0[1] + seg[1] * f);
            if x < -band || y < -band || x > wj + band || y > hj + band {
                continue;
            }
            let (cx, cy) = ((x / g.cell).floor() as i64, (y / g.cell).floor() as i64);
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let (gx, gy) = (cx + dx, cy + dy);
                    if gx < 0 || gy < 0 || gx >= g.cols as i64 || gy >= g.rows as i64 {
                        continue;
                    }
                    seen.extend_from_slice(&g.cells[gy as usize * g.cols + gx as usize]);
                }
            }
        }
        seen.sort_unstable();
        seen.dedup();
        let (mut best, mut second, mut best_k) = (u32::MAX, u32::MAX, u32::MAX);
        for &kb in &seen {
            let pb = b.pts[kb as usize];
            // Distance to the segment.
            let (vx, vy) = (pb[0] - p0[0], pb[1] - p0[1]);
            let t = if len > 1e-6 { ((vx * seg[0] + vy * seg[1]) / (len * len)).clamp(0.0, 1.0) } else { 0.0 };
            let (ex, ey) = (vx - seg[0] * t, vy - seg[1] * t);
            if ex * ex + ey * ey > band * band {
                continue;
            }
            let dist = sift::distance2(&a.features[ka].desc, &b.features[kb as usize].desc);
            if dist < best {
                second = best;
                best = dist;
                best_k = kb;
            } else if dist < second {
                second = dist;
            }
        }
        if best_k == u32::MAX || (second != u32::MAX && best as f32 >= RATIO * RATIO * second as f32) {
            continue;
        }
        let e = best_for_b.entry(best_k).or_insert((ka as u32, best));
        if best < e.1 {
            *e = (ka as u32, best);
        }
    }
    let mut out: Vec<(u32, u32)> = best_for_b.into_iter().map(|(kb, (ka, _))| (ka, kb)).collect();
    out.sort_unstable();
    if out.len() < 15 { Vec::new() } else { out }
}

/// Bundle adjustment by Levenberg-Marquardt with the Schur complement: 6 unknowns per movable
/// photo (rotation and movement, in the camera's frame), 3 per point. The focal stays as
/// measured: the sheet poses were computed with it, and changing it would trade with the
/// distance of every photo.
struct Ba {
    cams0: Vec<Cam>,
    cams: Vec<Cam>,
    /// Per photo: index of its unknowns (None: fixed).
    var: Vec<Option<usize>>,
    /// Per photo: allowed rotation (degrees) and movement (metres), see `prior`.
    prior: Vec<(f64, f64)>,
    points: Vec<DVec3>,
    obs: Vec<Obs>,
}

impl Ba {
    fn copy_with_cams(&self, cams: Vec<Cam>) -> Ba {
        Ba {
            cams0: self.cams0.clone(),
            cams,
            var: self.var.clone(),
            prior: self.prior.clone(),
            points: self.points.clone(),
            obs: self.obs.iter().map(|o| Obs { cam: o.cam, point: o.point, uv: o.uv }).collect(),
        }
    }

    /// Error of each observation, in reference pixels (∞ behind the camera).
    fn errors(&self) -> Vec<f64> {
        self.obs
            .iter()
            .map(|o| {
                let c = &self.cams[o.cam];
                match c.project(self.points[o.point]) {
                    Some(q) => (q[0] - o.uv[0]).hypot(q[1] - o.uv[1]) * REF_FOCAL / c.fx,
                    None => f64::INFINITY,
                }
            })
            .collect()
    }

    fn retriangulate(&mut self) {
        let mut rays: Vec<Vec<(DVec3, DVec3)>> = vec![Vec::new(); self.points.len()];
        for o in &self.obs {
            let c = &self.cams[o.cam];
            rays[o.point].push((c.eye(), c.ray(o.uv[0], o.uv[1])));
        }
        for (p, r) in self.points.iter_mut().zip(&rays) {
            if let Some(x) = triangulate(r) {
                *p = x;
            }
        }
    }

    /// Keeps the observations flagged true, then the points still seen at least twice.
    fn retain(&mut self, keep: &[bool]) {
        let mut count = vec![0usize; self.points.len()];
        for (o, k) in self.obs.iter().zip(keep) {
            if *k {
                count[o.point] += 1;
            }
        }
        let mut remap = vec![usize::MAX; self.points.len()];
        let mut pts = Vec::new();
        for (i, c) in count.iter().enumerate() {
            if *c >= 2 {
                remap[i] = pts.len();
                pts.push(self.points[i]);
            }
        }
        let obs = std::mem::take(&mut self.obs);
        self.obs = obs
            .into_iter()
            .zip(keep)
            .filter(|(o, k)| **k && remap[o.point] != usize::MAX)
            .map(|(mut o, _)| {
                o.point = remap[o.point];
                o
            })
            .collect();
        self.points = pts;
    }

    fn huber(r: f64) -> f64 {
        if r <= HUBER_PX { 0.5 * r * r } else { HUBER_PX * (r - 0.5 * HUBER_PX) }
    }

    /// Robust cost of the current state (observations + ties to the original poses).
    fn cost(&self) -> f64 {
        let mut c: f64 = self.errors().iter().map(|e| if e.is_finite() { Self::huber(*e) } else { 1e6 }).sum();
        for (k, c1) in self.cams.iter().enumerate() {
            if self.var[k].is_none() {
                continue;
            }
            let (w, t) = self.deviation(k, c1);
            let (deg, m) = self.prior[k];
            c += 0.5 * (w.length_squared() / deg.to_radians().powi(2) + t.length_squared() / (m * m));
        }
        c
    }

    /// Rotation and movement of camera k away from its original pose (camera frame).
    fn deviation(&self, k: usize, c1: &Cam) -> (DVec3, DVec3) {
        let c0 = &self.cams0[k];
        let dr = c1.r * c0.r.transpose();
        (log_so3(dr), c1.t - dr * c0.t)
    }

    fn solve(&mut self, iterations: usize) {
        let nc = 6 * self.var.iter().filter(|v| v.is_some()).count();
        if nc == 0 {
            return;
        }
        let np = self.points.len();
        let mut lambda = 1e-3;
        let mut cost = self.cost();
        let mut by_point: Vec<Vec<usize>> = vec![Vec::new(); np];
        for (k, o) in self.obs.iter().enumerate() {
            by_point[o.point].push(k);
        }
        for _ in 0..iterations {
            // Normal equations: cameras dense (a few hundred unknowns), points by 3×3 blocks.
            let mut u = vec![0f64; nc * nc];
            let mut gc = vec![0f64; nc];
            let mut v = vec![DMat3::ZERO; np];
            let mut gp = vec![DVec3::ZERO; np];
            // Per observation: camera-point block Jcᵀ Jp (6×3), and whether it counts.
            let mut w_blocks: Vec<Option<[[f64; 3]; 6]>> = Vec::with_capacity(self.obs.len());
            for o in &self.obs {
                let cam = &self.cams[o.cam];
                let x = self.points[o.point];
                let c = cam.r * x + cam.t;
                let z = -c.z;
                if z <= 1e-4 {
                    w_blocks.push(None);
                    continue;
                }
                let scale = REF_FOCAL / cam.fx;
                let (fxs, fys) = (cam.fx * scale, cam.fy * scale);
                let ru = (cam.cx + cam.fx * c.x / z - o.uv[0]) * scale;
                let rv = (cam.cy - cam.fy * c.y / z - o.uv[1]) * scale;
                // d(u,v)/dc, then dc/dω = -[c]×, dc/dt = I, dc/dX = R.
                let du = DVec3::new(fxs / z, 0.0, fxs * c.x / (z * z));
                let dv = DVec3::new(0.0, -fys / z, -fys * c.y / (z * z));
                let sk = skew(c);
                let (ju_w, jv_w) = (sk * du, sk * dv);
                let (ju_x, jv_x) = (cam.r.transpose() * du, cam.r.transpose() * dv);
                let r = ru.hypot(rv);
                let wgt = if r <= HUBER_PX { 1.0 } else { HUBER_PX / r };
                let p = o.point;
                v[p] += wgt * (outer(ju_x, ju_x) + outer(jv_x, jv_x));
                gp[p] += wgt * (ju_x * ru + jv_x * rv);
                let Some(var) = self.var[o.cam] else {
                    w_blocks.push(None);
                    continue;
                };
                let jc_u = [ju_w.x, ju_w.y, ju_w.z, du.x, du.y, du.z];
                let jc_v = [jv_w.x, jv_w.y, jv_w.z, dv.x, dv.y, dv.z];
                let base = 6 * var;
                let mut wb = [[0f64; 3]; 6];
                for a in 0..6 {
                    gc[base + a] += wgt * (jc_u[a] * ru + jc_v[a] * rv);
                    for b in 0..6 {
                        u[(base + a) * nc + base + b] += wgt * (jc_u[a] * jc_u[b] + jc_v[a] * jc_v[b]);
                    }
                    for b in 0..3 {
                        wb[a][b] = wgt * (jc_u[a] * ju_x[b] + jc_v[a] * jv_x[b]);
                    }
                }
                w_blocks.push(Some(wb));
            }
            // Ties to the original poses.
            for (k, c1) in self.cams.iter().enumerate() {
                let Some(var) = self.var[k] else { continue };
                let (w, t) = self.deviation(k, c1);
                let (deg, m) = self.prior[k];
                let (kw, kt) = (1.0 / deg.to_radians().powi(2), 1.0 / (m * m));
                let base = 6 * var;
                for a in 0..3 {
                    u[(base + a) * nc + base + a] += kw;
                    gc[base + a] += kw * w[a];
                    u[(base + 3 + a) * nc + base + 3 + a] += kt;
                    gc[base + 3 + a] += kt * t[a];
                }
            }

            let mut accepted = false;
            for _ in 0..6 {
                let vinv: Vec<Option<DMat3>> = v
                    .iter()
                    .map(|m| {
                        let d = DVec3::new(m.x_axis.x, m.y_axis.y, m.z_axis.z) * lambda + DVec3::splat(1e-9);
                        let md = *m + DMat3::from_diagonal(d);
                        (md.determinant().abs() > 1e-18).then(|| md.inverse())
                    })
                    .collect();
                // Schur complement S = U - W V⁻¹ Wᵀ, rhs = gc - W V⁻¹ gp.
                let mut s = u.clone();
                for i in 0..nc {
                    s[i * nc + i] += lambda * u[i * nc + i] + 1e-9;
                }
                let mut rhs = gc.clone();
                for (p, list) in by_point.iter().enumerate() {
                    let Some(vi) = vinv[p] else { continue };
                    let moving: Vec<(usize, [[f64; 3]; 6])> = list
                        .iter()
                        .filter_map(|&k| Some((6 * self.var[self.obs[k].cam]?, w_blocks[k]?)))
                        .collect();
                    // W V⁻¹ (V symmetric: row · V⁻¹ = V⁻¹ · row).
                    let wv: Vec<[DVec3; 6]> =
                        moving.iter().map(|(_, wb)| std::array::from_fn(|a| vi * DVec3::from_array(wb[a]))).collect();
                    for (ia, (base_a, _)) in moving.iter().enumerate() {
                        for a in 0..6 {
                            rhs[base_a + a] -= wv[ia][a].dot(gp[p]);
                        }
                        for (base_b, wbb) in &moving {
                            for a in 0..6 {
                                let row = (base_a + a) * nc + base_b;
                                for b in 0..6 {
                                    s[row + b] -= wv[ia][a].dot(DVec3::from_array(wbb[b]));
                                }
                            }
                        }
                    }
                }
                let Some(dc) = cholesky_solve(&mut s, &rhs, nc) else {
                    lambda *= 10.0;
                    continue;
                };
                // Back-substitution for the points: dp = V⁻¹ (gp - Wᵀ dc).
                let mut dp = vec![DVec3::ZERO; np];
                for (p, list) in by_point.iter().enumerate() {
                    let Some(vi) = vinv[p] else { continue };
                    let mut acc = gp[p];
                    for &k in list {
                        let (Some(var), Some(wb)) = (self.var[self.obs[k].cam], w_blocks[k]) else { continue };
                        for (a, row) in wb.iter().enumerate() {
                            acc -= DVec3::from_array(*row) * dc[6 * var + a];
                        }
                    }
                    dp[p] = vi * acc;
                }
                // Try the step (Gauss-Newton solves J δ = r: the step is minus the solution).
                let saved = (self.cams.clone(), self.points.clone());
                for (k, c) in self.cams.iter_mut().enumerate() {
                    let Some(var) = self.var[k] else { continue };
                    let w = DVec3::new(dc[6 * var], dc[6 * var + 1], dc[6 * var + 2]);
                    let t = DVec3::new(dc[6 * var + 3], dc[6 * var + 4], dc[6 * var + 5]);
                    let rot = exp_so3(-w);
                    c.r = rot * c.r;
                    c.t = rot * c.t - t;
                }
                for (p, d) in self.points.iter_mut().zip(&dp) {
                    *p -= *d;
                }
                let new_cost = self.cost();
                if new_cost.is_finite() && new_cost < cost {
                    let gain = (cost - new_cost) / cost.max(1e-12);
                    cost = new_cost;
                    lambda = (lambda / 3.0).max(1e-9);
                    accepted = true;
                    if gain < 1e-6 {
                        return;
                    }
                    break;
                }
                (self.cams, self.points) = saved;
                lambda *= 5.0;
            }
            if !accepted {
                return;
            }
        }
    }
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Solves S x = b for a symmetric positive definite S (overwritten by its factor).
fn cholesky_solve(s: &mut [f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    for j in 0..n {
        let mut d = s[j * n + j];
        for k in 0..j {
            d -= s[j * n + k] * s[j * n + k];
        }
        if !(d > 0.0) || !d.is_finite() {
            return None;
        }
        let d = d.sqrt();
        s[j * n + j] = d;
        let (top, rest) = s.split_at_mut((j + 1) * n);
        let row_j = &top[j * n..j * n + j];
        rest.par_chunks_mut(n).for_each(|row_i| {
            let mut v = row_i[j];
            for k in 0..j {
                v -= row_i[k] * row_j[k];
            }
            row_i[j] = v / d;
        });
    }
    let mut y = vec![0f64; n];
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= s[i * n + k] * y[k];
        }
        y[i] = v / s[i * n + i];
    }
    let mut x = vec![0f64; n];
    for i in (0..n).rev() {
        let mut v = y[i];
        for k in i + 1..n {
            v -= s[k * n + i] * x[k];
        }
        x[i] = v / s[i * n + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic pseudo-random numbers in [0, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn look_at(eye: DVec3, target: DVec3) -> Cam {
        let back = (eye - target).normalize();
        let right = DVec3::Y.cross(back).normalize();
        let up = back.cross(right);
        let r = DMat3::from_cols(right, up, back).transpose();
        Cam { r, t: -(r * eye), fx: 2700.0, fy: 2700.0, cx: 2000.0, cy: 1126.0 }
    }

    #[test]
    fn cholesky_solves_a_small_system() {
        let mut s = vec![4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let x = cholesky_solve(&mut s, &[1.0, 2.0, 3.0], 3).unwrap();
        let a = [4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        for i in 0..3 {
            let v: f64 = (0..3).map(|j| a[i * 3 + j] * x[j]).sum();
            assert!((v - [1.0, 2.0, 3.0][i]).abs() < 1e-9);
        }
        let mut bad = vec![1.0, 2.0, 2.0, 1.0];
        assert!(cholesky_solve(&mut bad, &[1.0, 1.0], 2).is_none());
    }

    #[test]
    fn adjustment_moves_only_the_loose_photos_back_in_place() {
        let mut rng = Rng(7);
        // Points on an object (10 cm) and on the sheet around it.
        let mut points = Vec::new();
        for _ in 0..400 {
            let p = DVec3::new(rng.next() - 0.5, rng.next() * 0.5, rng.next() - 0.5) * 0.2;
            points.push(if rng.next() < 0.5 { DVec3::new(p.x * 1.5, 0.0, p.z * 1.5) } else { p });
        }
        let truth: Vec<Cam> = (0..16)
            .map(|i| {
                let a = i as f64 / 16.0 * std::f64::consts::TAU;
                let h = if i % 2 == 0 { 0.15 } else { 0.3 };
                look_at(DVec3::new(0.3 * a.cos(), h, 0.3 * a.sin()), DVec3::new(0.0, 0.04, 0.0))
            })
            .collect();
        // Every third photo was placed from its neighbours: off by about 0.5° and 3 mm.
        let loose: Vec<bool> = (0..16).map(|i| i % 3 == 1).collect();
        let start: Vec<Cam> = truth
            .iter()
            .zip(&loose)
            .map(|(c, l)| {
                if !l {
                    return *c;
                }
                let w = DVec3::new(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5).normalize() * 0.5f64.to_radians();
                let rot = exp_so3(w);
                Cam { r: rot * c.r, t: rot * c.t + DVec3::new(0.003, -0.002, 0.001), ..*c }
            })
            .collect();
        let mut obs = Vec::new();
        for (pi, p) in points.iter().enumerate() {
            for (ci, c) in truth.iter().enumerate() {
                let Some(q) = c.project(*p) else { continue };
                if q[0] < 0.0 || q[1] < 0.0 || q[0] > 4000.0 || q[1] > 2252.0 {
                    continue;
                }
                let noise = [(rng.next() - 0.5) * 0.6, (rng.next() - 0.5) * 0.6];
                obs.push(Obs { cam: ci, point: pi, uv: [q[0] + noise[0], q[1] + noise[1]] });
            }
        }
        let mut next = 0;
        let var: Vec<Option<usize>> = loose
            .iter()
            .map(|l| {
                l.then(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect();
        let mut ba = Ba { cams0: start.clone(), cams: start.clone(), var, prior: vec![prior("sheet_nearby"); 16], points: points.clone(), obs };
        ba.retriangulate();
        let before = median(&ba.errors());
        for _ in 0..3 {
            ba.solve(30);
        }
        let after = median(&ba.errors());
        assert!(before > 5.0 && after < 0.5, "error {before:.2} → {after:.2} px");
        for (k, (c, t)) in ba.cams.iter().zip(&truth).enumerate() {
            let turn = log_so3(c.r * t.r.transpose()).length().to_degrees();
            let moved = (c.eye() - t.eye()).length();
            if loose[k] {
                assert!(turn < 0.03 && moved < 0.0005, "photo {k}: {turn:.3}°, {:.2} mm", moved * 1000.0);
            } else {
                assert!(c.r == t.r && c.t == t.t, "photo {k} measured on the sheet moved");
            }
        }
    }

    #[test]
    fn sift_finds_the_same_points_after_a_shift() {
        let (w, h) = (320usize, 240usize);
        let mut rng = Rng(3);
        let blobs: Vec<(f64, f64, f64, f64)> =
            (0..160).map(|_| (rng.next() * 360.0 - 20.0, rng.next() * 280.0 - 20.0, 2.0 + rng.next() * 6.0, rng.next() - 0.5)).collect();
        let render = |dx: f64, dy: f64| -> Vec<f32> {
            let mut img = vec![0.5f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut v = 0.5;
                    for &(bx, by, r, a) in &blobs {
                        let d2 = (x as f64 - bx - dx).powi(2) + (y as f64 - by - dy).powi(2);
                        v += a * (-d2 / (2.0 * r * r)).exp();
                    }
                    img[y * w + x] = v.clamp(0.0, 1.0) as f32;
                }
            }
            img
        };
        let (dx, dy) = (7.3, 4.6);
        let a = sift::detect(&render(0.0, 0.0), w, h, 2000);
        let b = sift::detect(&render(dx, dy), w, h, 2000);
        assert!(a.len() > 40 && b.len() > 40, "{} / {} points", a.len(), b.len());
        let (mut good, mut total) = (0, 0);
        for fa in &a {
            let mut d: Vec<(u32, &Feature)> = b.iter().map(|fb| (sift::distance2(&fa.desc, &fb.desc), fb)).collect();
            d.sort_by_key(|x| x.0);
            if d.len() < 2 || d[0].0 as f32 >= 0.64 * d[1].0 as f32 {
                continue;
            }
            total += 1;
            let fb = d[0].1;
            if ((fb.x - fa.x) as f64 - dx).abs() < 0.6 && ((fb.y - fa.y) as f64 - dy).abs() < 0.6 {
                good += 1;
            }
        }
        assert!(total > 30 && good * 10 >= total * 9, "{good} good matches out of {total}");
    }
}
