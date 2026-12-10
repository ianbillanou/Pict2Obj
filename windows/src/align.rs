//! Photo alignment before the texture (same method as the phone's gs::alignViews). Camera poses
//! are off by a few pixels to a few dozen; each photo gets a small 2D shift that makes its
//! colours agree with the other photos on the mesh, so letters are no longer doubled.

use crate::mesh::Mesh;
use crate::scan::{Frame, PhoneMask};
use crate::texture::DepthMap;
use anyhow::Result;
use glam::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// Longest side of the reduced copy of the object's area in each photo.
const REDUCED: f32 = 512.0;
const MAX_SAMPLES: usize = 60_000;
const MIN_FACING: f32 = 0.3;
const MIN_TARGETS: usize = 200;

/// The object's area of one photo, reduced: pixel (x, y) is photo pixel (x0 + x / s, y0 + y / s)
/// in transforms.json pixels.
struct Reduced {
    s: f32,
    w: usize,
    h: usize,
    rgb: Vec<f32>,
}

impl Reduced {
    fn sample(&self, x: f32, y: f32) -> Option<[f32; 3]> {
        if !(x >= 0.0 && y >= 0.0 && x <= self.w as f32 - 1.001 && y <= self.h as f32 - 1.001) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let px = |xx: usize, yy: usize, c: usize| self.rgb[(yy * self.w + xx) * 3 + c];
        let mut out = [0f32; 3];
        for (c, o) in out.iter_mut().enumerate() {
            let top = px(x0, y0, c) * (1.0 - fx) + px(x0 + 1, y0, c) * fx;
            let bottom = px(x0, y0 + 1, c) * (1.0 - fx) + px(x0 + 1, y0 + 1, c) * fx;
            *o = top * (1.0 - fy) + bottom * fy;
        }
        Some(out)
    }
}

struct Seen {
    point: u32,
    x: f32, // reduced pixels, without shift
    y: f32,
    weight: f32,
}

/// One shift per frame, in transforms.json pixels: the photo's content for a point projected at
/// (u, v) is at (u + dx, v + dy). Starts from the phone's pose correction when there is one.
pub fn align(
    mesh: &Mesh,
    frames: &[&Frame],
    all_frames: &[Frame],
    masks: &[PhoneMask],
    scan_dir: &Path,
    passes: usize,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Result<Vec<[f32; 2]>> {
    let nv = frames.len();
    let mut shift = vec![[0f32; 2]; nv];
    let mask_of: HashMap<&str, &PhoneMask> = masks
        .iter()
        .filter(|m| m.frame < all_frames.len())
        .map(|m| (all_frames[m.frame].file.as_str(), m))
        .collect();
    for (vi, f) in frames.iter().enumerate() {
        if let Some(m) = mask_of.get(f.file.as_str()) {
            let pc = m.pose_correction;
            if pc[0].is_finite() && pc[1].is_finite() && pc[0].abs() < 0.1 * f.w as f32 && pc[1].abs() < 0.1 * f.h as f32 {
                shift[vi] = pc;
            }
        }
    }
    let tris = mesh.index.len() / 3;
    if nv < 2 || tris == 0 || passes == 0 {
        return Ok(shift);
    }

    // Surface samples: triangle centroids (with a stride that bounds the cost).
    let stride = (tris / MAX_SAMPLES).max(1);
    let mut point = Vec::new();
    let mut normal = Vec::new();
    for t in (0..tris).step_by(stride) {
        let idx = &mesh.index[t * 3..t * 3 + 3];
        let (a, b, c) = (mesh.position[idx[0] as usize], mesh.position[idx[1] as usize], mesh.position[idx[2] as usize]);
        let Some(n) = (b - a).cross(c - a).try_normalize() else { continue };
        point.push((a + b + c) / 3.0);
        normal.push(n);
    }
    let np = point.len();
    if np == 0 {
        return Ok(shift);
    }
    let tolerance = {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &mesh.position {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        ((hi - lo).max_element() * 0.01).clamp(0.001, 0.01)
    };

    // Reduced photos and the samples each one sees (facing it, not hidden, inside its cut-out).
    progress(0.0, "Recalage des photos : lecture");
    let done = std::sync::atomic::AtomicUsize::new(0);
    let prepared: Vec<Option<(Reduced, Vec<Seen>)>> = frames
        .par_iter()
        .enumerate()
        .map(|(vi, f)| {
            let r = prepare(f, &point, &normal, mesh, mask_of.get(f.file.as_str()).copied(), shift[vi], tolerance, scan_dir, REDUCED);
            let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            progress(0.5 * n as f32 / nv as f32, "Recalage des photos : lecture");
            r
        })
        .collect();

    // Shifts relative to the starting one, in reduced pixels.
    let mut rel = vec![[0f32; 2]; nv];
    let mut sum = vec![0f32; np * 3];
    let mut weight = vec![0f32; np];
    for pass in 0..passes {
        progress(0.5 + 0.5 * pass as f32 / passes as f32, "Recalage des photos");
        sum.iter_mut().for_each(|s| *s = 0.0);
        weight.iter_mut().for_each(|w| *w = 0.0);
        for (vi, p) in prepared.iter().enumerate() {
            let Some((img, seen)) = p else { continue };
            for s in seen {
                if let Some(rgb) = img.sample(s.x + rel[vi][0], s.y + rel[vi][1]) {
                    let k = s.point as usize;
                    for c in 0..3 {
                        sum[k * 3 + c] += s.weight * rgb[c];
                    }
                    weight[k] += s.weight;
                }
            }
        }
        let (range, step) = if pass == 0 { (12.0f32, 1.0f32) } else { (3.0, 0.5) };
        let next: Vec<[f32; 2]> = prepared
            .par_iter()
            .enumerate()
            .map(|(vi, p)| {
                let Some((img, seen)) = p else { return rel[vi] };
                let [sx, sy] = rel[vi];
                // Consensus of the other photos (this photo's own colour left out).
                let targets: Vec<(f32, f32, [f32; 3], f32)> = seen
                    .iter()
                    .filter_map(|s| {
                        let k = s.point as usize;
                        let own = img.sample(s.x + sx, s.y + sy)?;
                        let others = weight[k] - s.weight;
                        if others <= 1e-6 {
                            return None;
                        }
                        let mut t = [0f32; 3];
                        for c in 0..3 {
                            t[c] = (sum[k * 3 + c] - s.weight * own[c]) / others;
                        }
                        Some((s.x, s.y, t, s.weight))
                    })
                    .collect();
                if targets.len() < MIN_TARGETS {
                    return rel[vi]; // too little overlap to trust a shift
                }
                let cost = |dx: f32, dy: f32| -> f64 {
                    let (mut e, mut w) = (0f64, 0f64);
                    for &(x, y, t, tw) in &targets {
                        let Some(rgb) = img.sample(x + dx, y + dy) else { continue };
                        e += (tw * ((rgb[0] - t[0]).abs() + (rgb[1] - t[1]).abs() + (rgb[2] - t[2]).abs())) as f64;
                        w += tw as f64;
                    }
                    if w <= 0.0 {
                        return f64::INFINITY;
                    }
                    e / w + 0.02 * (dx * dx + dy * dy) as f64 // small pull towards no shift
                };
                let mut best = (cost(sx, sy), sx, sy);
                let n = (2.0 * range / step).round() as i32;
                for j in 0..=n {
                    for i in 0..=n {
                        let (dx, dy) = (sx - range + i as f32 * step, sy - range + j as f32 * step);
                        let c = cost(dx, dy);
                        if c < best.0 {
                            best = (c, dx, dy);
                        }
                    }
                }
                [best.1, best.2]
            })
            .collect();
        rel = next;
    }
    for (vi, p) in prepared.iter().enumerate() {
        if let Some((img, _)) = p {
            shift[vi][0] += rel[vi][0] / img.s;
            shift[vi][1] += rel[vi][1] / img.s;
        }
    }
    progress(1.0, "Recalage des photos");
    Ok(shift)
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    f: &Frame,
    point: &[Vec3],
    normal: &[Vec3],
    mesh: &Mesh,
    mask: Option<&PhoneMask>,
    start: [f32; 2],
    tolerance: f32,
    scan_dir: &Path,
    reduced: f32,
) -> Option<(Reduced, Vec<Seen>)> {
    if f.w < 8 || f.h < 8 {
        return None;
    }
    // The object's area in the photo (transforms.json pixels), with room for the search.
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &p in point {
        if let Some((u, v, _)) = f.project(p, 1.0) {
            x0 = x0.min(u);
            y0 = y0.min(v);
            x1 = x1.max(u);
            y1 = y1.max(v);
        }
    }
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let pad = 0.08 * (x1 - x0).max(y1 - y0) + 8.0;
    let (x0, y0) = ((x0 + start[0] - pad).max(0.0), (y0 + start[1] - pad).max(0.0));
    let (x1, y1) = ((x1 + start[0] + pad).min(f.w as f32), (y1 + start[1] + pad).min(f.h as f32));
    if x1 - x0 < 16.0 || y1 - y0 < 16.0 {
        return None;
    }
    let s = (reduced / (x1 - x0).max(y1 - y0)).min(1.0);
    let w = ((x1 - x0) * s).floor() as usize;
    let h = ((y1 - y0) * s).floor() as usize;
    if w < 16 || h < 16 {
        return None;
    }

    let image = image::open(scan_dir.join(&f.file)).ok()?.into_rgb8();
    let k = image.width() as f32 / f.w.max(1) as f32; // image pixels per transforms.json pixel
    // Box-filtered reduction (each reduced pixel averages the photo pixels it covers).
    let (iw, ih) = (image.width() as usize, image.height() as usize);
    let raw = image.as_raw();
    let step = k / s; // image pixels per reduced pixel
    let mut rgb = vec![0f32; w * h * 3];
    rgb.chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        let ya = ((y0 * k + y as f32 * step) as usize).min(ih - 1);
        let yb = ((y0 * k + (y + 1) as f32 * step) as usize).clamp(ya + 1, ih);
        for x in 0..w {
            let xa = ((x0 * k + x as f32 * step) as usize).min(iw - 1);
            let xb = ((x0 * k + (x + 1) as f32 * step) as usize).clamp(xa + 1, iw);
            let mut acc = [0f32; 3];
            for yy in ya..yb {
                for xx in xa..xb {
                    let o = (yy * iw + xx) * 3;
                    acc[0] += raw[o] as f32;
                    acc[1] += raw[o + 1] as f32;
                    acc[2] += raw[o + 2] as f32;
                }
            }
            let n = ((yb - ya) * (xb - xa)) as f32;
            for c in 0..3 {
                row[x * 3 + c] = acc[c] / n;
            }
        }
    });
    drop(image);

    let dm = DepthMap::render(mesh, f);
    let eye = f.eye();
    let mut seen = Vec::new();
    for (k, (&p, &n)) in point.iter().zip(normal).enumerate() {
        let Some(to_eye) = (eye - p).try_normalize() else { continue };
        let facing = n.dot(to_eye);
        if facing < MIN_FACING {
            continue;
        }
        let Some((u, v, z)) = f.project(p, 1.0) else { continue };
        if !u.is_finite() || !v.is_finite() || !dm.visible(u, v, z, tolerance) {
            continue;
        }
        if let Some(m) = mask {
            // Edge pixels mix in the background: only well inside the cut-out.
            if m.at(u, v).is_none_or(|a| a < 230) {
                continue;
            }
        }
        let (x, y) = ((u + start[0] - x0) * s, (v + start[1] - y0) * s);
        if x < 2.0 || y < 2.0 || x > w as f32 - 3.0 || y > h as f32 - 3.0 {
            continue;
        }
        let f2 = facing * facing;
        seen.push(Seen { point: k as u32, x, y, weight: f2 * f2 });
    }
    Some((Reduced { s, w, h, rgb }, seen))
}

/// Development measure (PICT2OBJ_METRIC): mean colour disagreement (0-255, L1 over RGB) between
/// each photo and the others on the mesh surface, with these shifts. Lower is better aligned.
pub fn disagreement(mesh: &Mesh, frames: &[&Frame], all_frames: &[Frame], masks: &[PhoneMask], scan_dir: &Path, shift: &[[f32; 2]]) -> f64 {
    let mask_of: HashMap<&str, &PhoneMask> = masks
        .iter()
        .filter(|m| m.frame < all_frames.len())
        .map(|m| (all_frames[m.frame].file.as_str(), m))
        .collect();
    let tris = mesh.index.len() / 3;
    let stride = (tris / MAX_SAMPLES).max(1);
    let (mut point, mut normal) = (Vec::new(), Vec::new());
    for t in (0..tris).step_by(stride) {
        let idx = &mesh.index[t * 3..t * 3 + 3];
        let (a, b, c) = (mesh.position[idx[0] as usize], mesh.position[idx[1] as usize], mesh.position[idx[2] as usize]);
        let Some(n) = (b - a).cross(c - a).try_normalize() else { continue };
        point.push((a + b + c) / 3.0);
        normal.push(n);
    }
    let prepared: Vec<Option<(Reduced, Vec<Seen>)>> = frames
        .par_iter()
        .enumerate()
        .map(|(vi, f)| prepare(f, &point, &normal, mesh, mask_of.get(f.file.as_str()).copied(), shift[vi], 0.003, scan_dir, 1500.0))
        .collect();
    let np = point.len();
    let mut sum = vec![0f64; np * 3];
    let mut weight = vec![0f64; np];
    for (img, seen) in prepared.iter().flatten() {
        for s in seen {
            if let Some(rgb) = img.sample(s.x, s.y) {
                for c in 0..3 {
                    sum[s.point as usize * 3 + c] += (s.weight * rgb[c]) as f64;
                }
                weight[s.point as usize] += s.weight as f64;
            }
        }
    }
    let (mut e, mut w) = (0f64, 0f64);
    for (img, seen) in prepared.iter().flatten() {
        for s in seen {
            let k = s.point as usize;
            let Some(rgb) = img.sample(s.x, s.y) else { continue };
            let others = weight[k] - s.weight as f64;
            if others <= 1e-6 {
                continue;
            }
            for c in 0..3 {
                let t = (sum[k * 3 + c] - (s.weight * rgb[c]) as f64) / others;
                e += s.weight as f64 * (rgb[c] as f64 - t).abs();
            }
            w += s.weight as f64;
        }
    }
    if w > 0.0 { e / w } else { f64::NAN }
}
