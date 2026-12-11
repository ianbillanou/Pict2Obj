//! Shape « avec creux »: hollows the silhouette shape where the photos see a surface behind it
//! (multi-view stereo). Same method as the phone (gs/depth.cpp, carveByMultiView): per photo, a
//! plane sweep in front of and behind the silhouette shape, 7 × 7 patches compared by NCC with
//! the two best of its neighbour photos, depths kept only when other photos agree, then a voxel
//! is carved when enough photos see the surface clearly behind it, growing in from outside only,
//! and shallow pits are put back. The PC works on the full-resolution photos cropped around the
//! object, with finer depth maps and more neighbours.

use crate::mesh::Grid;
use crate::scan::{Frame, PhoneMask};
use glam::{Mat3, Vec3, Vec4Swizzles};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const HALF: i32 = 3; // 7 × 7 patch
const PATCH: usize = ((2 * HALF + 1) * (2 * HALF + 1)) as usize;
const MIN_STD: f32 = 0.006; // too uniform to match (black plastic in shadow…)
const MIN_NCC: f32 = 0.6;
const BEFORE: usize = 4; // planes in front of the shape: its surface is only voxel-accurate

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Depth map size (pixels along the longest side of the object's crop).
    pub map: usize,
    /// Neighbour photos compared with each photo.
    pub neighbours: usize,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub views: usize,
    pub matched: u64,
    pub confirmed: u64,
    pub deeper: u64,
    pub carved: usize,
    pub restored: usize,
}

/// One photo cropped around the object: grey levels (0..1) and the phone's cut-out, plus its
/// depth map's frame. Coordinates are photo-content pixels (projection + pose correction).
struct View<'a> {
    frame: &'a Frame,
    corr: [f32; 2],
    /// Crop origin (content pixels) and crop pixels per content pixel.
    x0: f32,
    y0: f32,
    s: f32,
    w: usize,
    h: usize,
    grey: Vec<f32>,
    inside: Vec<u8>,
    /// Depth map pixels per content pixel, and size.
    ms: f32,
    mw: usize,
    mh: usize,
    forward: Vec3,
}

impl View<'_> {
    /// World point to content pixel and depth.
    #[inline]
    fn project(&self, p: Vec3) -> Option<(f32, f32, f32)> {
        let (u, v, z) = self.frame.project(p, 1.0)?;
        Some((u + self.corr[0], v + self.corr[1], z))
    }

    /// Bilinear grey at a content pixel (None outside the crop).
    #[inline]
    fn grey_at(&self, u: f32, v: f32) -> Option<f32> {
        let x = (u - self.x0) * self.s - 0.5;
        let y = (v - self.y0) * self.s - 0.5;
        if !(x >= 0.0 && y >= 0.0 && x < self.w as f32 - 1.001 && y < self.h as f32 - 1.001) {
            return None;
        }
        let (xi, yi) = (x as usize, y as usize);
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let p = yi * self.w + xi;
        let g = &self.grey;
        Some((g[p] * (1.0 - fx) + g[p + 1] * fx) * (1.0 - fy) + (g[p + self.w] * (1.0 - fx) + g[p + self.w + 1] * fx) * fy)
    }

    /// Inside the object's cut-out at a content pixel.
    #[inline]
    fn inside_at(&self, u: f32, v: f32) -> bool {
        let x = (u - self.x0) * self.s;
        let y = (v - self.y0) * self.s;
        if !(x >= 0.0 && y >= 0.0 && x < self.w as f32 && y < self.h as f32) {
            return false;
        }
        self.inside[y as usize * self.w + x as usize] != 0
    }

    /// Centre of depth-map pixel (x, y) in content pixels.
    #[inline]
    fn map_centre(&self, x: usize, y: usize) -> (f32, f32) {
        (self.x0 + (x as f32 + 0.5) / self.ms, self.y0 + (y as f32 + 0.5) / self.ms)
    }

    /// Content pixel to depth-map pixel index.
    #[inline]
    fn map_index(&self, u: f32, v: f32) -> Option<usize> {
        let x = (u - self.x0) * self.ms;
        let y = (v - self.y0) * self.ms;
        if !(x >= 0.0 && y >= 0.0 && x < self.mw as f32 && y < self.mh as f32) {
            return None;
        }
        Some(y as usize * self.mw + x as usize)
    }

    /// World direction of the ray through a content pixel, scaled to depth 1.
    #[inline]
    fn ray(&self, u: f32, v: f32) -> Vec3 {
        let f = self.frame;
        let (u, v) = (u - self.corr[0], v - self.corr[1]);
        let cam = Vec3::new((u - f.cx) / f.fx, -(v - f.cy) / f.fy, -1.0);
        Mat3::from_mat4(f.c2w) * cam
    }
}

fn load_view<'a>(frame: &'a Frame, mask: &PhoneMask, corners: &[Vec3; 8], dir: &Path, map: usize) -> Option<View<'a>> {
    let corr = mask.pose_correction;
    let (fw, fh) = (frame.w as f32, frame.h as f32);
    // The object's box in the photo (whole photo when a corner is behind the camera).
    let (mut u0, mut v0, mut u1, mut v1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &c in corners {
        match frame.project(c, 1.0) {
            Some((u, v, _)) => {
                let (u, v) = (u + corr[0], v + corr[1]);
                u0 = u0.min(u);
                v0 = v0.min(v);
                u1 = u1.max(u);
                v1 = v1.max(v);
            }
            None => {
                (u0, v0, u1, v1) = (0.0, 0.0, fw, fh);
                break;
            }
        }
    }
    let pad = 0.05 * (u1 - u0).max(v1 - v0);
    let (u0, v0) = ((u0 - pad).max(0.0), (v0 - pad).max(0.0));
    let (u1, v1) = ((u1 + pad).min(fw), (v1 + pad).min(fh));
    if !(u1 - u0 > 16.0 && v1 - v0 > 16.0) {
        return None;
    }
    let image = image::open(dir.join(&frame.file)).ok()?.into_luma8();
    // Intrinsics are for the size written in transforms.json; follow the real image size.
    let sx = image.width() as f32 / frame.w.max(1) as f32;
    let side = (u1 - u0).max(v1 - v0);
    // Grey crop at twice the depth map's resolution, never above the photo's own.
    let s = (2.0 * map as f32 / side).min(sx);
    let (w, h) = (((u1 - u0) * s).ceil() as usize, ((v1 - v0) * s).ceil() as usize);
    if w < 16 || h < 16 {
        return None;
    }
    let (ix, iy) = ((u0 * sx) as u32, (v0 * sx) as u32);
    let iw = (((u1 - u0) * sx).ceil() as u32).min(image.width().saturating_sub(ix)).max(1);
    let ih = (((v1 - v0) * sx).ceil() as u32).min(image.height().saturating_sub(iy)).max(1);
    let crop = image::imageops::crop_imm(&image, ix, iy, iw, ih).to_image();
    let small = image::imageops::resize(&crop, w as u32, h as u32, image::imageops::FilterType::Triangle);
    drop(crop);
    drop(image);
    // The crop starts at the pixel boundary actually cut.
    let (x0, y0) = (ix as f32 / sx, iy as f32 / sx);
    let s = w as f32 / (iw as f32 / sx);
    let grey: Vec<f32> = small.as_raw().iter().map(|&g| g as f32 / 255.0).collect();
    let mut inside = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x0 + (x as f32 + 0.5) / s, y0 + (y as f32 + 0.5) / s);
            inside[y * w + x] = u8::from(mask.at_content(u, v).is_some_and(|a| a >= 128));
        }
    }
    let ms = map as f32 / ((w.max(h)) as f32 / s);
    let (mw, mh) = (((w as f32 / s) * ms).ceil() as usize, ((h as f32 / s) * ms).ceil() as usize);
    let forward = -(frame.c2w.z_axis.xyz()).normalize_or_zero();
    Some(View { frame, corr, x0, y0, s, w, h, grey, inside, ms, mw: mw.max(1), mh: mh.max(1), forward })
}

/// Front and back of the solid seen from a view, at depth-map pixels (inf / -inf where unseen).
fn hull_depth(grid: &Grid, surface: &[Vec3], view: &View) -> (Vec<f32>, Vec<f32>) {
    let n = view.mw * view.mh;
    let (mut front, mut back) = (vec![f32::INFINITY; n], vec![f32::NEG_INFINITY; n]);
    let f = view.frame;
    for &p in surface {
        let Some((u, v, z)) = view.project(p) else { continue };
        let (x, y) = ((u - view.x0) * view.ms, (v - view.y0) * view.ms);
        let r = (0.7 * f.fx * view.ms * grid.vs / z).clamp(0.5, view.mw.max(view.mh) as f32);
        if !(x + r >= 0.0 && y + r >= 0.0 && x - r < view.mw as f32 && y - r < view.mh as f32) {
            continue;
        }
        let (xa, xb) = ((x - r).max(0.0) as usize, ((x + r) as usize).min(view.mw - 1));
        let (ya, yb) = ((y - r).max(0.0) as usize, ((y + r) as usize).min(view.mh - 1));
        for yy in ya..=yb {
            for xx in xa..=xb {
                let at = yy * view.mw + xx;
                front[at] = front[at].min(z);
                back[at] = back[at].max(z);
            }
        }
    }
    (front, back)
}

/// Voxel centres of the solid's surface (solid with an empty 6-neighbour).
fn surface_points(grid: &Grid, solid: &[bool]) -> Vec<Vec3> {
    (0..grid.len())
        .into_par_iter()
        .filter_map(|n| {
            if !solid[n] {
                return None;
            }
            let i = n % grid.nx;
            let j = (n / grid.nx) % grid.ny;
            let k = n / (grid.nx * grid.ny);
            let edge = i == 0 || j == 0 || k == 0 || i + 1 == grid.nx || j + 1 == grid.ny || k + 1 == grid.nz;
            let open = edge
                || !solid[n - 1]
                || !solid[n + 1]
                || !solid[n - grid.nx]
                || !solid[n + grid.nx]
                || !solid[n - grid.nx * grid.ny]
                || !solid[n + grid.nx * grid.ny];
            open.then(|| grid.world(i as f32, j as f32, k as f32))
        })
        .collect()
}

/// Depth maps of every view by plane sweep, kept where neighbours agree, median-filtered.
fn depth_maps(
    grid: &Grid,
    solid: &[bool],
    views: &[View],
    neighbours: &[Vec<usize>],
    max_carve: f32,
    previous: &mut Vec<(Vec<f32>, Vec<f32>)>,
    stats: &mut Stats,
    progress: &(dyn Fn(f32) + Sync),
) -> Vec<Vec<f32>> {
    let surface = surface_points(grid, solid);
    let step = (0.5 * grid.vs).max(0.0005);
    let planes = BEFORE + ((max_carve / step) as usize + 1).clamp(2, 400);
    let min_wall = (4.0 * grid.vs).max(0.004);
    let matched = AtomicU64::new(0);
    let done = AtomicU64::new(0);
    let swept: Vec<(Vec<f32>, Vec<f32>)> = (0..views.len())
        .into_par_iter()
        .map(|r| {
            let reuse = previous.get(r).filter(|p| !p.0.is_empty());
            let out = sweep(grid, &surface, views, r, &neighbours[r], step, planes, min_wall, reuse, &matched);
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            progress(0.8 * d as f32 / views.len().max(1) as f32);
            out
        })
        .collect();
    let raw: Vec<Vec<f32>> = swept.iter().map(|(_, d)| d.clone()).collect();
    *previous = swept;
    stats.matched += matched.load(Ordering::Relaxed);

    // Geometric consistency: a depth stays when a neighbour measured the same surface there.
    let confirmed = AtomicU64::new(0);
    let deeper = AtomicU64::new(0);
    let kept: Vec<Vec<f32>> = (0..views.len())
        .into_par_iter()
        .map(|r| {
            let view = &views[r];
            if raw[r].is_empty() {
                return Vec::new();
            }
            let (front, _) = hull_depth(grid, &surface, view);
            let mut kept = vec![f32::INFINITY; raw[r].len()];
            let (mut c, mut d) = (0u64, 0u64);
            for y in 0..view.mh {
                for x in 0..view.mw {
                    let z = raw[r][y * view.mw + x];
                    if !z.is_finite() {
                        continue;
                    }
                    let (u, v) = view.map_centre(x, y);
                    let p = view.frame.eye() + view.ray(u, v) * z;
                    let agree = neighbours[r].iter().any(|&n| {
                        let other = &views[n];
                        if raw[n].is_empty() {
                            return false;
                        }
                        let Some((qu, qv, qz)) = other.project(p) else { return false };
                        let (fx, fy) = ((qu - other.x0) * other.ms, (qv - other.y0) * other.ms);
                        if !(fx >= 0.0 && fy >= 0.0 && fx < other.mw as f32 && fy < other.mh as f32) {
                            return false;
                        }
                        let (ix, iy) = (fx as i64, fy as i64);
                        let tolerance = (3.0 * step).max(0.005 * qz);
                        (-1..=1).any(|dy| {
                            (-1..=1).any(|dx| {
                                let (xx, yy) = (ix + dx, iy + dy);
                                if xx < 0 || yy < 0 || xx >= other.mw as i64 || yy >= other.mh as i64 {
                                    return false;
                                }
                                let dn = raw[n][yy as usize * other.mw + xx as usize];
                                dn.is_finite() && (dn - qz).abs() < tolerance
                            })
                        })
                    });
                    if !agree {
                        continue;
                    }
                    kept[y * view.mw + x] = z;
                    c += 1;
                    let z0 = front[y * view.mw + x];
                    if z0.is_finite() && z > z0 + 3.0 * step {
                        d += 1;
                    }
                }
            }
            confirmed.fetch_add(c, Ordering::Relaxed);
            deeper.fetch_add(d, Ordering::Relaxed);
            kept
        })
        .collect();
    drop(raw);
    stats.confirmed += confirmed.load(Ordering::Relaxed);
    stats.deeper += deeper.load(Ordering::Relaxed);

    // 3 × 3 median of the confirmed depths: isolated spikes go, a pixel needs confirmed
    // neighbours to stay.
    kept.into_par_iter()
        .enumerate()
        .map(|(r, map)| {
            if map.is_empty() {
                return map;
            }
            let (w, h) = (views[r].mw, views[r].mh);
            let mut out = vec![f32::INFINITY; map.len()];
            let mut window = [0f32; 9];
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    if !map[y * w + x].is_finite() {
                        continue;
                    }
                    let mut n = 0;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let d = map[(y + dy - 1) * w + x + dx - 1];
                            if d.is_finite() {
                                window[n] = d;
                                n += 1;
                            }
                        }
                    }
                    if n < 4 {
                        continue;
                    }
                    let (_, mid, _) = window[..n].select_nth_unstable_by(n / 2, f32::total_cmp);
                    out[y * w + x] = *mid;
                }
            }
            out
        })
        .collect()
}

/// Plane sweep of one view against its neighbours: depth per map pixel (inf when unsure).
#[allow(clippy::too_many_arguments)]
fn sweep(
    grid: &Grid,
    surface: &[Vec3],
    views: &[View],
    r: usize,
    neighbours: &[usize],
    step: f32,
    planes: usize,
    min_wall: f32,
    reuse: Option<&(Vec<f32>, Vec<f32>)>,
    matched: &AtomicU64,
) -> (Vec<f32>, Vec<f32>) {
    let view = &views[r];
    if neighbours.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let (front, back) = hull_depth(grid, surface, view);
    let mut depth = vec![f32::INFINITY; view.mw * view.mh];
    let eye = view.frame.eye();
    // Patch spacing: one depth-map pixel, in content pixels.
    let spacing = 1.0 / view.ms;
    // Each neighbour: its world-to-camera rotation and the reference eye in its camera.
    let others: Vec<(&View, Mat3, Vec3)> = neighbours
        .iter()
        .map(|&n| {
            let o = &views[n];
            let rot = Mat3::from_mat4(o.frame.w2c);
            let b = o.frame.w2c.transform_point3(eye);
            (o, rot, b)
        })
        .collect();
    let mut costs = vec![f32::INFINITY; planes];
    let mut reference = [0f32; PATCH];
    let mut rays = [Vec3::ZERO; PATCH];
    let mut along = vec![[Vec3::ZERO; PATCH]; others.len()];
    let mut count = 0u64;
    for y in 0..view.mh {
        for x in 0..view.mw {
            let z0 = front[y * view.mw + x];
            if !(z0.is_finite() && z0 > 1e-2) {
                continue;
            }
            // Second pass: only where the carving moved the shape's surface.
            if let Some((old_front, old_depth)) = reuse {
                let at = y * view.mw + x;
                if old_front.len() == front.len() && (old_front[at] - z0).abs() <= step {
                    depth[at] = old_depth[at];
                    continue;
                }
            }
            let (u, v) = view.map_centre(x, y);
            if !view.inside_at(u, v) {
                continue;
            }
            // Reference patch, normalised.
            let mut ok = true;
            let mut k = 0;
            for dy in -HALF..=HALF {
                for dx in -HALF..=HALF {
                    let (pu, pv) = (u + dx as f32 * spacing, v + dy as f32 * spacing);
                    match view.grey_at(pu, pv) {
                        Some(g) => reference[k] = g,
                        None => ok = false,
                    }
                    rays[k] = view.ray(pu, pv);
                    k += 1;
                }
            }
            if !ok {
                continue;
            }
            let mean = reference.iter().sum::<f32>() / PATCH as f32;
            let mut var = 0.0;
            for g in reference.iter_mut() {
                *g -= mean;
                var += *g * *g;
            }
            if (var / PATCH as f32).sqrt() < MIN_STD {
                continue;
            }
            for (a, (_, rot, _)) in along.iter_mut().zip(&others) {
                for (dst, ray) in a.iter_mut().zip(&rays) {
                    *dst = *rot * *ray;
                }
            }
            // No deeper than the shape's back, minus a wall: a wrong match on a dark, flat
            // bottom must not punch through it.
            let z_max = back[y * view.mw + x] - min_wall;
            let (mut best_cost, mut front_cost, mut best_z, mut best_s) = (f32::INFINITY, f32::INFINITY, f32::INFINITY, usize::MAX);
            costs.fill(f32::INFINITY);
            for s in 0..planes {
                let z = z0 + (s as f32 - BEFORE as f32) * step;
                if z <= 1e-2 {
                    continue;
                }
                if z > z_max && s > 2 * BEFORE {
                    break;
                }
                // Score per neighbour; keep the two best (occlusion in the others).
                let (mut best1, mut best2) = (-2f32, -2f32);
                let mut scored = 0;
                for ((o, _, b), a) in others.iter().zip(&along) {
                    let f = o.frame;
                    let project = |d: Vec3| -> Option<(f32, f32)> {
                        let c = *b + d * z;
                        let depth = -c.z;
                        if depth <= 1e-4 {
                            return None;
                        }
                        Some((f.cx + f.fx * c.x / depth + o.corr[0], f.cy - f.fy * c.y / depth + o.corr[1]))
                    };
                    // The centre must fall on the object in that photo too.
                    let Some((cu, cv)) = project(a[PATCH / 2]) else { continue };
                    if !o.inside_at(cu, cv) {
                        continue;
                    }
                    let mut patch = [0f32; PATCH];
                    let mut good = true;
                    for (dst, d) in patch.iter_mut().zip(a.iter()) {
                        match project(*d).and_then(|(pu, pv)| o.grey_at(pu, pv)) {
                            Some(g) => *dst = g,
                            None => {
                                good = false;
                                break;
                            }
                        }
                    }
                    if !good {
                        continue;
                    }
                    let m2 = patch.iter().sum::<f32>() / PATCH as f32;
                    let (mut cov, mut var2) = (0f32, 0f32);
                    for (g, rf) in patch.iter().zip(&reference) {
                        let d = g - m2;
                        cov += rf * d;
                        var2 += d * d;
                    }
                    if var2 <= 1e-8 {
                        continue;
                    }
                    let ncc = cov / (var * var2).sqrt();
                    scored += 1;
                    if ncc > best1 {
                        best2 = best1;
                        best1 = ncc;
                    } else if ncc > best2 {
                        best2 = ncc;
                    }
                }
                if scored < 2 {
                    continue;
                }
                let cost = 1.0 - 0.5 * (best1 + best2);
                if s <= 2 * BEFORE {
                    front_cost = front_cost.min(cost);
                }
                costs[s] = cost;
                if cost < best_cost {
                    best_cost = cost;
                    best_z = z;
                    best_s = s;
                }
            }
            if !best_z.is_finite() || 1.0 - best_cost < MIN_NCC {
                continue;
            }
            // Deeper than the shape only if clearly better than anywhere near it.
            if best_z > z0 + BEFORE as f32 * step && best_cost >= front_cost - 0.1 {
                continue;
            }
            // Sub-plane refinement: vertex of the parabola through the best cost and its neighbours.
            if best_s > 0 && best_s + 1 < planes && costs[best_s - 1].is_finite() && costs[best_s + 1].is_finite() {
                let (c0, c1, c2) = (costs[best_s - 1], costs[best_s], costs[best_s + 1]);
                let den = c0 - 2.0 * c1 + c2;
                if den > 1e-6 {
                    best_z += (0.5 * (c0 - c2) / den).clamp(-0.5, 0.5) * step;
                }
            }
            depth[y * view.mw + x] = best_z;
            count += 1;
        }
    }
    matched.fetch_add(count, Ordering::Relaxed);
    (front, depth)
}

/// Carves the voxels that enough photos see clearly in front of the measured surface, only
/// where that free space connects to the outside. Returns the number of voxels carved.
fn carve_by_depth(grid: &Grid, solid: &mut [bool], views: &[View], depths: &[Vec<f32>], min_free: u32) -> usize {
    let margin = 2.5 * grid.vs + 0.002;
    let candidate: Vec<bool> = (0..grid.len())
        .into_par_iter()
        .map(|n| {
            if !solid[n] {
                return false;
            }
            let i = n % grid.nx;
            let j = (n / grid.nx) % grid.ny;
            let k = n / (grid.nx * grid.ny);
            let p = grid.world(i as f32, j as f32, k as f32);
            let (mut free, mut observed) = (0u32, 0u32);
            for (view, depth) in views.iter().zip(depths) {
                if depth.is_empty() {
                    continue;
                }
                let Some((u, v, z)) = view.project(p) else { continue };
                let Some(at) = view.map_index(u, v) else { continue };
                let d = depth[at];
                if !d.is_finite() || z > d + margin {
                    continue; // unmeasured, or hidden behind the surface: abstains
                }
                observed += 1;
                free += u32::from(z < d - margin);
            }
            free >= min_free && free * 2 > observed
        })
        .collect();
    // Grown in from the outside: a wrong depth deep inside cannot punch a bubble or a tunnel.
    let mut carved = vec![false; grid.len()];
    let mut queue: Vec<usize> = Vec::new();
    let empty = |solid: &[bool], i: i64, j: i64, k: i64| {
        if i < 0 || j < 0 || k < 0 || i >= grid.nx as i64 || j >= grid.ny as i64 || k >= grid.nz as i64 {
            return true;
        }
        !solid[grid.idx(i as usize, j as usize, k as usize)]
    };
    for n in 0..grid.len() {
        if !candidate[n] {
            continue;
        }
        let (i, j, k) = ((n % grid.nx) as i64, ((n / grid.nx) % grid.ny) as i64, (n / (grid.nx * grid.ny)) as i64);
        if empty(solid, i - 1, j, k)
            || empty(solid, i + 1, j, k)
            || empty(solid, i, j - 1, k)
            || empty(solid, i, j + 1, k)
            || empty(solid, i, j, k - 1)
            || empty(solid, i, j, k + 1)
        {
            carved[n] = true;
            queue.push(n);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let n = queue[head];
        head += 1;
        for m in neighbours6(grid, n).into_iter().flatten() {
            if candidate[m] && !carved[m] {
                carved[m] = true;
                queue.push(m);
            }
        }
    }
    for &n in &queue {
        solid[n] = false;
    }
    queue.len()
}

#[inline]
fn neighbours6(grid: &Grid, n: usize) -> [Option<usize>; 6] {
    let i = n % grid.nx;
    let j = (n / grid.nx) % grid.ny;
    let k = n / (grid.nx * grid.ny);
    let row = grid.nx;
    let slice = grid.nx * grid.ny;
    [
        (i > 0).then(|| n - 1),
        (i + 1 < grid.nx).then(|| n + 1),
        (j > 0).then(|| n - row),
        (j + 1 < grid.ny).then(|| n + row),
        (k > 0).then(|| n - slice),
        (k + 1 < grid.nz).then(|| n + slice),
    ]
}

/// Hollows `solid` (the silhouette shape) by multi-view depth from the photos that have a cut-out.
pub fn carve_hollows(
    grid: &Grid,
    solid: &mut [bool],
    frames: &[Frame],
    masks: &[PhoneMask],
    dir: &Path,
    params: Params,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Stats {
    let mut stats = Stats::default();
    if solid.len() != grid.len() || params.map < 32 {
        return stats;
    }
    // The solid's bounding box: the crop of every photo, and the object's size.
    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for n in 0..grid.len() {
        if solid[n] {
            let c = [n % grid.nx, (n / grid.nx) % grid.ny, n / (grid.nx * grid.ny)];
            for a in 0..3 {
                lo[a] = lo[a].min(c[a]);
                hi[a] = hi[a].max(c[a]);
            }
        }
    }
    if lo[0] == usize::MAX {
        return stats;
    }
    let corners: [Vec3; 8] = std::array::from_fn(|c| {
        let pick = |a: usize| if c >> a & 1 == 0 { lo[a] as f32 - 1.0 } else { hi[a] as f32 + 1.0 };
        grid.world(pick(0), pick(1), pick(2))
    });
    let radius = 0.5 * (0..3).map(|a| (hi[a] - lo[a] + 1) as f32).fold(0.0, f32::max) * grid.vs;
    progress(0.0, "Creux : lecture des photos");
    let loaded = AtomicU64::new(0);
    let views: Vec<View> = masks
        .par_iter()
        .filter_map(|m| {
            let v = frames.get(m.frame).and_then(|f| load_view(f, m, &corners, dir, params.map));
            let d = loaded.fetch_add(1, Ordering::Relaxed) + 1;
            progress(0.1 * d as f32 / masks.len().max(1) as f32, "Creux : lecture des photos");
            v
        })
        .collect();
    stats.views = views.len();
    if views.len() < 3 {
        return stats;
    }
    // Neighbours: seen from 5° to 40° away, best around 15°.
    let neighbours: Vec<Vec<usize>> = (0..views.len())
        .map(|r| {
            let mut cand: Vec<(f32, usize)> = (0..views.len())
                .filter(|&n| n != r)
                .filter_map(|n| {
                    let angle = views[r].forward.dot(views[n].forward).clamp(-1.0, 1.0).acos().to_degrees();
                    (5.0..=40.0).contains(&angle).then_some(((angle - 15.0).abs(), n))
                })
                .collect();
            cand.sort_by(|a, b| a.0.total_cmp(&b.0));
            cand.truncate(params.neighbours);
            cand.into_iter().map(|c| c.1).collect()
        })
        .collect();

    let hull: Vec<bool> = solid.to_vec();
    let mut previous: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for pass in 0..2 {
        let label = format!("Creux : profondeur par les photos ({}/2)", pass + 1);
        let report = |f: f32| progress(0.1 + 0.4 * (pass as f32 + f), &label);
        let before = stats.deeper;
        let depths = depth_maps(grid, solid, &views, &neighbours, 0.6 * radius, &mut previous, &mut stats, &report);
        if stats.deeper == before {
            break;
        }
        // Six photos at least: on solid objects, a few wrong depths agree by chance.
        let carved = carve_by_depth(grid, solid, &views, &depths, 6);
        stats.carved += carved;
        if carved == 0 {
            break; // nothing moved: a second sweep would measure the same
        }
    }
    progress(0.92, "Creux : nettoyage");
    stats.restored = keep_deep_hollows(grid, solid, &hull);
    stats.carved = stats.carved.saturating_sub(stats.restored);
    stats
}

/// Puts back depth noise: carved voxels mostly surrounded by solid (pits), then carved regions
/// that never reach 12 mm below the shape's surface. Returns the number of voxels put back.
fn keep_deep_hollows(grid: &Grid, solid: &mut [bool], hull: &[bool]) -> usize {
    let mut restored = 0;
    for _ in 0..2 {
        let fill: Vec<usize> = (0..grid.len())
            .into_par_iter()
            .filter(|&n| {
                if !hull[n] || solid[n] {
                    return false;
                }
                let nb = neighbours6(grid, n);
                if nb.iter().any(Option::is_none) {
                    return false;
                }
                nb.iter().flatten().filter(|&&m| solid[m]).count() >= 4
            })
            .collect();
        if fill.is_empty() {
            break;
        }
        for &n in &fill {
            solid[n] = true;
        }
        restored += fill.len();
    }
    // Steps into the shape from its outside, saturated at min_depth (u8::MAX = not reached).
    let min_depth = ((0.012 / grid.vs).ceil() as usize).clamp(5, 250) as u8;
    let mut dist = vec![u8::MAX; grid.len()];
    let mut queue: Vec<usize> = Vec::new();
    for n in 0..grid.len() {
        if hull[n] {
            continue;
        }
        dist[n] = 0;
        if neighbours6(grid, n).iter().flatten().any(|&m| hull[m]) {
            queue.push(n);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let n = queue[head];
        head += 1;
        if dist[n] >= min_depth {
            continue;
        }
        for m in neighbours6(grid, n).into_iter().flatten() {
            if dist[m] == u8::MAX {
                dist[m] = dist[n] + 1;
                queue.push(m);
            }
        }
    }
    let mut seen = vec![false; grid.len()];
    for start in 0..grid.len() {
        if seen[start] || !hull[start] || solid[start] {
            continue;
        }
        queue.clear();
        queue.push(start);
        seen[start] = true;
        let mut deep = false;
        let mut head = 0;
        while head < queue.len() {
            let n = queue[head];
            head += 1;
            deep |= dist[n] >= min_depth;
            for m in neighbours6(grid, n).into_iter().flatten() {
                if !seen[m] && hull[m] && !solid[m] {
                    seen[m] = true;
                    queue.push(m);
                }
            }
        }
        if !deep {
            for &n in &queue {
                solid[n] = true;
            }
            restored += queue.len();
        }
    }
    restored
}
