//! Step 2: solid object from the splat. The gaussians give an occupancy field in the capture
//! box; every photo then "sees through" the empty space in front of the surfaces (space
//! carving), which keeps hollows and concave parts, unlike a silhouette hull. The remaining
//! solid becomes a smooth triangle mesh (surface nets), simplified to the requested size.

use crate::scan::{Frame, ObjectBox, PhoneMask, Plane, Scan};
use crate::splat::Gaussian;
use anyhow::{Result, bail};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

/// Voxel grid aligned with the capture box (box-local axes, metres).
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub vs: f32,
    pub min: Vec3,
    pub object_box: ObjectBox,
    sin: f32,
    cos: f32,
}

impl Grid {
    pub fn new(object_box: ObjectBox, margin: f32, resolution: usize) -> Self {
        let e = object_box.crop_half_extents(margin);
        let min = Vec3::new(-e.x, -0.01, -e.z);
        let size = Vec3::new(2.0 * e.x, e.y + 0.01, 2.0 * e.z);
        let vs = size.max_element() / resolution.max(16) as f32;
        let dim = |s: f32| ((s / vs).ceil() as usize).max(4);
        let (sin, cos) = object_box.yaw.sin_cos();
        Self { nx: dim(size.x), ny: dim(size.y), nz: dim(size.z), vs, min, object_box, sin, cos }
    }

    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    /// Continuous voxel coordinates (voxel centres at integers) to world.
    #[inline]
    pub fn world(&self, x: f32, y: f32, z: f32) -> Vec3 {
        let l = self.min + (Vec3::new(x, y, z) + 0.5) * self.vs;
        self.object_box.base + Vec3::new(l.x * self.cos - l.z * self.sin, l.y, l.x * self.sin + l.z * self.cos)
    }

    /// World to continuous voxel coordinates.
    #[inline]
    pub fn voxel(&self, p: Vec3) -> Vec3 {
        let v = p - self.object_box.base;
        let l = Vec3::new(v.x * self.cos + v.z * self.sin, v.y, -v.x * self.sin + v.z * self.cos);
        (l - self.min) / self.vs - 0.5
    }

    fn contains_voxel(&self, v: Vec3) -> bool {
        v.x >= -0.5 && v.y >= -0.5 && v.z >= -0.5 && v.x < self.nx as f32 - 0.5 && v.y < self.ny as f32 - 0.5 && v.z < self.nz as f32 - 0.5
    }
}

pub struct Mesh {
    pub position: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    pub index: Vec<u32>,
}

pub struct MeshOptions {
    pub resolution: usize,
    pub target_triangles: usize,
    /// Everything closer than this to the support plane is removed (metres).
    pub cut_above_plane: f32,
    /// Shape « avec creux »: hollows of the silhouette shape measured on the photos.
    pub hollows: Option<crate::mvs::Params>,
}

pub struct Solid {
    pub grid: Grid,
    /// Share of the silhouette shape that the splat hollowed out (None: no such step), and
    /// whether that was refused as implausible.
    pub hollowed: Option<(f32, bool)>,
    /// Coarse blocks of `block` voxels that contain or touch the solid (splat cleaning).
    near: Vec<bool>,
    block: usize,
    bx: usize,
    by: usize,
    bz: usize,
}

impl Solid {
    /// True when `p` is within about one block of the solid.
    pub fn is_near(&self, p: Vec3) -> bool {
        let v = self.grid.voxel(p);
        if !self.grid.contains_voxel(v) {
            return false;
        }
        let b = self.block as f32;
        let (i, j, k) = ((v.x.max(0.0) / b) as usize, (v.y.max(0.0) / b) as usize, (v.z.max(0.0) / b) as usize);
        self.near[(k.min(self.bz - 1) * self.by + j.min(self.by - 1)) * self.bx + i.min(self.bx - 1)]
    }
}

const MARGIN: f32 = 0.15;

/// Finest voxel for a shape cut by the phone's silhouettes. Finer grids follow the cut-out
/// noise: the surface crumples and the texture jumps from photo to photo (streaks, blurred
/// text on the 2026-12-11 scan at 0.2 mm, clean at 0.5 mm like the phone).
const SILHOUETTE_MIN_VOXEL: f32 = 0.0005;

/// The grid resolution actually used for the shape: the setting, capped so that a voxel is never
/// finer than `SILHOUETTE_MIN_VOXEL` when the phone's silhouettes cut the shape.
pub fn shape_resolution(object_box: ObjectBox, resolution: usize, silhouettes: bool) -> usize {
    if !silhouettes {
        return resolution;
    }
    let e = object_box.crop_half_extents(MARGIN);
    let size = (2.0 * e.x).max(e.y + 0.01).max(2.0 * e.z);
    let cap = (size / SILHOUETTE_MIN_VOXEL).ceil();
    if !(cap.is_finite() && cap >= 16.0) {
        return resolution;
    }
    resolution.min(cap as usize)
}

/// Builds the full-detail surface (not simplified); `progress(fraction, label)` is called along the way. With `gaussians`
/// (a splat), the shape comes from the splat and keeps hollows; without, it is the volume
/// inside the phone's cut-outs (silhouettes: fast, but hollows are filled).
pub fn build_shape(
    scan: &Scan,
    gaussians: Option<&[Gaussian]>,
    options: &MeshOptions,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Result<(Mesh, Solid)> {
    let silhouettes = !scan.masks.is_empty();
    let grid = Grid::new(scan.object_box, MARGIN, shape_resolution(scan.object_box, options.resolution, silhouettes));
    let below = outside_or_below(&grid, &scan.plane, options.cut_above_plane);
    if gaussians.is_none() && !silhouettes {
        bail!(
            "Ce zip ne contient pas les détourages du téléphone. Lancer le détourage sur le téléphone \
             avant de partager le zip, ou choisir la forme « Carte graphique »."
        );
    }
    // The base shape: the phone's silhouettes when they are in the zip (robust, even on shiny or
    // see-through objects), otherwise the splat seen by every photo.
    let mut solid: Vec<bool> = below.par_iter().map(|&b| !b).collect();
    if silhouettes {
        progress(0.05, "Découpe par les détourages du téléphone");
        // Empty as soon as 20 % of the photos see background there (the phone used 15 %).
        carve_with_masks(&grid, &mut solid, &scan.frames, &scan.masks, 3, 0.2);
    }
    let mut hollowed = None;
    if let (true, None, Some(params)) = (silhouettes, gaussians, options.hollows) {
        let before = solid.par_iter().filter(|&&s| s).count();
        let stats = crate::mvs::carve_hollows(&grid, &mut solid, &scan.frames, &scan.masks, &scan.dir, params, &|f, label| {
            progress(0.1 + 0.5 * f, label)
        });
        let share = if before > 0 { stats.carved as f32 / before as f32 } else { 0.0 };
        hollowed = Some((share, false));
    }
    let alpha = gaussians.map(|g| {
        progress(0.15, "Champ d'occupation du splat");
        occupancy(&grid, g)
    });
    if let Some(alpha) = &alpha {
        progress(0.25, "Découpe de l'espace vide par les photos");
        let report = |f: f32| progress(0.25 + 0.35 * f, "Découpe de l'espace vide par les photos");
        if silhouettes {
            // Only the hollows the silhouettes cannot see (inside a cup, under a handle): empty
            // in the splat, seen through by at least 4 photos with a safety margin, and at least
            // 5 mm wide (thin see-through spots in a wall, like transparent plastic, are kept).
            let margin = (1.5e-3f32).max(2.0 * grid.vs);
            let votes = see_past_votes(&grid, alpha, &scan.frames, &solid, margin, &report);
            let hollow: Vec<bool> = (0..grid.len())
                .into_par_iter()
                .map(|n| solid[n] && votes[n] >= 4 && alpha[n] < 0.3)
                .collect();
            drop(votes);
            let r = ((2.5e-3 / grid.vs).ceil() as usize).max(1);
            let hollow = open_set(&grid, &hollow, r);
            let before = solid.par_iter().filter(|&&s| s).count();
            let removed = hollow.par_iter().filter(|&&h| h).count();
            let share = if before > 0 { removed as f32 / before as f32 } else { 0.0 };
            // Hollowing out most of the object means the splat did not see it (too short a
            // training, see-through object): keep the silhouette shape then.
            let refused = share > 0.5;
            if !refused {
                solid.par_iter_mut().zip(hollow.par_iter()).for_each(|(s, &h)| *s = *s && !h);
            }
            hollowed = Some((share, refused));
        } else {
            let votes = see_past_votes(&grid, alpha, &scan.frames, &solid, 0.75 * grid.vs, &report);
            solid.par_iter_mut().zip(votes.par_iter()).for_each(|(s, &v)| *s = *s && v == 0);
        }
    }
    drop(below);
    progress(0.65, "Nettoyage des morceaux isolés");
    let kept = keep_main_parts(&grid, &mut solid);
    if kept == 0 {
        bail!("Aucun objet trouvé dans la boîte de capture");
    }
    let near = near_blocks(&grid, &solid);
    progress(0.7, "Surface");
    let field = blur(&grid, solid.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect());
    drop(solid);
    let mut mesh = surface_nets(&grid, &field, 0.5);
    drop(field);
    if mesh.index.len() < 3 * 4 {
        bail!("Surface de l'objet introuvable");
    }
    progress(0.85, "Lissage");
    // The same smoothing length in millimetres whatever the grid: a finer grid follows the
    // noise of the cut-outs (and of their small pose errors) more closely, and a crumpled surface
    // makes the texture jump from photo to photo (seen on the phone's scans: grid 640 at 0.2 mm
    // gave streaks and blurred text, grid 256 at 0.5 mm did not). Diffusion grows with the
    // square of the number of passes per voxel size.
    taubin_smooth(&mut mesh, smoothing_passes(grid.vs));
    if let Some(alpha) = alpha.filter(|_| !silhouettes) {
        compute_normals(&mut mesh);
        snap_to_splat(&grid, &alpha, &scan.plane, options.cut_above_plane, &mut mesh);
        drop(alpha);
        taubin_smooth(&mut mesh, 2);
    }
    progress(1.0, "Forme terminée");
    let block = ((0.003 / grid.vs).ceil() as usize).max(1);
    let (bx, by, bz) = (grid.nx.div_ceil(block), grid.ny.div_ceil(block), grid.nz.div_ceil(block));
    Ok((mesh, Solid { grid, hollowed, near, block, bx, by, bz }))
}

/// Shape and mesh in one go (`build_shape` then `finish`).
#[cfg(test)]
pub fn build(
    scan: &Scan,
    gaussians: Option<&[Gaussian]>,
    options: &MeshOptions,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Result<(Mesh, Solid)> {
    let (mut mesh, solid) = build_shape(scan, gaussians, options, &|f, label| progress(0.9 * f, label))?;
    progress(0.9, "Simplification");
    finish(&mut mesh, options.target_triangles);
    Ok((mesh, solid))
}

/// Simplifies the full-detail surface to the requested number of triangles.
pub fn finish(mesh: &mut Mesh, target_triangles: usize) {
    simplify(mesh, target_triangles);
    compute_normals(mesh);
}

impl Mesh {
    /// Raw little-endian copy (positions, normals, indices) for the step cache.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.position.len() * 24 + self.index.len() * 4);
        out.extend_from_slice(b"P2OM");
        out.extend_from_slice(&(self.position.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.index.len() as u64).to_le_bytes());
        let normals = (0..self.position.len()).map(|n| self.normal.get(n).copied().unwrap_or(Vec3::Y));
        for v in self.position.iter().copied().chain(normals) {
            for c in v.to_array() {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in &self.index {
            out.extend_from_slice(&i.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Mesh> {
        if b.len() < 20 || &b[..4] != b"P2OM" {
            return None;
        }
        let nv = u64::from_le_bytes(b[4..12].try_into().ok()?) as usize;
        let ni = u64::from_le_bytes(b[12..20].try_into().ok()?) as usize;
        let expected = nv.checked_mul(24)?.checked_add(ni.checked_mul(4)?)?.checked_add(20)?;
        if b.len() != expected || ni % 3 != 0 {
            return None;
        }
        let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let vec = |o: usize| Vec3::new(f(o), f(o + 4), f(o + 8));
        let position: Vec<Vec3> = (0..nv).map(|n| vec(20 + n * 12)).collect();
        let normal: Vec<Vec3> = (0..nv).map(|n| vec(20 + nv * 12 + n * 12)).collect();
        let base = 20 + nv * 24;
        let index: Vec<u32> = (0..ni).map(|n| u32::from_le_bytes(b[base + n * 4..base + n * 4 + 4].try_into().unwrap())).collect();
        if index.iter().any(|&i| i as usize >= nv) {
            return None;
        }
        Some(Mesh { position, normal, index })
    }
}

impl Solid {
    /// What the step cache keeps of the solid (the grid is rebuilt from the scan).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.near.len());
        out.extend_from_slice(b"P2OS");
        for v in [self.grid.nx, self.grid.ny, self.grid.nz, self.block] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let (share, refused, has) = match self.hollowed {
            Some((s, r)) => (s, r, true),
            None => (0.0, false, false),
        };
        out.extend_from_slice(&share.to_le_bytes());
        out.push(u8::from(has));
        out.push(u8::from(refused));
        out.extend(self.near.iter().map(|&n| u8::from(n)));
        out
    }

    /// The solid back from `to_bytes`, for the same scan box and grid resolution.
    pub fn from_bytes(b: &[u8], object_box: ObjectBox, resolution: usize) -> Option<Solid> {
        if b.len() < 26 || &b[..4] != b"P2OS" {
            return None;
        }
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (nx, ny, nz, block) = (u(4), u(8), u(12), u(16));
        let grid = Grid::new(object_box, MARGIN, resolution);
        if (grid.nx, grid.ny, grid.nz) != (nx, ny, nz) || block == 0 {
            return None;
        }
        let share = f32::from_le_bytes(b[20..24].try_into().unwrap());
        let hollowed = (b[24] != 0).then_some((share, b[25] != 0));
        let (bx, by, bz) = (nx.div_ceil(block), ny.div_ceil(block), nz.div_ceil(block));
        let near: Vec<bool> = b[26..].iter().map(|&v| v != 0).collect();
        if near.len() != bx * by * bz {
            return None;
        }
        Some(Solid { grid, hollowed, near, block, bx, by, bz })
    }
}

struct Prepared {
    mean: Vec3,
    inv: Mat3,
    opacity: f32,
    lo: [usize; 3],
    hi: [usize; 3],
}

/// Occupancy α = 1 − Π(1 − oᵢ·Gᵢ) of the gaussians at every voxel centre.
fn occupancy(grid: &Grid, gaussians: &[Gaussian]) -> Vec<f32> {
    let vs = grid.vs;
    let extent = vs * grid.nx.max(grid.ny).max(grid.nz) as f32;
    let dims = [grid.nx, grid.ny, grid.nz];
    let prepared: Vec<Prepared> = gaussians
        .par_iter()
        .filter_map(|g| {
            if !(g.opacity >= 0.02) || !g.mean.is_finite() || !g.scale.is_finite() {
                return None;
            }
            let s = g.scale.max(Vec3::splat(0.6 * vs));
            let r = 3.0 * s.max_element();
            if r > 0.25 * extent {
                return None; // huge background blobs
            }
            let c = grid.voxel(g.mean);
            let rv = r / vs;
            let mut lo = [0usize; 3];
            let mut hi = [0usize; 3];
            for a in 0..3 {
                let l = (c[a] - rv).ceil().max(0.0);
                let h = (c[a] + rv).floor().min(dims[a] as f32 - 1.0);
                if l > h {
                    return None;
                }
                lo[a] = l as usize;
                hi[a] = h as usize;
            }
            let inv_s2 = Vec3::ONE / (s * s);
            let inv = g.rot * Mat3::from_diagonal(inv_s2) * g.rot.transpose();
            Some(Prepared { mean: g.mean, inv, opacity: g.opacity.min(0.99), lo, hi })
        })
        .collect();

    let slab = (grid.nz / (rayon::current_num_threads() * 4)).max(1);
    let slabs = grid.nz.div_ceil(slab);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); slabs];
    for (n, p) in prepared.iter().enumerate() {
        for b in (p.lo[2] / slab)..=(p.hi[2] / slab).min(slabs - 1) {
            buckets[b].push(n as u32);
        }
    }
    let plane_size = grid.nx * grid.ny;
    let mut density = vec![0f32; grid.len()];
    density.par_chunks_mut(plane_size * slab).enumerate().for_each(|(b, chunk)| {
        let k_start = b * slab;
        let k_end = k_start + chunk.len() / plane_size; // exclusive
        for &n in &buckets[b] {
            let p = &prepared[n as usize];
            for k in p.lo[2].max(k_start)..=p.hi[2].min(k_end - 1) {
                for j in p.lo[1]..=p.hi[1] {
                    for i in p.lo[0]..=p.hi[0] {
                        let d = grid.world(i as f32, j as f32, k as f32) - p.mean;
                        let q = d.dot(p.inv * d);
                        if q < 9.0 {
                            let a = p.opacity * (-0.5 * q).exp();
                            chunk[((k - k_start) * grid.ny + j) * grid.nx + i] -= (1.0 - a).ln();
                        }
                    }
                }
            }
        }
    });
    density.par_iter_mut().for_each(|d| *d = 1.0 - (-*d).exp());
    density
}

/// Voxels that are empty from the start: below the cut plane or outside the crop shape.
fn outside_or_below(grid: &Grid, plane: &Plane, cut: f32) -> Vec<bool> {
    (0..grid.len())
        .into_par_iter()
        .map(|n| {
            let i = n % grid.nx;
            let j = (n / grid.nx) % grid.ny;
            let k = n / (grid.nx * grid.ny);
            let p = grid.world(i as f32, j as f32, k as f32);
            plane.height(p) < cut || !grid.object_box.contains(p, MARGIN)
        })
        .collect()
}

/// Space carving: for every candidate voxel, the number of photos that see past it (the first
/// splat surface along its line of sight is farther away by more than `margin`).
fn see_past_votes(
    grid: &Grid,
    alpha: &[f32],
    frames: &[Frame],
    candidate: &[bool],
    margin: f32,
    progress: &(dyn Fn(f32) + Sync),
) -> Vec<u8> {
    let vs = grid.vs;
    let mut votes = vec![0u8; grid.len()];
    // Occupied voxels with at least one empty neighbour: the ones a photo can see first.
    let is_occ = |n: usize| alpha[n] > 0.5;
    let occupied: Vec<Vec3> = (0..grid.len())
        .into_par_iter()
        .filter(|&n| {
            if !is_occ(n) {
                return false;
            }
            let i = n % grid.nx;
            let j = (n / grid.nx) % grid.ny;
            let k = n / (grid.nx * grid.ny);
            let row = grid.nx;
            let slice = grid.nx * grid.ny;
            i == 0 || j == 0 || k == 0 || i + 1 == grid.nx || j + 1 == grid.ny || k + 1 == grid.nz
                || !is_occ(n - 1) || !is_occ(n + 1) || !is_occ(n - row) || !is_occ(n + row)
                || !is_occ(n - slice) || !is_occ(n + slice)
        })
        .map(|n| {
            let i = n % grid.nx;
            let j = (n / grid.nx) % grid.ny;
            let k = n / (grid.nx * grid.ny);
            grid.world(i as f32, j as f32, k as f32)
        })
        .collect();
    let center = grid.object_box.center();
    let plane_size = grid.nx * grid.ny;
    for (n, f) in frames.iter().enumerate() {
        progress(n as f32 / frames.len().max(1) as f32);
        let distance = (f.eye() - center).length().max(0.01);
        let scale = (1.2 * distance / (f.fx.max(1.0) * vs)).clamp(0.02, 1.0);
        let w = ((f.w as f32 * scale).ceil() as usize).max(1);
        let h = ((f.h as f32 * scale).ceil() as usize).max(1);
        let fx = f.fx * scale;
        let zbuf: Vec<AtomicU32> = (0..w * h).map(|_| AtomicU32::new(f32::INFINITY.to_bits())).collect();
        occupied.par_iter().for_each(|&p| {
            let Some((u, v, z)) = f.project(p, scale) else { return };
            let r = (0.9 * fx * vs / z).max(0.5);
            let (x0, x1) = ((u - r).floor().max(0.0), (u + r).floor().min(w as f32 - 1.0));
            let (y0, y1) = ((v - r).floor().max(0.0), (v + r).floor().min(h as f32 - 1.0));
            if x0 > x1 || y0 > y1 {
                return;
            }
            let bits = z.to_bits(); // positive floats sort like their bits
            for y in y0 as usize..=y1 as usize {
                for x in x0 as usize..=x1 as usize {
                    zbuf[y * w + x].fetch_min(bits, Ordering::Relaxed);
                }
            }
        });
        let depth: Vec<f32> = zbuf.into_iter().map(|a| f32::from_bits(a.into_inner())).collect();
        votes.par_chunks_mut(plane_size).zip(candidate.par_chunks(plane_size)).enumerate().for_each(|(k, (slice, cand))| {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let c = j * grid.nx + i;
                    if !cand[c] {
                        continue;
                    }
                    let p = grid.world(i as f32, j as f32, k as f32);
                    let Some((u, v, z)) = f.project(p, scale) else { continue };
                    if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
                        continue;
                    }
                    let (px, py) = (u as usize, v as usize);
                    let mut nearest = f32::INFINITY;
                    for y in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                        for x in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                            nearest = nearest.min(depth[y * w + x]);
                        }
                    }
                    if z < nearest - margin {
                        slice[c] = slice[c].saturating_add(1);
                    }
                }
            }
        });
    }
    progress(1.0);
    votes
}

/// Box opening of a voxel set (erosion then dilation by `r` voxels): removes the parts thinner
/// than 2r + 1 voxels and keeps the big ones as they were.
fn open_set(grid: &Grid, set: &[bool], r: usize) -> Vec<bool> {
    let eroded = box_pass(grid, set.to_vec(), r, true);
    let opened = box_pass(grid, eroded, r, false);
    opened.into_par_iter().zip(set.par_iter()).map(|(o, &s)| o && s).collect()
}

/// Separable box erosion (`erode`) or dilation of radius `r` along x, y and z.
fn box_pass(grid: &Grid, mut field: Vec<bool>, r: usize, erode: bool) -> Vec<bool> {
    let dims = [grid.nx, grid.ny, grid.nz];
    let strides = [1, grid.nx, grid.nx * grid.ny];
    for axis in 0..3 {
        let len = dims[axis];
        let stride = strides[axis];
        // Every line along the axis starts at a voxel whose coordinate on that axis is 0.
        let starts: Vec<usize> = (0..grid.len())
            .into_par_iter()
            .filter(|&n| (n / stride) % len == 0)
            .collect();
        let lines: Vec<Vec<bool>> = starts
            .par_iter()
            .map(|&s0| {
                let line: Vec<bool> = (0..len).map(|t| field[s0 + t * stride]).collect();
                // Running count of `true` in the window [t - r, t + r] (outside counts as false).
                let mut prefix = vec![0u32; len + 1];
                for t in 0..len {
                    prefix[t + 1] = prefix[t] + u32::from(line[t]);
                }
                (0..len)
                    .map(|t| {
                        let a = t.saturating_sub(r);
                        let b = (t + r + 1).min(len);
                        let count = prefix[b] - prefix[a];
                        if erode { count as usize == 2 * r + 1 } else { count > 0 }
                    })
                    .collect()
            })
            .collect();
        for (s0, line) in starts.iter().zip(lines) {
            for (t, v) in line.into_iter().enumerate() {
                field[s0 + t * stride] = v;
            }
        }
    }
    field
}

/// Carving with the phone's cut-outs: a voxel is empty when at least `background_share` of
/// the photos that see it (`min_seen` or more) place it outside the cut-out. Alone, this is the
/// phone's silhouette shape; after a splat, a 2/3 majority only removes the specks a short
/// training leaves around the object, without cutting the object where a few cut-outs miss it.
fn carve_with_masks(
    grid: &Grid,
    solid: &mut [bool],
    frames: &[Frame],
    masks: &[PhoneMask],
    min_seen: u32,
    background_share: f32,
) {
    let plane_size = grid.nx * grid.ny;
    solid.par_chunks_mut(plane_size).enumerate().for_each(|(k, slice)| {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                let cell = &mut slice[j * grid.nx + i];
                if !*cell {
                    continue;
                }
                let p = grid.world(i as f32, j as f32, k as f32);
                let (mut seen, mut background) = (0u32, 0u32);
                for m in masks {
                    let f = &frames[m.frame];
                    let Some((u, v, _)) = f.project(p, 1.0) else { continue };
                    // Outside the photo, the cut-out view is blank: that says nothing.
                    if !(u >= 0.0 && v >= 0.0 && u < f.w as f32 && v < f.h as f32) {
                        continue;
                    }
                    if let Some(a) = m.at(u, v) {
                        seen += 1;
                        background += u32::from(a < 64);
                    }
                }
                if seen >= min_seen && background as f32 >= background_share * seen as f32 {
                    *cell = false;
                }
            }
        }
    });
}

/// Keeps the biggest connected part of the solid (and parts at least 10 % of its size).
/// Returns the number of voxels kept.
fn keep_main_parts(grid: &Grid, solid: &mut [bool]) -> usize {
    let mut label = vec![0u32; grid.len()];
    let mut sizes: Vec<usize> = vec![0];
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..grid.len() {
        if !solid[start] || label[start] != 0 {
            continue;
        }
        let id = sizes.len() as u32;
        let mut count = 0;
        label[start] = id;
        queue.clear();
        queue.push(start);
        while let Some(n) = queue.pop() {
            count += 1;
            let i = n % grid.nx;
            let j = (n / grid.nx) % grid.ny;
            let k = n / (grid.nx * grid.ny);
            let mut visit = |m: usize| {
                if solid[m] && label[m] == 0 {
                    label[m] = id;
                    queue.push(m);
                }
            };
            if i > 0 { visit(n - 1) }
            if i + 1 < grid.nx { visit(n + 1) }
            if j > 0 { visit(n - grid.nx) }
            if j + 1 < grid.ny { visit(n + grid.nx) }
            if k > 0 { visit(n - grid.nx * grid.ny) }
            if k + 1 < grid.nz { visit(n + grid.nx * grid.ny) }
        }
        sizes.push(count);
    }
    let biggest = sizes.iter().copied().max().unwrap_or(0);
    if biggest == 0 {
        return 0;
    }
    let keep: Vec<bool> = sizes.iter().map(|&s| s > 0 && s * 10 >= biggest).collect();
    let mut kept = 0;
    for (s, &l) in solid.iter_mut().zip(&label) {
        *s = *s && keep[l as usize];
        kept += usize::from(*s);
    }
    kept
}

fn near_blocks(grid: &Grid, solid: &[bool]) -> Vec<bool> {
    let block = ((0.003 / grid.vs).ceil() as usize).max(1);
    let (bx, by, bz) = (grid.nx.div_ceil(block), grid.ny.div_ceil(block), grid.nz.div_ceil(block));
    let mut has = vec![false; bx * by * bz];
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                if solid[grid.idx(i, j, k)] {
                    has[((k / block) * by + j / block) * bx + i / block] = true;
                }
            }
        }
    }
    let mut near = vec![false; has.len()];
    for k in 0..bz {
        for j in 0..by {
            for i in 0..bx {
                if !has[(k * by + j) * bx + i] {
                    continue;
                }
                for c in k.saturating_sub(1)..=(k + 1).min(bz - 1) {
                    for b in j.saturating_sub(1)..=(j + 1).min(by - 1) {
                        for a in i.saturating_sub(1)..=(i + 1).min(bx - 1) {
                            near[(c * by + b) * bx + a] = true;
                        }
                    }
                }
            }
        }
    }
    near
}

/// Separable [1 4 6 4 1]/16 blur along the three axes (rounds off the voxel steps).
fn blur(grid: &Grid, mut field: Vec<f32>) -> Vec<f32> {
    const W: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let at = |len: usize, x: isize| x.clamp(0, len as isize - 1) as usize;
    // x
    field.par_chunks_mut(nx).for_each(|row| {
        let src = row.to_vec();
        for (i, out) in row.iter_mut().enumerate() {
            *out = (0..5).map(|t| W[t] * src[at(nx, i as isize + t as isize - 2)]).sum();
        }
    });
    // y
    field.par_chunks_mut(nx * ny).for_each(|slice| {
        let src = slice.to_vec();
        for j in 0..ny {
            for i in 0..nx {
                slice[j * nx + i] = (0..5).map(|t| W[t] * src[at(ny, j as isize + t as isize - 2) * nx + i]).sum();
            }
        }
    });
    // z
    let src = field.clone();
    field.par_chunks_mut(nx * ny).enumerate().for_each(|(k, slice)| {
        for (n, out) in slice.iter_mut().enumerate() {
            *out = (0..5).map(|t| W[t] * src[at(nz, k as isize + t as isize - 2) * nx * ny + n]).sum();
        }
    });
    field
}

/// Surface nets: one vertex per cell crossed by the iso-surface, one quad per crossed edge.
fn surface_nets(grid: &Grid, field: &[f32], iso: f32) -> Mesh {
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let mut cell_vertex: HashMap<usize, u32> = HashMap::new();
    let mut position = Vec::new();
    const CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    const EDGES: [[usize; 2]; 12] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let mut v = [0f32; 8];
                let mut inside = 0;
                for (c, o) in CORNERS.iter().enumerate() {
                    v[c] = field[grid.idx(i + o[0], j + o[1], k + o[2])];
                    inside += usize::from(v[c] > iso);
                }
                if inside == 0 || inside == 8 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut n = 0.0f32;
                for e in EDGES {
                    let (a, b) = (v[e[0]], v[e[1]]);
                    if (a > iso) != (b > iso) {
                        let t = ((iso - a) / (b - a)).clamp(0.0, 1.0);
                        let pa = Vec3::new(CORNERS[e[0]][0] as f32, CORNERS[e[0]][1] as f32, CORNERS[e[0]][2] as f32);
                        let pb = Vec3::new(CORNERS[e[1]][0] as f32, CORNERS[e[1]][1] as f32, CORNERS[e[1]][2] as f32);
                        sum += pa + (pb - pa) * t;
                        n += 1.0;
                    }
                }
                let local = sum / n.max(1.0);
                cell_vertex.insert(grid.idx(i, j, k), position.len() as u32);
                position.push(grid.world(i as f32 + local.x, j as f32 + local.y, k as f32 + local.z));
            }
        }
    }
    let mut index = Vec::new();
    let cell = |i: usize, j: usize, k: usize| cell_vertex.get(&grid.idx(i, j, k)).copied();
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let here = field[grid.idx(i, j, k)] > iso;
                for axis in 0..3 {
                    let (ni, nj, nk) = match axis {
                        0 => (i + 1, j, k),
                        1 => (i, j + 1, k),
                        _ => (i, j, k + 1),
                    };
                    if ni >= nx || nj >= ny || nk >= nz {
                        continue;
                    }
                    if here == (field[grid.idx(ni, nj, nk)] > iso) {
                        continue;
                    }
                    // The four cells around the edge, in order around it.
                    let quad = match axis {
                        0 => [cell(i, j - 1, k - 1), cell(i, j, k - 1), cell(i, j, k), cell(i, j - 1, k)],
                        1 => [cell(i - 1, j, k - 1), cell(i, j, k - 1), cell(i, j, k), cell(i - 1, j, k)],
                        _ => [cell(i - 1, j - 1, k), cell(i, j - 1, k), cell(i, j, k), cell(i - 1, j, k)],
                    };
                    let [Some(a), Some(mut b), Some(c), Some(mut d)] = quad else { continue };
                    // Outward = from inside to outside along the edge, in world axes.
                    let step = grid.world(ni as f32, nj as f32, nk as f32) - grid.world(i as f32, j as f32, k as f32);
                    let outward = if here { step } else { -step };
                    let (pa, pb, pc) = (position[a as usize], position[b as usize], position[c as usize]);
                    if (pb - pa).cross(pc - pa).dot(outward) < 0.0 {
                        std::mem::swap(&mut b, &mut d);
                    }
                    index.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
        }
    }
    let normal = vec![Vec3::Y; position.len()];
    Mesh { position, normal, index }
}

/// Trilinear sample of a voxel field (continuous voxel coordinates), 0 outside.
fn sample(grid: &Grid, field: &[f32], v: Vec3) -> f32 {
    if !(v.x >= 0.0 && v.y >= 0.0 && v.z >= 0.0) {
        return 0.0;
    }
    let (i, j, k) = (v.x as usize, v.y as usize, v.z as usize);
    if i + 1 >= grid.nx || j + 1 >= grid.ny || k + 1 >= grid.nz {
        return 0.0;
    }
    let (fx, fy, fz) = (v.x - i as f32, v.y - j as f32, v.z - k as f32);
    let at = |a: usize, b: usize, c: usize| field[grid.idx(a, b, c)];
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(at(i, j, k), at(i + 1, j, k), fx);
    let x10 = lerp(at(i, j + 1, k), at(i + 1, j + 1, k), fx);
    let x01 = lerp(at(i, j, k + 1), at(i + 1, j, k + 1), fx);
    let x11 = lerp(at(i, j + 1, k + 1), at(i + 1, j + 1, k + 1), fx);
    lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz)
}

/// The carved solid is a little larger than the object (the depth maps are conservative).
/// Moves every vertex along its normal onto the splat's surface layer: coming from outside,
/// the first place where the occupancy passes 0.5, then up to its peak (the gaussians'
/// centres). Vertices with no such layer nearby stay where they are.
fn snap_to_splat(grid: &Grid, alpha: &[f32], plane: &Plane, cut: f32, mesh: &mut Mesh) {
    let vs = grid.vs;
    let step = 0.25 * vs;
    let reach = 4.0 * vs;
    let normals = &mesh.normal;
    mesh.position.par_iter_mut().enumerate().for_each(|(n, p)| {
        let normal = normals[n];
        if normal.length_squared() < 0.5 {
            return;
        }
        // The support (below the cut) does not count: the flat bottom stays on the cut.
        let at = |t: f32| {
            let q = *p + normal * t;
            if plane.height(q) < cut { 0.0 } else { sample(grid, alpha, grid.voxel(q)) }
        };
        let mut t = reach;
        while t > -reach && at(t) < 0.5 {
            t -= step;
        }
        if t <= -reach {
            return;
        }
        let mut best = (t, at(t));
        let mut u = t - step;
        while u > t - 2.0 * vs && u > -reach {
            let a = at(u);
            if a < best.1 {
                break;
            }
            best = (u, a);
            u -= step;
        }
        *p += normal * best.0;
    });
}

fn neighbours(mesh: &Mesh) -> Vec<Vec<u32>> {
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); mesh.position.len()];
    for t in mesh.index.chunks_exact(3) {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            nbr[a as usize].push(b);
            nbr[b as usize].push(a);
        }
    }
    nbr.par_iter_mut().for_each(|l| {
        l.sort_unstable();
        l.dedup();
    });
    nbr
}

/// Taubin passes for a voxel size: 6 at 0.5 mm and above, more for finer voxels (at most 60).
fn smoothing_passes(voxel: f32) -> usize {
    const REFERENCE: f32 = 0.0005;
    if !(voxel > 0.0) {
        return 6;
    }
    ((6.0 * (REFERENCE / voxel).powi(2)).ceil() as usize).clamp(6, 60)
}

/// Taubin smoothing: removes the voxel steps without shrinking the object.
fn taubin_smooth(mesh: &mut Mesh, iterations: usize) {
    let nbr = neighbours(mesh);
    for _ in 0..iterations {
        for factor in [0.5f32, -0.53] {
            let pos = &mesh.position;
            let next: Vec<Vec3> = (0..pos.len())
                .into_par_iter()
                .map(|i| {
                    let l = &nbr[i];
                    if l.is_empty() {
                        return pos[i];
                    }
                    let avg = l.iter().map(|&j| pos[j as usize]).sum::<Vec3>() / l.len() as f32;
                    pos[i] + (avg - pos[i]) * factor
                })
                .collect();
            mesh.position = next;
        }
    }
}

fn simplify(mesh: &mut Mesh, target_triangles: usize) {
    let triangles = mesh.index.len() / 3;
    if triangles <= target_triangles.max(1000) {
        return;
    }
    let flat: Vec<f32> = mesh.position.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(flat.as_ptr().cast::<u8>(), flat.len() * 4) };
    let Ok(adapter) = meshopt::VertexDataAdapter::new(bytes, 12, 0) else { return };
    let simplified = meshopt::simplify(&mesh.index, &adapter, target_triangles * 3, 0.05, meshopt::SimplifyOptions::None, None);
    if simplified.len() < 3 * 4 {
        return;
    }
    // Drop the vertices no longer used.
    let mut remap = vec![u32::MAX; mesh.position.len()];
    let mut position = Vec::new();
    let mut index = Vec::with_capacity(simplified.len());
    for &v in &simplified {
        let r = &mut remap[v as usize];
        if *r == u32::MAX {
            *r = position.len() as u32;
            position.push(mesh.position[v as usize]);
        }
        index.push(*r);
    }
    mesh.normal = vec![Vec3::Y; position.len()];
    mesh.position = position;
    mesh.index = index;
}

pub fn compute_normals(mesh: &mut Mesh) {
    let mut n = vec![Vec3::ZERO; mesh.position.len()];
    for t in mesh.index.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let face = (mesh.position[b] - mesh.position[a]).cross(mesh.position[c] - mesh.position[a]);
        n[a] += face;
        n[b] += face;
        n[c] += face;
    }
    mesh.normal = n.into_iter().map(|v| v.try_normalize().unwrap_or(Vec3::Y)).collect();
}
