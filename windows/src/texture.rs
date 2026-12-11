//! Step 3: photo texture. Every triangle gets its own patch in one atlas (no unwrapping
//! needed), painted from the full-resolution photos like the phone's « Meilleure photo »: a soft
//! choice of the single most frontal photo per triangle (a blend of several photos blurs the
//! details as soon as they are not perfectly aligned; favouring the closest photos was worse on
//! the phone, their small pose errors show more), inside the phone's cut-out, colours evened out.

use crate::mesh::Mesh;
use crate::scan::{Frame, PhoneMask};
use anyhow::{Context, Result};
use glam::Vec3;
use rayon::prelude::*;
use std::path::Path;

const MARGIN: f32 = 1.0; // texels between a patch and its cell border
const GAP: f32 = 1.0; // texels between the two patches sharing a cell
const MIN_FACING: f32 = 0.15;
/// Soft choice of the best photo: weight = exp(SHARPNESS × (score − best score)), score =
/// 6 ln(facing) (the phone's « Meilleure photo », sharpness 4).
const SHARPNESS: f32 = 4.0;
const MIN_WEIGHT: f32 = 1e-4;
/// Cut-out value (0-255) below which a pixel is background (edge pixels mix in the white).
const MIN_ALPHA: u8 = 153;
const DEPTH_WIDTH: usize = 1024;

pub struct TexturedMesh {
    pub position: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    pub uv: Vec<[f32; 2]>,
    pub atlas_size: usize,
    pub atlas: Vec<u8>, // RGB
}

struct Layout {
    cell: usize,
    per_row: usize,
    atlas: usize,
}

impl Layout {
    fn new(triangles: usize, max_atlas: usize) -> Self {
        let cells = triangles.div_ceil(2).max(1);
        let per_row = ((cells as f64).sqrt().ceil() as usize).max(1);
        let cell = (max_atlas / per_row).clamp(4, 128);
        Self { cell, per_row, atlas: per_row * cell }
    }

    /// Corner `i` of triangle `t`, in atlas pixels.
    fn corner(&self, t: usize, i: usize) -> (f32, f32) {
        let c = t / 2;
        let x0 = ((c % self.per_row) * self.cell) as f32;
        let y0 = ((c / self.per_row) * self.cell) as f32;
        let k = self.cell as f32;
        const LOWER: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        const UPPER: [[f32; 2]; 3] = [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]];
        if t % 2 == 0 {
            let (lo, hi) = (MARGIN, k - MARGIN - GAP);
            (x0 + if LOWER[i][0] > 0.0 { hi } else { lo }, y0 + if LOWER[i][1] > 0.0 { hi } else { lo })
        } else {
            let (lo, hi) = (MARGIN + GAP, k - MARGIN);
            (x0 + if UPPER[i][0] > 0.0 { hi } else { lo }, y0 + if UPPER[i][1] > 0.0 { hi } else { lo })
        }
    }

    /// Does texel (x, y) of the cell belong to triangle half `half` (0 = lower)?
    fn owns(&self, x: usize, y: usize, half: usize, last_alone: bool) -> bool {
        let lower = x + y + 1 < self.cell;
        last_alone || lower == (half == 0)
    }
}

/// Depth of the mesh seen from a photo, at reduced size (for occlusion tests).
pub(crate) struct DepthMap {
    w: usize,
    h: usize,
    scale: f32,
    depth: Vec<f32>,
}

impl DepthMap {
    pub(crate) fn render(mesh: &Mesh, f: &Frame) -> Self {
        let scale = (DEPTH_WIDTH as f32 / f.w.max(1) as f32).min(1.0);
        let w = ((f.w as f32 * scale).ceil() as usize).max(1);
        let h = ((f.h as f32 * scale).ceil() as usize).max(1);
        let mut depth = vec![f32::INFINITY; w * h];
        let projected: Vec<Option<(f32, f32, f32)>> = mesh.position.iter().map(|&p| f.project(p, scale)).collect();
        for t in mesh.index.chunks_exact(3) {
            let (Some(a), Some(b), Some(c)) = (projected[t[0] as usize], projected[t[1] as usize], projected[t[2] as usize]) else {
                continue;
            };
            let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
            if area.abs() < 1e-9 {
                continue;
            }
            let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as isize;
            let x1 = a.0.max(b.0).max(c.0).ceil().min(w as f32 - 1.0) as isize;
            let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as isize;
            let y1 = a.1.max(b.1).max(c.1).ceil().min(h as f32 - 1.0) as isize;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((b.0 - px) * (c.1 - py) - (c.0 - px) * (b.1 - py)) / area;
                    let w1 = ((c.0 - px) * (a.1 - py) - (a.0 - px) * (c.1 - py)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                    let d = &mut depth[y as usize * w + x as usize];
                    if z < *d {
                        *d = z;
                    }
                }
            }
        }
        Self { w, h, scale, depth }
    }

    /// Is a surface point at (u, v) (photo pixels) and depth z the first thing the photo sees?
    pub(crate) fn visible(&self, u: f32, v: f32, z: f32, tolerance: f32) -> bool {
        let (x, y) = ((u * self.scale) as isize, (v * self.scale) as isize);
        if x < 0 || y < 0 || x >= self.w as isize || y >= self.h as isize {
            return false;
        }
        // The nearest of the 3×3 neighbourhood: edges of the object stay conservative.
        let mut nearest = f32::INFINITY;
        for yy in (y - 1).max(0)..=(y + 1).min(self.h as isize - 1) {
            for xx in (x - 1).max(0)..=(x + 1).min(self.w as isize - 1) {
                nearest = nearest.min(self.depth[yy as usize * self.w + xx as usize]);
            }
        }
        z <= nearest + tolerance
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    mesh: &Mesh,
    frames: &[&Frame],
    shifts: &[[f32; 2]],
    gains: &[[f32; 3]],
    masks: &[Option<&PhoneMask>],
    scan_dir: &Path,
    max_atlas: usize,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Result<TexturedMesh> {
    let tris = mesh.index.len() / 3;
    let layout = Layout::new(tris, max_atlas);
    let tolerance = {
        // ~1 % of the object size: absorbs the mesh's own approximation.
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &mesh.position {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        ((hi - lo).max_element() * 0.01).clamp(0.001, 0.01)
    };
    let face: Vec<(Vec3, Vec3)> = mesh
        .index
        .chunks_exact(3)
        .map(|t| {
            let (a, b, c) = (mesh.position[t[0] as usize], mesh.position[t[1] as usize], mesh.position[t[2] as usize]);
            ((a + b + c) / 3.0, (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Y))
        })
        .collect();
    let shift_of = |vi: usize| shifts.get(vi).copied().unwrap_or([0.0; 2]);
    let mask_of = |vi: usize| masks.get(vi).copied().flatten();

    // Score of photo vi for triangle t: 6 ln(facing) when it really shows the triangle's centre
    // (in front, inside the photo, not hidden, inside its cut-out).
    let score = |vi: usize, f: &Frame, dm: &DepthMap, t: usize| -> Option<f32> {
        let (centroid, normal) = face[t];
        let facing = normal.dot((f.eye() - centroid).try_normalize()?);
        if facing < MIN_FACING {
            return None;
        }
        let (u, v, z) = f.project(centroid, 1.0)?;
        let border = 0.02 * f.w as f32;
        if !(u >= border && v >= border && u <= f.w as f32 - border && v <= f.h as f32 - border) {
            return None;
        }
        if !dm.visible(u, v, z, tolerance) {
            return None;
        }
        if let Some(m) = mask_of(vi) {
            let s = shift_of(vi);
            if m.at_content(u + s[0], v + s[1]).is_none_or(|a| a < MIN_ALPHA) {
                return None;
            }
        }
        Some(6.0 * facing.ln())
    };

    // Pass 1: best score of every triangle, then the sum of the soft weights (to normalise).
    progress(0.0, "Choix des meilleures photos");
    let depth_maps: Vec<DepthMap> = frames.par_iter().map(|f| DepthMap::render(mesh, f)).collect();
    let mut best = vec![f32::NEG_INFINITY; tris];
    for (vi, f) in frames.iter().enumerate() {
        progress(0.15 * vi as f32 / frames.len().max(1) as f32, "Choix des meilleures photos");
        let dm = &depth_maps[vi];
        best.par_iter_mut().enumerate().for_each(|(t, b)| {
            if let Some(s) = score(vi, f, dm, t) {
                *b = b.max(s);
            }
        });
    }
    let mut total = vec![0f32; tris];
    for (vi, f) in frames.iter().enumerate() {
        progress(0.15 + 0.15 * vi as f32 / frames.len().max(1) as f32, "Choix des meilleures photos");
        let dm = &depth_maps[vi];
        total.par_iter_mut().enumerate().for_each(|(t, sum)| {
            if let Some(s) = score(vi, f, dm, t) {
                let w = (SHARPNESS * (s - best[t])).exp();
                if w >= MIN_WEIGHT {
                    *sum += w;
                }
            }
        });
    }
    // Normalised weight of photo vi for triangle t (0: not used).
    let weight_of = |vi: usize, f: &Frame, dm: &DepthMap, t: usize| -> f32 {
        if !(total[t] > 0.0) {
            return 0.0;
        }
        match score(vi, f, dm, t) {
            Some(s) => {
                let w = (SHARPNESS * (s - best[t])).exp();
                if w >= MIN_WEIGHT { w / total[t] } else { 0.0 }
            }
            None => 0.0,
        }
    };

    // Pass 2: fill the texels, one photo at a time (only one full-size photo in memory).
    let atlas = layout.atlas;
    // u16 fixed point (colour × 256 × weight, weight × 65535): half the memory of f32, which
    // matters for 16K atlases (2 GB instead of 4).
    let mut acc = vec![0u16; atlas * atlas * 4];
    let cells = tris.div_ceil(2);
    for (vi, f) in frames.iter().enumerate() {
        progress(0.3 + 0.65 * vi as f32 / frames.len().max(1) as f32, "Texture depuis les photos");
        let dm = &depth_maps[vi];
        let weights: Vec<f32> = (0..tris).into_par_iter().map(|t| weight_of(vi, f, dm, t)).collect();
        if !weights.iter().any(|w| *w > 0.0) {
            continue;
        }
        let gain = gains.get(vi).copied().unwrap_or([1.0; 3]);
        let mask = mask_of(vi);
        let image = image::open(scan_dir.join(&f.file))
            .with_context(|| format!("Photo illisible : {}", f.file))?
            .into_rgb8();
        let (iw, ih) = (image.width() as f32, image.height() as f32);
        // Intrinsics are for the size written in transforms.json; follow the real image size.
        let sx = iw / f.w.max(1) as f32;
        let shift = shift_of(vi);
        let eye = f.eye();
        let rows: Vec<(usize, &mut [u16])> = acc.chunks_mut(atlas * 4 * layout.cell).enumerate().collect();
        rows.into_par_iter().for_each(|(row, strip)| {
            for col in 0..layout.per_row {
                let c = row * layout.per_row + col;
                if c >= cells {
                    break;
                }
                for half in 0..2 {
                    let t = c * 2 + half;
                    if t >= tris {
                        break;
                    }
                    let weight = weights[t];
                    if weight <= 0.0 {
                        continue;
                    }
                    let idx = &mesh.index[t * 3..t * 3 + 3];
                    let p = [mesh.position[idx[0] as usize], mesh.position[idx[1] as usize], mesh.position[idx[2] as usize]];
                    let n = [mesh.normal[idx[0] as usize], mesh.normal[idx[1] as usize], mesh.normal[idx[2] as usize]];
                    let corners = [layout.corner(t, 0), layout.corner(t, 1), layout.corner(t, 2)];
                    let area = (corners[1].0 - corners[0].0) * (corners[2].1 - corners[0].1)
                        - (corners[2].0 - corners[0].0) * (corners[1].1 - corners[0].1);
                    if area.abs() < 1e-6 {
                        continue;
                    }
                    let last_alone = half == 0 && t + 1 >= tris;
                    let x0 = col * layout.cell;
                    for y in 0..layout.cell {
                        for x in 0..layout.cell {
                            if !layout.owns(x, y, half, last_alone) {
                                continue;
                            }
                            let (px, py) = ((x0 + x) as f32 + 0.5, (row * layout.cell + y) as f32 + 0.5);
                            let b0 = ((corners[1].0 - px) * (corners[2].1 - py) - (corners[2].0 - px) * (corners[1].1 - py)) / area;
                            let b1 = ((corners[2].0 - px) * (corners[0].1 - py) - (corners[0].0 - px) * (corners[2].1 - py)) / area;
                            let b2 = 1.0 - b0 - b1;
                            let q = p[0] * b0 + p[1] * b1 + p[2] * b2;
                            let normal = (n[0] * b0 + n[1] * b1 + n[2] * b2).try_normalize().unwrap_or(Vec3::Y);
                            let to_eye = (eye - q).try_normalize().unwrap_or(Vec3::Y);
                            if normal.dot(to_eye) < MIN_FACING * 0.5 {
                                continue;
                            }
                            let Some((u, v, z)) = f.project(q, 1.0) else { continue };
                            if !dm.visible(u, v, z, tolerance) {
                                continue;
                            }
                            let (cu, cv) = (u + shift[0], v + shift[1]);
                            if let Some(m) = mask
                                && m.at_content(cu, cv).is_none_or(|a| a < MIN_ALPHA)
                            {
                                continue;
                            }
                            let (u, v) = (cu * sx, cv * sx);
                            if u < 0.5 || v < 0.5 || u > iw - 1.5 || v > ih - 1.5 {
                                continue;
                            }
                            let mut rgb = sample(&image, u - 0.5, v - 0.5);
                            for c in 0..3 {
                                rgb[c] = (rgb[c] * gain[c]).min(255.0);
                            }
                            let o = (y * atlas + x0 + x) * 4;
                            for c in 0..3 {
                                let add = (weight * rgb[c] * 256.0).round().clamp(0.0, 65535.0) as u16;
                                strip[o + c] = strip[o + c].saturating_add(add);
                            }
                            let add = (weight * 65535.0).round().clamp(0.0, 65535.0) as u16;
                            strip[o + 3] = strip[o + 3].saturating_add(add);
                        }
                    }
                }
            }
        });
    }

    progress(0.95, "Finitions de la texture");
    Ok(finish(mesh, &layout, &acc))
}

fn sample(image: &image::RgbImage, x: f32, y: f32) -> [f32; 3] {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (x0, y0) = (x.floor().max(0.0) as usize, y.floor().max(0.0) as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let raw = image.as_raw();
    let px = |xx: usize, yy: usize, c: usize| raw[(yy * w + xx) * 3 + c] as f32;
    let mut out = [0f32; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let top = px(x0, y0, c) * (1.0 - fx) + px(x1, y0, c) * fx;
        let bottom = px(x0, y1, c) * (1.0 - fx) + px(x1, y1, c) * fx;
        *o = top * (1.0 - fy) + bottom * fy;
    }
    out
}

/// Normalises the atlas, fills texels and triangles no photo saw, and splits the vertices
/// (each triangle has its own texture patch).
fn finish(mesh: &Mesh, layout: &Layout, acc: &[u16]) -> TexturedMesh {
    // Colour of an accumulated texel, if any photo reached it.
    let colour = |px: usize| -> Option<[f32; 3]> {
        let a = &acc[px * 4..px * 4 + 4];
        if a[3] < 64 {
            return None;
        }
        let w = a[3] as f32 / 65535.0;
        Some([a[0] as f32 / 256.0 / w, a[1] as f32 / 256.0 / w, a[2] as f32 / 256.0 / w])
    };
    let tris = mesh.index.len() / 3;
    let atlas = layout.atlas;
    let texels = |t: usize| {
        let c = t / 2;
        let (x0, y0) = ((c % layout.per_row) * layout.cell, (c / layout.per_row) * layout.cell);
        let last_alone = t % 2 == 0 && t + 1 >= tris;
        (0..layout.cell * layout.cell).filter_map(move |n| {
            let (x, y) = (n % layout.cell, n / layout.cell);
            layout.owns(x, y, t % 2, last_alone).then_some((y0 + y) * atlas + x0 + x)
        })
    };
    // Mean colour per triangle.
    let mut mean: Vec<Option<[f32; 3]>> = (0..tris)
        .into_par_iter()
        .map(|t| {
            let mut s = [0f32; 4];
            for px in texels(t) {
                if let Some(c) = colour(px) {
                    for k in 0..3 {
                        s[k] += c[k];
                    }
                    s[3] += 1.0;
                }
            }
            (s[3] > 0.0).then(|| [s[0] / s[3], s[1] / s[3], s[2] / s[3]])
        })
        .collect();
    // Unseen triangles (underside, deep folds) borrow from their neighbours.
    let mut by_vertex: Vec<Vec<u32>> = vec![Vec::new(); mesh.position.len()];
    for t in 0..tris {
        for k in 0..3 {
            by_vertex[mesh.index[t * 3 + k] as usize].push(t as u32);
        }
    }
    for _ in 0..64 {
        let mut changed = false;
        let snapshot = mean.clone();
        for t in 0..tris {
            if snapshot[t].is_some() {
                continue;
            }
            let mut s = [0f32; 3];
            let mut n = 0.0;
            for k in 0..3 {
                for &o in &by_vertex[mesh.index[t * 3 + k] as usize] {
                    if let Some(c) = snapshot[o as usize] {
                        for ch in 0..3 {
                            s[ch] += c[ch];
                        }
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                mean[t] = Some([s[0] / n, s[1] / n, s[2] / n]);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut rgb = vec![128u8; atlas * atlas * 3];
    let to_u8 = |v: f32| (v + 0.5).clamp(0.0, 255.0) as u8;
    for t in 0..tris {
        let m = mean[t].unwrap_or([128.0; 3]);
        for px in texels(t) {
            let c = colour(px).unwrap_or(m);
            for k in 0..3 {
                rgb[px * 3 + k] = to_u8(c[k]);
            }
        }
    }
    let mut out = TexturedMesh {
        position: Vec::with_capacity(tris * 3),
        normal: Vec::with_capacity(tris * 3),
        uv: Vec::with_capacity(tris * 3),
        atlas_size: atlas,
        atlas: rgb,
    };
    for t in 0..tris {
        for k in 0..3 {
            let v = mesh.index[t * 3 + k] as usize;
            out.position.push(mesh.position[v]);
            out.normal.push(mesh.normal[v]);
            let (x, y) = layout.corner(t, k);
            out.uv.push([x / atlas as f32, y / atlas as f32]);
        }
    }
    out
}
