//! Gaussian Splatting .ply files as Brush writes them (binary little-endian, float properties).

use anyhow::{Context, Result, bail};
use glam::{Mat3, Quat, Vec3};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

pub struct SplatPly {
    pub props: Vec<String>,
    pub comments: Vec<String>,
    pub data: Vec<f32>,
}

/// One gaussian in world space, as needed to build the occupancy field.
pub struct Gaussian {
    pub mean: Vec3,
    pub opacity: f32,
    pub scale: Vec3,
    pub rot: Mat3,
}

impl SplatPly {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("Lecture de {}", path.display()))?;
        let marker = b"end_header\n";
        let end = bytes.windows(marker.len()).position(|w| w == marker).context("En-tête PLY invalide")?;
        let header = std::str::from_utf8(&bytes[..end]).context("En-tête PLY invalide")?;
        let mut count = 0usize;
        let mut props = Vec::new();
        let mut comments = Vec::new();
        let mut in_vertex = false;
        for line in header.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.as_slice() {
                ["format", fmt, ..] if *fmt != "binary_little_endian" => bail!("PLY {fmt} non pris en charge"),
                ["comment", ..] => comments.push(line["comment".len()..].trim().to_owned()),
                ["element", kind, n] => {
                    in_vertex = *kind == "vertex";
                    if in_vertex {
                        count = n.parse().context("PLY : nombre de points invalide")?;
                    } else if n.parse::<usize>().unwrap_or(0) > 0 {
                        bail!("PLY : élément {kind} non pris en charge");
                    }
                }
                ["property", ty, name] if in_vertex => {
                    if *ty != "float" && *ty != "float32" {
                        bail!("PLY : propriété {name} de type {ty} non prise en charge");
                    }
                    props.push((*name).to_owned());
                }
                _ => {}
            }
        }
        if props.is_empty() {
            bail!("PLY sans propriétés");
        }
        let body = &bytes[end + marker.len()..];
        let need = count * props.len() * 4;
        if body.len() < need {
            bail!("PLY tronqué");
        }
        let data = body[..need].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let ply = Self { props, comments, data };
        for p in ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"] {
            ply.index(p)?;
        }
        Ok(ply)
    }

    pub fn stride(&self) -> usize {
        self.props.len()
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.stride()
    }

    pub fn index(&self, name: &str) -> Result<usize> {
        self.props.iter().position(|p| p == name).with_context(|| format!("PLY sans propriété {name}"))
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let s = self.stride();
        &self.data[i * s..(i + 1) * s]
    }

    pub fn gaussians(&self) -> Result<Vec<Gaussian>> {
        let ix = |n: &str| self.index(n);
        let (x, y, z, op) = (ix("x")?, ix("y")?, ix("z")?, ix("opacity")?);
        let sc = [ix("scale_0")?, ix("scale_1")?, ix("scale_2")?];
        let ro = [ix("rot_0")?, ix("rot_1")?, ix("rot_2")?, ix("rot_3")?];
        Ok((0..self.len())
            .map(|i| {
                let r = self.row(i);
                let q = Quat::from_xyzw(r[ro[1]], r[ro[2]], r[ro[3]], r[ro[0]]);
                let q = if q.length_squared() > 1e-12 && q.is_finite() { q.normalize() } else { Quat::IDENTITY };
                Gaussian {
                    mean: Vec3::new(r[x], r[y], r[z]),
                    opacity: 1.0 / (1.0 + (-r[op]).exp()),
                    scale: Vec3::new(r[sc[0]].exp(), r[sc[1]].exp(), r[sc[2]].exp()),
                    rot: Mat3::from_quat(q),
                }
            })
            .collect())
    }

    /// Keeps the gaussians for which `keep(i)` is true.
    pub fn retain(&mut self, keep: impl Fn(usize) -> bool) {
        let s = self.stride();
        let mut out = Vec::with_capacity(self.data.len());
        for i in 0..self.len() {
            if keep(i) {
                out.extend_from_slice(&self.data[i * s..(i + 1) * s]);
            }
        }
        self.data = out;
    }

    /// New file with the gaussians for which `keep(i)` is true.
    pub fn subset(&self, keep: impl Fn(usize) -> bool) -> Self {
        let s = self.stride();
        let mut data = Vec::new();
        for i in 0..self.len() {
            if keep(i) {
                data.extend_from_slice(&self.data[i * s..(i + 1) * s]);
            }
        }
        Self { props: self.props.clone(), comments: self.comments.clone(), data }
    }

    pub fn translate(&mut self, offset: Vec3) -> Result<()> {
        let (x, y, z) = (self.index("x")?, self.index("y")?, self.index("z")?);
        let s = self.stride();
        for row in self.data.chunks_exact_mut(s) {
            row[x] += offset.x;
            row[y] += offset.y;
            row[z] += offset.z;
        }
        Ok(())
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut w = BufWriter::new(fs::File::create(path).with_context(|| format!("Écriture de {}", path.display()))?);
        writeln!(w, "ply\nformat binary_little_endian 1.0")?;
        for c in &self.comments {
            writeln!(w, "comment {c}")?;
        }
        writeln!(w, "element vertex {}", self.len())?;
        for p in &self.props {
            writeln!(w, "property float {p}")?;
        }
        writeln!(w, "end_header")?;
        for v in &self.data {
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()?;
        Ok(())
    }
}
