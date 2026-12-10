//! Binary glTF writer: one mesh, one JPEG texture, unlit material (the photo colours already
//! contain the lighting). Same conventions as the phone's objet.glb.

use crate::texture::TexturedMesh;
use anyhow::{Result, bail};
use glam::Vec3;
use serde_json::json;
use std::fs;
use std::path::Path;

/// `origin` (world) becomes (0, 0, 0): the object stands on y = 0.
pub fn write(mesh: &TexturedMesh, origin: Vec3, jpeg: &[u8], path: &Path) -> Result<()> {
    let nv = mesh.position.len();
    if nv == 0 || jpeg.is_empty() {
        bail!("Objet 3D vide");
    }
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    let mut bin: Vec<u8> = Vec::with_capacity(nv * 32 + jpeg.len() + 8);
    for p in &mesh.position {
        let q = *p - origin;
        lo = lo.min(q);
        hi = hi.max(q);
        for v in [q.x, q.y, q.z] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let normals_at = bin.len();
    for n in &mesh.normal {
        for v in [n.x, n.y, n.z] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let uv_at = bin.len();
    for uv in &mesh.uv {
        for v in uv {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let image_at = bin.len();
    bin.extend_from_slice(jpeg);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let doc = json!({
        "asset": {"version": "2.0", "generator": "Pict2Obj PC"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "objet"}],
        "materials": [{
            "name": "photo",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.9},
            "extensions": {"KHR_materials_unlit": {}}
        }],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 3, "mimeType": "image/jpeg"}],
        "textures": [{"sampler": 0, "source": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "material": 0}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": normals_at, "target": 34962},
            {"buffer": 0, "byteOffset": normals_at, "byteLength": uv_at - normals_at, "target": 34962},
            {"buffer": 0, "byteOffset": uv_at, "byteLength": image_at - uv_at, "target": 34962},
            {"buffer": 0, "byteOffset": image_at, "byteLength": jpeg.len()}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3",
             "min": [lo.x, lo.y, lo.z], "max": [hi.x, hi.y, hi.z]},
            {"bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": nv, "type": "VEC2"}
        ]
    });
    let mut js = serde_json::to_vec(&doc)?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    if total > u32::MAX as usize {
        bail!("Objet 3D trop gros pour un fichier GLB (réduire la texture ou les triangles)");
    }
    let mut out = Vec::with_capacity(total);
    for v in [0x4654_6C67u32, 2, total as u32, js.len() as u32, 0x4E4F_534A] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&js);
    for v in [bin.len() as u32, 0x004E_4942] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&bin);
    fs::write(path, out)?;
    Ok(())
}
