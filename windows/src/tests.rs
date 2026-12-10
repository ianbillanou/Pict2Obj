//! Checks that run without a graphics card (CI on Linux): geometry, mesh, files.

use crate::mesh::{self, MeshOptions};
use crate::scan::{Frame, ObjectBox, Plane, Scan};
use crate::splat::{Gaussian, SplatPly};
use glam::{Mat3, Mat4, Vec3};
use std::path::PathBuf;

fn test_box() -> ObjectBox {
    ObjectBox { base: Vec3::new(0.1, -0.3, 0.2), width: 0.12, depth: 0.10, height: 0.12, yaw: 0.6, dome: false }
}

/// Camera looking at `target` from `eye` (OpenGL axes).
fn camera(eye: Vec3, target: Vec3) -> Frame {
    let back = (eye - target).normalize(); // camera +Z (it looks along -Z)
    let right = Vec3::Y.cross(back).normalize();
    let up = back.cross(right);
    let c2w = Mat4::from_cols(right.extend(0.0), up.extend(0.0), back.extend(0.0), eye.extend(1.0));
    let w2c = c2w.inverse();
    Frame { file: String::new(), c2w, w2c, fx: 1500.0, fy: 1500.0, cx: 1000.0, cy: 560.0, w: 2000, h: 1120, pose_source: "sheet".into() }
}

/// A ball of radius `r` standing on the support at the box base, as a shell of small gaussians,
/// with the support itself as a flat layer of gaussians.
fn ball_scene(b: &ObjectBox, r: f32) -> (Vec<Gaussian>, Vec3) {
    let center = b.base + Vec3::Y * (r + 0.004);
    let mut g = Vec::new();
    let n = 160;
    for a in 0..n {
        for e in 1..n / 2 {
            let (phi, theta) = (a as f32 / n as f32 * std::f32::consts::TAU, e as f32 / (n / 2) as f32 * std::f32::consts::PI);
            let d = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
            // Flat disc tangent to the sphere, like a trained splat's surface gaussians.
            let t1 = d.any_orthonormal_vector();
            let rot = Mat3::from_cols(t1, d, d.cross(t1));
            g.push(Gaussian { mean: center + d * r, opacity: 0.95, scale: Vec3::new(0.0015, 0.0003, 0.0015), rot });
        }
    }
    for x in -40..=40 {
        for z in -40..=40 {
            let p = b.base + Vec3::new(x as f32 * 0.003, 0.0, z as f32 * 0.003);
            g.push(Gaussian { mean: p, opacity: 0.95, scale: Vec3::new(0.002, 0.0003, 0.002), rot: Mat3::IDENTITY });
        }
    }
    // A floating speck that must be removed.
    g.push(Gaussian { mean: center + Vec3::new(0.05, 0.04, 0.0), opacity: 0.9, scale: Vec3::splat(0.001), rot: Mat3::IDENTITY });
    (g, center)
}

fn ball_scan(b: ObjectBox) -> Scan {
    let target = b.center();
    let mut frames = Vec::new();
    for ring in [0.35f32, 0.8] {
        for k in 0..16 {
            let az = k as f32 / 16.0 * std::f32::consts::TAU;
            let eye = target + Vec3::new(ring.cos() * az.cos(), ring.sin(), ring.cos() * az.sin()) * 0.35;
            frames.push(camera(eye, target));
        }
    }
    Scan {
        dir: PathBuf::new(),
        masks: Vec::new(),
        frames,
        object_box: b,
        plane: Plane { point: b.base, normal: Vec3::Y },
        sheet_used: true,
        skipped_frames: 0,
    }
}

#[test]
fn grid_round_trip() {
    let g = mesh::Grid::new(test_box(), 0.15, 128);
    for p in [Vec3::new(0.1, -0.25, 0.2), Vec3::new(0.13, -0.2, 0.17)] {
        let v = g.voxel(p);
        let back = g.world(v.x, v.y, v.z);
        assert!((back - p).length() < 1e-5, "{p:?} → {back:?}");
    }
}

#[test]
fn box_local_axes_match_the_phone() {
    let b = test_box();
    let l = Vec3::new(0.03, 0.02, -0.01);
    assert!((b.to_local(b.to_world(l)) - l).length() < 1e-6);
    assert!(b.contains(b.to_world(Vec3::new(0.06, 0.05, 0.05)), 0.0));
    assert!(!b.contains(b.to_world(Vec3::new(0.2, 0.05, 0.0)), 0.0));
}

#[test]
fn ball_becomes_a_closed_mesh_without_table_or_specks() {
    let b = test_box();
    let r = 0.04;
    let scan = ball_scan(b);
    let (gaussians, center) = ball_scene(&b, r);
    let options = MeshOptions { resolution: 128, target_triangles: 20_000, cut_above_plane: 0.002 };
    let (m, solid) = mesh::build(&scan, Some(&gaussians), &options, &|_, _| {}).expect("mesh");
    assert!(m.index.len() / 3 <= 20_000 + 100, "{} triangles", m.index.len() / 3);
    // Every vertex near the sphere (or on the flat cut at the bottom), none on the table.
    let mut worst = 0f32;
    for p in &m.position {
        let d = (*p - center).length();
        let on_cut = p.y - b.base.y < 0.012;
        if !on_cut {
            worst = worst.max((d - r).abs());
        }
        assert!(p.y > b.base.y + 0.001, "vertex on the table: {p:?}");
    }
    let signed: Vec<f32> = m.position.iter().filter(|p| p.y - b.base.y >= 0.012).map(|p| (*p - center).length() - r).collect();
    let mean = signed.iter().sum::<f32>() / signed.len().max(1) as f32;
    eprintln!("mesh vs sphere: mean {mean} m, worst {worst} m");
    assert!(worst < 0.0015, "surface off by {worst} m");
    assert!(mean.abs() < 0.0005, "surface shifted by {mean} m on average");
    // Closed: every edge shared by exactly two triangles.
    let mut edges = std::collections::HashMap::new();
    for t in m.index.chunks_exact(3) {
        for e in 0..3 {
            let (a, c) = (t[e].min(t[(e + 1) % 3]), t[e].max(t[(e + 1) % 3]));
            *edges.entry((a, c)).or_insert(0) += 1;
        }
    }
    let open = edges.values().filter(|&&n| n != 2).count();
    assert!(open * 100 < edges.len(), "{open} open edges of {}", edges.len());
    // Splat cleaning keeps the ball, drops the far table and the speck is not part of the solid.
    assert!(solid.is_near(center + Vec3::X * r));
    assert!(!solid.is_near(b.base + Vec3::new(0.11, 0.0, 0.0)));
}

#[test]
fn ply_round_trip_and_subset() {
    let props: Vec<String> = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut data = Vec::new();
    for i in 0..10 {
        data.extend_from_slice(&[i as f32, 0.0, 0.0, -5.0, -5.0, -5.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.5]);
    }
    let ply = SplatPly { props, comments: vec!["test".into()], data };
    let dir = std::env::temp_dir().join(format!("p2o-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.ply");
    ply.write(&path).unwrap();
    let back = SplatPly::read(&path).unwrap();
    assert_eq!(back.len(), 10);
    let g = back.gaussians().unwrap();
    assert!((g[3].mean.x - 3.0).abs() < 1e-6);
    assert!((g[0].opacity - 0.880797).abs() < 1e-4);
    let sub = back.subset(|i| i % 2 == 0);
    assert_eq!(sub.len(), 5);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn durations_and_dates() {
    assert_eq!(crate::pipeline::duration(59.4), "59 s");
    assert_eq!(crate::pipeline::duration(61.0), "1 min 01 s");
    assert_eq!(crate::pipeline::duration(3725.0), "1 h 02 min");
    assert_eq!(crate::pipeline::duration(f32::NAN), "0 s");
}

#[test]
fn phone_mask_mapping() {
    let mut alpha = vec![0u8; 16 * 16];
    alpha[5 * 16 + 10] = 255;
    let m = crate::scan::PhoneMask {
        frame: 0,
        photo_to_view: [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        pose_correction: [1.0, -1.0],
        size: 16,
        alpha,
    };
    assert_eq!(m.at(19.5, 11.5), Some(255)); // (20.5, 10.5) / 2 = (10.25, 5.25)
    assert_eq!(m.at(100.0, 3.0), None);
    assert_eq!(m.at(f32::NAN, 3.0), None);
}
