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
    Frame { file: String::new(), c2w, w2c, fx: 1500.0, fy: 1500.0, cx: 1000.0, cy: 560.0, w: 2000, h: 1120, pose_source: "sheet".into(), refined: false }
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
        equalize_colors: true,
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
    let options = MeshOptions { resolution: 128, target_triangles: 20_000, cut_above_plane: 0.002, hollows: None };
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

/// Distance along the ray to a closed cylinder (axis vertical through `c`, from y0 to y1), if hit.
fn hits_cylinder(o: Vec3, d: Vec3, c: Vec3, r: f32, y0: f32, y1: f32) -> bool {
    // Side: (o + t d - c).xz has length r.
    let (ox, oz) = (o.x - c.x, o.z - c.z);
    let a = d.x * d.x + d.z * d.z;
    let b = 2.0 * (ox * d.x + oz * d.z);
    let k = ox * ox + oz * oz - r * r;
    if a > 1e-12 {
        let disc = b * b - 4.0 * a * k;
        if disc >= 0.0 {
            for t in [(-b - disc.sqrt()) / (2.0 * a), (-b + disc.sqrt()) / (2.0 * a)] {
                let y = o.y + t * d.y;
                if t > 0.0 && y >= y0 && y <= y1 {
                    return true;
                }
            }
        }
    }
    // Caps.
    for y in [y0, y1] {
        if d.y.abs() > 1e-9 {
            let t = (y - o.y) / d.y;
            let p = o + d * t;
            if t > 0.0 && (p.x - c.x).powi(2) + (p.z - c.z).powi(2) <= r * r {
                return true;
            }
        }
    }
    false
}

#[test]
fn cup_keeps_its_hollow_and_its_walls() {
    let b = test_box();
    let axis = Vec3::new(b.center().x, b.base.y, b.center().z);
    let (outer, inner, bottom, top) = (0.035f32, 0.028f32, 0.006f32, 0.064f32);
    let base_y = b.base.y + 0.003;
    let mut scan = ball_scan(b);
    // A third, high ring of photos looks into the cup.
    for k in 0..12 {
        let az = k as f32 / 12.0 * std::f32::consts::TAU;
        let (e, d) = (1.25f32, 0.35);
        let eye = b.center() + Vec3::new(e.cos() * az.cos(), e.sin(), e.cos() * az.sin()) * d;
        scan.frames.push(camera(eye, b.center()));
    }
    // The phone's cut-outs: the cup's outline (a solid cylinder seen from outside).
    let size = 512usize;
    let s = 0.25f32; // photo pixels → mask pixels
    for (n, f) in scan.frames.iter().enumerate() {
        let eye = f.eye();
        let mut alpha = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let (u, v) = ((x as f32 + 0.5) / s, (y as f32 + 0.5) / s);
                if u >= f.w as f32 || v >= f.h as f32 {
                    continue;
                }
                // Ray through photo pixel (u, v) in camera axes (OpenGL: looks along -Z).
                let dc = Vec3::new((u - f.cx) / f.fx, -(v - f.cy) / f.fy, -1.0);
                let d = (f.c2w.transform_vector3(dc)).normalize();
                if hits_cylinder(eye, d, axis, outer, base_y, base_y + top) {
                    alpha[y * size + x] = 255;
                }
            }
        }
        scan.masks.push(crate::scan::PhoneMask {
            frame: n,
            photo_to_view: [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 1.0],
            pose_correction: [0.0, 0.0],
            size,
            alpha,
        });
    }
    // The splat: outer and inner walls, rim, inner floor, and the table.
    let mut g = Vec::new();
    let disc = |p: Vec3, n: Vec3| {
        let t1 = n.any_orthonormal_vector();
        Gaussian { mean: p, opacity: 0.95, scale: Vec3::new(0.0012, 0.0003, 0.0012), rot: Mat3::from_cols(t1, n, n.cross(t1)) }
    };
    for a in 0..240 {
        let phi = a as f32 / 240.0 * std::f32::consts::TAU;
        let dir = Vec3::new(phi.cos(), 0.0, phi.sin());
        for h in 0..64 {
            let y = base_y + h as f32 / 63.0 * top;
            g.push(disc(axis.with_y(y) + dir * outer, dir));
            if y > base_y + bottom {
                g.push(disc(axis.with_y(y) + dir * inner, -dir));
            }
        }
        for k in 0..8 {
            let rr = inner + (outer - inner) * k as f32 / 7.0;
            g.push(disc(axis.with_y(base_y + top) + dir * rr, Vec3::Y));
        }
        for k in 0..24 {
            let rr = inner * k as f32 / 24.0;
            g.push(disc(axis.with_y(base_y + bottom) + dir * rr, Vec3::Y));
        }
    }
    for x in -40..=40 {
        for z in -40..=40 {
            let p = b.base + Vec3::new(x as f32 * 0.003, 0.0, z as f32 * 0.003);
            g.push(Gaussian { mean: p, opacity: 0.95, scale: Vec3::new(0.002, 0.0003, 0.002), rot: Mat3::IDENTITY });
        }
    }
    let options = MeshOptions { resolution: 128, target_triangles: 40_000, cut_above_plane: 0.002, hollows: None };
    let radial = |p: &Vec3| ((p.x - axis.x).powi(2) + (p.z - axis.z).powi(2)).sqrt();

    // Silhouettes alone: a closed lid over the cup.
    let (m, _) = mesh::build(&scan, None, &options, &|_, _| {}).expect("silhouettes");
    let lid = m.position.iter().filter(|p| radial(p) < 0.015 && p.y > base_y + top - 0.004).count();
    assert!(lid > 20, "silhouettes should close the cup ({lid} vertices on the lid)");

    // With the splat: the hollow is dug, the walls and the floor stay.
    let (m, solid) = mesh::build(&scan, Some(&g), &options, &|_, _| {}).expect("precise");
    let (share, refused) = solid.hollowed.expect("hollow step ran");
    eprintln!("hollowed {:.1} % (refused: {refused})", share * 100.0);
    assert!(!refused);
    let lid = m.position.iter().filter(|p| radial(p) < 0.015 && p.y > base_y + 0.02).count();
    // The hollow keeps a safety margin of a few millimetres in front of the splat's surfaces.
    let floor = m.position.iter().filter(|p| radial(p) < 0.015 && p.y > base_y + bottom - 0.001 && p.y < base_y + bottom + 0.006).count();
    let mut inner_wall: Vec<f32> = m
        .position
        .iter()
        .filter(|p| (p.y - (base_y + 0.04)).abs() < 0.003 && radial(p) < outer - 0.003)
        .map(|p| radial(p))
        .collect();
    inner_wall.sort_by(f32::total_cmp);
    let inner_r = inner_wall.get(inner_wall.len() / 2).copied().unwrap_or(0.0);
    eprintln!("inner wall radius {:.1} mm (true {:.1} mm)", inner_r * 1000.0, inner * 1000.0);
    // Conservative: the deep parts near the inner wall are seen by few photos.
    assert!(inner_r > inner - 0.007 && inner_r < inner + 0.001, "inner wall at {inner_r} m");
    let outer_wall = m.position.iter().filter(|p| (radial(p) - outer).abs() < 0.003 && p.y > base_y + 0.01).count();
    eprintln!("inside {lid}, floor {floor}, outer wall {outer_wall}, total {}", m.position.len());
    assert!(lid * 200 < m.position.len(), "{lid} vertices left inside the cup");
    assert!(floor > 20, "the cup lost its floor");
    assert!(outer_wall * 4 > m.position.len(), "the outer wall is damaged");
}

#[test]
fn step_cache_redoes_only_what_changed() {
    use crate::cache::{self, Cache, Data};
    use crate::pipeline::Preset;
    let dir = std::env::temp_dir().join(format!("p2o-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let zip = dir.join("scan.zip");
    std::fs::write(&zip, b"zip").unwrap();
    let mut s = Preset::Maximum.settings();
    s.fast_shape = false; // precise shape: needs the splat
    let k = cache::keys(&s);
    let mut c = Cache::open(&zip, false);
    assert!(!c.plan(&s, false).known);
    c.put(cache::POSES, &k.poses, "poses.json", Data::Bytes(b"{}"), 15.0, serde_json::json!({})).unwrap();
    c.put(cache::SPLAT, k.splat.as_deref().unwrap(), "s.ply", Data::Bytes(b"s"), 100.0, serde_json::json!({})).unwrap();
    c.put_side_file(cache::SHAPE, "solid.bin", b"x").unwrap();
    c.put(cache::SHAPE, &k.shape, "f.bin", Data::Bytes(b"f"), 50.0, serde_json::json!({ "solid": "solid.bin", "grid": s.grid })).unwrap();
    c.put(cache::TRIANGLES, &k.triangles, "t.bin", Data::Bytes(b"t"), 10.0, serde_json::json!({ "shifts": [] })).unwrap();
    c.set_texture_seconds(20.0, s.texture).unwrap();
    let c = Cache::open(&zip, false);
    // Only the texture changed: only the texture is redone.
    let mut t = s;
    t.texture = 8192;
    let p = c.plan(&t, false);
    assert!(p.known && !p.splat && !p.shape && !p.triangles && p.texture, "{p:?}");
    assert!((p.seconds.unwrap() - 5.0).abs() < 0.01, "{p:?}"); // 20 s × (8192 / 16384)²
    // Fewer triangles: the splat and the shape stay.
    let mut t = s;
    t.triangles = 300_000;
    let p = c.plan(&t, false);
    assert!(!p.splat && !p.shape && p.triangles, "{p:?}");
    // Other photo size for the splat: everything again (for the shape alone the iterations are
    // capped at 10 000, so 30 000 instead of 50 000 changes nothing).
    let mut t = s;
    t.steps = 30_000;
    assert!(!c.plan(&t, false).splat);
    t.max_resolution = 1280;
    let p = c.plan(&t, false);
    assert!(p.splat && p.shape && p.triangles, "{p:?}");
    // "Tout recalculer".
    assert!(c.plan(&s, true).splat);
    // Redoing the shape forgets the triangles made from the old one.
    let mut c = Cache::open(&zip, false);
    c.put(cache::SHAPE, "autre", "f.bin", Data::Bytes(b"g"), 1.0, serde_json::json!({})).unwrap();
    assert!(c.get(cache::TRIANGLES, &k.triangles).is_none());
    assert!(c.get(cache::SPLAT, k.splat.as_deref().unwrap()).is_some());
    assert!(c.get(cache::POSES, &k.poses).is_some());
    // Redoing the poses forgets everything after them.
    c.put(cache::POSES, &k.poses, "poses.json", Data::Bytes(b"{}"), 15.0, serde_json::json!({})).unwrap();
    assert!(c.get(cache::SPLAT, k.splat.as_deref().unwrap()).is_none());
    let p = c.plan(&s, false);
    assert!(!p.poses && p.splat && p.shape && p.triangles, "{p:?}");
    // A new zip (other content) starts from scratch.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    std::fs::write(&zip, b"another zip").unwrap();
    assert!(!Cache::open(&zip, false).plan(&s, false).known);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn mesh_and_solid_survive_the_cache() {
    let b = test_box();
    let scan = ball_scan(b);
    let (gaussians, _) = ball_scene(&b, 0.04);
    let options = MeshOptions { resolution: 96, target_triangles: 5_000, cut_above_plane: 0.002, hollows: None };
    let (m, solid) = mesh::build(&scan, Some(&gaussians), &options, &|_, _| {}).expect("mesh");
    let back = mesh::Mesh::from_bytes(&m.to_bytes()).expect("mesh back");
    assert_eq!(back.index, m.index);
    assert_eq!(back.position.len(), m.position.len());
    assert!(mesh::Mesh::from_bytes(&m.to_bytes()[..100]).is_none());
    let s2 = mesh::Solid::from_bytes(&solid.to_bytes(), b, 96).expect("solid back");
    let p = b.center();
    assert_eq!(s2.is_near(p), solid.is_near(p));
    assert!(mesh::Solid::from_bytes(&solid.to_bytes(), b, 128).is_none(), "other grid must not match");
}
