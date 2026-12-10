//! SIFT key points (Lowe 2004, the patent has expired), written for the pose refinement: points
//! found again in several photos tie the photos together. Follows OpenCV's choices (3 scales per
//! octave, σ = 1.6, contrast 0.04, edge ratio 10, 4×4×8 descriptor), without the doubled first
//! octave: the photos are large enough.

/// One key point, in the pixels of the image given to `detect`.
#[derive(Clone)]
pub struct Feature {
    pub x: f32,
    pub y: f32,
    pub response: f32,
    pub desc: [u8; 128],
}

const LAYERS: usize = 3;
const SIGMA: f32 = 1.6;
const CONTRAST: f32 = 0.04;
const EDGE: f32 = 10.0;
const BORDER: usize = 5;

struct Img {
    w: usize,
    h: usize,
    p: Vec<f32>,
}

impl Img {
    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.p[y * self.w + x]
    }
}

/// Separable Gaussian blur, edges clamped.
fn blur(src: &Img, sigma: f32) -> Img {
    if sigma <= 0.01 {
        return Img { w: src.w, h: src.h, p: src.p.clone() };
    }
    let r = ((sigma * 3.0).ceil() as usize).max(1);
    let mut k: Vec<f32> = (0..=2 * r).map(|i| {
        let d = i as f32 - r as f32;
        (-d * d / (2.0 * sigma * sigma)).exp()
    }).collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let (w, h) = (src.w, src.h);
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        let row = &src.p[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let xx = (x + i).saturating_sub(r).min(w - 1);
                acc += kv * row[xx];
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for (i, kv) in k.iter().enumerate() {
            let yy = (y + i).saturating_sub(r).min(h - 1);
            let src_row = &tmp[yy * w..(yy + 1) * w];
            let dst = &mut out[y * w..(y + 1) * w];
            for x in 0..w {
                dst[x] += kv * src_row[x];
            }
        }
    }
    Img { w, h, p: out }
}

fn half(src: &Img) -> Img {
    let (w, h) = (src.w / 2, src.h / 2);
    let mut p = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            p[y * w + x] = src.at(2 * x, 2 * y);
        }
    }
    Img { w, h, p }
}

/// Key points of a grey image (values 0..1, row-major `w`×`h`), the `max` strongest.
pub fn detect(gray: &[f32], w: usize, h: usize, max: usize) -> Vec<Feature> {
    if w < 32 || h < 32 || gray.len() != w * h || max == 0 {
        return Vec::new();
    }
    let octaves = ((w.min(h) as f32).log2() as usize).saturating_sub(4).clamp(1, 6);
    // Per-layer blur increments (the camera image counts as already blurred by 0.5).
    let mut sig = [0f32; LAYERS + 3];
    sig[0] = (SIGMA * SIGMA - 0.25).max(0.01).sqrt();
    let k = 2f32.powf(1.0 / LAYERS as f32);
    for (i, s) in sig.iter_mut().enumerate().skip(1) {
        let prev = SIGMA * k.powi(i as i32 - 1);
        let total = prev * k;
        *s = (total * total - prev * prev).sqrt();
    }

    let mut out = Vec::new();
    let mut base = blur(&Img { w, h, p: gray.to_vec() }, sig[0]);
    for o in 0..octaves {
        if base.w < 2 * BORDER + 8 || base.h < 2 * BORDER + 8 {
            break;
        }
        let mut gauss = vec![base];
        for s in sig.iter().skip(1) {
            let next = blur(gauss.last().expect("non-empty"), *s);
            gauss.push(next);
        }
        let dog: Vec<Img> = gauss
            .windows(2)
            .map(|g| Img { w: g[0].w, h: g[0].h, p: g[1].p.iter().zip(&g[0].p).map(|(a, b)| a - b).collect() })
            .collect();
        find_extrema(&gauss, &dog, o, &mut out);
        base = half(&gauss[LAYERS]);
    }
    out.sort_by(|a, b| b.response.total_cmp(&a.response));
    out.truncate(max);
    out
}

fn find_extrema(gauss: &[Img], dog: &[Img], octave: usize, out: &mut Vec<Feature>) {
    let (w, h) = (dog[0].w, dog[0].h);
    let threshold = 0.5 * CONTRAST / LAYERS as f32;
    for layer in 1..=LAYERS {
        let (prev, cur, next) = (&dog[layer - 1], &dog[layer], &dog[layer + 1]);
        for y in BORDER..h - BORDER {
            for x in BORDER..w - BORDER {
                let v = cur.at(x, y);
                if v.abs() <= threshold {
                    continue;
                }
                let mut is_max = v > 0.0;
                let mut is_min = v < 0.0;
                'n: for img in [prev, cur, next] {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let u = img.at(x + dx - 1, y + dy - 1);
                            if std::ptr::eq(img, cur) && dx == 1 && dy == 1 {
                                continue;
                            }
                            if u >= v {
                                is_max = false;
                            }
                            if u <= v {
                                is_min = false;
                            }
                            if !is_max && !is_min {
                                break 'n;
                            }
                        }
                    }
                }
                if !(is_max || is_min) {
                    continue;
                }
                if let Some((fx, fy, fl, resp)) = refine(dog, x, y, layer) {
                    describe(gauss, octave, fx, fy, fl, resp, out);
                }
            }
        }
    }
}

/// Sub-pixel position (x, y, layer) and contrast, or None for weak or edge-like points.
fn refine(dog: &[Img], mut x: usize, mut y: usize, mut layer: usize) -> Option<(f32, f32, f32, f32)> {
    let (w, h) = (dog[0].w, dog[0].h);
    for _ in 0..5 {
        let (p, c, n) = (&dog[layer - 1], &dog[layer], &dog[layer + 1]);
        let v = c.at(x, y);
        let dx = 0.5 * (c.at(x + 1, y) - c.at(x - 1, y));
        let dy = 0.5 * (c.at(x, y + 1) - c.at(x, y - 1));
        let ds = 0.5 * (n.at(x, y) - p.at(x, y));
        let dxx = c.at(x + 1, y) + c.at(x - 1, y) - 2.0 * v;
        let dyy = c.at(x, y + 1) + c.at(x, y - 1) - 2.0 * v;
        let dss = n.at(x, y) + p.at(x, y) - 2.0 * v;
        let dxy = 0.25 * (c.at(x + 1, y + 1) - c.at(x - 1, y + 1) - c.at(x + 1, y - 1) + c.at(x - 1, y - 1));
        let dxs = 0.25 * (n.at(x + 1, y) - n.at(x - 1, y) - p.at(x + 1, y) + p.at(x - 1, y));
        let dys = 0.25 * (n.at(x, y + 1) - n.at(x, y - 1) - p.at(x, y + 1) + p.at(x, y - 1));
        let hm = glam::Mat3::from_cols_array(&[dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss]);
        if hm.determinant().abs() < 1e-12 {
            return None;
        }
        let off = -(hm.inverse() * glam::Vec3::new(dx, dy, ds));
        if !off.is_finite() {
            return None;
        }
        if off.x.abs() < 0.5 && off.y.abs() < 0.5 && off.z.abs() < 0.5 {
            let contrast = v + 0.5 * (dx * off.x + dy * off.y + ds * off.z);
            if contrast.abs() * (LAYERS as f32) < CONTRAST {
                return None;
            }
            let tr = dxx + dyy;
            let det = dxx * dyy - dxy * dxy;
            if det <= 0.0 || tr * tr * EDGE >= (EDGE + 1.0) * (EDGE + 1.0) * det {
                return None;
            }
            return Some((x as f32 + off.x, y as f32 + off.y, layer as f32 + off.z, contrast.abs()));
        }
        // Move to the neighbouring sample and try again.
        let nx = x as i64 + off.x.round() as i64;
        let ny = y as i64 + off.y.round() as i64;
        let nl = layer as i64 + off.z.round() as i64;
        if nl < 1 || nl > LAYERS as i64 || nx < BORDER as i64 || ny < BORDER as i64 || nx >= (w - BORDER) as i64 || ny >= (h - BORDER) as i64 {
            return None;
        }
        (x, y, layer) = (nx as usize, ny as usize, nl as usize);
    }
    None
}

/// Orientation(s) and descriptor(s) of a key point found at octave-local (x, y, layer).
fn describe(gauss: &[Img], octave: usize, x: f32, y: f32, layer: f32, response: f32, out: &mut Vec<Feature>) {
    let scale = SIGMA * 2f32.powf(layer / LAYERS as f32); // octave-local σ
    let img = &gauss[(layer.round() as usize).clamp(0, gauss.len() - 1)];
    let (w, h) = (img.w as i64, img.h as i64);
    let (xi, yi) = (x.round() as i64, y.round() as i64);

    // Orientation histogram.
    const BINS: usize = 36;
    let sigma_o = 1.5 * scale;
    let radius = (3.0 * sigma_o).round() as i64;
    let mut hist = [0f32; BINS];
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let (px, py) = (xi + dx, yi + dy);
            if px <= 0 || py <= 0 || px >= w - 1 || py >= h - 1 {
                continue;
            }
            let (px, py) = (px as usize, py as usize);
            let gx = img.at(px + 1, py) - img.at(px - 1, py);
            let gy = img.at(px, py + 1) - img.at(px, py - 1);
            let mag = (gx * gx + gy * gy).sqrt();
            let wgt = (-((dx * dx + dy * dy) as f32) / (2.0 * sigma_o * sigma_o)).exp();
            let ang = gy.atan2(gx).rem_euclid(std::f32::consts::TAU);
            let bin = ((ang / std::f32::consts::TAU * BINS as f32) as usize) % BINS;
            hist[bin] += wgt * mag;
        }
    }
    let mut smooth = [0f32; BINS];
    for i in 0..BINS {
        let g = |d: i64| hist[(i as i64 + d).rem_euclid(BINS as i64) as usize];
        smooth[i] = (g(-2) + g(2)) / 16.0 + (g(-1) + g(1)) * 4.0 / 16.0 + g(0) * 6.0 / 16.0;
    }
    let peak = smooth.iter().cloned().fold(0.0, f32::max);
    if peak <= 0.0 {
        return;
    }
    let mut count = 0;
    for i in 0..BINS {
        let l = smooth[(i + BINS - 1) % BINS];
        let r = smooth[(i + 1) % BINS];
        let c = smooth[i];
        if c > l && c > r && c >= 0.8 * peak && count < 2 {
            count += 1;
            let off = 0.5 * (l - r) / (l - 2.0 * c + r);
            let bin = (i as f32 + if off.is_finite() { off } else { 0.0 }).rem_euclid(BINS as f32);
            let angle = bin / BINS as f32 * std::f32::consts::TAU;
            if let Some(desc) = descriptor(img, x, y, scale, angle) {
                let f = (1u32 << octave) as f32;
                out.push(Feature { x: x * f, y: y * f, response, desc });
            }
        }
    }
}

fn descriptor(img: &Img, x: f32, y: f32, scale: f32, angle: f32) -> Option<[u8; 128]> {
    const D: usize = 4;
    const N: usize = 8;
    let hist_width = 3.0 * scale;
    let radius = (hist_width * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round() as i64;
    let radius = radius.min(((img.w * img.w + img.h * img.h) as f32).sqrt() as i64);
    let (s, c) = angle.sin_cos();
    let (cos_t, sin_t) = (c / hist_width, s / hist_width);
    let exp_scale = -1.0 / (D as f32 * D as f32 * 0.5);
    let mut hist = [0f32; (D + 2) * (D + 2) * (N + 2)];
    let (xi, yi) = (x.round() as i64, y.round() as i64);
    let (w, h) = (img.w as i64, img.h as i64);
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let c_rot = dx as f32 * cos_t - dy as f32 * sin_t;
            let r_rot = dx as f32 * sin_t + dy as f32 * cos_t;
            let rbin = r_rot + D as f32 / 2.0 - 0.5;
            let cbin = c_rot + D as f32 / 2.0 - 0.5;
            if rbin <= -1.0 || rbin >= D as f32 || cbin <= -1.0 || cbin >= D as f32 {
                continue;
            }
            let (px, py) = (xi + dx, yi + dy);
            if px <= 0 || py <= 0 || px >= w - 1 || py >= h - 1 {
                continue;
            }
            let (px, py) = (px as usize, py as usize);
            let gx = img.at(px + 1, py) - img.at(px - 1, py);
            let gy = img.at(px, py + 1) - img.at(px, py - 1);
            let mag = (gx * gx + gy * gy).sqrt() * ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let ori = (gy.atan2(gx) - angle).rem_euclid(std::f32::consts::TAU);
            let obin = ori / std::f32::consts::TAU * N as f32;
            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (dr, dc, dob) = (rbin - r0, cbin - c0, obin - o0);
            let (r0, c0, o0) = (r0 as i64, c0 as i64, o0 as i64);
            for (ri, wr) in [(0, 1.0 - dr), (1, dr)] {
                for (ci, wc) in [(0, 1.0 - dc), (1, dc)] {
                    for (oi, wo) in [(0, 1.0 - dob), (1, dob)] {
                        let r = (r0 + ri + 1) as usize;
                        let cc = (c0 + ci + 1) as usize;
                        let o = ((o0 + oi).rem_euclid(N as i64)) as usize;
                        hist[(r * (D + 2) + cc) * (N + 2) + o] += mag * wr * wc * wo;
                    }
                }
            }
        }
    }
    let mut v = [0f32; D * D * N];
    for r in 0..D {
        for cc in 0..D {
            for o in 0..N {
                v[(r * D + cc) * N + o] = hist[((r + 1) * (D + 2) + cc + 1) * (N + 2) + o];
            }
        }
    }
    let norm = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return None;
    }
    let clip = 0.2 * norm;
    v.iter_mut().for_each(|a| *a = a.min(clip));
    let norm = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
    let mut out = [0u8; 128];
    for (o, a) in out.iter_mut().zip(v) {
        *o = (a / norm * 512.0).round().clamp(0.0, 255.0) as u8;
    }
    Some(out)
}

/// Squared distance between two descriptors.
#[inline]
pub fn distance2(a: &[u8; 128], b: &[u8; 128]) -> u32 {
    a.iter().zip(b).map(|(x, y)| {
        let d = *x as i32 - *y as i32;
        (d * d) as u32
    }).sum()
}
