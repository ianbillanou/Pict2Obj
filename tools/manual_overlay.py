"""Draws the capture box, coverage dots and close-up dome tiles (as the app draws them in AR) on real
photos of a scan, for the user manual backgrounds (app/src/test/resources/manual).
Usage: python3 tools/manual_overlay.py <unzipped scan folder> <output folder>"""
import json, math, sys, os
import numpy as np
from PIL import Image, ImageDraw

SCAN = sys.argv[1]
d = json.load(open(f"{SCAN}/transforms.json"))
box = d["pict2obj"]["box"]
frames = d["frames"]

SCREEN_ASPECT = 3120 / 1440

def cam_setup(f):
    if "sheet_transform_matrix" in f:
        T = np.array(f["sheet_transform_matrix"])  # camera in the sheet frame (box drawn in that frame)
    else:
        T = np.array(f["arcore_transform_matrix"])
    return np.linalg.inv(T), f["fl_x"], f["fl_y"], f["cx"], f["cy"], T[:3, 3]

def project(Tinv, fx, fy, cx, cy, p):
    q = Tinv @ np.array([p[0], p[1], p[2], 1.0])
    z = -q[2]
    if z < 0.01:
        return None
    return (cx + fx * q[0] / z, cy - fy * q[1] / z)

def to_world(local, base, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [base[0] + local[0] * c - local[2] * s, base[1] + local[1], base[2] + local[0] * s + local[2] * c]

def wireframe(b):
    base, w, dp, h, yaw = b["base_center"], b["width"], b["depth"], b["height"], b["yaw_deg"]
    if b.get("shape", "cuboid") == "cuboid":
        fp = [(-w/2, -dp/2), (w/2, -dp/2), (w/2, dp/2), (-w/2, dp/2)]
        c = [to_world([x, y, z], base, yaw) for y in (0, h) for (x, z) in fp]
        E = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        return [(c[a], c[bb]) for a, bb in E]
    r = w / 2; lines = []; seg = 32
    for lat in (0, 30, 60):
        rr = r * math.cos(math.radians(lat)); y = h * math.sin(math.radians(lat))
        for i in range(seg):
            a0, a1 = 2*math.pi*i/seg, 2*math.pi*(i+1)/seg
            lines.append((to_world([rr*math.cos(a0), y, rr*math.sin(a0)], base, yaw), to_world([rr*math.cos(a1), y, rr*math.sin(a1)], base, yaw)))
    for k in range(4):
        az = math.pi*k/4
        for i in range(seg):
            def p(e): return to_world([r*math.cos(e)*math.cos(az), h*math.sin(e), r*math.cos(e)*math.sin(az)], base, yaw)
            lines.append((p(math.pi*i/seg), p(math.pi*(i+1)/seg)))
    return lines

def direction(e, a):
    e, a = math.radians(e), math.radians(a)
    return [math.cos(e)*math.cos(a), math.sin(e), math.cos(e)*math.sin(a)]

def dome_radii(b):
    return 0.5*math.hypot(b["width"], b["depth"]) + 0.04, b["height"]/2 + 0.04

def center(b):
    bc = b["base_center"]; return [bc[0], bc[1] + b["height"]/2, bc[2]]

def render(idx, mode, out, b=None, filled=None, current=None, tilefill=None, target=None):
    b = b or box
    f = frames[idx]
    img = Image.open(f"{SCAN}/{f['file_path']}").convert("RGB")
    Tinv, fx, fy, cx, cy, campos = cam_setup(f)
    # Image may be smaller than the intrinsics' size.
    sx = img.width / f["w"]; fx, fy, cx, cy = fx*sx, fy*sx, cx*sx, cy*sx
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    lw = max(4, img.width // 260)
    def P(p): return project(Tinv, fx, fy, cx, cy, p)
    ctr = center(b); hr, vr = dome_radii(b)
    def dome_pt(dv): return [ctr[0]+dv[0]*hr, ctr[1]+dv[1]*vr, ctr[2]+dv[2]*hr]
    tocam = [campos[i]-ctr[i] for i in range(3)]
    if mode == "close":
        rings = [(3,25,12),(25,50,10),(50,72,7),(72,90.01,3)]
        tiles = [(e0,e1,i*360/n,(i+1)*360/n) for (e0,e1,n) in rings for i in range(n)]
        dist = math.sqrt(sum(t*t for t in tocam)); camdir = [t/dist for t in tocam]
        gap = 0.08; S = 4
        def corner(t, fe, fa):
            e = min(t[0]+(t[1]-t[0])*fe, 89.5); a = t[2]+(t[3]-t[2])*fa
            return dome_pt(direction(e, a))
        order = sorted(range(len(tiles)), key=lambda i: sum(direction((tiles[i][0]+tiles[i][1])/2,(tiles[i][2]+tiles[i][3])/2)[k]*camdir[k] for k in range(3)))
        for i in order:
            t = tiles[i]; cdir = direction((t[0]+t[1])/2, (t[2]+t[3])/2)
            facing = sum(cdir[k]*camdir[k] for k in range(3))
            fill = (tilefill or {}).get(i, 0) / 3
            alpha = 0.16 + 0.54*fill
            if facing < 0: alpha *= 0.45
            if facing > 0.93: alpha *= 0.5
            col = (int(255*(1-0.8*fill)), int(255*(1-0.1*fill)), int(255*(1-0.7*fill)), int(255*alpha))
            pts = [corner(t, gap, gap+(1-2*gap)*k/S) for k in range(S+1)] + [corner(t, 1-gap, gap+(1-2*gap)*k/S) for k in range(S, -1, -1)]
            pp = [P(p) for p in pts]
            if None in pp: continue
            dr.polygon(pp, fill=col)
            if i == target: dr.line(pp+[pp[0]], fill=(255,140,26,255), width=lw)
            if i == current: dr.line(pp+[pp[0]], fill=(51,230,255,255), width=lw)
    for a, c in (wireframe(b) if mode != "none" else []):
        pa, pc = P(a), P(c)
        if pa and pc:
            col = (51,204,255,255) if mode == "place" else (51,204,255,153)
            dr.line([pa, pc], fill=col, width=lw)
    if mode == "overview":
        rings = [(5,35,12),(35,65,8),(65,88,3)]
        secs = [((e0+e1)/2, (i+0.5)*360/n) for (e0,e1,n) in rings for i in range(n)]
        dot = max(img.width/34*0.75, 20)
        for i, (e, a) in enumerate(secs):
            dv = direction(e, a); p = P(dome_pt(dv))
            if not p: continue
            facing = sum(dv[k]*tocam[k] for k in range(3)) > 0
            r = dot*(1.7 if i == current else 1)/2
            if i == current: col = (77,255,102,242) if (filled and filled[i]) else (255,217,26,255)
            elif filled and filled[i]: col = (77,255,102,242)
            else: col = (255,255,255,178)
            if not facing and i != current: col = col[:3] + (89,)
            dr.ellipse([p[0]-r, p[1]-r, p[0]+r, p[1]+r], fill=col, outline=(0,0,0,int(col[3]*0.85)), width=max(2, int(r*0.28)))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    img = img.rotate(-90, expand=True)  # sensor landscape -> portrait
    # Crop to the phone's screen aspect, centred.
    h = img.height; w = int(round(h / SCREEN_ASPECT))
    x0 = (img.width - w) // 2
    img = img.crop((x0, 0, x0 + w, h)).resize((1080, int(1080*SCREEN_ASPECT)), Image.LANCZOS)
    img.save(out, quality=88)
    return campos

def cam_angles(idx, b):
    f = frames[idx]; _, _, _, _, _, cp = cam_setup(f); c = center(b)
    dx, dy, dz = cp[0]-c[0], cp[1]-c[1], cp[2]-c[2]; dist = math.sqrt(dx*dx+dy*dy+dz*dz)
    return math.degrees(math.asin(dy/dist)), math.degrees(math.atan2(dz, dx)) % 360, dist

def sector_index(e, a):
    rings = [(5,35,12),(35,65,8),(65,88,3)]; k = 0
    for (e0,e1,n) in rings:
        for i in range(n):
            if e0 <= e < e1 and i*360/n <= a < (i+1)*360/n: return k + i
        k += n
    return None

def tile_index(e, a):
    rings = [(3,25,12),(25,50,10),(50,72,7),(72,90.01,3)]; k = 0
    for (e0,e1,n) in rings:
        for i in range(n):
            if e0 <= e < e1 and i*360/n <= a < (i+1)*360/n: return k + i
        k += n
    return None

OVF = int(os.environ.get("OVF", "6"))
if __name__ == "__main__":
    out = sys.argv[2]
    small = dict(box, width=0.09, depth=0.09, height=0.13, base_center=[0.0, 0.0, 0.0], yaw_deg=0.0)
    dome = dict(box, width=0.13, depth=0.13, height=0.065, shape="dome", base_center=[0.0, 0.0, 0.0], yaw_deg=0.0)
    render(0, "place", f"{out}/bg_place_cuboid.jpg", b=small)
    render(0, "place", f"{out}/bg_place_dome.jpg", b=dome)
    render(0, "none", f"{out}/bg_plain.jpg", b=small)
    filled = [False]*23
    for i in range(0, OVF):
        e, a, _ = cam_angles(i, small); s_ = sector_index(e, a)
        if s_ is not None: filled[s_] = True
    e, a, _ = cam_angles(OVF, small); cur = sector_index(e, a)
    print("overview filled", [i for i in range(23) if filled[i]], "camera", cam_angles(OVF, small))
    render(OVF, "overview", f"{out}/bg_overview.jpg", b=small, filled=filled, current=cur)
    print("overview filled", sum(filled), "current", cur)
    counts = {}
    for i in range(24, 84):
        e, a, _ = cam_angles(i, small); t = tile_index(e, a)
        if t is not None: counts[t] = counts.get(t, 0) + 1
    e, a, _ = cam_angles(84, small); cur = tile_index(e, a)
    # target: empty tile neighbouring the current one in the same ring
    target = next(t for t in [cur+1, cur-1, cur+2, cur-2] if counts.get(t, 0) == 0)
    render(84, "close", f"{out}/bg_close.jpg", b=small, tilefill=counts, current=cur, target=target)
    print("close counts", counts, "current", cur, "target", target, "pct", sum(min(c,3) for c in counts.values())/ (32*3))
