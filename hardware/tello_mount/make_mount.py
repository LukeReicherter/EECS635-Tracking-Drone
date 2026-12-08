"""Compact saddle mount: XIAO ESP32S3 Sense + camera + 1S LiPo on top of a Tello.

    .venv/bin/python hardware/tello_mount/make_mount.py

Writes, next to this script:
  tello_saddle.stl   the mount (legs point down: print WITH supports)
  clip_test.stl      a thin slice of just the saddle + legs, to test the snap fit
  preview.png        the mount on the Tello, with the prop blade plane in red
  part.png           the part alone

Outside the ~23 x 23 mm prop-free square in the middle of the top, only LOW
things are allowed (the flat battery, the plate, the legs). Inside it the XIAO
stands upright on its end on top of the battery, USB-C up, back facing the rear,
with the camera stuck to its front face (short ribbon) looking forward.

A pocket on the front of the slot boxes in the camera (front wall with a lens
window, side walls). The antenna sticker is NOT on the mount: tape it flat on
the Tello body behind the battery (37 mm is too long for anywhere low here).

The XIAO slides down into a slot: two side rails with front/back lips. The rails'
feet step in over the battery edges, so they also hold the battery down. No
rubber band: friction + a square of foam tape under the board.

Box geometry on a shared grid: the STL is always watertight and checked to be one
piece. Change the parameters and rerun.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# ---------------- measured Tello (mm) -----------------------------------------
BODY_W = 30.0        # body width where the legs grab
BODY_L = 61.0        # flat top length
BODY_H = 26.5        # body thickness (preview only)
CLEAR = 23.0         # prop-free square in the middle of the top (your measurement)
LOW_MAX = 1.5        # outside the square, nothing may stand more than this above the battery top
SADDLE_YC = BODY_L / 2   # centre of the clear square, from the front of the flat top

# ---------------- parts ---------------------------------------------------------
XIAO_W, XIAO_L, XIAO_H = 17.5, 21.2, 8.0
CAM_W, CAM_D = 8.0, 5.1
CAM_FROM_TOP = 1.0   # camera's top edge sits this far below the board's top (USB-C) end
BATT_W, BATT_L, BATT_H = 25.0, 35.0, 5.0   # LP502535 400 mAh (measure: protection board may add length)

# ---------------- design ----------------------------------------------------------
CLR = 0.3            # pocket clearance per side
PLATE_T = 1.2
WALL = 1.0
RAIL = 2.5           # frame width left around the plate cut-out
POCKET_H = 2.5       # battery corner post height
POST_D = 4.0         # corner post length (along the body)
LEDGE_T = 0.8        # rail foot that steps in over the battery edge
SLOT_LIP = 1.2       # front/back lips overlap the board faces by this much
RAIL_H = 12.0        # rail height above the battery (board is 21.2 tall; top + USB-C stay free)
SLOT_Y0 = SADDLE_YC - 2.5   # front face of the standing board (camera sits in front of it)
CAM_CLR_D = 0.15     # camera pocket depth clearance (snug)
LIP = 0.6            # camera window lips

LEG_LEN = 11.0       # leg width along the body
LEG_DROP = 7.0       # GUESS: how far down the side the legs reach (to the indent)
LEG_T = 1.4
LEG_CLR = 0.15
HOOK_STEPS = [(1.0, 0.6), (2.0, 0.8)]   # inward hook (reach, height) from the bottom up


def dims():
    bw, bl = BATT_W + 2 * CLR, BATT_L + 2 * CLR
    half = bw / 2 + WALL
    by0, by1 = SADDLE_YC - bl / 2, SADDLE_YC + bl / 2

    return bw, bl, half, by0, by1


def slot():
    """x of the rail inner faces, y range of the board (front, back), z of the ledge"""
    xin = XIAO_W / 2 + CLR
    sy0 = SLOT_Y0 - CLR
    sy1 = SLOT_Y0 + XIAO_H + CLR
    lz0 = PLATE_T + BATT_H + CLR
    return xin, sy0, sy1, lz0


def cam_box():
    bt = PLATE_T + BATT_H
    hi = bt + XIAO_L - CAM_FROM_TOP + CLR
    return {"hi": hi, "lo": hi - CAM_W - 2 * CLR,
            "wall_y0": SLOT_Y0 - CAM_D - CAM_CLR_D - WALL}


def build(test_only=False):
    adds, subs = [], []

    def box(x0, x1, y0, y1, z0, z1, cut=False):
        (subs if cut else adds).append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1),
                                        min(z0, z1), max(z0, z1)))

    z1 = PLATE_T
    bw, bl, half, by0, by1 = dims()
    xi = BODY_W / 2 + LEG_CLR
    xo = xi + LEG_T
    ly0, ly1 = SADDLE_YC - LEG_LEN / 2, SADDLE_YC + LEG_LEN / 2
    if test_only:
        ly0, ly1 = SADDLE_YC - 4, SADDLE_YC + 4
    else:
        # plate: a frame inside the clear square
        box(-half, half, by0 - WALL, by1 + WALL, 0, z1)
        box(-bw / 2 + RAIL, bw / 2 - RAIL, by0 + RAIL, by1 - RAIL, -1, z1 + 1, cut=True)
        # battery corner posts (all low; the back stays open for wires / USB-C)
        for s_ in (-1, 1):
            xe = s_ * bw / 2
            for yy0, yy1 in ((by0 - WALL, by0 + POST_D), (by1 - POST_D, by1 + WALL)):
                box(xe, xe + s_ * WALL, yy0, yy1, z1, z1 + POCKET_H)
            box(xe, xe - s_ * POST_D, by0 - WALL, by0, z1, z1 + POCKET_H)      # front stops
        # XIAO slot: outer foot beside the battery -> ledge over the battery edge
        # -> rail beside the board, with lips in front of / behind the board
        xin, sy0, sy1, lz0 = slot()
        c = cam_box()
        top = max(lz0 + RAIL_H, c["hi"])
        fy0, fy1 = c["wall_y0"], sy1 + WALL
        for s_ in (-1, 1):
            box(s_ * bw / 2, s_ * half, fy0, fy1, z1, lz0 + LEDGE_T)                 # outer foot
            box(s_ * xin, s_ * half, fy0, fy1, lz0, lz0 + LEDGE_T)                   # ledge
            box(s_ * xin, s_ * (xin + WALL), sy0 - WALL, sy1 + WALL, lz0, top)       # rail
            for ya, yb in ((sy0 - WALL, sy0), (sy1, sy1 + WALL)):                    # board lips
                box(s_ * (xin - SLOT_LIP), s_ * (xin + WALL), ya, yb, lz0, top)
            # camera pocket: cheek joining the rail to the front wall, inner side wall
            box(s_ * xin, s_ * (xin + WALL), c["wall_y0"], sy0 - WALL, c["lo"], c["hi"])
            box(s_ * (CAM_W / 2 + CLR), s_ * (CAM_W / 2 + CLR + WALL), c["wall_y0"] + WALL, sy0,
                c["lo"], c["hi"])
        # camera front wall with lens window
        box(-(xin + WALL), xin + WALL, c["wall_y0"], c["wall_y0"] + WALL, c["lo"], c["hi"])
        win = CAM_W - 2 * LIP
        cz = (c["lo"] + c["hi"]) / 2
        box(-win / 2, win / 2, c["wall_y0"] - 1, c["wall_y0"] + WALL + 1, cz - win / 2, cz + win / 2, cut=True)
    # strip over the body edges joining the legs (low: it is under the blades)
    box(-xo, xo, ly0, ly1, 0, z1)
    for s in (-1, 1):
        box(s * xi, s * xo, ly0, ly1, -LEG_DROP, z1)                       # leg
        zb = -LEG_DROP
        for reach, h in HOOK_STEPS:                                        # snap hook
            box(s * (xi - reach), s * xi, ly0, ly1, zb, zb + h)
            zb += h
    return adds, subs


# ---------------- meshing --------------------------------------------------------
def mesh(adds, subs):
    xs = np.unique([v for b in adds + subs for v in b[0:2]])
    ys = np.unique([v for b in adds + subs for v in b[2:4]])
    zs = np.unique([v for b in adds + subs for v in b[4:6]])
    cx, cy, cz = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2, (zs[:-1] + zs[1:]) / 2
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")

    def inside(b):
        return (X > b[0]) & (X < b[1]) & (Y > b[2]) & (Y < b[3]) & (Z > b[4]) & (Z < b[5])

    filled = np.zeros(X.shape, bool)
    for b in adds:
        filled |= inside(b)
    for b in subs:
        filled &= ~inside(b)
    f = np.pad(filled, 1)
    g = (xs, ys, zs)
    tris = []
    for ax in range(3):
        a, b = [(1, 2), (0, 2), (0, 1)][ax]
        d = np.diff(f.astype(np.int8), axis=ax)
        for sign in (1, -1):
            for p in np.argwhere(d == sign):
                plane = g[ax][p[ax]]
                ia, ib = p[a] - 1, p[b] - 1
                quad = []
                for (u, v) in ((g[a][ia], g[b][ib]), (g[a][ia + 1], g[b][ib]),
                               (g[a][ia + 1], g[b][ib + 1]), (g[a][ia], g[b][ib + 1])):
                    q = [0.0, 0.0, 0.0]
                    q[ax], q[a], q[b] = float(plane), float(u), float(v)
                    quad.append(q)
                n = [0.0, 0.0, 0.0]
                n[ax] = -1.0 if sign == 1 else 1.0
                q0, q1, q2, q3 = quad
                if np.dot(np.cross(np.subtract(q1, q0), np.subtract(q2, q0)), n) < 0:
                    q1, q3 = q3, q1
                tris += [(n, q0, q1, q2), (n, q0, q2, q3)]
    vol = sum((xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]) * (zs[k + 1] - zs[k])
              for i, j, k in np.argwhere(filled))
    # count separate pieces (face-connected cells): must be 1 for a printable part
    seen = np.zeros_like(filled)
    pieces = 0
    for start in map(tuple, np.argwhere(filled)):
        if seen[start]:
            continue
        pieces += 1
        stack = [start]
        seen[start] = True
        while stack:
            c = stack.pop()
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                if all(0 <= q[i] < filled.shape[i] for i in range(3)) and filled[q] and not seen[q]:
                    seen[q] = True
                    stack.append(q)
    mesh.pieces = pieces
    V = np.array([v for t in tris for v in t[1:]])
    lo, hi = V.min(0), V.max(0)
    return tris, vol, (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def write_stl(path, tris):
    with open(path, "wb") as fh:
        fh.write(b"tello xiao saddle".ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        for n, *vs in tris:
            fh.write(struct.pack("<3f", *n))
            for v in vs:
                fh.write(struct.pack("<3f", *v))
            fh.write(b"\0\0")


def box_tris(x0, x1, y0, y1, z0, z1):
    return mesh([(x0, x1, y0, y1, z0, z1)], [])[0]


# ---------------- preview (z-buffer renderer) ---------------------------------------
def render(scenes, path, size=520):
    """NumPy function calls (not operators) on purpose: NumPy 2.0 on Python 3.14
    can reuse a named array as a temporary in operator chains on big arrays."""
    import cv2
    views = [(-30, 25, "front-left"), (150, 25, "back-right"),
             (-90, 0, "left side"), (0, 90, "top (front at bottom)")]
    img = np.full((size, size * len(views), 3), 255, np.uint8)
    allpts = np.array([v for tris, _ in scenes for t in tris for v in t[1:]], float)
    centre = (allpts.min(0) + allpts.max(0)) / 2
    span = np.ptp(allpts, axis=0).max()
    light = np.array([0.3, -0.6, 0.75])
    light = light / np.linalg.norm(light)
    for k, (az, el, label) in enumerate(views):
        a, e = np.radians(az), np.radians(el)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        E = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        M = E @ R
        sc = size * 0.9 / span
        zbuf = np.full((size, size), np.inf)
        tile = np.full((size, size, 3), 255, np.uint8)
        for tris, colour in scenes:
            for n, *vs in tris:
                P = np.array([M @ (np.array(v, float) - centre) for v in vs])
                sx = size / 2 + P[:, 0] * sc
                sy = size / 2 - P[:, 2] * sc
                dep = P[:, 1]
                x0, x1 = int(max(0, np.floor(sx.min()))), int(min(size - 1, np.ceil(sx.max())))
                y0, y1 = int(max(0, np.floor(sy.min()))), int(min(size - 1, np.ceil(sy.max())))
                if x1 < x0 or y1 < y0:
                    continue
                den = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
                if abs(den) < 1e-9:
                    continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                dx, dy = np.subtract(gx, sx[2]), np.subtract(gy, sy[2])
                w0 = np.divide(np.add(np.multiply(dx, sy[1] - sy[2]), np.multiply(dy, sx[2] - sx[1])), den)
                w1 = np.divide(np.add(np.multiply(dx, sy[2] - sy[0]), np.multiply(dy, sx[0] - sx[2])), den)
                w2 = np.subtract(np.subtract(1.0, w0), w1)
                msk = np.logical_and(np.logical_and(w0 >= -1e-6, w1 >= -1e-6), w2 >= -1e-6)
                z = np.add(np.add(np.multiply(w0, dep[0]), np.multiply(w1, dep[1])), np.multiply(w2, dep[2]))
                sub = zbuf[y0:y1 + 1, x0:x1 + 1]
                msk = np.logical_and(msk, z < sub)
                shade = 0.45 + 0.55 * abs(float(np.dot(n, light)))
                sub[msk] = z[msk]
                tile[y0:y1 + 1, x0:x1 + 1][msk] = [int(c * shade) for c in colour]
        cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2)
        img[:, k * size:(k + 1) * size] = tile
    cv2.imwrite(str(path), img)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    tris, vol, bb = mesh(*build())
    if mesh.pieces != 1:
        raise SystemExit(f"ERROR: the part falls apart into {mesh.pieces} pieces; not writing it")
    write_stl(here / "tello_saddle.stl", tris)
    ttris, tvol, _ = mesh(*build(test_only=True))
    write_stl(here / "clip_test.stl", ttris)
    print(f"tello_saddle.stl: {bb[1] - bb[0]:.1f} wide x {bb[3] - bb[2]:.1f} long, "
          f"{bb[5]:.1f} mm tall above the body top, about {vol / 1000 * 1.24:.1f} g PLA")
    print(f"clip_test.stl: about {tvol / 1000 * 1.24:.1f} g")

    # prop check: outside the clear square everything must stay low
    bw, bl, half, by0, by1 = dims()
    xin, sy0, sy1, lz0 = slot()
    low = PLATE_T + BATT_H + LOW_MAX
    V = np.array([v for t in tris for v in t[1:]])
    out = np.logical_or(np.abs(V[:, 0]) > CLEAR / 2 + 1e-6, np.abs(V[:, 1] - SADDLE_YC) > CLEAR / 2 + 1e-6)
    xiao_in = XIAO_W <= CLEAR
    ok = V[out, 2].max() <= low + 1e-6 and xiao_in
    print(f"prop check: {'OK' if ok else 'FAILED'}: outside the {CLEAR:.0f} mm square the mount is at most "
          f"{V[out, 2].max():.1f} mm tall (battery top {PLATE_T + BATT_H:.1f} mm); "
          f"rail feet reach {half - CLEAR / 2:.1f} mm past the square at the side middles; "
          f"XIAO top at {PLATE_T + BATT_H + XIAO_L:.1f} mm")

    bt = PLATE_T + BATT_H
    red = (90, 90, 230)
    scenes = [(box_tris(-BODY_W / 2, BODY_W / 2, -8, BODY_L + 6, -BODY_H, 0), (195, 195, 195)),
              (tris, (230, 140, 60)),
              (box_tris(-BATT_W / 2, BATT_W / 2, by0 + CLR, by1 - CLR, PLATE_T, PLATE_T + BATT_H), (60, 140, 230)),
              (box_tris(-XIAO_W / 2, XIAO_W / 2, SLOT_Y0, SLOT_Y0 + XIAO_H, bt, bt + XIAO_L), (80, 160, 60)),
              (box_tris(-CAM_W / 2, CAM_W / 2, SLOT_Y0 - CAM_D, SLOT_Y0, cam_box()["lo"] + CLR, cam_box()["hi"] - CLR),
               (30, 30, 30)),
              # outline of the prop-free square (thin red frame on the body top)
              (box_tris(-CLEAR / 2 - 0.6, CLEAR / 2 + 0.6, SADDLE_YC - CLEAR / 2 - 0.6, SADDLE_YC - CLEAR / 2, 0, 0.2), red),
              (box_tris(-CLEAR / 2 - 0.6, CLEAR / 2 + 0.6, SADDLE_YC + CLEAR / 2, SADDLE_YC + CLEAR / 2 + 0.6, 0, 0.2), red),
              (box_tris(-CLEAR / 2 - 0.6, -CLEAR / 2, SADDLE_YC - CLEAR / 2, SADDLE_YC + CLEAR / 2, 0, 0.2), red),
              (box_tris(CLEAR / 2, CLEAR / 2 + 0.6, SADDLE_YC - CLEAR / 2, SADDLE_YC + CLEAR / 2, 0, 0.2), red)]
    render(scenes, here / "preview.png")
    render([(tris, (230, 140, 60))], here / "part.png")
