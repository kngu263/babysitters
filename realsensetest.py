"""
Ring detector for the Intel RealSense D435.

Finds coloured rings (toroids / donuts) in the colour image, then uses the
aligned depth image to compute, for every ring:
  * 3D centre (X, Y, Z) in metres, camera frame (X right, Y down, Z forward)
  * distance to the camera
  * ring axis (unit normal of the ring plane) and its tilt from the optical axis
  * outer / inner diameter in metres

Detection works per colour (HSV hue band), so that a coloured object seen
through a ring's hole (e.g. a red shirt behind a green ring) does not fill the
hole.  Mirror reflections on a glossy table are rejected (darker + directly
below a real ring of the same colour).

Usage:
    python realsensetest.py              # live view, 'q' / ESC quits, 's' saves
    python realsensetest.py --once       # one frame, save PNGs, print, exit
    python realsensetest.py --color color.png --depth depth.npy   # offline
"""
import argparse
import math

import cv2
import numpy as np

# ------------------------------------------------------------------
# Colour bands (OpenCV hue is 0..179).  Add / tune entries as needed.
# Each entry: name, list of (h_lo, h_hi), min saturation, min value, BGR draw
# ------------------------------------------------------------------
COLORS = [
    ("red",   [(0, 12), (172, 179)], 150, 110, (0, 0, 255)),
    ("green", [(40, 90)],            110, 100, (0, 255, 0)),
    ("pink",  [(140, 171)],           90, 110, (255, 0, 255)),
    ("blue",  [(95, 130)],           120, 80,  (255, 0, 0)),
    ("yellow", [(20, 35)],           150, 120, (0, 255, 255)),
]

MIN_OUTER_AREA = 600       # px
MIN_HOLE_RATIO = 0.04      # hole area / outer area
MAX_HOLE_RATIO = 0.70
MIN_ELLIPSE_FILL = 0.80    # contour area / fitted ellipse area
MAX_HOLE_OFFSET = 0.35     # hole centre offset / outer minor radius
BORDER_MARGIN = 3          # px; rings touching the image edge are "partial"

# D435 depth origin ("ground zero") is 4.2 mm behind the front cover glass.
# Subtracting it makes Z match a tape measure taken from the front glass.
# Set to 0.0 to report Z from the depth sensor's optical centre instead.
FRONT_GLASS_OFFSET = 0.0042  # m
FRONT_PERCENTILE = 10        # percentile of ridge depths used as "front surface"
SMOOTH_FRAMES = 10           # live mode: median of last N results per ring


# ------------------------------------------------------------------
# Detection in the colour image
# ------------------------------------------------------------------
def color_mask(hsv, bands, smin, vmin):
    h, s, v = cv2.split(hsv)
    m = np.zeros(h.shape, np.uint8)
    for lo, hi in bands:
        m |= ((h >= lo) & (h <= hi)).astype(np.uint8)
    m &= ((s >= smin) & (v >= vmin)).astype(np.uint8)
    m *= 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return m


def ellipse_area(e):
    return math.pi * e[1][0] * e[1][1] / 4.0


def find_rings(color_image):
    hsv = cv2.cvtColor(cv2.GaussianBlur(color_image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    H, W = color_image.shape[:2]
    rings = []
    masks = {}
    for name, bands, smin, vmin, draw in COLORS:
        mask = color_mask(hsv, bands, smin, vmin)
        masks[name] = mask
        res = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        contours, hier = res[-2], res[-1]
        if hier is None:
            continue
        hier = hier[0]
        for i, outer in enumerate(contours):
            if hier[i][3] != -1:          # not a top-level contour
                continue
            oa = cv2.contourArea(outer)
            if oa < MIN_OUTER_AREA or len(outer) < 5:
                continue
            # largest hole inside this blob
            best, ba = None, 0
            c = hier[i][2]
            while c != -1:
                a = cv2.contourArea(contours[c])
                if a > ba and len(contours[c]) >= 5:
                    best, ba = contours[c], a
                c = hier[c][0]
            if best is None:
                continue
            ratio = ba / oa
            if not (MIN_HOLE_RATIO <= ratio <= MAX_HOLE_RATIO):
                continue
            eo = cv2.fitEllipse(outer)
            ei = cv2.fitEllipse(best)
            if oa / max(ellipse_area(eo), 1) < MIN_ELLIPSE_FILL:
                continue
            if ba / max(ellipse_area(ei), 1) < MIN_ELLIPSE_FILL:
                continue
            minor_r = min(eo[1]) / 2.0
            off = math.hypot(eo[0][0] - ei[0][0], eo[0][1] - ei[0][1])
            if off > MAX_HOLE_OFFSET * minor_r:
                continue
            x, y, w, h = cv2.boundingRect(outer)
            partial = (x <= BORDER_MARGIN or y <= BORDER_MARGIN or
                       x + w >= W - BORDER_MARGIN or y + h >= H - BORDER_MARGIN)
            # mean brightness of the ring body (for reflection rejection)
            body = np.zeros((H, W), np.uint8)
            cv2.drawContours(body, [outer], -1, 255, -1)
            cv2.drawContours(body, [best], -1, 0, -1)
            vmean = cv2.mean(hsv[:, :, 2], mask=body)[0]
            rings.append(dict(color=name, draw=draw, outer=outer, inner=best,
                              eo=eo, ei=ei, bbox=(x, y, w, h), body=body,
                              partial=partial, v=vmean, reflection=False))
    mark_reflections(rings)
    return rings, masks


def mark_reflections(rings):
    """A reflection on a glossy surface: same colour, (roughly) same x,
    directly below a brighter ring."""
    for r in rings:
        for o in rings:
            if o is r or o["color"] != r["color"]:
                continue
            dx = abs(r["eo"][0][0] - o["eo"][0][0])
            below = r["eo"][0][1] > o["eo"][0][1]
            size = max(o["eo"][1])
            if below and dx < 0.3 * size and r["v"] < 0.85 * o["v"]:
                r["reflection"] = True


# ------------------------------------------------------------------
# 3D from depth
# ------------------------------------------------------------------
def deproject(us, vs, z, intr):
    fx, fy, cx, cy = intr
    return np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)


def ring_pose(ring, depth_m, intr):
    """Fit plane + circle to the 3D points of the ring body.

    Orientation comes from a plane fit over the ring body.  Distance (Z) is
    taken from the *front surface*: a low percentile of the depths along the
    middle of the tube (the ridge nearest the camera), because the edges of
    the tube curve away and stereo matching smears the background into them.
    """
    body_full = ring["body"]
    # erode the body so depth edge artefacts are excluded
    body = cv2.erode(body_full, np.ones((3, 3), np.uint8), iterations=2)
    vs, us = np.nonzero(body)
    z = depth_m[vs, us]
    ok = z > 0.1
    if ok.sum() < 30:
        return None
    us, vs, z = us[ok], vs[ok], z[ok]

    # ridge = central band of the tube, away from both contour edges
    tube_px = (max(ring["eo"][1]) - max(ring["ei"][1])) / 2.0
    dt = cv2.distanceTransform(body_full, cv2.DIST_L2, 5)
    rz = depth_m[dt > 0.3 * tube_px]
    rz = rz[rz > 0.1]
    if len(rz) < 10:
        rz = z
    z_front = float(np.percentile(rz, FRONT_PERCENTILE))

    # keep points belonging to the ring itself, not the surface behind it
    ok = (z > z_front - 0.01) & (z < np.median(rz) + 0.01)
    if ok.sum() < 30:
        return None
    P = deproject(us[ok].astype(np.float64), vs[ok].astype(np.float64), z[ok], intr)

    # plane fit (SVD): normal = smallest singular vector
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[2]
    if n[2] > 0:                          # point the axis toward the camera
        n = -n
    e1, e2 = Vt[0], Vt[1]

    # circle fit in the plane (algebraic / Kasa)
    a = (P - c) @ e1
    b = (P - c) @ e2
    A = np.column_stack([a, b, np.ones_like(a)])
    sol, *_ = np.linalg.lstsq(A, a * a + b * b, rcond=None)
    ca, cb = sol[0] / 2, sol[1] / 2
    rmid = math.sqrt(max(sol[2] + ca * ca + cb * cb, 0))
    centre = c + ca * e1 + cb * e2
    # slide the centre along its viewing ray onto the front surface,
    # then express Z from the front glass of the camera
    centre = centre * (z_front / centre[2])
    centre[2] -= FRONT_GLASS_OFFSET

    # diameters from the image ellipses (major axis is not foreshortened)
    Z = centre[2]
    fx = intr[0]
    outer_d = max(ring["eo"][1]) * Z / fx
    inner_d = max(ring["ei"][1]) * Z / fx

    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    yaw = math.degrees(math.atan2(n[0], -n[2]))     # rotation about camera Y
    pitch = math.degrees(math.atan2(-n[1], -n[2]))  # rotation about camera X
    return dict(centre=centre, normal=n, dist=float(np.linalg.norm(centre)),
                depth=float(Z), tilt=tilt, yaw=yaw, pitch=pitch,
                outer_d=outer_d, inner_d=inner_d, rmid=rmid,
                npts=int(len(P)))


def project(p, intr):
    fx, fy, cx, cy = intr
    return int(round(p[0] * fx / p[2] + cx)), int(round(p[1] * fy / p[2] + cy))


# ------------------------------------------------------------------
# Main processing for one frame
# ------------------------------------------------------------------
def process(color_image, depth_m, intr, verbose=True):
    rings, masks = find_rings(color_image)
    out = color_image.copy()
    results = []
    n = 0
    for r in sorted(rings, key=lambda q: q["eo"][0][0]):
        if r["reflection"] or r["partial"]:
            cv2.drawContours(out, [r["outer"]], -1, (128, 128, 128), 1)
            tag = "reflection" if r["reflection"] else "partial"
            x, y = r["bbox"][:2]
            cv2.putText(out, "%s %s (ignored)" % (r["color"], tag), (x, max(y - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
            continue
        pose = ring_pose(r, depth_m, intr)
        if pose is None:
            continue
        n += 1
        r.update(pose)
        results.append(r)

        cv2.drawContours(out, [r["outer"]], -1, (0, 255, 255), 2)
        cv2.drawContours(out, [r["inner"]], -1, (255, 255, 0), 2)
        cpx = project(pose["centre"], intr)
        cv2.circle(out, cpx, 4, (0, 0, 255), -1)
        # draw the 3D axis (normal) as a 10 cm arrow
        tip = pose["centre"] + 0.10 * pose["normal"]
        if tip[2] > 0.05:
            cv2.arrowedLine(out, cpx, project(tip, intr), (255, 0, 255), 2, tipLength=0.2)
        x, y, w, h = r["bbox"]
        lines = ["#%d %s" % (n, r["color"]),
                 "Z=%.3fm" % pose["depth"],
                 "tilt=%.0fdeg" % pose["tilt"]]
        for k, t in enumerate(lines):
            cv2.putText(out, t, (x, max(y - 40 + 15 * k, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 3)
            cv2.putText(out, t, (x, max(y - 40 + 15 * k, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1)
        if verbose:
            c, nn = pose["centre"], pose["normal"]
            print("Ring %d (%s): centre=(%.3f, %.3f, %.3f) m  dist=%.3f m  "
                  "axis=(%.2f, %.2f, %.2f)  tilt=%.1f deg (yaw %.1f, pitch %.1f)  "
                  "outer D=%.3f m  inner D=%.3f m  [%d pts]"
                  % (n, r["color"], c[0], c[1], c[2], pose["dist"], nn[0], nn[1], nn[2],
                     pose["tilt"], pose["yaw"], pose["pitch"],
                     pose["outer_d"], pose["inner_d"], pose["npts"]))
    if verbose:
        ign = [r for r in rings if r["reflection"] or r["partial"]]
        for r in ign:
            print("  ignored %s ring at (%d,%d): %s" % (
                r["color"], r["eo"][0][0], r["eo"][0][1],
                "reflection" if r["reflection"] else "partially out of frame"))
        print("Total rings found: %d" % n)
    combined = np.zeros(depth_m.shape, np.uint8)
    for m in masks.values():
        combined |= m
    return results, out, combined


def depth_vis(depth_m):
    return cv2.applyColorMap(cv2.convertScaleAbs(depth_m, alpha=255 / 3.0), cv2.COLORMAP_JET)


# ------------------------------------------------------------------
# RealSense capture
# ------------------------------------------------------------------
def run_camera(once):
    import pyrealsense2 as rs
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        # Only the temporal filter is used.  spatial_filter smooths across
        # depth steps < 20 mm and hole_filling_filter fills gaps with the
        # FARTHEST neighbour - both pull the ring depth toward whatever is
        # just behind it (here a box 8-18 mm back).
        temporal = rs.temporal_filter()
        history = {}                              # colour -> recent Z values
        n_avg = SMOOTH_FRAMES
        if once:
            n_avg = 15
        frame_count = 0
        for _ in range(30):                       # let auto-exposure settle
            pipeline.wait_for_frames()
        while True:
            frames = align.process(pipeline.wait_for_frames())
            df = frames.get_depth_frame()
            cf = frames.get_color_frame()
            if not df or not cf:
                continue
            df = temporal.process(df)
            i = cf.profile.as_video_stream_profile().intrinsics
            intr = (i.fx, i.fy, i.ppx, i.ppy)
            color_image = np.asanyarray(cf.get_data())
            depth_m = np.asanyarray(df.get_data()).astype(np.float32) * scale
            results, out, mask = process(color_image, depth_m, intr, verbose=False)
            # median-smooth Z over the last few frames (per ring colour)
            seen = set()
            for r in results:
                h = history.setdefault(r["color"], [])
                h.append(r["depth"])
                del h[:-n_avg]
                seen.add(r["color"])
                r["z_smooth"] = float(np.median(h))
                x, y, _, hh = r["bbox"]
                ty = min(y + hh + 15, out.shape[0] - 6)
                cv2.putText(out, "Zavg=%.3fm" % r["z_smooth"], (x, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(out, "Zavg=%.3fm" % r["z_smooth"], (x, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            for k in list(history):
                if k not in seen:
                    del history[k]
            if once:
                frame_count += 1
                full = history and all(len(h) >= n_avg for h in history.values())
                if not full and frame_count < 60:
                    continue
                process(color_image, depth_m, intr, verbose=True)
                for r in results:
                    print("  %s: Z median of last %d frames = %.4f m (%.2f in)"
                          % (r["color"], len(history[r["color"]]), r["z_smooth"],
                             r["z_smooth"] / 0.0254))
                save(out, mask, depth_m)
                break
            cv2.imshow("Detected Rings", out)
            cv2.imshow("Ring colour mask", mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                process(color_image, depth_m, intr, verbose=True)
                save(out, mask, depth_m)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def save(out, mask, depth_m):
    cv2.imwrite("ring_detected.png", out)
    cv2.imwrite("ring_mask.png", mask)
    cv2.imwrite("ring_depth.png", depth_vis(depth_m))
    print("saved ring_detected.png, ring_mask.png, ring_depth.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="process one frame, save PNGs, exit")
    ap.add_argument("--color", help="offline: colour PNG")
    ap.add_argument("--depth", help="offline: depth .npy (raw z16)")
    ap.add_argument("--intr", help="offline: .npy [fx, fy, ppx, ppy, depth_scale]")
    a = ap.parse_args()
    if a.color:
        img = cv2.imread(a.color)
        k = np.load(a.intr)
        depth_m = np.load(a.depth).astype(np.float32) * k[4]
        _, out, mask = process(img, depth_m, tuple(k[:4]))
        save(out, mask, depth_m)
    else:
        run_camera(a.once)


if __name__ == "__main__":
    main()
