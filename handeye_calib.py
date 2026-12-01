"""Eye-in-hand calibration (camera on the UR5 wrist) -> handeye.json (T_tcp_cam).

Set the TCP on the pendant to the gripper centre FIRST and keep the same TCP for
stack.py - the result is the camera pose relative to that TCP.  Put the arm in
freedrive (teach pendant), move the camera to a different position/angle each time;
a live camera window shows what is detected - press SPACE in it to capture, q to
finish.  12+ well-spread poses with REAL ROTATION changes (tilt the
camera 15-30 deg about different axes), not just translation.

Two targets:

  --target rings   (no printout needed)
      Lay 3+ rings flat on the table, spread ~10-20 cm apart (same-colour rings are
      told apart by size if their diameters differ by > 6 %),
      and do not touch them during calibration.  Every capture must see 3+ of them.
      Each ring's 3D centre (same detector as stack.py) is a fixed point in the base
      frame; the solver finds T_tcp_cam that makes every ring land on one point.
          python handeye_calib.py --ip 192.168.56.100 --target rings

  --target chessboard   (default)
      Printed chessboard, flat and fixed.  Cols/rows = INNER corners.
          python3 handeye_calib.py --ip 192.168.0.10 [--cols 9 --rows 6 --square 0.025]

Both print the residual: how far (mm) the same point lands from itself across
captures.  A few mm is good; > 10 mm means bad captures or a ring was bumped.
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np

import realsensetest
from realsensetest import RingIds   # names rings "<colour> <diameter>mm"
from robot_pick import RealSense, pose_to_T

# Same depth origin as stack.py (optical centre, not the front glass): the ring captures
# and stack.py must measure ring positions identically.
realsensetest.FRONT_GLASS_OFFSET = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", help="robot IP (not needed with --resolve)")
    ap.add_argument("--resolve", metavar="CAPTURES_JSON",
                    help="re-solve saved ring captures offline (no robot, no camera)")
    ap.add_argument("--target", choices=("chessboard", "rings"), default="chessboard")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=0.025, help="square size, m")
    ap.add_argument("--out", default="handeye.json")
    ap.add_argument("--auto", action="store_true",
                    help="rings target: the ROBOT moves itself to %d poses around the start pose "
                         "(needs Remote Control mode; clear the area)" % len(AUTO_POSES))
    ap.add_argument("--speed", type=float, default=0.05, help="--auto move speed, m/s")
    ap.add_argument("--accel", type=float, default=0.25, help="--auto acceleration, m/s^2")
    ap.add_argument("--yes", action="store_true", help="--auto: skip the confirmation")
    a = ap.parse_args()
    if a.resolve:
        d = json.load(open(a.resolve))
        finish_rings(a, d["poses"], [{k: np.array(v) for k, v in w.items()} for w in d["views"]],
                     save_raw=False)
        return
    if not a.ip:
        ap.error("--ip required")
    from rtde_receive import RTDEReceiveInterface as Rcv
    rcv = Rcv(a.ip)
    if a.auto and not a.yes and input(
            "Robot will move itself (tilts up to ~15 deg around the start pose). Area clear, "
            "e-stop in reach? [y/N] ").lower() != "y":
        return
    cam = RealSense()
    try:
        if a.target == "rings" and a.auto:
            calibrate_rings_auto(a, rcv, cam)
        elif a.target == "rings":
            calibrate_rings(a, rcv, cam)
        else:
            calibrate(a, rcv, cam)
    finally:
        cam.stop()


WIN = "handeye calibration"
STILL_SPEED = 0.005          # m/s; capture only when the arm is not moving


def rot_deg(A, B):
    """Angle between two 4x4 poses' rotations, degrees."""
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def put(img, text, y, colour=(255, 255, 255), scale=0.55):
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1)


def live_view(cam, rcv, poses, draw, msg):
    """Show the camera with `draw` overlays until SPACE/Enter (-> True) or q/ESC (-> False).

    draw(bgr, depth_m, intr) -> (annotated image, ready flag, status text).
    Also shows how different the current orientation is from the captures so far.
    """
    while True:
        bgr, depth_m, intr = cam.grab(flush=0)
        out, ready, status = draw(bgr, depth_m, intr)
        T = pose_to_T(rcv.getActualTCPPose())
        moving = np.linalg.norm(rcv.getActualTCPSpeed()[:3]) > STILL_SPEED
        nearest = min([rot_deg(T, pose_to_T(p)) for p in poses] or [999])
        put(out, status, 22, (0, 255, 0) if ready else (0, 0, 255))
        if poses:
            put(out, "captures: %d   tilt vs nearest capture: %.0f deg%s" % (
                len(poses), nearest, "  (tilt more)" if nearest < 8 else ""), 46,
                (0, 255, 255) if nearest < 8 else (255, 255, 255))
        else:
            put(out, "captures: 0", 46)
        if moving:
            put(out, "arm moving - hold still", 70, (0, 0, 255))
        if msg[0]:
            put(out, msg[0], out.shape[0] - 34, (0, 255, 255))
        put(out, "SPACE/Enter = capture    q = finish", out.shape[0] - 10, (200, 200, 200), 0.5)
        cv2.imshow(WIN, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if key in (32, 13):
            if moving:
                msg[0] = "not captured: arm is moving"
            elif not ready:
                msg[0] = "not captured: " + status
            else:
                return True


def save(path, T, extra=None):
    d = {"T_tcp_cam": T.tolist()}
    d.update(extra or {})
    json.dump(d, open(path, "w"), indent=1)
    print("saved %s\n%s" % (path, np.round(T, 4)))


# ------------------------------------------------------------------ chessboard
def calibrate(a, rcv, cam):
    obj = np.zeros((a.rows * a.cols, 3), np.float32)
    obj[:, :2] = np.mgrid[:a.cols, :a.rows].T.reshape(-1, 2) * a.square
    Rg, tg, Rt, tt = [], [], [], []
    poses, msg = [], [""]

    def draw(bgr, depth_m, intr):
        out = bgr.copy()
        ok, corners = cv2.findChessboardCorners(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (a.cols, a.rows), flags=cv2.CALIB_CB_FAST_CHECK)
        cv2.drawChessboardCorners(out, (a.cols, a.rows), corners, ok)
        return out, ok, "board found" if ok else "board not found"

    try:
        while live_view(cam, rcv, poses, draw, msg):
            pose = rcv.getActualTCPPose()
            bgr, _, (fx, fy, cx, cy) = cam.grab()
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCorners(gray, (a.cols, a.rows))
            if not ok:
                msg[0] = "board lost while capturing - try again"
                continue
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
            _, rvec, tvec = cv2.solvePnP(obj, corners, K, None)
            T = pose_to_T(pose)
            Rg.append(T[:3, :3]); tg.append(T[:3, 3])
            Rt.append(cv2.Rodrigues(rvec)[0]); tt.append(tvec.ravel())
            poses.append(pose)
            msg[0] = "captured %d" % len(Rg)
            print("  " + msg[0])
    finally:
        cv2.destroyAllWindows()
    if len(Rg) < 8:
        raise SystemExit("need at least 8 captures, got %d" % len(Rg))
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=cv2.CALIB_HAND_EYE_TSAI)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t.ravel()
    save(a.out, T)


# ------------------------------------------------------------------ rings
def ring_points(cam, ids, frames=5):
    """{ring name: 3D ring centre in the camera frame}, median over a few frames."""
    import realsensetest as det
    seen = {}
    for _ in range(frames):
        bgr, depth_m, intr = cam.grab(flush=1)
        rings, _ = det.find_rings(bgr)
        for r, p, k, _ in ids.identify(rings, depth_m, intr):
            if k:
                seen.setdefault(k, []).append(p["centre"])
    return {k: np.median(v, axis=0) for k, v in seen.items() if len(v) >= (frames + 1) // 2}


def calibrate_rings(a, rcv, cam):
    import realsensetest as det
    poses, views, msg = [], [], [""]
    ids = RingIds()

    def draw(bgr, depth_m, intr):
        out = bgr.copy()
        rings, _ = det.find_rings(bgr)
        n = 0
        for r, p, k, why in ids.identify(rings, depth_m, intr):
            colour = (0, 255, 0) if k else (128, 128, 128)
            n += 1 if k else 0
            cv2.drawContours(out, [r["outer"]], -1, colour, 2)
            cv2.drawContours(out, [r["inner"]], -1, colour, 1)
            x, y = r["bbox"][:2]
            txt = k if k else "%s (%s)" % (r["color"], why)
            cv2.putText(out, txt, (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
            cv2.putText(out, txt, (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        ok = n >= 3
        return out, ok, "%d usable ring(s)%s" % (n, "" if ok else " - need 3+")

    try:
        while live_view(cam, rcv, poses, draw, msg):
            pose = rcv.getActualTCPPose()
            pts = ring_points(cam, ids)
            if len(pts) < 3:
                msg[0] = "not captured: only %d ring(s) stable %s" % (len(pts), sorted(pts))
                print("  " + msg[0])
                continue
            poses.append(pose); views.append(pts)
            msg[0] = "captured %d: %s" % (len(poses), ", ".join(sorted(pts)))
            print("  " + msg[0])
    finally:
        cv2.destroyAllWindows()
    finish_rings(a, poses, views)


# Auto mode: (tilt about base x, tilt about base y, turn about vertical) in deg, height change in m,
# all about a pivot on the table under the camera so the rings stay in view.
AUTO_POSES = [(0, 0, 0, 0), (12, 0, 0, 0), (-12, 0, 0, 0), (0, 12, 0, 0), (0, -12, 0, 0),
              (0, 0, 25, 0), (0, 0, -25, 0), (8, 8, 15, 0.05), (-8, 8, -15, 0.05),
              (8, -8, -15, -0.05), (-8, -8, 15, -0.05), (10, 0, -20, 0.03), (0, -10, 20, -0.03),
              (-10, 0, 20, 0), (0, 0, 0, 0)]


def auto_poses(T0, depth):
    """TCP poses for AUTO_POSES, pivoting about a point `depth` m along the tool z axis."""
    pivot = T0[:3, 3] + T0[:3, 2] * depth
    out = []
    for ax, ay, az, dz in AUTO_POSES:
        Rb = (cv2.Rodrigues(np.array([0, 0, math.radians(az)]))[0] @
              cv2.Rodrigues(np.array([math.radians(ax), math.radians(ay), 0]))[0])
        R = Rb @ T0[:3, :3]
        p = pivot + Rb @ (T0[:3, 3] - pivot) + np.array([0, 0, dz])
        out.append(list(p) + list(cv2.Rodrigues(R)[0].ravel()))
    return out


def calibrate_rings_auto(a, rcv, cam):
    """The robot moves itself to AUTO_POSES around the start pose and captures at each."""
    import realsensetest as det
    from rtde_control import RTDEControlInterface as Ctl
    ids = RingIds()
    start = list(rcv.getActualTCPPose())
    pts = ring_points(cam, ids)
    if len(pts) < 3:
        raise SystemExit("only %d ring(s) visible from the start pose - need 3+" % len(pts))
    depth = float(np.median([p[2] for p in pts.values()]))
    targets = auto_poses(pose_to_T(start), depth)
    shown = [""]

    def draw(bgr, depth_m, intr):
        out = bgr.copy()
        for r in det.find_rings(bgr)[0]:
            cv2.drawContours(out, [r["outer"]], -1, (128, 128, 128) if r["partial"] else (0, 255, 0), 2)
        put(out, shown[0], 22, (0, 255, 255))
        return out

    cam.start_viewer(draw, WIN)
    ctl = Ctl(a.ip)
    poses, views = [], []
    try:
        # Keep only poses the arm can reach with the elbow well bent.  (An unreachable
        # getInverseKinematics stops the robot script, hence the reconnect.)
        qnear, ok = rcv.getActualQ(), []
        for k, q in enumerate(targets):
            if not ctl.isProgramRunning():
                ctl.reconnect()
            s = ctl.getInverseKinematics(q, qnear)
            if s and abs(s[2]) > 0.45:
                ok.append(q)
            else:
                print("  pose %d: out of reach from here - skipped" % (k + 1))
        if not ctl.isProgramRunning():
            ctl.reconnect()
        targets = ok
        for k, q in enumerate(targets):
            shown[0] = "auto pose %d/%d" % (k + 1, len(targets))
            if not ctl.moveL(q, a.speed, a.accel):
                print("  pose %d: move failed (protective stop / unreachable) - stopping here" % (k + 1))
                break
            time.sleep(0.3)
            pts = ring_points(cam, ids)
            if len(pts) < 3:
                print("  pose %d: only %d ring(s) %s - skipped" % (k + 1, len(pts), sorted(pts)))
                continue
            poses.append(list(rcv.getActualTCPPose())); views.append(pts)
            print("  pose %d: captured %s" % (k + 1, ", ".join(sorted(pts))))
        ctl.moveL(start, a.speed, a.accel)
    finally:
        try:
            ctl.stopL(0.5)
            ctl.stopScript()
        except Exception as e:
            print("warning: %s" % e)
    finish_rings(a, poses, views)


def merge_same_ring(views, points, tol=0.02):
    """Two names of one colour whose solved positions are < tol apart are the same ring
    (its measured size wobbled across the SIZE_TOL boundary): rename to one name."""
    names = sorted(points, key=lambda n: -sum(n in v for v in views))   # most-seen name wins
    alias = {}
    for i, n in enumerate(names):
        for m in names[:i]:
            if m not in alias and n.split()[0] == m.split()[0] and \
                    np.linalg.norm(points[n] - points[m]) < tol:
                alias[n] = m
                break
    out = []
    for v in views:
        w = {}
        for n, p in v.items():
            w.setdefault(alias.get(n, n), p)
        out.append(w)
    return out, alias


def robust_solve(poses, views, log=print):
    """solve_rings + merge double names + drop captures far worse than the rest."""
    poses, views = list(poses), list(views)
    res = solve_rings(poses, views)
    views, alias = merge_same_ring(views, res["points"])
    if alias:
        log("merged: %s" % ", ".join("%s -> %s" % kv for kv in sorted(alias.items())))
        res = solve_rings(poses, views)
    while len(poses) > 8:
        e = np.array(res["per_view"])
        worst = int(np.argmax(e))
        if e[worst] < max(3 * np.median(e), 0.015):
            break
        log("dropped capture (%.1f mm off, others median %.1f mm)" % (e[worst] * 1000, np.median(e) * 1000))
        del poses[worst], views[worst]
        res = solve_rings(poses, views)
    res["n"] = len(poses)
    return res


def finish_rings(a, poses, views, save_raw=True):
    if len(poses) < 8:
        raise SystemExit("need at least 8 captures, got %d" % len(poses))
    if save_raw:
        raw = os.path.splitext(a.out)[0] + "_captures.json"
        json.dump({"poses": [list(map(float, p)) for p in poses],
                   "views": [{k: list(map(float, v)) for k, v in w.items()} for w in views]},
                  open(raw, "w"), indent=1)
        print("raw captures saved to %s (re-solve offline: python handeye_calib.py --resolve %s)"
              % (raw, raw))
    res = robust_solve(poses, views)
    for w in res["warnings"]:
        print("WARNING: " + w)
    if res["spread"] < 10:
        raise SystemExit("NOT saved: captures need more rotation (tested: translation-only "
                         "captures put the camera offset ~10 cm off)")
    print("residual RMS %.1f mm (per capture: %s)" % (
        res["rms"] * 1000, " ".join("%.1f" % (e * 1000) for e in res["per_view"])))
    print("ring positions in base frame:")
    for c, p in sorted(res["points"].items()):
        print("  %-7s (%.4f, %.4f, %.4f)" % (c, p[0], p[1], p[2]))
    save(a.out, res["T"], {"method": "rings", "rms_mm": round(res["rms"] * 1000, 2),
                           "captures_used": res["n"]})


def kabsch(A, B):
    """R, t minimising |R A + t - B| (rows are points)."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def solve_rings(poses, views, iters=200):
    """poses: TCP poses [x,y,z,rx,ry,rz]; views: list of {colour: p_cam}.
    Returns dict T (T_tcp_cam), points (colour -> base xyz), rms, per_view, warnings."""
    Tb = [pose_to_T(p) for p in poses]
    warnings = []

    # rotation spread: translation-only captures leave the camera offset undetermined
    spread = max(math.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
                 for A in Tb for B in Tb)
    if spread < 15:
        warnings.append("captures differ by only %.0f deg in orientation - tilt the camera "
                        "15-30 deg about different axes, or the result is unreliable" % spread)

    # --- initial guess: rigid motion of the ring set between captures -> Tsai AX = XB
    ref = max(range(len(views)), key=lambda i: len(views[i]))
    Rg, tg, Rt, tt = [], [], [], []
    for i, v in enumerate(views):
        common = sorted(set(v) & set(views[ref]))
        if len(common) < 3:
            continue
        A = np.array([views[ref][c] for c in common])   # "target" coords = ref camera frame
        B = np.array([v[c] for c in common])
        R, t = kabsch(A, B)
        Rg.append(Tb[i][:3, :3]); tg.append(Tb[i][:3, 3])
        Rt.append(R); tt.append(t)
    if len(Rg) < 3:
        raise ValueError("fewer than 3 captures share 3 rings with capture %d" % (ref + 1))
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=cv2.CALIB_HAND_EYE_TSAI)
    if not np.all(np.isfinite(R)) or abs(np.linalg.det(R) - 1) > 1e-3:
        R, t = np.eye(3), np.zeros(3)      # Tsai failed (too little rotation): refine from identity
    X = np.eye(4); X[:3, :3] = R; X[:3, 3] = np.ravel(t)

    # --- refine: alternate (ring points = mean in base) and (X = Kabsch in TCP frame)
    obs = [(i, c, np.asarray(p, float)) for i, v in enumerate(views) for c, p in v.items()]
    for _ in range(iters):
        P = {}
        for i, c, p in obs:
            P.setdefault(c, []).append((Tb[i] @ X @ np.append(p, 1))[:3])
        P = {c: np.mean(v, axis=0) for c, v in P.items()}
        A = np.array([p for _, _, p in obs])
        B = np.array([(np.linalg.inv(Tb[i]) @ np.append(P[c], 1))[:3] for i, c, _ in obs])
        R, t = kabsch(A, B)
        Xn = np.eye(4); Xn[:3, :3] = R; Xn[:3, 3] = t
        step = np.abs(Xn - X).max()
        X = Xn
        if step < 1e-9:
            break

    err = np.array([np.linalg.norm((Tb[i] @ X @ np.append(p, 1))[:3] - P[c]) for i, c, p in obs])
    per_view = [float(np.sqrt(np.mean(err[[k for k, o in enumerate(obs) if o[0] == i]] ** 2)))
                for i in range(len(views))]
    rms = float(np.sqrt(np.mean(err ** 2)))
    med = float(np.median(per_view))
    for i, e in enumerate(per_view):
        if e > max(3 * med, 0.005):
            warnings.append("capture %d is off by %.1f mm (ring bumped / misdetected?) - "
                            "consider redoing it" % (i + 1, e * 1000))
    return dict(T=X, points=P, rms=rms, per_view=per_view, warnings=warnings, spread=spread)


if __name__ == "__main__":
    main()
