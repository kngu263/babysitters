"""Edge-case scenarios for stack.py in the MuJoCo sim.  MUJOCO_GL=egl python3 test_stack.py [name ...]
Each scenario states what *should* happen; the table at the end shows what did."""
import math
import sys
import time

import numpy as np

import stack
from sim_env import RINGS, POLE_XY, SimRobot

ORDER = ["red", "yellow", "green", "blue", "pink"]          # largest -> smallest


def moved(**pos):
    """RINGS with some rings moved: moved(red=(x, y[, z]))."""
    out = []
    for r in RINGS:
        out.append((r[0], r[1], r[2]) + tuple(pos[r[0]]) if r[0] in pos else r)
    return out


def stacked_ok(sim, pole, names=ORDER):
    """Ground truth: every ring on the pole, bottom-to-top in size order."""
    zs = []
    for n in names:
        p = sim.pos(n)
        if np.hypot(*(p[:2] - pole)) > 0.012:
            return False, "%s not on pole (%.3f,%.3f)" % (n, p[0], p[1])
        zs.append(p[2])
    if not all(b > a + 0.01 for a, b in zip(zs, zs[1:])):
        return False, "wrong stacking order, z=%s" % np.round(zs, 3)
    return True, "z=%s" % np.round(zs, 3)


def scenario(name, rings=RINGS, pole=POLE_XY, n=5, expect="done", faults=None, names=ORDER, limits=None, note=""):
    return dict(name=name, rings=rings, pole=pole, n=n, expect=expect, faults=faults or {}, names=names,
                limits=limits, note=note)


SCENARIOS = [
    scenario("nominal"),
    scenario("pole_elsewhere", pole=(0.22, 0.02), rings=[
        ("red", "red", 0.11, -0.18, 0.14), ("yellow", "yellow", 0.10, -0.18, -0.14),
        ("green", "green", 0.09, -0.02, 0.16), ("blue", "blue", 0.08, -0.02, -0.16),
        ("pink", "pink", 0.07, -0.08, 0.0)]),
    scenario("grasp_slips_once", faults=dict(slip_grasps=1)),
    scenario("grasp_always_fails", faults=dict(slip_grasps=99), expect="error"),
    scenario("ring_dropped_in_transit", faults=dict(drop_in_transit=1)),
    scenario("dim_light_x0.6", faults=dict(gain=0.6)),
    scenario("bright_x1.4", faults=dict(gain=1.4)),
    scenario("depth_noise_3mm_15pct_holes", faults=dict(depth_sigma=0.003, depth_dropout=0.15)),
    scenario("ring_half_out_of_view", rings=moved(red=(0.30, 0.0))),
    scenario("ring_touching_another", rings=moved(red=(0.18, 0.057), yellow=(0.18, -0.057))),
    scenario("ring_leaning_on_another", rings=moved(blue=(0.08, 0.0), pink=(0.10, 0.02, 0.03)),
             note="pink drops onto blue and hides it; blue is the larger ring"),
    scenario("no_rings_stack_incomplete", rings=[], expect="error"),
    scenario("four_green_one_pink",
             rings=[("g110", "green", 0.11, 0.18, 0.14), ("g100", "green", 0.10, 0.18, -0.14),
                    ("g90", "green", 0.09, 0.02, 0.16), ("g80", "green", 0.08, 0.02, -0.16),
                    ("pink", "pink", 0.07, 0.08, 0.0)],
             names=["g110", "g100", "g90", "g80", "pink"],
             note="the real set: same-colour rings told apart by size"),
    scenario("no_pole", pole=None, expect="error"),
    scenario("zero_rings_wanted", rings=[], n=0, expect="done", names=[]),
    scenario("sf10_disagrees_by_10cm", faults=dict(sf10_bias=0.10), expect="error",
             note="stands in for a bad hand-eye calibration or wrong --sf10-dz"),
]

# Every hardware API call stack.py / robot_pick.py / handeye_calib.py make, checked against the real libraries.
HW_API = [
    ("rtde_control", "RTDEControlInterface", ["moveL", "moveJ", "stopL", "stopScript", "isProgramRunning", "teachMode", "endTeachMode"]),
    ("rtde_receive", "RTDEReceiveInterface", ["getActualTCPPose", "getActualTCPSpeed", "getActualTCPForce", "getActualQ", "getDigitalInState"]),
    ("rtde_io", "RTDEIOInterface", ["setStandardDigitalOut", "setToolDigitalOut"]),
    ("pyrealsense2", None, ["pipeline", "config", "align", "stream", "format"]),
    ("pyrealsense2", "pipeline", ["start", "stop", "wait_for_frames"]),
    ("pyrealsense2", "stream", ["depth", "color"]),
    ("pyrealsense2", "format", ["z16", "bgr8"]),
    ("pyrealsense2", "device", ["first_color_sensor", "first_depth_sensor"]),
    ("pyrealsense2", "sensor", ["supports", "get_option", "set_option"]),
    ("pyrealsense2", "option", ["enable_auto_white_balance", "white_balance"]),
]


def check_pole_tune():
    """pole_tune.suggest covers the clicked samples, handles red hues wrapping at 0/179,
    and pole_tune.overlaps flags ring colours that would be mistaken for the pole."""
    from pole_tune import overlaps, suggest
    rng = np.random.RandomState(0)
    orange = np.column_stack([rng.randint(10, 18, 200), rng.randint(120, 250, 200), rng.randint(90, 250, 200)])
    bands, smin, vmin = suggest(orange)
    assert bands[0][0] <= 10 and bands[0][1] >= 17 and smin <= 120 and vmin <= 90, (bands, smin, vmin)
    assert "red" in overlaps(bands), overlaps(bands)            # 8..19 touches red's 0..12
    wrapped = np.column_stack([np.r_[rng.randint(0, 5, 100), rng.randint(175, 180, 100)],
                               np.full(200, 200), np.full(200, 200)])
    wb = suggest(wrapped)[0]
    assert len(wb) == 2 and wb[0][0] == 0 and wb[1][1] == 179, wb
    assert overlaps([(88, 92)]) == ["green"] and overlaps([(132, 138)]) == []
    return True, "band suggestion + overlap warning ok"


def run_urrobot_on_sim():
    """Drive the real URRobot class against a fake UR that only answers methods the real
    ur_rtde classes have, with the sim behind it. Catches wrong API use in URRobot itself."""
    import json, os, tempfile, types
    try:
        import rtde_control, rtde_io, rtde_receive
    except ImportError:
        return None, "SKIP ur_rtde not installed"
    import robot_pick
    sim = SimRobot()

    def strict(real, impl):
        class Fake(object):
            def __init__(self, ip):
                pass

            def __getattr__(self, n):
                assert hasattr(real, n), "%s has no method %s" % (real.__name__, n)
                return impl[n]
        return Fake

    grip = lambda pin, v: sim.close_gripper() if v else sim.open_gripper()
    fakes = {
        "rtde_control": types.SimpleNamespace(RTDEControlInterface=strict(rtde_control.RTDEControlInterface, dict(
            moveL=lambda pose, v, a, asynchronous=False: sim._move(pose, False) or True, stopL=lambda a=10.0: None,
            moveJ=lambda q, v, a: True, isProgramRunning=lambda: True,
            stopScript=lambda: None))),
        "rtde_receive": types.SimpleNamespace(RTDEReceiveInterface=strict(rtde_receive.RTDEReceiveInterface, dict(
            getActualTCPPose=sim.pose, getActualTCPSpeed=lambda: [0.0] * 6, getActualTCPForce=lambda: [0.0] * 6,
            getActualQ=lambda: [0.0, -1.2, 1.6, -1.9, -1.57, 0.0],
            getDigitalInState=lambda i: sim.holding()))),
        "rtde_io": types.SimpleNamespace(RTDEIOInterface=strict(rtde_io.RTDEIOInterface, dict(
            setStandardDigitalOut=grip, setToolDigitalOut=grip))),
    }
    saved = {k: sys.modules[k] for k in fakes}
    saved_rs, saved_wait = robot_pick.RealSense, stack.GRIP_WAIT
    sys.modules.update(fakes)
    robot_pick.RealSense = lambda: types.SimpleNamespace(grab=sim.capture, stop=lambda: None)
    stack.GRIP_WAIT = 0
    try:
        h = os.path.join(tempfile.mkdtemp(), "handeye.json")
        json.dump({"T_tcp_cam": np.eye(4).tolist()}, open(h, "w"))
        ur = stack.URRobot("0.0.0.0", h, grip_pin=0, hold_pin=0, gripper="digital")
        ur.pole_hsv = sim.pole_hsv             # the sim camera sees the sim (orange) pole
        ur.grasp_tool = (0.0, 0.0, stack.RING_T / 2)   # sim hand grips at the ring centre, mid-height
        ur.drop_h = None                       # sim: lower onto the stack (a 6 in drop bounces in MuJoCo)
        ur.ring_corr, ur.meas_bias, ur.grasp_tcp_z = None, (0.0, 0.0), None   # real-cell corrections off
        ur.close_view = False
        res = stack.run(ur, 5, log=lambda *_: None)
        ur.stop()
        truth = stacked_ok(sim, np.array(POLE_XY))
        return res["status"] == "done" and truth[0], "%s | %s" % (res["status"], truth[1])
    except Exception as e:
        return False, "CRASH %s: %s" % (type(e).__name__, e)
    finally:
        sys.modules.update(saved)
        robot_pick.RealSense, stack.GRIP_WAIT = saved_rs, saved_wait


def check_hw_api():
    import importlib
    missing = []
    for mod, cls, names in HW_API:
        try:
            obj = importlib.import_module(mod)
        except ImportError:
            return None, "SKIP %s not installed" % mod
        obj = getattr(obj, cls) if cls else obj
        missing += ["%s.%s" % (cls or mod, n) for n in names if not hasattr(obj, n)]
    return not missing, "missing: %s" % missing if missing else "all hardware API names exist"


def check_ring_split():
    """Detector on a synthetic image: two touching same-colour rings must come out as two,
    and a ring with a fake hole (glare spot) on its tube must stay one ring."""
    import cv2
    import realsensetest as rs
    img = np.full((480, 640, 3), 90, np.uint8)                 # grey table
    teal, yellow = (150, 170, 30), (60, 220, 235)              # BGR
    truth = [("green", (200, 240), 70, 18), ("green", (335, 240), 65, 16),   # touching
             ("yellow", (500, 130), 55, 15)]
    for _, c, ro, ri in truth:
        cv2.circle(img, c, ro, teal if c[0] < 400 else yellow, -1)
        cv2.circle(img, c, ri, (90, 90, 90), -1)
    cv2.circle(img, (500 + 35, 130), 6, (90, 90, 90), -1)      # fake hole on the yellow tube
    rings, _ = rs.find_rings(img)
    got = sorted((r["color"], int(r["eo"][0][0]), int(r["eo"][0][1])) for r in rings)
    want = sorted((n, c[0], c[1]) for n, c, _, _ in truth)
    ok = len(got) == len(want) and all(
        g[0] == w[0] and abs(g[1] - w[1]) <= 6 and abs(g[2] - w[2]) <= 6 for g, w in zip(got, want))
    return ok, "found %s" % got


def check_handeye_rings():
    """Ring-based hand-eye solver on synthetic captures with known T_tcp_cam."""
    import cv2
    import handeye_calib as he
    rng = np.random.RandomState(1)

    def T_of(rvec, t):
        T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.array(rvec, float))[0]; T[:3, 3] = t
        return T

    X = T_of([0.05, -0.08, 1.6], [0.06, -0.035, 0.09])       # true camera pose in the TCP frame
    rings = {"red": [0.45, 0.05, 0.0], "green": [0.55, -0.08, 0.0],
             "blue": [0.38, -0.12, 0.0], "yellow": [0.60, 0.10, 0.0]}
    poses, views = [], []
    for k in range(12):
        # camera ~0.4 m above the rings, looking down, tilted up to ~25 deg
        tilt = rng.uniform(-0.45, 0.45, 2)
        Tc = T_of([math.pi + tilt[0], tilt[1], rng.uniform(-0.6, 0.6)],
                  [0.5 + rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), 0.4 + rng.uniform(-0.05, 0.05)])
        Tt = Tc @ np.linalg.inv(X)                               # TCP pose that puts the camera there
        poses.append(list(Tt[:3, 3]) + list(cv2.Rodrigues(Tt[:3, :3])[0].ravel()))
        inv = np.linalg.inv(Tc)
        names = sorted(rings)
        names.pop(k % 4)                                         # one ring missed per view
        views.append({c: (inv @ np.append(rings[c], 1))[:3] + rng.normal(0, 0.0015, 3) for c in names})
    res = he.solve_rings(poses, views)
    dR = math.degrees(np.linalg.norm(cv2.Rodrigues(res["T"][:3, :3].T @ X[:3, :3])[0]))
    dt = np.linalg.norm(res["T"][:3, 3] - X[:3, 3]) * 1000
    ok = dR < 0.5 and dt < 3.0 and not res["warnings"]
    # real-world faults: two rings swapped in one capture, and one ring under two size names
    bad = [dict(v) for v in views]
    a, b = sorted(bad[3])[:2]
    bad[3][a], bad[3][b] = bad[3][b], bad[3][a]
    for k in (5, 6, 9):
        if "red" in bad[k]:
            bad[k]["red 2"] = bad[k].pop("red")
    rob = he.robust_solve(poses, bad, log=lambda *_: None)
    dR2 = math.degrees(np.linalg.norm(cv2.Rodrigues(rob["T"][:3, :3].T @ X[:3, :3])[0]))
    dt2 = np.linalg.norm(rob["T"][:3, 3] - X[:3, 3]) * 1000
    ok = ok and dR2 < 0.5 and dt2 < 3.0 and "red 2" not in rob["points"] and rob["n"] == 11
    return ok, "rot err %.2f deg, trans err %.1f mm, rms %.1f mm; with swap+double name: %.2f deg, %.1f mm %s" % (
        dR, dt, res["rms"] * 1000, dR2, dt2, res["warnings"] or "")


def run_one(sc):
    t = time.time()
    try:
        sim = SimRobot(rings=sc["rings"], pole_xy=sc["pole"], **sc["faults"])
        res = stack.run(sim, sc["n"], log=lambda *_: None)
        pole = np.array(sc["pole"] if sc["pole"] else (0, 0))
        done = res["status"] == "done"
        if sc["expect"] == "done":
            truth = stacked_ok(sim, pole, sc["names"]) if sc["names"] else (True, "")
            ok = done and truth[0]
            detail = "%s | %s" % (res["status"], truth[1])
        elif sc["expect"] == "error":
            ok = res["status"].startswith("error")
            detail = res["status"]
        else:                                                    # done_but_skipped
            gone = [s.split()[0] for s in res["skipped"]]          # ids are "<colour> <size>mm"
            rest = [n for n in sc["names"] if n not in gone]
            truth = stacked_ok(sim, pole, rest)
            ok = res["status"].startswith("error") and truth[0] and bool(res["skipped"])
            detail = "%s | skipped=%s | %s" % (res["status"], res["skipped"], truth[1])
    except Exception as e:                                       # crash = fail
        ok, detail = False, "CRASH %s: %s" % (type(e).__name__, e)
    return ok, detail, time.time() - t


if __name__ == "__main__":
    want = sys.argv[1:]
    rows = []
    ok, detail = check_hw_api()
    if ok is not None:
        rows.append(("hardware_api_names", ok, "", detail, 0))
    print("%-4s %-30s        %s" % ({True: "PASS", False: "FAIL", None: "SKIP"}[ok], "hardware_api_names", detail))
    ok, detail = check_pole_tune()
    rows.append(("pole_tune_logic", ok, "", detail, 0))
    print("%-4s %-30s        %s" % ("PASS" if ok else "FAIL", "pole_tune_logic", detail))
    ok, detail = check_handeye_rings()
    rows.append(("handeye_from_rings", ok, "", detail, 0))
    print("%-4s %-30s        %s" % ("PASS" if ok else "FAIL", "handeye_from_rings", detail))
    ok, detail = check_ring_split()
    rows.append(("ring_split_touching", ok, "", detail, 0))
    print("%-4s %-30s        %s" % ("PASS" if ok else "FAIL", "ring_split_touching", detail))
    ok, detail = run_urrobot_on_sim()
    if ok is not None:
        rows.append(("urrobot_class_on_fake_ur", ok, "", detail, 0))
    print("%-4s %-30s        %s" % ({True: "PASS", False: "FAIL", None: "SKIP"}[ok], "urrobot_class_on_fake_ur", detail), flush=True)
    for sc in SCENARIOS:
        if want and sc["name"] not in want:
            continue
        ok, detail, dt = run_one(sc)
        rows.append((sc["name"], ok, sc["expect"], detail, dt))
        print("%-4s %-30s %5.1fs  expect=%s  %s" % ("PASS" if ok else "FAIL", sc["name"], dt, sc["expect"], detail), flush=True)
    print("\n%d/%d scenarios behaved as expected" % (sum(r[1] for r in rows), len(rows)))
