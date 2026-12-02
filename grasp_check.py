"""Check that the close-up grasp geometry is the same at every wrist turn - NO contact.

    python grasp_check.py --ip 192.168.56.100 [--ring "green 109mm"] [--turns 0,-30,-45,-60,30,45]

For one ring, the camera goes CLOSE_H above it at several wrist turns, re-centres on the hole
each time (exactly as stack.py does before a grasp) and records where the code thinks the hole
is.  The arm turns the wrist only at SAFE_Z and never goes below the close-view height (fingers
about 12 cm above the table) - but the gripper swings around the ring, so keep ~15 cm around the
test ring clear.  Photos go to close_views/, the log to stack_run.log.

How to read the result: with a rigid camera mount and a correct hand-eye calibration, the
measured hole follows  hole(turn) = h0 + R(turn) @ e  exactly (e = a constant calibration offset,
which the taught grasp absorbs).  So:
  * fit residuals < ~1 mm at every turn -> geometry is consistent; a miss then comes from the
    taught grasp offset (re-teach) or from the robot's motion, not from the camera.
  * residuals of several mm at some turns -> something changes with the wrist angle: camera
    mount flexing / loose, or a cable twisting the camera.  Fix the hardware first.
"""
import argparse
import json
import os
import time

import numpy as np

import realsensetest as rs
import stack
from robot_pick import pose_to_T


def fit_rigid(turn_rots, holes):
    """Least squares hole = h0 + (R e)_xy.  Returns h0, e, residual vectors (m)."""
    A, b = [], []
    for R, h in zip(turn_rots, holes):
        A.append([1.0, 0.0, R[0, 0], R[0, 1]])
        A.append([0.0, 1.0, R[1, 0], R[1, 1]])
        b += [h[0], h[1]]
    A, b = np.array(A), np.array(b)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    res = (b - A @ x).reshape(-1, 2)
    return x[:2], x[2:], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", required=True)
    ap.add_argument("--handeye", default="handeye.json")
    ap.add_argument("--ring", help='ring id from the scan, e.g. "green 109mm" (default: largest)')
    ap.add_argument("--turns", default="0,-30,-45,-60,30,45", help="wrist turns, deg")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    turns = [int(t) for t in a.turns.split(",")]

    logf = open("stack_run.log", "a")
    logf.write("\n==== %s  grasp_check %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), a.turns))

    def log(s):
        print(s)
        logf.write("%s %s\n" % (time.strftime("%H:%M:%S"), s))
        logf.flush()

    robot = stack.URRobot(a.ip, a.handeye, home_q=stack.HOME_Q_DEG)
    if os.path.exists("taught_close.json"):
        tc = json.load(open("taught_close.json"))
        robot.close_grip, robot.grasp_tcp_z = tuple(tc["CLOSE_GRIP_TOOL"]), tc["GRASP_TCP_Z"]
    try:
        if not a.yes and input("Arm will move: HOME, then hover over one ring at turns %s deg. "
                               "Keep 15 cm around that ring clear, e-stop in reach. Go? [y/N] "
                               % turns).lower() != "y":
            return
        robot.go_home_joints()
        robot.home()
        loose, pole = stack.scan(robot, 5, log, rs.RingIds())
        if a.ring:
            cand = [r for r in loose if r["id"] == a.ring]
            if not cand:
                log("ring %r not found; loose rings: %s" % (a.ring, [r["id"] for r in loose]))
                return
            ring = cand[0]
        else:
            ring = max(loose, key=lambda r: r["d"])
        ring = dict(ring, xyz=np.array(list(robot.true_xy(ring["xyz"])) + [ring["xyz"][2]]))
        log("testing %s at %s" % (ring["id"], np.round(ring["xyz"], 3)))
        cam = robot.T_tcp_cam[:3, 3]
        G = np.array([robot.close_grip[0] - cam[0], robot.close_grip[1] - cam[1], 0.0])
        rows = []
        for t in turns:
            rot = stack.turn_z(stack.down_rot(robot.look), t)
            R = pose_to_T([0, 0, 0] + list(rot))[:3, :3]
            p = robot.pose()
            robot.move_l([p[0], p[1], max(stack.SAFE_Z, p[2])] + list(p[3:]))   # up first
            cb = R @ cam
            robot.move_l([ring["xyz"][0] - cb[0], ring["xyz"][1] - cb[1], stack.SAFE_Z] + list(rot))  # turn high
            g = stack._close_up_grasp(robot, ring, rot, rot, log)
            if g is None:
                log("  turn %+d: ring not found - skipped" % t)
                continue
            hole = g[:2] - (R @ G)[:2]
            rows.append((t, R, hole, g))
            log("  turn %+4d: hole (%.4f, %.4f)  grasp target (%.4f, %.4f)" % (t, hole[0], hole[1], g[0], g[1]))
        p = robot.pose()
        robot.move_l([p[0], p[1], max(stack.SAFE_Z, p[2])] + list(p[3:]))
        robot.home()
        if len(rows) < 3:
            log("too few turns measured (%d) - nothing to conclude" % len(rows))
            return
        h0, e, res = fit_rigid([r[1] for r in rows], [r[2] for r in rows])
        holes = np.array([r[2] for r in rows])
        log("raw hole positions spread %.1f mm (max distance from their mean)" % (
            1000 * np.max(np.linalg.norm(holes - holes.mean(axis=0), axis=1))))
        log("rigid fit: constant calibration offset |e| = %.1f mm" % (1000 * np.linalg.norm(e)))
        for (t, _, _, _), r in zip(rows, res):
            log("  turn %+4d: fit residual %.1f mm" % (t, 1000 * np.linalg.norm(r)))
        worst = 1000 * np.max(np.linalg.norm(res, axis=1))
        if worst < 1.0:
            log("VERDICT: geometry consistent across turns (worst %.1f mm). Misses come from the taught "
                "grasp offset or the robot's motion - re-teach the grasp." % worst)
        else:
            log("VERDICT: geometry changes with the wrist turn (worst %.1f mm) - check the camera mount "
                "(loose / flexing) and cables pulling on it." % worst)
    except stack.Abort as e:
        log("aborted: %s" % e)
    finally:
        robot.stop()
        logf.close()


if __name__ == "__main__":
    main()
