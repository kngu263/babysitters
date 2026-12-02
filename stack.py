"""Stack rings on a pole, largest first, with a wrist-camera UR5 (or the MuJoCo sim).

Real:  python3 stack.py --ip 192.168.0.10 --rings 5 [--grip-pin 0] [--hold-pin 0] [--tool-io]
                        [--sf10 --sf10-dz 0.12]
Sim:   MUJOCO_GL=egl python3 stack.py --sim
Freedrive the UR5 to a pose looking straight down at table + pole + rings first; that
pose is HOME/look. Needs handeye.json from handeye_calib.py, made with the SAME TCP
(gripper centre) that is set on the pendant now.

State machine per cycle: SCAN -> DETECT -> SELECT(largest loose ring) -> LOCALIZE ->
APPROACH(refine) -> GRASP -> LIFT -> TRANSPORT -> PLACE -> RELEASE -> HOME -> VERIFY.
Not implemented (needs your gripper/force interface): force/contact stop while placing,
gripper-width grasp check (a digital input is used if --hold-pin is given), RECOVER motion.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

import realsensetest as rs
from robot_pick import cam_to_base, pose_to_T

rs.FRONT_GLASS_OFFSET = 0.0   # hand-eye calibration measures from the optical centre, not the glass

# ---- tune for your cell (robot base frame, metres) ----
RING_T = 0.016          # ring thickness (stack height per ring)
# GRASP MODEL, fitted to two grasps taught by hand 2026-12-01 (taught_model.json):
#   grasp TCP = measured ring top-centre + MEAS_BIAS_XY + R_tool @ GRASP_TOOL
# GRASP_TOOL: TCP minus ring top-centre in the TOOL frame (tool z points down, so +z = lower).
# MEAS_BIAS_XY: the camera puts rings/pole this far (base x, y) from where they really are
# (calibration/depth bias; the same correction is applied to the pole).
# Valid for the 3D circle-fit centre (HOLE_CENTRE = False) the samples were measured with.
GRASP_TOOL = (-0.0405, -0.0032, -0.0061)
MEAS_BIAS_XY = (0.0315, -0.0087)   # pole only: the drop (PLACE_CORR_TOOL) was taught with this
# RINGS: fitted to THREE taught grasps (2.8 mm worst residual):
#   true xy = measured + RING_B0 + RING_SCALE * (measured - RING_CENTRE)
# i.e. positions read ~6 % too far from the HOME camera axis (depth reads ~6 % long).
RING_B0 = (0.0229, -0.0061)
RING_SCALE = -0.0609
RING_CENTRE = (0.080, -0.511)      # HOME camera position (base x, y)
CLOSE_H = 0.25                     # m, camera height above the ring for the close-up view
RECENTRE_PX = 15                   # close view: hole further than this from the image centre ->
RECENTRE_TRIES = 2                 # move the camera over it and measure again (at most this often)
# CLOSE_GRIP_TOOL: grasp TCP minus the close-view TCP, in the tool frame, when the ring's hole
# is exactly on the camera axis.  Start value = camera offset + GRASP_TOOL; --teach-grasp
# refines it (taught_close.json) and it is then a constant for every ring and table spot.
CLOSE_GRIP_TOOL = None             # None = derive from the hand-eye calibration + GRASP_TOOL
GRASP_TCP_Z = 0.0158               # m, TCP height when grasping a ring lying on the table (taught:
                                   # 15-16.5 mm every time; the camera's ring heights scatter ~9 mm)
POLE_DISC_R = 0.065      # m, radius of the pole's red base disc (keep the gripper off it)
GRIPPER_REACH = 0.03     # m the gripper extends beyond the TCP point (away from the ring)
FINGER_HALF_W = 0.015    # m half width of the strip the fingers/gripper cover
OBSTACLE_H = 0.010       # m above the table: taller than this in the gripper's path = blocked
SIDE_CLEAR = 0.012       # m clearance wanted between that strip and other rings / the pole disc
MAX_TURN = 30            # deg; largest wrist turn for a grasp.  The taught grasp offset (0 and -30 deg)
                         # misses by ~3 mm at -45/-60 deg (grasp_check, 2026-12-01); raise this after
                         # re-teaching the grasp.  If no side within +-MAX_TURN is clear, the clearest
                         # one is used (the force-guarded descent still stops on contact).
SMALL_RING_D = 0.075     # m; rings smaller than this (the pink one) ...
SMALL_DROP_CLEAR = 0.025 # ... are released with their bottom this far above the measured pole tip
DROP_H = 0.1524          # m (6 in): ring bottom above the pole base when it is dropped
PLACE_CORR_TOOL = (0.0, 0.0)   # m, tool x/y: taught correction of the drop position (hand-adjusted)
RELEASE_MARGIN = 0.01   # ring bottom this far above the stack when released
REFINE_Z = 0.35         # TCP height of the approach above a ring
SAFE_Z = 0.30           # carry height
STACK_R = 0.03          # ring centre this close to the pole = threaded on it (rings on the pole are
                        # concentric; 7.5 cm counted a ring lying 5 cm beside the pole as stacked)
SEAT_TOL = 0.010        # stack-top height tolerance in VERIFY
# Red pole (clicked HSV 179,246,188 on the real D435).  Hue wraps at 179/0.  Kept above the
# pink ring (H ~165-167) and S >= 150 keeps out the warm-black table (H ~2 but S 70-115).
# Re-tune with pole_tune.py (click lit side, shaded side, base).  The sim's pole is orange
# and uses SimRobot.pole_hsv instead.
POLE_BAND, POLE_SMIN, POLE_VMIN = [(0, 8), (173, 179)], 150, 60
POLE_MIN_PX = 60
MAX_FAILS = 3           # per ring
EDGE_PX = 40            # ring-coloured pixels on the image border that count as 'ring cut off'
HOLE_CENTRE = False     # ring centre from the hole ellipse in the image (False: 3D circle fit)
RING_D_RANGE = (0.05, 0.13)   # m; detections outside this diameter range are not rings
ON_TABLE_MIN_Z = -0.05  # m; ring tops below this are bad depth (one read -0.956 m)
ON_TABLE_MAX_Z = 0.020  # m; a ring whose top is higher than this is sitting on the stack, not the table
NEAR_POLE_R = 0.06       # m; rings closer than this to the pole are never picked
SAME_RING = 0.03        # m; same colour this close in two views = the same ring
SCAN_OFFSETS = [(0, 0), (0.12, 0), (-0.12, 0), (0, 0.1), (0, -0.1)]   # extra views if needed
SPEED = 0.08            # m/s, normal moves        (override: --speed)
SLOW = 0.03             # m/s, final grasp / place (override: --slow); must be < SPEED
ACCEL = 0.25            # m/s^2                    (override: --accel).  Very low values
                        # (~0.02) themselves trigger C204 "path sanity / not ramped down".
STOP_DECEL = 0.5        # m/s^2 ramp-down when stopping (Ctrl+C / error) - gentle, not abrupt
# HOME: joint angles (deg, base..wrist3) the arm goes to at the start of every run, by a
# joint move (no straight-line singularity on the way).  Measured on the real cell
# 2026-12-01: TCP (0.098, -0.561, 0.367), elbow 74 deg, sees all rings + the pole.
# --home-here keeps the old behaviour (home = wherever the arm is at start).
HOME_Q_DEG = [88, -79, 74, -82, -95, -32]
HOME_JOINT_SPEED, HOME_JOINT_ACCEL = 0.5, 0.5     # rad/s, rad/s^2
MIN_ELBOW = 0.45        # rad (~25 deg); start pose must have the elbow bent at least this much
GRIP_WAIT = 0.6         # s for the gripper to open/close
CONTACT_N = 20.0        # N; guarded descents stop when the tool force changes by more than this
GUARD_SPEED = 0.01      # m/s for guarded descents
SF10_TOL = 0.03         # SF10 vs expected table distance (SF10 resolution is 1 cm)


class Abort(Exception):
    pass


def down_rot(pose):
    """Rotation vector with the tool z axis pointing straight down, keeping the yaw of `pose`."""
    R = pose_to_T(pose)[:3, :3]
    x = R[:, 0] - R[:, 0][2] * np.array([0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = R[:, 1] - R[:, 1][2] * np.array([0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    Rd = np.column_stack([x, np.cross(z, x), z])
    return list(cv2.Rodrigues(Rd)[0].ravel())


class Robot(object):
    """Interface. Subclasses implement _move, capture, pose, open_gripper, close_gripper, holding,
    and optionally range() (SF10 distance in m, None = no sensor)."""
    T_tcp_cam = np.eye(4)
    look = None                              # TCP pose that sees the whole table
    grasp_tool = (0.0, 0.0, RING_T / 2)      # TCP - ring top-centre, tool frame (URRobot: GRASP_TOOL)
    meas_bias = (0.0, 0.0)                   # camera position bias, base x/y (URRobot: MEAS_BIAS_XY)
    ring_corr = None                         # (b0, scale, centre) for ring positions (URRobot: RING_*)
    close_view = False                       # URRobot: re-measure each ring from straight above
    close_grip = None                        # CLOSE_GRIP_TOOL (tool x, y)
    teach_grasp = False
    grasp_tcp_z = None                       # fixed grasp TCP height (URRobot: GRASP_TCP_Z)

    def true_xy(self, m):
        """Measured ring xy -> real xy."""
        m = np.asarray(m[:2], float)
        if self.ring_corr is None:
            return m + np.array(self.meas_bias)
        b0, s, c = self.ring_corr
        return m + np.array(b0) + s * (m - np.array(c))

    def meas_xy(self, t_):
        """Real xy -> where the camera sees it (inverse of true_xy)."""
        t_ = np.asarray(t_[:2], float)
        if self.ring_corr is None:
            return t_ - np.array(self.meas_bias)
        b0, s, c = self.ring_corr
        return np.array(c) + (t_ - np.array(b0) - np.array(c)) / (1.0 + s)
    drop_h = None                            # None: lower onto the stack; else drop from this height
    place_corr = (0.0, 0.0)                  # taught ring-vs-pole correction, tool x/y (m)
    stack_ref = None                         # measured top of the first ring on the pole
    stack_before = None                      # stack height in the HOME view before this placement

    def release_gripper(self):
        self.open_gripper()
    marks = {}                               # name -> base-frame xyz, drawn by the live view
    home_view = None                         # (depth, intr, pose) of the last HOME photo
    sf10_dz = 0.0                            # SF10 sits this far above the TCP along the tool axis

    def range(self):
        return None

    def move_l(self, pose, slow=False):
        self._move(list(pose), slow)

    def home(self):
        self.move_l(self.look)

    def move_l_guarded(self, pose, contact_ok=False):
        """Slow final descent; real robot: stops on contact (Abort, or returns True if contact_ok)."""
        self.move_l(pose, slow=True)
        return False


class RobotiqGripper(object):
    """Robotiq 2-finger gripper through the Robotiq URCap's socket on the robot (port 63352).
    POS 0 = fully open, 255 = fully closed.  OBJ: 1/2 = stopped on an object (holding),
    3 = reached the position with nothing in between."""

    def __init__(self, ip, speed=150, force=100):
        import socket
        self.sock = socket.create_connection((ip, 63352), timeout=3.0)
        self.speed, self.force = speed, force
        # The URCap addresses grippers by ID (this cell's is 2, not the default): select the
        # first one it reports, e.g. "SID [2]", or every GET answers "?".
        ids = [s for s in self._q("GET SID").replace("[", " ").replace("]", " ").replace(",", " ").split()[1:]
               if s.isdigit()]
        if ids:
            self._q("SET SID %s" % ids[0])

    def _q(self, cmd):
        self.sock.sendall((cmd + "\n").encode())
        return self.sock.recv(1024).decode().strip()

    def _get(self, var):
        v = self._q("GET " + var).split()[-1]
        if v == "?":
            raise Abort("Robotiq gripper not responding (GET %s -> ?): activate it on the pendant "
                        "(UR+ toolbar) and check Installation > Tool I/O is controlled by Robotiq" % var)
        return int(v)

    def activate(self):
        if self._get("ACT") == 1 and self._get("STA") == 3:
            return
        self._q("SET ACT 1")
        t = time.time()
        while self._get("STA") != 3:
            if time.time() - t > 15:
                raise Abort("Robotiq gripper did not finish activating")
            time.sleep(0.2)
        self._q("SET GTO 1")

    def move(self, pos, timeout=5.0):
        self._q("SET SPE %d" % self.speed)
        self._q("SET FOR %d" % self.force)
        self._q("SET POS %d" % pos)
        self._q("SET GTO 1")
        t = time.time()
        # For ~0.15 s after a command the gripper still reports the OLD request and "done"
        # (OBJ 3): wait until it echoes the new target (PRE) before trusting OBJ.
        while self._get("PRE") != pos:
            if time.time() - t > 2.0:
                raise Abort("Robotiq gripper did not accept POS %d" % pos)
            time.sleep(0.02)
        time.sleep(0.05)
        while self._get("OBJ") == 0:               # 0 = still moving
            if time.time() - t > timeout:
                raise Abort("Robotiq gripper move timed out")
            time.sleep(0.05)

    def holding(self):
        return self._get("OBJ") in (1, 2)

    def close(self):
        self.sock.close()


class URRobot(Robot):
    def __init__(self, ip, handeye, grip_pin=0, hold_pin=None, tool_io=False, sf10=False, sf10_dz=0.0,
                 home_q=None, gripper="robotiq"):
        from rtde_control import RTDEControlInterface as Ctl
        from rtde_io import RTDEIOInterface as IO
        from rtde_receive import RTDEReceiveInterface as Rcv
        from robot_pick import RealSense
        self.T_tcp_cam = np.array(json.load(open(handeye))["T_tcp_cam"])
        self.cam = RealSense()
        self.rcv, self.ctl, self.io = Rcv(ip), Ctl(ip), IO(ip)
        self.grip_pin, self.hold_pin, self.tool_io = grip_pin, hold_pin, tool_io
        self.robotiq = None
        if gripper == "robotiq":
            self.robotiq = RobotiqGripper(ip)
            self.robotiq.activate()
        self.sf10, self.sf10_dz = sf10, sf10_dz
        self.home_q = home_q
        self.grasp_tool = GRASP_TOOL
        self.meas_bias = MEAS_BIAS_XY
        self.ring_corr = (RING_B0, RING_SCALE, RING_CENTRE)
        self.grasp_tcp_z = GRASP_TCP_Z
        self.close_view = True
        self.close_grip = (CLOSE_GRIP_TOOL if CLOSE_GRIP_TOOL is not None else
                           (self.T_tcp_cam[0, 3] + GRASP_TOOL[0], self.T_tcp_cam[1, 3] + GRASP_TOOL[1]))
        self.drop_h = DROP_H
        self.place_corr = PLACE_CORR_TOOL
        self.look = list(self.rcv.getActualTCPPose())
        elbow = self.rcv.getActualQ()[2]
        if home_q is None and abs(elbow) < MIN_ELBOW:   # with HOME, moveJ fixes the start pose
            self.stop()
            raise SystemExit(
                "Start pose has the elbow almost straight (%.0f deg). Near this singularity the UR "
                "protective-stops on the first straight-line move (C204 path sanity / C153 elbow "
                "collision). Freedrive to a look pose with the elbow bent > %.0f deg (camera nearer "
                "the base / lower), then start again." % (math.degrees(elbow), math.degrees(MIN_ELBOW)))

    def go_home_joints(self):
        """Joint move to HOME (start of the run); HOME's TCP pose becomes the look pose."""
        if self.home_q is None:
            return
        p = self.pose()
        if p[2] < SAFE_Z - 0.02:                 # starting low (e.g. fingers around a ring): up first
            p[2] = SAFE_Z
            self._move(p, slow=True)
        q = [math.radians(d) for d in self.home_q]
        if not self.ctl.moveJ(q, HOME_JOINT_SPEED, HOME_JOINT_ACCEL):
            raise Abort("moveJ to HOME failed (protective stop?)")
        self.look = list(self.rcv.getActualTCPPose())

    def move_l_guarded(self, pose, contact_ok=False):
        """Descend at GUARD_SPEED watching the tool force.  On contact: stop, then return True if
        contact_ok (placing: the ring has landed) else Abort (grasping: a finger hit something).
        Returns False when the target was reached without contact."""
        f0 = np.array(self.rcv.getActualTCPForce()[:3])
        if not self.ctl.moveL(list(pose), GUARD_SPEED, ACCEL, True):      # asynchronous
            raise Abort("guarded moveL refused at %s" % np.round(pose, 3))
        t = time.time()
        time.sleep(0.1)
        while True:
            df = np.linalg.norm(np.array(self.rcv.getActualTCPForce()[:3]) - f0)
            if df > CONTACT_N:
                self.ctl.stopL(2.0)
                if contact_ok:
                    time.sleep(0.2)
                    return True
                raise Abort("contact (%.0f N) at z %.3f, %.0f mm above target - finger hit something"
                            % (df, self.pose()[2], 1000 * (self.pose()[2] - pose[2])))
            if np.linalg.norm(np.array(self.pose()[:3]) - pose[:3]) < 0.001 and \
                    np.linalg.norm(self.rcv.getActualTCPSpeed()[:3]) < 0.002:
                return False
            if not self.ctl.isProgramRunning():
                raise Abort("robot program stopped during guarded move (protective stop?)")
            if time.time() - t > 30:
                self.ctl.stopL(2.0)
                raise Abort("guarded move timed out")
            time.sleep(0.01)

    def teach_grasp_pose(self, planned, rot, log, flag="grasp_go"):
        """Teach mode above the first grasp: the user puts the fingers around the ring wall exactly
        as they should grip, then the file `flag` is created.  Learns CLOSE_GRIP_TOOL + GRASP_TCP_Z
        (taught_close.json) from the close view of this ring, and leaves the arm there to grip."""
        if os.path.exists(flag):
            os.remove(flag)
        log("TEACH GRASP: put the fingers around the ring wall exactly as they should grip, then say so")
        self.ctl.teachMode()
        t = time.time()
        while not os.path.exists(flag):
            if time.time() - t > 900:
                self.ctl.endTeachMode()
                raise Abort("grasp teaching timed out")
            time.sleep(0.2)
        os.remove(flag)
        self.ctl.endTeachMode()
        time.sleep(0.5)
        if not self.ctl.isProgramRunning():
            self.ctl.reconnect()
        now = np.array(self.pose()[:3])
        view, R, o_tool = self.close_view_ctx
        shift = R.T @ (now - view)
        self.close_grip = (float(shift[0] - o_tool[0]), float(shift[1] - o_tool[1]))
        self.grasp_tcp_z = float(now[2])
        json.dump({"CLOSE_GRIP_TOOL": list(self.close_grip), "GRASP_TCP_Z": self.grasp_tcp_z},
                  open("taught_close.json", "w"), indent=1)
        log("taught grasp: CLOSE_GRIP_TOOL=(%.4f, %.4f) GRASP_TCP_Z=%.4f (moved %s mm from the plan)" % (
            self.close_grip[0], self.close_grip[1], self.grasp_tcp_z, np.round((now - planned[:3]) * 1000, 1).tolist()))
        self.teach_grasp = False

    def teach_drop_pose(self, planned, rot, log, flag="drop_go"):
        """Teach mode at the drop hover: the user pushes the arm until the ring sits right over the
        pole, then creates the file `flag` (Claude does this when told).  The change is stored as
        PLACE_CORR_TOOL (x/y) + DROP_H (height) in taught_place.json and used from now on."""
        import os
        if os.path.exists(flag):
            os.remove(flag)
        log("TEACH: push the arm so the ring is right over the pole, then say so")
        self.ctl.teachMode()
        t = time.time()
        while not os.path.exists(flag):
            if time.time() - t > 900:
                self.ctl.endTeachMode()
                raise Abort("drop teaching timed out")
            time.sleep(0.2)
        os.remove(flag)
        self.ctl.endTeachMode()
        now = np.array(self.pose()[:3])
        R = pose_to_T([0, 0, 0] + list(rot))[:3, :3]
        d_tool = R.T @ (now - np.array(planned[:3]))
        self.place_corr = (self.place_corr[0] + d_tool[0], self.place_corr[1] + d_tool[1])
        self.drop_h += now[2] - planned[2]
        json.dump({"PLACE_CORR_TOOL": list(map(float, self.place_corr)), "DROP_H": float(self.drop_h)},
                  open("taught_place.json", "w"), indent=1)
        log("taught: PLACE_CORR_TOOL=(%.4f, %.4f)  DROP_H=%.4f  (moved %s mm)" % (
            self.place_corr[0], self.place_corr[1], self.drop_h, np.round((now - planned[:3]) * 1000, 1).tolist()))
        self.teach_drop = False
        time.sleep(0.5)
        if not self.ctl.isProgramRunning():      # leaving teach mode can stop the RTDE script
            self.ctl.reconnect()
        Rn = pose_to_T(self.pose())[:3, :3]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R.T @ Rn) - 1) / 2))))
        if tilt > 2.0:                           # pushed crooked: square the tool up, same spot
            self.move_l(list(now) + list(rot))
        return now

    def start_vision(self, log_lines):
        """Live camera window: detections, pole mask, and where the arm is heading."""
        self.cam.start_viewer(make_overlay(self, log_lines), "stack.py vision")

    def _move(self, pose, slow):
        if not self.ctl.moveL(pose, SLOW if slow else SPEED, ACCEL):   # False on protective stop / no IK
            raise Abort("moveL failed at %s (protective stop or unreachable?)" % np.round(pose, 3))

    def capture(self):
        return self.cam.grab()

    def pose(self):
        return list(self.rcv.getActualTCPPose())

    def _grip(self, closed):
        if self.tool_io:                    # gripper wired to the wrist tool connector
            self.io.setToolDigitalOut(self.grip_pin, closed)
        else:                               # gripper wired to the control box
            self.io.setStandardDigitalOut(self.grip_pin, closed)
        time.sleep(GRIP_WAIT)

    def open_gripper(self, width=None):     # width ignored: fully open
        if self.robotiq:
            self.robotiq.move(0)
        else:
            self._grip(False)

    def release_gripper(self):
        """Open only ~6 mm: the inner finger is in the ring's hole next to the pole."""
        if self.robotiq:
            self.robotiq.move(max(self.robotiq._get("POS") - 16, 0))
        else:
            self._grip(False)

    def close_gripper(self):
        if self.robotiq:
            self.robotiq.move(255)              # stops on the ring wall -> OBJ 2
        else:
            self._grip(True)

    def holding(self):
        if self.robotiq:
            return self.robotiq.holding()
        if self.hold_pin is None:           # shortcut: no feedback, assume success; upgrade: wire a sensor
            return True
        return bool(self.rcv.getDigitalInState(self.hold_pin + (16 if self.tool_io else 0)))  # tool DI = bits 16-17

    def range(self):
        if not self.sf10:
            return None
        import sf10
        d = sf10.get_distance()
        if d is None:
            raise Abort("SF10 gave no reading")
        return d

    def stop(self):
        # Ramp the arm down BEFORE ending the robot program: stopScript() during a motion
        # gives "Program contains motions that are not ramped correctly down".
        try:
            self.ctl.stopL(STOP_DECEL)
            t = time.time()
            while (np.linalg.norm(self.rcv.getActualTCPSpeed()[:3]) > 0.001
                   and time.time() - t < 3.0):
                time.sleep(0.02)
            self.ctl.stopScript()
        except Exception as e:              # still release the camera / SF10
            print("warning: robot stop: %s" % e)
        self.cam.stop()
        if self.robotiq:
            self.robotiq.close()
        if self.sf10:
            import sf10
            sf10.close()


# ------------------------------------------------------------------ vision
def deproj(u, v, z, intr):
    fx, fy, cx, cy = intr
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])


def look_for_rings(robot, bgr, depth, intr, ids):
    """Non-partial rings in base frame + whether any ring is cut by the image border.
    Each ring gets an id "<colour> <diameter>mm" (several rings may share a colour)."""
    pose = robot.pose()
    rings, masks = rs.find_rings(bgr)
    partial = any(r["partial"] and not r["reflection"] for r in rings)
    for m in masks.values():                 # a ring mostly out of view shows no hole: any sizeable
        edge = np.concatenate([m[:3].ravel(), m[-3:].ravel(), m[:, :3].ravel(), m[:, -3:].ravel()])
        partial = partial or int((edge > 0).sum()) > EDGE_PX   # ring-coloured patch at the edge counts
    out = []
    for r, p, key, _ in ids.identify(rings, depth, intr):
        if p is not None:
            # same colour+size twice in one view: still usable, positions keep them apart
            key = key or ids.label(r["color"], p["outer_d"])
            # Centre = the HOLE's ellipse centre in the colour image (sub-pixel; the inner finger
            # must hit a 30 mm hole) on the ring-top depth - not the noisy 3D circle fit.
            if HOLE_CENTRE:
                u, v = r["ei"][0]
                z = p["depth"]
                pc = np.array([(u - intr[2]) * z / intr[0], (v - intr[3]) * z / intr[1], z])
            else:
                pc = p["centre"]
            out.append(dict(id=key, color=r["color"], d=float(p["outer_d"]), d_in=float(p["inner_d"]),
                            xyz=cam_to_base(pose, robot.T_tcp_cam, pc)))
    return out, partial


def look_for_pole(robot, bgr, depth, intr):
    """dict(xy, base_z, u, v, depth, mask) or None. base_z = table/base-disk surface."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    band, smin, vmin = getattr(robot, "pole_hsv", None) or (POLE_BAND, POLE_SMIN, POLE_VMIN)
    mask = rs.color_mask(hsv, band, smin, vmin)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:                                # the pole = the largest red blob, not every red pixel
        mask = np.where(lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)
        x, y, w, h = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
        if x <= 2 or y <= 2 or x + w >= mask.shape[1] - 2 or y + h >= mask.shape[0] - 2:
            return None                      # cut off by the image edge: position would be wrong
    vs, us = np.nonzero((mask > 0) & (depth > 0.1))
    if len(us) < POLE_MIN_PX:
        return None
    z = depth[vs, us]
    ztop = float(np.percentile(z, 2))
    near = z < ztop + 0.015                  # pole top only: stacked rings hide the base asymmetrically
    if near.sum() < 20:
        return None
    u, v = us[near].mean(), vs[near].mean()
    zb = float(np.percentile(z, 90))         # farthest = base disk
    pose = robot.pose()
    p = cam_to_base(pose, robot.T_tcp_cam, deproj(u, v, ztop, intr))
    pb = cam_to_base(pose, robot.T_tcp_cam, deproj(u, v, zb, intr))
    return dict(xy=p[:2], base_z=float(pb[2]), top_z=float(p[2]), u=u, v=v, depth=zb, mask=mask)


def stack_top_z(robot, depth, intr, pole, radius=0.055):
    """Base-frame height of the highest non-pole surface within `radius` of the pole."""
    H, W = depth.shape
    rpx = radius * intr[0] / pole["depth"]
    disc = np.zeros((H, W), np.uint8)
    cv2.circle(disc, (int(pole["u"]), int(pole["v"])), int(rpx), 255, -1)
    sel = (disc > 0) & (pole["mask"] == 0) & (depth > 0.1)
    if sel.sum() < 50:
        return None
    d = float(np.percentile(depth[sel], 10))
    return float(cam_to_base(robot.pose(), robot.T_tcp_cam, deproj(pole["u"], pole["v"], d, intr))[2])


def make_overlay(robot, log_lines):
    """annotate(bgr, depth, intr) for the live view.

    Green/grey outlines = rings found now (grey = cut by the image edge), red tint = pole mask,
    yellow cross = where the code thinks the target ring / pole is (from the hand-eye
    calibration).  If the cross is not on the ring, the calibration is off."""
    def annotate(bgr, depth, intr):
        out = bgr.copy()
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        band, smin, vmin = getattr(robot, "pole_hsv", None) or (POLE_BAND, POLE_SMIN, POLE_VMIN)
        m = rs.color_mask(hsv, band, smin, vmin) > 0
        out[m] = (out[m] * 0.4 + np.array([0, 0, 153])).astype(np.uint8)
        rings, _ = rs.find_rings(bgr)
        for r in rings:
            c = (128, 128, 128) if (r["partial"] or r["reflection"]) else (0, 255, 0)
            cv2.drawContours(out, [r["outer"]], -1, c, 2)
            p = None if r["partial"] else rs.ring_pose(r, depth, intr)
            txt = r["color"] + (" %dmm" % round(p["outer_d"] * 1000) if p else "")
            x, y = r["bbox"][:2]
            cv2.putText(out, txt, (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(out, txt, (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
        T_cam = pose_to_T(robot.pose()) @ robot.T_tcp_cam
        inv = np.linalg.inv(T_cam)
        for name, xyz in list(robot.marks.items()):
            pc = (inv @ np.append(xyz, 1.0))[:3]
            if pc[2] < 0.03:
                continue
            u = int(round(pc[0] * intr[0] / pc[2] + intr[2]))
            v = int(round(pc[1] * intr[1] / pc[2] + intr[3]))
            cv2.drawMarker(out, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(out, name, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(out, name, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        for k, line in enumerate(list(log_lines)[-4:]):
            y = out.shape[0] - 10 - 18 * (len(log_lines[-4:]) - 1 - k)
            cv2.putText(out, line[:90], (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(out, line[:90], (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        return out
    return annotate


# ------------------------------------------------------------------ cycle
def scan(robot, need, log, ids):
    """Photo from HOME (no move - the arm is already there).  Extra views only if the pole is
    missing, or fewer than `need` rings were seen AND some ring is cut off at the image edge."""
    seen, pole, moved = [], None, False
    robot.stack_before = None
    for k, (dx, dy) in enumerate(SCAN_OFFSETS):
        if k:
            q = list(robot.look)
            q[0] += dx
            q[1] += dy
            robot.move_l(q)
            moved = True
        bgr, depth, intr = robot.capture()
        if k == 0:
            robot.home_view = (depth, intr, robot.pose())   # height map for choose_side
        rings, partial = look_for_rings(robot, bgr, depth, intr, ids)
        p = look_for_pole(robot, bgr, depth, intr)
        if p is not None and pole is None:   # first view that sees the pole: VERIFY uses this view
            p["view"] = (dx, dy)
            robot.stack_before = stack_top_z(robot, depth, intr, p, 0.055)
        junk = [r for r in rings if not (RING_D_RANGE[0] <= r["d"] <= RING_D_RANGE[1])
                or r["xyz"][2] < ON_TABLE_MIN_Z]
        for r in junk:                       # impossible size / far below the table: bad detection
            log("  ignoring implausible detection %s at %s" % (r["id"], np.round(r["xyz"], 3)))
        rings = [r for r in rings if r not in junk]
        rings = [r for r in rings if r["xyz"][2] < ON_TABLE_MAX_Z]   # raised = on the stack, even if
                                             # the top ring hides the pole tip
        if p is not None:                    # rings threaded on the pole, judged in THIS view (the
            rings = [r for r in rings        # position error away from HOME is the same for both)
                     if np.hypot(*(r["xyz"][:2] - p["xy"])) > STACK_R]
        pole = pole or p
        new = 0
        for r in rings:                      # same ring seen in two views -> keep the first
            if not any(s["color"] == r["color"] and np.hypot(*(s["xyz"][:2] - r["xyz"][:2])) < SAME_RING
                       for s in seen):
                seen.append(r)
                new += 1
        loose = [r for r in seen if pole is None or np.hypot(*(r["xyz"][:2] - pole["xy"])) > STACK_R]
        log("  scan view %d: %d loose ring(s) %s, partial=%s, pole=%s" % (
            k, len(loose), [r["id"] for r in loose], partial, pole is not None))
        if pole is not None and (len(loose) >= need or not partial or (k and not new)):
            break      # enough rings / nothing cut off at the edge / this extra view found nothing new
    if moved:
        robot.home()
    if pole is None:
        return seen, None                    # caller decides (a full stack can hide the pole tip)
    robot.marks = {"pole": [pole["xy"][0], pole["xy"][1], pole["base_z"]]}
    # anything this close to the pole is on the stack (or too close to grasp past the base disc),
    # whichever view it was seen from
    loose = [r for r in seen if np.hypot(*(r["xyz"][:2] - pole["xy"])) > max(STACK_R, NEAR_POLE_R)]
    return loose, pole


def turn_z(rot, deg):
    """Tool rotation `rot` turned by `deg` about the vertical (base z)."""
    Rz = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(deg)]))[0]
    return list(cv2.Rodrigues(Rz @ pose_to_T([0, 0, 0] + list(rot))[:3, :3])[0].ravel())


def surface_z(robot, xy, z_guess):
    """Height (base z) of whatever the HOME depth image sees at base point xy (TRUE position),
    or None if that spot is outside the image / has no depth."""
    hv = getattr(robot, "home_view", None)
    if hv is None:
        return None
    depth, intr, pose = hv
    mx, my = robot.meas_xy(xy)                                   # where the camera sees that spot
    m = np.array([mx, my, z_guess, 1.0])
    T = pose_to_T(pose) @ robot.T_tcp_cam
    pc = (np.linalg.inv(T) @ m)[:3]
    if pc[2] < 0.05:
        return None
    u = int(round(pc[0] * intr[0] / pc[2] + intr[2]))
    v = int(round(pc[1] * intr[1] / pc[2] + intr[3]))
    H, W = depth.shape
    if not (3 <= u < W - 3 and 3 <= v < H - 3):
        return None
    win = depth[v - 3:v + 4, u - 3:u + 4]
    win = win[win > 0.1]
    if win.size < 5:
        return None
    d = float(np.percentile(win, 10))          # nearest surface in the window = tallest thing there
    return float((T @ np.array([(u - intr[2]) * d / intr[0], (v - intr[3]) * d / intr[1], d, 1.0]))[2])


def choose_side(robot, ring, obstacles, log=None):
    """Wrist turn (deg) for the grasp template so the gripper comes in from the side with no
    ring / pole next to it.  obstacles: [(xy, radius)].  Checks the strip the gripper covers
    outside the ring (from the rim out past the TCP, +-FINGER_HALF_W wide); smallest turn wins."""
    base = down_rot(robot.look)
    c = np.array(ring["xyz"][:2])
    best = None
    for k in range(0, 13):
        for deg in ((0,) if k == 0 else (15 * k, -15 * k)):
            if abs(deg) > MAX_TURN:
                continue
            off = grasp_offset(robot, turn_z(base, deg))[:2]
            reach = np.linalg.norm(off) + GRIPPER_REACH
            u = off / max(np.linalg.norm(off), 1e-9)
            v = np.array([-u[1], u[0]])
            pts = [c + u * s + v * w for s in np.linspace(ring["d"] / 2, reach, 8)
                   for w in (-FINGER_HALF_W, 0.0, FINGER_HALF_W)]
            room = min([np.linalg.norm(p - np.array(o)) - r for p in pts for o, r in obstacles] or [1.0])
            if getattr(robot, "home_view", None) is not None:    # anything else standing up there?
                table = ring["xyz"][2] - RING_T
                for p in pts:
                    z = surface_z(robot, p, table)
                    if z is None or z > table + OBSTACLE_H:
                        room = min(room, -0.001)         # blocked (cable, laptop, out of view, ...)
                        break
            if room > SIDE_CLEAR:
                return deg
            if best is None or room > best[1]:
                best = (deg, room)
    if log:
        log("  no fully clear side for %s (best %.0f mm clearance at %d deg)" % (ring["id"], 1000 * best[1], best[0]))
    return best[0]


def close_up_grasp(robot, ring, rot, log):
    """Close view with the grasp's wrist turn; if the ring is not found (big turns can put the
    gripper in the picture), retry with the wrist straight.  Grasp always uses `rot`."""
    g = _close_up_grasp(robot, ring, rot, rot, log)
    straight = down_rot(robot.look)
    if g is None and not np.allclose(rot, straight):
        log("  close view: retrying with the wrist straight")
        g = _close_up_grasp(robot, ring, straight, rot, log)
    return g


def _close_up_grasp(robot, ring, rot, grasp_rot, log):
    """Put the camera CLOSE_H straight above the ring, find its hole centre (sub-pixel), and
    return the grasp TCP: close-view TCP + R @ (hole offset from the camera axis + CLOSE_GRIP_TOOL).
    Same geometry for every ring, so calibration errors are one constant (taught)."""
    R = pose_to_T([0, 0, 0] + list(rot))[:3, :3]
    cam = robot.T_tcp_cam[:3, 3]
    cam_b = R @ cam                                              # camera position relative to the TCP
    x, y, z = ring["xyz"]
    view_z = z + CLOSE_H - cam_b[2]
    robot.move_l([x - cam_b[0], y - cam_b[1], view_z] + list(rot))
    # Measure, and if the hole is far from the image centre move the camera over it and measure
    # again: pixel->mm conversion errors (depth scale, camera rotation) grow with the offset, so
    # the final measurement is made with the hole (almost) on the camera axis.
    first_px = None
    for attempt in range(1 + RECENTRE_TRIES):
        view = robot.pose()
        bgr, depth, intr = robot.capture()
        fx, fy, cx, cy = intr
        best = None
        for r in rs.find_rings(bgr)[0]:
            if r["color"] != ring["color"] or r["partial"]:
                continue
            u, v = r["ei"][0]
            dpx = math.hypot(u - cx, v - cy)
            if best is None or dpx < best[0]:
                best = (dpx, r)
        if best is None or best[0] > 150:
            log("  close view: %s not found near the image centre (saved close_fail.png)" % ring["id"])
            cv2.imwrite("close_fail.png", bgr)
            return None
        r = best[1]
        p = rs.ring_pose(r, depth, intr)
        zc = p["depth"] if p is not None else CLOSE_H
        u, v = r["ei"][0]
        o_cam = np.array([(u - cx) * zc / fx, (v - cy) * zc / fy, 0.0])
        o_tool = robot.T_tcp_cam[:3, :3] @ o_cam                 # camera axis -> hole, tool frame
        hole = np.array(view[:3]) + R @ np.array([cam[0] + o_tool[0], cam[1] + o_tool[1], 0.0])
        if first_px is None:
            first_px = best[0]
        if best[0] <= RECENTRE_PX or attempt == RECENTRE_TRIES:
            break
        robot.move_l([hole[0] - cam_b[0], hole[1] - cam_b[1], view_z] + list(rot))   # camera over the hole
    save_close_view(bgr, r, (cx, cy), ring["id"], rot is grasp_rot)
    # hole on the camera axis + offset (view frame), then the taught grip offset in the GRASP's
    # frame (identical to the taught case when the view and grasp turns are the same)
    Rg = pose_to_T([0, 0, 0] + list(grasp_rot))[:3, :3]
    g = hole + Rg @ np.array([robot.close_grip[0] - cam[0], robot.close_grip[1] - cam[1], 0.0])
    g[2] = robot.grasp_tcp_z if robot.grasp_tcp_z is not None else z + grasp_offset(robot, rot)[2]
    log("  close view: hole %.0f px off centre%s, ring %.0f mm off the HOME estimate" % (
        first_px, "" if attempt == 0 else " -> %.0f px after re-centring" % best[0],
        1000 * np.linalg.norm(hole[:2] - [x, y])))
    robot.close_view_ctx = (np.array(view[:3]), R, o_tool)       # for --teach-grasp (same-turn case)
    return g


CLOSE_DIR = "close_views"   # every grasp close-up is saved here (for debugging misses)


def save_close_view(bgr, r, centre, ring_id, same_turn):
    """Save the close-up with the detected hole (cyan), its centre and the image centre."""
    try:
        if not os.path.isdir(CLOSE_DIR):
            os.makedirs(CLOSE_DIR)
        out = bgr.copy()
        cv2.drawContours(out, [r["outer"]], -1, (0, 255, 0), 1)
        cv2.ellipse(out, r["ei"], (255, 255, 0), 1)
        hu, hv = int(round(r["ei"][0][0])), int(round(r["ei"][0][1]))
        cv2.drawMarker(out, (hu, hv), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)
        cv2.drawMarker(out, (int(centre[0]), int(centre[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
        txt = "%s  hole %.1fx%.1f px%s" % (ring_id, r["ei"][1][0], r["ei"][1][1],
                                           "" if same_turn else "  (wrist straight retry)")
        cv2.putText(out, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        name = "%s_%s.png" % (time.strftime("%Y%m%d_%H%M%S"), ring_id.replace(" ", "_"))
        cv2.imwrite(os.path.join(CLOSE_DIR, name), out)
    except Exception as e:                       # never stop the robot for a debug image
        print("warning: could not save close view: %s" % e)


def close_up_pole(robot, pole, rot, log):
    """Camera CLOSE_H straight above the pole tip (tool turned as it is holding the ring); returns
    the tip measured exactly like a ring hole in _close_up_grasp, so that
    drop TCP = tip + R (CLOSE_GRIP_TOOL - camera) puts the held ring's centre on the pole
    (the close view's constant error is the same for both and cancels).  None if not found."""
    R = pose_to_T([0, 0, 0] + list(rot))[:3, :3]
    cam = robot.T_tcp_cam[:3, 3]
    cam_b = R @ cam
    px, py = np.array(pole["xy"]) + np.array(robot.meas_bias)
    top = pole.get("top_z", pole["base_z"] + 0.06)
    robot.move_l([px - cam_b[0], py - cam_b[1], top + CLOSE_H - cam_b[2]] + list(rot))
    view = np.array(robot.pose()[:3])
    bgr, depth, intr = robot.capture()
    fx, fy, cx, cy = intr
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    band, smin, vmin = getattr(robot, "pole_hsv", None) or (POLE_BAND, POLE_SMIN, POLE_VMIN)
    m = rs.color_mask(hsv, band, smin, vmin)
    vs, us = np.nonzero((m > 0) & (depth > 0.1))
    if len(us) < 20:
        log("  pole close view: no red pole seen (saved pole_fail.png)")
        cv2.imwrite("pole_fail.png", bgr)
        return None
    z = depth[vs, us]
    near = z < np.percentile(z, 3) + 0.012            # the TIP: the highest red, not the disc rim
    u, v, zc = us[near].mean(), vs[near].mean(), float(np.median(z[near]))
    if math.hypot(u - cx, v - cy) > 150:
        log("  pole close view: tip %.0f px off centre - not trusted" % math.hypot(u - cx, v - cy))
        return None
    o = robot.T_tcp_cam[:3, :3] @ np.array([(u - cx) * zc / fx, (v - cy) * zc / fy, 0.0])
    tip = view + R @ np.array([cam[0] + o[0], cam[1] + o[1], 0.0])
    log("  pole close view: tip %.0f px off centre, %.0f mm from the HOME estimate" % (
        math.hypot(u - cx, v - cy), 1000 * math.hypot(tip[0] - px, tip[1] - py)))
    return tip[:2]


def grasp_offset(robot, rot):
    """Base-frame vector from a ring's top-centre to the TCP when grasping it (tool `rot`)."""
    return pose_to_T([0, 0, 0] + list(rot))[:3, :3] @ np.array(robot.grasp_tool)


def pick_place(robot, ring, pole, n_placed, log, ids, others=()):
    """Returns 'ok', 'grasp_fail' or 'dropped'.

    Grasp = the TAUGHT template (GRASP_TOOL): the TCP goes to the same tool-frame offset from
    the ring's top-centre for every ring.  Placing applies the same offset around the pole, so
    the ring's centre lands on the pole.  Positions come from the HOME view (the template was
    measured from it; the close view reads heights ~14 mm differently)."""
    bias = np.array(list(robot.meas_bias) + [0.0])
    ring = dict(ring, xyz=np.array(list(robot.true_xy(ring["xyz"])) + [ring["xyz"][2]]))   # measured -> true
    pole_o = others[-1] if others else None                      # the pole is last: pole correction
    others = [(robot.true_xy(o), r) for o, r in others[:-1]] + \
             ([(np.array(pole_o[0]) + bias[:2], pole_o[1])] if pole_o else [])
    turn = choose_side(robot, ring, others, log)                 # come in from the free side
    rot = turn_z(down_rot(robot.look), turn)                     # tool z straight down
    off = grasp_offset(robot, rot)
    if turn:
        log("  grasping %s from the side turned %+d deg (neighbours in the way)" % (ring["id"], turn))
    grasp = np.array(ring["xyz"]) + off
    if robot.grasp_tcp_z is not None:                            # taught absolute grasp height
        grasp[2] = robot.grasp_tcp_z
    px, py = np.array(pole["xy"]) + bias[:2]
    corr = pose_to_T([0, 0, 0] + list(rot))[:3, :3] @ np.array(list(robot.place_corr) + [0.0])
    if robot.drop_h is None:     # sim: lower the ring onto the stack
        place = np.array([px, py, pole["base_z"] + RING_T * (n_placed + 1) + RELEASE_MARGIN]) + off + corr
    else:                        # real cell: hover with the ring bottom drop_h above the pole base, drop
        bottom = pole["base_z"] + robot.drop_h
        if ring["d"] < SMALL_RING_D and pole.get("top_z") is not None:
            # small/light rings bounce off the tip from the taught height: release just above it
            bottom = min(bottom, pole["top_z"] + SMALL_DROP_CLEAR)
            log("  small ring: releasing %.0f mm above the pole tip" % (1000 * SMALL_DROP_CLEAR))
        place = np.array([px, py, bottom + RING_T]) + off + corr

    robot.marks = {"target " + ring["id"]: list(ring["xyz"]), "pole": [px, py, pole["base_z"]]}
    if robot.close_view:
        g2 = close_up_grasp(robot, ring, rot, log)               # camera straight above the ring
        if g2 is None:
            return "lost"
        grasp = g2
    robot.move_l([grasp[0], grasp[1], max(REFINE_Z, robot.pose()[2])] + rot)   # APPROACH above the grasp
    d = robot.range()                                            # SF10 cross-check of the camera geometry
    if d is not None:
        want = robot.pose()[2] + robot.sf10_dz - pole["base_z"]
        if abs(d - want) > SF10_TOL:
            raise Abort("SF10 reads %.3f m, expected %.3f m: check hand-eye calibration / --sf10-dz" % (d, want))
    robot.open_gripper()
    log("  grasp target %s (wrist turn %+d deg)" % (np.round(grasp, 4).tolist(), turn))
    robot.move_l(list(grasp + [0, 0, 0.04]) + rot)               # 4 cm above, fingers open
    if robot.teach_grasp:
        robot.teach_grasp_pose(grasp, rot, log)                  # user puts it in the grasp; learn it
    else:
        robot.move_l_guarded(list(grasp) + rot)                  # stops on contact
    robot.close_gripper()                                        # GRASP
    if not robot.holding():
        robot.open_gripper()
        robot.move_l([grasp[0], grasp[1], REFINE_Z] + rot)
        return "grasp_fail"
    robot.move_l([grasp[0], grasp[1], SAFE_Z] + rot)             # LIFT
    if not robot.holding():
        return "dropped"
    robot.move_l([place[0], place[1], SAFE_Z] + rot)             # TRANSPORT: ring centre over the pole
    if not robot.holding():
        return "dropped"
    if robot.close_view and robot.drop_h is not None:
        tip = close_up_pole(robot, pole, rot, log)             # re-find the pole every time
        if tip is not None:
            cam = robot.T_tcp_cam[:3, 3]
            Rr = pose_to_T([0, 0, 0] + list(rot))[:3, :3]
            d = Rr @ np.array([robot.close_grip[0] - cam[0], robot.close_grip[1] - cam[1], 0.0])
            place[0], place[1] = tip[0] + d[0], tip[1] + d[1]
            robot.move_l([place[0], place[1], max(SAFE_Z, place[2] + 0.05)] + rot)
            if not robot.holding():
                return "dropped"
    if robot.drop_h is None:
        robot.move_l(list(place + [0, 0, 0.05]) + rot)
        robot.move_l_guarded(list(place) + rot)                  # PLACE, stops on contact
        robot.release_gripper()
    else:
        robot.move_l(list(place) + rot)                          # HOVER above the pole
        if getattr(robot, "teach_drop", False):
            place = robot.teach_drop_pose(place, rot, log)       # hand-adjust once, remember it
        robot.open_gripper()                                     # DROP: the ring falls over the pole
        time.sleep(0.5)
    robot.move_l([place[0], place[1], SAFE_Z] + rot)
    return "ok"


def run(robot, n_rings, log=print):
    placed, fails, ignored, skipped = [], {}, set(), []
    status = None
    last_top = None          # stack top measured after the last verified placement
    ids = rs.RingIds()
    try:
        if hasattr(robot, "go_home_joints"):
            robot.go_home_joints()             # fixed HOME at the start of the task
        robot.home()
    except Abort as e:
        return dict(status="error: %s" % e, placed=[], skipped=[], fails={})
    try:
        while len(placed) < n_rings:
            loose, pole = scan(robot, n_rings - len(placed), log, ids)
            if pole is None:
                if not loose and getattr(robot, "drop_h", None) is not None:
                    log("no loose rings left: stack complete")
                    break
                raise Abort("pole not found")
            cand = [r for r in loose if r["id"] not in ignored]
            if not loose and getattr(robot, "drop_h", None) is not None:
                log("no loose rings left: stack complete")   # real cell: what is on the table decides
                break
            if not cand:
                raise Abort("no pickable ring visible but stack incomplete (%d/%d)" % (len(placed), n_rings))
            ring = max(cand, key=lambda r: r["d"])               # largest loose ring first
            log("cycle %d: %s at %s (loose, largest first: %s)" % (
                len(placed) + 1, ring["id"], np.round(ring["xyz"], 3),
                ", ".join(r["id"] for r in sorted(cand, key=lambda r: -r["d"]))))
            others = [(r["xyz"][:2], r["d"] / 2) for r in loose if r is not ring] + [(pole["xy"], POLE_DISC_R)]
            res = pick_place(robot, ring, pole, len(placed), log, ids, others)
            robot.home()
            if res == "ok":                                      # VERIFY
                before = getattr(robot, "stack_before", None)
                vdx, vdy = pole.get("view", (0, 0))
                if vdx or vdy:   # pole not seen from HOME: verify from the view that saw it, so its
                    q = list(robot.look)                         # pixel position / mask are valid
                    q[0] += vdx
                    q[1] += vdy
                    robot.move_l(q)
                if robot.drop_h is not None:
                    time.sleep(1.0)                              # a dropped ring settles first
                bgr, depth, intr = robot.capture()
                p2 = look_for_pole(robot, bgr, depth, intr) or pole   # top ring may cover the tip
                top = stack_top_z(robot, depth, intr, p2, 0.055) if p2 else None
                if top is None:   # can't count the stack: the next drop height would be a guess
                    raise Abort("cannot see the stack to verify the placement")
                if robot.drop_h is not None and before is None:
                    # real cell, but the HOME photo did not measure the stack (pole not found in
                    # the first view): compare with the last verified stack top instead.  Never
                    # fall back to an absolute height - camera heights are off by ~1 cm.
                    before = last_top if last_top is not None else pole["base_z"]
                    log("  stack height before this drop not measured; comparing with the %s" % (
                        "last verified stack top" if last_top is not None else "pole base"))
                if robot.drop_h is not None:
                    # real cell: the stack must have grown by about one ring (camera heights are
                    # biased by a cm or more, differences are not)
                    want = before + RING_T

                    def judge(t):
                        return t - before > RING_T * 2.5, t - before < RING_T * 0.4
                else:
                    want = (robot.stack_ref + RING_T * len(placed) if robot.stack_ref is not None
                            else pole["base_z"] + RING_T * (len(placed) + 1))

                    def judge(t):
                        return t > want + SEAT_TOL, t < want - SEAT_TOL
                bad_hi, bad_lo = judge(top)
                for _ in range(3):              # "too high" is often a ring still settling or a hand
                    if not bad_hi or robot.drop_h is None:
                        break
                    time.sleep(1.0)
                    bgr, depth, intr = robot.capture()
                    t2 = stack_top_z(robot, depth, intr, p2, 0.055)
                    if t2 is not None:
                        top = t2
                        bad_hi, bad_lo = judge(top)
                if vdx or vdy:
                    robot.home()                                 # the next scan starts at HOME
                if bad_hi:
                    raise Abort("ring jammed above the stack (top %.3f, expected ~%.3f)" % (top, want))
                elif bad_lo:
                    res = "missed_pole"
                else:
                    placed.append(ring["id"])
                    last_top = top
                    log("  placed %s (stack top %.3f)" % (ring["id"], top))
                    continue
            log("  %s -> retry" % res)
            fails[ring["id"]] = fails.get(ring["id"], 0) + 1
            if fails[ring["id"]] >= MAX_FAILS:
                ignored.add(ring["id"])
        status = "done"
    except Abort as e:
        status = "error: %s" % e
    return dict(status=status, placed=placed, skipped=skipped, fails=fails)


def main():
    global SPEED, SLOW, ACCEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--rings", type=int, default=5)
    ap.add_argument("--handeye", default="handeye.json")
    ap.add_argument("--gripper", choices=("robotiq", "digital"), default="robotiq",
                    help="robotiq = Robotiq 2F via its URCap (port 63352); digital = on/off output --grip-pin")
    ap.add_argument("--grip-pin", type=int, default=0, help="--gripper digital: UR digital output; True = closed")
    ap.add_argument("--hold-pin", type=int, default=None, help="UR digital input that is True when a ring is held")
    ap.add_argument("--tool-io", action="store_true", help="gripper pins are on the wrist tool connector")
    ap.add_argument("--sf10", action="store_true", help="cross-check camera geometry with the SF10")
    ap.add_argument("--sf10-dz", type=float, default=0.0, help="SF10 height above the TCP along the tool axis, m")
    ap.add_argument("--speed", type=float, default=SPEED, help="normal move speed, m/s")
    ap.add_argument("--slow", type=float, default=SLOW, help="grasp/place speed, m/s")
    ap.add_argument("--accel", type=float, default=ACCEL, help="acceleration, m/s^2")
    ap.add_argument("--no-vision", action="store_true", help="no live camera window")
    ap.add_argument("--teach-grasp", action="store_true",
                    help="at the first grasp: teach mode, hand-place the fingers, then touch the file "
                         "grasp_go; saves taught_close.json (close-view grasp offset)")
    ap.add_argument("--teach-drop", action="store_true",
                    help="at the first drop: teach mode, hand-adjust the ring over the pole, then touch "
                         "the file drop_go to continue; saves taught_place.json")
    ap.add_argument("--home-here", action="store_true",
                    help="use the current arm pose as home instead of moving to HOME_Q_DEG")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    SPEED, SLOW, ACCEL = a.speed, min(a.slow, a.speed), a.accel
    lines = []

    logf = open("stack_run.log", "a")
    logf.write("\n==== %s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(sys.argv)))

    def log(s):
        print(s)
        lines.append(s)
        del lines[:-4]
        logf.write("%s %s\n" % (time.strftime("%H:%M:%S"), s))
        logf.flush()
    if a.sim:
        from sim_env import SimRobot
        robot = SimRobot()
    else:
        if not a.ip:
            ap.error("--ip required (or --sim)")
        robot = URRobot(a.ip, a.handeye, a.grip_pin, a.hold_pin, a.tool_io, a.sf10, a.sf10_dz,
                        home_q=None if a.home_here else HOME_Q_DEG, gripper=a.gripper)
        robot.teach_drop = a.teach_drop
        robot.teach_grasp = a.teach_grasp
        if os.path.exists("taught_close.json") and not a.teach_grasp:     # use the last taught grasp
            tc = json.load(open("taught_close.json"))
            robot.close_grip, robot.grasp_tcp_z = tuple(tc["CLOSE_GRIP_TOOL"]), tc["GRASP_TCP_Z"]
            print("using taught grasp: CLOSE_GRIP_TOOL=%s GRASP_TCP_Z=%.4f" % (np.round(robot.close_grip, 4).tolist(), robot.grasp_tcp_z))
        if os.path.exists("taught_place.json") and not a.teach_drop:      # use the last taught drop
            tp = json.load(open("taught_place.json"))
            robot.place_corr, robot.drop_h = tuple(tp["PLACE_CORR_TOOL"]), tp["DROP_H"]
            print("using taught drop: PLACE_CORR_TOOL=%s DROP_H=%.3f" % (np.round(robot.place_corr, 4).tolist(), robot.drop_h))
        print("home: %s" % ("current pose %s" % np.round(robot.look, 3) if a.home_here
                            else "joints %s deg (moves there first)" % HOME_Q_DEG))
        if not a.no_vision:
            robot.start_vision(lines)
        if not a.yes and input("Arm will move at %.3f m/s (grasp/place %.3f m/s, accel %.3f m/s^2). Clear the area, "
                                   "e-stop in reach. Go? [y/N] " % (SPEED, SLOW, ACCEL)).lower() != "y":
            robot.stop()
            return
    try:
        res = run(robot, a.rings, log)
        log("result: %s" % res)
    finally:
        if hasattr(robot, "stop"):
            robot.stop()
        logf.close()


if __name__ == "__main__":
    main()
