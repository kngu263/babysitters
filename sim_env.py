"""MuJoCo stand-in for the UR5 cell: gantry with a wrist camera, weld gripper, pole, rings.
Implements stack.Robot. Faults can be injected to test failure handling."""
import math

import cv2
import mujoco
import numpy as np

from stack import Robot

TUBE = 0.008
W, H, FOVY = 640, 480, 45.0
RGBA = {"red": "1 0 0 1", "yellow": "1 1 0 1", "green": "0 .9 0 1", "blue": "0 0 1 1", "pink": "1 .2 .7 1"}
# name, colour, outer diameter, x, y
RINGS = [("red", "red", 0.11, 0.18, 0.14), ("yellow", "yellow", 0.10, 0.18, -0.14),
         ("green", "green", 0.09, 0.02, 0.16), ("blue", "blue", 0.08, 0.02, -0.16),
         ("pink", "pink", 0.07, 0.08, 0.0)]
POLE_XY = (-0.22, 0.0)


def ring_xml(name, d, x, y, z, color, n=16):
    r = d / 2 - TUBE
    p = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    g = "".join('<geom type="capsule" size="%g" mass="0.004" rgba="%s" fromto="%g %g 0 %g %g 0"/>'
                % (TUBE, RGBA[color], *p[i], *p[(i + 1) % n]) for i in range(n))
    return '<body name="%s" pos="%g %g %g"><freejoint/>%s</body>' % (name, x, y, z, g)


class SimRobot(Robot):
    """faults: slip_grasps=n (first n closes grab nothing), drop_in_transit=n (n rings fall mid-carry),
    gain (image brightness), depth_sigma (m), depth_dropout (fraction of zero-depth pixels),
    sf10_bias (m added to the simulated SF10 reading)."""
    pole_hsv = ([(13, 19)], 150, 80)       # the sim pole is orange; the real one is red (stack.POLE_BAND)

    def __init__(self, rings=RINGS, pole_xy=POLE_XY, home=(0, 0, 0.6), **faults):
        self.f = dict(slip_grasps=0, drop_in_transit=0, gain=1.0, depth_sigma=0.0, depth_dropout=0.0, sf10_bias=0.0)
        self.f.update(faults)
        self.rng = np.random.RandomState(0)
        self.rings = rings
        body = "".join(ring_xml(n, d, x, y, r[5] if len(r) > 5 else TUBE, c) for r in rings
                       for n, c, d, x, y in [r[:5]])
        welds = "".join('<weld name="w_%s" body1="hand" body2="%s" active="false"/>' % (r[0], r[0]) for r in rings)
        pole = "" if pole_xy is None else (
            '<body pos="%g %g 0"><geom type="cylinder" size=".05 .0025" pos="0 0 .0025" rgba="1 .5 0 1"/>'
            '<geom type="cylinder" size=".01 .06" pos="0 0 .06" rgba="1 .5 0 1"/></body>' % tuple(pole_xy))
        xml = """
<mujoco>
  <visual><headlight ambient=".7 .7 .7" diffuse=".5 .5 .5" specular="0 0 0"/></visual>
  <option timestep="0.002"/>
  <default><geom friction="1 .005 .0001"/></default>
  <worldbody>
    <geom type="plane" size="1 1 .1" rgba=".5 .5 .5 1"/>
    %s
    <body gravcomp="1"><inertial pos="0 0 0" mass=".1" diaginertia=".001 .001 .001"/>
      <joint name="gx" type="slide" axis="1 0 0" range="-1 1" damping="200"/>
    <body gravcomp="1"><inertial pos="0 0 0" mass=".1" diaginertia=".001 .001 .001"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-1 1" damping="200"/>
    <body name="hand" gravcomp="1"><inertial pos="0 0 0" mass=".1" diaginertia=".001 .001 .001"/>
      <joint name="gz" type="slide" axis="0 0 1" range="0 .7" damping="200"/>
      <camera name="wrist" pos="0 0 0" xyaxes="1 0 0 0 1 0" fovy="%g"/>
    </body></body></body>
    %s
  </worldbody>
  <equality>%s</equality>
  <actuator>
    <position joint="gx" kp="5000"/><position joint="gy" kp="5000"/><position joint="gz" kp="5000"/>
  </actuator>
</mujoco>""" % (pole, FOVY, body, welds)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.look = [home[0], home[1], home[2], math.pi, 0.0, 0.0]   # tool z down == rotvec (pi,0,0)
        self.d.qpos[:3] = self.d.ctrl[:] = home
        self.ren = mujoco.Renderer(self.m, H, W)
        self.held = None
        self.carrying = 0
        self._run(1.5)

    # --- sim plumbing
    def _run(self, secs):
        for _ in range(int(secs / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)

    def _move(self, pose, slow):
        tgt = np.array(pose[:3])
        self.d.ctrl[:3] = tgt
        for _ in range(8000):
            mujoco.mj_step(self.m, self.d)
            if np.linalg.norm(self.d.qpos[:3] - tgt) < 2e-3 and np.abs(self.d.qvel[:3]).max() < 1e-2:
                break
        else:
            raise RuntimeError("gantry stalled before %s" % tgt)
        if self.held and pose[2] >= 0.25 and self.f["drop_in_transit"] > 0:   # fault: ring falls mid-carry
            self.f["drop_in_transit"] -= 1
            self._release()
            self._run(0.6)

    def pose(self):
        return list(self.d.qpos[:3]) + [math.pi, 0.0, 0.0]

    def capture(self):
        self.ren.disable_depth_rendering()
        self.ren.update_scene(self.d, "wrist")
        bgr = cv2.cvtColor(self.ren.render(), cv2.COLOR_RGB2BGR)
        self.ren.enable_depth_rendering()
        self.ren.update_scene(self.d, "wrist")
        depth = self.ren.render().copy()
        self.ren.disable_depth_rendering()
        bgr = np.clip(bgr.astype(np.float32) * self.f["gain"], 0, 255).astype(np.uint8)
        if self.f["depth_sigma"]:
            depth += self.rng.randn(*depth.shape).astype(np.float32) * self.f["depth_sigma"]
        if self.f["depth_dropout"]:
            depth[self.rng.rand(*depth.shape) < self.f["depth_dropout"]] = 0
        f = (H / 2) / math.tan(math.radians(FOVY) / 2)
        return bgr, depth, (f, f, W / 2, H / 2)

    def range(self):
        """Simulated SF10 at the TCP pointing down the tool axis."""
        hand = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        dist = mujoco.mj_ray(self.m, self.d, self.d.body("hand").xpos.copy(), np.array([0, 0, -1.0]),
                             None, 1, hand, np.zeros(1, np.int32))
        return dist + self.f["sf10_bias"] if dist >= 0 else None

    # --- gripper
    def _release(self):
        if self.held:
            self.d.eq_active[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, "w_" + self.held)] = 0
            self.held = None

    def open_gripper(self, width=None):
        was = self.held
        self._release()
        if was:
            self._run(0.8)              # let the ring settle

    def close_gripper(self):
        if self.f["slip_grasps"] > 0:
            self.f["slip_grasps"] -= 1
            return
        hand = self.d.body("hand").xpos
        best = None
        for r in self.rings:
            p = self.d.body(r[0]).xpos
            dist = math.hypot(*(p[:2] - hand[:2]))
            wall = r[2] / 2 - TUBE                  # hand over the ring centre or over its wall
            off = min(dist, abs(dist - wall))
            if off < 0.02 and abs(p[2] - hand[2]) < 0.02 and (best is None or off < best[0]):
                best = (off, r[0])
        if best:
            n = best[1]
            i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, "w_" + n)
            self.m.eq_data[i, 3:6] = self.d.body(n).xpos - hand
            self.m.eq_data[i, 6:10] = self.d.body(n).xquat
            self.d.eq_active[i] = 1
            self.held = n

    def holding(self):
        return self.held is not None

    # --- ground truth for tests
    def pos(self, name):
        return np.array(self.d.body(name).xpos)
