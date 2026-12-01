"""Shared helpers: pose maths and the RealSense camera. (The stacking program is stack.py.)"""
import cv2
import numpy as np


def pose_to_T(p):
    """UR TCP pose [x,y,z,rx,ry,rz] (rotation vector) -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array(p[3:6], dtype=np.float64))[0]
    T[:3, 3] = p[:3]
    return T


def cam_to_base(tcp_pose, T_tcp_cam, p_cam):
    return (pose_to_T(tcp_pose) @ T_tcp_cam @ np.append(p_cam, 1.0))[:3]


class RealSense(object):
    """D435 kept streaming (restarting it per photo is slow and flaky on USB)."""

    def __init__(self, warm=30):
        import pyrealsense2 as rl
        self.pipe, cfg = rl.pipeline(), rl.config()
        cfg.enable_stream(rl.stream.depth, 640, 480, rl.format.z16, 30)
        cfg.enable_stream(rl.stream.color, 640, 480, rl.format.bgr8, 30)
        prof = self.pipe.start(cfg)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rl.align(rl.stream.color)
        col = prof.get_device().first_color_sensor()
        lock_wb = col.supports(rl.option.enable_auto_white_balance)
        if lock_wb:
            # The D435 remembers a locked WB until unplugged: turn auto back on so a value
            # locked by an earlier run (maybe facing a pink wall) does not tint this one.
            col.set_option(rl.option.enable_auto_white_balance, 1)
        for _ in range(warm):                  # let auto-exposure / white balance settle
            self.pipe.wait_for_frames()
        # Freeze white balance at the settled value: auto WB re-tints every view, so the
        # pole's hue drifts in and out of its HSV band from one photo to the next.
        if lock_wb:
            wb = col.get_option(rl.option.white_balance)
            col.set_option(rl.option.enable_auto_white_balance, 0)
            col.set_option(rl.option.white_balance, wb)

        self._viewer = None

    def _read(self):
        while True:
            fr = self.align.process(self.pipe.wait_for_frames())
            d, c = fr.get_depth_frame(), fr.get_color_frame()
            if d and c:
                break
        i = c.profile.as_video_stream_profile().intrinsics
        return (np.asanyarray(c.get_data()).copy(),
                np.asanyarray(d.get_data()).astype(np.float32) * self.scale,
                (i.fx, i.fy, i.ppx, i.ppy))

    def grab(self, flush=5):
        """(bgr, depth_m, intrinsics), depth aligned to colour, taken after the arm stopped."""
        if self._viewer is not None:           # the viewer thread owns the camera
            return self._viewer.fresh(flush)
        for _ in range(flush):                 # drop frames queued while the arm was moving
            self.pipe.wait_for_frames()
        return self._read()

    def start_viewer(self, annotate, title="vision"):
        """Live window in a background thread (keeps updating while the arm moves).
        annotate(bgr, depth_m, intr) -> image to show.  grab() then returns frames from it."""
        self._viewer = _Viewer(self, annotate, title)

    def stop(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        self.pipe.stop()


class _Viewer(object):
    def __init__(self, cam, annotate, title):
        import threading
        self.cam, self.annotate, self.title = cam, annotate, title
        self.cv = threading.Condition()
        self.frame, self.count, self.running = None, 0, True
        self.thread = threading.Thread(target=self._loop)
        self.thread.daemon = True
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                f = self.cam._read()
            except Exception:
                continue
            with self.cv:
                self.frame, self.count = f, self.count + 1
                self.cv.notify_all()
            try:
                cv2.imshow(self.title, self.annotate(*f))
            except Exception as e:             # a drawing bug must not stop the robot program
                img = f[0].copy()
                cv2.putText(img, "overlay error: %s" % e, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imshow(self.title, img)
            cv2.waitKey(1)
        cv2.destroyWindow(self.title)

    def fresh(self, n):
        """A frame captured at least n frames after this call (the arm has settled)."""
        with self.cv:
            start = self.count
            while self.count < start + max(n, 1):
                self.cv.wait(2.0)
            b, d, i = self.frame
        return b.copy(), d.copy(), i

    def close(self):
        self.running = False
        self.thread.join(3.0)
