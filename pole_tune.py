"""Tune the pole colour on the real camera.

    python3 pole_tune.py

Click the pole in several places: lit side, shaded side, any shiny highlight, the base.
White overlay = what stack.py will detect as pole with the current thresholds.
Aim for the whole pole white and nothing else (no table, no red/yellow ring).
r = reset samples, q = quit and print the lines to paste into stack.py.
Do it under the lighting you will run in, with the camera at the HOME height.
"""
import cv2
import numpy as np

import realsensetest as rs
import stack


def suggest(samples):
    """HSV samples (N x 3) -> (bands, smin, vmin) that cover them with a small margin."""
    h, s, v = samples[:, 0].astype(int), samples[:, 1], samples[:, 2]
    wrap = (h < 15).any() and (h > 165).any()      # red-ish hues straddle 0/179
    hh = (h + 90) % 180 if wrap else h
    lo, hi = int(np.percentile(hh, 2)) - 2, int(np.percentile(hh, 98)) + 2
    if wrap:
        lo, hi = lo - 90, hi - 90                  # back to real hue, may be < 0
        bands = [(max(lo, 0), hi), (180 + lo, 179)] if lo < 0 else [(lo, hi)]
    else:
        bands = [(max(lo, 0), min(hi, 179))]
    smin = int(max(40, np.percentile(s, 5) - 30))
    vmin = int(max(40, np.percentile(v, 5) - 30))
    return bands, smin, vmin


def overlaps(bands):
    """Ring colours whose hue band overlaps the pole band (those ring pixels would count as pole)."""
    return sorted({name for name, rb, _, _, _ in rs.COLORS for a, b in bands for c, d in rb
                   if a <= d and c <= b})


def main():
    from robot_pick import RealSense
    cam = RealSense()
    st = dict(hsv=None, samples=[])

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and st["hsv"] is not None:
            st["samples"] += st["hsv"][max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].reshape(-1, 3).tolist()
            p = st["hsv"][y, x]
            print("clicked HSV = (%d, %d, %d)" % (p[0], p[1], p[2]))

    cv2.namedWindow("pole")
    cv2.setMouseCallback("pole", click)
    band, smin, vmin = stack.POLE_BAND, stack.POLE_SMIN, stack.POLE_VMIN
    try:
        while True:
            bgr, _, _ = cam.grab(flush=0)
            st["hsv"] = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)  # same as stack.py
            if st["samples"]:
                band, smin, vmin = suggest(np.array(st["samples"]))
            mask = rs.color_mask(st["hsv"], band, smin, vmin)
            view = bgr.copy()
            view[mask > 0] = (255, 255, 255)
            cv2.putText(view, "band=%s smin=%d vmin=%d  px=%d" % (band, smin, vmin, int((mask > 0).sum())),
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(view, "band=%s smin=%d vmin=%d  px=%d" % (band, smin, vmin, int((mask > 0).sum())),
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow("pole", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("r"):
                st["samples"] = []
            if k in (ord("q"), 27):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    print("\nPaste into stack.py:\nPOLE_BAND, POLE_SMIN, POLE_VMIN = %s, %d, %d" % (band, smin, vmin))
    bad = overlaps(band)
    if bad:
        print("WARNING: pole hue overlaps ring colour(s) %s. Those rings can be mistaken for the pole;"
              " a pole colour far from all ring hues (e.g. cyan, purple, black tape) is safer." % bad)


if __name__ == "__main__":
    main()
