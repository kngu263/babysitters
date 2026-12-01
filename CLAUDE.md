# CLAUDE.md

Project context for working on this code with Claude.

## Project
"Babysitter Bot": a **UR5** (over Ethernet, `ur_rtde`) stacks 5 coloured rings on a pole, largest first. A wrist mount holds an **Intel RealSense D435** and a **LightWare SF10 laser altimeter** (the user sometimes calls it "SB10" — it is the SF10). Code runs on an **NVIDIA Jetson Nano** or an **Ubuntu laptop**, edited in **VS Code**.

Reference: [SF10 Laser Altimeter Manual, Rev 11](https://lightwarelidar.com/wp-content/uploads/2025/08/SF10-Laser-Altimeter-Manual-Rev-11.pdf)

## Files
| File | Purpose |
|---|---|
| `README.md` | Operator instructions for the team (setup, running, calibration, re-teaching, troubleshooting). Keep it in sync. |
| `stack.py` | Main program (real UR5 or `--sim`): HOME → scan → largest loose ring → close-up → grasp → close-up of the pole tip → drop → verify, until no loose rings are left. Tuning constants at the top. No software safety box (removed at the user's request) — detections are sanity-checked instead. |
| `handeye_calib.py` | Eye-in-hand calibration → `handeye.json`. `--target rings --auto` (robot moves itself, IK-checked poses, robust solver, raw captures saved, `--resolve` offline), manual live-view mode, or `--target chessboard`. |
| `realsensetest.py` | Ring detector: HSV colour bands + depth (`find_rings`, `ring_pose`), touching same-colour rings split per hole, `RingIds` names rings "<colour> <diameter>mm". Run alone for a live view. |
| `robot_pick.py` | `pose_to_T`, `cam_to_base`, `RealSense` (kept streaming, auto WB re-settled then locked, background live viewer). |
| `pole_tune.py` | Click the pole, see the mask, prints `POLE_BAND/SMIN/VMIN`. |
| `sim_env.py` / `test_stack.py` | MuJoCo stand-in with fault injection / 21 checks (sim scenarios, real-API name checks, fake-UR run of `URRobot`, hand-eye solver, ring split). Expected: 19/21 (two known failures). |
| `sf10.py`, `Main.py`, `testing_SF.py` | SF10 driver and examples. `get_distance()` → metres or `None`. |
| `handeye.json`, `handeye_captures.json` | This cell's hand-eye calibration (2.4 mm RMS) and its raw captures. |
| `taught_close.json` | Taught close-view grasp offset `CLOSE_GRIP_TOOL` + `GRASP_TCP_Z` (loaded automatically). |
| `taught_place.json` | Taught drop: `PLACE_CORR_TOOL`, `DROP_H` (loaded automatically). |
| `taught_grasp*.json` | Hand-taught grasp samples used to fit the HOME-view correction (`RING_*`). |

Run (Windows: `python`, not `python3`):
```bash
python stack.py --ip 192.168.56.100 [--rings 5] [--no-vision] [--speed/--slow/--accel] [--teach-grasp] [--teach-drop] [--home-here]
python handeye_calib.py --ip 192.168.56.100 --target rings --auto
python test_stack.py                     # MUJOCO_GL=egl on headless Linux
```

SF10 usage:
```python
from sf10 import get_distance, close
d = get_distance()                       # auto-detects port
d = get_distance(port="/dev/ttyUSB0", baud=115200, mode="poll")
close()
```

## SF10 protocol (from manual)
- ASCII, metres, 2 decimal places, terminated `\r\n` — e.g. `22.48\r\n`.
- Observed on the real unit (COM7, streaming): `   2.05 m  2.560 V\r\n` (distance + analog-out voltage); `sf10.py` takes the first number.
- **Micro-USB**: 115200 8N1, appears as `/dev/ttyACM0`, **streams continuously**. Pressing SPACE opens the SF10 menu and stops measuring (auto-resumes after 2 min if no settings changed) → **never write to the USB port** ("stream" mode).
- **Main serial connector** (3.3 V TTL): SF10 sends one reading each time it receives **any character**; reply within 25 ms → "poll" mode, code sends `b"d"`. Baud set in SF10 menu item c (9600–115200); factory default not stated in manual.
- I2C option exists (16-bit integer, cm) — not used.
- Measurement rate: 32/s (SF10/A, /B), 16/s (SF10/C).
- Out-of-range/error output is **not documented** — still to be tested on real hardware.
- Power: 5 V ±0.5 V, up to 125–150 mA.

## Ports
- `/dev/ttyACM0` — SF10 micro-USB cable → stream mode
- `/dev/ttyUSB0` — 3.3 V USB-UART adapter on SF10 main connector → poll mode
- `/dev/ttyTHS1` — Jetson Nano 40-pin header: pin 8 = TX, pin 10 = RX, pin 2/4 = 5 V, pin 6 = GND. Cross TX/RX. Disable serial console first: `sudo systemctl disable --now nvgetty`.
- Windows: the SF10 shows up as a COM port (seen on **COM7**, FTDI VID:PID 0403:6015), streaming at 115200.
- Auto-detect order in `sf10.py`: ttyACM* → ttyUSB* → ttyTHS1 → first USB COM port (Windows/macOS). `mode="auto"` listens 0.3 s without writing: readings arriving unprompted → stream, otherwise poll.

## Environment constraints
- Laptop (current robot PC): Windows, Python 3.13 venv with `requirements.txt` (ur_rtde 1.6.6, pyrealsense2, opencv-python, numpy, pyserial, mujoco). Run with `python` — `python3` is the Microsoft Store Python without the packages.
- Jetson Nano: **Python 3.6** (JetPack 4.6.1). Keep code 3.6-compatible: no walrus, no dataclasses, no `numpy(..., initial=)` (numpy 1.13); existing code uses `%` formatting. `ur_rtde`/`pyrealsense2` on the Jetson are not verified.
- Linux serial: user in `dialout` group.

## Jetson Nano setup notes
- OS: JetPack 4.6.1 SD card image (`jetson-nano-jp461-sd-card-image.zip`), written with balenaEtcher. 2 GB model has a separate image.
- microSD required on the developer kit (module has no eMMC). Use 32–64 GB UHS-I (A2 preferred); 16 GB works but is tight.
- Power: micro-USB 5 V ≥2 A (~10 W), or barrel jack 5 V 4 A (5.5×2.1 mm, center positive) **with J48 jumper fitted** (~20 W). Recommended: barrel jack. On micro-USB, `sudo nvpmodel -m 1` (5 W mode) improves stability.
- Headless access: Jetson micro-USB to PC (power via barrel jack) → `ssh user@192.168.55.1`.
- Copy code: `scp sf10.py main.py user@<jetson-ip>:~/`

## Real cell (as of 2026-12-01)
- **Network:** robot 192.168.56.100 (PolyScope 5.9 e-Series); laptop USB-Ethernet 192.168.56.2/24; the VirtualBox host-only adapter (also 192.168.56.x) must be disabled. Moves need **Remote Control** mode; reading poses works in Local.
- **Pendant:** TCP (0, 0, 0.145) — calibration and taught offsets depend on it. Tool I/O controlled by `Robotiq_Grippers`, 24 V.
- **Gripper:** Robotiq 2F via the URCap socket on port **63352**; the URCap addresses it as **gripper ID 2** (`GET SID`), auto-selected in `RobotiqGripper`. After a command the status is stale for ~0.15 s → `move()` waits for the `PRE` echo before trusting `OBJ` (otherwise a close looks like "nothing held" and it reopens).
- **HOME:** `HOME_Q_DEG` (elbow 74°), reached by `moveJ` at the start of every run (lifting straight up first if low). Higher/straighter poses hit the reach limit → protective stops **C204** (path sanity / "not ramped correctly down") and **C153** (collision) — speed was never the cause; very low accel (0.02) itself triggers C204.
- **Grasp** (ring wall, one finger in the hole): HOME photo → rough ring position (fitted `RING_B0/SCALE/CENTRE` correction, ~1 cm) and wrist turn toward free space (`choose_side`: other rings, pole disc, depth-image obstacles) → **close-up** camera 25 cm above the ring, hole-ellipse centre → TCP = hole + R·(`CLOSE_GRIP_TOOL` − camera offset), at `GRASP_TCP_Z`, force-guarded descent (stop at 20 N). If the turned close-up misses the ring it retries with the wrist straight. Margin is only ~3 mm.
- **Place:** close-up of the **pole tip** while holding the ring, drop TCP = tip + R·(`CLOSE_GRIP_TOOL` − camera) (the close view's constant error cancels; untested on the robot so far — previously the taught `PLACE_CORR_TOOL` around the HOME-view pole was used). Drop with the ring bottom `DROP_H` (taught 138 mm) above the pole base; rings < 75 mm released 25 mm above the tip.
- **Verify / end:** stack must rise ~1 ring (re-measured up to 3× before "jammed"); rings raised > 20 mm or within 6 cm of the pole are on the stack; the run ends when no loose rings remain. Implausible detections (diameter outside 50–130 mm, far below the table) are ignored.
- **Camera notes:** depth reads ~6 % long and the HOME-view positions are off by 1–3 cm (hence the close-ups); ring heights from the camera scatter ~1 cm, so heights come from taught constants. The black table is a warm black (H ~2) → red ring/pole need high S/V; the pole is red (`POLE_BAND [(0,8),(173,179)]`, S ≥ 150); green S min 40 for bright close-ups.
- **Teaching:** `--teach-grasp` / `--teach-drop` enter teach mode at the first grasp / drop and wait for a file `grasp_go` / `drop_go`. Unclear whether teach mode actually lets the user move the arm — the one grasp teach recorded no motion; freedrive in Local mode + reading the pose works.
- **Results:** full 5-ring stacks completed (green 107/109/90/78–81 + pink 67–73) with no hand help.

## Known issues / next steps
- 107 vs 109 mm green rings measure the same → may stack in either order.
- First-ring stack-rise check can give a false `missed_pole` (the run continues correctly).
- A fresh run takes one useless extra scan view when something sits at the image edge.
- Verify the pole close-up on the robot.
- Clean up superseded correction layers (`MEAS_BIAS_XY`, `RING_*`, `GRASP_TOOL` are now only used for the rough approach / fallback).
- Sim: known failures — pole colour drifts into yellow under strong over-exposure; a large ring hidden under a smaller one is stacked out of order.
- SF10: confirm serial baud, out-of-range output; optional systemd autostart.
