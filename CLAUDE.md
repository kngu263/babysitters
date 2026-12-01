# CLAUDE.md

Project context for working on this code with Claude.

## Project
"Babysitter Bot": a **UR5** (over Ethernet, `ur_rtde`) stacks 5 coloured rings on a pole, largest first. A wrist mount holds an **Intel RealSense D435** and a **LightWare SF10 laser altimeter** (the user sometimes calls it "SB10" — it is the SF10). Code runs on an **NVIDIA Jetson Nano** or an **Ubuntu laptop**, edited in **VS Code**.

Reference: [SF10 Laser Altimeter Manual, Rev 11](https://lightwarelidar.com/wp-content/uploads/2025/08/SF10-Laser-Altimeter-Manual-Rev-11.pdf)

## Files
| File | Purpose |
|---|---|
| `stack.py` | Main program: state machine (scan → pick largest loose ring → place on pole → verify). No software safety box: only the UR's own safety limits apply. `URRobot` = real UR5; `--sim` runs it on the MuJoCo sim. |
| `sim_env.py` | MuJoCo stand-in (gantry + wrist camera + weld gripper + simulated SF10) with fault injection. |
| `test_stack.py` | Edge-case scenarios in the sim + checks of every `ur_rtde`/`pyrealsense2` call against the real libraries. |
| `handeye_calib.py` | One-time eye-in-hand calibration → `handeye.json`. `--target rings` (3+ different-colour rings fixed on the table, no printout) or `--target chessboard`. Needs real rotation between captures; prints residual mm. Use the SAME pendant TCP as for `stack.py`. |
| `pole_tune.py` | Live tool: click the pole, see the detection mask, prints `POLE_BAND/SMIN/VMIN` for `stack.py`. |
| `robot_pick.py` | Shared helpers: `pose_to_T`, `cam_to_base`, `RealSense` (camera kept streaming). |
| `realsensetest.py` | Ring detector (HSV colour bands + depth): `find_rings`, `ring_pose`. Run alone for a live view. |
| `sf10.py` | SF10 driver. `get_distance()` returns metres (float) or `None`; `close()`. Run directly to print readings. |
| `Main.py`, `testing_SF.py` | SF10 example loops (port auto-detect). |

Run:
```bash
MUJOCO_GL=egl python3 test_stack.py            # sim edge cases (needs mujoco, ur_rtde, pyrealsense2 for API checks)
python3 handeye_calib.py --ip <ur-ip> --target rings   # once (or --target chessboard)
python3 stack.py --ip <ur-ip> --rings 5 [--grip-pin N] [--hold-pin N] [--tool-io] [--sf10 --sf10-dz <m>]
```
Tune the constants at the top of `stack.py` (ring thickness, heights, pole HSV band) for the real cell.

Usage:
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
- **Python 3.6** (Ubuntu 18.04 / JetPack 4.6.1 default). No walrus operator, no dataclasses, no 3.7+ features. f-strings are OK but existing code uses `%` formatting.
- Dependency: **pyserial** only (`sudo apt-get install python3-serial`).
- User must be in `dialout` group: `sudo usermod -a -G dialout $USER`, then log out/in.
- Newest VS Code may not install on Ubuntu 18.04 (old glibc); write code on laptop and `scp` to Jetson if so.

## Jetson Nano setup notes
- OS: JetPack 4.6.1 SD card image (`jetson-nano-jp461-sd-card-image.zip`), written with balenaEtcher. 2 GB model has a separate image.
- microSD required on the developer kit (module has no eMMC). Use 32–64 GB UHS-I (A2 preferred); 16 GB works but is tight.
- Power: micro-USB 5 V ≥2 A (~10 W), or barrel jack 5 V 4 A (5.5×2.1 mm, center positive) **with J48 jumper fitted** (~20 W). Recommended: barrel jack. On micro-USB, `sudo nvpmodel -m 1` (5 W mode) improves stability.
- Headless access: Jetson micro-USB to PC (power via barrel jack) → `ssh user@192.168.55.1`.
- Copy code: `scp sf10.py main.py user@<jetson-ip>:~/`

## Status / next steps
- SF10 reads correctly on Windows (COM7, stream mode). D435 ring detection runs on the real camera; ring HSV thresholds re-tuned from real frames (the black table is a warm black, H~2, so red needs V ≥ 150). Touching same-colour rings are split one-per-hole. The real **pole is red** (HSV ~179,246,188): `POLE_BAND = [(0,8),(173,179)]`, S ≥ 150 (excludes the warm-black table and the pink ring, H ~165). The sim pole is orange (`SimRobot.pole_hsv`). A red ring in the set would be confused with the pole. Ring set seen during calibration: 4 green (79/88/94/112 mm) + pink (71 mm). Not yet run on the real UR5. Known sim failures: pole colour drifts into the yellow band under strong over-exposure; a large ring hidden under a smaller one gets stacked out of order.
- **Real cell (2026-12-01): all 5 rings stacked on the real UR5** (green 107/109/90/78 + pink). Robot 192.168.56.100 (PC USB-Ethernet 192.168.56.2; VirtualBox host-only adapter off), PolyScope 5.9, Remote Control mode for moves. Pendant TCP (0,0,0.145). Each run starts with a joint move to `HOME_Q_DEG` (elbow 74°; higher poses hit the reach limit → C204/C153 stops). Hand-eye: `handeye_calib.py --target rings --auto` (2.4 mm RMS). Gripper: **Robotiq via URCap socket 63352, gripper ID 2** (auto-selected), grasps the ring WALL (one finger in the hole). Grasp: HOME view → rough position (+`RING_*` correction) and free side (rings, pole disc, depth-image obstacles) → **close-up view** 25 cm above the ring → hole centre + taught `CLOSE_GRIP_TOOL` (taught_close.json) at `GRASP_TCP_Z` 15.8 mm, force-guarded descent. Place: drop over the pole from the taught height (taught_place.json, `--teach-drop`); rings < 75 mm released 25 mm above the pole tip. Gripper `move()` must wait for the PRE echo (stale OBJ for ~0.15 s). Re-teach: `--teach-grasp` / `--teach-drop` (teach mode + touch `grasp_go` / `drop_go`). Nothing committed yet.
- `ur_rtde` / `pyrealsense2` on JetPack 4.6.1 (Python 3.6, aarch64) not verified; repo code itself needs only Python 3.5+.
- To do: confirm SF10 serial baud setting, check out-of-range output, optionally run at boot via a systemd service.
