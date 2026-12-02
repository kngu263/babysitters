# Babysitter Bot

A UR5 arm stacks 5 coloured rings on a pole, largest at the bottom. A wrist mount holds an Intel RealSense D435 camera (and optionally a LightWare SF10 laser altimeter); a Robotiq 2-finger gripper picks each ring by its wall (one finger in the hole, one outside) and drops it over the pole.

Status: working on the real cell — full 5-ring stacks have completed without help. See [Known limitations](#known-limitations).

---

## 1. One-time setup

### Laptop
1. Python 3.8+ (tested 3.12/3.13). Create and activate a virtual environment, then:
   ```
   pip install -r requirements.txt
   ```
2. **Windows:** run scripts with `python`, not `python3` — `python3` opens a different (Microsoft Store) Python without these packages.
3. Plug the D435 into a **USB 3** port. Close any other program using the camera (e.g. a running `realsensetest.py`) before running the robot scripts.

### Network (laptop ↔ robot)
The robot is at **192.168.56.100** (Settings → System → Network on the pendant).
1. Connect the laptop to the robot with Ethernet (we use a USB-Ethernet adapter).
2. Give that adapter a fixed address on the same subnet, e.g. **192.168.56.2**, mask 255.255.255.0, no gateway. In an *admin* PowerShell (the adapter name may differ — check with `Get-NetAdapter`):
   ```
   New-NetIPAddress -InterfaceAlias "Ethernet 4" -IPAddress 192.168.56.2 -PrefixLength 24
   ```
3. **Turn off the VirtualBox Host-Only adapter** if you have VirtualBox — it also uses 192.168.56.x and steals the traffic:
   ```
   Disable-NetAdapter -Name "Ethernet" -Confirm:$false     # the "VirtualBox Host-Only" adapter
   ```
4. Check: `Test-NetConnection 192.168.56.100 -Port 30004` → `TcpTestSucceeded : True`.

### Teach pendant
- **Installation → General → Tool I/O:** controlled by `Robotiq_Grippers`, tool voltage 24 V (already set).
- **Gripper:** Installation → URCaps → Gripper → *Scan* and *Activate* after every robot power-up. Check Open/Close work from the **UR+** toolbar.
- **TCP:** keep it at (0, 0, 145 mm) — the calibration and taught grasp depend on it.
- **Payload:** set to the real gripper + camera mount, or the robot may report false collisions.
- **Remote Control:** to let the laptop move the arm, tap the *Local* icon (top right) and choose **Remote Control**. Switch back to *Local* to use freedrive or the pendant.
- **Simulation** switch (bottom right) must be **off**.

---

## 2. Setting up the table

- **Pole** (red base disc): fully visible from the HOME camera view — not under the gripper or near the image edge.
- **Rings**: flat on the table, not touching each other, at least **6 cm from the pole**, all inside the camera view from HOME. Leave about **8 cm of clear table on at least one side** of each ring: the wrist turns at most 30° to come in from a free side, so crowded rings make the gripper land close to a neighbour.
- Keep red things (other than the pole), green objects, cables and hands out of the area while it runs.
- Run `python realsensetest.py` to see what the camera sees (q to quit) — every ring should get an outline.

---

## 3. Running the stack

```
python stack.py --ip 192.168.56.100
```
Answer `y` to the safety prompt (e-stop in reach, area clear). The arm will:
1. lift straight up if it starts low, then **joint-move to HOME**;
2. take a photo, find the rings and the pole, and pick the **largest loose ring**;
3. move the camera **straight above that ring** for a precise close-up, then grasp it with a **force-guarded** descent (it stops if a finger touches anything, ~20 N);
4. carry it to the pole, take a **close-up of the pole tip**, and **drop** the ring over it;
5. check that the stack grew by one ring, and repeat until **no loose rings are left** (`stack complete`).

A live **vision window** shows the rings (green outlines), the pole (red tint), yellow crosses where the arm is heading, and the last log lines.

Useful options:

| Option | What it does |
|---|---|
| `--no-vision` | no live window |
| `--speed 0.05 --slow 0.02 --accel 0.2` | slower/faster moves (defaults 0.08 m/s, 0.03 m/s, 0.25 m/s²) |
| `--home-here` | use the current arm pose as HOME instead of `HOME_Q_DEG` |
| `--teach-grasp` / `--teach-drop` | re-teach the grasp / drop (see §5) |
| `--sim` | run on the MuJoCo simulation instead of the robot |

**Stopping:** press **Ctrl+C** in the terminal (the arm ramps down), or use the pendant's pause/e-stop. Avoid closing the terminal while the arm moves.

**After a run:** everything it printed is appended to `stack_run.log`, and the close-up photo of every grasp (hole outlined) is saved in `close_views/`. Send these when reporting a problem.

---

## 4. Hand-eye calibration (camera ↔ robot)

Needed once, and again whenever the camera mount is moved. With **3+ rings** on the table and the arm at HOME (Remote mode):
```
python handeye_calib.py --ip 192.168.56.100 --target rings --auto
```
The robot moves itself to 15 tilted poses around the start pose and captures the rings each time (it skips poses it cannot reach). At the end it prints the **residual RMS** — a few mm is good — and saves `handeye.json` (and the raw captures in `handeye_captures.json`, which can be re-solved offline with `--resolve handeye_captures.json`).

Without `--auto` you move the arm yourself in freedrive and press SPACE in the live window for each capture (12+ poses, tilt 15–30° in different directions). `--target chessboard` uses a printed chessboard instead.

---

## 5. Re-teaching the grasp and the drop

The grasp offset (`taught_close.json`) and the drop position (`taught_place.json`) were taught by hand on this cell. Re-teach them if the gripper, its fingers, the camera mount or the pole change.

**Grasp:**
```
python stack.py --ip 192.168.56.100 --teach-grasp
```
At the first ring the arm hovers 4 cm above the grasp in **teach mode**. Push the fingers down around the ring wall exactly as they should grip, then, in a second terminal in the same folder, create the file `grasp_go`:
```
New-Item grasp_go          # PowerShell      (Linux: touch grasp_go)
```
It saves the offset, closes the gripper and carries on.

**Drop:** same with `--teach-drop` — at the first drop the arm hovers above the pole in teach mode; push it until the ring is right over the pole at the height you want, then create `drop_go`.

If teach mode does not let you move the arm, switch to Local, freedrive to the right pose, and record it with a script (ask whoever maintains the code).

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not connect to … 30004` | network not set up (§1), or wrong IP |
| `Please enable remote control on the robot!` | pendant is in Local mode — switch to Remote Control |
| `Failed to start control script` | a popup or paused program on the pendant: acknowledge it / press Stop, then retry |
| Protective stop **C204** / **C153** right after a move starts | arm near full stretch (elbow straight) — use the fixed HOME, keep targets within reach |
| `contact (… N) … finger hit something` | a finger landed on a ring or obstacle. ~17 mm above target = on the ring's own rim (grasp offset): check `close_views/` for that ring, then re-teach the grasp (§5). Otherwise spread the rings out |
| `no fully clear side for … at 30 deg` | rings too close together for the ±30° wrist-turn limit — space them out (~8 cm free on one side) |
| Gripper answers `?` / `not responding` | gripper not activated (§1, Installation → URCaps → Gripper) |
| `close view: … not found` | ring touching another same-colour ring or the stack — move it apart |
| `pole not found` | pole hidden or at the image edge from HOME — move it into view |
| Camera `Device or resource busy` | another program has the camera open — close it |
| Pink-tinted image | white balance stuck — unplug/replug the D435 or rerun (scripts re-enable auto white balance) |

---

## 7. Files

| File | Purpose |
|---|---|
| `stack.py` | main program (robot or `--sim`); tuning constants at the top |
| `handeye_calib.py` | camera ↔ robot calibration → `handeye.json` |
| `realsensetest.py` | ring detector (colour + depth); run alone for a live view |
| `robot_pick.py` | pose maths and the RealSense camera class (keeps streaming, live viewer) |
| `pole_tune.py` | click the pole to tune its colour range |
| `grasp_check.py` | no-contact check of the camera geometry: hovers over one ring at several wrist turns (`python grasp_check.py --ip 192.168.56.100`) |
| `sf10.py`, `Main.py`, `testing_SF.py` | SF10 laser altimeter driver and examples (`python sf10.py` prints readings) |
| `sim_env.py`, `test_stack.py` | MuJoCo simulation and edge-case tests: `python test_stack.py` |
| `handeye.json`, `taught_close.json`, `taught_place.json` | this cell's calibration and taught grasp/drop |
| `CLAUDE.md` | detailed technical notes |

---

## Known limitations

- The grasp has only a few mm of margin; rings must be spread out and flat.
- The 107 mm and 109 mm green rings measure almost the same, so they can stack in either order.
- The stack-height check can report a false "missed" on the first ring; the run still continues correctly.
- The pole close-up before each drop is new and still needs more testing on the real robot.
- Tests: `python test_stack.py` → 19/21 pass; the two known failures are a strongly over-exposed camera and a ring leaning on another.
