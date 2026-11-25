# CLAUDE.md

Project context for working on this code with Claude.

## Project
Read distance data from a **LightWare SF10 laser altimeter** (the user sometimes calls it "SB10" — it is the SF10) and use it in Python code running on an **NVIDIA Jetson Nano** or an **Ubuntu 18.04 laptop**. Code is edited and run from **VS Code**.

Reference: [SF10 Laser Altimeter Manual, Rev 11](https://lightwarelidar.com/wp-content/uploads/2025/08/SF10-Laser-Altimeter-Manual-Rev-11.pdf)

## Files
| File | Purpose |
|---|---|
| `sf10.py` | Main driver. `get_distance()` returns distance in metres (float) or `None`; `close()` closes the port. Also has an `SF10` class for multiple sensors. Run directly to print readings. |
| `main.py` | Example main program that calls `get_distance()` in a loop. |
| `sf10_reader.py` | Earlier version: background-thread reader keeping the latest value in `sf10.distance_m`, with CLI (`--port`, `--baud`, `--mode stream|poll`). Superseded by `sf10.py` for simple use. |

Usage:
```python
from sf10 import get_distance, close
d = get_distance()                       # auto-detects port
d = get_distance(port="/dev/ttyUSB0", baud=115200, mode="poll")
close()
```

## SF10 protocol (from manual)
- ASCII, metres, 2 decimal places, terminated `\r\n` — e.g. `22.48\r\n`.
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
- Auto-detect order in `sf10.py`: ttyACM* → ttyUSB* → ttyTHS1. `mode="auto"` picks stream for ACM, poll otherwise.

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
- Code tested only against simulated serial devices — **not yet run on a real SF10**.
- To do: confirm SF10 serial baud setting, check out-of-range output, optionally run at boot via a systemd service.
