#!/usr/bin/env python3
"""
sf10.py - LightWare SF10 laser rangefinder driver.

Call get_distance() from your main code; it returns the distance in metres
(float), or None if no valid reading arrived in time.

    from sf10 import get_distance, close
    d = get_distance()          # e.g. 2.34
    close()                     # when your program ends (optional)

Works on Ubuntu 18.04 (Python 3.6) - laptop or Jetson Nano - and newer.
Requires pyserial:   sudo apt-get install python3-serial
                     (or: python3 -m pip install pyserial)
Serial permission:   sudo usermod -a -G dialout $USER   then log out/in

How the SF10 talks (SF10 manual, Rev 11):
  * ASCII, metres, 2 decimals, CR LF:  "22.48\\r\\n"
  * Micro-USB (shows up as /dev/ttyACM0): 115200 8N1, streams readings
    continuously. SPACE opens its menu, so this code never writes to USB.
  * Main serial connector via a 3.3 V USB-UART adapter (/dev/ttyUSB0) or the
    Jetson header (/dev/ttyTHS1): the SF10 sends one reading each time it
    receives any character. Baud is set in the SF10 menu (9600-115200).
"""

import glob
import re
import time

try:
    import serial  # pyserial
except ImportError:
    serial = None

__all__ = ["get_distance", "close", "SF10"]

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_POLL_CHAR = b"d"  # any character triggers a reading; never SPACE (menu key)


def _parse(raw):
    """b'22.48\\r\\n' -> 22.48; returns None for anything that isn't a reading."""
    text = raw.decode("ascii", errors="ignore").strip()
    m = _NUMBER.fullmatch(text.split()[0]) if text else None
    return float(m.group()) if m else None


def find_port():
    """Best guess at the SF10's port.

    Linux: USB cable first, then USB-UART adapter, then Jetson UART.
    Windows / macOS: the first USB serial port (e.g. COM7).
    """
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/ttyTHS1"):
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    usb = sorted(p.device for p in list_ports.comports() if "USB" in (p.hwid or ""))
    return usb[0] if usb else None


class SF10(object):
    """One SF10 on one serial port. The port is opened on first use and kept open."""

    def __init__(self, port=None, baud=115200, mode="auto", ser=None):
        self.port = port
        self.baud = baud
        self.mode = mode          # "stream" (micro-USB), "poll" (serial connector) or "auto"
        self._ser = ser

    def _open(self):
        if self._ser is not None:
            return
        if serial is None:
            raise RuntimeError("pyserial is not installed: sudo apt-get install python3-serial")
        if self.port is None:
            self.port = find_port()
            if self.port is None:
                raise RuntimeError("No serial port found - is the SF10 plugged in?")
        self._ser = serial.Serial(self.port, self.baud, bytesize=8, parity="N",
                                  stopbits=1, timeout=0.1)
        time.sleep(0.1)  # let the port settle after opening
        if self.mode == "auto":
            # Listen first, never write: if readings arrive unprompted the SF10 is
            # streaming (micro-USB - writing there can open its menu), else poll it.
            self._ser.reset_input_buffer()
            end = time.monotonic() + 0.3
            got = b""
            while time.monotonic() < end and not got:
                got = self._ser.read(64)
            self.mode = "stream" if got else "poll"

    def get_distance(self, timeout=1.0):
        """Return the current distance in metres, or None if none arrives within `timeout` s."""
        try:
            self._open()
            ser = self._ser
            ser.reset_input_buffer()               # throw away old readings
            deadline = time.monotonic() + timeout

            if self.mode == "poll":
                while time.monotonic() < deadline:
                    ser.write(_POLL_CHAR)          # ask for one reading (reply < 25 ms)
                    d = _parse(ser.readline())
                    if d is not None:
                        return d
                return None

            # stream mode: the first line after a flush may be cut in half, so skip it
            ser.readline()
            while time.monotonic() < deadline:
                d = _parse(ser.readline())
                if d is not None:
                    return d
            return None

        except Exception as e:  # unplugged, permission denied, etc.
            print("SF10 error on %s: %s" % (self.port, e))
            self.close()        # reopen on the next call
            return None

    def close(self):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


# ------------------------------------------------------------------ simple API
_default = None


def get_distance(port=None, baud=115200, mode="auto", timeout=1.0):
    """Return the SF10 distance in metres (float), or None if no reading.

    port:  None = auto-detect, or e.g. "/dev/ttyACM0", "/dev/ttyUSB0", "/dev/ttyTHS1", "COM7"
    baud:  115200 for micro-USB; must match the SF10 menu setting on the serial connector
    mode:  "auto" (listen, then decide), "stream" (micro-USB) or "poll" (serial connector)
    """
    global _default
    if _default is None or (port is not None and port != _default.port):
        if _default is not None:
            _default.close()
        _default = SF10(port, baud, mode)
    return _default.get_distance(timeout)


def close():
    """Close the serial port (call once when your program exits)."""
    global _default
    if _default is not None:
        _default.close()
        _default = None


# ------------------------------------------------------------- run this file
if __name__ == "__main__":
    print("Reading SF10 - press Ctrl+C to stop")
    try:
        while True:
            d = get_distance()
            print("distance: %.2f m" % d if d is not None else "no reading")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        close()
