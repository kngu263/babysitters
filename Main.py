#!/usr/bin/env python3
"""Example main program using the SF10 driver. Put sf10.py in the same folder."""

import time

from sf10 import get_distance, close

PORT = None       # None = auto-detect (Linux, Jetson and Windows), or e.g. "COM7"
MODE = "stream"    # "stream" for micro-USB, "poll" for the main serial connector


def main():
    try:
        for _ in range(20):
            distance = get_distance(port=PORT, mode=MODE)   # metres, or None
            if distance is None:
                print("No reading from SF10")
            else:
                print("Distance: %.2f m" % distance)
                # ... use `distance` in your own logic here ...
            time.sleep(0.5)
    finally:
        close()


if __name__ == "__main__":
    main()
