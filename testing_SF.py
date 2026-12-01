#!/usr/bin/env python3
"""Continuously print the SF10 distance. Press Ctrl+C to stop."""

import time

from sf10 import get_distance, close

PORT = None       # None = auto-detect (Linux, Jetson and Windows), or e.g. "COM7"
MODE = "stream"    # "stream" for micro-USB, "poll" for the main serial connector
INTERVAL = 0.03125     # seconds between readings


def main():
    print("Reading SF10 on %s - press Ctrl+C to stop" % PORT)
    try:
        while True:
            distance = get_distance(port=PORT, mode=MODE)
            if distance is None:
                print("No reading from SF10")
            else:
                print("Distance: %.2f m" % distance)
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        close()


if __name__ == "__main__":
    main()
