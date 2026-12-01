#!/usr/bin/env python3
"""Record the public Gazebo Classic contact topic for a local T5 test."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

CHECK_INTERVAL = 0.5
MAX_IDLE_SECONDS = 12.0
CONTACT_TOPIC = "/gazebo/course_w10/physics/contacts"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append", action="store_true", help="preserve an earlier capture")
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    pid_file = Path("/tmp/t5_contacts.pid")
    pid_file.write_text(str(os.getpid()))
    mode = "ab" if args.append else "wb"
    try:
        with open("/tmp/contacts_raw.log", mode, buffering=0) as frames:
            with open("/tmp/t5_contact_capture.log", mode, buffering=0) as diagnostics:
                while not stop.is_set():
                    with subprocess.Popen(
                        ["stdbuf", "-oL", "gz", "topic", "-e", CONTACT_TOPIC],
                        stdout=frames,
                        stderr=diagnostics,
                    ) as recorder:
                        last_size = os.fstat(frames.fileno()).st_size
                        last_write = time.monotonic()
                        try:
                            while recorder.poll() is None and not stop.wait(CHECK_INTERVAL):
                                size = os.fstat(frames.fileno()).st_size
                                if size != last_size:
                                    last_size = size
                                    last_write = time.monotonic()
                                elif time.monotonic() - last_write >= MAX_IDLE_SECONDS:
                                    break
                        finally:
                            if recorder.poll() is None:
                                recorder.terminate()
                                try:
                                    recorder.wait(timeout=2)
                                except subprocess.TimeoutExpired:
                                    recorder.kill()
                        if not stop.is_set():
                            diagnostics.write(
                                f"Restarting Gazebo contact subscriber at {time.time():.3f}\n".encode()
                            )
                            stop.wait(CHECK_INTERVAL)
    finally:
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
