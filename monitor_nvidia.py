#!/usr/bin/env python3
"""Monitor NVIDIA GPU temperature and plot after stopping.

Usage:
    $ python monitor_nvidia.py

The script starts sampling GPU temperature immediately.  While it is
running, type ``stop`` (followed by Enter) to terminate sampling and
generate a temperature-vs-time plot.  The plot is written to
``plots/temperature_vs_time.png``.

Dependencies
------------
The script requires the following Python packages:

* ``matplotlib`` -- for plotting
* ``datetime`` -- builtin
* ``subprocess`` -- builtin
* ``threading`` -- builtin
* ``time`` -- builtin

If ``matplotlib`` is not available, install it via pip:
    ``pip install matplotlib``
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOTS_DIR = "plots"
PLOT_FILE = os.path.join(PLOTS_DIR, "temperature_vs_time.png")

stop_event = threading.Event()

def read_temperature() -> int:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        )
        temp_str = output.decode().strip().splitlines()[0]
        return int(temp_str)
    except Exception:
        return -1

def monitor_loop(records: list[tuple[datetime, int]]) -> None:
    while not stop_event.is_set():
        temp = read_temperature()
        if temp >= 0:
            records.append((datetime.now(), temp))
        time.sleep(1)

def input_listener() -> None:
    for line in iter(input, ""):
        if line.strip().lower() == "stop":
            stop_event.set()
            break

def plot_data(records: list[tuple[datetime, int]]) -> None:
    if not records:
        print("No data collected -- nothing to plot.")
        return
    start = records[0][0]
    times = [(t - start).total_seconds() for t, _ in records]
    temps = [temp for _, temp in records]
    plt.figure(figsize=(10, 5))
    plt.plot(times, temps, marker="o")
    plt.xlabel("Time (s)")
    plt.ylabel("Temperature (C)")
    plt.title("NVIDIA GPU Temperature Over Time")
    plt.grid(True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(PLOT_FILE)
    plt.close()
    print(f"Plot saved to {PLOT_FILE}")

def main() -> None:
    records: list[tuple[datetime, int]] = []
    threading.Thread(target=input_listener, daemon=True).start()
    print("Monitoring GPU temperature. Type 'stop' to finish.")
    monitor_loop(records)
    print("Stopping monitoring -- generating plot.")
    plot_data(records)

if __name__ == "__main__":
    main()

