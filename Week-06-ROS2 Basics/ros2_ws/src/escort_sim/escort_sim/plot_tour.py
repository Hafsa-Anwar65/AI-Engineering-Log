"""Day 42 · Draw the saved map with the path the robot drove (from tour_report.json).

    ros2 run escort_sim plot_tour tour_report.json tour.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from PIL import Image

from escort_sim.tour import load_places


def main():
    report_path = sys.argv[1] if len(sys.argv) > 1 else "tour_report.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "tour.png"
    report = json.load(open(report_path))
    maps = os.path.join(get_package_share_directory("escort_sim"), "maps")
    meta = yaml.safe_load(open(os.path.join(maps, "bank_branch.yaml")))
    img = np.array(Image.open(os.path.join(maps, meta["image"])))
    res, (ox, oy, _) = meta["resolution"], meta["origin"]
    h, w = img.shape
    extent = [ox, ox + w * res, oy, oy + h * res]          # pixels -> metres

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(img, cmap="gray", extent=extent, origin="upper")
    colours = ["#0F766E", "#E4572E", "#3A86FF", "#8338EC"]
    for r, c in zip(report, colours):
        if r.get("path"):
            xs, ys = zip(*r["path"])
            ax.plot(xs, ys, "-", color=c, lw=2, label=f"to {r['stop']} ({r['seconds']}s)")
    places = load_places()
    for name, (x, y) in places.items():
        ax.plot(x, y, "*", ms=14, color="#F7B32B", mec="black")
        ax.text(x + 0.2, y + 0.2, name, fontsize=10, weight="bold")
    ax.plot(0, 0, "o", ms=9, color="black")
    ax.text(0.2, -0.5, "start", fontsize=9)
    reached = sum(r["reached"] for r in report)
    ax.set_title(f"EscortBot tour in Gazebo: {reached}/{len(report)} stops reached with Nav2")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
