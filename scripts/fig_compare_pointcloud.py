"""Render a side-by-side point cloud comparison: COLMAP sparse baseline vs our dense output.

Both clouds are rotated so their dominant ground-plane direction is horizontal,
then normalized to their own bounding box and drawn from the same viewing angle.
The dense cloud is randomly subsampled for rendering only; the point counts in
the panel subtitles are the real totals.
"""
import os
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


GREY = "#6b7a85"
INK = "#1a2b33"

for candidate in ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                  "/usr/share/fonts/truetype/arphic/uming.ttc"]:
    if os.path.exists(candidate):
        font_manager.fontManager.addfont(candidate)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=candidate).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})


def read_ply(path):
    with open(path, "rb") as handle:
        count = 0
        props = []
        while True:
            raw = handle.readline()
            if not raw:
                raise ValueError("PLY header has no end_header")
            line = raw.decode("ascii", "ignore").strip()
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        dtype = np.dtype([(p, "<f4") if p in ("x", "y", "z") else (p, "u1") for p in props])
        block = np.fromfile(handle, dtype=dtype, count=count)
    xyz = np.stack([block["x"], block["y"], block["z"]], axis=1).astype(np.float32)
    if "red" in props:
        rgb = np.stack([block["red"], block["green"], block["blue"]], axis=1).astype(np.float32) / 255.0
    else:
        rgb = None
    return xyz, rgb


def upright(xyz):
    """Rotate about the vertical axis so the dominant horizontal spread runs along x."""
    low, high = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
    keep = np.all((xyz >= low) & (xyz <= high), axis=1)
    trimmed = xyz[keep]
    flat = trimmed[:, [0, 2]]
    flat = flat - flat.mean(axis=0)
    cov = np.cov(flat.T)
    values, vectors = np.linalg.eigh(cov)
    main = vectors[:, int(np.argmax(values))]
    angle = -np.arctan2(main[1], main[0])
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot = np.array([[cos_a, 0.0, sin_a], [0.0, 1.0, 0.0], [-sin_a, 0.0, cos_a]])
    rotated = trimmed @ rot.T
    center = (np.percentile(rotated, 1, axis=0) + np.percentile(rotated, 99, axis=0)) / 2.0
    span = float(np.max(np.percentile(rotated, 99, axis=0) - np.percentile(rotated, 1, axis=0)))
    return (rotated - center) / span, keep


def draw(ax, xyz, rgb, title, sub, size, subsample=None, elev=34, azim=-88):
    if subsample and len(xyz) > subsample:
        pick = np.random.default_rng(5).choice(len(xyz), subsample, replace=False)
        xyz = xyz[pick]
        rgb = rgb[pick] if rgb is not None else None
    ax.scatter(xyz[:, 0], xyz[:, 2], xyz[:, 1], c=rgb, s=size,
               linewidths=0, marker=".", depthshade=False, rasterized=True)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.10, 1.0, 0.72))
    ax.set_xlim(-0.62, 0.62)
    ax.set_zlim(-0.26, 0.40)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10.4, color=INK, pad=-2, fontweight="bold")
    ax.text2D(0.5, 0.045, sub, transform=ax.transAxes, ha="center", va="bottom",
              fontsize=8.0, color=GREY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="COLMAP run directory")
    parser.add_argument("--result", type=Path, required=True, help="pipeline result directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads((args.baseline / "baseline_summary.json").read_text())
    summary = json.loads((args.result / "task_summary.log").read_text())
    baseline_seconds = baseline["seconds"]["total"]
    pipeline_seconds = summary["time"]["total"]["duration_seconds"]
    print("loading", flush=True)
    c_xyz, _ = read_ply(args.baseline / "points.ply")
    o_xyz, o_rgb = read_ply(args.result / "aligned.ply")
    print(len(c_xyz), len(o_xyz), flush=True)

    c_n, _ = upright(c_xyz)
    o_n, o_keep = upright(o_xyz)
    o_rgb = o_rgb[o_keep] if o_rgb is not None else None

    fig = plt.figure(figsize=(6.10, 3.02), dpi=420)

    ax1 = fig.add_axes([0.012, 0.155, 0.462, 0.78], projection="3d")
    draw(ax1, c_n, None, "COLMAP 稀疏重建",
         f"{len(c_xyz):,} 点 · {baseline_seconds:.1f} s", size=1.5, subsample=50920)
    ax1.collections[0].set_color(GREY) if hasattr(ax1.collections[0], "set_color") else None
    for coll in ax1.collections:
        coll._uniform_color = (0.42, 0.48, 0.52, 1.0)

    ax2 = fig.add_axes([0.518, 0.155, 0.462, 0.78], projection="3d")
    draw(ax2, o_n, o_rgb, "本文流程稠密重建",
         f"{len(o_xyz):,} 点 · {pipeline_seconds:.1f} s", size=0.10, subsample=620000)

    fig.text(0.5, 0.072,
             "两幅点云各自按包围盒归一化后，以同一视角渲染",
             ha="center", fontsize=7.4, color=GREY)
    fig.text(0.5, 0.022,
             "稠密点云渲染时下采样至 62 万点，副标题中的点数为真实总数",
             ha="center", fontsize=7.4, color=GREY, style="italic")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=420, facecolor="white")
    plt.close(fig)
    print("saved", args.out, args.out.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
