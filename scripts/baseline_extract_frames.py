"""导出主样例实际参与重建的 81 帧，供传统方法基线使用。

aligned.npz 里的 frame_ids 是「按每秒 3 帧抽取后的帧序号」，
源视频帧号需要乘以抽样间隔（fps / extract_fps，本例为 10）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--extract-fps", type=float, default=3.0)
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        parser.error(f"output directory already exists: {out}; choose a new --out directory")
    if not np.isfinite(args.extract_fps) or args.extract_fps <= 0:
        parser.error("--extract-fps must be positive and finite")
    with np.load(args.npz, allow_pickle=False) as data:
        frame_ids = np.asarray(data["frame_ids"], dtype=np.int64)
    if frame_ids.ndim != 1 or len(frame_ids) == 0 or np.any(frame_ids < 0) or len(np.unique(frame_ids)) != len(frame_ids):
        parser.error("frame_ids must be nonempty, unique, nonnegative frame indices")

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        parser.error("cannot open --video")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        parser.error("video FPS must be positive and finite")
    interval = max(1, int(round(fps / args.extract_fps)))
    source_ids = [int(i) * interval for i in frame_ids]

    out.mkdir(parents=True, exist_ok=False)

    wanted = dict(zip(source_ids, range(len(source_ids))))
    last = max(source_ids)
    index = 0
    written = 0
    while index <= last:
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            order = wanted[index]
            saved = cv2.imwrite(
                str(out / f"{order:03d}_src{index:05d}.jpg"),
                image,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            if not saved:
                capture.release()
                raise OSError(f"failed to write frame {index}")
            written += 1
        index += 1
    capture.release()

    if written != len(frame_ids):
        raise RuntimeError(f"incomplete extraction: wrote {written}/{len(frame_ids)} frames")

    meta = {
        "video": str(args.video),
        "fps": fps,
        "extract_fps": args.extract_fps,
        "frame_interval": interval,
        "selected_frames": int(frame_ids.size),
        "written": written,
        "source_frame_ids": source_ids,
    }
    (out.parent / "frames_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "source_frame_ids"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
