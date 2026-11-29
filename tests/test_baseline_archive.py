"""Archival baseline commands must not remove existing experiment output."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(monkeypatch, script, *args):
    monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
    runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


def test_frame_export_keeps_existing_output(tmp_path, monkeypatch):
    out = tmp_path / "frames"
    out.mkdir()
    marker = out / "original.jpg"
    marker.write_bytes(b"keep")
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, "baseline_extract_frames.py", "--video", "missing", "--npz", "missing", "--out", out)
    assert exc.value.code == 2
    assert marker.read_bytes() == b"keep"


def test_frame_export_rejects_invalid_rate(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, "baseline_extract_frames.py", "--video", "missing", "--npz", "missing", "--out", tmp_path / "out", "--extract-fps", "0")
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


def test_frame_export_rejects_short_video(tmp_path, monkeypatch):
    import cv2
    video = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    assert writer.isOpened()
    writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()
    np.savez(tmp_path / "selected.npz", frame_ids=np.array([0, 50]))
    with pytest.raises(RuntimeError, match="incomplete extraction"):
        invoke(monkeypatch, "baseline_extract_frames.py", "--video", video, "--npz", tmp_path / "selected.npz", "--out", tmp_path / "frames", "--extract-fps", "10")
    assert not (tmp_path / "frames_meta.json").exists()


def test_colmap_keeps_existing_output(tmp_path, monkeypatch):
    pytest.importorskip("pycolmap")
    work = tmp_path / "run"
    work.mkdir()
    marker = work / "baseline_summary.json"
    marker.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, "baseline_colmap.py", "--images", tmp_path, "--work", work)
    assert exc.value.code == 2
    assert marker.read_text() == "{}"
