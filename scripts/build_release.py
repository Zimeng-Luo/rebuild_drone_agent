"""Build a release archive from a committed Git tree plus the built Web UI."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--out", type=Path, default=Path("dist"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", args.ref + "^{commit}"], cwd=root, text=True).strip()
    version = subprocess.check_output(["git", "show", f"{commit}:VERSION"], cwd=root, text=True).strip()
    static = root / "app" / "static"
    if not (static / "index.html").is_file():
        parser.error("build the frontend first: cd frontend && npm ci && npm run build")
    # A release must combine the selected source with its matching build.
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != commit:
        parser.error("--ref must resolve to checked-out HEAD; rebuild the UI for that checkout")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root, text=True).strip():
        parser.error("commit changes before building the archive")
    args.out.mkdir(parents=True, exist_ok=True)
    archive_path = args.out / f"aeroscape-{version}-linux.zip"
    if archive_path.exists():
        parser.error(f"archive already exists: {archive_path}")
    prefix = f"aeroscape-{version}/"
    source = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=root)
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(source)) as tar:
        for entry in tar:
            if entry.isfile():
                files[entry.name] = tar.extractfile(entry).read()
    for path in sorted(static.rglob("*")):
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    manifest = {
        "version": version, "commit": commit,
        "files": {name: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                  for name, body in sorted(files.items())},
    }
    files["RELEASE_MANIFEST.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, body in sorted(files.items()):
            entry = zipfile.ZipInfo(prefix + name, date_time=(2026, 11, 29, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, body)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    checksum = archive_path.with_suffix(".zip.sha256")
    checksum.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(archive_path), "sha256": digest, "files": len(files), "commit": commit}, indent=2))


if __name__ == "__main__":
    main()
