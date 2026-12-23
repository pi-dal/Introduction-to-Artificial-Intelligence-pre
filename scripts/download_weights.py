"""Download pre-trained BBBC048 checkpoints from GitHub Release v1.0.0 into outputs/checkpoints/.

Usage:
    uv run python scripts/download_weights.py
    uv run python scripts/download_weights.py --only m6
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "outputs" / "checkpoints"
RELEASE_BASE = (
    "https://github.com/pi-dal/Introduction-to-Artificial-Intelligence-pre"
    "/releases/download/v1.0.0"
)

ASSETS: dict[str, list[tuple[str, str]]] = {
    "m6": [
        ("m6_best.pt", "M6_LabelFree_KD_ResNet18/best.pt"),
        ("m6_vstain_decoder.pt", "M6_LabelFree_KD_ResNet18/vstain_decoder.pt"),
    ],
    "m6a": [
        ("m6a_best.pt", "M6a_LabelFree_ResNet18/best.pt"),
    ],
    "m4": [
        ("m4_best.pt", "M4_ResNet18_Cyclic/best.pt"),
    ],
    "m5": [
        ("m5_best.pt", "M5_LabelFree_CBAM/best.pt"),
    ],
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000 and not force:
        print(f"[Skip] Already exists: {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[Download] {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "bbbc048-weight-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    assert tmp.stat().st_size > 100_000, f"Downloaded file looks truncated: {tmp}"
    os.replace(tmp, dest)
    print(f"[OK] Saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pre-trained BBBC048 model checkpoints.")
    parser.add_argument(
        "--only",
        choices=["all", "m6", "m6a", "m4", "m5"],
        default="all",
        help="Which checkpoint group to download (default: all).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    keys = list(ASSETS.keys()) if args.only == "all" else [args.only]
    for k in keys:
        for asset_name, rel_dest in ASSETS[k]:
            download_file(f"{RELEASE_BASE}/{asset_name}", CKPT_DIR / rel_dest, force=args.force)
    print("All requested checkpoints are ready under outputs/checkpoints/.")


if __name__ == "__main__":
    main()
