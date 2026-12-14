"""Download and extract the VisA dataset (CC BY 4.0) into data/raw/.

Source: https://github.com/amazon-science/spot-diff
Images are never committed; data/raw/ is git-ignored.
"""

from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
RAW = Path(__file__).resolve().parent / "raw"
ARCHIVE = RAW / "VisA_20220922.tar"
EXPECTED_BYTES = 1_929_840_640


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    done = ARCHIVE.stat().st_size if ARCHIVE.exists() else 0
    if done == EXPECTED_BYTES:
        print("archive already downloaded")
        return
    req = urllib.request.Request(URL, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req) as resp, open(ARCHIVE, "ab" if done else "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    if ARCHIVE.stat().st_size != EXPECTED_BYTES:
        sys.exit("size mismatch: download incomplete, rerun to resume")


def extract() -> None:
    target = RAW / "candle"
    if target.exists():
        print("already extracted")
        return
    with tarfile.open(ARCHIVE) as tar:
        root = RAW.resolve()
        for member in tar.getmembers():
            if not (root / member.name).resolve().is_relative_to(root):
                sys.exit(f"unsafe path in archive: {member.name}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(RAW, filter="data")
        else:  # Python < 3.11.4: paths were validated above
            tar.extractall(RAW)


if __name__ == "__main__":
    download()
    extract()
    print("done:", RAW)
