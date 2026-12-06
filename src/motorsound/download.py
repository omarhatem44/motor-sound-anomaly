"""Download and unpack one part of the MIMII dataset from Zenodo.

MIMII (Purohit et al., 2019) is licensed CC BY-SA 4.0 and is split into one
zip per (SNR, machine) pair, 7-11 GB each. Downloads resume if interrupted
and are verified against the MD5 that Zenodo publishes.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD_ID = "3384388"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
MACHINES = ("fan", "pump", "slider", "valve")
SNRS = ("-6", "0", "6")
CHUNK = 1 << 20


def archive_name(machine: str, snr: str) -> str:
    if machine not in MACHINES:
        raise ValueError(f"machine must be one of {MACHINES}")
    if snr not in SNRS:
        raise ValueError(f"snr must be one of {SNRS}")
    return f"{snr}_dB_{machine}.zip"


def _file_info(name: str) -> tuple[str, int, str | None]:
    """(download URL, size in bytes, md5) for one archive, from the Zenodo API."""
    with urllib.request.urlopen(API_URL, timeout=60) as resp:
        record = json.load(resp)
    for f in record.get("files", []):
        if f.get("key") == name:
            checksum = f.get("checksum", "")
            md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
            return f["links"]["self"], int(f["size"]), md5
    raise FileNotFoundError(f"{name} not found in Zenodo record {RECORD_ID}")


def _download(url: str, dest: Path, size: int) -> None:
    done = dest.stat().st_size if dest.exists() else 0
    if done == size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "ab" if done else "wb") as fh:
        if done and resp.status != 206:  # server ignored Range: start over
            fh.seek(0)
            fh.truncate()
            done = 0
        while chunk := resp.read(CHUNK):
            fh.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e9:6.2f} / {size / 1e9:.2f} GB", end="", flush=True)
    print()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download_mimii(
    machine: str = "pump",
    snr: str = "6",
    out_dir: str | Path = "data/mimii",
    keep_zip: bool = False,
) -> Path:
    """Download, verify and extract ``<snr>_dB_<machine>.zip`` into ``out_dir/<snr>_dB``."""
    name = archive_name(machine, snr)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / name
    target = out_dir / f"{snr}_dB"

    url, size, md5 = _file_info(name)
    print(f"[mimii] {name}: {size / 1e9:.1f} GB -> {zip_path}")
    _download(url, zip_path, size)
    if md5:
        print("[mimii] verifying MD5 ...")
        if _md5(zip_path) != md5:
            raise OSError(f"MD5 mismatch for {zip_path}; delete it and retry")
    print(f"[mimii] extracting to {target} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)
    if not keep_zip:
        zip_path.unlink()
    print("[mimii] done")
    return target
