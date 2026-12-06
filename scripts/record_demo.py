"""Record docs/demo.gif and docs/dashboard.png from the running dashboard.

Dev-only helper (needs ``pip install playwright pillow`` and a Chrome/Chromium):

    streamlit run src/motorsound/dashboard.py --server.headless true --server.port 8599
    python scripts/record_demo.py --url http://localhost:8599 --out docs
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary")
    ap.add_argument("--seconds", type=float, default=9.0, help="how long to record after Run")
    ap.add_argument("--fps", type=float, default=4.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(executable_path=args.chrome)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.goto(args.url)
        page.get_by_text("Score history").wait_for(timeout=60_000)
        time.sleep(2)
        page.screenshot(path=str(out / "dashboard.png"), full_page=True)

        page.get_by_role("button", name="▶ Run").click()
        time.sleep(0.5)
        frames, t0 = 0, time.monotonic()
        while time.monotonic() - t0 < args.seconds:
            page.screenshot(
                path=f"{tmp}/f{frames:04d}.png",
                clip={"x": 0, "y": 0, "width": 1440, "height": 1000},
            )
            frames += 1
            time.sleep(max(0.0, frames / args.fps - (time.monotonic() - t0)))
        browser.close()

        palette = f"{tmp}/palette.png"
        scale = f"fps={args.fps},scale=960:-1:flags=lanczos"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(args.fps),
                "-i",
                f"{tmp}/f%04d.png",
                "-vf",
                f"{scale},palettegen=max_colors=128",
                palette,
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(args.fps),
                "-i",
                f"{tmp}/f%04d.png",
                "-i",
                palette,
                "-lavfi",
                f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                str(out / "demo.gif"),
            ],
            check=True,
        )
    print(f"wrote {out / 'dashboard.png'} and {out / 'demo.gif'} ({frames} frames)")


if __name__ == "__main__":
    main()
