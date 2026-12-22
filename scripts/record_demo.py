"""Record a backup video of the running Gradio demo (headless browser, no screen capture needed).

    python app/demo.py --run demo/final_gated_het_s0 --tiles demo/examples --cache-dir demo &   # start the demo
    pip install playwright && python -m playwright install chromium
    python scripts/record_demo.py --tile turkey-earthquake_00000918 --out demo/demo_backup.webm

Walks through the conditions given by --conditions (default: clean, strong speckle, SAR missing,
wrong optical tile), pausing on each so the viewer can read the damage map, the field-team list and
the gate weights. Writes a .webm video (Playwright's format).
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

DEFAULT_CONDITIONS = ["Clean", "Strong speckle (L=1)", "SAR missing", "Optical from another tile"]


def choose(page, label: str, value: str) -> None:
    box = page.get_by_label(label)
    box.click()
    page.get_by_role("option", name=value, exact=True).click()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--tile", required=True)
    ap.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS)
    ap.add_argument("--pause", type=float, default=6.0, help="seconds to stay on each condition")
    ap.add_argument("--out", default="demo/demo_backup.webm")
    ap.add_argument("--executable", help="browser binary, if Playwright's own is not installed")
    ap.add_argument("--screenshots", help="also save one full-page PNG per condition in this folder")
    ap.add_argument("--no-video", action="store_true", help="screenshots only")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    tmp = Path(tempfile.mkdtemp())
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.executable) if args.executable else p.chromium.launch()
        video_opts = {} if args.no_video else {"record_video_dir": str(tmp),
                                                "record_video_size": {"width": 1440, "height": 900}}
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, **video_opts)
        page = ctx.new_page()
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_selector("text=buildings", timeout=60_000)  # first assessment loaded
        choose(page, "Tile", args.tile)
        for cond in args.conditions:
            choose(page, "Input condition", cond)
            page.get_by_role("button", name="Assess").click()
            page.wait_for_timeout(1500)
            page.mouse.wheel(0, -5000)
            page.wait_for_timeout(args.pause * 500)
            page.mouse.wheel(0, 900)  # scroll to the summary and the field-team table
            page.wait_for_timeout(args.pause * 500)
            if args.screenshots:
                shots = Path(args.screenshots)
                shots.mkdir(parents=True, exist_ok=True)
                name = "".join(ch if ch.isalnum() else "_" for ch in cond).strip("_").lower()
                page.screenshot(path=str(shots / f"{args.tile}_{name}.png"), full_page=True)
        if args.no_video:
            ctx.close()
            browser.close()
            return
        video = page.video
        ctx.close()  # the video is finalised on close
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        video.save_as(out)
        browser.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print(out)


if __name__ == "__main__":
    main()
