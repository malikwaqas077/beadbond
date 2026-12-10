"""Save one dashboard screenshot per tab into docs/."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8771"
DOCS = ROOT / "docs"


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8771",
         "--server.headless", "true", "--server.address", "127.0.0.1"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            urllib.request.urlopen(URL, timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    else:
        proc.terminate()
        raise SystemExit("streamlit did not start")
    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(URL)
            page.get_by_text("Synthetic data only").wait_for(timeout=120_000)
            page.wait_for_timeout(1500)
            shots = {
                "print.png": "Print log",
                "causes.png": "Failure causes",
                "model.png": "Model vs rule",
                "advice.png": "Setpoint advice",
                "limits.png": "Limits",
            }
            for name, tab in shots.items():
                page.get_by_role("tab", name=tab).click()
                page.wait_for_timeout(1800)
                page.screenshot(path=str(DOCS / name))
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("wrote", ", ".join(shots))


if __name__ == "__main__":
    main()
