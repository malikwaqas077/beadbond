"""Captioned walkthrough. The mp4 is written where you pass it, never committed.

    python scripts/record_demo.py /path/BeadBond_Demo_Waqas_Ahmad.mp4
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8771"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "docs" / "BeadBond_Demo_Waqas_Ahmad.mp4"
TMP = OUT.parent / "_beadbond_video_tmp"
W, H = 1440, 900

OVERLAY = """
([kind, title, sub]) => {
  let el = document.getElementById('bb-cap');
  if (!el) { el = document.createElement('div'); el.id = 'bb-cap'; document.body.appendChild(el); }
  if (kind === 'none') { el.style.display = 'none'; return; }
  if (kind === 'card') {
    el.style.cssText = 'display:flex;position:fixed;inset:0;z-index:2147483647;background:linear-gradient(160deg,#0f3d5e,#1d6a8a);' +
      'color:#fff;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:64px;' +
      'font-family:Segoe UI,Arial,sans-serif;';
    el.innerHTML = '<div style="font-size:52px;font-weight:700;margin-bottom:22px">' + title + '</div>' +
                   '<div style="font-size:26px;line-height:1.45;max-width:1100px">' + sub + '</div>';
  } else {
    el.style.cssText = 'display:block;position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:2147483647;width:1180px;' +
      'background:rgba(15,61,94,.94);color:#fff;padding:16px 26px;border-radius:12px;' +
      'font-family:Segoe UI,Arial,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,.35);';
    el.innerHTML = '<div style="font-size:15px;letter-spacing:.06em;text-transform:uppercase;color:#b7d4ea;margin-bottom:6px">' +
                   title + '</div><div style="font-size:22px;line-height:1.4">' + sub + '</div>';
  }
}
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8771",
         "--server.headless", "true", "--server.address", "127.0.0.1"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    frames: list[tuple[Path, float]] = []
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(URL, timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise SystemExit("streamlit did not start")
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": W, "height": H})
            page.goto(URL)
            page.get_by_text("Synthetic data only").wait_for(timeout=120_000)
            page.wait_for_timeout(1500)

            def snap(kind, title="", sub="", hold=6.0):
                page.evaluate(OVERLAY, [kind, title, sub])
                page.wait_for_timeout(350)
                path = TMP / f"frame_{len(frames):03d}.png"
                page.screenshot(path=str(path))
                frames.append((path, hold))

            def tab(name):
                page.evaluate(OVERLAY, ["none", "", ""])
                page.get_by_role("tab", name=name).click()
                page.wait_for_timeout(1600)

            def scroll(px):
                page.mouse.move(720, 500)
                page.mouse.wheel(0, px)
                page.wait_for_timeout(700)

            snap(
                "card",
                "BeadBond",
                "Process control for large-format polymer printing"
                "<br><br>A demo by <b>Waqas Ahmad</b> for the University of Exeter × Rapid Fusion KTP"
                "<br>Vacancy 0899"
                "<br><br><span style='font-size:22px'>All of this data is synthetic. It is not a Rapid Fusion print.</span>",
                8.5,
            )
            scroll(120)
            snap(
                "bar",
                "1 · A print log",
                "Each layer records robot speed, extrusion, melt temperature, local preheat, the bead that was laid, "
                "and how hot the previous layer still was when the next bead landed.",
                10.0,
            )
            scroll(420)
            snap(
                "bar",
                "2 · Bead width",
                "The shaded band is the window I set for this made-up cell, 11 to 13.2 mm around a 12 mm bead. "
                "The dotted line is the fitted geometry model.",
                8.0,
            )
            scroll(380)
            snap(
                "bar",
                "3 · Interface temperature",
                "This is the temperature of the previous bead at the moment the next one arrives. "
                "Below 142 °C the synthetic cell calls the bond cold. Above 188 °C the bead sags. "
                "Those limits are not a polymer datasheet.",
                9.0,
            )
            tab("Failure causes")
            snap(
                "bar",
                "4 · Why layers fail",
                "Cold interfaces, beads that tore because the robot outran the extruder, beads that are too narrow or too wide, "
                "and sag when local preheat or a short layer leaves the interface too hot.",
                8.5,
            )
            tab("Model vs rule")
            snap(
                "bar",
                "5 · Fitted model against a flow-over-speed rule",
                "The model is fit only on the earlier prints. On the later ones it estimates interface temperature to about 2 °C, "
                "against about 31 °C for a rule that ignores preheat and pellet lag.",
                9.0,
            )
            scroll(420)
            snap(
                "bar",
                "6 · Running the print again with the advisor",
                "Same synthetic cell, sensor noise off. A long cold part goes from every layer failing to a few percent. "
                "A part that was already in the window is left alone.",
                8.5,
            )
            tab("Setpoint advice")
            snap(
                "bar",
                "7 · One layer, one small change",
                "The advisor tries a nearby step in speed, flow, melt temperature and preheat. "
                "Faster travel gives the previous bead less time to cool, so flow has to come up with it or the bead goes thin.",
                9.0,
            )
            scroll(480)
            snap(
                "bar",
                "8 · The whole print, with that advice kept",
                "The setpoints stay where the advisor put them. They are not put back to the original recipe each layer. "
                "This replay is the made-up cell, not a robot.",
                8.0,
            )
            tab("Limits")
            snap(
                "bar",
                "9 · What this is not",
                "Not a real polymer, not DSC or TGA, not finite element analysis, and not cleared to drive a machine. "
                "The scores show that the fit recovered a cell I built. That is a starting point, not a finished process model.",
                9.0,
            )
            snap(
                "card",
                "github.com/malikwaqas077/beadbond",
                "Python · a fitted cooling and bead model · Streamlit · pytest · CI · v0.1.0"
                "<br><br>Waqas Ahmad · malikwaqas077@gmail.com",
                6.5,
            )
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    list_path = TMP / "frames.txt"
    lines = []
    for path, dur in frames:
        lines.append(f"file '{path}'")
        lines.append(f"duration {dur:.2f}")
    lines.append(f"file '{frames[-1][0]}'")
    list_path.write_text("\n".join(lines) + "\n")
    ffm = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffm, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-crf", "23", "-preset", "medium",
            "-movflags", "+faststart", str(OUT),
        ],
        check=True,
    )
    shutil.rmtree(TMP, ignore_errors=True)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
