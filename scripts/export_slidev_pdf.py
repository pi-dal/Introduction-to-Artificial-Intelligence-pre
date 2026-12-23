"""通过 Playwright 渲染已构建的 Slidev SPA，自动检测页数并逐页截取 2x 高清 PNG 与 16:9 PDF。"""

from __future__ import annotations

import functools
import http.server
import re
import shutil
import socketserver
import threading
import time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent / "slidev-deck"
SLIDES_MD = ROOT / "slides.md"
DIST = ROOT / "dist"
PREV_DIR = ROOT / "preview"
OUT_PDF = ROOT / "BBBC048_Slidev演示.pdf"


def count_slides(md_path: Path) -> int:
    """按 Slidev 规则统计 slides.md 的实际总页数（跳过 per-slide YAML frontmatter）。"""
    parts = re.split(r"(?m)^---\s*$", md_path.read_text(encoding="utf-8"))
    count = 0
    i = 2
    while i < len(parts):
        chunk = parts[i].strip()
        if re.fullmatch(r"(?:[a-zA-Z0-9_-]+:\s*.+\n?)+", chunk) and i + 1 < len(parts):
            count += 1
            i += 2
        else:
            count += 1
            i += 1
    return max(count, 1)


def detect_browser_executable() -> str | None:
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac_chrome.exists():
        return str(mac_chrome)
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


class SPAHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        target = DIST / path.lstrip("/")
        if path != "/" and not target.exists():
            self.path = "/index.html"
        return super().do_GET()

    def log_message(self, format, *args):
        pass


def main() -> None:
    total_slides = count_slides(SLIDES_MD)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in PREV_DIR.glob("slide-*.png"):
        old_png.unlink()
    handler = functools.partial(SPAHandler, directory=str(DIST))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    png_paths: list[Path] = []
    try:
        with sync_playwright() as p:
            exe = detect_browser_executable()
            launch_kw = {"executable_path": exe, "headless": True} if exe else {"headless": True}
            browser = p.chromium.launch(**launch_kw)
            context = browser.new_context(
                viewport={"width": 980, "height": 551},
                device_scale_factor=2,
            )
            page = context.new_page()
            page.route("**/*fonts.googleapis.com/**", lambda route: route.abort())
            page.route("**/*fonts.gstatic.com/**", lambda route: route.abort())

            for i in range(1, total_slides + 1):
                url = f"http://127.0.0.1:{port}/{i}?clicks=99"
                page.goto(url, wait_until="domcontentloaded", timeout=20000)
                page.wait_for_selector(f".slidev-page-{i}", state="visible", timeout=10000)
                page.evaluate(
                    "() => Promise.all(Array.from(document.images).map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = img.onerror = r })))"
                )
                time.sleep(0.45)
                out_png = PREV_DIR / f"slide-{i:02d}.png"
                page.screenshot(path=str(out_png))
                png_paths.append(out_png)
                print(f"Captured slide-{i:02d}.png ({i}/{total_slides})")

            browser.close()
    finally:
        httpd.shutdown()

    imgs = [Image.open(p).convert("RGB") for p in png_paths]
    imgs[0].save(OUT_PDF, save_all=True, append_images=imgs[1:], resolution=150.0)
    print(f"Exported Slidev PDF ({len(imgs)} slides): {OUT_PDF}")


if __name__ == "__main__":
    main()
