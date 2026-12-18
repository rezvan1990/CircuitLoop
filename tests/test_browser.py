"""Headless Playwright browser verification for CircuitLoop GitHub Pages dashboard."""

from __future__ import annotations

import functools
import http.server
import os
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def run_browser_checks(capture_screenshots: bool = False) -> None:
    handler = functools.partial(QuietHandler, directory=str(DOCS_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("requestfailed", lambda req: failed_requests.append(req.url))

            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            page.wait_for_selector("#cards article", timeout=10000)

            if capture_screenshots:
                ASSETS_DIR.mkdir(parents=True, exist_ok=True)
                # 1. EN Baseline (40 km, 100%)
                page.select_option("#radius", "40")
                page.select_option("#scale", "100")
                page.screenshot(path=str(ASSETS_DIR / "dashboard_en_overview.png"), full_page=True)

                # 2. EN Extended Reach (60 km, 100%)
                page.select_option("#radius", "60")
                page.select_option("#scale", "100")
                page.screenshot(path=str(ASSETS_DIR / "dashboard_en_60km.png"), full_page=True)

                # 3. FR Baseline (40 km, 100%)
                page.click("#btn-fr")
                page.select_option("#radius", "40")
                page.select_option("#scale", "100")
                page.screenshot(path=str(ASSETS_DIR / "dashboard_fr_overview.png"), full_page=True)

                # Return to EN
                page.click("#btn-en")

            # Verify responsive layout and all 25 scenarios on mobile & desktop
            for width in (390, 1280):
                page.set_viewport_size({"width": width, "height": 900})
                for r in ("20", "40", "60", "90", "180"):
                    page.select_option("#radius", r)
                    for s in ("50", "75", "100", "125", "150"):
                        page.select_option("#scale", s)
                        assert page.locator("#rows tr").count() == 6
                        assert page.evaluate(
                            "document.documentElement.scrollWidth <= innerWidth"
                        ), f"Horizontal overflow at width={width}, r={r}, s={s}"

            # Verify bilingual toggle
            page.click("#btn-fr")
            assert "rebuts" in page.locator("#title").inner_text().lower()
            page.click("#btn-en")
            assert "pcb scrap" in page.locator("#title").inner_text().lower()

            # Verify clicking a matrix cell updates controls
            page.locator('#matrix td[data-r="60"][data-s="125"]').click()
            assert page.locator("#radius").input_value() == "60"
            assert page.locator("#scale").input_value() == "125"

            # Verify CSV download
            with page.expect_download() as download:
                page.click("#save")
            lines = Path(download.value.path()).read_text(encoding="utf-8").splitlines()
            assert len(lines) == 7, f"Expected 7 CSV lines, got {len(lines)}"

            browser.close()
    finally:
        server.shutdown()

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not failed_requests, f"Failed requests: {failed_requests}"
    print("Playwright verification passed: 0 console errors, 0 page errors, 0 failed requests.")


if __name__ == "__main__":
    capture = os.environ.get("CAPTURE_SCREENSHOTS", "0") == "1"
    run_browser_checks(capture_screenshots=capture)
