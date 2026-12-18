"""Headless Chromium verification of the CircuitLoop dashboard and GIS maps via Playwright."""

from __future__ import annotations

import functools
import http.server
import os
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"


def run_browser_checks(capture_screenshots: bool = False) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DOCS))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
            page = context.new_page()

            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.on(
                "requestfailed",
                lambda req: failed_requests.append(f"{req.url}: {req.failure}")
                if "127.0.0.1" in req.url
                else None,
            )

            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="domcontentloaded")
            page.wait_for_selector("#kpis .kpi")
            assert page.locator("#network svg circle").count() == 6
            assert page.locator("#matrix td.mat-cell").count() == 25

            if capture_screenshots:
                ASSETS.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(ASSETS / "dashboard_en_overview.png"), full_page=True)

            # Verify CSV download
            with page.expect_download() as dl_info:
                page.click("#download-csv")
            dl = dl_info.value
            csv_text = Path(dl.path()).read_text(encoding="utf8")
            lines = [ln for ln in csv_text.strip().splitlines() if ln]
            assert len(lines) == 7, f"Expected 7 CSV lines, got {len(lines)}"

            # Verify all 5 tabs render cleanly
            for tab_id, panel_id in [
                ("#t-ml", "#panel-ml"),
                ("#t-qc", "#panel-qc"),
                ("#t-ir", "#panel-ir"),
                ("#t-env", "#panel-env"),
            ]:
                page.click(tab_id)
                assert page.locator(f"{panel_id}.active").count() == 1
                if capture_screenshots and tab_id == "#t-qc":
                    page.wait_for_timeout(800)
                    page.screenshot(path=str(ASSETS / "dashboard_en_maps.png"), full_page=True)

            # Verify French toggle on Overview
            page.click("#t-opt")
            page.click("#btn-fr")
            assert page.evaluate("document.documentElement.lang") == "fr"
            assert "rebuts" in page.locator("#title").inner_text().lower()
            if capture_screenshots:
                page.screenshot(path=str(ASSETS / "dashboard_fr_overview.png"), full_page=True)

            # Verify region.html loads cleanly
            page.goto(f"http://127.0.0.1:{port}/region.html", wait_until="domcontentloaded")
            assert "Bas-Saint-Laurent" in page.title()

            # Verify mobile responsive layout (390px)
            mobile_ctx = browser.new_context(viewport={"width": 390, "height": 844})
            m_page = mobile_ctx.new_page()
            m_page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="domcontentloaded")
            m_page.wait_for_selector("#kpis .kpi")
            if capture_screenshots:
                m_page.screenshot(path=str(ASSETS / "dashboard_mobile_en.png"), full_page=False)
            mobile_ctx.close()
            browser.close()
    finally:
        server.shutdown()

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not failed_requests, f"Failed local requests: {failed_requests}"
    print("Playwright verification passed: 0 console errors, 0 page errors, 0 failed local requests.")


if __name__ == "__main__":
    capture = os.environ.get("CAPTURE_SCREENSHOTS", "0") == "1"
    run_browser_checks(capture_screenshots=capture)
