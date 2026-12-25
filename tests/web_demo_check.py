"""Run every sample in a real browser and compare it with the Flask app's own model code.

    python tests/web_demo_check.py            (needs _site from scripts/build_web_demo.sh, and playwright)
"""
import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "_site"
sys.path.insert(0, str(ROOT / "flask_app"))
from services import gradcam_service, prediction_service as service  # noqa: E402


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=SITE))
threading.Thread(target=server.serve_forever, daemon=True).start()
samples = json.loads((SITE / "samples/samples.json").read_text())
assert len(samples) == 7
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
    page = browser.new_page(viewport={"width": 1280, "height": 1000})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{server.server_port}/")
    page.wait_for_selector("#samples button")
    for number, sample in enumerate(samples):
        page.locator("#samples button").nth(number).click()
        page.wait_for_function("id => window.lastResult?.id === id", arg=sample["id"], timeout=120000)
        page.wait_for_function("!document.querySelector('#samples button').disabled")
        web = page.evaluate("window.lastResult")
        image = service.load_single_image(str(SITE / "samples" / f"{sample['id']}.jpg"))
        app = service.model.predict(image, verbose=0)[0]
        heat = gradcam_service.make_gradcam_heatmap(image, service.model, "top_conv", int(app.argmax()))
        gap, heat_gap = np.abs(app - web["p"]).max(), np.abs(heat.ravel() - web["heat"]).max()
        print(f"{sample['id']} recorded {sample['recorded']:5} answer {service.CLASS_NAMES[int(np.argmax(web['p']))]:5} "
              f"{max(web['p']):.3f} melanoma {web['p'][4]:.3f} withheld {web['held']} | gap {gap:.4f} heatmap gap {heat_gap:.3f}")
        assert gap < 0.02 and heat_gap < 0.15
        if os.environ.get("SHOTS"):
            page.screenshot(path=f"{os.environ['SHOTS']}/{number + 1}.png", full_page=True)
    assert not errors, errors
    browser.close()
print("The browser demo matches the app.")
