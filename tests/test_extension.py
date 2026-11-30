"""Smoke checks for the MathIR Chrome Extension manifest, HTML, and JS bindings."""

import json
import os
import re

EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "extension"))


def test_extension_files():
    manifest_path = os.path.join(EXT_DIR, "manifest.json")
    html_path = os.path.join(EXT_DIR, "popup.html")
    js_path = os.path.join(EXT_DIR, "popup.js")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["manifest_version"] == 3
    assert manifest["action"]["default_popup"] == "popup.html"
    assert "activeTab" in manifest["permissions"]
    assert "scripting" in manifest["permissions"]

    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()
    with open(js_path, "r", encoding="utf-8") as f:
        js = f.read()

    # MV3 CSP forbids inline scripts and inline event handlers
    assert "<script src=\"popup.js\"></script>" in html
    assert "onclick=" not in html.lower()

    dom_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    assert dom_ids, "Expected DOM IDs referenced in popup.js"
    for dom_id in dom_ids:
        assert f'id="{dom_id}"' in html, f"Missing element id={dom_id} in popup.html"

    assert "/search" in html
    assert "vendor/katex/katex.min.js" in html
    assert "vendor/katex/katex.min.css" in html
    assert os.path.isfile(os.path.join(EXT_DIR, "vendor", "katex", "katex.min.js"))
    assert os.path.isfile(os.path.join(EXT_DIR, "vendor", "katex", "katex.min.css"))
    assert "fetch(endpoint" in js


if __name__ == "__main__":
    test_extension_files()
    print("✓ Chrome Extension smoke checks passed!")
