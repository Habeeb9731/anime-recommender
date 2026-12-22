"""Replace Streamlit's boot page branding, so the first frame a visitor sees is ours, and add the chat widget.

The widget (app/assets/ask) is inlined here rather than rendered by the app, so it sits outside Streamlit's
React tree and keeps its conversation across every rerun.

Runs while the Docker image is built. Safe to run more than once.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
from pathlib import Path

MARKER = "brand-boot"
TITLE = "AnimeRec"
DESCRIPTION = "Tell it what you loved and get ten anime picks, each with a reason."
BOOT = """<style id="brand-boot">
html, body, #root { background: #000 !important; }
[data-testid="stAppSkeleton"], [data-testid="stStatusWidget"], [data-testid="stDecoration"], [data-testid="stToolbar"] { display: none !important; }
#brand-splash { position: fixed; inset: 0; z-index: 2147483000; background: #000; display: grid; place-items: center; transition: opacity .25s ease, visibility .25s ease; animation: brand-giveup 0s 15s forwards; }
#brand-splash img { width: 64px; height: 64px; animation: brand-pulse 1.1s ease-in-out infinite alternate; }
body:has(.hero, .ob-head, .ob-loader, [data-testid="stAlert"]) #brand-splash { opacity: 0; visibility: hidden; }
@keyframes brand-pulse { from { opacity: .55; transform: scale(.94); } to { opacity: 1; transform: scale(1.04); } }
@keyframes brand-giveup { to { opacity: 0; visibility: hidden; } }
@media (prefers-reduced-motion: reduce) { #brand-splash img { animation: none; } }
#brand-intro { position: fixed; inset: 0; z-index: 2147483001; background: #000; transition: opacity .45s ease; }
#brand-intro.done { opacity: 0; pointer-events: none; }
#brand-intro video { width: 100%; height: 100%; object-fit: cover; display: block; }
#brand-intro button { position: absolute; right: max(1.2rem, env(safe-area-inset-right)); bottom: max(1.2rem, env(safe-area-inset-bottom)); font: 500 .9rem Inter, system-ui, sans-serif; color: #fff; background: rgba(0,0,0,.5); border: 1px solid rgba(255,255,255,.3); border-radius: 999px; padding: .6rem 1.1rem; cursor: pointer; }
</style>"""
# The intro video plays once per browser session, over the logo splash, which stays behind it until the app is ready.
INTRO = """<div id="brand-intro"><video muted playsinline preload="auto" aria-label="AnimeRec intro"></video><button type="button">Skip</button></div>
<script>(function () {
  var el = document.getElementById("brand-intro"), video = el.querySelector("video"), timer;
  function remove() { el.remove(); }
  function finish() { clearTimeout(timer); video.pause(); el.classList.add("done"); setTimeout(remove, 450); }
  var seen = false;
  try { seen = sessionStorage.getItem("animerec-intro") === "1"; sessionStorage.setItem("animerec-intro", "1"); } catch (e) {}
  if (seen || matchMedia("(prefers-reduced-motion: reduce)").matches) { remove(); return; }
  video.src = "./intro-" + (matchMedia("(max-aspect-ratio: 5/4)").matches ? "tall" : "wide") + ".mp4";
  video.addEventListener("ended", finish);
  video.addEventListener("error", finish);
  el.querySelector("button").addEventListener("click", finish);
  timer = setTimeout(finish, 7000);
  var p = video.play(); if (p && p.catch) p.catch(finish);
})();</script>"""
INTRO_VIDEOS = ("wide", "tall")


def brand_html(html: str, logo_svg: bytes, widget: tuple[str, str] | None = None) -> str:
    """Return the boot page with our title, background, splash screen and, if given, the chat widget (css, js)."""
    if MARKER in html:
        return html
    tag = f"<title>{TITLE}</title>"
    html = re.sub(r"<title>.*?</title>", tag, html, count=1, flags=re.S) if "<title>" in html else html.replace("</head>", f"{tag}</head>", 1)
    meta = f'<meta name="description" content="{DESCRIPTION}" /><meta name="theme-color" content="#000000" />'
    html = html.replace("</head>", f"{meta}{BOOT}</head>", 1)
    data = base64.b64encode(logo_svg).decode()
    splash = f'<div id="brand-splash"><img src="data:image/svg+xml;base64,{data}" alt="AnimeRec"></div>{INTRO}'
    html = re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + splash, html, count=1)
    if widget:
        css, js = widget
        html = html.replace("</head>", f'<style id="ask-widget">{css}</style></head>', 1)
        html = html.replace("</body>", f"<script>{js}</script></body>", 1)
    return html


def main() -> None:
    import streamlit

    root = Path(__file__).resolve().parents[1]
    static = Path(streamlit.__file__).parent / "static"
    index = static / "index.html"
    ask = root / "app" / "assets" / "ask"
    widget = ((ask / "ask.css").read_text(), (ask / "ask.js").read_text())
    index.write_text(brand_html(index.read_text(), (root / "app" / "assets" / "logo_mark.svg").read_bytes(), widget))
    shutil.copy(root / "app" / "assets" / "favicon.png", static / "favicon.png")
    for shape in INTRO_VIDEOS:
        shutil.copy(root / "app" / "assets" / "intro" / f"{shape}.mp4", static / f"intro-{shape}.mp4")
    manifest = static / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        data.update(name=TITLE, short_name=TITLE)
        manifest.write_text(json.dumps(data))
    print("Branded", index)


if __name__ == "__main__":
    main()
