"""Read-only results page for all sections.

    uv run src/viewer/app.py            -> http://127.0.0.1:8000
    uv run uvicorn viewer.app:app --app-dir src --reload

The app is generic: create_app(sections) works for any list of Section objects
(sections.py). Nothing is cached except thumbnails, so rerun a script and reload.
"""
import sys
from functools import lru_cache
from pathlib import Path

import cv2 as cv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/ on the path
from settings import Settings
from viewer.sections import SECTIONS, Section
from viewer.sources import Source

TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")


@lru_cache(maxsize=Settings.viewer_thumb_cache)
def _thumbnail(path: str, mtime: float) -> bytes | None:
    """JPEG thumbnail; mtime is part of the cache key so a rewritten file is re-read."""
    img = cv.imread(path, cv.IMREAD_COLOR)
    if img is None:
        return None
    k = Settings.viewer_thumb_px / max(img.shape[:2])
    if k < 1:
        img = cv.resize(img, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, Settings.viewer_thumb_quality])
    return buf.tobytes() if ok else None


def create_app(sections: list[Section], title: str = "OpenCV results") -> FastAPI:
    app = FastAPI(title=title)
    # every source gets a URL-safe key: "<section id>-<index>", e.g. "3_1-2"
    registry: dict[str, Source] = {
        f"{s.id.replace('.', '_')}-{i}": src for s in sections for i, src in enumerate(s.sources)
    }

    def page_data() -> list[dict]:
        keys = iter(registry)
        return [{"id": s.id, "title": s.title, "run_hint": s.run_hint,
                 "sources": [src.collect(next(keys)) for src in s.sources]} for s in sections]

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return TEMPLATES.TemplateResponse(
            request, "index.html", {"title": title, "sections": page_data()}
        )

    @app.get("/api/sections")
    def api_sections():
        return page_data()

    @app.get("/file/{key}/{name}")
    def file(key: str, name: str, thumb: bool = False):
        src = registry.get(key)
        path = src.allowed(name) if src else None
        if path is None:
            raise HTTPException(404)
        if thumb and path.suffix.lower() in Settings.img_exts:
            data = _thumbnail(str(path), path.stat().st_mtime)
            if data is None:
                raise HTTPException(415, "could not decode image")
            return Response(data, media_type="image/jpeg")
        return FileResponse(path)

    return app


app = create_app(SECTIONS)

if __name__ == "__main__":
    import uvicorn

    print(f"Open http://{Settings.viewer_host}:{Settings.viewer_port}")
    uvicorn.run(app, host=Settings.viewer_host, port=Settings.viewer_port)
