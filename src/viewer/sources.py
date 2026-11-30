"""Reusable source kinds: each turns files on disk into data for the page template.

A source never writes anything. collect(key) is called on every page load, so the page
always shows what is on disk right now. `key` is the source's id in the /file route.
"""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import numpy as np

from viewer.sections.settings import Settings as S

PDF_EXTS = {".pdf"}


def _mtime(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def _item(key: str, p: Path) -> dict:
    """Template data for one file served from the /file route."""
    url = f"/file/{key}/{quote(p.name)}"
    return {"name": p.name, "mtime": _mtime(p), "url": url, "thumb": f"{url}?thumb=1",
            "is_pdf": p.suffix.lower() in PDF_EXTS}


@dataclass
class Source:
    label: str
    collapsed: bool = False                    # render inside a closed <details>

    kind = "base"

    def allowed(self, name: str) -> Path | None:
        """Path of a file this source may serve, or None. Default: serves nothing."""
        return None

    def collect(self, key: str) -> dict:
        raise NotImplementedError

    def _base(self, items: list, **extra) -> dict:
        return {"kind": self.kind, "label": self.label, "collapsed": self.collapsed,
                "items": items, "count": len(items), **extra}


def _inside(directory: Path, name: str) -> Path | None:
    """directory/name if it is an existing file directly inside directory (no traversal)."""
    p = (directory / name).resolve()
    if p.parent != directory.resolve() or not p.is_file():
        return None
    return p


@dataclass
class Images(Source):
    """Thumbnail grid of every image in a folder."""
    directory: Path = None
    pattern: str = "*"

    kind = "images"

    def files(self) -> list[Path]:
        d = Path(self.directory)
        if not d.is_dir():
            return []
        return sorted(p for p in d.glob(self.pattern)
                      if p.is_file() and p.suffix.lower() in S.img_exts)

    def allowed(self, name):
        p = _inside(Path(self.directory), name)
        return p if p and p.suffix.lower() in S.img_exts else None

    def collect(self, key):
        return self._base([_item(key, p) for p in self.files()])


@dataclass
class File(Source):
    """A single image or PDF."""
    path: Path = None

    kind = "file"

    def allowed(self, name):
        p = Path(self.path)
        return p.resolve() if name == p.name and p.is_file() else None

    def collect(self, key):
        p = Path(self.path)
        return self._base([_item(key, p)] if p.is_file() else [])


@dataclass
class GapResults(Source):
    """06_gap_measure output: X_gaps.<img> + X_gaps.json pairs, image next to a summary table."""
    directory: Path = None

    kind = "gaps"

    def allowed(self, name):
        p = _inside(Path(self.directory), name)
        return p if p and p.suffix.lower() in S.img_exts else None

    @staticmethod
    def _rows(data: dict) -> tuple[list[str], list[list]]:
        """Summary table (header, rows) for a model-mode or manual-mode JSON."""
        if "annotations" in data:                       # measure_img.py (model mode)
            head = ["annotations", "arm", "orientation", "length mm", "min mm", "mean mm", "max mm", "n"]
            rows = []
            for ann in data["annotations"]:
                # one record per gap network (older JSONs: one per annotation)
                ids = ann.get("annotation_ids", [ann.get("annotation_id")])
                for arm in ann.get("arms", []):
                    g = arm.get("gap_mm") or {}
                    rows.append(["+".join(map(str, ids)), arm.get("id"), arm.get("orientation"),
                                 arm.get("length_mm"), g.get("min"), g.get("mean"), g.get("max"), g.get("n")])
            return head, rows
        if "lines" in data:                             # measure_manual.py
            rows = [[ln.get("id"), ln.get("gap_mm")] for ln in data["lines"]]
            s = data.get("gap_mm")
            if isinstance(s, dict) and len(rows) > 1:
                rows.append([f"min / mean / max", f"{s.get('min')} / {s.get('mean')} / {s.get('max')}"])
            return ["line", "gap mm"], rows
        return [], []

    def collect(self, key):
        d = Path(self.directory)
        items = []
        if d.is_dir():
            for img in sorted(p for p in d.iterdir() if p.suffix.lower() in S.img_exts):
                item = _item(key, img)
                js = img.with_suffix(".json")
                if js.is_file():
                    try:
                        data = json.loads(js.read_text())
                        item["head"], item["rows"] = self._rows(data)
                        item["raw"] = json.dumps(data, indent=2)
                        item["lens_correction"] = data.get("lens_correction")
                    except (json.JSONDecodeError, OSError) as e:
                        item["error"] = f"{js.name}: {e}"
                items.append(item)
        return self._base(items)


@dataclass
class Calibration(Source):
    """04_calib_data: camera matrix + distortion of every saved .npz."""
    directory: Path = None

    kind = "calibration"

    def collect(self, key):
        d = Path(self.directory)
        items = []
        for p in sorted(d.glob("*.npz")) if d.is_dir() else []:
            try:
                with np.load(p) as z:                    # keys as in calibrate.save_calibration
                    K, D = z["camMatrix"], z["distCoef"].ravel()
                    views = len(z["rVector"]) if "rVector" in z.files else None
                    frame = (f"{str(z['frame'])} {'x'.join(str(v) for v in z['sensorSize'])}"
                             if "frame" in z.files else "legacy (no orientation info)")
            except (OSError, KeyError, ValueError) as e:
                items.append({"name": p.name, "mtime": _mtime(p), "error": str(e)})
                continue
            items.append({
                "name": p.name, "mtime": _mtime(p), "views": views,
                "fx": f"{K[0, 0]:.1f}", "fy": f"{K[1, 1]:.1f}",
                "cx": f"{K[0, 2]:.1f}", "cy": f"{K[1, 2]:.1f}",
                "dist": ", ".join(f"{v:.4g}" for v in D),
                "frame": frame,
            })
        return self._base(items)
