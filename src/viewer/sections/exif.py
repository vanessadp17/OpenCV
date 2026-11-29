"""Minimal JPEG EXIF reader (no Pillow): only the camera/lens tags calibration needs."""
import struct
from pathlib import Path

_EXIF_IFD = 0x8769
_TAGS = {
    0x010F: "Make",
    0x0110: "Model",
    0x0112: "Orientation",            # 1 / 3 / 6 / 8: how to rotate the stored sensor image to display it
    0x920A: "FocalLength",            # mm, real focal length of the lens
    0xA405: "FocalLengthIn35mmFilm",  # mm, 35 mm equivalent (changes with digital zoom)
    0xA434: "LensModel",              # e.g. "iPhone 15 back camera 6.765mm f/1.78"
}
_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}


def _read_ifd(tiff: bytes, offset: int, bo: str) -> dict[int, object]:
    out = {}
    (count,) = struct.unpack_from(bo + "H", tiff, offset)
    for i in range(count):
        tag, typ, n, raw = struct.unpack_from(bo + "HHI4s", tiff, offset + 2 + 12 * i)
        size = _SIZES.get(typ, 1) * n
        data = raw[:size] if size <= 4 else tiff[struct.unpack(bo + "I", raw)[0]:][:size]
        if typ == 2:                                  # ASCII
            out[tag] = data.split(b"\0", 1)[0].decode(errors="replace").strip()
        elif typ == 3:                                # SHORT
            out[tag] = struct.unpack_from(bo + "H", data)[0]
        elif typ == 4:                                # LONG
            out[tag] = struct.unpack_from(bo + "I", data)[0]
        elif typ in (5, 10):                          # (S)RATIONAL
            num, den = struct.unpack_from(bo + ("II" if typ == 5 else "ii"), data)
            out[tag] = num / den if den else 0.0
    return out


def read_exif(path: str | Path) -> dict[str, object]:
    """Make / Model / Orientation / LensModel / FocalLength(In35mmFilm) of a JPEG, {} if it has no EXIF."""
    data = Path(path).read_bytes()
    if data[:2] != b"\xff\xd8":
        return {}
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        (length,) = struct.unpack_from(">H", data, pos + 2)
        if marker == 0xE1 and data[pos + 4:pos + 10] == b"Exif\0\0":
            tiff = data[pos + 10:pos + 2 + length]
            bo = "<" if tiff[:2] == b"II" else ">"
            try:
                (ifd0,) = struct.unpack_from(bo + "I", tiff, 4)
                tags = _read_ifd(tiff, ifd0, bo)
                if _EXIF_IFD in tags:
                    tags.update(_read_ifd(tiff, tags[_EXIF_IFD], bo))
            except struct.error:
                return {}
            return {name: tags[t] for t, name in _TAGS.items() if t in tags}
        if marker == 0xDA:                            # start of scan, no more headers
            break
        pos += 2 + length
    return {}
