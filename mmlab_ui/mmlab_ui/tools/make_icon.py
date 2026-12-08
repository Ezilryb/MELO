"""Génère l'icône du logiciel : assets/mmlab.ico (10 tailles, de 16 à 256 px) et assets/mmlab.png (256 px).

Le dessin reprend le logo du prototype (carré arrondi à dégradé menthe → corail, palette « Menthe fumée ») avec un « M » en trait épais qui évoque
aussi une courbe de marché. Chaque taille est dessinée séparément (sur-échantillonnée) pour rester nette, même à 16 px.

Usage :  python tools/make_icon.py        (nécessite : pip install pillow numpy)
"""
from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

START, END, INK = (0x86, 0xC3, 0xB1), (0xE9, 0x8F, 0x6E), (0x13, 0x17, 0x19)  # menthe, corail, anthracite
SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
M_POINTS = [(0.27, 0.71), (0.27, 0.29), (0.50, 0.56), (0.73, 0.29), (0.73, 0.71)]


def render(size: int) -> Image.Image:
    ss = 8 if size <= 48 else 4
    n = size * ss
    ys, xs = np.mgrid[0:n, 0:n]
    t = ((xs + ys) / (2.0 * (n - 1)))[..., None]
    rgb = (np.array(START)[None, None, :] * (1 - t) + np.array(END)[None, None, :] * t).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB").convert("RGBA")
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, n - 1, n - 1], radius=int(n * 0.225), fill=255)
    img.putalpha(mask)
    glyph = Image.new("L", (n, n), 0)
    gd = ImageDraw.Draw(glyph)
    w = max(2, int(n * (0.115 if size <= 32 else 0.085)))
    pts = [(x * n, y * n) for x, y in M_POINTS]
    gd.line(pts, fill=255, width=w, joint="curve")
    for x, y in (pts[0], pts[-1]):
        gd.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=255)
    img = Image.composite(Image.new("RGBA", (n, n), INK + (255,)), img, glyph)
    return img.resize((size, size), Image.LANCZOS)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def write_ico(path: Path, pngs: dict[int, bytes]) -> None:
    """Fichier .ico à entrées PNG (pris en charge par Windows depuis Vista, à toutes les tailles)."""
    n = len(pngs)
    head = struct.pack("<HHH", 0, 1, n)
    offset = 6 + 16 * n
    entries, blobs = b"", b""
    for size, data in sorted(pngs.items()):
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        blobs += data
        offset += len(data)
    path.write_bytes(head + entries + blobs)


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "assets"
    out.mkdir(exist_ok=True)
    pngs = {s: png_bytes(render(s)) for s in SIZES}
    write_ico(out / "mmlab.ico", pngs)
    (out / "mmlab.png").write_bytes(pngs[256])
    print(f"{out / 'mmlab.ico'} ({len(SIZES)} tailles) et {out / 'mmlab.png'}")


if __name__ == "__main__":
    main()
