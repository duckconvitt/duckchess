from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import chess
import cv2
import numpy as np
from PySide6.QtCore import QByteArray, QRectF
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.desktop.pieces import _PIECE_SVGS
from app.vision.recognizer import PIECE_LABELS, TemplateRecognizer

CACHE_ROOT = PROJECT_ROOT / "build" / "theme_cache"
OUTPUT_PATH = BACKEND_ROOT / "app" / "vision" / "assets" / "builtin_themes.npz"
SQUARE_SIZE = 72

CHESSCOM_CODE_MAP = {
    "P": "wp", "N": "wn", "B": "wb", "R": "wr", "Q": "wq", "K": "wk",
    "p": "bp", "n": "bn", "b": "bb", "r": "br", "q": "bq", "k": "bk",
}
LICHESS_CODE_MAP = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
}

EXCLUDED_LICHESS_SETS = {"disguised"}
EXCLUDED_PYCHESS_SETS = {"makruk", "sittuyin"}


def render_svg_to_bgra(svg_bytes: bytes, size: int = SQUARE_SIZE) -> np.ndarray | None:
    svg_text = svg_bytes.decode("utf-8", errors="ignore")
    if "#" in svg_text:
        # Normalize CSS4 8-digit hex colours (#RRGGBBAA) for SVG 1.1 QSvgRenderer.
        svg_text = re.sub(r"#([0-9a-fA-F]{6})[0-9a-fA-F]{2}\b", r"#\1", svg_text)
    if ' href="#' in svg_text and "xlink:href" not in svg_text:
        if "xmlns:xlink" not in svg_text:
            svg_text = svg_text.replace(
                "<svg ",
                '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ',
                1,
            )
        svg_text = svg_text.replace(' href="#', ' xlink:href="#')
    svg_bytes = svg_text.encode("utf-8")

    renderer = QSvgRenderer(QByteArray(svg_bytes))
    if not renderer.isValid():
        return None
    qimg = QImage(size, size, QImage.Format.Format_RGBA8888)
    qimg.fill(0)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(size), float(size)))
    painter.end()
    arr = np.frombuffer(qimg.constBits(), dtype=np.uint8).reshape((size, size, 4)).copy()
    if int((arr[:, :, 3] > 32).sum()) < 40:
        return None
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)


def normalize_png_to_bgra(
    im: np.ndarray,
    size: int = SQUARE_SIZE,
    *,
    mode: str = "bottom_crop",
) -> np.ndarray:
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)

    h, w = im.shape[:2]
    if h == w:
        return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)

    if mode == "bottom_crop" and h > w:
        # Chess.com pseudo-3D sprites have width == 1 square and anchor to bottom.
        cropped = im[h - w :, :w]
        return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)

    # Proportional fit inside square, bottom-aligned horizontally centered.
    scale = min(size / float(w), size / float(h))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = size - nh
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def collect_sprite_themes() -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    packs: list[np.ndarray] = []

    # 1. Chess.com official PNG piece sets
    cc_root = CACHE_ROOT / "chesscom" / "pieces"
    if cc_root.exists():
        for pdir in sorted(cc_root.iterdir()):
            if not pdir.is_dir() or pdir.name == "blindfold":
                continue
            raw_imgs: dict[str, np.ndarray] = {}
            ok = True
            has_tall = False
            for sym, code in CHESSCOM_CODE_MAP.items():
                fp = pdir / f"{code}.png"
                im = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED) if fp.exists() else None
                if im is None:
                    ok = False
                    break
                if im.shape[0] > im.shape[1] + 4:
                    has_tall = True
                raw_imgs[sym] = im
            if not ok:
                continue

            sprites = np.stack(
                [normalize_png_to_bgra(raw_imgs[sym], mode="bottom_crop") for sym in PIECE_LABELS],
                axis=0,
            )
            names.append(f"chesscom:{pdir.name}")
            packs.append(sprites)

            if has_tall:
                fit_sprites = np.stack(
                    [normalize_png_to_bgra(raw_imgs[sym], mode="fit") for sym in PIECE_LABELS],
                    axis=0,
                )
                names.append(f"chesscom:{pdir.name}_fit")
                packs.append(fit_sprites)

    # 2. Lichess official SVG piece sets
    li_root = CACHE_ROOT / "lila" / "public" / "piece"
    lichess_seen: set[str] = set()
    if li_root.exists():
        for pdir in sorted(li_root.iterdir()):
            if not pdir.is_dir() or pdir.name in EXCLUDED_LICHESS_SETS:
                continue
            rendered: list[np.ndarray] = []
            for sym in PIECE_LABELS:
                code = LICHESS_CODE_MAP[sym]
                fp = pdir / f"{code}.svg"
                if not fp.exists():
                    break
                bgra = render_svg_to_bgra(fp.read_bytes())
                if bgra is None:
                    break
                rendered.append(bgra)
            if len(rendered) == 12:
                lichess_seen.add(pdir.name.lower())
                names.append(f"lichess:{pdir.name}")
                packs.append(np.stack(rendered, axis=0))

    # 3. PyChess / ChessTempo / Arena / Lucas Chess extra SVG sets
    py_root = CACHE_ROOT / "pychess" / "pieces"
    if py_root.exists():
        for pdir in sorted(py_root.iterdir()):
            if (
                not pdir.is_dir()
                or pdir.name.lower() in lichess_seen
                or pdir.name.lower() in EXCLUDED_PYCHESS_SETS
            ):
                continue
            rendered = []
            for sym in PIECE_LABELS:
                code_low = CHESSCOM_CODE_MAP[sym]
                code_cam = LICHESS_CODE_MAP[sym]
                fp = pdir / f"{code_low}.svg"
                if not fp.exists():
                    fp = pdir / f"{code_cam}.svg"
                if not fp.exists():
                    break
                bgra = render_svg_to_bgra(fp.read_bytes())
                if bgra is None:
                    break
                rendered.append(bgra)
            if len(rendered) == 12:
                names.append(f"pychess:{pdir.name}")
                packs.append(np.stack(rendered, axis=0))

    # 4. duckchess built-in desktop SVG set
    duck_rendered = []
    for sym in PIECE_LABELS:
        svg_str = _PIECE_SVGS.get(sym)
        if not svg_str:
            break
        bgra = render_svg_to_bgra(svg_str.encode("utf-8"))
        if bgra is not None:
            duck_rendered.append(bgra)
    if len(duck_rendered) == 12:
        names.append("duckchess:default")
        packs.append(np.stack(duck_rendered, axis=0))

    return names, np.stack(packs, axis=0).astype(np.uint8)


def extract_marvel_signature_profile() -> dict[str, np.ndarray] | None:
    """Extract optional Marvel theme signatures from reference board if present."""
    candidates = [
        Path(r"C:\Users\ontar\.gemini\antigravity\brain\945d5266-62b3-46af-b66b-57c9cee03121\.user_uploaded\media_1796461515632_407358cb.jpg"),
    ]
    for path in candidates:
        if not path.exists():
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        reg = TemplateRecognizer.locate_board(img)
        crop = reg.crop(img) if reg is not None else img
        board = chess.Board(chess.STARTING_FEN)
        canonical = TemplateRecognizer._prepare_board(crop)
        sigs = TemplateRecognizer._extract_signatures(canonical)
        samples: dict[str, list[np.ndarray]] = {lbl: [] for lbl in PIECE_LABELS}
        for v_idx in range(64):
            sq = TemplateRecognizer._visual_index_to_square(v_idx, "white")
            piece = board.piece_at(sq)
            if piece is not None:
                samples[piece.symbol()].append(sigs[v_idx])
        if all(samples[lbl] for lbl in PIECE_LABELS):
            return {lbl: np.stack(samples[lbl]).astype(np.float32) for lbl in PIECE_LABELS}
    return None


def main() -> None:
    _app = QGuiApplication.instance() or QGuiApplication([])
    t0 = time.perf_counter()
    names, sprites = collect_sprite_themes()
    print(f"Collected {len(names)} sprite themes in {time.perf_counter() - t0:.2f}s — shape={sprites.shape}")

    extra_meta: list[str] = []
    extra_arrays: dict[str, np.ndarray] = {}
    marvel = extract_marvel_signature_profile()
    if marvel is not None:
        extra_meta.append("chesscom:marvel")
        for lbl, arr in marvel.items():
            q = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            extra_arrays[f"static_0_{lbl}"] = q
        print("Extracted static signature profile: chesscom:marvel")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        theme_names=np.array(json.dumps(names)),
        sprites_bgra=sprites,
        static_theme_names=np.array(json.dumps(extra_meta)),
        **extra_arrays,
    )
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {OUTPUT_PATH} ({size_mb:.2f} MB) with {len(names) + len(extra_meta)} total themes")


if __name__ == "__main__":
    main()
