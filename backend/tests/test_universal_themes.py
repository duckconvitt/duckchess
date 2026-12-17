from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

from app.vision import TemplateRecognizer
from app.vision.theme_atlas import get_builtin_atlas


def _render_from_atlas(
    board: chess.Board,
    theme_name: str,
    light_bgr: tuple[int, int, int] = (210, 238, 238),
    dark_bgr: tuple[int, int, int] = (86, 150, 118),
    *,
    textured: bool = False,
    orientation: str = "white",
    highlighted: tuple[str, str] | None = None,
) -> np.ndarray:
    atlas = get_builtin_atlas()
    assert atlas.theme_count >= 95
    assert atlas.sprites_bgra is not None
    t_idx = atlas.sprite_names.index(theme_name)
    pack = atlas.sprites_bgra[t_idx]

    size = 576
    step = 72
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    rng = np.random.default_rng(123)
    hl_squares = {chess.parse_square(s) for s in highlighted} if highlighted else set()

    if textured:
        xs, ys = np.meshgrid(
            np.arange(size, dtype=np.float32),
            np.arange(size, dtype=np.float32),
        )
        grain = (
            np.sin(xs * 0.11 + np.cos(ys * 0.04) * 2.0) * 11.0
            + rng.standard_normal((size, size)).astype(np.float32) * 3.5
        )
    else:
        grain = None

    for row in range(8):
        for col in range(8):
            is_light = (row + col) % 2 == 0
            sq = (
                chess.square(col, 7 - row)
                if orientation == "white"
                else chess.square(7 - col, row)
            )
            base = np.array(light_bgr if is_light else dark_bgr, dtype=np.float32)
            if sq in hl_squares:
                base = base * 0.42 + np.array([68.0, 218.0, 235.0], dtype=np.float32) * 0.58

            tile = np.broadcast_to(base, (step, step, 3)).copy()
            if grain is not None and sq not in hl_squares:
                g = grain[row * step : (row + 1) * step, col * step : (col + 1) * step, None]
                tile = np.clip(tile + g, 0.0, 255.0)

            piece = board.piece_at(sq)
            if piece is not None:
                sp = pack["PNBRQKpnbrqk".index(piece.symbol())]
                alpha = sp[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
                tile = sp[:, :, :3].astype(np.float32) * alpha + tile * (1.0 - alpha)

            canvas[row * step : (row + 1) * step, col * step : (col + 1) * step] = np.clip(
                tile, 0.0, 255.0
            ).astype(np.uint8)
    return canvas


def test_builtin_atlas_bundles_100_themes_without_polluting_user_theme_count(
    tmp_path: Path,
) -> None:
    rec = TemplateRecognizer(tmp_path / "fresh.npz")
    assert rec.calibrated is False
    assert rec.theme_count == 0
    assert rec.builtin_theme_count >= 95


@pytest.mark.parametrize(
    ("theme_name", "light_bgr", "dark_bgr", "textured"),
    [
        ("chesscom:neo", (210, 238, 238), (86, 150, 118), False),
        ("chesscom:wood", (181, 217, 240), (99, 136, 181), True),
        ("chesscom:gothic", (222, 224, 226), (118, 112, 106), True),
        ("chesscom:cases", (235, 228, 212), (168, 128, 92), False),
        ("chesscom:8_bit", (215, 235, 215), (95, 155, 95), False),
        ("chesscom:3d_staunton", (214, 226, 236), (110, 134, 158), True),
        ("chesscom:icy_sea", (238, 228, 212), (166, 132, 98), True),
        ("lichess:cburnett", (181, 217, 240), (99, 136, 181), False),
        ("lichess:merida", (228, 232, 216), (122, 156, 116), True),
        ("lichess:horsey", (224, 212, 238), (154, 118, 182), False),
        ("lichess:caliente", (232, 232, 232), (138, 144, 152), False),
        ("lichess:firi", (205, 225, 238), (98, 135, 168), True),
        ("pychess:alfonso", (224, 228, 232), (112, 126, 142), False),
        ("duckchess:default", (202, 224, 206), (86, 134, 96), False),
    ],
)
def test_zero_calibration_midgame_recognition_across_platforms_and_boards(
    tmp_path: Path,
    theme_name: str,
    light_bgr: tuple[int, int, int],
    dark_bgr: tuple[int, int, int],
    textured: bool,
) -> None:
    midgame = chess.Board(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"
    )
    img = _render_from_atlas(
        midgame,
        theme_name,
        light_bgr,
        dark_bgr,
        textured=textured,
        highlighted=("f8", "g8"),
    )

    rec = TemplateRecognizer(tmp_path / "cal.npz")
    assert rec.select_best_theme(img, force_check=True) is True
    assert rec.calibrated is True
    assert rec.theme_count == 0  # User bank remains clean

    result = rec.recognize(img)
    occ = rec.recognize_occupancy(img)
    assert result.board_fen == midgame.board_fen()
    assert occ.occupied == midgame.occupied
    assert rec.occupied_piece_confidence(result) >= 0.65


def test_seamless_midgame_switch_between_piece_sets_and_board_textures_into_endgame(
    tmp_path: Path,
) -> None:
    cal_path = tmp_path / "cal.npz"
    rec = TemplateRecognizer(cal_path)

    # Start on Chess.com Neo + Green board in midgame
    pos1 = chess.Board("2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R w - - 0 10")
    img1 = _render_from_atlas(pos1, "chesscom:neo", (210, 238, 238), (86, 150, 118))
    assert rec.select_best_theme(img1, force_check=True) is True
    assert rec.recognize(img1).board_fen == pos1.board_fen()

    # Mid-session user switches to Lichess Merida + dark textured walnut board in a 5-piece endgame!
    endgame = chess.Board("6k1/5pp1/8/8/8/8/4R2K/8 w - - 0 42")
    img2 = _render_from_atlas(
        endgame,
        "lichess:merida",
        (132, 158, 184),
        (58, 76, 98),
        textured=True,
    )
    assert rec.select_best_theme(img2) is True
    res2 = rec.recognize(img2)
    assert res2.board_fen == endgame.board_fen()

    # Because sprite compositing populates all 12 piece classes, a promoted Queen is still recognized!
    promoted = chess.Board("6k1/5pp1/8/3Q4/8/8/4R2K/8 b - - 0 43")
    img3 = _render_from_atlas(
        promoted,
        "lichess:merida",
        (132, 158, 184),
        (58, 76, 98),
        textured=True,
    )
    assert rec.recognize(img3).board_fen == promoted.board_fen()


def test_locate_board_handles_outside_coordinate_frames_subtle_pastels_and_dark_boards() -> None:
    pos = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")

    for light_bgr, dark_bgr, bg_ui in (
        # Subtle pastel bubblegum / newspaper contrast with Outside Coordinates frame
        ((232, 226, 238), (202, 184, 214), (36, 34, 38)),
        # Dark-mode slate board where Rank 8 has dark pieces on dark squares
        ((96, 98, 104), (48, 50, 56), (20, 20, 22)),
    ):
        board_img = _render_from_atlas(
            pos,
            "chesscom:3d_chesskid",
            light_bgr,
            dark_bgr,
            textured=True,
        )
        scene = np.full((820, 1280, 3), bg_ui, dtype=np.uint8)
        # Draw 20px Outside Coordinates border frame around the 576x576 board
        scene[100:716, 180:796] = (62, 56, 52)
        scene[120:696, 200:776] = board_img

        det = TemplateRecognizer.locate_board(scene)
        assert det is not None
        assert abs(det.left - 200) <= 8
        assert abs(det.top - 120) <= 8
        assert abs(det.size - 576) <= 12

    # Non-board uniform browser screen must still return None
    non_board = np.full((800, 1280, 3), (32, 34, 38), dtype=np.uint8)
    cv2.rectangle(non_board, (120, 90), (760, 680), (48, 52, 58), -1)
    assert TemplateRecognizer.locate_board(non_board) is None


def _render_with_check_glow_and_wood_grain(
    board: chess.Board,
    theme_name: str,
    light_bgr: tuple[int, int, int],
    dark_bgr: tuple[int, int, int],
    *,
    orientation: str = "white",
    radial_check_square: str | None = None,
    solid_check_square: str | None = None,
    wood_grain: bool = False,
    legal_dots: tuple[str, ...] = (),
) -> np.ndarray:
    atlas = get_builtin_atlas()
    assert atlas.theme_count >= 95
    assert atlas.sprites_bgra is not None
    t_idx = atlas.sprite_names.index(theme_name)
    pack = atlas.sprites_bgra[t_idx]

    size = 576
    step = 72
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    rad_sq = chess.parse_square(radial_check_square) if radial_check_square else None
    sol_sq = chess.parse_square(solid_check_square) if solid_check_square else None
    dot_sqs = {chess.parse_square(s) for s in legal_dots}

    coords = (np.arange(step, dtype=np.float32) + 0.5 - step * 0.5) / (step * 0.5)
    gx, gy = np.meshgrid(coords, coords)
    rad = np.sqrt(gx * gx + gy * gy)
    radial_alpha = ((1.0 - np.clip((rad - 0.18) / 0.78, 0.0, 1.0)) ** 1.5)[
        :, :, None
    ] * 0.84

    if wood_grain:
        xs, ys = np.meshgrid(
            np.arange(size, dtype=np.float32),
            np.arange(size, dtype=np.float32),
        )
        grain = (
            np.sin(ys * 0.22 + np.sin(xs * 0.05) * 1.8) * 7.5
            + np.cos(ys * 0.45 + xs * 0.03) * 3.5
        )
    else:
        grain = None

    for row in range(8):
        for col in range(8):
            is_light = (row + col) % 2 == 0
            sq = (
                chess.square(col, 7 - row)
                if orientation == "white"
                else chess.square(7 - col, row)
            )
            base = np.array(light_bgr if is_light else dark_bgr, dtype=np.float32)
            tile = np.broadcast_to(base, (step, step, 3)).copy()
            if grain is not None:
                g = grain[
                    row * step : (row + 1) * step, col * step : (col + 1) * step, None
                ]
                tile = np.clip(tile + g, 0.0, 255.0)

            if sq == sol_sq:
                tile = np.clip(
                    tile * 0.38 + np.array([84.0, 94.0, 236.0], dtype=np.float32) * 0.62,
                    0.0,
                    255.0,
                )
            elif sq == rad_sq:
                tile = np.clip(
                    tile * (1.0 - radial_alpha)
                    + np.array([80.0, 90.0, 240.0], dtype=np.float32) * radial_alpha,
                    0.0,
                    255.0,
                )

            if sq in dot_sqs:
                dot_mask = (gx * gx + gy * gy) <= ((6.0 / 24.0) ** 2)
                tile[dot_mask] = tile[dot_mask] * 0.84 + np.array([20.0, 20.0, 20.0]) * 0.16

            piece = board.piece_at(sq)
            if piece is not None:
                sp = pack["PNBRQKpnbrqk".index(piece.symbol())]
                alpha = sp[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
                tile = sp[:, :, :3].astype(np.float32) * alpha + tile * (1.0 - alpha)

            canvas[row * step : (row + 1) * step, col * step : (col + 1) * step] = (
                np.clip(tile, 0.0, 255.0).astype(np.uint8)
            )
    return canvas


def test_red_check_glow_on_c1_preserves_white_king_and_neighbor_rook(
    tmp_path: Path,
) -> None:
    # White King on c1 in check from Black Rook on c8, with White Rook on f2!
    checked_pos = chess.Board("2r3k1/pp3ppp/8/8/8/8/PP3RPP/2K5 w - - 1 20")

    for glow_mode in ("radial", "solid"):
        img = _render_with_check_glow_and_wood_grain(
            checked_pos,
            "lichess:cburnett",
            (181, 217, 240),
            (99, 136, 181),
            radial_check_square="c1" if glow_mode == "radial" else None,
            solid_check_square="c1" if glow_mode == "solid" else None,
        )

        # 1. Calibrated from clean starting board (no check glow during calibration!)
        start_img = _render_from_atlas(
            chess.Board(),
            "lichess:cburnett",
            (181, 217, 240),
            (99, 136, 181),
        )
        rec = TemplateRecognizer(tmp_path / f"cal_{glow_mode}.npz")
        rec.calibrate(start_img, chess.STARTING_FEN, "white")

        occ = rec.recognize_occupancy(img)
        colors = rec.recognize_piece_colors(img)
        parsed = rec.recognize(img)

        assert bool(occ.occupied & chess.BB_C1), f"c1 King dropped from occupied ({glow_mode})"
        assert bool(colors.white & chess.BB_C1), f"c1 King flipped army color ({glow_mode})"
        assert parsed.board_fen == checked_pos.board_fen()

        # Even if a noisy pass initially dropped c1 to empty '.', repair restores 'K' on c1
        # without clobbering the valid White Rook 'R' on f2!
        dropped_c1_fen = "2r3k1/pp3ppp/8/8/8/8/PP3RPP/8"
        repaired = rec.repair_checked_king_board_fen(
            img,
            dropped_c1_fen,
            int(occ.occupied) & ~int(chess.BB_C1),
            int(colors.white) & ~int(chess.BB_C1),
            int(colors.black),
        )
        rep_board = chess.Board(f"{repaired} w - - 0 1")
        assert rep_board.piece_at(chess.C1) == chess.Piece(chess.KING, chess.WHITE)
        assert rep_board.piece_at(chess.F2) == chess.Piece(chess.ROOK, chess.WHITE)


def test_wood_grain_light_brown_white_board_keeps_white_pieces_and_orientation(
    tmp_path: Path,
) -> None:
    # Bright maple/white & light-brown wood grain theme where White pieces have low ΔE
    # against bright light tiles and dark outlines, plus legal-move center dots.
    light_maple = (224, 236, 244)
    dark_walnut = (132, 166, 198)

    start_wood = _render_with_check_glow_and_wood_grain(
        chess.Board(),
        "chesscom:cases",
        light_maple,
        dark_walnut,
        orientation="black",
        wood_grain=True,
    )
    assert TemplateRecognizer.looks_like_standard_start(start_wood) is True
    opening = TemplateRecognizer.infer_opening_position(start_wood)
    assert opening is not None
    assert opening.orientation == "black"

    mid_pos = chess.Board(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"
    )
    mid_wood_black = _render_with_check_glow_and_wood_grain(
        mid_pos,
        "chesscom:cases",
        light_maple,
        dark_walnut,
        orientation="black",
        wood_grain=True,
        legal_dots=("a3", "h3", "d5"),
    )

    rec = TemplateRecognizer(tmp_path / "wood.npz")
    assert rec.select_best_theme(mid_wood_black, force_check=True) is True
    assert rec.orientation == "black"
    colors = rec.recognize_piece_colors(mid_wood_black)
    assert colors.white == int(mid_pos.occupied_co[chess.WHITE])
    assert colors.black == int(mid_pos.occupied_co[chess.BLACK])
    assert rec.recognize(mid_wood_black).board_fen == mid_pos.board_fen()

