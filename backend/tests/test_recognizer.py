from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

from app.vision import BoardRecognition, CalibrationError, TemplateRecognizer


PIECE_COLORS = {
    "P": (230, 230, 230),
    "N": (210, 210, 210),
    "B": (190, 190, 190),
    "R": (170, 170, 170),
    "Q": (150, 150, 150),
    "K": (130, 130, 130),
    "p": (100, 100, 100),
    "n": (85, 85, 85),
    "b": (70, 70, 70),
    "r": (55, 55, 55),
    "q": (40, 40, 40),
    "k": (25, 25, 25),
}

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def render_board(
    board: chess.Board,
    size: int = 512,
    orientation: str = "white",
) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    step = size // 8
    for row in range(8):
        for col in range(8):
            color = (180, 205, 225) if (row + col) % 2 == 0 else (80, 115, 145)
            image[row * step : (row + 1) * step, col * step : (col + 1) * step] = color
            square = (
                chess.square(col, 7 - row)
                if orientation == "white"
                else chess.square(7 - col, row)
            )
            piece = board.piece_at(square)
            if piece:
                center = (col * step + step // 2, row * step + step // 2)
                radius = 8 + "PNBRQKpnbrqk".index(piece.symbol())
                cv2.circle(image, center, radius, PIECE_COLORS[piece.symbol()], -1)
                cv2.putText(
                    image,
                    piece.symbol(),
                    (center[0] - 9, center[1] + 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
    return image


def test_calibration_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "calibration.npz"
    image = render_board(chess.Board())
    recognizer = TemplateRecognizer(path)

    metadata = recognizer.calibrate(image, chess.STARTING_FEN, "white")
    result = recognizer.recognize(image)

    assert metadata["orientation"] == "white"
    assert result.board_fen == chess.Board().board_fen()
    assert path.exists()

    loaded = TemplateRecognizer(path)
    assert loaded.recognize(image).board_fen == chess.Board().board_fen()


def test_recognizes_a_legal_move_after_calibration(tmp_path: Path) -> None:
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(render_board(chess.Board()), chess.STARTING_FEN, "white")
    moved = chess.Board()
    moved.push_uci("e2e4")

    result = recognizer.recognize(render_board(moved))

    assert result.board_fen == moved.board_fen()


def test_orientation_change_preserves_piece_templates_and_reads_black_view(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calibration.npz"
    start = chess.Board()
    recognizer = TemplateRecognizer(path)

    recognizer.calibrate(render_board(start), chess.STARTING_FEN, "white")
    prototypes = {
        label: samples.copy()
        for label, samples in recognizer._prototypes.items()
    }
    recognizer.set_orientation("black")

    moved = chess.Board()
    moved.push_uci("d2d4")
    result = recognizer.recognize(render_board(moved, orientation="black"))

    assert recognizer.orientation == "black"
    assert result.board_fen == moved.board_fen()
    assert prototypes.keys() == recognizer._prototypes.keys()
    for label, samples in prototypes.items():
        np.testing.assert_array_equal(samples, recognizer._prototypes[label])


def test_legacy_start_calibration_can_be_reoriented_without_visual_samples(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calibration.npz"
    start = chess.Board()
    recognizer = TemplateRecognizer(path)
    recognizer.calibrate(render_board(start), chess.STARTING_FEN, "white")

    with np.load(path, allow_pickle=False) as saved:
        legacy = {key: saved[key] for key in saved.files if key != "visual_samples"}
    np.savez_compressed(path, **legacy)

    loaded = TemplateRecognizer(path)
    loaded.set_orientation("black")
    moved = chess.Board()
    moved.push_uci("d2d4")

    assert loaded.recognize(
        render_board(moved, orientation="black")
    ).board_fen == moved.board_fen()


def test_real_black_view_survives_orientation_switch_and_tracks_occupancy(
    tmp_path: Path,
) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(FIXTURE_DIR / "black_view_after_nc3_d5_nf3.png")
    )
    assert start is not None and current is not None
    expected = "rnbqkbnr/ppp1pppp/8/3p4/8/2N2N2/PPPPPPPP/R1BQKB1R"
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")

    recognizer.set_orientation("black")
    result = recognizer.recognize(current)
    occupancy = recognizer.recognize_occupancy(current)
    colors = recognizer.recognize_piece_colors(current)

    assert result.board_fen == expected
    assert result.confidence > 0.9
    assert occupancy.occupied == chess.Board(f"{expected} w - - 0 1").occupied
    assert occupancy.confidence > 0.9
    highlighted = recognizer.infer_highlighted_squares(current)
    assert highlighted is not None
    assert {chess.square_name(square) for square in highlighted} == {"b1", "c3"}


def test_screenshot_regression_reads_c3_as_a_white_knight(
    tmp_path: Path,
) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(FIXTURE_DIR / "regressions" / "c3-knight-misread-board.png")
    )
    assert start is not None and current is not None
    expected = (
        "rnbqkb1r/pp3ppp/2p2n2/3p2B1/3QP3/2N3P1/"
        "PPP2P1P/R3KBNR"
    )
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")
    recognizer.set_orientation("black")

    result = recognizer.recognize(current)
    occupancy = recognizer.recognize_occupancy(current)
    colors = recognizer.recognize_piece_colors(current)

    assert result.board_fen == expected
    assert result.confidence > 0.9
    assert occupancy.occupied == chess.Board(f"{expected} b - - 0 1").occupied
    assert occupancy.confidence > 0.9
    expected_board = chess.Board(f"{expected} b - - 0 1")
    assert colors.white == expected_board.occupied_co[chess.WHITE]
    assert colors.black == expected_board.occupied_co[chess.BLACK]
    assert colors.occupied == occupancy.occupied
    assert colors.confidence > 0.9
    assert recognizer.infer_highlighted_move(
        current,
        result.board_fen,
    ) == ("c1g5", chess.WHITE)


def test_piece_color_reader_matches_real_unreachable_board(tmp_path: Path) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(
            FIXTURE_DIR
            / "regressions"
            / "unreachable-correct-board-live-region.png"
        )
    )
    assert start is not None and current is not None
    expected = "8/5p1p/6pk/4R3/pP1r1P1P/2K1R1P1/3r4/8"
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")
    recognizer.set_orientation("black")

    pieces = recognizer.recognize(current)
    occupancy = recognizer.recognize_occupancy(current)
    colors = recognizer.recognize_piece_colors(current)
    board = chess.Board(f"{expected} b - - 0 1")

    assert pieces.board_fen == expected
    assert colors.white == board.occupied_co[chess.WHITE]
    assert colors.black == board.occupied_co[chess.BLACK]
    assert colors.occupied == occupancy.occupied == board.occupied
    assert min(pieces.confidence, occupancy.confidence, colors.confidence) > 0.9
    assert recognizer.infer_highlighted_move(current, expected) == (
        "a3b4",
        chess.WHITE,
    )


def test_calibration_corrects_a_reversed_requested_orientation(
    tmp_path: Path,
) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")

    metadata = recognizer.calibrate(start, chess.STARTING_FEN, "black")

    assert metadata["requested_orientation"] == "black"
    assert metadata["orientation"] == "white"
    assert metadata["orientation_corrected"] is True
    assert recognizer.recognize(start).board_fen == chess.Board().board_fen()


def test_raw_piece_colors_survive_a_poisoned_legacy_color_mapping(
    tmp_path: Path,
) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(FIXTURE_DIR / "regressions" / "white-view-color-orientation-drift.png")
    )
    assert start is not None and current is not None
    expected = "rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")

    # Simulate a legacy file whose white and black labels were swapped by an
    # old direction-change implementation. The independent raw colour reader
    # must not inherit that corruption.
    original = {label: samples.copy() for label, samples in recognizer._prototypes.items()}
    for label in tuple("PNBRQKpnbrqk"):
        opposite = label.swapcase()
        recognizer._prototypes[label] = original[opposite]

    occupancy = recognizer.recognize_occupancy(current)
    colors = recognizer.recognize_piece_colors(current)
    board = chess.Board(f"{expected} w - - 0 1")

    assert colors.white == board.occupied_co[chess.WHITE]
    assert colors.black == board.occupied_co[chess.BLACK]
    assert colors.occupied == occupancy.occupied == board.occupied


def test_calibration_trims_small_dark_selection_border(tmp_path: Path) -> None:
    board = chess.Board()
    image = render_board(board)
    bordered = cv2.copyMakeBorder(
        image,
        8,
        8,
        20,
        4,
        cv2.BORDER_CONSTANT,
        value=(10, 10, 10),
    )
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")

    metadata = recognizer.calibrate(bordered, chess.STARTING_FEN, "white")

    assert metadata["board_fen"] == board.board_fen()
    assert recognizer.recognize(bordered).board_fen == board.board_fen()


def test_failed_recalibration_preserves_previous_working_templates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "calibration.npz"
    image = render_board(chess.Board())
    recognizer = TemplateRecognizer(path)
    recognizer.calibrate(image, chess.STARTING_FEN, "white")
    saved = path.read_bytes()

    failed_check = BoardRecognition("8/8/8/8/8/8/8/8", 0, "white", (), ())
    with monkeypatch.context() as patcher:
        patcher.setattr(recognizer, "recognize", lambda _image: failed_check)
        with pytest.raises(CalibrationError):
            recognizer.calibrate(image, chess.STARTING_FEN, "white")

    assert path.read_bytes() == saved
    assert recognizer.metadata["fen"] == chess.STARTING_FEN
    assert recognizer.recognize(image).board_fen == chess.Board().board_fen()


def test_calibration_rejects_fen_that_has_wrong_occupied_squares(
    tmp_path: Path,
) -> None:
    image = render_board(chess.Board())
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    moved = chess.Board()
    moved.push_uci("e2e4")

    with pytest.raises(CalibrationError, match="FEN không khớp hình bàn cờ"):
        recognizer.calibrate(image, moved.fen(), "white")


def test_calibration_rejects_start_fen_for_real_e4_e6_image(
    tmp_path: Path,
) -> None:
    image = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert image is not None
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")

    with pytest.raises(CalibrationError, match="FEN không khớp hình bàn cờ"):
        recognizer.calibrate(image, chess.STARTING_FEN, "white")


def test_calibrates_from_midgame_with_missing_piece_classes(tmp_path: Path) -> None:
    path = tmp_path / "calibration.npz"
    fen = "r7/r6p/6p1/Pp1k4/1p1pR3/3P4/2P3PP/4R1K1 w - - 0 1"
    board = chess.Board(fen)
    recognizer = TemplateRecognizer(path)

    metadata = recognizer.calibrate(render_board(board), fen, "white")

    assert metadata["missing_classes"] == ["N", "B", "Q", "n", "b", "q"]
    assert recognizer.recognize(render_board(board)).board_fen == board.board_fen()

    board.push_uci("e4e6")
    assert recognizer.recognize(render_board(board)).board_fen == board.board_fen()

    loaded = TemplateRecognizer(path)
    assert loaded.metadata["missing_classes"] == metadata["missing_classes"]
    board.push_uci("b4b3")
    assert loaded.recognize(render_board(board)).board_fen == board.board_fen()


def test_lichess_highlights_do_not_change_piece_identity(tmp_path: Path) -> None:
    before_fen = "3r2k1/p4p1p/2p1p1p1/2n5/4q3/1PQ5/PB3P1P/R6K w - - 0 1"
    after_board_fen = "3r2k1/p6p/2p1ppp1/2n5/4q3/1PQ2P2/PB5P/R6K"
    before = cv2.imread(str(FIXTURE_DIR / "lichess_before.png"))
    after = cv2.imread(str(FIXTURE_DIR / "lichess_after_f3_f6.png"))
    assert before is not None and after is not None
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")

    recognizer.calibrate(before, before_fen, "white")
    result = recognizer.recognize(after)

    assert result.board_fen == after_board_fen
    assert result.confidence > 0.9


def test_new_theme_survives_small_dark_page_margins_and_move_highlights(
    tmp_path: Path,
) -> None:
    before = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert before is not None and after is not None
    before = cv2.copyMakeBorder(
        before, 5, 4, 5, 4, cv2.BORDER_CONSTANT, value=(45, 45, 45)
    )
    after = cv2.copyMakeBorder(
        after, 3, 6, 4, 5, cv2.BORDER_CONSTANT, value=(45, 45, 45)
    )
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")

    recognizer.calibrate(before, chess.STARTING_FEN, "white")
    result = recognizer.recognize(after)

    assert result.board_fen == "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
    assert result.confidence > 0.9


def test_detects_standard_start_by_occupancy_across_a_new_theme() -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after_opening_moves = cv2.imread(
        str(FIXTURE_DIR / "new_theme_after_e4_d5.png")
    )
    midgame = cv2.imread(str(FIXTURE_DIR / "lichess_before.png"))
    assert start is not None and after_opening_moves is not None and midgame is not None

    assert TemplateRecognizer.looks_like_standard_start(start)
    assert not TemplateRecognizer.looks_like_standard_start(after_opening_moves)
    assert not TemplateRecognizer.looks_like_standard_start(midgame)


def test_infers_last_move_from_board_highlights(tmp_path: Path) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after_opening_moves = cv2.imread(
        str(FIXTURE_DIR / "new_theme_after_e4_d5.png")
    )
    long_game = cv2.imread(str(FIXTURE_DIR / "long_game_after_d7_b6.png"))
    later_game = cv2.imread(str(FIXTURE_DIR / "long_game_after_b4_c5.png"))
    assert (
        start is not None
        and after_opening_moves is not None
        and long_game is not None
        and later_game is not None
    )
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")

    opening = recognizer.recognize(after_opening_moves)
    assert recognizer.infer_highlighted_move(
        after_opening_moves, opening.board_fen
    ) == ("d7d5", chess.BLACK)

    long_position = recognizer.recognize(long_game)
    assert recognizer.infer_highlighted_move(
        long_game, long_position.board_fen
    ) == ("d7b6", chess.BLACK)

    later_position = recognizer.recognize(later_game)
    assert later_position.board_fen == (
        "3k1b2/p4p1p/p3p3/2P2p2/5n2/2P3N1/P4PrP/4K2R"
    )
    assert recognizer.infer_highlighted_move(
        later_game, later_position.board_fen
    ) == ("f6f5", chess.BLACK)
    assert recognizer.infer_highlighted_move(start, chess.Board().board_fen()) is None


def test_highlight_turn_uses_independent_occupancy_and_piece_color(
    tmp_path: Path,
) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and current is not None
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")

    occupancy = recognizer.recognize_occupancy(current)
    colors = recognizer.recognize_piece_colors(current)

    assert recognizer.infer_highlighted_transition(
        current,
        occupancy.occupied,
        colors.white,
        colors.black,
    ) == ("d7d5", chess.BLACK)


def test_highlight_reader_ignores_large_piece_like_center_outlier(
    tmp_path: Path,
) -> None:
    current = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert current is not None
    current = cv2.resize(current, (576, 576), interpolation=cv2.INTER_AREA)
    # Reproduce a large king/piece graphic covering most of an unrelated tile.
    step = 72
    row, column = 7, 1
    current[
        row * step + 10 : (row + 1) * step - 10,
        column * step + 10 : (column + 1) * step - 10,
    ] = (20, 20, 20)
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")

    highlighted = recognizer.infer_highlighted_squares(current)

    assert highlighted is not None
    assert {chess.square_name(square) for square in highlighted} == {"d7", "d5"}


def test_locates_board_inside_a_loose_animated_region() -> None:
    board = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert board is not None
    board = cv2.resize(board, (560, 560), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((1013, 1013, 3), dtype=np.uint8)
    # Deliberately noisy surroundings model subtitles/video around the board.
    gradient = np.linspace(0, 90, canvas.shape[1], dtype=np.uint8)
    canvas[:, :, 1] = gradient[None, :]
    canvas[116:676, 304:864] = board

    region = TemplateRecognizer.locate_board(canvas)

    assert region is not None
    assert abs(region.left - 304) <= 18
    assert abs(region.top - 116) <= 18
    assert abs(region.size - 560) <= 24
    assert TemplateRecognizer.board_pattern_score(region.crop(canvas)) > 2.0


def test_shift_tolerant_recognition_survives_crop_misalignment(tmp_path: Path) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    moved = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and moved is not None
    expected = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
    expected_occupied = chess.Board(f"{expected} w - - 0 1").occupied

    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")

    for shift in (4, 6, 8, 10):
        cropped = moved[shift:, shift:]
        result = recognizer.recognize(cropped)
        occupancy = recognizer.recognize_occupancy(cropped)
        assert result.board_fen == expected
        assert result.confidence > 0.80
        assert occupancy.occupied == expected_occupied
        assert occupancy.confidence > 0.80


def test_locate_board_finds_exact_boards_in_fullscreen_and_drifted_regressions(
    tmp_path: Path,
) -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None
    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(start, chess.STARTING_FEN, "white")

    cases = [
        (
            FIXTURE_DIR / "regressions" / "c3-knight-misread-fullscreen.png",
            "black",
            "rnbqkb1r/pp3ppp/2p2n2/3p2B1/3QP3/2N3P1/PPP2P1P/R3KBNR",
        ),
        (
            FIXTURE_DIR / "regressions" / "white-view-color-orientation-drift.png",
            "white",
            "rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R",
        ),
    ]
    for path, orientation, expected_board_fen in cases:
        image = cv2.imread(str(path))
        assert image is not None
        region = TemplateRecognizer.locate_board(image)
        assert region is not None
        recognizer.set_orientation(orientation)
        result = recognizer.recognize(region.crop(image))
        assert result.board_fen == expected_board_fen
        assert result.confidence > 0.88


def test_infer_highlighted_squares_tolerates_distinct_check_glow(
    tmp_path: Path,
) -> None:
    current = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert current is not None
    board = cv2.resize(current, (576, 576), interpolation=cv2.INTER_AREA)
    step = 72
    # Add a distinct red check glow on visual square e1 (row 7, col 4).
    e1 = board[7 * step + 4 : 8 * step - 4, 4 * step + 4 : 5 * step - 4]
    e1[:, :, 0] = np.clip(e1[:, :, 0] * 0.45, 0, 255).astype(np.uint8)
    e1[:, :, 1] = np.clip(e1[:, :, 1] * 0.45, 0, 255).astype(np.uint8)
    e1[:, :, 2] = np.clip(e1[:, :, 2] * 0.55 + 110, 0, 255).astype(np.uint8)

    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    highlighted = recognizer.infer_highlighted_squares(board)
    assert highlighted is not None
    assert {chess.square_name(square) for square in highlighted} == {"d7", "d5"}

    # A 4th distinct tinted square makes highlights genuinely ambiguous.
    a1 = board[7 * step + 4 : 8 * step - 4, 0 * step + 4 : 1 * step - 4]
    a1[:, :, 0] = np.clip(a1[:, :, 0] * 0.45 + 120, 0, 255).astype(np.uint8)
    a1[:, :, 1] = np.clip(a1[:, :, 1] * 0.45, 0, 255).astype(np.uint8)
    a1[:, :, 2] = np.clip(a1[:, :, 2] * 0.45, 0, 255).astype(np.uint8)
    assert recognizer.infer_highlighted_squares(board) is None


def _render_illustrated_custom_theme(
    board: chess.Board,
    *,
    size: int = 576,
    orientation: str = "white",
) -> np.ndarray:
    """Render a bright-tile, dark-outlined custom theme (cream/gold vs dark emerald)."""

    image = np.zeros((size, size, 3), dtype=np.uint8)
    step = size // 8
    shapes = {
        chess.PAWN: ((0.50, 0.34, 0.14), (0.34, 0.48, 0.66, 0.82)),
        chess.KNIGHT: ((0.44, 0.36, 0.19), (0.30, 0.46, 0.70, 0.84)),
        chess.BISHOP: ((0.50, 0.30, 0.16), (0.32, 0.44, 0.68, 0.84)),
        chess.ROOK: ((0.50, 0.32, 0.20), (0.28, 0.30, 0.72, 0.84)),
        chess.QUEEN: ((0.50, 0.28, 0.22), (0.26, 0.40, 0.74, 0.85)),
        chess.KING: ((0.50, 0.26, 0.24), (0.24, 0.36, 0.76, 0.86)),
    }
    for row in range(8):
        for col in range(8):
            is_light = (row + col) % 2 == 0
            # Light squares are brighter than cream white pieces (reproduces Marvel theme).
            tile_bgr = (218, 232, 226) if is_light else (146, 156, 148)
            tile = image[row * step : (row + 1) * step, col * step : (col + 1) * step]
            tile[:] = tile_bgr
            if is_light:
                cv2.rectangle(tile, (3, 3), (step - 4, step - 4), (198, 212, 205), 2)

            sq = (
                chess.square(col, 7 - row)
                if orientation == "white"
                else chess.square(7 - col, row)
            )
            piece = board.piece_at(sq)
            if piece is None:
                continue
            # Cream/gold white pieces vs dark emerald black pieces, both with dark outlines.
            fill = (192, 214, 220) if piece.color == chess.WHITE else (62, 92, 56)
            accent = (140, 195, 225) if piece.color == chess.WHITE else (130, 165, 125)
            (cx_r, cy_r, rad_r), (x0_r, y0_r, x1_r, y1_r) = shapes[piece.piece_type]
            cx, cy, rad = round(cx_r * step), round(cy_r * step), round(rad_r * step)
            p0 = (round(x0_r * step), round(y0_r * step))
            p1 = (round(x1_r * step), round(y1_r * step))
            cv2.rectangle(tile, p0, p1, (24, 28, 24), -1)
            cv2.rectangle(
                tile,
                (p0[0] + 3, p0[1] + 3),
                (p1[0] - 3, p1[1] - 3),
                fill,
                -1,
            )
            cv2.circle(tile, (cx, cy), rad, (24, 28, 24), -1, cv2.LINE_AA)
            cv2.circle(tile, (cx, cy), max(2, rad - 3), fill, -1, cv2.LINE_AA)
            cv2.circle(tile, (cx, cy), max(1, rad // 3), accent, -1, cv2.LINE_AA)
            cv2.putText(
                tile,
                piece.symbol().upper(),
                (step // 2 - 7, p1[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (28, 32, 28),
                2,
                cv2.LINE_AA,
            )
    return image


def test_illustrated_bright_tile_theme_learns_colors_and_orientation(
    tmp_path: Path,
) -> None:
    start_board = chess.Board()
    img_white = _render_illustrated_custom_theme(start_board, orientation="white")
    img_black = _render_illustrated_custom_theme(start_board, orientation="black")

    assert TemplateRecognizer.infer_orientation_from_position(img_white, start_board) == "white"
    assert TemplateRecognizer.infer_orientation_from_position(img_black, start_board) == "black"

    opening = TemplateRecognizer.infer_opening_position(img_white)
    assert opening is not None
    assert opening.fen == chess.STARTING_FEN
    assert opening.orientation == "white"

    recognizer = TemplateRecognizer(tmp_path / "calibration.npz")
    recognizer.calibrate(img_white, chess.STARTING_FEN, "black")
    assert recognizer.orientation == "white"

    moved = chess.Board()
    moved.push_uci("e2e4")
    moved.push_uci("c7c5")
    moved.push_uci("g1f3")
    moved_img = _render_illustrated_custom_theme(moved, orientation="white")
    rec = recognizer.recognize(moved_img)
    colors = recognizer.recognize_piece_colors(moved_img)
    assert rec.board_fen == moved.board_fen()
    assert rec.confidence > 0.90
    assert colors.white == moved.occupied_co[chess.WHITE]
    assert colors.black == moved.occupied_co[chess.BLACK]


def test_infer_opening_position_learns_zero_to_three_plies_without_calibration() -> None:
    after_two = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    black_three = cv2.imread(str(FIXTURE_DIR / "black_view_after_nc3_d5_nf3.png"))
    midgame = cv2.imread(str(FIXTURE_DIR / "lichess_before.png"))
    assert after_two is not None and black_three is not None and midgame is not None

    det_two = TemplateRecognizer.infer_opening_position(after_two, max_plies=4)
    assert det_two is not None
    assert det_two.orientation == "white"
    assert det_two.board_fen == "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
    assert det_two.moves_uci == ("e2e4", "d7d5")

    det_three = TemplateRecognizer.infer_opening_position(black_three, max_plies=4)
    assert det_three is not None
    assert det_three.orientation == "black"
    assert det_three.board_fen == "rnbqkbnr/ppp1pppp/8/3p4/8/2N2N2/PPPPPPPP/R1BQKB1R"
    assert set(det_three.moves_uci) == {"g1f3", "d7d5", "b1c3"}
    assert det_three.moves_uci[-1] == "b1c3"

    assert TemplateRecognizer.infer_opening_position(midgame, max_plies=4) is None


def test_infer_highlighted_squares_handles_textured_clouds_board_with_red_check_square() -> None:
    """Textured sky/clouds board: a1+c1 olive-yellow highlight, g1 crimson check glow.

    Cloud patch variance raises distances[third]/[fourth] into 15-22 range so
    the original 2.5× ratio gate rejects the pair. The chromatic-direction
    fallback must still return the two matching olive-yellow squares.
    """

    size = 512
    step = size // 8

    rng = np.random.default_rng(42)
    image = np.zeros((size, size, 3), dtype=np.uint8)

    # Build a sky-blue / ocean-blue sinusoidal cloud texture across all 64 tiles.
    xs = np.arange(size, dtype=np.float32)
    ys = np.arange(size, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys)
    cloud = (
        np.sin(xg * 0.07) * np.cos(yg * 0.05) * 18.0
        + np.sin(xg * 0.13 + 1.1) * np.cos(yg * 0.11 + 0.7) * 10.0
        + rng.standard_normal((size, size)).astype(np.float32) * 3.0
    )
    for row in range(8):
        for col in range(8):
            is_light = (row + col) % 2 == 0
            base_b = 200 if is_light else 140
            base_g = 185 if is_light else 130
            base_r = 160 if is_light else 110
            tile = image[row * step : (row + 1) * step, col * step : (col + 1) * step]
            cloud_tile = cloud[
                row * step : (row + 1) * step, col * step : (col + 1) * step
            ]
            tile[:, :, 0] = np.clip(base_b + cloud_tile * 0.6, 0, 255).astype(np.uint8)
            tile[:, :, 1] = np.clip(base_g + cloud_tile * 0.4, 0, 255).astype(np.uint8)
            tile[:, :, 2] = np.clip(base_r + cloud_tile * 0.3, 0, 255).astype(np.uint8)

    def paint_tile(row: int, col: int, bgr: tuple[int, int, int]) -> None:
        tile = image[row * step : (row + 1) * step, col * step : (col + 1) * step]
        tile[:] = bgr

    # a1 → white-orientation visual index 56 (row=7, col=0); row=7, col=0
    paint_tile(7, 0, (40, 180, 180))   # olive-yellow in BGR ≈ (40, 180, 180)
    # c1 → visual index 58 (row=7, col=2)
    paint_tile(7, 2, (38, 178, 182))   # same olive-yellow, slight variation
    # g1 → visual index 62 (row=7, col=6) — crimson check glow
    paint_tile(7, 6, (30, 20, 200))    # crimson in BGR

    squares = TemplateRecognizer._split_squares(
        cv2.resize(image, (576, 576), interpolation=cv2.INTER_AREA)
    )
    result = TemplateRecognizer._infer_highlighted_visual_pair(squares)

    assert result is not None, "Should detect the olive-yellow pair despite cloud texture noise"
    # a1 and c1 at 576-pixel scale: visual indices 56 and 58
    assert set(result) == {56, 58}, (
        f"Expected visual indices {{56, 58}} (a1, c1) but got {set(result)}"
    )

def test_reconcile_occupancy_tolerates_single_square_noise_when_disambiguated_by_highlight() -> None:
    """1-bit occupancy noise with highlight disambiguation.

    Position: 4Q3/5pk1/3b3p/3p2p1/3Pb3/1BP3Pq/1P3P1P/r1B1R1K1 w - - 2 31
    Moves: 31. Rxe4 Rxc1+  →  4Q3/5pk1/3b3p/3p2p1/3PR3/1BP3Pq/1P3P1P/2r3K1 w - - 0 32

    One noisy occupancy bit (e1 toggled) is tolerated when highlight=(a1,c1)
    uniquely identifies the two-move sequence.
    """

    from app.game import GameState

    start_fen = "4Q3/5pk1/3b3p/3p2p1/3Pb3/1BP3Pq/1P3P1P/r1B1R1K1 w - - 2 31"
    state = GameState()
    state.reset(start_fen)

    # Apply both moves to get the target position.
    target_board = chess.Board(start_fen)
    target_board.push_uci("e1e4")   # 31. Rxe4
    target_board.push_uci("a1c1")   # 31... Rxc1+
    expected_board_fen = target_board.board_fen()
    expected_fen = target_board.fen()

    # Flip 1 noisy bit: toggle e1 in the target occupancy.
    noisy_occupied = int(target_board.occupied) ^ int(chess.BB_G1)

    result = state.reconcile_occupancy(
        noisy_occupied,
        highlighted_squares=(chess.A1, chess.C1),
        max_occupancy_mismatches=1,
        max_plies=2,
    )

    assert result.status == "advanced", (
        f"Expected 'advanced' but got '{result.status}': {result.detail}"
    )
    assert result.snapshot.board_fen == expected_board_fen, (
        f"Expected board FEN {expected_board_fen!r} but got {result.snapshot.board_fen!r}"
    )
    assert result.moves_san == ("Rxe4", "Rxc1+"), (
        f"Expected moves_san ('Rxe4', 'Rxc1+') but got {result.moves_san}"
    )

def _visual_index_white(square_name: str) -> int:
    """Return the visual cell index (0-63) for a named square under white orientation."""
    sq = chess.parse_square(square_name)
    file_idx = chess.square_file(sq)
    rank = chess.square_rank(sq)
    return (7 - rank) * 8 + file_idx

def _make_plain_board_image(size: int = 512) -> np.ndarray:
    """Render a plain green/cream 8×8 board with no pieces."""
    image = np.zeros((size, size, 3), dtype=np.uint8)
    step = size // 8
    for row in range(8):
        for col in range(8):
            color = (200, 220, 190) if (row + col) % 2 == 0 else (80, 130, 70)
            image[row * step : (row + 1) * step, col * step : (col + 1) * step] = color
    return image

def _paint_visual_tile(
    image: np.ndarray,
    visual_index: int,
    bgr: tuple[int, int, int],
) -> None:
    """Flood-fill a visual cell (row-major, top-left=0) with a solid colour."""
    size = image.shape[0]
    step = size // 8
    row, col = divmod(visual_index, 8)
    image[row * step : (row + 1) * step, col * step : (col + 1) * step] = bgr

def test_infer_highlighted_squares_ignores_red_premove_pair_and_keeps_last_move() -> None:
    """2 olive-yellow last-move squares + 2 coral-red premove squares → olive pair returned."""
    image = _make_plain_board_image(512)

    # Last-move highlight: e7 and e5 — olive-yellow.
    vis_e7 = _visual_index_white("e7")  # row=1, col=4  → index 12
    vis_e5 = _visual_index_white("e5")  # row=3, col=4  → index 28
    _paint_visual_tile(image, vis_e7, (40, 180, 180))
    _paint_visual_tile(image, vis_e5, (38, 178, 182))

    # Premove highlight: d1 and h5 — bright coral-red.
    vis_d1 = _visual_index_white("d1")  # row=7, col=3  → index 59
    vis_h5 = _visual_index_white("h5")  # row=3, col=7  → index 31
    _paint_visual_tile(image, vis_d1, (70, 80, 225))
    _paint_visual_tile(image, vis_h5, (70, 80, 225))

    squares = TemplateRecognizer._split_squares(
        cv2.resize(image, (576, 576), interpolation=cv2.INTER_AREA)
    )
    result = TemplateRecognizer._infer_highlighted_visual_pair(squares)

    assert result is not None, "Should detect the olive-yellow last-move pair"
    # Map 512-pixel visual indices to 576-pixel visual indices — indices are identical
    # (both are row-major 8×8 cell indices independent of image size).
    assert set(result) == {vis_e7, vis_e5}, (
        f"Expected visual indices {{{vis_e7}, {vis_e5}}} (e7, e5) but got {set(result)}"
    )

def test_infer_highlighted_squares_returns_none_when_only_red_premove_present() -> None:
    """Only 2 coral-red premove squares present → no valid last-move pair → None."""
    image = _make_plain_board_image(512)

    vis_d1 = _visual_index_white("d1")
    vis_h5 = _visual_index_white("h5")
    _paint_visual_tile(image, vis_d1, (70, 80, 225))
    _paint_visual_tile(image, vis_h5, (70, 80, 225))

    squares = TemplateRecognizer._split_squares(
        cv2.resize(image, (576, 576), interpolation=cv2.INTER_AREA)
    )
    result = TemplateRecognizer._infer_highlighted_visual_pair(squares)

    assert result is None, (
        f"Expected None (only red premove squares) but got {result}"
    )

def test_locate_board_does_not_shift_onto_dark_player_banner_below_rank1() -> None:
    """locate_board must not shift 1 row down onto a dark player banner.

    Regression for Chess.com 1.e4 e6: the 1-row-shifted candidate drops
    Rank 8 (dark back-rank pieces) and gains a uniform dark banner row,
    which previously scored comparably to the true board under median scoring.
    The edge_factor fix penalises candidates where any outer row/col loses
    positive checkerboard contrast, ensuring the true 8×8 crop always wins.
    """
    scene_h, scene_w = 720, 1080
    board_x, board_y, board_size = 180, 100, 480
    scene = np.full((scene_h, scene_w, 3), (44, 40, 38), dtype=np.uint8)

    # Render a Chess.com-style board after 1.e4 e6 (white orientation).
    after_e4_e6 = chess.Board()
    after_e4_e6.push_uci("e2e4")
    after_e4_e6.push_uci("e7e6")
    board_img = render_board(after_e4_e6, size=board_size, orientation="white")
    scene[board_y : board_y + board_size, board_x : board_x + board_size] = board_img

    # Dark player avatar / nameplate immediately below the board.
    banner_top = board_y + board_size + 4
    banner_bottom = banner_top + 46
    scene[banner_top:banner_bottom, board_x : board_x + board_size] = (28, 30, 32)
    # Simulate a small avatar circle on the left of the banner.
    cv2.circle(
        scene,
        (board_x + 20, (banner_top + banner_bottom) // 2),
        16,
        (60, 62, 65),
        -1,
    )
    # Player name text in a slightly lighter gray.
    cv2.putText(
        scene,
        "Ndjbbd (1842)",
        (board_x + 44, banner_top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (140, 142, 145),
        1,
        cv2.LINE_AA,
    )

    detected = TemplateRecognizer.locate_board(scene)

    assert detected is not None, "locate_board should find the board in the scene"
    assert abs(detected.top - board_y) <= 6, (
        f"Detected top {detected.top} deviates more than 6 px from expected {board_y}"
    )
    assert abs(detected.left - board_x) <= 6, (
        f"Detected left {detected.left} deviates more than 6 px from expected {board_x}"
    )
    assert abs(detected.size - board_size) <= 10, (
        f"Detected size {detected.size} deviates more than 10 px from expected {board_size}"
    )

    crop = detected.crop(scene)
    opening = TemplateRecognizer.infer_opening_position(crop, max_plies=4)
    assert opening is not None, (
        "infer_opening_position should recognise the 1.e4 e6 position from the detected crop"
    )
    assert opening.moves_uci == ("e2e4", "e7e6"), (
        f"Expected moves_uci ('e2e4', 'e7e6') but got {opening.moves_uci}"
    )

def test_multi_theme_bank_remembers_and_restores_previous_theme_midgame(
    tmp_path: Path,
) -> None:
    cal_path = tmp_path / "calibration.npz"
    theme_a_start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    theme_a_midgame = cv2.imread(str(FIXTURE_DIR / "long_game_after_d7_b6.png"))
    assert theme_a_start is not None and theme_a_midgame is not None
    theme_b_start = _render_illustrated_custom_theme(chess.Board(), orientation="white")

    recognizer = TemplateRecognizer(cal_path)
    recognizer.calibrate(theme_a_start, chess.STARTING_FEN, "white")
    recognizer.calibrate(theme_b_start, chess.STARTING_FEN, "white")
    assert recognizer.theme_count == 2

    reloaded = TemplateRecognizer(cal_path)
    assert reloaded.theme_count == 2
    assert reloaded.select_best_theme(theme_a_midgame) is True
    rec = reloaded.recognize(theme_a_midgame)
    assert rec.board_fen == "2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R"
    assert rec.confidence > 0.88


def test_two_king_endgame_cross_army_flip_and_chebyshev_non_adjacency(
    tmp_path: Path,
) -> None:
    rec = TemplateRecognizer(tmp_path / "cal.npz")
    rec.calibrate(render_board(chess.Board()), chess.STARTING_FEN, "white")

    # 1. Two-King endgame (Kd3 vs kd6) where raw FEN mislabeled both Kings as 'K' -> (2, 0) flip!
    two_kings_board = chess.Board("8/8/3k4/8/8/3K4/8/8 w - - 0 1")
    two_kings_img = render_board(two_kings_board, orientation="white")
    repaired_2_0 = rec.repair_checked_king_board_fen(
        two_kings_img,
        "8/8/3K4/8/8/3K4/8/8",
        int(two_kings_board.occupied),
        int(chess.BB_D3 | chess.BB_D6),
        0,
    )
    assert repaired_2_0 == "8/8/3k4/8/8/3K4/8/8"

    # 2. Adjacent Kings (Chebyshev == 1: Ke4 and fake ke5 instead of real kd7, plus impossible back-rank pawn P on a8):
    adj_true_board = chess.Board("R7/3k4/8/4p3/4K3/8/8/8 w - - 0 1")
    adj_img = render_board(adj_true_board, orientation="white")
    repaired_adj = rec.repair_checked_king_board_fen(
        adj_img,
        "P7/3p4/8/4k3/4K3/8/8/8",
        int(adj_true_board.occupied),
        int(adj_true_board.occupied_co[chess.WHITE]),
        int(adj_true_board.occupied_co[chess.BLACK]),
    )
    rep_b = chess.Board(f"{repaired_adj} w - - 0 1")
    wk = rep_b.king(chess.WHITE)
    bk = rep_b.king(chess.BLACK)
    assert wk is not None and bk is not None
    assert TemplateRecognizer._kings_chebyshev_dist(wk, bk) >= 2
    assert rep_b.piece_at(chess.A8) != chess.Piece(chess.PAWN, chess.WHITE)
    assert rep_b.piece_at(chess.D7) == chess.Piece(chess.KING, chess.BLACK)


def test_lichess_opposite_parity_olive_highlight_and_empty_castling_highlight(
    tmp_path: Path,
) -> None:
    # Lichess brown board: light=(181, 217, 240), dark=(99, 136, 181) in BGR.
    # Lichess olive-green highlight: rgba(155, 199, 0, 0.41) -> BGR=(0, 199, 155), alpha=0.41.
    size = 576
    step = 72
    light_bgr = np.array([181.0, 217.0, 240.0], dtype=np.float32)
    dark_bgr = np.array([99.0, 136.0, 181.0], dtype=np.float32)
    olive_bgr = np.array([0.0, 199.0, 155.0], dtype=np.float32)
    alpha = 0.41

    def make_lichess_board(hl_names: tuple[str, str]) -> np.ndarray:
        hl_vis = {_visual_index_white(n) for n in hl_names}
        img = np.zeros((size, size, 3), dtype=np.uint8)
        for idx in range(64):
            r, c = divmod(idx, 8)
            base = light_bgr if (r + c) % 2 == 0 else dark_bgr
            col = base * (1.0 - alpha) + olive_bgr * alpha if idx in hl_vis else base
            img[r * step : (r + 1) * step, c * step : (c + 1) * step] = np.clip(
                np.rint(col), 0, 255
            ).astype(np.uint8)
        return img

    rec = TemplateRecognizer(tmp_path / "cal.npz")

    # 1. Opposite-parity move e2 (light) -> e3 (dark) where raw ΔR and ΔG flip sign across parities!
    opp_img = make_lichess_board(("e2", "e3"))
    hl_pair = rec.infer_highlighted_squares(opp_img)
    assert hl_pair is not None
    assert set(hl_pair) == {chess.E2, chess.E3}

    # 2. Lichess 2-empty-square castling highlight {e1 (dark), h1 (light)} after White O-O:
    castle_img = make_lichess_board(("e1", "h1"))
    castled_board = chess.Board(
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4"
    )
    assert rec.infer_highlighted_move(castle_img, castled_board.board_fen()) == (
        "e1g1",
        chess.WHITE,
    )
    assert rec.infer_highlighted_transition(
        castle_img,
        int(castled_board.occupied),
        int(castled_board.occupied_co[chess.WHITE]),
        int(castled_board.occupied_co[chess.BLACK]),
    ) == ("e1g1", chess.WHITE)



