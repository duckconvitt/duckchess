from __future__ import annotations

import chess
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app.desktop.main import validated_analysis_moves, validated_analysis_suggestions
from app.desktop.widgets import ChessBoardWidget


def test_analysis_for_previous_position_is_never_drawn_on_current_board() -> None:
    previous = chess.Board()
    current = previous.copy(stack=False)
    current.push_uci("e2e4")

    stale = {
        "fen": previous.fen(),
        "best_move": "e2e4",
        "lines": [{"move": "e2e4"}],
    }

    assert validated_analysis_moves(current.fen(), stale) is None


def test_analysis_keeps_only_unique_legal_moves_for_exact_fen() -> None:
    board = chess.Board("4k3/8/8/8/8/3Q4/8/4K3 w - - 0 1")
    analysis = {
        "fen": board.fen(),
        "best_move": "d3b5",
        "lines": [
            {"move": "d3b5"},
            {"move": "d3a6"},
            {"move": "d3a6"},
            {"move": "a7a6"},
            {"move": "not-a-move"},
        ],
    }

    assert validated_analysis_moves(board.fen(), analysis) == ["d3b5", "d3a6"]


def test_structured_suggestions_keep_categories_and_reject_bad_entries() -> None:
    board = chess.Board("4k3/8/8/8/8/3Q4/8/4K3 w - - 0 1")
    analysis = {
        "fen": board.fen(),
        "suggestions": [
            {"move": "d3b5", "category": "best", "loss_cp": 0},
            {"move": "d3a6", "category": "good", "loss_cp": 40},
            {"move": "d3h7", "category": "blunder", "loss_cp": 330},
            {"move": "d3a6", "category": "brilliant"},
            {"move": "a7a6", "category": "blunder"},
            {"move": "d3d4", "category": "invented"},
        ],
    }

    suggestions = validated_analysis_suggestions(board.fen(), analysis)
    assert suggestions is not None
    assert [(item["move"], item["category"]) for item in suggestions] == [
        ("d3b5", "best"),
        ("d3a6", "good"),
    ]
    assert suggestions[1]["loss_cp"] == 40


def test_widget_accepts_four_suggestions_and_enables_brilliant_sparkles() -> None:
    app = QApplication.instance() or QApplication([])
    widget = ChessBoardWidget()
    widget.set_move_suggestions(
        [
            {"move": "e2e4", "category": "best"},
            {"move": "d2d4", "category": "good"},
            {"move": "c2c4", "category": "good"},
            {"move": "g1f3", "category": "brilliant", "reason": "Tactic"},
        ]
    )
    app.processEvents()

    assert widget._candidate_moves == ["e2e4", "d2d4", "c2c4", "g1f3"]
    assert widget._sparkle_timer.isActive()
    assert "Xanh dương !!" in widget.toolTip()


def test_widget_keeps_arrow_slots_when_same_suggestions_reorder() -> None:
    app = QApplication.instance() or QApplication([])
    widget = ChessBoardWidget()
    widget.set_move_suggestions(
        [
            {"move": "e2e4", "category": "best"},
            {"move": "d2d4", "category": "good"},
            {"move": "c2c4", "category": "good"},
        ]
    )
    widget.set_move_suggestions(
        [
            {"move": "c2c4", "category": "good"},
            {"move": "d2d4", "category": "good"},
            {"move": "e2e4", "category": "best"},
        ]
    )
    app.processEvents()

    assert widget._candidate_moves == ["e2e4", "d2d4", "c2c4"]


def test_widget_repaints_when_category_assignment_changes() -> None:
    app = QApplication.instance() or QApplication([])
    widget = ChessBoardWidget()
    widget.set_move_suggestions(
        [
            {"move": "d2d4", "category": "best"},
            {"move": "e2e4", "category": "good"},
        ]
    )
    widget.set_move_suggestions(
        [
            {"move": "e2e4", "category": "best"},
            {"move": "d2d4", "category": "good"},
        ]
    )
    app.processEvents()

    assert widget._candidate_moves == ["e2e4", "d2d4"]
    assert [item["category"] for item in widget._move_suggestions] == ["best", "good"]


def test_premove_paints_red_squares_and_arrow_until_the_position_changes() -> None:
    app = QApplication.instance() or QApplication([])
    board = ChessBoardWidget()
    board.resize(400, 400)
    fen = "4K3/5P2/8/8/8/8/1Q6/3k4"
    board.set_position(fen)
    board.set_premove("b2h2", "Premove Qh2")

    def colors() -> tuple[bool, bool, bool]:
        image = QImage(400, 400, QImage.Format.Format_ARGB32)
        board.render(image)
        app.processEvents()
        pixels = [image.pixelColor(x, y) for x, y in ((57, 307), (357, 307), (225, 325))]
        return tuple(color.red() - color.green() > 40 for color in pixels)

    assert colors() == (True, True, True)
    board.set_position("4K3/5P2/8/8/8/8/1Q6/4k3", last_move="d1e1")
    assert colors() == (False, False, False)


def test_arrow_coordinates_map_qb5_and_a7_to_distinct_correct_cells() -> None:
    assert ChessBoardWidget._square_grid_position("b5", "white") == (1, 3)
    assert ChessBoardWidget._square_grid_position("a7", "white") == (0, 1)
    assert ChessBoardWidget._square_grid_position("b5", "black") == (6, 4)
    assert ChessBoardWidget._square_grid_position("a7", "black") == (7, 6)


def test_every_square_maps_bijectively_in_both_orientations() -> None:
    white = {
        ChessBoardWidget._square_grid_position(square, "white")
        for square in chess.SQUARE_NAMES
    }
    black = {
        ChessBoardWidget._square_grid_position(square, "black")
        for square in chess.SQUARE_NAMES
    }

    expected = {(column, row) for column in range(8) for row in range(8)}
    assert white == expected
    assert black == expected


def test_qb5_arrow_is_rendered_at_b5_and_not_a7() -> None:
    app = QApplication.instance() or QApplication([])
    widget = ChessBoardWidget()
    widget.resize(400, 400)
    widget.set_position("4k3/8/8/8/8/3Q4/8/4K3")
    widget.set_candidate_moves(["d3b5"])

    def rendered(orientation: str) -> QImage:
        widget.set_orientation(orientation)
        image = QImage(400, 400, QImage.Format.Format_ARGB32)
        image.fill(0)
        widget.render(image)
        app.processEvents()
        return image

    def contains_arrow_green(image: QImage, square: str, orientation: str) -> bool:
        column, row = ChessBoardWidget._square_grid_position(square, orientation)
        center_x = int((column + 0.5) * 50)
        center_y = int((row + 0.5) * 50)
        for y in range(center_y - 16, center_y + 17):
            for x in range(center_x - 16, center_x + 17):
                color = image.pixelColor(x, y)
                if color.red() >= 205 and color.green() >= 235 and color.blue() <= 110:
                    return True
        return False

    for orientation in ("white", "black"):
        image = rendered(orientation)
        assert contains_arrow_green(image, "b5", orientation)
        assert not contains_arrow_green(image, "a7", orientation)


def test_desktop_main_window_exposes_single_sync_button_without_legacy_controls(
    tmp_path,
    monkeypatch,
) -> None:
    from PySide6.QtCore import QSettings
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat),
    )

    class StubWorker:
        def __init__(self, _config) -> None:
            from app.desktop.worker import DesktopWorkerSignals
            self.signals = DesktopWorkerSignals()

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(desktop_main, "DesktopAnalyzerWorker", StubWorker)
    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    window = desktop_main.DesktopMainWindow()
    try:
        assert hasattr(window, "sync_button")
        assert window.sync_button.text() == "↻ Đồng bộ ván đấu"
        assert hasattr(window, "settings_button")
        assert window.settings_button.text() == "⚙"
        assert not hasattr(window, "engine_badge")
        assert window._settings_dialog is not None
        assert window.analysis_time_combo.parent() is not window
        assert window.move_count_combo.parent() is not window
        assert window.orientation_combo.parent() is not window
        assert window.overlay_checkbox.isChecked() is True
        assert window.eval_bar_checkbox.isChecked() is True
        assert window.eval_bar.isHidden() is False
        assert window.play_tab.eval_bar.isHidden() is False
        assert window.white_opening_combo.currentData() == ""
        assert window.black_opening_combo.currentData() == ""
        assert window.arrow_opacity_slider.value() == 90

        window.arrow_opacity_slider.setValue(50)
        assert window.board._arrow_opacity == 0.5
        assert window.play_tab.board._arrow_opacity == 0.5

        window.eval_bar_checkbox.setChecked(False)
        assert window.eval_bar.isHidden() is True
        assert window.play_tab.eval_bar.isHidden() is True
        window.eval_bar_checkbox.setChecked(True)
        assert window.eval_bar.isHidden() is False
        assert window.play_tab.eval_bar.isHidden() is False
        for legacy_attr in (
            "select_button",
            "calibrate_button",
            "start_button",
            "retry_button",
            "new_game_button",
            "fen_input",
            "apply_fen_button",
            "analyze_button",
            "region_label",
        ):
            assert not hasattr(window, legacy_attr)

        # Region detection + analysis suggestions drive the real-board overlay.
        window._region_detected(120, 140, 480, 480)
        window._analysis_ready(
            {
                "fen": window._position["fen"],
                "evaluation": {"type": "cp", "value": 140},
                "suggestions": [{"move": "e2e4", "category": "best"}],
            }
        )
        assert window._overlay is not None
        assert window._overlay._move_suggestions == [{"move": "e2e4", "category": "best"}]
        assert window._overlay._evaluation == {"type": "cp", "value": 140}
        assert window._overlay._show_eval_bar is True
        assert window._overlay.isVisible() is True

        # Transitioning to opponent's turn keeps EvalBar visible on overlay and updates its score.
        after_e4 = chess.Board()
        after_e4.push_uci("e2e4")
        window._state_changed(
            {
                "fen": after_e4.fen(),
                "board_fen": after_e4.board_fen(),
                "last_move": "e2e4",
                "turn": "black",
                "fullmove_number": 1,
                "game_over": False,
            }
        )
        app.processEvents()
        assert window._overlay.isVisible() is True
        assert window._overlay._show_eval_bar is True
        assert window._overlay._evaluation is not None

        window._analysis_ready(
            {
                "fen": after_e4.fen(),
                "evaluation": {"type": "cp", "value": 45},
                "suggestions": [{"move": "e7e5", "category": "best"}],
            }
        )
        app.processEvents()
        assert window._latest_evaluation == {"type": "cp", "value": 45}
        assert window._overlay._evaluation == {"type": "cp", "value": 45}
        assert window._overlay._move_suggestions == []

        window.overlay_checkbox.setChecked(False)
        assert window._overlay.isVisible() is False
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()

