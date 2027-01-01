from __future__ import annotations

from pathlib import Path

import chess
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app.desktop.main import validated_analysis_moves, validated_analysis_suggestions
from app.desktop.widgets import (
    BoardOverlayWindow,
    ChessBoardWidget,
    stabilize_move_suggestions,
)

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


def test_stabilize_move_suggestions_smart_guards_opening_and_best_cp_swing() -> None:
    prev_two_best = [
        {"move": "e2e4", "category": "best", "loss_cp": 0},
        {"move": "d2d4", "category": "best", "loss_cp": 8},
    ]
    # Small <25cp noise between two "best" moves preserves slot order.
    noisy = stabilize_move_suggestions(
        prev_two_best,
        [
            {"move": "d2d4", "category": "best", "loss_cp": 0},
            {"move": "e2e4", "category": "best", "loss_cp": 12},
        ],
    )
    assert [item["move"] for item in noisy] == ["e2e4", "d2d4"]

    # Significant >=25cp swing updates rank-0 (★) to incoming.
    decisive = stabilize_move_suggestions(
        prev_two_best,
        [
            {"move": "d2d4", "category": "best", "loss_cp": 0},
            {"move": "e2e4", "category": "best", "loss_cp": 28},
        ],
    )
    assert [item["move"] for item in decisive] == ["d2d4", "e2e4"]

    # Switching rank-0 to/from an opening-guided move ("khai cuộc" / "Alien Gambit") updates immediately.
    opening_guided = stabilize_move_suggestions(
        prev_two_best,
        [
            {
                "move": "d2d4",
                "category": "best",
                "loss_cp": 5,
                "reason": "Trong sách khai cuộc",
            },
            {"move": "e2e4", "category": "best", "loss_cp": 0},
        ],
    )
    assert [item["move"] for item in opening_guided] == ["d2d4", "e2e4"]

    alien_guided = stabilize_move_suggestions(
        opening_guided,
        [
            {
                "move": "e2e4",
                "category": "best",
                "reason": "Alien Gambit trap",
            },
            {"move": "d2d4", "category": "best"},
        ],
    )
    assert [item["move"] for item in alien_guided] == ["e2e4", "d2d4"]


def test_promotion_badges_render_on_board_widget_and_overlay_without_clipping() -> None:
    app = QApplication.instance() or QApplication([])

    def render_widget(suggestions: list[dict[str, object]]) -> QImage:
        board = ChessBoardWidget()
        board.resize(400, 400)
        board.set_position("4k3/P7/8/8/8/8/8/4K3")
        board.set_move_suggestions(suggestions)
        img = QImage(400, 400, QImage.Format.Format_ARGB32)
        img.fill(0)
        board.render(img)
        app.processEvents()
        return img

    plain_board_img = render_widget([{"move": "a7a8", "category": "best"}])
    queen_board_img = render_widget([{"move": "a7a8q", "category": "best"}])
    dual_board_img = render_widget(
        [
            {"move": "a7a8q", "category": "best"},
            {"move": "a7a8n", "category": "good"},
        ]
    )
    assert plain_board_img != queen_board_img
    assert queen_board_img != dual_board_img

    def render_overlay(suggestions: list[dict[str, object]]) -> QImage:
        overlay = BoardOverlayWindow()
        overlay.set_show_eval_bar(False)
        overlay.set_board_geometry(QRect(100, 100, 400, 400))
        overlay.set_move_suggestions(suggestions)
        img = QImage(overlay.size(), QImage.Format.Format_ARGB32)
        img.fill(0)
        overlay.render(img)
        app.processEvents()
        overlay.close()
        overlay.deleteLater()
        return img

    plain_overlay_img = render_overlay([{"move": "a7a8", "category": "best"}])
    dual_overlay_img = render_overlay(
        [
            {"move": "a7a8q", "category": "best"},
            {"move": "a7a8n", "category": "good"},
        ]
    )
    assert plain_overlay_img != dual_overlay_img

    # Verify gold (=Q, slot 0 top-left) and emerald-teal (=N, slot 1 bottom-left) pixels inside a8 (0..50, 0..50).
    found_gold = False
    found_teal = False
    for y in range(2, 49):
        for x in range(2, 26):
            c = dual_overlay_img.pixelColor(x, y)
            if c.alpha() > 180 and c.red() >= 220 and c.green() >= 185 and c.blue() <= 115:
                found_gold = True
            if c.alpha() > 180 and c.red() <= 95 and c.green() >= 165 and c.blue() >= 130:
                found_teal = True
    assert found_gold is True
    assert found_teal is True

    # Corner square a8 badges must stay strictly inside BoardOverlayWindow edges (no perimeter clipping).
    w = dual_overlay_img.width()
    h = dual_overlay_img.height()
    for x in range(w):
        assert dual_overlay_img.pixelColor(x, 0).alpha() == 0
        assert dual_overlay_img.pixelColor(x, h - 1).alpha() == 0
    for y in range(h):
        assert dual_overlay_img.pixelColor(0, y).alpha() == 0
        assert dual_overlay_img.pixelColor(w - 1, y).alpha() == 0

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
            self.elo_calls: list[tuple[int | None, bool]] = []
            self.sync_calls: list[object] = []
            self.demo_calls: list[bool] = []

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def set_analysis_elo(self, elo, *, reanalyze=True) -> None:
            self.elo_calls.append((elo, reanalyze))

        def sync_game(self, exclude_region=None) -> None:
            self.sync_calls.append(exclude_region)

        def set_demo_recording_mode(self, enabled: bool) -> None:
            self.demo_calls.append(enabled)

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
        assert not hasattr(window, "orientation_combo")
        assert window.overlay_checkbox.isChecked() is True
        assert window.eval_bar_checkbox.isChecked() is True
        assert window.eval_bar.isHidden() is False
        assert window.play_tab.eval_bar.isHidden() is False
        assert window.white_opening_combo.currentData() == ""
        assert window.black_opening_combo.currentData() == ""
        assert window.white_opening_combo.count() >= 20
        assert window.black_opening_combo.count() >= 20
        assert window.arrow_opacity_slider.value() == 90

        assert window.realtime_elo_slider.value() == 3200
        assert window.realtime_elo_label.text() == "Tối đa"

        window.realtime_elo_slider.setValue(1650)
        assert window.realtime_elo_label.text() == "1650"
        assert (1650, True) in window._worker.elo_calls

        window.realtime_elo_slider.setValue(3200)
        assert window.realtime_elo_label.text() == "Tối đa"
        assert (None, True) in window._worker.elo_calls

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
            "orientation_combo",
        ):
            assert not hasattr(window, legacy_attr)

        # demo_record_checkbox is present, unchecked by default; without Live VIP, no free 0x11 stealth is granted.
        assert window.demo_record_checkbox.isChecked() is False
        assert window._overlay is not None
        assert window._overlay._exclude_from_capture is False
        assert window._worker.demo_calls[-1] is True

        # Toggling demo_record_checkbox without active Live VIP keeps 0x11 disabled (WDA_NONE) and PrintWindow active.
        window.demo_record_checkbox.setChecked(True)
        assert window._worker.demo_calls[-1] is True
        assert window._overlay._exclude_from_capture is False

        window.demo_record_checkbox.setChecked(False)
        assert window._worker.demo_calls[-1] is True
        assert window._overlay._exclude_from_capture is False

        # When Live mode is active (force_for_test=True), 0x11 is unconditionally enforced even if demo_record_checkbox is checked.
        assert window._stealth_controller.set_live_mode(True, force_for_test=True) is True
        assert window._overlay._exclude_from_capture is True
        assert window._worker.demo_calls[-1] is False

        window.demo_record_checkbox.setChecked(True)
        assert window._overlay._exclude_from_capture is True
        assert window._worker.demo_calls[-1] is False

        window.demo_record_checkbox.setChecked(False)
        assert window._overlay._exclude_from_capture is True
        assert window._worker.demo_calls[-1] is False

        window._stealth_controller.set_live_mode(False)
        assert window._overlay._exclude_from_capture is False
        assert window._worker.demo_calls[-1] is True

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

        minimized_calls: list[bool] = []
        monkeypatch.setattr(window, "showMinimized", lambda: minimized_calls.append(True))
        window.sync_button.click()
        assert minimized_calls == [True]
        assert window._worker.sync_calls == [None]
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()

def test_default_and_restored_window_keeps_sync_button_visible(tmp_path, monkeypatch) -> None:
    from PySide6.QtCore import QPoint, QSettings
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "vis.ini"), QSettings.Format.IniFormat),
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

        def set_analysis_elo(self, *_args, **_kwargs) -> None:
            pass

        def sync_game(self, exclude_region=None) -> None:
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

    from PySide6.QtCore import QRect

    # Exercise a short logical work area even on large CI displays.
    available = QRect(0, 0, 1280, 680)
    max_h = max(520, available.height() - 20)

    class CompactScreen:
        def availableGeometry(self) -> QRect:
            return available

    class CompactDisplay:
        @staticmethod
        def primaryScreen() -> CompactScreen:
            return CompactScreen()

    monkeypatch.setattr(desktop_main, "QGuiApplication", CompactDisplay)

    def assert_window_fits(window: desktop_main.DesktopMainWindow) -> None:
        window.show()
        app.processEvents()
        assert window.width() >= 380
        assert 520 <= window.height() <= max_h

        viewport = window.tabs.widget(0).viewport()
        button = window.sync_button
        bottom = button.mapTo(viewport, QPoint(0, button.height())).y()
        assert bottom <= viewport.height(), (
            f"sync_button bottom ({bottom}) exceeds viewport height ({viewport.height()})"
        )

    window = desktop_main.DesktopMainWindow(auto_check_updates=False)
    try:
        assert_window_fits(window)
        # Save a compact geometry that should be grown within the work area.
        window.resize(533, 522)
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()

    restored = desktop_main.DesktopMainWindow(auto_check_updates=False)
    try:
        assert_window_fits(restored)
        assert restored.height() == max_h
    finally:
        restored.close()
        restored.deleteLater()
        app.processEvents()

def test_sync_game_minimizes_and_always_restores_window(tmp_path, monkeypatch) -> None:
    from PySide6.QtCore import QSettings
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "ui2.ini"), QSettings.Format.IniFormat),
    )

    class StubWorker:
        def __init__(self, _config) -> None:
            from app.desktop.worker import DesktopWorkerSignals
            self.signals = DesktopWorkerSignals()
            self.sync_calls: list[object] = []

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def set_analysis_elo(self, *_args, **_kwargs) -> None:
            pass

        def sync_game(self, exclude_region=None) -> None:
            self.sync_calls.append(exclude_region)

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
        monkeypatch.setattr(window, "isVisible", lambda: True)
        minimize_calls: list[bool] = []
        monkeypatch.setattr(window, "showMinimized", lambda: minimize_calls.append(True))
        normal_calls: list[bool] = []
        monkeypatch.setattr(window, "showNormal", lambda: normal_calls.append(True))
        raise_calls: list[bool] = []
        monkeypatch.setattr(window, "raise_", lambda: raise_calls.append(True))

        window.sync_button.click()

        assert minimize_calls == [True]
        assert window._minimized_for_sync is True
        assert window._sync_dispatch_timer.isActive()
        assert window._sync_restore_timer.isActive()

        window._region_detected(100, 100, 400, 400)

        assert normal_calls == [True]
        assert raise_calls.count(True) >= 1
        assert window._minimized_for_sync is False
        assert not window._sync_restore_timer.isActive()

        # A second restore trigger must not call showNormal/raise_ again.
        window._recognition_ready({"status": "resynced", "confidence": 0.92})
        assert normal_calls == [True]

        # Simulate another sync cycle, this time resolved via the watchdog timer.
        window.sync_button.click()
        assert window._sync_restore_timer.isActive()
        window._restore_from_sync_minimize()
        assert normal_calls == [True, True]
        assert window._minimized_for_sync is False

        # And via _show_error when no board is ever found.
        window.sync_button.click()
        assert window._minimized_for_sync is True
        window._show_error("Không tìm thấy bàn cờ")
        assert normal_calls == [True, True, True]
        assert window._minimized_for_sync is False
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_close_hides_to_system_tray_keeps_worker_alive_and_quit_exits_cleanly(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module
    from app.desktop.worker import DesktopWorkerSignals
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    app = QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        str(tmp_path),
    )

    worker_instances: list[object] = []

    class StubWorker:
        def __init__(self, _config) -> None:
            self.signals = DesktopWorkerSignals()
            self.closed = False
            self.sync_calls: list[object] = []
            worker_instances.append(self)

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_analysis_elo(self, *_args, **_kwargs) -> None:
            pass

        def set_demo_recording_mode(self, *_args, **_kwargs) -> None:
            pass

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def sync_game(self, exclude_region=None) -> None:
            self.sync_calls.append(exclude_region)

        def pause_capture(self) -> None:
            pass

        def start_capture(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()
            self.closed = False

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(desktop_main, "DesktopAnalyzerWorker", StubWorker)
    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    monkeypatch.setattr(QSystemTrayIcon, "showMessage", lambda self, *a, **kw: None)

    quit_calls: list[bool] = []
    monkeypatch.setattr(app, "quit", lambda: quit_calls.append(True))

    window = desktop_main.DesktopMainWindow(
        auto_check_updates=False,
        enable_tray=True,
    )
    try:
        window.show()
        app.processEvents()
        assert window.close_to_tray_checkbox.isChecked() is True
        assert window._tray_icon is not None
        assert len(worker_instances) == 1
        stub_worker = worker_instances[0]

        # Closing the window hides it to the system tray instead of stopping the worker.
        window.close()
        app.processEvents()
        assert window.isHidden() is True
        assert window._hidden_to_tray is True
        assert stub_worker.closed is False

        # Triggering sync while hidden in tray keeps it hidden and passes exclude_region=None.
        window._sync_game()
        assert stub_worker.sync_calls == [None]
        assert window.isHidden() is True

        # Left-clicking the tray icon restores the window.
        window._on_tray_activated(QSystemTrayIcon.ActivationReason.Trigger)
        app.processEvents()
        assert window._hidden_to_tray is False
        assert window.isHidden() is False

        # Choosing "Thoát hẳn" shuts down background workers and quits the application.
        window.quit_application()
        app.processEvents()
        assert stub_worker.closed is True
        assert window._tray_icon is None
        assert quit_calls == [True]
    finally:
        window.shutdown_for_quit()
        window.deleteLater()
        app.processEvents()


def test_close_to_tray_hides_overlay_pauses_capture_blocks_late_signals_and_resumes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module
    from app.desktop.worker import DesktopWorkerSignals
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QSystemTrayIcon

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "tray_overlay.ini"), QSettings.Format.IniFormat),
    )

    class StubWorker:
        def __init__(self, _config) -> None:
            self.signals = DesktopWorkerSignals()
            self.closed = False
            self.pause_calls = 0
            self.start_calls = 0
            self.sync_calls: list[object] = []

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_analysis_elo(self, *_args, **_kwargs) -> None:
            pass

        def set_demo_recording_mode(self, *_args, **_kwargs) -> None:
            pass

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def sync_game(self, exclude_region=None) -> None:
            self.sync_calls.append(exclude_region)

        def pause_capture(self) -> None:
            self.pause_calls += 1

        def start_capture(self) -> None:
            self.start_calls += 1

        def close(self) -> None:
            self.closed = True

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()
            self.closed = False

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(desktop_main, "DesktopAnalyzerWorker", StubWorker)
    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    monkeypatch.setattr(QSystemTrayIcon, "showMessage", lambda self, *a, **kw: None)

    window = desktop_main.DesktopMainWindow(
        auto_check_updates=False,
        enable_tray=True,
    )
    try:
        window.show()
        app.processEvents()
        stub_worker: StubWorker = window._worker  # type: ignore[assignment]

        # Simulate active live tracking with visible overlay arrows + eval bar.
        window._calibrated = True
        window._region_detected(120, 140, 480, 480)
        window._running_changed(True)
        window._analysis_ready(
            {
                "fen": window._position["fen"],
                "evaluation": {"type": "cp", "value": 120},
                "suggestions": [
                    {"move": "e2e4", "category": "best"},
                    {"move": "d2d4", "category": "good"},
                ],
            }
        )
        app.processEvents()
        assert window._overlay is not None
        assert window._overlay.isVisible() is True

        # Same-FEN reconciliation frame preserves arrows without wiping them.
        window._state_changed(dict(window._position))
        assert [s["move"] for s in window._latest_suggestions] == ["e2e4", "d2d4"]
        assert window._overlay.isVisible() is True

        # Clicking X (close()) hides to tray, vanishes overlay immediately, pauses capture, keeps worker open.
        window.close()
        app.processEvents()
        assert window._hidden_to_tray is True
        assert window.isHidden() is True
        assert not window._overlay.isVisible()
        assert stub_worker.pause_calls == 1
        assert window._running is False
        assert stub_worker.closed is False
        assert window._latest_evaluation is None

        # A late queued _analysis_ready signal from worker MUST NOT re-show BoardOverlayWindow while hidden.
        window._analysis_ready(
            {
                "fen": window._position["fen"],
                "evaluation": {"type": "cp", "value": 95},
                "suggestions": [{"move": "e2e4", "category": "best"}],
            }
        )
        app.processEvents()
        assert not window._overlay.isVisible()

        # Restoring from tray resumes capture and restores overlay sync.
        window._restore_from_tray()
        app.processEvents()
        assert window._hidden_to_tray is False
        assert window.isHidden() is False
        assert stub_worker.start_calls == 1
        assert window._running is True
        assert window._overlay.isVisible() is True
    finally:
        window.shutdown_for_quit()
        window.deleteLater()
        app.processEvents()


def test_vip_gates_mid_session_expiry_tray_silence_and_shutdown(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module
    import app.desktop.stealth_live as stealth_mod
    from app.desktop.worker import DesktopWorkerSignals
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QSystemTrayIcon

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "vip_sec.ini"), QSettings.Format.IniFormat),
    )

    class StubWorker:
        def __init__(self, _config) -> None:
            self.signals = DesktopWorkerSignals()

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_analysis_elo(self, *_args, **_kwargs) -> None:
            pass

        def set_demo_recording_mode(self, *_args, **_kwargs) -> None:
            pass

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def pause_capture(self) -> None:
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
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    monkeypatch.setattr(QSystemTrayIcon, "isVisible", lambda self: True)

    balloon_calls: list[str] = []
    monkeypatch.setattr(
        QSystemTrayIcon,
        "showMessage",
        lambda self, title, *_a, **_kw: balloon_calls.append(str(title)),
    )

    overlay_default = BoardOverlayWindow()
    assert overlay_default._exclude_from_capture is False
    overlay_default.deleteLater()

    window = desktop_main.DesktopMainWindow(
        auto_check_updates=False,
        enable_tray=True,
    )
    try:
        active_tiers: set[str] = set()
        vip_shutdown_calls: list[bool] = []
        monkeypatch.setattr(
            window._vip_manager,
            "is_tier_active",
            lambda tier: tier in active_tiers,
        )
        setattr(window._vip_manager, "shutdown", lambda: vip_shutdown_calls.append(True))

        paywall_calls: list[str] = []
        monkeypatch.setattr(
            window,
            "_open_vip_paywall",
            lambda tier, **_kw: paywall_calls.append(tier),
        )

        # Direct set_live_mode(True) without VIP refuses activation.
        assert window._stealth_controller.set_live_mode(True) is False
        assert window._stealth_controller.is_live_active is False

        # Direct _start_clean_video_recording() and _prompt_and_enable_stealth_live() gate on VIP.
        window._start_clean_video_recording()
        window._prompt_and_enable_stealth_live()
        assert paywall_calls == ["video", "live"]

        # Simulate hotkey conflict (both Alt+Q and Ctrl+Shift+H fail) when enabling Live with VIP.
        active_tiers.update({"video", "live"})
        window._settings.setValue("live/skip_guide", True)
        if stealth_mod._user32 is not None:
            monkeypatch.setattr(stealth_mod._user32, "RegisterHotKey", lambda *_a: 0)
        window._prompt_and_enable_stealth_live()
        assert window._stealth_controller.is_live_active is True
        assert window._stealth_controller.hotkey_registered is False
        assert "Cảnh báo: Phím tắt Alt+Q và Ctrl+Shift+H" in window.status_label.text()

        # Hiding to tray while Live is active must NOT emit an explorer.exe tray balloon.
        window._hide_to_tray()
        assert balloon_calls == []

        # Mid-session VIP expiry revokes Live Mode and stops active Video Recording.
        stop_timeouts: list[float | None] = []

        class DummyRecorder:
            def __init__(self) -> None:
                self.is_recording = True
                self.elapsed_seconds = 5

            def stop(self, timeout: float | None = None):
                stop_timeouts.append(timeout)
                self.is_recording = False
                return Path("clean.mp4")

        window._video_recorder = DummyRecorder()  # type: ignore[assignment]
        active_tiers.clear()
        window._enforce_active_vip_leases()
        assert window._stealth_controller.is_live_active is False
        assert window._video_recorder.is_recording is False
        assert window._overlay is not None
        assert window._overlay._exclude_from_capture is False
        assert "Gói VIP Livestream tàng hình đã hết hạn" in window.status_label.text()

        # Shutdown waits with timeout=15.0 if recording and calls _vip_manager.shutdown().
        window._video_recorder.is_recording = True
        window.shutdown_for_quit()
        assert not window._vip_expiry_timer.isActive()
        assert 15.0 in stop_timeouts
        assert vip_shutdown_calls == [True]
    finally:
        window.shutdown_for_quit()
        window.deleteLater()
        app.processEvents()


def test_snapshot_play_worker_blocks_recognize_image_during_pvp(monkeypatch) -> None:
    import numpy as np
    from app.config import settings
    from app.desktop.fair_play import FairPlayVerdict
    import app.desktop.play_tab as play_tab_module
    from app.desktop.play_tab import SnapshotPlayWorker, _get_virtual_screen_bounds

    class BlockingGuard:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, int, int, bool]] = []
            self.closed = False

        def check_region(
            self, left: int, top: int, width: int, height: int, *, force: bool = False
        ) -> FairPlayVerdict:
            self.calls.append((left, top, width, height, force))
            return FairPlayVerdict(blocked=True, reason="FAIR-PLAY BLOCKED PVP")

        def close(self) -> None:
            self.closed = True

    expected_virtual_bounds = _get_virtual_screen_bounds()
    assert expected_virtual_bounds[2] > 0 and expected_virtual_bounds[3] > 0

    guard = BlockingGuard()
    worker = SnapshotPlayWorker(settings, fair_play_guard=guard)  # type: ignore[arg-type]
    errors: list[str] = []
    fp_blocked: list[str] = []
    snapshots: list[dict] = []
    worker.signals.error.connect(errors.append)
    worker.signals.fair_play_blocked.connect(fp_blocked.append)
    worker.signals.snapshot_ready.connect(snapshots.append)
    try:
        dummy_img = np.zeros((240, 240, 3), dtype=np.uint8)
        worker.recognize_image(dummy_img, preferred_orientation="white")
        import time

        deadline = time.monotonic() + 2.0
        while not errors and time.monotonic() < deadline:
            time.sleep(0.02)
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
        assert guard.calls == [(*expected_virtual_bounds, True)]
        assert errors == ["FAIR-PLAY BLOCKED PVP"]
        assert fp_blocked == ["FAIR-PLAY BLOCKED PVP"]
        assert snapshots == []

        # Verify negative-origin multi-monitor 4K virtual screen bounds via GetSystemMetrics.
        fake_metrics = {
            76: -1920,
            77: -240,
            78: 5760,
            79: 2160,
        }

        class FakeUser32:
            @staticmethod
            def GetSystemMetrics(index: int) -> int:
                return fake_metrics[index]

        monkeypatch.setattr(play_tab_module, "sys", type("S", (), {"platform": "win32"})())
        monkeypatch.setattr(play_tab_module, "_user32", FakeUser32())
        errors.clear()
        worker.recognize_image(dummy_img, preferred_orientation="white")
        deadline = time.monotonic() + 2.0
        while not errors and time.monotonic() < deadline:
            time.sleep(0.02)
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
        assert guard.calls[-1] == (-1920, -240, 5760, 2160, True)
    finally:
        worker.close()
        assert guard.closed is True


def test_live_and_recording_shield_never_downgraded_by_demo_checkbox_and_settings_no_shadow(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import app.desktop.main as desktop_main
    import app.desktop.play_tab as play_tab_module
    from app.desktop.worker import DesktopWorkerSignals
    from PySide6.QtCore import QSettings, Qt

    app = QApplication.instance() or QApplication([])
    ini_path = tmp_path / "stealth_round2.ini"
    seed = QSettings(str(ini_path), QSettings.Format.IniFormat)
    seed.setValue("display/demo_recording_mode", True)
    seed.sync()

    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(ini_path), QSettings.Format.IniFormat),
    )

    class StubWorker:
        def __init__(self, _config) -> None:
            self.signals = DesktopWorkerSignals()
            self.demo_calls: list[bool] = []

        def set_analysis_time(self, *_args, **_kwargs) -> None:
            pass

        def set_analysis_elo(self, *_args, **_kwargs) -> None:
            pass

        def set_demo_recording_mode(self, enabled: bool) -> None:
            self.demo_calls.append(bool(enabled))

        def set_region(self, *_args, **_kwargs) -> None:
            pass

        def reset_game(self, *_args, **_kwargs) -> None:
            pass

        def pause_capture(self) -> None:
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

    window = desktop_main.DesktopMainWindow(auto_check_updates=False)
    try:
        # [LOW-03]: _settings_dialog pre-applies NoDropShadowWindowHint at creation.
        assert window._settings_dialog is not None
        assert bool(
            window._settings_dialog.windowFlags()
            & Qt.WindowType.NoDropShadowWindowHint
        )

        # Persisted demo_record_checkbox == True loaded BEFORE Live Mode is enabled.
        assert window.demo_record_checkbox.isChecked() is True
        assert window._overlay is not None
        assert window._overlay._exclude_from_capture is False

        # [HIGH-02]: Enabling Live Mode while demo_record_checkbox is already True MUST enforce 0x11 (True).
        assert window._stealth_controller.set_live_mode(True, force_for_test=True) is True
        assert window._overlay._exclude_from_capture is True
        assert window._stealth_controller._compute_widget_exclusion(window._overlay) is True

        # Toggling demo_record_checkbox False -> True DURING active Live Mode MUST keep 0x11 (True).
        window.demo_record_checkbox.setChecked(False)
        assert window._overlay._exclude_from_capture is True
        window.demo_record_checkbox.setChecked(True)
        assert window._overlay._exclude_from_capture is True
        window._stealth_controller.set_legacy_demo_expose_overlay(True)
        assert window._overlay._exclude_from_capture is True

        # Disabling Live Mode drops 0x11 back to WDA_NONE (False).
        window._stealth_controller.set_live_mode(False)
        assert window._overlay._exclude_from_capture is False

        # Clean Video Recording shield also keeps 0x11 (True) regardless of demo_record_checkbox.
        window._stealth_controller.set_recording_shield(True)
        window._sync_capture_and_overlay_shield()
        assert window._overlay._exclude_from_capture is True
        window.demo_record_checkbox.setChecked(True)
        assert window._overlay._exclude_from_capture is True

        window._stealth_controller.set_recording_shield(False)
        window._sync_capture_and_overlay_shield()
        assert window._overlay._exclude_from_capture is False
    finally:
        window.shutdown_for_quit()
        window.deleteLater()
        app.processEvents()
