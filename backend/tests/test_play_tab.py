from __future__ import annotations

import time
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

import app.desktop.main as desktop_main
import app.desktop.play_tab as play_tab_module
from app.config import settings
from app.desktop.play_tab import SnapshotGameSession, SnapshotPlayWorker
from app.desktop.widgets import ChessBoardWidget
from app.desktop.worker import ScreenRegion
from app.vision import TemplateRecognizer


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def wait_until(predicate, timeout: float = 4.0) -> None:
    app = QCoreApplication.instance()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out while waiting for snapshot play worker")


def test_snapshot_game_session_moves_promotion_undo_toggle_and_reset() -> None:
    session = SnapshotGameSession("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    session.orientation = "white"
    session.play_mode = "ai_1700"
    session.ai_play_enabled = False

    assert session.select_or_move("a7") == ("selected", None)
    empty_targets, capture_targets = session.legal_targets_for(chess.A7)
    assert empty_targets == {"a8"}
    assert capture_targets == set()

    assert session.select_or_move("a8") == ("needs_promotion", None)
    status, move = session.select_or_move("a8", promotion=chess.QUEEN)
    assert status == "moved"
    assert move is not None and move.uci() == "a7a8q"
    assert session.last_move_uci == "a7a8q"
    assert session.checked_king_square() == "e8"
    # In vs-AI mode ("ai_1700"), engine automatically takes its turn even if ai_play_enabled is False.
    assert session.is_ai_turn() is True

    session.play_mode = "ai_both"
    session.ai_play_enabled = False
    assert session.is_ai_turn() is False
    session.ai_play_enabled = True
    assert session.is_ai_turn() is True

    # Step backward and forward through move history.
    assert session.can_step_previous() is True
    assert session.can_step_next() is False
    popped = session.step_previous()
    assert popped is not None and popped.uci() == "a7a8q"
    assert session.board.fen() == "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    assert session.can_step_next() is True

    replayed = session.step_next()
    assert replayed is not None and replayed.uci() == "a7a8q"
    assert session.last_move_uci == "a7a8q"
    assert session.can_step_next() is False

    # Branching from an earlier move clears redo history.
    session.step_previous()
    assert session.can_step_next() is True
    session.select_or_move("e1")
    session.select_or_move("d1")
    assert session.can_step_next() is False

    assert session.undo(1) == 1
    assert session.board.fen() == "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    assert session.last_move_uci is None

    session.select_or_move("e1")
    session.select_or_move("d1")
    assert session.board.turn == chess.BLACK
    new_fen = session.toggle_turn()
    assert new_fen.split()[1] == "w"

    with pytest.raises(ValueError, match="chiếu"):
        SnapshotGameSession("4k3/4Q3/8/8/8/8/8/4K3 b - - 0 1").toggle_turn()

    session.reset_to_snapshot()
    assert session.board.fen() == "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    assert session.selected_square is None
    assert session.can_step_previous() is False
    assert session.can_step_next() is False


def test_interactive_board_widget_emits_square_clicks_both_orientations() -> None:
    app = QApplication.instance() or QApplication([])
    widget = ChessBoardWidget()
    widget.set_interactive(True)
    widget.resize(400, 400)
    widget.set_interactive(True)
    clicked: list[str] = []
    widget.square_clicked.connect(clicked.append)

    def click_at(x: float, y: float) -> None:
        event = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(x, y),
            QPointF(x, y),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        widget.mousePressEvent(event)
        app.processEvents()

    widget.set_orientation("white")
    click_at(25.0, 25.0)    # top-left in white view -> a8
    click_at(375.0, 375.0)  # bottom-right in white view -> h1

    widget.set_orientation("black")
    click_at(25.0, 25.0)    # top-left in black view -> h1
    click_at(375.0, 375.0)  # bottom-right in black view -> a8

    assert clicked == ["a8", "h1", "h1", "a8"]


def test_snapshot_play_worker_auto_captures_masks_window_and_recognizes_midgame(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    midgame = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and midgame is not None

    calibration_path = tmp_path / "calibration.npz"
    TemplateRecognizer(calibration_path).calibrate(start, chess.STARTING_FEN, "white")

    board_640 = cv2.resize(midgame, (640, 640), interpolation=cv2.INTER_AREA)
    canvas = np.full((1200, 1920, 3), 24, dtype=np.uint8)
    canvas[180 : 180 + 640, 100 : 100 + 640] = board_640
    # Put another sharp board inside the excluded ChessAI window rectangle.
    canvas[200 : 200 + 400, 1250 : 1250 + 400] = cv2.resize(
        start, (400, 400), interpolation=cv2.INTER_AREA
    )
    monitor = {"left": 0, "top": 0, "width": 1920, "height": 1200}

    class NoopEngine:
        def __init__(self, _config) -> None:
            pass

        def stop_active_analysis(self) -> None:
            pass

        def close_sync(self) -> None:
            pass

    monkeypatch.setattr(play_tab_module, "StockfishService", NoopEngine)
    monkeypatch.setattr(
        SnapshotPlayWorker,
        "_grab_monitors",
        staticmethod(lambda _capturer: [(monitor, canvas.copy())]),
    )
    config = settings.model_copy(update={"calibration_path": calibration_path})
    worker = SnapshotPlayWorker(config)
    snapshots: list[dict] = []
    worker.signals.snapshot_ready.connect(snapshots.append)

    try:
        worker.capture_auto(
            preferred_orientation="white",
            exclude_region=ScreenRegion(1200, 180, 450, 700),
        )
        wait_until(lambda: bool(snapshots))

        snap = snapshots[0]
        assert snap["board_fen"] == "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
        assert snap["turn"] == "white"
        assert snap["last_move"] == "d7d5"
    finally:
        worker.close()
        app.processEvents()


def test_snapshot_play_worker_ai_move_and_hint_pass_elo_and_validate_fen(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    calls: list[dict] = []

    class RecordingEngine:
        def __init__(self, _config) -> None:
            pass

        def analyze_sync(self, fen: str, **kwargs) -> dict:
            calls.append({"fen": fen, **kwargs})
            return {
                "fen": fen,
                "best_move": "e7e5",
                "suggestions": [{"move": "e7e5", "category": "best"}],
            }

        def stop_active_analysis(self) -> None:
            pass

        def close_sync(self) -> None:
            pass

    monkeypatch.setattr(play_tab_module, "StockfishService", RecordingEngine)
    config = settings.model_copy(update={"calibration_path": tmp_path / "calibration.npz"})
    worker = SnapshotPlayWorker(config)
    ai_moves: list[tuple[str, str]] = []
    hints: list[dict] = []
    worker.signals.ai_move_ready.connect(lambda f, m: ai_moves.append((f, m)))
    worker.signals.hint_ready.connect(hints.append)

    board = chess.Board()
    board.push_uci("e2e4")
    fen = board.fen()
    try:
        worker.request_ai_move(fen, elo=1700, movetime_ms=250)
        wait_until(lambda: bool(ai_moves))
        assert ai_moves[0] == (fen, "e7e5")
        assert calls[0]["elo"] == 1700
        assert calls[0]["multipv"] == 1

        worker.request_hint(fen, movetime_ms=300, multipv=3)
        wait_until(lambda: bool(hints))
        assert hints[0]["fen"] == fen
        assert calls[1]["elo"] is None
        assert calls[1]["multipv"] == 3
    finally:
        worker.close()
        app.processEvents()


def test_desktop_main_window_provides_live_and_play_tabs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat),
    )

    class StubLiveWorker:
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

    monkeypatch.setattr(desktop_main, "DesktopAnalyzerWorker", StubLiveWorker)
    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)

    window = desktop_main.DesktopMainWindow()
    try:
        assert window.tabs.count() == 3
        assert window.tabs.tabText(0) == "🔴 Trực tiếp"
        assert "Chơi" in window.tabs.tabText(1)
        assert "Học" in window.tabs.tabText(2)
        assert hasattr(window, "sync_button")
        assert hasattr(window, "play_tab")
        assert window.play_tab.capture_button.text() == "📷 Chụp bàn cờ"
        assert window.play_tab.upload_button.text() == "📁 Tải ảnh lên"
        assert not hasattr(window.play_tab, "snip_button")
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_snapshot_play_tab_auto_hints_when_ai_off_and_ai_play_with_prev_next(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    hint_requests: list[str] = []
    ai_requests: list[tuple[str, int | None]] = []

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()

        def request_hint(self, fen: str, **_kwargs) -> None:
            hint_requests.append(fen)

        def request_ai_move(self, fen: str, *, elo: int | None = None, **_kwargs) -> None:
            ai_requests.append((fen, elo))

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    config = settings.model_copy(update={"calibration_path": tmp_path / "calibration.npz"})
    tab = play_tab_module.SnapshotPlayTab(config)
    try:
        # In default vs-AI mode ("ai_1700"), middle button is disabled and AI auto-moves on its turn.
        assert tab.ai_play_button.isEnabled() is False
        assert tab.ai_play_button.isChecked() is False

        # Snapshot arrival on player's turn in vs-AI mode waits for player move (no auto-hint).
        tab._worker.signals.snapshot_ready.emit(
            {
                "fen": chess.STARTING_FEN,
                "board_fen": chess.Board().board_fen(),
                "orientation": "white",
                "last_move": None,
                "confidence": 0.99,
                "turn": "white",
            }
        )
        app.processEvents()
        assert ai_requests == []

        # Manual move automatically triggers Black's AI reply in vs-AI mode.
        tab._on_square_clicked("e2")
        tab._on_square_clicked("e4")
        after_e4_fen = tab.session.board.fen()
        assert tab.prev_button.isEnabled() is True
        assert ai_requests[-1] == (after_e4_fen, 1700)

        tab._worker.signals.ai_move_ready.emit(after_e4_fen, "e7e5")
        app.processEvents()
        after_e5_fen = tab.session.board.fen()
        assert tab.session.last_move_uci == "e7e5"

        # Stepping back and forward replays move history; at latest ply › lets AI play if clicked.
        tab.prev_button.click()
        app.processEvents()
        assert tab.session.board.fen() == after_e4_fen
        tab.next_button.click()
        app.processEvents()
        assert tab.session.board.fen() == after_e5_fen

        # Switching to ai_both enables the middle button; when paused, hints are requested.
        hint_count_before = len(hint_requests)
        tab.mode_combo.setCurrentIndex(tab.mode_combo.findData("ai_both"))
        app.processEvents()
        assert tab.ai_play_button.isEnabled() is True
        assert tab.ai_play_button.isChecked() is False
        assert len(hint_requests) == hint_count_before + 1
        assert hint_requests[-1] == after_e5_fen
    finally:
        tab.close_worker()
        tab.close()
        tab.deleteLater()
        app.processEvents()


def test_chess_board_widget_drag_drop_and_right_click() -> None:
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    from app.desktop.widgets import ChessBoardWidget

    app = QApplication.instance() or QApplication([])
    widget = ChessBoardWidget()
    widget.set_interactive(True)
    widget.resize(400, 400)
    widget.set_position(chess.Board().board_fen())
    widget.set_orientation("white")

    dropped: list[tuple[str, str]] = []
    right_clicks: list[bool] = []
    widget.move_dropped.connect(lambda src, dst: dropped.append((src, dst)))
    widget.right_clicked.connect(lambda: right_clicks.append(True))

    cell = min(widget.width(), widget.height()) / 8.0
    e2_center = QPointF(4.5 * cell, 6.5 * cell)
    e4_center = QPointF(4.5 * cell, 4.5 * cell)

    try:
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            e2_center,
            e2_center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            e4_center,
            e4_center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            e4_center,
            e4_center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        widget.mousePressEvent(press)
        widget.mouseMoveEvent(move)
        widget.mouseReleaseEvent(release)
        assert dropped == [("e2", "e4")]

        r_press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            e4_center,
            e4_center,
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        widget.mousePressEvent(r_press)
        assert right_clicks == [True]
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()


def test_snapshot_play_tab_premove_queue_cancel_and_auto_execute(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    ai_requests: list[tuple[str, int]] = []

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()

        def request_ai_move(self, fen: str, *, elo: int, movetime_ms: int = 350) -> None:
            del movetime_ms
            ai_requests.append((fen, elo))

        def request_hint(self, *_args, **_kwargs) -> None:
            pass

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    config = settings.model_copy(update={"calibration_path": tmp_path / "calibration.npz"})
    tab = play_tab_module.SnapshotPlayTab(config)
    try:
        # White plays e2e4 in default vs-AI mode; Black (AI) automatically starts thinking.
        tab._on_move_dropped("e2", "e4")
        after_e4_fen = tab.session.board.fen()
        assert ai_requests[-1][0] == after_e4_fen

        # White queues premove d2d4 while AI is thinking, then cancels with right-click.
        tab._on_move_dropped("d2", "d4")
        assert tab.session.queued_premove == ("d2", "d4", None)
        assert tab.board._queued_premove == ("d2", "d4")

        tab.board.right_clicked.emit()
        app.processEvents()
        assert tab.session.queued_premove is None
        assert tab.board._queued_premove is None

        # Queue premove g1f3; when AI replies e7e5, premove executes automatically and triggers next AI turn.
        tab._on_move_dropped("g1", "f3")
        assert tab.session.queued_premove == ("g1", "f3", None)
        tab._worker.signals.ai_move_ready.emit(after_e4_fen, "e7e5")
        app.processEvents()

        assert tab.session.queued_premove is None
        assert tab.session.last_move_uci == "g1f3"
        assert tab.session.board.piece_at(chess.F3) == chess.Piece(chess.KNIGHT, chess.WHITE)
        assert len(ai_requests) == 2
    finally:
        tab.close_worker()
        tab.close()
        tab.deleteLater()
        app.processEvents()


def test_play_tab_expand_panel_arrow_navigation_and_ai_both_step_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from app.desktop.pieces import get_piece_renderer

    app = QApplication.instance() or QApplication([])
    for key in ("K", "Q", "R", "B", "N", "P", "k", "q", "r", "b", "n", "p"):
        renderer = get_piece_renderer(key)
        assert renderer is not None and renderer.isValid()

    ai_requests: list[tuple[str, int]] = []

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()

        def request_ai_move(self, fen: str, *, elo: int, movetime_ms: int = 350) -> None:
            del movetime_ms
            ai_requests.append((fen, elo))

        def request_hint(self, *_args, **_kwargs) -> None:
            pass

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    config = settings.model_copy(update={"calibration_path": tmp_path / "calibration.npz"})
    tab = play_tab_module.SnapshotPlayTab(config)
    try:
        # Arrow buttons and collapsible more_panel
        assert tab.first_button.text() == "|‹"
        assert tab.prev_button.text() == "‹"
        assert tab.ai_play_button.text() == "▶"
        assert tab.next_button.text() == "›"
        assert tab.last_button.text() == "›|"
        assert tab.more_panel.isHidden() is True

        tab.expand_button.click()
        app.processEvents()
        assert tab.more_panel.isHidden() is False
        tab.expand_button.click()
        app.processEvents()
        assert tab.more_panel.isHidden() is True

        # Switch to ai_both: Start (▶ -> ⏸) triggers 1s autoplay, Stop (⏸ -> ▶) stops and allows arrows.
        ai_both_index = tab.mode_combo.findData("ai_both")
        tab.mode_combo.setCurrentIndex(ai_both_index)
        assert tab._autoplay_timer.interval() == 1000
        tab.ai_play_button.setChecked(True)
        app.processEvents()
        assert tab.ai_play_button.text() == "⏸"
        assert len(ai_requests) == 1

        start_fen = tab.session.board.fen()
        tab._worker.signals.ai_move_ready.emit(start_fen, "e2e4")
        app.processEvents()
        assert tab.session.last_move_uci == "e2e4"
        assert tab._autoplay_timer.isActive() is True

        # Stop autoplay and use arrows normally.
        tab.ai_play_button.setChecked(False)
        app.processEvents()
        assert tab.ai_play_button.text() == "▶"
        assert tab._autoplay_timer.isActive() is False

        tab.first_button.click()
        app.processEvents()
        assert tab.session.board.fen() == chess.STARTING_FEN
        tab.last_button.click()
        app.processEvents()
        assert tab.session.last_move_uci == "e2e4"

        # EvalBar updates from eval_ready signal in Tab 2
        assert hasattr(tab, "eval_bar")
        tab._worker.signals.eval_ready.emit(tab.session.board.fen(), {"type": "cp", "value": 180})
        app.processEvents()
        assert tab.eval_bar._evaluation == {"type": "cp", "value": 180}
    finally:
        tab.close_worker()
        tab.close()
        tab.deleteLater()
        app.processEvents()


def test_openings_and_move_sound_classification() -> None:
    from app.desktop.openings import apply_opening_preference, preferred_opening_move
    from app.desktop.sounds import classify_move_sound

    assert preferred_opening_move(chess.STARTING_FEN, "") is None
    assert preferred_opening_move(chess.STARTING_FEN, "london") == "d2d4"

    reordered = apply_opening_preference(
        chess.STARTING_FEN,
        [{"move": "e2e4", "category": "best"}, {"move": "d2d4", "category": "good"}],
        "london",
    )
    assert reordered[0]["move"] == "d2d4"
    assert reordered[0]["category"] == "best"

    b1 = chess.Board()
    m1 = chess.Move.from_uci("e2e4")
    b2 = b1.copy()
    b2.push(m1)
    assert classify_move_sound(b1, m1, b2) == "move"

    b_cap = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    m_cap = chess.Move.from_uci("e4d5")
    b_cap_after = b_cap.copy()
    b_cap_after.push(m_cap)
    assert classify_move_sound(b_cap, m_cap, b_cap_after) == "capture"

    b_chk = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
    m_chk = chess.Move.from_uci("e2e7")
    b_chk_after = b_chk.copy()
    b_chk_after.push(m_chk)
    assert classify_move_sound(b_chk, m_chk, b_chk_after) == "check"

    b_mate = chess.Board("4k3/8/4K3/8/8/8/4Q3/8 w - - 0 1")
    m_mate = chess.Move.from_uci("e2e7")
    b_mate_after = b_mate.copy()
    b_mate_after.push(m_mate)
    assert classify_move_sound(b_mate, m_mate, b_mate_after) == "game_end"


def test_snapshot_play_worker_drops_stale_burst_generations_and_tab_caches_deeper_hints(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import threading

    app = QApplication.instance() or QApplication([])
    started_first = threading.Event()
    release_first = threading.Event()
    analyzed_calls: list[int] = []

    class BurstEngine:
        def __init__(self, _config) -> None:
            pass

        def analyze_sync(self, fen: str, **kwargs) -> dict:
            call_idx = len(analyzed_calls)
            analyzed_calls.append(int(kwargs["movetime_ms"]))
            if call_idx == 0:
                started_first.set()
                release_first.wait(timeout=2.0)
            return {
                "fen": fen,
                "depth": 18,
                "best_move": "e2e4",
                "suggestions": [
                    {"move": "e2e4", "category": "best"},
                    {"move": "d2d4", "category": "good"},
                ],
            }

        def stop_active_analysis(self) -> None:
            pass

        def close_sync(self) -> None:
            release_first.set()

    monkeypatch.setattr(play_tab_module, "StockfishService", BurstEngine)
    config = settings.model_copy(update={"calibration_path": tmp_path / "calibration.npz"})
    worker = SnapshotPlayWorker(config)
    emitted_hints: list[dict] = []
    worker.signals.hint_ready.connect(emitted_hints.append)
    try:
        worker.request_hint(chess.STARTING_FEN, movetime_ms=101, multipv=4)
        assert started_first.wait(timeout=2.0)
        # Queue a burst of 5 follow-up hint requests while search #0 is still running.
        for ms in (102, 103, 104, 105, 800):
            worker.request_hint(chess.STARTING_FEN, movetime_ms=ms, multipv=4)
        release_first.set()
        wait_until(lambda: len(emitted_hints) >= 1)
        time.sleep(0.05)
        app.processEvents()
        # Only the newest generation (movetime_ms=800) is allowed to emit.
        assert len(emitted_hints) == 1
        assert analyzed_calls[-1] == 800
    finally:
        worker.close()
        app.processEvents()

    hint_calls: list[dict] = []

    class StubPlayWorker:
        def __init__(self, _config) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()

        def request_hint(self, fen: str, **kwargs) -> None:
            hint_calls.append({"fen": fen, **kwargs})

        def request_ai_move(self, *_args, **_kwargs) -> None:
            pass

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubPlayWorker)
    tab = play_tab_module.SnapshotPlayTab(config)
    try:
        tab.mode_combo.setCurrentIndex(tab.mode_combo.findData("ai_both"))
        app.processEvents()
        assert hint_calls[-1]["movetime_ms"] == 800

        fen = tab.session.board.fen()
        tab._hint_ready(
            {
                "fen": fen,
                "depth": 18,
                "suggestions": [
                    {"move": "e2e4", "category": "best"},
                    {"move": "d2d4", "category": "good"},
                ],
            }
        )
        assert tab.board._candidate_moves == ["e2e4", "d2d4"]

        # Shallower re-analysis for the same FEN is ignored.
        tab._hint_ready(
            {
                "fen": fen,
                "depth": 12,
                "suggestions": [
                    {"move": "c2c4", "category": "best"},
                    {"move": "g1f3", "category": "good"},
                ],
            }
        )
        assert tab.board._candidate_moves == ["e2e4", "d2d4"]

        # Refreshing the board without changing FEN preserves cached hint arrows.
        tab._refresh_board()
        assert tab.board._candidate_moves == ["e2e4", "d2d4"]
    finally:
        tab.close_worker()
        tab.close()
        tab.deleteLater()
        app.processEvents()
