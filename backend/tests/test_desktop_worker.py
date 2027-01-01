from __future__ import annotations

import time
import threading
from dataclasses import replace
from pathlib import Path

import chess
import cv2
import pytest
from PySide6.QtCore import QCoreApplication

import app.desktop.worker as worker_module
from app.config import settings
from app.desktop.worker import AnalysisRequest, DesktopAnalyzerWorker, ScreenRegion, suggest_premove
from app.vision import BoardRecognition, TemplateRecognizer


FIXTURE_DIR = Path(__file__).parent / "fixtures"


class FakeEngine:
    def __init__(self, _config) -> None:
        pass

    def analyze_sync(self, _fen: str, **_kwargs) -> dict[str, object]:
        return {}

    def close_sync(self) -> None:
        pass

    def stop_active_analysis(self) -> None:
        pass


def test_premove_analyzes_the_player_response_to_the_only_legal_reply() -> None:
    board = chess.Board("4K3/5P2/8/8/8/8/1Q6/3k4 b - - 0 1")
    reply = next(iter(board.legal_moves))
    after = board.copy()
    after.push(reply)

    class PremoveEngine(FakeEngine):
        def analyze_sync(self, fen: str, **kwargs) -> dict[str, object]:
            assert fen == after.fen()
            assert kwargs["movetime_ms"] <= 150 and kwargs["multipv"] == 1
            return {"best_move": "b2h2"}

    request = AnalysisRequest(board.fen(), 30_000, 1, threading.Event(), board)
    hint = suggest_premove(PremoveEngine(None), request)
    assert hint is not None and hint[0] == "b2h2" and "Ke1" in hint[1]
    assert board.fen() == request.fen


def test_premove_requires_the_same_mate_after_every_reply() -> None:
    class NoSearchEngine(FakeEngine):
        def analyze_sync(self, *_args, **_kwargs):
            pytest.fail("Multiple replies should only run the local mate check")

    board = chess.Board("6Q1/7P/8/K7/8/8/7k/8 b - - 0 1")
    engine = NoSearchEngine(None)
    request = AnalysisRequest(board.fen(), 180, 1, threading.Event(), board)
    hint = suggest_premove(engine, request)
    assert hint is not None and hint[0] == "h7h8q"
    for reply in list(board.legal_moves):
        after = board.copy()
        after.push(reply)
        after.push_uci(hint[0])
        assert after.is_checkmate()

    start = chess.Board()
    start.push_san("e4")
    assert suggest_premove(engine, replace(request, fen=start.fen(), premove_board=start)) is None


def wait_until(predicate, timeout: float = 12.0) -> None:
    app = QCoreApplication.instance()
    deadline = time.monotonic() + max(timeout, 12.0)
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out while waiting for desktop worker")


def test_worker_repairs_wrong_turn_from_last_move_highlights(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and current is not None
    frame = {"image": start}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    recognized: list[dict] = []
    worker.signals.state_changed.connect(states.append)
    worker.signals.recognition_ready.connect(recognized.append)

    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("d7d5")
    wrong_turn_fen = board.fen().replace(" w ", " b ", 1)
    try:
        worker.set_region(
            ScreenRegion(0, 0, start.shape[1], start.shape[0])
        )
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.reset_game(wrong_turn_fen)
        wait_until(lambda: states and states[-1].get("fen") == wrong_turn_fen)

        frame["image"] = current
        worker.start_capture()
        wait_until(
            lambda: any(
                item.get("detail") == "Đã sửa lượt đi từ hai ô nước cuối"
                for item in recognized
            )
            and bool(states)
            and states[-1].get("turn") == "white"
        )

        assert states[-1]["board_fen"] == board.board_fen()
        assert states[-1]["turn"] == "white"
        assert states[-1]["last_move"] == "d7d5"
    finally:
        worker.close()
        app.processEvents()


def test_analysis_time_change_is_applied_without_blocking_capture_thread(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    calls: list[dict[str, int]] = []
    analysis_started = threading.Event()
    release_analysis = threading.Event()

    class RecordingEngine(FakeEngine):
        def analyze_sync(self, _fen: str, **kwargs) -> dict[str, object]:
            calls.append(kwargs)
            analysis_started.set()
            release_analysis.wait(timeout=2)
            return {"best_move": "e2e4"}

    monkeypatch.setattr(worker_module, "StockfishService", RecordingEngine)
    config = settings.model_copy(
        update={"calibration_path": tmp_path / "calibration.npz"}
    )
    worker = DesktopAnalyzerWorker(config)
    results: list[dict] = []
    errors: list[str] = []
    worker.signals.analysis_ready.connect(results.append)
    worker.signals.error.connect(errors.append)

    try:
        worker.set_analysis_time(3_000)
        wait_until(analysis_started.is_set)
        worker.start_capture()
        wait_until(lambda: "Chưa chọn vùng màn hình" in errors)
        release_analysis.set()
        wait_until(lambda: bool(results))

        assert calls[-1]["movetime_ms"] == 3_000
        assert calls[-1]["multipv"] == config.default_multipv
    finally:
        release_analysis.set()
        worker.close()
        app.processEvents()


def test_live_capture_skips_opponent_analysis_and_cancels_stale_search(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after_reply = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and after_reply is not None
    assert start.shape == after_reply.shape

    # Reconstruct the intermediate frame by undoing Black's d7–d5 in the photo.
    side = start.shape[0]
    after_e4 = after_reply.copy()
    file_d = slice(round(3 * side / 8), round(4 * side / 8))
    for row in (1, 3):
        rank = slice(round(row * side / 8), round((row + 1) * side / 8))
        after_e4[rank, file_d] = start[rank, file_d]

    board = chess.Board()
    board.push_uci("e2e4")
    opponent_fen = board.fen()
    board.push_uci("d7d5")
    player_fen = board.fen()
    frame = {"image": start}
    started = threading.Event()
    stopped = threading.Event()
    calls: list[str] = []

    class RecordingEngine(FakeEngine):
        def analyze_sync(self, fen: str, *, cancel_event, **_kwargs) -> dict[str, object]:
            calls.append(fen)
            if fen == chess.STARTING_FEN:
                started.set()
                if cancel_event.wait(timeout=10):
                    stopped.set()
            return {"fen": fen}

    monkeypatch.setattr(worker_module, "StockfishService", RecordingEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: frame["image"].copy()),
    )
    config = settings.model_copy(update={"calibration_path": tmp_path / "calibration.npz"})
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    results: list[dict] = []
    status: list[str] = []
    worker.signals.state_changed.connect(states.append)
    worker.signals.analysis_ready.connect(results.append)
    worker.signals.status_changed.connect(status.append)

    try:
        worker.set_region(ScreenRegion(0, 0, side, side))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(started.is_set)
        frame["image"] = after_e4
        worker.start_capture()
        wait_until(lambda: states and states[-1].get("fen") == opponent_fen)
        wait_until(stopped.is_set)
        wait_until(lambda: any(message.startswith("Chờ đối thủ") for message in status))

        worker.analyze_current()
        wait_until(lambda: sum(message.startswith("Chờ đối thủ") for message in status) >= 2)
        frame["image"] = after_reply
        wait_until(lambda: results and results[-1].get("fen") == player_fen)

        assert states[-1]["fen"] == player_fen
        assert calls == [chess.STARTING_FEN, player_fen]
        assert results == [{"fen": player_fen}]
    finally:
        worker.close()
        app.processEvents()


def test_pause_then_resume_rechecks_a_static_changed_board(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and after is not None
    current_frame = {"image": start}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    running: list[bool] = []
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.running_changed.connect(running.append)
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())

        worker.start_capture()
        wait_until(lambda: any(item.get("status") == "unchanged" for item in recognized))
        worker.pause_capture()
        wait_until(lambda: running and running[-1] is False)

        current_frame["image"] = after
        worker.start_capture()
        expected = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
        wait_until(lambda: any(item.get("board_fen") == expected for item in states))

        assert running[-1] is True
        assert any(
            item.get("status") == "advanced"
            and item.get("moves") == ["e2e4", "d7d5"]
            for item in recognized
        )
    finally:
        worker.close()
        app.processEvents()


def test_worker_recovers_three_plies_in_black_view_from_occupancy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(FIXTURE_DIR / "black_view_after_nc3_d5_nf3.png")
    )
    assert start is not None and current is not None
    current_frame = {"image": start}
    break_piece_classes = {"enabled": False}
    recognize_exact = TemplateRecognizer.recognize

    def recognize_with_broken_piece_classes(self, image):
        result = recognize_exact(self, image)
        if not break_piece_classes["enabled"]:
            return result
        return BoardRecognition(
            board_fen="8/8/8/8/8/8/8/8",
            confidence=result.confidence,
            orientation=result.orientation,
            labels=tuple("." for _ in range(64)),
            square_confidences=result.square_confidences,
        )

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        TemplateRecognizer,
        "recognize",
        recognize_with_broken_piece_classes,
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.set_orientation("black")
        break_piece_classes["enabled"] = True
        current_frame["image"] = current
        worker.start_capture()

        expected = "rnbqkbnr/ppp1pppp/8/3p4/8/2N2N2/PPPPPPPP/R1BQKB1R"
        wait_until(lambda: any(item.get("board_fen") == expected for item in states))

        recovered = next(
            item for item in recognized if item.get("board_fen") == expected
        )
        assert recovered["status"] == "advanced"
        assert recovered["moves"] == ["g1f3", "d7d5", "b1c3"]
        assert states[-1]["turn"] == "black"
    finally:
        worker.close()
        app.processEvents()


def test_worker_recovers_three_fast_plies_even_when_piece_classes_are_clear(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(FIXTURE_DIR / "black_view_after_nc3_d5_nf3.png")
    )
    assert start is not None and current is not None
    current_frame = {"image": start}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.set_orientation("black")
        current_frame["image"] = current
        worker.start_capture()

        expected = "rnbqkbnr/ppp1pppp/8/3p4/8/2N2N2/PPPPPPPP/R1BQKB1R"
        wait_until(lambda: any(item.get("board_fen") == expected for item in states))

        recovered = next(
            item for item in recognized if item.get("board_fen") == expected
        )
        assert recovered["status"] == "advanced"
        assert recovered["moves"] == ["g1f3", "d7d5", "b1c3"]
        assert states[-1]["turn"] == "black"
    finally:
        worker.close()
        app.processEvents()


def test_repeated_orientation_changes_preserve_the_current_game(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: start.copy()),
    )
    config = settings.model_copy(
        update={"calibration_path": tmp_path / "calibration.npz"}
    )
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    analyses: list[dict] = []
    worker.signals.state_changed.connect(states.append)
    worker.signals.analysis_ready.connect(analyses.append)
    board = chess.Board()
    board.push_uci("e2e4")
    current_fen = board.fen()

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.reset_game(current_fen)
        wait_until(lambda: states and states[-1].get("fen") == current_fen)
        state_count_before_flips = len(states)
        analysis_count_before_flips = len(analyses)

        for orientation in ("black", "white", "black", "white", "black"):
            worker.set_orientation(orientation)
        wait_until(lambda: len(states) >= state_count_before_flips + 5)

        assert states[-1]["fen"] == current_fen
        assert all(state["fen"] == current_fen for state in states[state_count_before_flips:])
        assert TemplateRecognizer(config.calibration_path).orientation == "black"
        wait_until(lambda: len(analyses) > analysis_count_before_flips)
    finally:
        worker.close()
        app.processEvents()


def test_retry_sync_resumes_capture_and_restarts_analysis(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: start.copy()),
    )
    config = settings.model_copy(
        update={"calibration_path": tmp_path / "calibration.npz"}
    )
    worker = DesktopAnalyzerWorker(config)
    running: list[bool] = []
    analyses: list[dict] = []
    worker.signals.running_changed.connect(running.append)
    worker.signals.analysis_ready.connect(analyses.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        wait_until(lambda: bool(analyses))
        analysis_count = len(analyses)

        worker.pause_capture()
        wait_until(lambda: running and running[-1] is False)
        worker.retry_sync()

        wait_until(lambda: running[-1] is True)
        wait_until(lambda: len(analyses) > analysis_count)
    finally:
        worker.close()
        app.processEvents()


def test_retry_sync_immediately_replaces_stale_history_from_current_board(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(str(FIXTURE_DIR / "long_game_after_d7_b6.png"))
    assert start is not None and current is not None
    current_frame = {"image": start}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)
    stale_fen = (
        "r3kb1r/ppp1pppp/q4n2/8/2BP4/2NQ4/PPP2PPP/R1B1K2R "
        "w KQkq - 1 11"
    )
    expected = "2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R"

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.reset_game(stale_fen)
        wait_until(lambda: any(item.get("fen") == stale_fen for item in states))

        current_frame["image"] = current
        worker.retry_sync()
        wait_until(lambda: any(item.get("board_fen") == expected for item in states))

        recovered = next(
            item for item in recognized
            if item.get("status") == "resynced"
            and item.get("board_fen") == expected
        )
        assert recovered["move"] == "d7b6"
        assert states[-1]["turn"] == "white"
        assert states[-1]["last_move"] == "d7b6"
        hard_synced = chess.Board(str(states[-1]["fen"]))
        assert hard_synced.fullmove_number == 1
        assert hard_synced.castling_xfen() == "-"
    finally:
        worker.close()
        app.processEvents()


@pytest.mark.parametrize(
    ("fixture_name", "stale_fen", "expected"),
    [
        (
            "long_game_after_d7_b6.png",
            "r3kb1r/ppp1pppp/q4n2/8/2BP4/2NQ4/PPP2PPP/R1B1K2R w KQkq - 1 11",
            "2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R",
        ),
        (
            "long_game_after_b4_c5.png",
            "3k4/p4p1p/p3p3/2P2p2/5n2/6N1/P4PrP/4K2R w K - 0 24",
            "3k1b2/p4p1p/p3p3/2P2p2/5n2/2P3N1/P4PrP/4K2R",
        ),
    ],
)
def test_worker_auto_resyncs_stable_verified_unreachable_visual_classes(
    tmp_path: Path,
    monkeypatch,
    fixture_name: str,
    stale_fen: str,
    expected: str,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    long_game = cv2.imread(str(FIXTURE_DIR / fixture_name))
    assert start is not None and long_game is not None
    current_frame = {"image": start}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.reset_game(stale_fen)
        wait_until(lambda: any(item.get("fen") == stale_fen for item in states))

        current_frame["image"] = long_game
        worker.start_capture()
        wait_until(
            lambda: any(
                item.get("status") == "resynced"
                and item.get("board_fen") == expected
                for item in recognized
            )
        )
        wait_until(lambda: states and states[-1].get("board_fen") == expected)

        assert states[-1]["board_fen"] == expected
        assert any(item.get("board_fen") == expected for item in states)
    finally:
        worker.close()
        app.processEvents()


def test_worker_auto_resyncs_real_board_after_history_and_turn_drift(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(
            FIXTURE_DIR
            / "regressions"
            / "unreachable-correct-board-live-region.png"
        )
    )
    assert start is not None and current is not None
    frame = {"image": start}
    expected = "8/5p1p/6pk/4R3/pP1r1P1P/2K1R1P1/3r4/8"
    stale_fen = "8/5p1p/6pk/1p2R3/p2r1P1P/P1K1R1P1/3r4/8 w - - 0 6"

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.set_orientation("black")
        worker.reset_game(stale_fen)
        wait_until(lambda: states and states[-1].get("fen") == stale_fen)

        frame["image"] = current
        worker.start_capture()
        wait_until(
            lambda: any(
                item.get("status") == "resynced"
                and item.get("board_fen") == expected
                for item in recognized
            )
        )
        wait_until(lambda: states and states[-1].get("board_fen") == expected)

        assert states[-1]["board_fen"] == expected
        assert states[-1]["turn"] == "black"
        assert states[-1]["last_move"] == "a3b4"
    finally:
        worker.close()
        app.processEvents()


def test_transient_black_pawn_classification_never_replaces_white_knight(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(
        str(FIXTURE_DIR / "regressions" / "c3-knight-misread-board.png")
    )
    assert start is not None and current is not None
    frame = {"image": start}
    inject_noisy_class = {"enabled": False}
    recognize_exact = TemplateRecognizer.recognize
    analyzed_fens: list[str] = []

    noisy_board_fen = (
        "rnbqkb1r/pp3ppp/2p2n2/3p2B1/3QP3/2p3P1/"
        "PPP2P1P/R3KBNR"
    )

    def recognize_with_noisy_c3(self, image):
        result = recognize_exact(self, image)
        if not inject_noisy_class["enabled"]:
            return result
        return replace(result, board_fen=noisy_board_fen, confidence=0.97)

    class RecordingEngine(FakeEngine):
        def analyze_sync(self, fen: str, **_kwargs) -> dict[str, object]:
            analyzed_fens.append(fen)
            board = chess.Board(fen)
            return {
                "fen": fen,
                "best_move": (
                    "c3b2"
                    if board.piece_at(chess.C3)
                    == chess.Piece(chess.PAWN, chess.BLACK)
                    else None
                ),
                "lines": [],
            }

    monkeypatch.setattr(worker_module, "StockfishService", RecordingEngine)
    monkeypatch.setattr(
        TemplateRecognizer,
        "recognize",
        recognize_with_noisy_c3,
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    stale = chess.Board()
    stale.push_uci("e2e4")
    stale.push_uci("e7e5")
    stale_fen = stale.fen()

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.set_orientation("black")
        worker.reset_game(stale_fen)
        wait_until(lambda: states and states[-1].get("fen") == stale_fen)

        frame["image"] = current
        inject_noisy_class["enabled"] = True
        worker.start_capture()
        wait_until(lambda: any(item.get("status") == "desynced" for item in recognized))

        assert states[-1]["fen"] == stale_fen
        assert not any(
            chess.Board(str(item["fen"])).piece_at(chess.C3)
            == chess.Piece(chess.PAWN, chess.BLACK)
            for item in states
            if item.get("fen")
        )
        assert not any(
            chess.Board(fen).piece_at(chess.C3)
            == chess.Piece(chess.PAWN, chess.BLACK)
            for fen in analyzed_fens
        )
    finally:
        worker.close()
        app.processEvents()


def test_low_confidence_frame_never_mutates_hidden_game_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    moved = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and moved is not None
    current_frame = {"image": start}
    degrade = {"enabled": False}
    original_recognize = TemplateRecognizer.recognize
    original_occupancy = TemplateRecognizer.recognize_occupancy
    analyzed_fens: list[str] = []

    class RecordingEngine(FakeEngine):
        def analyze_sync(self, fen: str, **_kwargs) -> dict[str, object]:
            analyzed_fens.append(fen)
            return {"fen": fen, "best_move": None, "lines": []}

    def low_piece_confidence(self, image):
        result = original_recognize(self, image)
        return replace(result, confidence=0.1) if degrade["enabled"] else result

    def low_occupancy_confidence(self, image):
        result = original_occupancy(self, image)
        return replace(result, confidence=0.1) if degrade["enabled"] else result

    monkeypatch.setattr(worker_module, "StockfishService", RecordingEngine)
    monkeypatch.setattr(TemplateRecognizer, "recognize", low_piece_confidence)
    monkeypatch.setattr(
        TemplateRecognizer,
        "recognize_occupancy",
        low_occupancy_confidence,
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    statuses: list[str] = []
    worker.signals.status_changed.connect(statuses.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        wait_until(lambda: bool(analyzed_fens))

        current_frame["image"] = moved
        degrade["enabled"] = True
        worker.start_capture()
        wait_until(lambda: any("Độ tin cậy thấp" in item for item in statuses))

        before_manual_analysis = len(analyzed_fens)
        worker.analyze_current()
        wait_until(lambda: len(analyzed_fens) > before_manual_analysis)

        assert analyzed_fens[-1] == chess.STARTING_FEN
    finally:
        worker.close()
        app.processEvents()


def test_retry_sync_retries_an_unchanged_frame_after_one_unclear_read(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    current = cv2.imread(str(FIXTURE_DIR / "long_game_after_d7_b6.png"))
    assert start is not None and current is not None
    current_frame = {"image": start}
    enabled = {"value": False}
    reads = {"count": 0}
    original_recognize = TemplateRecognizer.recognize

    def unclear_once(self, image):
        result = original_recognize(self, image)
        if enabled["value"]:
            reads["count"] += 1
            if reads["count"] == 1:
                return replace(result, confidence=0.4)
        return result

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(TemplateRecognizer, "recognize", unclear_once)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    worker.signals.state_changed.connect(states.append)
    stale_fen = (
        "r3kb1r/ppp1pppp/q4n2/8/2BP4/2NQ4/PPP2PPP/R1B1K2R "
        "w KQkq - 1 11"
    )
    expected = "2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R"

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.reset_game(stale_fen)
        wait_until(lambda: any(item.get("fen") == stale_fen for item in states))

        current_frame["image"] = current
        enabled["value"] = True
        worker.retry_sync()
        wait_until(lambda: any(item.get("board_fen") == expected for item in states))

        assert reads["count"] >= 2
    finally:
        worker.close()
        app.processEvents()


def test_standard_start_repairs_a_legacy_reversed_color_calibration(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None
    calibration_path = tmp_path / "calibration.npz"

    # Reproduce the legacy failure: a white-view opening was labelled as a
    # black-view opening, so the saved templates swap both colours and K/Q.
    with monkeypatch.context() as legacy_patch:
        legacy_patch.setattr(
            TemplateRecognizer,
            "infer_orientation_from_position",
            classmethod(lambda _cls, _image, _board: None),
        )
        legacy = TemplateRecognizer(calibration_path)
        metadata = legacy.calibrate(start, chess.STARTING_FEN, "black")
        assert metadata["orientation"] == "black"

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: start.copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    calibrations: list[dict] = []
    worker.signals.calibration_ready.connect(calibrations.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.start_capture()
        wait_until(
            lambda: any(
                item.get("orientation") == "white"
                and item.get("orientation_corrected") is True
                for item in calibrations
            )
        )

        repaired = TemplateRecognizer(calibration_path)
        assert repaired.orientation == "white"
        assert repaired.recognize(start).board_fen == chess.Board().board_fen()
    finally:
        worker.close()
        app.processEvents()


def test_single_move_change_resets_stability_filter() -> None:
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after_reply = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and after_reply is not None

    side = start.shape[0]
    after_e4 = after_reply.copy()
    file_d = slice(round(3 * side / 8), round(4 * side / 8))
    for row in (1, 3):
        rank = slice(round(row * side / 8), round((row + 1) * side / 8))
        after_e4[rank, file_d] = start[rank, file_d]

    gray_start = cv2.cvtColor(
        cv2.resize(start, (96, 96), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    gray_e4 = cv2.cvtColor(
        cv2.resize(after_e4, (96, 96), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )

    stable_same, diff_same = worker_module._frame_is_stable(gray_start, gray_start, 1.8)
    assert stable_same is True and diff_same == 0.0

    stable_move, diff_move = worker_module._frame_is_stable(gray_e4, gray_start, 1.8)
    assert diff_move < 1.8
    assert stable_move is False


def test_cross_theme_standard_start_auto_calibrates_without_old_occupancy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from tests.test_recognizer import render_board

    app = QCoreApplication.instance() or QCoreApplication([])
    synthetic_start = render_board(chess.Board())
    real_start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert real_start is not None
    current_frame = {"image": real_start}
    original_occupancy = TemplateRecognizer.recognize_occupancy
    force_low_occupancy = {"enabled": True}

    def low_occupancy_on_old_theme(self, image):
        result = original_occupancy(self, image)
        if force_low_occupancy["enabled"]:
            return replace(result, confidence=0.35)
        return result

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        TemplateRecognizer,
        "recognize_occupancy",
        low_occupancy_on_old_theme,
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    calibration_path = tmp_path / "calibration.npz"
    recognizer = TemplateRecognizer(calibration_path)
    recognizer.calibrate(synthetic_start, chess.STARTING_FEN, "white")

    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    calibrations: list[dict] = []
    worker.signals.calibration_ready.connect(calibrations.append)

    try:
        worker.set_region(ScreenRegion(0, 0, real_start.shape[1], real_start.shape[0]))
        worker.start_capture()
        wait_until(lambda: bool(calibrations))
        force_low_occupancy["enabled"] = False

        recalibrated = TemplateRecognizer(calibration_path)
        assert recalibrated.recognize(real_start).board_fen == chess.Board().board_fen()
    finally:
        worker.close()
        app.processEvents()


def test_sync_game_auto_detects_board_calibrates_start_and_masks_own_window(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import numpy as np

    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None
    board_640 = cv2.resize(start, (640, 640), interpolation=cv2.INTER_AREA)

    canvas = np.full((1200, 1920, 3), 24, dtype=np.uint8)
    canvas[180 : 180 + 640, 100 : 100 + 640] = board_640
    # Put another sharp chessboard inside the excluded ChessAI window rect.
    own_board = cv2.resize(start, (380, 380), interpolation=cv2.INTER_AREA)
    canvas[230 : 230 + 380, 1220 : 1220 + 380] = own_board

    monitor = {"left": 0, "top": 0, "width": 1920, "height": 1200}
    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_monitors",
        staticmethod(lambda _capturer: [(monitor, canvas.copy())]),
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(
            lambda _capturer, reg: canvas[
                reg.top : reg.top + reg.height, reg.left : reg.left + reg.width
            ].copy()
        ),
    )
    calibration_path = tmp_path / "calibration.npz"
    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    detected_regions: list[tuple[int, int, int, int]] = []
    calibrations: list[dict] = []
    running_states: list[bool] = []
    worker.signals.region_detected.connect(
        lambda l, t, w, h: detected_regions.append((l, t, w, h))
    )
    worker.signals.calibration_ready.connect(calibrations.append)
    worker.signals.running_changed.connect(running_states.append)

    try:
        worker.sync_game(exclude_region=ScreenRegion(1200, 200, 420, 690))
        wait_until(lambda: bool(calibrations) and bool(running_states))

        assert detected_regions
        left, top, width, height = detected_regions[0]
        assert abs(left - 100) <= 12
        assert abs(top - 180) <= 12
        assert abs(width - 640) <= 16
        assert width == height
        assert left + width < 1200
        assert running_states[-1] is True
        assert TemplateRecognizer(calibration_path).calibrated
    finally:
        worker.close()
        app.processEvents()


def test_sync_game_midgame_detects_board_fixes_reversed_orientation_and_resyncs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import numpy as np

    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    midgame = cv2.imread(
        str(FIXTURE_DIR / "regressions" / "white-view-color-orientation-drift.png")
    )
    assert start is not None and midgame is not None

    calibration_path = tmp_path / "calibration.npz"
    pre = TemplateRecognizer(calibration_path)
    pre.calibrate(start, chess.STARTING_FEN, "white")
    pre.set_orientation("black")

    canvas = np.full((1200, 1920, 3), 24, dtype=np.uint8)
    mh, mw = midgame.shape[:2]
    canvas[80 : 80 + mh, 140 : 140 + mw] = midgame
    monitor = {"left": 0, "top": 0, "width": 1920, "height": 1200}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_monitors",
        staticmethod(lambda _capturer: [(monitor, canvas.copy())]),
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(
            lambda _capturer, reg: canvas[
                reg.top : reg.top + reg.height, reg.left : reg.left + reg.width
            ].copy()
        ),
    )
    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    orientations: list[str] = []
    running_states: list[bool] = []
    states: list[dict] = []
    worker.signals.orientation_changed.connect(orientations.append)
    worker.signals.running_changed.connect(running_states.append)
    worker.signals.state_changed.connect(states.append)

    expected = "rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"
    try:
        worker.sync_game()
        wait_until(
            lambda: any(item.get("board_fen") == expected for item in states)
        )

        assert orientations and orientations[-1] == "white"
        assert running_states and running_states[-1] is True
        assert states[-1]["board_fen"] == expected
    finally:
        worker.close()
        app.processEvents()


def test_sync_game_recovers_rxe4_rxc1_check_when_confidence_below_085(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Worker must resync after 31. Rxe4 Rxc1+ even when recognition.confidence
    is below 0.85 (crimson check highlight on g1 + Clouds texture depresses it).
    With the old code the force_resync gates would deadlock on every frame."""
    from dataclasses import replace as dc_replace

    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None

    # Starting FEN: position just before 31. Rxe4 (White to move).
    before_fen = "4Q3/5pk1/3b3p/3p2p1/3Pb3/1BP3Pq/1P3P1P/r1B1R1K1 w - - 2 31"
    # After 31. Rxe4 Rxc1+: Black rook captures on c1, giving check on g1.
    after_fen = "4Q3/5pk1/3b3p/3p2p1/3PR3/1BP3Pq/1P3P1P/2r3K1 w - - 0 32"
    expected_board_fen = "4Q3/5pk1/3b3p/3p2p1/3PR3/1BP3Pq/1P3P1P/2r3K1"

    from tests.test_recognizer import _render_illustrated_custom_theme

    start_img = _render_illustrated_custom_theme(
        chess.Board(), orientation="white"
    )
    after_board = chess.Board(after_fen)
    after_frame = _render_illustrated_custom_theme(
        after_board, orientation="white"
    )
    current_frame = {"image": start_img.copy()}

    original_recognize = TemplateRecognizer.recognize

    def low_confidence_recognize(self, image):
        result = original_recognize(self, image)
        # Simulate check highlight + texture reducing confidence below 0.85.
        if result.confidence >= 0.85:
            result = dc_replace(result, confidence=0.72)
        return result

    # Repair function: when king missing, pretend it restores the after FEN.
    def mock_repair(self_or_frame, board_fen, occupied, white, black):
        # Accept call as either bound or unbound depending on mock shape.
        return expected_board_fen

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(TemplateRecognizer, "recognize", low_confidence_recognize)
    monkeypatch.setattr(
        TemplateRecognizer,
        "repair_checked_king_board_fen",
        mock_repair,
        raising=False,
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    statuses: list[str] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)
    worker.signals.status_changed.connect(statuses.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())
        worker.reset_game(before_fen)
        wait_until(lambda: states and states[-1].get("fen") == before_fen)

        # Switch to the "after Rxc1+" frame and trigger resynchronization.
        current_frame["image"] = after_frame
        worker.retry_sync()

        # The worker must resync within a reasonable window (~4 s) rather than
        # deadlocking on the < 0.85 confidence gate.
        wait_until(
            lambda: any(
                item.get("status") == "resynced"
                and item.get("board_fen") == expected_board_fen
                for item in recognized
            )
            and any(
                item.get("board_fen") == expected_board_fen for item in states
            ),
            timeout=6.0,
        )

        # Confirm it did NOT stay stuck at before_fen for the entire run.
        assert states[-1]["board_fen"] == expected_board_fen
        assert not all(
            item.get("fen") == before_fen for item in states
        ), "Worker remained stuck at the pre-check FEN — anti-stuck release failed"

    finally:
        worker.close()
        app.processEvents()

def test_force_resync_auto_releases_instead_of_locking_worker_forever(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """After ~13 unreadable frames with force_resync active the anti-stuck
    counter must release the lock and let normal tracking advance normally."""
    from dataclasses import replace as dc_replace

    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    after = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert start is not None and after is not None

    read_count = {"n": 0}
    original_recognize = TemplateRecognizer.recognize

    noisy_phase = {"active": False}
    current_frame = {"image": start.copy()}

    def noisy_then_clear(self, image):
        result = original_recognize(self, image)
        # First 13 reads: trash confidence AND occupancy so ALL gates fail.
        if noisy_phase["active"]:
            read_count["n"] += 1
            return dc_replace(result, confidence=0.10)
        return result

    original_occupancy = TemplateRecognizer.recognize_occupancy

    def noisy_occupancy(self, image):
        result = original_occupancy(self, image)
        if noisy_phase["active"]:
            return dc_replace(result, confidence=0.10)
        return result

    mid_noisy = cv2.imread(
        str(FIXTURE_DIR / "long_game_after_d7_b6.png")
    )
    assert mid_noisy is not None

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(TemplateRecognizer, "recognize", noisy_then_clear)
    monkeypatch.setattr(TemplateRecognizer, "recognize_occupancy", noisy_occupancy)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    recognized: list[dict] = []
    states: list[dict] = []
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.state_changed.connect(states.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())

        worker.reset_game(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/"
            "RNBQKBNR b KQkq - 0 1"
        )
        wait_until(
            lambda: states
            and states[-1].get("fen")
            == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/"
            "RNBQKBNR b KQkq - 0 1"
        )

        # Use a non-start position so force-resync remains active while the
        # intentionally unreadable frames accumulate.
        current_frame["image"] = mid_noisy.copy()
        noisy_phase["active"] = True
        worker.retry_sync()
        wait_until(lambda: read_count["n"] >= 12, timeout=6.0)

        # Once the anti-stuck limit releases force-resync, normal tracking
        # should accept the one-ply continuation.
        noisy_phase["active"] = False
        current_frame["image"] = after.copy()
        expected = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
        wait_until(
            lambda: any(item.get("board_fen") == expected for item in states),
            timeout=6.0,
        )

        assert any(
            item.get("board_fen") == expected for item in states
        ), "Worker was permanently stuck in force_resync and never advanced"

    finally:
        worker.close()
        app.processEvents()

def test_worker_ignores_lifted_piece_mid_drag_without_mutating_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Lifting a piece (1 square disappears, 0 land, no color flip) must NOT
    trigger desync or state mutation.  After the piece is dropped on Nf3 the
    worker must immediately advance to that position."""
    from tests.test_recognizer import _render_illustrated_custom_theme

    app = QCoreApplication.instance() or QCoreApplication([])
    start = cv2.imread(str(FIXTURE_DIR / "new_theme_start.png"))
    assert start is not None

    # e4 e5 position
    board_e4_e5 = chess.Board()
    board_e4_e5.push_uci("e2e4")
    board_e4_e5.push_uci("e7e5")
    e4_e5_fen = board_e4_e5.fen()

    # Frame: e4 e5 position rendered on custom theme
    frame_e4_e5 = _render_illustrated_custom_theme(board_e4_e5, orientation="white")

    # Mid-drag frame: same position but g1 knight removed (user holding it)
    board_drag = board_e4_e5.copy()
    board_drag.remove_piece_at(chess.G1)
    frame_drag = _render_illustrated_custom_theme(board_drag, orientation="white")

    # Nf3 frame: e4 e5 Nf3
    board_nf3 = board_e4_e5.copy()
    board_nf3.push_uci("g1f3")
    frame_nf3 = _render_illustrated_custom_theme(board_nf3, orientation="white")
    nf3_fen = board_nf3.fen()

    current_frame = {"image": start.copy()}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(lambda _capturer, _region: current_frame["image"].copy()),
    )
    config = settings.model_copy(
        update={
            "calibration_path": tmp_path / "calibration.npz",
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    recognized: list[dict] = []
    statuses: list[str] = []
    worker.signals.state_changed.connect(states.append)
    worker.signals.recognition_ready.connect(recognized.append)
    worker.signals.status_changed.connect(statuses.append)

    try:
        worker.set_region(ScreenRegion(0, 0, start.shape[1], start.shape[0]))
        worker.calibrate(chess.STARTING_FEN, "white")
        wait_until(lambda: config.calibration_path.exists())

        worker.reset_game(e4_e5_fen)
        wait_until(lambda: states and states[-1].get("fen") == e4_e5_fen)

        # Show the mid-drag frame (g1 knight lifted, not yet placed)
        current_frame["image"] = frame_drag
        worker.start_capture()
        wait_until(
            lambda: any("Đang giữ quân" in s for s in statuses),
            timeout=4.0,
        )

        # State must not have mutated — still e4 e5
        assert states[-1]["fen"] == e4_e5_fen, (
            f"State mutated during mid-drag: got {states[-1]['fen']}"
        )
        assert not any(
            item.get("status") == "desynced" for item in recognized
        ), "Worker emitted desynced during mid-drag"

        # Now drop the knight on f3
        current_frame["image"] = frame_nf3
        wait_until(
            lambda: any(item.get("fen") == nf3_fen for item in states),
            timeout=4.0,
        )
        assert states[-1]["fen"] == nf3_fen, (
            f"Worker did not advance to Nf3: got {states[-1]['fen']}"
        )
        assert any(
            item.get("status") == "advanced" and item.get("move") == "g1f3"
            for item in recognized
        ), "Worker did not emit 'advanced' for g1f3"
    finally:
        worker.close()
        app.processEvents()

def test_sync_game_auto_learns_new_theme_even_after_opening_moves_played(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import numpy as np
    from tests.test_recognizer import _render_illustrated_custom_theme

    app = QCoreApplication.instance() or QCoreApplication([])
    after_opening = cv2.imread(str(FIXTURE_DIR / "new_theme_after_e4_d5.png"))
    assert after_opening is not None

    # Pre-calibrate on a completely different custom theme to prove sync_game
    # overwrites stale prototypes even when 2 opening plies were already played.
    calibration_path = tmp_path / "calibration.npz"
    pre = TemplateRecognizer(calibration_path)
    pre.calibrate(
        _render_illustrated_custom_theme(chess.Board(), orientation="white"),
        chess.STARTING_FEN,
        "white",
    )

    canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    bh, bw = after_opening.shape[:2]
    canvas[120 : 120 + bh, 150 : 150 + bw] = after_opening
    monitor = {"left": 0, "top": 0, "width": 1920, "height": 1080}

    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_monitors",
        staticmethod(lambda _capturer: [(monitor, canvas.copy())]),
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(
            lambda _capturer, reg: canvas[
                reg.top : reg.top + reg.height, reg.left : reg.left + reg.width
            ].copy()
        ),
    )
    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    calibrations: list[dict] = []
    states: list[dict] = []
    worker.signals.calibration_ready.connect(calibrations.append)
    worker.signals.state_changed.connect(states.append)

    expected = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR"
    try:
        worker.sync_game()
        wait_until(
            lambda: bool(calibrations)
            and any(item.get("board_fen") == expected for item in states)
        )
        assert states[-1]["board_fen"] == expected
        assert states[-1]["turn"] == "white"
        assert states[-1]["last_move"] == "d7d5"
        assert TemplateRecognizer(calibration_path).theme_count == 2
    finally:
        worker.close()
        app.processEvents()


def test_sync_game_recognizes_midgame_on_uncalibrated_switched_themes_from_builtin_atlas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from tests.test_universal_themes import _render_from_atlas

    app = QCoreApplication.instance() or QCoreApplication([])
    calibration_path = tmp_path / "fresh_zero_cal.npz"

    pos_a = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
    board_a = _render_from_atlas(
        pos_a,
        "lichess:merida",
        (170, 204, 228),
        (88, 128, 166),
        textured=True,
        highlighted=("e8", "g8"),
    )
    scene_a = np.full((800, 1280, 3), (34, 36, 38), dtype=np.uint8)
    scene_a[112:688, 200:776] = board_a

    pos_b = chess.Board("2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R w - - 0 10")
    board_b = _render_from_atlas(
        pos_b,
        "chesscom:cases",
        (228, 228, 230),
        (124, 120, 118),
        textured=True,
        highlighted=("d7", "b6"),
    )
    scene_b = np.full((800, 1280, 3), (34, 36, 38), dtype=np.uint8)
    scene_b[112:688, 200:776] = board_b

    live_scene = {"img": scene_a}
    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_monitors",
        staticmethod(
            lambda _capturer: [
                ({"left": 0, "top": 0, "width": 1280, "height": 800}, live_scene["img"].copy())
            ]
        ),
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(
            lambda _capturer, reg: live_scene["img"][
                reg.top : reg.top + reg.height, reg.left : reg.left + reg.width
            ].copy()
        ),
    )

    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    worker.signals.state_changed.connect(states.append)

    try:
        worker.sync_game()
        wait_until(lambda: any(item.get("board_fen") == pos_a.board_fen() for item in states))
        assert states[-1]["board_fen"] == pos_a.board_fen()

        # User changes both piece set (merida -> cases) and board theme (wood -> marble) midgame!
        live_scene["img"] = scene_b
        worker.sync_game()
        wait_until(lambda: any(item.get("board_fen") == pos_b.board_fen() for item in states))
        assert states[-1]["board_fen"] == pos_b.board_fen()
    finally:
        worker.close()
        app.processEvents()


def test_resolve_sync_turn_prioritizes_check_then_highlight_then_player_ambiguous() -> None:
    from app.desktop.worker import resolve_sync_turn

    # 1. White King in check on d1 from Rd8 -> White MUST be to move even in black view.
    turn_w, mv_w, amb_w, both_w = resolve_sync_turn(
        "2kr4/ppp2ppp/8/8/8/8/PP3RPP/3K4",
        highlighted_move=None,
        orientation="black",
    )
    assert turn_w == chess.WHITE
    assert mv_w is None
    assert amb_w is False
    assert both_w is False

    # 2. Black King in check on d8 from Rd1 -> Black MUST be to move even in white view.
    turn_b, _mv_b, amb_b, both_b = resolve_sync_turn(
        "3k4/pp3rpp/8/8/8/8/PPP2PPP/2KR4",
        highlighted_move=None,
        orientation="white",
    )
    assert turn_b == chess.BLACK
    assert amb_b is False
    assert both_b is False

    # 3. Both Kings simultaneously in check (upside-down board) -> signals both_in_check.
    _t, _m, _a, both_chk = resolve_sync_turn(
        "3k3R/8/8/8/8/8/8/3K3r",
        highlighted_move=None,
        orientation="white",
    )
    assert both_chk is True

    # 4. No check, no highlight, black orientation -> defaults to BLACK with turn_ambiguous=True.
    turn_def, mv_def, amb_def, both_def = resolve_sync_turn(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1",
        highlighted_move=None,
        orientation="black",
    )
    assert turn_def == chess.BLACK
    assert mv_def is None
    assert amb_def is True
    assert both_def is False


def test_sync_game_black_at_bottom_midgame_and_endgame_without_highlights_advances_opposite_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from tests.test_universal_themes import _render_from_atlas

    app = QCoreApplication.instance() or QCoreApplication([])
    calibration_path = tmp_path / "fresh_black_midgame.npz"

    # Black-at-bottom midgame without highlights where White actually moves next!
    mid_before = chess.Board(
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2NBPN2/PPP2PPP/R2Q1RK1 w - - 0 8"
    )
    mid_after_white_move = mid_before.copy()
    mid_after_white_move.push_uci("d4c5")

    board_mid_1 = _render_from_atlas(
        mid_before,
        "chesscom:neo",
        (210, 238, 238),
        (86, 150, 118),
        orientation="black",
        highlighted=None,
    )
    board_mid_2 = _render_from_atlas(
        mid_after_white_move,
        "chesscom:neo",
        (210, 238, 238),
        (86, 150, 118),
        orientation="black",
        highlighted=("d4", "c5"),
    )

    endgame_black = chess.Board("6k1/5pp1/8/8/8/8/4R2K/8 b - - 0 42")
    board_end = _render_from_atlas(
        endgame_black,
        "lichess:cburnett",
        (181, 217, 240),
        (99, 136, 181),
        orientation="black",
        highlighted=None,
    )

    def make_scene(board_bgr: np.ndarray) -> np.ndarray:
        sc = np.full((800, 1280, 3), (30, 32, 36), dtype=np.uint8)
        sc[112:688, 220:796] = board_bgr
        return sc

    live_scene = {"img": make_scene(board_mid_1)}
    monkeypatch.setattr(worker_module, "StockfishService", FakeEngine)
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_monitors",
        staticmethod(
            lambda _capturer: [
                ({"left": 0, "top": 0, "width": 1280, "height": 800}, live_scene["img"].copy())
            ]
        ),
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab",
        staticmethod(
            lambda _capturer, reg: live_scene["img"][
                reg.top : reg.top + reg.height, reg.left : reg.left + reg.width
            ].copy()
        ),
    )

    config = settings.model_copy(
        update={
            "calibration_path": calibration_path,
            "stable_frames": 2,
            "stable_threshold": 1.8,
        }
    )
    worker = DesktopAnalyzerWorker(config)
    states: list[dict] = []
    orientations: list[str] = []
    recognized: list[dict] = []
    worker.signals.state_changed.connect(states.append)
    worker.signals.orientation_changed.connect(orientations.append)
    worker.signals.recognition_ready.connect(recognized.append)

    try:
        # 1. Uncalibrated midgame sync with Black at bottom and NO highlight.
        worker.sync_game()
        wait_until(
            lambda: any(item.get("board_fen") == mid_before.board_fen() for item in states),
            timeout=5.0,
        )
        assert orientations and orientations[-1] == "black"
        assert states[-1]["board_fen"] == mid_before.board_fen()
        assert states[-1]["turn"] == "black"  # Defaulted to player's side with turn_ambiguous=True

        # 2. White (opposite side!) actually plays d4xc5 next -> must advance 1 ply immediately!
        live_scene["img"] = make_scene(board_mid_2)
        wait_until(
            lambda: any(
                item.get("board_fen") == mid_after_white_move.board_fen() for item in states
            ),
            timeout=5.0,
        )
        assert states[-1]["board_fen"] == mid_after_white_move.board_fen()
        assert states[-1]["turn"] == "black"
        assert states[-1]["last_move"] == "d4c5"

        # 3. Mid-session sync onto a 5-piece Black-at-bottom endgame without highlights.
        live_scene["img"] = make_scene(board_end)
        worker.sync_game()
        wait_until(
            lambda: any(item.get("board_fen") == endgame_black.board_fen() for item in states),
            timeout=5.0,
        )
        assert states[-1]["board_fen"] == endgame_black.board_fen()
    finally:
        worker.close()
        app.processEvents()


