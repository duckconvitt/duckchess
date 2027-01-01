from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import os
import queue
import sys
import threading
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Any, Literal

import chess
import cv2
import mss
import numpy as np
from PySide6.QtCore import QObject, Signal

from app.config import Settings
from app.desktop.fair_play import (
    FairPlayGuard,
    NoOpFairPlayGuard,
    create_default_fair_play_guard,
)
from app.engine import EngineUnavailableError, StockfishService
from app.game import GameState, GameStateError
from app.vision import (
    BoardRegion,
    CalibrationError,
    RecognitionError,
    TemplateRecognizer,
)


class _WIN32_RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


if sys.platform == "win32":
    _W_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    _w_user32 = ctypes.WinDLL("user32", use_last_error=True)
    _w_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    try:
        _w_dwmapi: ctypes.WinDLL | None = ctypes.WinDLL("dwmapi", use_last_error=True)
    except OSError:
        _w_dwmapi = None

    _w_user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _w_user32.IsWindowVisible.restype = wintypes.BOOL

    _w_user32.IsIconic.argtypes = [wintypes.HWND]
    _w_user32.IsIconic.restype = wintypes.BOOL

    _w_user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _w_user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    _w_get_window_long_ptr = getattr(
        _w_user32, "GetWindowLongPtrW", _w_user32.GetWindowLongW
    )
    _w_get_window_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int]
    _w_get_window_long_ptr.restype = ctypes.c_ssize_t

    _w_user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_WIN32_RECT)]
    _w_user32.GetWindowRect.restype = wintypes.BOOL

    _w_user32.EnumWindows.argtypes = [_W_WNDENUMPROC, wintypes.LPARAM]
    _w_user32.EnumWindows.restype = wintypes.BOOL

    _w_user32.GetWindowDC.argtypes = [wintypes.HWND]
    _w_user32.GetWindowDC.restype = wintypes.HDC

    _w_user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _w_user32.ReleaseDC.restype = ctypes.c_int

    _w_user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    _w_user32.PrintWindow.restype = wintypes.BOOL

    _w_gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _w_gdi32.CreateCompatibleDC.restype = wintypes.HDC

    _w_gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.c_void_p,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    _w_gdi32.CreateDIBSection.restype = wintypes.HBITMAP

    _w_gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _w_gdi32.SelectObject.restype = wintypes.HGDIOBJ

    _w_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _w_gdi32.DeleteObject.restype = wintypes.BOOL

    _w_gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _w_gdi32.DeleteDC.restype = wintypes.BOOL

    if _w_dwmapi is not None:
        _w_dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        _w_dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
else:
    _W_WNDENUMPROC = None  # type: ignore[assignment]
    _w_user32 = None
    _w_gdi32 = None
    _w_dwmapi = None
    _w_get_window_long_ptr = None


class DesktopWorkerSignals(QObject):
    state_changed = Signal(dict)
    analysis_ready = Signal(dict)
    premove_ready = Signal(str, str, str)
    recognition_ready = Signal(dict)
    calibration_ready = Signal(dict)
    region_detected = Signal(int, int, int, int)
    orientation_changed = Signal(str)
    status_changed = Signal(str)
    error = Signal(str)
    running_changed = Signal(bool)
    fair_play_changed = Signal(bool, str)


@dataclass(frozen=True, slots=True)
class ScreenRegion:
    left: int
    top: int
    width: int
    height: int

    def as_mss(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class WorkerCommand:
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AnalysisRequest:
    fen: str
    movetime_ms: int
    multipv: int
    cancelled: threading.Event
    premove_board: chess.Board | None = None
    elo: int | None = None


def find_mating_premove(
    board: chess.Board,
    replies: list[chess.Move],
    cancelled: threading.Event,
) -> chess.Move | None:
    """Find one move that delivers mate after every legal opponent reply."""

    candidates: list[chess.Move] | None = None
    for reply in replies:
        if cancelled.is_set():
            return None
        after = board.copy(stack=True)
        after.push(reply)
        if after.is_game_over():
            return None
        moves = after.generate_legal_moves() if candidates is None else candidates
        mates: list[chess.Move] = []
        for move in moves:
            if candidates is not None and not after.is_legal(move):
                continue
            if not after.gives_check(move):
                continue
            after.push(move)
            if after.is_checkmate():
                mates.append(move)
            after.pop()
        if not mates:
            return None
        candidates = mates
    return candidates[0] if candidates else None


def suggest_premove(
    engine: StockfishService, request: AnalysisRequest
) -> tuple[str, str] | None:
    board = request.premove_board
    assert board is not None
    replies = list(board.legal_moves)
    if len(replies) != 1:
        move = find_mating_premove(board, replies, request.cancelled)
        if move is not None:
            after = board.copy(stack=False)
            after.push(replies[0])
            return move.uci(), f"Premove {after.san(move)} · chiếu hết sau mọi nước đáp"
        return None

    reply = replies[0]
    reply_san = board.san(reply)
    after = board.copy(stack=True)
    after.push(reply)
    if after.is_game_over(claim_draw=True) or request.cancelled.is_set():
        return None
    result = engine.analyze_sync(
        after.fen(),
        movetime_ms=min(request.movetime_ms, 150),
        multipv=1,
        cancel_event=request.cancelled,
    )
    best_move = result.get("best_move")
    if best_move:
        move = chess.Move.from_uci(best_move)
        if move in after.legal_moves:
            return best_move, f"Premove {after.san(move)} · đối thủ chỉ có thể đi {reply_san}"
    return None


def _frame_is_stable(
    gray: np.ndarray,
    candidate_gray: np.ndarray,
    stable_threshold: float,
) -> tuple[bool, float]:
    """Compare downscaled grayscale frames globally and per 8x8 tile.

    A single pawn move on a clean digital board changes whole-board mean diff
    by ~0.55 while changing the moved tiles by ~9.3, so checking per-tile peak
    difference prevents mid-move animations from passing as static.
    """

    absdiff = cv2.absdiff(gray, candidate_gray)
    difference = float(np.mean(absdiff))
    max_tile_diff = float(
        np.max(absdiff.reshape(8, 12, 8, 12).mean(axis=(1, 3)))
    )
    tile_threshold = max(2.5, stable_threshold * 1.8)
    is_stable = difference <= stable_threshold and max_tile_diff <= tile_threshold
    return is_stable, difference


def _mask_region(
    image: np.ndarray,
    monitor: dict[str, int],
    exclude: ScreenRegion | None,
) -> np.ndarray:
    """Black out an excluded window rect in monitor-local image coordinates."""

    if exclude is None:
        return image
    x1 = max(0, exclude.left - monitor["left"])
    y1 = max(0, exclude.top - monitor["top"])
    x2 = min(image.shape[1], exclude.left + exclude.width - monitor["left"])
    y2 = min(image.shape[0], exclude.top + exclude.height - monitor["top"])
    if x2 <= x1 or y2 <= y1:
        return image
    masked = image.copy()
    masked[y1:y2, x1:x2] = 0
    return masked


def resolve_sync_turn(
    board_fen: str,
    highlighted_move: tuple[str, chess.Color] | None,
    orientation: str,
) -> tuple[chess.Color, str | None, bool, bool]:
    """Determine side to move during mid-game/endgame resync.

    Returns ``(turn, last_move_uci, turn_ambiguous, both_in_check)``.
    1. If either King is in check on ``board_fen``, the checked King's side MUST
       be to move (if both appear in check, ``both_in_check=True`` signals an
       upside-down orientation).
    2. If ``highlighted_move`` shows ``(empty src -> occupied dst)`` or Lichess
       castling, turn is ``not moved_color``.
    3. Otherwise default turn to the player's side (``orientation``) and mark
       ``turn_ambiguous=True`` so whichever side moves next advances 1 ply.
    """

    obs_w = chess.Board(f"{board_fen} w - - 0 1")
    obs_b = chess.Board(f"{board_fen} b - - 0 1")
    w_in_check = obs_w.is_check()
    b_in_check = obs_b.is_check()
    if w_in_check and b_in_check:
        return chess.WHITE, None, False, True
    if w_in_check:
        last_mv = (
            highlighted_move[0]
            if highlighted_move is not None and highlighted_move[1] == chess.BLACK
            else None
        )
        return chess.WHITE, last_mv, False, False
    if b_in_check:
        last_mv = (
            highlighted_move[0]
            if highlighted_move is not None and highlighted_move[1] == chess.WHITE
            else None
        )
        return chess.BLACK, last_mv, False, False

    if highlighted_move is not None:
        last_move_uci, moved_color = highlighted_move
        return (not moved_color), last_move_uci, False, False

    default_turn = chess.BLACK if orientation == "black" else chess.WHITE
    return default_turn, None, True, False


class DesktopAnalyzerWorker:
    """Owns screen capture, recognition and Stockfish on one background thread."""

    def __init__(
        self,
        config: Settings,
        *,
        fair_play_guard: FairPlayGuard | NoOpFairPlayGuard | None = None,
    ) -> None:
        self.config = config
        self.signals = DesktopWorkerSignals()
        self._fair_play_guard = (
            fair_play_guard
            if fair_play_guard is not None
            else create_default_fair_play_guard()
        )
        self._commands: queue.Queue[WorkerCommand] = queue.Queue()
        self._shutdown = threading.Event()
        self._demo_recording = threading.Event()
        from app.vision.theme_atlas import get_builtin_atlas

        get_builtin_atlas()._ensure_index()
        self._thread = threading.Thread(target=self._run, name="chessai-desktop-worker", daemon=True)
        self._thread.start()

    def set_demo_recording_mode(self, enabled: bool) -> None:
        if enabled:
            self._demo_recording.set()
        else:
            self._demo_recording.clear()

    def set_region(self, region: ScreenRegion) -> None:
        self._commands.put(WorkerCommand("region", {"region": region}))

    def set_orientation(self, orientation: Literal["white", "black"]) -> None:
        self._commands.put(
            WorkerCommand("orientation", {"orientation": orientation})
        )

    def calibrate(self, fen: str, orientation: Literal["white", "black"]) -> None:
        self._commands.put(
            WorkerCommand("calibrate", {"fen": fen, "orientation": orientation})
        )

    def reset_game(
        self, fen: str, *, orientation: Literal["white", "black"] | None = None
    ) -> None:
        self._commands.put(WorkerCommand("reset", {"fen": fen, "orientation": orientation}))

    def start_capture(self) -> None:
        self._commands.put(WorkerCommand("start", {}))

    def pause_capture(self) -> None:
        self._commands.put(WorkerCommand("pause", {}))

    def retry_sync(self) -> None:
        self._commands.put(WorkerCommand("retry_sync", {}))

    def sync_game(self, exclude_region: ScreenRegion | None = None) -> None:
        self._commands.put(
            WorkerCommand("sync_game", {"exclude_region": exclude_region})
        )

    def analyze_current(self) -> None:
        self._commands.put(WorkerCommand("analyze", {}))

    def set_analysis_time(self, movetime_ms: int, *, reanalyze: bool = True) -> None:
        self._commands.put(
            WorkerCommand(
                "analysis_time",
                {
                    "movetime_ms": max(25, min(120_000, int(movetime_ms))),
                    "reanalyze": reanalyze,
                },
            )
        )

    def set_analysis_elo(self, elo: int | None, *, reanalyze: bool = True) -> None:
        clamped = None if elo is None else max(1320, min(3190, int(elo)))
        self._commands.put(
            WorkerCommand(
                "analysis_elo",
                {"elo": clamped, "reanalyze": reanalyze},
            )
        )

    def close(self, timeout: float = 4.0) -> None:
        self._shutdown.set()
        self._commands.put(WorkerCommand("shutdown", {}))
        self._thread.join(timeout=timeout)
        if hasattr(self._fair_play_guard, "close"):
            self._fair_play_guard.close()
        elif hasattr(self._fair_play_guard, "shutdown"):
            self._fair_play_guard.shutdown()

    def _run(self) -> None:
        recognizer = TemplateRecognizer(self.config.calibration_path)
        game = GameState()
        engine = StockfishService(self.config)
        region: ScreenRegion | None = None
        running = False
        candidate_gray: np.ndarray | None = None
        candidate_frame: np.ndarray | None = None
        stable_count = 0
        last_digest: str | None = None
        next_capture = 0.0
        force_resync_requested = False
        force_resync_wait_reads = 0
        sync_game_origin = False
        manual_resync_key: tuple[object, ...] | None = None
        manual_resync_count = 0
        automatic_resync_key: tuple[object, ...] | None = None
        automatic_resync_count = 0
        failed_legal_sync_key: tuple[object, ...] | None = None
        board_region: BoardRegion | None = None
        analysis_time_ms = self.config.default_movetime_ms
        analysis_elo: int | None = None
        analysis_requests: queue.Queue[AnalysisRequest | None] = queue.Queue(maxsize=1)
        analysis_shutdown = threading.Event()
        latest_request: AnalysisRequest | None = None
        verified_fen: str | None = None
        fair_play_blocked = False

        def reset_filter(*, clear_force_resync: bool = True) -> None:
            nonlocal candidate_gray, candidate_frame, stable_count, last_digest
            nonlocal force_resync_requested, force_resync_wait_reads, sync_game_origin
            nonlocal manual_resync_key, manual_resync_count
            nonlocal automatic_resync_key, automatic_resync_count
            nonlocal failed_legal_sync_key, verified_fen
            candidate_gray = None
            candidate_frame = None
            stable_count = 0
            last_digest = None
            manual_resync_key = None
            manual_resync_count = 0
            automatic_resync_key = None
            automatic_resync_count = 0
            failed_legal_sync_key = None
            verified_fen = None
            if clear_force_resync:
                force_resync_requested = False
                force_resync_wait_reads = 0
                sync_game_origin = False

        def extract_board_frame(
            frame: np.ndarray,
            *,
            force_locate: bool = False,
        ) -> np.ndarray:
            """Crop a cached or newly detected 8x8 board from the selection."""

            nonlocal board_region
            if board_region is not None and not force_locate:
                if (
                    board_region.left == 0
                    and board_region.top == 0
                    and abs(frame.shape[1] - frame.shape[0])
                    <= max(4, frame.shape[1] * 0.02)
                    and board_region.size != min(frame.shape[:2])
                ):
                    # Window resize or browser zoom changed a previously tight
                    # full-board capture. Re-run localization at the new size.
                    board_region = None
                else:
                    right = board_region.left + board_region.size
                    bottom = board_region.top + board_region.size
                    if right <= frame.shape[1] and bottom <= frame.shape[0]:
                        cropped = board_region.crop(frame)
                        if recognizer.board_pattern_score(cropped) >= 1.25:
                            return cropped
                    board_region = None

            detected = recognizer.locate_board(frame)
            if detected is None:
                # Keep the old tight-crop workflow available for unusual,
                # low-contrast themes. The recognizer's normal confidence and
                # legality guards will reject a loose non-board image.
                return frame
            board_region = detected
            if detected.size < min(frame.shape[:2]) * 0.90:
                self.signals.status_changed.emit(
                    "Đã tự tìm bàn cờ 8×8 bên trong vùng đã chọn"
                )
            return detected.crop(frame)

        def analysis_loop() -> None:
            try:
                while not analysis_shutdown.is_set():
                    request = analysis_requests.get()
                    if request is None or analysis_shutdown.is_set():
                        break
                    if request.cancelled.is_set():
                        continue
                    try:
                        if request.premove_board is not None:
                            hint = suggest_premove(engine, request)
                            if hint is not None and not request.cancelled.is_set():
                                self.signals.premove_ready.emit(request.fen, *hint)
                            continue
                        kwargs = {"elo": request.elo} if request.elo is not None else {}
                        result = engine.analyze_sync(
                            request.fen,
                            movetime_ms=request.movetime_ms,
                            multipv=request.multipv,
                            cancel_event=request.cancelled,
                            **kwargs,
                        )
                        if request.cancelled.is_set():
                            continue
                        self.signals.analysis_ready.emit(result)
                        self.signals.status_changed.emit("Đang theo dõi vùng màn hình")
                    except CancelledError:
                        continue
                    except EngineUnavailableError as exc:
                        if not request.cancelled.is_set():
                            self.signals.error.emit(str(exc))
                    except Exception as exc:
                        if not request.cancelled.is_set():
                            self.signals.error.emit(f"Lỗi Stockfish: {exc}")
            finally:
                engine.close_sync()

        analysis_thread = threading.Thread(
            target=analysis_loop,
            name="chessai-stockfish-worker",
            daemon=True,
        )
        analysis_thread.start()

        def cancel_analysis() -> None:
            nonlocal latest_request
            if latest_request is not None:
                latest_request.cancelled.set()
                engine.stop_active_analysis()
                latest_request = None
            try:
                analysis_requests.get_nowait()
            except queue.Empty:
                pass

        def analyze(*, frame_verified: bool = False) -> None:
            nonlocal latest_request, verified_fen
            if fair_play_blocked:
                cancel_analysis()
                return
            cancel_analysis()
            snapshot = game.snapshot()
            if frame_verified:
                verified_fen = snapshot.fen
            if snapshot.turn != recognizer.orientation:
                self.signals.status_changed.emit("Chờ đối thủ đi")
                if running and verified_fen == snapshot.fen and not snapshot.game_over:
                    latest_request = AnalysisRequest(
                        fen=snapshot.fen,
                        movetime_ms=analysis_time_ms,
                        multipv=1,
                        cancelled=threading.Event(),
                        premove_board=game.board_copy(),
                    )
                    analysis_requests.put_nowait(latest_request)
                return
            latest_request = AnalysisRequest(
                fen=snapshot.fen,
                movetime_ms=analysis_time_ms,
                multipv=self.config.default_multipv,
                cancelled=threading.Event(),
                        elo=analysis_elo,
            )
            analysis_requests.put_nowait(latest_request)
            seconds = analysis_time_ms / 1000
            self.signals.status_changed.emit(
                (
                    f"Stockfish (Elo {analysis_elo}) đang phân tích {seconds:g} giây…"
                    if analysis_elo is not None
                    else f"Stockfish đang phân tích {seconds:g} giây…"
                )
            )

        def enforce_fair_play(
            target_region: ScreenRegion | None,
            *,
            force: bool = False,
        ) -> bool:
            nonlocal fair_play_blocked
            if target_region is None:
                return False
            verdict = self._fair_play_guard.check_region(
                target_region.left,
                target_region.top,
                target_region.width,
                target_region.height,
                force=force,
            )
            if verdict.blocked:
                cancel_analysis()
                reset_filter()
                if not fair_play_blocked or force:
                    fair_play_blocked = True
                    self.signals.fair_play_changed.emit(True, verdict.reason)
                return True
            if fair_play_blocked:
                fair_play_blocked = False
                reset_filter()
                self.signals.fair_play_changed.emit(False, "")
                self.signals.status_changed.emit(
                    "Đã thoát trận đấu trực tiếp — tiếp tục theo dõi bàn cờ"
                )
            return False

        self.signals.state_changed.emit(game.snapshot().to_dict())
        if recognizer.calibrated:
            self.signals.status_changed.emit(
                "Đã nạp hiệu chỉnh cũ; bấm Đồng bộ ván đấu để tự tìm bàn cờ và bắt đầu"
            )
        else:
            self.signals.status_changed.emit(
                "Mở bàn cờ rõ trên màn hình rồi bấm Đồng bộ ván đấu"
            )

        try:
            with mss.mss() as capturer:
                while not self._shutdown.is_set():
                    try:
                        command = self._commands.get(timeout=0.02)
                    except queue.Empty:
                        command = None

                    if command is not None:
                        if command.kind == "shutdown":
                            break
                        if command.kind == "region":
                            region = command.payload["region"]
                            board_region = None
                            self._fair_play_guard.reset_cache()
                            reset_filter()
                            self.signals.status_changed.emit(
                                f"Đã chọn vùng {region.width}×{region.height}; hãy hiệu chỉnh hoặc bắt đầu"
                            )
                        elif command.kind == "orientation":
                            orientation = command.payload["orientation"]
                            if orientation == recognizer.orientation:
                                continue
                            try:
                                recognizer.set_orientation(orientation)
                                reset_filter()
                                next_capture = 0.0
                                # Direction changes only how visual squares map
                                # to chess squares. Keep the authoritative game
                                # instead of jumping back to the calibration
                                # FEN every time the combo is toggled. If the
                                # prior direction produced a bad state, the
                                # normal stable-frame recovery will replace it
                                # from the newly oriented live board.
                                self.signals.state_changed.emit(
                                    game.snapshot().to_dict()
                                )
                                # The position may be unchanged after rotating
                                # the source. Recognition then reports
                                # "unchanged" and would not otherwise request
                                # a new engine result, leaving the best move
                                # card blank after the UI cleared it.
                                analyze()
                                self.signals.status_changed.emit(
                                    "Đã đổi hướng nhận diện; đang đọc lại bàn cờ hiện tại"
                                    if running
                                    else "Đã đổi hướng nhận diện; bấm Bắt đầu để đọc lại bàn cờ"
                                )
                            except CalibrationError as exc:
                                self.signals.error.emit(str(exc))
                        elif command.kind == "start":
                            if region is None:
                                self.signals.error.emit("Chưa chọn vùng màn hình")
                            elif enforce_fair_play(region, force=True):
                                running = True
                                next_capture = 0.0
                                self.signals.running_changed.emit(True)
                            else:
                                bootstrapped_midgame_frame: np.ndarray | None = None
                                synced_from_opening = False
                                if not recognizer.calibrated:
                                    try:
                                        boot_frame = extract_board_frame(
                                            self._grab_live(capturer, region),
                                            force_locate=True,
                                        )
                                        boot_opening = recognizer.infer_opening_position(
                                            boot_frame, max_plies=5
                                        )
                                        if boot_opening is not None:
                                            meta = recognizer.calibrate(
                                                boot_frame,
                                                boot_opening.fen,
                                                boot_opening.orientation,
                                            )
                                            snap = game.reset(chess.STARTING_FEN)
                                            for uci in boot_opening.moves_uci:
                                                snap = game.apply_uci(uci)
                                            self.signals.calibration_ready.emit(meta)
                                            self.signals.orientation_changed.emit(
                                                recognizer.orientation
                                            )
                                            self.signals.state_changed.emit(snap.to_dict())
                                            synced_from_opening = True
                                        elif recognizer.looks_like_standard_start(boot_frame):
                                            inf_o = recognizer.infer_orientation_from_position(
                                                boot_frame, chess.Board()
                                            )
                                            meta = recognizer.calibrate(
                                                boot_frame,
                                                chess.STARTING_FEN,
                                                inf_o or recognizer.orientation,
                                            )
                                            snap = game.reset(chess.STARTING_FEN)
                                            self.signals.calibration_ready.emit(meta)
                                            self.signals.orientation_changed.emit(
                                                recognizer.orientation
                                            )
                                            self.signals.state_changed.emit(snap.to_dict())
                                            synced_from_opening = True
                                        elif recognizer.select_best_theme(
                                            boot_frame,
                                            force_check=True,
                                            update_orientation=True,
                                        ):
                                            self.signals.calibration_ready.emit(
                                                recognizer.metadata
                                            )
                                            self.signals.orientation_changed.emit(
                                                recognizer.orientation
                                            )
                                            bootstrapped_midgame_frame = boot_frame
                                    except (OSError, CalibrationError, RecognitionError, GameStateError):
                                        pass

                                if not recognizer.calibrated:
                                    self.signals.error.emit("Chưa hiệu chỉnh bộ nhận diện")
                                else:
                                    running = True
                                    reset_filter()
                                    if bootstrapped_midgame_frame is not None:
                                        force_resync_requested = True
                                        force_resync_wait_reads = 0
                                        sync_game_origin = True
                                        candidate_frame = bootstrapped_midgame_frame
                                        candidate_gray = cv2.cvtColor(
                                            cv2.resize(
                                                bootstrapped_midgame_frame,
                                                (96, 96),
                                                interpolation=cv2.INTER_AREA,
                                            ),
                                            cv2.COLOR_BGR2GRAY,
                                        )
                                        stable_count = max(0, self.config.stable_frames - 1)
                                    elif synced_from_opening:
                                        analyze(frame_verified=True)
                                    next_capture = 0.0
                                    self.signals.running_changed.emit(True)
                                    self.signals.status_changed.emit(
                                        "Đang đồng bộ lại vùng màn hình…"
                                    )
                        elif command.kind == "pause":
                            running = False
                            reset_filter()
                            if fair_play_blocked:
                                fair_play_blocked = False
                                self.signals.fair_play_changed.emit(False, "")
                            if latest_request is not None and latest_request.premove_board is not None:
                                cancel_analysis()
                            self.signals.running_changed.emit(False)
                            self.signals.status_changed.emit("Đã tạm dừng")
                        elif command.kind == "retry_sync":
                            if region is None:
                                self.signals.error.emit("Chưa chọn vùng màn hình")
                            elif enforce_fair_play(region, force=True):
                                running = True
                                next_capture = 0.0
                                self.signals.running_changed.emit(True)
                            else:
                                retry_boot_frame: np.ndarray | None = None
                                if not recognizer.calibrated:
                                    try:
                                        probe_f = extract_board_frame(
                                            self._grab_live(capturer, region),
                                            force_locate=True,
                                        )
                                        retry_open = recognizer.infer_opening_position(
                                            probe_f, max_plies=5
                                        )
                                        if retry_open is not None:
                                            meta = recognizer.calibrate(
                                                probe_f,
                                                retry_open.fen,
                                                retry_open.orientation,
                                            )
                                            self.signals.calibration_ready.emit(meta)
                                            self.signals.orientation_changed.emit(
                                                recognizer.orientation
                                            )
                                        elif recognizer.select_best_theme(
                                            probe_f,
                                            force_check=True,
                                            update_orientation=True,
                                        ):
                                            self.signals.calibration_ready.emit(
                                                recognizer.metadata
                                            )
                                            self.signals.orientation_changed.emit(
                                                recognizer.orientation
                                            )
                                            retry_boot_frame = probe_f
                                    except (OSError, CalibrationError, RecognitionError):
                                        pass

                                if not recognizer.calibrated:
                                    self.signals.error.emit("Chưa hiệu chỉnh bộ nhận diện")
                                else:
                                    running = True
                                    board_region = None
                                    reset_filter()
                                    cancel_analysis()
                                    force_resync_requested = True
                                    force_resync_wait_reads = 0
                                    sync_game_origin = retry_boot_frame is not None
                                    if retry_boot_frame is not None:
                                        candidate_frame = retry_boot_frame
                                        candidate_gray = cv2.cvtColor(
                                            cv2.resize(
                                                retry_boot_frame,
                                                (96, 96),
                                                interpolation=cv2.INTER_AREA,
                                            ),
                                            cv2.COLOR_BGR2GRAY,
                                        )
                                        stable_count = max(0, self.config.stable_frames - 1)
                                    next_capture = 0.0
                                    self.signals.running_changed.emit(True)
                                    self.signals.status_changed.emit(
                                        "Đang thử lại: đọc toàn bộ bàn cờ và đồng bộ trạng thái…"
                                    )
                        elif command.kind == "reset":
                            try:
                                snapshot = game.reset(command.payload["fen"])
                                orientation = command.payload["orientation"]
                                if orientation is not None:
                                    recognizer.set_orientation(orientation)
                                reset_filter()
                                self.signals.state_changed.emit(snapshot.to_dict())
                                analyze()
                            except GameStateError as exc:
                                self.signals.error.emit(f"FEN không hợp lệ: {exc}")
                            except CalibrationError as exc:
                                self.signals.error.emit(str(exc))
                        elif command.kind == "analyze":
                            analyze()
                        elif command.kind == "analysis_time":
                            analysis_time_ms = int(command.payload["movetime_ms"])
                            if command.payload["reanalyze"]:
                                analyze()
                        elif command.kind == "analysis_elo":
                            analysis_elo = command.payload["elo"]
                            if command.payload["reanalyze"]:
                                analyze()
                        elif command.kind == "calibrate":
                            if region is None:
                                self.signals.error.emit("Chưa chọn vùng màn hình")
                                continue
                            if enforce_fair_play(region, force=True):
                                continue
                            try:
                                frame = extract_board_frame(
                                    self._grab_live(capturer, region),
                                    force_locate=True,
                                )
                                self.signals.status_changed.emit("Đang hiệu chỉnh 64 ô…")
                                metadata = recognizer.calibrate(
                                    frame,
                                    command.payload["fen"],
                                    command.payload["orientation"],
                                )
                                snapshot = game.reset(command.payload["fen"])
                                reset_filter()
                                self.signals.calibration_ready.emit(metadata)
                                self.signals.state_changed.emit(snapshot.to_dict())
                                self.signals.status_changed.emit("Hiệu chỉnh thành công")
                                analyze()
                            except (CalibrationError, RecognitionError, GameStateError) as exc:
                                self.signals.error.emit(str(exc))
                        elif command.kind == "sync_game":
                            self.signals.status_changed.emit("Đang tìm bàn cờ trên màn hình…")
                            exclude_region: ScreenRegion | None = command.payload.get("exclude_region")
                            try:
                                best_candidate: tuple[float, ScreenRegion, np.ndarray] | None = None
                                for monitor, full_bgr in self._grab_monitors(capturer):
                                    masked = _mask_region(full_bgr, monitor, exclude_region)
                                    detected = recognizer.locate_board(masked)
                                    if detected is None:
                                        continue
                                    candidate_region = ScreenRegion(
                                        monitor["left"] + detected.left,
                                        monitor["top"] + detected.top,
                                        detected.size,
                                        detected.size,
                                    )
                                    if best_candidate is None or detected.confidence > best_candidate[0]:
                                        best_candidate = (
                                            detected.confidence,
                                            candidate_region,
                                            detected.crop(full_bgr),
                                        )

                                if best_candidate is None and region is not None:
                                    existing = self._grab_live(capturer, region)
                                    if recognizer.board_pattern_score(existing) >= 1.8:
                                        best_candidate = (2.0, region, existing)

                                if best_candidate is None:
                                    self.signals.error.emit(
                                        "Không tìm thấy bàn cờ 8×8 trên màn hình. "
                                        "Hãy mở bàn cờ rõ rồi bấm Đồng bộ ván đấu."
                                    )
                                    continue

                                found_confidence, found_region, board_frame = best_candidate
                                region = found_region
                                board_region = BoardRegion(0, 0, region.width, found_confidence)
                                self.signals.region_detected.emit(
                                    region.left, region.top, region.width, region.height
                                )
                                if enforce_fair_play(found_region, force=True):
                                    running = True
                                    next_capture = 0.0
                                    self.signals.running_changed.emit(True)
                                    continue

                                starting_board = chess.Board()
                                with recognizer.frame_cache(board_frame):
                                    opening = recognizer.infer_opening_position(
                                        board_frame,
                                        max_plies=5,
                                    )
                                    std_start_ok = (
                                        False
                                        if opening is not None
                                        else recognizer.looks_like_standard_start(board_frame)
                                    )
                                if opening is not None:
                                    metadata = recognizer.calibrate(
                                        board_frame,
                                        opening.fen,
                                        opening.orientation,
                                    )
                                    snapshot = game.reset(chess.STARTING_FEN)
                                    sans: list[str] = []
                                    for uci in opening.moves_uci:
                                        snapshot = game.apply_uci(uci)
                                        if snapshot.last_move_san:
                                            sans.append(snapshot.last_move_san)
                                    running = True
                                    reset_filter()
                                    next_capture = 0.0
                                    self.signals.calibration_ready.emit(metadata)
                                    self.signals.orientation_changed.emit(recognizer.orientation)
                                    self.signals.state_changed.emit(snapshot.to_dict())
                                    self.signals.running_changed.emit(True)
                                    self.signals.recognition_ready.emit(
                                        {
                                            "status": "advanced" if opening.moves_uci else "reset",
                                            "confidence": metadata["confidence"],
                                            "board_fen": snapshot.board_fen,
                                            "move": snapshot.last_move,
                                            "san": snapshot.last_move_san,
                                            "moves": list(opening.moves_uci),
                                            "sans": sans,
                                            "detail": (
                                                "Đã tự học bộ cờ mới từ khai cuộc và đồng bộ ván đấu"
                                                if opening.moves_uci
                                                else "Đã tự tìm bàn cờ và đồng bộ ván mới"
                                            ),
                                        }
                                    )
                                    analyze(frame_verified=True)
                                    continue

                                if std_start_ok:
                                    inferred_ori = recognizer.infer_orientation_from_position(
                                        board_frame, starting_board
                                    )
                                    target_ori = inferred_ori or recognizer.orientation
                                    metadata = recognizer.calibrate(
                                        board_frame,
                                        chess.STARTING_FEN,
                                        target_ori,
                                    )
                                    snapshot = game.reset(chess.STARTING_FEN)
                                    running = True
                                    reset_filter()
                                    next_capture = 0.0
                                    self.signals.calibration_ready.emit(metadata)
                                    self.signals.orientation_changed.emit(recognizer.orientation)
                                    self.signals.state_changed.emit(snapshot.to_dict())
                                    self.signals.running_changed.emit(True)
                                    self.signals.recognition_ready.emit(
                                        {
                                            "status": "reset",
                                            "confidence": metadata["confidence"],
                                            "board_fen": snapshot.board_fen,
                                            "move": None,
                                            "san": None,
                                            "moves": [],
                                            "sans": [],
                                            "detail": "Đã tự tìm bàn cờ và đồng bộ ván mới",
                                        }
                                    )
                                    analyze(frame_verified=True)
                                    continue

                                with recognizer.frame_cache(board_frame):
                                    prev_ori_sync = recognizer.orientation
                                    if recognizer.select_best_theme(
                                        board_frame,
                                        force_check=True,
                                        update_orientation=True,
                                    ):
                                        self.signals.calibration_ready.emit(
                                            recognizer.metadata
                                        )
                                        if recognizer.orientation != prev_ori_sync:
                                            self.signals.orientation_changed.emit(
                                                recognizer.orientation
                                            )

                                    # If the user switched theme mid-game while the
                                    # authoritative position on screen has not moved,
                                    # adapt templates directly from the known position.
                                    live_board = game.board_copy()
                                    probe_rec: BoardRecognition | None = None
                                    if len(live_board.piece_map()) >= 8:
                                        need_midgame_adapt = not recognizer.calibrated
                                        if not need_midgame_adapt:
                                            try:
                                                probe_rec = recognizer.recognize(board_frame)
                                                need_midgame_adapt = (
                                                    probe_rec.confidence < 0.78
                                                    or recognizer.occupied_piece_confidence(
                                                        probe_rec
                                                    )
                                                    < 0.74
                                                )
                                            except RecognitionError:
                                                need_midgame_adapt = True
                                        if need_midgame_adapt:
                                            opp_ori: Literal["white", "black"] = (
                                                "black"
                                                if recognizer.orientation == "white"
                                                else "white"
                                            )
                                            for cand_ori in (recognizer.orientation, opp_ori):
                                                uncal = recognizer.extract_uncalibrated_colors(
                                                    board_frame, cand_ori
                                                )
                                                if (
                                                    uncal is not None
                                                    and uncal.confidence >= 0.68
                                                    and int(uncal.white)
                                                    == int(live_board.occupied_co[chess.WHITE])
                                                    and int(uncal.black)
                                                    == int(live_board.occupied_co[chess.BLACK])
                                                ):
                                                    metadata = recognizer.calibrate(
                                                        board_frame,
                                                        live_board.fen(),
                                                        cand_ori,
                                                    )
                                                    probe_rec = None
                                                    self.signals.calibration_ready.emit(metadata)
                                                    self.signals.orientation_changed.emit(
                                                        recognizer.orientation
                                                    )
                                                    break

                                    if not recognizer.calibrated:
                                        self.signals.error.emit(
                                            "Chưa có mẫu quân cờ cho giao diện này. Hãy mở bàn cờ "
                                            "ở đầu ván (0–3 nước đầu) rồi bấm Đồng bộ ván đấu để tự học bộ cờ."
                                        )
                                        continue

                                    inferred_mid_ori = recognizer.infer_midgame_orientation(
                                        board_frame
                                    )
                                    if (
                                        inferred_mid_ori is not None
                                        and inferred_mid_ori != recognizer.orientation
                                    ):
                                        recognizer.set_orientation(inferred_mid_ori)
                                        self.signals.orientation_changed.emit(inferred_mid_ori)
                                    else:
                                        probe_sync_rec = (
                                            probe_rec
                                            if probe_rec is not None
                                            else recognizer.recognize(board_frame)
                                        )
                                        colors = recognizer.recognize_piece_colors(board_frame)
                                        if recognizer.should_flip_orientation(
                                            colors, probe_sync_rec.board_fen
                                        ):
                                            flipped: Literal["white", "black"] = (
                                                "black"
                                                if recognizer.orientation == "white"
                                                else "white"
                                            )
                                            recognizer.set_orientation(flipped)
                                            self.signals.orientation_changed.emit(flipped)

                                running = True
                                reset_filter()
                                cancel_analysis()
                                force_resync_requested = True
                                force_resync_wait_reads = 0
                                sync_game_origin = True
                                # Seed the stability filter with the already-captured
                                # clean board_frame so the very next loop iteration
                                # immediately inspects it without waiting extra frames.
                                candidate_frame = board_frame
                                candidate_gray = cv2.cvtColor(
                                    cv2.resize(board_frame, (96, 96), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY,
                                )
                                stable_count = max(0, self.config.stable_frames - 1)
                                last_digest = None
                                next_capture = 0.0
                                self.signals.running_changed.emit(True)
                                self.signals.status_changed.emit(
                                    "Đã tìm thấy bàn cờ — đang đồng bộ thế cờ hiện tại…"
                                )
                            except (OSError, CalibrationError, RecognitionError, GameStateError) as exc:
                                self.signals.error.emit(str(exc))

                    now = time.monotonic()
                    if not running or region is None or now < next_capture:
                        continue
                    was_fair_play_blocked = fair_play_blocked
                    if enforce_fair_play(region):
                        next_capture = now + 1.0
                        continue
                    if was_fair_play_blocked and not recognizer.calibrated:
                        try:
                            boot_f = extract_board_frame(
                                self._grab_live(capturer, region),
                                force_locate=True,
                            )
                            if recognizer.select_best_theme(
                                boot_f,
                                force_check=True,
                                update_orientation=True,
                            ):
                                self.signals.calibration_ready.emit(recognizer.metadata)
                                self.signals.orientation_changed.emit(
                                    recognizer.orientation
                                )
                                force_resync_requested = True
                                force_resync_wait_reads = 0
                                sync_game_origin = True
                        except (OSError, CalibrationError, RecognitionError):
                            pass
                    next_capture = now + 0.05

                    try:
                        frame = extract_board_frame(self._grab_live(capturer, region))
                        small = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
                        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                        if candidate_gray is None:
                            candidate_gray = gray
                            candidate_frame = frame
                            stable_count = 1
                            continue

                        is_stable, _difference = _frame_is_stable(
                            gray, candidate_gray, self.config.stable_threshold
                        )
                        if is_stable:
                            stable_count += 1
                            candidate_frame = frame
                        else:
                            candidate_gray = gray
                            candidate_frame = frame
                            stable_count = 1
                            automatic_resync_key = None
                            automatic_resync_count = 0
                            continue

                        if stable_count < self.config.stable_frames or candidate_frame is None:
                            continue

                        digest = hashlib.blake2b(gray.tobytes(), digest_size=12).hexdigest()
                        # An explicit retry must keep inspecting the same static
                        # board.  Previously the digest cache discarded every
                        # frame after the first failed attempt, so "Đồng bộ lại"
                        # appeared frozen until another move changed the image.
                        if (
                            digest == last_digest
                            and not force_resync_requested
                            and automatic_resync_key is None
                        ):
                            continue
                        last_digest = digest

                        with recognizer.frame_cache(candidate_frame):
                            recognition = recognizer.recognize(candidate_frame)
                            occ_piece_conf = recognizer.occupied_piece_confidence(
                                recognition
                            )
                            if (
                                not (sync_game_origin and force_resync_wait_reads == 0)
                                and any(lbl != "." for lbl in recognition.labels)
                                and (
                                    recognition.confidence < 0.82
                                    or occ_piece_conf < 0.74
                                )
                                and recognizer.board_pattern_score(candidate_frame) >= 1.85
                                and not recognizer.check_standard_start(candidate_frame)
                                and recognizer.select_best_theme(candidate_frame)
                            ):
                                recognition = recognizer.recognize(candidate_frame)
                            occupancy = recognizer.recognize_occupancy(candidate_frame)
                            piece_colors = recognizer.recognize_piece_colors(candidate_frame)
                            starting_board = chess.Board()
                            same_theme_start = (
                                occupancy.confidence >= 0.80
                                and int(occupancy.occupied).bit_count() == 32
                            )
                            visual_is_start = (
                                recognizer.check_standard_start(candidate_frame)
                                and (
                                    same_theme_start
                                    or recognizer.infer_orientation_from_position(
                                        candidate_frame, starting_board
                                    )
                                    is not None
                                )
                            )
                            game_is_start = (
                                game.snapshot().board_fen == starting_board.board_fen()
                            )
                            recognition_is_start = (
                                recognition.board_fen == starting_board.board_fen()
                                and recognition.confidence
                                >= self.config.min_recognition_confidence
                            )
                            colors_are_start = (
                                int(piece_colors.white)
                                == int(starting_board.occupied_co[chess.WHITE])
                                and int(piece_colors.black)
                                == int(starting_board.occupied_co[chess.BLACK])
                            )
                            should_reset_start = visual_is_start and (
                                not game_is_start
                                or not recognition_is_start
                                or not colors_are_start
                            )
                            if not should_reset_start:
                                # --- Checked-king repair ---
                                # When a check highlight obscures the king's
                                # square the piece classifier may lose the king
                                # entirely. Repair the FEN before every
                                # plausibility and reconciliation decision so
                                # the missing-king position is never committed.
                                effective_board_fen = recognition.board_fen
                                _obs_check = chess.Board(
                                    f"{effective_board_fen} w - - 0 1"
                                )
                                if (
                                    not recognizer._is_plausible_chess_board(_obs_check)
                                    and occupancy.confidence >= 0.50
                                ):
                                    repair_fn = getattr(
                                        recognizer,
                                        "repair_checked_king_board_fen",
                                        None,
                                    )
                                    if callable(repair_fn):
                                        try:
                                            repaired = repair_fn(
                                                candidate_frame,
                                                effective_board_fen,
                                                occupancy.occupied,
                                                piece_colors.white,
                                                piece_colors.black,
                                            )
                                        except TypeError:
                                            repaired = effective_board_fen
                                        if repaired != effective_board_fen:
                                            effective_board_fen = repaired

                                observed_board = chess.Board(
                                    f"{effective_board_fen} w - - 0 1"
                                )
                                plausible_board = (
                                    recognizer._is_plausible_chess_board(observed_board)
                                    and 2 <= len(observed_board.piece_map()) <= 32
                                )
                                piece_occupancy_agrees = (
                                    occupancy.confidence >= 0.58
                                    and int(observed_board.occupied)
                                    == int(occupancy.occupied)
                                )
                                observed_white = int(observed_board.occupied_co[chess.WHITE])
                                observed_black = int(observed_board.occupied_co[chess.BLACK])
                                piece_colors_agree = (
                                    piece_colors.confidence >= 0.80
                                    and int(piece_colors.occupied) == int(occupancy.occupied)
                                    and int(piece_colors.white) == observed_white
                                    and int(piece_colors.black) == observed_black
                                )
                                highlighted_squares = recognizer.infer_highlighted_squares(
                                    candidate_frame
                                )
                                single_highlighted_sq = (
                                    recognizer.infer_single_highlighted_square(
                                        candidate_frame
                                    )
                                )
                                highlighted_move = (
                                    recognizer.infer_highlighted_transition(
                                        candidate_frame,
                                        occupancy.occupied,
                                        piece_colors.white,
                                        piece_colors.black,
                                    )
                                    if piece_colors.confidence >= 0.62
                                    else None
                                )
                                if highlighted_move is None:
                                    highlighted_move = recognizer.infer_highlighted_move(
                                        candidate_frame,
                                        effective_board_fen,
                                    )

                        # Opening detection is independent of piece classes.
                        # Run it before the king/pawn sanity check so a damaged
                        # template set can repair itself from a real new game.
                        if should_reset_start:
                            metadata = recognizer.calibrate(
                                candidate_frame,
                                chess.STARTING_FEN,
                                recognizer.orientation,
                            )
                            snapshot = game.reset(chess.STARTING_FEN)
                            reset_filter()
                            self.signals.calibration_ready.emit(metadata)
                            self.signals.state_changed.emit(snapshot.to_dict())
                            self.signals.recognition_ready.emit(
                                {
                                    "status": "reset",
                                    "confidence": metadata["confidence"],
                                    "board_fen": snapshot.board_fen,
                                    "move": None,
                                    "san": None,
                                    "moves": [],
                                    "sans": [],
                                    "detail": "Đã phát hiện bàn cờ khai cuộc của ván mới",
                                }
                            )
                            analyze(frame_verified=True)
                            continue

                        # If all pieces already match but a previous recovery
                        # kept the wrong side to move, the highlighted last-move
                        # squares (including Lichess castling & unambiguous single
                        # empty origin) repair the turn immediately.
                        current_board = game.board_copy()
                        current_board_matches = (
                            effective_board_fen == current_board.board_fen()
                        ) or (
                            occupancy.confidence >= 0.65
                            and piece_colors.confidence >= 0.68
                            and int(occupancy.occupied) == int(current_board.occupied)
                            and int(piece_colors.white)
                            == int(current_board.occupied_co[chess.WHITE])
                            and int(piece_colors.black)
                            == int(current_board.occupied_co[chess.BLACK])
                        )
                        if current_board_matches and not force_resync_requested:
                            repaired_turn_snap = None
                            repaired_move_uci: str | None = None
                            if highlighted_move is not None:
                                last_move_uci, moved_color = highlighted_move
                                expected_turn = not moved_color
                                if current_board.turn != expected_turn:
                                    try:
                                        repaired_turn_snap = (
                                            game.correct_turn_from_highlight(
                                                current_board.board_fen(),
                                                expected_turn,
                                                last_move_uci,
                                            )
                                        )
                                        repaired_move_uci = last_move_uci
                                    except GameStateError:
                                        repaired_turn_snap = None
                                elif game.turn_ambiguous_after_sync:
                                    game.set_turn_ambiguous(False)
                            elif (
                                highlighted_squares is not None
                                or single_highlighted_sq is not None
                            ):
                                prev_turn_str = (
                                    "white"
                                    if current_board.turn == chess.WHITE
                                    else "black"
                                )
                                try:
                                    cand_snap = game.correct_turn_from_highlight(
                                        current_board.board_fen(),
                                        highlighted_squares=highlighted_squares,
                                        single_highlighted_square=single_highlighted_sq,
                                    )
                                    if cand_snap.turn != prev_turn_str:
                                        repaired_turn_snap = cand_snap
                                        repaired_move_uci = cand_snap.last_move
                                except GameStateError:
                                    repaired_turn_snap = None

                            if repaired_turn_snap is not None:
                                reset_filter()
                                self.signals.recognition_ready.emit(
                                    {
                                        "status": "resynced",
                                        "confidence": min(
                                            occupancy.confidence,
                                            piece_colors.confidence,
                                        ),
                                        "board_fen": repaired_turn_snap.board_fen,
                                        "move": repaired_move_uci,
                                        "san": None,
                                        "moves": (
                                            [repaired_move_uci]
                                            if repaired_move_uci
                                            else []
                                        ),
                                        "sans": [],
                                        "detail": (
                                            "Đã sửa lượt đi từ hai ô nước cuối"
                                        ),
                                    }
                                )
                                self.signals.state_changed.emit(
                                    repaired_turn_snap.to_dict()
                                )
                                analyze(frame_verified=True)
                                continue

                        # Manual recovery has priority over legal-move and
                        # occupancy reconciliation.  The latter deliberately
                        # refuses large jumps, which is exactly why the old
                        # "Đồng bộ lại" button could remain stuck until a few
                        # more moves happened to create a matchable path.
                        if force_resync_requested:
                            # ── Step 1: Run legal catch-up FIRST ──────────────
                            # Try this before ANY strict confidence / color gates
                            # so a check highlight (or textured board) that lowers
                            # recognition.confidence does not permanently deadlock.
                            _occ_bits = int(occupancy.occupied).bit_count()
                            if occupancy.confidence >= 0.55 and 2 <= _occ_bits <= 32:
                                legal_sync_key = (
                                    game.snapshot().fen,
                                    effective_board_fen,
                                    int(occupancy.occupied),
                                    highlighted_squares,
                                )
                                if not (
                                    manual_resync_count > 0
                                    and legal_sync_key == failed_legal_sync_key
                                ):
                                    # First preserve identities via exact placement
                                    # when the board is visually plausible.
                                    if plausible_board:
                                        legal_sync = game.reconcile_piece_placement(
                                            effective_board_fen,
                                            max_square_mismatches=(
                                                1 if highlighted_squares else 0
                                            ),
                                            highlighted_squares=highlighted_squares,
                                            max_plies=3,
                                        )
                                    else:
                                        legal_sync = None
                                    if (
                                        legal_sync is None
                                        or legal_sync.status
                                        not in {"advanced", "unchanged"}
                                    ):
                                        legal_sync = game.reconcile_occupancy(
                                            occupancy.occupied,
                                            highlighted_squares=highlighted_squares,
                                            observed_board_fen=effective_board_fen,
                                            max_plies=4,
                                            time_budget_ms=250,
                                        )
                                    if (
                                        legal_sync.status
                                        not in {"advanced", "unchanged"}
                                        and highlighted_squares is not None
                                    ):
                                        legal_sync = game.reconcile_occupancy(
                                            occupancy.occupied,
                                            highlighted_squares=highlighted_squares,
                                            observed_board_fen=effective_board_fen,
                                            max_occupancy_mismatches=1,
                                            max_plies=4,
                                            time_budget_ms=250,
                                        )
                                    exact_now_matches = bool(
                                        legal_sync is not None
                                        and plausible_board
                                        and legal_sync.snapshot.board_fen
                                        == effective_board_fen
                                    )
                                    if legal_sync is not None and (
                                        legal_sync.status == "advanced"
                                        or (
                                            legal_sync.status == "unchanged"
                                            and exact_now_matches
                                        )
                                    ):
                                        snapshot = legal_sync.snapshot
                                        reset_filter()
                                        self.signals.recognition_ready.emit(
                                            {
                                                "status": "resynced",
                                                "confidence": max(
                                                    recognition.confidence,
                                                    occupancy.confidence,
                                                ),
                                                "board_fen": snapshot.board_fen,
                                                "move": legal_sync.move_uci,
                                                "san": legal_sync.move_san,
                                                "moves": list(legal_sync.moves_uci),
                                                "sans": list(legal_sync.moves_san),
                                                "detail": "Đã đồng bộ bằng chuỗi nước hợp lệ",
                                            }
                                        )
                                        self.signals.state_changed.emit(
                                            snapshot.to_dict()
                                        )
                                        analyze(frame_verified=True)
                                        continue
                                    failed_legal_sync_key = legal_sync_key

                            # ── Step 2: Two-tier full-board replacement ────────
                            # Counts each stable read that failed legal catch-up,
                            # and relaxes gates after 5 reads to handle textured /
                            # check-highlighted boards. After 12 failed reads the
                            # lock is broken entirely so normal tracking resumes.
                            force_resync_wait_reads += 1

                            if force_resync_wait_reads <= 4:
                                req_conf = max(
                                    0.76 if sync_game_origin else 0.85,
                                    self.config.min_recognition_confidence,
                                )
                                occ_ok = (
                                    occupancy.confidence
                                    >= (0.70 if sync_game_origin else 0.80)
                                    and int(occupancy.occupied)
                                    == int(observed_board.occupied)
                                )
                                colors_ok = (
                                    piece_colors_agree
                                    or (
                                        sync_game_origin
                                        and piece_colors.confidence >= 0.68
                                        and int(piece_colors.occupied)
                                        == int(occupancy.occupied)
                                        and (
                                            (
                                                int(piece_colors.white) == observed_white
                                                and int(piece_colors.black) == observed_black
                                            )
                                            or (
                                                recognition.confidence >= 0.85
                                                and (int(piece_colors.white) ^ observed_white).bit_count() <= 1
                                                and (int(piece_colors.black) ^ observed_black).bit_count() <= 1
                                            )
                                        )
                                    )
                                )
                                needed_stable_reads = 1 if sync_game_origin else 3
                            else:
                                # Tier 2: relaxed gates for textured boards and
                                # check highlights that depress confidence.
                                req_conf = 0.60
                                occ_ok = (
                                    occupancy.confidence >= 0.65
                                    and (
                                        int(occupancy.occupied)
                                        ^ int(observed_board.occupied)
                                    ).bit_count()
                                    <= 2
                                )
                                colors_ok = (
                                    piece_colors.confidence >= 0.65
                                    and (
                                        int(piece_colors.white)
                                        ^ int(
                                            observed_board.occupied_co[chess.WHITE]
                                        )
                                    ).bit_count()
                                    <= 2
                                    and (
                                        int(piece_colors.black)
                                        ^ int(
                                            observed_board.occupied_co[chess.BLACK]
                                        )
                                    ).bit_count()
                                    <= 2
                                )
                                needed_stable_reads = 2

                            # Evaluate gates; on failure either emit a waiting
                            # status or release the lock after 12 reads.
                            gate_failed = False
                            if not plausible_board:
                                self.signals.status_changed.emit(
                                    "Đồng bộ lại đang chờ nhìn thấy đủ bàn cờ…"
                                )
                                gate_failed = True
                            elif recognition.confidence < req_conf:
                                self.signals.status_changed.emit(
                                    "Đồng bộ lại đang chờ ảnh rõ hơn "
                                    f"({recognition.confidence * 100:.1f}%)…"
                                )
                                gate_failed = True
                            elif not occ_ok:
                                self.signals.status_changed.emit(
                                    "Đồng bộ lại đang xác minh các ô có quân…"
                                )
                                gate_failed = True
                            elif not colors_ok:
                                self.signals.status_changed.emit(
                                    "Đồng bộ lại đang xác minh màu quân…"
                                )
                                gate_failed = True

                            if gate_failed:
                                if force_resync_wait_reads >= 32:
                                    # Anti-stuck release after >= 30 frames: abandon
                                    # force-resync so normal tracking can take over.
                                    force_resync_requested = False
                                    force_resync_wait_reads = 0
                                    sync_game_origin = False
                                    manual_resync_key = None
                                    manual_resync_count = 0
                                    # Fall through to normal tracking below.
                                else:
                                    continue

                            if not gate_failed:
                                (
                                    primary_turn,
                                    primary_last_move,
                                    is_turn_ambiguous,
                                    both_in_check,
                                ) = resolve_sync_turn(
                                    effective_board_fen,
                                    highlighted_move,
                                    recognizer.orientation,
                                )
                                if both_in_check:
                                    flipped_ori: Literal["white", "black"] = (
                                        "black"
                                        if recognizer.orientation == "white"
                                        else "white"
                                    )
                                    recognizer.set_orientation(flipped_ori)
                                    self.signals.orientation_changed.emit(flipped_ori)
                                    with recognizer.frame_cache(candidate_frame):
                                        recognition = recognizer.recognize(candidate_frame)
                                        occupancy = recognizer.recognize_occupancy(
                                            candidate_frame
                                        )
                                        piece_colors = recognizer.recognize_piece_colors(
                                            candidate_frame
                                        )
                                        effective_board_fen = recognition.board_fen
                                        highlighted_move = (
                                            recognizer.infer_highlighted_transition(
                                                candidate_frame,
                                                occupancy.occupied,
                                                piece_colors.white,
                                                piece_colors.black,
                                            )
                                            if piece_colors.confidence >= 0.62
                                            else None
                                        )
                                        if highlighted_move is None:
                                            highlighted_move = (
                                                recognizer.infer_highlighted_move(
                                                    candidate_frame,
                                                    effective_board_fen,
                                                )
                                            )
                                    (
                                        primary_turn,
                                        primary_last_move,
                                        is_turn_ambiguous,
                                        _both_in_check_retry,
                                    ) = resolve_sync_turn(
                                        effective_board_fen,
                                        highlighted_move,
                                        recognizer.orientation,
                                    )

                                if primary_last_move is not None:
                                    turn_candidates: tuple[
                                        tuple[chess.Color, str | None, bool], ...
                                    ] = (
                                        (primary_turn, primary_last_move, False),
                                        (not primary_turn, None, True),
                                    )
                                else:
                                    turn_candidates = (
                                        (primary_turn, None, is_turn_ambiguous),
                                        (not primary_turn, None, False),
                                    )

                                snapshot = None
                                last_sync_error: GameStateError | None = None
                                selected_turn: chess.Color | None = None
                                selected_last_move: str | None = None
                                selected_ambiguous = False
                                for turn, last_move_uci, cand_amb in turn_candidates:
                                    try:
                                        probe = chess.Board(
                                            f"{effective_board_fen} "
                                            f"{'w' if turn else 'b'} - - 0 1"
                                        )
                                        if not probe.is_valid():
                                            raise GameStateError(
                                                "Vị trí nhận diện không tạo thành một"
                                                " thế cờ hợp lệ"
                                            )
                                        selected_turn = turn
                                        selected_last_move = last_move_uci
                                        selected_ambiguous = cand_amb
                                        snapshot = game.snapshot()
                                        break
                                    except (GameStateError, ValueError) as exc:
                                        last_sync_error = (
                                            exc
                                            if isinstance(exc, GameStateError)
                                            else GameStateError(str(exc))
                                        )

                                if snapshot is not None and selected_turn is not None:
                                    sync_key = (
                                        effective_board_fen,
                                        int(occupancy.occupied),
                                        int(piece_colors.white),
                                        int(piece_colors.black),
                                        selected_turn,
                                        selected_last_move,
                                    )
                                    if sync_key == manual_resync_key:
                                        manual_resync_count += 1
                                    else:
                                        manual_resync_key = sync_key
                                        manual_resync_count = 1

                                    if manual_resync_count < needed_stable_reads:
                                        self.signals.status_changed.emit(
                                            "Đang xác minh toàn bộ bàn cờ trước khi thay "
                                            f"trạng thái ({manual_resync_count}/"
                                            f"{needed_stable_reads})…"
                                        )
                                        continue
                                    try:
                                        snapshot = game.resync_piece_placement(
                                            effective_board_fen,
                                            turn=selected_turn,
                                            last_move_uci=selected_last_move,
                                            turn_ambiguous=selected_ambiguous,
                                        )
                                    except GameStateError as exc:
                                        snapshot = None
                                        last_sync_error = exc

                                if snapshot is None:
                                    detail = (
                                        str(last_sync_error)
                                        if last_sync_error is not None
                                        else "không xác định được lượt đi"
                                    )
                                    self.signals.status_changed.emit(
                                        f"Chưa thể đồng bộ lại: {detail}"
                                    )
                                    continue

                                synced_move = selected_last_move
                                reset_filter()
                                self.signals.recognition_ready.emit(
                                    {
                                        "status": "resynced",
                                        "confidence": recognition.confidence,
                                        "board_fen": snapshot.board_fen,
                                        "move": synced_move,
                                        "san": None,
                                        "moves": [synced_move] if synced_move else [],
                                        "sans": [],
                                        "detail": (
                                            "Đã đồng bộ lại ngay từ toàn bộ bàn cờ hiện tại"
                                        ),
                                    }
                                )
                                self.signals.state_changed.emit(snapshot.to_dict())
                                analyze(frame_verified=True)
                                continue

                        # ── Mid-drag / held-piece protection ──────────────────
                        # When the user picks up a piece without dropping it,
                        # that square becomes empty while every remaining piece
                        # keeps its exact color (removed_drag == 1 square,
                        # added_drag == 0, no color flip on surviving squares).
                        # A real capture always causes the destination square
                        # to change color, so this guard is 100% safe.
                        cur_board_drag = game.board_copy()
                        cur_occ_drag = int(cur_board_drag.occupied)
                        new_occ_drag = int(occupancy.occupied)
                        removed_drag = cur_occ_drag & ~new_occ_drag
                        added_drag = new_occ_drag & ~cur_occ_drag
                        if (
                            occupancy.confidence >= 0.58
                            and piece_colors.confidence >= 0.72
                            and bin(removed_drag).count("1") == 1
                            and added_drag == 0
                            and int(piece_colors.white)
                            == (int(cur_board_drag.occupied_co[chess.WHITE]) & new_occ_drag)
                            and int(piece_colors.black)
                            == (int(cur_board_drag.occupied_co[chess.BLACK]) & new_occ_drag)
                        ):
                            self.signals.status_changed.emit(
                                "Đang giữ quân — chờ thả quân để nhận diện…"
                            )
                            continue

                        exact_vision_is_reliable = (
                            plausible_board
                            and piece_occupancy_agrees
                            and recognition.confidence
                            >= self.config.min_recognition_confidence
                        )
                        reconciliation = (
                            game.reconcile_piece_placement(
                                effective_board_fen,
                                # A guessed correction can silently delete a
                                # piece and poison every later position.
                                max_square_mismatches=0,
                                highlighted_squares=highlighted_squares,
                                # One move plus an immediate site/bot reply is
                                # the normal real-time budget. A separately
                                # bounded occupancy pass handles three fast plies.
                                max_plies=2,
                            )
                            if exact_vision_is_reliable
                            else None
                        )
                        exact_authoritative_match = bool(
                            reconciliation is not None
                            and reconciliation.snapshot.board_fen
                            == effective_board_fen
                        )

                        # If exact piece classification fails, follow the
                        # occupied cells through legal chess moves. This keeps
                        # tracking alive across piece-theme changes and avoids
                        # a single bishop/queen/king classification poisoning
                        # the whole game.
                        occupancy_is_reliable = (
                            occupancy.confidence >= 0.58
                            and 2 <= int(occupancy.occupied).bit_count() <= 32
                        )
                        if (
                            not exact_authoritative_match and occupancy_is_reliable
                        ):
                            occupancy_reconciliation = game.reconcile_occupancy(
                                occupancy.occupied,
                                highlighted_squares=highlighted_squares,
                                observed_board_fen=effective_board_fen,
                                max_plies=2,
                            )
                            if (
                                occupancy_reconciliation.status
                                in {"advanced", "unchanged"}
                            ):
                                payload = {
                                    "status": occupancy_reconciliation.status,
                                    "confidence": occupancy.confidence,
                                    "board_fen": (
                                        occupancy_reconciliation.snapshot.board_fen
                                    ),
                                    "move": occupancy_reconciliation.move_uci,
                                    "san": occupancy_reconciliation.move_san,
                                    "moves": list(
                                        occupancy_reconciliation.moves_uci
                                    ),
                                    "sans": list(
                                        occupancy_reconciliation.moves_san
                                    ),
                                    "detail": occupancy_reconciliation.detail,
                                }
                                self.signals.recognition_ready.emit(payload)
                                if occupancy_reconciliation.status == "advanced":
                                    self.signals.state_changed.emit(
                                        occupancy_reconciliation.snapshot.to_dict()
                                    )
                                    analyze(frame_verified=True)
                                continue

                        # Some themes make piece classes unusable while the
                        # independent occupied/empty reader remains clear. A
                        # highlighted final move keeps this one-time three-ply
                        # catch-up bounded and avoids waiting on an impossible
                        # exact-piece recovery key.
                        legal_sync_key = (
                            game.snapshot().fen,
                            effective_board_fen,
                            int(occupancy.occupied),
                            highlighted_squares,
                        )
                        if (
                            occupancy_is_reliable
                            and highlighted_squares is not None
                            and not (
                                automatic_resync_count > 0
                                and legal_sync_key == failed_legal_sync_key
                            )
                        ):
                            deep_occupancy = game.reconcile_occupancy(
                                occupancy.occupied,
                                highlighted_squares=highlighted_squares,
                                observed_board_fen=effective_board_fen,
                                max_plies=4,
                                time_budget_ms=250,
                            )
                            if deep_occupancy.status != "advanced":
                                deep_occupancy = game.reconcile_occupancy(
                                    occupancy.occupied,
                                    highlighted_squares=highlighted_squares,
                                    observed_board_fen=effective_board_fen,
                                    max_occupancy_mismatches=1,
                                    max_plies=4,
                                    time_budget_ms=150,
                                )
                            if deep_occupancy.status == "advanced":
                                reset_filter()
                                self.signals.recognition_ready.emit(
                                    {
                                        "status": "advanced",
                                        "confidence": occupancy.confidence,
                                        "board_fen": deep_occupancy.snapshot.board_fen,
                                        "move": deep_occupancy.move_uci,
                                        "san": deep_occupancy.move_san,
                                        "moves": list(deep_occupancy.moves_uci),
                                        "sans": list(deep_occupancy.moves_san),
                                        "detail": "Đã bắt kịp chuỗi nước nhanh bằng các ô có quân",
                                    }
                                )
                                self.signals.state_changed.emit(
                                    deep_occupancy.snapshot.to_dict()
                                )
                                analyze(frame_verified=True)
                                continue
                            failed_legal_sync_key = legal_sync_key

                        # If several moves were missed, legal reconciliation
                        # can no longer reach the visible board within its
                        # deliberately small real-time budget. Recover directly
                        # only after three independent readers agree on every
                        # occupied square and every piece colour, the last-move
                        # highlight supplies the turn, and the exact same result
                        # remains stable for five complete reads. This restores
                        # automatic catch-up without letting one bad silhouette
                        # (for example a white knight read as a black pawn)
                        # poison the authoritative game state.
                        required_resync_confidence = max(
                            0.85,
                            self.config.min_recognition_confidence,
                        )
                        automatic_candidate_is_safe = (
                            not exact_authoritative_match
                            and plausible_board
                            and recognition.confidence >= required_resync_confidence
                            and occupancy.confidence >= 0.80
                            and piece_occupancy_agrees
                            and piece_colors_agree
                        )
                        if automatic_candidate_is_safe:
                            (
                                inferred_turn,
                                last_move_uci,
                                auto_turn_ambiguous,
                                auto_both_check,
                            ) = resolve_sync_turn(
                                effective_board_fen,
                                highlighted_move,
                                recognizer.orientation,
                            )
                            candidate_is_valid = False
                            if not auto_both_check:
                                for cand_t, cand_amb in (
                                    (inferred_turn, auto_turn_ambiguous),
                                    (not inferred_turn, False),
                                ):
                                    try:
                                        probe = chess.Board(
                                            f"{effective_board_fen} "
                                            f"{'w' if cand_t else 'b'} - - 0 1"
                                        )
                                        if probe.is_valid():
                                            inferred_turn = cand_t
                                            auto_turn_ambiguous = cand_amb
                                            candidate_is_valid = True
                                            break
                                    except ValueError:
                                        pass

                            if candidate_is_valid:
                                needed_auto_reads = (
                                    2 if highlighted_move is not None else 5
                                )
                                candidate_key = (
                                    effective_board_fen,
                                    int(occupancy.occupied),
                                    int(piece_colors.white),
                                    int(piece_colors.black),
                                    inferred_turn,
                                    last_move_uci,
                                )
                                if candidate_key == automatic_resync_key:
                                    automatic_resync_count += 1
                                else:
                                    automatic_resync_key = candidate_key
                                    automatic_resync_count = 1

                                if automatic_resync_count >= needed_auto_reads:
                                    snapshot = game.resync_piece_placement(
                                        effective_board_fen,
                                        turn=inferred_turn,
                                        last_move_uci=last_move_uci,
                                        turn_ambiguous=auto_turn_ambiguous,
                                    )
                                    reset_filter()
                                    self.signals.recognition_ready.emit(
                                        {
                                            "status": "resynced",
                                            "confidence": min(
                                                recognition.confidence,
                                                occupancy.confidence,
                                                piece_colors.confidence,
                                            ),
                                            "board_fen": snapshot.board_fen,
                                            "move": last_move_uci,
                                            "san": None,
                                            "moves": (
                                                [last_move_uci]
                                                if last_move_uci
                                                else []
                                            ),
                                            "sans": [],
                                            "detail": (
                                                "Đã tự đồng bộ lại từ toàn bộ bàn cờ "
                                                f"sau {needed_auto_reads} lần xác minh độc lập"
                                            ),
                                        }
                                    )
                                    self.signals.state_changed.emit(snapshot.to_dict())
                                    analyze(frame_verified=True)
                                    continue

                                if highlighted_move is not None:
                                    self.signals.status_changed.emit(
                                        "Đang tự xác minh toàn bộ bàn cờ "
                                        f"({automatic_resync_count}/{needed_auto_reads})…"
                                    )
                                    continue

                        automatic_resync_key = None
                        automatic_resync_count = 0

                        if not exact_authoritative_match and occupancy_is_reliable:
                            desync_status = (
                                "Không thể nối vị trí hiện tại bằng nước hợp lệ; "
                                "hãy bấm Đồng bộ ván đấu"
                            )
                            if (
                                game.snapshot().fullmove_number <= 3
                                and plausible_board
                                and piece_colors_agree
                            ):
                                upper_ranks = int(
                                    chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8
                                )
                                lower_ranks = int(
                                    chess.BB_RANK_1 | chess.BB_RANK_2 | chess.BB_RANK_3
                                )
                                white_high = (int(piece_colors.white) & upper_ranks).bit_count()
                                white_low = (int(piece_colors.white) & lower_ranks).bit_count()
                                black_low = (int(piece_colors.black) & lower_ranks).bit_count()
                                black_high = (int(piece_colors.black) & upper_ranks).bit_count()
                                if (
                                    white_high > white_low
                                    and black_low > black_high
                                    and (white_high + black_low) >= 8
                                ):
                                    desync_status = (
                                        "Không thể nối vị trí hiện tại (có thể đang chọn nhầm hướng "
                                        "Trắng/Đen ở dưới); hãy kiểm tra hướng bàn cờ hoặc bấm Đồng bộ ván đấu"
                                    )
                            self.signals.recognition_ready.emit(
                                {
                                    "status": "desynced",
                                    "confidence": occupancy.confidence,
                                    "board_fen": game.snapshot().board_fen,
                                    "move": None,
                                    "san": None,
                                    "moves": [],
                                    "sans": [],
                                    "detail": (
                                        "Không thể nối hình hiện tại với lịch sử bằng "
                                        "chuỗi nước hợp lệ"
                                    ),
                                }
                            )
                            self.signals.status_changed.emit(desync_status)
                            continue

                        if not plausible_board:
                            self.signals.recognition_ready.emit(
                                {
                                    "status": "occluded",
                                    "confidence": recognition.confidence,
                                    "board_fen": recognition.board_fen,
                                    "move": None,
                                    "san": None,
                                    "moves": [],
                                    "sans": [],
                                    "detail": "Không nhìn thấy đầy đủ bàn cờ",
                                }
                            )
                            self.signals.status_changed.emit(
                                "Không nhìn thấy đầy đủ bàn cờ; hãy đưa bàn cờ ra trước và không che vùng đã chọn"
                            )
                            continue

                        # Quality checks must happen before a mutating game-state
                        # reconciliation.  The previous order let a low-quality
                        # frame advance the hidden state and only rejected its UI
                        # update afterwards, which caused later pieces/arrows to
                        # jump to seemingly unrelated squares.
                        if not exact_vision_is_reliable:
                            self.signals.status_changed.emit(
                                f"Độ tin cậy thấp: {recognition.confidence * 100:.1f}%"
                            )
                            continue

                        assert reconciliation is not None
                        if (
                            recognition.confidence < self.config.min_recognition_confidence
                            and reconciliation.status not in {"advanced", "unchanged"}
                        ):
                            self.signals.status_changed.emit(
                                f"Độ tin cậy thấp: {recognition.confidence * 100:.1f}%"
                            )
                            continue
                        payload = {
                            "status": reconciliation.status,
                            "confidence": recognition.confidence,
                            # Report the authoritative board. Emitting a rejected
                            # visual guess here made the UI/tests briefly expose
                            # a position that the game state had never accepted.
                            "board_fen": reconciliation.snapshot.board_fen,
                            "move": reconciliation.move_uci,
                            "san": reconciliation.move_san,
                            "moves": list(reconciliation.moves_uci),
                            "sans": list(reconciliation.moves_san),
                            "detail": reconciliation.detail,
                        }
                        self.signals.recognition_ready.emit(payload)
                        if reconciliation.status == "advanced":
                            self.signals.state_changed.emit(reconciliation.snapshot.to_dict())
                            analyze(frame_verified=True)
                        elif (
                            reconciliation.status == "unchanged"
                            and exact_authoritative_match
                            and reconciliation.snapshot.turn != recognizer.orientation
                            and verified_fen != reconciliation.snapshot.fen
                        ):
                            # The first verified frame after starting or resuming
                            # may show a position whose pieces have not moved.
                            analyze(frame_verified=True)
                        elif reconciliation.status == "rejected":
                            self.signals.status_changed.emit(
                                "Hình đã đổi nhưng chưa khớp một nước hợp lệ"
                            )
                    except (OSError, CalibrationError, RecognitionError, GameStateError) as exc:
                        self.signals.error.emit(f"Lỗi nhận diện: {exc}")
                        time.sleep(0.2)
        except Exception as exc:
            self.signals.error.emit(f"Không thể khởi tạo chụp màn hình: {exc}")
        finally:
            analysis_shutdown.set()
            cancel_analysis()
            analysis_requests.put_nowait(None)
            analysis_thread.join(timeout=2.0)
            self.signals.running_changed.emit(False)

    def _grab_live(self, capturer: mss.mss, region: ScreenRegion) -> np.ndarray:
        custom_grab = (
            ("_grab" in self.__dict__)
            or (DesktopAnalyzerWorker.__dict__.get("_grab") is not _DEFAULT_WORKER_GRAB)
            or (
                type(self) is not DesktopAnalyzerWorker
                and type(self)._grab is not DesktopAnalyzerWorker._grab
            )
        )
        if not custom_grab and self._demo_recording.is_set() and sys.platform == "win32":
            underlying = self._grab_underlying_window(region)
            if underlying is not None:
                return underlying
        if "_grab" in self.__dict__:
            return self._grab(capturer, region)
        if DesktopAnalyzerWorker.__dict__.get("_grab") is not _DEFAULT_WORKER_GRAB:
            return DesktopAnalyzerWorker._grab(capturer, region)
        return self._grab(capturer, region)

    @staticmethod
    def _grab(capturer: mss.mss, region: ScreenRegion) -> np.ndarray:
        bgra = np.asarray(capturer.grab(region.as_mss()))
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    @staticmethod
    def _grab_underlying_window(region: ScreenRegion) -> np.ndarray | None:
        """Capture the target window underneath the overlay using 64-bit Win32 PrintWindow."""
        if (
            sys.platform != "win32"
            or _w_user32 is None
            or _w_gdi32 is None
            or _w_get_window_long_ptr is None
            or _W_WNDENUMPROC is None
        ):
            return None
        try:
            own_pid = os.getpid()
            cx = region.left + region.width // 2
            cy = region.top + region.height // 2

            found: list[tuple[int, _WIN32_RECT]] = []
            cloaked = ctypes.c_int(0)

            def _enum_cb(hwnd: int | None, _lparam: int) -> bool:
                h_val = int(hwnd or 0)
                if not h_val:
                    return True
                h_wnd = wintypes.HWND(h_val)
                if not _w_user32.IsWindowVisible(h_wnd) or _w_user32.IsIconic(h_wnd):
                    return True
                pid = wintypes.DWORD(0)
                _w_user32.GetWindowThreadProcessId(h_wnd, ctypes.byref(pid))
                if int(pid.value) == own_pid:
                    return True
                ex_style = int(_w_get_window_long_ptr(h_wnd, -20))
                if (ex_style & 0x00080020) == 0x00080020:
                    return True
                if _w_dwmapi is not None:
                    cloaked.value = 0
                    if (
                        _w_dwmapi.DwmGetWindowAttribute(
                            h_wnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
                        )
                        == 0
                        and cloaked.value != 0
                    ):
                        return True
                rect = _WIN32_RECT()
                if not _w_user32.GetWindowRect(h_wnd, ctypes.byref(rect)):
                    return True
                if rect.right - rect.left < region.width // 2 or rect.bottom - rect.top < region.height // 2:
                    return True
                if rect.left <= cx <= rect.right and rect.top <= cy <= rect.bottom:
                    found.append((h_val, rect))
                    return False
                return True

            cb_proc = _W_WNDENUMPROC(_enum_cb)
            _w_user32.EnumWindows(cb_proc, 0)
            if not found:
                return None

            hwnd_val, win_rect = found[0]
            win_w = win_rect.right - win_rect.left
            win_h = win_rect.bottom - win_rect.top
            if win_w <= 0 or win_h <= 0:
                return None

            hwnd_handle = wintypes.HWND(hwnd_val)
            hwnd_dc = _w_user32.GetWindowDC(hwnd_handle)
            if not hwnd_dc:
                return None
            buf: np.ndarray | None = None
            try:
                mem_dc = _w_gdi32.CreateCompatibleDC(hwnd_dc)
                if not mem_dc:
                    return None
                try:
                    bmi = _BITMAPINFOHEADER()
                    bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                    bmi.biWidth = win_w
                    bmi.biHeight = -win_h  # top-down DIB
                    bmi.biPlanes = 1
                    bmi.biBitCount = 32
                    bmi.biCompression = 0  # BI_RGB

                    bits = ctypes.c_void_p()
                    h_bitmap = _w_gdi32.CreateDIBSection(
                        mem_dc,
                        ctypes.byref(bmi),
                        0,
                        ctypes.byref(bits),
                        None,
                        0,
                    )
                    if not h_bitmap:
                        return None
                    try:
                        old_obj = _w_gdi32.SelectObject(mem_dc, h_bitmap)
                        try:
                            PW_RENDERFULLCONTENT = 0x00000002
                            ok = _w_user32.PrintWindow(
                                hwnd_handle, mem_dc, PW_RENDERFULLCONTENT
                            )
                            if not ok:
                                ok = _w_user32.PrintWindow(hwnd_handle, mem_dc, 0)

                            if ok and bits.value:
                                raw = (ctypes.c_uint8 * (win_w * win_h * 4)).from_address(
                                    bits.value
                                )
                                buf = (
                                    np.frombuffer(raw, dtype=np.uint8)
                                    .reshape((win_h, win_w, 4))
                                    .copy()
                                )
                        finally:
                            if old_obj:
                                _w_gdi32.SelectObject(mem_dc, old_obj)
                    finally:
                        _w_gdi32.DeleteObject(h_bitmap)
                finally:
                    _w_gdi32.DeleteDC(mem_dc)
            finally:
                _w_user32.ReleaseDC(hwnd_handle, hwnd_dc)

            if buf is None:
                return None

            x0 = region.left - win_rect.left
            y0 = region.top - win_rect.top
            x1 = x0 + region.width
            y1 = y0 + region.height
            if x0 < 0 or y0 < 0 or x1 > win_w or y1 > win_h:
                return None

            crop = buf[y0:y1, x0:x1]
            bgr = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
            if float(bgr.mean()) < 1.0:
                return None
            return bgr
        except Exception:
            return None

    @staticmethod
    def _grab_monitors(capturer: mss.mss) -> list[tuple[dict[str, int], np.ndarray]]:
        monitors: list[tuple[dict[str, int], np.ndarray]] = []
        for monitor in capturer.monitors[1:]:
            bgra = np.asarray(capturer.grab(monitor))
            monitors.append((dict(monitor), cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)))
        return monitors


_DEFAULT_WORKER_GRAB = DesktopAnalyzerWorker.__dict__["_grab"]

