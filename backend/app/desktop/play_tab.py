from __future__ import annotations

import ctypes
import queue
import sys
import threading
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Any, Literal

import chess
import cv2
import mss
import numpy as np
from PySide6.QtCore import QObject, QRect, QTimer, Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.config import Settings
from app.desktop.fair_play import (
    FairPlayGuard,
    NoOpFairPlayGuard,
    create_default_fair_play_guard,
)
from app.desktop.sounds import classify_move_sound, play_sound
from app.desktop.widgets import (
    ChessBoardWidget,
    EvalBarWidget,
    RegionSelector,
    stabilize_move_suggestions,
)
from app.desktop.worker import ScreenRegion, _mask_region
from app.engine import EngineUnavailableError, StockfishService
from app.vision import CalibrationError, RecognitionError, TemplateRecognizer


PLAY_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Đấu với máy · Vừa (1700)", "ai_1700"),
    ("Đấu với máy · Dễ (1350)", "ai_1350"),
    ("Đấu với máy · Khó (2200)", "ai_2200"),
    ("Đấu với máy · Tối đa", "ai_max"),
    ("Máy tự đánh 2 bên", "ai_both"),
)

PLAY_MODE_ELO: dict[str, int | None] = {
    "ai_1350": 1350,
    "ai_1700": 1700,
    "ai_2200": 2200,
    "ai_max": None,
    "ai_both": None,
}

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
else:
    _user32 = None


def _get_virtual_screen_bounds() -> tuple[int, int, int, int]:
    """Return full Win32 Virtual Screen (left, top, width, height) across all monitors."""

    if sys.platform == "win32" and _user32 is not None:
        try:
            vx = int(_user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
            vy = int(_user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
            vw = int(_user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
            vh = int(_user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
            if vw > 0 and vh > 0:
                return (vx, vy, vw, vh)
        except Exception:
            pass
    return (0, 0, 1920, 1080)


def _infer_castling_rights(board_fen: str) -> str:
    """Infer plausible castling flags when resuming from a static snapshot."""

    board = chess.Board(f"{board_fen} w - - 0 1")
    rights: list[str] = []
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights.append("K")
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights.append("Q")
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights.append("k")
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights.append("q")
    return "".join(rights) or "-"


def _qimage_to_bgr(image: QImage) -> np.ndarray:
    """Convert any Qt QImage into a contiguous BGR uint8 NumPy array."""

    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    width = rgb.width()
    height = rgb.height()
    bytes_per_line = rgb.bytesPerLine()
    raw = bytes(rgb.constBits())
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, bytes_per_line))
    rgb_pixels = arr[:, : width * 3].reshape((height, width, 3))
    return cv2.cvtColor(rgb_pixels, cv2.COLOR_RGB2BGR)


class SnapshotGameSession:
    """Pure chess state & move controller for playing from a captured board."""

    def __init__(self, fen: str = chess.STARTING_FEN) -> None:
        self.initial_fen: str = fen
        self.board: chess.Board = chess.Board(fen)
        self.orientation: Literal["white", "black"] = "white"
        self.play_mode: str = "ai_1700"
        self.ai_play_enabled: bool = False
        self.selected_square: chess.Square | None = None
        self.premove_selected_square: chess.Square | None = None
        self.queued_premove: tuple[str, str, chess.PieceType | None] | None = None
        self.last_move_uci: str | None = None
        self.initial_last_move_uci: str | None = None
        self.redo_stack: list[chess.Move] = []

    def load_position(
        self,
        fen: str,
        *,
        orientation: Literal["white", "black"] | None = None,
        last_move: str | None = None,
    ) -> None:
        board = chess.Board(fen)
        self.initial_fen = board.fen()
        self.board = board
        if orientation is not None:
            self.orientation = orientation
        self.selected_square = None
        self.premove_selected_square = None
        self.queued_premove = None
        self.initial_last_move_uci = last_move
        self.last_move_uci = last_move
        self.redo_stack.clear()

    def legal_targets_for(self, square: chess.Square) -> tuple[set[str], set[str]]:
        empty_targets: set[str] = set()
        capture_targets: set[str] = set()
        for move in self.board.legal_moves:
            if move.from_square != square:
                continue
            target_name = chess.square_name(move.to_square)
            if self.board.is_capture(move):
                capture_targets.add(target_name)
            else:
                empty_targets.add(target_name)
        return empty_targets, capture_targets

    def select_or_move(
        self,
        square_name: str,
        *,
        promotion: chess.PieceType | None = None,
    ) -> tuple[str, chess.Move | None]:
        sq = chess.parse_square(square_name)
        if self.board.is_game_over(claim_draw=True):
            self.selected_square = None
            return "ignored", None

        if self.selected_square is not None:
            matching = [
                move
                for move in self.board.legal_moves
                if move.from_square == self.selected_square and move.to_square == sq
            ]
            if matching:
                if len(matching) > 1 and promotion is None:
                    return "needs_promotion", None
                chosen = matching[0]
                if promotion is not None:
                    chosen = next(
                        (move for move in matching if move.promotion == promotion),
                        matching[0],
                    )
                self.board.push(chosen)
                self.last_move_uci = chosen.uci()
                self.selected_square = None
                self.redo_stack.clear()
                return "moved", chosen

        piece = self.board.piece_at(sq)
        if piece is not None and piece.color == self.board.turn:
            self.selected_square = sq
            return "selected", None

        self.selected_square = None
        return "cleared", None

    def apply_engine_move(self, uci: str) -> chess.Move | None:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return None
        if move not in self.board.legal_moves:
            return None
        self.board.push(move)
        self.last_move_uci = move.uci()
        self.selected_square = None
        self.redo_stack.clear()
        return move

    def can_step_previous(self) -> bool:
        return bool(self.board.move_stack)

    def can_step_next(self) -> bool:
        return bool(self.redo_stack)

    def step_previous(self) -> chess.Move | None:
        if not self.board.move_stack:
            return None
        move = self.board.pop()
        self.redo_stack.append(move)
        self.selected_square = None
        self.premove_selected_square = None
        self.queued_premove = None
        self.last_move_uci = (
            self.board.peek().uci()
            if self.board.move_stack
            else self.initial_last_move_uci
        )
        return move

    def step_next(self) -> chess.Move | None:
        if not self.redo_stack:
            return None
        move = self.redo_stack.pop()
        if move not in self.board.legal_moves:
            self.redo_stack.clear()
            return None
        self.board.push(move)
        self.last_move_uci = move.uci()
        self.selected_square = None
        self.premove_selected_square = None
        self.queued_premove = None
        return move

    def undo(self, steps: int = 1) -> int:
        popped = 0
        for _ in range(max(1, steps)):
            if not self.board.move_stack:
                break
            self.board.pop()
            popped += 1
        self.redo_stack.clear()
        self.selected_square = None
        self.premove_selected_square = None
        self.queued_premove = None
        self.last_move_uci = (
            self.board.peek().uci()
            if self.board.move_stack
            else self.initial_last_move_uci
        )
        return popped

    def toggle_turn(self) -> str:
        flipped = self.board.copy(stack=False)
        flipped.turn = not flipped.turn
        flipped.ep_square = None
        flipped.clear_stack()
        if not flipped.is_valid():
            raise ValueError("Không thể đổi lượt vì bên kia đang bị chiếu")
        had_moves = bool(self.board.move_stack)
        self.board = flipped
        if not had_moves:
            self.initial_fen = flipped.fen()
        self.redo_stack.clear()
        self.selected_square = None
        self.premove_selected_square = None
        self.queued_premove = None
        return flipped.fen()

    def reset_to_snapshot(self) -> None:
        self.board = chess.Board(self.initial_fen)
        self.last_move_uci = self.initial_last_move_uci
        self.redo_stack.clear()
        self.selected_square = None
        self.premove_selected_square = None
        self.queued_premove = None

    def player_color(self) -> chess.Color:
        return chess.WHITE if self.orientation == "white" else chess.BLACK

    def can_premove(self) -> bool:
        return (
            self.play_mode != "ai_both"
            and not self.board.is_game_over(claim_draw=True)
            and self.board.turn != self.player_color()
        )

    @staticmethod
    def _premove_geometry_matches(
        piece: chess.Piece,
        from_sq: chess.Square,
        to_sq: chess.Square,
    ) -> bool:
        if from_sq == to_sq:
            return False
        df = abs(chess.square_file(to_sq) - chess.square_file(from_sq))
        dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
        adr = abs(dr)
        if piece.piece_type == chess.PAWN:
            direction = 1 if piece.color == chess.WHITE else -1
            start_rank = 1 if piece.color == chess.WHITE else 6
            if df == 0 and dr == direction:
                return True
            if df == 0 and dr == 2 * direction and chess.square_rank(from_sq) == start_rank:
                return True
            return df == 1 and dr == direction
        if piece.piece_type == chess.KNIGHT:
            return (df, adr) in {(1, 2), (2, 1)}
        if piece.piece_type == chess.BISHOP:
            return df == adr and df > 0
        if piece.piece_type == chess.ROOK:
            return (df == 0) != (adr == 0)
        if piece.piece_type == chess.QUEEN:
            return (df == adr and df > 0) or ((df == 0) != (adr == 0))
        if piece.piece_type == chess.KING:
            return max(df, adr) == 1 or (df == 2 and adr == 0)
        return False

    def premove_targets_for(self, square: chess.Square) -> set[str]:
        piece = self.board.piece_at(square)
        if piece is None or piece.color != self.player_color():
            return set()
        return {
            chess.square_name(sq)
            for sq in chess.SQUARES
            if self._premove_geometry_matches(piece, square, sq)
        }

    def queue_premove(
        self,
        from_sq_name: str,
        to_sq_name: str,
        *,
        promotion: chess.PieceType | None = None,
    ) -> tuple[str, tuple[str, str] | None]:
        from_sq = chess.parse_square(from_sq_name)
        to_sq = chess.parse_square(to_sq_name)
        piece = self.board.piece_at(from_sq)
        if (
            piece is None
            or piece.color != self.player_color()
            or not self._premove_geometry_matches(piece, from_sq, to_sq)
        ):
            self.premove_selected_square = None
            return "invalid", None
        promo = promotion
        if (
            promo is None
            and piece.piece_type == chess.PAWN
            and chess.square_rank(to_sq) in (0, 7)
        ):
            promo = chess.QUEEN
        self.queued_premove = (from_sq_name, to_sq_name, promo)
        self.premove_selected_square = None
        return "queued", (from_sq_name, to_sq_name)

    def clear_premove(self) -> bool:
        had = self.queued_premove is not None or self.premove_selected_square is not None
        self.queued_premove = None
        self.premove_selected_square = None
        return had

    def try_execute_premove(self) -> chess.Move | None:
        if self.queued_premove is None:
            return None
        from_sq, to_sq, promo = self.queued_premove
        self.queued_premove = None
        self.premove_selected_square = None
        suffix = chess.piece_symbol(promo) if promo is not None else ""
        candidates = [f"{from_sq}{to_sq}{suffix}"]
        if promo is None:
            candidates.append(f"{from_sq}{to_sq}q")
        for uci in candidates:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                continue
            if move in self.board.legal_moves:
                self.board.push(move)
                self.last_move_uci = move.uci()
                self.selected_square = None
                self.redo_stack.clear()
                return move
        return None

    def is_ai_turn(self) -> bool:
        if self.board.is_game_over(claim_draw=True):
            return False
        if self.play_mode == "ai_both":
            return self.ai_play_enabled
        side = "white" if self.board.turn == chess.WHITE else "black"
        return side != self.orientation

    def checked_king_square(self) -> str | None:
        if not self.board.is_check():
            return None
        king_sq = self.board.king(self.board.turn)
        return chess.square_name(king_sq) if king_sq is not None else None

    def outcome_text(self) -> str | None:
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None:
            return None
        if outcome.termination == chess.Termination.CHECKMATE:
            winner = "Trắng" if outcome.winner == chess.WHITE else "Đen"
            return f"Chiếu hết · {winner} thắng"
        if outcome.termination == chess.Termination.STALEMATE:
            return "Hòa cờ (hết nước đi)"
        return f"Hòa cờ ({outcome.result()})"


class SnapshotWorkerSignals(QObject):
    snapshot_ready = Signal(dict)
    ai_move_ready = Signal(str, str)
    eval_ready = Signal(str, dict)
    hint_ready = Signal(dict)
    status_changed = Signal(str)
    error = Signal(str)
    fair_play_blocked = Signal(str)


@dataclass(frozen=True, slots=True)
class _SnapshotCommand:
    kind: str
    payload: dict[str, Any]


def _recognize_board_image(
    recognizer: TemplateRecognizer,
    image: np.ndarray,
    preferred_orientation: Literal["white", "black"],
) -> dict[str, Any]:
    """Extract a valid chess position from an arbitrary board or screen image."""

    detected = recognizer.locate_board(image)
    if detected is not None:
        board_frame = detected.crop(image)
    else:
        board_frame = image

    starting_board = chess.Board()
    opening = recognizer.infer_opening_position(board_frame, max_plies=6)
    if opening is not None:
        already_matches = False
        if recognizer.calibrated:
            try:
                recognizer._orientation = opening.orientation
                probe_rec = recognizer.recognize(board_frame)
                already_matches = (
                    probe_rec.board_fen == opening.board_fen
                    and probe_rec.confidence >= 0.88
                )
            except RecognitionError:
                already_matches = False
        if not already_matches:
            metadata = recognizer.calibrate(
                board_frame,
                opening.fen,
                opening.orientation,
            )
            orientation: Literal["white", "black"] = str(metadata["orientation"])  # type: ignore[assignment]
            confidence = float(metadata["confidence"])
        else:
            orientation = opening.orientation
            confidence = probe_rec.confidence
        parsed = chess.Board(opening.fen)
        return {
            "fen": parsed.fen(),
            "board_fen": parsed.board_fen(),
            "orientation": orientation,
            "last_move": opening.moves_uci[-1] if opening.moves_uci else None,
            "confidence": confidence,
            "turn": "white" if parsed.turn == chess.WHITE else "black",
        }

    if recognizer.looks_like_standard_start(board_frame):
        inferred_ori = recognizer.infer_orientation_from_position(
            board_frame, starting_board
        )
        orientation = inferred_ori or preferred_orientation
        metadata = recognizer.calibrate(board_frame, chess.STARTING_FEN, orientation)
        orientation = str(metadata["orientation"])  # type: ignore[assignment]
        confidence = float(metadata["confidence"])
        return {
            "fen": chess.STARTING_FEN,
            "board_fen": starting_board.board_fen(),
            "orientation": orientation,
            "last_move": None,
            "confidence": confidence,
            "turn": "white",
        }

    recognizer._orientation = preferred_orientation
    recognizer.select_best_theme(board_frame, force_check=True, update_orientation=True)

    if not recognizer.calibrated:
        raise RecognitionError(
            "Chưa có mẫu quân cờ cho giao diện này. Hãy mở bàn cờ ở đầu ván (0–3 nước đầu) rồi chụp hoặc đồng bộ lần đầu."
        )

    def _read_for_current_orientation() -> tuple[Any, Any, Any, str]:
        with recognizer.frame_cache(board_frame):
            rec = recognizer.recognize(board_frame)
            col = recognizer.recognize_piece_colors(board_frame)
            occ = recognizer.recognize_occupancy(board_frame)
            repaired_fen = recognizer.repair_checked_king_board_fen(
                board_frame,
                rec.board_fen,
                occ.occupied,
                col.white,
                col.black,
            )
        return rec, col, occ, repaired_fen

    inferred_mid = recognizer.infer_midgame_orientation(board_frame)
    if inferred_mid in ("white", "black") and inferred_mid != recognizer.orientation:
        recognizer._orientation = inferred_mid

    recognition, colors, occupancy, candidate_board_fen = _read_for_current_orientation()

    if recognizer.should_flip_orientation(colors, candidate_board_fen):
        flipped: Literal["white", "black"] = (
            "black" if recognizer.orientation == "white" else "white"
        )
        recognizer._orientation = flipped
        recognition, colors, occupancy, candidate_board_fen = _read_for_current_orientation()

    if recognition.confidence < 0.50:
        raise RecognitionError(
            f"Độ tin cậy nhận diện quá thấp ({recognition.confidence * 100:.1f}%). Hãy chụp rõ bàn cờ hơn."
        )

    def _resolve_valid_board(b_fen: str, occ_bb: int, col_rec: Any) -> tuple[chess.Board | None, str | None]:
        with recognizer.frame_cache(board_frame):
            hl_move = (
                recognizer.infer_highlighted_transition(
                    board_frame,
                    occ_bb,
                    col_rec.white,
                    col_rec.black,
                )
                if col_rec.confidence >= 0.65
                else None
            )
            if hl_move is None:
                hl_move = recognizer.infer_highlighted_move(
                    board_frame,
                    b_fen,
                )

        last_uci: str | None = None
        default_first = chess.BLACK if recognizer.orientation == "black" else chess.WHITE
        try:
            probe_pos = chess.Board(f"{b_fen} w - - 0 1")
            w_king = probe_pos.king(chess.WHITE)
            b_king = probe_pos.king(chess.BLACK)
            w_in_check = w_king is not None and probe_pos.is_attacked_by(chess.BLACK, w_king)
            b_in_check = b_king is not None and probe_pos.is_attacked_by(chess.WHITE, b_king)
        except ValueError:
            w_in_check = False
            b_in_check = False

        if w_in_check and not b_in_check:
            if hl_move is not None:
                last_uci = hl_move[0]
            turns: tuple[chess.Color, ...] = (chess.WHITE, chess.BLACK)
        elif b_in_check and not w_in_check:
            if hl_move is not None:
                last_uci = hl_move[0]
            turns = (chess.BLACK, chess.WHITE)
        elif hl_move is not None:
            last_uci, moved_color = hl_move
            turns = (not moved_color, moved_color)
        else:
            turns = (default_first, not default_first)

        c_rights = _infer_castling_rights(b_fen)
        for cand_turn in turns:
            t_tok = "w" if cand_turn == chess.WHITE else "b"
            for r_tok in (c_rights, "-"):
                try:
                    pr = chess.Board(f"{b_fen} {t_tok} {r_tok} - 0 1")
                    if pr.is_valid():
                        return pr, last_uci
                except ValueError:
                    continue
        return None, last_uci

    valid_board, last_move_uci = _resolve_valid_board(
        candidate_board_fen, occupancy.occupied, colors
    )
    if valid_board is None:
        alt_ori: Literal["white", "black"] = (
            "black" if recognizer.orientation == "white" else "white"
        )
        recognizer._orientation = alt_ori
        alt_rec, alt_col, alt_occ, alt_fen = _read_for_current_orientation()
        if alt_rec.confidence >= 0.50:
            valid_board, last_move_uci = _resolve_valid_board(
                alt_fen, alt_occ.occupied, alt_col
            )
            if valid_board is not None:
                recognition = alt_rec

    if valid_board is None:
        raise RecognitionError(
            "Ảnh bàn cờ chưa tạo thành thế cờ hợp lệ. Hãy kiểm tra lại vùng chụp hoặc góc xoay bàn cờ."
        )

    return {
        "fen": valid_board.fen(),
        "board_fen": valid_board.board_fen(),
        "orientation": recognizer.orientation,
        "last_move": last_move_uci,
        "confidence": recognition.confidence,
        "turn": "white" if valid_board.turn == chess.WHITE else "black",
    }


class SnapshotPlayWorker:
    """Handles one-shot board recognition and Stockfish play/hints on a background thread."""

    def __init__(
        self,
        config: Settings,
        *,
        fair_play_guard: FairPlayGuard | NoOpFairPlayGuard | None = None,
    ) -> None:
        self.config = config
        self.signals = SnapshotWorkerSignals()
        self._fair_play_guard = (
            fair_play_guard
            if fair_play_guard is not None
            else create_default_fair_play_guard()
        )
        self._commands: queue.Queue[_SnapshotCommand] = queue.Queue()
        self._shutdown = threading.Event()
        self._engine = StockfishService(config)
        self._cancel_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._request_lock = threading.Lock()
        self._request_seq = 0
        self._thread = threading.Thread(
            target=self._run,
            name="chessai-snapshot-play-worker",
            daemon=True,
        )
        self._thread.start()

    def capture_auto(
        self,
        *,
        preferred_orientation: Literal["white", "black"] = "white",
        exclude_region: ScreenRegion | None = None,
    ) -> None:
        self._commands.put(
            _SnapshotCommand(
                "capture_auto",
                {
                    "preferred_orientation": preferred_orientation,
                    "exclude_region": exclude_region,
                },
            )
        )

    def capture_region(
        self,
        region: ScreenRegion,
        *,
        preferred_orientation: Literal["white", "black"] = "white",
    ) -> None:
        self._commands.put(
            _SnapshotCommand(
                "capture_region",
                {
                    "region": region,
                    "preferred_orientation": preferred_orientation,
                },
            )
        )

    def recognize_image(
        self,
        image: np.ndarray,
        *,
        preferred_orientation: Literal["white", "black"] = "white",
    ) -> None:
        self._commands.put(
            _SnapshotCommand(
                "recognize_image",
                {
                    "image": image,
                    "preferred_orientation": preferred_orientation,
                },
            )
        )

    def _next_request_generation(self) -> int:
        with self._request_lock:
            self._request_seq += 1
            return self._request_seq

    def _request_is_current(self, generation: object) -> bool:
        if generation is None:
            return True
        with self._request_lock:
            return int(generation) == self._request_seq

    def request_ai_move(
        self,
        fen: str,
        *,
        elo: int | None = None,
        movetime_ms: int = 350,
    ) -> None:
        generation = self._next_request_generation()
        self.cancel_engine()
        self._commands.put(
            _SnapshotCommand(
                "engine_move",
                {
                    "fen": fen,
                    "elo": elo,
                    "movetime_ms": movetime_ms,
                    "generation": generation,
                },
            )
        )

    def request_hint(
        self,
        fen: str,
        *,
        movetime_ms: int = 500,
        multipv: int = 3,
    ) -> None:
        generation = self._next_request_generation()
        self.cancel_engine()
        self._commands.put(
            _SnapshotCommand(
                "hint",
                {
                    "fen": fen,
                    "movetime_ms": movetime_ms,
                    "multipv": multipv,
                    "generation": generation,
                },
            )
        )

    def cancel_engine(self) -> None:
        with self._cancel_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._engine.stop_active_analysis()

    def close(self, timeout: float = 4.0) -> None:
        self._shutdown.set()
        self.cancel_engine()
        self._commands.put(_SnapshotCommand("shutdown", {}))
        self._thread.join(timeout=timeout)
        if hasattr(self._fair_play_guard, "close"):
            self._fair_play_guard.close()
        elif hasattr(self._fair_play_guard, "shutdown"):
            self._fair_play_guard.shutdown()

    @staticmethod
    def _grab(capturer: mss.mss, region: ScreenRegion) -> np.ndarray:
        bgra = np.asarray(capturer.grab(region.as_mss()))
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    @staticmethod
    def _grab_monitors(capturer: mss.mss) -> list[tuple[dict[str, int], np.ndarray]]:
        monitors: list[tuple[dict[str, int], np.ndarray]] = []
        for monitor in capturer.monitors[1:]:
            bgra = np.asarray(capturer.grab(monitor))
            monitors.append((dict(monitor), cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)))
        return monitors

    def _run(self) -> None:
        recognizer = TemplateRecognizer(self.config.calibration_path)
        if getattr(self._engine, "available", False):
            try:
                self._engine.start_sync()
            except Exception:
                pass
        try:
            while not self._shutdown.is_set():
                try:
                    command = self._commands.get(timeout=0.05)
                except queue.Empty:
                    continue

                if command.kind == "shutdown":
                    break

                if not recognizer.calibrated and self.config.calibration_path.exists():
                    try:
                        recognizer.load()
                    except CalibrationError:
                        pass

                if command.kind == "capture_auto":
                    self.signals.status_changed.emit("Đang tìm bàn cờ trên màn hình…")
                    exclude_region: ScreenRegion | None = command.payload.get("exclude_region")
                    preferred: Literal["white", "black"] = command.payload["preferred_orientation"]
                    try:
                        with mss.mss() as capturer:
                            best: tuple[float, ScreenRegion, np.ndarray] | None = None
                            for monitor, full_bgr in self._grab_monitors(capturer):
                                masked = _mask_region(full_bgr, monitor, exclude_region)
                                detected = recognizer.locate_board(masked)
                                if detected is None:
                                    continue
                                cand_region = ScreenRegion(
                                    monitor["left"] + detected.left,
                                    monitor["top"] + detected.top,
                                    detected.size,
                                    detected.size,
                                )
                                if best is None or detected.confidence > best[0]:
                                    best = (
                                        detected.confidence,
                                        cand_region,
                                        detected.crop(full_bgr),
                                    )
                        if best is None:
                            self.signals.error.emit(
                                "Không tìm thấy bàn cờ 8×8 trên màn hình. Thử dùng ✂ Kéo chọn hoặc Ctrl+V dán ảnh."
                            )
                            continue
                        verdict = self._fair_play_guard.check_region(
                            best[1].left,
                            best[1].top,
                            best[1].width,
                            best[1].height,
                            force=True,
                        )
                        if verdict.blocked:
                            self.signals.fair_play_blocked.emit(verdict.reason)
                            self.signals.error.emit(verdict.reason)
                            continue
                        payload = _recognize_board_image(recognizer, best[2], preferred)
                        self.signals.snapshot_ready.emit(payload)
                    except (OSError, CalibrationError, RecognitionError) as exc:
                        self.signals.error.emit(str(exc))

                elif command.kind == "capture_region":
                    region: ScreenRegion = command.payload["region"]
                    preferred = command.payload["preferred_orientation"]
                    verdict = self._fair_play_guard.check_region(
                        region.left,
                        region.top,
                        region.width,
                        region.height,
                        force=True,
                    )
                    if verdict.blocked:
                        self.signals.fair_play_blocked.emit(verdict.reason)
                        self.signals.error.emit(verdict.reason)
                        continue
                    self.signals.status_changed.emit("Đang đọc bàn cờ từ vùng đã chọn…")
                    try:
                        with mss.mss() as capturer:
                            image = self._grab(capturer, region)
                        payload = _recognize_board_image(recognizer, image, preferred)
                        self.signals.snapshot_ready.emit(payload)
                    except (OSError, CalibrationError, RecognitionError) as exc:
                        self.signals.error.emit(str(exc))

                elif command.kind == "recognize_image":
                    image = command.payload["image"]
                    preferred = command.payload["preferred_orientation"]
                    vx, vy, vw, vh = _get_virtual_screen_bounds()
                    verdict = self._fair_play_guard.check_region(
                        vx,
                        vy,
                        vw,
                        vh,
                        force=True,
                    )
                    if verdict.blocked:
                        self.signals.fair_play_blocked.emit(verdict.reason)
                        self.signals.error.emit(verdict.reason)
                        continue
                    self.signals.status_changed.emit("Đang nhận diện bàn cờ từ ảnh…")
                    try:
                        payload = _recognize_board_image(recognizer, image, preferred)
                        self.signals.snapshot_ready.emit(payload)
                    except (CalibrationError, RecognitionError) as exc:
                        self.signals.error.emit(str(exc))

                elif command.kind in {"engine_move", "hint"}:
                    generation = command.payload.get("generation")
                    if not self._request_is_current(generation):
                        continue
                    fen: str = command.payload["fen"]
                    cancel_event = threading.Event()
                    with self._cancel_lock:
                        self._active_cancel = cancel_event
                    try:
                        if command.kind == "engine_move":
                            result = self._engine.analyze_sync(
                                fen,
                                movetime_ms=int(command.payload["movetime_ms"]),
                                multipv=1,
                                cancel_event=cancel_event,
                                elo=command.payload.get("elo"),
                            )
                            best_move = result.get("best_move")
                            if (
                                best_move
                                and not cancel_event.is_set()
                                and self._request_is_current(generation)
                            ):
                                evaluation = result.get("evaluation")
                                if isinstance(evaluation, dict):
                                    self.signals.eval_ready.emit(fen, evaluation)
                                self.signals.ai_move_ready.emit(fen, str(best_move))
                        else:
                            result = self._engine.analyze_sync(
                                fen,
                                movetime_ms=int(command.payload["movetime_ms"]),
                                multipv=int(command.payload["multipv"]),
                                cancel_event=cancel_event,
                                elo=None,
                            )
                            if (
                                not cancel_event.is_set()
                                and self._request_is_current(generation)
                            ):
                                self.signals.hint_ready.emit(result)
                    except CancelledError:
                        continue
                    except EngineUnavailableError as exc:
                        if not cancel_event.is_set():
                            self.signals.error.emit(str(exc))
                    except Exception as exc:
                        if not cancel_event.is_set():
                            self.signals.error.emit(f"Lỗi Stockfish: {exc}")
                    finally:
                        with self._cancel_lock:
                            if self._active_cancel is cancel_event:
                                self._active_cancel = None
        finally:
            self._engine.close_sync()


class SnapshotPlayTab(QWidget):
    """Interactive tab for capturing a board snapshot and playing from that position."""

    def __init__(
        self,
        config: Settings,
        *,
        host_window: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._host_window = host_window
        self._selector: RegionSelector | None = None
        self._worker = SnapshotPlayWorker(config)
        self.session = SnapshotGameSession()
        self._ai_thinking = False
        self._has_snapshot = False
        self._hint_fen: str | None = None
        self._hint_depth = 0
        self._hint_suggestions: list[dict[str, Any]] = []
        self._autoplay_timer = QTimer(self)
        self._autoplay_timer.setSingleShot(True)
        self._autoplay_timer.setInterval(1000)
        self._autoplay_timer.timeout.connect(self._trigger_next_ai_move)

        self._build_ui()
        self._connect_signals()
        self._sync_ai_play_button()
        self._refresh_board()
        self._set_status(
            "Bấm 📷 Chụp bàn cờ, 📁 Tải ảnh lên hoặc Ctrl+V · Đấu với máy tự động đi"
        )

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        board_row = QHBoxLayout()
        board_row.setSpacing(6)
        self.eval_bar = EvalBarWidget()
        self.board = ChessBoardWidget()
        self.board.set_interactive(True)
        self.board.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        board_row.addWidget(self.eval_bar)
        board_row.addWidget(self.board, 1)
        layout.addLayout(board_row, 1)

        controls = QFrame()
        controls.setObjectName("card")
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(12, 10, 12, 11)
        controls_layout.setSpacing(8)

        capture_row = QHBoxLayout()
        capture_row.setSpacing(8)
        self.capture_button = QPushButton("📷 Chụp bàn cờ")
        self.capture_button.setObjectName("accentButton")
        self.capture_button.setMinimumHeight(38)
        self.capture_button.setToolTip(
            "Tự tìm bàn cờ trên màn hình và nhận diện thế cờ để chơi tiếp"
        )
        self.upload_button = QPushButton("📁 Tải ảnh lên")
        self.upload_button.setObjectName("primaryButton")
        self.upload_button.setMinimumHeight(38)
        self.upload_button.setToolTip("Chọn ảnh bàn cờ từ máy tính để nhận diện và chơi tiếp")
        self.expand_button = QPushButton("⋯ Mở rộng")
        self.expand_button.setCheckable(True)
        self.expand_button.setMinimumHeight(38)
        self.expand_button.setToolTip("Hiện / ẩn chế độ chơi, đổi lượt, xoay bàn và đặt lại")
        capture_row.addWidget(self.capture_button, 2)
        capture_row.addWidget(self.upload_button, 2)
        capture_row.addWidget(self.expand_button, 1)
        controls_layout.addLayout(capture_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.first_button = QPushButton("|‹")
        self.first_button.setObjectName("navButton")
        self.first_button.setMinimumHeight(34)
        self.first_button.setToolTip("Về nước đầu tiên")
        self.prev_button = QPushButton("‹")
        self.prev_button.setObjectName("navButton")
        self.prev_button.setMinimumHeight(34)
        self.prev_button.setToolTip("Quay lại nước đi trước đó")
        self.ai_play_button = QPushButton("▶")
        self.ai_play_button.setObjectName("navButton")
        self.ai_play_button.setCheckable(True)
        self.ai_play_button.setMinimumHeight(34)
        self.ai_play_button.setToolTip(
            "Chỉ dùng cho chế độ Máy tự đánh 2 bên (bật/tạm dừng)"
        )
        self.next_button = QPushButton("›")
        self.next_button.setObjectName("navButton")
        self.next_button.setMinimumHeight(34)
        self.next_button.setToolTip(
            "Tiến tới nước tiếp theo (hoặc cho máy đi 1 nước nếu đang bật Máy chơi)"
        )
        self.last_button = QPushButton("›|")
        self.last_button.setObjectName("navButton")
        self.last_button.setMinimumHeight(34)
        self.last_button.setToolTip("Đi tới nước mới nhất")
        for button in (
            self.first_button,
            self.prev_button,
            self.ai_play_button,
            self.next_button,
            self.last_button,
        ):
            action_row.addWidget(button, 1)
        controls_layout.addLayout(action_row)

        self.more_panel = QWidget()
        more_layout = QVBoxLayout(self.more_panel)
        more_layout.setContentsMargins(0, 2, 0, 0)
        more_layout.setSpacing(6)
        self.mode_combo = QComboBox()
        for label, mode_key in PLAY_MODE_OPTIONS:
            self.mode_combo.addItem(label, mode_key)
        more_layout.addWidget(self.mode_combo)

        extra_row = QHBoxLayout()
        extra_row.setSpacing(6)
        self.flip_turn_button = QPushButton("⇄ Đổi lượt")
        self.flip_board_button = QPushButton("⟳ Xoay bàn")
        self.reset_button = QPushButton("↺ Từ ảnh")
        for button in (
            self.flip_turn_button,
            self.flip_board_button,
            self.reset_button,
        ):
            extra_row.addWidget(button, 1)
        more_layout.addLayout(extra_row)
        self.more_panel.setVisible(False)
        controls_layout.addWidget(self.more_panel)
        layout.addWidget(controls)

        status_card = QFrame()
        status_card.setObjectName("statusCard")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(11, 8, 11, 8)
        status_layout.setSpacing(2)
        self.turn_label = QLabel("Trắng đến lượt · Nước 1")
        self.turn_label.setObjectName("turn")
        self.status_label = QLabel("")
        self.status_label.setObjectName("statusText")
        self.status_label.setWordWrap(True)
        status_layout.addWidget(self.turn_label)
        status_layout.addWidget(self.status_label)
        layout.addWidget(status_card)

        self._paste_shortcut = QShortcut(QKeySequence.StandardKey.Paste, self)
        self._paste_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)

    def _connect_signals(self) -> None:
        self.capture_button.clicked.connect(self._capture_auto)
        self.upload_button.clicked.connect(self._upload_image)
        self.expand_button.toggled.connect(self._toggle_more_panel)
        self.ai_play_button.toggled.connect(self._ai_play_toggled)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.first_button.clicked.connect(self._step_first)
        self.prev_button.clicked.connect(self._step_previous)
        self.next_button.clicked.connect(self._step_next)
        self.last_button.clicked.connect(self._step_last)
        self.flip_turn_button.clicked.connect(self._flip_turn)
        self.flip_board_button.clicked.connect(self._flip_board)
        self.reset_button.clicked.connect(self._reset_to_snapshot)
        self.board.square_clicked.connect(self._on_square_clicked)
        self.board.move_dropped.connect(self._on_move_dropped)
        self.board.right_clicked.connect(self._cancel_premove)
        self._paste_shortcut.activated.connect(self._paste_from_clipboard)

        signals = self._worker.signals
        signals.snapshot_ready.connect(self._snapshot_ready)
        signals.ai_move_ready.connect(self._ai_move_ready)
        signals.eval_ready.connect(self._eval_ready)
        signals.hint_ready.connect(self._hint_ready)
        signals.status_changed.connect(self._set_status)
        if hasattr(signals, "fair_play_blocked"):
            signals.fair_play_blocked.connect(self._on_fair_play_blocked)
        signals.error.connect(self._show_error)

    def on_tab_activated(self) -> None:
        if (
            not self.ai_play_button.isChecked()
            and not self._ai_thinking
            and not self.board._candidate_moves
            and not self.session.board.is_game_over(claim_draw=True)
        ):
            self._request_hints_if_needed()

    def _host(self) -> QWidget:
        return self._host_window or self.window()

    def _exclude_rect(self) -> ScreenRegion | None:
        host = self._host()
        mapper = getattr(host, "_to_physical_region", None)
        if callable(mapper):
            return mapper(host.frameGeometry())
        geom = host.frameGeometry()
        ratio = host.devicePixelRatioF() if hasattr(host, "devicePixelRatioF") else 1.0
        return ScreenRegion(
            round(geom.left() * ratio),
            round(geom.top() * ratio),
            max(1, round(geom.width() * ratio)),
            max(1, round(geom.height() * ratio)),
        )

    def _capture_auto(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self._worker.capture_auto(
            preferred_orientation=self.session.orientation,
            exclude_region=self._exclude_rect(),
        )

    def _upload_image(self) -> None:
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Chọn ảnh bàn cờ",
                "",
                "Ảnh (*.png *.jpg *.jpeg *.bmp *.webp);;Tất cả (*.*)",
                options=QFileDialog.Option.DontUseNativeDialog,
            )
        except TypeError:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Chọn ảnh bàn cờ",
                "",
                "Ảnh (*.png *.jpg *.jpeg *.bmp *.webp)",
            )
        if not file_path:
            return
        try:
            raw = np.fromfile(file_path, dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        except OSError:
            bgr = None
        if bgr is None or bgr.size == 0:
            self._show_error("Không đọc được file ảnh đã chọn.")
            return
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self._worker.recognize_image(
            bgr,
            preferred_orientation=self.session.orientation,
        )

    def _restore_host_window(self) -> None:
        self._host().show()

    def _snip_selected(self, rect: QRect) -> None:
        host = self._host()
        mapper = getattr(host, "_to_physical_region", None)
        if callable(mapper):
            region = mapper(rect)
        else:
            screen = QGuiApplication.screenAt(rect.center()) or QGuiApplication.primaryScreen()
            ratio = screen.devicePixelRatio() if screen else 1.0
            region = ScreenRegion(
                round(rect.left() * ratio),
                round(rect.top() * ratio),
                max(1, round(rect.width() * ratio)),
                max(1, round(rect.height() * ratio)),
            )
        host.show()
        self._worker.capture_region(
            region,
            preferred_orientation=self.session.orientation,
        )

    def _paste_from_clipboard(self) -> None:
        if not self.isVisible():
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is None:
            return
        image = clipboard.image()
        if image.isNull():
            self._show_error("Clipboard không có ảnh bàn cờ (Ctrl+V).")
            return
        bgr = _qimage_to_bgr(image)
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self._worker.recognize_image(
            bgr,
            preferred_orientation=self.session.orientation,
        )

    def _snapshot_ready(self, payload: dict[str, Any]) -> None:
        self._autoplay_timer.stop()
        self._ai_thinking = False
        self._has_snapshot = True
        orientation: Literal["white", "black"] = (
            "black" if payload.get("orientation") == "black" else "white"
        )
        self.session.load_position(
            str(payload["fen"]),
            orientation=orientation,
            last_move=payload.get("last_move"),
        )
        self.board.set_orientation(orientation)
        self._refresh_board()
        confidence = float(payload.get("confidence", 0)) * 100
        self._set_status(
            f"Đã chụp ván cờ ({confidence:.1f}%) · Chạm vào quân để đi"
        )
        self._maybe_trigger_engine_or_hint()

    def _on_square_clicked(self, square: str) -> None:
        if self.session.can_premove():
            sq = chess.parse_square(square)
            if self.session.premove_selected_square is not None:
                from_name = chess.square_name(self.session.premove_selected_square)
                if square != from_name:
                    status, _pm = self.session.queue_premove(from_name, square)
                    if status == "queued":
                        self._refresh_board()
                        self._set_status("Đã đặt premove (chuột phải để hủy)")
                        return
            piece = self.session.board.piece_at(sq)
            if piece is not None and piece.color == self.session.player_color():
                self.session.premove_selected_square = sq
            else:
                self.session.premove_selected_square = None
            self._refresh_board()
            return

        if self._ai_thinking:
            return
        if self.session.play_mode == "ai_both" and self.ai_play_button.isChecked():
            self._autoplay_timer.stop()
        board_before = self.session.board.copy(stack=False)
        action, move = self.session.select_or_move(square)
        if action == "needs_promotion":
            piece_type = self._choose_promotion()
            if piece_type is None:
                return
            action, move = self.session.select_or_move(square, promotion=piece_type)

        self._refresh_board()
        if action == "moved":
            if move is not None:
                play_sound(classify_move_sound(board_before, move, self.session.board))
            self._after_board_changed()

    def _on_move_dropped(self, from_square: str, to_square: str) -> None:
        if self.session.can_premove():
            status, _pm = self.session.queue_premove(from_square, to_square)
            self._refresh_board()
            if status == "queued":
                self._set_status("Đã đặt premove (chuột phải để hủy)")
            return

        if self._ai_thinking:
            return
        if self.session.play_mode == "ai_both" and self.ai_play_button.isChecked():
            self._autoplay_timer.stop()

        from_sq = chess.parse_square(from_square)
        piece = self.session.board.piece_at(from_sq)
        if piece is None or piece.color != self.session.board.turn:
            return
        board_before = self.session.board.copy(stack=False)
        self.session.selected_square = from_sq
        action, move = self.session.select_or_move(to_square)
        if action == "needs_promotion":
            piece_type = self._choose_promotion()
            if piece_type is None:
                self.session.selected_square = None
                self._refresh_board()
                return
            action, move = self.session.select_or_move(to_square, promotion=piece_type)

        self._refresh_board()
        if action == "moved":
            if move is not None:
                play_sound(classify_move_sound(board_before, move, self.session.board))
            self._after_board_changed()

    def _cancel_premove(self) -> None:
        if self.session.clear_premove():
            self._refresh_board()
            self._set_status("Đã hủy premove")

    def _choose_promotion(self) -> chess.PieceType | None:
        menu = QMenu(self)
        choices = (
            ("♕ Hậu", chess.QUEEN),
            ("♖ Xe", chess.ROOK),
            ("♗ Tượng", chess.BISHOP),
            ("♘ Mã", chess.KNIGHT),
        )
        actions = {menu.addAction(label): piece_type for label, piece_type in choices}
        chosen = menu.exec(QCursor.pos())
        return actions.get(chosen)

    def _after_board_changed(self) -> None:
        outcome = self.session.outcome_text()
        if outcome is not None:
            self._autoplay_timer.stop()
            self._ai_thinking = False
            self._refresh_board()
            self._set_status(outcome)
            return
        self._maybe_trigger_engine_or_hint()

    def _trigger_next_ai_move(self) -> None:
        if self.session.board.is_game_over(claim_draw=True):
            return
        self._ai_thinking = True
        elo = PLAY_MODE_ELO.get(self.session.play_mode)
        self._refresh_board()
        self._set_status("Stockfish đang suy nghĩ nước đi…")
        self._worker.request_ai_move(self.session.board.fen(), elo=elo)

    def _is_engine_auto_active(self) -> bool:
        if self.session.play_mode == "ai_both":
            return self.ai_play_button.isChecked()
        return True

    def _sync_ai_play_button(self) -> None:
        is_ai_both = self.session.play_mode == "ai_both"
        self.ai_play_button.setEnabled(is_ai_both)
        if not is_ai_both:
            self.ai_play_button.blockSignals(True)
            self.ai_play_button.setChecked(False)
            self.ai_play_button.setText("▶")
            self.ai_play_button.blockSignals(False)
            self.session.ai_play_enabled = False
            self.ai_play_button.setToolTip(
                "Chỉ dùng cho chế độ Máy tự đánh 2 bên"
            )
        else:
            self.ai_play_button.setText("⏸" if self.ai_play_button.isChecked() else "▶")
            self.ai_play_button.setToolTip(
                "Bật / tạm dừng chế độ 2 máy đối đầu nhau"
            )

    def _request_hints_if_needed(self) -> None:
        if self._is_engine_auto_active():
            return
        if self.session.board.is_game_over(claim_draw=True):
            return
        self._worker.request_hint(
            self.session.board.fen(),
            movetime_ms=800,
            multipv=4,
        )

    def _toggle_more_panel(self, expanded: bool) -> None:
        self.more_panel.setVisible(expanded)
        self.expand_button.setText("▴ Thu gọn" if expanded else "⋯ Mở rộng")

    def _maybe_trigger_engine_or_hint(self) -> None:
        outcome = self.session.outcome_text()
        if outcome is not None:
            self._autoplay_timer.stop()
            self._ai_thinking = False
            self._refresh_board()
            self._set_status(outcome)
            return
        if self.session.is_ai_turn() and not self.session.can_step_next():
            self._trigger_next_ai_move()
        elif not self._is_engine_auto_active():
            self._request_hints_if_needed()

    def _ai_move_ready(self, fen: str, move_uci: str) -> None:
        self._ai_thinking = False
        if self.session.board.fen() != fen:
            self._refresh_board()
            return
        board_before = self.session.board.copy(stack=False)
        move = self.session.apply_engine_move(move_uci)
        self._refresh_board()
        if move is None:
            return
        play_sound(classify_move_sound(board_before, move, self.session.board))
        outcome = self.session.outcome_text()
        if outcome is not None:
            self.session.clear_premove()
            self._autoplay_timer.stop()
            self._refresh_board()
            self._set_status(outcome)
            return

        if self.session.queued_premove is not None:
            pre_before = self.session.board.copy(stack=False)
            premove = self.session.try_execute_premove()
            self._refresh_board()
            if premove is not None:
                play_sound(classify_move_sound(pre_before, premove, self.session.board))
                self._after_board_changed()
                return
            self._set_status(f"Máy đi {move.uci()} · Premove bị hủy vì không hợp lệ")
            return

        if self.ai_play_button.isChecked() and self.session.play_mode == "ai_both":
            self._set_status(f"Máy đi {move.uci()} · Nước tiếp theo sau 1 giây…")
            self._autoplay_timer.start()
        else:
            self._set_status(f"Máy đi {move.uci()} · Đến lượt bạn")

    def _eval_ready(self, fen: str, evaluation: dict[str, Any]) -> None:
        if fen == self.session.board.fen() and isinstance(evaluation, dict):
            self.eval_bar.set_evaluation(evaluation)

    def _hint_ready(self, analysis: dict[str, Any]) -> None:
        if self._is_engine_auto_active():
            return
        fen = str(analysis.get("fen") or "")
        if fen != self.session.board.fen():
            return
        depth = int(analysis.get("depth") or 0)
        same_hint_fen = fen == self._hint_fen
        if depth and same_hint_fen and depth < self._hint_depth:
            return
        evaluation = analysis.get("evaluation")
        if evaluation is None:
            raw = list(analysis.get("suggestions") or [])
            if raw and isinstance(raw[0], dict):
                evaluation = raw[0].get("evaluation")
        if isinstance(evaluation, dict):
            self.eval_bar.set_evaluation(evaluation)
        raw_suggestions = list(analysis.get("suggestions") or [])
        if not raw_suggestions and analysis.get("best_move"):
            raw_suggestions = [{"move": analysis.get("best_move"), "category": "best"}]
        valid_categories = {"best", "good", "brilliant"}
        legal_suggestions: list[dict[str, Any]] = []
        used_moves: set[str] = set()
        for raw in raw_suggestions:
            if not isinstance(raw, dict):
                continue
            raw_move = raw.get("move")
            if not raw_move:
                continue
            try:
                move = chess.Move.from_uci(str(raw_move))
            except ValueError:
                continue
            normalized = move.uci()
            category = str(raw.get("category") or "good")
            if category not in valid_categories or normalized in used_moves:
                continue
            if move in self.session.board.legal_moves:
                entry = dict(raw)
                entry["move"] = normalized
                entry["category"] = category
                legal_suggestions.append(entry)
                used_moves.add(normalized)
            if len(legal_suggestions) >= 4:
                break
        legal_suggestions = stabilize_move_suggestions(
            self._hint_suggestions if same_hint_fen else [],
            legal_suggestions,
        )
        self._hint_fen = fen
        if depth:
            self._hint_depth = depth
        elif not same_hint_fen:
            self._hint_depth = 0
        self._hint_suggestions = legal_suggestions
        self.board.set_move_suggestions(legal_suggestions)

    def _ai_play_toggled(self, checked: bool) -> None:
        if self.session.play_mode != "ai_both":
            self._sync_ai_play_button()
            return
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self.session.ai_play_enabled = checked
        if not checked:
            self.session.clear_premove()
        if checked:
            self.ai_play_button.setText("⏸")
            self._hint_fen = None
            self._hint_depth = 0
            self._hint_suggestions = []
            self.board.set_best_move(None)
            self._refresh_board()
            if self.session.is_ai_turn() and not self.session.can_step_next():
                self._trigger_next_ai_move()
            else:
                self._set_status(
                    "2 máy đối đầu đang bật · Đang tự động đi"
                )
        else:
            self.ai_play_button.setText("▶")
            self._refresh_board()
            self._set_status("Đã tạm dừng 2 máy đối đầu · Có thể bấm ‹ › xem lại")
            self._request_hints_if_needed()

    def _mode_changed(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self.session.play_mode = str(self.mode_combo.currentData() or "ai_1700")
        self._sync_ai_play_button()
        self._refresh_board()
        self._maybe_trigger_engine_or_hint()

    def _step_first(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        moved = False
        while self.session.can_step_previous():
            if self.session.step_previous() is None:
                break
            moved = True
        self._refresh_board()
        if not moved:
            return
        if self._is_engine_auto_active():
            self._set_status("Đã về nước đầu tiên · Bấm › để đi tiếp")
        else:
            self._set_status("Đã về nước đầu tiên · Đang tính gợi ý…")
            self._request_hints_if_needed()

    def _step_last(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        moved = False
        while self.session.can_step_next():
            if self.session.step_next() is None:
                break
            moved = True
        self._refresh_board()
        if not moved:
            return
        if not self._is_engine_auto_active():
            self._set_status("Đã tới nước mới nhất · Đang tính gợi ý…")
            self._request_hints_if_needed()
        elif (
            self.session.is_ai_turn()
            and self.session.play_mode != "ai_both"
        ):
            self._trigger_next_ai_move()
        else:
            self._set_status("Đã tới nước mới nhất")

    def _step_previous(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        move = self.session.step_previous()
        self._refresh_board()
        if move is None:
            return
        if self._is_engine_auto_active():
            self._set_status("Đã lùi 1 nước · Bấm › để đi tiếp hoặc đi nước mới")
        else:
            self._set_status("Đã lùi 1 nước · Đang tính gợi ý…")
            self._request_hints_if_needed()

    def _step_next(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        if self.session.can_step_next():
            move = self.session.step_next()
            self._refresh_board()
            if move is None:
                return
            if not self._is_engine_auto_active():
                self._set_status("Đã tiến 1 nước · Đang tính gợi ý…")
                self._request_hints_if_needed()
            elif (
                not self.session.can_step_next()
                and self.session.is_ai_turn()
                and self.session.play_mode != "ai_both"
            ):
                self._trigger_next_ai_move()
            else:
                self._set_status("Đã tiến 1 nước")
            return

        if (
            self._is_engine_auto_active()
            and not self.session.board.is_game_over(claim_draw=True)
        ):
            self._trigger_next_ai_move()

    def _flip_turn(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        try:
            self.session.toggle_turn()
        except ValueError as exc:
            self._show_error(str(exc))
            return
        self._refresh_board()
        self._set_status("Đã đổi lượt đi")
        self._maybe_trigger_engine_or_hint()

    def _flip_board(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        new_ori: Literal["white", "black"] = (
            "black" if self.session.orientation == "white" else "white"
        )
        self.session.orientation = new_ori
        self.board.set_orientation(new_ori)
        self._refresh_board()
        self._maybe_trigger_engine_or_hint()

    def _reset_to_snapshot(self) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self.session.reset_to_snapshot()
        self._refresh_board()
        self._set_status("Đã đưa bàn cờ về thế lúc chụp ảnh")
        self._maybe_trigger_engine_or_hint()

    def _refresh_board(self) -> None:
        current_fen = self.session.board.fen()
        if self._hint_fen is not None and self._hint_fen != current_fen:
            self._hint_fen = None
            self._hint_depth = 0
            self._hint_suggestions = []
        self.board.set_position(
            self.session.board.board_fen(),
            last_move=self.session.last_move_uci,
            best_move=None,
        )
        if (
            not self._is_engine_auto_active()
            and self._hint_fen == current_fen
            and self._hint_suggestions
        ):
            self.board.set_move_suggestions(self._hint_suggestions)
        self.eval_bar.set_orientation(self.session.orientation)
        self.board.set_check_square(self.session.checked_king_square())
        if self.session.queued_premove is not None:
            self.board.set_queued_premove(
                self.session.queued_premove[0], self.session.queued_premove[1]
            )
        else:
            self.board.set_queued_premove(None)

        if self.session.selected_square is not None:
            empty_targets, capture_targets = self.session.legal_targets_for(
                self.session.selected_square
            )
            self.board.set_selection(
                chess.square_name(self.session.selected_square),
                empty_targets,
                capture_targets,
            )
        elif self.session.premove_selected_square is not None:
            self.board.set_selection(
                chess.square_name(self.session.premove_selected_square),
                self.session.premove_targets_for(self.session.premove_selected_square),
                set(),
            )
        else:
            self.board.set_selection(None)

        side = "Trắng" if self.session.board.turn == chess.WHITE else "Đen"
        self.turn_label.setText(
            f"{side} đến lượt · Nước {self.session.board.fullmove_number}"
        )
        self.first_button.setEnabled(self.session.can_step_previous())
        self.prev_button.setEnabled(self.session.can_step_previous())
        can_next = self.session.can_step_next() or (
            self._is_engine_auto_active()
            and not self.session.board.is_game_over(claim_draw=True)
            and not self._ai_thinking
        )
        self.next_button.setEnabled(can_next)
        self.last_button.setEnabled(self.session.can_step_next())
        self.reset_button.setEnabled(
            self._has_snapshot
            or self.session.can_step_previous()
            or self.session.can_step_next()
        )

    def _set_status(self, message: str) -> None:
        self.status_label.setProperty("error", False)
        self.status_label.setText(message)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def _on_fair_play_blocked(self, _reason: str) -> None:
        self._autoplay_timer.stop()
        self._worker.cancel_engine()
        self._ai_thinking = False
        self._hint_fen = None
        self._hint_depth = 0
        self._hint_suggestions = []
        self.session.clear_premove()
        self.board.set_move_suggestions([])
        self.eval_bar.set_evaluation(None)

    def _show_error(self, message: str) -> None:
        self._autoplay_timer.stop()
        self._ai_thinking = False
        self._refresh_board()
        self.status_label.setProperty("error", True)
        self.status_label.setText(message)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def close_worker(self) -> None:
        self._autoplay_timer.stop()
        if self._selector is not None:
            self._selector.close()
            self._selector.deleteLater()
            self._selector = None
        self._worker.close()
