from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any

import chess
import chess.engine

from app.config import Settings


logger = logging.getLogger(__name__)


class EngineUnavailableError(RuntimeError):
    pass


class StockfishService:
    """Keeps one Stockfish process alive and serializes UCI operations."""

    def __init__(self, config: Settings) -> None:
        self._config = config
        self._path: Path | None = config.resolve_stockfish()
        self._engine: chess.engine.SimpleEngine | None = None
        self._engine_lock = threading.RLock()
        self._active_analysis_lock = threading.Lock()
        self._active_analysis: chess.engine.SimpleAnalysisResult | None = None
        self._analysis_lock = asyncio.Lock()
        self._configured_elo: int | None = None

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def available(self) -> bool:
        return self._path is not None

    @property
    def running(self) -> bool:
        return self._engine is not None

    async def start(self) -> None:
        if not self.available:
            raise EngineUnavailableError(
                "Không tìm thấy Stockfish. Chạy scripts/install-stockfish.ps1 hoặc đặt "
                "CHESSAI_STOCKFISH_PATH."
            )
        await asyncio.to_thread(self.start_sync)

    def start_sync(self) -> None:
        with self._engine_lock:
            if self._engine is not None:
                return
            assert self._path is not None
            logger.info("Starting Stockfish from %s", self._path)
            try:
                popen_kwargs: dict[str, Any] = {"timeout": 10}
                if sys.platform == "win32":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                engine = chess.engine.SimpleEngine.popen_uci(
                    str(self._path), **popen_kwargs
                )
                engine.configure(
                    {
                        "Threads": self._config.stockfish_threads,
                        "Hash": self._config.stockfish_hash_mb,
                    }
                )
                self._configured_elo = None
                self._engine = engine
            except (OSError, chess.engine.EngineError) as exc:
                raise EngineUnavailableError(f"Không thể khởi động Stockfish: {exc}") from exc

    async def analyze(
        self,
        fen: str,
        *,
        movetime_ms: int | None = None,
        multipv: int | None = None,
    ) -> dict[str, Any]:
        board = chess.Board(fen)
        time_ms = movetime_ms or self._config.default_movetime_ms
        pv_count = multipv or self._config.default_multipv
        analysis_id = uuid.uuid4().hex

        async with self._analysis_lock:
            if self._engine is None:
                await self.start()
            return await asyncio.to_thread(
                self.analyze_board_sync,
                board,
                time_ms,
                pv_count,
                analysis_id,
            )

    def analyze_sync(
        self,
        fen: str,
        *,
        movetime_ms: int | None = None,
        multipv: int | None = None,
        cancel_event: threading.Event | None = None,
        elo: int | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError()
        if self._engine is None:
            self.start_sync()
        return self.analyze_board_sync(
            chess.Board(fen),
            movetime_ms or self._config.default_movetime_ms,
            multipv or self._config.default_multipv,
            uuid.uuid4().hex,
            cancel_event=cancel_event,
            elo=elo,
        )

    def analyze_board_sync(
        self,
        board: chess.Board,
        movetime_ms: int,
        multipv: int,
        analysis_id: str,
        *,
        cancel_event: threading.Event | None = None,
        elo: int | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        legal_move_count = board.legal_moves.count()
        primary_multipv = max(1, min(multipv, legal_move_count))
        with self._engine_lock:
            if self._engine is None:
                raise EngineUnavailableError("Stockfish chưa chạy")
            try:
                if elo != self._configured_elo and "UCI_LimitStrength" in self._engine.options:
                    if elo is None:
                        self._engine.configure({"UCI_LimitStrength": False})
                    else:
                        clamped = max(1320, min(3190, int(elo)))
                        self._engine.configure(
                            {"UCI_LimitStrength": True, "UCI_Elo": clamped}
                        )
                    self._configured_elo = elo
                infos = self._collect_infos_locked(
                    board,
                    movetime_ms=movetime_ms,
                    multipv=primary_multipv,
                    cancel_event=cancel_event,
                )
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
                self._engine = None
                self._configured_elo = None
                raise EngineUnavailableError(f"Stockfish dừng khi đang phân tích: {exc}") from exc

        if isinstance(infos, dict):
            infos = [infos]

        lines = [self._serialize_line(board, rank + 1, info) for rank, info in enumerate(infos)]
        best = lines[0] if lines else None
        best_move_quality, quality_reason = self._classify_best_move_quality(
            board,
            lines,
        )
        suggestions = self._build_move_suggestions(
            board,
            lines,
            best_move_quality=best_move_quality,
            quality_reason=quality_reason,
        )
        return {
            "type": "analysis",
            "analysis_id": analysis_id,
            "fen": board.fen(),
            "best_move": best["move"] if best else None,
            "san": best["san"] if best else None,
            "evaluation": best["evaluation"] if best else None,
            "depth": best["depth"] if best else None,
            "nodes": best["nodes"] if best else None,
            "pv": best["pv"] if best else [],
            "lines": lines,
            "best_move_quality": best_move_quality,
            "quality_reason": quality_reason,
            "suggestions": suggestions,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def _collect_infos_locked(
        self,
        board: chess.Board,
        *,
        movetime_ms: int,
        multipv: int,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError()
        assert self._engine is not None
        analysis = self._engine.analysis(
            board,
            chess.engine.Limit(time=max(1, movetime_ms) / 1000),
            multipv=max(1, multipv),
            info=chess.engine.INFO_ALL,
        )
        with self._active_analysis_lock:
            self._active_analysis = analysis
        try:
            # Cancellation may have arrived while the UCI search was starting,
            # before stop_active_analysis could see its result handle.
            if cancel_event is not None and cancel_event.is_set():
                analysis.stop()
            analysis.wait()
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError()
            infos = analysis.multipv
        finally:
            with self._active_analysis_lock:
                if self._active_analysis is analysis:
                    self._active_analysis = None
        return [infos] if isinstance(infos, dict) else list(infos)

    def stop_active_analysis(self) -> None:
        """Stop the current search so a newer board position can take priority."""

        with self._active_analysis_lock:
            analysis = self._active_analysis
        if analysis is None:
            return
        try:
            analysis.stop()
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError):
            # The normal race is that Stockfish reached its limit between
            # reading the reference and sending the stop command.
            pass

    @staticmethod
    def _serialize_line(board: chess.Board, rank: int, info: dict[str, Any]) -> dict[str, Any]:
        pv_moves: list[chess.Move] = info.get("pv", [])
        pv_uci = [move.uci() for move in pv_moves]
        move = pv_moves[0] if pv_moves else None
        san = board.san(move) if move and move in board.legal_moves else None

        score = info.get("score")
        evaluation: dict[str, int | str] | None = None
        if score is not None:
            relative = score.pov(chess.WHITE)
            if relative.is_mate():
                evaluation = {"type": "mate", "value": relative.mate() or 0}
            else:
                evaluation = {"type": "cp", "value": relative.score() or 0}

        return {
            "rank": rank,
            "move": move.uci() if move else None,
            "san": san,
            "evaluation": evaluation,
            "depth": info.get("depth"),
            "seldepth": info.get("seldepth"),
            "nodes": info.get("nodes"),
            "nps": info.get("nps"),
            "pv": pv_uci,
        }

    @classmethod
    def _classify_best_move_quality(
        cls,
        board: chess.Board,
        lines: list[dict[str, Any]],
    ) -> tuple[str, str | None]:
        """Mark only decisive, well-supported engine choices as brilliant.

        Rank two and three are ordinary/good alternatives. Rank one remains
        the green best move unless a sufficiently deep MultiPV search says it
        is the sole move that preserves or creates a decisive continuation.
        """

        if len(lines) < 2 or not lines[0].get("move"):
            return "best", None
        depth = min(
            int(lines[0].get("depth") or 0),
            int(lines[1].get("depth") or 0),
        )
        # Shallow MultiPV iterations are noisy: a normal forcing reply can look
        # decisive for one search and collapse on the next. Brilliant therefore
        # needs a search deep enough that the ranking has settled.
        if depth < 16:
            return "best", None

        top_score = cls._score_for_side_to_move(board, lines[0].get("evaluation"))
        second_score = cls._score_for_side_to_move(
            board,
            lines[1].get("evaluation"),
        )
        if top_score is None or second_score is None:
            return "best", None

        if top_score >= 90_000 and second_score < 90_000:
            return "brilliant", "Nước duy nhất tạo chuỗi chiếu hết bắt buộc"

        gap = top_score - second_score
        # A mere forcing sequence (checks and recaptures that win material) is
        # normal chess, not a brilliant move. Keep the label for a real sacrifice
        # that keeps a decisive evaluation and a forcing continuation.
        forcing = cls._is_forcing_line(board, lines[0].get("pv") or [])
        sacrifice = cls._is_sacrifice(board, str(lines[0]["move"]))

        if sacrifice and forcing and top_score >= 150 and gap >= 200:
            return "brilliant", "Hy sinh chính xác tạo khác biệt quyết định"
        return "best", None

    @classmethod
    def _build_move_suggestions(
        cls,
        board: chess.Board,
        lines: list[dict[str, Any]],
        *,
        best_move_quality: str,
        quality_reason: str | None,
    ) -> list[dict[str, Any]]:
        """Return up to three top-tier choices, then up to three good alternatives."""

        if not lines or not lines[0].get("move"):
            return []

        best_score = cls._score_for_side_to_move(board, lines[0].get("evaluation"))
        top: list[dict[str, Any]] = []
        good: list[dict[str, Any]] = []
        used: set[str] = set()
        has_brilliant = best_move_quality == "brilliant"
        for index, line in enumerate(lines):
            move = line.get("move")
            if not move or move in used:
                continue
            score = cls._score_for_side_to_move(board, line.get("evaluation"))
            loss = 0 if index == 0 else None
            if score is not None and best_score is not None:
                loss = max(0, best_score - score)
            if loss is None or loss > 100:
                continue

            reason = None
            if index == 0 and has_brilliant:
                category, reason = "brilliant", quality_reason
            elif (
                not has_brilliant
                and len(top) < 3
                and 0 < index
                and loss <= 35
                and score is not None and score >= 150
                and int(line.get("depth") or 0) >= 16
                and cls._is_sacrifice(board, move)
                and cls._is_forcing_line(board, line.get("pv") or [])
            ):
                category, reason = "brilliant", "Hy sinh buộc, gần như ngang nước máy tốt nhất"
                has_brilliant = True
            elif loss <= 20 and len(top) < 3:
                category = "best"
            elif loss > 0 and len(good) < 3:
                category = "good"
            else:
                continue

            group = good if category == "good" else top
            group.append({
                "move": move,
                "san": line.get("san"),
                "category": category,
                "evaluation": line.get("evaluation"),
                "depth": line.get("depth"),
                "loss_cp": loss,
                "reason": reason,
            })
            used.add(move)

        return top + good

    @staticmethod
    def _score_for_side_to_move(
        board: chess.Board,
        evaluation: dict[str, Any] | None,
    ) -> int | None:
        if not evaluation:
            return None
        value = int(evaluation.get("value", 0))
        sign = 1 if board.turn == chess.WHITE else -1
        if evaluation.get("type") == "mate":
            relative_mate = value * sign
            if relative_mate > 0:
                return 100_000 - min(9_000, abs(relative_mate) * 100)
            if relative_mate < 0:
                return -100_000 + min(9_000, abs(relative_mate) * 100)
            return 0
        return value * sign

    @staticmethod
    def _is_sacrifice(board: chess.Board, move_uci: str) -> bool:
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return False
        if move not in board.legal_moves:
            return False
        piece = board.piece_at(move.from_square)
        if piece is None:
            return False
        values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 20,
        }
        captured = board.piece_at(move.to_square)
        captured_value = values.get(captured.piece_type, 0) if captured else 0
        moved_value = values.get(piece.piece_type, 0)
        if moved_value < captured_value + 2:
            return False

        after = board.copy(stack=False)
        after.push(move)
        return any(
            reply.to_square == move.to_square and after.is_capture(reply)
            for reply in after.legal_moves
        )

    @staticmethod
    def _is_forcing_line(board: chess.Board, pv: list[str]) -> bool:
        position = board.copy(stack=False)
        forcing_moves = 0
        for uci in pv[:5]:
            try:
                move = chess.Move.from_uci(str(uci))
            except ValueError:
                break
            if move not in position.legal_moves:
                break
            if (
                position.gives_check(move)
                or position.is_capture(move)
                or move.promotion is not None
            ):
                forcing_moves += 1
            position.push(move)
        return forcing_moves >= 2

    async def close(self) -> None:
        await asyncio.to_thread(self.close_sync)

    def close_sync(self) -> None:
        self.stop_active_analysis()
        with self._engine_lock:
            if self._engine is None:
                return
            try:
                self._engine.quit()
            except (OSError, chess.engine.EngineError):
                logger.exception("Stockfish did not exit cleanly")
            finally:
                self._engine = None
                self._configured_elo = None

    def status(self) -> dict[str, object]:
        return {
            "available": self.available,
            "running": self.running,
            "path": str(self.path) if self.path else None,
            "threads": self._config.stockfish_threads,
            "hash_mb": self._config.stockfish_hash_mb,
        }

