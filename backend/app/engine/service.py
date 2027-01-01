from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError, TimeoutError as FuturesTimeoutError
import ctypes
from ctypes import wintypes
import logging
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

import chess
import chess.engine

from app.config import Settings


logger = logging.getLogger(__name__)

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


if sys.platform == "win32":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE

    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL

    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE

    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


class _Win32KillOnCloseJob:
    """Win32 Job Object ensuring child Stockfish processes die if parent exits/crashes."""

    def __init__(self) -> None:
        self._handle: int | None = None
        self._lock = threading.Lock()
        if sys.platform != "win32":
            return
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle:
            logger.debug(
                "CreateJobObjectW failed (winerr=%s)", ctypes.get_last_error()
            )
            return
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _kernel32.SetInformationJobObject(
            wintypes.HANDLE(handle),
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            wintypes.DWORD(ctypes.sizeof(info)),
        )
        if not ok:
            logger.debug(
                "SetInformationJobObject failed (winerr=%s)", ctypes.get_last_error()
            )
            _kernel32.CloseHandle(wintypes.HANDLE(handle))
            return
        self._handle = int(handle)

    @property
    def is_open(self) -> bool:
        return self._handle is not None and self._handle != 0

    def assign_pid(self, pid: int) -> bool:
        if sys.platform != "win32" or pid <= 0:
            return False
        with self._lock:
            if not self._handle:
                return False
            proc_handle = _kernel32.OpenProcess(
                PROCESS_SET_QUOTA | PROCESS_TERMINATE,
                False,
                wintypes.DWORD(pid),
            )
            if not proc_handle:
                logger.debug(
                    "OpenProcess(%s) for job assignment failed (winerr=%s)",
                    pid,
                    ctypes.get_last_error(),
                )
                return False
            try:
                ok = bool(
                    _kernel32.AssignProcessToJobObject(
                        wintypes.HANDLE(self._handle),
                        wintypes.HANDLE(proc_handle),
                    )
                )
                if not ok:
                    logger.debug(
                        "AssignProcessToJobObject(pid=%s) skipped (winerr=%s)",
                        pid,
                        ctypes.get_last_error(),
                    )
                return ok
            finally:
                _kernel32.CloseHandle(wintypes.HANDLE(proc_handle))

    def close(self) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            handle = self._handle
            self._handle = None
            if handle:
                _kernel32.CloseHandle(wintypes.HANDLE(handle))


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
        self._job: _Win32KillOnCloseJob | None = None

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

    @staticmethod
    def _extract_engine_pid(engine: Any) -> int | None:
        transport = getattr(engine, "transport", None)
        if transport is None:
            protocol = getattr(engine, "protocol", None)
            transport = getattr(protocol, "transport", None)
        if transport is None:
            return None
        get_pid = getattr(transport, "get_pid", None)
        if not callable(get_pid):
            return None
        try:
            raw_pid = get_pid()
            pid = int(raw_pid) if raw_pid is not None else 0
            return pid if pid > 0 else None
        except (TypeError, ValueError, OSError):
            return None

    def _attach_engine_to_job(self, engine: Any) -> None:
        if sys.platform != "win32":
            return
        pid = self._extract_engine_pid(engine)
        if pid is None:
            return
        if self._job is None or not self._job.is_open:
            self._job = _Win32KillOnCloseJob()
        self._job.assign_pid(pid)

    @staticmethod
    def _force_close_engine(engine: Any) -> None:
        close_fn = getattr(engine, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                logger.debug("Engine close() raised during cleanup", exc_info=True)
        transport = getattr(engine, "transport", None)
        if transport is None:
            protocol = getattr(engine, "protocol", None)
            transport = getattr(protocol, "transport", None)
        if transport is not None:
            kill_fn = getattr(transport, "kill", None)
            close_tr = getattr(transport, "close", None)
            try:
                returncode = getattr(transport, "get_returncode", lambda: None)()
                if returncode is None and callable(kill_fn):
                    kill_fn()
            except Exception:
                pass
            if callable(close_tr):
                try:
                    close_tr()
                except Exception:
                    pass

    def _ensure_engine(self) -> chess.engine.SimpleEngine:
        with self._engine_lock:
            if self._engine is not None:
                return self._engine
            if self._path is None:
                raise EngineUnavailableError(
                    "Không tìm thấy Stockfish. Chạy scripts/install-stockfish.ps1 hoặc đặt "
                    "CHESSAI_STOCKFISH_PATH."
                )
            logger.info("Starting Stockfish from %s", self._path)
            try:
                popen_kwargs: dict[str, Any] = {"timeout": 10}
                if sys.platform == "win32":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                engine = chess.engine.SimpleEngine.popen_uci(
                    str(self._path), **popen_kwargs
                )
                self._attach_engine_to_job(engine)
                try:
                    engine.configure(
                        {
                            "Threads": self._config.stockfish_threads,
                            "Hash": self._config.stockfish_hash_mb,
                        }
                    )
                except BaseException:
                    self._force_close_engine(engine)
                    raise
                self._configured_elo = None
                self._engine = engine
                return engine
            except (OSError, chess.engine.EngineError) as exc:
                raise EngineUnavailableError(f"Không thể khởi động Stockfish: {exc}") from exc

    def start_sync(self) -> None:
        self._ensure_engine()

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
                dead_engine = self._engine
                self._engine = None
                self._configured_elo = None
                if dead_engine is not None:
                    self._force_close_engine(dead_engine)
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
        if depth < 16:
            return "best", None

        top_score = cls._score_for_side_to_move(board, lines[0].get("evaluation"))
        second_score = cls._score_for_side_to_move(
            board,
            lines[1].get("evaluation"),
        )
        if top_score is None or second_score is None:
            return "best", None

        sacrifice = cls._is_sacrifice(
            board,
            str(lines[0]["move"]),
            lines[0].get("pv") or [],
        )
        if not sacrifice:
            return "best", None

        if top_score >= 90_000 and second_score < 90_000:
            return "brilliant", "Thí quân ép chiếu hết bắt buộc"

        if top_score >= -15 and second_score < 400:
            if top_score >= 80 and (
                top_score - second_score >= 60 or second_score <= 30
            ):
                return "brilliant", "Thí quân chính xác tạo ưu thế quyết định"
            if top_score >= -15 and second_score <= -150:
                return "brilliant", "Thí quân thiên tài cứu ván cờ"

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
                and loss <= 25
                and score is not None and score >= 150
                and best_score is not None
                and best_score < 600
                and int(line.get("depth") or 0) >= 16
                and cls._is_sacrifice(board, move, line.get("pv") or [])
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

    @classmethod
    def _is_sacrifice(
        cls,
        board: chess.Board,
        move_uci: str,
        pv: list[str] | tuple[str, ...] | None = (),
    ) -> bool:
        values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 20,
        }
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return False
        if move not in board.legal_moves:
            return False

        piece = board.piece_at(move.from_square)
        if piece is None or piece.piece_type in (chess.PAWN, chess.KING):
            return False

        mover = board.turn
        captured = board.piece_at(move.to_square)
        captured_value = values.get(captured.piece_type, 0) if captured else 0
        moved_value = values[piece.piece_type]

        after = board.copy(stack=False)
        after.push(move)
        if after.is_checkmate():
            return False

        replies = list(after.legal_moves)
        direct_candidate = (
            moved_value >= 3
            and (moved_value - captured_value >= 2 or captured_value == 0)
        )
        if direct_candidate:
            for reply in replies:
                if reply.to_square != move.to_square or not after.is_capture(reply):
                    continue
                attacker = after.piece_at(reply.from_square)
                attacker_value = values.get(attacker.piece_type, 99) if attacker else 99
                if (
                    not after.is_attacked_by(mover, move.to_square)
                    or (
                        attacker_value < moved_value
                        and moved_value - captured_value - attacker_value >= -1
                    )
                ):
                    return True

        for square, victim in after.piece_map().items():
            if victim.color != mover or square == move.to_square:
                continue
            victim_value = values.get(victim.piece_type, 0)
            if victim_value < 3 or captured_value >= victim_value - 1:
                continue
            if not any(
                reply.to_square == square
                and after.is_capture(reply)
                and (
                    not after.is_attacked_by(mover, square)
                    or (
                        (attacker := after.piece_at(reply.from_square)) is not None
                        and values.get(attacker.piece_type, 99) <= victim_value - 2
                    )
                )
                for reply in replies
            ):
                continue

            saved_before = False
            for alternative in board.legal_moves:
                if alternative == move:
                    continue
                position = board.copy(stack=False)
                position.push(alternative)
                if not any(
                    response.to_square == square and position.is_capture(response)
                    for response in position.legal_moves
                ):
                    saved_before = True
                    break
            if saved_before:
                return True

        return False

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
        try:
            await asyncio.to_thread(self.close_sync)
        except RuntimeError:
            self.close_sync()

    def close_sync(self) -> None:
        self.stop_active_analysis()
        with self._engine_lock:
            engine = self._engine
            job = self._job
            self._engine = None
            self._configured_elo = None
            self._job = None
            if engine is None and job is None:
                return
            try:
                if engine is not None:
                    try:
                        engine.quit()
                    except (
                        OSError,
                        TimeoutError,
                        FuturesTimeoutError,
                        chess.engine.EngineError,
                    ):
                        logger.exception("Stockfish did not exit cleanly")
            finally:
                if engine is not None:
                    self._force_close_engine(engine)
                if job is not None:
                    job.close()

    def __del__(self) -> None:
        job = getattr(self, "_job", None)
        if job is not None:
            try:
                job.close()
            except Exception:
                pass

    def status(self) -> dict[str, object]:
        return {
            "available": self.available,
            "running": self.running,
            "path": str(self.path) if self.path else None,
            "threads": self._config.stockfish_threads,
            "hash_mb": self._config.stockfish_hash_mb,
        }

