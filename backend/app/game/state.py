from __future__ import annotations

from dataclasses import asdict, dataclass
from threading import RLock
import time

import chess
import chess.pgn


class GameStateError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    fen: str
    board_fen: str
    turn: str
    fullmove_number: int
    halfmove_clock: int
    last_move: str | None
    last_move_san: str | None
    game_over: bool
    outcome: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    status: str
    snapshot: GameSnapshot
    move_uci: str | None = None
    move_san: str | None = None
    moves_uci: tuple[str, ...] = ()
    moves_san: tuple[str, ...] = ()
    detail: str | None = None


_LICHESS_CASTLING_HIGHLIGHTS: dict[tuple[chess.Square, chess.Square], frozenset[chess.Square]] = {
    (chess.E1, chess.G1): frozenset((chess.E1, chess.H1)),
    (chess.E1, chess.C1): frozenset((chess.E1, chess.A1)),
    (chess.E8, chess.G8): frozenset((chess.E8, chess.H8)),
    (chess.E8, chess.C8): frozenset((chess.E8, chess.A8)),
}


def _highlight_matches_move(
    board_before: chess.Board,
    move: chess.Move,
    highlighted: frozenset[chess.Square],
) -> bool:
    if len(highlighted) != 2:
        return False
    if frozenset((move.from_square, move.to_square)) == highlighted:
        return True
    if board_before.is_castling(move):
        alt = _LICHESS_CASTLING_HIGHLIGHTS.get((move.from_square, move.to_square))
        if alt is not None and highlighted == alt:
            return True
    return False


def _is_ray_clear(
    board: chess.Board,
    source: chess.Square,
    destination: chess.Square,
) -> bool:
    src_file = chess.square_file(source)
    src_rank = chess.square_rank(source)
    dst_file = chess.square_file(destination)
    dst_rank = chess.square_rank(destination)
    df = dst_file - src_file
    dr = dst_rank - src_rank
    step_f = 0 if df == 0 else (1 if df > 0 else -1)
    step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
    f_cur = src_file + step_f
    r_cur = src_rank + step_r
    while f_cur != dst_file or r_cur != dst_rank:
        if board.piece_at(chess.square(f_cur, r_cur)) is not None:
            return False
        f_cur += step_f
        r_cur += step_r
    return True


def _matches_ray_clear_move_geometry(
    board: chess.Board,
    piece: chess.Piece,
    source: chess.Square,
    destination: chess.Square,
) -> bool:
    if source == destination:
        return False
    src_file = chess.square_file(source)
    src_rank = chess.square_rank(source)
    dst_file = chess.square_file(destination)
    dst_rank = chess.square_rank(destination)
    file_delta = abs(dst_file - src_file)
    rank_delta = dst_rank - src_rank
    abs_rank_delta = abs(rank_delta)
    is_white = piece.color == chess.WHITE

    if piece.piece_type == chess.PAWN:
        if src_rank in (0, 7):
            return False
        direction = 1 if is_white else -1
        start_rank = 1 if is_white else 6
        if rank_delta == direction and file_delta <= 1:
            return True
        if src_rank == start_rank and rank_delta == 2 * direction and file_delta == 0:
            return _is_ray_clear(board, source, destination)
        return False

    # Allow pawn-promotion arrival on back rank (e.g. e7->e8=Q or e7->d8=N).
    promo_rank = 7 if is_white else 0
    pre_promo_rank = 6 if is_white else 1
    if (
        dst_rank == promo_rank
        and src_rank == pre_promo_rank
        and file_delta <= 1
        and piece.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
    ):
        return True

    if piece.piece_type == chess.KNIGHT:
        return (file_delta == 1 and abs_rank_delta == 2) or (
            file_delta == 2 and abs_rank_delta == 1
        )
    if piece.piece_type == chess.BISHOP:
        return file_delta == abs_rank_delta and file_delta > 0 and _is_ray_clear(
            board, source, destination
        )
    if piece.piece_type == chess.ROOK:
        return ((file_delta == 0) != (abs_rank_delta == 0)) and _is_ray_clear(
            board, source, destination
        )
    if piece.piece_type == chess.QUEEN:
        return (
            (file_delta == abs_rank_delta and file_delta > 0)
            or ((file_delta == 0) != (abs_rank_delta == 0))
        ) and _is_ray_clear(board, source, destination)
    if piece.piece_type == chess.KING:
        if max(file_delta, abs_rank_delta) == 1:
            return True
        if is_white and source == chess.E1:
            if destination in (chess.G1, chess.H1):
                return (
                    board.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
                    and board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)
                    and board.piece_at(chess.E1) is None
                )
            if destination in (chess.C1, chess.A1):
                return (
                    board.piece_at(chess.C1) == chess.Piece(chess.KING, chess.WHITE)
                    and board.piece_at(chess.D1) == chess.Piece(chess.ROOK, chess.WHITE)
                    and board.piece_at(chess.E1) is None
                )
        elif not is_white and source == chess.E8:
            if destination in (chess.G8, chess.H8):
                return (
                    board.piece_at(chess.G8) == chess.Piece(chess.KING, chess.BLACK)
                    and board.piece_at(chess.F8) == chess.Piece(chess.ROOK, chess.BLACK)
                    and board.piece_at(chess.E8) is None
                )
            if destination in (chess.C8, chess.A8):
                return (
                    board.piece_at(chess.C8) == chess.Piece(chess.KING, chess.BLACK)
                    and board.piece_at(chess.D8) == chess.Piece(chess.ROOK, chess.BLACK)
                    and board.piece_at(chess.E8) is None
                )
    return False


def _infer_lichess_castling_from_board(
    board: chess.Board,
    pair_set: frozenset[chess.Square],
) -> tuple[chess.Color, str] | None:
    """Return ``(next_turn, normalized_uci)`` for 2-empty-square Lichess castling highlights."""

    if len(pair_set) != 2:
        return None
    if (
        pair_set == frozenset((chess.E1, chess.H1))
        and board.piece_at(chess.E1) is None
        and board.piece_at(chess.H1) is None
        and board.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
        and board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)
    ):
        return chess.BLACK, "e1g1"
    if (
        pair_set == frozenset((chess.E1, chess.A1))
        and board.piece_at(chess.E1) is None
        and board.piece_at(chess.A1) is None
        and board.piece_at(chess.B1) is None
        and board.piece_at(chess.C1) == chess.Piece(chess.KING, chess.WHITE)
        and board.piece_at(chess.D1) == chess.Piece(chess.ROOK, chess.WHITE)
    ):
        return chess.BLACK, "e1c1"
    if (
        pair_set == frozenset((chess.E8, chess.H8))
        and board.piece_at(chess.E8) is None
        and board.piece_at(chess.H8) is None
        and board.piece_at(chess.G8) == chess.Piece(chess.KING, chess.BLACK)
        and board.piece_at(chess.F8) == chess.Piece(chess.ROOK, chess.BLACK)
    ):
        return chess.WHITE, "e8g8"
    if (
        pair_set == frozenset((chess.E8, chess.A8))
        and board.piece_at(chess.E8) is None
        and board.piece_at(chess.A8) is None
        and board.piece_at(chess.B8) is None
        and board.piece_at(chess.C8) == chess.Piece(chess.KING, chess.BLACK)
        and board.piece_at(chess.D8) == chess.Piece(chess.ROOK, chess.BLACK)
    ):
        return chess.WHITE, "e8c8"
    return None


def _board_with_inferred_home_castling_rights(
    board: chess.Board,
) -> tuple[chess.Board, int]:
    """Grant home-square castling rights physically possible on ``board``."""

    inferred = int(board.castling_rights)
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            inferred |= int(chess.BB_H1)
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            inferred |= int(chess.BB_A1)
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            inferred |= int(chess.BB_H8)
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            inferred |= int(chess.BB_A8)

    granted = inferred & ~int(board.castling_rights)
    if granted == 0:
        return board, 0
    copy_b = board.copy(stack=False)
    copy_b.castling_rights = inferred
    return copy_b, granted


def _placement_tuple(candidate: chess.Board) -> tuple[int, ...]:
    return (
        int(candidate.pawns),
        int(candidate.knights),
        int(candidate.bishops),
        int(candidate.rooks),
        int(candidate.queens),
        int(candidate.kings),
        int(candidate.occupied_co[chess.WHITE]),
        int(candidate.occupied_co[chess.BLACK]),
    )


class GameState:
    """Authoritative chess state. Vision may only advance it through legal moves."""

    def __init__(self, fen: str = chess.STARTING_FEN) -> None:
        self._lock = RLock()
        self._board = chess.Board(fen)
        self._last_move: str | None = None
        self._last_move_san: str | None = None
        self._turn_ambiguous_after_sync: bool = False

    @property
    def turn_ambiguous_after_sync(self) -> bool:
        with self._lock:
            return self._turn_ambiguous_after_sync

    def set_turn_ambiguous(self, ambiguous: bool) -> None:
        with self._lock:
            self._turn_ambiguous_after_sync = bool(ambiguous)

    def reset(self, fen: str = chess.STARTING_FEN) -> GameSnapshot:
        with self._lock:
            try:
                self._board = chess.Board(fen)
            except ValueError as exc:
                raise GameStateError(str(exc)) from exc
            self._last_move = None
            self._last_move_san = None
            self._turn_ambiguous_after_sync = False
            return self._snapshot_unlocked()

    def snapshot(self) -> GameSnapshot:
        with self._lock:
            return self._snapshot_unlocked()

    def board_copy(self) -> chess.Board:
        with self._lock:
            return self._board.copy(stack=True)

    def apply_uci(self, uci: str) -> GameSnapshot:
        with self._lock:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError as exc:
                raise GameStateError(f"Nước UCI không hợp lệ: {uci}") from exc
            if move not in self._board.legal_moves:
                raise GameStateError(f"Nước {uci} không hợp lệ trong vị trí hiện tại")
            san = self._board.san(move)
            self._board.push(move)
            self._last_move = move.uci()
            self._last_move_san = san
            self._turn_ambiguous_after_sync = False
            return self._snapshot_unlocked()

    def _commit_moves_unlocked(
        self,
        moves: tuple[chess.Move, ...],
        *,
        flip_turn_first: bool = False,
        granted_castling_mask: int = 0,
        detail: str | None = None,
    ) -> ReconciliationResult:
        if flip_turn_first:
            self._board.turn = not self._board.turn
            self._board.ep_square = None
            self._board.clear_stack()

        if granted_castling_mask:
            used_granted_mask = 0
            probe = self._board.copy(stack=False)
            probe.castling_rights |= granted_castling_mask
            for mv in moves:
                if probe.is_castling(mv):
                    if mv.from_square == chess.E1:
                        if mv.to_square in (chess.G1, chess.H1):
                            used_granted_mask |= int(chess.BB_H1) & granted_castling_mask
                        elif mv.to_square in (chess.C1, chess.A1):
                            used_granted_mask |= int(chess.BB_A1) & granted_castling_mask
                    elif mv.from_square == chess.E8:
                        if mv.to_square in (chess.G8, chess.H8):
                            used_granted_mask |= int(chess.BB_H8) & granted_castling_mask
                        elif mv.to_square in (chess.C8, chess.A8):
                            used_granted_mask |= int(chess.BB_A8) & granted_castling_mask
                probe.push(mv)
            if used_granted_mask:
                self._board.castling_rights |= used_granted_mask

        sans: list[str] = []
        for move in moves:
            sans.append(self._board.san(move))
            self._board.push(move)

        self._last_move = moves[-1].uci()
        self._last_move_san = sans[-1]
        self._turn_ambiguous_after_sync = False
        return ReconciliationResult(
            "advanced",
            self._snapshot_unlocked(),
            move_uci=moves[-1].uci(),
            move_san=sans[-1],
            moves_uci=tuple(move.uci() for move in moves),
            moves_san=tuple(sans),
            detail=detail,
        )

    def _try_opposite_turn_one_ply_placement_unlocked(
        self,
        target_placement: tuple[int, ...],
        highlighted: frozenset[chess.Square],
        *,
        require_highlight: bool,
    ) -> ReconciliationResult | None:
        if require_highlight and len(highlighted) != 2:
            return None
        opp_base = self._board.copy(stack=False)
        opp_base.turn = not self._board.turn
        opp_base.ep_square = None
        if not opp_base.is_valid():
            return None

        candidates: list[tuple[chess.Board, chess.Move, int]] = []
        for move in list(opp_base.legal_moves):
            if require_highlight and not _highlight_matches_move(
                opp_base, move, highlighted
            ):
                continue
            cand = opp_base.copy(stack=False)
            cand.push(move)
            if _placement_tuple(cand) == target_placement:
                candidates.append((cand, move, 0))

        if not candidates:
            inferred_opp, granted = _board_with_inferred_home_castling_rights(opp_base)
            if granted and inferred_opp.is_valid():
                for move in list(inferred_opp.legal_moves):
                    if not inferred_opp.is_castling(move):
                        continue
                    if require_highlight and not _highlight_matches_move(
                        inferred_opp, move, highlighted
                    ):
                        continue
                    cand = inferred_opp.copy(stack=False)
                    cand.push(move)
                    if _placement_tuple(cand) == target_placement:
                        candidates.append((cand, move, granted))

        if not candidates:
            return None

        if highlighted and not require_highlight:
            hl_filtered = [
                item
                for item in candidates
                if _highlight_matches_move(
                    _board_with_inferred_home_castling_rights(opp_base)[0]
                    if item[2]
                    else opp_base,
                    item[1],
                    highlighted,
                )
            ]
            if hl_filtered:
                candidates = hl_filtered

        unique: dict[str, tuple[chess.Board, chess.Move, int]] = {}
        for cand, move, granted in candidates:
            unique.setdefault(cand.board_fen(), (cand, move, granted))
        if len(unique) != 1:
            return None

        _cand, chosen_move, chosen_granted = next(iter(unique.values()))
        return self._commit_moves_unlocked(
            (chosen_move,),
            flip_turn_first=True,
            granted_castling_mask=chosen_granted,
            detail="Đã tự sửa lượt đi và khớp nước hợp lệ",
        )

    def _try_opposite_turn_one_ply_occupancy_unlocked(
        self,
        target: int,
        highlighted: frozenset[chess.Square],
        observed_board: chess.Board | None,
        max_piece_mismatches: int,
        *,
        require_highlight: bool,
    ) -> ReconciliationResult | None:
        if require_highlight and len(highlighted) != 2:
            return None
        opp_base = self._board.copy(stack=False)
        opp_base.turn = not self._board.turn
        opp_base.ep_square = None
        if not opp_base.is_valid():
            return None

        candidates: list[tuple[chess.Board, chess.Move, int]] = []
        for move in list(opp_base.legal_moves):
            if require_highlight and not _highlight_matches_move(
                opp_base, move, highlighted
            ):
                continue
            cand = opp_base.copy(stack=False)
            cand.push(move)
            if int(cand.occupied) == target:
                candidates.append((cand, move, 0))

        if not candidates:
            inferred_opp, granted = _board_with_inferred_home_castling_rights(opp_base)
            if granted and inferred_opp.is_valid():
                for move in list(inferred_opp.legal_moves):
                    if not inferred_opp.is_castling(move):
                        continue
                    if require_highlight and not _highlight_matches_move(
                        inferred_opp, move, highlighted
                    ):
                        continue
                    cand = inferred_opp.copy(stack=False)
                    cand.push(move)
                    if int(cand.occupied) == target:
                        candidates.append((cand, move, granted))

        if not candidates:
            return None

        if highlighted and not require_highlight:
            hl_filtered = [
                item
                for item in candidates
                if _highlight_matches_move(
                    _board_with_inferred_home_castling_rights(opp_base)[0]
                    if item[2]
                    else opp_base,
                    item[1],
                    highlighted,
                )
            ]
            if hl_filtered:
                candidates = hl_filtered

        # Collapse underpromotions on identical (from, to) to Queen.
        by_coord: dict[tuple[int, int], list[tuple[chess.Board, chess.Move, int]]] = {}
        for item in candidates:
            mv = item[1]
            by_coord.setdefault((mv.from_square, mv.to_square), []).append(item)
        collapsed: list[tuple[chess.Board, chess.Move, int]] = []
        for group in by_coord.values():
            preferred = next(
                (
                    it
                    for it in group
                    if it[1].promotion in (None, chess.QUEEN)
                ),
                group[0],
            )
            collapsed.append(preferred)

        unique: dict[tuple[str, bool], tuple[chess.Board, chess.Move, int]] = {}
        for cand, move, granted in collapsed:
            unique.setdefault((cand.board_fen(), cand.turn), (cand, move, granted))

        if len(unique) > 1 and observed_board is not None:
            scored = [
                (
                    sum(
                        item[0].piece_at(sq) != observed_board.piece_at(sq)
                        for sq in chess.SQUARES
                    ),
                    key,
                    item,
                )
                for key, item in unique.items()
            ]
            best_mm = min(s[0] for s in scored)
            best_list = [s for s in scored if s[0] == best_mm]
            if len(best_list) == 1 and best_mm <= max(0, int(max_piece_mismatches)):
                _, k0, it0 = best_list[0]
                unique = {k0: it0}

        if len(unique) != 1:
            return None

        _cand, chosen_move, chosen_granted = next(iter(unique.values()))
        return self._commit_moves_unlocked(
            (chosen_move,),
            flip_turn_first=True,
            granted_castling_mask=chosen_granted,
            detail="Đã tự sửa lượt đi và khớp bằng vị trí ô có quân",
        )

    def _search_castling_placement_fallback_unlocked(
        self,
        target_placement: tuple[int, ...],
        target_white: int,
        target_black: int,
        highlighted: frozenset[chess.Square],
        search_depth: int,
    ) -> tuple[list[tuple[chess.Board, tuple[chess.Move, ...]]], int]:
        inferred_root, granted = _board_with_inferred_home_castling_rights(self._board)
        if not granted:
            return [], 0

        frontier: list[tuple[chess.Board, tuple[chess.Move, ...], bool]] = [
            (inferred_root, (), False)
        ]
        matches: list[tuple[chess.Board, tuple[chess.Move, ...]]] = []
        for depth in range(1, search_depth + 1):
            rem = search_depth - depth
            next_frontier: list[tuple[chess.Board, tuple[chess.Move, ...], bool]] = []
            for parent, moves, used_castling in frontier:
                for move in list(parent.legal_moves):
                    is_castle = parent.is_castling(move)
                    now_used_castle = used_castling or is_castle
                    if (
                        highlighted
                        and depth == search_depth
                        and depth >= 2
                        and not _highlight_matches_move(parent, move, highlighted)
                    ):
                        continue
                    parent.push(move)
                    army_diff = (
                        (int(parent.occupied_co[chess.WHITE]) ^ target_white).bit_count()
                        + (int(parent.occupied_co[chess.BLACK]) ^ target_black).bit_count()
                    )
                    if now_used_castle and army_diff == 0 and _placement_tuple(parent) == target_placement:
                        matches.append((parent.copy(stack=False), (*moves, move)))
                    elif rem > 0 and army_diff <= 4 * rem:
                        next_frontier.append(
                            (parent.copy(stack=False), (*moves, move), now_used_castle)
                        )
                    parent.pop()
            if matches:
                if highlighted:
                    hl_matches = []
                    for cand, seq in matches:
                        # Re-verify last move against highlight (including Lichess castling).
                        pre_last = inferred_root.copy(stack=False)
                        for prev_m in seq[:-1]:
                            pre_last.push(prev_m)
                        if _highlight_matches_move(pre_last, seq[-1], highlighted):
                            hl_matches.append((cand, seq))
                    matches = hl_matches
                if matches:
                    return matches, granted
            frontier = next_frontier
            if not frontier:
                break
        return [], 0

    def reconcile_piece_placement(
        self,
        board_fen: str,
        max_square_mismatches: int = 0,
        highlighted_squares: tuple[chess.Square, chess.Square] | None = None,
        max_plies: int = 2,
    ) -> ReconciliationResult:
        """Advance through the shortest legal path matching the observed pieces."""

        try:
            observed_board = chess.Board(f"{board_fen} w - - 0 1")
        except ValueError as exc:
            raise GameStateError(f"Bố trí quân không hợp lệ: {exc}") from exc

        with self._lock:
            current = self._board.board_fen()
            if board_fen == current:
                return ReconciliationResult("unchanged", self._snapshot_unlocked())

            target_placement = _placement_tuple(observed_board)
            target_white = int(observed_board.occupied_co[chess.WHITE])
            target_black = int(observed_board.occupied_co[chess.BLACK])

            highlighted = frozenset(highlighted_squares or ())
            requested_depth = max(1, int(max_plies))
            search_depth = requested_depth
            if (
                requested_depth < 3
                and highlighted
                and int(observed_board.occupied) == int(self._board.occupied)
            ):
                search_depth = 3

            item_type = tuple[chess.Board, tuple[chess.Move, ...]]
            root_copy = self._board.copy(stack=False)
            frontier: list[item_type] = [(root_copy, ())]
            all_candidates: list[item_type] = (
                [(self._board.copy(stack=False), ())]
                if max_square_mismatches > 0
                else []
            )
            matches: list[item_type] = []
            matched_last_parents: list[tuple[chess.Board, tuple[chess.Move, ...], chess.Board]] = []

            for _depth in range(1, search_depth + 1):
                rem = search_depth - _depth
                next_frontier: list[item_type] = []
                matched_last_parents.clear()
                for parent, moves in frontier:
                    for move in list(parent.legal_moves):
                        if (
                            highlighted
                            and _depth == search_depth
                            and _depth >= 2
                            and not _highlight_matches_move(parent, move, highlighted)
                        ):
                            continue
                        parent.push(move)
                        army_diff = (
                            (int(parent.occupied_co[chess.WHITE]) ^ target_white).bit_count()
                            + (int(parent.occupied_co[chess.BLACK]) ^ target_black).bit_count()
                        )
                        is_exact = (
                            army_diff == 0
                            and _placement_tuple(parent) == target_placement
                        )
                        need_for_fuzzy = max_square_mismatches > 0
                        need_for_next = rem > 0 and (
                            army_diff <= 4 * rem or need_for_fuzzy
                        )
                        if is_exact or need_for_fuzzy or need_for_next:
                            candidate = parent.copy(stack=False)
                            seq = (*moves, move)
                            if need_for_fuzzy:
                                all_candidates.append((candidate, seq))
                            if need_for_next:
                                next_frontier.append((candidate, seq))
                            if is_exact:
                                matches.append((candidate, seq))
                                matched_last_parents.append((candidate, seq, parent.copy(stack=False)))
                        parent.pop()

                if _depth == 1 and not matches and self._turn_ambiguous_after_sync:
                    opp_res = self._try_opposite_turn_one_ply_placement_unlocked(
                        target_placement,
                        highlighted,
                        require_highlight=False,
                    )
                    if opp_res is not None:
                        return opp_res

                if matches:
                    if highlighted:
                        highlighted_matches: list[item_type] = []
                        for parent, moves in frontier:
                            for cand, seq in matches:
                                if seq[:-1] == moves and _highlight_matches_move(
                                    parent, seq[-1], highlighted
                                ):
                                    highlighted_matches.append((cand, seq))
                        matches = highlighted_matches
                    if matches:
                        break
                frontier = next_frontier
                if not frontier:
                    break

            granted_castling_mask = 0
            if not matches:
                matches, granted_castling_mask = (
                    self._search_castling_placement_fallback_unlocked(
                        target_placement,
                        target_white,
                        target_black,
                        highlighted,
                        search_depth,
                    )
                )

            if not matches and highlighted:
                opp_hl_res = self._try_opposite_turn_one_ply_placement_unlocked(
                    target_placement,
                    highlighted,
                    require_highlight=True,
                )
                if opp_hl_res is not None:
                    return opp_hl_res

            corrected_squares = 0
            if not matches and max_square_mismatches > 0 and all_candidates:
                observed = tuple(
                    observed_board.piece_at(square).symbol()
                    if observed_board.piece_at(square)
                    else "."
                    for square in chess.SQUARES
                )

                def distance(candidate: chess.Board) -> int:
                    return sum(
                        observed[square]
                        != (
                            candidate.piece_at(square).symbol()
                            if candidate.piece_at(square)
                            else "."
                        )
                        for square in chess.SQUARES
                    )

                ranked = []
                for candidate, moves in all_candidates:
                    if moves:
                        target = moves[-1].to_square
                        if observed_board.piece_at(target) != candidate.piece_at(target):
                            continue
                    ranked.append((distance(candidate), moves, candidate))

                if ranked:
                    best_distance = min(item[0] for item in ranked)
                    best_depth = max(
                        len(item[1]) for item in ranked if item[0] == best_distance
                    )
                    best = [
                        item
                        for item in ranked
                        if item[0] == best_distance and len(item[1]) == best_depth
                    ]
                    if best_distance <= max_square_mismatches and len(best) == 1:
                        corrected_squares, moves, candidate = best[0]
                        if not moves:
                            return ReconciliationResult(
                                "unchanged",
                                self._snapshot_unlocked(),
                                detail=f"Đã bỏ qua {corrected_squares} ô nhận diện nhiễu",
                            )
                        matches = [(candidate, moves)]

            if not matches:
                return ReconciliationResult(
                    "rejected",
                    self._snapshot_unlocked(),
                    detail="Không có nước hợp lệ nào tạo ra bố trí quân đã nhận diện",
                )

            positions: dict[
                tuple[str, bool, int, int | None],
                tuple[chess.Board, tuple[chess.Move, ...]],
            ] = {}
            for candidate, moves in matches:
                key = (
                    candidate.board_fen(),
                    candidate.turn,
                    int(candidate.castling_rights),
                    candidate.ep_square,
                )
                positions.setdefault(key, (candidate, moves))

            if len(positions) > 1:
                return ReconciliationResult(
                    "ambiguous",
                    self._snapshot_unlocked(),
                    detail=f"Có {len(positions)} vị trí hợp lệ khớp với hình ảnh",
                )

            _candidate, moves = next(iter(positions.values()))
            detail = (
                f"Đã khớp {len(moves)} nước liên tiếp"
                + (
                    f" và sửa {corrected_squares} ô nhận diện nhiễu"
                    if corrected_squares
                    else ""
                )
                if len(moves) > 1 or corrected_squares
                else None
            )
            return self._commit_moves_unlocked(
                moves,
                granted_castling_mask=granted_castling_mask,
                detail=detail,
            )

    reconcile_board = reconcile_piece_placement

    def _search_castling_occupancy_fallback_unlocked(
        self,
        target: int,
        highlighted: frozenset[chess.Square],
        maximum: int,
        deadline: float | None,
    ) -> tuple[
        list[tuple[chess.Board, tuple[chess.Move, ...], tuple[str, ...]]],
        int,
    ]:
        inferred_root, granted = _board_with_inferred_home_castling_rights(self._board)
        if not granted:
            return [], 0

        frontier: list[tuple[chess.Board, tuple[chess.Move, ...], bool]] = [
            (inferred_root, (), False)
        ]
        matches: list[tuple[chess.Board, tuple[chess.Move, ...], tuple[str, ...]]] = []
        for depth in range(1, maximum + 1):
            rem = maximum - depth
            next_frontier: list[tuple[chess.Board, tuple[chess.Move, ...], bool]] = []
            seen: set[tuple[object, ...]] = set()
            for parent, moves, used_castling in frontier:
                if deadline is not None and time.perf_counter() >= deadline:
                    return [], 0
                for move in list(parent.legal_moves):
                    is_castle = parent.is_castling(move)
                    now_used_castle = used_castling or is_castle
                    if (
                        highlighted
                        and depth == maximum
                        and depth >= 2
                        and not _highlight_matches_move(parent, move, highlighted)
                    ):
                        continue
                    parent.push(move)
                    difference = (int(parent.occupied) ^ target).bit_count()
                    if now_used_castle and difference == 0:
                        matches.append((parent.copy(stack=False), (*moves, move), ()))
                    if rem > 0 and difference <= 4 * rem:
                        key = (
                            int(parent.pawns),
                            int(parent.knights),
                            int(parent.bishops),
                            int(parent.rooks),
                            int(parent.queens),
                            int(parent.kings),
                            int(parent.occupied_co[chess.WHITE]),
                            int(parent.occupied_co[chess.BLACK]),
                            parent.turn,
                            int(parent.castling_rights),
                            parent.ep_square,
                            now_used_castle,
                        )
                        if key not in seen:
                            seen.add(key)
                            next_frontier.append(
                                (parent.copy(stack=False), (*moves, move), now_used_castle)
                            )
                    parent.pop()
            if matches:
                if highlighted:
                    hl_matches = []
                    for cand, seq, sans_t in matches:
                        pre_last = inferred_root.copy(stack=False)
                        for prev_m in seq[:-1]:
                            pre_last.push(prev_m)
                        if _highlight_matches_move(pre_last, seq[-1], highlighted):
                            hl_matches.append((cand, seq, sans_t))
                    if hl_matches:
                        return hl_matches, granted
                    matches = []
                if matches:
                    return matches, granted
            frontier = next_frontier
            if not frontier:
                break
        return [], 0

    def reconcile_occupancy(
        self,
        occupied: int,
        *,
        highlighted_squares: tuple[chess.Square, chess.Square] | None = None,
        observed_board_fen: str | None = None,
        max_piece_mismatches: int = 4,
        max_plies: int = 4,
        time_budget_ms: float | None = None,
        max_occupancy_mismatches: int = 0,
    ) -> ReconciliationResult:
        """Advance by legal moves using only occupied versus empty squares."""

        target = int(occupied)
        deadline = (
            time.perf_counter() + max(0.0, float(time_budget_ms)) / 1000
            if time_budget_ms is not None
            else None
        )
        observed_board: chess.Board | None = None
        if observed_board_fen:
            try:
                observed_board = chess.Board(f"{observed_board_fen} w - - 0 1")
            except ValueError:
                observed_board = None

        with self._lock:
            if target == int(self._board.occupied):
                return ReconciliationResult(
                    "unchanged",
                    self._snapshot_unlocked(),
                    detail="Bố trí ô có quân không đổi",
                )

            highlighted = frozenset(highlighted_squares or ())
            item_type = tuple[
                chess.Board,
                tuple[chess.Move, ...],
                tuple[str, ...],
            ]

            maximum = max(1, int(max_plies))
            frontier: list[item_type] = [
                (self._board.copy(stack=False), (), ())
            ]
            matches: list[item_type] = []
            highlight_fallback: list[item_type] = []
            for depth in range(1, maximum + 1):
                remaining = maximum - depth
                next_frontier: list[item_type] = []
                seen: set[tuple[object, ...]] = set()
                depth_hl_matches: list[item_type] = []
                for parent, moves, _sans in frontier:
                    if deadline is not None and time.perf_counter() >= deadline:
                        return ReconciliationResult(
                            "rejected",
                            self._snapshot_unlocked(),
                            detail="Đã dừng phục hồi sâu để giữ luồng chụp màn hình mượt",
                        )
                    for move in list(parent.legal_moves):
                        hl_ok = (
                            _highlight_matches_move(parent, move, highlighted)
                            if highlighted
                            else True
                        )
                        if (
                            highlighted
                            and depth == maximum
                            and depth >= 2
                            and not hl_ok
                        ):
                            continue
                        parent.push(move)
                        difference = (int(parent.occupied) ^ target).bit_count()
                        if difference == 0 or (remaining and difference <= 4 * remaining):
                            key = (
                                int(parent.pawns),
                                int(parent.knights),
                                int(parent.bishops),
                                int(parent.rooks),
                                int(parent.queens),
                                int(parent.kings),
                                int(parent.occupied_co[chess.WHITE]),
                                int(parent.occupied_co[chess.BLACK]),
                                parent.turn,
                                int(parent.castling_rights),
                                parent.ep_square,
                            )
                            # Keep distinct move sequences when difference == 0 if one matches highlight.
                            if difference == 0:
                                cand = parent.copy(stack=False)
                                item = (cand, (*moves, move), ())
                                matches.append(item)
                                if hl_ok:
                                    depth_hl_matches.append(item)
                            if remaining and difference <= 4 * remaining and key not in seen:
                                seen.add(key)
                                next_frontier.append(
                                    (parent.copy(stack=False), (*moves, move), ())
                                )
                        parent.pop()

                if depth == 1 and not matches and self._turn_ambiguous_after_sync:
                    opp_occ = self._try_opposite_turn_one_ply_occupancy_unlocked(
                        target,
                        highlighted,
                        observed_board,
                        max_piece_mismatches,
                        require_highlight=False,
                    )
                    if opp_occ is not None:
                        return opp_occ

                if matches:
                    if highlighted:
                        if depth_hl_matches:
                            matches = depth_hl_matches
                        else:
                            if not highlight_fallback:
                                highlight_fallback = matches
                            matches = []
                    if matches:
                        break
                frontier = next_frontier
                if not frontier:
                    break

            if not matches and highlight_fallback:
                matches = highlight_fallback

            granted_castling_mask = 0
            if not matches:
                matches, granted_castling_mask = (
                    self._search_castling_occupancy_fallback_unlocked(
                        target,
                        highlighted,
                        maximum,
                        deadline,
                    )
                )

            if not matches and highlighted:
                opp_hl_occ = self._try_opposite_turn_one_ply_occupancy_unlocked(
                    target,
                    highlighted,
                    observed_board,
                    max_piece_mismatches,
                    require_highlight=True,
                )
                if opp_hl_occ is not None:
                    return opp_hl_occ

            if not matches:
                if highlighted:
                    unhighlighted_result = self.reconcile_occupancy(
                        target,
                        highlighted_squares=None,
                        observed_board_fen=observed_board_fen,
                        max_piece_mismatches=max_piece_mismatches,
                        max_plies=maximum,
                        time_budget_ms=(
                            max(0.0, (deadline - time.perf_counter()) * 1000)
                            if deadline is not None
                            else None
                        ),
                        max_occupancy_mismatches=0,
                    )
                    if unhighlighted_result.status != "rejected":
                        return unhighlighted_result

                    if max_occupancy_mismatches > 0:
                        occ_diff = (int(self._board.occupied) ^ target).bit_count()
                        if self._last_move is not None and occ_diff <= max_occupancy_mismatches:
                            try:
                                last = chess.Move.from_uci(self._last_move)
                                if frozenset((last.from_square, last.to_square)) == highlighted:
                                    return ReconciliationResult(
                                        "unchanged",
                                        self._snapshot_unlocked(),
                                        detail="Bố trí ô có quân ổn định (bỏ qua nhiễu nền)",
                                    )
                            except ValueError:
                                pass

                        noise_frontier: list[
                            tuple[chess.Board, tuple[chess.Move, ...]]
                        ] = [(self._board.copy(stack=False), ())]
                        noise_matches: list[
                            tuple[chess.Board, tuple[chess.Move, ...]]
                        ] = []
                        for _nd in range(1, maximum + 1):
                            rem = maximum - _nd
                            noise_next: list[
                                tuple[chess.Board, tuple[chess.Move, ...]]
                            ] = []
                            for parent, moves in noise_frontier:
                                for move in list(parent.legal_moves):
                                    hl_match = _highlight_matches_move(
                                        parent, move, highlighted
                                    )
                                    parent.push(move)
                                    diff = (int(parent.occupied) ^ target).bit_count()
                                    if (
                                        diff <= max_occupancy_mismatches
                                        and hl_match
                                        and bool(
                                            target
                                            & int(chess.BB_SQUARES[move.to_square])
                                        )
                                    ):
                                        noise_matches.append(
                                            (parent.copy(stack=False), (*moves, move))
                                        )
                                    if rem > 0 and diff <= max_occupancy_mismatches + 4 * rem:
                                        noise_next.append(
                                            (parent.copy(stack=False), (*moves, move))
                                        )
                                    parent.pop()
                            if noise_matches:
                                break
                            noise_frontier = noise_next
                            if not noise_frontier:
                                break

                        if noise_matches:
                            noise_positions: dict[
                                tuple[str, bool, int, int | None],
                                tuple[chess.Board, tuple[chess.Move, ...]],
                            ] = {}
                            for cand_b, cand_ms in noise_matches:
                                key = (
                                    cand_b.board_fen(),
                                    cand_b.turn,
                                    int(cand_b.castling_rights),
                                    cand_b.ep_square,
                                )
                                noise_positions.setdefault(key, (cand_b, cand_ms))

                            if len(noise_positions) > 1 and observed_board is not None:
                                n_scored = [
                                    (
                                        sum(
                                            cb.piece_at(sq) != observed_board.piece_at(sq)
                                            for sq in chess.SQUARES
                                        ),
                                        key,
                                        (cb, cm),
                                    )
                                    for key, (cb, cm) in noise_positions.items()
                                ]
                                best_mm = min(x[0] for x in n_scored)
                                best_n = [x for x in n_scored if x[0] == best_mm]
                                if (
                                    len(best_n) == 1
                                    and best_mm <= max(0, int(max_piece_mismatches))
                                ):
                                    _, nk, nitem = best_n[0]
                                    noise_positions = {nk: nitem}

                            if len(noise_positions) == 1:
                                _n_cand, n_moves = next(iter(noise_positions.values()))
                                return self._commit_moves_unlocked(
                                    n_moves,
                                    detail=(
                                        f"Đã khớp {len(n_moves)} nước bằng vị trí ô có quân"
                                        " (bỏ qua nhiễu nền)"
                                    ),
                                )

                    return unhighlighted_result

                return ReconciliationResult(
                    "rejected",
                    self._snapshot_unlocked(),
                    detail="Không có chuỗi nước hợp lệ khớp các ô đang có quân",
                )

            positions: dict[
                tuple[str, bool, int, int | None],
                tuple[chess.Board, tuple[chess.Move, ...], tuple[str, ...]],
            ] = {}
            for item in matches:
                candidate = item[0]
                key = (
                    candidate.board_fen(),
                    candidate.turn,
                    int(candidate.castling_rights),
                    candidate.ep_square,
                )
                positions.setdefault(key, item)

            used_piece_tiebreak = False
            if len(positions) > 1 and observed_board is not None:
                scored: list[
                    tuple[
                        int,
                        tuple[str, bool, int, int | None],
                        item_type,
                    ]
                ] = []
                for key, item in positions.items():
                    candidate = item[0]
                    mismatches = sum(
                        candidate.piece_at(square)
                        != observed_board.piece_at(square)
                        for square in chess.SQUARES
                    )
                    scored.append((mismatches, key, item))
                best_score = min(score for score, _key, _item in scored)
                best = [entry for entry in scored if entry[0] == best_score]
                if (
                    len(best) == 1
                    and best_score <= max(0, int(max_piece_mismatches))
                ):
                    _score, key, item = best[0]
                    positions = {key: item}
                    used_piece_tiebreak = True

            if len(positions) != 1:
                return ReconciliationResult(
                    "ambiguous",
                    self._snapshot_unlocked(),
                    detail=(
                        f"Có {len(positions)} vị trí hợp lệ cùng khớp các ô có quân"
                    ),
                )

            _candidate, moves, _unused_sans = next(iter(positions.values()))
            detail = (
                f"Đã khớp {len(moves)} nước bằng vị trí ô có quân"
                + (
                    " và dùng loại quân để loại phương án mơ hồ"
                    if used_piece_tiebreak
                    else ""
                )
            )
            return self._commit_moves_unlocked(
                moves,
                granted_castling_mask=granted_castling_mask,
                detail=detail,
            )

    def resync_piece_placement(
        self,
        board_fen: str,
        turn: chess.Color,
        last_move_uci: str | None = None,
        *,
        turn_ambiguous: bool = False,
    ) -> GameSnapshot:
        """Recover from a stable recognized position after move history was lost."""

        with self._lock:
            try:
                observed = chess.Board(f"{board_fen} w - - 0 1")
            except ValueError as exc:
                raise GameStateError(f"Bố trí quân không hợp lệ: {exc}") from exc

            turn_token = "w" if turn == chess.WHITE else "b"
            rights = "-"
            fullmove = 1
            ep_token = "-"
            normalized_last_move = last_move_uci
            if last_move_uci:
                try:
                    last_move = chess.Move.from_uci(last_move_uci)
                    pair_set = frozenset((last_move.from_square, last_move.to_square))
                    castle_info = _infer_lichess_castling_from_board(observed, pair_set)
                    if castle_info is not None:
                        normalized_last_move = castle_info[1]
                    else:
                        moved_piece = observed.piece_at(last_move.to_square)
                        if (
                            moved_piece is not None
                            and moved_piece.piece_type == chess.PAWN
                            and moved_piece.color != turn
                            and chess.square_file(last_move.from_square)
                            == chess.square_file(last_move.to_square)
                            and abs(
                                chess.square_rank(last_move.from_square)
                                - chess.square_rank(last_move.to_square)
                            )
                            == 2
                        ):
                            ep_square = chess.square(
                                chess.square_file(last_move.from_square),
                                (
                                    chess.square_rank(last_move.from_square)
                                    + chess.square_rank(last_move.to_square)
                                )
                                // 2,
                            )
                            ep_token = chess.square_name(ep_square)
                except ValueError:
                    pass
            recovered = chess.Board(
                f"{board_fen} {turn_token} {rights} {ep_token} 0 {fullmove}"
            )
            if not recovered.is_valid():
                if ep_token != "-":
                    recovered = chess.Board(
                        f"{board_fen} {turn_token} {rights} - 0 {fullmove}"
                    )
                if not recovered.is_valid():
                    raise GameStateError(
                        "Vị trí nhận diện không tạo thành một thế cờ hợp lệ"
                    )

            self._board = recovered
            self._last_move = normalized_last_move
            self._last_move_san = None
            self._turn_ambiguous_after_sync = bool(
                turn_ambiguous and not recovered.is_check()
            )
            return self._snapshot_unlocked()

    def correct_turn_from_highlight(
        self,
        board_fen: str,
        turn: chess.Color | None = None,
        last_move_uci: str | None = None,
        *,
        highlighted_squares: tuple[chess.Square, chess.Square] | None = None,
        single_highlighted_square: chess.Square | None = None,
    ) -> GameSnapshot:
        """Correct only the side to move when pixels already match the board.

        Preserves castling rights and the move counter while validating
        ray-clear move geometry and supporting Lichess 2-empty-square castling
        highlights (``e1+h1``, ``e1+a1``, ``e8+h8``, ``e8+a8``) as well as
        unambiguous 1-square empty origin highlights.
        """

        with self._lock:
            if self._board.board_fen() != board_fen:
                raise GameStateError("Bố trí quân hiện tại không khớp để sửa lượt đi")

            resolved_turn: chess.Color | None = turn
            resolved_uci: str | None = last_move_uci
            clear_white_castle = False
            clear_black_castle = False

            if resolved_uci is not None:
                try:
                    parsed = chess.Move.from_uci(resolved_uci)
                except ValueError as exc:
                    raise GameStateError(
                        f"Nước tô sáng không hợp lệ: {resolved_uci}"
                    ) from exc

                pair_set = frozenset((parsed.from_square, parsed.to_square))
                castle_info = _infer_lichess_castling_from_board(self._board, pair_set)
                if castle_info is not None:
                    c_turn, c_uci = castle_info
                    if resolved_turn is not None and resolved_turn != c_turn:
                        raise GameStateError(
                            "Lượt suy ra từ hai ô tô sáng không hợp lệ"
                        )
                    resolved_turn = c_turn
                    resolved_uci = c_uci
                    if c_turn == chess.BLACK:
                        clear_white_castle = True
                    else:
                        clear_black_castle = True
                elif resolved_uci in ("e1g1", "e1c1", "e8g8", "e8c8") and self._board.piece_at(
                    parsed.from_square
                ) is None:
                    king_piece = self._board.piece_at(parsed.to_square)
                    if (
                        king_piece is None
                        or king_piece.piece_type != chess.KING
                        or not _matches_ray_clear_move_geometry(
                            self._board,
                            king_piece,
                            parsed.from_square,
                            parsed.to_square,
                        )
                    ):
                        raise GameStateError(
                            "Lượt suy ra từ hai ô tô sáng không hợp lệ"
                        )
                    inferred_c_turn = not king_piece.color
                    if resolved_turn is not None and resolved_turn != inferred_c_turn:
                        raise GameStateError(
                            "Lượt suy ra từ hai ô tô sáng không hợp lệ"
                        )
                    resolved_turn = inferred_c_turn
                    if king_piece.color == chess.WHITE:
                        clear_white_castle = True
                    else:
                        clear_black_castle = True
                else:
                    if self._board.piece_at(parsed.from_square) is not None:
                        raise GameStateError(
                            "Ô xuất phát của nước tô sáng vẫn còn quân"
                        )
                    moved_piece = self._board.piece_at(parsed.to_square)
                    if moved_piece is None or not _matches_ray_clear_move_geometry(
                        self._board,
                        moved_piece,
                        parsed.from_square,
                        parsed.to_square,
                    ):
                        raise GameStateError(
                            "Nước tô sáng không khớp hình học nước đi trên bàn cờ"
                        )
                    inferred_m_turn = not moved_piece.color
                    if resolved_turn is not None and resolved_turn != inferred_m_turn:
                        raise GameStateError(
                            "Lượt suy ra từ hai ô tô sáng không hợp lệ"
                        )
                    resolved_turn = inferred_m_turn
                    if moved_piece.piece_type == chess.KING:
                        if moved_piece.color == chess.WHITE:
                            clear_white_castle = True
                        else:
                            clear_black_castle = True
            else:
                if highlighted_squares is not None:
                    s1, s2 = highlighted_squares
                    if s1 != s2:
                        p1 = self._board.piece_at(s1)
                        p2 = self._board.piece_at(s2)
                        if p1 is None and p2 is None:
                            castle_info = _infer_lichess_castling_from_board(
                                self._board, frozenset((s1, s2))
                            )
                            if castle_info is not None:
                                resolved_turn, resolved_uci = castle_info
                                if resolved_turn == chess.BLACK:
                                    clear_white_castle = True
                                else:
                                    clear_black_castle = True
                        elif (p1 is None) != (p2 is None):
                            src = s1 if p1 is None else s2
                            dst = s2 if p1 is None else s1
                            moved_piece = self._board.piece_at(dst)
                            if (
                                moved_piece is not None
                                and _matches_ray_clear_move_geometry(
                                    self._board, moved_piece, src, dst
                                )
                            ):
                                resolved_turn = not moved_piece.color
                                resolved_uci = chess.Move(src, dst).uci()
                                if moved_piece.piece_type == chess.KING:
                                    if moved_piece.color == chess.WHITE:
                                        clear_white_castle = True
                                    else:
                                        clear_black_castle = True

                if (
                    resolved_turn is None
                    and single_highlighted_square is not None
                    and self._board.piece_at(single_highlighted_square) is None
                ):
                    white_dsts: list[chess.Square] = []
                    black_dsts: list[chess.Square] = []
                    for dst in chess.SQUARES:
                        piece = self._board.piece_at(dst)
                        if piece is None:
                            continue
                        if _matches_ray_clear_move_geometry(
                            self._board, piece, single_highlighted_square, dst
                        ):
                            if piece.color == chess.WHITE:
                                white_dsts.append(dst)
                            else:
                                black_dsts.append(dst)
                    if white_dsts and not black_dsts:
                        resolved_turn = chess.BLACK
                        if len(white_dsts) == 1:
                            resolved_uci = chess.Move(
                                single_highlighted_square, white_dsts[0]
                            ).uci()
                    elif black_dsts and not white_dsts:
                        resolved_turn = chess.WHITE
                        if len(black_dsts) == 1:
                            resolved_uci = chess.Move(
                                single_highlighted_square, black_dsts[0]
                            ).uci()

            if resolved_turn is None:
                raise GameStateError("Không suy ra được lượt đi từ ô tô sáng")

            previous = self._board.copy(stack=True)
            previous_last_move = self._last_move
            previous_last_move_san = self._last_move_san

            self._board.turn = resolved_turn
            self._board.ep_square = None
            if clear_white_castle:
                self._board.castling_rights &= ~int(chess.BB_A1 | chess.BB_H1)
            if clear_black_castle:
                self._board.castling_rights &= ~int(chess.BB_A8 | chess.BB_H8)

            if resolved_uci is not None:
                last_move = chess.Move.from_uci(resolved_uci)
                moved_piece = self._board.piece_at(last_move.to_square)
                if (
                    moved_piece is not None
                    and moved_piece.piece_type == chess.PAWN
                    and moved_piece.color != resolved_turn
                    and chess.square_file(last_move.from_square)
                    == chess.square_file(last_move.to_square)
                    and abs(
                        chess.square_rank(last_move.from_square)
                        - chess.square_rank(last_move.to_square)
                    )
                    == 2
                ):
                    self._board.ep_square = chess.square(
                        chess.square_file(last_move.from_square),
                        (
                            chess.square_rank(last_move.from_square)
                            + chess.square_rank(last_move.to_square)
                        )
                        // 2,
                    )

            self._board.clear_stack()
            if not self._board.is_valid():
                self._board.ep_square = None
                if not self._board.is_valid():
                    self._board = previous
                    self._last_move = previous_last_move
                    self._last_move_san = previous_last_move_san
                    raise GameStateError("Lượt suy ra từ hai ô tô sáng không hợp lệ")

            if resolved_uci is not None:
                self._last_move = resolved_uci
            self._last_move_san = None
            self._turn_ambiguous_after_sync = False
            return self._snapshot_unlocked()

    def pgn(self) -> str:
        with self._lock:
            game = chess.pgn.Game.from_board(self._board)
            return str(game)

    def _snapshot_unlocked(self) -> GameSnapshot:
        outcome = self._board.outcome(claim_draw=True)
        return GameSnapshot(
            fen=self._board.fen(),
            board_fen=self._board.board_fen(),
            turn="white" if self._board.turn == chess.WHITE else "black",
            fullmove_number=self._board.fullmove_number,
            halfmove_clock=self._board.halfmove_clock,
            last_move=self._last_move,
            last_move_san=self._last_move_san,
            game_over=outcome is not None,
            outcome=outcome.result() if outcome else None,
        )
