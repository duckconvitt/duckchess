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


class GameState:
    """Authoritative chess state. Vision may only advance it through legal moves."""

    def __init__(self, fen: str = chess.STARTING_FEN) -> None:
        self._lock = RLock()
        self._board = chess.Board(fen)
        self._last_move: str | None = None
        self._last_move_san: str | None = None

    def reset(self, fen: str = chess.STARTING_FEN) -> GameSnapshot:
        with self._lock:
            try:
                self._board = chess.Board(fen)
            except ValueError as exc:
                raise GameStateError(str(exc)) from exc
            self._last_move = None
            self._last_move_san = None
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
            return self._snapshot_unlocked()

    def reconcile_piece_placement(
        self,
        board_fen: str,
        max_square_mismatches: int = 0,
        highlighted_squares: tuple[chess.Square, chess.Square] | None = None,
        max_plies: int = 2,
    ) -> ReconciliationResult:
        """Advance through the shortest legal path matching the observed pieces.

        The capture hot path normally needs one ply.  Search that layer first and
        return before building any replies.  A second layer is only expanded when
        a site has already played its automatic reply.  Deeper recovery is kept
        behind an explicit ``max_plies`` request so it cannot stall screen capture.
        """

        try:
            observed_board = chess.Board(f"{board_fen} w - - 0 1")
        except ValueError as exc:
            raise GameStateError(f"Bố trí quân không hợp lệ: {exc}") from exc

        with self._lock:
            current = self._board.board_fen()
            if board_fen == current:
                return ReconciliationResult("unchanged", self._snapshot_unlocked())

            target_placement = (
                observed_board.pawns,
                observed_board.knights,
                observed_board.bishops,
                observed_board.rooks,
                observed_board.queens,
                observed_board.kings,
                observed_board.occupied_co[chess.WHITE],
                observed_board.occupied_co[chess.BLACK],
            )

            def placement(candidate: chess.Board) -> tuple[int, ...]:
                return (
                    candidate.pawns,
                    candidate.knights,
                    candidate.bishops,
                    candidate.rooks,
                    candidate.queens,
                    candidate.kings,
                    candidate.occupied_co[chess.WHITE],
                    candidate.occupied_co[chess.BLACK],
                )

            highlighted = frozenset(highlighted_squares or ())
            requested_depth = max(1, int(max_plies))
            # A rare three-move rotation can change piece placement while
            # leaving every occupied square unchanged. It is invisible to the
            # occupancy fallback, so allow a highlighted third ply only for
            # this exact edge case. Normal changed-occupancy frames stay capped
            # at the caller's real-time depth.
            search_depth = requested_depth
            if (
                requested_depth < 3
                and highlighted
                and int(observed_board.occupied) == int(self._board.occupied)
            ):
                search_depth = 3
            item_type = tuple[chess.Board, tuple[chess.Move, ...]]
            frontier: list[item_type] = [(self._board.copy(stack=False), ())]
            all_candidates: list[item_type] = [(self._board.copy(stack=False), ())]
            matches: list[item_type] = []

            # Build one depth at a time.  The old implementation eagerly built
            # every two-ply position (and every SAN string) before it checked a
            # one-ply match, costing tens of milliseconds on every normal move.
            for _depth in range(1, search_depth + 1):
                next_frontier: list[item_type] = []
                for parent, moves in frontier:
                    for move in parent.legal_moves:
                        if (
                            highlighted
                            and _depth == search_depth
                            and _depth >= 2
                            and frozenset((move.from_square, move.to_square))
                            != highlighted
                        ):
                            continue
                        candidate = parent.copy(stack=False)
                        candidate.push(move)
                        item = (candidate, (*moves, move))
                        next_frontier.append(item)
                        if max_square_mismatches > 0:
                            all_candidates.append(item)
                        if placement(candidate) == target_placement:
                            matches.append(item)
                if matches:
                    if highlighted:
                        highlighted_matches = [
                            item
                            for item in matches
                            if frozenset(
                                (item[1][-1].from_square, item[1][-1].to_square)
                            )
                            == highlighted
                        ]
                        # Exact piece placement can repeat after an odd number
                        # of moves.  A conflicting last-move highlight means the
                        # shorter path has the wrong side to move, so leave this
                        # layer and let occupancy recovery (which can ignore a
                        # false glow) decide safely.
                        matches = highlighted_matches
                    if matches:
                        break
                frontier = next_frontier
                if not frontier:
                    break

            corrected_squares = 0
            if not matches and max_square_mismatches > 0:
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
            sans: list[str] = []
            for move in moves:
                sans.append(self._board.san(move))
                self._board.push(move)
            self._last_move = moves[-1].uci()
            self._last_move_san = sans[-1]
            return ReconciliationResult(
                "advanced",
                self._snapshot_unlocked(),
                move_uci=moves[-1].uci(),
                move_san=sans[-1],
                moves_uci=tuple(move.uci() for move in moves),
                moves_san=tuple(sans),
                detail=(
                    f"Đã khớp {len(moves)} nước liên tiếp"
                    + (
                        f" và sửa {corrected_squares} ô nhận diện nhiễu"
                        if corrected_squares
                        else ""
                    )
                    if len(moves) > 1 or corrected_squares
                    else None
                ),
            )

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
        """Advance by legal moves using only occupied versus empty squares.

        This is the resilient path for board themes whose bishop, king or
        queen silhouette is confused by the piece classifier. Legal chess
        state supplies the piece identity; vision only needs to say which
        cells contain a piece. The last-move highlight resolves move-order
        ambiguity when several short sequences reach the same layout.
        """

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

            # Expand the legal tree once, one layer at a time.  The previous
            # implementation restarted from the root for every depth and made
            # SAN strings for thousands of positions that never matched.  That
            # blocked the capture thread long enough to miss more moves.
            maximum = max(1, int(max_plies))
            frontier: list[item_type] = [
                (self._board.copy(stack=False), (), ())
            ]
            matches: list[item_type] = []
            highlight_fallback: list[item_type] = []
            for depth in range(1, maximum + 1):
                next_frontier: list[item_type] = []
                seen: set[tuple[object, ...]] = set()
                for parent, moves, _sans in frontier:
                    if deadline is not None and time.perf_counter() >= deadline:
                        return ReconciliationResult(
                            "rejected",
                            self._snapshot_unlocked(),
                            detail="Đã dừng phục hồi sâu để giữ luồng chụp màn hình mượt",
                        )
                    for move in parent.legal_moves:
                        if (
                            highlighted
                            and depth == maximum
                            and depth >= 2
                            and frozenset((move.from_square, move.to_square))
                            != highlighted
                        ):
                            continue
                        candidate = parent.copy(stack=False)
                        candidate.push(move)
                        key = (
                            candidate.pawns,
                            candidate.knights,
                            candidate.bishops,
                            candidate.rooks,
                            candidate.queens,
                            candidate.kings,
                            candidate.occupied_co[chess.WHITE],
                            candidate.occupied_co[chess.BLACK],
                            candidate.turn,
                            int(candidate.castling_rights),
                            candidate.ep_square,
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        item = (candidate, (*moves, move), ())
                        difference = (int(candidate.occupied) ^ target).bit_count()
                        if difference == 0:
                            matches.append(item)
                        # One move changes at most four occupied squares
                        # (castling).  Positions farther away than the remaining
                        # budget cannot possibly reach the observed occupancy.
                        remaining = maximum - depth
                        if remaining and difference <= 4 * remaining:
                            next_frontier.append(item)

                if matches:
                    if highlighted:
                        highlighted_matches = [
                            item
                            for item in matches
                            if frozenset(
                                (item[1][-1].from_square, item[1][-1].to_square)
                            )
                            == highlighted
                        ]
                        if highlighted_matches:
                            matches = highlighted_matches
                        else:
                            # The same occupancy can occur at a shorter depth
                            # with the wrong side to move. Continue only when a
                            # deeper path can end on the observed highlighted
                            # squares. If none does, fall back to the shortest
                            # occupancy match and treat the glow as noisy.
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

            if not matches:
                if highlighted:
                    # Selection/check coloring can occasionally masquerade as
                    # a last-move highlight. Retry without that optimization
                    # only on failure; the normal highlighted path stays fast.
                    # Pass max_occupancy_mismatches=0 so the unhighlighted retry
                    # stays strict; the noisy-occupancy fallback runs below.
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

                    # 1-bit occupancy noise fallback: when a background texture
                    # (check glow, cloud patch) flips one occupancy square and
                    # the last-move highlight uniquely identifies the move.
                    if max_occupancy_mismatches > 0:
                        # Fast path: last move already matches the highlight and
                        # the occupancy difference is within the noise budget.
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

                        # Bounded legal search accepting small occupancy noise.
                        noise_frontier: list[
                            tuple[chess.Board, tuple[chess.Move, ...]]
                        ] = [(self._board.copy(stack=False), ())]
                        noise_matches: list[
                            tuple[chess.Board, tuple[chess.Move, ...]]
                        ] = []
                        for _nd in range(1, maximum + 1):
                            noise_next: list[
                                tuple[chess.Board, tuple[chess.Move, ...]]
                            ] = []
                            for parent, moves in noise_frontier:
                                for move in parent.legal_moves:
                                    cand = parent.copy(stack=False)
                                    cand.push(move)
                                    seq = (*moves, move)
                                    last_move = seq[-1]
                                    diff = (int(cand.occupied) ^ target).bit_count()
                                    if (
                                        diff <= max_occupancy_mismatches
                                        and frozenset(
                                            (last_move.from_square, last_move.to_square)
                                        ) == highlighted
                                        and bool(
                                            target
                                            & int(chess.BB_SQUARES[last_move.to_square])
                                        )
                                    ):
                                        noise_matches.append((cand, seq))
                                    rem = maximum - _nd
                                    if rem > 0 and diff <= max_occupancy_mismatches + 4 * rem:
                                        noise_next.append((cand, seq))
                            if noise_matches:
                                break
                            noise_frontier = noise_next
                            if not noise_frontier:
                                break

                        if noise_matches:
                            # Deduplicate by chess position key.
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

                            # Observed-board tiebreak when multiple positions survive.
                            if len(noise_positions) > 1 and observed_board is not None:
                                n_scored: list[
                                    tuple[
                                        int,
                                        tuple[str, bool, int, int | None],
                                        tuple[chess.Board, tuple[chess.Move, ...]],
                                    ]
                                ] = []
                                for key, (cb, cm) in noise_positions.items():
                                    mm = sum(
                                        cb.piece_at(sq) != observed_board.piece_at(sq)
                                        for sq in chess.SQUARES
                                    )
                                    n_scored.append((mm, key, (cb, cm)))
                                best_mm = min(x[0] for x in n_scored)
                                best_n = [x for x in n_scored if x[0] == best_mm]
                                if (
                                    len(best_n) == 1
                                    and best_mm <= max(0, int(max_piece_mismatches))
                                ):
                                    _, nk, nitem = best_n[0]
                                    noise_positions = {nk: nitem}

                            if len(noise_positions) == 1:
                                n_cand, n_moves = next(iter(noise_positions.values()))
                                n_sans: list[str] = []
                                for mv in n_moves:
                                    n_sans.append(self._board.san(mv))
                                    self._board.push(mv)
                                self._last_move = n_moves[-1].uci()
                                self._last_move_san = n_sans[-1]
                                return ReconciliationResult(
                                    "advanced",
                                    self._snapshot_unlocked(),
                                    move_uci=n_moves[-1].uci(),
                                    move_san=n_sans[-1],
                                    moves_uci=tuple(mv.uci() for mv in n_moves),
                                    moves_san=tuple(n_sans),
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

            # Independent move order can produce the same final position.
            # Collapse those paths because Stockfish sees them as one state.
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
            sans: list[str] = []
            for move in moves:
                sans.append(self._board.san(move))
                self._board.push(move)
            self._last_move = moves[-1].uci()
            self._last_move_san = sans[-1]
            return ReconciliationResult(
                "advanced",
                self._snapshot_unlocked(),
                move_uci=moves[-1].uci(),
                move_san=sans[-1],
                moves_uci=tuple(move.uci() for move in moves),
                moves_san=tuple(sans),
                detail=(
                    f"Đã khớp {len(moves)} nước bằng vị trí ô có quân"
                    + (
                        " và dùng loại quân để loại phương án mơ hồ"
                        if used_piece_tiebreak
                        else ""
                    )
                ),
            )

    def resync_piece_placement(
        self,
        board_fen: str,
        turn: chess.Color,
        last_move_uci: str | None = None,
    ) -> GameSnapshot:
        """Recover from a stable recognized position after move history was lost."""

        with self._lock:
            try:
                observed = chess.Board(f"{board_fen} w - - 0 1")
            except ValueError as exc:
                raise GameStateError(f"Bố trí quân không hợp lệ: {exc}") from exc

            turn_token = "w" if turn == chess.WHITE else "b"
            # A hard visual replacement has no trustworthy move history.
            # Reusing the previous game's castling rights or move counter can
            # make Stockfish analyze moves that are illegal on the visible
            # board and produced the stale "Nước 25" seen in the regression.
            # Legal reconciliation keeps metadata; this fallback starts with
            # conservative metadata instead.
            rights = "-"
            fullmove = 1
            ep_token = "-"
            if last_move_uci:
                try:
                    last_move = chess.Move.from_uci(last_move_uci)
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
            self._last_move = last_move_uci
            self._last_move_san = None
            return self._snapshot_unlocked()

    def correct_turn_from_highlight(
        self,
        board_fen: str,
        turn: chess.Color,
        last_move_uci: str,
    ) -> GameSnapshot:
        """Correct only the side to move when pixels already match the board.

        This preserves castling rights and the move counter. A full visual
        resync would discard both even though the two highlighted squares give
        us enough information to repair a stale turn safely.
        """

        with self._lock:
            if self._board.board_fen() != board_fen:
                raise GameStateError("Bố trí quân hiện tại không khớp để sửa lượt đi")
            try:
                last_move = chess.Move.from_uci(last_move_uci)
            except ValueError as exc:
                raise GameStateError(f"Nước tô sáng không hợp lệ: {last_move_uci}") from exc

            previous = self._board.copy(stack=True)
            previous_last_move = self._last_move
            previous_last_move_san = self._last_move_san
            self._board.turn = turn
            self._board.ep_square = None
            moved_piece = self._board.piece_at(last_move.to_square)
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
                self._board = previous
                self._last_move = previous_last_move
                self._last_move_san = previous_last_move_san
                raise GameStateError("Lượt suy ra từ hai ô tô sáng không hợp lệ")
            self._last_move = last_move_uci
            self._last_move_san = None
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

