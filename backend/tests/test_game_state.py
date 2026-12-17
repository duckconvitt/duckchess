import time

import chess
import pytest

from app.game import GameState, GameStateError


def board_after(fen: str, uci: str) -> str:
    board = chess.Board(fen)
    board.push_uci(uci)
    return board.board_fen()


def test_reconcile_advances_exactly_one_legal_move() -> None:
    game = GameState()
    observed = board_after(chess.STARTING_FEN, "e2e4")

    result = game.reconcile_piece_placement(observed)

    assert result.status == "advanced"
    assert result.move_uci == "e2e4"
    assert result.move_san == "e4"
    assert game.snapshot().turn == "black"


def test_highlight_can_correct_only_the_turn_without_losing_castling_rights() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("d7d5")
    wrong_turn_fen = board.fen().replace(" w ", " b ", 1)
    game = GameState(wrong_turn_fen)

    snapshot = game.correct_turn_from_highlight(
        board.board_fen(),
        chess.WHITE,
        "d7d5",
    )

    repaired = chess.Board(snapshot.fen)
    assert snapshot.turn == "white"
    assert snapshot.last_move == "d7d5"
    assert repaired.castling_rights == board.castling_rights
    assert game.board_copy().ep_square == chess.D6


def test_reconcile_rejects_impossible_piece_placement() -> None:
    game = GameState()
    observed = board_after(chess.STARTING_FEN, "e2e4")
    after_first = game.reconcile_piece_placement(observed)
    assert after_first.status == "advanced"

    impossible = chess.Board().board_fen().replace("pppppppp", "8", 1)
    result = game.reconcile_piece_placement(impossible)

    assert result.status == "rejected"
    assert game.snapshot().fen == after_first.snapshot.fen


def test_reconcile_catches_two_plies_when_automatic_reply_is_fast() -> None:
    game = GameState()
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")

    result = game.reconcile_piece_placement(board.board_fen())

    assert result.status == "advanced"
    assert result.moves_uci == ("e2e4", "e7e5")
    assert result.moves_san == ("e4", "e5")
    assert result.move_uci == "e7e5"
    assert result.snapshot.board_fen == board.board_fen()
    assert result.snapshot.turn == "white"


def test_highlight_prevents_shorter_path_from_flipping_the_turn() -> None:
    before = (
        "6k1/3b4/pB4R1/5ppP/1pN5/2P1P1p1/P1K3P1/5B1R "
        "b - - 2 53"
    )
    target = chess.Board(before)
    for move in ("g8f8", "c2c1", "f8f7"):
        target.push_uci(move)

    # By piece placement alone the target also looks reachable in two plies
    # through Kg8-f7 and Kc2-c1, which leaves the wrong side to move.
    game = GameState(before)
    shorter = game.reconcile_piece_placement(
        target.board_fen(),
        highlighted_squares=(chess.F8, chess.F7),
    )
    assert shorter.status == "rejected"

    result = game.reconcile_occupancy(
        int(target.occupied),
        highlighted_squares=(chess.F8, chess.F7),
        observed_board_fen=target.board_fen(),
        max_plies=3,
    )

    assert result.status == "advanced"
    assert result.moves_uci == ("g8f8", "c2c1", "f8f7")
    assert result.snapshot.fen == target.fen()
    assert result.snapshot.turn == "white"


def test_three_ply_piece_rotation_is_seen_when_occupancy_is_unchanged() -> None:
    before = (
        "4kb2/2p1n3/rpb2p1r/pPnP3p/3qNp2/8/PB1PB1PP/R3K2R "
        "b - - 1 29"
    )
    target = chess.Board(before)
    for move in ("d4b4", "b2d4", "b4b2"):
        target.push_uci(move)
    assert int(chess.Board(before).occupied) == int(target.occupied)

    result = GameState(before).reconcile_piece_placement(
        target.board_fen(),
        highlighted_squares=(chess.B4, chess.B2),
    )

    assert result.status == "advanced"
    assert result.moves_uci == ("d4b4", "b2d4", "b4b2")
    assert result.snapshot.fen == target.fen()


def test_reconcile_repairs_one_noisy_square_using_unique_legal_path() -> None:
    game = GameState()
    observed = chess.Board()
    observed.push_uci("e2e4")
    observed.push_uci("d7d5")
    observed.set_piece_at(chess.D7, chess.Piece(chess.PAWN, chess.BLACK))

    result = game.reconcile_piece_placement(
        observed.board_fen(),
        max_square_mismatches=2,
    )

    assert result.status == "advanced"
    assert result.moves_uci == ("e2e4", "d7d5")
    assert result.snapshot.board_fen == board_after(
        board_after(chess.STARTING_FEN, "e2e4") + " b - - 0 1",
        "d7d5",
    )
    assert result.detail is not None and "sửa 1 ô" in result.detail


def test_reconcile_ignores_one_noisy_square_when_position_did_not_move() -> None:
    game = GameState()
    observed = chess.Board()
    observed.remove_piece_at(chess.A2)

    result = game.reconcile_piece_placement(
        observed.board_fen(),
        max_square_mismatches=2,
    )

    assert result.status == "unchanged"
    assert game.snapshot().board_fen == chess.Board().board_fen()


def test_castling_is_reconciled() -> None:
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    game = GameState(fen)
    observed = board_after(fen, "e1g1")

    result = game.reconcile_piece_placement(observed)

    assert result.status == "advanced"
    assert result.move_uci == "e1g1"


def test_illegal_manual_move_is_rejected() -> None:
    game = GameState()
    with pytest.raises(GameStateError):
        game.apply_uci("e2e5")


def test_resync_recovers_a_stable_position_after_history_drift() -> None:
    stale_fen = "r3kb1r/ppp1pppp/q4n2/8/2BP4/2NQ4/PPP2PPP/R1B1K2R w KQkq - 1 11"
    observed = "2kr1b1r/ppp1pppp/qn3n2/8/3P4/2NQ4/PPP2PPP/R1B1K2R"
    game = GameState(stale_fen)

    snapshot = game.resync_piece_placement(
        observed,
        turn=chess.WHITE,
        last_move_uci="d7b6",
    )

    assert snapshot.board_fen == observed
    assert snapshot.turn == "white"
    assert snapshot.last_move == "d7b6"
    recovered = chess.Board(snapshot.fen)
    assert recovered.castling_xfen() == "-"
    assert recovered.fullmove_number == 1


def test_visible_regression_sequence_keeps_c3_as_a_white_knight() -> None:
    board = chess.Board()

    for move in (
        "e2e4",
        "e7e5",
        "b1c3",
        "g8f6",
        "g2g3",
        "c7c6",
        "d2d4",
        "e5d4",
        "d1d4",
        "d7d5",
        "c1g5",
    ):
        board.push_uci(move)

    assert board.fen() == (
        "rnbqkb1r/pp3ppp/2p2n2/3p2B1/3QP3/2N3P1/"
        "PPP2P1P/R3KBNR b KQkq - 1 6"
    )
    assert board.piece_at(chess.C3) == chess.Piece(chess.KNIGHT, chess.WHITE)
    assert chess.Move.from_uci("c3b2") not in board.legal_moves


def test_resync_restores_en_passant_from_a_highlighted_double_pawn_move() -> None:
    before = "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1"
    observed = chess.Board(before)
    observed.push_uci("e2e4")

    snapshot = GameState(before).resync_piece_placement(
        observed.board_fen(),
        turn=chess.BLACK,
        last_move_uci="e2e4",
    )
    recovered = chess.Board(snapshot.fen)

    assert recovered.ep_square == chess.E3
    assert chess.Move.from_uci("d4e3") in recovered.legal_moves


def test_occupancy_uses_piece_classes_to_resolve_fast_move_ambiguity() -> None:
    before = (
        "6k1/rp5p/p2P4/P4npP/1Q1P4/3Br2R/6K1/2bR4 "
        "w - - 2 45"
    )
    after = chess.Board(
        "6k1/rp6/B2P3p/P4npP/1Q1P4/4r2R/6K1/2bR4 "
        "w - - 0 46"
    )
    # The classifier confused Qb4 with a bishop and Kg2 with a black pawn.
    # Even with those two noisy squares, its remaining piece identities
    # distinguish 45.Ba6 h6 from the alternative 45.Bf5 h6, whose occupancy
    # and last-move highlight are identical.
    noisy_observation = "6k1/rp6/B2P3p/P4npP/1B1P4/4r2R/6p1/2bR4"

    ambiguous = GameState(before).reconcile_occupancy(
        int(after.occupied),
        highlighted_squares=(chess.H7, chess.H6),
        max_plies=3,
    )
    assert ambiguous.status == "ambiguous"

    recovered = GameState(before).reconcile_occupancy(
        int(after.occupied),
        highlighted_squares=(chess.H7, chess.H6),
        observed_board_fen=noisy_observation,
        max_plies=3,
    )

    assert recovered.status == "advanced"
    assert recovered.moves_uci == ("d3a6", "h7h6")
    assert recovered.snapshot.fen == after.fen()
    assert "loại quân" in str(recovered.detail)


def test_occupancy_reconciliation_recovers_three_fast_plies() -> None:
    game = GameState()
    target = chess.Board()
    for move in ("g1f3", "d7d5", "b1c3"):
        target.push_uci(move)

    result = game.reconcile_occupancy(
        target.occupied,
        highlighted_squares=(chess.B1, chess.C3),
        max_plies=4,
    )

    assert result.status == "advanced"
    assert result.snapshot.fen == target.fen()
    assert result.moves_uci == ("g1f3", "d7d5", "b1c3")
    assert result.moves_san == ("Nf3", "d5", "Nc3")


def test_highlighted_realtime_reconciliation_stays_within_capture_budget() -> None:
    """A normal move and a bot reply must not block the 100 ms capture loop."""

    one = chess.Board()
    one.push_uci("e2e4")
    started = time.perf_counter()
    first = GameState().reconcile_piece_placement(
        one.board_fen(),
        highlighted_squares=(chess.E2, chess.E4),
        max_plies=2,
    )
    one_elapsed = time.perf_counter() - started

    two = one.copy(stack=True)
    two.push_uci("e7e5")
    started = time.perf_counter()
    second = GameState().reconcile_piece_placement(
        two.board_fen(),
        highlighted_squares=(chess.E7, chess.E5),
        max_plies=2,
    )
    two_elapsed = time.perf_counter() - started

    assert first.moves_uci == ("e2e4",)
    assert second.moves_uci == ("e2e4", "e7e5")
    assert one_elapsed < 0.05
    assert two_elapsed < 0.05


def test_turn_ambiguous_after_sync_recovers_opposite_turn_one_ply() -> None:
    mid_fen = "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 7"
    board = chess.Board(mid_fen)

    # Resync defaulted to WHITE with turn_ambiguous=True, while BLACK actually moves next!
    game = GameState()
    snap = game.resync_piece_placement(board.board_fen(), turn=chess.WHITE)
    assert chess.Board(snap.fen).castling_xfen() == "-"
    game.set_turn_ambiguous(True)
    assert game.turn_ambiguous_after_sync is True

    board.push_uci("c8g4")
    res = game.reconcile_piece_placement(board.board_fen())
    assert res.status == "advanced"
    assert res.move_uci == "c8g4"
    assert res.snapshot.turn == "white"
    assert game.turn_ambiguous_after_sync is False


def test_highlighted_opposite_turn_one_ply_unsticks_inverted_turn() -> None:
    # State mistakenly thinks it is BLACK's turn (not ambiguous), then WHITE plays Nf3 with highlight.
    wrong_turn_fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2"
    true_board = chess.Board(wrong_turn_fen.replace(" b ", " w ", 1))
    true_board.push_uci("g1f3")

    game_p = GameState(wrong_turn_fen)
    res_p = game_p.reconcile_piece_placement(
        true_board.board_fen(),
        highlighted_squares=(chess.G1, chess.F3),
    )
    assert res_p.status == "advanced"
    assert res_p.move_uci == "g1f3"
    assert res_p.snapshot.turn == "black"

    game_o = GameState(wrong_turn_fen)
    res_o = game_o.reconcile_occupancy(
        int(true_board.occupied),
        highlighted_squares=(chess.G1, chess.F3),
        max_plies=2,
    )
    assert res_o.status == "advanced"
    assert res_o.move_uci == "g1f3"
    assert res_o.snapshot.turn == "black"


def test_correct_turn_from_highlight_enforces_ray_clear_and_supports_lichess_castling() -> None:
    # 1. Blocked rook ray (a1->a4 blocked by pawn on a2) must be rejected.
    blocked = chess.Board("4k3/8/8/8/R7/8/P7/4K3 b - - 0 1")
    game_blocked = GameState(blocked.fen())
    with pytest.raises(GameStateError):
        game_blocked.correct_turn_from_highlight(
            blocked.board_fen(),
            chess.BLACK,
            "a1a4",
        )

    # 2. Lichess 2-empty-square castling highlight {e1, h1} repairs wrong WHITE turn -> BLACK!
    after_castle_wrong_turn = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 5 5"
    game_castle = GameState(after_castle_wrong_turn)
    repaired = game_castle.correct_turn_from_highlight(
        chess.Board(after_castle_wrong_turn).board_fen(),
        highlighted_squares=(chess.E1, chess.H1),
    )
    assert repaired.turn == "black"
    assert repaired.last_move == "e1g1"


def test_inferred_home_castling_succeeds_after_resync_clears_castling_rights() -> None:
    pre_castle = chess.Board(
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    )
    game = GameState()
    # Midgame resync clears castling rights to "-" per contract:
    synced = game.resync_piece_placement(pre_castle.board_fen(), turn=chess.WHITE)
    assert chess.Board(synced.fen).castling_xfen() == "-"

    # Player castles O-O on screen (with Lichess {e1, h1} highlight):
    after_castle = pre_castle.copy()
    after_castle.push_uci("e1g1")
    res = game.reconcile_piece_placement(
        after_castle.board_fen(),
        highlighted_squares=(chess.E1, chess.H1),
    )
    assert res.status == "advanced"
    assert res.move_uci == "e1g1"
    assert res.move_san == "O-O"
    assert res.snapshot.turn == "black"
    # Unrelated Black castling rights stay "-" (not permanently re-granted):
    assert chess.Board(res.snapshot.fen).castling_xfen() == "-"


