from __future__ import annotations

import chess

from app.desktop.openings import (
    BLACK_OPENINGS,
    WHITE_OPENINGS,
    _BLACK_BOOK_LINES,
    _WHITE_BOOK_LINES,
    apply_opening_preference,
)


def test_every_opening_line_is_legal_and_every_opening_has_book_entries() -> None:
    for opening_key, lines in (*_WHITE_BOOK_LINES.items(), *_BLACK_BOOK_LINES.items()):
        assert lines, opening_key
        for line in lines:
            board = chess.Board()
            for uci in line:
                move = chess.Move.from_uci(uci)
                assert move in board.legal_moves, (opening_key, uci)
                board.push(move)

    assert len(WHITE_OPENINGS) >= 20
    assert len(BLACK_OPENINGS) >= 20
    assert all(key and any(key in book for book in (_WHITE_BOOK_LINES, _BLACK_BOOK_LINES))
               for _, key in (*WHITE_OPENINGS[1:], *BLACK_OPENINGS[1:]))

    added_openings = {"colle_system", "alien_gambit", "bongcloud", "dog_gambit"}
    assert added_openings <= {key for _, key in WHITE_OPENINGS}
    assert added_openings <= _WHITE_BOOK_LINES.keys()


def test_troll_opening_recommendations_follow_the_requested_lines() -> None:
    assert apply_opening_preference(chess.STARTING_FEN, [], "bongcloud")[0]["move"] == "e2e4"

    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert apply_opening_preference(board.fen(), [], "bongcloud")[0]["move"] == "e1e2"

    assert apply_opening_preference(chess.STARTING_FEN, [], "dog_gambit")[0]["move"] == "c2c3"

    board = chess.Board()
    board.push_uci("c2c3")
    board.push_uci("d7d5")
    assert apply_opening_preference(board.fen(), [], "dog_gambit")[0]["move"] == "b1a3"

    board.push_uci("b1a3")
    board.push_uci("g8f6")
    assert apply_opening_preference(board.fen(), [], "dog_gambit")[0]["move"] == "a3c2"


def _four_dummy_suggestions(board: chess.Board) -> list[dict[str, object]]:
    suggestions: list[dict[str, object]] = []
    for idx, mv in enumerate(list(board.legal_moves)[:4]):
        suggestions.append({
            "move": mv.uci(),
            "san": board.san(mv),
            "category": "best" if idx == 0 else "good",
            "evaluation": {"type": "cp", "value": 40 - idx * 10},
            "depth": 18,
            "loss_cp": idx * 10,
            "reason": None,
        })
    return suggestions


def test_alien_gambit_has_55_plus_legal_lines_and_label_updated() -> None:
    labels = dict((key, label) for label, key in WHITE_OPENINGS)
    assert labels["alien_gambit"] == "⚠ Alien Gambit — Bắt Buộc Thí Mã (Ng5 → Nxf7!!)"
    assert len(_WHITE_BOOK_LINES["alien_gambit"]) >= 56


def test_alien_gambit_always_returns_single_arrow_and_3_nc3_plus_3_nd2_transposition() -> None:
    from app.desktop.openings import preferred_opening_moves

    # At 1.e4 c6 2.d4 d5, 3.Nc3 (b1c3) is the single authoritative guiding arrow.
    board = chess.Board()
    for uci in ("e2e4", "c7c6", "d2d4", "d7d5"):
        if board.turn == chess.WHITE:
            moves = preferred_opening_moves(board.fen(), "alien_gambit")
            assert len(moves) == 1
            filtered = apply_opening_preference(
                board.fen(),
                _four_dummy_suggestions(board),
                "alien_gambit",
            )
            assert len(filtered) == 1
        board.push_uci(uci)

    assert preferred_opening_moves(board.fen(), "alien_gambit") == ["b1c3"]
    guided = apply_opening_preference(board.fen(), _four_dummy_suggestions(board), "alien_gambit")
    assert len(guided) == 1
    assert guided[0]["move"] == "b1c3"
    assert guided[0]["category"] == "best"
    assert guided[0]["reason"] == "Chỉ dẫn Alien Gambit"

    # If user manually played 3.Nd2 and Black played 3...dxe4, transposition still guides 4.Nxe4 -> Ng5 -> Nxf7!!
    nd2_board = board.copy()
    nd2_board.push_uci("b1d2")
    nd2_board.push_uci("d5e4")
    assert preferred_opening_moves(nd2_board.fen(), "alien_gambit") == ["d2e4"]
    nd2_board.push_uci("d2e4")
    nd2_board.push_uci("g8f6")
    assert preferred_opening_moves(nd2_board.fen(), "alien_gambit") == ["e4g5"]
    nd2_board.push_uci("e4g5")
    nd2_board.push_uci("h7h6")
    sac = apply_opening_preference(nd2_board.fen(), _four_dummy_suggestions(nd2_board), "alien_gambit")
    assert len(sac) == 1
    assert sac[0]["move"] == "g5f7"
    assert sac[0]["category"] == "brilliant"


def test_alien_gambit_forces_brilliant_nxf7_across_caro_french_sicilian_open_and_offbook() -> None:
    from app.desktop.openings import preferred_opening_moves

    scenarios = {
        "caro_kann": ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6"),
        "french": ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6"),
        "sicilian": ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3g5", "h7h6"),
        "open_e5": ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "f6d5"),
        # Off-book random Black move 5...a7a6 not in any book line -> dynamic solver still forces 6.Nxf7!!
        "off_book_a6": ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "a7a6"),
    }

    for name, plies in scenarios.items():
        board = chess.Board()
        for uci in plies:
            board.push_uci(uci)
        moves = preferred_opening_moves(board.fen(), "alien_gambit")
        assert moves == ["g5f7"], name
        res = apply_opening_preference(board.fen(), _four_dummy_suggestions(board), "alien_gambit")
        assert len(res) == 1, name
        assert res[0]["move"] == "g5f7", name
        assert res[0]["category"] == "brilliant", name
        assert "Alien Gambit" in str(res[0]["reason"])

    # Deep book lookup up to move 16: Witty_Alien Rxe6!! sacrifice on move 13
    immortal = chess.Board()
    for uci in (
        "e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6",
        "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "e7e6", "f1c4", "c6c5",
        "f3e5", "f7g8", "e1g1", "b8c6", "e5g6", "c5d4", "f1e1", "f8d6",
    ):
        immortal.push_uci(uci)
    assert immortal.fullmove_number == 13
    rxe6 = apply_opening_preference(immortal.fen(), _four_dummy_suggestions(immortal), "alien_gambit")
    assert len(rxe6) == 1
    assert rxe6[0]["move"] == "e1e6"
    assert rxe6[0]["category"] == "brilliant"


def test_alien_gambit_forces_nxd7_when_black_castles_queenside_in_book_and_offbook() -> None:
    from app.desktop.openings import preferred_opening_moves

    # 1) Book line: 1.e4 b6 2.d4 Bb7 3.Nc3 e6 4.Nf3 Nc6 5.Bb5 Qe7 6.O-O O-O-O 7.Ne5 h6 -> 8.Nxd7!!
    book_board = chess.Board()
    for uci in (
        "e2e4", "b7b6", "d2d4", "c8b7", "b1c3", "e7e6",
        "g1f3", "b8c6", "f1b5", "d8e7", "e1g1", "e8c8",
        "f3e5", "h7h6",
    ):
        book_board.push_uci(uci)

    assert preferred_opening_moves(book_board.fen(), "alien_gambit") == ["e5d7"]
    book_res = apply_opening_preference(
        book_board.fen(),
        _four_dummy_suggestions(book_board),
        "alien_gambit",
    )
    assert len(book_res) == 1
    assert book_res[0]["move"] == "e5d7"
    assert book_res[0]["category"] == "brilliant"

    # 2) Off-book queenside O-O-O deviation (7...a6 instead of 7...h6):
    # Even though e5f7 is ALSO legal from e5, Black's King is on c8 so dynamic solver forces Nxd7!! (e5d7)!
    offbook_board = chess.Board()
    for uci in (
        "e2e4", "b7b6", "d2d4", "c8b7", "b1c3", "e7e6",
        "g1f3", "b8c6", "f1b5", "d8e7", "e1g1", "e8c8",
        "f3e5", "a7a6",
    ):
        offbook_board.push_uci(uci)

    assert chess.Move.from_uci("e5f7") in offbook_board.legal_moves
    assert chess.Move.from_uci("e5d7") in offbook_board.legal_moves
    assert preferred_opening_moves(offbook_board.fen(), "alien_gambit") == ["e5d7"]
    offbook_res = apply_opening_preference(
        offbook_board.fen(),
        _four_dummy_suggestions(offbook_board),
        "alien_gambit",
    )
    assert len(offbook_res) == 1
    assert offbook_res[0]["move"] == "e5d7"
    assert offbook_res[0]["category"] == "brilliant"


def test_alien_gambit_offbook_dynamic_safety_and_post_sacrifice_single_arrow() -> None:
    # Off-book completely weird 1.e4 a6 -> dynamic solver builds d2d4 safely with 1 arrow
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("a7a6")
    res = apply_opening_preference(board.fen(), _four_dummy_suggestions(board), "alien_gambit")
    assert len(res) == 1
    assert res[0]["move"] == "d2d4"
    assert res[0]["category"] == "best"

    # Off-book post-sacrifice position (after 6.Nxf7 Kxf7 7.Bc4+ Qd5 off-book):
    # g1 Knight still home -> guides g1f3 with 1 arrow; and if g1f3 already played, keeps 1 single arrow!
    post_sac = chess.Board()
    for uci in ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7"):
        post_sac.push_uci(uci)
    post_sac.push_uci("f1c4")
    post_sac.push_uci("d8d5")
    dev_nf3 = apply_opening_preference(post_sac.fen(), _four_dummy_suggestions(post_sac), "alien_gambit")
    assert len(dev_nf3) == 1
    assert dev_nf3[0]["move"] == "g1f3"

    post_sac.push_uci("g1f3")
    post_sac.push_uci("a7a6")
    focused = apply_opening_preference(post_sac.fen(), _four_dummy_suggestions(post_sac), "alien_gambit")
    assert len(focused) == 1

    # Off-book check while Knight is poised on g5 (e.g. French Bb4+ check) -> blocks check without retreating Ng5
    poised_check = chess.Board()
    for uci in ("e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "d5e4", "d2e4", "g8f6", "e4g5", "f8b4"):
        poised_check.push_uci(uci)
    evade = apply_opening_preference(poised_check.fen(), _four_dummy_suggestions(poised_check), "alien_gambit")
    assert len(evade) == 1
    assert evade[0]["move"] == "c1d2"
    assert evade[0]["category"] == "best"

    # Off-book when Black castles kingside and pushes f7-f5 so f7 is empty, Knight on g5 sacrifices on e6!!
    ne6_board = chess.Board()
    for uci in ("e2e4", "e7e6", "d2d4", "f7f5", "b1c3", "g8f6", "e4f5", "f8e7", "g1f3", "e8g8", "f3g5", "h7h6"):
        ne6_board.push_uci(uci)
    ne6_res = apply_opening_preference(ne6_board.fen(), _four_dummy_suggestions(ne6_board), "alien_gambit")
    assert len(ne6_res) == 1
    assert ne6_res[0]["move"] == "g5e6"
    assert ne6_res[0]["category"] == "brilliant"



