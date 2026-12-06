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
