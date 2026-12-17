import chess

from app.engine.service import StockfishService
from app.desktop.openings import (
    BLACK_OPENINGS,
    WHITE_OPENINGS,
    _BLACK_BOOK_LINES,
    _WHITE_BOOK_LINES,
)

def line(
    move: str,
    *,
    depth: int,
    score_type: str,
    value: int,
    pv: list[str] | None = None,
) -> dict[str, object]:
    return {
        "move": move,
        "depth": depth,
        "evaluation": {"type": score_type, "value": value},
        "pv": pv or [move],
    }

def test_forced_mate_without_sacrifice_is_best_not_brilliant() -> None:
    quality, reason = StockfishService._classify_best_move_quality(
        chess.Board(),
        [
            line("e2e4", depth=18, score_type="mate", value=3),
            line("d2d4", depth=18, score_type="cp", value=20),
        ],
    )

    assert (quality, reason) == ("best", None)

    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line("e7e5", depth=18, score_type="mate", value=-4),
            line("d7d5", depth=18, score_type="cp", value=10),
        ],
    )

    assert (quality, reason) == ("best", None)

def test_sacrificial_forced_mate_is_brilliant_for_white_and_black() -> None:
    white_board = chess.Board("5rk1/5ppp/8/8/8/2B2Q2/5PPP/4R2K w - - 0 1")
    quality, _reason = StockfishService._classify_best_move_quality(
        white_board,
        [
            line(
                "f3f7",
                depth=18,
                score_type="mate",
                value=2,
                pv=["f3f7", "g8f7"],
            ),
            line("e1e8", depth=18, score_type="cp", value=10),
        ],
    )

    assert quality == "brilliant"

    black_board = chess.Board("4r2k/5ppp/2b2q2/8/8/8/5PPP/5RK1 b - - 0 1")
    quality, _reason = StockfishService._classify_best_move_quality(
        black_board,
        [
            line(
                "f6f2",
                depth=18,
                score_type="mate",
                value=-2,
                pv=["f6f2", "g1f2"],
            ),
            line("e8e2", depth=18, score_type="cp", value=-10),
        ],
    )

    assert quality == "brilliant"

def test_direct_piece_sacrifice_is_brilliant() -> None:
    board = chess.Board("r1bq1rk1/ppp2ppp/2n5/3np3/1b6/2NB1N2/PPPP1PPP/R1BQK2R w KQ - 0 1")
    quality, _reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d3h7",
                depth=18,
                score_type="cp",
                value=220,
                pv=["d3h7", "g8h7"],
            ),
            line("e1g1", depth=18, score_type="cp", value=15),
        ],
    )

    assert quality == "brilliant"

def test_indirect_hanging_rook_sacrifice_is_brilliant() -> None:
    board = chess.Board("4k3/4q3/8/8/8/5N2/4R3/6K1 w - - 0 1")
    quality, _reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "f3g5",
                depth=18,
                score_type="cp",
                value=210,
                pv=["f3g5", "e7e2"],
            ),
            line("e2e1", depth=18, score_type="cp", value=0),
        ],
    )

    assert quality == "brilliant"

def test_overkill_or_losing_sacrifice_is_not_brilliant() -> None:
    board = chess.Board("r1bq1rk1/ppp2ppp/2n5/3np3/1b6/2NB1N2/PPPP1PPP/R1BQK2R w KQ - 0 1")

    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d3h7",
                depth=18,
                score_type="cp",
                value=620,
                pv=["d3h7", "g8h7"],
            ),
            line("e1g1", depth=18, score_type="cp", value=480),
        ],
    )

    assert (quality, reason) == ("best", None)

    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d3h7",
                depth=18,
                score_type="cp",
                value=-120,
                pv=["d3h7", "g8h7"],
            ),
            line("e1g1", depth=18, score_type="cp", value=-220),
        ],
    )

    assert (quality, reason) == ("best", None)

def test_small_multipv_gap_remains_a_normal_best_move() -> None:
    quality, reason = StockfishService._classify_best_move_quality(
        chess.Board(),
        [
            line("e2e4", depth=18, score_type="cp", value=32),
            line("d2d4", depth=18, score_type="cp", value=25),
            line("g1f3", depth=18, score_type="cp", value=18),
        ],
    )

    assert quality == "best"
    assert reason is None

def test_large_gap_without_forcing_or_sacrifice_is_not_brilliant() -> None:
    quality, reason = StockfishService._classify_best_move_quality(
        chess.Board(),
        [
            line("e2e4", depth=18, score_type="cp", value=260, pv=["e2e4"]),
            line("d2d4", depth=18, score_type="cp", value=20, pv=["d2d4"]),
        ],
    )

    assert quality == "best"
    assert reason is None

def test_four_suggestions_prioritize_the_three_close_scores_for_black() -> None:
    board = chess.Board()
    board.push_san("e4")
    suggestions = StockfishService._build_move_suggestions(
        board,
        [
            line("c7c5", depth=18, score_type="cp", value=25),
            line("e7e5", depth=18, score_type="cp", value=31),
            line("e7e6", depth=18, score_type="cp", value=42),
            line("c7c6", depth=18, score_type="cp", value=63),
            line("g7g5", depth=18, score_type="cp", value=205),
        ],
        best_move_quality="best",
        quality_reason=None,
    )

    assert [(item["move"], item["category"]) for item in suggestions] == [
        ("c7c5", "best"), ("e7e5", "best"), ("e7e6", "best"), ("c7c6", "good"),
    ]

def test_one_top_move_can_be_followed_by_three_good_alternatives() -> None:
    suggestions = StockfishService._build_move_suggestions(
        chess.Board(),
        [
            line("e2e4", depth=18, score_type="cp", value=55),
            line("d2d4", depth=18, score_type="cp", value=30),
            line("g1f3", depth=18, score_type="cp", value=20),
            line("c2c4", depth=18, score_type="cp", value=0),
        ],
        best_move_quality="best",
        quality_reason=None,
    )

    assert [item["category"] for item in suggestions] == ["best", "good", "good", "good"]

def test_brilliant_exact_move_stays_first_and_replaces_best_color() -> None:
    board = chess.Board()
    primary = [
        line("e2e4", depth=18, score_type="mate", value=3),
        line("d2d4", depth=18, score_type="cp", value=20),
    ]

    suggestions = StockfishService._build_move_suggestions(
        board,
        primary,
        best_move_quality="brilliant",
        quality_reason="Chuỗi thắng bắt buộc",
    )

    assert suggestions[0]["move"] == "e2e4"
    assert suggestions[0]["category"] == "brilliant"
    assert suggestions[0]["reason"] == "Chuỗi thắng bắt buộc"

def test_rare_near_best_forcing_sacrifice_is_prioritized_over_good_moves() -> None:
    board = chess.Board("4k2r/8/8/8/7p/8/8/3QK3 w - - 0 1")
    primary = [
        line("d1d8", depth=18, score_type="cp", value=300, pv=["d1d8"]),
        line(
            "d1h5",
            depth=18,
            score_type="cp",
            value=275,
            pv=["d1h5", "h8h5", "e1e2"],
        ),
        line("d1d7", depth=18, score_type="cp", value=240, pv=["d1d7"]),
        line("d1a1", depth=18, score_type="cp", value=20),
    ]

    suggestions = StockfishService._build_move_suggestions(
        board,
        primary,
        best_move_quality="best",
        quality_reason=None,
    )

    assert [(item["move"], item["category"]) for item in suggestions] == [
        ("d1d8", "best"),
        ("d1h5", "brilliant"),
        ("d1d7", "good"),
    ]


def test_forcing_capture_without_real_sacrifice_is_not_brilliant() -> None:
    # Equal rook exchange with check + large eval gap is forcing, not a sacrifice.
    trade_board = chess.Board("3rr1k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        trade_board,
        [
            line(
                "e1e8",
                depth=18,
                score_type="cp",
                value=260,
                pv=["e1e8", "d8e8", "d1e1"],
            ),
            line("d1d7", depth=18, score_type="cp", value=20, pv=["d1d7"]),
        ],
    )
    assert (quality, reason) == ("best", None)

    # Secondary near-best forcing capture of an undefended knight is not brilliant either.
    free_capture_board = chess.Board("4k3/8/8/3n4/8/8/8/3QK3 w - - 0 1")
    suggestions = StockfishService._build_move_suggestions(
        free_capture_board,
        [
            line("d1h5", depth=18, score_type="cp", value=280, pv=["d1h5", "e8d7"]),
            line(
                "d1d5",
                depth=18,
                score_type="cp",
                value=265,
                pv=["d1d5", "e8e7", "d5e5"],
            ),
        ],
        best_move_quality="best",
        quality_reason=None,
    )
    assert [(item["move"], item["category"]) for item in suggestions] == [
        ("d1h5", "best"),
        ("d1d5", "best"),
    ]


def test_shallow_search_never_labels_a_sacrifice_brilliant() -> None:
    board = chess.Board("r1bq1rk1/ppp2ppp/2n5/3np3/1b6/2NB1N2/PPPP1PPP/R1BQK2R w KQ - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d3h7",
                depth=13,
                score_type="cp",
                value=220,
                pv=["d3h7", "g8h7"],
            ),
            line("e1g1", depth=13, score_type="cp", value=15),
        ],
    )
    assert (quality, reason) == ("best", None)

    secondary_board = chess.Board("4k2r/8/8/8/7p/8/8/3QK3 w - - 0 1")
    suggestions = StockfishService._build_move_suggestions(
        secondary_board,
        [
            line("d1d8", depth=15, score_type="cp", value=300, pv=["d1d8"]),
            line(
                "d1h5",
                depth=15,
                score_type="cp",
                value=285,
                pv=["d1h5", "h8h5", "e1e2"],
            ),
        ],
        best_move_quality="best",
        quality_reason=None,
    )
    assert [(item["move"], item["category"]) for item in suggestions] == [
        ("d1d8", "best"),
        ("d1h5", "best"),
    ]


def test_deep_unique_sacrifice_stays_brilliant() -> None:
    board = chess.Board("r1bq1rk1/ppp2ppp/2n5/3np3/1b6/2NB1N2/PPPP1PPP/R1BQK2R w KQ - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d3h7",
                depth=18,
                score_type="cp",
                value=220,
                pv=["d3h7", "g8h7"],
            ),
            line("e1g1", depth=18, score_type="cp", value=15),
        ],
    )
    assert quality == "brilliant"
    assert reason is not None
