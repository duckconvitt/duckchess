import chess

from app.engine.service import StockfishService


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


def test_forced_mate_only_move_is_brilliant_for_white() -> None:
    quality, reason = StockfishService._classify_best_move_quality(
        chess.Board(),
        [
            line("e2e4", depth=18, score_type="mate", value=3),
            line("d2d4", depth=18, score_type="cp", value=20),
        ],
    )

    assert quality == "brilliant"
    assert reason is not None


def test_forced_mate_uses_the_side_to_move_for_black() -> None:
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    quality, _reason = StockfishService._classify_best_move_quality(
        board,
        [
            line("e7e5", depth=18, score_type="mate", value=-4),
            line("d7d5", depth=18, score_type="cp", value=10),
        ],
    )

    assert quality == "brilliant"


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
    board = chess.Board("r3k3/5ppp/8/8/8/8/5PPP/R3K3 w - - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "a1a8",
                depth=18,
                score_type="cp",
                value=500,
                pv=["a1a8", "e8d7", "a8d8"],
            ),
            line("a1b1", depth=18, score_type="cp", value=-150, pv=["a1b1"]),
        ],
    )

    assert quality == "best"
    assert reason is None


def test_shallow_search_never_labels_a_sacrifice_brilliant() -> None:
    board = chess.Board("4k2r/8/8/8/7p/8/8/3QK3 w - - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d1h5",
                depth=13,
                score_type="cp",
                value=300,
                pv=["d1h5", "h8h5", "e1e2"],
            ),
            line("d1d7", depth=13, score_type="cp", value=-50, pv=["d1d7"]),
        ],
    )

    assert quality == "best"
    assert reason is None


def test_deep_unique_sacrifice_stays_brilliant() -> None:
    board = chess.Board("4k2r/8/8/8/7p/8/8/3QK3 w - - 0 1")
    quality, reason = StockfishService._classify_best_move_quality(
        board,
        [
            line(
                "d1h5",
                depth=18,
                score_type="cp",
                value=300,
                pv=["d1h5", "h8h5", "e1e2"],
            ),
            line("d1d7", depth=18, score_type="cp", value=-50, pv=["d1d7"]),
        ],
    )

    assert quality == "brilliant"
    assert reason is not None

