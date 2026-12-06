from __future__ import annotations

from typing import Any

import chess


WARNING_OPENING_KEYS: frozenset[str] = frozenset({"alien_gambit", "bongcloud", "dog_gambit"})


WHITE_OPENINGS: tuple[tuple[str, str], ...] = (
    ("Không (Mặc định)", ""),
    ("Italian Game (1.e4 e5 2.Nf3 Nc6 3.Bc4)", "italian"),
    ("Ruy Lopez (1.e4 e5 2.Nf3 Nc6 3.Bb5)", "ruy_lopez"),
    ("Queen's Gambit (1.d4 d5 2.c4)", "queens_gambit"),
    ("London System (1.d4 ... 2.Bf4 3.e3)", "london"),
    ("English Opening (1.c4)", "english"),
    ("Vienna Game (1.e4 e5 2.Nc3)", "vienna"),
    ("Scotch Game (1.e4 e5 2.Nf3 Nc6 3.d4)", "scotch"),
    ("King's Gambit (1.e4 e5 2.f4)", "kings_gambit"),
    ("Evans Gambit (1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5 4.b4)", "evans_gambit"),
    ("Four Knights — Tứ Mã (1.e4 e5 2.Nf3 Nc6 3.Nc3 Nf6)", "four_knights"),
    ("Ponziani Opening (1.e4 e5 2.Nf3 Nc6 3.c3)", "ponziani"),
    ("Sicilian Alapin (1.e4 c5 2.c3)", "alapin"),
    ("Smith-Morra Gambit (1.e4 c5 2.d4 cxd4 3.c3)", "smith_morra"),
    ("Grand Prix Attack (1.e4 c5 2.Nc3 ... 3.f4)", "grand_prix"),
    ("Catalan Opening (1.d4 Nf6 2.c4 e6 3.g3)", "catalan"),
    ("Jobava London (1.d4 ... 2.Nc3 3.Bf4)", "jobava_london"),
    ("Trompowsky Attack (1.d4 Nf6 2.Bg5)", "trompowsky"),
    ("Réti Opening (1.Nf3 d5 2.c4)", "reti"),
    ("King's Indian Attack (1.Nf3 ... 2.g3 3.Bg2)", "kia"),
    ("Nimzo-Larsen Attack (1.b3)", "nimzo_larsen"),
    ("Colle System (1.d4 d5 2.Nf3 Nf6 3.e3)", "colle_system"),
    ("⚠ Alien Gambit — Thí Mã (1.e4 c6 ... 6.Nxf7)", "alien_gambit"),
    ("⚠ Bongcloud — Troll (1.e4 ... 2.Ke2)", "bongcloud"),
    ("⚠ Dog Gambit — Troll (1.c3 ... 2.Na3 3.Nc2)", "dog_gambit"),
)

BLACK_OPENINGS: tuple[tuple[str, str], ...] = (
    ("Không (Mặc định)", ""),
    ("Sicilian Defense (1.e4 c5)", "sicilian"),
    ("French Defense (1.e4 e6 2...d5)", "french"),
    ("Caro-Kann Defense (1.e4 c6 2...d5)", "caro_kann"),
    ("King's Indian Defense (1...Nf6 2...g6 3...Bg7)", "kings_indian"),
    ("Queen's Gambit Declined (1.d4 d5 2...e6)", "queens_gambit_declined"),
    ("Scandinavian Defense (1.e4 d5)", "scandinavian"),
    ("Pirc Defense (1...d6 2...Nf6 3...g6)", "pirc"),
    ("Sicilian Najdorf (1.e4 c5 ... 5...a6)", "sicilian_najdorf"),
    ("Sicilian Dragon — Con Rồng (1.e4 c5 ... 5...g6)", "sicilian_dragon"),
    ("Accelerated Dragon — Con Rồng Nhanh (1.e4 c5 2.Nf3 Nc6 3.d4 cxd4 4.Nxd4 g6)", "accelerated_dragon"),
    ("Petrov — Phòng thủ Nga (1.e4 e5 2.Nf3 Nf6)", "petrov"),
    ("Philidor Defense (1.e4 e5 2.Nf3 d6)", "philidor"),
    ("Stafford Gambit (1.e4 e5 2.Nf3 Nf6 3.Nxe5 Nc6)", "stafford"),
    ("Alekhine Defense (1.e4 Nf6)", "alekhine"),
    ("Modern Defense (1.e4 g6 2.d4 Bg7)", "modern"),
    ("Slav Defense (1.d4 d5 2.c4 c6)", "slav"),
    ("Queen's Gambit Accepted (1.d4 d5 2.c4 dxc4)", "queens_gambit_accepted"),
    ("Nimzo-Indian Defense (1.d4 Nf6 2.c4 e6 3.Nc3 Bb4)", "nimzo_indian"),
    ("Grünfeld Defense (1.d4 Nf6 2.c4 g6 3.Nc3 d5)", "grunfeld"),
    ("Dutch Defense — Phòng thủ Hà Lan (1.d4 f5)", "dutch"),
    ("Budapest Gambit (1.d4 Nf6 2.c4 e5)", "budapest"),
)


def _pos_key(board: chess.Board) -> str:
    turn_char = "w" if board.turn == chess.WHITE else "b"
    return f"{board.board_fen()} {turn_char}"


def _build_book(lines: dict[str, tuple[tuple[str, ...], ...]]) -> dict[str, dict[str, list[str]]]:
    book: dict[str, dict[str, list[str]]] = {}
    for opening_key, move_lines in lines.items():
        positions: dict[str, list[str]] = {}
        for line in move_lines:
            board = chess.Board()
            for uci in line:
                key = _pos_key(board)
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    break
                bucket = positions.setdefault(key, [])
                if uci not in bucket and len(bucket) < 2:
                    bucket.append(uci)
                board.push(move)
        book[opening_key] = positions
    return book


_WHITE_BOOK_LINES: dict[str, tuple[tuple[str, ...], ...]] = {
    "italian": (
        # Giuoco Piano: c3 or d3
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d4"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "g8f6", "e1g1"),
        # Two Knights Defense
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "c2c3"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5"),
        # Philidor / Hungarian
        ("e2e4", "e7e5", "g1f3", "d7d6", "f1c4", "f8e7", "d2d4"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8e7", "d2d4"),
    ),
    "ruy_lopez": (
        # Morphy Defense (3...a6)
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "d7d6", "c2c3"),
        # Berlin Defense (3...Nf6)
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1", "f6e4", "d2d4"),
        # Steinitz / Classical
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "d7d6", "d2d4"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "f8c5", "c2c3"),
    ),
    "queens_gambit": (
        # QGD (2...e6)
        ("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3"),
        ("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c4d5", "e6d5", "c1g5"),
        # Slav (2...c6)
        ("d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3"),
        ("d2d4", "d7d5", "c2c4", "c7c6", "b1c3", "g8f6", "g1f3"),
        # QGA (2...dxc4)
        ("d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "e2e3"),
        ("d2d4", "d7d5", "c2c4", "d5c4", "e2e3", "g8f6", "f1c4"),
        # Indian (1...Nf6)
        ("d2d4", "g8f6", "c2c4", "e7e6", "b1c3"),
        ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3"),
    ),
    "london": (
        ("d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6", "g1f3", "f8d6", "f4g3"),
        ("d2d4", "d7d5", "c1f4", "c7c5", "e2e3", "b8c6", "c2c3"),
        ("d2d4", "d7d5", "c1f4", "c7c5", "c2c3", "b8c6", "e2e3"),
        ("d2d4", "g8f6", "c1f4", "g7g6", "e2e3", "f8g7", "g1f3"),
        ("d2d4", "g8f6", "c1f4", "e7e6", "e2e3", "d7d5", "g1f3"),
        ("d2d4", "g8f6", "c1f4", "d7d5", "e2e3"),
    ),
    "english": (
        ("c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "f8b4", "f1g2"),
        ("c2c4", "e7e5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2"),
        ("c2c4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2"),
        ("c2c4", "g8f6", "b1c3", "e7e6", "g1f3"),
        ("c2c4", "e7e6", "b1c3", "d7d5", "d2d4"),
    ),
    "vienna": (
        ("e2e4", "e7e5", "b1c3", "g8f6", "f1c4", "f6e4", "d1h5"),
        ("e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "d7d5", "f4e5"),
        ("e2e4", "e7e5", "b1c3", "b8c6", "f1c4", "f8c5", "d1g4"),
        ("e2e4", "e7e5", "b1c3", "f8c5", "f1c4", "g8f6", "d2d3"),
    ),
    "scotch": (
        ("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "f8c5", "c1e3"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "f8c5", "d4c6"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6", "d4c6"),
    ),
}

_WHITE_BOOK_LINES.update({
    "kings_gambit": (
        ("e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5"),
        ("e2e4", "e7e5", "f2f4", "e5f4", "f1c4", "g8f6"),
    ),
    "evans_gambit": (
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b4"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b6", "d2d4"),
    ),
    "four_knights": (
        ("e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6", "f1b5", "f8b4"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6", "d2d4", "e5d4"),
    ),
    "ponziani": (
        ("e2e4", "e7e5", "g1f3", "b8c6", "c2c3", "g8f6"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "c2c3", "f8c5"),
    ),
    "alapin": (
        ("e2e4", "c7c5", "c2c3", "g8f6", "e4e5", "f6d5"),
        ("e2e4", "c7c5", "c2c3", "d7d5", "e4d5", "d8d5"),
    ),
    "smith_morra": (
        ("e2e4", "c7c5", "d2d4", "c5d4", "c2c3", "d4c3", "b1c3", "b8c6"),
        ("e2e4", "c7c5", "d2d4", "c5d4", "c2c3", "d4c3", "b1c3", "d7d6"),
    ),
    "grand_prix": (
        ("e2e4", "c7c5", "b1c3", "d7d6", "f2f4", "g8f6"),
        ("e2e4", "c7c5", "b1c3", "b8c6", "f2f4", "g7g6"),
    ),
    "catalan": (
        ("d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "d7d5", "f1g2", "f8e7"),
        ("d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "d7d5", "f1g2", "d5c4"),
    ),
    "jobava_london": (
        ("d2d4", "g8f6", "b1c3", "d7d5", "c1f4", "c7c6"),
        ("d2d4", "g8f6", "b1c3", "e7e6", "c1f4", "d7d5"),
    ),
    "trompowsky": (
        ("d2d4", "g8f6", "c1g5", "d7d5", "e2e3", "c7c5"),
        ("d2d4", "g8f6", "c1g5", "f6e4", "g5h4", "d7d5"),
    ),
    "reti": (
        ("g1f3", "d7d5", "c2c4", "d5d4", "b2b4", "g8f6"),
        ("g1f3", "d7d5", "c2c4", "e7e6", "g2g3", "g8f6"),
    ),
    "kia": (
        ("g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "e7e6"),
        ("g1f3", "g8f6", "g2g3", "g7g6", "f1g2", "f8g7"),
    ),
    "nimzo_larsen": (
        ("b2b3", "d7d5", "c1b2", "g8f6", "g1f3", "e7e6"),
        ("b2b3", "e7e5", "c1b2", "b8c6", "g1f3", "f8d6"),
    ),
    "colle_system": (
        ("d2d4", "d7d5", "g1f3", "g8f6", "e2e3", "e7e6", "f1d3", "c7c5", "c2c3", "b8c6", "b1d2"),
        ("d2d4", "g8f6", "g1f3", "d7d5", "e2e3", "c7c5", "c2c3", "b8c6", "f1d3"),
        ("d2d4", "d7d5", "g1f3", "c7c5", "e2e3", "b8c6", "c2c3", "g8f6", "f1d3"),
    ),
    "alien_gambit": (
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1d2", "d5e4", "d2e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3"),
    ),
    "bongcloud": tuple(
        ("e2e4", reply, "e1e2")
        for reply in ("e7e5", "c7c5", "e7e6", "c7c6", "d7d5", "g8f6", "b8c6", "g7g6", "d7d6")
    ) + (
        ("e2e4", "e7e5", "e1e2", "b8c6", "e2e3", "g8f6", "d2d3"),
        ("e2e4", "e7e5", "e1e2", "g8f6", "e2e3", "b8c6", "d2d3"),
        ("e2e4", "e7e5", "e1e2", "d7d5", "e4d5", "d8d5", "e2e1"),
    ),
    "dog_gambit": tuple(
        ("c2c3", reply, "b1a3")
        for reply in ("e7e5", "d7d5", "c7c5", "e7e6", "c7c6", "g8f6", "g7g6", "d7d6", "b8c6")
    ) + (
        ("c2c3", "e7e5", "b1a3", "d7d5", "a3c2", "g8f6", "d2d4"),
        ("c2c3", "e7e5", "b1a3", "g8f6", "a3c2", "b8c6", "d2d4"),
        ("c2c3", "e7e5", "b1a3", "b8c6", "a3c2", "g8f6", "d2d4"),
        ("c2c3", "d7d5", "b1a3", "e7e5", "a3c2", "g8f6", "d2d4"),
        ("c2c3", "d7d5", "b1a3", "g8f6", "a3c2", "c7c5", "d2d4"),
        ("c2c3", "c7c5", "b1a3", "b8c6", "a3c2", "g8f6", "d2d4"),
        ("c2c3", "g8f6", "b1a3", "d7d5", "a3c2", "c7c5", "d2d4"),
        ("c2c3", "g8f6", "b1a3", "e7e5", "a3c2", "b8c6", "d2d4"),
    ),
})
_BLACK_BOOK_LINES: dict[str, tuple[tuple[str, ...], ...]] = {
    "sicilian": (
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"),
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6"),
        ("e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6"),
    ),
    "french": (
        ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"),
        ("e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5"),
        ("e2e4", "e7e6", "d2d4", "d7d5", "e4d5", "e6d5"),
    ),
    "caro_kann": (
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5"),
    ),
    "kings_indian": (
        ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8"),
        ("c2c4", "g8f6", "b1c3", "g7g6", "d2d4", "f8g7"),
    ),
    "queens_gambit_declined": (
        ("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8"),
        ("d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "e7e6"),
    ),
    "scandinavian": (
        ("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"),
        ("e2e4", "d7d5", "e4d5", "g8f6"),
    ),
    "pirc": (
        ("e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6", "g1f3", "f8g7"),
    ),
}

_BLACK_BOOK_LINES.update({
    "sicilian_najdorf": (
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"),
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "e7e5"),
    ),
    "sicilian_dragon": (
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6", "c1e3", "f8g7"),
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6", "f1e2", "f8g7"),
    ),
    "accelerated_dragon": (
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g7g6", "b1c3", "f8g7"),
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g7g6", "c2c4", "f8g7"),
    ),
    "petrov": (
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6"),
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d8e7"),
    ),
    "philidor": (
        ("e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "e5d4"),
        ("e2e4", "e7e5", "g1f3", "d7d6", "f1c4", "c7c6"),
    ),
    "stafford": (
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6"),
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "d2d4", "d7d6"),
    ),
    "alekhine": (
        ("e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6"),
        ("e2e4", "g8f6", "e4e5", "f6d5", "g1f3", "d7d6"),
    ),
    "modern": (
        ("e2e4", "g7g6", "d2d4", "f8g7", "b1c3", "d7d6"),
        ("e2e4", "g7g6", "d2d4", "f8g7", "g1f3", "d7d6"),
    ),
    "slav": (
        ("d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"),
        ("d2d4", "d7d5", "c2c4", "c7c6", "b1c3", "g8f6"),
    ),
    "queens_gambit_accepted": (
        ("d2d4", "d7d5", "c2c4", "d5c4", "e2e3", "g8f6"),
        ("d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6"),
    ),
    "nimzo_indian": (
        ("d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8"),
        ("d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "a2a3", "b4c3"),
    ),
    "grunfeld": (
        ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5"),
        ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "e2e4", "d5e4"),
    ),
    "dutch": (
        ("d2d4", "f7f5", "c2c4", "g8f6", "b1c3", "e7e6"),
        ("d2d4", "f7f5", "g1f3", "g8f6", "g2g3", "e7e6"),
    ),
    "budapest": (
        ("d2d4", "g8f6", "c2c4", "e7e5", "d4e5", "f6g4"),
        ("d2d4", "g8f6", "c2c4", "e7e5", "d4e5", "f6e4"),
    ),
})
_WHITE_BOOK = _build_book(_WHITE_BOOK_LINES)
_BLACK_BOOK = _build_book(_BLACK_BOOK_LINES)


def preferred_opening_moves(fen: str, opening_key: str) -> list[str]:
    if not opening_key:
        return []
    try:
        board = chess.Board(fen)
    except ValueError:
        return []
    if board.fullmove_number > 10:
        return []

    key = _pos_key(board)
    book = _WHITE_BOOK if board.turn == chess.WHITE else _BLACK_BOOK
    candidates = book.get(opening_key, {}).get(key, [])
    result: list[str] = []
    for uci in candidates:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if move in board.legal_moves and uci not in result:
            result.append(uci)
        if len(result) == 2:
            break
    return result


def preferred_opening_move(fen: str, opening_key: str) -> str | None:
    moves = preferred_opening_moves(fen, opening_key)
    return moves[0] if moves else None


def apply_opening_preference(
    fen: str,
    suggestions: list[dict[str, Any]],
    opening_key: str,
) -> list[dict[str, Any]]:
    book_moves = preferred_opening_moves(fen, opening_key)
    if not book_moves:
        return suggestions

    by_move = {str(item.get("move") or ""): item for item in suggestions}
    book_suggestions: list[dict[str, Any]] = []
    for index, uci in enumerate(book_moves[:2]):
        existing = by_move.get(uci)
        entry = dict(existing) if existing is not None else {"move": uci}
        entry["move"] = uci
        entry["category"] = "best" if index == 0 else "good"
        entry["reason"] = "Trong sách khai cuộc"
        book_suggestions.append(entry)
    return book_suggestions
