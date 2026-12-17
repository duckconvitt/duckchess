from __future__ import annotations

from dataclasses import dataclass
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
    ("⚠ Alien Gambit — Bắt Buộc Thí Mã (Ng5 → Nxf7!!)", "alien_gambit"),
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
        max_moves = 1 if opening_key == "alien_gambit" else 2
        for line in move_lines:
            board = chess.Board()
            for uci in line:
                key = _pos_key(board)
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    break
                bucket = positions.setdefault(key, [])
                if uci not in bucket and len(bucket) < max_moves:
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
        # 1. Witty_Alien's signature Caro-Kann Alien Gambit + Rxe6!! Immortal line
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "e7e6", "f1c4", "c6c5", "f3e5", "f7g8", "e1g1", "b8c6", "e5g6", "c5d4", "f1e1", "f8d6", "e1e6", "c8e6", "c4e6", "g8h7", "d1d3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "e7e6", "f1c4", "f8d6", "e1g1", "h8e8", "f3e5", "f7g8", "f1e1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "e7e6", "f1c4", "b8d7", "e1g1", "f8d6", "f1e1", "h8e8", "f3e5", "f7g8", "c1f4"),
        # 2. GothamChess 7...Bg4?? trap (#1 most common online blunder — wins Bishop)
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8g4", "f3e5", "f7g8", "e5g4", "f6g4", "d1g4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8g4", "f3e5", "f7e8", "e5g4", "f6g4", "d1g4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8g4", "f3e5", "f7e6", "f1c4", "f6d5", "d1g4"),
        # 3. GothamChess 7...Bf5 active Bishop refutation (8.Ne5+! 9.Bc4+! 10.g4! / 10.Qd3!)
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8f5", "f3e5", "f7g8", "f1c4", "e7e6", "g2g4", "f5e4", "c4e6", "g8h7", "g4g5"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8f5", "f3e5", "f7g8", "f1c4", "e7e6", "g2g4", "f5h7", "c4e6"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8f5", "f3e5", "f7g8", "f1c4", "g8h7", "d1d3", "d8c8", "c4f7"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8f5", "f3e5", "f7g8", "f1c4", "f6d5", "e1g1", "e7e6", "d1h5"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8f5", "f3e5", "f7e8", "f1c4", "e7e6", "g2g4", "f5h7", "c4e6"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8f5", "f3e5", "f7e6", "f1c4", "f6d5", "e1g1"),
        # 4. GothamChess 7...Nbd7 Turtle/Cocoon setup (8.Bd3! e6 9.O-O Bd6 10.Re1! -> Bxh6!!)
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "b8d7", "f1d3", "e7e6", "e1g1", "f8d6", "f1e1", "h8f8", "f3e5", "f7g8", "c2c4", "d6e5", "d4e5", "f6d5", "d1h5", "d8e8", "c1h6"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "b8d7", "f1d3", "e7e6", "e1g1", "f8d6", "f1e1", "h8e8", "f3e5", "f7g8", "c2c4", "d6e5", "d4e5"),
        # 5. Other 7th-move Black responses after 6.Nxf7!! Kxf7 7.Nf3
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "f7g8", "f1c4", "e7e6", "e1g1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "f7g8", "f1c4", "f6d5", "f3e5"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "f7e8", "f3e5", "b8d7", "f1d3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "g7g6", "f3e5", "f7g7", "f1c4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "d8d5", "f3e5", "f7g8", "f1c4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c6c5", "f1c4", "e7e6", "f3e5", "f7g8", "e1g1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "c8e6", "f3e5", "f7g8", "f1d3"),
        # 6. All other 5th-move Black replies after 4...Nf6 5.Ng5 -> ALWAYS 6.Nxf7!! (or 6.Bd2 -> 7.Nxf7!! vs Qa5+)
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "c8f5", "g5f7", "e8f7", "g1f3", "b8d7", "f1c4", "e7e6", "e1g1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "c8g4", "g5f7", "g4d1", "f7d8", "e8d8", "e1d1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "c8g4", "g5f7", "e8f7", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "e7e6", "g5f7", "e8f7", "g1f3", "f8d6", "f1d3", "h8e8", "f3e5", "f7g8", "e1g1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "b8d7", "g5f7", "e8f7", "g1f3", "e7e6", "f1c4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "g7g6", "g5f7", "e8f7", "f1c4", "f7g7", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "c6c5", "g5f7", "e8f7", "f1c4", "e7e6", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "d8d5", "g5f7", "d5f7", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "d8a5", "c1d2", "a5d5", "g5f7", "d5f7", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "d8a5", "c1d2", "h7h6", "g5f7", "e8f7", "f1c4"),
        # 7. Classical Caro-Kann (4...Bf5) & Karpov Caro-Kann (4...Nd7) -> 5.Ng5! -> Nxf7!! / Ne6!!
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "b8d7", "f1c4", "e7e6", "e1g1"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g5", "g8f6", "g5f7", "e8f7", "g1f3", "e7e6", "f3e5", "f7g8", "f1c4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g5", "e7e6", "g5f7", "e8f7", "g1f3", "g8f6", "f3e5", "f7g8", "f1c4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g5", "b8d7", "g5f7", "e8f7", "f1c4", "e7e6", "g1f3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g5", "f5g6", "g5f7", "g6f7", "g1f3", "g8f6", "f1d3"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "e4g5", "g8f6", "g5f7", "e8f7", "g1f3", "e7e6", "f1c4"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "e4g5", "h7h6", "g5e6", "f7e6", "d1h5", "g7g6", "h5g6"),
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "e4g5", "e7e6", "g5f7", "e8f7", "g1f3", "g8f6", "f3g5", "f7g8", "f1c4"),
        # 8. Transposition support if player manually chose 3.Nd2
        ("e2e4", "c7c6", "d2d4", "d7d5", "b1d2", "d5e4", "d2e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3"),
        # 9. French Defense (1...e6) -> French Alien Gambit Nxf7!!
        ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3", "f8d6", "f1d3"),
        ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "e4g5", "g8f6", "g5f7", "e8f7", "g1f3"),
        ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7", "g1f3", "c7c5", "f3g5", "h7h6", "g5f7", "e8f7", "f1d3"),
        ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4", "g1f3", "d5e4", "f3g5", "g8f6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4", "g1f3", "g8f6", "f3g5", "h7h6", "g5f7", "e8f7", "f1d3"),
        # 10. Open Game (1...e5) -> Fried Liver / Cochrane / Italian Alien Nxf7!!
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "f6d5", "g5f7", "e8f7", "d1f3", "f7e6", "b1c3"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "c6a5", "g5f7", "e8f7", "c4b3"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "f8c5", "g5f7", "c5f2", "e1f2", "f6e4", "f2g1"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "h7h6", "g5f7", "d8e7", "f7h8"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "g8f6", "f3g5", "e8g8", "g5f7", "f8f7", "c4f7", "g8f7"),
        ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "d7d6", "f3g5", "g8h6", "g5f7", "h6f7", "c4f7", "e8f7"),
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6", "e5f7", "e8f7", "f1c4", "c8e6", "c4e6", "f7e6", "d2d4"),
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5f7", "e8f7", "f1c4"),
        ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "f6e4", "e5f7", "d8e7", "f7h8"),
        ("e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "e5d4", "f3g5", "g8f6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "g8f6", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        # 11. Sicilian Defense (1...c5) -> Sicilian Alien Nxf7!!
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4", "e7e6", "e1g1"),
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3g5", "g8f6", "g5f7", "e8f7", "f1c4", "e7e6", "e1g1"),
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3g5", "e7e6", "g5f7", "e8f7", "f1d3"),
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3g5", "g8f6", "g5f7", "e8f7", "f1c4", "e7e6", "e1g1"),
        ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3g5", "h7h6", "g5f7", "e8f7", "f1d3"),
        ("e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3g5", "g8f6", "g5f7", "e8f7", "f1d3"),
        # 12. Scandinavian (1...d5), Pirc (1...d6), Modern (1...g6), Alekhine (1...Nf6), Nimzowitsch (1...Nc6)
        ("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "g8f6", "g1f3", "c7c6", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "c8f5", "g1f3", "b8c6", "f1b5", "e8c8", "f3g5", "c6b4", "g5f7"),
        ("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5d8", "d2d4", "g8f6", "g1f3", "c7c6", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "d7d5", "e4d5", "g8f6", "b1c3", "f6d5", "g1f3", "c8f5", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6", "g1f3", "f8g7", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "g7g6", "d2d4", "f8g7", "g1f3", "d7d6", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "g8f6", "b1c3", "d7d5", "e4d5", "f6d5", "g1f3", "c8f5", "f3g5", "h7h6", "g5f7", "e8f7", "f1c4"),
        ("e2e4", "b8c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "h7h6", "g5f7", "e8f7", "g1f3"),
        # 13. Queenside-castled Black (O-O-O) -> mandatory Nxd7!! sacrifice right onto Black's queenside King
        ("e2e4", "b7b6", "d2d4", "c8b7", "b1c3", "e7e6", "g1f3", "b8c6", "f1b5", "d8e7", "e1g1", "e8c8", "f3e5", "h7h6", "e5d7", "c8d7", "d4d5"),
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


_ALIEN_BRILLIANT_SAC_MOVES: frozenset[str] = frozenset({
    "g5f7", "e5f7", "g5e6", "e1e6", "c1h6", "c4f7",
})


@dataclass(frozen=True)
class AlienGuidedMove:
    uci: str
    category: str
    reason: str


def _is_white_knight(board: chess.Board, square: chess.Square) -> bool:
    piece = board.piece_at(square)
    return piece is not None and piece.color == chess.WHITE and piece.piece_type == chess.KNIGHT


def _is_black_pawn(board: chess.Board, square: chess.Square) -> bool:
    piece = board.piece_at(square)
    return piece is not None and piece.color == chess.BLACK and piece.piece_type == chess.PAWN


def _is_attacked_by_black_pawn(board: chess.Board, square: chess.Square) -> bool:
    return any(
        board.piece_type_at(attacker_sq) == chess.PAWN
        for attacker_sq in board.attackers(chess.BLACK, square)
    )


def _is_attacked_by_black_non_queen(board: chess.Board, square: chess.Square) -> bool:
    return any(
        board.piece_type_at(attacker_sq) != chess.QUEEN
        for attacker_sq in board.attackers(chess.BLACK, square)
    )


def _is_safe_alien_launchpad(board: chess.Board, move: chess.Move) -> bool:
    after = board.copy(stack=False)
    after.push(move)
    dst = move.to_square
    if not after.is_attacked_by(chess.BLACK, dst):
        return True
    # Safe against Black Queen (e.g. Qd8/Qa5) when White defends dst (e.g. Bc1 defends g5).
    return (
        not _is_attacked_by_black_non_queen(after, dst)
        and after.is_attacked_by(chess.WHITE, dst)
    )


def _is_safe_setup_move(board: chess.Board, move: chess.Move) -> bool:
    moved_piece = board.piece_at(move.from_square)
    if moved_piece is None:
        return False
    is_capture = board.is_capture(move)
    after = board.copy(stack=False)
    after.push(move)
    dst = move.to_square
    if not after.is_attacked_by(chess.BLACK, dst):
        return True
    if moved_piece.piece_type == chess.PAWN:
        return is_capture or after.is_attacked_by(chess.WHITE, dst)
    if _is_attacked_by_black_pawn(after, dst):
        return False
    return (
        is_capture
        or after.is_attacked_by(chess.WHITE, dst)
        or not _is_attacked_by_black_non_queen(after, dst)
    )


def _classify_alien_book_guidance(
    board: chess.Board,
    move: chess.Move,
    uci: str,
) -> tuple[str, str]:
    piece = board.piece_at(move.from_square)
    is_sac = (
        uci in _ALIEN_BRILLIANT_SAC_MOVES
        or (
            piece is not None
            and piece.piece_type == chess.KNIGHT
            and move.to_square in {chess.F7, chess.D7, chess.E6}
        )
        or (uci == "c4e6" and _is_black_pawn(board, chess.E6))
    )
    if is_sac:
        return "brilliant", "Alien Gambit · Bắt buộc thí Mã!!"
    return "best", "Chỉ dẫn Alien Gambit"


def find_dynamic_alien_gambit_move(board: chess.Board) -> AlienGuidedMove | None:
    """Off-book dynamic Alien Gambit single-arrow mandatory Knight-sacrifice solver."""

    if board.turn != chess.WHITE or board.fullmove_number > 12:
        return None
    occupied_count = len(board.piece_map())
    if occupied_count < 26:
        return None

    legal = list(board.legal_moves)
    if not legal:
        return None
    legal_by_uci = {mv.uci(): mv for mv in legal}

    white_knights = len(board.pieces(chess.KNIGHT, chess.WHITE))
    black_king_sq = board.king(chess.BLACK)
    f7_pawn = _is_black_pawn(board, chess.F7)
    d7_pawn = _is_black_pawn(board, chess.D7)
    queenside_d7_sac = black_king_sq in {chess.C8, chess.D8} and d7_pawn
    g5_alt_sac = _is_white_knight(board, chess.G5) and (
        _is_black_pawn(board, chess.E6) or _is_black_pawn(board, chess.H7)
    )
    sacrifice_pending = (
        white_knights >= 2
        and (occupied_count >= 27 or (queenside_d7_sac and occupied_count >= 26))
        and (black_king_sq == chess.E8 or f7_pawn or queenside_d7_sac or g5_alt_sac)
    )

    if not sacrifice_pending:
        if (
            white_knights == 1
            and board.fullmove_number <= 10
            and _is_white_knight(board, chess.G1)
            and not board.is_check()
        ):
            nf3 = legal_by_uci.get("g1f3")
            if nf3 is not None and _is_safe_setup_move(board, nf3):
                return AlienGuidedMove("g1f3", "best", "Chỉ dẫn Alien Gambit")
        return None

    # 1a. Mandatory Knight sacrifice on d7 when Black's King is queenside (c8/d8 adjacent to d7 pawn).
    if queenside_d7_sac:
        nxd7 = next(
            (
                mv
                for mv in legal
                if _is_white_knight(board, mv.from_square) and mv.to_square == chess.D7
            ),
            None,
        )
        if nxd7 is not None:
            return AlienGuidedMove(
                nxd7.uci(),
                "brilliant",
                "Alien Gambit · Bắt buộc thí Mã d7!!",
            )

    # 1b. Mandatory Knight sacrifice on f7!
    if black_king_sq == chess.E8 or f7_pawn:
        nxf7 = next(
            (
                mv
                for mv in legal
                if _is_white_knight(board, mv.from_square) and mv.to_square == chess.F7
            ),
            None,
        )
        if nxf7 is not None:
            return AlienGuidedMove(
                nxf7.uci(),
                "brilliant",
                "Alien Gambit · Bắt buộc thí Mã f7!!",
            )

    # 2. Alternative Knight sacrifice on e6 / h7 if Knight is already on g5.
    if _is_white_knight(board, chess.G5):
        if "g5e6" in legal_by_uci:
            return AlienGuidedMove("g5e6", "brilliant", "Alien Gambit · Bắt buộc thí Mã e6!!")
        if "g5h7" in legal_by_uci and board.piece_at(chess.H7) is not None:
            return AlienGuidedMove("g5h7", "brilliant", "Alien Gambit · Bắt buộc thí Mã h7!!")

    # 3. Check evasion without retreating a Knight poised on g5 or e5.
    poised_squares = {chess.G5, chess.E5}
    if board.is_check() and any(_is_white_knight(board, sq) for sq in poised_squares):
        for pref in ("c1d2", "c2c3", "b1c3", "f1e2", "d1d2"):
            if pref in legal_by_uci:
                return AlienGuidedMove(pref, "best", "Chỉ dẫn Alien Gambit")
        keep_poised = next(
            (mv for mv in legal if mv.from_square not in poised_squares),
            None,
        )
        if keep_poised is not None:
            return AlienGuidedMove(keep_poised.uci(), "best", "Chỉ dẫn Alien Gambit")

    # 4. Jump a Knight to Launchpad g5 or e5 (or e5/c5 targeting queenside d7).
    if queenside_d7_sac:
        for uci in ("f3e5", "d3e5", "c4e5", "g4e5", "e4c5", "d3c5", "a4c5"):
            mv = legal_by_uci.get(uci)
            if (
                mv is not None
                and _is_white_knight(board, mv.from_square)
                and _is_safe_alien_launchpad(board, mv)
            ):
                return AlienGuidedMove(uci, "best", "Chỉ dẫn Alien Gambit · Đưa Mã dọa thí d7")
        any_d7_launch = next(
            (
                mv
                for mv in legal
                if _is_white_knight(board, mv.from_square)
                and mv.to_square in {chess.E5, chess.C5}
                and _is_safe_alien_launchpad(board, mv)
            ),
            None,
        )
        if any_d7_launch is not None:
            return AlienGuidedMove(
                any_d7_launch.uci(),
                "best",
                "Chỉ dẫn Alien Gambit · Đưa Mã dọa thí d7",
            )

    launch_candidates = ("e4g5", "f3g5", "h3g5", "f3e5", "c4e5", "d3e5", "g4e5")
    for uci in launch_candidates:
        mv = legal_by_uci.get(uci)
        if (
            mv is not None
            and _is_white_knight(board, mv.from_square)
            and _is_safe_alien_launchpad(board, mv)
        ):
            return AlienGuidedMove(uci, "best", "Chỉ dẫn Alien Gambit · Đưa Mã dọa thí f7")

    any_safe_launch = next(
        (
            mv
            for mv in legal
            if _is_white_knight(board, mv.from_square)
            and mv.to_square in {chess.G5, chess.E5}
            and _is_safe_alien_launchpad(board, mv)
        ),
        None,
    )
    if any_safe_launch is not None:
        return AlienGuidedMove(
            any_safe_launch.uci(),
            "best",
            "Chỉ dẫn Alien Gambit · Đưa Mã dọa thí f7",
        )

    # 5. Safe setup cascade: e2e4 -> Nxe4 -> exd5 -> d2d4, g1f3, b1c3, f1c4, d2d3, b1d2, f1d3.
    e4_mv = legal_by_uci.get("e2e4")
    if e4_mv is not None and _is_safe_setup_move(board, e4_mv):
        return AlienGuidedMove("e2e4", "best", "Chỉ dẫn Alien Gambit")

    for uci in ("c3e4", "d2e4", "f3e4"):
        mv = legal_by_uci.get(uci)
        if (
            mv is not None
            and _is_white_knight(board, mv.from_square)
            and _is_safe_setup_move(board, mv)
        ):
            return AlienGuidedMove(uci, "best", "Chỉ dẫn Alien Gambit")

    d2_piece = board.piece_at(chess.D2)
    if (
        d2_piece is not None
        and d2_piece.color == chess.WHITE
        and d2_piece.piece_type == chess.PAWN
        and _is_black_pawn(board, chess.D5)
        and "e4d5" in legal_by_uci
    ):
        return AlienGuidedMove("e4d5", "best", "Chỉ dẫn Alien Gambit")

    for uci in ("d2d4", "g1f3", "b1c3", "f1c4", "d2d3", "b1d2", "f1d3"):
        mv = legal_by_uci.get(uci)
        if mv is not None and _is_safe_setup_move(board, mv):
            return AlienGuidedMove(uci, "best", "Chỉ dẫn Alien Gambit")

    # 6. Forced Knight-sacrifice wall breaker: Nxd6+ / Nxf6+ / Ne5 / Ng5.
    forced_check_sac = next(
        (
            mv
            for mv in legal
            if _is_white_knight(board, mv.from_square)
            and mv.to_square in {chess.D6, chess.F6}
            and board.gives_check(mv)
        ),
        None,
    )
    if forced_check_sac is not None:
        return AlienGuidedMove(
            forced_check_sac.uci(),
            "brilliant",
            "Alien Gambit · Bắt buộc lao Mã thí!!",
        )

    forced_charge = next(
        (
            mv
            for mv in legal
            if _is_white_knight(board, mv.from_square)
            and mv.to_square in {chess.E5, chess.G5}
        ),
        None,
    )
    if forced_charge is not None:
        return AlienGuidedMove(
            forced_charge.uci(),
            "brilliant",
            "Alien Gambit · Bắt buộc lao Mã thí!!",
        )

    return None


def _build_guided_suggestion(
    board: chess.Board,
    move: chess.Move,
    uci: str,
    category: str,
    reason: str,
    by_move: dict[str, dict[str, Any]],
    fallback_eval: Any,
) -> dict[str, Any]:
    existing = by_move.get(uci)
    entry = dict(existing) if existing is not None else {"move": uci}
    entry["move"] = uci
    if not entry.get("san"):
        entry["san"] = board.san(move)
    entry["category"] = category
    if entry.get("evaluation") is None and fallback_eval is not None:
        entry["evaluation"] = fallback_eval
    entry.setdefault("depth", 0)
    entry.setdefault("loss_cp", 0)
    entry["reason"] = reason
    return entry


def preferred_opening_moves(fen: str, opening_key: str) -> list[str]:
    if not opening_key:
        return []
    try:
        board = chess.Board(fen)
    except ValueError:
        return []

    is_alien = opening_key == "alien_gambit"
    max_fullmove = 16 if is_alien else 12
    if board.fullmove_number <= max_fullmove:
        key = _pos_key(board)
        book = _WHITE_BOOK if board.turn == chess.WHITE else _BLACK_BOOK
        candidates = book.get(opening_key, {}).get(key, [])
        limit = 1 if is_alien else 2
        result: list[str] = []
        for uci in candidates:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                continue
            if move in board.legal_moves and uci not in result:
                result.append(uci)
            if len(result) == limit:
                break
        if result:
            return result

    if is_alien and board.turn == chess.WHITE:
        dyn = find_dynamic_alien_gambit_move(board)
        if dyn is not None:
            return [dyn.uci]

    return []


def preferred_opening_move(fen: str, opening_key: str) -> str | None:
    moves = preferred_opening_moves(fen, opening_key)
    return moves[0] if moves else None


def apply_opening_preference(
    fen: str,
    suggestions: list[dict[str, Any]],
    opening_key: str,
) -> list[dict[str, Any]]:
    if not opening_key:
        return suggestions
    try:
        board = chess.Board(fen)
    except ValueError:
        return suggestions

    by_move = {str(item.get("move") or ""): item for item in suggestions}
    fallback_eval = suggestions[0].get("evaluation") if suggestions else None

    if opening_key == "alien_gambit":
        if board.fullmove_number <= 16:
            book = _WHITE_BOOK if board.turn == chess.WHITE else _BLACK_BOOK
            candidates = book.get(opening_key, {}).get(_pos_key(board), [])
            for uci in candidates[:1]:
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    continue
                if move in board.legal_moves:
                    category, reason = _classify_alien_book_guidance(board, move, uci)
                    return [
                        _build_guided_suggestion(
                            board,
                            move,
                            uci,
                            category,
                            reason,
                            by_move,
                            fallback_eval,
                        )
                    ]

        if board.turn == chess.WHITE:
            dyn = find_dynamic_alien_gambit_move(board)
            if dyn is not None:
                try:
                    move = chess.Move.from_uci(dyn.uci)
                except ValueError:
                    move = None
                if move is not None and move in board.legal_moves:
                    return [
                        _build_guided_suggestion(
                            board,
                            move,
                            dyn.uci,
                            dyn.category,
                            dyn.reason,
                            by_move,
                            fallback_eval,
                        )
                    ]

            if (
                board.fullmove_number <= 10
                and len(board.piece_map()) >= 24
                and suggestions
            ):
                return suggestions[:1]

        return suggestions

    book_moves = preferred_opening_moves(fen, opening_key)
    if not book_moves:
        return suggestions

    book_suggestions: list[dict[str, Any]] = []
    for index, uci in enumerate(book_moves[:2]):
        existing = by_move.get(uci)
        entry = dict(existing) if existing is not None else {"move": uci}
        entry["move"] = uci
        if not entry.get("san"):
            try:
                move = chess.Move.from_uci(uci)
                if move in board.legal_moves:
                    entry["san"] = board.san(move)
            except ValueError:
                pass
        entry["category"] = "best" if index == 0 else "good"
        entry["reason"] = "Trong sách khai cuộc"
        book_suggestions.append(entry)
    return book_suggestions
