from __future__ import annotations

import math
import sys
from typing import Any

import chess
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QMouseEvent, QPaintEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget

from app.desktop.pieces import get_piece_renderer
from app.desktop.stealth_live import set_hwnd_capture_excluded


PIECES = {
    "K": "♔",
    "Q": "♕",
    "R": "♖",
    "B": "♗",
    "N": "♘",
    "P": "♙",
    "k": "♚",
    "q": "♛",
    "r": "♜",
    "b": "♝",
    "n": "♞",
    "p": "♟",
}

MOVE_LEGEND = (
    "Xanh lá ★: chính xác nhất · Xanh lá ✓: nước đi tốt · "
    "Xanh dương !!: thiên tài · Đỏ: premove"
)


def expand_board_fen(board_fen: str) -> list[str]:
    result: list[str] = []
    for rank in board_fen.split("/"):
        for token in rank:
            if token.isdigit():
                result.extend([""] * int(token))
            else:
                result.append(token)
    return result if len(result) == 64 else [""] * 64


def _is_opening_guided_reason(reason: Any) -> bool:
    text = str(reason or "").lower()
    return "khai cuộc" in text or "alien gambit" in text


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def stabilize_move_suggestions(
    previous: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep arrow slots stable when a re-analysis only reorders the same moves.

    Stockfish can swap two near-equal MultiPV ranks between searches of the
    same position. Repainting the whole set makes the overlay visibly jump.
    Previous slot order is reused when ``previous`` and ``incoming`` carry the
    same non-empty multiset of ``(move, category)`` (``len >= 2``), except when
    rank-0's ``(move, reason)`` changed to/from an opening-guided move or
    multiple moves share ``"best"`` and rank-0 (``★``) shifted by ``>= 25 cp``.
    """

    if len(previous) < 2 or len(previous) != len(incoming):
        return incoming

    def key(item: dict[str, Any]) -> tuple[str, str]:
        return (str(item.get("move") or ""), str(item.get("category") or ""))

    previous_keys = [key(item) for item in previous]
    incoming_keys = [key(item) for item in incoming]
    if not all(move for move, _category in previous_keys):
        return incoming
    if sorted(previous_keys) != sorted(incoming_keys):
        return incoming
    if previous_keys == incoming_keys:
        return incoming

    prev0 = previous[0]
    inc0 = incoming[0]
    prev0_move = str(prev0.get("move") or "")
    inc0_move = str(inc0.get("move") or "")
    prev0_reason = str(prev0.get("reason") or "")
    inc0_reason = str(inc0.get("reason") or "")
    if (
        _is_opening_guided_reason(prev0_reason)
        or _is_opening_guided_reason(inc0_reason)
    ) and (prev0_move, prev0_reason) != (inc0_move, inc0_reason):
        return incoming

    best_count = sum(1 for _move, cat in incoming_keys if cat == "best")
    if best_count >= 2 and prev0_move != inc0_move:
        prev_by_move = {str(item.get("move") or ""): item for item in previous}
        inc_by_move = {str(item.get("move") or ""): item for item in incoming}
        prev0_loss_before = _optional_float(prev0.get("loss_cp"))
        prev0_loss_after = _optional_float(
            inc_by_move.get(prev0_move, {}).get("loss_cp")
        )
        inc0_loss_before = _optional_float(
            prev_by_move.get(inc0_move, {}).get("loss_cp")
        )
        inc0_loss_after = _optional_float(inc0.get("loss_cp"))
        deltas = [
            abs(a - b)
            for a, b in (
                (prev0_loss_after, inc0_loss_after),
                (prev0_loss_after, prev0_loss_before),
                (inc0_loss_before, inc0_loss_after),
            )
            if a is not None and b is not None
        ]
        if deltas and max(deltas) >= 25.0:
            return incoming

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in incoming:
        buckets.setdefault(key(item), []).append(item)
    return [buckets[item_key].pop(0) for item_key in previous_keys]


class ChessBoardWidget(QWidget):
    square_clicked = Signal(str)
    move_dropped = Signal(str, str)
    right_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._board_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        self._orientation = "white"
        self._candidate_moves: list[str] = []
        self._move_suggestions: list[dict[str, object]] = []
        self._display_move_count = 4
        self._arrow_opacity = 0.9
        self._sparkle_phase = 0.0
        self._last_move: str | None = None
        self._interactive = False
        self._selected_square: str | None = None
        self._legal_targets: set[str] = set()
        self._capture_targets: set[str] = set()
        self._check_square: str | None = None
        self._wrong_squares: set[str] = set()
        self._queued_premove: tuple[str, str] | None = None
        self._drag_start_pos: QPointF | None = None
        self._drag_pos: QPointF | None = None
        self._drag_from_square: str | None = None
        self._drag_piece: str | None = None
        self._is_dragging = False
        self._sparkle_timer = QTimer(self)
        self._sparkle_timer.setInterval(110)
        self._sparkle_timer.timeout.connect(self._advance_sparkles)
        self.setMinimumSize(220, 220)
        self.setToolTip(MOVE_LEGEND)

    def set_interactive(self, enabled: bool) -> None:
        self._interactive = bool(enabled)
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if self._interactive
            else Qt.CursorShape.ArrowCursor
        )

    def set_selection(
        self,
        selected_square: str | None,
        legal_targets: set[str] | None = None,
        capture_targets: set[str] | None = None,
    ) -> None:
        self._selected_square = selected_square
        self._legal_targets = set(legal_targets or ())
        self._capture_targets = set(capture_targets or ())
        self.update()

    def set_check_square(self, square: str | None) -> None:
        self._check_square = square
        self.update()

    def set_wrong_squares(
        self, from_square: str | None = None, to_square: str | None = None
    ) -> None:
        self._wrong_squares = {sq for sq in (from_square, to_square) if sq}
        self.update()

    def set_queued_premove(self, from_square: str | None, to_square: str | None = None) -> None:
        if from_square and to_square:
            self._queued_premove = (from_square, to_square)
        else:
            self._queued_premove = None
        self.update()

    def _piece_at_square(self, square: str) -> str | None:
        pieces = expand_board_fen(self._board_fen)
        parsed = chess.parse_square(square)
        file_index = chess.square_file(parsed)
        rank_index = chess.square_rank(parsed)
        natural_index = (7 - rank_index) * 8 + file_index
        piece = pieces[natural_index]
        return piece or None

    def sizeHint(self) -> QSize:
        return QSize(360, 360)

    def set_position(
        self,
        board_fen: str,
        *,
        last_move: str | None = None,
        best_move: str | None = None,
    ) -> None:
        self._board_fen = board_fen
        self._last_move = last_move
        self.set_best_move(best_move)

    def set_best_move(self, move: str | None) -> None:
        self.set_move_suggestions(
            [{"move": move, "category": "best"}] if move else []
        )

    def set_premove(self, move: str, reason: str) -> None:
        self.set_move_suggestions([{"move": move, "category": "premove", "reason": reason}])

    def set_candidate_moves(
        self,
        moves: list[str],
        *,
        primary_quality: str = "best",
        quality_reason: str | None = None,
    ) -> None:
        suggestions: list[dict[str, object]] = []
        for index, raw_move in enumerate(moves):
            try:
                move = chess.Move.from_uci(str(raw_move)).uci()
            except ValueError:
                continue
            suggestions.append(
                {
                    "move": move,
                    "category": (
                        "brilliant"
                        if index == 0 and primary_quality in {"brilliant", "legendary"}
                        else "best" if index == 0 else "good"
                    ),
                    "reason": quality_reason if index == 0 else None,
                }
            )
        self.set_move_suggestions(suggestions)

    def set_move_suggestions(self, suggestions: list[dict[str, Any]]) -> None:
        """Cache up to four legal-looking, explicitly categorized arrows."""

        valid_categories = {"best", "good", "brilliant", "premove"}
        normalized: list[dict[str, Any]] = []
        used: set[str] = set()
        for raw in suggestions:
            if not isinstance(raw, dict):
                continue
            try:
                move = chess.Move.from_uci(str(raw.get("move") or "")).uci()
            except ValueError:
                continue
            category = str(raw.get("category") or "good")
            if category not in valid_categories or move in used:
                continue
            entry = dict(raw)
            entry["move"] = move
            entry["category"] = category
            normalized.append(entry)
            used.add(move)
            if len(normalized) == 4:
                break

        normalized = stabilize_move_suggestions(self._move_suggestions, normalized)
        self._move_suggestions = normalized
        self._candidate_moves = [str(item["move"]) for item in normalized]
        reasons = [
            str(item["reason"])
            for item in normalized
            if item.get("reason")
        ]
        self.setToolTip("\n".join([MOVE_LEGEND, *reasons]))
        self._update_sparkle_timer()
        self.update()

    def set_display_move_count(self, count: int) -> None:
        """Choose how many of the cached Stockfish candidates are painted."""

        self._display_move_count = max(1, min(4, int(count)))
        self._update_sparkle_timer()
        self.update()

    def set_arrow_opacity(self, opacity: float) -> None:
        self._arrow_opacity = max(0.2, min(1.0, float(opacity)))
        self.update()

    def _update_sparkle_timer(self) -> None:
        active = any(
            item.get("category") == "brilliant"
            for item in self._move_suggestions[: self._display_move_count]
        )
        if active and not self._sparkle_timer.isActive():
            self._sparkle_timer.start()
        elif not active:
            self._sparkle_timer.stop()

    def _advance_sparkles(self) -> None:
        self._sparkle_phase = (self._sparkle_phase + 0.42) % (math.tau)
        self.update()

    def set_orientation(self, orientation: str) -> None:
        self._orientation = orientation
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height())
        x_offset = (self.width() - side) / 2
        y_offset = (self.height() - side) / 2
        cell = side / 8
        pieces = expand_board_fen(self._board_fen)
        last_squares = set()
        if self._last_move and len(self._last_move) >= 4:
            last_squares = {self._last_move[:2], self._last_move[2:4]}
        premove_squares = {}
        for item in self._move_suggestions[: self._display_move_count]:
            if item["category"] == "premove":
                move = str(item["move"])
                premove_squares[move[:2]] = QColor(246, 68, 78, 95)
                premove_squares[move[2:4]] = QColor(246, 68, 78, 150)
        if self._queued_premove is not None:
            premove_squares[self._queued_premove[0]] = QColor(246, 68, 78, 95)
            premove_squares[self._queued_premove[1]] = QColor(246, 68, 78, 150)

        piece_font = QFont("Segoe UI Symbol")
        piece_font.setPixelSize(max(18, int(cell * 0.73)))
        coord_font = QFont("Segoe UI")
        coord_font.setPixelSize(max(7, int(cell * 0.13)))
        coord_font.setBold(True)

        for visual_index in range(64):
            row, col = divmod(visual_index, 8)
            natural_index = visual_index if self._orientation == "white" else 63 - visual_index
            square = self._index_to_square(natural_index)
            rect = QRectF(x_offset + col * cell, y_offset + row * cell, cell, cell)
            is_light = (row + col) % 2 == 0
            color = QColor("#eeeed2") if is_light else QColor("#769656")
            painter.fillRect(rect, color)
            if square in last_squares:
                painter.fillRect(rect, QColor(246, 246, 105, 165))
            if square in premove_squares:
                painter.fillRect(rect, premove_squares[square])
            if square == self._check_square:
                painter.fillRect(rect, QColor(235, 65, 65, 145))
            if square in self._wrong_squares:
                painter.fillRect(rect, QColor(235, 65, 65, 165))
            if square == self._selected_square:
                painter.fillRect(rect, QColor(246, 246, 105, 195))

            piece = pieces[natural_index]
            if piece and not (self._is_dragging and square == self._drag_from_square):
                renderer = get_piece_renderer(piece)
                if renderer is not None:
                    pad = cell * 0.04
                    renderer.render(painter, rect.adjusted(pad, pad, -pad, -pad))
                else:
                    painter.setFont(piece_font)
                    painter.setPen(QPen(QColor("#fffef6") if piece.isupper() else QColor("#20241c"), 1.1))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, PIECES[piece])

            if square in self._legal_targets:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(20, 26, 16, 115))
                painter.drawEllipse(rect.center(), cell * 0.14, cell * 0.14)
            elif square in self._capture_targets:
                ring_inset = cell * 0.10
                painter.setPen(QPen(QColor(20, 26, 16, 125), max(2.5, cell * 0.08)))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(
                    rect.adjusted(ring_inset, ring_inset, -ring_inset, -ring_inset)
                )

            painter.setFont(coord_font)
            painter.setPen(QColor("#769656") if is_light else QColor("#eeeed2"))
            if col == 0:
                painter.drawText(rect.adjusted(3, 2, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, square[1])
            if row == 7:
                painter.drawText(rect.adjusted(0, 0, -3, -2), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, square[0])

        arrow_styles = {
            "best": (QColor(217, 255, 72, 232), 0.12),
            "good": (QColor(91, 207, 106, 215), 0.105),
            "premove": (QColor(255, 92, 85, 235), 0.12),
            "brilliant": (QColor(38, 194, 163, 238), 0.12),
        }
        # Paint later alternatives first so the strongest arrow remains clear
        # when two choices share part of their path.
        visible_count = min(self._display_move_count, len(self._move_suggestions))
        visible = self._move_suggestions[:visible_count]
        dup_ranks, promo_chars, promo_slots = self._compute_arrow_layout(
            visible, arrow_styles
        )
        for index in range(visible_count - 1, -1, -1):
            suggestion = visible[index]
            move = str(suggestion["move"])
            category = str(suggestion["category"])
            start = self._square_center(move[:2], x_offset, y_offset, cell)
            end = self._square_center(move[2:4], x_offset, y_offset, cell)
            color, width_scale = arrow_styles[category]
            color = QColor(color)
            color.setAlpha(max(10, min(255, round(color.alpha() * self._arrow_opacity))))
            if category == "brilliant":
                marker = "!!"
            elif category == "best" and index == 0:
                marker = "★"
            elif category in {"best", "good"}:
                marker = "✓"
            else:
                marker = ""
            self._draw_arrow(
                painter,
                start,
                end,
                cell,
                color=color,
                width_scale=width_scale,
                glow=category == "brilliant",
                dup_rank=dup_ranks[index],
            )
            if marker:
                self._draw_arrow_marker(painter, end, cell, marker, color)
            if category == "brilliant":
                self._draw_sparkles(painter, start, end, cell)
        for index in range(visible_count - 1, -1, -1):
            promo_char = promo_chars[index]
            if not promo_char:
                continue
            move = str(visible[index]["move"])
            end = self._square_center(move[2:4], x_offset, y_offset, cell)
            self._draw_promotion_badge(
                painter,
                end,
                cell,
                promo_char,
                slot=promo_slots[index],
            )

        if self._queued_premove is not None:
            start = self._square_center(self._queued_premove[0], x_offset, y_offset, cell)
            end = self._square_center(self._queued_premove[1], x_offset, y_offset, cell)
            self._draw_arrow(
                painter,
                start,
                end,
                cell,
                color=QColor(255, 92, 85, 235),
                width_scale=0.12,
                glow=False,
            )

        if self._is_dragging and self._drag_pos is not None and self._drag_piece:
            drag_rect = QRectF(
                self._drag_pos.x() - cell * 0.54,
                self._drag_pos.y() - cell * 0.54,
                cell * 1.08,
                cell * 1.08,
            )
            renderer = get_piece_renderer(self._drag_piece)
            if renderer is not None:
                renderer.render(painter, drag_rect)
            else:
                drag_font = QFont("Segoe UI Symbol")
                drag_font.setPixelSize(max(20, int(cell * 0.86)))
                painter.setFont(drag_font)
                painter.setPen(
                    QPen(QColor("#fffef6") if self._drag_piece.isupper() else QColor("#20241c"), 1.2)
                )
                painter.drawText(drag_rect, Qt.AlignmentFlag.AlignCenter, PIECES[self._drag_piece])

    @staticmethod
    def _index_to_square(index: int) -> str:
        row, col = divmod(index, 8)
        return f"{'abcdefgh'[col]}{8 - row}"

    def _square_center(self, square: str, x_offset: float, y_offset: float, cell: float) -> QPointF:
        col, row = self._square_grid_position(square, self._orientation)
        return QPointF(x_offset + (col + 0.5) * cell, y_offset + (row + 0.5) * cell)

    @staticmethod
    def _square_grid_position(square: str, orientation: str) -> tuple[int, int]:
        parsed = chess.parse_square(square)
        file_index = chess.square_file(parsed)
        rank_index = chess.square_rank(parsed)
        if orientation == "white":
            return file_index, 7 - rank_index
        return 7 - file_index, rank_index

    @staticmethod
    def _compute_arrow_layout(
        visible: list[dict[str, Any]],
        valid_categories: set[str] | dict[str, Any],
    ) -> tuple[list[int], list[str], list[int]]:
        pair_counts: dict[str, int] = {}
        dest_promo_counts: dict[str, int] = {}
        dup_ranks = [0] * len(visible)
        promo_chars = [""] * len(visible)
        promo_slots = [0] * len(visible)
        for idx, item in enumerate(visible):
            move = str(item.get("move") or "")
            category = str(item.get("category") or "good")
            if len(move) < 4 or category not in valid_categories:
                continue
            pair = move[:4]
            dup_rank = pair_counts.get(pair, 0)
            dup_ranks[idx] = dup_rank
            pair_counts[pair] = dup_rank + 1
            if len(move) == 5 and move[4].lower() in {"q", "n", "r", "b"}:
                promo_chars[idx] = move[4].lower()
                dest = move[2:4]
                slot = dest_promo_counts.get(dest, 0)
                promo_slots[idx] = min(3, slot)
                dest_promo_counts[dest] = slot + 1
        return dup_ranks, promo_chars, promo_slots

    @staticmethod
    def _draw_arrow(
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        cell: float,
        *,
        color: QColor,
        width_scale: float,
        glow: bool = False,
        dup_rank: int = 0,
    ) -> None:
        direction = end - start
        length = math.hypot(direction.x(), direction.y())
        if length < 1:
            return
        unit = QPointF(direction.x() / length, direction.y() / length)
        normal = QPointF(-unit.y(), unit.x())
        if dup_rank > 0:
            perp_shift = (
                (1.0 if dup_rank % 2 == 1 else -1.0)
                * ((dup_rank + 1) // 2)
                * (0.055 * cell)
            )
            perp_offset = normal * perp_shift
            tip_pullback = 0.04 * min(2, dup_rank) * cell
        else:
            perp_offset = QPointF(0.0, 0.0)
            tip_pullback = 0.0
        shifted_start = start + perp_offset
        shifted_end = end + perp_offset
        tip = shifted_end - unit * (cell * 0.13 + tip_pullback)
        line_end = tip - unit * (cell * 0.23)
        if glow:
            glow_color = QColor(color)
            glow_color.setAlpha(58)
            painter.setPen(
                QPen(
                    glow_color,
                    max(7.0, cell * width_scale * 2.1),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawLine(shifted_start, line_end)
        painter.setPen(
            QPen(
                color,
                max(3.5, cell * width_scale),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawLine(shifted_start, line_end)
        arrow = QPolygonF(
            [
                tip,
                line_end + normal * (cell * 0.2),
                line_end - normal * (cell * 0.2),
            ]
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(arrow)

    def _draw_sparkles(
        self,
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        cell: float,
    ) -> None:
        direction = end - start
        length = math.hypot(direction.x(), direction.y())
        if length < 1:
            return
        normal = QPointF(-direction.y() / length, direction.x() / length)
        painter.setPen(Qt.PenStyle.NoPen)
        for index, progress in enumerate((0.2, 0.4, 0.6, 0.79)):
            pulse = (math.sin(self._sparkle_phase + index * 1.55) + 1) / 2
            offset = normal * cell * (0.11 if index % 2 == 0 else -0.11)
            center = start + direction * progress + offset
            radius = cell * (0.018 + 0.022 * pulse)
            color = QColor(190, 230, 255, int(95 + 150 * pulse))
            painter.setBrush(color)
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(center.x(), center.y() - radius * 1.7),
                        QPointF(center.x() + radius, center.y()),
                        QPointF(center.x(), center.y() + radius * 1.7),
                        QPointF(center.x() - radius, center.y()),
                    ]
                )
            )

    @staticmethod
    def _draw_arrow_marker(
        painter: QPainter,
        end: QPointF,
        cell: float,
        marker: str,
        color: QColor,
    ) -> None:
        radius = max(8.0, cell * 0.17)
        center = end + QPointF(cell * 0.21, -cell * 0.21)
        badge = QRectF(
            center.x() - radius,
            center.y() - radius,
            radius * 2,
            radius * 2,
        )
        badge_colors = {
            "★": QColor("#81b64c"),
            "✓": QColor("#5bcf6a"),
            "!!": QColor("#26c2a3"),
        }
        badge_fill = badge_colors.get(marker, color)
        background = QColor(badge_fill.red(), badge_fill.green(), badge_fill.blue(), 242)
        painter.setPen(QPen(QColor(255, 255, 255, 235), max(1.3, cell * 0.025)))
        painter.setBrush(background)
        painter.drawEllipse(badge)
        if marker == "★":
            points = []
            for index in range(10):
                angle = -math.pi / 2 + index * math.pi / 5
                point_radius = radius * (0.58 if index % 2 == 0 else 0.25)
                points.append(
                    QPointF(
                        center.x() + math.cos(angle) * point_radius,
                        center.y() + math.sin(angle) * point_radius,
                    )
                )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#ffffff"))
            painter.drawPolygon(QPolygonF(points))
            return

        if marker == "✓":
            painter.setPen(
                QPen(
                    QColor("#ffffff"),
                    max(1.8, radius * 0.22),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(
                QPolygonF(
                    [
                        QPointF(center.x() - radius * 0.40, center.y() + radius * 0.05),
                        QPointF(center.x() - radius * 0.08, center.y() + radius * 0.38),
                        QPointF(center.x() + radius * 0.44, center.y() - radius * 0.32),
                    ]
                )
            )
            return

        painter.setPen(
            QPen(
                QColor("#ffffff"),
                max(1.6, radius * 0.18),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.setBrush(QColor("#ffffff"))
        for offset in (-radius * 0.25, radius * 0.25):
            x = center.x() + offset
            painter.drawLine(
                QPointF(x, center.y() - radius * 0.42),
                QPointF(x, center.y() + radius * 0.12),
            )
            painter.drawEllipse(
                QPointF(x, center.y() + radius * 0.4),
                radius * 0.07,
                radius * 0.07,
            )

    @staticmethod
    def _draw_promotion_badge(
        painter: QPainter,
        end: QPointF,
        cell: float,
        promo_char: str,
        slot: int = 0,
    ) -> None:
        promo_accents = {
            "q": "#FFD54F",
            "n": "#26C2A3",
            "r": "#64B5F6",
            "b": "#FFB74D",
        }
        key = str(promo_char or "").lower()
        if key not in promo_accents:
            return

        slot_offsets = (
            (-0.22 * cell, -0.22 * cell),
            (-0.22 * cell, 0.22 * cell),
            (0.22 * cell, 0.22 * cell),
            (0.0, 0.24 * cell),
        )
        dx, dy = slot_offsets[max(0, min(3, int(slot)))]
        w = max(20.0, cell * 0.38)
        h = max(14.0, cell * 0.26)
        border_w = max(1.6, cell * 0.032)
        max_dx = max(0.0, 0.48 * cell - w / 2.0 - border_w / 2.0)
        max_dy = max(0.0, 0.48 * cell - h / 2.0 - border_w / 2.0)
        dx = max(-max_dx, min(max_dx, dx))
        dy = max(-max_dy, min(max_dy, dy))
        center = QPointF(end.x() + dx, end.y() + dy)
        pill = QRectF(center.x() - w / 2.0, center.y() - h / 2.0, w, h)
        radius = h * 0.48

        fill = QColor("#141911")
        fill.setAlpha(246)
        accent = QColor(promo_accents[key])

        painter.save()
        painter.setPen(QPen(accent, border_w))
        painter.setBrush(fill)
        painter.drawRoundedRect(pill, radius, radius)

        font = QFont("Segoe UI")
        font.setBold(True)
        font.setPixelSize(max(9, round(cell * 0.175)))
        painter.setFont(font)
        painter.setPen(accent)
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, f"={key.upper()}")
        painter.restore()

    def _pos_to_square(self, pos: QPointF) -> str | None:
        side = min(self.width(), self.height())
        cell = side / 8
        if cell <= 0:
            return None
        x_offset = (self.width() - side) / 2
        y_offset = (self.height() - side) / 2
        col = math.floor((pos.x() - x_offset) / cell)
        row = math.floor((pos.y() - y_offset) / cell)
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        file_index = col if self._orientation == "white" else 7 - col
        rank_index = (7 - row) if self._orientation == "white" else row
        return chess.square_name(chess.square(file_index, rank_index))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._interactive:
            if event.button() == Qt.MouseButton.RightButton:
                self._drag_start_pos = None
                self._drag_pos = None
                self._drag_from_square = None
                self._drag_piece = None
                self._is_dragging = False
                self.right_clicked.emit()
                self.update()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                square = self._pos_to_square(event.position())
                if square is not None:
                    self._drag_start_pos = event.position()
                    self._drag_pos = event.position()
                    self._drag_from_square = square
                    self._drag_piece = self._piece_at_square(square)
                    self._is_dragging = False
                    self.square_clicked.emit(square)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._interactive
            and self._drag_from_square is not None
            and self._drag_piece is not None
            and self._drag_start_pos is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            if not self._is_dragging:
                threshold = max(6, QApplication.startDragDistance())
                if (event.position() - self._drag_start_pos).manhattanLength() >= threshold:
                    self._is_dragging = True
            if self._is_dragging:
                self._drag_pos = event.position()
                self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._interactive and event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self._is_dragging
            from_square = self._drag_from_square
            self._drag_start_pos = None
            self._drag_pos = None
            self._drag_from_square = None
            self._drag_piece = None
            self._is_dragging = False
            if was_dragging and from_square is not None:
                target_square = self._pos_to_square(event.position())
                self.update()
                if target_square is not None and target_square != from_square:
                    self.move_dropped.emit(from_square, target_square)
        super().mouseReleaseEvent(event)


class BoardOverlayWindow(QWidget):
    """Click-through transparent overlay painting engine arrows & eval bar onto the real board."""

    BAR_WIDTH = 22
    BAR_GAP = 6

    def __init__(self) -> None:
        super().__init__(None)
        self._orientation = "white"
        self._move_suggestions: list[dict[str, object]] = []
        self._display_move_count = 4
        self._arrow_opacity = 0.9
        self._evaluation: dict[str, object] | None = None
        self._show_eval_bar = True
        self._board_rect_raw: QRect | None = None
        self._eval_left_pad = 0
        self._exclude_from_capture = False
        self._exclude_applied: bool | None = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    def _apply_capture_affinity(self) -> None:
        if sys.platform != "win32":
            return
        if not self.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            return
        hwnd = int(self.winId())
        if not hwnd:
            return
        if set_hwnd_capture_excluded(hwnd, self._exclude_from_capture):
            self._exclude_applied = self._exclude_from_capture

    def set_exclude_from_capture(self, exclude: bool) -> None:
        self._exclude_from_capture = bool(exclude)
        if self.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            self._apply_capture_affinity()

    def event(self, ev: QEvent) -> bool:
        res = super().event(ev)
        if ev.type() == QEvent.Type.WinIdChange:
            self._exclude_applied = None
            self._apply_capture_affinity()
        return res

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_capture_affinity()

    def set_orientation(self, orientation: str) -> None:
        self._orientation = orientation
        self.update()

    def set_display_move_count(self, count: int) -> None:
        self._display_move_count = max(1, min(4, int(count)))
        self.update()

    def set_arrow_opacity(self, opacity: float) -> None:
        self._arrow_opacity = max(0.2, min(1.0, float(opacity)))
        self.update()

    def set_evaluation(self, evaluation: dict[str, object] | None) -> None:
        self._evaluation = dict(evaluation) if evaluation else None
        self.update()

    def set_show_eval_bar(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._show_eval_bar == enabled:
            return
        self._show_eval_bar = enabled
        if self._board_rect_raw is not None:
            self.set_board_geometry(self._board_rect_raw)
        self.update()

    def set_move_suggestions(self, suggestions: list[dict[str, Any]]) -> None:
        incoming = list(suggestions[:4])
        self._move_suggestions = stabilize_move_suggestions(
            self._move_suggestions, incoming
        )
        self.update()

    def set_board_geometry(self, rect: QRect) -> None:
        if rect.isValid() and rect.width() >= 100 and rect.height() >= 100:
            self._board_rect_raw = QRect(rect)
            pad = self.BAR_WIDTH + self.BAR_GAP if self._show_eval_bar else 0
            # Keep bar inside screen bounds if board is flush against left edge.
            left_pad = min(pad, max(0, rect.left())) if pad > 0 else 0
            self._eval_left_pad = left_pad
            self.setGeometry(
                QRect(
                    rect.left() - left_pad,
                    rect.top(),
                    rect.width() + left_pad,
                    rect.height(),
                )
            )

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        if not self._move_suggestions and not (self._show_eval_bar and self._evaluation):
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        board_w = max(0, self.width() - self._eval_left_pad)
        side = min(board_w, self.height())
        if side <= 0:
            return
        x_offset = self._eval_left_pad + (board_w - side) / 2
        y_offset = (self.height() - side) / 2
        cell = side / 8

        if self._show_eval_bar and self._eval_left_pad >= self.BAR_WIDTH:
            EvalBarWidget.paint_bar(
                painter,
                QRectF(0, y_offset, float(self.BAR_WIDTH), float(side)),
                self._orientation,
                self._evaluation,
            )

        arrow_styles = {
            "best": (QColor(217, 255, 72, 220), 0.115),
            "good": (QColor(91, 207, 106, 200), 0.10),
            "premove": (QColor(255, 92, 85, 225), 0.115),
            "brilliant": (QColor(38, 194, 163, 225), 0.115),
        }
        visible_count = min(self._display_move_count, len(self._move_suggestions))
        visible = self._move_suggestions[:visible_count]
        dup_ranks, promo_chars, promo_slots = ChessBoardWidget._compute_arrow_layout(
            visible, arrow_styles
        )
        for index in range(visible_count - 1, -1, -1):
            suggestion = visible[index]
            move = str(suggestion.get("move") or "")
            if len(move) < 4:
                continue
            category = str(suggestion.get("category") or "good")
            if category not in arrow_styles:
                continue
            start_col, start_row = ChessBoardWidget._square_grid_position(
                move[:2], self._orientation
            )
            end_col, end_row = ChessBoardWidget._square_grid_position(
                move[2:4], self._orientation
            )
            start = QPointF(x_offset + (start_col + 0.5) * cell, y_offset + (start_row + 0.5) * cell)
            end = QPointF(x_offset + (end_col + 0.5) * cell, y_offset + (end_row + 0.5) * cell)
            color, width_scale = arrow_styles[category]
            color = QColor(color)
            color.setAlpha(max(10, min(255, round(color.alpha() * self._arrow_opacity))))
            if category == "brilliant":
                marker = "!!"
            elif category == "best" and index == 0:
                marker = "★"
            elif category in {"best", "good"}:
                marker = "✓"
            else:
                marker = ""
            if category == "premove":
                for sq_col, sq_row, alpha in ((start_col, start_row, 70), (end_col, end_row, 115)):
                    painter.fillRect(
                        QRectF(x_offset + sq_col * cell, y_offset + sq_row * cell, cell, cell),
                        QColor(246, 68, 78, alpha),
                    )
            ChessBoardWidget._draw_arrow(
                painter,
                start,
                end,
                cell,
                color=color,
                width_scale=width_scale,
                glow=category == "brilliant",
                dup_rank=dup_ranks[index],
            )
            if marker:
                ChessBoardWidget._draw_arrow_marker(painter, end, cell, marker, color)
        for index in range(visible_count - 1, -1, -1):
            promo_char = promo_chars[index]
            if not promo_char:
                continue
            move = str(visible[index].get("move") or "")
            end_col, end_row = ChessBoardWidget._square_grid_position(
                move[2:4], self._orientation
            )
            end = QPointF(
                x_offset + (end_col + 0.5) * cell,
                y_offset + (end_row + 0.5) * cell,
            )
            ChessBoardWidget._draw_promotion_badge(
                painter,
                end,
                cell,
                promo_char,
                slot=promo_slots[index],
            )


class EvalBarWidget(QWidget):
    """Vertical Chess.com-style evaluation bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._orientation = "white"
        self._evaluation: dict[str, object] | None = None
        self.setFixedWidth(24)
        self.setMinimumHeight(200)
        self.setToolTip("Thanh đánh giá thế cờ của Stockfish")

    def set_orientation(self, orientation: str) -> None:
        self._orientation = "black" if orientation == "black" else "white"
        self.update()

    def set_evaluation(self, evaluation: dict[str, object] | None) -> None:
        self._evaluation = dict(evaluation) if evaluation else None
        self.update()

    @staticmethod
    def compute_white_fraction(
        evaluation: dict[str, object] | None,
    ) -> tuple[float, str, bool]:
        if not evaluation:
            return 0.5, "0.0", True
        eval_type = str(evaluation.get("type") or "cp")
        raw_value = int(evaluation.get("value") or 0)
        if eval_type == "mate":
            if raw_value > 0:
                return 0.96, f"M{raw_value}", True
            if raw_value < 0:
                return 0.04, f"M{abs(raw_value)}", False
            return 0.5, "0.0", True
        pawns = raw_value / 100.0
        fraction = 0.5 + 0.45 * math.tanh(raw_value / 450.0)
        text = f"{abs(pawns):.1f}" if abs(pawns) < 10 else f"{abs(pawns):.0f}"
        return max(0.05, min(0.95, fraction)), text, raw_value >= 0

    @classmethod
    def paint_bar(
        cls,
        painter: QPainter,
        rect: QRectF,
        orientation: str,
        evaluation: dict[str, object] | None,
    ) -> None:
        w = rect.width()
        h = rect.height()
        if w <= 0 or h <= 0:
            return
        white_frac, text, white_ahead = cls.compute_white_fraction(evaluation)
        painter.fillRect(rect, QColor("#2b2926"))
        white_h = h * white_frac
        if orientation == "white":
            white_rect = QRectF(rect.left(), rect.bottom() - white_h, w, white_h)
        else:
            white_rect = QRectF(rect.left(), rect.top(), w, white_h)
        painter.fillRect(white_rect, QColor("#f0f0ea"))

        painter.setPen(QPen(QColor("#3c4335"), 1.0))
        painter.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))

        font = QFont("Segoe UI")
        font.setPixelSize(9)
        font.setBold(True)
        painter.setFont(font)
        if white_ahead:
            painter.setPen(QColor("#20241c"))
            text_rect = (
                QRectF(rect.left(), rect.bottom() - 18, w, 16)
                if orientation == "white"
                else QRectF(rect.left(), rect.top() + 2, w, 16)
            )
        else:
            painter.setPen(QColor("#f0f0ea"))
            text_rect = (
                QRectF(rect.left(), rect.top() + 2, w, 16)
                if orientation == "white"
                else QRectF(rect.left(), rect.bottom() - 18, w, 16)
            )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.paint_bar(
            painter,
            QRectF(0, 0, float(self.width()), float(self.height())),
            self._orientation,
            self._evaluation,
        )


class RegionSelector(QWidget):
    region_selected = Signal(QRect)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__(None)
        self._start: QPoint | None = None
        self._current: QPoint | None = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

    def begin(self) -> None:
        screens = QApplication.screens()
        if not screens:
            self.cancelled.emit()
            return
        geometry = screens[0].geometry()
        for screen in screens[1:]:
            geometry = geometry.united(screen.geometry())
        self.setGeometry(geometry)
        self._start = None
        self._current = None
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def selection(self) -> QRect:
        if self._start is None or self._current is None:
            return QRect()
        return QRect(self._start, self._current).normalized()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(5, 7, 5, 175))
        selection = self.selection()
        if selection.isValid():
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(selection, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setPen(QPen(QColor("#d9ff61"), 3))
            painter.drawRect(selection)
            painter.fillRect(
                QRect(selection.left(), max(0, selection.top() - 28), 180, 24),
                QColor("#d9ff61"),
            )
            painter.setPen(QColor("#11140d"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            painter.drawText(
                QRect(selection.left() + 7, max(0, selection.top() - 27), 170, 23),
                Qt.AlignmentFlag.AlignVCenter,
                f"{selection.width()} × {selection.height()}",
            )
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Segoe UI", 13, QFont.Weight.DemiBold))
        painter.drawText(
            QRect(0, 24, self.width(), 40),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "Kéo chuột sát bốn cạnh bàn cờ · ESC để hủy",
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._start = event.position().toPoint()
            self._current = self._start
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._start is not None:
            point = event.position().toPoint()
            dx = point.x() - self._start.x()
            dy = point.y() - self._start.y()
            side = min(abs(dx), abs(dy))
            self._current = QPoint(
                self._start.x() + (side if dx >= 0 else -side),
                self._start.y() + (side if dy >= 0 else -side),
            )
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        selected = self.selection()
        if selected.width() < 160 or selected.height() < 160:
            self._start = None
            self._current = None
            self.update()
            return
        global_rect = selected.translated(self.geometry().topLeft())
        self.hide()
        self.region_selected.emit(global_rect)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.cancelled.emit()
            return
        super().keyPressEvent(event)

