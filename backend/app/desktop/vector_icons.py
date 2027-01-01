from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)


def _begin_canvas(size: int, dpr: float = 2.0) -> tuple[QPixmap, QPainter]:
    px = max(16, round(size * dpr))
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(dpr)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    return pixmap, painter


def _draw_crown_badge(painter: QPainter, size: float) -> None:
    """Draw a crisp miniature golden crown badge in the top-right corner."""

    cx = size * 0.76
    cy = size * 0.23
    r = size * 0.22

    bg = QColor("#151911")
    bg.setAlpha(235)
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(bg)
    painter.drawEllipse(QPointF(cx, cy), r * 1.12, r * 1.12)

    gold = QColor("#ffd447")
    w = r * 1.48
    h = r * 1.08
    left = cx - w / 2.0
    right = cx + w / 2.0
    bottom = cy + h * 0.48
    top = cy - h * 0.52

    crown = QPolygonF(
        [
            QPointF(left + w * 0.08, bottom),
            QPointF(left, top + h * 0.16),
            QPointF(left + w * 0.30, cy + h * 0.05),
            QPointF(cx, top),
            QPointF(right - w * 0.30, cy + h * 0.05),
            QPointF(right, top + h * 0.16),
            QPointF(right - w * 0.08, bottom),
        ]
    )
    painter.setBrush(gold)
    painter.setPen(QPen(QColor("#ffb800"), max(0.7, size * 0.035)))
    painter.drawPolygon(crown)
    painter.restore()


def make_camera_icon(color: str = "#e9ece3", size: int = 20) -> QIcon:
    """Pure QPainter vector camera icon (zero emoji)."""

    pixmap, p = _begin_canvas(size)
    fg = QColor(color)
    pen = QPen(fg, max(1.4, size * 0.082))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    s = float(size)
    path = QPainterPath()
    body_top = s * 0.31
    body_bottom = s * 0.80
    body_left = s * 0.12
    body_right = s * 0.88
    rad = s * 0.09

    # Camera body with top prism bump
    path.addRoundedRect(
        QRectF(body_left, body_top, body_right - body_left, body_bottom - body_top),
        rad,
        rad,
    )
    p.drawPath(path)

    bump = QPainterPath()
    bump.moveTo(s * 0.33, body_top)
    bump.lineTo(s * 0.39, s * 0.20)
    bump.lineTo(s * 0.61, s * 0.20)
    bump.lineTo(s * 0.67, body_top)
    p.drawPath(bump)

    # Aperture lens circle
    p.drawEllipse(QPointF(s * 0.50, s * 0.555), s * 0.155, s * 0.155)
    # Flash dot
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(fg)
    p.drawEllipse(QPointF(s * 0.75, s * 0.42), s * 0.036, s * 0.036)
    p.end()
    return QIcon(pixmap)


def make_video_icon(
    color: str = "#e9ece3",
    size: int = 20,
    *,
    locked_vip: bool = False,
    recording: bool = False,
) -> QIcon:
    """Pure QPainter vector camcorder icon (with optional VIP crown or record pulse)."""

    pixmap, p = _begin_canvas(size)
    s = float(size)

    if recording:
        p.setPen(Qt.PenStyle.NoPen)
        glow = QColor("#ff4d42")
        glow.setAlpha(70)
        p.setBrush(glow)
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.36, s * 0.36)
        p.setBrush(QColor("#ff4d42"))
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.23, s * 0.23)
        p.end()
        return QIcon(pixmap)

    fg = QColor(color)
    pen = QPen(fg, max(1.4, size * 0.082))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    body = QRectF(s * 0.11, s * 0.29, s * 0.52, s * 0.44)
    p.drawRoundedRect(body, s * 0.08, s * 0.08)

    lens = QPolygonF(
        [
            QPointF(s * 0.63, s * 0.43),
            QPointF(s * 0.88, s * 0.31),
            QPointF(s * 0.88, s * 0.71),
            QPointF(s * 0.63, s * 0.59),
        ]
    )
    p.drawPolygon(lens)

    if locked_vip:
        _draw_crown_badge(p, s)
    p.end()
    return QIcon(pixmap)


def make_live_icon(
    color: str = "#e9ece3",
    size: int = 20,
    *,
    locked_vip: bool = False,
    active: bool = False,
) -> QIcon:
    """Pure QPainter vector broadcast signal waves icon."""

    pixmap, p = _begin_canvas(size)
    s = float(size)
    fg = QColor("#ff554a" if active else color)

    pen = QPen(fg, max(1.45, size * 0.082))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    cx, cy = s * 0.50, s * 0.52
    for r in (s * 0.21, s * 0.35):
        rect = QRectF(cx - r, cy - r, r * 2.0, r * 2.0)
        # Left arc: 138°..222°, Right arc: -42°..42° (Qt angles in 1/16th degree)
        p.drawArc(rect, 138 * 16, 84 * 16)
        p.drawArc(rect, -42 * 16, 84 * 16)

    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(fg)
    p.drawEllipse(QPointF(cx, cy), s * 0.095, s * 0.095)

    if locked_vip and not active:
        _draw_crown_badge(p, s)
    p.end()
    return QIcon(pixmap)


def make_crown_pixmap(size: int = 22, color: str = "#ffd447") -> QPixmap:
    pixmap, p = _begin_canvas(size)
    s = float(size)
    gold = QColor(color)
    poly = QPolygonF(
        [
            QPointF(s * 0.16, s * 0.78),
            QPointF(s * 0.10, s * 0.30),
            QPointF(s * 0.34, s * 0.52),
            QPointF(s * 0.50, s * 0.20),
            QPointF(s * 0.66, s * 0.52),
            QPointF(s * 0.90, s * 0.30),
            QPointF(s * 0.84, s * 0.78),
        ]
    )
    pen = QPen(gold, max(1.3, s * 0.07))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    fill = QColor(color)
    fill.setAlpha(65)
    p.setBrush(fill)
    p.drawPolygon(poly)
    p.end()
    return pixmap


def make_copy_icon(color: str = "#e9ece3", size: int = 16) -> QIcon:
    pixmap, p = _begin_canvas(size)
    s = float(size)
    pen = QPen(QColor(color), max(1.2, s * 0.085))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(QRectF(s * 0.32, s * 0.30, s * 0.52, s * 0.56), s * 0.08, s * 0.08)
    back = QPainterPath()
    back.moveTo(s * 0.28, s * 0.68)
    back.lineTo(s * 0.20, s * 0.68)
    back.lineTo(s * 0.20, s * 0.16)
    back.lineTo(s * 0.66, s * 0.16)
    back.lineTo(s * 0.66, s * 0.26)
    p.drawPath(back)
    p.end()
    return QIcon(pixmap)


def make_download_icon(color: str = "#e9ece3", size: int = 16) -> QIcon:
    pixmap, p = _begin_canvas(size)
    s = float(size)
    pen = QPen(QColor(color), max(1.3, s * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawLine(QPointF(s * 0.50, s * 0.16), QPointF(s * 0.50, s * 0.64))
    p.drawLine(QPointF(s * 0.31, s * 0.46), QPointF(s * 0.50, s * 0.65))
    p.drawLine(QPointF(s * 0.69, s * 0.46), QPointF(s * 0.50, s * 0.65))
    tray = QPainterPath()
    tray.moveTo(s * 0.18, s * 0.66)
    tray.lineTo(s * 0.18, s * 0.82)
    tray.lineTo(s * 0.82, s * 0.82)
    tray.lineTo(s * 0.82, s * 0.66)
    p.drawPath(tray)
    p.end()
    return QIcon(pixmap)


def make_refresh_icon(color: str = "#e9ece3", size: int = 16) -> QIcon:
    pixmap, p = _begin_canvas(size)
    s = float(size)
    pen = QPen(QColor(color), max(1.3, s * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    r = s * 0.32
    rect = QRectF(s * 0.50 - r, s * 0.50 - r, r * 2.0, r * 2.0)
    p.drawArc(rect, 35 * 16, 290 * 16)
    tip_x = s * 0.50 + r * math.cos(math.radians(35))
    tip_y = s * 0.50 - r * math.sin(math.radians(35))
    p.drawLine(QPointF(tip_x, tip_y), QPointF(tip_x - s * 0.16, tip_y - s * 0.02))
    p.drawLine(QPointF(tip_x, tip_y), QPointF(tip_x + s * 0.01, tip_y + s * 0.16))
    p.end()
    return QIcon(pixmap)


def make_key_icon(color: str = "#d9ff61", size: int = 16) -> QIcon:
    pixmap, p = _begin_canvas(size)
    s = float(size)
    pen = QPen(QColor(color), max(1.3, s * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(s * 0.33, s * 0.50), s * 0.17, s * 0.17)
    p.drawLine(QPointF(s * 0.50, s * 0.50), QPointF(s * 0.86, s * 0.50))
    p.drawLine(QPointF(s * 0.72, s * 0.50), QPointF(s * 0.72, s * 0.65))
    p.drawLine(QPointF(s * 0.84, s * 0.50), QPointF(s * 0.84, s * 0.62))
    p.end()
    return QIcon(pixmap)


def make_shield_pixmap(size: int = 20, color: str = "#d9ff61") -> QPixmap:
    pixmap, p = _begin_canvas(size)
    s = float(size)
    fg = QColor(color)
    path = QPainterPath()
    path.moveTo(s * 0.50, s * 0.12)
    path.lineTo(s * 0.84, s * 0.25)
    path.lineTo(s * 0.84, s * 0.52)
    path.quadTo(s * 0.84, s * 0.78, s * 0.50, s * 0.90)
    path.quadTo(s * 0.16, s * 0.78, s * 0.16, s * 0.52)
    path.lineTo(s * 0.16, s * 0.25)
    path.closeSubpath()
    fill = QColor(color)
    fill.setAlpha(45)
    pen = QPen(fg, max(1.3, s * 0.075))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(fill)
    p.drawPath(path)
    # Checkmark inside shield
    chk = QPen(fg, max(1.4, s * 0.085))
    chk.setCapStyle(Qt.PenCapStyle.RoundCap)
    chk.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(chk)
    p.drawLine(QPointF(s * 0.36, s * 0.52), QPointF(s * 0.46, s * 0.62))
    p.drawLine(QPointF(s * 0.46, s * 0.62), QPointF(s * 0.66, s * 0.40))
    p.end()
    return pixmap
