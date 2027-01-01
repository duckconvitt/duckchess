from __future__ import annotations

import os
from pathlib import Path
import re
import threading
from typing import Callable

from PySide6.QtCore import QSize, QTimer, Qt, Signal
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.desktop.media_capture import resolve_downloads_dir
from app.desktop.stealth_live import (
    MIN_STEALTH_WINDOWS_BUILD,
    get_windows_build_number,
    is_windows_stealth_supported,
)
from app.desktop.vector_icons import (
    make_copy_icon,
    make_crown_pixmap,
    make_download_icon,
    make_key_icon,
    make_refresh_icon,
    make_shield_pixmap,
)
from app.desktop.vip_service import (
    AUTO_POLL_INTERVAL_MS,
    PAY_CODE_RE,
    RECOVERY_CODE_RE,
    PcVipManager,
    VipBankInfo,
    VipLeaseState,
    VipTier,
    format_remaining_vip,
    normalize_recovery_code,
)

_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


def _is_symlink_or_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        if getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    except OSError:
        return False
    return False


def _save_qr_file_exclusively(folder: Path, code: str, qr_bytes: bytes) -> Path:
    if not PAY_CODE_RE.fullmatch(code):
        raise ValueError("Mã thanh toán QR không hợp lệ.")
    if folder.exists() and _is_symlink_or_reparse_point(folder):
        raise RuntimeError("Thư mục lưu QR không an toàn (symlink/reparse point).")
    folder.mkdir(parents=True, exist_ok=True)
    if _is_symlink_or_reparse_point(folder):
        raise RuntimeError("Thư mục lưu QR không an toàn (symlink/reparse point).")

    open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for idx in range(1, 1001):
        filename = f"QR_{code}.png" if idx == 1 else f"QR_{code}_{idx}.png"
        dest = folder / filename
        if _is_symlink_or_reparse_point(dest):
            continue
        try:
            fd = os.open(str(dest), open_flags, 0o600)
        except FileExistsError:
            continue
        try:
            view = memoryview(qr_bytes)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write while saving QR image")
                written += n
        finally:
            os.close(fd)
        return dest
    raise RuntimeError("Không thể tạo tệp lưu mã QR mới không trùng tên.")


def _format_vnd(amount: int) -> str:
    return f"{max(0, int(amount)):,} đ".replace(",", ".")


class VipPaywallDialog(QDialog):
    """Dark-Moss Zero-Login VietQR Paywall & Cross-PC Recovery Dialog (10k / 50k)."""

    vip_activated = Signal(str)  # emits tier ("video" | "live")
    _sync_succeeded = Signal(object, bool)  # (VipLeaseState, manual_trigger)
    _sync_failed = Signal(str, bool)        # (error_message, manual_trigger)
    _recover_succeeded = Signal(object)     # VipLeaseState
    _recover_failed = Signal(str)           # error_message

    def __init__(
        self,
        vip_manager: PcVipManager,
        tier: VipTier,
        parent: QWidget | None = None,
        *,
        on_start_feature: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._vip = vip_manager
        self._tier: VipTier = tier
        self._on_start_feature = on_start_feature
        self._sync_in_flight = False
        self._recover_in_flight = False
        self._notified_active = self._vip.is_tier_active(tier)

        self.setModal(True)
        self.setMinimumWidth(500)
        self.setWindowTitle(
            "VIP Livestream Ẩn Tool — 50.000đ / 30 ngày"
            if tier == "live"
            else "VIP Quay Video Ẩn Tool — 10.000đ / 30 ngày"
        )

        self._sync_succeeded.connect(self._on_sync_ok)
        self._sync_failed.connect(self._on_sync_err)
        self._recover_succeeded.connect(self._on_recover_ok)
        self._recover_failed.connect(self._on_recover_err)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(AUTO_POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(lambda: self._request_sync(manual=False))

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(2000)
        self._toast_timer.timeout.connect(self._restore_action_labels)

        self._build_ui()
        self._render_state(self._vip.state_snapshot())
        self._request_sync(manual=False)
        if not self._vip.is_tier_active(self._tier):
            self._poll_timer.start()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(11)

        # --- Header ---
        header = QHBoxLayout()
        header.setSpacing(10)
        icon_label = QLabel()
        icon_label.setPixmap(
            make_shield_pixmap(26, "#d9ff61")
            if self._tier == "live"
            else make_crown_pixmap(26, "#ffd447")
        )
        icon_label.setFixedSize(28, 28)
        header.addWidget(icon_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_text = (
            "VIP Livestream Ẩn Tool — 50.000đ / 30 ngày"
            if self._tier == "live"
            else "VIP Quay Video Ẩn Tool — 10.000đ / 30 ngày"
        )
        title_lbl = QLabel(title_text)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 750; color: #f6f8f0;")
        badge_price = "50.000đ" if self._tier == "live" else "10.000đ"
        sub_lbl = QLabel(f"{badge_price} / 30 ngày · Không cần đăng nhập · Kích hoạt tự động")
        sub_lbl.setObjectName("eyebrow")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)
        root.addLayout(header)

        desc_text = (
            "Phát trực tiếp OBS / TikTok LIVE Studio / Discord ngay trên 1 màn hình PC: "
            "mắt bạn vẫn thấy đầy đủ mũi tên & bảng điều khiển, người xem chỉ thấy bàn cờ sạch 0% dấu vết."
            if self._tier == "live"
            else "Quay video ván cờ MP4 (H.264 + âm thanh quân cờ gỗ) sạch 100% không dính mũi tên, "
            "thanh Eval hay cửa sổ điều khiển. Không cần đăng nhập."
        )
        desc_lbl = QLabel(desc_text)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("color: #b7c0ae; font-size: 12px;")
        root.addWidget(desc_lbl)

        # --- Windows Build Compatibility Card for Live 50k ---
        if self._tier == "live":
            win_build = get_windows_build_number()
            supported = is_windows_stealth_supported()
            compat_frame = QFrame()
            compat_frame.setStyleSheet(
                "QFrame { background: #192415; border: 1px solid #4c6b2f; border-radius: 9px; }"
                if supported
                else "QFrame { background: #2d1614; border: 1px solid #9e3d34; border-radius: 9px; }"
            )
            c_lay = QVBoxLayout(compat_frame)
            c_lay.setContentsMargins(11, 8, 11, 8)
            compat_msg = (
                f"Máy bạn chạy Windows Build {win_build} (Đạt chuẩn >= {MIN_STEALTH_WINDOWS_BUILD}). "
                "Tàng hình phần cứng 100% trên cả Display Capture (Toàn màn hình) lẫn Window Capture của OBS & TikTok LIVE Studio."
                if supported
                else f"CẢNH BÁO: Máy bạn chạy Windows Build {win_build} (dưới chuẩn Build {MIN_STEALTH_WINDOWS_BUILD}). "
                "Chế độ Livestream tàng hình yêu cầu Windows 10 2004 (Build 19041+) hoặc Windows 11 — "
                "nếu vẫn mua và dùng trên bản Windows cũ này, chúng tôi hoàn toàn không chịu trách nhiệm!"
            )
            compat_lbl = QLabel(compat_msg)
            compat_lbl.setWordWrap(True)
            compat_lbl.setStyleSheet(
                "color: #d9f2b4; font-size: 11.5px; font-weight: 600; border: none;"
                if supported
                else "color: #ffd5cf; font-size: 11.5px; font-weight: 650; border: none;"
            )
            c_lay.addWidget(compat_lbl)
            root.addWidget(compat_frame)

        # --- VietQR & Bank Transfer Card ---
        pay_card = QFrame()
        pay_card.setObjectName("card")
        pay_row = QHBoxLayout(pay_card)
        pay_row.setContentsMargins(12, 12, 12, 12)
        pay_row.setSpacing(14)

        qr_col = QVBoxLayout()
        qr_col.setSpacing(6)
        self.qr_box = QLabel("Đang tạo mã QR...")
        self.qr_box.setFixedSize(184, 184)
        self.qr_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.qr_box.setWordWrap(True)
        self.qr_box.setStyleSheet(
            "background: #ffffff; color: #1b2017; border-radius: 10px; "
            "padding: 6px; font-size: 11px; font-weight: 600;"
        )
        qr_col.addWidget(self.qr_box, 0, Qt.AlignmentFlag.AlignHCenter)

        self.reload_qr_button = QPushButton("Tải lại mã QR")
        self.reload_qr_button.setIcon(make_refresh_icon("#e9ece3", 14))
        self.reload_qr_button.setIconSize(QSize(14, 14))
        self.reload_qr_button.setVisible(False)
        self.reload_qr_button.clicked.connect(lambda: self._request_sync(manual=True))
        qr_col.addWidget(self.reload_qr_button)
        pay_row.addLayout(qr_col)

        info_col = QVBoxLayout()
        info_col.setSpacing(8)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        def add_field(row_idx: int, title: str, *, highlight: bool = False) -> QLabel:
            cap = QLabel(title)
            cap.setStyleSheet("color: #8f9986; font-size: 12px;")
            val = QLabel("Đang cấp mã...")
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            if highlight:
                val.setStyleSheet(
                    "color: #d9ff61; background: #232b1b; border: 1px solid #4e5d31; "
                    "border-radius: 6px; padding: 3px 8px; font-size: 13px; font-weight: 750;"
                )
            else:
                val.setStyleSheet("color: #f0f3ea; font-size: 12.5px; font-weight: 650;")
            grid.addWidget(cap, row_idx, 0)
            grid.addWidget(val, row_idx, 1)
            return val

        self.bank_name_val = add_field(0, "Ngân hàng")
        self.account_no_val = add_field(1, "Số tài khoản")
        self.account_name_val = add_field(2, "Chủ TK")
        self.amount_val = add_field(3, "Số tiền")
        self.transfer_code_val = add_field(4, "Nội dung CK", highlight=True)
        info_col.addLayout(grid)
        info_col.addStretch()

        btn_strip = QHBoxLayout()
        btn_strip.setSpacing(6)
        self.copy_acc_btn = QPushButton("Chép STK")
        self.copy_acc_btn.setIcon(make_copy_icon("#e9ece3", 14))
        self.copy_acc_btn.setIconSize(QSize(14, 14))
        self.copy_acc_btn.clicked.connect(self._copy_account_no)

        self.copy_code_btn = QPushButton("Chép Nội dung")
        self.copy_code_btn.setIcon(make_copy_icon("#d9ff61", 14))
        self.copy_code_btn.setIconSize(QSize(14, 14))
        self.copy_code_btn.setObjectName("primaryButton")
        self.copy_code_btn.clicked.connect(self._copy_transfer_code)

        self.save_qr_btn = QPushButton("Lưu QR")
        self.save_qr_btn.setIcon(make_download_icon("#e9ece3", 14))
        self.save_qr_btn.setIconSize(QSize(14, 14))
        self.save_qr_btn.clicked.connect(self._save_qr_image)

        btn_strip.addWidget(self.copy_acc_btn)
        btn_strip.addWidget(self.copy_code_btn)
        btn_strip.addWidget(self.save_qr_btn)
        info_col.addLayout(btn_strip)
        pay_row.addLayout(info_col, 1)
        root.addWidget(pay_card)

        # --- Live Verification Status Row ---
        poll_frame = QFrame()
        poll_frame.setObjectName("statusCard")
        poll_row = QHBoxLayout(poll_frame)
        poll_row.setContentsMargins(11, 8, 11, 8)
        poll_row.setSpacing(8)
        self.poll_status_lbl = QLabel(
            "Tự động mở khóa ngay sau khi chuyển khoản (2–5 giây)..."
        )
        self.poll_status_lbl.setWordWrap(True)
        self.poll_status_lbl.setStyleSheet("color: #c6d0bc; font-size: 12px;")
        self.check_now_btn = QPushButton("Kiểm tra ngay")
        self.check_now_btn.setIcon(make_refresh_icon("#e9ece3", 14))
        self.check_now_btn.setIconSize(QSize(14, 14))
        self.check_now_btn.clicked.connect(lambda: self._request_sync(manual=True))
        poll_row.addWidget(self.poll_status_lbl, 1)
        poll_row.addWidget(self.check_now_btn)
        root.addWidget(poll_frame)

        # --- Machine Recovery Code & Cross-Device Recovery ---
        rec_card = QFrame()
        rec_card.setObjectName("card")
        rec_lay = QVBoxLayout(rec_card)
        rec_lay.setContentsMargins(11, 9, 11, 9)
        rec_lay.setSpacing(6)

        own_code_row = QHBoxLayout()
        own_code_row.setSpacing(6)
        key_ic = QLabel()
        key_ic.setPixmap(make_key_icon("#d9ff61", 16).pixmap(16, 16))
        own_code_row.addWidget(key_ic)
        self.own_recovery_lbl = QLabel("Mã khôi phục VIP của máy này: Đang cấp...")
        self.own_recovery_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.own_recovery_lbl.setStyleSheet(
            "color: #dfe6d5; font-size: 12px; font-weight: 650;"
        )
        self.copy_recovery_btn = QPushButton("Sao chép")
        self.copy_recovery_btn.setIcon(make_copy_icon("#e9ece3", 13))
        self.copy_recovery_btn.setIconSize(QSize(13, 13))
        self.copy_recovery_btn.clicked.connect(self._copy_recovery_code)
        own_code_row.addWidget(self.own_recovery_lbl, 1)
        own_code_row.addWidget(self.copy_recovery_btn)
        rec_lay.addLayout(own_code_row)

        note_lbl = QLabel(
            "Cài lại app trên cùng máy tính sẽ tự nhận VIP. Lưu mã này nếu bạn chuyển sang máy tính khác."
        )
        note_lbl.setWordWrap(True)
        note_lbl.setObjectName("muted")
        rec_lay.addWidget(note_lbl)

        self.toggle_recover_btn = QPushButton(
            "Đã mua VIP trên máy khác? Nhập mã khôi phục ▾"
        )
        self.toggle_recover_btn.setStyleSheet(
            "QPushButton { text-align: left; background: transparent; border: none; "
            "color: #a9ca42; padding: 2px 0px; font-size: 12px; font-weight: 650; }"
            "QPushButton:hover { color: #d9ff61; }"
        )
        self.toggle_recover_btn.clicked.connect(self._toggle_recover_panel)
        rec_lay.addWidget(self.toggle_recover_btn)

        self.recover_panel = QWidget()
        rp_lay = QVBoxLayout(self.recover_panel)
        rp_lay.setContentsMargins(0, 2, 0, 0)
        rp_lay.setSpacing(5)
        inp_row = QHBoxLayout()
        inp_row.setSpacing(6)
        self.recover_input = QLineEdit()
        self.recover_input.setMaxLength(32)
        hint_prefix = "DCL" if self._tier == "live" else "DCV"
        self.recover_input.setPlaceholderText(f"VD: {hint_prefix}-482915-ABCD2345")
        self.recover_input.returnPressed.connect(self._submit_recovery_code)
        self.recover_submit_btn = QPushButton("Khôi phục")
        self.recover_submit_btn.setObjectName("primaryButton")
        self.recover_submit_btn.clicked.connect(self._submit_recovery_code)
        inp_row.addWidget(self.recover_input, 1)
        inp_row.addWidget(self.recover_submit_btn)
        rp_lay.addLayout(inp_row)

        self.recover_feedback_lbl = QLabel("")
        self.recover_feedback_lbl.setWordWrap(True)
        self.recover_feedback_lbl.setVisible(False)
        rp_lay.addWidget(self.recover_feedback_lbl)
        self.recover_panel.setVisible(False)
        rec_lay.addWidget(self.recover_panel)
        root.addWidget(rec_card)

        # --- Footer ---
        footer = QHBoxLayout()
        footer.addStretch()
        self.start_feature_btn = QPushButton(
            "Bật Livestream ngay" if self._tier == "live" else "Bắt đầu quay video"
        )
        self.start_feature_btn.setObjectName("accentButton")
        self.start_feature_btn.setVisible(False)
        self.start_feature_btn.clicked.connect(self._trigger_start_feature)
        close_btn = QPushButton("Đóng")
        close_btn.clicked.connect(self.close)
        footer.addWidget(self.start_feature_btn)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _current_tier_fields(
        self, st: VipLeaseState
    ) -> tuple[str, str, int, VipBankInfo, bytes]:
        if self._tier == "live":
            return (
                st.live_pay_code,
                st.live_recovery_code,
                st.live_price_vnd or 50_000,
                st.live_bank,
                st.live_qr_png_bytes,
            )
        return (
            st.pay_code,
            st.recovery_code,
            st.price_vnd or 10_000,
            st.bank,
            st.qr_png_bytes,
        )

    def _render_state(self, st: VipLeaseState) -> None:
        pay_code, rec_code, price_vnd, bank, qr_bytes = self._current_tier_fields(st)
        self.bank_name_val.setText(bank.bank_name or bank.bank_id or "Đang tải...")
        self.account_no_val.setText(bank.account_no or "Đang tải...")
        self.account_name_val.setText(bank.account_name or "Đang tải...")
        self.amount_val.setText(_format_vnd(bank.amount_vnd or price_vnd))
        self.transfer_code_val.setText(bank.transfer_content or pay_code or "Đang cấp mã...")
        self.own_recovery_lbl.setText(
            f"Mã khôi phục VIP của máy này: {rec_code or 'Đang cấp...'}"
        )

        if qr_bytes:
            pix = QPixmap()
            if pix.loadFromData(qr_bytes):
                self.qr_box.setPixmap(
                    pix.scaled(
                        172,
                        172,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                self.reload_qr_button.setVisible(False)
            else:
                self.qr_box.setText("Không đọc được ảnh QR")
                self.reload_qr_button.setVisible(True)
        elif self._sync_in_flight:
            self.qr_box.setText(f"Đang tạo mã QR {_format_vnd(price_vnd)}...")

        rem_ms = self._vip.remaining_ms(self._tier)
        if st.clock_rolled_back:
            self.poll_status_lbl.setStyleSheet("color: #ff837a; font-size: 12px; font-weight: 650;")
            self.poll_status_lbl.setText(
                "Phát hiện đồng hồ hệ thống bị chỉnh lùi — cần kết nối mạng để xác thực giờ bản quyền."
            )
        elif rem_ms > 0:
            self._poll_timer.stop()
            self.poll_status_lbl.setStyleSheet("color: #d9ff61; font-size: 12.5px; font-weight: 700;")
            self.poll_status_lbl.setText(
                f"Đã kích hoạt VIP thành công! ({format_remaining_vip(rem_ms)})"
            )
            self.start_feature_btn.setVisible(self._on_start_feature is not None)
            if not self._notified_active:
                self._notified_active = True
                self.vip_activated.emit(self._tier)

    def _request_sync(self, *, manual: bool) -> None:
        if self._sync_in_flight:
            return
        self._sync_in_flight = True
        if manual:
            self.check_now_btn.setEnabled(False)
            self.check_now_btn.setText("Đang kiểm tra...")

        st = self._vip.state_snapshot()
        _, _, _, _, qr_bytes = self._current_tier_fields(st)
        need_qr = not bool(qr_bytes)

        def worker() -> None:
            try:
                updated = self._vip.sync_init(include_qr=need_qr, qr_tier=self._tier)
                self._sync_succeeded.emit(updated, manual)
            except Exception as exc:
                self._sync_failed.emit(str(exc), manual)

        threading.Thread(target=worker, name="vip-paywall-sync", daemon=True).start()

    def _on_sync_ok(self, state_obj: object, manual: bool) -> None:
        self._sync_in_flight = False
        self.check_now_btn.setEnabled(True)
        self.check_now_btn.setText("Kiểm tra ngay")
        if isinstance(state_obj, VipLeaseState):
            self._render_state(state_obj)
            if manual and self._vip.remaining_ms(self._tier) <= 0:
                self.poll_status_lbl.setStyleSheet("color: #e6dca8; font-size: 12px;")
                self.poll_status_lbl.setText(
                    "Chưa ghi nhận giao dịch mới — hệ thống vẫn đang tự động chờ (2–5 giây)..."
                )

    def _on_sync_err(self, err_msg: str, manual: bool) -> None:
        self._sync_in_flight = False
        self.check_now_btn.setEnabled(True)
        self.check_now_btn.setText("Kiểm tra ngay")
        st = self._vip.state_snapshot()
        _, _, _, _, qr_bytes = self._current_tier_fields(st)
        if not qr_bytes:
            self.qr_box.setText("Chưa tải được mã QR")
            self.reload_qr_button.setVisible(True)
        if manual or not st.pay_code:
            self.poll_status_lbl.setStyleSheet("color: #ff837a; font-size: 12px;")
            self.poll_status_lbl.setText(err_msg)

    def _toggle_recover_panel(self) -> None:
        vis = not self.recover_panel.isVisible()
        self.recover_panel.setVisible(vis)
        arrow = "▴" if vis else "▾"
        self.toggle_recover_btn.setText(
            f"Đã mua VIP trên máy khác? Nhập mã khôi phục {arrow}"
        )
        if vis:
            self.recover_input.setFocus()

    def _submit_recovery_code(self) -> None:
        if self._recover_in_flight:
            return
        code = normalize_recovery_code(self.recover_input.text())
        hint_prefix = "DCL" if self._tier == "live" else "DCV"
        if not code or not RECOVERY_CODE_RE.fullmatch(code):
            self.recover_feedback_lbl.setStyleSheet("color: #ff837a; font-size: 11.5px;")
            self.recover_feedback_lbl.setText(
                f"Vui lòng nhập mã khôi phục hợp lệ (VD: {hint_prefix}-482915-ABCD2345)."
            )
            self.recover_feedback_lbl.setVisible(True)
            return
        self.recover_input.setText(code)

        self._recover_in_flight = True
        self.recover_submit_btn.setEnabled(False)
        self.recover_submit_btn.setText("Đang xử lý...")
        self.recover_feedback_lbl.setVisible(False)

        def worker() -> None:
            try:
                updated = self._vip.recover_vip(code)
                self._recover_succeeded.emit(updated)
            except Exception as exc:
                self._recover_failed.emit(str(exc))

        threading.Thread(target=worker, name="vip-recover", daemon=True).start()

    def _on_recover_ok(self, state_obj: object) -> None:
        self._recover_in_flight = False
        self.recover_submit_btn.setEnabled(True)
        self.recover_submit_btn.setText("Khôi phục")
        if isinstance(state_obj, VipLeaseState):
            self._render_state(state_obj)
        rem_ms = self._vip.remaining_ms(self._tier)
        if rem_ms > 0:
            self.recover_feedback_lbl.setStyleSheet("color: #d9ff61; font-size: 12px; font-weight: 650;")
            self.recover_feedback_lbl.setText(
                f"Khôi phục thành công gói VIP này! ({format_remaining_vip(rem_ms)})"
            )
        else:
            other_tier: VipTier = "video" if self._tier == "live" else "live"
            other_rem = self._vip.remaining_ms(other_tier)
            if other_rem > 0:
                other_name = "Quay Video 10k" if other_tier == "video" else "Livestream 50k"
                self.recover_feedback_lbl.setStyleSheet("color: #e6dca8; font-size: 11.5px;")
                self.recover_feedback_lbl.setText(
                    f"Mã trên thuộc gói {other_name} (đã kích hoạt: {format_remaining_vip(other_rem)}). "
                    "Gói hiện tại cần mã riêng."
                )
            else:
                self.recover_feedback_lbl.setStyleSheet("color: #ff837a; font-size: 11.5px;")
                self.recover_feedback_lbl.setText("Mã khôi phục đã hết hạn hoặc chưa có hiệu lực.")
        self.recover_feedback_lbl.setVisible(True)

    def _on_recover_err(self, err_msg: str) -> None:
        self._recover_in_flight = False
        self.recover_submit_btn.setEnabled(True)
        self.recover_submit_btn.setText("Khôi phục")
        self.recover_feedback_lbl.setStyleSheet("color: #ff837a; font-size: 11.5px;")
        self.recover_feedback_lbl.setText(err_msg)
        self.recover_feedback_lbl.setVisible(True)

    def _restore_action_labels(self) -> None:
        self.copy_acc_btn.setText("Chép STK")
        self.copy_code_btn.setText("Chép Nội dung")
        self.save_qr_btn.setText("Lưu QR")
        self.copy_recovery_btn.setText("Sao chép")

    def _copy_account_no(self) -> None:
        st = self._vip.state_snapshot()
        _, _, _, bank, _ = self._current_tier_fields(st)
        if bank.account_no:
            QGuiApplication.clipboard().setText(bank.account_no)
            self.copy_acc_btn.setText("Đã chép!")
            self._toast_timer.start()

    def _copy_transfer_code(self) -> None:
        st = self._vip.state_snapshot()
        pay_code, _, _, bank, _ = self._current_tier_fields(st)
        code = bank.transfer_content or pay_code
        if code:
            QGuiApplication.clipboard().setText(code)
            self.copy_code_btn.setText("Đã chép!")
            self._toast_timer.start()

    def _copy_recovery_code(self) -> None:
        st = self._vip.state_snapshot()
        _, rec_code, _, _, _ = self._current_tier_fields(st)
        if rec_code:
            QGuiApplication.clipboard().setText(rec_code)
            self.copy_recovery_btn.setText("Đã chép!")
            self._toast_timer.start()

    def _save_qr_image(self) -> None:
        st = self._vip.state_snapshot()
        pay_code, _, _, bank, qr_bytes = self._current_tier_fields(st)
        if not qr_bytes:
            return
        code = (pay_code or bank.transfer_content or "").strip()
        if not re.fullmatch(r"DC[VL]\d{6}", code):
            self.poll_status_lbl.setStyleSheet("color: #ff837a; font-size: 12px;")
            self.poll_status_lbl.setText("Mã thanh toán không hợp lệ — không thể lưu ảnh QR.")
            return
        try:
            folder = resolve_downloads_dir()
            _save_qr_file_exclusively(folder, code, qr_bytes)
        except (OSError, ValueError, RuntimeError) as exc:
            self.poll_status_lbl.setStyleSheet("color: #ff837a; font-size: 12px;")
            self.poll_status_lbl.setText(str(exc))
            return
        self.save_qr_btn.setText("Đã lưu!")
        self._toast_timer.start()

    def _trigger_start_feature(self) -> None:
        cb = self._on_start_feature
        self.accept()
        if cb is not None:
            cb()

    def closeEvent(self, event) -> None:
        self._poll_timer.stop()
        super().closeEvent(event)


class WindowsStealthDisclaimerDialog(QDialog):
    """Warning & explicit liability waiver for Windows < Build 19041."""

    def __init__(self, win_build: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setMinimumWidth(430)
        self.setWindowTitle("Yêu cầu Windows 10 (Build 19041+) hoặc Windows 11")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        title = QLabel("Cảnh báo phiên bản Windows không đạt chuẩn tàng hình")
        title.setStyleSheet("color: #ff837a; font-size: 14.5px; font-weight: 750;")
        title.setWordWrap(True)
        lay.addWidget(title)

        body = QLabel(
            f"Máy tính của bạn đang chạy Windows Build {win_build} (thấp hơn Windows 10 2004 Build {MIN_STEALTH_WINDOWS_BUILD}).\n\n"
            "Cơ chế tàng hình phần cứng WDA_EXCLUDEFROMCAPTURE (0x11) chỉ có từ Windows 10 Build 19041 và Windows 11 "
            "(ứng dụng tuyệt đối không dùng cờ 0x01 cũ vì sẽ tạo khung đen trên OBS).\n\n"
            "Miễn trừ trách nhiệm: Nếu bạn vẫn tiếp tục bật trên phiên bản Windows này, mũi tên và cửa sổ sẽ xuất hiện "
            "trên luồng phát trực tiếp và chúng tôi hoàn toàn không chịu trách nhiệm."
        )
        body.setWordWrap(True)
        body.setStyleSheet("color: #e4e8de; font-size: 12.5px;")
        lay.addWidget(body)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("Đóng")
        cancel_btn.setObjectName("primaryButton")
        cancel_btn.clicked.connect(self.reject)
        proceed_btn = QPushButton("Tôi tự chịu trách nhiệm & Tiếp tục")
        proceed_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(proceed_btn)
        lay.addLayout(btns)


class StealthLiveGuideDialog(QDialog):
    """Concise pre-flight guide shown before enabling 1-PC Stealth Livestream Mode."""

    def __init__(self, hotkey_label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setMinimumWidth(450)
        self.setWindowTitle("Hướng dẫn bật Livestream tàng hình 0% dấu vết")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(11)

        head = QHBoxLayout()
        ic = QLabel()
        ic.setPixmap(make_shield_pixmap(24, "#d9ff61"))
        head.addWidget(ic)
        title = QLabel("Chế độ Livestream Tàng Hình trên 1 Màn Hình PC")
        title.setStyleSheet("color: #f6f8f0; font-size: 14.5px; font-weight: 750;")
        head.addWidget(title, 1)
        lay.addLayout(head)

        steps_card = QFrame()
        steps_card.setObjectName("card")
        s_lay = QVBoxLayout(steps_card)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(7)
        for text in (
            "1. Tàng hình mọi nguồn quay: Toàn bộ mũi tên, thanh Eval và bảng điều khiển được khóa cờ phần cứng 0x11 — khán giả trên OBS / TikTok LIVE Studio / Discord thấy 0% dấu vết kể cả khi bạn quay Toàn màn hình (Display Capture).",
            "2. Ẩn hoàn toàn dấu vết hệ thống: Ứng dụng tự biến mất khỏi Thanh Taskbar, bảng Alt + Tab, Khay hệ thống và danh sách chọn cửa sổ của OBS.",
            f"3. Phím nóng khẩn cấp ({hotkey_label}): Bấm bất kỳ lúc nào để Ẩn / Hiện tức thì (0ms) toàn bộ mũi tên và cửa sổ điều khiển trên màn hình của bạn.",
        ):
            lbl = QLabel(text)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("color: #dce3d3; font-size: 12px;")
            s_lay.addWidget(lbl)
        lay.addWidget(steps_card)

        self.skip_next_time_cb = QCheckBox("Không hiện lại hướng dẫn này lần sau")
        lay.addWidget(self.skip_next_time_cb)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("Hủy")
        cancel_btn.clicked.connect(self.reject)
        start_btn = QPushButton("Bật Chế độ Livestream")
        start_btn.setObjectName("accentButton")
        start_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(start_btn)
        lay.addLayout(btns)
