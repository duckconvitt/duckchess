from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.error

import cv2
import numpy as np
from PySide6.QtCore import QRect, QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QSystemTrayIcon
import pytest

import app.desktop.main as desktop_main
from app.desktop.fair_play import FairPlayVerdict
from app.desktop.media_capture import (
    CleanVideoRecorder,
    build_neutral_media_path,
    resolve_captures_dir,
    resolve_downloads_dir,
    resolve_screenshots_dir,
    save_clean_screenshot,
)
import app.desktop.play_tab as play_tab_module
from app.desktop.stealth_live import (
    WDA_EXCLUDEFROMCAPTURE,
    WDA_NONE,
    get_windows_build_number,
    is_windows_stealth_supported,
)
from app.desktop.vip_dialog import RECOVERY_CODE_RE, VipPaywallDialog, _save_qr_file_exclusively
from app.desktop.vip_service import (
    MAX_JSON_RESPONSE_BYTES,
    PcVipManager,
    _VipHttpError,
    build_canonical_lease_message,
    dpapi_protect_text,
    dpapi_unprotect_text,
    format_remaining_vip,
    get_or_create_device_credentials,
    normalize_recovery_code,
    verify_ecdsa_p256_sha256,
)
from app.desktop.worker import DesktopWorkerSignals, ScreenRegion
from app.engine.service import JOBOBJECT_EXTENDED_LIMIT_INFORMATION, _Win32KillOnCloseJob


def test_per_install_dpapi_credentials_isolate_clones_and_self_heal_403(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_a = QSettings(str(tmp_path / "vip_a.ini"), QSettings.Format.IniFormat)
    store_b = QSettings(str(tmp_path / "vip_b.ini"), QSettings.Format.IniFormat)

    dev_a1, tok_a1 = get_or_create_device_credentials(store_a)
    dev_a2, tok_a2 = get_or_create_device_credentials(store_a)
    dev_b1, tok_b1 = get_or_create_device_credentials(store_b)

    assert dev_a1 == dev_a2
    assert tok_a1 == tok_a2
    assert dev_a1 != tok_a1
    # Two installs on the same MachineGuid MUST NOT collide (Ghost Windows fix [CRITICAL-01])
    assert dev_a1 != dev_b1
    assert tok_a1 != tok_b1
    assert re.fullmatch(r"[0-9a-f]{64}", dev_a1)
    assert re.fullmatch(r"[0-9a-f]{64}", tok_a1)

    # Stored credential blob must be DPAPI-encrypted with domain-separated "credentials" entropy
    raw_cred = str(store_a.value("vip/credentials_dpapi_v2", ""))
    assert raw_cred.startswith("dpapi2:")
    assert tok_a1 not in raw_cred
    with pytest.raises(ValueError):
        dpapi_unprotect_text(raw_cred, purpose="lease_cache")
    decrypted = json.loads(dpapi_unprotect_text(raw_cred, purpose="credentials"))
    assert decrypted["deviceToken"] == tok_a1
    assert MAX_JSON_RESPONSE_BYTES == 1_048_576

    # [HIGH-01] Generic WAF / proxy HTTP 403 (without DEVICE_TOKEN_MISMATCH) MUST NOT rotate credentials
    mgr = PcVipManager(settings_store=store_a)
    old_dev_id = mgr.device_id_hash
    old_token = mgr.device_token

    def fake_waf_403(_path: str, _payload: dict[str, object]) -> dict[str, object]:
        raise _VipHttpError(
            "Lỗi máy chủ thanh toán (HTTP 403)",
            status_code=403,
            error_code="",
        )

    monkeypatch.setattr(mgr, "_post_json", fake_waf_403)
    with pytest.raises(_VipHttpError):
        mgr.sync_init(include_qr=False)
    assert mgr.device_id_hash == old_dev_id
    assert mgr.device_token == old_token

    # Simulate HTTP 403 DEVICE_TOKEN_MISMATCH on blank install -> auto-rotates once
    calls: list[str] = []

    monkeypatch.setattr(
        "app.desktop.vip_service.verify_ecdsa_p256_sha256", lambda *_a, **_kw: True
    )

    def fake_post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
        assert path == "/api/ext/apk-vip/init"
        sent_dev = str(payload["deviceIdHash"])
        calls.append(sent_dev)
        if len(calls) == 1:
            raise _VipHttpError(
                "Token mismatch",
                status_code=403,
                error_code="DEVICE_TOKEN_MISMATCH",
            )
        now_ms = int(time.time() * 1000)
        return {
            "deviceIdHash": sent_dev,
            "leaseVersion": "dc-apk-vip-v2",
            "payCode": "DCV123456",
            "livePayCode": "DCL654321",
            "vipUntilMs": 0,
            "liveVipUntilMs": 0,
            "serverNowMs": now_ms,
            "leaseExpMs": now_ms + 3_600_000,
            "leaseSigDerB64": "valid-mock-sig",
        }

    monkeypatch.setattr(mgr, "_post_json", fake_post_json)
    state = mgr.sync_init(include_qr=False)
    assert len(calls) == 2
    assert mgr.device_id_hash != old_dev_id
    assert mgr.device_token != old_token
    assert state.pay_code == "DCV123456"

    # [HIGH-01] Once pay_code, recovery_code, or vip_until_ms exists, DEVICE_TOKEN_MISMATCH MUST NEVER rotate
    settled_dev_id = mgr.device_id_hash
    settled_token = mgr.device_token

    def fake_mismatch_403(_path: str, _payload: dict[str, object]) -> dict[str, object]:
        raise _VipHttpError(
            "Token mismatch",
            status_code=403,
            error_code="DEVICE_TOKEN_MISMATCH",
        )

    monkeypatch.setattr(mgr, "_post_json", fake_mismatch_403)
    with pytest.raises(_VipHttpError):
        mgr.sync_init(include_qr=False)
    assert mgr.device_id_hash == settled_dev_id
    assert mgr.device_token == settled_token
    assert mgr.state_snapshot().pay_code == "DCV123456"

    # Also verify recovery_code alone and expired vip_until_ms > 0 alone prevent rotation
    for field_patch in (
        {"pay_code": "", "live_pay_code": "", "recovery_code": "DCV-123456-ABCD2345", "vip_until_ms": 0},
        {"pay_code": "", "live_pay_code": "", "recovery_code": "", "vip_until_ms": 1_700_000_000_000},
    ):
        for k, v in field_patch.items():
            setattr(mgr._state, k, v)
        with pytest.raises(_VipHttpError):
            mgr.sync_init(include_qr=False)
        assert mgr.device_id_hash == settled_dev_id
        assert mgr.device_token == settled_token


def test_ecdsa_p256_strict_v2_rejects_downgrade_unsigned_redirect_and_bad_qr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev_id = hashlib.sha256(b"dc-pc-vip-id-v1|smoke-probe-readonly").hexdigest()
    sig_b64 = (
        "MEYCIQCS5UY1MslT34Kloy6VXWEnA/RXNr7PP5tf6Ca1QfaNRwIhALqL"
        "SYsVIae3kkBIowln9Tlukpjvr67Ed83UosSZ7rc4"
    )
    msg = build_canonical_lease_message(
        lease_version="dc-apk-vip-v2",
        device_id_hash=dev_id,
        pay_code="DCV171024",
        vip_until_ms=0,
        live_pay_code="DCL308823",
        live_vip_until_ms=0,
        server_now_ms=1798753431219,
        lease_exp_ms=1798753431219,
    )
    assert verify_ecdsa_p256_sha256(msg, sig_b64) is True

    # v1 downgrade MUST be rejected ([HIGH-05])
    with pytest.raises(ValueError, match="Unsupported VIP lease version"):
        build_canonical_lease_message(
            lease_version="dc-apk-vip-v1",
            device_id_hash=dev_id,
            pay_code="DCV171024",
            vip_until_ms=0,
            live_pay_code="DCL308823",
            live_vip_until_ms=0,
            server_now_ms=1798753431219,
            lease_exp_ms=1798753431219,
        )

    # Tampering vipUntilMs or liveVipUntilMs MUST fail ECDSA check
    forged_video = build_canonical_lease_message(
        lease_version="dc-apk-vip-v2",
        device_id_hash=dev_id,
        pay_code="DCV171024",
        vip_until_ms=1999999999999,
        live_pay_code="DCL308823",
        live_vip_until_ms=0,
        server_now_ms=1798753431219,
        lease_exp_ms=1798753431219,
    )
    assert verify_ecdsa_p256_sha256(forged_video, sig_b64) is False
    assert verify_ecdsa_p256_sha256(msg, "not-base64!!!") is False

    # Unsigned / forged server payload MUST raise RuntimeError without overwriting bank/pay_code
    store = QSettings(str(tmp_path / "strict_v2.ini"), QSettings.Format.IniFormat)
    mgr = PcVipManager(settings_store=store)
    monkeypatch.setattr(
        mgr,
        "_post_json",
        lambda *_a, **_kw: {
            "deviceIdHash": mgr.device_id_hash,
            "leaseVersion": "dc-apk-vip-v2",
            "payCode": "DCV999999",
            "livePayCode": "DCL999999",
            "bank": {"accountNo": "ATTACKER-12345"},
            "vipUntilMs": 1999999999999,
            "liveVipUntilMs": 1999999999999,
            "serverNowMs": int(time.time() * 1000),
            "leaseExpMs": int(time.time() * 1000) + 60_000,
            "leaseSigDerB64": "forged-signature",
        },
    )
    with pytest.raises(RuntimeError, match="Chữ ký máy chủ VIP không hợp lệ"):
        mgr.sync_init(include_qr=False)
    assert mgr.state_snapshot().bank.account_no == ""
    assert mgr.state_snapshot().pay_code == ""

    # Non-HTTPS base URL & invalid pay_code in fetch_qr_png MUST fail closed
    insecure_mgr = PcVipManager(
        settings_store=QSettings(str(tmp_path / "http.ini"), QSettings.Format.IniFormat),
        base_url="http://evil.example.com",
    )
    with pytest.raises(RuntimeError, match="HTTPS"):
        insecure_mgr.sync_init(include_qr=False)

    assert mgr.fetch_qr_png("../../evil") == b""

    # Exclusive QR save writes valid PNG and refuses path traversal / duplicate overwrite
    app = QApplication.instance() or QApplication([])
    _ = app
    qr_img = QImage(128, 128, QImage.Format.Format_ARGB32)
    qr_img.fill(0xFFFFFFFF)
    qr_tmp = tmp_path / "sample_qr.png"
    qr_img.save(str(qr_tmp), "PNG")
    qr_bytes = qr_tmp.read_bytes()
    qr_tmp.unlink()

    with pytest.raises(ValueError):
        _save_qr_file_exclusively(tmp_path, "../../evil", qr_bytes)

    saved_1 = _save_qr_file_exclusively(tmp_path, "DCV123456", qr_bytes)
    saved_2 = _save_qr_file_exclusively(tmp_path, "DCV123456", qr_bytes)
    assert saved_1.name == "QR_DCV123456.png"
    assert saved_2.name == "QR_DCV123456_2.png"

    # Recovery code regex & normalization accept pasted spaces/lowercase/missing hyphens ([LOW-02])
    assert RECOVERY_CODE_RE.fullmatch("DCV-905676-FURH")
    assert RECOVERY_CODE_RE.fullmatch("DCV-482915-ABCD2345")
    assert RECOVERY_CODE_RE.fullmatch("DCL-342006-Z3EM9988")
    assert not RECOVERY_CODE_RE.fullmatch("DCV-482915-AB")
    assert not RECOVERY_CODE_RE.fullmatch("DCX-482915-ABCD2345")
    assert normalize_recovery_code("  dcv 482915 abcd2345 ") == "DCV-482915-ABCD2345"
    assert normalize_recovery_code("dcl905676furh") == "DCL-905676-FURH"
    assert not RECOVERY_CODE_RE.fullmatch(normalize_recovery_code("dcv-482915-ab"))

    sent_recover_payloads: list[dict[str, object]] = []
    monkeypatch.setattr(
        "app.desktop.vip_service.verify_ecdsa_p256_sha256", lambda *_a, **_kw: True
    )

    def fake_recover_post(path: str, payload: dict[str, object]) -> dict[str, object]:
        assert path == "/api/ext/apk-vip/recover"
        sent_recover_payloads.append(payload)
        now_ms = int(time.time() * 1000)
        return {
            "deviceIdHash": str(payload["deviceIdHash"]),
            "leaseVersion": "dc-apk-vip-v2",
            "payCode": "DCV482915",
            "recoveryCode": "DCV-482915-ABCD2345",
            "livePayCode": "DCL654321",
            "vipUntilMs": now_ms + 86_400_000,
            "liveVipUntilMs": 0,
            "serverNowMs": now_ms,
            "leaseExpMs": now_ms + 3_600_000,
            "leaseSigDerB64": "valid-mock-sig",
        }

    monkeypatch.setattr(mgr, "_post_json", fake_recover_post)
    rec_state = mgr.recover_vip("  dcv 482915 abcd2345 ")
    assert sent_recover_payloads[0]["recoveryCode"] == "DCV-482915-ABCD2345"
    assert rec_state.recovery_code == "DCV-482915-ABCD2345"


def test_dpapi_cache_and_anti_clock_rollback_block_tampering_and_rewind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Plaintext JSON injected into Registry/INI MUST be rejected as tampered ([HIGH-02])
    plain_store = QSettings(str(tmp_path / "plain_tamper.ini"), QSettings.Format.IniFormat)
    plain_mgr_init = PcVipManager(settings_store=plain_store)
    plain_store.setValue(
        "vip/lease_cache_v2",
        json.dumps({"deviceIdHash": plain_mgr_init.device_id_hash, "vipUntilMs": 9999999999999}),
    )
    tampered_mgr = PcVipManager(settings_store=plain_store)
    assert tampered_mgr.is_tier_active("video") is False
    assert tampered_mgr.state_snapshot().clock_rolled_back is True

    # 2. Valid paired DPAPI-encrypted lease + watermark from future wall clock (+1h) MUST trigger clock rollback
    rb_store = QSettings(str(tmp_path / "rollback.ini"), QSettings.Format.IniFormat)
    mgr = PcVipManager(settings_store=rb_store)
    now_ms = int(time.time() * 1000)
    future_wall = now_ms + 3_600_000
    cache_obj = {
        "deviceIdHash": mgr.device_id_hash,
        "leaseVersion": "dc-apk-vip-v2",
        "payCode": "DCV111222",
        "recoveryCode": "DCV-111222-ABCD2345",
        "priceVnd": 10_000,
        "vipUntilMs": future_wall + 86_400_000,
        "livePayCode": "DCL333444",
        "liveRecoveryCode": "DCL-333444-EFGH6789",
        "livePriceVnd": 50_000,
        "liveVipUntilMs": future_wall + 86_400_000,
        "serverNowMs": future_wall,
        "leaseExpMs": future_wall + 86_400_000,
        "leaseSigDerB64": "mock-valid-sig",
        "maxSeenWallMs": future_wall,
        "syncedServerMs": future_wall,
        "syncedUptimeMs": 999_999_999_999,
        "syncedBootSessionId": "0" * 32,
    }
    rb_store.setValue(
        "vip/lease_cache_v2",
        dpapi_protect_text(json.dumps(cache_obj), purpose="lease_cache"),
    )
    rb_store.setValue(
        "vip/clock_watermark_dpapi_v2",
        dpapi_protect_text(
            json.dumps({"v": 2, "maxSeenWallMs": future_wall}),
            purpose="watermark",
        ),
    )
    monkeypatch.setattr(
        "app.desktop.vip_service.verify_ecdsa_p256_sha256", lambda *_a, **_kw: True
    )

    reloaded = PcVipManager(settings_store=rb_store)
    assert reloaded.is_tier_active("video") is False
    assert reloaded.is_tier_active("live") is False
    assert reloaded.state_snapshot().clock_rolled_back is True
    assert "ngày" in format_remaining_vip(2 * 86_400_000)

    # 3. [LOW-01] Unknown DPAPI purpose raises ValueError; cross-domain swap marks clock_rolled_back
    with pytest.raises(ValueError):
        dpapi_protect_text("{}", purpose="unknown_domain")
    with pytest.raises(ValueError):
        dpapi_unprotect_text("dpapi2:AAAA", purpose="unknown_domain")

    swap_store = QSettings(str(tmp_path / "swap.ini"), QSettings.Format.IniFormat)
    swap_init = PcVipManager(settings_store=swap_store)
    valid_cache_obj = dict(cache_obj, deviceIdHash=swap_init.device_id_hash, serverNowMs=now_ms, maxSeenWallMs=now_ms)
    valid_wm_blob = dpapi_protect_text(
        json.dumps({"v": 2, "maxSeenWallMs": now_ms}),
        purpose="watermark",
    )
    # Place a purpose="watermark" blob inside vip/lease_cache_v2
    swap_store.setValue(
        "vip/lease_cache_v2",
        dpapi_protect_text(json.dumps(valid_cache_obj), purpose="watermark"),
    )
    swap_store.setValue("vip/clock_watermark_dpapi_v2", valid_wm_blob)
    swapped_mgr = PcVipManager(settings_store=swap_store)
    assert swapped_mgr.is_tier_active("video") is False
    assert swapped_mgr.state_snapshot().clock_rolled_back is True

    # 4. [LOW-01] Deleting vip/clock_watermark_dpapi_v2 while vip/lease_cache_v2 exists MUST mark tampered
    del_wm_store = QSettings(str(tmp_path / "deleted_wm.ini"), QSettings.Format.IniFormat)
    del_wm_init = PcVipManager(settings_store=del_wm_store)
    active_cache_obj = {
        **cache_obj,
        "deviceIdHash": del_wm_init.device_id_hash,
        "vipUntilMs": now_ms + 86_400_000,
        "liveVipUntilMs": now_ms + 86_400_000,
        "serverNowMs": now_ms,
        "leaseExpMs": now_ms + 86_400_000,
        "maxSeenWallMs": now_ms,
        "syncedServerMs": now_ms,
        "syncedUptimeMs": 1,
    }
    del_wm_store.setValue(
        "vip/lease_cache_v2",
        dpapi_protect_text(json.dumps(active_cache_obj), purpose="lease_cache"),
    )
    del_wm_store.remove("vip/clock_watermark_dpapi_v2")
    del_wm_mgr = PcVipManager(settings_store=del_wm_store)
    assert del_wm_mgr.is_tier_active("video") is False
    assert del_wm_mgr.is_tier_active("live") is False
    assert del_wm_mgr.state_snapshot().clock_rolled_back is True

    # Boolean or non-positive maxSeenWallMs in watermark MUST also mark tampered
    for bad_wm in (True, 0, -5, "12345"):
        bad_wm_store = QSettings(
            str(tmp_path / f"bad_wm_{type(bad_wm).__name__}_{bad_wm}.ini"),
            QSettings.Format.IniFormat,
        )
        bad_init = PcVipManager(settings_store=bad_wm_store)
        bad_cache = dict(active_cache_obj, deviceIdHash=bad_init.device_id_hash)
        bad_wm_store.setValue(
            "vip/lease_cache_v2",
            dpapi_protect_text(json.dumps(bad_cache), purpose="lease_cache"),
        )
        bad_wm_store.setValue(
            "vip/clock_watermark_dpapi_v2",
            dpapi_protect_text(
                json.dumps({"v": 2, "maxSeenWallMs": bad_wm}),
                purpose="watermark",
            ),
        )
        bad_mgr = PcVipManager(settings_store=bad_wm_store)
        assert bad_mgr.is_tier_active("video") is False
        assert bad_mgr.state_snapshot().clock_rolled_back is True


def test_default_media_directories_point_to_user_downloads() -> None:
    dl = resolve_downloads_dir()
    assert dl.exists() and dl.is_dir()
    assert dl.name.lower() == "downloads"
    assert resolve_screenshots_dir() == dl
    assert resolve_captures_dir() == dl


def test_clean_screenshot_has_zero_duckchess_trace(tmp_path: Path) -> None:
    saved = save_clean_screenshot(
        ScreenRegion(100, 100, 400, 400),
        output_dir=tmp_path,
    )
    assert saved.exists()
    assert re.fullmatch(r"Screenshot_\d{8}_\d{6}\.png", saved.name)
    assert "duckchess" not in str(saved).lower()

    raw = saved.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"duckchess" not in raw.lower()
    img = cv2.imread(str(saved))
    assert img is not None and img.shape[0] >= 200 and img.shape[1] >= 200

    dup = build_neutral_media_path(tmp_path, "Screenshot", ".png")
    assert "duckchess" not in dup.name.lower()


def test_clean_video_recorder_writes_h264_aac_mp4_with_move_sounds_and_zero_trace(
    tmp_path: Path,
) -> None:
    recorder = CleanVideoRecorder(output_dir=tmp_path)
    out_path = recorder.start(ScreenRegion(120, 120, 480, 480))
    assert recorder.is_recording is True
    assert re.fullmatch(r"Screen_Recording_\d{8}_\d{6}\.mp4", out_path.name)
    assert "duckchess" not in str(out_path).lower()

    recorder.notify_move_sound("move")
    time.sleep(0.35)
    recorder.notify_move_sound("capture")
    time.sleep(0.45)
    saved = recorder.stop()

    assert saved == out_path
    assert saved is not None and saved.exists()
    raw = saved.read_bytes()
    assert len(raw) > 2048
    assert b"duckchess" not in raw.lower()

    cap = cv2.VideoCapture(str(saved))
    ok, frame = cap.read()
    cap.release()
    assert ok is True and frame is not None and frame.shape[0] >= 240


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 Job Object struct layout")
def test_win32_kill_on_close_job_struct_layout_and_lifecycle() -> None:
    assert ctypes.sizeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION) == 144
    job = _Win32KillOnCloseJob()
    job.close()


def test_snapshot_play_worker_blocks_image_paste_when_fair_play_blocks() -> None:
    from app.config import settings

    class BlockingGuard:
        def check_region(
            self, *_args: object, **_kwargs: object
        ) -> FairPlayVerdict:
            return FairPlayVerdict(
                blocked=True,
                reason="Đang đấu PvP trực tiếp — khóa dán ảnh Ctrl+V",
            )

        def close(self) -> None:
            pass

    worker = play_tab_module.SnapshotPlayWorker(
        settings, fair_play_guard=BlockingGuard()  # type: ignore[arg-type]
    )
    blocked_reasons: list[str] = []
    worker.signals.fair_play_blocked.connect(blocked_reasons.append)
    try:
        dummy_bgr = np.zeros((320, 320, 3), dtype=np.uint8)
        worker.recognize_image(dummy_bgr, preferred_orientation="white")
        deadline = time.monotonic() + 2.0
        while not blocked_reasons and time.monotonic() < deadline:
            time.sleep(0.02)
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
        assert len(blocked_reasons) == 1
        assert "PvP" in blocked_reasons[0]
    finally:
        worker.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows HWND stealth APIs")
def test_main_window_paywall_gate_4_layer_stealth_tray_mute_and_expiry_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        desktop_main,
        "QSettings",
        lambda *_args: QSettings(str(tmp_path / "stealth_ui.ini"), QSettings.Format.IniFormat),
    )

    class StubLiveWorker:
        def __init__(self, _config: object) -> None:
            self.signals = DesktopWorkerSignals()

        def set_analysis_time(self, *_args: object, **_kwargs: object) -> None:
            pass

        def set_analysis_elo(self, *_args: object, **_kwargs: object) -> None:
            pass

        def set_demo_recording_mode(self, *_args: object, **_kwargs: object) -> None:
            pass

        def set_region(self, *_args: object, **_kwargs: object) -> None:
            pass

        def reset_game(self, *_args: object, **_kwargs: object) -> None:
            pass

        def pause_capture(self) -> None:
            pass

        def close(self) -> None:
            pass

    class StubSnapshotWorker:
        def __init__(self, _config: object) -> None:
            self.signals = play_tab_module.SnapshotWorkerSignals()

        def cancel_engine(self) -> None:
            pass

        def close(self) -> None:
            pass

    tray_messages: list[tuple[object, ...]] = []
    monkeypatch.setattr(desktop_main, "DesktopAnalyzerWorker", StubLiveWorker)
    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubSnapshotWorker)
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    monkeypatch.setattr(
        QSystemTrayIcon,
        "showMessage",
        lambda self, *args, **kwargs: tray_messages.append(args),
    )

    live_vip_enabled = False
    window = desktop_main.DesktopMainWindow(auto_check_updates=False, enable_tray=True)
    monkeypatch.setattr(
        window._vip_manager,
        "is_tier_active",
        lambda tier: live_vip_enabled if tier == "live" else False,
    )
    try:
        window.show()
        overlay = window._ensure_overlay()
        overlay.set_board_geometry(QRect(100, 100, 400, 400))
        overlay.show()
        app.processEvents()

        # Verify pure vector icons & 8-char Base32 recovery placeholder
        for btn in (
            window.clean_shot_button,
            window.clean_video_button,
            window.stealth_live_button,
        ):
            assert btn.text() == ""
            assert not btn.icon().isNull()

        dlg = VipPaywallDialog(window._vip_manager, "video", window)
        dlg._poll_timer.stop()
        assert "ABCD2345" in dlg.recover_input.placeholderText()
        assert dlg.recover_input.maxLength() == 32
        dlg.close()
        dlg.deleteLater()

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetWindowDisplayAffinity.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
        get_long_ptr = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        get_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long_ptr.restype = ctypes.c_ssize_t

        hwnd = int(window.winId())
        ov_hwnd = int(overlay.winId())

        # [HIGH-01] At startup WITHOUT 50k Live VIP, WDA MUST be WDA_NONE (0x00)
        if is_windows_stealth_supported():
            aff_startup_main = wintypes.DWORD(99)
            aff_startup_ov = wintypes.DWORD(99)
            user32.GetWindowDisplayAffinity(wintypes.HWND(hwnd), ctypes.byref(aff_startup_main))
            user32.GetWindowDisplayAffinity(wintypes.HWND(ov_hwnd), ctypes.byref(aff_startup_ov))
            assert aff_startup_main.value == WDA_NONE == 0x0
            assert aff_startup_ov.value == WDA_NONE == 0x0

        # [HIGH-01] Attempting set_live_mode(True) without active Live VIP MUST be refused
        assert window._stealth_controller.set_live_mode(True) is False
        assert window._stealth_controller.is_live_active is False

        # Grant Live VIP and activate 4-layer Stealth Live Mode
        live_vip_enabled = True
        assert window._stealth_controller.set_live_mode(True) is True
        window._sync_capture_and_overlay_shield()
        app.processEvents()

        assert window._stealth_controller.is_live_active is True
        assert window.windowTitle() == ""
        assert window.stealth_live_button.text() == "LIVE"

        ex_style = int(get_long_ptr(wintypes.HWND(hwnd), -20))
        assert (ex_style & 0x00000080) != 0
        assert (ex_style & 0x00040000) == 0

        if is_windows_stealth_supported():
            aff_main = wintypes.DWORD(0)
            aff_ov = wintypes.DWORD(0)
            user32.GetWindowDisplayAffinity(wintypes.HWND(hwnd), ctypes.byref(aff_main))
            user32.GetWindowDisplayAffinity(wintypes.HWND(ov_hwnd), ctypes.byref(aff_ov))
            assert aff_main.value == WDA_EXCLUDEFROMCAPTURE == 0x11
            assert aff_ov.value == WDA_EXCLUDEFROMCAPTURE == 0x11

        # [HIGH-04] Hiding to tray while Live Mode is active MUST suppress explorer.exe tray balloon
        tray_messages.clear()
        window._tray_notified_once = False
        window._hide_to_tray()
        assert tray_messages == []
        window.restore_from_tray()
        app.processEvents()

        # Emergency 0ms cloak toggle hides and restores both main window & overlay
        window._stealth_controller.toggle_emergency_cloak()
        app.processEvents()
        assert window.isHidden() is True
        assert overlay.isHidden() is True

        window._stealth_controller.toggle_emergency_cloak()
        app.processEvents()
        assert window.isVisible() is True

        # [HIGH-01] Simulate mid-session VIP expiry -> 15s revocation handler disables Live Mode & 0x11
        live_vip_enabled = False
        window._enforce_active_vip_leases()
        app.processEvents()

        assert window._stealth_controller.is_live_active is False
        assert window.windowTitle() != ""
        assert window.stealth_live_button.text() == ""
        if is_windows_stealth_supported():
            aff_after = wintypes.DWORD(99)
            user32.GetWindowDisplayAffinity(wintypes.HWND(int(window.winId())), ctypes.byref(aff_after))
            assert aff_after.value == WDA_NONE == 0x0
        assert get_windows_build_number() > 0
    finally:
        window.shutdown_for_quit()
        window.close()
        window.deleteLater()
        app.processEvents()
