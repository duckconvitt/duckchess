from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
from typing import Any, Literal
import urllib.error
import urllib.parse
import urllib.request

from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage


VIP_API_BASE_URL = "https://duckchess.chesstutor.workers.dev"
ECDSA_P256_PUBLIC_SPKI_B64 = (
    "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEKnnHovzckxaMUUiD5H1AJdTjFIXI"
    "ptoLu2saIB0Y7bfCp9hDFcBBSDxM1dM0yTnx1Fkvnr/ww3jn/9ssA1mWTA=="
)

AUTO_POLL_INTERVAL_MS = 3500
CLOCK_ROLLBACK_TOLERANCE_MS = 120_000  # 2 minutes
SERVER_REPLAY_TOLERANCE_MS = 60_000    # 1 minute
WATERMARK_PERSIST_INTERVAL_MS = 60_000

MAX_JSON_RESPONSE_BYTES = 1_048_576
MAX_QR_IMAGE_BYTES = 524_288
MAX_ERROR_BODY_BYTES = 4_096

SUPPORTED_LEASE_VERSION = "dc-apk-vip-v2"
DPAPI_PREFIX = "dpapi2:"
_DPAPI_ENTROPY_BY_PURPOSE: dict[str, bytes] = {
    "credentials": b"DuckChess-PC-VIP-DPAPI-v2|credentials",
    "lease_cache": b"DuckChess-PC-VIP-DPAPI-v2|lease-cache",
    "watermark": b"DuckChess-PC-VIP-DPAPI-v2|clock-watermark",
}
CRYPTPROTECT_UI_FORBIDDEN = 0x1

_CREDENTIALS_SETTINGS_KEY = "vip/credentials_dpapi_v2"
_LEASE_CACHE_SETTINGS_KEY = "vip/lease_cache_v2"
_WATERMARK_SETTINGS_KEY = "vip/clock_watermark_dpapi_v2"

_VOLATILE_PARENT_SUBKEY = r"Software\DuckChess"
_VOLATILE_SESSION_SUBKEY = r"Software\DuckChess\VolatileSession"
_VOLATILE_SESSION_VALUE = "BootSessionId"

PAY_CODE_RE = re.compile(r"^DC[VL]\d{6}$")
RECOVERY_CODE_RE = re.compile(r"^DC[VL]-\d{6}-[A-Z0-9]{4,8}$")
_COMPACT_RECOVERY_CODE_RE = re.compile(r"^(DC[VL])(\d{6})([A-Z0-9]{4,8})$")
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def normalize_recovery_code(raw: str) -> str:
    if not isinstance(raw, str) or len(raw) > 128:
        return ""
    compact = re.sub(r"[\s-]+", "", raw).upper()
    if not compact:
        return ""
    m = _COMPACT_RECOVERY_CODE_RE.fullmatch(compact)
    if m is not None:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return compact

VipTier = Literal["video", "live"]

# NIST P-256 (secp256r1) domain parameters
_P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_P256_A = _P256_P - 3
_P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_P256_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


_WIN32_DLL_LOCK = threading.Lock()
_CRYPT32_DLL: Any = None
_KERNEL32_DLL: Any = None
_ADVAPI32_DLL: Any = None
_FALLBACK_BOOT_SESSION_ID = secrets.token_hex(16)


def _get_win32_dlls() -> tuple[Any, Any, Any]:
    global _CRYPT32_DLL, _KERNEL32_DLL, _ADVAPI32_DLL
    if sys.platform != "win32":
        raise RuntimeError("Win32 DLLs are only available on Windows")
    with _WIN32_DLL_LOCK:
        if _CRYPT32_DLL is None:
            crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
            crypt32.CryptProtectData.argtypes = [
                ctypes.POINTER(_DATA_BLOB),
                wintypes.LPCWSTR,
                ctypes.POINTER(_DATA_BLOB),
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.POINTER(_DATA_BLOB),
            ]
            crypt32.CryptProtectData.restype = wintypes.BOOL

            crypt32.CryptUnprotectData.argtypes = [
                ctypes.POINTER(_DATA_BLOB),
                ctypes.c_void_p,
                ctypes.POINTER(_DATA_BLOB),
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.POINTER(_DATA_BLOB),
            ]
            crypt32.CryptUnprotectData.restype = wintypes.BOOL
            _CRYPT32_DLL = crypt32

        if _KERNEL32_DLL is None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.LocalFree.argtypes = [ctypes.c_void_p]
            kernel32.LocalFree.restype = ctypes.c_void_p
            kernel32.GetTickCount64.argtypes = []
            kernel32.GetTickCount64.restype = ctypes.c_uint64
            _KERNEL32_DLL = kernel32

        if _ADVAPI32_DLL is None:
            advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
            advapi32.RegCreateKeyExW.argtypes = [
                ctypes.c_void_p,
                wintypes.LPCWSTR,
                wintypes.DWORD,
                wintypes.LPWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(wintypes.DWORD),
            ]
            advapi32.RegCreateKeyExW.restype = wintypes.LONG

            advapi32.RegQueryValueExW.argtypes = [
                ctypes.c_void_p,
                wintypes.LPCWSTR,
                ctypes.c_void_p,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
                ctypes.POINTER(wintypes.DWORD),
            ]
            advapi32.RegQueryValueExW.restype = wintypes.LONG

            advapi32.RegSetValueExW.argtypes = [
                ctypes.c_void_p,
                wintypes.LPCWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            advapi32.RegSetValueExW.restype = wintypes.LONG

            advapi32.RegCloseKey.argtypes = [ctypes.c_void_p]
            advapi32.RegCloseKey.restype = wintypes.LONG
            _ADVAPI32_DLL = advapi32

        return _CRYPT32_DLL, _KERNEL32_DLL, _ADVAPI32_DLL


def _make_data_blob(raw: bytes) -> tuple[_DATA_BLOB, Any]:
    size = len(raw)
    buf = ctypes.create_string_buffer(raw, size) if size > 0 else ctypes.create_string_buffer(1)
    blob = _DATA_BLOB(wintypes.DWORD(size), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def _resolve_dpapi_entropy(purpose: str) -> bytes:
    if not isinstance(purpose, str):
        raise ValueError(f"Invalid DPAPI purpose type: {type(purpose).__name__}")
    entropy = _DPAPI_ENTROPY_BY_PURPOSE.get(purpose)
    if entropy is None:
        raise ValueError(f"Unknown DPAPI purpose: {purpose!r}")
    return entropy


def _dpapi_protect_bytes(plaintext: bytes, *, entropy: bytes) -> bytes:
    if sys.platform != "win32":
        mac = hashlib.sha256(entropy + plaintext).digest()
        return mac + plaintext

    crypt32, kernel32, _ = _get_win32_dlls()
    in_blob, _in_buf = _make_data_blob(plaintext)
    entropy_blob, _ent_buf = _make_data_blob(entropy)
    out_blob = _DATA_BLOB()
    try:
        ok = crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            "DuckChessVIP",
            ctypes.byref(entropy_blob),
            None,
            None,
            wintypes.DWORD(CRYPTPROTECT_UI_FORBIDDEN),
            ctypes.byref(out_blob),
        )
        if not ok:
            err = ctypes.get_last_error()
            raise OSError(err, f"CryptProtectData failed (winerr={err})")
        if out_blob.cbData == 0 or not out_blob.pbData:
            return b""
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def _dpapi_unprotect_bytes(ciphertext: bytes, *, entropy: bytes) -> bytes:
    if not ciphertext:
        raise ValueError("Empty DPAPI ciphertext")

    if sys.platform != "win32":
        if len(ciphertext) < 32:
            raise ValueError("Invalid non-win32 protected payload")
        mac, body = ciphertext[:32], ciphertext[32:]
        expected = hashlib.sha256(entropy + body).digest()
        if not secrets.compare_digest(mac, expected):
            raise ValueError("Tampered non-win32 protected payload")
        return body

    crypt32, kernel32, _ = _get_win32_dlls()
    in_blob, _in_buf = _make_data_blob(ciphertext)
    entropy_blob, _ent_buf = _make_data_blob(entropy)
    out_blob = _DATA_BLOB()
    try:
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            ctypes.byref(entropy_blob),
            None,
            None,
            wintypes.DWORD(CRYPTPROTECT_UI_FORBIDDEN),
            ctypes.byref(out_blob),
        )
        if not ok:
            err = ctypes.get_last_error()
            raise ValueError(f"CryptUnprotectData failed (winerr={err})")
        if out_blob.cbData == 0 or not out_blob.pbData:
            return b""
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def dpapi_protect_text(plaintext: str, *, purpose: str = "lease_cache") -> str:
    entropy = _resolve_dpapi_entropy(purpose)
    cipher = _dpapi_protect_bytes(plaintext.encode("utf-8"), entropy=entropy)
    return DPAPI_PREFIX + base64.b64encode(cipher).decode("ascii")


def dpapi_unprotect_text(stored: str, *, purpose: str = "lease_cache") -> str:
    entropy = _resolve_dpapi_entropy(purpose)
    if not isinstance(stored, str) or not stored.startswith(DPAPI_PREFIX):
        raise ValueError("Missing dpapi2: prefix (plaintext or unrecognized format rejected)")
    b64_body = stored[len(DPAPI_PREFIX):].strip()
    if not b64_body:
        raise ValueError("Empty dpapi2: payload")
    try:
        cipher = base64.b64decode(b64_body, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid base64 in dpapi2: payload") from exc
    raw = _dpapi_unprotect_bytes(cipher, entropy=entropy)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 inside DPAPI payload") from exc


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _sync_settings(store: QSettings) -> None:
    sync_fn = getattr(store, "sync", None)
    if callable(sync_fn):
        try:
            sync_fn()
        except Exception:
            pass


def _p256_is_on_curve(pt: tuple[int, int] | None) -> bool:
    if pt is None:
        return False
    x, y = pt
    if not (0 <= x < _P256_P and 0 <= y < _P256_P):
        return False
    return (y * y - (x * x * x + _P256_A * x + _P256_B)) % _P256_P == 0


def _p256_add(
    p1: tuple[int, int] | None,
    p2: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _P256_P == 0:
            return None
        if y1 == 0:
            return None
        lam = (3 * x1 * x1 + _P256_A) * pow(2 * y1, -1, _P256_P) % _P256_P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % _P256_P, -1, _P256_P) % _P256_P
    x3 = (lam * lam - x1 - x2) % _P256_P
    y3 = (lam * (x1 - x3) - y1) % _P256_P
    return (x3, y3)


def _p256_mul(k: int, pt: tuple[int, int]) -> tuple[int, int] | None:
    result: tuple[int, int] | None = None
    addend: tuple[int, int] | None = pt
    scalar = k % _P256_N
    while scalar > 0:
        if scalar & 1:
            result = _p256_add(result, addend)
        addend = _p256_add(addend, addend)
        scalar >>= 1
    return result


def _extract_p256_public_point(spki_b64: str) -> tuple[int, int]:
    raw = base64.b64decode(spki_b64)
    if len(raw) < 65 or raw[-65] != 0x04:
        raise ValueError("Invalid uncompressed P-256 SPKI public key")
    qx = int.from_bytes(raw[-64:-32], "big")
    qy = int.from_bytes(raw[-32:], "big")
    pt = (qx, qy)
    if not _p256_is_on_curve(pt):
        raise ValueError("Public key point is not on NIST P-256 curve")
    return pt


def _parse_asn1_der_ecdsa_sig(der: bytes) -> tuple[int, int]:
    if len(der) < 8 or der[0] != 0x30:
        raise ValueError("Invalid DER SEQUENCE header")
    idx = 1
    seq_len = der[idx]
    idx += 1
    if seq_len & 0x80:
        num_len_bytes = seq_len & 0x7F
        if num_len_bytes == 0 or num_len_bytes > 2 or idx + num_len_bytes > len(der):
            raise ValueError("Invalid DER SEQUENCE length")
        seq_len = int.from_bytes(der[idx : idx + num_len_bytes], "big")
        idx += num_len_bytes
    if idx + seq_len != len(der):
        raise ValueError("Trailing bytes in DER signature")

    def read_int(pos: int) -> tuple[int, int]:
        if pos + 2 > len(der) or der[pos] != 0x02:
            raise ValueError("Expected DER INTEGER tag")
        length = der[pos + 1]
        start = pos + 2
        end = start + length
        if length == 0 or (length & 0x80) or end > len(der):
            raise ValueError("Invalid DER INTEGER length")
        if der[start] & 0x80:
            raise ValueError("Negative DER INTEGER in ECDSA signature")
        if length > 1 and der[start] == 0x00 and not (der[start + 1] & 0x80):
            raise ValueError("Non-minimal DER INTEGER padding")
        return int.from_bytes(der[start:end], "big"), end

    r, next_pos = read_int(idx)
    s, end_pos = read_int(next_pos)
    if end_pos != len(der):
        raise ValueError("Unexpected extra fields in DER signature")
    return r, s


def verify_ecdsa_p256_sha256(
    message: str | bytes,
    sig_der_b64: str,
    *,
    spki_b64: str = ECDSA_P256_PUBLIC_SPKI_B64,
) -> bool:
    """Verify SHA256withECDSA (ASN.1 DER base64) against an X.509 SPKI P-256 key."""

    if not sig_der_b64:
        return False
    try:
        pub_pt = _extract_p256_public_point(spki_b64)
        der_bytes = base64.b64decode(sig_der_b64, validate=True)
        r, s = _parse_asn1_der_ecdsa_sig(der_bytes)
    except (ValueError, TypeError):
        return False

    if not (1 <= r < _P256_N and 1 <= s < _P256_N):
        return False

    msg_bytes = message.encode("utf-8") if isinstance(message, str) else message
    z = int.from_bytes(hashlib.sha256(msg_bytes).digest(), "big") % _P256_N
    w = pow(s, -1, _P256_N)
    u1 = (z * w) % _P256_N
    u2 = (r * w) % _P256_N
    candidate = _p256_add(_p256_mul(u1, _P256_G), _p256_mul(u2, pub_pt))
    if candidate is None:
        return False
    return (candidate[0] % _P256_N) == r


def build_canonical_lease_message(
    *,
    lease_version: str,
    device_id_hash: str,
    pay_code: str,
    vip_until_ms: int,
    live_pay_code: str,
    live_vip_until_ms: int,
    server_now_ms: int,
    lease_exp_ms: int,
) -> str:
    if lease_version != SUPPORTED_LEASE_VERSION:
        raise ValueError(f"Unsupported VIP lease version: {lease_version!r}")
    return (
        f"dc-apk-vip-v2|{device_id_hash}|{pay_code}|{vip_until_ms}"
        f"|{live_pay_code}|{live_vip_until_ms}|{server_now_ms}|{lease_exp_ms}"
    )


def _system_uptime_ms() -> int:
    if sys.platform == "win32":
        try:
            _, kernel32, _ = _get_win32_dlls()
            return int(kernel32.GetTickCount64())
        except Exception:
            pass
    return int(time.monotonic() * 1000)


def _get_or_create_boot_session_id() -> str:
    """Return a volatile per-boot 128-bit session ID wiped by Windows kernel on OS reboot."""

    if sys.platform != "win32":
        return _FALLBACK_BOOT_SESSION_ID

    REG_OPTION_NON_VOLATILE = 0x00000000
    REG_OPTION_VOLATILE = 0x00000001
    KEY_READ_WRITE = 0x0002001F
    REG_SZ = 1
    # Sign-extended HKEY_CURRENT_USER (0x80000001 -> 0xFFFFFFFF80000001 on 64-bit Windows)
    hkcu = ctypes.c_void_p(ctypes.c_int32(-0x7FFFFFFF).value)

    try:
        _, _, advapi32 = _get_win32_dlls()
    except Exception:
        return _FALLBACK_BOOT_SESSION_ID

    parent_hk = ctypes.c_void_p()
    disp = wintypes.DWORD(0)
    rc_parent = advapi32.RegCreateKeyExW(
        hkcu,
        _VOLATILE_PARENT_SUBKEY,
        0,
        None,
        REG_OPTION_NON_VOLATILE,
        KEY_READ_WRITE,
        None,
        ctypes.byref(parent_hk),
        ctypes.byref(disp),
    )
    if rc_parent == 0 and parent_hk.value:
        advapi32.RegCloseKey(parent_hk)

    vol_hk = ctypes.c_void_p()
    rc_vol = advapi32.RegCreateKeyExW(
        hkcu,
        _VOLATILE_SESSION_SUBKEY,
        0,
        None,
        REG_OPTION_VOLATILE,
        KEY_READ_WRITE,
        None,
        ctypes.byref(vol_hk),
        ctypes.byref(disp),
    )
    if rc_vol != 0 or not vol_hk.value:
        return _FALLBACK_BOOT_SESSION_ID

    try:
        buf = ctypes.create_unicode_buffer(64)
        cb = wintypes.DWORD(ctypes.sizeof(buf))
        reg_type = wintypes.DWORD(0)
        rc_query = advapi32.RegQueryValueExW(
            vol_hk,
            _VOLATILE_SESSION_VALUE,
            None,
            ctypes.byref(reg_type),
            ctypes.cast(buf, ctypes.c_void_p),
            ctypes.byref(cb),
        )
        if rc_query == 0 and reg_type.value == REG_SZ:
            existing = buf.value.strip().lower()
            if _HEX32_RE.fullmatch(existing):
                return existing

        new_session_id = secrets.token_hex(16)
        wbuf = ctypes.create_unicode_buffer(new_session_id)
        rc_set = advapi32.RegSetValueExW(
            vol_hk,
            _VOLATILE_SESSION_VALUE,
            0,
            REG_SZ,
            ctypes.cast(wbuf, ctypes.c_void_p),
            wintypes.DWORD(ctypes.sizeof(wbuf)),
        )
        if rc_set == 0:
            return new_session_id
        return _FALLBACK_BOOT_SESSION_ID
    finally:
        advapi32.RegCloseKey(vol_hk)


def _normalize_machine_guid(raw: str) -> str:
    cleaned = (raw or "").strip().strip("{}").strip().lower()
    if not cleaned or len(cleaned) < 8:
        return ""
    if cleaned in {"none", "null", "unknown", "invalid", "default"}:
        return ""
    compact = cleaned.replace("-", "")
    if not compact or set(compact) == {"0"} or set(compact) == {"f"}:
        return ""
    return cleaned


def _read_windows_machine_guid() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        access = winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0x0100)
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            access,
        ) as key:
            val, _ = winreg.QueryValueEx(key, "MachineGuid")
            return _normalize_machine_guid(str(val or ""))
    except OSError:
        return ""


def _compute_device_id_hash(machine_guid: str, install_id: str) -> str:
    guid_part = _normalize_machine_guid(machine_guid) or "no-guid"
    return hashlib.sha256(
        f"dc-pc-vip-id-v2|{guid_part}|{install_id}".encode("utf-8")
    ).hexdigest()


def _generate_and_save_credentials(store: QSettings) -> tuple[str, str]:
    machine_guid = _read_windows_machine_guid()
    while True:
        install_id = secrets.token_hex(16)
        device_token = secrets.token_hex(32)
        device_id_hash = _compute_device_id_hash(machine_guid, install_id)
        if device_id_hash != device_token:
            break

    record = json.dumps(
        {
            "v": 2,
            "installId": install_id,
            "deviceToken": device_token,
        },
        separators=(",", ":"),
    )
    store.setValue(
        _CREDENTIALS_SETTINGS_KEY,
        dpapi_protect_text(record, purpose="credentials"),
    )
    _sync_settings(store)
    return device_id_hash, device_token


def rotate_device_credentials(
    settings_store: QSettings | None = None,
) -> tuple[str, str]:
    """Rotate random per-install (install_id, device_token) protected via DPAPI."""

    store = settings_store if settings_store is not None else QSettings("ChessAI", "DesktopAnalyzer")
    return _generate_and_save_credentials(store)


def get_or_create_device_credentials(
    settings_store: QSettings | None = None,
) -> tuple[str, str]:
    """Load or create high-entropy DPAPI-protected (deviceIdHash, deviceToken) 64-hex pair."""

    store = settings_store if settings_store is not None else QSettings("ChessAI", "DesktopAnalyzer")
    raw_stored = str(store.value(_CREDENTIALS_SETTINGS_KEY, "") or "").strip()
    if raw_stored:
        try:
            decrypted = dpapi_unprotect_text(raw_stored, purpose="credentials")
            parsed = json.loads(decrypted)
            if isinstance(parsed, dict):
                install_id = str(parsed.get("installId") or "").strip().lower()
                device_token = str(parsed.get("deviceToken") or "").strip().lower()
                if _HEX32_RE.fullmatch(install_id) and _HEX64_RE.fullmatch(device_token):
                    machine_guid = _read_windows_machine_guid()
                    device_id_hash = _compute_device_id_hash(machine_guid, install_id)
                    if _HEX64_RE.fullmatch(device_id_hash) and device_id_hash != device_token:
                        return device_id_hash, device_token
        except (ValueError, TypeError, OSError):
            pass

    return _generate_and_save_credentials(store)


@dataclass(frozen=True, slots=True)
class VipBankInfo:
    bank_id: str = ""
    bank_name: str = ""
    account_no: str = ""
    account_name: str = ""
    transfer_content: str = ""
    qr_url: str = ""
    amount_vnd: int = 0

    @classmethod
    def from_dict(cls, raw: Any, *, default_code: str = "", default_amount: int = 0) -> VipBankInfo:
        if not isinstance(raw, dict):
            return cls(transfer_content=default_code, amount_vnd=default_amount)
        return cls(
            bank_id=str(raw.get("bankId") or raw.get("bank_id") or "").strip(),
            bank_name=str(raw.get("bankName") or raw.get("bank_name") or raw.get("bankId") or "").strip(),
            account_no=str(raw.get("accountNo") or raw.get("account_no") or "").strip(),
            account_name=str(raw.get("accountName") or raw.get("account_name") or "").strip(),
            transfer_content=str(
                raw.get("transferContent")
                or raw.get("transfer_content")
                or default_code
            ).strip(),
            qr_url=str(raw.get("qrUrl") or raw.get("qr_url") or "").strip(),
            amount_vnd=_safe_int(
                raw.get("amountVnd") if raw.get("amountVnd") is not None else raw.get("amount_vnd"),
                default_amount,
            )
            or default_amount,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bankId": self.bank_id,
            "bankName": self.bank_name,
            "accountNo": self.account_no,
            "accountName": self.account_name,
            "transferContent": self.transfer_content,
            "qrUrl": self.qr_url,
            "amountVnd": self.amount_vnd,
        }


BankTransferInfo = VipBankInfo


@dataclass(slots=True)
class VipLeaseState:
    device_id_hash: str = ""
    lease_version: str = SUPPORTED_LEASE_VERSION
    pay_code: str = ""
    recovery_code: str = ""
    price_vnd: int = 10_000
    vip_until_ms: int = 0
    bank: VipBankInfo = field(default_factory=lambda: VipBankInfo(amount_vnd=10_000))
    qr_png_bytes: bytes = b""

    live_pay_code: str = ""
    live_recovery_code: str = ""
    live_price_vnd: int = 50_000
    live_vip_until_ms: int = 0
    live_bank: VipBankInfo = field(default_factory=lambda: VipBankInfo(amount_vnd=50_000))
    live_qr_png_bytes: bytes = b""

    server_now_ms: int = 0
    lease_exp_ms: int = 0
    lease_sig_der_b64: str = ""
    signature_valid: bool = False
    clock_rolled_back: bool = False


def format_remaining_vip(remaining_ms: int) -> str:
    if remaining_ms <= 0:
        return "Hết hạn"
    total_minutes = max(1, remaining_ms // 60_000)
    days = total_minutes // (60 * 24)
    hours = (total_minutes % (60 * 24)) // 60
    if days >= 1:
        return f"Còn {days} ngày {hours} giờ" if hours > 0 else f"Còn {days} ngày"
    if hours >= 1:
        mins = total_minutes % 60
        return f"Còn {hours} giờ {mins} phút"
    return f"Còn {total_minutes} phút"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP 3xx redirects to prevent SSRF / MITM downgrade."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"HTTP redirect blocked ({code})", headers, fp
        )

    def http_error_301(self, req, fp, code, msg, hdrs):
        raise urllib.error.HTTPError(
            req.full_url, code, f"HTTP redirect blocked ({code})", hdrs, fp
        )

    http_error_302 = http_error_301
    http_error_303 = http_error_301
    http_error_307 = http_error_301
    http_error_308 = http_error_301


def _build_vip_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoRedirectHandler())


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise RuntimeError("Chỉ chấp nhận kết nối HTTPS an toàn tới máy chủ VIP.")
    if any(ch in url for ch in ("\r", "\n", " ", "\t")):
        raise RuntimeError("URL máy chủ VIP không hợp lệ.")


def _read_bounded_response(resp: Any, max_bytes: int) -> bytes:
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise RuntimeError(
            f"Phản hồi máy chủ VIP vượt quá giới hạn an toàn ({max_bytes} bytes)."
        )
    return data


def _validate_qr_image_bytes(data: bytes) -> bool:
    if not isinstance(data, (bytes, bytearray)):
        return False
    raw = bytes(data)
    if len(raw) == 0 or len(raw) > MAX_QR_IMAGE_BYTES:
        return False
    is_png = raw.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = raw.startswith(b"\xff\xd8\xff")
    if not (is_png or is_jpeg):
        return False
    img = QImage.fromData(raw)
    if img.isNull():
        return False
    w, h = img.width(), img.height()
    return 64 <= w <= 2048 and 64 <= h <= 2048


class _VipHttpError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        error_code: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class PcVipManager:
    """Thread-safe SePay Dual-Tier VIP client & offline ECDSA v2 lease verifier."""

    def __init__(
        self,
        *,
        settings_store: QSettings | None = None,
        base_url: str = VIP_API_BASE_URL,
        timeout_sec: float = 8.0,
    ) -> None:
        self._store = (
            settings_store
            if settings_store is not None
            else QSettings("ChessAI", "DesktopAnalyzer")
        )
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec
        self._opener = _build_vip_opener()
        self._lock = threading.RLock()
        self._device_id_hash, self._device_token = get_or_create_device_credentials(
            self._store
        )
        self._synced_server_ms = 0
        self._synced_uptime_ms = 0
        self._synced_boot_session_id = ""
        self._max_seen_wall_ms = 0
        self._last_persisted_watermark_ms = 0
        self._cache_tampered = False
        self._state = VipLeaseState(device_id_hash=self._device_id_hash)
        self._load_cached_lease()

    @property
    def device_id_hash(self) -> str:
        return self._device_id_hash

    @property
    def device_token(self) -> str:
        return self._device_token

    def state_snapshot(self) -> VipLeaseState:
        with self._lock:
            if self._state.signature_valid or self._cache_tampered:
                _, rolled_back = self._effective_now_ms_locked()
                self._state.clock_rolled_back = rolled_back
            return VipLeaseState(
                device_id_hash=self._state.device_id_hash,
                lease_version=self._state.lease_version,
                pay_code=self._state.pay_code,
                recovery_code=self._state.recovery_code,
                price_vnd=self._state.price_vnd,
                vip_until_ms=self._state.vip_until_ms,
                bank=self._state.bank,
                qr_png_bytes=self._state.qr_png_bytes,
                live_pay_code=self._state.live_pay_code,
                live_recovery_code=self._state.live_recovery_code,
                live_price_vnd=self._state.live_price_vnd,
                live_vip_until_ms=self._state.live_vip_until_ms,
                live_bank=self._state.live_bank,
                live_qr_png_bytes=self._state.live_qr_png_bytes,
                server_now_ms=self._state.server_now_ms,
                lease_exp_ms=self._state.lease_exp_ms,
                lease_sig_der_b64=self._state.lease_sig_der_b64,
                signature_valid=self._state.signature_valid,
                clock_rolled_back=self._state.clock_rolled_back,
            )

    def _persist_watermark_only_locked(self) -> None:
        if self._max_seen_wall_ms <= 0:
            self._max_seen_wall_ms = max(1, int(time.time() * 1000))
        wm_json = json.dumps(
            {"v": 2, "maxSeenWallMs": int(self._max_seen_wall_ms)},
            separators=(",", ":"),
        )
        self._store.setValue(
            _WATERMARK_SETTINGS_KEY,
            dpapi_protect_text(wm_json, purpose="watermark"),
        )

    def _maybe_persist_watermark_locked(self, effective_now_ms: int) -> None:
        if self._cache_tampered or not self._state.signature_valid:
            return
        candidate = max(self._max_seen_wall_ms, effective_now_ms)
        if candidate - self._last_persisted_watermark_ms >= WATERMARK_PERSIST_INTERVAL_MS:
            self._persist_cached_lease_locked()

    def _effective_now_ms_locked(self) -> tuple[int, bool]:
        """Return (effective_now_ms, clock_rolled_back)."""

        wall_now_ms = int(time.time() * 1000)
        if self._cache_tampered:
            self._max_seen_wall_ms = max(self._max_seen_wall_ms, wall_now_ms)
            return self._max_seen_wall_ms, True

        cur_uptime_ms = _system_uptime_ms()
        cur_boot_id = _get_or_create_boot_session_id()
        server_now_ms = self._state.server_now_ms

        has_monotonic_sync = (
            self._synced_server_ms > 0
            and bool(self._synced_boot_session_id)
            and cur_boot_id == self._synced_boot_session_id
            and cur_uptime_ms >= self._synced_uptime_ms
        )

        if has_monotonic_sync:
            elapsed = cur_uptime_ms - self._synced_uptime_ms
            effective_now_ms = self._synced_server_ms + elapsed
            self._max_seen_wall_ms = max(
                self._max_seen_wall_ms,
                wall_now_ms,
                server_now_ms,
                effective_now_ms,
            )
            rolled_back = (
                server_now_ms > 0
                and effective_now_ms + CLOCK_ROLLBACK_TOLERANCE_MS < server_now_ms
            )
            if not rolled_back:
                self._maybe_persist_watermark_locked(effective_now_ms)
            return effective_now_ms, rolled_back

        raw_effective_ms = wall_now_ms
        rolled_back = (
            (
                self._max_seen_wall_ms > 0
                and wall_now_ms + CLOCK_ROLLBACK_TOLERANCE_MS < self._max_seen_wall_ms
            )
            or (
                server_now_ms > 0
                and raw_effective_ms + CLOCK_ROLLBACK_TOLERANCE_MS < server_now_ms
            )
        )
        effective_now_ms = max(raw_effective_ms, self._max_seen_wall_ms, server_now_ms)
        self._max_seen_wall_ms = max(
            self._max_seen_wall_ms,
            wall_now_ms,
            server_now_ms,
            effective_now_ms,
        )
        if rolled_back:
            return effective_now_ms, True

        self._maybe_persist_watermark_locked(effective_now_ms)
        return effective_now_ms, False

    def remaining_ms(self, tier: VipTier) -> int:
        with self._lock:
            st = self._state
            now_ms, rolled_back = self._effective_now_ms_locked()
            st.clock_rolled_back = rolled_back
            if not st.signature_valid or rolled_back:
                return 0
            until_ms = st.live_vip_until_ms if tier == "live" else st.vip_until_ms
            if until_ms <= now_ms:
                return 0
            if st.lease_exp_ms > 0 and st.lease_exp_ms <= now_ms:
                return 0
            return until_ms - now_ms

    def is_tier_active(self, tier: VipTier) -> bool:
        return self.remaining_ms(tier) > 0

    def shutdown(self) -> None:
        with self._lock:
            if self._cache_tampered:
                return
            if self._state.signature_valid:
                self._effective_now_ms_locked()
                self._persist_cached_lease_locked()
            elif self._max_seen_wall_ms > 0:
                self._persist_watermark_only_locked()
                _sync_settings(self._store)

    def _mark_cache_tampered_locked(self) -> None:
        self._cache_tampered = True
        self._synced_server_ms = 0
        self._synced_uptime_ms = 0
        self._synced_boot_session_id = ""
        self._state = VipLeaseState(
            device_id_hash=self._device_id_hash,
            signature_valid=False,
            clock_rolled_back=True,
        )

    def _load_cached_lease(self) -> None:
        raw_wm = str(self._store.value(_WATERMARK_SETTINGS_KEY, "") or "").strip()
        raw_blob = str(self._store.value(_LEASE_CACHE_SETTINGS_KEY, "") or "").strip()

        if raw_blob and not raw_wm:
            with self._lock:
                self._mark_cache_tampered_locked()
            return

        if raw_wm:
            try:
                wm_obj = json.loads(dpapi_unprotect_text(raw_wm, purpose="watermark"))
                if not isinstance(wm_obj, dict):
                    raise ValueError("Watermark root is not dict")
                wm_val = wm_obj.get("maxSeenWallMs")
                if (
                    not isinstance(wm_val, int)
                    or isinstance(wm_val, bool)
                    or wm_val <= 0
                ):
                    raise ValueError("Watermark maxSeenWallMs must be a positive int")
                self._max_seen_wall_ms = wm_val
            except (ValueError, TypeError, OSError):
                with self._lock:
                    self._mark_cache_tampered_locked()
                return

        if not raw_blob:
            return

        try:
            decrypted_json = dpapi_unprotect_text(raw_blob, purpose="lease_cache")
            payload = json.loads(decrypted_json)
            if not isinstance(payload, dict):
                raise ValueError("Lease cache payload is not a JSON object")
        except (ValueError, TypeError, OSError):
            with self._lock:
                self._mark_cache_tampered_locked()
            return

        with self._lock:
            cached_max_wall = max(0, _safe_int(payload.get("maxSeenWallMs"), 0))
            self._max_seen_wall_ms = max(self._max_seen_wall_ms, cached_max_wall)
            self._apply_server_payload_locked(payload, from_cache=True)
            if self._state.signature_valid:
                cached_srv = _safe_int(payload.get("syncedServerMs"), 0)
                cached_up = _safe_int(payload.get("syncedUptimeMs"), 0)
                cached_boot = str(payload.get("syncedBootSessionId") or "").strip().lower()
                if (
                    cached_srv > 0
                    and cached_srv == self._state.server_now_ms
                    and cached_up > 0
                    and _HEX32_RE.fullmatch(cached_boot)
                ):
                    self._synced_server_ms = cached_srv
                    self._synced_uptime_ms = cached_up
                    self._synced_boot_session_id = cached_boot
                self._max_seen_wall_ms = max(
                    self._max_seen_wall_ms, self._state.server_now_ms
                )
                self._last_persisted_watermark_ms = self._max_seen_wall_ms
                _, rolled_back = self._effective_now_ms_locked()
                self._state.clock_rolled_back = rolled_back
            else:
                self._mark_cache_tampered_locked()

    def _persist_cached_lease_locked(self) -> None:
        st = self._state
        if not st.signature_valid:
            return
        cache_obj = {
            "deviceIdHash": st.device_id_hash,
            "leaseVersion": st.lease_version,
            "payCode": st.pay_code,
            "recoveryCode": st.recovery_code,
            "priceVnd": st.price_vnd,
            "vipUntilMs": st.vip_until_ms,
            "bank": st.bank.to_dict(),
            "livePayCode": st.live_pay_code,
            "liveRecoveryCode": st.live_recovery_code,
            "livePriceVnd": st.live_price_vnd,
            "liveVipUntilMs": st.live_vip_until_ms,
            "liveBank": st.live_bank.to_dict(),
            "serverNowMs": st.server_now_ms,
            "leaseExpMs": st.lease_exp_ms,
            "leaseSigDerB64": st.lease_sig_der_b64,
            "maxSeenWallMs": self._max_seen_wall_ms,
            "syncedServerMs": self._synced_server_ms,
            "syncedUptimeMs": self._synced_uptime_ms,
            "syncedBootSessionId": self._synced_boot_session_id,
        }
        raw_json = json.dumps(cache_obj, separators=(",", ":"))
        self._store.setValue(
            _LEASE_CACHE_SETTINGS_KEY,
            dpapi_protect_text(raw_json, purpose="lease_cache"),
        )
        self._persist_watermark_only_locked()
        self._last_persisted_watermark_ms = self._max_seen_wall_ms
        _sync_settings(self._store)

    def _apply_server_payload_locked(
        self,
        data: dict[str, Any],
        *,
        from_cache: bool = False,
    ) -> VipLeaseState:
        lease_box = data.get("lease") if isinstance(data.get("lease"), dict) else {}
        tiers_box = data.get("tiers") if isinstance(data.get("tiers"), dict) else {}
        video_tier = tiers_box.get("video") if isinstance(tiers_box.get("video"), dict) else {}
        live_tier = tiers_box.get("live") if isinstance(tiers_box.get("live"), dict) else {}

        def pick(*keys_and_dicts: tuple[dict[str, Any], str], default: Any = None) -> Any:
            for box, k in keys_and_dicts:
                if isinstance(box, dict) and box.get(k) is not None:
                    return box[k]
            return default

        resp_dev_id = str(
            pick((data, "deviceIdHash"), (lease_box, "deviceIdHash"), default=self._device_id_hash)
        ).strip()
        lease_version = str(
            pick(
                (data, "leaseVersion"),
                (lease_box, "leaseVersion"),
                default=SUPPORTED_LEASE_VERSION,
            )
        ).strip()

        if resp_dev_id != self._device_id_hash or lease_version != SUPPORTED_LEASE_VERSION:
            if not from_cache:
                raise RuntimeError("Chữ ký máy chủ VIP không hợp lệ")
            return self._state

        pay_code = str(
            pick((data, "payCode"), (video_tier, "payCode"), default=self._state.pay_code)
        ).strip()
        recovery_code = str(
            pick(
                (data, "recoveryCode"),
                (video_tier, "recoveryCode"),
                default=self._state.recovery_code,
            )
        ).strip()
        price_vnd = (
            _safe_int(
                pick((data, "priceVnd"), (video_tier, "priceVnd"), default=10_000),
                10_000,
            )
            or 10_000
        )
        vip_until_ms = _safe_int(
            pick(
                (data, "vipUntilMs"),
                (lease_box, "vipUntilMs"),
                (video_tier, "vipUntilMs"),
                default=0,
            ),
            0,
        )

        live_pay_code = str(
            pick((data, "livePayCode"), (live_tier, "payCode"), default=self._state.live_pay_code)
        ).strip()
        live_recovery_code = str(
            pick(
                (data, "liveRecoveryCode"),
                (live_tier, "recoveryCode"),
                default=self._state.live_recovery_code,
            )
        ).strip()
        live_price_vnd = (
            _safe_int(
                pick((data, "livePriceVnd"), (live_tier, "priceVnd"), default=50_000),
                50_000,
            )
            or 50_000
        )
        live_vip_until_ms = _safe_int(
            pick(
                (data, "liveVipUntilMs"),
                (lease_box, "liveVipUntilMs"),
                (live_tier, "vipUntilMs"),
                default=0,
            ),
            0,
        )

        server_now_ms = _safe_int(
            pick((data, "serverNowMs"), (lease_box, "serverNowMs"), default=0),
            0,
        )
        lease_exp_ms = _safe_int(
            pick((data, "leaseExpMs"), (lease_box, "leaseExpMs"), default=0),
            0,
        )
        lease_sig = str(
            pick((data, "leaseSigDerB64"), (lease_box, "leaseSigDerB64"), default="")
        ).strip()

        canonical_msg = build_canonical_lease_message(
            lease_version=lease_version,
            device_id_hash=self._device_id_hash,
            pay_code=pay_code,
            vip_until_ms=vip_until_ms,
            live_pay_code=live_pay_code,
            live_vip_until_ms=live_vip_until_ms,
            server_now_ms=server_now_ms,
            lease_exp_ms=lease_exp_ms,
        )
        sig_ok = verify_ecdsa_p256_sha256(canonical_msg, lease_sig)
        if not sig_ok:
            if not from_cache:
                raise RuntimeError("Chữ ký máy chủ VIP không hợp lệ")
            return self._state

        # Anti-replay: reject stale online payloads older than our previously synced server clock
        if (
            not from_cache
            and self._synced_server_ms > 0
            and server_now_ms > 0
            and server_now_ms + SERVER_REPLAY_TOLERANCE_MS < self._synced_server_ms
        ):
            return self._state

        raw_bank = pick((data, "bank"), (data, "bankInfo"), (video_tier, "bank"), default=None)
        bank = (
            VipBankInfo.from_dict(raw_bank, default_code=pay_code, default_amount=price_vnd)
            if raw_bank is not None
            else self._state.bank
        )
        raw_live_bank = pick(
            (data, "liveBank"), (data, "liveBankInfo"), (live_tier, "bank"), default=None
        )
        live_bank = (
            VipBankInfo.from_dict(
                raw_live_bank, default_code=live_pay_code, default_amount=live_price_vnd
            )
            if raw_live_bank is not None
            else self._state.live_bank
        )

        qr_bytes = self._state.qr_png_bytes
        raw_qr_b64 = str(data.get("qrPngBase64") or "").strip()
        if raw_qr_b64:
            if "," in raw_qr_b64 and raw_qr_b64.startswith("data:"):
                raw_qr_b64 = raw_qr_b64.split(",", 1)[1]
            try:
                candidate_qr = base64.b64decode(raw_qr_b64, validate=True)
                if _validate_qr_image_bytes(candidate_qr):
                    qr_bytes = candidate_qr
            except (ValueError, TypeError):
                pass

        live_qr_bytes = self._state.live_qr_png_bytes
        raw_live_qr_b64 = str(data.get("liveQrPngBase64") or "").strip()
        if raw_live_qr_b64:
            if "," in raw_live_qr_b64 and raw_live_qr_b64.startswith("data:"):
                raw_live_qr_b64 = raw_live_qr_b64.split(",", 1)[1]
            try:
                candidate_live_qr = base64.b64decode(raw_live_qr_b64, validate=True)
                if _validate_qr_image_bytes(candidate_live_qr):
                    live_qr_bytes = candidate_live_qr
            except (ValueError, TypeError):
                pass

        if not from_cache:
            self._cache_tampered = False
            if server_now_ms > 0:
                wall_now = int(time.time() * 1000)
                self._synced_server_ms = server_now_ms
                self._synced_uptime_ms = _system_uptime_ms()
                self._synced_boot_session_id = _get_or_create_boot_session_id()
                self._max_seen_wall_ms = max(
                    self._max_seen_wall_ms, wall_now, server_now_ms
                )

        self._state = VipLeaseState(
            device_id_hash=self._device_id_hash,
            lease_version=lease_version,
            pay_code=pay_code,
            recovery_code=recovery_code,
            price_vnd=price_vnd,
            vip_until_ms=vip_until_ms,
            bank=bank,
            qr_png_bytes=qr_bytes,
            live_pay_code=live_pay_code,
            live_recovery_code=live_recovery_code,
            live_price_vnd=live_price_vnd,
            live_vip_until_ms=live_vip_until_ms,
            live_bank=live_bank,
            live_qr_png_bytes=live_qr_bytes,
            server_now_ms=server_now_ms,
            lease_exp_ms=lease_exp_ms,
            lease_sig_der_b64=lease_sig,
            signature_valid=True,
            clock_rolled_back=False,
        )
        _, rolled_back = self._effective_now_ms_locked()
        self._state.clock_rolled_back = rolled_back
        if not from_cache:
            self._persist_cached_lease_locked()
        return self._state

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        _validate_https_url(url)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            },
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self._timeout_sec) as resp:
                raw_bytes = _read_bounded_response(resp, MAX_JSON_RESPONSE_BYTES)
                raw = raw_bytes.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                try:
                    exc.close()
                except Exception:
                    pass
                raise _VipHttpError(
                    f"Chặn chuyển hướng HTTP không an toàn (HTTP {exc.code})",
                    status_code=exc.code,
                    error_code="HTTP_REDIRECT_BLOCKED",
                ) from exc
            detail = ""
            err_code = ""
            try:
                err_raw = exc.read(MAX_ERROR_BODY_BYTES).decode("utf-8", errors="replace")
                err_json = json.loads(err_raw)
                if isinstance(err_json, dict):
                    err_code = str(
                        err_json.get("code") or err_json.get("error") or ""
                    ).strip()
                    detail = str(
                        err_json.get("error")
                        or err_json.get("message")
                        or err_json.get("code")
                        or ""
                    ).strip()
            except Exception:
                pass
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            raise _VipHttpError(
                detail or f"Lỗi máy chủ thanh toán (HTTP {exc.code})",
                status_code=exc.code,
                error_code=err_code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                "Không thể kết nối máy chủ xác thực VIP. Kiểm tra mạng Internet."
            ) from exc

        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise RuntimeError("Phản hồi máy chủ VIP không hợp lệ.") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Dữ liệu phản hồi VIP không đúng định dạng.")
        if parsed.get("ok") is False:
            err_code = str(parsed.get("code") or parsed.get("error") or "").strip()
            msg = str(
                parsed.get("error") or parsed.get("message") or "Yêu cầu VIP thất bại."
            )
            status_hint = 403 if "DEVICE_TOKEN_MISMATCH" in err_code.upper() else 0
            raise _VipHttpError(msg, status_code=status_hint, error_code=err_code)
        return parsed

    @staticmethod
    def _is_token_mismatch_403(exc: BaseException) -> bool:
        return (
            isinstance(exc, _VipHttpError)
            and exc.status_code == 403
            and exc.error_code.strip().upper() == "DEVICE_TOKEN_MISMATCH"
        )

    def _rotate_credentials_for_403_locked(self) -> None:
        new_id, new_token = rotate_device_credentials(self._store)
        self._device_id_hash = new_id
        self._device_token = new_token
        self._state = VipLeaseState(
            device_id_hash=new_id,
            clock_rolled_back=self._state.clock_rolled_back,
        )

    def sync_init(
        self,
        *,
        include_qr: bool = True,
        qr_tier: VipTier = "video",
    ) -> VipLeaseState:
        with self._lock:
            dev_id = self._device_id_hash
            dev_tok = self._device_token

        try:
            data = self._post_json(
                "/api/ext/apk-vip/init",
                {
                    "deviceIdHash": dev_id,
                    "deviceToken": dev_tok,
                    "includeQr": bool(include_qr),
                    "qrTier": qr_tier,
                },
            )
        except RuntimeError as exc:
            if not self._is_token_mismatch_403(exc):
                raise
            with self._lock:
                st = self._state
                is_blank_install = (
                    st.vip_until_ms <= 0
                    and st.live_vip_until_ms <= 0
                    and not st.recovery_code
                    and not st.live_recovery_code
                    and not st.pay_code
                    and not st.live_pay_code
                )
                if not is_blank_install:
                    raise
                if self._device_id_hash == dev_id:
                    self._rotate_credentials_for_403_locked()
                dev_id = self._device_id_hash
                dev_tok = self._device_token
            data = self._post_json(
                "/api/ext/apk-vip/init",
                {
                    "deviceIdHash": dev_id,
                    "deviceToken": dev_tok,
                    "includeQr": bool(include_qr),
                    "qrTier": qr_tier,
                },
            )

        with self._lock:
            self._apply_server_payload_locked(data, from_cache=False)
            st = self._state
            need_qr_code = st.live_pay_code if qr_tier == "live" else st.pay_code
            has_qr = bool(st.live_qr_png_bytes if qr_tier == "live" else st.qr_png_bytes)

        if include_qr and need_qr_code and not has_qr:
            fetched = self.fetch_qr_png(need_qr_code)
            if fetched:
                with self._lock:
                    if qr_tier == "live":
                        self._state.live_qr_png_bytes = fetched
                    else:
                        self._state.qr_png_bytes = fetched
        return self.state_snapshot()

    def fetch_qr_png(self, pay_code: str) -> bytes:
        code = (pay_code or "").strip()
        if not PAY_CODE_RE.fullmatch(code):
            return b""
        url = f"{self._base_url}/api/ext/apk-vip/qr.png?code={code}"
        _validate_https_url(url)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        try:
            with self._opener.open(req, timeout=self._timeout_sec) as resp:
                data = _read_bounded_response(resp, MAX_QR_IMAGE_BYTES)
                return data if _validate_qr_image_bytes(data) else b""
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:
                pass
            if exc.code in (301, 302, 303, 307, 308):
                raise RuntimeError(
                    f"Chặn chuyển hướng HTTP không an toàn (HTTP {exc.code})"
                ) from exc
            return b""
        except (urllib.error.URLError, TimeoutError, OSError):
            return b""

    def recover_vip(self, recovery_code: str) -> VipLeaseState:
        cleaned = normalize_recovery_code(recovery_code)
        if not cleaned or not RECOVERY_CODE_RE.fullmatch(cleaned):
            raise ValueError(
                "Mã khôi phục VIP không hợp lệ (VD: DCV-482915-ABCD2345)."
            )
        with self._lock:
            dev_id = self._device_id_hash
            dev_tok = self._device_token
        data = self._post_json(
            "/api/ext/apk-vip/recover",
            {
                "deviceIdHash": dev_id,
                "deviceToken": dev_tok,
                "recoveryCode": cleaned,
            },
        )
        with self._lock:
            self._apply_server_payload_locked(data, from_cache=False)
        return self.state_snapshot()

    recover_code = recover_vip
