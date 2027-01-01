from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import mss
import numpy as np

from app.desktop.fair_play import WindowsBrowserInspector
from app.desktop.stealth_live import is_windows_stealth_supported
from app.desktop.worker import DesktopAnalyzerWorker, ScreenRegion


AUDIO_SAMPLE_RATE = 44100
VIDEO_FPS = 24
_DWM_STEALTH_FLUSH_DELAY_S = 0.050
_MIN_VALID_MP4_BYTES = 64
_INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_RPC_E_CHANGED_MODE = 0x80010106
_CLEAN_SHIELD_ERROR = (
    "Windows < 19041 không thể tách lớp cửa sổ nền sạch (PrintWindow thất bại) "
    "— hủy chụp để không lộ giao diện."
)


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def parse(cls, text: str) -> _GUID:
        guid = cls()
        if sys.platform != "win32":
            raise RuntimeError("GUID parsing via ole32 is only available on Windows.")
        hr = int(_ole32.CLSIDFromString(text, ctypes.byref(guid)))
        _check_wmf_hr(hr, f"CLSIDFromString({text})")
        return guid


_MF_GUID = _GUID


def _check_wmf_hr(hr: int, label: str = "WMF") -> None:
    code = int(hr)
    if code != 0:
        raise RuntimeError(f"WMF call failed: 0x{code & 0xFFFFFFFF:08X} ({label})")


if sys.platform == "win32":
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    _ole32 = ctypes.WinDLL("ole32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32 = ctypes.WinDLL("user32", use_last_error=True)

    _shell32.SHGetKnownFolderPath.argtypes = [
        ctypes.POINTER(_GUID),
        wintypes.DWORD,
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _shell32.SHGetKnownFolderPath.restype = ctypes.c_long

    _ole32.CLSIDFromString.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(_GUID)]
    _ole32.CLSIDFromString.restype = ctypes.c_long
    _ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    _ole32.CoTaskMemFree.restype = None
    _ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _ole32.CoInitializeEx.restype = ctypes.c_long
    _ole32.CoUninitialize.argtypes = []
    _ole32.CoUninitialize.restype = None

    _kernel32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetFileAttributesW.restype = wintypes.DWORD

    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL


def _synth_wood_pcm(tones: list[tuple[float, float, float]]) -> np.ndarray:
    """Synthesize warm 44.1 kHz int32 PCM wooden chess piece impact sound."""

    segments: list[np.ndarray] = []
    for freq, duration_s, gain in tones:
        count = max(1, int(AUDIO_SAMPLE_RATE * duration_s))
        t = np.arange(count, dtype=np.float32) / float(AUDIO_SAMPLE_RATE)
        env = np.exp(-t * (18.0 / max(0.03, duration_s)))
        wave = (
            0.76 * np.sin(2.0 * math.pi * freq * t)
            + 0.24 * np.sin(4.0 * math.pi * freq * t)
        )
        samples = np.round(32767.0 * gain * env * wave).astype(np.int32)
        segments.append(samples)
    if not segments:
        return np.zeros(0, dtype=np.int32)
    return np.concatenate(segments)


_WOOD_PCM_BANK: dict[str, np.ndarray] = {
    "move": _synth_wood_pcm([(210.0, 0.055, 0.38)]),
    "capture": _synth_wood_pcm([(320.0, 0.045, 0.50), (150.0, 0.055, 0.34)]),
    "castle": _synth_wood_pcm([(220.0, 0.045, 0.36), (260.0, 0.055, 0.36)]),
    "check": _synth_wood_pcm([(520.0, 0.075, 0.44), (660.0, 0.090, 0.40)]),
    "game_end": _synth_wood_pcm(
        [(440.0, 0.090, 0.36), (554.37, 0.090, 0.36), (659.25, 0.160, 0.40)]
    ),
}


def _is_unc_path(raw_path: str | Path) -> bool:
    text = str(raw_path).strip()
    return text.startswith("\\\\") or text.startswith("//")


def _is_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    if sys.platform == "win32":
        attrs = int(_kernel32.GetFileAttributesW(str(path)))
        if (
            attrs != _INVALID_FILE_ATTRIBUTES
            and (attrs & _FILE_ATTRIBUTE_REPARSE_POINT) != 0
        ):
            return True
    return False


def _ensure_safe_output_dir(directory: Path) -> Path:
    """Ensure output directory is local and not a symlink or NTFS reparse point."""

    if _is_unc_path(directory):
        raise RuntimeError(f"Từ chối đường dẫn mạng UNC để tránh treo giao diện: {directory}")
    if _is_reparse_point(directory):
        raise RuntimeError(
            f"Từ chối thư mục đầu ra là symlink hoặc reparse point: {directory}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    if _is_reparse_point(directory):
        raise RuntimeError(
            f"Từ chối thư mục đầu ra là symlink hoặc reparse point: {directory}"
        )
    return directory


def resolve_downloads_dir() -> Path:
    """Resolve the user's Windows Downloads folder safely without UNC hangs or leaks."""

    if sys.platform == "win32":
        out_ptr = ctypes.c_void_p()
        raw_path = ""
        try:
            # FOLDERID_Downloads = {374DE290-123F-4565-9164-39C4925E467B}
            fid = _GUID.parse("{374DE290-123F-4565-9164-39C4925E467B}")
            hr = int(
                _shell32.SHGetKnownFolderPath(
                    ctypes.byref(fid), 0, None, ctypes.byref(out_ptr)
                )
            )
            if hr == 0 and out_ptr.value:
                raw_path = ctypes.wstring_at(out_ptr.value)
        except Exception:
            raw_path = ""
        finally:
            if out_ptr.value:
                _ole32.CoTaskMemFree(out_ptr.value)
                out_ptr.value = None

        if raw_path and not _is_unc_path(raw_path):
            try:
                return _ensure_safe_output_dir(Path(raw_path))
            except Exception:
                pass

    candidates: list[Path] = []
    try:
        home = Path.home()
        if not _is_unc_path(home):
            candidates.append(home / "Downloads")
    except Exception:
        pass

    userprofile = os.environ.get("USERPROFILE", "").strip()
    if userprofile and not _is_unc_path(userprofile):
        up_downloads = Path(userprofile) / "Downloads"
        if up_downloads not in candidates:
            candidates.append(up_downloads)

    temp_dir = Path(tempfile.gettempdir())
    if not _is_unc_path(temp_dir):
        candidates.append(temp_dir)

    for folder in candidates:
        try:
            return _ensure_safe_output_dir(folder)
        except Exception:
            continue
    raise RuntimeError("Không thể xác định thư mục lưu trữ cục bộ an toàn.")


def resolve_screenshots_dir() -> Path:
    return resolve_downloads_dir()


def resolve_captures_dir() -> Path:
    return resolve_downloads_dir()


def build_neutral_media_path(
    folder: Path, prefix: str, ext: str, *, now: datetime | None = None
) -> Path:
    """Create a 0%-brand-trace neutral file path like Screenshot_20261231_214500.png."""

    if _is_unc_path(folder) or _is_reparse_point(folder):
        raise RuntimeError(f"Thư mục đầu ra không an toàn: {folder}")
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    ext_clean = ext if ext.startswith(".") else f".{ext}"
    candidate = folder / f"{prefix}_{stamp}{ext_clean}"
    counter = 1
    while os.path.lexists(candidate) or _is_reparse_point(candidate):
        candidate = folder / f"{prefix}_{stamp}_{counter}{ext_clean}"
        counter += 1
    return candidate


def reserve_neutral_media_path(
    folder: Path, prefix: str, ext: str, *, now: datetime | None = None
) -> tuple[int, Path]:
    """Atomically reserve a neutral output file via O_CREAT | O_EXCL (anti-TOCTOU/symlink)."""

    safe_folder = _ensure_safe_output_dir(folder)
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    ext_clean = ext if ext.startswith(".") else f".{ext}"
    open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)

    for counter in range(10_000):
        suffix = "" if counter == 0 else f"_{counter}"
        candidate = safe_folder / f"{prefix}_{stamp}{suffix}{ext_clean}"
        if os.path.lexists(candidate) or _is_reparse_point(candidate):
            continue
        try:
            fd = os.open(str(candidate), open_flags, 0o600)
        except FileExistsError:
            continue
        if _is_reparse_point(candidate):
            os.close(fd)
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"Phát hiện symlink/reparse point tại tệp đích: {candidate}")
        return fd, candidate

    raise RuntimeError("Không thể cấp phát đường dẫn tệp media an toàn.")


def resolve_clean_capture_region(
    capturer: mss.mss,
    tracked_region: ScreenRegion | None,
    inspector: WindowsBrowserInspector | None = None,
) -> ScreenRegion:
    """Resolve clean browser/target window bounds (clamped to monitor) or primary screen."""

    monitors = capturer.monitors[1:] or [capturer.monitors[0]]
    if tracked_region is not None:
        cx = tracked_region.left + tracked_region.width // 2
        cy = tracked_region.top + tracked_region.height // 2
        mon = next(
            (
                m
                for m in monitors
                if m["left"] <= cx < m["left"] + m["width"]
                and m["top"] <= cy < m["top"] + m["height"]
            ),
            monitors[0],
        )
        if sys.platform == "win32":
            insp = inspector or WindowsBrowserInspector()
            target = insp.find_target_window(cx, cy)
            if target is not None:
                hwnd = target[0]
                rect = wintypes.RECT()
                if _user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
                    # Clamp to monitor bounds to strip Win11 invisible -8px shadow border
                    left = max(int(mon["left"]), int(rect.left))
                    top = max(int(mon["top"]), int(rect.top))
                    right = min(int(mon["left"] + mon["width"]), int(rect.right))
                    bottom = min(int(mon["top"] + mon["height"]), int(rect.bottom))
                    if right - left >= 240 and bottom - top >= 240:
                        return ScreenRegion(left, top, right - left, bottom - top)
        return ScreenRegion(
            int(mon["left"]),
            int(mon["top"]),
            int(mon["width"]),
            int(mon["height"]),
        )

    primary = monitors[0]
    return ScreenRegion(
        int(primary["left"]),
        int(primary["top"]),
        int(primary["width"]),
        int(primary["height"]),
    )


def _grab_clean_frame(
    capturer: mss.mss,
    capture_region: ScreenRegion,
    *,
    require_clean_shield: bool = True,
) -> np.ndarray:
    """Capture BGRA frame excluding all DuckChess overlays without unshielded fallback."""

    if sys.platform == "win32" and not is_windows_stealth_supported():
        underlying = DesktopAnalyzerWorker._grab_underlying_window(capture_region)
        if underlying is not None:
            return cv2.cvtColor(underlying, cv2.COLOR_BGR2BGRA)
        if require_clean_shield:
            raise RuntimeError(_CLEAN_SHIELD_ERROR)
    return np.asarray(capturer.grab(capture_region.as_mss()))


def grab_clean_bgr_frame(
    capturer: mss.mss,
    capture_region: ScreenRegion,
    *,
    require_clean_shield: bool = True,
) -> np.ndarray:
    """Capture BGR frame excluding all DuckChess overlays (0x11 or PrintWindow)."""

    if sys.platform == "win32" and not is_windows_stealth_supported():
        underlying = DesktopAnalyzerWorker._grab_underlying_window(capture_region)
        if underlying is not None:
            return underlying
        if require_clean_shield:
            raise RuntimeError(_CLEAN_SHIELD_ERROR)
    bgra = np.asarray(capturer.grab(capture_region.as_mss()))
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def _write_all_fd(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    written = 0
    total = len(view)
    while written < total:
        chunk = os.write(fd, view[written:])
        if chunk <= 0:
            raise OSError("Không thể ghi toàn bộ dữ liệu ra tệp đích.")
        written += chunk


def save_clean_screenshot(
    tracked_region: ScreenRegion | None,
    *,
    output_dir: Path | None = None,
    require_clean_shield: bool = True,
) -> Path:
    """Capture a 100% clean PNG screenshot with zero DuckChess trace in path or bytes."""

    folder = _ensure_safe_output_dir(output_dir or resolve_screenshots_dir())
    fd, out_path = reserve_neutral_media_path(folder, "Screenshot", ".png")
    succeeded = False
    try:
        with mss.mss() as capturer:
            target_region = resolve_clean_capture_region(capturer, tracked_region)
            bgr = grab_clean_bgr_frame(
                capturer,
                target_region,
                require_clean_shield=require_clean_shield,
            )

        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Không thể mã hóa ảnh chụp màn hình PNG.")
        _write_all_fd(fd, encoded.tobytes())
        succeeded = True
        return out_path
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        if not succeeded:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Native Windows Media Foundation H.264 + AAC MP4 Muxer (0 external deps)
# ---------------------------------------------------------------------------

if sys.platform == "win32":

    def _mf_vcall(obj: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any) -> Any:
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[slot])

    def _mf_release(obj: ctypes.c_void_p) -> None:
        if obj and obj.value:
            _mf_vcall(obj, 2, ctypes.c_ulong)(obj)
            obj.value = None


class _WmfH264AacWriter:
    """Hardware/OS-native H.264 + AAC MP4 writer via Windows Media Foundation."""

    def __init__(self, output_path: Path, width: int, height: int, fps: int = VIDEO_FPS) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WMF writer is only supported on Windows.")
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self._sink_writer = ctypes.c_void_p()
        self._video_stream_idx = 0
        self._audio_stream_idx = 1
        self._coinit_need_uninit = False
        self._mf_started = False

        if _is_unc_path(self.output_path) or _is_reparse_point(self.output_path):
            raise RuntimeError(
                f"Đường dẫn đầu ra MP4 không an toàn (UNC/symlink/reparse): {self.output_path}"
            )

        self._mfplat = ctypes.WinDLL("mfplat.dll", use_last_error=True)
        self._mfreadwrite = ctypes.WinDLL("mfreadwrite.dll", use_last_error=True)
        self._configure_wmf_prototypes()

        co_hr = int(_ole32.CoInitializeEx(None, 0))
        if co_hr in (0, 1):  # S_OK or S_FALSE
            self._coinit_need_uninit = True
        elif (co_hr & 0xFFFFFFFF) == _RPC_E_CHANGED_MODE:
            self._coinit_need_uninit = False
        else:
            _check_wmf_hr(co_hr, "CoInitializeEx")

        try:
            hr = int(self._mfplat.MFStartup(0x00020070, 0))
            _check_wmf_hr(hr, "MFStartup")
            self._mf_started = True
            self._init_streams()
        except Exception:
            self.close(abort=True)
            raise

    @property
    def _writer(self) -> ctypes.c_void_p:
        return self._sink_writer

    def _configure_wmf_prototypes(self) -> None:
        self._mfplat.MFStartup.argtypes = [wintypes.ULONG, wintypes.DWORD]
        self._mfplat.MFStartup.restype = ctypes.c_long
        self._mfplat.MFShutdown.argtypes = []
        self._mfplat.MFShutdown.restype = ctypes.c_long
        self._mfplat.MFCreateMediaType.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._mfplat.MFCreateMediaType.restype = ctypes.c_long
        self._mfplat.MFCreateMemoryBuffer.argtypes = [
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._mfplat.MFCreateMemoryBuffer.restype = ctypes.c_long
        self._mfplat.MFCreateSample.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._mfplat.MFCreateSample.restype = ctypes.c_long

        self._mfreadwrite.MFCreateSinkWriterFromURL.argtypes = [
            wintypes.LPCWSTR,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._mfreadwrite.MFCreateSinkWriterFromURL.restype = ctypes.c_long

    @staticmethod
    def _pack64(hi: int, lo: int) -> int:
        return ((int(hi) & 0xFFFFFFFF) << 32) | (int(lo) & 0xFFFFFFFF)

    def _create_media_type(self, out_mt: ctypes.c_void_p) -> None:
        hr = int(self._mfplat.MFCreateMediaType(ctypes.byref(out_mt)))
        _check_wmf_hr(hr, "MFCreateMediaType")
        if not out_mt.value:
            raise RuntimeError("WMF call failed: 0x80004003 (MFCreateMediaType NULL)")

    def _init_streams(self) -> None:
        MF_MT_MAJOR_TYPE = _MF_GUID.parse("{48eba18e-f8c9-4687-bf11-0a74c9f96a8f}")
        MF_MT_SUBTYPE = _MF_GUID.parse("{f7e34c9a-42e8-4714-b74b-cb29d72c35e5}")
        MF_MT_AVG_BITRATE = _MF_GUID.parse("{20332624-fb0d-4d9e-bd0d-cbf6786c102e}")
        MF_MT_INTERLACE_MODE = _MF_GUID.parse("{e2724bb8-e676-4806-b4b2-a8d6efb44ccd}")
        MF_MT_FRAME_SIZE = _MF_GUID.parse("{1652c33d-d6b2-4012-b834-72030849a37d}")
        MF_MT_FRAME_RATE = _MF_GUID.parse("{c459a2e8-3d2c-4e44-b132-fee5156c7bb0}")
        MF_MT_PIXEL_ASPECT_RATIO = _MF_GUID.parse("{c6376a1e-8d0a-4027-be45-6d9a0ad39bb6}")
        MF_MT_AUDIO_NUM_CHANNELS = _MF_GUID.parse("{37e48bf5-645e-4c5b-89de-ada9e29b696a}")
        MF_MT_AUDIO_SAMPLES_PER_SECOND = _MF_GUID.parse("{5faeeae7-0290-4c31-9e8a-c534f68d9dba}")
        MF_MT_AUDIO_BITS_PER_SAMPLE = _MF_GUID.parse("{f2deb57f-40fa-4764-aa33-ed4f2d1ff669}")
        MF_MT_AUDIO_AVG_BYTES_PER_SECOND = _MF_GUID.parse("{1aab75c8-cfef-451c-ab95-ac034b8e1731}")
        MF_MT_AUDIO_BLOCK_ALIGNMENT = _MF_GUID.parse("{322de230-9eeb-43bd-ab7a-ff412251541d}")

        MFMediaType_Video = _MF_GUID.parse("{73646976-0000-0010-8000-00aa00389b71}")
        MFMediaType_Audio = _MF_GUID.parse("{73647561-0000-0010-8000-00aa00389b71}")
        MFVideoFormat_H264 = _MF_GUID.parse("{34363248-0000-0010-8000-00aa00389b71}")
        MFVideoFormat_RGB32 = _MF_GUID.parse("{00000016-0000-0010-8000-00aa00389b71}")
        MFAudioFormat_AAC = _MF_GUID.parse("{00001610-0000-0010-8000-00aa00389b71}")
        MFAudioFormat_PCM = _MF_GUID.parse("{00000001-0000-0010-8000-00aa00389b71}")

        hr = int(
            self._mfreadwrite.MFCreateSinkWriterFromURL(
                str(self.output_path),
                None,
                None,
                ctypes.byref(self._sink_writer),
            )
        )
        _check_wmf_hr(hr, "MFCreateSinkWriterFromURL")
        if not self._sink_writer.value:
            raise RuntimeError(
                "WMF call failed: 0x80004003 (MFCreateSinkWriterFromURL NULL)"
            )

        def set_guid(mt: ctypes.c_void_p, k: _MF_GUID, v: _MF_GUID) -> None:
            call_hr = int(
                _mf_vcall(
                    mt,
                    24,
                    ctypes.c_long,
                    ctypes.POINTER(_MF_GUID),
                    ctypes.POINTER(_MF_GUID),
                )(mt, ctypes.byref(k), ctypes.byref(v))
            )
            _check_wmf_hr(call_hr, "SetGUID")

        def set_u32(mt: ctypes.c_void_p, k: _MF_GUID, v: int) -> None:
            call_hr = int(
                _mf_vcall(
                    mt, 21, ctypes.c_long, ctypes.POINTER(_MF_GUID), ctypes.c_uint32
                )(mt, ctypes.byref(k), ctypes.c_uint32(v))
            )
            _check_wmf_hr(call_hr, "SetUINT32")

        def set_u64(mt: ctypes.c_void_p, k: _MF_GUID, v: int) -> None:
            call_hr = int(
                _mf_vcall(
                    mt, 22, ctypes.c_long, ctypes.POINTER(_MF_GUID), ctypes.c_uint64
                )(mt, ctypes.byref(k), ctypes.c_uint64(v))
            )
            _check_wmf_hr(call_hr, "SetUINT64")

        v_out = ctypes.c_void_p()
        v_in = ctypes.c_void_p()
        a_out = ctypes.c_void_p()
        a_in = ctypes.c_void_p()
        try:
            self._create_media_type(v_out)
            set_guid(v_out, MF_MT_MAJOR_TYPE, MFMediaType_Video)
            set_guid(v_out, MF_MT_SUBTYPE, MFVideoFormat_H264)
            bitrate = max(2_200_000, min(6_000_000, self.width * self.height * 3))
            set_u32(v_out, MF_MT_AVG_BITRATE, bitrate)
            set_u32(v_out, MF_MT_INTERLACE_MODE, 2)
            set_u64(v_out, MF_MT_FRAME_SIZE, self._pack64(self.width, self.height))
            set_u64(v_out, MF_MT_FRAME_RATE, self._pack64(self.fps, 1))
            set_u64(v_out, MF_MT_PIXEL_ASPECT_RATIO, self._pack64(1, 1))

            v_idx = ctypes.c_uint32(0)
            hr = int(
                _mf_vcall(
                    self._sink_writer,
                    3,
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                )(self._sink_writer, v_out, ctypes.byref(v_idx))
            )
            _check_wmf_hr(hr, "AddStream(H264)")
            self._video_stream_idx = int(v_idx.value)

            self._create_media_type(v_in)
            set_guid(v_in, MF_MT_MAJOR_TYPE, MFMediaType_Video)
            set_guid(v_in, MF_MT_SUBTYPE, MFVideoFormat_RGB32)
            set_u32(v_in, MF_MT_INTERLACE_MODE, 2)
            set_u64(v_in, MF_MT_FRAME_SIZE, self._pack64(self.width, self.height))
            set_u64(v_in, MF_MT_FRAME_RATE, self._pack64(self.fps, 1))
            set_u64(v_in, MF_MT_PIXEL_ASPECT_RATIO, self._pack64(1, 1))
            hr = int(
                _mf_vcall(
                    self._sink_writer,
                    4,
                    ctypes.c_long,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                )(self._sink_writer, self._video_stream_idx, v_in, None)
            )
            _check_wmf_hr(hr, "SetInputMediaType(RGB32)")

            self._create_media_type(a_out)
            set_guid(a_out, MF_MT_MAJOR_TYPE, MFMediaType_Audio)
            set_guid(a_out, MF_MT_SUBTYPE, MFAudioFormat_AAC)
            set_u32(a_out, MF_MT_AUDIO_NUM_CHANNELS, 1)
            set_u32(a_out, MF_MT_AUDIO_SAMPLES_PER_SECOND, AUDIO_SAMPLE_RATE)
            set_u32(a_out, MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
            set_u32(a_out, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 16000)

            a_idx = ctypes.c_uint32(0)
            hr = int(
                _mf_vcall(
                    self._sink_writer,
                    3,
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                )(self._sink_writer, a_out, ctypes.byref(a_idx))
            )
            _check_wmf_hr(hr, "AddStream(AAC)")
            self._audio_stream_idx = int(a_idx.value)

            self._create_media_type(a_in)
            set_guid(a_in, MF_MT_MAJOR_TYPE, MFMediaType_Audio)
            set_guid(a_in, MF_MT_SUBTYPE, MFAudioFormat_PCM)
            set_u32(a_in, MF_MT_AUDIO_NUM_CHANNELS, 1)
            set_u32(a_in, MF_MT_AUDIO_SAMPLES_PER_SECOND, AUDIO_SAMPLE_RATE)
            set_u32(a_in, MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
            set_u32(a_in, MF_MT_AUDIO_BLOCK_ALIGNMENT, 2)
            set_u32(a_in, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, AUDIO_SAMPLE_RATE * 2)
            hr = int(
                _mf_vcall(
                    self._sink_writer,
                    4,
                    ctypes.c_long,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                )(self._sink_writer, self._audio_stream_idx, a_in, None)
            )
            _check_wmf_hr(hr, "SetInputMediaType(PCM)")

            hr = int(_mf_vcall(self._sink_writer, 5, ctypes.c_long)(self._sink_writer))
            _check_wmf_hr(hr, "BeginWriting")
        finally:
            _mf_release(v_out)
            _mf_release(v_in)
            _mf_release(a_out)
            _mf_release(a_in)

    def _write_raw_sample(
        self,
        stream_idx: int,
        payload: bytes,
        pts_hns: int,
        duration_hns: int,
    ) -> None:
        if not self._sink_writer or not self._sink_writer.value or not payload:
            return
        payload_len = len(payload)
        buf = ctypes.c_void_p()
        smp = ctypes.c_void_p()
        try:
            hr = int(self._mfplat.MFCreateMemoryBuffer(payload_len, ctypes.byref(buf)))
            _check_wmf_hr(hr, "MFCreateMemoryBuffer")
            if not buf.value:
                raise RuntimeError(
                    "WMF call failed: 0x80004003 (MFCreateMemoryBuffer NULL)"
                )

            ptr = ctypes.c_void_p()
            lock_fn = _mf_vcall(
                buf,
                3,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_void_p,
            )
            lock_hr = int(lock_fn(buf, ctypes.byref(ptr), None, None))
            if lock_hr != 0 or not bool(ptr.value):
                err_code = lock_hr if lock_hr != 0 else 0x80004003
                raise RuntimeError(
                    f"WMF call failed: 0x{err_code & 0xFFFFFFFF:08X} (IMFMediaBuffer::Lock)"
                )

            unlock_fn = _mf_vcall(buf, 4, ctypes.c_long)
            unlock_hr = 0
            try:
                ctypes.memmove(ptr, payload, payload_len)
            finally:
                unlock_hr = int(unlock_fn(buf))
            _check_wmf_hr(unlock_hr, "IMFMediaBuffer::Unlock")

            hr = int(
                _mf_vcall(buf, 6, ctypes.c_long, ctypes.c_uint32)(buf, payload_len)
            )
            _check_wmf_hr(hr, "SetCurrentLength")

            hr = int(self._mfplat.MFCreateSample(ctypes.byref(smp)))
            _check_wmf_hr(hr, "MFCreateSample")
            if not smp.value:
                raise RuntimeError("WMF call failed: 0x80004003 (MFCreateSample NULL)")

            hr = int(_mf_vcall(smp, 42, ctypes.c_long, ctypes.c_void_p)(smp, buf))
            _check_wmf_hr(hr, "AddBuffer")

            hr = int(
                _mf_vcall(smp, 36, ctypes.c_long, ctypes.c_int64)(smp, int(pts_hns))
            )
            _check_wmf_hr(hr, "SetSampleTime")

            hr = int(
                _mf_vcall(smp, 38, ctypes.c_long, ctypes.c_int64)(
                    smp, max(1, int(duration_hns))
                )
            )
            _check_wmf_hr(hr, "SetSampleDuration")

            hr = int(
                _mf_vcall(
                    self._sink_writer,
                    6,
                    ctypes.c_long,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                )(self._sink_writer, stream_idx, smp)
            )
            _check_wmf_hr(hr, "WriteSample")
        finally:
            _mf_release(smp)
            _mf_release(buf)

    def write_video_bgra(self, bgra_frame: np.ndarray, pts_hns: int, duration_hns: int) -> None:
        if bgra_frame.shape[0] != self.height or bgra_frame.shape[1] != self.width:
            bgra_frame = cv2.resize(
                bgra_frame, (self.width, self.height), interpolation=cv2.INTER_AREA
            )
        # WMF RGB32 positive stride expects bottom-up scanlines
        flipped = np.ascontiguousarray(bgra_frame[::-1])
        self._write_raw_sample(
            self._video_stream_idx, flipped.tobytes(), pts_hns, duration_hns
        )

    def write_audio_pcm(self, pcm_int16: np.ndarray, pts_hns: int) -> None:
        if pcm_int16.size == 0:
            return
        dur_hns = round(pcm_int16.size * 10_000_000 / AUDIO_SAMPLE_RATE)
        self._write_raw_sample(
            self._audio_stream_idx, pcm_int16.tobytes(), pts_hns, dur_hns
        )

    def close(self, *, abort: bool = False) -> None:
        finalize_hr = 0
        try:
            if self._sink_writer and self._sink_writer.value:
                try:
                    if not abort:
                        finalize_hr = int(
                            _mf_vcall(self._sink_writer, 11, ctypes.c_long)(
                                self._sink_writer
                            )
                        )
                finally:
                    _mf_release(self._sink_writer)
        finally:
            if self._mf_started:
                self._mf_started = False
                try:
                    self._mfplat.MFShutdown()
                except Exception:
                    pass
            if self._coinit_need_uninit:
                self._coinit_need_uninit = False
                try:
                    _ole32.CoUninitialize()
                except Exception:
                    pass
        if not abort and finalize_hr != 0:
            _check_wmf_hr(finalize_hr, "Finalize")


def _normalize_video_dimensions(width: int, height: int) -> tuple[int, int]:
    """Scale down to <= 1280x720 HD and align width/height to multiples of 4."""

    w = max(320, int(width))
    h = max(240, int(height))
    scale = min(1.0, 1280.0 / w, 720.0 / h)
    w = max(320, round(w * scale))
    h = max(240, round(h * scale))
    w = (w // 4) * 4
    h = (h // 4) * 4
    return w, h


def _unlink_stub_mp4(path: Path | None, frames_written: int) -> bool:
    """Remove empty/stub MP4 files (0 frames or <= 64 bytes) so corrupt files never remain."""

    if path is None:
        return True
    try:
        if frames_written <= 0:
            path.unlink(missing_ok=True)
            return True
        if not path.exists():
            return True
        if path.stat().st_size <= _MIN_VALID_MP4_BYTES:
            path.unlink(missing_ok=True)
            return True
    except OSError:
        return False
    return False


class CleanVideoRecorder:
    """Background 24 FPS clean screen recorder with wooden chess move sound mixing."""

    def __init__(
        self,
        *,
        output_dir: Path | None = None,
        require_clean_shield: bool = True,
    ) -> None:
        self._output_dir = output_dir
        self._require_clean_shield = require_clean_shield
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._recording = False
        self._started_at = 0.0
        self._current_path: Path | None = None
        self._active_voices: list[list[Any]] = []  # [offset_in_waveform, ndarray_int32]
        self._last_error: str = ""
        self._frames_written = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def elapsed_seconds(self) -> int:
        if not self._recording or self._started_at <= 0:
            return 0
        return max(0, int(time.monotonic() - self._started_at))

    @property
    def last_error(self) -> str:
        return self._last_error

    def notify_move_sound(self, kind: str = "move") -> None:
        """Mix a wooden chess piece sound into the MP4 audio stream at current PTS."""

        if not self._recording:
            return
        waveform = _WOOD_PCM_BANK.get(kind)
        if waveform is None:
            waveform = _WOOD_PCM_BANK["move"]
        with self._lock:
            if len(self._active_voices) >= 4:
                self._active_voices.pop(0)
            self._active_voices.append([0, waveform])

    def _mix_audio_chunk(self, num_samples: int) -> np.ndarray:
        if num_samples <= 0:
            return np.zeros(0, dtype=np.int16)
        acc = np.zeros(num_samples, dtype=np.int32)
        with self._lock:
            remaining_voices: list[list[Any]] = []
            for voice in self._active_voices:
                pos: int = voice[0]
                wave: np.ndarray = voice[1]
                avail = wave.size - pos
                if avail <= 0:
                    continue
                take = min(num_samples, avail)
                acc[:take] += wave[pos : pos + take]
                if pos + take < wave.size:
                    voice[0] = pos + take
                    remaining_voices.append(voice)
            self._active_voices = remaining_voices
        return np.clip(acc, -32767, 32767).astype(np.int16)

    def start(
        self,
        tracked_region: ScreenRegion | None,
        *,
        require_clean_shield: bool | None = None,
        flush_delay_s: float = _DWM_STEALTH_FLUSH_DELAY_S,
    ) -> Path:
        if self._recording:
            assert self._current_path is not None
            return self._current_path

        effective_require_shield = (
            self._require_clean_shield
            if require_clean_shield is None
            else bool(require_clean_shield)
        )

        # Wait >= 45ms for Windows DWM VSync composition flush when 0x11 stealth is active
        # so no pre-flush DuckChess frame can ever enter frame #0 of the MP4.
        if sys.platform == "win32" and is_windows_stealth_supported() and flush_delay_s > 0:
            time.sleep(max(0.045, float(flush_delay_s)))

        folder = _ensure_safe_output_dir(self._output_dir or resolve_captures_dir())
        fd, out_path = reserve_neutral_media_path(folder, "Screen_Recording", ".mp4")
        os.close(fd)

        self._stop_event.clear()
        with self._lock:
            self._active_voices.clear()
        self._last_error = ""
        self._frames_written = 0
        self._current_path = out_path
        self._started_at = time.monotonic()
        self._recording = True

        ready_event = threading.Event()
        self._thread = threading.Thread(
            target=self._record_loop,
            args=(tracked_region, out_path, ready_event, effective_require_shield),
            name="clean-media-recorder",
            daemon=True,
        )
        self._thread.start()
        if not ready_event.wait(timeout=15.0) and not self._last_error:
            self._last_error = "Quá thời gian khởi tạo bộ ghi video MP4."
        if self._last_error:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            self._thread = None
            self._recording = False
            self._current_path = None
            _unlink_stub_mp4(out_path, 0)
            raise RuntimeError(self._last_error)
        return out_path

    def stop(self, timeout: float = 15.0) -> Path | None:
        if not self._recording and self._thread is None:
            return None
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        self._thread = None
        self._recording = False
        saved = self._current_path
        self._current_path = None
        if _unlink_stub_mp4(saved, self._frames_written):
            return None
        return saved

    def _record_loop(
        self,
        tracked_region: ScreenRegion | None,
        out_path: Path,
        ready_event: threading.Event,
        require_clean_shield: bool = True,
    ) -> None:
        wmf_writer: _WmfH264AacWriter | None = None
        cv_writer: cv2.VideoWriter | None = None
        frames_written = 0
        try:
            if _is_reparse_point(out_path):
                raise RuntimeError(
                    f"Phát hiện symlink/reparse point tại tệp MP4 đích: {out_path}"
                )
            with mss.mss() as capturer:
                cap_region = resolve_clean_capture_region(capturer, tracked_region)
                out_w, out_h = _normalize_video_dimensions(
                    cap_region.width, cap_region.height
                )

                # Validate clean frame #0 before opening video muxer so unshielded
                # Windows < 19041 failures abort cleanly without leaving a stub file.
                pending_bgra: np.ndarray | None = _grab_clean_frame(
                    capturer,
                    cap_region,
                    require_clean_shield=require_clean_shield,
                )

                if sys.platform == "win32":
                    try:
                        wmf_writer = _WmfH264AacWriter(
                            out_path, out_w, out_h, fps=VIDEO_FPS
                        )
                    except Exception:
                        wmf_writer = None

                if wmf_writer is None:
                    if _is_reparse_point(out_path):
                        raise RuntimeError(
                            f"Phát hiện symlink/reparse point tại tệp MP4 đích: {out_path}"
                        )
                    cv_writer = cv2.VideoWriter(
                        str(out_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(VIDEO_FPS),
                        (out_w, out_h),
                    )
                    if not cv_writer.isOpened():
                        self._last_error = "Không thể khởi tạo bộ mã hóa video MP4 trên máy này."
                        ready_event.set()
                        return

                self._started_at = time.monotonic()
                ready_event.set()

                frame_interval = 1.0 / VIDEO_FPS
                frame_dur_hns = round(10_000_000 / VIDEO_FPS)
                start_t = self._started_at
                last_pts_hns = -1
                written_audio_samples = 0

                while not self._stop_event.is_set() or frames_written < 2:
                    now = time.monotonic()
                    elapsed = max(0.0, now - start_t)
                    pts_hns = round(elapsed * 10_000_000)
                    if pts_hns <= last_pts_hns:
                        pts_hns = last_pts_hns + frame_dur_hns
                    last_pts_hns = pts_hns

                    if pending_bgra is not None:
                        bgra = pending_bgra
                        pending_bgra = None
                    else:
                        bgra = _grab_clean_frame(
                            capturer,
                            cap_region,
                            require_clean_shield=require_clean_shield,
                        )

                    if wmf_writer is not None:
                        wmf_writer.write_video_bgra(bgra, pts_hns, frame_dur_hns)
                        target_samples = round((elapsed + frame_interval) * AUDIO_SAMPLE_RATE)
                        need_samples = target_samples - written_audio_samples
                        if need_samples >= 441:
                            audio_pts_hns = round(
                                written_audio_samples * 10_000_000 / AUDIO_SAMPLE_RATE
                            )
                            pcm = self._mix_audio_chunk(need_samples)
                            wmf_writer.write_audio_pcm(pcm, audio_pts_hns)
                            written_audio_samples += need_samples
                    elif cv_writer is not None:
                        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                        if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
                            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                        cv_writer.write(bgr)

                    frames_written += 1
                    self._frames_written = frames_written
                    if self._stop_event.is_set() and frames_written >= 2:
                        break
                    next_tick = now + frame_interval
                    sleep_s = next_tick - time.monotonic()
                    if sleep_s > 0:
                        self._stop_event.wait(timeout=sleep_s)

                # Flush final audio tail up to final video timestamp
                if wmf_writer is not None and last_pts_hns >= 0 and frames_written > 0:
                    end_sec = (last_pts_hns + frame_dur_hns) / 10_000_000.0
                    final_samples = max(0, round(end_sec * AUDIO_SAMPLE_RATE) - written_audio_samples)
                    if final_samples > 0:
                        audio_pts_hns = round(
                            written_audio_samples * 10_000_000 / AUDIO_SAMPLE_RATE
                        )
                        wmf_writer.write_audio_pcm(
                            self._mix_audio_chunk(final_samples), audio_pts_hns
                        )
        except Exception as exc:
            self._last_error = str(exc)
            ready_event.set()
        finally:
            self._frames_written = frames_written
            if wmf_writer is not None:
                try:
                    wmf_writer.close(abort=(frames_written <= 0))
                except Exception as close_exc:
                    if not self._last_error:
                        self._last_error = str(close_exc)
            if cv_writer is not None:
                cv_writer.release()
            _unlink_stub_mp4(out_path, frames_written)
            self._recording = False
