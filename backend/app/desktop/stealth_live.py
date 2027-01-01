from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import sys
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray, QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QApplication, QDialog, QSystemTrayIcon, QWidget


WDA_NONE = 0x00000000
# Strictly WDA_EXCLUDEFROMCAPTURE (0x11, Win10 2004 Build 19041+).
# NEVER use WDA_MONITOR (0x01) because 0x01 renders a black rectangle on OBS.
WDA_EXCLUDEFROMCAPTURE = 0x00000011

MIN_STEALTH_WINDOWS_BUILD = 19041

_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_APPWINDOW = 0x00040000
_SW_HIDE = 0
_SW_SHOWNOACTIVATE = 4

_WM_HOTKEY = 0x0312
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_NOREPEAT = 0x4000

if sys.platform == "win32":
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    _user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

    _user32.GetWindowDisplayAffinity.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _user32.GetWindowDisplayAffinity.restype = wintypes.BOOL

    _get_window_long_ptr = getattr(_user32, "GetWindowLongPtrW", _user32.GetWindowLongW)
    _get_window_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int]
    _get_window_long_ptr.restype = ctypes.c_ssize_t

    _set_window_long_ptr = getattr(_user32, "SetWindowLongPtrW", _user32.SetWindowLongW)
    _set_window_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    _set_window_long_ptr.restype = ctypes.c_ssize_t

    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL

    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL

    _user32.RegisterHotKey.argtypes = [
        wintypes.HWND,
        ctypes.c_int,
        wintypes.UINT,
        wintypes.UINT,
    ]
    _user32.RegisterHotKey.restype = wintypes.BOOL

    _user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.UnregisterHotKey.restype = wintypes.BOOL

    _user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL

    _user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    _kernel32.GetCurrentProcessId.argtypes = []
    _kernel32.GetCurrentProcessId.restype = wintypes.DWORD
else:
    _WNDENUMPROC = None  # type: ignore[assignment]
    _user32 = None
    _kernel32 = None
    _get_window_long_ptr = None
    _set_window_long_ptr = None


def get_windows_build_number() -> int:
    if sys.platform != "win32":
        return 0
    try:
        return int(sys.getwindowsversion().build)
    except Exception:
        return 0


def is_windows_stealth_supported() -> bool:
    return sys.platform == "win32" and get_windows_build_number() >= MIN_STEALTH_WINDOWS_BUILD


def set_hwnd_capture_excluded(hwnd: int, excluded: bool) -> bool:
    """Apply WDA_EXCLUDEFROMCAPTURE (0x11) or WDA_NONE (0x00) to a native 64-bit HWND."""

    if sys.platform != "win32" or _user32 is None or not hwnd:
        return False
    if excluded and get_windows_build_number() < MIN_STEALTH_WINDOWS_BUILD:
        return False
    try:
        affinity = WDA_EXCLUDEFROMCAPTURE if excluded else WDA_NONE
        ok = _user32.SetWindowDisplayAffinity(
            wintypes.HWND(int(hwnd)),
            wintypes.DWORD(affinity),
        )
        return bool(ok)
    except Exception:
        return False


def get_hwnd_display_affinity(hwnd: int) -> int | None:
    """Read current Win32 display affinity DWORD for a 64-bit HWND."""

    if sys.platform != "win32" or _user32 is None or not hwnd:
        return None
    try:
        affinity = wintypes.DWORD(0)
        ok = _user32.GetWindowDisplayAffinity(
            wintypes.HWND(int(hwnd)),
            ctypes.byref(affinity),
        )
        return int(affinity.value) if ok else None
    except Exception:
        return None


class _Win32HotkeyFilter(QAbstractNativeEventFilter):
    """Intercepts Win32 WM_HOTKEY messages at the QApplication native boundary."""

    def __init__(self, hotkey_id: int, callback: Callable[[], None]) -> None:
        super().__init__()
        self._hotkey_id = hotkey_id
        self._callback = callback

    def nativeEventFilter(
        self,
        event_type: QByteArray | bytes,
        message: int,
    ) -> tuple[bool, int]:
        if sys.platform == "win32" and event_type in (
            b"windows_generic_MSG",
            b"windows_dispatcher_MSG",
        ):
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == _WM_HOTKEY and int(msg.wParam) == self._hotkey_id:
                    self._callback()
                    return True, 0
            except Exception:
                pass
        return False, 0


class StealthLiveController(QObject):
    """Manages 4-layer Stealth Livestream mode and gated 0x11 capture shielding."""

    live_mode_changed = Signal(bool)
    emergency_cloak_changed = Signal(bool)

    _HOTKEY_ID = 0xDC50

    def __init__(
        self,
        main_window: QWidget,
        *,
        normal_title_getter: Callable[[], str],
        overlay_getter: Callable[[], QWidget | None],
        tray_getter: Callable[[], QSystemTrayIcon | None],
        can_activate_live: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._normal_title_getter = normal_title_getter
        self._overlay_getter = overlay_getter
        self._tray_getter = tray_getter
        self._can_activate_live = can_activate_live

        self._live_active = False
        self._recording_shield_active = False
        self._screenshot_shield_active = False
        self._legacy_demo_expose_overlay = False
        self._emergency_cloaked = False
        self._hotkey_registered = False
        self._hotkey_label = "Alt + Q"
        self._saved_ex_style: int | None = None
        self._tray_was_visible = False
        self._hidden_windows_for_cloak: list[QWidget] = []
        self._shielded_process_hwnds: set[int] = set()

        self._native_filter = _Win32HotkeyFilter(
            self._HOTKEY_ID, self.toggle_emergency_cloak
        )
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            app.installNativeEventFilter(self._native_filter)

    @property
    def is_live_active(self) -> bool:
        return self._live_active

    @property
    def is_recording_shield_active(self) -> bool:
        return self._recording_shield_active

    @property
    def is_screenshot_shield_active(self) -> bool:
        return self._screenshot_shield_active

    @property
    def is_capture_shield_active(self) -> bool:
        return (
            self._live_active
            or self._recording_shield_active
            or self._screenshot_shield_active
        )

    @property
    def is_emergency_cloaked(self) -> bool:
        return self._emergency_cloaked

    @property
    def hotkey_registered(self) -> bool:
        return self._hotkey_registered

    @property
    def hotkey_label(self) -> str:
        return self._hotkey_label

    @property
    def should_shield_all_windows(self) -> bool:
        return self.is_capture_shield_active

    def set_legacy_demo_expose_overlay(self, expose: bool) -> None:
        """Deprecated no-op retained for compatibility; never weakens 0x11 shielding."""

        _ = expose
        self._legacy_demo_expose_overlay = False
        self.apply_affinity_to_all_windows()

    def set_recording_shield(self, active: bool) -> None:
        self._recording_shield_active = bool(active)
        self.apply_affinity_to_all_windows()

    def set_screenshot_shield(self, active: bool) -> None:
        self._screenshot_shield_active = bool(active)
        self.apply_affinity_to_all_windows()

    def _compute_widget_exclusion(self, _widget: QWidget) -> bool:
        if (
            self._live_active
            or self._recording_shield_active
            or self._screenshot_shield_active
        ):
            return True
        return False

    def _maybe_suppress_drop_shadow(self, widget: QWidget) -> None:
        if not self.is_capture_shield_active:
            return
        if widget is self._main_window or widget is self._overlay_getter():
            return
        if widget.isVisible():
            return
        flags = widget.windowFlags()
        is_secondary_popup = isinstance(widget, QDialog) or bool(
            flags
            & (
                Qt.WindowType.Popup
                | Qt.WindowType.ToolTip
                | Qt.WindowType.Dialog
                | Qt.WindowType.Sheet
            )
        )
        if is_secondary_popup and not bool(flags & Qt.WindowType.NoDropShadowWindowHint):
            widget.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint, True)

    def apply_affinity_to_widget(self, widget: QWidget | None) -> None:
        if widget is None:
            return
        if not widget.isWindow():
            return

        self._maybe_suppress_drop_shadow(widget)
        exclude = self._compute_widget_exclusion(widget)

        overlay = self._overlay_getter()
        if widget is overlay and hasattr(widget, "_exclude_from_capture"):
            widget._exclude_from_capture = exclude

        if sys.platform != "win32":
            return
        if not widget.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            return
        hwnd = int(widget.winId())
        if not hwnd:
            return

        set_hwnd_capture_excluded(hwnd, exclude)

        # Layer 2 reinforcement: if Qt recreated main_window HWND while Live is active,
        # re-apply WS_EX_TOOLWINDOW & empty title so it stays out of Taskbar / OBS.
        if self._live_active and widget is self._main_window:
            self._apply_toolwindow_stealth_style(hwnd, enable=True, cycle_visibility=False)
            if self._main_window.windowTitle() != "":
                self._main_window.setWindowTitle("")

    def _apply_affinity_to_same_pid_hwnds(self) -> None:
        if sys.platform != "win32" or _user32 is None or _WNDENUMPROC is None:
            return
        shield_active = self.is_capture_shield_active
        if not shield_active and not self._shielded_process_hwnds:
            return

        own_pid = os.getpid()
        overlay = self._overlay_getter()
        overlay_hwnd = (
            int(overlay.winId())
            if overlay is not None
            and overlay.testAttribute(Qt.WidgetAttribute.WA_WState_Created)
            else 0
        )
        overlay_exclude = (
            self._compute_widget_exclusion(overlay) if overlay is not None else False
        )
        newly_shielded: set[int] = set()

        def _enum_cb(hwnd: int | None, _lparam: int) -> bool:
            h_val = int(hwnd or 0)
            if not h_val:
                return True
            pid = wintypes.DWORD(0)
            _user32.GetWindowThreadProcessId(wintypes.HWND(h_val), ctypes.byref(pid))
            if int(pid.value) != own_pid:
                return True
            is_vis = bool(_user32.IsWindowVisible(wintypes.HWND(h_val)))
            if not is_vis and h_val not in self._shielded_process_hwnds:
                return True
            target_exclude = (
                overlay_exclude
                if (overlay_hwnd and h_val == overlay_hwnd)
                else shield_active
            )
            set_hwnd_capture_excluded(h_val, target_exclude)
            if target_exclude:
                newly_shielded.add(h_val)
            return True

        try:
            cb_proc = _WNDENUMPROC(_enum_cb)
            _user32.EnumWindows(cb_proc, 0)
        except Exception:
            pass
        if shield_active:
            self._shielded_process_hwnds.update(newly_shielded)
        else:
            self._shielded_process_hwnds.clear()

    def apply_affinity_to_all_windows(self) -> None:
        overlay = self._overlay_getter()
        if overlay is not None and hasattr(overlay, "_exclude_from_capture"):
            overlay._exclude_from_capture = self._compute_widget_exclusion(overlay)
        app = QApplication.instance()
        if app is not None:
            for widget in app.topLevelWidgets():
                self.apply_affinity_to_widget(widget)
        self._apply_affinity_to_same_pid_hwnds()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        etype = event.type()
        if (
            etype
            in (
                QEvent.Type.Polish,
                QEvent.Type.Show,
                QEvent.Type.WinIdChange,
                QEvent.Type.WindowStateChange,
            )
            and isinstance(watched, QWidget)
            and watched.isWindow()
        ):
            self.apply_affinity_to_widget(watched)
            if etype == QEvent.Type.Show and self.is_capture_shield_active:
                self._apply_affinity_to_same_pid_hwnds()
        return super().eventFilter(watched, event)

    def _apply_toolwindow_stealth_style(
        self,
        hwnd: int,
        *,
        enable: bool,
        cycle_visibility: bool,
    ) -> None:
        if (
            sys.platform != "win32"
            or _user32 is None
            or _get_window_long_ptr is None
            or _set_window_long_ptr is None
            or not hwnd
        ):
            return
        hwnd_handle = wintypes.HWND(int(hwnd))
        cur_ex = int(_get_window_long_ptr(hwnd_handle, _GWL_EXSTYLE))
        if enable:
            if self._saved_ex_style is None:
                self._saved_ex_style = cur_ex
            new_ex = (cur_ex | _WS_EX_TOOLWINDOW) & ~_WS_EX_APPWINDOW
        else:
            base = self._saved_ex_style if self._saved_ex_style is not None else cur_ex
            new_ex = (base & ~_WS_EX_TOOLWINDOW) | _WS_EX_APPWINDOW
            self._saved_ex_style = None

        if new_ex == cur_ex and not cycle_visibility:
            return

        was_visible = bool(_user32.IsWindowVisible(hwnd_handle))
        if cycle_visibility and was_visible:
            _user32.ShowWindow(hwnd_handle, _SW_HIDE)
        _set_window_long_ptr(hwnd_handle, _GWL_EXSTYLE, ctypes.c_ssize_t(new_ex))
        if cycle_visibility and was_visible:
            _user32.ShowWindow(hwnd_handle, _SW_SHOWNOACTIVATE)

    def probe_or_register_hotkey(self) -> bool:
        self._register_emergency_hotkey()
        return self._hotkey_registered

    def release_hotkey_if_inactive(self) -> None:
        if not self._live_active:
            self._unregister_emergency_hotkey()

    def _register_emergency_hotkey(self) -> None:
        if sys.platform != "win32" or _user32 is None or self._hotkey_registered:
            return
        # Primary: Alt + Q; Fallback: Ctrl + Shift + H
        candidates = (
            (_MOD_ALT | _MOD_NOREPEAT, ord("Q"), "Alt + Q"),
            (_MOD_CONTROL | _MOD_SHIFT | _MOD_NOREPEAT, ord("H"), "Ctrl + Shift + H"),
        )
        for modifiers, vk, label in candidates:
            if _user32.RegisterHotKey(None, self._HOTKEY_ID, modifiers, vk):
                self._hotkey_registered = True
                self._hotkey_label = label
                return

    def _unregister_emergency_hotkey(self) -> None:
        if sys.platform != "win32" or _user32 is None or not self._hotkey_registered:
            return
        try:
            _user32.UnregisterHotKey(None, self._HOTKEY_ID)
        except Exception:
            pass
        self._hotkey_registered = False

    def toggle_emergency_cloak(self) -> None:
        """0ms emergency hide/restore of all DuckChess windows & overlay arrows."""

        app = QApplication.instance()
        if app is None:
            return

        if not self._emergency_cloaked:
            self._emergency_cloaked = True
            self._hidden_windows_for_cloak = []
            for widget in app.topLevelWidgets():
                if widget.isVisible():
                    self._hidden_windows_for_cloak.append(widget)
                    widget.hide()
            self.emergency_cloak_changed.emit(True)
        else:
            self._emergency_cloaked = False
            to_restore = list(self._hidden_windows_for_cloak)
            self._hidden_windows_for_cloak.clear()
            if not to_restore:
                to_restore = [self._main_window]
            for widget in to_restore:
                try:
                    widget.show()
                    self.apply_affinity_to_widget(widget)
                except RuntimeError:
                    pass
            self.emergency_cloak_changed.emit(False)

    def set_live_mode(self, enabled: bool, *, force_for_test: bool = False) -> bool:
        target = bool(enabled)
        if target and not force_for_test and self._can_activate_live is not None:
            if not bool(self._can_activate_live()):
                if self._live_active:
                    return self.set_live_mode(False)
                return False

        if target == self._live_active:
            return self._live_active

        if target:
            self._live_active = True
            if self._emergency_cloaked:
                self.toggle_emergency_cloak()

            # Layer 2: Hide system tray icon, strip Taskbar/Alt-Tab/OBS title & style
            tray = self._tray_getter()
            if tray is not None:
                self._tray_was_visible = tray.isVisible()
                if self._tray_was_visible:
                    tray.hide()

            self._main_window.setWindowTitle("")
            if self._main_window.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
                hwnd = int(self._main_window.winId())
                self._apply_toolwindow_stealth_style(
                    hwnd, enable=True, cycle_visibility=True
                )

            # Layer 1: Apply 0x11 WDA_EXCLUDEFROMCAPTURE across all top-level HWNDs
            self.apply_affinity_to_all_windows()

            # Layer 3: Register Win32 global emergency hotkey
            self._register_emergency_hotkey()
            self.live_mode_changed.emit(True)
            return True

        # Disable Live Mode and restore normal desktop window chrome
        if self._emergency_cloaked:
            self.toggle_emergency_cloak()
        self._live_active = False
        self._unregister_emergency_hotkey()

        if self._main_window.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            hwnd = int(self._main_window.winId())
            self._apply_toolwindow_stealth_style(
                hwnd, enable=False, cycle_visibility=True
            )
        self._main_window.setWindowTitle(self._normal_title_getter())

        tray = self._tray_getter()
        if tray is not None and self._tray_was_visible and QSystemTrayIcon.isSystemTrayAvailable():
            tray.show()
        self._tray_was_visible = False

        self.apply_affinity_to_all_windows()
        self.live_mode_changed.emit(False)
        return False

    def shutdown(self) -> None:
        self._unregister_emergency_hotkey()
        if self._live_active or self._recording_shield_active or self._screenshot_shield_active:
            self._live_active = False
            self._recording_shield_active = False
            self._screenshot_shield_active = False
            self.apply_affinity_to_all_windows()
        app = QApplication.instance()
        if app is not None:
            try:
                app.removeNativeEventFilter(self._native_filter)
                app.removeEventFilter(self)
            except RuntimeError:
                pass

