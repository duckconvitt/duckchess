from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal

import chess
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from app.config import Settings
from app.desktop import _build_edition
import app.desktop.fair_play as fair_play_module
from app.desktop.fair_play import (
    BrowserDomSnapshot,
    BrowserWindowContext,
    FAIR_PLAY_BLOCK_MESSAGE,
    FAIR_PLAY_HUNG_BROWSER_MESSAGE,
    FAIR_PLAY_UNREADABLE_URL_MESSAGE,
    FairPlayGuard,
    FairPlayVerdict,
    NoOpFairPlayGuard,
    RemoteGameStatus,
    WindowsBrowserInspector,
    _VisibleWindowInfo,
    classify_chess_url,
    create_default_fair_play_guard,
    create_fair_play_guard,
    evaluate_browser_context,
    evaluate_fair_play_snapshot,
    has_active_player_controls,
    is_fair_play_edition,
    normalize_control_label,
)
import app.desktop.main as desktop_main
import app.desktop.play_tab as play_tab_module
from app.desktop.worker import DesktopAnalyzerWorker


# ---------------------------------------------------------------------------
# 1. URL Classification & Path Normalization (Chốt 1 + [HIGH-06a])
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "youtube.com/shorts/L0EqIQkrqqk",
        "https://www.tiktok.com/@duckconvit/video/123456",
        "https://chess.com/analysis/game/live/132089496081?tab=review",
        "www.chess.com/vi/analysis/game/live/132089496081",
        "chess.com/play/computer",
        "https://www.chess.com/vi/play/computer/Hikaru-bot",
        "https://www.chess.com/explorer",
        "https://www.chess.com/practice",
        "https://www.chess.com/puzzles/rated",
        "https://www.chess.com/lessons",
        "https://www.chess.com/classroom",
        "https://www.chess.com/events/2026-champions-chess-tour",
        "https://www.chess.com/tv",
        "https://www.chess.com/variants/analysis",
        "https://lichess.org/",
        "https://lichess.org/analysis",
        "https://lichess.org/analysis/standard",
        "https://lichess.org/study/AbCdEfGh",
        "https://lichess.org/practice",
        "https://lichess.org/training",
        "https://lichess.org/editor",
        "https://lichess.org/tv",
        "https://lichess.org/@/Hikaru",
        "https://lichess.org/broadcast/fide-world-cup/round-1/12345678",
        "https://lichess.org/features",
        "https://lichess.org/coaching",
    ],
)
def test_classify_chess_url_allows_study_bot_video_and_analysis_routes(
    url: str | None,
) -> None:
    route = classify_chess_url(url)
    assert route.kind == "allowed"


@pytest.mark.parametrize(
    ("url", "expected_platform", "expected_game_id"),
    [
        ("https://www.chess.com/game/190163532634", "chesscom", "190163532634"),
        ("chess.com/game/190163532634", "chesscom", "190163532634"),
        ("chess.com/vi/game/190163532634", "chesscom", "190163532634"),
        ("https://www.chess.com/game/live/132089496081", "chesscom", "132089496081"),
        ("chess.com/vi/game/live/99887766", "chesscom", "99887766"),
        ("https://www.chess.com/game/daily/677585479", "chesscom", "677585479"),
        ("https://www.chess.com/daily/game/677585479", "chesscom", "677585479"),
        ("https://www.chess.com/live#g=190163532634", "chesscom", "190163532634"),
        ("https://www.chess.com/play/online", "chesscom", None),
        ("chess.com/live", "chesscom", None),
        ("https://lichess.org/q7ZvsdUF", "lichess", "q7ZvsdUF"),
        ("lichess.org/q7ZvsdUF/black", "lichess", "q7ZvsdUF"),
        ("https://vi.lichess.org/q7ZvsdUFabcd", "lichess", "q7ZvsdUF"),
        # [HIGH-06a] Double/repeated slashes, dot-segments, /variants/custom, /simul/, unknown Lichess routes
        ("https://lichess.org//q7ZvsdUF", "lichess", "q7ZvsdUF"),
        ("https://lichess.org///q7ZvsdUF//black//", "lichess", "q7ZvsdUF"),
        ("https://lichess.org/%2f%2fq7ZvsdUF", "lichess", "q7ZvsdUF"),
        ("https://lichess.org/analysis/../q7ZvsdUF", "lichess", "q7ZvsdUF"),
        ("https://www.chess.com//game//190163532634", "chesscom", "190163532634"),
        ("https://www.chess.com///vi//game///live//132089496081", "chesscom", "132089496081"),
        ("https://www.chess.com/analysis/../game/190163532634", "chesscom", "190163532634"),
        ("https://www.chess.com/variants/custom", "chesscom", None),
        ("https://www.chess.com/variants/custom/game/12345", "chesscom", None),
        ("https://lichess.org/simul/AbCdEfGh", "lichess", None),
        ("https://lichess.org//simul//AbCdEfGh", "lichess", None),
        ("https://lichess.org/lobby/custom-match", "lichess", None),
        ("https://lichess.org/q7ZvsdUF/white/custom", "lichess", "q7ZvsdUF"),
    ],
)
def test_classify_chess_url_flags_candidate_pvp_routes(
    url: str,
    expected_platform: str,
    expected_game_id: str | None,
) -> None:
    route = classify_chess_url(url)
    assert route.kind == "candidate_pvp"
    assert route.platform == expected_platform
    assert route.game_id == expected_game_id


# ---------------------------------------------------------------------------
# 2. Core Scenarios Truth Table & Anti-Spoofing ([HIGH-06b])
# ---------------------------------------------------------------------------


def test_scenario_1_analysis_and_game_review_tab_never_blocked() -> None:
    snap = BrowserDomSnapshot(
        hwnd=101,
        window_title="Chess Analysis Board - Chess.com - Brave",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/analysis/game/live/132089496081",
        control_labels=("Move Back", "Move Forward", "Retry"),
    )
    verdict = evaluate_fair_play_snapshot(snap)
    assert verdict.blocked is False
    assert BrowserWindowContext is BrowserDomSnapshot
    assert evaluate_browser_context(snap).blocked is False


def test_scenario_2_replaying_finished_game_on_live_url_never_blocked() -> None:
    snap_chesscom = BrowserDomSnapshot(
        hwnd=102,
        window_title="Chess: PlayerA vs PlayerB - Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/live/132089496081",
        control_labels=("Game Review", "New 10 min", "Rematch"),
    )

    def finished_remote(
        platform: Literal["chesscom", "lichess"], match_type: str, game_id: str
    ) -> RemoteGameStatus:
        return RemoteGameStatus(
            platform=platform,
            game_id=game_id,
            is_finished=True,
            is_rated=True,
        )

    assert evaluate_fair_play_snapshot(snap_chesscom, finished_remote).blocked is False
    assert evaluate_fair_play_snapshot(snap_chesscom, lambda *_: None).blocked is False

    snap_lichess = BrowserDomSnapshot(
        hwnd=103,
        window_title="Lance5500 vs TryingHard87 • lichess.org",
        window_class="Chrome_WidgetWin_1",
        url="https://lichess.org/q7ZvsdUF/black",
        control_labels=("Rematch", "Analysis board"),
    )
    assert evaluate_fair_play_snapshot(snap_lichess, finished_remote).blocked is False
    assert evaluate_fair_play_snapshot(snap_lichess, lambda *_: None).blocked is False


def test_scenario_3_playing_against_bot_never_blocked() -> None:
    # Chess.com Bot URL (/play/computer is an explicit safe bot route)
    snap_cc_bot = BrowserDomSnapshot(
        hwnd=104,
        window_title="Play Chess vs Computer - Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/play/computer/Martin",
        control_labels=("Resign", "New Game"),
    )
    assert evaluate_fair_play_snapshot(snap_cc_bot).blocked is False

    # Lichess Stockfish AI detected via remote API (`aiLevel` present -> is_bot_game=True)
    snap_li_bot_api = BrowserDomSnapshot(
        hwnd=106,
        window_title="Play • Stockfish level 4 • lichess.org",
        window_class="Chrome_WidgetWin_1",
        url="https://lichess.org/AbCd1234",
        control_labels=("\ue040 Resign", "Propose a takeback"),
    )
    assert (
        evaluate_fair_play_snapshot(
            snap_li_bot_api,
            lambda p, m, gid: RemoteGameStatus(
                platform=p, game_id=gid, is_finished=False, is_bot_game=True
            ),
        ).blocked
        is False
    )


def test_spoofed_stockfish_title_never_unlocks_live_pvp_game() -> None:
    """[HIGH-06b] `document.title = 'Stockfish level 1'` or opponent named Stockfish must NEVER bypass PvP."""

    # 1. Lichess live human PvP with spoofed document/window title
    snap_li_spoof = BrowserDomSnapshot(
        hwnd=201,
        window_title="Play • Stockfish level 1 • lichess.org",
        window_class="Chrome_WidgetWin_1",
        url="https://lichess.org/AbCd1234",
        control_labels=("Resign", "Offer draw"),
        document_title="Stockfish level 1",
    )
    verdict_api_live = evaluate_fair_play_snapshot(
        snap_li_spoof,
        lambda p, m, gid: RemoteGameStatus(
            platform=p, game_id=gid, is_finished=False, is_bot_game=False, is_rated=True
        ),
    )
    assert verdict_api_live.blocked is True

    # Even if attacker blocks Lichess API in firewall (remote returns None), active Resign button still blocks
    verdict_api_blocked = evaluate_fair_play_snapshot(snap_li_spoof, lambda *_: None)
    assert verdict_api_blocked.blocked is True

    # 2. Chess.com live game returning 404 callback (is_finished=None) against human named "Stockfish level 8"
    snap_cc_spoof = BrowserDomSnapshot(
        hwnd=202,
        window_title="Chess: Stockfish level 8 vs Player - Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/190163532634",
        control_labels=("Resign",),
        document_title="Play Chess vs Computer - Stockfish level 8",
    )
    verdict_cc_404 = evaluate_fair_play_snapshot(
        snap_cc_spoof,
        lambda p, m, gid: RemoteGameStatus(
            platform=p, game_id=gid, is_finished=None, is_bot_game=False
        ),
    )
    assert verdict_cc_404.blocked is True


def test_scenario_4_spectating_live_human_match_never_blocked() -> None:
    # Real Chess.com spectator DOM: both competing players ("Hikaru", "MagnusCarlsen")
    # appear on board player-cards (`user-username-component`), while the logged-in
    # spectator's navbar account is "duckconvitn".
    snap_spectator_cc = BrowserDomSnapshot(
        hwnd=107,
        window_title="Hikaru vs MagnusCarlsen - Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/live/999888777",
        control_labels=(
            "duckconvitn",
            "Hikaru",
            "MagnusCarlsen",
            "Observers (42)",
            "Flip Board",
            "Settings",
            "Share",
            "Chat",
        ),
        control_classes=(
            "nav-link-component",
            "user-username-component user-username-white",
            "user-username-component user-username-black",
            "observers-count",
        ),
        non_card_control_labels=(
            "duckconvitn",
            "Observers (42)",
            "Flip Board",
            "Settings",
            "Share",
            "Chat",
        ),
    )
    verdict_cc = evaluate_fair_play_snapshot(
        snap_spectator_cc,
        lambda p, m, gid: RemoteGameStatus(
            platform=p,
            game_id=gid,
            is_finished=False,
            is_rated=True,
            player_usernames=("hikaru", "magnuscarlsen"),
        ),
    )
    assert verdict_cc.blocked is False

    # Real Lichess spectator DOM on 8-char public game URL: both players ("Hikaru", "Magnus")
    # appear as `user-link` on the board, navbar account is "duckconvitn", and "Analysis board" is present.
    snap_spectator_li = BrowserDomSnapshot(
        hwnd=117,
        window_title="Spectating • Hikaru vs Magnus • lichess.org",
        window_class="Chrome_WidgetWin_1",
        url="https://lichess.org/AbCd1234",
        control_labels=("duckconvitn", "Hikaru", "Magnus", "Flip board", "Analysis board"),
        control_classes=("toggle link", "user-link online", "user-link online", "fbt", "fbt"),
        non_card_control_labels=("duckconvitn", "Flip board", "Analysis board"),
    )
    verdict_li = evaluate_fair_play_snapshot(
        snap_spectator_li,
        lambda p, m, gid: RemoteGameStatus(
            platform=p,
            game_id=gid,
            is_finished=False,
            is_rated=True,
            player_usernames=("hikaru", "magnus"),
        ),
    )
    assert verdict_li.blocked is False


def test_scenario_5_youtube_video_or_offline_app_never_blocked() -> None:
    snap_yt = BrowserDomSnapshot(
        hwnd=108,
        window_title="Top 10 Ranked Chess Games - YouTube - Brave",
        window_class="Chrome_WidgetWin_1",
        url="https://www.youtube.com/watch?v=abc123xyz",
        control_labels=("Play", "Mute", "Share"),
    )
    assert evaluate_fair_play_snapshot(snap_yt).blocked is False
    assert evaluate_fair_play_snapshot(None).blocked is False


@pytest.mark.parametrize(
    ("url", "controls", "classes"),
    [
        (
            "https://www.chess.com/game/190163532634",
            ("Hòa cờ", "Chấp nhận thua"),
            ("draw-button-component", "resign-button-component"),
        ),
        (
            "https://www.chess.com/game/190163532634",
            (),
            ("resign-button-component_08ae8e4",),
        ),
        ("https://www.chess.com/game/live/555666777", ("Draw", "Resign", "New Game"), ()),
        ("https://www.chess.com/vi/game/live/555666777", ("Hòa", "Đầu hàng"), ()),
        ("https://www.chess.com/play/online", ("Abort",), ()),
        ("https://www.chess.com/play/online", ("Huỷ ván",), ()),
        ("https://www.chess.com/variants/custom", ("Resign",), ()),
        ("https://lichess.org/llYKEQff", ("\ue041 Offer draw", "\ue042 Resign", "Analysis board"), ()),
        ("https://lichess.org//llYKEQff", (), ("fbt resign",)),
        ("https://lichess.org/simul/AbCdEfGh", ("Resign",), ()),
        ("https://lichess.org/llYKEQff", ("Huỷ bỏ ván cờ",), ()),
        ("https://lichess.org/llYKEQff", ("Đề nghị hoà", "Đầu hàng"), ()),
    ],
)
def test_scenario_6_active_human_pvp_match_is_blocked(
    url: str,
    controls: tuple[str, ...],
    classes: tuple[str, ...],
) -> None:
    snap_live_pvp = BrowserDomSnapshot(
        hwnd=109,
        window_title="Chơi Cờ vua trực tuyến MIỄN PHÍ - Ván cờ 2 người chơi - Chess.com",
        window_class="Chrome_WidgetWin_1",
        url=url,
        control_labels=controls,
        control_classes=classes,
    )
    verdict = evaluate_fair_play_snapshot(
        snap_live_pvp,
        lambda p, m, gid: RemoteGameStatus(
            platform=p, game_id=gid, is_finished=False, is_rated=True
        ),
    )
    assert verdict.blocked is True
    assert "Fair-Play" in verdict.reason


def test_normalize_control_label_handles_pua_icons_and_vietnamese_tones() -> None:
    assert normalize_control_label("\ue040  Resign ") == "resign"
    assert normalize_control_label("Huỷ bỏ ván cờ") == "hủy bỏ ván cờ"
    assert normalize_control_label("Đề nghị hoà") == "đề nghị hòa"


# ---------------------------------------------------------------------------
# 3. Security Audit Hardening Tests ([CRITICAL-02/03/04], [HIGH-03/06/07])
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_val", ["0", "false", "off", "no", "", "1"])
@pytest.mark.parametrize(
    "fake_exe",
    [
        r"C:\Games\duckchess.exe",
        r"C:\Users\Public\renamed_helper.exe",
        r"C:\Temp\notepad.exe",
    ],
)
def test_critical_02_force_fair_play_edition_cannot_be_disabled_by_env_or_rename(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str,
    fake_exe: str,
) -> None:
    monkeypatch.setattr(_build_edition, "FORCE_FAIR_PLAY_EDITION", True)
    monkeypatch.setattr(fair_play_module, "FORCE_FAIR_PLAY_EDITION", True)
    monkeypatch.setenv("CHESSAI_FAIR_PLAY_GUARD", env_val)
    monkeypatch.setattr(sys, "executable", fake_exe)

    assert is_fair_play_edition() is True
    guard = create_fair_play_guard()
    try:
        assert isinstance(guard, FairPlayGuard)
    finally:
        guard.close()


def test_critical_02_standard_edition_ignores_exe_name_and_allows_env_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_build_edition, "FORCE_FAIR_PLAY_EDITION", False)
    monkeypatch.setattr(fair_play_module, "FORCE_FAIR_PLAY_EDITION", False)
    monkeypatch.delenv("CHESSAI_FAIR_PLAY_GUARD", raising=False)

    # Executable filename containing "anti" is NOT used as a security boundary when FORCE is False
    monkeypatch.setattr(sys, "executable", r"C:\Apps\duckchessanti.exe")
    assert is_fair_play_edition() is False
    noop_guard = create_default_fair_play_guard()
    assert isinstance(noop_guard, NoOpFairPlayGuard)
    noop_guard.close()
    noop_guard.close()  # idempotent

    # Explicit opt-in via CHESSAI_FAIR_PLAY_GUARD=1 works for testing
    monkeypatch.setenv("CHESSAI_FAIR_PLAY_GUARD", "true")
    assert is_fair_play_edition() is True


def test_critical_03_single_persistent_uia_worker_and_clean_close() -> None:
    calls: list[tuple[int, int, int, int]] = []
    worker_thread_ids: set[int] = set()

    class StubInspector:
        def has_any_visible_browser_window(self) -> bool:
            return False

        def inspect_region(
            self, left: int, top: int, width: int, height: int, **_kwargs: Any
        ) -> list[BrowserDomSnapshot]:
            calls.append((left, top, width, height))
            worker_thread_ids.add(threading.get_ident())
            return []

    inspector = WindowsBrowserInspector()
    assert not hasattr(inspector, "_tls")

    guard = FairPlayGuard(
        inspector=StubInspector(),  # type: ignore[arg-type]
        check_interval_sec=0.02,
    )
    try:
        # Lazy startup: worker thread not created before first check_region
        assert guard._worker_thread is None

        for idx in range(6):
            verdict = guard.check_region(10, 20, 300, 300, force=(idx % 2 == 0))
            assert verdict.blocked is False
            time.sleep(0.025)

        worker = guard._worker_thread
        assert worker is not None
        assert worker.is_alive()
        # Every single inspection ran on the exact same single persistent worker thread
        assert len(worker_thread_ids) == 1
        assert len(calls) >= 3
    finally:
        worker_ref = guard._worker_thread
        guard.close()
        guard.close()  # idempotent second close

    if worker_ref is not None:
        assert not worker_ref.is_alive()


def test_critical_04_fail_closed_on_unreadable_url_and_background_youtube_allowed() -> None:
    # 1. Browser overlapping scan region with unreadable URL (F11 / Popup / Admin UIPI / Disabled A11y)
    snap_overlapping_unreadable = BrowserDomSnapshot(
        hwnd=301,
        window_title="Google Chrome",
        window_class="Chrome_WidgetWin_1",
        url=None,
        exe_name="chrome.exe",
        overlaps_region=True,
        url_unreadable=True,
    )
    verdict_overlap = evaluate_fair_play_snapshot(snap_overlapping_unreadable)
    assert verdict_overlap.blocked is True
    assert verdict_overlap.reason == FAIR_PLAY_UNREADABLE_URL_MESSAGE

    # 2. Non-overlapping browser window with chess title & unreadable URL -> fail-closed
    snap_chess_title_unreadable = BrowserDomSnapshot(
        hwnd=302,
        window_title="Chess.com - Play Chess Online - Google Chrome",
        window_class="Chrome_WidgetWin_1",
        url=None,
        exe_name="chrome.exe",
        overlaps_region=False,
        has_chess_title=True,
        url_unreadable=True,
    )
    verdict_chess_title = evaluate_fair_play_snapshot(snap_chess_title_unreadable)
    assert verdict_chess_title.blocked is True
    assert verdict_chess_title.reason == FAIR_PLAY_UNREADABLE_URL_MESSAGE

    # 3. Candidate PvP URL with disabled renderer accessibility (dom_unreadable=True) -> fail-closed
    snap_disabled_a11y = BrowserDomSnapshot(
        hwnd=303,
        window_title="Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/live/190163532634",
        exe_name="chrome.exe",
        overlaps_region=True,
        dom_unreadable=True,
    )
    verdict_dom_empty = evaluate_fair_play_snapshot(snap_disabled_a11y)
    assert verdict_dom_empty.blocked is True
    assert verdict_dom_empty.reason == FAIR_PLAY_UNREADABLE_URL_MESSAGE

    # 4. Background non-overlapping "YouTube - Google Chrome" with no URL does NOT block
    snap_bg_youtube = BrowserDomSnapshot(
        hwnd=304,
        window_title="YouTube - Google Chrome",
        window_class="Chrome_WidgetWin_1",
        url=None,
        exe_name="chrome.exe",
        overlaps_region=False,
        has_chess_title=False,
        url_unreadable=False,
    )
    assert evaluate_fair_play_snapshot(snap_bg_youtube).blocked is False


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 64-bit ctypes test")
def test_high_03_win32_64bit_signatures_and_large_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(fair_play_module._USER32, ctypes.WinDLL)
    assert isinstance(fair_play_module._KERNEL32, ctypes.WinDLL)
    assert isinstance(fair_play_module._OLE32, ctypes.WinDLL)
    assert isinstance(fair_play_module._OLEAUT32, ctypes.WinDLL)

    assert fair_play_module._USER32.GetTopWindow.restype == wintypes.HWND
    assert fair_play_module._GET_WINDOW_LONG_PTR.restype == ctypes.c_ssize_t
    assert fair_play_module._KERNEL32.OpenProcess.restype == wintypes.HANDLE
    assert fair_play_module._KERNEL32.CloseHandle.argtypes == [wintypes.HANDLE]

    # Verify 64-bit HANDLE > 0x7FFFFFFF works without truncation and always calls CloseHandle
    large_handle = 0x00000001_8000BEEF
    closed_handles: list[int] = []

    monkeypatch.setattr(
        fair_play_module._KERNEL32,
        "OpenProcess",
        lambda access, inherit, pid: large_handle,
    )

    def fake_query_image(
        handle: int, flags: int, buf: Any, size_ptr: Any
    ) -> int:
        assert handle == large_handle
        buf.value = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        return 1

    monkeypatch.setattr(
        fair_play_module._KERNEL32,
        "QueryFullProcessImageNameW",
        fake_query_image,
    )
    monkeypatch.setattr(
        fair_play_module._KERNEL32,
        "CloseHandle",
        lambda h: (closed_handles.append(h), 1)[1],
    )

    inspector = WindowsBrowserInspector()
    exe = inspector._get_process_exe_name(999_123)
    assert exe == "chrome.exe"
    assert closed_handles == [large_handle]


def test_high_06c_offscreen_controls_and_2000_element_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspector = WindowsBrowserInspector()
    assert inspector._MAX_INTERACTIVE_CONTROLS == 2000

    # Simulate an interactive controls array of 1300 elements where element #1250
    # is an offscreen "Resign" button (scrolled below viewport fold).
    total_elements = 1300
    target_idx = 1250

    def fake_com_vcall(
        obj: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any
    ) -> Any:
        # scope_elem->FindAllBuildCache (slot 8)
        if slot == 8:
            def _find_all(_self: Any, _scope: int, _cond: Any, _cache: Any, out_arr: Any) -> int:
                ctypes.cast(out_arr, ctypes.POINTER(ctypes.c_void_p))[0] = 0xAA00
                return 0
            return _find_all
        # arr->get_Length (slot 3)
        if slot == 3:
            def _get_len(_self: Any, out_len: Any) -> int:
                ctypes.cast(out_len, ctypes.POINTER(ctypes.c_int))[0] = total_elements
                return 0
            return _get_len
        # arr->GetElement (slot 4)
        if slot == 4:
            def _get_elem(_self: Any, idx: int, out_item: Any) -> int:
                ctypes.cast(out_item, ctypes.POINTER(ctypes.c_void_p))[0] = 0x10000 + idx
                return 0
            return _get_elem
        # IUnknown::Release (slot 2)
        if slot == 2:
            return lambda _self: 0
        raise AssertionError(f"Unexpected vtable slot {slot}")

    def fake_read_bool(
        elem: ctypes.c_void_p, prop_id: int, *, cached: bool = False
    ) -> bool:
        if prop_id == WindowsBrowserInspector._UIA_IsOffscreenPropertyId:
            return True  # ALL elements marked offscreen!
        if prop_id == WindowsBrowserInspector._UIA_IsEnabledPropertyId:
            return True
        return False

    def fake_read_bstr(
        elem: ctypes.c_void_p, prop_id: int, *, cached: bool = False
    ) -> str:
        idx = (elem.value or 0) - 0x10000
        if prop_id == WindowsBrowserInspector._UIA_NamePropertyId:
            return "Resign" if idx == target_idx else f"Move {idx}"
        return ""

    monkeypatch.setattr(fair_play_module, "_com_vcall", fake_com_vcall)
    monkeypatch.setattr(WindowsBrowserInspector, "_read_bool_prop", staticmethod(fake_read_bool))
    monkeypatch.setattr(WindowsBrowserInspector, "_read_bstr_prop", staticmethod(fake_read_bstr))

    labels, _classes = inspector._collect_interactive_controls(
        ctypes.c_void_p(0x9900),
        ctypes.c_void_p(0x9901),
        ctypes.c_void_p(0x9902),
    )
    assert "Resign" in labels
    assert len(labels) == total_elements


def test_high_06d_cold_cache_first_tick_blocks_synchronously_and_sweeps_all_browsers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate OBS Projector window at scan region (0..500, 0..500) + Chrome PvP window on second monitor (1920..3840)
    obs_win = _VisibleWindowInfo(
        hwnd=0x1001,
        pid=4100,
        window_class="Qt653QWindowIcon",
        window_title="Windowed Projector (Source) - OBS",
        exe_name="obs64.exe",
        left=0,
        top=0,
        right=600,
        bottom=600,
        is_browser=False,
        has_chess_title=False,
    )
    chrome_pvp_win = _VisibleWindowInfo(
        hwnd=0x00000001_80002222,
        pid=5200,
        window_class="Chrome_WidgetWin_1",
        window_title="YouTube - Google Chrome",  # even if attacker renamed document.title!
        exe_name="chrome.exe",
        left=1920,
        top=0,
        right=3840,
        bottom=1080,
        is_browser=True,
        has_chess_title=False,
    )

    inspector = WindowsBrowserInspector()
    monkeypatch.setattr(
        inspector,
        "_enumerate_visible_windows",
        lambda: [obs_win, chrome_pvp_win],
    )
    monkeypatch.setattr(
        inspector,
        "_inspect_browser_window",
        lambda win, **_kw: BrowserDomSnapshot(
            hwnd=win.hwnd,
            window_title=win.window_title,
            window_class=win.window_class,
            url="https://www.chess.com/game/live/190163532634",
            control_labels=("Resign", "Offer draw"),
            exe_name=win.exe_name,
            overlaps_region=False,
        ),
    )

    class StubRemoteClient:
        def get_status(self, platform: str, match_type: str, game_id: str) -> RemoteGameStatus:
            return RemoteGameStatus(
                platform="chesscom",
                game_id=game_id,
                is_finished=False,
                is_bot_game=False,
            )

    guard = FairPlayGuard(
        inspector=inspector,
        remote_client=StubRemoteClient(),  # type: ignore[arg-type]
        check_interval_sec=5.0,
    )
    try:
        # Cold-cache tick #1 (force=False!) MUST wait synchronously and block immediately
        first_tick = guard.check_region(50, 50, 400, 400, force=False)
        assert first_tick.blocked is True
        assert first_tick.reason == FAIR_PLAY_BLOCK_MESSAGE
    finally:
        guard.close()


def test_high_06d_multipoint_overlap_catches_browser_when_center_pixel_is_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Small notepad covers ONLY the center pixel (250, 250), while F11 unreadable Chrome covers the rest of (50..450, 50..450)
    small_blocker = _VisibleWindowInfo(
        hwnd=0x2001,
        pid=6100,
        window_class="Notepad",
        window_title="Untitled - Notepad",
        exe_name="notepad.exe",
        left=180,
        top=180,
        right=330,
        bottom=330,
        is_browser=False,
        has_chess_title=False,
    )
    chrome_f11 = _VisibleWindowInfo(
        hwnd=0x2002,
        pid=6200,
        window_class="Chrome_WidgetWin_1",
        window_title="Google Chrome",
        exe_name="chrome.exe",
        left=0,
        top=0,
        right=1920,
        bottom=1080,
        is_browser=True,
        has_chess_title=False,
    )

    inspector = WindowsBrowserInspector()
    monkeypatch.setattr(
        inspector,
        "_enumerate_visible_windows",
        lambda: [small_blocker, chrome_f11],
    )

    observed_overlaps: list[bool] = []

    def fake_inspect_browser(
        win: _VisibleWindowInfo, *, overlaps_region: bool, **_kw: Any
    ) -> BrowserDomSnapshot:
        observed_overlaps.append(overlaps_region)
        return BrowserDomSnapshot(
            hwnd=win.hwnd,
            window_title=win.window_title,
            window_class=win.window_class,
            url=None,
            exe_name=win.exe_name,
            overlaps_region=overlaps_region,
            url_unreadable=overlaps_region,
        )

    monkeypatch.setattr(inspector, "_inspect_browser_window", fake_inspect_browser)

    snapshots = inspector.inspect_region(50, 50, 400, 400, _own_session=True)
    assert len(snapshots) == 1
    assert observed_overlaps == [True]
    assert evaluate_fair_play_snapshot(snapshots[0]).blocked is True


def test_high_07_hung_browser_and_worker_timeout_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Hung browser detected via IsHungAppWindow / SendMessageTimeoutW -> never touches UIA ElementFromHandle
    hung_chrome = _VisibleWindowInfo(
        hwnd=0x3001,
        pid=7100,
        window_class="Chrome_WidgetWin_1",
        window_title="Chess.com - Google Chrome",
        exe_name="chrome.exe",
        left=0,
        top=0,
        right=1200,
        bottom=900,
        is_browser=True,
        has_chess_title=True,
    )
    inspector = WindowsBrowserInspector()
    monkeypatch.setattr(inspector, "_enumerate_visible_windows", lambda: [hung_chrome])
    monkeypatch.setattr(inspector, "_probe_window_responsiveness", lambda _hwnd: "hung")

    # Pass uia_state=None: if it didn't detect hung first, it would return url_unreadable instead of is_hung
    snaps = inspector.inspect_region(100, 100, 400, 400, uia_state=None, _own_session=True)
    assert len(snaps) == 1
    assert snaps[0].is_hung is True
    verdict = evaluate_fair_play_snapshot(snaps[0])
    assert verdict.blocked is True
    assert verdict.reason == FAIR_PLAY_HUNG_BROWSER_MESSAGE

    # 2. UIA worker timeout (> uia_timeout_sec) while browser is visible fails closed without freezing caller
    release_stuck = threading.Event()

    class WedgedInspector:
        def has_any_visible_browser_window(self) -> bool:
            return True

        def inspect_region(
            self, left: int, top: int, width: int, height: int, **_kw: Any
        ) -> list[BrowserDomSnapshot]:
            release_stuck.wait(timeout=2.0)
            return []

    guard = FairPlayGuard(
        inspector=WedgedInspector(),  # type: ignore[arg-type]
        uia_timeout_sec=0.12,
    )
    try:
        t0 = time.monotonic()
        timeout_verdict = guard.check_region(0, 0, 500, 500)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert timeout_verdict.blocked is True
        assert timeout_verdict.reason == FAIR_PLAY_HUNG_BROWSER_MESSAGE
    finally:
        release_stuck.set()
        guard.close()


# ---------------------------------------------------------------------------
# 3b. Round 2 Hardening Tests ([HIGH-03] & [MEDIUM-02])
# ---------------------------------------------------------------------------


def test_round2_high_03_aabb_overlap_catches_small_440x400_window_in_1920x1080_blind_spot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small 440x400 browser placed at (500, 120, 940, 520) falls strictly between all 13 old sample points."""

    small_browser = _VisibleWindowInfo(
        hwnd=0x4101,
        pid=8100,
        window_class="Chrome_WidgetWin_1",
        window_title="Notes - Google Chrome",
        exe_name="chrome.exe",
        left=500,
        top=120,
        right=940,
        bottom=520,
        is_browser=True,
        has_chess_title=False,
    )
    # Confirm this rectangle truly missed all 13 legacy sample points
    legacy_pts = fair_play_module._build_region_sample_points(0, 0, 1920, 1080)
    assert not any(
        small_browser.left <= px < small_browser.right
        and small_browser.top <= py < small_browser.bottom
        for px, py in legacy_pts
    )

    inspector = WindowsBrowserInspector()
    monkeypatch.setattr(inspector, "_enumerate_visible_windows", lambda: [small_browser])

    observed: list[tuple[bool, int, int]] = []

    def fake_inspect(
        win: _VisibleWindowInfo,
        *,
        focus_x: int,
        focus_y: int,
        overlaps_region: bool,
        **_kw: Any,
    ) -> BrowserDomSnapshot:
        observed.append((overlaps_region, focus_x, focus_y))
        return BrowserDomSnapshot(
            hwnd=win.hwnd,
            window_title=win.window_title,
            window_class=win.window_class,
            url="https://www.chess.com/game/live/190163532634",
            control_labels=("Resign",),
            exe_name=win.exe_name,
            overlaps_region=overlaps_region,
        )

    monkeypatch.setattr(inspector, "_inspect_browser_window", fake_inspect)

    snaps = inspector.inspect_region(0, 0, 1920, 1080, _own_session=True)
    assert len(snaps) == 1
    assert snaps[0].overlaps_region is True
    assert observed == [(True, 720, 320)]
    assert evaluate_fair_play_snapshot(snaps[0]).blocked is True


def test_round2_high_03_monitor2_admin_or_f11_spoofed_title_fails_closed_while_youtube_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monitor 2 (x=2200) browser with spoofed 'Notes' title fails closed on Admin/F11/Hung, allows YouTube."""

    mon2_browser = _VisibleWindowInfo(
        hwnd=0x4201,
        pid=8200,
        window_class="Chrome_WidgetWin_1",
        window_title="Notes - Google Chrome",
        exe_name="chrome.exe",
        left=2200,
        top=100,
        right=3400,
        bottom=900,
        is_browser=True,
        has_chess_title=False,
    )
    inspector = WindowsBrowserInspector()
    monkeypatch.setattr(inspector, "_enumerate_visible_windows", lambda: [mon2_browser])

    # 1. Monitor 2 browser running as Administrator (UIPI access_denied) -> blocked=True
    monkeypatch.setattr(
        inspector, "_probe_window_responsiveness", lambda _hwnd: "access_denied"
    )
    snaps_admin = inspector.inspect_region(0, 0, 1920, 1080, uia_state=None, _own_session=True)
    assert len(snaps_admin) == 1
    assert snaps_admin[0].overlaps_region is False
    assert snaps_admin[0].url_unreadable is True
    verdict_admin = evaluate_fair_play_snapshot(snaps_admin[0])
    assert verdict_admin.blocked is True
    assert verdict_admin.reason == FAIR_PLAY_UNREADABLE_URL_MESSAGE

    # 2. Monitor 2 browser in F11 / disabled a11y (url empty even after lazy wakeup) -> blocked=True
    monkeypatch.setattr(inspector, "_probe_window_responsiveness", lambda _hwnd: "ok")
    wakeup_points: list[tuple[int, int]] = []
    fake_state = fair_play_module._UiaComState(
        uia=ctypes.c_void_p(0x5001),
        cond_url=ctypes.c_void_p(0x5002),
        cond_ctrl=ctypes.c_void_p(0x5003),
        cond_doc=ctypes.c_void_p(0x5004),
        cache_req=ctypes.c_void_p(0x5005),
    )

    def fake_vcall(
        obj: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any
    ) -> Any:
        if slot == 6:  # ElementFromHandle
            def _elem_from_hwnd(_self: Any, _hwnd: Any, out_root: Any) -> int:
                ctypes.cast(out_root, ctypes.POINTER(ctypes.c_void_p))[0] = 0x6001
                return 0
            return _elem_from_hwnd
        if slot == 2:  # Release
            return lambda _self: 0
        raise AssertionError(f"Unexpected vtable slot {slot}")

    monkeypatch.setattr(fair_play_module, "_com_vcall", fake_vcall)
    monkeypatch.setattr(
        inspector,
        "_wakeup_lazy_accessibility",
        lambda _uia, px, py, delay_sec=0.12: wakeup_points.append((px, py)),
    )
    monkeypatch.setattr(
        inspector,
        "_select_best_document",
        lambda _root, _cond, _fx, _fy: (ctypes.c_void_p(), "", ""),
    )
    monkeypatch.setattr(inspector, "_read_address_bar_url", lambda _root, _cond: "")

    snaps_f11 = inspector.inspect_region(
        0, 0, 1920, 1080, uia_state=fake_state, _own_session=True
    )
    assert wakeup_points == [(2800, 500)]
    assert snaps_f11[0].url_unreadable is True
    verdict_f11 = evaluate_fair_play_snapshot(snaps_f11[0])
    assert verdict_f11.blocked is True
    assert verdict_f11.reason == FAIR_PLAY_UNREADABLE_URL_MESSAGE

    # 3. Normal Monitor 2 browser with readable YouTube URL -> allowed (blocked=False)
    monkeypatch.setattr(
        inspector,
        "_read_address_bar_url",
        lambda _root, _cond: "https://www.youtube.com/watch?v=123",
    )
    snaps_yt = inspector.inspect_region(
        0, 0, 1920, 1080, uia_state=fake_state, _own_session=True
    )
    assert snaps_yt[0].url == "https://www.youtube.com/watch?v=123"
    assert snaps_yt[0].url_unreadable is False
    assert evaluate_fair_play_snapshot(snaps_yt[0]).blocked is False


def test_round2_medium_02_disabled_controls_and_multilingual_labels_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled (IsEnabled=False) Resign button and JA/KO/ZH/RU/ES/TR/AR controls are detected."""

    inspector = WindowsBrowserInspector()

    def fake_com_vcall(
        obj: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any
    ) -> Any:
        if slot == 8:
            def _find_all(_self: Any, _scope: int, _cond: Any, _cache: Any, out_arr: Any) -> int:
                ctypes.cast(out_arr, ctypes.POINTER(ctypes.c_void_p))[0] = 0xBB00
                return 0
            return _find_all
        if slot == 3:
            def _get_len(_self: Any, out_len: Any) -> int:
                ctypes.cast(out_len, ctypes.POINTER(ctypes.c_int))[0] = 2
                return 0
            return _get_len
        if slot == 4:
            def _get_elem(_self: Any, idx: int, out_item: Any) -> int:
                ctypes.cast(out_item, ctypes.POINTER(ctypes.c_void_p))[0] = 0x20000 + idx
                return 0
            return _get_elem
        if slot == 2:
            return lambda _self: 0
        raise AssertionError(f"Unexpected vtable slot {slot}")

    # ALL controls report IsEnabled == False!
    monkeypatch.setattr(fair_play_module, "_com_vcall", fake_com_vcall)
    monkeypatch.setattr(
        WindowsBrowserInspector,
        "_read_bool_prop",
        staticmethod(lambda _elem, _prop, *, cached=False: False),
    )
    monkeypatch.setattr(
        WindowsBrowserInspector,
        "_read_bstr_prop",
        staticmethod(
            lambda elem, prop, *, cached=False: (
                ("Resign" if (elem.value or 0) == 0x20000 else "Offer draw")
                if prop == WindowsBrowserInspector._UIA_NamePropertyId
                else ""
            )
        ),
    )

    labels, _classes = inspector._collect_interactive_controls(
        ctypes.c_void_p(0x9900),
        ctypes.c_void_p(0x9901),
        ctypes.c_void_p(0x9902),
    )
    assert labels == ("Resign", "Offer draw")

    for foreign_ctrl in (
        "投了",
        "引き分け",
        "기권",
        "무승부",
        "认输",
        "認輸",
        "求和",
        "сдаться",
        "ничья",
        "rendirse",
        "tablas",
        "terk",
        "İptal",
        "poddaj",
        "abbandona",
        "menyerah",
        "opgeven",
        "aufgeben",
        "abandonner",
        "desistir",
        "استسلام",
        "تعادل",
    ):
        assert has_active_player_controls((foreign_ctrl,)) is True, foreign_ctrl
        snap = BrowserDomSnapshot(
            hwnd=501,
            window_title="Chess.com",
            window_class="Chrome_WidgetWin_1",
            url="https://www.chess.com/game/live/190163532634",
            control_labels=(foreign_ctrl,),
        )
        assert evaluate_fair_play_snapshot(snap).blocked is True


def test_round2_medium_02_remote_ongoing_pvp_with_stripped_or_empty_dom_blocks_by_default() -> None:
    """When Stage 2 confirms remote_ongoing=True, stripped/empty DOM controls without spectator markers MUST block."""

    # 1. Stripped Resign/Draw leaving only generic board buttons (and global 'Watch' nav link)
    snap_stripped = BrowserDomSnapshot(
        hwnd=510,
        window_title="Chess: PlayerA vs PlayerB - Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/live/190163532634",
        control_labels=("Watch", "Flip Board", "Settings", "Share", "Chat"),
    )
    verdict_live = evaluate_fair_play_snapshot(
        snap_stripped,
        lambda p, m, gid: RemoteGameStatus(
            platform=p, game_id=gid, is_finished=False, is_bot_game=False, is_rated=True
        ),
    )
    assert verdict_live.blocked is True
    assert verdict_live.reason == FAIR_PLAY_BLOCK_MESSAGE

    # 2. Chess.com /callback/live/game/<id> returning 404 (is_finished=None) on ongoing live game with stripped DOM
    verdict_cc_404 = evaluate_fair_play_snapshot(
        snap_stripped,
        lambda p, m, gid: RemoteGameStatus(
            platform=p, game_id=gid, is_finished=None, is_bot_game=False
        ),
    )
    assert verdict_cc_404.blocked is True
    assert verdict_cc_404.reason == FAIR_PLAY_BLOCK_MESSAGE

    # 3. Completely empty control_labels on ongoing Lichess PvP game
    snap_empty_controls = BrowserDomSnapshot(
        hwnd=511,
        window_title="● Your turn • Opponent (1750) • lichess.org",
        window_class="Chrome_WidgetWin_1",
        url="https://lichess.org/AbCd1234",
        control_labels=(),
    )
    verdict_li = evaluate_fair_play_snapshot(
        snap_empty_controls,
        lambda p, m, gid: RemoteGameStatus(
            platform=p, game_id=gid, is_finished=False, is_bot_game=False
        ),
    )
    assert verdict_li.blocked is True
    assert verdict_li.reason == FAIR_PLAY_BLOCK_MESSAGE

    # 4. [Round-3 MEDIUM-01] Chess.com 'Watch Live' / bare 'Spectators' nav links + spoofed
    #    document.title = 'Spectating' MUST NOT bypass ongoing PvP when Resign/Draw are hidden!
    snap_watch_live_nav = BrowserDomSnapshot(
        hwnd=512,
        window_title="Spectating - Chess.com",
        document_title="Spectating Live Match",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/live/190163532634",
        control_labels=("Watch Live", "Spectators", "Flip Board", "Settings"),
    )
    verdict_nav = evaluate_fair_play_snapshot(
        snap_watch_live_nav,
        lambda p, m, gid: RemoteGameStatus(
            platform=p,
            game_id=gid,
            is_finished=False,
            is_bot_game=False,
            player_usernames=("duckconvitn", "ptdrew314"),
        ),
    )
    assert verdict_nav.blocked is True

    # 5. [Round-3 MEDIUM-01] Even if fake 'Observers (42)' or 'Analysis board' exists in DOM,
    #    matching participant username in DOM OR 12-char Lichess participant token URL MUST block!
    snap_player_with_observer_badge = BrowserDomSnapshot(
        hwnd=513,
        window_title="Chess.com",
        window_class="Chrome_WidgetWin_1",
        url="https://www.chess.com/game/live/190163532634",
        control_labels=("duckconvitn", "duckconvitn", "ptdrew314", "Observers (42)", "Flip Board"),
        control_classes=(
            "nav-link-component",
            "user-username-component",
            "user-username-component",
            "observers-count",
        ),
        non_card_control_labels=("duckconvitn", "Observers (42)", "Flip Board"),
    )
    verdict_participant_dom = evaluate_fair_play_snapshot(
        snap_player_with_observer_badge,
        lambda p, m, gid: RemoteGameStatus(
            platform=p,
            game_id=gid,
            is_finished=False,
            is_bot_game=False,
            player_usernames=("duckconvitn", "ptdrew314"),
        ),
    )
    assert verdict_participant_dom.blocked is True

    snap_lichess_12char_player = BrowserDomSnapshot(
        hwnd=514,
        window_title="Spectating • lichess.org",
        document_title="Spectating",
        window_class="Chrome_WidgetWin_1",
        url="https://lichess.org/AbCd1234XyZw",
        control_labels=("Flip board", "Analysis board"),
    )
    verdict_li_12 = evaluate_fair_play_snapshot(
        snap_lichess_12char_player,
        lambda p, m, gid: RemoteGameStatus(
            platform=p,
            game_id=gid,
            is_finished=False,
            is_bot_game=False,
            player_usernames=("playerone", "playertwo"),
        ),
    )
    assert verdict_li_12.blocked is True


# ---------------------------------------------------------------------------
# 4. DesktopMainWindow + Worker Integration Tests
# ---------------------------------------------------------------------------


def test_main_window_clears_overlay_and_shows_banner_when_fair_play_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance() or QApplication([])

    class StubLiveWorker:
        def __init__(self, _config: object) -> None:
            from app.desktop.worker import DesktopWorkerSignals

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

        def close(self) -> None:
            pass

    monkeypatch.setattr(desktop_main, "DesktopAnalyzerWorker", StubLiveWorker)
    monkeypatch.setattr(play_tab_module, "SnapshotPlayWorker", StubSnapshotWorker)

    window = desktop_main.DesktopMainWindow(auto_check_updates=False)
    try:
        window.show()
        window._current_orientation = "white"
        window._region_detected(100, 100, 480, 480)
        window._state_changed(
            {
                "fen": chess.STARTING_FEN,
                "board_fen": chess.STARTING_BOARD_FEN,
                "last_move": None,
                "turn": "white",
                "orientation": "white",
                "fullmove_number": 1,
            }
        )
        window._analysis_ready(
            {
                "fen": chess.STARTING_FEN,
                "suggestions": [{"move": "e2e4", "category": "best"}],
                "evaluation": {"type": "cp", "value": 30},
            }
        )
        app.processEvents()
        assert window._latest_suggestions != []

        # Trigger Fair-Play block
        window._worker.signals.fair_play_changed.emit(True, FAIR_PLAY_BLOCK_MESSAGE)
        app.processEvents()

        assert window._fair_play_blocked is True
        assert not window.fair_play_banner.isHidden()
        assert window._latest_suggestions == []
        assert window.board._candidate_moves == []
        if window._overlay is not None:
            assert not window._overlay.isVisible()

        # Late Stockfish result arriving while blocked MUST be dropped
        window._analysis_ready(
            {
                "fen": chess.STARTING_FEN,
                "suggestions": [{"move": "d2d4", "category": "best"}],
                "evaluation": {"type": "cp", "value": 25},
            }
        )
        app.processEvents()
        assert window._latest_suggestions == []
        assert window.board._candidate_moves == []

        # Unlock when game ends or user switches to Analysis/Bot tab
        window._worker.signals.fair_play_changed.emit(False, "")
        app.processEvents()
        assert window._fair_play_blocked is False
        assert window.fair_play_banner.isHidden()
    finally:
        window.shutdown_for_quit()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_worker_blocks_sync_during_pvp_and_unlocks_when_match_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance() or QApplication([])

    board_img = np.zeros((320, 320, 3), dtype=np.uint8)
    for r in range(8):
        for c in range(8):
            color = (235, 236, 208) if (r + c) % 2 == 0 else (86, 148, 115)
            y0, y1 = r * 40, (r + 1) * 40
            x0, x1 = c * 40, (c + 1) * 40
            board_img[y0:y1, x0:x1] = color

    class ToggleFairPlayGuard(FairPlayGuard):
        def __init__(self) -> None:
            self.blocked = True

        def reset_cache(self) -> None:
            pass

        def check_region(
            self,
            left: int,
            top: int,
            width: int,
            height: int,
            *,
            force: bool = False,
        ) -> FairPlayVerdict:
            if self.blocked:
                return FairPlayVerdict(
                    blocked=True,
                    reason=FAIR_PLAY_BLOCK_MESSAGE,
                    platform="chesscom",
                    url="https://www.chess.com/game/live/12345",
                )
            return FairPlayVerdict(blocked=False)

    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_monitors",
        staticmethod(
            lambda _cap: [
                ({"left": 0, "top": 0, "width": 320, "height": 320}, board_img)
            ]
        ),
    )
    monkeypatch.setattr(
        DesktopAnalyzerWorker,
        "_grab_live",
        staticmethod(lambda _cap, _reg: board_img),
    )

    guard = ToggleFairPlayGuard()
    config = Settings(
        calibration_path=tmp_path / "cal.npz",
        stockfish_path=Path("nonexistent-stockfish"),
    )
    events: list[tuple[bool, str]] = []
    analyses: list[dict[str, object]] = []

    worker = DesktopAnalyzerWorker(config, fair_play_guard=guard)
    worker.signals.fair_play_changed.connect(
        lambda blocked, reason: events.append((blocked, reason))
    )
    worker.signals.analysis_ready.connect(analyses.append)
    try:
        worker.sync_game()
        deadline = cv2.getTickCount() + int(3.0 * cv2.getTickFrequency())
        while not events and cv2.getTickCount() < deadline:
            app.processEvents()

        assert events and events[-1][0] is True
        assert "Fair-Play" in events[-1][1]
        assert analyses == []

        # Simulate match ending -> Fair-Play Guard unlocks automatically
        guard.blocked = False
        deadline = cv2.getTickCount() + int(3.0 * cv2.getTickFrequency())
        while (
            len(events) < 2 or events[-1][0] is not False
        ) and cv2.getTickCount() < deadline:
            app.processEvents()

        assert events[-1] == (False, "")
    finally:
        worker.close()
        guard.close()
