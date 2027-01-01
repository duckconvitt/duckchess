from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import json
import os
import posixpath
import queue
import re
import sys
import threading
import time
from typing import Any, Callable, Literal
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from app.desktop import _build_edition
from app.desktop._build_edition import FORCE_FAIR_PLAY_EDITION


FAIR_PLAY_BLOCK_MESSAGE = (
    "Phát hiện đang đấu trực tuyến với người thật (Fair-Play Guard) — "
    "tạm ngắt quét và ẩn gợi ý. duckchess chỉ hỗ trợ Đánh với Bot, "
    "Bàn phân tích và Xem lại ván đấu đã kết thúc."
)

FAIR_PLAY_UNREADABLE_URL_MESSAGE = (
    "Tạm dừng gợi ý (Fair-Play): Không thể xác thực thanh địa chỉ URL của trình duyệt "
    "(vui lòng thoát F11/Popup và không chạy trình duyệt bằng quyền Administrator)."
)

FAIR_PLAY_HUNG_BROWSER_MESSAGE = (
    "Tạm dừng gợi ý (Fair-Play): Trình duyệt không phản hồi."
)

BROWSER_WINDOW_CLASSES = frozenset(
    {
        "Chrome_WidgetWin_0",
        "Chrome_WidgetWin_1",
        "Chrome_WidgetWin_2",
        "MozillaWindowClass",
    }
)

KNOWN_BROWSER_EXES = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "brave.exe",
        "firefox.exe",
        "opera.exe",
        "opera_gx.exe",
        "vivaldi.exe",
        "browser.exe",  # Cốc Cốc / Yandex
        "coccoc.exe",
        "arc.exe",
        "zen.exe",
        "waterfox.exe",
        "floorp.exe",
        "librewolf.exe",
        "thorium.exe",
        "whale.exe",
        "chromium.exe",
        "maxthon.exe",
        "sidekick.exe",
    }
)

_CHESS_WINDOW_TITLE_TOKENS = (
    "chess.com",
    "lichess",
    "chess:",
    "play chess",
    "cờ vua",
)

_CHESSCOM_KNOWN_FIRST_SEGMENTS = frozenset(
    {
        "play",
        "game",
        "analysis",
        "explorer",
        "openings",
        "practice",
        "puzzles",
        "daily-puzzle",
        "lessons",
        "drills",
        "classroom",
        "solo-chess",
        "vision",
        "endgames",
        "library",
        "events",
        "watch",
        "tv",
        "live",
        "tournament",
        "arena",
        "variants",
        "home",
        "member",
        "members",
        "stats",
        "games",
        "clubs",
        "forum",
        "news",
        "blog",
        "article",
        "settings",
        "friends",
    }
)

_CHESSCOM_SAFE_PREFIXES = (
    "/analysis",
    "/play/computer",
    "/game/computer",
    "/explorer",
    "/openings",
    "/practice",
    "/puzzles",
    "/daily-puzzle",
    "/lessons",
    "/drills",
    "/classroom",
    "/solo-chess",
    "/vision",
    "/endgames",
    "/library",
    "/events",
    "/watch",
    "/tv",
    "/home",
    "/member",
    "/members",
    "/stats",
    "/games",
    "/clubs",
    "/forum",
    "/news",
    "/blog",
    "/article",
    "/settings",
    "/friends",
    "/variants/analysis",
)

_LICHESS_SAFE_PREFIXES = (
    "/analysis",
    "/study",
    "/practice",
    "/training",
    "/editor",
    "/opening",
    "/learn",
    "/streak",
    "/storm",
    "/racer",
    "/broadcast",
    "/tv",
    "/streamer",
    "/video",
    "/@",
    "/inbox",
    "/forum",
    "/team",
    "/player",
    "/games",
    "/paste",
    "/import",
    "/blog",
)

_LICHESS_STATIC_WORDS = frozenset(
    {
        "analysis",
        "practice",
        "training",
        "streamer",
        "features",
        "variants",
        "coaching",
        "insights",
        "timeline",
        "settings",
        "password",
        "security",
        "sessions",
        "contacts",
        "keyboard",
        "database",
        "about",
        "faq",
        "patron",
        "account",
    }
)

_LOCALE_SEGMENT_RE = re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$")
_CHESSCOM_GAME_RE = re.compile(
    r"^/(?:game/(?:(live|daily)/)?|(live|daily)/game/)(\d+)(?:/.*)?$"
)
_CHESSCOM_FRAGMENT_GAME_RE = re.compile(r"(?:^|[&#?])g(?:ame_?id)?=(\d+)")
_LICHESS_GAME_RE = re.compile(
    r"^/([A-Za-z0-9]{8}|[A-Za-z0-9]{12})(?:/(white|black))?/?$"
)
_LICHESS_SLUG_RE = re.compile(r"^[A-Za-z0-9]{8}(?:[A-Za-z0-9]{4})?$")
_BOT_TITLE_RE = re.compile(
    r"(?:\bstockfish\s+level\s*\d|\bcấp\s+độ\s+stockfish|\bstockfish\s+cấp\s+độ"
    r"|\ba\.?i\.?\s+level\s*\d|\blichess\s+ai\b|\bplay\s+chess\s+vs\s+computer\b"
    r"|\bchơi\s+cờ\s+vua\s+với\s+máy|\bđấu\s+với\s+máy\b)",
    re.IGNORECASE,
)
_ACTIVE_PLAYER_CSS_RE = re.compile(
    r"(?:^|\s)(?:resign-button|abort-button|draw-button)(?:[-_][a-z0-9_-]+)*(?:\s|$)",
    re.IGNORECASE,
)

# Unambiguous active-match player controls visible ONLY when the local user is
# seated as an active player in an unfinished match (never shown to spectators
# and removed/replaced as soon as a game finishes).
ACTIVE_PLAYER_CONTROL_LABELS = frozenset(
    {
        # English
        "resign",
        "resign game",
        "confirm resign",
        "abort",
        "abort game",
        "offer draw",
        "offer a draw",
        "propose a takeback",
        "takeback",
        "claim victory",
        "claim draw",
        "call draw",
        # Vietnamese (Chess.com & Lichess exact aria-labels / titles)
        "đầu hàng",
        "chịu thua",
        "chấp nhận thua",
        "xin thua",
        "từ bỏ",
        "bỏ cuộc",
        "xác nhận đầu hàng",
        "hủy",
        "hủy ván",
        "hủy bỏ",
        "hủy ván cờ",
        "hủy bỏ ván cờ",
        "hòa cờ",
        "xin hòa",
        "đề nghị hòa",
        "đề nghị đi lại",
        # Japanese
        "投了",
        "投了する",
        "対局を中止",
        "引き分け",
        "引き分けを提案",
        # Korean
        "기권",
        "기권하기",
        "대국 취소",
        "무승부",
        "무승부 제안",
        # Chinese (Simplified & Traditional)
        "认输",
        "認輸",
        "投降",
        "放弃",
        "放棄",
        "取消对局",
        "取消對局",
        "取消棋局",
        "求和",
        "提和",
        "和棋",
        "提议和棋",
        "提議和棋",
        # Turkish
        "terk",
        "terk et",
        "oyunu terk et",
        "iptal",
        "oyunu iptal et",
        "beraberlik",
        "beraberlik teklif et",
        # Polish
        "poddaj",
        "poddaj się",
        "poddaj partię",
        "anuluj",
        "anuluj partię",
        "remis",
        "zaproponuj remis",
        # Italian
        "abbandona",
        "abbandona partita",
        "annulla",
        "annulla partita",
        "patta",
        "offri patta",
        "proponi patta",
        # Indonesian
        "menyerah",
        "batalkan",
        "batalkan permainan",
        "tawarkan remis",
        "ajukan remis",
        # Dutch
        "opgeven",
        "afbreken",
        "partij afbreken",
        "remise",
        "remise aanbieden",
        # German
        "aufgeben",
        "abbrechen",
        "partie abbrechen",
        "remis anbieten",
        # French
        "abandonner",
        "annuler",
        "annuler la partie",
        "proposer nulle",
        "proposer la nulle",
        # Spanish
        "rendirse",
        "abortar",
        "abortar partida",
        "tablas",
        "ofrecer tablas",
        # Portuguese
        "desistir",
        "cancelar",
        "cancelar partida",
        "empate",
        "oferecer empate",
        "propor empate",
        # Russian
        "сдаться",
        "отменить",
        "отменить игру",
        "отменить партию",
        "ничья",
        "предложить ничью",
        # Arabic
        "استسلام",
        "إلغاء",
        "إلغاء المباراة",
        "تعادل",
        "عرض التعادل",
        "طلب التعادل",
    }
)

_SPECTATOR_CLASS_RE = re.compile(
    r"(?:^|[\s_-])(?:spectator-mode|is-spectator)(?:$|[\s_-])",
    re.IGNORECASE,
)
_SPECTATOR_OBSERVER_COUNT_RE = re.compile(
    r"\b(?:observers?|khán\s+giả)\s*\(\d+\)",
    re.IGNORECASE,
)
_SPECTATOR_ANALYSIS_BOARD_LABELS = frozenset(
    {
        "analysis board",
        "bàn cờ phân tích",
    }
)
_BOARD_PLAYER_CARD_CLASS_RE = re.compile(
    r"(?:^|[\s_-])(?:user-username|user-tagline|user-link|ulpt|mini-game)(?:[\s_-]|$)",
    re.IGNORECASE,
)
_MAX_REMOTE_JSON_BYTES = 262_144

POST_GAME_CONTROL_LABELS = frozenset(
    {
        "game review",
        "start review",
        "phân tích ván đấu",
        "đánh giá ván đấu",
        "đánh giá ván cờ",
        "xem lại ván đấu",
        "rematch",
        "tái đấu",
        "đấu lại",
        "request a computer analysis",
        "yêu cầu máy tính phân tích",
    }
)

_POST_GAME_NEW_TIME_RE = re.compile(
    r"^(?:new\s+\d+\s*(?:min|mins|sec|secs|m|s|day|days)\b|ván\s+mới\s+\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class UrlRoute:
    kind: Literal["allowed", "candidate_pvp"]
    platform: Literal["chesscom", "lichess"] | None = None
    match_type: str | None = None
    game_id: str | None = None
    normalized_url: str | None = None
    is_player_url: bool = False


@dataclass(frozen=True, slots=True)
class BrowserDomSnapshot:
    hwnd: int
    window_title: str
    window_class: str
    url: str | None
    control_labels: tuple[str, ...] = ()
    control_classes: tuple[str, ...] = ()
    document_title: str = ""
    exe_name: str = ""
    overlaps_region: bool = False
    has_chess_title: bool = False
    url_unreadable: bool = False
    dom_unreadable: bool = False
    is_hung: bool = False
    non_card_control_labels: tuple[str, ...] | None = None


BrowserWindowContext = BrowserDomSnapshot


@dataclass(frozen=True, slots=True)
class RemoteGameStatus:
    platform: Literal["chesscom", "lichess"]
    game_id: str
    is_finished: bool | None
    is_bot_game: bool = False
    is_rated: bool | None = None
    player_usernames: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FairPlayVerdict:
    blocked: bool
    reason: str = ""
    platform: str | None = None
    url: str | None = None


def _has_chess_window_title(window_title: str) -> bool:
    lower = (window_title or "").lower()
    return any(token in lower for token in _CHESS_WINDOW_TITLE_TOKENS)


def normalize_control_label(raw: str) -> str:
    """Normalize accessible control names (strip PUA icon glyphs & extra spaces)."""

    if not raw:
        return ""
    normalized = unicodedata.normalize("NFC", raw)
    # Replace Vietnamese alternative tone placement (hoà -> hòa, huỷ -> hủy)
    normalized = (
        normalized.replace("hoà", "hòa")
        .replace("Hoà", "Hòa")
        .replace("HOÀ", "HÒA")
        .replace("huỷ", "hủy")
        .replace("Huỷ", "Hủy")
        .replace("HUỶ", "HỦY")
    )
    cleaned_chars: list[str] = []
    for ch in normalized:
        cat = unicodedata.category(ch)
        # Drop Private Use Area icon font glyphs (e.g. Lichess data-icon) and control chars
        if cat in {"Co", "Cc"}:
            cleaned_chars.append(" ")
        elif cat == "Cf":
            continue
        else:
            cleaned_chars.append(ch)
    collapsed = (
        " ".join("".join(cleaned_chars).split())
        .strip()
        .lower()
        .replace("i\u0307", "i")
    )
    # Strip leading/trailing decorative symbols while keeping letters & digits
    return collapsed.strip("•·|/-–—:;,.!?()[]{}<>\"'`~！？。、（）【】「」 ")


def has_active_player_controls(
    labels: tuple[str, ...] | list[str],
    classes: tuple[str, ...] | list[str] = (),
) -> bool:
    for cls in classes:
        if not cls:
            continue
        if _ACTIVE_PLAYER_CSS_RE.search(cls):
            return True
        tokens = set(cls.lower().split())
        if "fbt" in tokens and bool(tokens & {"resign", "abort", "draw-yes"}):
            return True

    for raw in labels:
        label = normalize_control_label(raw)
        if not label or len(label) > 40:
            continue
        if label in ACTIVE_PLAYER_CONTROL_LABELS:
            return True
    return False


def has_post_game_controls(labels: tuple[str, ...] | list[str]) -> bool:
    for raw in labels:
        label = normalize_control_label(raw)
        if not label or len(label) > 48:
            continue
        if label in POST_GAME_CONTROL_LABELS or _POST_GAME_NEW_TIME_RE.match(label):
            return True
    return False


def has_spectator_indicators(
    labels: tuple[str, ...] | list[str],
    classes: tuple[str, ...] | list[str] = (),
    *,
    window_title: str = "",
    document_title: str = "",
) -> bool:
    """Return True only on strict DOM spectator markers (never trusting spoofable titles or nav links)."""

    _ = (window_title, document_title)
    for cls in classes:
        if cls and _SPECTATOR_CLASS_RE.search(cls):
            return True

    for raw in labels:
        if not raw:
            continue
        raw_collapsed = " ".join(raw.split()).strip()
        if len(raw_collapsed) <= 64 and _SPECTATOR_OBSERVER_COUNT_RE.search(raw_collapsed):
            return True
        label = normalize_control_label(raw)
        if label in _SPECTATOR_ANALYSIS_BOARD_LABELS:
            return True

    return False


def _dom_matches_participant_username(
    labels: tuple[str, ...] | list[str],
    player_usernames: tuple[str, ...] | list[str],
    *,
    non_card_labels: tuple[str, ...] | list[str] | None = None,
) -> bool:
    """Return True when the logged-in user (navbar/profile) is one of the match participants.

    On both Chess.com and Lichess, a spectator's board view also renders the two
    competing players symmetrically on board player-cards (`user-username*`,
    `user-link`, `ulpt`), whereas an actual participant has their own profile
    control outside board player-cards (navbar/sidebar) and asymmetric occurrence
    count (`count(self) >= 2 > count(opponent)`).
    """

    players = [
        p
        for p in dict.fromkeys(
            normalize_control_label(name) for name in player_usernames if name
        )
        if p
    ]
    if not players:
        return False
    player_set = set(players)

    if non_card_labels is not None:
        for raw in non_card_labels:
            norm = normalize_control_label(raw)
            if norm and norm in player_set:
                return True

    counts: dict[str, int] = {p: 0 for p in players}
    for raw in labels:
        norm = normalize_control_label(raw)
        if norm in counts:
            counts[norm] += 1

    if non_card_labels is not None:
        if len(players) >= 2:
            max_c = max(counts.values())
            min_c = min(counts.values())
            return max_c >= 2 and max_c > min_c
        return False

    if len(players) >= 2:
        present = [p for p in players if counts[p] > 0]
        if len(present) == 1:
            return True
        if len(present) >= 2:
            max_c = max(counts.values())
            min_c = min(counts.values())
            return max_c >= 2 and max_c > min_c
        return False

    return counts[players[0]] > 0


def _normalize_url_path(raw_path: str) -> str:
    unquoted = urllib.parse.unquote(raw_path or "/")
    if not unquoted.startswith("/"):
        unquoted = "/" + unquoted
    collapsed = re.sub(r"/+", "/", unquoted)
    normalized = posixpath.normpath(collapsed)
    normalized = re.sub(r"/+", "/", normalized)
    if not normalized.startswith("/"):
        normalized = "/" + normalized
    return normalized


def classify_chess_url(raw_url: str | None) -> UrlRoute:
    """Stage 1 (Chốt 1): Classify browser URL into safe study/bot vs candidate PvP."""

    if not raw_url:
        return UrlRoute(kind="allowed")
    candidate = raw_url.strip()
    if not candidate:
        return UrlRoute(kind="allowed")
    if candidate.startswith(
        ("chrome://", "edge://", "brave://", "about:", "devtools://", "file://")
    ):
        return UrlRoute(kind="allowed", normalized_url=candidate)
    if candidate.startswith("//"):
        candidate = "https:" + candidate
    elif "://" not in candidate:
        candidate = "https://" + candidate
    try:
        parsed = urllib.parse.urlsplit(candidate)
    except ValueError:
        return UrlRoute(kind="allowed")

    host = (parsed.hostname or "").lower().strip(".")
    if not host:
        return UrlRoute(kind="allowed")

    path = _normalize_url_path(parsed.path or "/")

    # --- Chess.com ---
    if host == "chess.com" or host.endswith(".chess.com"):
        segments = [seg for seg in path.split("/") if seg]
        if (
            len(segments) >= 2
            and _LOCALE_SEGMENT_RE.match(segments[0].lower())
            and segments[1].lower() in _CHESSCOM_KNOWN_FIRST_SEGMENTS
        ):
            path_no_locale = "/" + "/".join(segments[1:])
        else:
            path_no_locale = path
        lower_path = path_no_locale.lower()

        for safe_prefix in _CHESSCOM_SAFE_PREFIXES:
            if lower_path == safe_prefix or lower_path.startswith(safe_prefix + "/"):
                return UrlRoute(
                    kind="allowed",
                    platform="chesscom",
                    normalized_url=candidate,
                )

        game_match = _CHESSCOM_GAME_RE.match(lower_path)
        if game_match:
            match_type = game_match.group(1) or game_match.group(2) or "live"
            game_id = game_match.group(3)
            return UrlRoute(
                kind="candidate_pvp",
                platform="chesscom",
                match_type=match_type,
                game_id=game_id,
                normalized_url=candidate,
            )

        frag_match = _CHESSCOM_FRAGMENT_GAME_RE.search(
            f"{parsed.query}&{parsed.fragment}"
        )
        frag_game_id = frag_match.group(1) if frag_match else None

        # Any non-safe route on chess.com (e.g. /play/online, /play, /live, /daily,
        # /tournament, /arena, /variants, /variants/custom, or future match routes)
        # is checked by Stage 2 + Stage 3 DOM player controls.
        if lower_path not in {"/", ""}:
            return UrlRoute(
                kind="candidate_pvp",
                platform="chesscom",
                match_type="daily" if lower_path.startswith("/daily") else "online",
                game_id=frag_game_id,
                normalized_url=candidate,
            )

        return UrlRoute(kind="allowed", platform="chesscom", normalized_url=candidate)

    # --- Lichess.org ---
    if host == "lichess.org" or host.endswith(".lichess.org"):
        lower_path = path.lower()
        segments = [seg for seg in path.split("/") if seg]

        for safe_prefix in _LICHESS_SAFE_PREFIXES:
            if lower_path == safe_prefix or lower_path.startswith(safe_prefix + "/"):
                return UrlRoute(
                    kind="allowed",
                    platform="lichess",
                    normalized_url=candidate,
                )

        if len(segments) == 1 and segments[0].lower() in _LICHESS_STATIC_WORDS:
            return UrlRoute(
                kind="allowed",
                platform="lichess",
                normalized_url=candidate,
            )

        li_match = _LICHESS_GAME_RE.match(path)
        if li_match:
            slug = li_match.group(1)
            if slug.lower() in _LICHESS_STATIC_WORDS:
                return UrlRoute(
                    kind="allowed",
                    platform="lichess",
                    normalized_url=candidate,
                )
            return UrlRoute(
                kind="candidate_pvp",
                platform="lichess",
                match_type="live",
                game_id=slug[:8],
                normalized_url=candidate,
                is_player_url=(len(slug) == 12),
            )

        if lower_path == "/simul" or lower_path.startswith("/simul/"):
            return UrlRoute(
                kind="candidate_pvp",
                platform="lichess",
                match_type="simul",
                game_id=None,
                normalized_url=candidate,
            )

        if lower_path in {"/tournament", "/swiss", "/arena"} or lower_path.startswith(
            ("/tournament/", "/swiss/", "/arena/")
        ):
            return UrlRoute(
                kind="candidate_pvp",
                platform="lichess",
                match_type="tournament",
                game_id=None,
                normalized_url=candidate,
            )

        if lower_path not in {"/", ""}:
            inferred_gid: str | None = None
            inferred_player_url = False
            if (
                segments
                and _LICHESS_SLUG_RE.match(segments[0])
                and segments[0].lower() not in _LICHESS_STATIC_WORDS
            ):
                inferred_gid = segments[0][:8]
                inferred_player_url = len(segments[0]) == 12
            return UrlRoute(
                kind="candidate_pvp",
                platform="lichess",
                match_type="online",
                game_id=inferred_gid,
                normalized_url=candidate,
                is_player_url=inferred_player_url,
            )

        return UrlRoute(kind="allowed", platform="lichess", normalized_url=candidate)

    return UrlRoute(kind="allowed", normalized_url=candidate)


def evaluate_fair_play_snapshot(
    snapshot: BrowserDomSnapshot | None,
    remote_fetcher: Callable[
        [Literal["chesscom", "lichess"], str, str], RemoteGameStatus | None
    ]
    | None = None,
) -> FairPlayVerdict:
    """Evaluate 3-stage AND guard + fail-closed browser verification."""

    if snapshot is None:
        return FairPlayVerdict(blocked=False)

    if snapshot.is_hung:
        return FairPlayVerdict(
            blocked=True,
            reason=FAIR_PLAY_HUNG_BROWSER_MESSAGE,
        )

    if snapshot.url_unreadable:
        return FairPlayVerdict(
            blocked=True,
            reason=FAIR_PLAY_UNREADABLE_URL_MESSAGE,
        )

    if not snapshot.url:
        return FairPlayVerdict(blocked=False)

    # Stage 1: URL Route Check (safe/bot routes like /play/computer return allowed here)
    route = classify_chess_url(snapshot.url)
    if route.kind != "candidate_pvp" or route.platform is None:
        return FairPlayVerdict(
            blocked=False,
            platform=route.platform,
            url=route.normalized_url,
        )

    # Stage 2: Remote public game status check BEFORE any title heuristic so a
    # spoofed `document.title = "Stockfish level 1"` or human named "Stockfish123"
    # can NEVER unlock an active human PvP match.
    remote_ongoing = False
    remote_players: tuple[str, ...] = ()
    post_game_visible = has_post_game_controls(snapshot.control_labels)
    if route.game_id and remote_fetcher is not None:
        remote = remote_fetcher(
            route.platform,
            route.match_type or "live",
            route.game_id,
        )
        if remote is not None:
            remote_players = remote.player_usernames
            if remote.is_bot_game or remote.is_finished is True:
                return FairPlayVerdict(
                    blocked=False,
                    platform=route.platform,
                    url=route.normalized_url,
                )
            if remote.is_finished is False or (
                remote.platform == "chesscom"
                and remote.is_finished is None
                and not post_game_visible
            ):
                remote_ongoing = True

    # If the URL is a candidate PvP route (not confirmed finished/bot by API) and
    # the browser's web Document accessibility tree is disabled/empty, fail-closed.
    if snapshot.dom_unreadable:
        return FairPlayVerdict(
            blocked=True,
            reason=FAIR_PLAY_UNREADABLE_URL_MESSAGE,
            platform=route.platform,
            url=route.normalized_url,
        )

    # Stage 3 (DOM): Verify active player controls (Resign / Abort / Offer Draw).
    # When Stage 2 confirms an ongoing live human PvP game (`remote_ongoing == True`),
    # fail-closed (`blocked=True`) by default unless strict unforgeable spectator DOM
    # markers exist, the URL is NOT a 12-char Lichess participant token, and no DOM
    # control/profile link matches the participating players' usernames.
    active_controls = has_active_player_controls(
        snapshot.control_labels,
        snapshot.control_classes,
    )
    if not active_controls:
        if remote_ongoing:
            is_identified_participant = route.is_player_url or _dom_matches_participant_username(
                snapshot.control_labels,
                remote_players,
                non_card_labels=snapshot.non_card_control_labels,
            )
            if not is_identified_participant and has_spectator_indicators(
                snapshot.control_labels,
                snapshot.control_classes,
            ):
                return FairPlayVerdict(
                    blocked=False,
                    platform=route.platform,
                    url=route.normalized_url,
                )
            return FairPlayVerdict(
                blocked=True,
                reason=FAIR_PLAY_BLOCK_MESSAGE,
                platform=route.platform,
                url=route.normalized_url,
            )
        return FairPlayVerdict(
            blocked=False,
            platform=route.platform,
            url=route.normalized_url,
        )

    # Extra anti-false-positive guard: if Game Review / Rematch post-game buttons
    # are already visible on screen, the match has ended even before API cache expires.
    if not remote_ongoing and post_game_visible:
        return FairPlayVerdict(
            blocked=False,
            platform=route.platform,
            url=route.normalized_url,
        )

    return FairPlayVerdict(
        blocked=True,
        reason=FAIR_PLAY_BLOCK_MESSAGE,
        platform=route.platform,
        url=route.normalized_url,
    )


evaluate_browser_context = evaluate_fair_play_snapshot


class RemoteGameStatusClient:
    """Cached, short-timeout public metadata lookup for Chess.com & Lichess games."""

    def __init__(self, *, timeout_sec: float = 1.6, active_ttl_sec: float = 3.5) -> None:
        self._timeout_sec = timeout_sec
        self._active_ttl_sec = active_ttl_sec
        self._lock = threading.Lock()
        # key -> (expires_at_monotonic, status)
        self._cache: dict[tuple[str, str, str], tuple[float, RemoteGameStatus | None]] = {}

    def get_status(
        self,
        platform: Literal["chesscom", "lichess"],
        match_type: str,
        game_id: str,
    ) -> RemoteGameStatus | None:
        key = (platform, match_type, game_id)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and now < cached[0]:
                return cached[1]

        status = (
            self._fetch_lichess(game_id)
            if platform == "lichess"
            else self._fetch_chesscom(match_type, game_id)
        )

        # Finished games and Bot games never become live human PvP games later.
        if status is not None and (status.is_finished is True or status.is_bot_game):
            ttl = 3600.0
        else:
            ttl = self._active_ttl_sec

        with self._lock:
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = (now + ttl, status)
        return status

    def _fetch_lichess(self, game_id: str) -> RemoteGameStatus | None:
        url = f"https://lichess.org/game/export/{urllib.parse.quote(game_id)}?moves=false"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "duckchess-fairplay/1.5",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                raw_bytes = resp.read(_MAX_REMOTE_JSON_BYTES + 1)
                if len(raw_bytes) > _MAX_REMOTE_JSON_BYTES:
                    return None
                data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None

        if not isinstance(data, dict):
            return None
        players = data.get("players")
        is_bot = False
        extracted_usernames: list[str] = []
        if isinstance(players, dict):
            for side in ("white", "black"):
                side_info = players.get(side)
                if isinstance(side_info, dict):
                    if side_info.get("aiLevel") is not None:
                        is_bot = True
                    user_obj = side_info.get("user")
                    if isinstance(user_obj, dict):
                        for key in ("name", "id"):
                            uname = str(user_obj.get(key) or "").strip().lower()
                            if uname and uname not in extracted_usernames:
                                extracted_usernames.append(uname)

        raw_status = data.get("status")
        status_name = (
            raw_status.get("name")
            if isinstance(raw_status, dict)
            else str(raw_status or "")
        ).lower()
        is_finished: bool | None
        if not status_name:
            is_finished = None
        elif status_name in {"created", "started"}:
            is_finished = False
        else:
            is_finished = True

        rated = data.get("rated")
        return RemoteGameStatus(
            platform="lichess",
            game_id=game_id,
            is_finished=is_finished,
            is_bot_game=is_bot,
            is_rated=rated if isinstance(rated, bool) else None,
            player_usernames=tuple(extracted_usernames),
        )

    def _fetch_chesscom(self, match_type: str, game_id: str) -> RemoteGameStatus | None:
        kind = "daily" if match_type == "daily" else "live"
        url = f"https://www.chess.com/callback/{kind}/game/{urllib.parse.quote(game_id)}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) duckchess/1.5",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                raw_bytes = resp.read(_MAX_REMOTE_JSON_BYTES + 1)
                if len(raw_bytes) > _MAX_REMOTE_JSON_BYTES:
                    return None
                data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                # An ongoing Chess.com live game not yet archived to web DB can 404;
                # return unknown so Stage 3 DOM player-controls check decides.
                return RemoteGameStatus(
                    platform="chesscom",
                    game_id=game_id,
                    is_finished=None,
                )
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None

        if not isinstance(data, dict):
            return None
        game = data.get("game")
        if not isinstance(game, dict):
            return None

        pgn_headers = game.get("pgnHeaders")
        pgn_result = (
            str(pgn_headers.get("Result") or "").strip()
            if isinstance(pgn_headers, dict)
            else ""
        )
        finished_flag = game.get("isFinished")
        result_msg = str(game.get("resultMessage") or "").strip()
        if (
            finished_flag is True
            or bool(result_msg)
            or pgn_result in {"1-0", "0-1", "1/2-1/2"}
        ):
            is_finished: bool | None = True
        elif finished_flag is False:
            is_finished = False
        else:
            is_finished = None

        is_bot = False
        extracted_usernames: list[str] = []
        players = data.get("players")
        if isinstance(players, dict):
            for side_info in players.values():
                if isinstance(side_info, dict):
                    if (
                        side_info.get("isComputer") is True
                        or str(side_info.get("Membership") or "").lower() == "computer"
                    ):
                        is_bot = True
                    uname = str(side_info.get("username") or "").strip().lower()
                    if uname and uname not in extracted_usernames:
                        extracted_usernames.append(uname)

        if isinstance(pgn_headers, dict):
            for pgn_key in ("White", "Black"):
                uname = str(pgn_headers.get(pgn_key) or "").strip().lower()
                if uname and uname not in extracted_usernames:
                    extracted_usernames.append(uname)

        rated = game.get("isRated")
        return RemoteGameStatus(
            platform="chesscom",
            game_id=game_id,
            is_finished=is_finished,
            is_bot_game=is_bot,
            is_rated=rated if isinstance(rated, bool) else None,
            player_usernames=tuple(extracted_usernames),
        )


_COINIT_MULTITHREADED = 0x0
_ERROR_ACCESS_DENIED = 5
_WM_NULL = 0x0000
_SMTO_ABORTIFHUNG = 0x0002
_HUNG_PROBE_TIMEOUT_MS = 150

if sys.platform == "win32":

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_ulong),
            ("Data2", ctypes.c_ushort),
            ("Data3", ctypes.c_ushort),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_str(cls, text: str) -> _GUID:
            guid = cls()
            _OLE32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(guid))
            return guid

    class _VARIANT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [
                ("lVal", ctypes.c_long),
                ("bstrVal", ctypes.c_void_p),
                ("llVal", ctypes.c_longlong),
                ("boolVal", ctypes.c_short),
                ("_brecord", ctypes.c_void_p * 2),
            ]

        _fields_ = [
            ("vt", ctypes.c_ushort),
            ("wReserved1", ctypes.c_ushort),
            ("wReserved2", ctypes.c_ushort),
            ("wReserved3", ctypes.c_ushort),
            ("u", _U),
        ]

    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        _DWMAPI: ctypes.WinDLL | None = ctypes.WinDLL("dwmapi", use_last_error=True)
    except OSError:
        _DWMAPI = None
    _OLE32 = ctypes.WinDLL("ole32")
    _OLEAUT32 = ctypes.WinDLL("oleaut32")

    # --- Explicit 64-bit safe Win32 / Kernel32 / DWM / OLE signatures ---
    _USER32.GetTopWindow.argtypes = [wintypes.HWND]
    _USER32.GetTopWindow.restype = wintypes.HWND

    _USER32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    _USER32.GetWindow.restype = wintypes.HWND

    _USER32.IsWindowVisible.argtypes = [wintypes.HWND]
    _USER32.IsWindowVisible.restype = wintypes.BOOL

    _USER32.IsIconic.argtypes = [wintypes.HWND]
    _USER32.IsIconic.restype = wintypes.BOOL

    _USER32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _USER32.GetWindowThreadProcessId.restype = wintypes.DWORD

    _GET_WINDOW_LONG_PTR = getattr(_USER32, "GetWindowLongPtrW", None)
    if _GET_WINDOW_LONG_PTR is None:
        _GET_WINDOW_LONG_PTR = _USER32.GetWindowLongW
    _GET_WINDOW_LONG_PTR.argtypes = [wintypes.HWND, ctypes.c_int]
    _GET_WINDOW_LONG_PTR.restype = ctypes.c_ssize_t

    _USER32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _USER32.GetWindowRect.restype = wintypes.BOOL

    _USER32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _USER32.GetClassNameW.restype = ctypes.c_int

    _USER32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _USER32.GetWindowTextW.restype = ctypes.c_int

    _USER32.IsHungAppWindow.argtypes = [wintypes.HWND]
    _USER32.IsHungAppWindow.restype = wintypes.BOOL

    _USER32.SendMessageTimeoutW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _USER32.SendMessageTimeoutW.restype = ctypes.c_ssize_t

    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE

    _KERNEL32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _KERNEL32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL

    if _DWMAPI is not None:
        _DWMAPI.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        _DWMAPI.DwmGetWindowAttribute.restype = ctypes.c_long

    _OLE32.CLSIDFromString.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(_GUID)]
    _OLE32.CLSIDFromString.restype = ctypes.c_long

    _OLE32.CoInitializeEx.argtypes = [wintypes.LPVOID, wintypes.DWORD]
    _OLE32.CoInitializeEx.restype = ctypes.c_long

    _OLE32.CoUninitialize.argtypes = []
    _OLE32.CoUninitialize.restype = None

    _OLE32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID),
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(wintypes.LPVOID),
    ]
    _OLE32.CoCreateInstance.restype = ctypes.c_long

    _OLEAUT32.VariantClear.argtypes = [ctypes.POINTER(_VARIANT)]
    _OLEAUT32.VariantClear.restype = ctypes.c_long

    def _com_vcall(obj: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any) -> Any:
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[slot])

    def _com_release(obj: ctypes.c_void_p | None) -> None:
        if obj is not None and obj.value:
            _com_vcall(obj, 2, ctypes.c_ulong)(obj)
            obj.value = None


@dataclass(slots=True)
class _UiaComState:
    uia: ctypes.c_void_p
    cond_url: ctypes.c_void_p
    cond_ctrl: ctypes.c_void_p
    cond_doc: ctypes.c_void_p
    cache_req: ctypes.c_void_p

    def release_all(self) -> None:
        if sys.platform != "win32":
            return
        _com_release(self.cache_req)
        _com_release(self.cond_doc)
        _com_release(self.cond_ctrl)
        _com_release(self.cond_url)
        _com_release(self.uia)


@dataclass(frozen=True, slots=True)
class _VisibleWindowInfo:
    hwnd: int
    pid: int
    window_class: str
    window_title: str
    exe_name: str
    left: int
    top: int
    right: int
    bottom: int
    is_browser: bool
    has_chess_title: bool


def _build_region_sample_points(
    left: int, top: int, width: int, height: int
) -> list[tuple[int, int]]:
    w = max(int(width), 1)
    h = max(int(height), 1)
    x_end = left + w - 1
    y_end = top + h - 1
    cx = left + w // 2
    cy = top + h // 2
    if w <= 4 and h <= 4:
        return [(cx, cy)]

    x_in1 = min(x_end, left + max(1, w // 10))
    x_in2 = max(left, left + w - 1 - max(1, w // 10))
    y_in1 = min(y_end, top + max(1, h // 10))
    y_in2 = max(top, top + h - 1 - max(1, h // 10))

    x_q1 = left + w // 4
    x_q3 = left + (3 * w) // 4
    y_q1 = top + h // 4
    y_q3 = top + (3 * h) // 4

    raw_points = [
        (cx, cy),
        (x_in1, y_in1),
        (x_in2, y_in1),
        (x_in1, y_in2),
        (x_in2, y_in2),
        (cx, y_in1),
        (cx, y_in2),
        (x_in1, cy),
        (x_in2, cy),
        (x_q1, y_q1),
        (x_q3, y_q1),
        (x_q1, y_q3),
        (x_q3, y_q3),
    ]
    seen: set[tuple[int, int]] = set()
    unique: list[tuple[int, int]] = []
    for pt in raw_points:
        if pt not in seen:
            seen.add(pt)
            unique.append(pt)
    return unique


class WindowsBrowserInspector:
    """Zero-dependency Windows Win32 + IUIAutomation browser tab inspector."""

    _GW_HWNDNEXT = 2
    _GWL_EXSTYLE = -20
    _WS_EX_TRANSPARENT = 0x00000020
    _WS_EX_LAYERED = 0x00080000
    _DWMWA_CLOAKED = 14
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    _UIA_ControlTypePropertyId = 30003
    _UIA_NamePropertyId = 30005
    _UIA_IsEnabledPropertyId = 30010
    _UIA_ClassNamePropertyId = 30012
    _UIA_HelpTextPropertyId = 30013
    _UIA_IsOffscreenPropertyId = 30022
    _UIA_ValueValuePropertyId = 30045

    _UIA_ButtonControlTypeId = 50000
    _UIA_EditControlTypeId = 50004
    _UIA_HyperlinkControlTypeId = 50005
    _UIA_MenuItemControlTypeId = 50011
    _UIA_DocumentControlTypeId = 50030

    _TreeScope_Descendants = 4
    _VT_I4 = 3
    _VT_BSTR = 8
    _VT_BOOL = 11

    _MAX_INTERACTIVE_CONTROLS = 2000

    def __init__(self) -> None:
        self._own_pid = os.getpid()
        self._pid_exe_cache: dict[int, str] = {}
        self._cache_lock = threading.Lock()

    def _get_process_exe_name(self, pid: int) -> str:
        if sys.platform != "win32" or pid <= 0:
            return ""
        with self._cache_lock:
            cached = self._pid_exe_cache.get(pid)
        if cached is not None:
            return cached

        handle = _KERNEL32.OpenProcess(
            self._PROCESS_QUERY_LIMITED_INFORMATION,
            False,
            wintypes.DWORD(pid),
        )
        exe_name = ""
        if handle:
            try:
                buf = ctypes.create_unicode_buffer(512)
                size = wintypes.DWORD(512)
                if _KERNEL32.QueryFullProcessImageNameW(
                    handle, 0, buf, ctypes.byref(size)
                ):
                    exe_name = os.path.basename(buf.value).lower()
            finally:
                _KERNEL32.CloseHandle(handle)

        # Only cache positive lookups so transient OpenProcess denials are retried
        if exe_name:
            with self._cache_lock:
                if len(self._pid_exe_cache) > 256:
                    self._pid_exe_cache.clear()
                self._pid_exe_cache[pid] = exe_name
        return exe_name

    def _enumerate_visible_windows(self) -> list[_VisibleWindowInfo]:
        if sys.platform != "win32":
            return []

        results: list[_VisibleWindowInfo] = []
        visited: set[int] = set()
        hwnd = _USER32.GetTopWindow(None)
        rect = wintypes.RECT()
        pid = wintypes.DWORD()
        cloaked = ctypes.c_int(0)
        cls_buf = ctypes.create_unicode_buffer(128)
        title_buf = ctypes.create_unicode_buffer(512)

        while hwnd:
            hwnd_int = int(hwnd)
            if hwnd_int in visited or len(visited) >= 512:
                break
            visited.add(hwnd_int)
            if _USER32.IsWindowVisible(hwnd_int) and not _USER32.IsIconic(hwnd_int):
                pid.value = 0
                _USER32.GetWindowThreadProcessId(hwnd_int, ctypes.byref(pid))
                pid_val = int(pid.value)
                if pid_val != self._own_pid:
                    ex_style = int(_GET_WINDOW_LONG_PTR(hwnd_int, self._GWL_EXSTYLE))
                    is_clickthrough = (
                        ex_style & (self._WS_EX_LAYERED | self._WS_EX_TRANSPARENT)
                    ) == (self._WS_EX_LAYERED | self._WS_EX_TRANSPARENT)
                    if not is_clickthrough:
                        is_cloaked = False
                        if _DWMAPI is not None:
                            cloaked.value = 0
                            hr = _DWMAPI.DwmGetWindowAttribute(
                                hwnd_int,
                                self._DWMWA_CLOAKED,
                                ctypes.byref(cloaked),
                                ctypes.sizeof(cloaked),
                            )
                            if hr == 0 and cloaked.value != 0:
                                is_cloaked = True
                        if not is_cloaked and _USER32.GetWindowRect(
                            hwnd_int, ctypes.byref(rect)
                        ):
                            w = rect.right - rect.left
                            h = rect.bottom - rect.top
                            if w >= 140 and h >= 140:
                                cls_buf[0] = "\0"
                                title_buf[0] = "\0"
                                _USER32.GetClassNameW(hwnd_int, cls_buf, 128)
                                _USER32.GetWindowTextW(hwnd_int, title_buf, 512)
                                win_cls = cls_buf.value
                                win_title = title_buf.value
                                exe_name = self._get_process_exe_name(pid_val)
                                chess_title = _has_chess_window_title(win_title)
                                is_browser = (
                                    exe_name in KNOWN_BROWSER_EXES
                                    or (
                                        win_cls in BROWSER_WINDOW_CLASSES
                                        and exe_name == ""
                                    )
                                    or chess_title
                                )
                                results.append(
                                    _VisibleWindowInfo(
                                        hwnd=hwnd_int,
                                        pid=pid_val,
                                        window_class=win_cls,
                                        window_title=win_title,
                                        exe_name=exe_name,
                                        left=rect.left,
                                        top=rect.top,
                                        right=rect.right,
                                        bottom=rect.bottom,
                                        is_browser=is_browser,
                                        has_chess_title=chess_title,
                                    )
                                )
            hwnd = _USER32.GetWindow(hwnd_int, self._GW_HWNDNEXT)
        return results

    def list_visible_browser_windows(self) -> list[_VisibleWindowInfo]:
        return [w for w in self._enumerate_visible_windows() if w.is_browser]

    def has_any_visible_browser_window(self) -> bool:
        if (
            type(self).inspect_region is not WindowsBrowserInspector.inspect_region
            or type(self).inspect_at_point is not WindowsBrowserInspector.inspect_at_point
        ) and type(self).list_visible_browser_windows is WindowsBrowserInspector.list_visible_browser_windows:
            return True
        return bool(self.list_visible_browser_windows())

    def find_target_window(
        self, center_x: int, center_y: int
    ) -> tuple[int, str, str] | None:
        """Find top-most visible non-duckchess, non-clickthrough window at (x, y)."""

        for win in self._enumerate_visible_windows():
            if win.left <= center_x < win.right and win.top <= center_y < win.bottom:
                return win.hwnd, win.window_class, win.window_title
        return None

    def _probe_window_responsiveness(
        self, hwnd: int
    ) -> Literal["ok", "hung", "access_denied"]:
        """Check if target HWND is hung before invoking cross-process UIA."""

        if sys.platform != "win32":
            return "ok"
        if _USER32.IsHungAppWindow(hwnd):
            return "hung"
        msg_res = ctypes.c_size_t(0)
        ctypes.set_last_error(0)
        ok = _USER32.SendMessageTimeoutW(
            hwnd,
            _WM_NULL,
            0,
            0,
            _SMTO_ABORTIFHUNG,
            _HUNG_PROBE_TIMEOUT_MS,
            ctypes.byref(msg_res),
        )
        if not ok:
            if ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
                return "access_denied"
            return "hung"
        return "ok"

    def create_uia_state(self) -> _UiaComState | None:
        """Allocate persistent IUIAutomation COM conditions on the caller MTA thread."""

        if sys.platform != "win32":
            return None

        clsid = _GUID.from_str("{ff48dba4-60ef-4201-aa87-54103eef594e}")
        iid = _GUID.from_str("{30cbe57d-d9d0-452a-ab13-7ac5ac4825ee}")
        uia = ctypes.c_void_p()
        hr = _OLE32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            1,
            ctypes.byref(iid),
            ctypes.byref(uia),
        )
        if hr != 0 or not uia.value:
            return None

        cond_doc = ctypes.c_void_p()
        cond_url = ctypes.c_void_p()
        cond_ctrl = ctypes.c_void_p()
        cache_req = ctypes.c_void_p()
        btn_cond = ctypes.c_void_p()
        link_cond = ctypes.c_void_p()
        menu_cond = ctypes.c_void_p()
        btn_or_link = ctypes.c_void_p()
        succeeded = False

        def make_type_cond(ctrl_type: int, out_ptr: ctypes.c_void_p) -> int:
            var = _VARIANT()
            var.vt = self._VT_I4
            var.u.lVal = ctrl_type
            return int(
                _com_vcall(
                    uia,
                    23,
                    ctypes.c_long,
                    ctypes.c_int,
                    _VARIANT,
                    ctypes.POINTER(ctypes.c_void_p),
                )(uia, self._UIA_ControlTypePropertyId, var, ctypes.byref(out_ptr))
            )

        try:
            if make_type_cond(self._UIA_DocumentControlTypeId, cond_doc) != 0:
                return None
            if make_type_cond(self._UIA_EditControlTypeId, cond_url) != 0:
                return None
            if make_type_cond(self._UIA_ButtonControlTypeId, btn_cond) != 0:
                return None
            if make_type_cond(self._UIA_HyperlinkControlTypeId, link_cond) != 0:
                return None
            if make_type_cond(self._UIA_MenuItemControlTypeId, menu_cond) != 0:
                return None

            hr_or1 = _com_vcall(
                uia,
                28,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(uia, btn_cond, link_cond, ctypes.byref(btn_or_link))
            if hr_or1 != 0 or not btn_or_link.value:
                return None

            hr_or2 = _com_vcall(
                uia,
                28,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(uia, btn_or_link, menu_cond, ctypes.byref(cond_ctrl))
            if hr_or2 != 0 or not cond_ctrl.value:
                return None

            hr_cache = _com_vcall(
                uia, 20, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)
            )(uia, ctypes.byref(cache_req))
            if hr_cache != 0 or not cache_req.value:
                return None

            for prop_id in (
                self._UIA_NamePropertyId,
                self._UIA_IsEnabledPropertyId,
                self._UIA_ClassNamePropertyId,
                self._UIA_HelpTextPropertyId,
                self._UIA_IsOffscreenPropertyId,
            ):
                _com_vcall(cache_req, 3, ctypes.c_long, ctypes.c_int)(
                    cache_req, prop_id
                )
            # AutomationElementMode_None = 0 (fast bulk marshaling without live proxies)
            _com_vcall(cache_req, 11, ctypes.c_long, ctypes.c_int)(cache_req, 0)

            succeeded = True
            return _UiaComState(
                uia=uia,
                cond_url=cond_url,
                cond_ctrl=cond_ctrl,
                cond_doc=cond_doc,
                cache_req=cache_req,
            )
        finally:
            _com_release(btn_or_link)
            _com_release(menu_cond)
            _com_release(link_cond)
            _com_release(btn_cond)
            if not succeeded:
                _com_release(cache_req)
                _com_release(cond_ctrl)
                _com_release(cond_url)
                _com_release(cond_doc)
                _com_release(uia)

    @classmethod
    def _read_bstr_prop(
        cls, elem: ctypes.c_void_p, prop_id: int, *, cached: bool = False
    ) -> str:
        var = _VARIANT()
        slot = 12 if cached else 10
        hr = _com_vcall(
            elem, slot, ctypes.c_long, ctypes.c_int, ctypes.POINTER(_VARIANT)
        )(elem, prop_id, ctypes.byref(var))
        try:
            if hr == 0 and var.vt == cls._VT_BSTR and var.u.bstrVal:
                return ctypes.wstring_at(var.u.bstrVal)
            return ""
        finally:
            _OLEAUT32.VariantClear(ctypes.byref(var))

    @classmethod
    def _read_bool_prop(
        cls, elem: ctypes.c_void_p, prop_id: int, *, cached: bool = False
    ) -> bool:
        var = _VARIANT()
        slot = 12 if cached else 10
        hr = _com_vcall(
            elem, slot, ctypes.c_long, ctypes.c_int, ctypes.POINTER(_VARIANT)
        )(elem, prop_id, ctypes.byref(var))
        try:
            if hr == 0 and var.vt == cls._VT_BOOL:
                return bool(var.u.boolVal)
            return False
        finally:
            _OLEAUT32.VariantClear(ctypes.byref(var))

    def _select_best_document(
        self,
        root: ctypes.c_void_p,
        cond_doc: ctypes.c_void_p,
        focus_x: int,
        focus_y: int,
    ) -> tuple[ctypes.c_void_p, str, str]:
        """Return (doc_element_owned, doc_url, doc_title) for the active web tab."""

        docs = ctypes.c_void_p()
        hr = _com_vcall(
            root,
            6,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(root, self._TreeScope_Descendants, cond_doc, ctypes.byref(docs))
        if hr != 0 or not docs.value:
            return ctypes.c_void_p(), "", ""

        best_doc = ctypes.c_void_p()
        best_url = ""
        best_title = ""
        best_score = -1
        succeeded = False
        try:
            length = ctypes.c_int(0)
            _com_vcall(docs, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                docs, ctypes.byref(length)
            )
            rect = wintypes.RECT()
            for idx in range(min(length.value, 8)):
                item = ctypes.c_void_p()
                transferred = False
                try:
                    _com_vcall(
                        docs,
                        4,
                        ctypes.c_long,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(docs, idx, ctypes.byref(item))
                    if not item.value:
                        continue
                    url = self._read_bstr_prop(
                        item, self._UIA_ValueValuePropertyId
                    ).strip()
                    title = self._read_bstr_prop(
                        item, self._UIA_NamePropertyId
                    ).strip()
                    is_devtools_or_ext = url.startswith(
                        ("devtools://", "chrome-extension://")
                    )
                    is_browser_internal = url.startswith(
                        ("chrome://", "edge://", "brave://", "about:")
                    )
                    contains_point = False
                    if (
                        not is_devtools_or_ext
                        and not is_browser_internal
                        and _com_vcall(
                            item, 43, ctypes.c_long, ctypes.POINTER(wintypes.RECT)
                        )(item, ctypes.byref(rect))
                        == 0
                    ):
                        contains_point = (
                            rect.left <= focus_x < rect.right
                            and rect.top <= focus_y < rect.bottom
                        )
                    if is_devtools_or_ext:
                        score = 0
                    elif is_browser_internal:
                        score = 1
                    else:
                        route = classify_chess_url(url)
                        score = (
                            (6 if route.kind == "candidate_pvp" else 0)
                            + (4 if contains_point else 0)
                            + (2 if route.platform in {"chesscom", "lichess"} else 0)
                            + (2 if url else 0)
                        )
                    if score > best_score:
                        _com_release(best_doc)
                        best_doc = item
                        transferred = True
                        best_url = url
                        best_title = title
                        best_score = score
                finally:
                    if not transferred:
                        _com_release(item)
            succeeded = True
            return best_doc, best_url, best_title
        finally:
            _com_release(docs)
            if not succeeded:
                _com_release(best_doc)

    def _read_address_bar_url(
        self, root: ctypes.c_void_p, cond_url: ctypes.c_void_p
    ) -> str:
        found = ctypes.c_void_p()
        hr = _com_vcall(
            root,
            6,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(root, self._TreeScope_Descendants, cond_url, ctypes.byref(found))
        if hr != 0 or not found.value:
            return ""
        try:
            length = ctypes.c_int(0)
            _com_vcall(found, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                found, ctypes.byref(length)
            )
            for idx in range(min(length.value, 6)):
                item = ctypes.c_void_p()
                try:
                    _com_vcall(
                        found,
                        4,
                        ctypes.c_long,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(found, idx, ctypes.byref(item))
                    if not item.value:
                        continue
                    val = self._read_bstr_prop(
                        item, self._UIA_ValueValuePropertyId
                    ).strip()
                    if val and ("." in val or "://" in val) and " " not in val:
                        return val
                finally:
                    _com_release(item)
        finally:
            _com_release(found)
        return ""

    def _collect_interactive_controls(
        self,
        scope_elem: ctypes.c_void_p,
        cond_ctrl: ctypes.c_void_p,
        cache_req: ctypes.c_void_p,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        labels, classes, _ = self._collect_interactive_controls_with_non_card(
            scope_elem, cond_ctrl, cache_req
        )
        return labels, classes

    def _collect_interactive_controls_with_non_card(
        self,
        scope_elem: ctypes.c_void_p,
        cond_ctrl: ctypes.c_void_p,
        cache_req: ctypes.c_void_p,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        controls = ctypes.c_void_p()
        hr = _com_vcall(
            scope_elem,
            8,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            scope_elem,
            self._TreeScope_Descendants,
            cond_ctrl,
            cache_req,
            ctypes.byref(controls),
        )
        if hr != 0 or not controls.value:
            return (), (), ()

        labels: list[str] = []
        classes: list[str] = []
        non_card_labels: list[str] = []
        try:
            length = ctypes.c_int(0)
            _com_vcall(controls, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                controls, ctypes.byref(length)
            )
            # Do NOT filter out UIA_IsOffscreenPropertyId == True so scrolled-away
            # Resign / Offer Draw buttons remain detected up to 2000 elements.
            for idx in range(min(length.value, self._MAX_INTERACTIVE_CONTROLS)):
                item = ctypes.c_void_p()
                try:
                    _com_vcall(
                        controls,
                        4,
                        ctypes.c_long,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(controls, idx, ctypes.byref(item))
                    if not item.value:
                        continue
                    # Do NOT filter out disabled controls (UIA_IsEnabledPropertyId == False):
                    # on move 1 or if a user forces `disabled` via DevTools/uBlock,
                    # Resign / Abort / Offer Draw elements remain present in the DOM.
                    name = self._read_bstr_prop(
                        item, self._UIA_NamePropertyId, cached=True
                    ).strip()
                    help_text = self._read_bstr_prop(
                        item, self._UIA_HelpTextPropertyId, cached=True
                    ).strip()
                    cls_name = self._read_bstr_prop(
                        item, self._UIA_ClassNamePropertyId, cached=True
                    ).strip()
                    is_board_player_card = bool(
                        cls_name and _BOARD_PLAYER_CARD_CLASS_RE.search(cls_name)
                    )
                    if name:
                        labels.append(name)
                        if not is_board_player_card:
                            non_card_labels.append(name)
                    if help_text and help_text != name:
                        labels.append(help_text)
                        if not is_board_player_card:
                            non_card_labels.append(help_text)
                    if cls_name:
                        classes.append(cls_name)
                finally:
                    _com_release(item)
        finally:
            _com_release(controls)
        return tuple(labels), tuple(classes), tuple(non_card_labels)

    def _wakeup_lazy_accessibility(
        self, uia: ctypes.c_void_p, point_x: int, point_y: int, delay_sec: float = 0.16
    ) -> None:
        pt_elem = ctypes.c_void_p()
        try:
            pt = wintypes.POINT(point_x, point_y)
            _com_vcall(
                uia,
                7,
                ctypes.c_long,
                wintypes.POINT,
                ctypes.POINTER(ctypes.c_void_p),
            )(uia, pt, ctypes.byref(pt_elem))
        finally:
            _com_release(pt_elem)
        time.sleep(delay_sec)

    def _inspect_browser_window(
        self,
        win: _VisibleWindowInfo,
        *,
        focus_x: int,
        focus_y: int,
        overlaps_region: bool,
        uia_state: _UiaComState | None,
    ) -> BrowserDomSnapshot:
        win_cx = (win.left + win.right) // 2
        win_cy = (win.top + win.bottom) // 2
        if overlaps_region and (
            win.left <= focus_x < win.right and win.top <= focus_y < win.bottom
        ):
            target_x, target_y = focus_x, focus_y
        else:
            target_x, target_y = win_cx, win_cy

        probe = self._probe_window_responsiveness(win.hwnd)
        if probe == "hung":
            return BrowserDomSnapshot(
                hwnd=win.hwnd,
                window_title=win.window_title,
                window_class=win.window_class,
                url=None,
                exe_name=win.exe_name,
                overlaps_region=overlaps_region,
                has_chess_title=win.has_chess_title,
                is_hung=True,
            )
        if probe == "access_denied":
            return BrowserDomSnapshot(
                hwnd=win.hwnd,
                window_title=win.window_title,
                window_class=win.window_class,
                url=None,
                exe_name=win.exe_name,
                overlaps_region=overlaps_region,
                has_chess_title=win.has_chess_title,
                url_unreadable=True,
            )

        if uia_state is None:
            return BrowserDomSnapshot(
                hwnd=win.hwnd,
                window_title=win.window_title,
                window_class=win.window_class,
                url=None,
                exe_name=win.exe_name,
                overlaps_region=overlaps_region,
                has_chess_title=win.has_chess_title,
                url_unreadable=True,
            )

        uia = uia_state.uia
        root = ctypes.c_void_p()
        doc = ctypes.c_void_p()
        try:
            hr = _com_vcall(
                uia,
                6,
                ctypes.c_long,
                wintypes.HWND,
                ctypes.POINTER(ctypes.c_void_p),
            )(uia, wintypes.HWND(win.hwnd), ctypes.byref(root))
            if hr != 0 or not root.value:
                return BrowserDomSnapshot(
                    hwnd=win.hwnd,
                    window_title=win.window_title,
                    window_class=win.window_class,
                    url=None,
                    exe_name=win.exe_name,
                    overlaps_region=overlaps_region,
                    has_chess_title=win.has_chess_title,
                    url_unreadable=True,
                )

            doc, doc_url, doc_title = self._select_best_document(
                root, uia_state.cond_doc, target_x, target_y
            )
            url = doc_url or self._read_address_bar_url(root, uia_state.cond_url)

            if not url:
                self._wakeup_lazy_accessibility(
                    uia, target_x, target_y, delay_sec=0.12
                )
                _com_release(doc)
                doc, doc_url, doc_title = self._select_best_document(
                    root, uia_state.cond_doc, target_x, target_y
                )
                url = doc_url or self._read_address_bar_url(root, uia_state.cond_url)

            if not url:
                return BrowserDomSnapshot(
                    hwnd=win.hwnd,
                    window_title=win.window_title,
                    window_class=win.window_class,
                    url=None,
                    exe_name=win.exe_name,
                    overlaps_region=overlaps_region,
                    has_chess_title=win.has_chess_title,
                    url_unreadable=True,
                )

            route = classify_chess_url(url)
            if route.kind != "candidate_pvp":
                return BrowserDomSnapshot(
                    hwnd=win.hwnd,
                    window_title=win.window_title,
                    window_class=win.window_class,
                    url=url,
                    control_labels=(),
                    control_classes=(),
                    document_title=doc_title,
                    exe_name=win.exe_name,
                    overlaps_region=overlaps_region,
                    has_chess_title=win.has_chess_title,
                )

            scope = doc if doc.value else root
            labels, classes, non_card_labels = (
                self._collect_interactive_controls_with_non_card(
                    scope, uia_state.cond_ctrl, uia_state.cache_req
                )
            )
            if not doc.value or (not labels and not classes):
                self._wakeup_lazy_accessibility(
                    uia, target_x, target_y, delay_sec=0.16
                )
                _com_release(doc)
                doc, doc_url2, doc_title2 = self._select_best_document(
                    root, uia_state.cond_doc, target_x, target_y
                )
                if doc_url2:
                    url = doc_url2
                if doc_title2:
                    doc_title = doc_title2
                scope = doc if doc.value else root
                labels, classes, non_card_labels = (
                    self._collect_interactive_controls_with_non_card(
                        scope, uia_state.cond_ctrl, uia_state.cache_req
                    )
                )

            dom_unreadable = not bool(doc.value) or (not labels and not classes)
            return BrowserDomSnapshot(
                hwnd=win.hwnd,
                window_title=win.window_title,
                window_class=win.window_class,
                url=url,
                control_labels=labels,
                control_classes=classes,
                document_title=doc_title,
                exe_name=win.exe_name,
                overlaps_region=overlaps_region,
                has_chess_title=win.has_chess_title,
                dom_unreadable=dom_unreadable,
                non_card_control_labels=non_card_labels,
            )
        except OSError:
            return BrowserDomSnapshot(
                hwnd=win.hwnd,
                window_title=win.window_title,
                window_class=win.window_class,
                url=None,
                exe_name=win.exe_name,
                overlaps_region=overlaps_region,
                has_chess_title=win.has_chess_title,
                url_unreadable=True,
            )
        finally:
            _com_release(doc)
            _com_release(root)

    def _run_with_temporary_uia(
        self, fn: Callable[[_UiaComState | None], Any]
    ) -> Any:
        if sys.platform != "win32":
            return fn(None)
        coinit_done = False
        state: _UiaComState | None = None
        hr_init = _OLE32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        if hr_init in (0, 1):
            coinit_done = True
        try:
            state = self.create_uia_state()
            return fn(state)
        finally:
            if state is not None:
                state.release_all()
            if coinit_done:
                _OLE32.CoUninitialize()

    def inspect_region(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        *,
        uia_state: _UiaComState | None = None,
        _own_session: bool = False,
    ) -> list[BrowserDomSnapshot]:
        """Inspect browser windows visibly overlapping the scan region + all visible desktop browsers."""

        if sys.platform == "win32" and uia_state is None and not _own_session:
            return self._run_with_temporary_uia(
                lambda st: self.inspect_region(
                    left, top, width, height, uia_state=st, _own_session=True
                )
            )

        all_windows = self._enumerate_visible_windows()
        if not all_windows:
            return []

        browser_windows = [w for w in all_windows if w.is_browser]
        if not browser_windows:
            return []

        reg_left = int(left)
        reg_top = int(top)
        reg_w = max(int(width), 1)
        reg_h = max(int(height), 1)
        reg_right = reg_left + reg_w
        reg_bottom = reg_top + reg_h
        reg_cx = reg_left + reg_w // 2
        reg_cy = reg_top + reg_h // 2

        overlap_hwnds: set[int] = {
            w.hwnd
            for w in browser_windows
            if (
                w.left < reg_right
                and w.right > reg_left
                and w.top < reg_bottom
                and w.bottom > reg_top
            )
        }

        # Prioritize browser windows intersecting the scan region (exact AABB) first,
        # followed by all other visible browser windows on the desktop (defeating OBS / screen-clone bypasses).
        ordered_browsers = sorted(
            browser_windows,
            key=lambda w: 0 if w.hwnd in overlap_hwnds else 1,
        )

        snapshots: list[BrowserDomSnapshot] = []
        for win in ordered_browsers:
            overlaps = win.hwnd in overlap_hwnds
            if (
                overlaps
                and win.left <= reg_cx < win.right
                and win.top <= reg_cy < win.bottom
            ):
                fx, fy = reg_cx, reg_cy
            else:
                fx = (win.left + win.right) // 2
                fy = (win.top + win.bottom) // 2
            snapshots.append(
                self._inspect_browser_window(
                    win,
                    focus_x=fx,
                    focus_y=fy,
                    overlaps_region=overlaps,
                    uia_state=uia_state,
                )
            )
        return snapshots

    def inspect_at_point(
        self,
        center_x: int,
        center_y: int,
        *,
        uia_state: _UiaComState | None = None,
        _own_session: bool = False,
    ) -> BrowserDomSnapshot | None:
        if sys.platform == "win32" and uia_state is None and not _own_session:
            return self._run_with_temporary_uia(
                lambda st: self.inspect_at_point(
                    center_x, center_y, uia_state=st, _own_session=True
                )
            )

        all_windows = self._enumerate_visible_windows()
        target: _VisibleWindowInfo | None = None
        for win in all_windows:
            if win.left <= center_x < win.right and win.top <= center_y < win.bottom:
                target = win
                break
        if target is None:
            return None
        if not target.is_browser:
            return BrowserDomSnapshot(
                hwnd=target.hwnd,
                window_title=target.window_title,
                window_class=target.window_class,
                url=None,
                exe_name=target.exe_name,
            )
        return self._inspect_browser_window(
            target,
            focus_x=center_x,
            focus_y=center_y,
            overlaps_region=True,
            uia_state=uia_state,
        )


def is_fair_play_edition() -> bool:
    """Return True for duckchessanti build (or CHESSAI_FAIR_PLAY_GUARD=1 opt-in)."""

    if FORCE_FAIR_PLAY_EDITION or _build_edition.FORCE_FAIR_PLAY_EDITION:
        return True
    return os.getenv("CHESSAI_FAIR_PLAY_GUARD", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class NoOpFairPlayGuard:
    """Zero-overhead pass-through used in standard duckchess.exe edition."""

    def reset_cache(self) -> None:
        pass

    def close(self) -> None:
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
        return FairPlayVerdict(blocked=False)


@dataclass(slots=True)
class _UiaWorkItem:
    region_key: tuple[int, int, int, int]
    created_at: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event)
    verdict: FairPlayVerdict = field(default_factory=lambda: FairPlayVerdict(blocked=False))
    sync_waiters: int = 0
    abandoned: bool = False


class FairPlayGuard:
    """Single-worker persistent UIA Fair-Play Guard for duckchessanti."""

    def __init__(
        self,
        *,
        inspector: WindowsBrowserInspector | None = None,
        remote_client: RemoteGameStatusClient | None = None,
        check_interval_sec: float = 1.0,
        uia_timeout_sec: float = 1.8,
    ) -> None:
        self._inspector = inspector or WindowsBrowserInspector()
        self._remote_client = remote_client or RemoteGameStatusClient()
        self._check_interval_sec = check_interval_sec
        self._uia_timeout_sec = uia_timeout_sec
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._req_queue: queue.Queue[_UiaWorkItem | None] = queue.Queue(maxsize=8)
        self._worker_thread: threading.Thread | None = None
        self._inflight_item: _UiaWorkItem | None = None
        self._has_cached_verdict = False
        self._last_check_at = 0.0
        self._last_region_key: tuple[int, int, int, int] | None = None
        self._last_verdict = FairPlayVerdict(blocked=False)

    def reset_cache(self) -> None:
        with self._lock:
            self._has_cached_verdict = False
            self._last_check_at = 0.0
            self._last_region_key = None
            self._last_verdict = FairPlayVerdict(blocked=False)
            if self._inflight_item is not None:
                self._inflight_item.abandoned = True

    def close(self) -> None:
        closed_evt = getattr(self, "_closed", None)
        lock = getattr(self, "_lock", None)
        if closed_evt is None or lock is None:
            return
        if closed_evt.is_set():
            worker = getattr(self, "_worker_thread", None)
            if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
                worker.join(timeout=1.0)
            return

        closed_evt.set()
        with lock:
            worker = self._worker_thread
            req_q = self._req_queue
            while True:
                try:
                    queued = req_q.get_nowait()
                except queue.Empty:
                    break
                if queued is not None:
                    queued.abandoned = True
                    queued.done.set()
            if worker is not None:
                try:
                    req_q.put_nowait(None)
                except queue.Full:
                    pass

        if (
            worker is not None
            and worker.is_alive()
            and threading.current_thread() is not worker
        ):
            worker.join(timeout=1.5)

    def _has_visible_browser(self) -> bool:
        checker = getattr(self._inspector, "has_any_visible_browser_window", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                return True
        return True

    def _ensure_worker_started_locked(self) -> bool:
        if self._closed.is_set():
            return False
        if self._worker_thread is None:
            worker = threading.Thread(
                target=self._uia_worker_loop,
                name="duckchess-fairplay-uia",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()
        return True

    def _enqueue_item_locked(self, item: _UiaWorkItem) -> None:
        kept: list[_UiaWorkItem | None] = []
        while True:
            try:
                existing = self._req_queue.get_nowait()
            except queue.Empty:
                break
            if existing is None or existing.sync_waiters > 0:
                kept.append(existing)
            else:
                existing.abandoned = True
                existing.done.set()
        for kept_item in kept:
            try:
                self._req_queue.put_nowait(kept_item)
            except queue.Full:
                break
        try:
            self._req_queue.put_nowait(item)
        except queue.Full:
            # Extremely unlikely unless 8+ threads block simultaneously; wake oldest
            try:
                oldest = self._req_queue.get_nowait()
                if oldest is not None:
                    oldest.abandoned = True
                    oldest.verdict = FairPlayVerdict(
                        blocked=True,
                        reason=FAIR_PLAY_HUNG_BROWSER_MESSAGE,
                    )
                    oldest.done.set()
                self._req_queue.put_nowait(item)
            except (queue.Empty, queue.Full):
                pass

    def _uia_worker_loop(self) -> None:
        coinit_done = False
        uia = ctypes.c_void_p()
        cond_url = ctypes.c_void_p()
        cond_ctrl = ctypes.c_void_p()
        cond_doc = ctypes.c_void_p()
        cache_req = ctypes.c_void_p()
        uia_state: _UiaComState | None = None

        try:
            if sys.platform == "win32":
                hr_init = _OLE32.CoInitializeEx(None, _COINIT_MULTITHREADED)
                if hr_init in (0, 1):
                    coinit_done = True
                create_fn = getattr(self._inspector, "create_uia_state", None)
                if callable(create_fn):
                    uia_state = create_fn()
                    if uia_state is not None:
                        uia = uia_state.uia
                        cond_url = uia_state.cond_url
                        cond_ctrl = uia_state.cond_ctrl
                        cond_doc = uia_state.cond_doc
                        cache_req = uia_state.cache_req

            while not self._closed.is_set():
                work = self._req_queue.get()
                if work is None:
                    break
                if self._closed.is_set() or (work.abandoned and work.sync_waiters == 0):
                    work.done.set()
                    continue
                try:
                    verdict = self._compute_verdict(
                        work.region_key, uia_state=uia_state
                    )
                    work.verdict = verdict
                except Exception:
                    if self._has_visible_browser():
                        work.verdict = FairPlayVerdict(
                            blocked=True,
                            reason=FAIR_PLAY_UNREADABLE_URL_MESSAGE,
                        )
                    else:
                        work.verdict = FairPlayVerdict(blocked=False)
                finally:
                    now = time.monotonic()
                    with self._lock:
                        if self._inflight_item is work:
                            self._inflight_item = None
                        if (
                            self._last_region_key == work.region_key
                            and not work.abandoned
                        ):
                            self._last_verdict = work.verdict
                            self._last_check_at = now
                            self._has_cached_verdict = True
                    work.done.set()
        finally:
            if sys.platform == "win32":
                _com_release(cache_req)
                _com_release(cond_doc)
                _com_release(cond_ctrl)
                _com_release(cond_url)
                _com_release(uia)
                if coinit_done:
                    _OLE32.CoUninitialize()

    def _compute_verdict(
        self,
        region_key: tuple[int, int, int, int],
        *,
        uia_state: _UiaComState | None = None,
    ) -> FairPlayVerdict:
        left, top, width, height = region_key
        use_multi_region = hasattr(self._inspector, "inspect_region") and (
            not isinstance(self._inspector, WindowsBrowserInspector)
            or type(self._inspector).inspect_at_point
            is WindowsBrowserInspector.inspect_at_point
        )

        if use_multi_region:
            inspect_region_fn = self._inspector.inspect_region
            try:
                snapshots = inspect_region_fn(
                    left, top, width, height, uia_state=uia_state
                )
            except TypeError:
                snapshots = inspect_region_fn(left, top, width, height)
            last_allowed = FairPlayVerdict(blocked=False)
            for snap in snapshots:
                verdict = evaluate_fair_play_snapshot(
                    snap,
                    remote_fetcher=self._remote_client.get_status,
                )
                if verdict.blocked:
                    return verdict
                if verdict.platform is not None or verdict.url is not None:
                    last_allowed = verdict
            return last_allowed

        center_x = left + max(width, 1) // 2
        center_y = top + max(height, 1) // 2
        try:
            snapshot = self._inspector.inspect_at_point(
                center_x, center_y, uia_state=uia_state
            )
        except TypeError:
            snapshot = self._inspector.inspect_at_point(center_x, center_y)
        return evaluate_fair_play_snapshot(
            snapshot,
            remote_fetcher=self._remote_client.get_status,
        )

    def _timeout_verdict(self) -> FairPlayVerdict:
        if self._has_visible_browser():
            return FairPlayVerdict(
                blocked=True,
                reason=FAIR_PLAY_HUNG_BROWSER_MESSAGE,
            )
        return FairPlayVerdict(blocked=False)

    def check_region(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        *,
        force: bool = False,
    ) -> FairPlayVerdict:
        region_key = (left, top, width, height)
        now = time.monotonic()

        with self._lock:
            if self._closed.is_set():
                return self._last_verdict

            if not self._ensure_worker_started_locked():
                return self._last_verdict

            same_region = (
                self._has_cached_verdict and region_key == self._last_region_key
            )

            # Warm-cache path: fresh verdict already exists for this exact region
            if not force and same_region:
                if (now - self._last_check_at) < self._check_interval_sec:
                    return self._last_verdict

                if self._inflight_item is not None:
                    if (
                        now - self._inflight_item.created_at
                    ) >= self._uia_timeout_sec:
                        verdict = self._timeout_verdict()
                        self._last_verdict = verdict
                        self._last_check_at = now
                        return verdict
                    return self._last_verdict

                bg_item = _UiaWorkItem(region_key=region_key)
                self._inflight_item = bg_item
                self._enqueue_item_locked(bg_item)
                return self._last_verdict

            # Cold-cache / region-changed / force=True path: MUST wait synchronously
            # so tick #1 never leaks analysis before UIA verification finishes.
            if region_key != self._last_region_key:
                self._last_region_key = region_key
                self._has_cached_verdict = False

            if (
                not force
                and self._inflight_item is not None
                and self._inflight_item.region_key == region_key
                and not self._inflight_item.abandoned
            ):
                sync_item = self._inflight_item
            else:
                if self._inflight_item is not None:
                    self._inflight_item.abandoned = True
                sync_item = _UiaWorkItem(region_key=region_key)
                self._inflight_item = sync_item
                self._enqueue_item_locked(sync_item)
            sync_item.sync_waiters += 1

        elapsed = time.monotonic() - sync_item.created_at
        remaining = max(0.01, self._uia_timeout_sec - elapsed)
        finished = sync_item.done.wait(timeout=remaining)

        with self._lock:
            sync_item.sync_waiters = max(0, sync_item.sync_waiters - 1)

        if finished:
            return sync_item.verdict

        verdict = self._timeout_verdict()
        with self._lock:
            sync_item.abandoned = True
            if self._last_region_key == region_key:
                self._last_verdict = verdict
                self._last_check_at = time.monotonic()
                self._has_cached_verdict = True
        return verdict


def create_default_fair_play_guard() -> FairPlayGuard | NoOpFairPlayGuard:
    if is_fair_play_edition():
        return FairPlayGuard()
    return NoOpFairPlayGuard()


create_fair_play_guard = create_default_fair_play_guard
