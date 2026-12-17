from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import BUNDLE_DIR, PROJECT_DIR

PIECE_LABELS: tuple[str, ...] = tuple("PNBRQKpnbrqk")
EMPTY_LABEL = "."
SIGNATURE_SIZE = 36
SQUARE_SIZE = 72
SHIFT_PAD = 3
INNER_SIZE = SIGNATURE_SIZE - 2 * SHIFT_PAD
INNER_DIM = 2 * INNER_SIZE * INNER_SIZE
WOOD_GRAIN_DEADZONE = 0.011
_REF_GRAYS = (224.0, 132.0, 54.0)
_CORAL_CHECK_BGR = np.array([84.0, 94.0, 236.0], dtype=np.float32)
_RADIAL_CHECK_BGR = np.array([80.0, 90.0, 240.0], dtype=np.float32)


def build_check_glow_tiles(
    light_tiles: list[np.ndarray],
    dark_tiles: list[np.ndarray],
    size: int = SQUARE_SIZE,
) -> list[np.ndarray]:
    """Synthesize solid coral-red and radial red check-halo background tiles."""

    coords = (np.arange(size, dtype=np.float32) + 0.5 - size * 0.5) / (size * 0.5)
    gx, gy = np.meshgrid(coords, coords)
    radius = np.sqrt(gx * gx + gy * gy)
    fade = np.clip((radius - 0.18) / 0.78, 0.0, 1.0)
    radial_alpha = ((1.0 - fade) ** 1.5)[:, :, None] * 0.82

    glow_tiles: list[np.ndarray] = []
    for tiles in (light_tiles, dark_tiles):
        if not tiles:
            continue
        base = tiles[0].astype(np.float32)
        if base.shape[:2] != (size, size):
            base = cv2.resize(base, (size, size), interpolation=cv2.INTER_AREA)
        solid_coral = np.clip(base * 0.38 + _CORAL_CHECK_BGR * 0.62, 0.0, 255.0).astype(
            np.uint8
        )
        radial_halo = np.clip(
            base * (1.0 - radial_alpha) + _RADIAL_CHECK_BGR * radial_alpha,
            0.0,
            255.0,
        ).astype(np.uint8)
        glow_tiles.append(solid_coral)
        glow_tiles.append(radial_halo)
    return glow_tiles


def _resolve_atlas_path() -> Path | None:
    here = Path(__file__).resolve().parent / "assets" / "builtin_themes.npz"
    candidates = (
        here,
        BUNDLE_DIR / "app" / "vision" / "assets" / "builtin_themes.npz",
        PROJECT_DIR / "app" / "vision" / "assets" / "builtin_themes.npz",
        PROJECT_DIR / "_internal" / "app" / "vision" / "assets" / "builtin_themes.npz",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def compute_square_signature(square_bgr: np.ndarray) -> np.ndarray:
    """Compute the canonical (2, 36, 36) signed/unsigned local-contrast signature."""

    margin = max(2, square_bgr.shape[0] // 28)
    crop = square_bgr[margin:-margin, margin:-margin]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0)
    local_contrast = gray - blurred
    local_contrast = np.where(
        np.abs(local_contrast) <= WOOD_GRAIN_DEADZONE, 0.0, local_contrast
    )
    signed_edges = cv2.resize(
        np.clip(local_contrast * 4.0 + 0.5, 0.0, 1.0),
        (SIGNATURE_SIZE, SIGNATURE_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    edge_strength = cv2.resize(
        np.clip(np.abs(local_contrast) * 4.0, 0.0, 1.0),
        (SIGNATURE_SIZE, SIGNATURE_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    return np.stack((signed_edges, edge_strength), axis=0).astype(np.float32)


def _compute_gray_signature_batch(grays_01: np.ndarray) -> np.ndarray:
    """Compute (K, 2, 36, 36) signatures for K grayscale (72, 72) squares in [0, 1]."""

    k_count, side, _ = grays_01.shape
    if k_count == 0:
        return np.empty((0, 2, SIGNATURE_SIZE, SIGNATURE_SIZE), dtype=np.float32)
    margin = max(2, side // 28)
    crops = np.ascontiguousarray(
        grays_01[:, margin : side - margin, margin : side - margin],
        dtype=np.float32,
    )
    n = crops.shape[0]
    pad = (-n) % 4
    padded = np.pad(crops, ((0, pad), (0, 0), (0, 0)), mode="edge") if pad else crops
    blocks = np.ascontiguousarray(padded.reshape(-1, 4, crops.shape[1], crops.shape[2]).transpose(0, 2, 3, 1))
    out_padded = np.empty((padded.shape[0], 2, SIGNATURE_SIZE, SIGNATURE_SIZE), dtype=np.float32)
    for b_idx in range(blocks.shape[0]):
        blk = blocks[b_idx]
        blurred = cv2.GaussianBlur(blk, (0, 0), sigmaX=3.0)
        lc = blk - blurred
        lc[np.abs(lc) <= WOOD_GRAIN_DEADZONE] = 0.0
        r0 = cv2.resize(
            np.clip(lc * 4.0 + 0.5, 0.0, 1.0),
            (SIGNATURE_SIZE, SIGNATURE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        r1 = cv2.resize(
            np.clip(np.abs(lc) * 4.0, 0.0, 1.0),
            (SIGNATURE_SIZE, SIGNATURE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        out_padded[b_idx * 4 : (b_idx + 1) * 4, 0] = r0.transpose(2, 0, 1)
        out_padded[b_idx * 4 : (b_idx + 1) * 4, 1] = r1.transpose(2, 0, 1)
    return out_padded[:k_count]


def extract_live_empty_context(
    canonical_bgr: np.ndarray,
    signatures: np.ndarray,
    occ_scores: np.ndarray,
    highlighted_pair: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[int]]:
    """Extract live empty-square prototypes and clean light/dark tile BGR patches.

    Returns ``(empty_prototypes, light_tiles, dark_tiles, quiet_indices)``.
    """

    step = canonical_bgr.shape[0] // 8
    hl_set = set(highlighted_pair) if highlighted_pair is not None else set()

    light_indices = [i for i in range(64) if ((i // 8) + (i % 8)) % 2 == 0]
    dark_indices = [i for i in range(64) if ((i // 8) + (i % 8)) % 2 == 1]

    light_sorted = sorted(light_indices, key=lambda i: float(occ_scores[i]))
    dark_sorted = sorted(dark_indices, key=lambda i: float(occ_scores[i]))

    quiet_light = light_sorted[:10]
    quiet_dark = dark_sorted[:10]
    quiet_all = quiet_light + quiet_dark

    empty_sigs: list[np.ndarray] = [signatures[i] for i in quiet_all]
    flat_neutral = np.zeros((2, SIGNATURE_SIZE, SIGNATURE_SIZE), dtype=np.float32)
    flat_neutral[0] = 0.5
    empty_sigs.append(flat_neutral)

    def pick_clean_patches(sorted_indices: list[int]) -> list[np.ndarray]:
        unhighlighted = [i for i in sorted_indices[:10] if i not in hl_set]
        chosen = (unhighlighted or sorted_indices)[:3]
        patches: list[np.ndarray] = []
        for idx in chosen:
            r, c = divmod(idx, 8)
            patch = canonical_bgr[r * step : (r + 1) * step, c * step : (c + 1) * step]
            if patch.shape[0] != SQUARE_SIZE or patch.shape[1] != SQUARE_SIZE:
                patch = cv2.resize(patch, (SQUARE_SIZE, SQUARE_SIZE), interpolation=cv2.INTER_AREA)
            patches.append(patch.copy())
        # Synthesize a median clean tile to suppress coordinate glyphs on edge squares,
        # while keeping raw live tiles so textured/wood/marble grain amplitude is preserved.
        if len(patches) >= 2:
            med_tile = np.median(np.stack(patches, axis=0), axis=0).astype(np.uint8)
            return [med_tile, *patches[:2]]
        return patches[:1]

    light_tiles = pick_clean_patches(light_sorted)
    dark_tiles = pick_clean_patches(dark_sorted)

    # Also include actual highlighted empty tile if one of the highlighted squares is quiet.
    if hl_set:
        emp_cutoff = float(np.percentile(occ_scores[quiet_all], 95)) * 1.45 + 0.04
        for h_idx in hl_set:
            if float(occ_scores[h_idx]) <= emp_cutoff:
                r, c = divmod(h_idx, 8)
                h_patch = canonical_bgr[r * step : (r + 1) * step, c * step : (c + 1) * step]
                if h_patch.shape[:2] != (SQUARE_SIZE, SQUARE_SIZE):
                    h_patch = cv2.resize(
                        h_patch, (SQUARE_SIZE, SQUARE_SIZE), interpolation=cv2.INTER_AREA
                    )
                empty_sigs.append(signatures[h_idx])
                if ((h_idx // 8) + (h_idx % 8)) % 2 == 0:
                    light_tiles.append(h_patch.copy())
                else:
                    dark_tiles.append(h_patch.copy())

    return (
        np.stack(empty_sigs, axis=0).astype(np.float32),
        light_tiles,
        dark_tiles,
        quiet_all,
    )


@dataclass(slots=True)
class ThemeMatchResult:
    name: str
    prototypes: dict[str, np.ndarray]
    score: float
    occupied_confidence: float


class UniversalThemeAtlas:
    """Pre-bundled multi-platform piece sprite atlas (Chess.com, Lichess, ChessKid, PyChess)."""

    def __init__(self, atlas_path: Path | None = None) -> None:
        self._path = atlas_path or _resolve_atlas_path()
        self._loaded = False
        self._lock = threading.Lock()
        self.sprite_names: tuple[str, ...] = ()
        self.sprites_bgra: np.ndarray | None = None
        self.static_themes: list[tuple[str, dict[str, np.ndarray]]] = []

        self._index_matrix: np.ndarray | None = None
        self._index_norm: np.ndarray | None = None
        self._theme_slices: list[tuple[str, int, int, bool, int]] = []

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return bool(self.sprite_names or self.static_themes)
        with self._lock:
            if self._loaded:
                return bool(self.sprite_names or self.static_themes)
            self._loaded = True
            if self._path is None or not self._path.is_file():
                return False
            try:
                with np.load(self._path, allow_pickle=False) as data:
                    names = json.loads(str(data["theme_names"].item()))
                    sprites = data["sprites_bgra"].astype(np.uint8)
                    self.sprite_names = tuple(str(n) for n in names)
                    self.sprites_bgra = sprites

                    static_list: list[tuple[str, dict[str, np.ndarray]]] = []
                    if "static_theme_names" in data.files:
                        s_names = json.loads(str(data["static_theme_names"].item()))
                        for s_idx, s_name in enumerate(s_names):
                            p_map: dict[str, np.ndarray] = {}
                            for lbl in PIECE_LABELS:
                                key = f"static_{s_idx}_{lbl}"
                                if key in data.files:
                                    arr = data[key].astype(np.float32) * (1.0 / 255.0)
                                    if arr.ndim == 3:
                                        arr = arr[None, ...]
                                    p_map[lbl] = arr
                            if len(p_map) == 12:
                                static_list.append((str(s_name), p_map))
                    self.static_themes = static_list
            except Exception:
                self.sprite_names = ()
                self.sprites_bgra = None
                self.static_themes = []
                return False
        return bool(self.sprite_names or self.static_themes)

    @property
    def theme_count(self) -> int:
        if not self._ensure_loaded():
            return 0
        return len(self.sprite_names) + len(self.static_themes)

    def _ensure_index(self) -> bool:
        if not self._ensure_loaded():
            return False
        if self._index_matrix is not None:
            return True
        with self._lock:
            if self._index_matrix is not None:
                return True

            end = SIGNATURE_SIZE - SHIFT_PAD
            rows: list[np.ndarray] = []
            slices: list[tuple[str, int, int, bool, int]] = []
            cursor = 0
            n_bg = len(_REF_GRAYS)

            if self.sprites_bgra is not None and len(self.sprite_names) > 0:
                n_themes = len(self.sprite_names)
                # Convert BGRA sprites to grayscale foreground + alpha once in float32.
                bgr_f = self.sprites_bgra[:, :, :, :, :3].astype(np.float32)
                fg_gray = (
                    0.114 * bgr_f[:, :, :, :, 0]
                    + 0.587 * bgr_f[:, :, :, :, 1]
                    + 0.299 * bgr_f[:, :, :, :, 2]
                ) * (1.0 / 255.0)
                alpha = self.sprites_bgra[:, :, :, :, 3].astype(np.float32) * (1.0 / 255.0)

                bg_vals = np.array([g / 255.0 for g in _REF_GRAYS], dtype=np.float32)
                # Shape: (n_themes, 12, n_bg, 72, 72)
                comp = (
                    fg_gray[:, :, None, :, :] * alpha[:, :, None, :, :]
                    + bg_vals[None, None, :, None, None] * (1.0 - alpha[:, :, None, :, :])
                ).reshape(n_themes * 12 * n_bg, SQUARE_SIZE, SQUARE_SIZE)

                sigs = _compute_gray_signature_batch(comp)
                cropped = (
                    sigs[:, :, SHIFT_PAD:end, SHIFT_PAD:end]
                    .reshape(n_themes * 12 * n_bg, INNER_DIM)
                    .astype(np.float32, copy=False)
                )
                rows.append(cropped)
                step_rows = 12 * n_bg
                for t_idx, t_name in enumerate(self.sprite_names):
                    slices.append((t_name, cursor, cursor + step_rows, True, t_idx))
                    cursor += step_rows

            for s_idx, (s_name, p_map) in enumerate(self.static_themes):
                s_rows: list[np.ndarray] = []
                for lbl in PIECE_LABELS:
                    arr = p_map[lbl]
                    c_arr = arr[:, :, SHIFT_PAD:end, SHIFT_PAD:end].reshape(arr.shape[0], INNER_DIM)
                    s_rows.append(c_arr)
                cat = np.concatenate(s_rows, axis=0).astype(np.float32, copy=False)
                rows.append(cat)
                slices.append((s_name, cursor, cursor + cat.shape[0], False, s_idx))
                cursor += cat.shape[0]

            matrix = np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float32)
            self._index_matrix = matrix
            self._index_norm = np.sum(matrix * matrix, axis=1)
            self._theme_slices = slices
        return True

    def composite_sprite_theme(
        self,
        sprite_index: int,
        light_tiles: list[np.ndarray],
        dark_tiles: list[np.ndarray],
        empty_prototypes: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Composite 12 piece classes onto the live board's actual light & dark tiles."""

        assert self.sprites_bgra is not None
        pack = self.sprites_bgra[sprite_index]
        base_tiles = [*light_tiles[:3], *dark_tiles[:3]]
        # Add synthetic olive-yellow highlighted variants of the live light/dark tiles
        # so pieces standing on last-move highlight squares match cleanly too.
        hl_color = np.array([68.0, 214.0, 232.0], dtype=np.float32)
        if light_tiles:
            hl_l = np.clip(
                light_tiles[0].astype(np.float32) * 0.45 + hl_color * 0.55, 0, 255
            ).astype(np.uint8)
            base_tiles.append(hl_l)
        if dark_tiles:
            hl_d = np.clip(
                dark_tiles[0].astype(np.float32) * 0.45 + hl_color * 0.55, 0, 255
            ).astype(np.uint8)
            base_tiles.append(hl_d)
        check_tiles = build_check_glow_tiles(light_tiles, dark_tiles, SQUARE_SIZE)
        all_tiles = [*base_tiles, *check_tiles]
        n_base = len(base_tiles)

        tiles_arr = np.stack([t.astype(np.float32) for t in all_tiles], axis=0)
        tiles_gray = (
            0.114 * tiles_arr[:, :, :, 0]
            + 0.587 * tiles_arr[:, :, :, 1]
            + 0.299 * tiles_arr[:, :, :, 2]
        ) * (1.0 / 255.0)
        n_all = tiles_gray.shape[0]

        pack_f = pack.astype(np.float32)
        fg_gray = (
            0.114 * pack_f[:, :, :, 0]
            + 0.587 * pack_f[:, :, :, 1]
            + 0.299 * pack_f[:, :, :, 2]
        ) * (1.0 / 255.0)
        alpha = pack_f[:, :, :, 3] * (1.0 / 255.0)

        batch_squares: list[np.ndarray] = []
        class_counts: list[int] = []
        for c_idx, sym in enumerate(PIECE_LABELS):
            use_n = n_all if sym in ("K", "k") else n_base
            tg = tiles_gray[:use_n]
            comp_c = (
                fg_gray[c_idx][None, :, :] * alpha[c_idx][None, :, :]
                + tg * (1.0 - alpha[c_idx][None, :, :])
            )
            batch_squares.append(comp_c)
            class_counts.append(use_n)

        all_sigs = _compute_gray_signature_batch(np.concatenate(batch_squares, axis=0))
        prototypes: dict[str, np.ndarray] = {EMPTY_LABEL: empty_prototypes.copy()}
        offset = 0
        for sym, cnt in zip(PIECE_LABELS, class_counts):
            prototypes[sym] = all_sigs[offset : offset + cnt]
            offset += cnt
        return prototypes

    def find_best_theme(
        self,
        canonical_bgr: np.ndarray,
        signatures: np.ndarray,
        occ_scores: np.ndarray,
        army_colors: dict[int, tuple[str, float]],
        highlighted_pair: tuple[int, int] | None = None,
        *,
        top_k: int = 4,
    ) -> list[tuple[str, dict[str, np.ndarray]]]:
        """Rank all bundled themes via BLAS GEMM and return top-K live-composited candidates."""

        if not self._ensure_index():
            return []
        assert self._index_matrix is not None and self._index_norm is not None

        empty_protos, light_tiles, dark_tiles, quiet_all = extract_live_empty_context(
            canonical_bgr, signatures, occ_scores, highlighted_pair
        )

        end = SIGNATURE_SIZE - SHIFT_PAD
        inv_dim = 1.0 / INNER_DIM
        w0 = np.ascontiguousarray(
            signatures[:, :, SHIFT_PAD:end, SHIFT_PAD:end].reshape(64, INNER_DIM),
            dtype=np.float32,
        )
        w0_norm = np.sum(w0 * w0, axis=1)

        # Stage 1 index sprites were rendered on flat reference tiles, so compare
        # against a flat neutral empty vector (same domain!) plus theme-free occ_scores.
        flat_empty = np.zeros((1, 2, INNER_SIZE, INNER_SIZE), dtype=np.float32)
        flat_empty[:, 0] = 0.5
        flat_vec = flat_empty.reshape(1, INNER_DIM)
        flat_norm = float(np.sum(flat_vec * flat_vec))
        d_flat_empty = (
            np.maximum(0.0, w0_norm + flat_norm - 2.0 * (w0 @ flat_vec.T).ravel())
            * inv_dim
        )

        emp_occ_ref = float(np.percentile(occ_scores[quiet_all], 90))
        occ_floor = max(0.085, emp_occ_ref * 1.32)

        # Single BLAS GEMM against all 100 themes!
        all_d = (
            np.maximum(
                0.0,
                w0_norm[:, None]
                + self._index_norm[None, :]
                - 2.0 * (w0 @ self._index_matrix.T),
            )
            * inv_dim
        )

        n_bg = len(_REF_GRAYS)
        back_rank_mask = np.zeros(64, dtype=bool)
        back_rank_mask[:8] = True
        back_rank_mask[56:] = True

        stage1_ranked: list[tuple[float, bool, int, str]] = []
        for t_name, start_col, end_col, is_sprite, idx_in_kind in self._theme_slices:
            sub = all_d[:, start_col:end_col]
            if is_sprite:
                class_d = sub.reshape(64, 12, n_bg).min(axis=2)
            else:
                _, p_map = self.static_themes[idx_in_kind]
                cols: list[np.ndarray] = []
                c_off = 0
                for lbl in PIECE_LABELS:
                    cnt = p_map[lbl].shape[0]
                    cols.append(sub[:, c_off : c_off + cnt].min(axis=1))
                    c_off += cnt
                class_d = np.stack(cols, axis=1)

            order = np.argsort(class_d, axis=1)
            best_c = order[:, 0]
            best_d = class_d[np.arange(64), best_c]
            second_d = class_d[np.arange(64), order[:, 1]]

            occ_mask = (best_d < d_flat_empty * 0.98) & (occ_scores >= occ_floor)
            n_occ = int(np.count_nonzero(occ_mask))
            if not (2 <= n_occ <= 32):
                continue

            occ_c = best_c[occ_mask]
            w_kings = int(np.count_nonzero(occ_c == 5))
            b_kings = int(np.count_nonzero(occ_c == 11))
            w_pawns = int(np.count_nonzero(occ_c == 0))
            b_pawns = int(np.count_nonzero(occ_c == 6))
            back_pawns = int(
                np.count_nonzero(occ_mask & back_rank_mask & ((best_c == 0) | (best_c == 6)))
            )

            margins = (second_d[occ_mask] - best_d[occ_mask]) / (second_d[occ_mask] + 1e-7)
            absolutes = 1.0 / (1.0 + best_d[occ_mask] * 14.0)
            occ_sep = np.clip(
                (d_flat_empty[occ_mask] - best_d[occ_mask]) / (d_flat_empty[occ_mask] + 1e-7),
                0.0,
                1.0,
            )
            raw_piece_score = float(np.mean(0.50 * margins + 0.30 * absolutes + 0.20 * occ_sep))

            penalty = 0.0
            if w_kings != 1:
                penalty += 0.14 if w_kings == 0 else 0.10 * (w_kings - 1)
            if b_kings != 1:
                penalty += 0.14 if b_kings == 0 else 0.10 * (b_kings - 1)
            if w_pawns > 8:
                penalty += 0.08 * (w_pawns - 8)
            if b_pawns > 8:
                penalty += 0.08 * (b_pawns - 8)
            if back_pawns > 0:
                penalty += 0.12 * back_pawns

            if army_colors:
                agree = 0
                checked = 0
                for sq_i in np.flatnonzero(occ_mask):
                    ac = army_colors.get(int(sq_i))
                    if ac is not None and ac[1] >= 0.52:
                        checked += 1
                        is_white_pred = int(best_c[sq_i]) < 6
                        if is_white_pred == (ac[0] == "w"):
                            agree += 1
                if checked >= 2:
                    ratio = agree / checked
                    if ratio < 0.85:
                        penalty += (0.85 - ratio) * 0.65

            stage1_ranked.append((raw_piece_score - penalty, is_sprite, idx_in_kind, t_name))

        if not stage1_ranked:
            return []

        stage1_ranked.sort(key=lambda item: item[0], reverse=True)
        candidates: list[tuple[str, dict[str, np.ndarray]]] = []
        for _score, is_sprite, idx_in_kind, t_name in stage1_ranked[:top_k]:
            if is_sprite:
                protos = self.composite_sprite_theme(
                    idx_in_kind, light_tiles, dark_tiles, empty_protos
                )
            else:
                _, p_map = self.static_themes[idx_in_kind]
                protos = {EMPTY_LABEL: empty_protos.copy()}
                for lbl, arr in p_map.items():
                    protos[lbl] = arr.copy()
            candidates.append((t_name, protos))
        return candidates


_GLOBAL_ATLAS: UniversalThemeAtlas | None = None
_GLOBAL_ATLAS_LOCK = threading.Lock()


def get_builtin_atlas() -> UniversalThemeAtlas:
    global _GLOBAL_ATLAS
    if _GLOBAL_ATLAS is None:
        with _GLOBAL_ATLAS_LOCK:
            if _GLOBAL_ATLAS is None:
                _GLOBAL_ATLAS = UniversalThemeAtlas()
    return _GLOBAL_ATLAS
