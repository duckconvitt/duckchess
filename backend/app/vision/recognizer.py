from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import chess
import cv2
import numpy as np

from app.vision.theme_atlas import (
    WOOD_GRAIN_DEADZONE,
    build_check_glow_tiles,
    extract_live_empty_context,
    get_builtin_atlas,
)


PIECE_LABELS = tuple("PNBRQKpnbrqk")
EMPTY_LABEL = "."
SIGNATURE_SIZE = 36
BOARD_SIZE = 576
SHIFT_PAD = 3
INNER_SIGNATURE_SIZE = SIGNATURE_SIZE - 2 * SHIFT_PAD
INNER_SIGNATURE_DIM = 2 * INNER_SIGNATURE_SIZE * INNER_SIGNATURE_SIZE
MAX_THEME_BANK_SIZE = 32


def _build_radial_dot_masks(step: int, sig_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_px = (step - 1) * 0.5
    ys, xs = np.ogrid[:step, :step]
    r2 = (xs - center_px) ** 2 + (ys - center_px) ** 2
    dot_inner_r2 = (6.4 * step / 48.0) ** 2
    ring_min_r2 = (7.6 * step / 48.0) ** 2
    ring_max_r2 = (15.5 * step / 48.0) ** 2
    dot_center_mask = r2 <= dot_inner_r2
    dot_ring_mask = (r2 >= ring_min_r2) & (r2 <= ring_max_r2)

    sig_center = (sig_size - 1) * 0.5
    sys_g, sxs_g = np.ogrid[:sig_size, :sig_size]
    sr2 = (sxs_g - sig_center) ** 2 + (sys_g - sig_center) ** 2
    sig_border = np.zeros((sig_size, sig_size), dtype=bool)
    sig_border[3 : sig_size - 3, 3 : sig_size - 3] = True
    sig_ring_mask = sig_border & (sr2 >= 42.0) & (sr2 <= 175.0)
    return dot_center_mask, dot_ring_mask, sig_ring_mask


_DOT_CENTER_MASK, _DOT_RING_MASK, _SIG_RING_MASK = _build_radial_dot_masks(
    BOARD_SIZE // 8, SIGNATURE_SIZE
)


class CalibrationError(ValueError):
    pass


class RecognitionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class BoardRecognition:
    board_fen: str
    confidence: float
    orientation: str
    labels: tuple[str, ...]
    square_confidences: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["labels"] = list(self.labels)
        data["square_confidences"] = list(self.square_confidences)
        return data


@dataclass(frozen=True, slots=True)
class OccupancyRecognition:
    """Theme-tolerant view of which squares contain a piece."""

    occupied: int
    confidence: float
    orientation: str
    square_confidences: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PieceColorRecognition:
    """Independent white/black/empty classification for every board square."""

    white: int
    black: int
    confidence: float
    orientation: str
    labels: tuple[str, ...]
    square_confidences: tuple[float, ...]

    @property
    def occupied(self) -> int:
        return self.white | self.black


@dataclass(frozen=True, slots=True)
class BoardRegion:
    """Pixel bounds of a detected 8x8 board inside a larger capture."""

    left: int
    top: int
    size: int
    confidence: float

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.top : self.top + self.size, self.left : self.left + self.size]


@dataclass(frozen=True, slots=True)
class OpeningDetection:
    """Theme-free opening position inferred directly from board geometry & colours."""

    fen: str
    board_fen: str
    orientation: Literal["white", "black"]
    moves_uci: tuple[str, ...]
    confidence: float


@dataclass(slots=True)
class _ThemeProfile:
    """Stored prototype set for one learned board/piece theme."""

    prototypes: dict[str, np.ndarray]
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class _FrameCache:
    """Per-frame intermediate cache shared across multiple vision passes."""

    image_id: int
    shape: tuple[int, ...]
    canonical: np.ndarray
    squares: list[np.ndarray]
    signatures: np.ndarray | None = None
    occ_scores: np.ndarray | None = None
    fill_labs: np.ndarray | None = None
    red_glow_mask: np.ndarray | None = None
    proto_version: tuple[object, ...] | None = None
    proto_labels: list[str] | None = None
    proto_min_dists: np.ndarray | None = None
    proto_class_masks: list[np.ndarray] | None = None
    occupancy: OccupancyRecognition | None = None
    highlighted_visual: tuple[int, int] | None = None
    single_highlighted_visual: int | None = None
    highlighted_computed: bool = False


class TemplateRecognizer:
    """Recognizer calibrated from a known position shown with one board theme."""

    def __init__(self, calibration_path: Path) -> None:
        self._path = calibration_path
        self._prototypes: dict[str, np.ndarray] = {}
        self._visual_samples: np.ndarray | None = None
        self._orientation: Literal["white", "black"] = "white"
        self._metadata: dict[str, object] = {}
        self._theme_bank: list[_ThemeProfile] = []
        self._proto_cache: tuple[
            tuple[object, ...],
            list[str],
            np.ndarray,
            np.ndarray,
            list[np.ndarray],
        ] | None = None
        self._active_frame_cache: _FrameCache | None = None
        self._calibrating: bool = False
        if calibration_path.exists():
            self.load()

    @contextmanager
    def frame_cache(self, image: np.ndarray) -> Iterator[None]:
        """Reuse canonical resize, 64 signatures and distance matrices for one frame."""

        existing = self._active_frame_cache
        image_id = id(image)
        shape = image.shape
        if (
            existing is not None
            and existing.image_id == image_id
            and existing.shape == shape
        ):
            yield
            return

        canonical = self._prepare_board(image)
        squares = self._split_squares(canonical)
        cache = _FrameCache(
            image_id=image_id,
            shape=shape,
            canonical=canonical,
            squares=squares,
        )
        previous = self._active_frame_cache
        self._active_frame_cache = cache
        try:
            yield
        finally:
            self._active_frame_cache = previous

    def _get_frame_entry(self, image: np.ndarray) -> _FrameCache:
        cache = self._active_frame_cache
        if (
            cache is not None
            and cache.image_id == id(image)
            and cache.shape == image.shape
        ):
            return cache
        canonical = self._prepare_board(image)
        return _FrameCache(
            image_id=id(image),
            shape=image.shape,
            canonical=canonical,
            squares=self._split_squares(canonical),
        )

    def _get_prototype_matrix(
        self,
    ) -> tuple[
        tuple[object, ...],
        list[str],
        np.ndarray,
        np.ndarray,
        list[np.ndarray],
    ]:
        version = tuple(
            (label, id(arr), arr.shape) for label, arr in self._prototypes.items()
        )
        if self._proto_cache is not None and self._proto_cache[0] == version:
            return self._proto_cache

        labels = list(self._prototypes.keys())
        proto_list: list[np.ndarray] = []
        proto_class_indices: list[int] = []
        end = SIGNATURE_SIZE - SHIFT_PAD
        for class_idx, label in enumerate(labels):
            arr = self._prototypes[label]
            cropped = (
                arr[:, :, SHIFT_PAD:end, SHIFT_PAD:end]
                .reshape(arr.shape[0], INNER_SIGNATURE_DIM)
                .astype(np.float32, copy=False)
            )
            proto_list.append(cropped)
            proto_class_indices.extend([class_idx] * arr.shape[0])

        matrix = np.ascontiguousarray(np.concatenate(proto_list, axis=0), dtype=np.float32)
        matrix_norm = np.sum(matrix * matrix, axis=1)
        class_idx_arr = np.array(proto_class_indices, dtype=np.int32)
        class_masks = [class_idx_arr == ci for ci in range(len(labels))]
        self._proto_cache = (version, labels, matrix, matrix_norm, class_masks)
        return self._proto_cache

    @property
    def calibrated(self) -> bool:
        return bool(self._prototypes)

    @property
    def orientation(self) -> str:
        return self._orientation

    @property
    def metadata(self) -> dict[str, object]:
        return dict(self._metadata)

    @classmethod
    def _synthesize_king_check_glow_signatures(
        cls,
        square_bgr: np.ndarray,
        king_signature: np.ndarray,
    ) -> list[np.ndarray]:
        """Synthesize solid-coral and radial-halo red check-glow King prototypes."""

        h, w = square_bgr.shape[:2]
        bg_bgr = cls._square_background_color(square_bgr)
        sq_f = square_bgr.astype(np.float32)
        bgr_diff = np.linalg.norm(sq_f - bg_bgr[None, None, :], axis=2)

        edge36 = king_signature[1].copy()
        edge36[:4, :] = 0.0
        edge36[-4:, :] = 0.0
        edge36[:, :4] = 0.0
        edge36[:, -4:] = 0.0
        thr = max(0.14, float(np.percentile(edge36[4:-4, 4:-4], 82)) * 0.55)
        em = edge36 >= thr
        xs = np.arange(SIGNATURE_SIZE)[None, :]
        has_row = em.sum(axis=1) >= 2
        x_first = np.argmax(em, axis=1)
        x_last = (SIGNATURE_SIZE - 1) - np.argmax(em[:, ::-1], axis=1)
        span_ok = has_row & ((x_last - x_first) >= 4)
        inside36 = (
            span_ok[:, None]
            & (xs >= x_first[:, None])
            & (xs <= x_last[:, None])
        ).astype(np.float32)
        inside_full = cv2.resize(inside36, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.45

        fg_alpha = np.clip((bgr_diff - 8.0) / 18.0, 0.0, 1.0)
        if np.count_nonzero(inside_full) >= 16:
            in_diffs = bgr_diff[inside_full]
            fg_thr = max(12.0, 0.30 * float(np.median(in_diffs)))
            strong_in = int(np.count_nonzero(in_diffs >= fg_thr))
            if strong_in < int(in_diffs.size * 0.45):
                # Low-contrast piece body inside dark outline: keep full interior body.
                fg_alpha = np.where(inside_full, np.maximum(fg_alpha, 0.96), fg_alpha)
            else:
                # High-contrast piece: keep foreground body, allow crown gaps to show red glow.
                fg_alpha = np.where(
                    inside_full & (bgr_diff >= fg_thr * 0.85),
                    np.maximum(fg_alpha, 0.96),
                    fg_alpha,
                )
        fg_alpha = cv2.GaussianBlur(fg_alpha.astype(np.float32), (3, 3), sigmaX=0.7)[
            :, :, None
        ]

        base_tile = np.broadcast_to(
            np.clip(np.rint(bg_bgr), 0, 255).astype(np.uint8), (h, w, 3)
        ).copy()
        glow_tiles = build_check_glow_tiles([base_tile], [], size=h)
        out: list[np.ndarray] = []
        for gt in glow_tiles:
            comp = np.clip(
                sq_f * fg_alpha + gt.astype(np.float32) * (1.0 - fg_alpha),
                0.0,
                255.0,
            ).astype(np.uint8)
            out.append(cls._signature(comp))
        return out

    def _get_calibrated_lightness_priors(self) -> tuple[float | None, float | None]:
        w_val = self._metadata.get("white_l_prior")
        b_val = self._metadata.get("black_l_prior")
        if isinstance(w_val, (int, float)) and isinstance(b_val, (int, float)):
            wf = float(w_val)
            bf = float(b_val)
            if np.isfinite(wf) and np.isfinite(bf) and (wf - bf) >= 24.0:
                return wf, bf
        return None, None

    def calibrate(
        self,
        image: np.ndarray,
        fen: str,
        orientation: Literal["white", "black"] = "white",
    ) -> dict[str, object]:
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            raise CalibrationError(f"FEN hiệu chỉnh không hợp lệ: {exc}") from exc

        canonical = self._prepare_board(image)
        requested_orientation = orientation
        inferred_orientation = self.infer_orientation_from_position(image, board)
        if inferred_orientation is not None:
            orientation = inferred_orientation
        samples: dict[str, list[np.ndarray]] = {label: [] for label in (*PIECE_LABELS, EMPTY_LABEL)}
        visual_samples: list[np.ndarray] = []
        king_square_crops: list[tuple[str, np.ndarray, np.ndarray]] = []
        squares_list = self._split_squares(canonical)
        for visual_index, square_image in enumerate(squares_list):
            square = self._visual_index_to_square(visual_index, orientation)
            piece = board.piece_at(square)
            label = piece.symbol() if piece else EMPTY_LABEL
            signature = self._signature(square_image)
            samples[label].append(signature)
            visual_samples.append(signature)
            if label in ("K", "k"):
                king_square_crops.append((label, square_image, signature))

        for k_label, k_crop, k_sig in king_square_crops:
            samples[k_label].extend(
                self._synthesize_king_check_glow_signatures(k_crop, k_sig)
            )

        missing = [label for label in PIECE_LABELS if not samples[label]]
        if not samples[EMPTY_LABEL]:
            raise CalibrationError("Vị trí hiệu chỉnh phải có ít nhất một ô trống")

        # Record calibrated White & Black L* lightness priors for <6-piece endgames.
        cal_sigs = np.stack(visual_samples).astype(np.float32)
        _cal_occ, cal_fill_labs, _cal_red = self._extract_board_color_features_full(
            canonical, cal_sigs
        )
        w_ls: list[float] = []
        b_ls: list[float] = []
        for visual_index in range(64):
            sq = self._visual_index_to_square(visual_index, orientation)
            p = board.piece_at(sq)
            if p is None:
                continue
            if p.color == chess.WHITE:
                w_ls.append(float(cal_fill_labs[visual_index, 0]))
            else:
                b_ls.append(float(cal_fill_labs[visual_index, 0]))
        white_l_prior: float | None = None
        black_l_prior: float | None = None
        if w_ls and b_ls:
            med_w = float(np.median(w_ls))
            med_b = float(np.median(b_ls))
            if med_w - med_b >= 24.0:
                white_l_prior = med_w
                black_l_prior = med_b

        prototypes = {
            label: np.stack(label_samples).astype(np.float32)
            for label, label_samples in samples.items()
            if label_samples
        }
        metadata: dict[str, object] = {
            "fen": fen,
            "orientation": orientation,
            "requested_orientation": requested_orientation,
            "orientation_corrected": orientation != requested_orientation,
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "classes": sorted(prototypes),
            "missing_classes": missing,
        }
        if white_l_prior is not None and black_l_prior is not None:
            metadata["white_l_prior"] = white_l_prior
            metadata["black_l_prior"] = black_l_prior

        previous_prototypes = self._prototypes
        previous_visual_samples = self._visual_samples
        previous_orientation = self._orientation
        previous_metadata = self._metadata
        self._prototypes = prototypes
        self._visual_samples = cal_sigs
        self._orientation = orientation
        self._metadata = metadata

        self._calibrating = True
        try:
            check = self.recognize(image)
        finally:
            self._calibrating = False
        expected = board.board_fen()
        if check.board_fen != expected:
            self._prototypes = previous_prototypes
            self._visual_samples = previous_visual_samples
            self._orientation = previous_orientation
            self._metadata = previous_metadata
            raise CalibrationError(
                "Hiệu chỉnh tự kiểm tra thất bại: FEN không khớp hình bàn cờ "
                "hoặc vùng chọn chưa bao trọn bàn cờ. Hãy nhập FEN của đúng vị trí "
                "đang hiển thị rồi chọn đủ bốn cạnh."
            )

        try:
            self._calibrating = True
            try:
                observed_occupancy = self.recognize_occupancy(image)
            finally:
                self._calibrating = False
        except RecognitionError as exc:
            self._prototypes = previous_prototypes
            self._visual_samples = previous_visual_samples
            self._orientation = previous_orientation
            self._metadata = previous_metadata
            raise CalibrationError(
                "Không thể kiểm tra độc lập vị trí quân. Hãy chọn đủ bàn cờ và thử lại."
            ) from exc

        expected_occupancy = board.occupied
        occupancy_mismatch = int(observed_occupancy.occupied) ^ int(expected_occupancy)
        if occupancy_mismatch:
            self._prototypes = previous_prototypes
            self._visual_samples = previous_visual_samples
            self._orientation = previous_orientation
            self._metadata = previous_metadata
            changed_occupancy = occupancy_mismatch.bit_count()
            raise CalibrationError(
                "FEN không khớp hình bàn cờ: lệch "
                f"{changed_occupancy} ô có quân. "
                "Hãy nhập FEN của đúng vị trí đang hiển thị rồi hiệu chỉnh lại."
            )

        if not missing and EMPTY_LABEL in prototypes:
            self._upsert_theme_bank(prototypes, metadata)

        self.save()
        return {
            **self.metadata,
            "confidence": check.confidence,
            "board_fen": check.board_fen,
        }

    @property
    def theme_count(self) -> int:
        return len(self._theme_bank)

    @property
    def builtin_theme_count(self) -> int:
        return get_builtin_atlas().theme_count

    @staticmethod
    def occupied_piece_confidence(recognition: BoardRecognition) -> float:
        """Mean classification confidence across only the non-empty squares."""

        occ_confs = [
            recognition.square_confidences[idx]
            for idx, lbl in enumerate(recognition.labels)
            if lbl != EMPTY_LABEL
        ]
        if not occ_confs:
            return 0.0
        return float(np.mean(occ_confs))

    @staticmethod
    def should_flip_orientation(
        colors: PieceColorRecognition,
        board_fen: str | None = None,
    ) -> bool:
        """Detect if white and black armies are clearly on their opposite home halves."""

        if colors.confidence < 0.62:
            return False
        total_pieces = int(colors.occupied).bit_count()
        if total_pieces < 3:
            return False

        upper_ranks = int(chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8)
        lower_ranks = int(chess.BB_RANK_1 | chess.BB_RANK_2 | chess.BB_RANK_3)
        white_bb = int(colors.white)
        black_bb = int(colors.black)
        white_high = (white_bb & upper_ranks).bit_count()
        white_low = (white_bb & lower_ranks).bit_count()
        black_low = (black_bb & lower_ranks).bit_count()
        black_high = (black_bb & upper_ranks).bit_count()

        if (
            white_high >= 10
            and black_low >= 10
            and white_low <= 2
            and black_high <= 2
        ):
            return True

        # Ported v2.3 rank-weighted LAB army + pawn + back-rank evidence score
        # (positive = current orientation matches home halves; negative = inverted).
        lab_rank_score = 0.0
        for sq in range(64):
            bit = 1 << sq
            if not (int(colors.occupied) & bit):
                continue
            rank = sq >> 3
            is_w = bool(white_bb & bit)
            if rank <= 1:
                lab_rank_score += 2.0 if is_w else -2.0
            elif rank == 2:
                lab_rank_score += 1.0 if is_w else -1.0
            elif rank == 5:
                lab_rank_score += -1.0 if is_w else 1.0
            elif rank >= 6:
                lab_rank_score += -2.0 if is_w else 2.0

        if total_pieces >= 6 and board_fen is None and lab_rank_score <= -4.0:
            return True

        if board_fen is not None:
            try:
                board = chess.Board(f"{board_fen} w - - 0 1")
            except ValueError:
                board = None
            if board is not None:
                total_pawns = (
                    len(board.pieces(chess.PAWN, chess.WHITE))
                    + len(board.pieces(chess.PAWN, chess.BLACK))
                )
                pawn_weight = 0.35 if total_pawns <= 1 else 1.0
                pawn_score = 0.0
                back_rank_score = 0.0
                for sq, piece in board.piece_map().items():
                    rank = chess.square_rank(sq)
                    sym = piece.symbol()
                    if sym == "P":
                        if rank == 1:
                            pawn_score += 2.2 * pawn_weight
                        elif rank in (2, 3):
                            pawn_score += 1.15 * pawn_weight
                        elif rank == 6:
                            pawn_score -= 2.2 * pawn_weight
                        elif rank in (4, 5):
                            pawn_score -= 1.15 * pawn_weight
                    elif sym == "p":
                        if rank == 6:
                            pawn_score += 2.2 * pawn_weight
                        elif rank in (4, 5):
                            pawn_score += 1.15 * pawn_weight
                        elif rank == 1:
                            pawn_score -= 2.2 * pawn_weight
                        elif rank in (2, 3):
                            pawn_score -= 1.15 * pawn_weight
                    elif sym in ("K", "R"):
                        if rank == 0:
                            back_rank_score += 2.0
                        elif rank == 7:
                            back_rank_score -= 2.0
                    elif sym in ("k", "r"):
                        if rank == 7:
                            back_rank_score += 2.0
                        elif rank == 0:
                            back_rank_score -= 2.0
                    elif sym in ("Q", "B", "N"):
                        if rank == 0:
                            back_rank_score += 0.9
                        elif rank == 7:
                            back_rank_score -= 0.9
                    elif sym in ("q", "b", "n"):
                        if rank == 7:
                            back_rank_score += 0.9
                        elif rank == 0:
                            back_rank_score -= 0.9

                # Check if both kings are simultaneously in check under current orientation
                # (impossible in legal chess, caused by inverted pawn attack directions).
                w_check = chess.Board(f"{board_fen} w - - 0 1").is_check()
                b_check = chess.Board(f"{board_fen} b - - 0 1").is_check()
                if w_check and b_check:
                    return True

                combined = 0.65 * lab_rank_score + pawn_score + back_rank_score
                threshold = -3.0 if total_pieces >= 6 else -3.8
                if combined <= threshold:
                    return True
        elif total_pieces >= 10 and lab_rank_score <= -3.0:
            return True

        return False

    def _infer_midgame_orientation_from_features(
        self,
        entry: _FrameCache,
        occ_scores: np.ndarray,
        fill_labs: np.ndarray,
    ) -> Literal["white", "black"] | None:
        """Port of Android v2.3 inferMidGameOrientationFromFeatures (6..32 pieces + evidence fallback)."""

        order = np.argsort(occ_scores)[::-1]
        best_k = 0
        best_ratio = 0.0
        for k in range(6, 33):
            occ_min = float(occ_scores[order[k - 1]])
            emp_max = float(occ_scores[order[k]])
            if occ_min < 0.10 or emp_max > occ_min * 0.56:
                continue
            ratio = (occ_min + 0.01) / (emp_max + 0.01)
            if ratio > best_ratio:
                best_ratio = ratio
                best_k = k

        w_prior, b_prior = self._get_calibrated_lightness_priors()
        if best_k >= 6 and best_ratio >= 1.85:
            occ_vis = [int(order[i]) for i in range(best_k)]
            army = self._classify_two_army_colors(
                fill_labs,
                occ_vis,
                white_l_prior=w_prior,
                black_l_prior=b_prior,
            )
            if len(army) == best_k:
                white_bottom_score = 0
                for vi in occ_vis:
                    row = vi // 8
                    is_w = army[vi][0] == "w"
                    if row <= 1:
                        white_bottom_score += -2 if is_w else 2
                    elif row == 2:
                        white_bottom_score += -1 if is_w else 1
                    elif row == 5:
                        white_bottom_score += 1 if is_w else -1
                    elif row >= 6:
                        white_bottom_score += 2 if is_w else -2
                if white_bottom_score >= 3:
                    return "white"
                if white_bottom_score <= -3:
                    return "black"

        combined = self._evaluate_orientation_evidence_from_features(
            entry, occ_scores, fill_labs
        )
        if combined >= 2.0:
            return "white"
        if combined <= -2.0:
            return "black"
        return None

    def _evaluate_orientation_evidence_from_features(
        self,
        entry: _FrameCache,
        occ_scores: np.ndarray,
        fill_labs: np.ndarray,
    ) -> float:
        """Port of Android v2.3 evaluateOrientationEvidence (2..32 pieces)."""

        order = np.argsort(occ_scores)[::-1]
        best_k = 0
        best_ratio = 0.0
        for k in range(2, 33):
            occ_min = float(occ_scores[order[k - 1]])
            emp_max = float(occ_scores[order[k]])
            if occ_min < 0.10 or emp_max > occ_min * 0.56:
                continue
            ratio = (occ_min + 0.01) / (emp_max + 0.01)
            if ratio > best_ratio:
                best_ratio = ratio
                best_k = k

        if best_k < 2 or best_ratio < 1.85:
            best_k = 0
            best_ratio = 0.0
            for k in range(2, 33):
                occ_min = float(occ_scores[order[k - 1]])
                emp_max = float(occ_scores[order[k]])
                if occ_min < 0.08 or emp_max > occ_min * 0.72:
                    continue
                ratio = (occ_min + 0.01) / (emp_max + 0.01)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_k = k

        if best_k >= 2 and best_ratio >= 1.38:
            occ_vis = [int(order[i]) for i in range(best_k)]
        else:
            occ_vis = [
                int(order[i])
                for i in range(min(32, len(order)))
                if float(occ_scores[order[i]]) >= 0.11
            ]
            if len(occ_vis) < 2:
                return 0.0

        w_prior, b_prior = self._get_calibrated_lightness_priors()
        army = self._classify_two_army_colors(
            fill_labs,
            occ_vis,
            white_l_prior=w_prior,
            black_l_prior=b_prior,
        )
        has_army = len(army) == len(occ_vis)
        lab_row_score = 0.0
        if has_army:
            for vi in occ_vis:
                row = vi // 8
                is_w = army[vi][0] == "w"
                if row <= 1:
                    lab_row_score += -2.0 if is_w else 2.0
                elif row == 2:
                    lab_row_score += -1.0 if is_w else 1.0
                elif row == 5:
                    lab_row_score += 1.0 if is_w else -1.0
                elif row >= 6:
                    lab_row_score += 2.0 if is_w else -2.0

        pawn_score = 0.0
        back_rank_score = 0.0
        legality_delta = 0.0
        if self.calibrated:
            _e, proto_labels, min_d, class_masks = self._compute_prototype_distances_on_entry(
                entry
            )
            white_cis = [
                (ci, lbl)
                for ci, lbl in enumerate(proto_labels)
                if lbl in PIECE_LABELS and lbl.isupper()
            ]
            black_cis = [
                (ci, lbl)
                for ci, lbl in enumerate(proto_labels)
                if lbl in PIECE_LABELS and lbl.islower()
            ]
            all_cis = white_cis + black_cis
            detected: dict[int, str] = {}
            total_pawns = 0
            for vi in occ_vis:
                pool = (
                    (white_cis if army[vi][0] == "w" else black_cis)
                    if has_army
                    else all_cis
                )
                if not pool:
                    pool = all_cis
                if not pool:
                    continue
                best_lbl = "."
                best_dist = float("inf")
                for ci, lbl in pool:
                    d = float(min_d[vi, class_masks[ci]].min())
                    if d < best_dist:
                        best_dist = d
                        best_lbl = lbl
                detected[vi] = best_lbl
                if best_lbl in ("P", "p"):
                    total_pawns += 1

            pawn_weight = 0.35 if total_pawns <= 1 else 1.0
            for vi, ch in detected.items():
                row = vi // 8
                if ch == "P":
                    if row == 6:
                        pawn_score += 2.2 * pawn_weight
                    elif row in (4, 5):
                        pawn_score += 1.15 * pawn_weight
                    elif row == 1:
                        pawn_score -= 2.2 * pawn_weight
                    elif row in (2, 3):
                        pawn_score -= 1.15 * pawn_weight
                elif ch == "p":
                    if row == 1:
                        pawn_score += 2.2 * pawn_weight
                    elif row in (2, 3):
                        pawn_score += 1.15 * pawn_weight
                    elif row == 6:
                        pawn_score -= 2.2 * pawn_weight
                    elif row in (4, 5):
                        pawn_score -= 1.15 * pawn_weight
                elif ch in ("K", "R"):
                    if row == 7:
                        back_rank_score += 2.0
                    elif row == 0:
                        back_rank_score -= 2.0
                elif ch in ("k", "r"):
                    if row == 0:
                        back_rank_score += 2.0
                    elif row == 7:
                        back_rank_score -= 2.0
                elif ch in ("Q", "B", "N"):
                    if row == 7:
                        back_rank_score += 0.9
                    elif row == 0:
                        back_rank_score -= 0.9
                elif ch in ("q", "b", "n"):
                    if row == 0:
                        back_rank_score += 0.9
                    elif row == 7:
                        back_rank_score -= 0.9

            # Compare double-check impossibility across white-bottom vs black-bottom mappings.
            vis_labels = [detected.get(i, EMPTY_LABEL) for i in range(64)]
            fen_w = self._visual_labels_to_board_fen(vis_labels, "white")
            fen_b = self._visual_labels_to_board_fen(vis_labels, "black")
            try:
                bw_w = chess.Board(f"{fen_w} w - - 0 1").is_check()
                bw_b = chess.Board(f"{fen_w} b - - 0 1").is_check()
                bb_w = chess.Board(f"{fen_b} w - - 0 1").is_check()
                bb_b = chess.Board(f"{fen_b} b - - 0 1").is_check()
                if (bw_w and bw_b) and not (bb_w and bb_b):
                    legality_delta -= 4.0
                elif (bb_w and bb_b) and not (bw_w and bw_b):
                    legality_delta += 4.0
            except ValueError:
                pass

        return 0.65 * lab_row_score + pawn_score + back_rank_score + legality_delta

    def evaluate_orientation_evidence(self, image: np.ndarray) -> float:
        """Return positive evidence for ``white`` at bottom, negative for ``black``."""

        with self.frame_cache(image):
            entry = self._get_frame_entry(image)
            occ_scores, fill_labs = self._get_board_color_features(entry)
            return self._evaluate_orientation_evidence_from_features(
                entry, occ_scores, fill_labs
            )

    def infer_midgame_orientation(
        self,
        image: np.ndarray,
    ) -> Literal["white", "black"] | None:
        """Infer ``'white'`` or ``'black'`` orientation on 2..32-piece boards."""

        with self.frame_cache(image):
            entry = self._get_frame_entry(image)
            occ_scores, fill_labs = self._get_board_color_features(entry)
            direct = self._infer_midgame_orientation_from_features(
                entry, occ_scores, fill_labs
            )
            if direct is not None:
                return direct
            evidence = self._evaluate_orientation_evidence_from_features(
                entry, occ_scores, fill_labs
            )
            if evidence >= 1.25:
                return "white"
            if evidence <= -1.25:
                return "black"
            return None

    def _upsert_theme_bank(
        self,
        prototypes: dict[str, np.ndarray],
        metadata: dict[str, object],
    ) -> None:
        """Store or refresh a complete 12-piece theme profile in the bank."""

        probe_labels = ("P", "p", "K", "k", EMPTY_LABEL)
        if not all(lbl in prototypes for lbl in (*PIECE_LABELS, EMPTY_LABEL)):
            return

        def mean_vec(proto_map: dict[str, np.ndarray]) -> np.ndarray:
            return np.concatenate(
                [proto_map[lbl].mean(axis=0).ravel() for lbl in probe_labels]
            )

        new_vec = mean_vec(prototypes)
        copied = {lbl: arr.copy() for lbl, arr in prototypes.items()}
        clean_meta = {
            k: v
            for k, v in metadata.items()
            if k
            in {
                "image_width",
                "image_height",
                "classes",
                "theme",
                "white_l_prior",
                "black_l_prior",
            }
        }
        kept: list[_ThemeProfile] = []
        for existing in self._theme_bank:
            if all(lbl in existing.prototypes for lbl in probe_labels):
                mse = float(np.mean((mean_vec(existing.prototypes) - new_vec) ** 2))
                if mse < 0.006:
                    continue
            kept.append(existing)
        kept.append(_ThemeProfile(prototypes=copied, metadata=clean_meta))
        self._theme_bank = kept[-MAX_THEME_BANK_SIZE:]

    def select_best_theme(
        self,
        image: np.ndarray,
        *,
        allow_builtin: bool = True,
        force_check: bool = False,
        update_orientation: bool = False,
    ) -> bool:
        """Switch or adapt piece & empty prototypes to best match ``image``."""

        atlas = get_builtin_atlas() if allow_builtin else None
        has_builtin = bool(atlas is not None and atlas.theme_count > 0)
        if not self._theme_bank and not has_builtin and not self._prototypes:
            return False

        was_uncalibrated = not self.calibrated
        if not was_uncalibrated and not force_check:
            if self.board_pattern_score(image) < 1.75:
                return False
        saved_prototypes = self._prototypes
        saved_metadata = self._metadata

        with self.frame_cache(image):
            entry = self._get_frame_entry(image)
            if entry.signatures is None:
                entry.signatures = self._extract_signatures(entry.canonical)
            occ_scores, fill_labs = self._get_board_color_features(entry)
            hl_vis = self._infer_highlighted_visual_pair(entry.squares)
            live_empty_protos, _lt, _dt, quiet_all = extract_live_empty_context(
                entry.canonical, entry.signatures, occ_scores, hl_vis
            )
            emp_occ_ref = float(np.percentile(occ_scores[quiet_all], 90))
            occ_hint = [
                int(i)
                for i in range(64)
                if float(occ_scores[i]) >= max(0.09, emp_occ_ref * 1.42)
            ]
            army_hint = (
                self._classify_two_army_colors(fill_labs, occ_hint)
                if len(occ_hint) >= 2
                else {}
            )

            def evaluate_current() -> tuple[bool, float, float, float, int]:
                if not self._prototypes or EMPTY_LABEL not in self._prototypes:
                    return False, 0.0, 0.0, 0.0, 64
                try:
                    rec = self.recognize(image)
                    occ = self.recognize_occupancy(image)
                    board = chess.Board(f"{rec.board_fen} w - - 0 1")
                except (RecognitionError, ValueError):
                    return False, 0.0, 0.0, 0.0, 64

                n_pieces = len(board.piece_map())
                if not (2 <= n_pieces <= 32):
                    return False, 0.0, 0.0, 0.0, 64

                # Allow checked-king repair when 1 king is temporarily dimmed by red check glow.
                if (
                    len(board.pieces(chess.KING, chess.WHITE)) == 0
                    or len(board.pieces(chess.KING, chess.BLACK)) == 0
                ) and occ.confidence >= 0.55:
                    w_bb = int(board.occupied_co[chess.WHITE])
                    b_bb = int(board.occupied_co[chess.BLACK])
                    try:
                        repaired_fen = self.repair_checked_king_board_fen(
                            image, rec.board_fen, occ.occupied, w_bb, b_bb
                        )
                    except TypeError:
                        repaired_fen = rec.board_fen
                    if repaired_fen != rec.board_fen:
                        try:
                            board = chess.Board(f"{repaired_fen} w - - 0 1")
                            n_pieces = len(board.piece_map())
                        except ValueError:
                            pass

                back_ranks = int(chess.BB_RANK_1 | chess.BB_RANK_8)
                mismatch_bits = (int(board.occupied) ^ int(occ.occupied)).bit_count()
                piece_conf = self.occupied_piece_confidence(rec)

                occ_vis_curr = [
                    v_idx
                    for v_idx, lbl in enumerate(rec.labels)
                    if lbl != EMPTY_LABEL
                ]
                army_curr = (
                    self._classify_two_army_colors(fill_labs, occ_vis_curr)
                    if len(occ_vis_curr) >= 2
                    else army_hint
                )
                color_ok = True
                color_ratio = 1.0
                if army_curr:
                    checked = 0
                    agreed = 0
                    for v_idx in occ_vis_curr:
                        ac = army_curr.get(v_idx)
                        if ac is not None and ac[1] >= 0.54:
                            checked += 1
                            if rec.labels[v_idx].isupper() == (ac[0] == "w"):
                                agreed += 1
                    if checked >= 2:
                        color_ratio = agreed / checked
                        max_disagree = max(1, int(checked * 0.16))
                        color_ok = (checked - agreed) <= max_disagree

                valid = (
                    len(board.pieces(chess.KING, chess.WHITE)) == 1
                    and len(board.pieces(chess.KING, chess.BLACK)) == 1
                    and len(board.pieces(chess.PAWN, chess.WHITE)) <= 8
                    and len(board.pieces(chess.PAWN, chess.BLACK)) <= 8
                    and not (int(board.pawns) & back_ranks)
                    and 2 <= n_pieces <= 32
                    and occ.confidence >= 0.60
                    and mismatch_bits <= 1
                    and color_ok
                )
                score = (
                    0.60 * piece_conf
                    + 0.22 * rec.confidence
                    + 0.18 * occ.confidence
                    - 0.05 * mismatch_bits
                    - max(0.0, 1.0 - color_ratio) * 0.25
                )
                return valid, score, piece_conf, rec.confidence, mismatch_bits

            cur_valid, cur_score, cur_pconf, cur_rconf, cur_mm = evaluate_current()
            if (
                cur_valid
                and cur_mm == 0
                and (
                    (not force_check and cur_pconf >= 0.78)
                    or (cur_pconf >= 0.86 and cur_rconf >= 0.85)
                )
            ):
                return False

            best_protos: dict[str, np.ndarray] | None = None
            best_meta: dict[str, object] = {}
            best_score = cur_score if cur_valid else 0.0
            best_pconf = cur_pconf if cur_valid else 0.0
            best_rconf = cur_rconf if cur_valid else 0.0
            margin_needed = 0.025 if cur_valid else 0.0

            min_pconf_req = 0.54 if (was_uncalibrated or force_check) else 0.72
            min_rconf_req = 0.70 if (was_uncalibrated or force_check) else 0.80

            def consider(
                cand_protos: dict[str, np.ndarray],
                cand_meta: dict[str, object],
            ) -> None:
                nonlocal best_protos, best_meta, best_score, best_pconf, best_rconf
                self._prototypes = cand_protos
                c_valid, c_score, c_pconf, c_rconf, _c_mm = evaluate_current()
                if not c_valid or c_pconf < min_pconf_req or c_rconf < min_rconf_req:
                    return
                if c_score > best_score + margin_needed:
                    best_protos = cand_protos
                    best_meta = cand_meta
                    best_score = c_score
                    best_pconf = c_pconf
                    best_rconf = c_rconf

            # 1. Try current active piece prototypes with live empty-square refresh
            # (handles switching board texture while keeping the same piece set).
            if saved_prototypes and all(lbl in saved_prototypes for lbl in PIECE_LABELS):
                refreshed_current = {
                    lbl: arr for lbl, arr in saved_prototypes.items()
                }
                refreshed_current[EMPTY_LABEL] = live_empty_protos
                consider(refreshed_current, dict(saved_metadata))

            # 2. Try user-learned theme bank (both original and live-empty refreshed).
            for profile in reversed(self._theme_bank):
                consider(profile.prototypes, profile.metadata)
                if all(lbl in profile.prototypes for lbl in PIECE_LABELS):
                    adapted_prof = {
                        lbl: arr for lbl, arr in profile.prototypes.items()
                    }
                    adapted_prof[EMPTY_LABEL] = live_empty_protos
                    consider(adapted_prof, profile.metadata)

            # 3. Search pre-bundled 100-theme multi-platform sprite & signature atlas.
            if has_builtin and atlas is not None:
                assert entry.signatures is not None
                atlas_candidates = atlas.find_best_theme(
                    entry.canonical,
                    entry.signatures,
                    occ_scores,
                    army_hint,
                    hl_vis,
                    top_k=4,
                )
                for theme_name, cand_protos in atlas_candidates:
                    consider(
                        cand_protos,
                        {
                            "theme": theme_name,
                            "classes": sorted(cand_protos.keys()),
                            "missing_classes": [],
                        },
                    )
                    if best_protos is not None and best_pconf >= 0.84 and best_rconf >= 0.88:
                        break

            if best_protos is None or best_pconf < min_pconf_req or best_rconf < min_rconf_req:
                self._prototypes = saved_prototypes
                self._metadata = saved_metadata
                return False

            self._prototypes = {lbl: arr.copy() for lbl, arr in best_protos.items()}
            if was_uncalibrated or update_orientation:
                inferred_ori = self._infer_midgame_orientation_from_features(
                    entry, occ_scores, fill_labs
                )
                if inferred_ori is None:
                    ev = self._evaluate_orientation_evidence_from_features(
                        entry, occ_scores, fill_labs
                    )
                    if ev >= 1.25:
                        inferred_ori = "white"
                    elif ev <= -1.25:
                        inferred_ori = "black"
                if inferred_ori is not None:
                    self._orientation = inferred_ori
        self._metadata = {
            **saved_metadata,
            **best_meta,
            "orientation": self._orientation,
        }
        try:
            self.save(fsync=False)
        except OSError:
            pass
        return True

    def set_orientation(
        self,
        orientation: Literal["white", "black"],
    ) -> dict[str, object]:
        """Change visual-square mapping without changing piece identities.

        A white rook is still a white rook after the website rotates the
        board. Earlier versions regrouped the 64 calibration samples whenever
        this setting changed. That silently relabelled white pieces as black
        pieces (and king/queen/bishop as other classes) after a few flips.
        Only the mapping from visual cells to chess squares may change here.
        """

        if orientation not in {"white", "black"}:
            raise CalibrationError(f"Hướng bàn không hợp lệ: {orientation}")
        if orientation == self._orientation:
            return self.metadata
        self._orientation = orientation
        self._metadata = {
            **self._metadata,
            "orientation": orientation,
        }
        if self.calibrated:
            self.save()
        return self.metadata

    @classmethod
    def _extract_signatures(cls, canonical: np.ndarray) -> np.ndarray:
        """Compute all 64 (2, 36, 36) local-contrast signatures in one pass."""

        step = BOARD_SIZE // 8
        margin = max(2, step // 28)
        full_gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
        signatures = np.empty((64, 2, SIGNATURE_SIZE, SIGNATURE_SIZE), dtype=np.float32)
        index = 0
        for row in range(8):
            y0 = row * step + margin
            y1 = (row + 1) * step - margin
            for col in range(8):
                x0 = col * step + margin
                x1 = (col + 1) * step - margin
                gray = full_gray[y0:y1, x0:x1]
                blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0)
                local_contrast = gray - blurred
                local_contrast = np.where(
                    np.abs(local_contrast) <= WOOD_GRAIN_DEADZONE,
                    0.0,
                    local_contrast,
                )
                signatures[index, 0] = cv2.resize(
                    np.clip(local_contrast * 4.0 + 0.5, 0.0, 1.0),
                    (SIGNATURE_SIZE, SIGNATURE_SIZE),
                    interpolation=cv2.INTER_AREA,
                )
                signatures[index, 1] = cv2.resize(
                    np.clip(np.abs(local_contrast) * 4.0, 0.0, 1.0),
                    (SIGNATURE_SIZE, SIGNATURE_SIZE),
                    interpolation=cv2.INTER_AREA,
                )
                index += 1
        return signatures

    def _compute_prototype_distances(
        self,
        image: np.ndarray,
    ) -> tuple[_FrameCache, list[str], np.ndarray, list[np.ndarray]]:
        """Compute per-square min MSE across all prototypes with two-stage ±3 px shift search."""

        entry = self._get_frame_entry(image)
        return self._compute_prototype_distances_on_entry(entry)

    def _compute_prototype_distances_on_entry(
        self,
        entry: _FrameCache,
    ) -> tuple[_FrameCache, list[str], np.ndarray, list[np.ndarray]]:
        version, labels, matrix, matrix_norm, class_masks = self._get_prototype_matrix()
        if (
            entry.proto_version == version
            and entry.proto_min_dists is not None
            and entry.proto_labels is not None
            and entry.proto_class_masks is not None
        ):
            return entry, entry.proto_labels, entry.proto_min_dists, entry.proto_class_masks

        if entry.signatures is None:
            entry.signatures = self._extract_signatures(entry.canonical)
        sigs = entry.signatures

        pad = SHIFT_PAD
        inner = INNER_SIGNATURE_SIZE
        dim = INNER_SIGNATURE_DIM
        inv_dim = 1.0 / dim

        # Stage 1: zero-shift BLAS GEMM for all 64 squares.
        w0 = np.ascontiguousarray(
            sigs[:, :, pad : pad + inner, pad : pad + inner].reshape(64, dim),
            dtype=np.float32,
        )
        w0_norm = np.sum(w0 * w0, axis=1)
        d0 = np.maximum(0.0, w0_norm[:, None] + matrix_norm[None, :] - 2.0 * (w0 @ matrix.T)) * inv_dim
        min_d = d0.copy()

        # Stage 2: adaptive ±3 px shift search only for squares not cleanly matched at (0, 0).
        need_shift = np.flatnonzero(min_d.min(axis=1) > 0.008)
        if need_shift.size > 0:
            coarse_shifts = [
                (dy, dx)
                for dy in (-2, 0, 2)
                for dx in (-2, 0, 2)
                if not (dy == 0 and dx == 0)
            ]
            all_coarse_shifts = [(0, 0), *coarse_shifts]
            n_sq = need_shift.size
            sub_sigs = sigs[need_shift]
            stride = len(coarse_shifts)
            wc = np.empty((n_sq * stride, dim), dtype=np.float32)
            for si, (dy, dx) in enumerate(coarse_shifts):
                wc[si::stride] = sub_sigs[
                    :, :, pad + dy : pad + dy + inner, pad + dx : pad + dx + inner
                ].reshape(n_sq, dim)
            wc_norm = np.sum(wc * wc, axis=1)
            dc = (
                np.maximum(0.0, wc_norm[:, None] + matrix_norm[None, :] - 2.0 * (wc @ matrix.T))
                * inv_dim
            ).reshape(n_sq, stride, matrix.shape[0])
            all_coarse_dists = np.concatenate([d0[need_shift, None, :], dc], axis=1)
            min_d[need_shift] = np.minimum(min_d[need_shift], all_coarse_dists.min(axis=1))
            best_coarse_idx = np.argmin(all_coarse_dists.min(axis=2), axis=1)

            fine_offsets = (
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),           (0, 1),
                (1, -1),  (1, 0),  (1, 1),
            )
            wf = np.empty((n_sq * 8, dim), dtype=np.float32)
            for idx_i in range(n_sq):
                cy, cx = all_coarse_shifts[int(best_coarse_idx[idx_i])]
                for fi, (oy, ox) in enumerate(fine_offsets):
                    sy = max(-pad, min(pad, cy + oy))
                    sx = max(-pad, min(pad, cx + ox))
                    wf[idx_i * 8 + fi] = sub_sigs[
                        idx_i, :, pad + sy : pad + sy + inner, pad + sx : pad + sx + inner
                    ].reshape(dim)
            wf_norm = np.sum(wf * wf, axis=1)
            df = (
                np.maximum(0.0, wf_norm[:, None] + matrix_norm[None, :] - 2.0 * (wf @ matrix.T))
                * inv_dim
            ).reshape(n_sq, 8, matrix.shape[0]).min(axis=1)
            min_d[need_shift] = np.minimum(min_d[need_shift], df)

        entry.proto_version = version
        entry.proto_labels = labels
        entry.proto_min_dists = min_d
        entry.proto_class_masks = class_masks
        return entry, labels, min_d, class_masks

    @staticmethod
    def _kings_chebyshev_dist(sq_a: int, sq_b: int) -> int:
        return max(
            abs(chess.square_rank(sq_a) - chess.square_rank(sq_b)),
            abs(chess.square_file(sq_a) - chess.square_file(sq_b)),
        )

    @classmethod
    def _is_plausible_chess_board(cls, board: chess.Board) -> bool:
        wk = list(board.pieces(chess.KING, chess.WHITE))
        bk = list(board.pieces(chess.KING, chess.BLACK))
        if len(wk) != 1 or len(bk) != 1:
            return False
        if cls._kings_chebyshev_dist(wk[0], bk[0]) < 2:
            return False
        if int(board.pawns) & int(chess.BB_RANK_1 | chess.BB_RANK_8):
            return False
        if (
            len(board.pieces(chess.PAWN, chess.WHITE)) > 8
            or len(board.pieces(chess.PAWN, chess.BLACK)) > 8
        ):
            return False
        if (
            int(board.occupied_co[chess.WHITE]).bit_count() > 16
            or int(board.occupied_co[chess.BLACK]).bit_count() > 16
        ):
            return False
        return True

    def recognize(
        self,
        image: np.ndarray,
        *,
        _skip_legal_repair: bool = False,
    ) -> BoardRecognition:
        if not self.calibrated:
            raise RecognitionError("Chưa hiệu chỉnh bộ nhận diện")
        entry, proto_labels, min_d, class_masks = self._compute_prototype_distances(image)
        num_classes = len(proto_labels)
        class_dists = np.empty((64, num_classes), dtype=np.float32)
        for ci, mask in enumerate(class_masks):
            class_dists[:, ci] = min_d[:, mask].min(axis=1)

        order = np.argsort(class_dists, axis=1)
        best_indices = order[:, 0]
        labels = [proto_labels[int(idx)] for idx in best_indices]
        best_dists = class_dists[np.arange(64), best_indices]
        if num_classes > 1:
            second_dists = class_dists[np.arange(64), order[:, 1]]
        else:
            second_dists = best_dists + 1.0
        margins = np.maximum(0.0, (second_dists - best_dists) / (second_dists + 1e-8))
        absolutes = 1.0 / (1.0 + best_dists * 12.0)
        confidences_arr = np.clip(0.7 * margins + 0.3 * absolutes, 0.0, 1.0)

        board_fen = self._labels_to_board_fen(labels)
        if (
            not _skip_legal_repair
            and not self._calibrating
            and "K" in self._prototypes
            and "k" in self._prototypes
            and EMPTY_LABEL in self._prototypes
        ):
            try:
                probe_board = chess.Board(f"{board_fen} w - - 0 1")
            except ValueError:
                probe_board = None
            if probe_board is not None and not self._is_plausible_chess_board(probe_board):
                repaired_fen = self._repair_board_on_entry(
                    entry=entry,
                    board_fen=board_fen,
                    occupied=0,
                    white=0,
                    black=0,
                )
                if repaired_fen != board_fen:
                    board_fen = repaired_fen
                    rep_board = chess.Board(f"{board_fen} w - - 0 1")
                    for v_idx in range(64):
                        sq = self._visual_index_to_square(v_idx, self._orientation)
                        p = rep_board.piece_at(sq)
                        new_lbl = p.symbol() if p is not None else EMPTY_LABEL
                        if labels[v_idx] != new_lbl:
                            labels[v_idx] = new_lbl
                            confidences_arr[v_idx] = max(
                                float(confidences_arr[v_idx]), 0.66
                            )

        confidences = [float(val) for val in confidences_arr]
        return BoardRecognition(
            board_fen=board_fen,
            confidence=float(np.mean(confidences_arr)),
            orientation=self._orientation,
            labels=tuple(labels),
            square_confidences=tuple(confidences),
        )

    def recognize_occupancy(
        self,
        image: np.ndarray,
        *,
        _template_only: bool = False,
    ) -> OccupancyRecognition:
        """Recognize occupied squares without deciding the piece class."""

        if not self.calibrated or EMPTY_LABEL not in self._prototypes:
            raise RecognitionError("Chưa có đủ mẫu ô trống để theo dõi bàn cờ")

        has_occupied = any(
            label != EMPTY_LABEL for label in self._prototypes
        )
        if not has_occupied:
            raise RecognitionError("Chưa có mẫu quân cờ để theo dõi bàn cờ")

        entry, proto_labels, min_d, class_masks = self._compute_prototype_distances(image)
        empty_idx = proto_labels.index(EMPTY_LABEL)
        empty_mask = class_masks[empty_idx]
        occupied_mask = ~empty_mask
        empty_distances = min_d[:, empty_mask].min(axis=1)
        occupied_distances = min_d[:, occupied_mask].min(axis=1)
        denominators = np.maximum(np.maximum(empty_distances, occupied_distances), 1e-8)
        confidences_arr = np.clip(
            np.abs(empty_distances - occupied_distances) / denominators, 0.0, 1.0
        )

        occ_bool = occupied_distances < empty_distances
        if not _template_only and not self._calibrating:
            occ_scores, fill_labs, red_glow_mask = self._get_board_color_features_full(
                entry
            )
            assert entry.signatures is not None
            inner_edge = entry.signatures[:, 1, 5:31, 5:31].mean(axis=(1, 2))
            emp_p90 = float(np.percentile(np.sort(occ_scores)[:24], 90))
            edge_p90 = float(np.percentile(np.sort(inner_edge)[:24], 90))

            for v_idx in range(64):
                if occ_bool[v_idx]:
                    continue
                is_red = bool(red_glow_mask[v_idx]) or float(fill_labs[v_idx, 1]) > 152.0
                if (
                    is_red
                    and float(occ_scores[v_idx]) >= max(0.13, emp_p90 * 2.1)
                    and float(inner_edge[v_idx]) >= max(0.030, edge_p90 * 1.75)
                ):
                    occ_bool[v_idx] = True
                    confidences_arr[v_idx] = max(float(confidences_arr[v_idx]), 0.68)
                elif (
                    float(occ_scores[v_idx]) >= max(0.24, emp_p90 * 3.2)
                    and float(inner_edge[v_idx]) >= max(0.055, edge_p90 * 2.6)
                    and float(occupied_distances[v_idx])
                    <= float(empty_distances[v_idx]) * 1.38
                ):
                    occ_bool[v_idx] = True
                    confidences_arr[v_idx] = max(float(confidences_arr[v_idx]), 0.64)

        occupied_bitboard = 0
        for visual_index in np.flatnonzero(occ_bool):
            square = self._visual_index_to_square(int(visual_index), self._orientation)
            occupied_bitboard |= chess.BB_SQUARES[square]

        return OccupancyRecognition(
            occupied=occupied_bitboard,
            confidence=float(np.mean(confidences_arr)),
            orientation=self._orientation,
            square_confidences=tuple(float(val) for val in confidences_arr),
        )

    def _repair_board_on_entry(
        self,
        entry: _FrameCache,
        board_fen: str,
        occupied: int,
        white: int,
        black: int,
    ) -> str:
        try:
            board = chess.Board(f"{board_fen} w - - 0 1")
        except ValueError:
            return board_fen

        if self._is_plausible_chess_board(board):
            return board_fen

        occ_bits = int(occupied).bit_count() if occupied else 0
        raw_pieces = len(board.piece_map())
        if occ_bits >= 6 and raw_pieces < max(1, occ_bits - 4):
            return board_fen

        _e, proto_labels, min_d, class_masks = self._compute_prototype_distances_on_entry(
            entry
        )
        label_to_ci = {lbl: ci for ci, lbl in enumerate(proto_labels)}
        occ_scores, fill_labs, red_glow_mask = self._get_board_color_features_full(entry)
        assert entry.signatures is not None
        inner_edge = entry.signatures[:, 1, 5:31, 5:31].mean(axis=(1, 2))
        emp_p90 = float(np.percentile(np.sort(occ_scores)[:24], 90))
        edge_p90 = float(np.percentile(np.sort(inner_edge)[:24], 90))

        # Build effective occupied & army bitboards combining caller bitboards + strong foregrounds.
        eff_occ = int(occupied) if occupied else int(board.occupied)
        cand_vis_indices: list[int] = []
        for v_idx in range(64):
            sq = self._visual_index_to_square(v_idx, self._orientation)
            sq_bb = int(chess.BB_SQUARES[sq])
            is_red = bool(red_glow_mask[v_idx]) or float(fill_labs[v_idx, 1]) > 152.0
            fg_present = (
                is_red
                and float(occ_scores[v_idx]) >= max(0.11, emp_p90 * 1.8)
                and float(inner_edge[v_idx]) >= max(0.025, edge_p90 * 1.55)
            ) or (
                float(occ_scores[v_idx]) >= max(0.16, emp_p90 * 2.4)
                and float(inner_edge[v_idx]) >= max(0.038, edge_p90 * 1.9)
            )
            if (eff_occ & sq_bb) or board.piece_at(sq) is not None or fg_present:
                eff_occ |= sq_bb
                cand_vis_indices.append(v_idx)

        w_prior, b_prior = self._get_calibrated_lightness_priors()
        lab_army = (
            self._classify_two_army_colors(
                fill_labs,
                cand_vis_indices,
                white_l_prior=w_prior,
                black_l_prior=b_prior,
            )
            if len(cand_vis_indices) >= 2
            else {}
        )
        eff_white = int(white)
        eff_black = int(black)
        for v_idx in cand_vis_indices:
            sq = self._visual_index_to_square(v_idx, self._orientation)
            sq_bb = int(chess.BB_SQUARES[sq])
            if (eff_white | eff_black) & sq_bb:
                continue
            ac = lab_army.get(v_idx)
            if ac is not None and ac[1] >= 0.45:
                if ac[0] == "w":
                    eff_white |= sq_bb
                else:
                    eff_black |= sq_bb
            else:
                existing_p = board.piece_at(sq)
                if existing_p is not None:
                    if existing_p.color == chess.WHITE:
                        eff_white |= sq_bb
                    else:
                        eff_black |= sq_bb

        def dist_for(sq: int, sym: str) -> float:
            ci = label_to_ci.get(sym)
            if ci is None:
                return 1.0
            v_i = self._square_to_visual_index(sq, self._orientation)
            return float(min_d[v_i, class_masks[ci]].min())

        def avail_candidates(candidates: str) -> list[str]:
            avail = [c for c in candidates if c in label_to_ci]
            return avail if avail else [candidates[0]]

        def best_replacement(sq: int, candidates: str) -> str:
            pool = avail_candidates(candidates)
            return min(pool, key=lambda c: dist_for(sq, c))

        def square_lightness(sq: int) -> float:
            v_i = self._square_to_visual_index(sq, self._orientation)
            return float(fill_labs[v_i, 0])

        # 1. Repair impossible pawns on Rank 1 or Rank 8.
        for sq in chess.SQUARES:
            rank = chess.square_rank(sq)
            if rank not in (0, 7):
                continue
            p = board.piece_at(sq)
            if p is None or p.piece_type != chess.PAWN:
                continue
            rep = best_replacement(sq, "NBRQ" if p.color == chess.WHITE else "nbrq")
            board.set_piece_at(sq, chess.Piece.from_symbol(rep))

        # 2a. (2, 0) / (0, 2) cross-army King flip when Chebyshev distance >= 2.
        raw_wk = sorted(board.pieces(chess.KING, chess.WHITE))
        raw_bk = sorted(board.pieces(chess.KING, chess.BLACK))
        if (
            len(raw_wk) == 2
            and len(raw_bk) == 0
            and self._kings_chebyshev_dist(raw_wk[0], raw_wk[1]) >= 2
        ):
            s0, s1 = raw_wk[0], raw_wk[1]
            l0, l1 = square_lightness(s0), square_lightness(s1)
            if abs(l0 - l1) >= 2.0:
                flip_sq = s0 if l0 <= l1 else s1
            else:
                m0 = dist_for(s0, "k") - dist_for(s0, "K")
                m1 = dist_for(s1, "k") - dist_for(s1, "K")
                flip_sq = s0 if m0 <= m1 else s1
            board.set_piece_at(flip_sq, chess.Piece(chess.KING, chess.BLACK))
            bit = int(chess.BB_SQUARES[flip_sq])
            eff_white &= ~bit
            eff_black |= bit
        elif (
            len(raw_bk) == 2
            and len(raw_wk) == 0
            and self._kings_chebyshev_dist(raw_bk[0], raw_bk[1]) >= 2
        ):
            s0, s1 = raw_bk[0], raw_bk[1]
            l0, l1 = square_lightness(s0), square_lightness(s1)
            if abs(l0 - l1) >= 2.0:
                flip_sq = s0 if l0 >= l1 else s1
            else:
                m0 = dist_for(s0, "K") - dist_for(s0, "k")
                m1 = dist_for(s1, "K") - dist_for(s1, "k")
                flip_sq = s0 if m0 <= m1 else s1
            board.set_piece_at(flip_sq, chess.Piece(chess.KING, chess.WHITE))
            bit = int(chess.BB_SQUARES[flip_sq])
            eff_black &= ~bit
            eff_white |= bit

        # 2b. Enforce exact 1 White King 'K' and 1 Black King 'k' with Chebyshev >= 2.
        for color_side, king_char, is_white in (
            (chess.WHITE, "K", True),
            (chess.BLACK, "k", False),
        ):
            if king_char not in label_to_ci:
                continue
            army_bb = eff_white if is_white else eff_black
            opp_bb = eff_black if is_white else eff_white
            other_color = not color_side
            non_king_all = "QRBNP" if is_white else "qrbnp"
            non_king_back = "QRBN" if is_white else "qrbn"
            king_sqs = sorted(board.pieces(chess.KING, color_side))
            other_kings = sorted(board.pieces(chess.KING, other_color))
            other_king_sq = other_kings[0] if other_kings else -1

            if len(king_sqs) > 1:
                valid_pool = (
                    [
                        s
                        for s in king_sqs
                        if self._kings_chebyshev_dist(s, other_king_sq) >= 2
                    ]
                    if other_king_sq >= 0
                    else king_sqs
                )
                if not valid_pool:
                    valid_pool = king_sqs

                def keep_cost(s: int) -> float:
                    r = chess.square_rank(s)
                    alts = avail_candidates(
                        non_king_back if r in (0, 7) else non_king_all
                    )
                    alt_best = min(dist_for(s, c) for c in alts)
                    return dist_for(s, king_char) - alt_best

                keeper = min(valid_pool, key=keep_cost)
                for s in king_sqs:
                    if s != keeper:
                        r = chess.square_rank(s)
                        alts_s = non_king_back if r in (0, 7) else non_king_all
                        board.set_piece_at(
                            s, chess.Piece.from_symbol(best_replacement(s, alts_s))
                        )
            elif len(king_sqs) == 0:
                def find_best_king_candidate(
                    require_same_army: bool,
                    require_non_adjacent: bool,
                ) -> int:
                    best_sq = -1
                    best_score = float("inf")
                    for sq in chess.SQUARES:
                        sq_bb = int(chess.BB_SQUARES[sq])
                        if not (eff_occ & sq_bb):
                            continue
                        existing = board.piece_at(sq)
                        if existing is not None and existing.piece_type == chess.KING:
                            continue
                        if (
                            require_non_adjacent
                            and other_king_sq >= 0
                            and self._kings_chebyshev_dist(sq, other_king_sq) < 2
                        ):
                            continue
                        if require_same_army:
                            if army_bb & sq_bb:
                                belongs = True
                            elif opp_bb & sq_bb:
                                belongs = False
                            elif existing is not None:
                                belongs = existing.color == color_side
                            else:
                                belongs = True
                            if not belongs:
                                continue

                        v_i = self._square_to_visual_index(sq, self._orientation)
                        r = chess.square_rank(sq)
                        alts = avail_candidates(
                            non_king_back if r in (0, 7) else non_king_all
                        )
                        alt_best = min(dist_for(sq, c) for c in alts)
                        is_red = (
                            bool(red_glow_mask[v_i])
                            or float(fill_labs[v_i, 1]) > 152.0
                        )
                        score = dist_for(sq, king_char) - 0.55 * alt_best
                        if is_red:
                            score -= 0.015
                        if existing is None:
                            score -= 0.008
                        if score < best_score:
                            best_score = score
                            best_sq = sq
                    return best_sq

                chosen_sq = find_best_king_candidate(True, True)
                if chosen_sq < 0:
                    chosen_sq = find_best_king_candidate(False, True)
                if chosen_sq < 0:
                    chosen_sq = find_best_king_candidate(True, False)
                if chosen_sq >= 0:
                    board.set_piece_at(
                        chosen_sq, chess.Piece(chess.KING, color_side)
                    )
                    bit = int(chess.BB_SQUARES[chosen_sq])
                    if is_white:
                        eff_white |= bit
                        eff_black &= ~bit
                    else:
                        eff_black |= bit
                        eff_white &= ~bit

        # 2c. Final non-adjacency repair if raw (1, 1) Kings were placed on adjacent squares.
        cur_wk_list = sorted(board.pieces(chess.KING, chess.WHITE))
        cur_bk_list = sorted(board.pieces(chess.KING, chess.BLACK))
        if (
            len(cur_wk_list) == 1
            and len(cur_bk_list) == 1
            and self._kings_chebyshev_dist(cur_wk_list[0], cur_bk_list[0]) < 2
        ):
            cur_wk = cur_wk_list[0]
            cur_bk = cur_bk_list[0]

            def alts_for_sq(sq: int, white_side: bool) -> str:
                r = chess.square_rank(sq)
                if r in (0, 7):
                    return "QRBN" if white_side else "qrbn"
                return "QRBNP" if white_side else "qrbnp"

            def best_relocate_king(
                k_sym: str,
                white_side: bool,
                fixed_other: int,
                exclude_sq: int,
            ) -> tuple[int, float]:
                best_s = -1
                best_c = float("inf")
                a_bb = eff_white if white_side else eff_black
                for pass_idx in (0, 1):
                    for sq in chess.SQUARES:
                        if sq in (fixed_other, exclude_sq):
                            continue
                        if self._kings_chebyshev_dist(sq, fixed_other) < 2:
                            continue
                        sq_bb = int(chess.BB_SQUARES[sq])
                        if not (eff_occ & sq_bb):
                            continue
                        existing = board.piece_at(sq)
                        same_army = (
                            bool(a_bb & sq_bb)
                            if a_bb != 0
                            else (
                                existing is not None
                                and (existing.color == chess.WHITE) == white_side
                            )
                        )
                        if pass_idx == 0 and not same_army:
                            continue
                        alts = avail_candidates(alts_for_sq(sq, white_side))
                        alt_best = min(dist_for(sq, c) for c in alts)
                        cost = (
                            dist_for(sq, k_sym)
                            - 0.55 * alt_best
                            + (0.0 if same_army else 0.04)
                        )
                        if cost < best_c:
                            best_c = cost
                            best_s = sq
                    if best_s >= 0:
                        break
                return best_s, best_c

            w_alts = avail_candidates(alts_for_sq(cur_wk, True))
            b_alts = avail_candidates(alts_for_sq(cur_bk, False))
            w_demote = min(dist_for(cur_wk, c) for c in w_alts) - dist_for(cur_wk, "K")
            b_demote = min(dist_for(cur_bk, c) for c in b_alts) - dist_for(cur_bk, "k")
            new_bk, new_bk_cost = best_relocate_king("k", False, cur_wk, cur_bk)
            new_wk, new_wk_cost = best_relocate_king("K", True, cur_bk, cur_wk)
            move_b_total = b_demote + new_bk_cost if new_bk >= 0 else float("inf")
            move_w_total = w_demote + new_wk_cost if new_wk >= 0 else float("inf")

            if new_bk >= 0 and move_b_total <= move_w_total:
                board.set_piece_at(
                    cur_bk,
                    chess.Piece.from_symbol(
                        best_replacement(cur_bk, alts_for_sq(cur_bk, False))
                    ),
                )
                board.set_piece_at(new_bk, chess.Piece(chess.KING, chess.BLACK))
            elif new_wk >= 0:
                board.set_piece_at(
                    cur_wk,
                    chess.Piece.from_symbol(
                        best_replacement(cur_wk, alts_for_sq(cur_wk, True))
                    ),
                )
                board.set_piece_at(new_wk, chess.Piece(chess.KING, chess.WHITE))

        # 3. Cap Pawns at <= 8 per side.
        for color_side, pawn_sym, officers in (
            (chess.WHITE, "P", "NBRQ"),
            (chess.BLACK, "p", "nbrq"),
        ):
            pawn_sqs = sorted(board.pieces(chess.PAWN, color_side))
            if len(pawn_sqs) > 8:
                avail_off = avail_candidates(officers)
                worst_pawns = sorted(
                    pawn_sqs,
                    key=lambda s: dist_for(s, pawn_sym)
                    - min(dist_for(s, c) for c in avail_off),
                    reverse=True,
                )
                for s in worst_pawns[: len(pawn_sqs) - 8]:
                    board.set_piece_at(
                        s, chess.Piece.from_symbol(best_replacement(s, officers))
                    )

        return board.board_fen()

    def repair_checked_king_board_fen(
        self,
        image: np.ndarray,
        board_fen: str,
        occupied: int,
        white: int,
        black: int,
    ) -> str:
        """Repair missing/duplicate/adjacent Kings, check-glow squares, and back-rank pawns."""

        if not self.calibrated:
            return board_fen
        entry = self._get_frame_entry(image)
        return self._repair_board_on_entry(
            entry=entry,
            board_fen=board_fen,
            occupied=occupied,
            white=white,
            black=black,
        )

    def recognize_piece_colors(self, image: np.ndarray) -> PieceColorRecognition:
        """Classify squares as white piece, black piece or empty.

        This deliberately does not call :meth:`recognize` and does not decide
        whether a silhouette is a pawn, knight, bishop, rook, queen or king.
        All calibrated samples are pooled only by piece colour.  The desktop
        tracker uses this as an independent veto before it ever replaces a
        whole position from pixels: a white knight misread as a black pawn by
        the fine-grained classifier cannot pass this colour check.
        """

        if not self.calibrated or EMPTY_LABEL not in self._prototypes:
            raise RecognitionError("Chưa có đủ mẫu để nhận diện màu quân")

        white_labels = [
            label
            for label in self._prototypes
            if label in PIECE_LABELS and label.isupper()
        ]
        black_labels = [
            label
            for label in self._prototypes
            if label in PIECE_LABELS and label.islower()
        ]
        if not white_labels or not black_labels:
            raise RecognitionError("Hiệu chỉnh phải có mẫu quân của cả hai bên")

        with self.frame_cache(image):
            occupancy = self.recognize_occupancy(image)
            entry, proto_labels, min_d, class_masks = self._compute_prototype_distances(image)
            white_mask = np.zeros(min_d.shape[1], dtype=bool)
            black_mask = np.zeros(min_d.shape[1], dtype=bool)
            for ci, label in enumerate(proto_labels):
                if label in PIECE_LABELS:
                    if label.isupper():
                        white_mask |= class_masks[ci]
                    else:
                        black_mask |= class_masks[ci]
            white_distances = min_d[:, white_mask].min(axis=1)
            black_distances = min_d[:, black_mask].min(axis=1)

            occ_scores, fill_labs = self._get_board_color_features(entry)
            occ_visual = [
                v_idx
                for v_idx in range(64)
                if occupancy.occupied
                & chess.BB_SQUARES[self._visual_index_to_square(v_idx, self._orientation)]
            ]
            w_prior, b_prior = self._get_calibrated_lightness_priors()
            board_raw_colors = self._classify_two_army_colors(
                fill_labs,
                occ_visual,
                white_l_prior=w_prior,
                black_l_prior=b_prior,
            )

            white = 0
            black = 0
            labels: list[str] = []
            confidences: list[float] = []
            for visual_index, square_image in enumerate(entry.squares):
                square = self._visual_index_to_square(visual_index, self._orientation)
                if not occupancy.occupied & chess.BB_SQUARES[square]:
                    labels.append(EMPTY_LABEL)
                    confidences.append(occupancy.square_confidences[visual_index])
                    continue

                if visual_index in board_raw_colors:
                    raw_label, raw_confidence = board_raw_colors[visual_index]
                else:
                    raw_label, raw_confidence = self._foreground_piece_color(square_image)
                w_dist = float(white_distances[visual_index])
                b_dist = float(black_distances[visual_index])
                if w_dist <= b_dist:
                    best_distance, second_distance, best_label = w_dist, b_dist, "w"
                else:
                    best_distance, second_distance, best_label = b_dist, w_dist, "b"
                margin = max(
                    0.0,
                    (second_distance - best_distance) / (second_distance + 1e-8),
                )
                absolute = 1.0 / (1.0 + best_distance * 12.0)
                prototype_confidence = float(
                    np.clip(0.7 * margin + 0.3 * absolute, 0, 1)
                )
                if raw_confidence >= 0.50:
                    best_label = raw_label
                    confidence = raw_confidence
                else:
                    confidence = prototype_confidence
                labels.append(best_label)
                confidences.append(confidence)
                if best_label == "w":
                    white |= chess.BB_SQUARES[square]
                else:
                    black |= chess.BB_SQUARES[square]

            return PieceColorRecognition(
                white=white,
                black=black,
                confidence=float(np.mean(confidences)),
                orientation=self._orientation,
                labels=tuple(labels),
                square_confidences=tuple(confidences),
            )

    @classmethod
    def _extract_board_color_features(
        cls,
        canonical: np.ndarray,
        signatures: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract theme-free occupancy scores and interior piece CIE-LAB colours."""

        occ_scores, fill_labs, _red_glow = cls._extract_board_color_features_full(
            canonical, signatures
        )
        return occ_scores, fill_labs

    @classmethod
    def _extract_board_color_features_full(
        cls,
        canonical: np.ndarray,
        signatures: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract adaptive occupancy scores, interior LAB fills, and red check-glow mask."""

        lab_board = cv2.cvtColor(canonical, cv2.COLOR_BGR2LAB).astype(np.float32)
        edge_energies = signatures[:, 1].mean(axis=(1, 2))
        step = BOARD_SIZE // 8
        margin = max(6, step // 6)
        occ_scores = np.zeros(64, dtype=np.float32)
        fill_labs = np.zeros((64, 3), dtype=np.float32)
        center_dot_mask = np.zeros(64, dtype=bool)
        raw_red_counts = np.zeros(64, dtype=np.int32)
        sq36_list: list[np.ndarray] = []

        dot_center_mask = _DOT_CENTER_MASK
        dot_ring_mask = _DOT_RING_MASK
        sig_ring_mask = _SIG_RING_MASK
        if dot_center_mask.shape != (step, step):
            dot_center_mask, dot_ring_mask, sig_ring_mask = _build_radial_dot_masks(
                step, SIGNATURE_SIZE
            )
        ring_total = max(1, int(np.count_nonzero(dot_ring_mask)))

        lab_grid = (
            lab_board.reshape(8, step, 8, step, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(64, step, step, 3)
        )
        inset_lo = max(2, (3 * step) // 48)
        inset_hi = max(inset_lo + 1, (6 * step) // 48)
        top_x0 = (10 * step) // 48
        top_x1 = max(top_x0 + 2, (38 * step) // 48)
        side_y0 = (12 * step) // 48
        side_y1 = max(side_y0 + 2, (31 * step) // 48)
        right_x0 = max(0, step - 1 - inset_hi)
        right_x1 = max(right_x0 + 1, step - inset_lo)
        all_strips = np.concatenate(
            (
                lab_grid[:, inset_lo : inset_hi + 1, top_x0:top_x1].reshape(64, -1, 3),
                lab_grid[:, side_y0:side_y1, inset_lo : inset_hi + 1].reshape(64, -1, 3),
                lab_grid[:, side_y0:side_y1, right_x0:right_x1].reshape(64, -1, 3),
            ),
            axis=1,
        )
        n_strip = all_strips.shape[1]
        if n_strip % 2 == 1:
            bg_list = np.partition(all_strips, n_strip // 2, axis=1)[:, n_strip // 2, :]
        else:
            part_bg = np.partition(
                all_strips, (n_strip // 2 - 1, n_strip // 2), axis=1
            )
            bg_list = 0.5 * (
                part_bg[:, n_strip // 2 - 1, :] + part_bg[:, n_strip // 2, :]
            )

        diff_grid = np.linalg.norm(lab_grid - bg_list[:, None, None, :], axis=3)
        inner_flat = diff_grid[:, margin:-margin, margin:-margin].reshape(64, -1)
        k80 = int(round(0.80 * (inner_flat.shape[1] - 1)))
        p80_list = np.partition(inner_flat, k80, axis=1)[:, k80]

        for idx in range(64):
            sq = lab_grid[idx]
            diff = diff_grid[idx]
            p80 = float(p80_list[idx])
            raw_occ = p80 * 0.02 + float(edge_energies[idx]) * 2.5

            # Suppress centered circular legal-move dots when the outer piece ring is quiet
            # and the center is a smooth translucent dot (not a high-contrast drawn piece).
            center_diffs = diff[dot_center_mask]
            center_fg = int(np.count_nonzero(center_diffs >= 12.0))
            if center_fg >= 6 and float(np.max(center_diffs)) <= 72.0:
                ring_diffs = diff[dot_ring_mask]
                ring_fg_frac = float(np.count_nonzero(ring_diffs >= 12.0)) / ring_total
                ring_strong_fg = int(np.count_nonzero(ring_diffs >= 18.0))
                if ring_fg_frac < 0.025 and ring_strong_fg <= 1:
                    ring_edge_mean = float(signatures[idx, 1][sig_ring_mask].mean())
                    if ring_edge_mean < 0.032:
                        raw_occ = min(raw_occ, 0.02)
                        center_dot_mask[idx] = True

            occ_scores[idx] = raw_occ
            sq36 = cv2.resize(
                sq[2:-2, 2:-2],
                (SIGNATURE_SIZE, SIGNATURE_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            sq36_list.append(sq36)

            inner_a = sq36[4:32, 4:32, 1]
            inner_b = sq36[4:32, 4:32, 2]
            red_px = (inner_a > 154.0) & (
                (inner_a - 128.0) >= np.maximum(0.0, inner_b - 128.0) * 0.45
            )
            raw_red_counts[idx] = int(np.count_nonzero(red_px))

        # Adaptive empty-baseline normalization so textured wood boards keep high occ_score ratio.
        quiet_sorted = np.sort(occ_scores)[:28]
        noise_floor = float(np.percentile(quiet_sorted, 75))
        if noise_floor > 0.015:
            deduct = (noise_floor - 0.012) * 0.88
            occ_scores = np.maximum(0.0, occ_scores - deduct)
            occ_scores[center_dot_mask] = np.minimum(occ_scores[center_dot_mask], 0.02)

        # Red glow is a check/premove highlight when <= 6 squares exhibit strong red interior
        # (protects custom crimson-army piece themes where 8+ pieces share red fill).
        red_candidate_mask = raw_red_counts >= 14
        red_glow_mask = (
            red_candidate_mask
            if int(np.count_nonzero(red_candidate_mask)) <= 6
            else np.zeros(64, dtype=bool)
        )

        edge_inner_flat = signatures[:, 1, 4:-4, 4:-4].reshape(64, -1)
        k82 = int(round(0.82 * (edge_inner_flat.shape[1] - 1)))
        thr_all = np.maximum(
            0.14, np.partition(edge_inner_flat, k82, axis=1)[:, k82] * 0.55
        )

        xs = np.arange(SIGNATURE_SIZE)[None, :]
        for idx in range(64):
            sq36 = sq36_list[idx]
            bg = bg_list[idx]
            p80 = float(p80_list[idx])
            bg_diff36 = np.linalg.norm(sq36 - bg[None, None, :], axis=2)

            edge = signatures[idx, 1].copy()
            edge[:4, :] = 0.0
            edge[-4:, :] = 0.0
            edge[:, :4] = 0.0
            edge[:, -4:] = 0.0
            thr = float(thr_all[idx])
            em = edge >= thr
            has_row = em.sum(axis=1) >= 2
            x_first = np.argmax(em, axis=1)
            x_last = (SIGNATURE_SIZE - 1) - np.argmax(em[:, ::-1], axis=1)
            span_ok = has_row & ((x_last - x_first) >= 5)
            inside = (
                span_ok[:, None]
                & (xs >= (x_first[:, None] + 2))
                & (xs <= (x_last[:, None] - 2))
            )
            scan_count = int(np.count_nonzero(inside))
            if scan_count > 0:
                cand = sq36[inside]
                cand_diff = bg_diff36[inside]
                # On a radial red check-halo square, strip crimson halo pixels peeking
                # through crown gaps before ΔE foreground thresholding so high-ΔE red glow
                # never discards a low-ΔE white King body!
                if red_glow_mask[idx]:
                    non_red = cand[:, 1] <= 154.0
                    n_non_red = int(np.count_nonzero(non_red))
                    if n_non_red >= max(8, int(scan_count * 0.28)):
                        cand = cand[non_red]
                        cand_diff = cand_diff[non_red]
                        scan_count = n_non_red

                med_scan = float(np.median(cand_diff))
                fg_thr = max(12.0, 0.32 * min(p80, med_scan))
                if med_scan >= 12.0:
                    fg_mask_12 = cand_diff >= 12.0
                    fg_count_12 = int(np.count_nonzero(fg_mask_12))
                    fg_mask = cand_diff >= fg_thr
                    fg_count = int(np.count_nonzero(fg_mask))
                else:
                    fg_mask_12 = None
                    fg_count_12 = 0
                    fg_mask = None
                    fg_count = 0

                def band_l_mean(arr_pts: np.ndarray) -> float:
                    ord_p = np.argsort(arr_pts[:, 0])
                    b_lo = min(max(0, len(ord_p) - 1), int(len(ord_p) * 0.45))
                    b_hi = max(b_lo + 1, min(len(ord_p), int(len(ord_p) * 0.78)))
                    return float(arr_pts[ord_p[b_lo:b_hi], 0].mean())

                # Critical < 45% outline-ring guard: retain ALL interior scanline pixels
                # when a White piece stands on a bright white/maple wood tile!
                if (
                    fg_mask is not None
                    and fg_count >= 6
                    and not (scan_count >= 16 and fg_count < int(scan_count * 0.45))
                ):
                    fg_cand = cand[fg_mask]
                    # Protect cream/white fills (ΔE in 12..fg_thr, or <12 on near-white tiles)
                    # from being stripped down to their dark cartoon outlines / crown shading,
                    # while keeping dark crown-gap pieces (where l_12 < 120, e.g. merida BQ) dark.
                    if (
                        float(bg[0]) >= 175.0
                        and fg_mask_12 is not None
                        and fg_count_12 > fg_count
                        and not (scan_count >= 16 and fg_count_12 < int(scan_count * 0.45))
                    ):
                        cand_12 = cand[fg_mask_12]
                        l_12 = band_l_mean(cand_12)
                        l_fg = band_l_mean(fg_cand)
                        if l_12 >= 120.0 and (l_12 - l_fg) >= 18.0:
                            if float(bg[0]) >= 210.0 and scan_count >= 14:
                                l_raw = band_l_mean(cand)
                                pts = cand if (l_raw - l_12) >= 18.0 else cand_12
                            else:
                                pts = cand_12
                        else:
                            pts = fg_cand
                    elif (
                        float(bg[0]) >= 175.0
                        and scan_count >= 14
                        and (
                            fg_mask_12 is None
                            or (scan_count >= 16 and fg_count_12 < int(scan_count * 0.45))
                        )
                    ):
                        l_raw = band_l_mean(cand)
                        l_fg = band_l_mean(fg_cand)
                        if l_raw >= 145.0 and (l_raw - l_fg) >= 22.0:
                            pts = cand
                        else:
                            pts = fg_cand
                    else:
                        pts = fg_cand
                elif (
                    fg_mask_12 is not None
                    and fg_count_12 >= 6
                    and not (scan_count >= 16 and fg_count_12 < int(scan_count * 0.45))
                ):
                    cand_12 = cand[fg_mask_12]
                    if float(bg[0]) >= 210.0 and scan_count >= 14:
                        l_12 = band_l_mean(cand_12)
                        l_raw = band_l_mean(cand)
                        pts = (
                            cand
                            if (l_12 >= 120.0 and (l_raw - l_12) >= 18.0)
                            else cand_12
                        )
                    else:
                        pts = cand_12
                elif scan_count >= 10:
                    pts = cand
                else:
                    pts = None
            else:
                pts = None

            if pts is None:
                box_pts = sq36[10:26, 10:26].reshape(-1, 3)
                box_diff = bg_diff36[10:26, 10:26].reshape(-1)
                if red_glow_mask[idx]:
                    nr_box = box_pts[:, 1] <= 154.0
                    if int(np.count_nonzero(nr_box)) >= 12:
                        box_pts = box_pts[nr_box]
                        box_diff = box_diff[nr_box]
                fg_box = box_diff >= 12.0
                fg_box_cnt = int(np.count_nonzero(fg_box))
                if fg_box_cnt >= 6 and fg_box_cnt >= int(len(box_pts) * 0.45):
                    pts = box_pts[fg_box]
                else:
                    pts = box_pts

            order = np.argsort(pts[:, 0])
            lo = min(max(0, len(order) - 1), int(len(order) * 0.45))
            hi = max(lo + 1, min(len(order), int(len(order) * 0.78)))
            fill_labs[idx] = pts[order[lo:hi]].mean(axis=0)

        return occ_scores, fill_labs, red_glow_mask

    def _get_board_color_features_full(
        self,
        entry: _FrameCache,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (
            entry.occ_scores is not None
            and entry.fill_labs is not None
            and entry.red_glow_mask is not None
        ):
            return entry.occ_scores, entry.fill_labs, entry.red_glow_mask
        if entry.signatures is None:
            entry.signatures = self._extract_signatures(entry.canonical)
        occ_scores, fill_labs, red_glow_mask = self._extract_board_color_features_full(
            entry.canonical,
            entry.signatures,
        )
        entry.occ_scores = occ_scores
        entry.fill_labs = fill_labs
        entry.red_glow_mask = red_glow_mask
        return occ_scores, fill_labs, red_glow_mask

    def _get_board_color_features(
        self,
        entry: _FrameCache,
    ) -> tuple[np.ndarray, np.ndarray]:
        occ_scores, fill_labs, _red = self._get_board_color_features_full(entry)
        return occ_scores, fill_labs

    @staticmethod
    def _classify_two_army_colors(
        fill_labs: np.ndarray,
        occupied_indices: list[int],
        *,
        white_l_prior: float | None = None,
        black_l_prior: float | None = None,
    ) -> dict[int, tuple[str, float]]:
        """Cluster occupied squares into dark ('b') and light ('w') armies in 3D CIE LAB."""

        n_occ = len(occupied_indices)
        if n_occ < 2:
            return {}
        pts = fill_labs[occupied_indices].astype(np.float32, copy=False)
        red_mask = pts[:, 1] > 154.0
        # Chroma weight: down-weight (da^2 + db^2) by 0.18 on red check-glow squares (a* > 154),
        # keep 1.15^2 = 1.3225 on normal squares for chromatic set separation.
        chroma_w = np.where(red_mask, 0.18, 1.3225).astype(np.float32)
        eff_pts = pts.copy()
        eff_pts[red_mask, 1] = 128.0 + 0.25 * (eff_pts[red_mask, 1] - 128.0)

        def weighted_dist(points: np.ndarray, centroid: np.ndarray, cw: np.ndarray) -> np.ndarray:
            dl = points[:, 0] - centroid[0]
            da = points[:, 1] - centroid[1]
            db = points[:, 2] - centroid[2]
            return np.sqrt(np.maximum(0.0, dl * dl + cw * (da * da + db * db)))

        use_sparse_prior = (
            n_occ < 6
            and white_l_prior is not None
            and black_l_prior is not None
            and (white_l_prior - black_l_prior) >= 24.0
        )

        if use_sparse_prior:
            assert white_l_prior is not None and black_l_prior is not None
            c_dark = np.array([black_l_prior, 128.0, 128.0], dtype=np.float32)
            c_light = np.array([white_l_prior, 128.0, 128.0], dtype=np.float32)
            prior_w = 1.5
            prior_dark = c_dark * prior_w
            prior_light = c_light * prior_w
            for _ in range(8):
                dd = weighted_dist(pts, c_dark, chroma_w)
                dl = weighted_dist(pts, c_light, chroma_w)
                m_d = dd <= dl
                n_d = int(np.count_nonzero(m_d))
                n_l = n_occ - n_d
                c_dark = (prior_dark + eff_pts[m_d].sum(axis=0)) / (prior_w + n_d)
                c_light = (prior_light + eff_pts[~m_d].sum(axis=0)) / (prior_w + n_l)
        else:
            non_red_idx = np.flatnonzero(~red_mask)
            seed_idx = non_red_idx if non_red_idx.size >= 2 else np.arange(n_occ)
            seed_pts = eff_pts[seed_idx]
            seed_cw = chroma_w[seed_idx]

            # 1. Farthest-pair seeding on non-red squares.
            center = seed_pts.mean(axis=0)
            rel_a = int(np.argmax(weighted_dist(seed_pts, center, seed_cw)))
            c_a = seed_pts[rel_a].copy()
            rel_b = int(np.argmax(weighted_dist(seed_pts, c_a, seed_cw)))
            c_b = seed_pts[rel_b].copy()
            if int(seed_idx[rel_a]) == int(seed_idx[rel_b]):
                return {}

            for _ in range(10):
                d_a = weighted_dist(pts, c_a, chroma_w)
                d_b = weighted_dist(pts, c_b, chroma_w)
                mask_a = d_a <= d_b
                if not np.any(mask_a) or np.all(mask_a):
                    break
                c_a = eff_pts[mask_a].mean(axis=0)
                c_b = eff_pts[~mask_a].mean(axis=0)

            # 2. Pure L*-extremum seeding on non-red squares.
            l_dark = seed_pts[int(np.argmin(seed_pts[:, 0]))].copy()
            l_light = seed_pts[int(np.argmax(seed_pts[:, 0]))].copy()
            for _ in range(8):
                dl_a = weighted_dist(pts, l_dark, chroma_w)
                dl_b = weighted_dist(pts, l_light, chroma_w)
                m_l = dl_a <= dl_b
                if not np.any(m_l) or np.all(m_l):
                    break
                l_dark = eff_pts[m_l].mean(axis=0)
                l_light = eff_pts[~m_l].mean(axis=0)

            def cluster_quality(ca: np.ndarray, cb: np.ndarray) -> float:
                da = weighted_dist(pts, ca, chroma_w)
                db = weighted_dist(pts, cb, chroma_w)
                within = float(np.mean(np.minimum(da, db)))
                diff_c = ca - cb
                between = float(
                    np.sqrt(
                        diff_c[0] * diff_c[0]
                        + 1.3225 * (diff_c[1] * diff_c[1] + diff_c[2] * diff_c[2])
                    )
                )
                return between / (within + 4.0)

            if cluster_quality(l_dark, l_light) >= cluster_quality(c_a, c_b) * 0.95:
                c_dark, c_light = l_dark, l_light
            else:
                c_dark, c_light = c_a, c_b

        if c_dark[0] > c_light[0]:
            c_dark, c_light = c_light, c_dark

        l_sep = float(c_light[0] - c_dark[0])
        diff_cl = c_light - c_dark
        lab_sep = float(
            np.sqrt(
                diff_cl[0] * diff_cl[0]
                + 1.3225 * (diff_cl[1] * diff_cl[1] + diff_cl[2] * diff_cl[2])
            )
        )
        d_dark_all = weighted_dist(pts, c_dark, chroma_w)
        d_light_all = weighted_dist(pts, c_light, chroma_w)
        within_mean = float(np.mean(np.minimum(d_dark_all, d_light_all)))

        min_l_sep = 24.0 if use_sparse_prior else 28.0
        if not (
            l_sep >= min_l_sep
            or (
                lab_sep >= 28.0
                and l_sep >= 5.0
                and lab_sep / (within_mean + 1e-4) >= 2.05
            )
        ):
            return {}

        eff_sep = max(l_sep, lab_sep * 0.88)
        sep_factor = float(np.clip((eff_sep - 22.0) / 38.0, 0.0, 1.0))
        result: dict[int, tuple[str, float]] = {}
        for pos_i, v_idx in enumerate(occupied_indices):
            d_w = float(d_light_all[pos_i])
            d_b = float(d_dark_all[pos_i])
            label = "w" if d_w <= d_b else "b"
            margin = abs(d_b - d_w) / (max(d_w, d_b) + 1e-6)
            conf = float(np.clip((0.35 + 0.65 * margin) * sep_factor, 0.0, 1.0))
            result[v_idx] = (label, conf)
        return result

    def extract_uncalibrated_colors(
        self,
        image: np.ndarray,
        orientation: Literal["white", "black"] | None = None,
    ) -> PieceColorRecognition | None:
        """Read occupied, white and black bitboards with zero template calibration."""

        target_ori = orientation or self._orientation
        entry = self._get_frame_entry(image)
        occ_scores, fill_labs = self._get_board_color_features(entry)
        order = np.argsort(occ_scores)[::-1]

        best_k = 0
        best_ratio = 0.0
        for k in range(2, 33):
            occ_min = float(occ_scores[order[k - 1]])
            emp_max = float(occ_scores[order[k]])
            if occ_min < 0.10 or emp_max > occ_min * 0.56:
                continue
            ratio = (occ_min + 0.01) / (emp_max + 0.01)
            if ratio > best_ratio:
                best_ratio = ratio
                best_k = k

        if best_k < 2 or best_ratio < 1.85:
            return None

        occ_vis = [int(idx) for idx in order[:best_k]]
        occ_set = set(occ_vis)
        w_prior, b_prior = self._get_calibrated_lightness_priors()
        army_map = self._classify_two_army_colors(
            fill_labs,
            occ_vis,
            white_l_prior=w_prior,
            black_l_prior=b_prior,
        )
        if len(army_map) != len(occ_vis):
            return None

        white_bb = 0
        black_bb = 0
        labels: list[str] = []
        confs: list[float] = []
        emp_ref = max(float(occ_scores[order[best_k]]), 1e-4)
        occ_ref = float(occ_scores[order[best_k - 1]])
        occ_conf = float(np.clip((occ_ref - emp_ref) / (occ_ref + 1e-6), 0.0, 1.0))

        for v_idx in range(64):
            sq = self._visual_index_to_square(v_idx, target_ori)
            if v_idx not in occ_set:
                labels.append(EMPTY_LABEL)
                confs.append(occ_conf)
                continue
            lbl, c = army_map[v_idx]
            labels.append(lbl)
            confs.append(min(occ_conf, c))
            if lbl == "w":
                white_bb |= chess.BB_SQUARES[sq]
            else:
                black_bb |= chess.BB_SQUARES[sq]

        return PieceColorRecognition(
            white=white_bb,
            black=black_bb,
            confidence=float(np.mean(confs)),
            orientation=target_ori,
            labels=tuple(labels),
            square_confidences=tuple(confs),
        )

    @classmethod
    def infer_opening_position(
        cls,
        image: np.ndarray,
        *,
        max_plies: int = 6,
    ) -> OpeningDetection | None:
        """Infer an exact 0..6 ply opening FEN and orientation on any unknown theme."""

        canonical = cls._prepare_board(image)
        signatures = cls._extract_signatures(canonical)
        occ_scores, fill_labs = cls._extract_board_color_features(canonical, signatures)
        energies = signatures[:, 1].mean(axis=(1, 2)).astype(np.float32, copy=False)

        # 1. Exact 0-ply starting position check.
        if cls._is_standard_start_energies(energies):
            outer_vis = [*range(16), *range(48, 64)]
            army_map = cls._classify_two_army_colors(fill_labs, outer_vis)
            if len(army_map) == 32:
                top_w = sum(1 for i in range(16) if army_map[i][0] == "w")
                top_b = 16 - top_w
                bot_w = sum(1 for i in range(48, 64) if army_map[i][0] == "w")
                bot_b = 16 - bot_w
                mean_conf = float(np.mean([c for _l, c in army_map.values()]))
                if bot_w >= 14 and top_b >= 14:
                    return OpeningDetection(
                        fen=chess.STARTING_FEN,
                        board_fen=chess.STARTING_BOARD_FEN,
                        orientation="white",
                        moves_uci=(),
                        confidence=mean_conf,
                    )
                if bot_b >= 14 and top_w >= 14:
                    return OpeningDetection(
                        fen=chess.STARTING_FEN,
                        board_fen=chess.STARTING_BOARD_FEN,
                        orientation="black",
                        moves_uci=(),
                        confidence=mean_conf,
                    )

        if max_plies < 1:
            return None

        # 2. Early opening (1..max_plies) check with 28..32 pieces on the board.
        order = np.argsort(occ_scores)[::-1]
        best_k = 0
        best_ratio = 0.0
        for k in range(28, 33):
            occ_min = float(occ_scores[order[k - 1]])
            emp_max = float(occ_scores[order[k]])
            if occ_min < 0.12 or emp_max > occ_min * 0.52:
                continue
            ratio = (occ_min + 0.01) / (emp_max + 0.01)
            if ratio > best_ratio:
                best_ratio = ratio
                best_k = k

        if best_k < 28 or best_ratio < 2.0:
            return None

        occ_vis = [int(idx) for idx in order[:best_k]]
        army_map = cls._classify_two_army_colors(fill_labs, occ_vis)
        if len(army_map) != best_k:
            return None
        confs_list = [conf for _lbl, conf in army_map.values()]
        if float(np.mean(confs_list)) < 0.42 or min(confs_list) < 0.26:
            return None

        w_vis = [idx for idx, (lbl, _c) in army_map.items() if lbl == "w"]
        b_vis = [idx for idx, (lbl, _c) in army_map.items() if lbl == "b"]
        if not (14 <= len(w_vis) <= 16 and 14 <= len(b_vis) <= 16):
            return None

        top_w = sum(1 for i in w_vis if i < 16)
        top_b = sum(1 for i in b_vis if i < 16)
        bot_w = sum(1 for i in w_vis if i >= 48)
        bot_b = sum(1 for i in b_vis if i >= 48)
        orientation: Literal["white", "black"]
        if bot_w >= 12 and top_b >= 12 and top_w == 0 and bot_b == 0:
            orientation = "white"
        elif bot_b >= 12 and top_w >= 12 and top_b == 0 and bot_w == 0:
            orientation = "black"
        else:
            return None

        obs_white = 0
        for i in w_vis:
            obs_white |= chess.BB_SQUARES[cls._visual_index_to_square(i, orientation)]
        obs_black = 0
        for i in b_vis:
            obs_black |= chess.BB_SQUARES[cls._visual_index_to_square(i, orientation)]

        # Quick pre-check: 1..max_plies from start cannot alter more bits than 4*max_plies.
        start_b = chess.Board()
        init_diff = (
            (int(start_b.occupied_co[chess.WHITE]) ^ obs_white).bit_count()
            + (int(start_b.occupied_co[chess.BLACK]) ^ obs_black).bit_count()
        )
        if init_diff > 3 * max_plies:
            return None

        squares_img = cls._split_squares(canonical)
        hl_vis = cls._infer_highlighted_visual_pair(squares_img)
        highlighted = (
            frozenset(cls._visual_index_to_square(i, orientation) for i in hl_vis)
            if hl_vis is not None
            else frozenset()
        )

        # Fast in-place push/pop legal BFS with tight per-army Hamming pruning.
        frontier: list[tuple[chess.Board, tuple[chess.Move, ...]]] = [
            (start_b, ())
        ]
        fallback_matches: list[tuple[chess.Board, tuple[chess.Move, ...]]] | None = None

        def finalize_matches(
            cand_matches: list[tuple[chess.Board, tuple[chess.Move, ...]]],
        ) -> OpeningDetection | None:
            unique: dict[
                tuple[str, bool], tuple[chess.Board, tuple[chess.Move, ...]]
            ] = {}
            for cand, seq in cand_matches:
                unique.setdefault((cand.board_fen(), cand.turn), (cand, seq))
            if len(unique) == 1:
                matched_board, matched_moves = next(iter(unique.values()))
                bfen = matched_board.board_fen()
                if all(sym in bfen for sym in PIECE_LABELS):
                    mean_conf = float(np.mean(confs_list))
                    return OpeningDetection(
                        fen=matched_board.fen(),
                        board_fen=bfen,
                        orientation=orientation,
                        moves_uci=tuple(m.uci() for m in matched_moves),
                        confidence=mean_conf,
                    )
            return None

        for depth in range(1, max_plies + 1):
            rem = max_plies - depth
            next_frontier: list[tuple[chess.Board, tuple[chess.Move, ...]]] = []
            matches: list[tuple[chess.Board, tuple[chess.Move, ...]]] = []
            hl_matches: list[tuple[chess.Board, tuple[chess.Move, ...]]] = []
            seen_next: set[tuple[int, int, int, int, int, int, int, int, bool]] = set()

            for parent, moves in frontier:
                for move in list(parent.legal_moves):
                    is_castle = parent.is_castling(move)
                    move_hl = bool(highlighted) and (
                        frozenset((move.from_square, move.to_square)) == highlighted
                        or (
                            is_castle
                            and (
                                (
                                    move.from_square == chess.E1
                                    and move.to_square == chess.G1
                                    and highlighted == frozenset((chess.E1, chess.H1))
                                )
                                or (
                                    move.from_square == chess.E1
                                    and move.to_square == chess.C1
                                    and highlighted == frozenset((chess.E1, chess.A1))
                                )
                                or (
                                    move.from_square == chess.E8
                                    and move.to_square == chess.G8
                                    and highlighted == frozenset((chess.E8, chess.H8))
                                )
                                or (
                                    move.from_square == chess.E8
                                    and move.to_square == chess.C8
                                    and highlighted == frozenset((chess.E8, chess.A8))
                                )
                            )
                        )
                    )
                    parent.push(move)
                    w_diff = (int(parent.occupied_co[chess.WHITE]) ^ obs_white).bit_count()
                    b_diff = (int(parent.occupied_co[chess.BLACK]) ^ obs_black).bit_count()
                    diff_bits = w_diff + b_diff
                    if diff_bits == 0:
                        cand_copy = parent.copy(stack=False)
                        item = (cand_copy, (*moves, move))
                        matches.append(item)
                        if move_hl:
                            hl_matches.append(item)
                    elif rem > 0 and len(next_frontier) < 1600:
                        rem_w = (rem + 1) // 2 if parent.turn == chess.WHITE else rem // 2
                        rem_b = rem - rem_w
                        max_w_flip = 2 * rem_w + rem_b + (2 if rem_w >= 1 and depth + rem >= 4 else 0)
                        max_b_flip = 2 * rem_b + rem_w + (2 if rem_b >= 1 and depth + rem >= 4 else 0)
                        if (
                            diff_bits <= 3 * rem
                            and w_diff <= max_w_flip
                            and b_diff <= max_b_flip
                        ):
                            n_key = (
                                int(parent.pawns),
                                int(parent.knights),
                                int(parent.bishops),
                                int(parent.rooks),
                                int(parent.queens),
                                int(parent.kings),
                                int(parent.occupied_co[chess.WHITE]),
                                int(parent.occupied_co[chess.BLACK]),
                                parent.turn,
                            )
                            if n_key not in seen_next:
                                seen_next.add(n_key)
                                next_frontier.append((parent.copy(stack=False), (*moves, move)))
                    parent.pop()

            if matches:
                if highlighted:
                    if hl_matches:
                        return finalize_matches(hl_matches)
                    if fallback_matches is None:
                        fallback_matches = matches
                    if depth < max_plies and next_frontier:
                        frontier = next_frontier
                        continue
                    return finalize_matches(fallback_matches)
                return finalize_matches(matches)

            frontier = next_frontier
            if not frontier:
                break

        if fallback_matches is not None:
            return finalize_matches(fallback_matches)
        return None

    @classmethod
    def infer_orientation_from_position(
        cls,
        image: np.ndarray,
        board: chess.Board,
    ) -> Literal["white", "black"] | None:
        """Infer board direction from known piece colours during calibration.

        Uses board-wide two-army CIE LAB interior colour clustering first (which
        handles illustrated, wooden, 3D and low-contrast light-square themes),
        falling back to single-square luminance polarity when needed.
        """

        pieces = board.piece_map()
        if len(pieces) < 6:
            return None
        canonical = cls._prepare_board(image)
        squares = cls._split_squares(canonical)
        signatures = cls._extract_signatures(canonical)
        _occ_scores, fill_labs = cls._extract_board_color_features(canonical, signatures)
        scores: dict[str, tuple[int, int]] = {}
        for orientation in ("white", "black"):
            occ_vis = [
                cls._square_to_visual_index(sq, orientation) for sq in pieces
            ]
            army_map = cls._classify_two_army_colors(fill_labs, occ_vis)
            matches = 0
            confident = 0
            for square, piece in pieces.items():
                visual_index = cls._square_to_visual_index(square, orientation)
                if visual_index in army_map:
                    label, confidence = army_map[visual_index]
                else:
                    label, confidence = cls._foreground_piece_color(
                        squares[visual_index]
                    )
                if confidence < 0.50:
                    continue
                confident += 1
                expected = "w" if piece.color == chess.WHITE else "b"
                matches += int(label == expected)
            scores[orientation] = (matches, confident)

        ranked = sorted(
            scores.items(),
            key=lambda item: (item[1][0], item[1][1]),
            reverse=True,
        )
        best_orientation, (best_matches, best_confident) = ranked[0]
        second_matches = ranked[1][1][0]
        minimum_confident = max(6, int(len(pieces) * 0.50))
        minimum_margin = max(4, int(len(pieces) * 0.20))
        if (
            best_confident < minimum_confident
            or best_matches / best_confident < 0.80
            or best_matches - second_matches < minimum_margin
        ):
            return None
        return best_orientation  # type: ignore[return-value]

    @staticmethod
    def _foreground_piece_color(square: np.ndarray) -> tuple[str, float]:
        """Read light/dark piece colour without using calibrated class labels."""

        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Board coordinates are often painted inside the outer edge of a1/h8.
        # Ignore a generous rim so an "h" glyph cannot turn a black rook into
        # a white piece.
        margin = max(4, square.shape[0] // 5)
        border = np.concatenate(
            (
                gray[:margin, :].ravel(),
                gray[-margin:, :].ravel(),
                gray[margin:-margin, :margin].ravel(),
                gray[margin:-margin, -margin:].ravel(),
            )
        )
        background = float(np.median(border))
        center = gray[margin:-margin, margin:-margin]
        light_peak = float(np.percentile(center - background, 97))
        threshold = 8.0
        label = "w" if light_peak > threshold else "b"
        confidence = float(np.clip(abs(light_peak - threshold) / 8.0, 0, 1))
        return label, confidence

    @classmethod
    def _infer_highlighted_visual_pair(
        cls,
        squares: list[np.ndarray],
    ) -> tuple[int, int] | None:
        """Return the two highlighted visual cell indices (0..63), if clear."""

        return cls._detect_highlighted_visual_squares(squares)[0]

    @classmethod
    def _detect_highlighted_visual_squares(
        cls,
        squares: list[np.ndarray],
    ) -> tuple[tuple[int, int] | None, int | None]:
        """Detect 2-square move highlights (including Lichess olive opposite-parity) and 1-square highlights."""

        colors = np.array(
            [cls._square_background_color(square) for square in squares],
            dtype=np.float32,
        )
        deltas = np.zeros((64, 3), dtype=np.float32)
        distances = np.zeros(64, dtype=np.float32)
        medians = np.zeros((2, 3), dtype=np.float32)
        for parity in (0, 1):
            indices = np.array(
                [
                    index
                    for index in range(64)
                    if ((index // 8) + (index % 8)) % 2 == parity
                ]
            )
            base = np.median(colors[indices], axis=0)
            medians[parity] = base
            deltas[indices] = colors[indices] - base
            distances[indices] = np.linalg.norm(deltas[indices], axis=1)

        bg_sep = float(np.linalg.norm(medians[0] - medians[1]))
        ranked = np.argsort(distances)[::-1]
        first, second, third, fourth = (int(ranked[index]) for index in range(4))

        def cosine_sim(a_i: int, b_i: int) -> float:
            return float(np.dot(deltas[a_i], deltas[b_i])) / (
                float(distances[a_i] * distances[b_i]) + 1e-8
            )

        def is_premove_or_check_tint(idx: int) -> bool:
            # BGR order: 0=B, 1=G, 2=R.
            b, g, r = float(colors[idx, 0]), float(colors[idx, 1]), float(colors[idx, 2])
            db, dg, dr = float(deltas[idx, 0]), float(deltas[idx, 1]), float(deltas[idx, 2])

            # 1. Coral-red premove / check glow (Chess.com & Lichess red)
            red_shift = dr - max(db, dg)
            red_abs = r - max(b, g)
            if red_shift >= 28.0 and red_abs >= 34.0:
                return True

            # 2. Pink / magenta premove (both R and B exceed G)
            if (r - g) >= 24.0 and (b - g) >= 20.0 and ((dr - dg) + (db - dg)) >= 20.0:
                return True

            # 3. Deep dark-indigo / violet premove (Lichess rgba(20, 30, 85, 0.5))
            if (
                b <= 142.0
                and db <= 24.0
                and (db - dg) >= 26.0
                and (b - g) >= 22.0
                and dg <= -24.0
                and dr <= -24.0
            ):
                return True
            return False

        def are_compatible_highlight_pair(
            a_i: int,
            b_i: int,
            *,
            min_cos: float = 0.84,
            min_mag_ratio: float = 0.52,
        ) -> bool:
            dist_a = float(distances[a_i])
            dist_b = float(distances[b_i])
            if dist_a < 16.0 or dist_b < 16.0:
                return False
            mag_ratio = min(dist_a, dist_b) / max(dist_a, dist_b, 1e-6)
            if cosine_sim(a_i, b_i) >= min_cos and mag_ratio >= min_mag_ratio:
                return True

            # Yellow-green / olive-green blue-drop on BOTH squares (db < -18 && dg - db > 18)
            yg_a = float(deltas[a_i, 0]) < -18.0 and float(deltas[a_i, 1] - deltas[a_i, 0]) > 18.0
            yg_b = float(deltas[b_i, 0]) < -18.0 and float(deltas[b_i, 1] - deltas[b_i, 0]) > 18.0
            if yg_a and yg_b and mag_ratio >= 0.34:
                return True

            # Opposite-parity alpha de-blending: C_imp = (C_obs - 0.58 * C_med) / 0.42
            # Recovers Lichess olive-green rgba(155, 199, 0, 0.41) across dark & light squares.
            par_a = ((a_i // 8) + (a_i % 8)) & 1
            par_b = ((b_i // 8) + (b_i % 8)) & 1
            if par_a != par_b and mag_ratio >= 0.32:
                c_imp_a = (colors[a_i] - 0.58 * medians[par_a]) / 0.42
                c_imp_b = (colors[b_i] - 0.58 * medians[par_b]) / 0.42
                imp_diff = float(np.linalg.norm(c_imp_a - c_imp_b))
                if imp_diff <= max(25.0, 0.35 * bg_sep):
                    return True

            return False

        has_premove = any(
            float(distances[int(idx)]) >= 18.0 and is_premove_or_check_tint(int(idx))
            for idx in ranked[:4]
        )
        if has_premove:
            clean = [int(idx) for idx in ranked[:10] if not is_premove_or_check_tint(int(idx))]
            if not clean:
                return None, None
            if len(clean) >= 2:
                a, b = clean[0], clean[1]
                c = clean[2] if len(clean) >= 3 else b
                if float(distances[b]) >= 18.0:
                    if float(distances[b]) >= 25.0 and float(distances[b]) >= max(1.0, float(distances[c])) * 2.2:
                        return (a, b), None
                    if float(distances[b]) >= max(1.0, float(distances[c])) * 1.45 and are_compatible_highlight_pair(a, b):
                        return (a, b), None
            top_single = clean[0]
            next_dist = float(distances[clean[1]]) if len(clean) >= 2 else 0.0
            if (
                float(distances[top_single]) >= 28.0
                and next_dist < 16.0
                and float(distances[top_single]) >= max(1.0, next_dist) * 2.5
            ):
                return None, top_single
            return None, None

        # Tier 1: strong unambiguous 2-square highlight.
        if float(distances[second]) >= 25.0 and float(distances[second]) >= max(1.0, float(distances[third])) * 2.5:
            return (first, second), None

        # Tier 2: textured-board / opposite-parity olive 2-square fallback.
        if float(distances[second]) >= 18.0 and float(distances[second]) >= max(1.0, float(distances[third])) * 1.48:
            if are_compatible_highlight_pair(first, second, min_cos=0.85, min_mag_ratio=0.55):
                third_looks_paired = float(distances[third]) > 14.0 and (
                    are_compatible_highlight_pair(first, third)
                    or are_compatible_highlight_pair(second, third)
                )
                if float(distances[second]) >= max(1.0, float(distances[third])) * 1.85 or not third_looks_paired:
                    return (first, second), None

        # Tier 3: 3-square check-glow recovery.
        if float(distances[third]) >= 18.0 and float(distances[third]) >= max(1.0, float(distances[fourth])) * 1.45:
            trio = (first, second, third)
            matching_pairs: list[tuple[int, int]] = []
            for a_idx, b_idx, c_idx in (
                (trio[0], trio[1], trio[2]),
                (trio[0], trio[2], trio[1]),
                (trio[1], trio[2], trio[0]),
            ):
                c_incompatible = (
                    max(cosine_sim(a_idx, c_idx), cosine_sim(b_idx, c_idx)) < 0.65
                    and not are_compatible_highlight_pair(a_idx, c_idx)
                    and not are_compatible_highlight_pair(b_idx, c_idx)
                )
                if are_compatible_highlight_pair(a_idx, b_idx) and c_incompatible:
                    matching_pairs.append((a_idx, b_idx))
            if len(matching_pairs) == 1:
                return matching_pairs[0], None

        # Tier 4: unambiguous 1-square highlight fallback.
        if (
            float(distances[first]) >= 28.0
            and float(distances[second]) < 16.0
            and float(distances[first]) >= max(1.0, float(distances[second])) * 2.5
        ):
            return None, first

        return None, None

    def detect_highlighted_squares(
        self,
        image: np.ndarray,
    ) -> tuple[tuple[chess.Square, chess.Square] | None, chess.Square | None]:
        """Return ``(highlighted_pair, single_highlighted_square)``."""

        entry = self._get_frame_entry(image)
        if entry is self._active_frame_cache and entry.highlighted_computed:
            vis_pair = entry.highlighted_visual
            vis_single = entry.single_highlighted_visual
        else:
            vis_pair, vis_single = self._detect_highlighted_visual_squares(entry.squares)
            if entry is self._active_frame_cache:
                entry.highlighted_visual = vis_pair
                entry.single_highlighted_visual = vis_single
                entry.highlighted_computed = True

        pair_sq = (
            (
                self._visual_index_to_square(vis_pair[0], self._orientation),
                self._visual_index_to_square(vis_pair[1], self._orientation),
            )
            if vis_pair is not None
            else None
        )
        single_sq = (
            self._visual_index_to_square(vis_single, self._orientation)
            if vis_single is not None
            else None
        )
        return pair_sq, single_sq

    def infer_highlighted_squares(
        self,
        image: np.ndarray,
    ) -> tuple[chess.Square, chess.Square] | None:
        """Return the two persistent last-move highlight squares, if clear."""

        return self.detect_highlighted_squares(image)[0]

    def infer_single_highlighted_square(
        self,
        image: np.ndarray,
    ) -> chess.Square | None:
        """Return an unambiguous single highlighted square, if present."""

        return self.detect_highlighted_squares(image)[1]

    @staticmethod
    def _square_background_color(square: np.ndarray) -> np.ndarray:
        """Estimate tile colour from 3 edge-safe border strips (top + left/right mid).

        Avoids wide piece bases at the bottom of the square, top-left / bottom-right
        rank & file labels, 4-corner Lichess capture triangles, and center pieces.
        """

        height, width = square.shape[:2]
        step = min(height, width)
        if step < 24:
            inset = max(1, step // 8)
            rim = np.concatenate(
                (
                    square[inset : inset + 2, inset : width - inset].reshape(-1, 3),
                    square[height // 4 : (3 * height) // 4, inset : inset + 2].reshape(-1, 3),
                    square[
                        height // 4 : (3 * height) // 4,
                        width - inset - 2 : width - inset,
                    ].reshape(-1, 3),
                ),
                axis=0,
            )
            return np.median(rim, axis=0).astype(np.float32)

        inset_lo = max(2, (3 * step) // 48)
        inset_hi = max(inset_lo + 1, (6 * step) // 48)
        top_x0 = (10 * width) // 48
        top_x1 = max(top_x0 + 2, (38 * width) // 48)

        side_y0 = (12 * height) // 48
        side_y1 = max(side_y0 + 2, (31 * height) // 48)
        right_x0 = max(0, width - 1 - inset_hi)
        right_x1 = max(right_x0 + 1, width - inset_lo)

        strips = np.concatenate(
            (
                square[inset_lo : inset_hi + 1, top_x0:top_x1].reshape(-1, 3),
                square[side_y0:side_y1, inset_lo : inset_hi + 1].reshape(-1, 3),
                square[side_y0:side_y1, right_x0:right_x1].reshape(-1, 3),
            ),
            axis=0,
        )
        return np.median(strips, axis=0).astype(np.float32)

    def infer_highlighted_transition(
        self,
        image: np.ndarray,
        occupied: int,
        white: int,
        black: int,
    ) -> tuple[str, chess.Color] | None:
        """Infer the last move and mover colour without piece-class guesses."""

        highlighted = self.infer_highlighted_squares(image)
        if highlighted is None:
            return None
        occ_int = int(occupied)
        w_int = int(white)
        b_int = int(black)
        source_candidates = [
            square
            for square in highlighted
            if not (occ_int & int(chess.BB_SQUARES[square]))
        ]
        destination_candidates = [
            square
            for square in highlighted
            if occ_int & int(chess.BB_SQUARES[square])
        ]
        if len(source_candidates) == 2 and len(destination_candidates) == 0:
            hl_set = frozenset(highlighted)
            w_oo = int(chess.BB_F1 | chess.BB_G1)
            w_ooo = int(chess.BB_C1 | chess.BB_D1)
            b_oo = int(chess.BB_F8 | chess.BB_G8)
            b_ooo = int(chess.BB_C8 | chess.BB_D8)
            if hl_set == frozenset((chess.E1, chess.H1)) and (w_int & w_oo) == w_oo:
                return "e1g1", chess.WHITE
            if (
                hl_set == frozenset((chess.E1, chess.A1))
                and (w_int & w_ooo) == w_ooo
                and not (occ_int & int(chess.BB_B1))
            ):
                return "e1c1", chess.WHITE
            if hl_set == frozenset((chess.E8, chess.H8)) and (b_int & b_oo) == b_oo:
                return "e8g8", chess.BLACK
            if (
                hl_set == frozenset((chess.E8, chess.A8))
                and (b_int & b_ooo) == b_ooo
                and not (occ_int & int(chess.BB_B8))
            ):
                return "e8c8", chess.BLACK
            return None

        if len(source_candidates) != 1 or len(destination_candidates) != 1:
            return None

        source = source_candidates[0]
        destination = destination_candidates[0]
        destination_mask = int(chess.BB_SQUARES[destination])
        if w_int & destination_mask:
            moved_color = chess.WHITE
        elif b_int & destination_mask:
            moved_color = chess.BLACK
        else:
            return None
        return chess.Move(source, destination).uci(), moved_color

    def infer_highlighted_move(
        self,
        image: np.ndarray,
        board_fen: str,
    ) -> tuple[str, chess.Color] | None:
        """Infer the last move from a site's two full-square (or single empty-origin) highlights."""

        try:
            board = chess.Board(f"{board_fen} w - - 0 1")
        except ValueError:
            return None

        highlighted_pair, single_sq = self.detect_highlighted_squares(image)
        if highlighted_pair is not None:
            highlighted = list(highlighted_pair)
            occupied = [square for square in highlighted if board.piece_at(square)]
            empty = [square for square in highlighted if not board.piece_at(square)]
            if len(empty) == 2 and len(occupied) == 0:
                hl_set = frozenset(highlighted_pair)
                if (
                    hl_set == frozenset((chess.E1, chess.H1))
                    and board.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
                    and board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)
                ):
                    return "e1g1", chess.WHITE
                if (
                    hl_set == frozenset((chess.E1, chess.A1))
                    and board.piece_at(chess.B1) is None
                    and board.piece_at(chess.C1) == chess.Piece(chess.KING, chess.WHITE)
                    and board.piece_at(chess.D1) == chess.Piece(chess.ROOK, chess.WHITE)
                ):
                    return "e1c1", chess.WHITE
                if (
                    hl_set == frozenset((chess.E8, chess.H8))
                    and board.piece_at(chess.G8) == chess.Piece(chess.KING, chess.BLACK)
                    and board.piece_at(chess.F8) == chess.Piece(chess.ROOK, chess.BLACK)
                ):
                    return "e8g8", chess.BLACK
                if (
                    hl_set == frozenset((chess.E8, chess.A8))
                    and board.piece_at(chess.B8) is None
                    and board.piece_at(chess.C8) == chess.Piece(chess.KING, chess.BLACK)
                    and board.piece_at(chess.D8) == chess.Piece(chess.ROOK, chess.BLACK)
                ):
                    return "e8c8", chess.BLACK
                return None

            if len(occupied) != 1 or len(empty) != 1:
                return None

            source, destination = empty[0], occupied[0]
            piece = board.piece_at(destination)
            if piece is None or not self._move_geometry_matches(
                piece, source, destination, board
            ):
                return None
            return chess.Move(source, destination).uci(), piece.color

        if single_sq is not None and board.piece_at(single_sq) is None:
            white_dsts: list[chess.Square] = []
            black_dsts: list[chess.Square] = []
            for dst in chess.SQUARES:
                p = board.piece_at(dst)
                if p is None:
                    continue
                if self._move_geometry_matches(p, single_sq, dst, board):
                    if p.color == chess.WHITE:
                        white_dsts.append(dst)
                    else:
                        black_dsts.append(dst)
            if len(white_dsts) == 1 and not black_dsts:
                return chess.Move(single_sq, white_dsts[0]).uci(), chess.WHITE
            if len(black_dsts) == 1 and not white_dsts:
                return chess.Move(single_sq, black_dsts[0]).uci(), chess.BLACK

        return None

    @staticmethod
    def _is_ray_clear_board(
        board: chess.Board | None,
        source: chess.Square,
        destination: chess.Square,
    ) -> bool:
        if board is None:
            return True
        src_f, src_r = chess.square_file(source), chess.square_rank(source)
        dst_f, dst_r = chess.square_file(destination), chess.square_rank(destination)
        df = dst_f - src_f
        dr = dst_r - src_r
        step_f = 0 if df == 0 else (1 if df > 0 else -1)
        step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
        f_c = src_f + step_f
        r_c = src_r + step_r
        while f_c != dst_f or r_c != dst_r:
            if board.piece_at(chess.square(f_c, r_c)) is not None:
                return False
            f_c += step_f
            r_c += step_r
        return True

    @classmethod
    def _move_geometry_matches(
        cls,
        piece: chess.Piece,
        source: chess.Square,
        destination: chess.Square,
        board: chess.Board | None = None,
    ) -> bool:
        if source == destination:
            return False
        source_file = chess.square_file(source)
        source_rank = chess.square_rank(source)
        destination_file = chess.square_file(destination)
        destination_rank = chess.square_rank(destination)
        file_delta = abs(destination_file - source_file)
        rank_delta = destination_rank - source_rank
        abs_rank_delta = abs(rank_delta)
        is_white = piece.color == chess.WHITE

        if piece.piece_type == chess.PAWN:
            if source_rank in (0, 7):
                return False
            direction = 1 if is_white else -1
            start_rank = 1 if is_white else 6
            if rank_delta == direction and file_delta <= 1:
                return True
            if (
                source_rank == start_rank
                and rank_delta == 2 * direction
                and file_delta == 0
            ):
                return cls._is_ray_clear_board(board, source, destination)
            return False

        # Allow pawn promotion onto back rank.
        promo_rank = 7 if is_white else 0
        pre_promo_rank = 6 if is_white else 1
        if (
            destination_rank == promo_rank
            and source_rank == pre_promo_rank
            and file_delta <= 1
            and piece.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
        ):
            return True

        if piece.piece_type == chess.KNIGHT:
            return sorted((file_delta, abs_rank_delta)) == [1, 2]
        if piece.piece_type == chess.BISHOP:
            return (
                file_delta == abs_rank_delta
                and file_delta > 0
                and cls._is_ray_clear_board(board, source, destination)
            )
        if piece.piece_type == chess.ROOK:
            return (
                (file_delta == 0) != (abs_rank_delta == 0)
                and cls._is_ray_clear_board(board, source, destination)
            )
        if piece.piece_type == chess.QUEEN:
            return (
                (
                    (file_delta == abs_rank_delta and file_delta > 0)
                    or ((file_delta == 0) != (abs_rank_delta == 0))
                )
                and cls._is_ray_clear_board(board, source, destination)
            )
        if piece.piece_type == chess.KING:
            return (
                max(file_delta, abs_rank_delta) == 1
                or (file_delta == 2 and abs_rank_delta == 0)
            )
        return False

    @staticmethod
    def _is_standard_start_energies(energies: np.ndarray) -> bool:
        expected_occupied = set(range(16)) | set(range(48, 64))
        strongest = set(np.argsort(energies)[-32:].tolist())
        overlap = len(expected_occupied & strongest)
        if overlap != 32:
            return False
        outer = energies[list(expected_occupied)]
        middle = energies[16:48]
        outer_mean = float(np.mean(outer))
        outer_min = float(np.min(outer))
        middle_max = float(np.max(middle))
        if outer_mean < 0.02 or outer_min <= 0.01:
            return False
        if middle_max <= outer_min * 0.7:
            return True

        # Adaptive empty-baseline normalization for textured wood/marble boards:
        # subtract quiet empty-tile edge energy (25th percentile across 64 squares).
        empty_baseline = float(np.percentile(energies, 25))
        net_outer = np.maximum(0.0, outer - 0.85 * empty_baseline)
        net_middle = np.maximum(0.0, middle - 0.85 * empty_baseline)
        return (
            float(np.mean(net_outer)) >= 0.018
            and float(np.min(net_outer)) > 0.008
            and float(np.max(net_middle)) <= float(np.min(net_outer)) * 0.72
            and middle_max < outer_min * 0.88
        )

    def check_standard_start(self, image: np.ndarray) -> bool:
        """Instance wrapper reusing cached frame signatures when available."""

        cache = self._active_frame_cache
        if (
            cache is not None
            and cache.image_id == id(image)
            and cache.shape == image.shape
        ):
            if cache.signatures is None:
                cache.signatures = self._extract_signatures(cache.canonical)
            energies = cache.signatures[:, 1].mean(axis=(1, 2)).astype(np.float32, copy=False)
            return self._is_standard_start_energies(energies)
        return self.looks_like_standard_start(image)

    @classmethod
    def looks_like_standard_start(cls, image: np.ndarray) -> bool:
        """Detect the standard 32-piece opening layout without knowing its theme.

        This uses occupancy only: the outer two ranks on both sides contain
        pieces and the middle four ranks are empty. It lets the desktop app
        recognize a newly opened game and learn a different board theme.
        """

        canonical = cls._prepare_board(image)
        signatures = cls._extract_signatures(canonical)
        energies = signatures[:, 1].mean(axis=(1, 2)).astype(np.float32, copy=False)
        return cls._is_standard_start_energies(energies)

    @classmethod
    def _snap_board_fullres(
        cls,
        image: np.ndarray,
        left0: int,
        top0: int,
        size0: int,
        inv_scale: float,
    ) -> tuple[int, int, int]:
        """Snap coarse board bounds to exact 7 internal grid lines at full resolution."""

        height, width = image.shape[:2]
        margin = max(12, round(size0 * 0.05))
        rx1 = max(0, left0 - margin)
        ry1 = max(0, top0 - margin)
        rx2 = min(width, left0 + size0 + margin)
        ry2 = min(height, top0 + size0 + margin)
        roi_bgr = image[ry1:ry2, rx1:rx2].astype(np.float32)
        rh, rw = roi_bgr.shape[:2]
        dgx = np.clip(np.max(np.abs(np.diff(roi_bgr, axis=1)), axis=2), 0.0, 40.0)
        dgy = np.clip(np.max(np.abs(np.diff(roi_bgr, axis=0)), axis=2), 0.0, 40.0)
        sy1, sy2 = max(0, top0 - ry1), min(rh, top0 + size0 - ry1)
        sx1, sx2 = max(0, left0 - rx1), min(rw, left0 + size0 - rx1)
        prof_x = dgx[sy1:sy2, :].mean(axis=0)
        prof_y = dgy[:, sx1:sx2].mean(axis=1)

        def snap_1d(
            prof: np.ndarray,
            approx_start: int,
            approx_size: int,
            max_len: int,
        ) -> tuple[float, float]:
            cell0 = approx_size / 8.0
            rad_pos = max(8, min(round(cell0 * 0.34), round(inv_scale * 2.4)))
            rad_cell = max(1.5, inv_scale * 0.5)
            ks = np.arange(1, 8, dtype=np.float32)
            starts = np.arange(
                max(0, approx_start - rad_pos),
                min(max_len - 80, approx_start + rad_pos) + 1,
                1.0,
                dtype=np.float32,
            )
            cells = np.arange(
                max(16.0, cell0 - rad_cell),
                min(max_len / 8.0, cell0 + rad_cell) + 0.01,
                0.25,
                dtype=np.float32,
            )
            p_smooth = np.convolve(prof, [0.25, 0.5, 0.25], mode="same")
            best_score = -1.0
            best_pos = (float(approx_start), float(approx_size))
            length = len(p_smooth)
            for cell_size in cells:
                lines = np.rint(starts[:, None] + ks[None, :] * cell_size).astype(np.int32)
                valid = (
                    (lines[:, 0] >= 1)
                    & (lines[:, -1] < length - 1)
                    & ((starts + 8.0 * cell_size) <= max_len + 2)
                )
                if not np.any(valid):
                    continue
                v_starts = starts[valid]
                v_lines = lines[valid]
                inner_vals = p_smooth[v_lines]
                inner_med = np.median(inner_vals, axis=1)
                cap = np.maximum(4.0, inner_med * 1.8)
                l0 = np.clip(np.rint(v_starts).astype(np.int32), 0, length - 1)
                l8 = np.clip(
                    np.rint(v_starts + 8.0 * cell_size).astype(np.int32),
                    0,
                    length - 1,
                )
                outer_bonus = 0.18 * (
                    np.minimum(p_smooth[l0], cap) + np.minimum(p_smooth[l8], cap)
                )
                peak = np.minimum(inner_vals, cap[:, None]).mean(axis=1) + outer_bonus
                idx = int(np.argmax(peak))
                val = float(peak[idx])
                if val > best_score:
                    best_score = val
                    best_pos = (float(v_starts[idx]), float(cell_size * 8.0))
            return best_pos

        lx_rel, sw_snap = snap_1d(prof_x, left0 - rx1, size0, rw)
        ty_rel, sh_snap = snap_1d(prof_y, top0 - ry1, size0, rh)
        final_size = max(160, round(0.5 * (sw_snap + sh_snap)))
        final_left = max(0, min(width - final_size, round(rx1 + lx_rel)))
        final_top = max(0, min(height - final_size, round(ry1 + ty_rel)))
        final_size = min(final_size, width - final_left, height - final_top)

        # Safeguard against textured/cloud boards where a dark outer border pulls the snap:
        # never accept a large jump that degrades checkerboard pattern consistency.
        if abs(final_left - left0) > 6 or abs(final_top - top0) > 6:
            base_crop = image[top0 : top0 + size0, left0 : left0 + size0]
            snap_crop = image[
                final_top : final_top + final_size,
                final_left : final_left + final_size,
            ]
            if (
                base_crop.shape[0] >= 160
                and base_crop.shape[1] >= 160
                and snap_crop.shape[0] >= 160
                and snap_crop.shape[1] >= 160
            ):
                if cls.board_pattern_score(snap_crop) < cls.board_pattern_score(base_crop) * 0.90:
                    return left0, top0, size0

        return final_left, final_top, final_size

    @classmethod
    def locate_board(cls, image: np.ndarray) -> BoardRegion | None:
        """Find a digital 8x8 board inside a loose screen selection.

        Uses rim-isolated perceptual CIE-LAB + BGR tile integrals so large 3D,
        cartoon or illustrated pieces never mask subtle board tile themes, then
        snaps to exact grid lines at full resolution.
        """

        if image.ndim != 3 or image.shape[2] != 3:
            return None
        original_height, original_width = image.shape[:2]
        if min(original_height, original_width) < 160:
            return None

        # Fast path for already tight or dark-bordered nearly square board selections.
        if abs(original_width - original_height) <= max(
            8, round(max(original_width, original_height) * 0.06)
        ):
            raw_score = cls.board_pattern_score(image)
            if raw_score >= 2.2:
                x_b, y_b = cls._dark_border_bounds(image)
                tw = x_b[1] - x_b[0]
                th = y_b[1] - y_b[0]
                if (
                    th >= original_height * 0.96
                    and tw >= original_width * 0.96
                    and abs(tw - th) <= max(4, round(tw * 0.02))
                ):
                    return BoardRegion(
                        0,
                        0,
                        min(original_width, original_height),
                        raw_score,
                    )
                if (
                    th >= original_height * 0.85
                    and tw >= original_width * 0.85
                    and abs(tw - th) <= max(6, round(min(tw, th) * 0.02))
                ):
                    trimmed = image[y_b[0] : y_b[1], x_b[0] : x_b[1]]
                    trim_score = cls.board_pattern_score(trimmed)
                    if trim_score >= max(2.4, raw_score):
                        return BoardRegion(
                            x_b[0],
                            y_b[0],
                            min(tw, th),
                            trim_score,
                        )

        scale = min(1.0, 320.0 / max(original_height, original_width))
        if scale < 1.0:
            sample = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
        else:
            sample = image
        height, width = sample.shape[:2]
        minimum_side = min(height, width)
        if minimum_side < 44:
            return None

        lab_s = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_s[:, :, 1] *= 1.35
        lab_s[:, :, 2] *= 1.35
        bgr_s = sample.astype(np.float32)
        gx = np.maximum(
            np.max(np.abs(np.diff(bgr_s, axis=1)), axis=2),
            np.linalg.norm(np.diff(lab_s, axis=1), axis=2),
        )
        gy = np.maximum(
            np.max(np.abs(np.diff(bgr_s, axis=0)), axis=2),
            np.linalg.norm(np.diff(lab_s, axis=0), axis=2),
        )
        channels = 0.45 * bgr_s + 0.55 * lab_s
        stride = width + 1
        gx_stride = width
        gy_stride = width + 1
        flat_int = np.ascontiguousarray(
            np.stack(
                [cv2.integral(channels[:, :, channel]) for channel in range(3)],
                axis=-1,
            ),
            dtype=np.float32,
        ).reshape(-1, 3)
        gx_flat = np.ascontiguousarray(cv2.integral(gx), dtype=np.float32).ravel()
        gy_flat = np.ascontiguousarray(cv2.integral(gy), dtype=np.float32).ravel()

        rows = np.repeat(np.arange(8, dtype=np.float32), 8)
        columns = np.tile(np.arange(8, dtype=np.float32), 8)
        light_parity = ((rows.astype(np.int32) + columns.astype(np.int32)) & 1) == 0
        ks = np.arange(1, 8, dtype=np.float32)[None, :]

        def eval_boxes(
            bx: np.ndarray,
            by: np.ndarray,
            bs: np.ndarray,
            *,
            use_median: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            bx2 = bx[:, None].astype(np.float32)
            by2 = by[:, None].astype(np.float32)
            bs2 = bs[:, None].astype(np.float32)
            cell = bs2 * 0.125
            inset_out = np.maximum(1.0, np.rint(cell * 0.06))
            x1 = np.rint(bx2 + columns * cell + inset_out).astype(np.int32)
            x2 = np.rint(bx2 + (columns + 1.0) * cell - inset_out).astype(np.int32)
            y1 = np.rint(by2 + rows * cell + inset_out).astype(np.int32)
            y2 = np.rint(by2 + (rows + 1.0) * cell - inset_out).astype(np.int32)
            area_out = np.maximum(1, (x2 - x1) * (y2 - y1)).astype(np.float32)

            # Inner piece box subtracted in O(1) via 1D flat float32 integral table.
            inset_in = np.maximum(2.0, np.rint(cell * 0.25))
            ix1 = np.minimum(x2, np.rint(bx2 + columns * cell + inset_in).astype(np.int32))
            ix2 = np.maximum(ix1, np.rint(bx2 + (columns + 1.0) * cell - inset_in).astype(np.int32))
            iy1 = np.minimum(y2, np.rint(by2 + rows * cell + inset_in).astype(np.int32))
            iy2 = np.maximum(iy1, np.rint(by2 + (rows + 1.0) * cell - inset_in).astype(np.int32))
            area_in = np.maximum(0, (ix2 - ix1) * (iy2 - iy1)).astype(np.float32)
            use_rim = (area_out - area_in) >= 8.0
            inv_eff_area = (1.0 / np.where(use_rim, np.maximum(1.0, area_out - area_in), area_out))[
                :, :, None
            ]

            y1s = y1 * stride
            y2s = y2 * stride
            sum_out = (
                flat_int[y2s + x2]
                - flat_int[y1s + x2]
                - flat_int[y2s + x1]
                + flat_int[y1s + x1]
            )
            iy1s = iy1 * stride
            iy2s = iy2 * stride
            sum_in = (
                flat_int[iy2s + ix2]
                - flat_int[iy1s + ix2]
                - flat_int[iy2s + ix1]
                + flat_int[iy1s + ix1]
            )
            colors = np.where(use_rim[:, :, None], sum_out - sum_in, sum_out) * inv_eff_area

            c_light = colors[:, light_parity]
            c_dark = colors[:, ~light_parity]
            if use_median:
                p_l = np.partition(c_light, (15, 16), axis=1)
                first_color = 0.5 * (p_l[:, 15, :] + p_l[:, 16, :])
                p_d = np.partition(c_dark, (15, 16), axis=1)
                second_color = 0.5 * (p_d[:, 15, :] + p_d[:, 16, :])
                dl = c_light - first_color[:, None, :]
                dd = c_dark - second_color[:, None, :]
                d0 = np.sqrt(np.sum(dl * dl, axis=2))
                d1 = np.sqrt(np.sum(dd * dd, axis=2))
                pd0 = np.partition(d0, (15, 16, 24), axis=1)
                pd1 = np.partition(d1, (15, 16, 24), axis=1)
                within = 0.25 * (pd0[:, 15] + pd0[:, 16] + pd1[:, 15] + pd1[:, 16])
                within75 = 0.5 * (pd0[:, 24] + pd1[:, 24])
                w_comb = 0.6 * within + 0.4 * within75
            else:
                first_color = c_light.mean(axis=1)
                second_color = c_dark.mean(axis=1)
                dl = c_light - first_color[:, None, :]
                dd = c_dark - second_color[:, None, :]
                v0 = np.sqrt(np.mean(np.sum(dl * dl, axis=2), axis=1))
                v1 = np.sqrt(np.mean(np.sum(dd * dd, axis=2), axis=1))
                w_comb = 0.5 * (v0 + v1)
            diff_fc = first_color - second_color
            between = np.sqrt(np.sum(diff_fc * diff_fc, axis=1))

            vx = np.clip(np.rint(bx2 + ks * cell).astype(np.int32), 1, width - 2)
            vy = np.clip(np.rint(by2 + ks * cell).astype(np.int32), 1, height - 2)
            y_top = np.clip(by, 0, height - 1)[:, None]
            y_bot = np.clip(by + bs, 1, height)[:, None]
            x_lft = np.clip(bx, 0, width - 1)[:, None]
            x_rgt = np.clip(bx + bs, 1, width)[:, None]
            yt_gxs = y_top * gx_stride
            yb_gxs = y_bot * gx_stride
            v_band = (
                (
                    gx_flat[yb_gxs + vx + 1]
                    - gx_flat[yt_gxs + vx + 1]
                    - gx_flat[yb_gxs + vx - 1]
                    + gx_flat[yt_gxs + vx - 1]
                )
                / np.maximum(1, (y_bot - y_top) * 2)
            ).mean(axis=1)
            vy_p = (vy + 1) * gy_stride
            vy_m = (vy - 1) * gy_stride
            h_band = (
                (
                    gy_flat[vy_p + x_rgt]
                    - gy_flat[vy_m + x_rgt]
                    - gy_flat[vy_p + x_lft]
                    + gy_flat[vy_m + x_lft]
                )
                / np.maximum(1, (x_rgt - x_lft) * 2)
            ).mean(axis=1)
            by_gxs = by * gx_stride
            byb_gxs = (by + bs) * gx_stride
            total_gx = (
                gx_flat[byb_gxs + bx + bs - 1]
                - gx_flat[by_gxs + bx + bs - 1]
                - gx_flat[byb_gxs + bx]
                + gx_flat[by_gxs + bx]
            ) / np.maximum(1, bs * (bs - 1))
            by_gys = by * gy_stride
            bybm_gys = (by + bs - 1) * gy_stride
            total_gy = (
                gy_flat[bybm_gys + bx + bs]
                - gy_flat[by_gys + bx + bs]
                - gy_flat[bybm_gys + bx]
                + gy_flat[by_gys + bx]
            ) / np.maximum(1, (bs - 1) * bs)
            grid_ratio = 0.5 * (v_band / (total_gx + 2.0) + h_band / (total_gy + 2.0))

            raw = between / (4.5 + w_comb)
            score = raw * np.clip(grid_ratio, 0.5, 2.5)

            axis = diff_fc / np.maximum(between[:, None], 1e-6)
            r0_l = colors[:, (0, 2, 4, 6), :].mean(axis=1)
            r0_d = colors[:, (1, 3, 5, 7), :].mean(axis=1)
            r0_proj = np.sum((r0_l - r0_d) * axis, axis=1)
            r7_l = colors[:, (57, 59, 61, 63), :].mean(axis=1)
            r7_d = colors[:, (56, 58, 60, 62), :].mean(axis=1)
            r7_proj = np.sum((r7_l - r7_d) * axis, axis=1)
            c0_l = colors[:, (0, 16, 32, 48), :].mean(axis=1)
            c0_d = colors[:, (8, 24, 40, 56), :].mean(axis=1)
            c0_proj = np.sum((c0_l - c0_d) * axis, axis=1)
            c7_l = colors[:, (15, 31, 47, 63), :].mean(axis=1)
            c7_d = colors[:, (7, 23, 39, 55), :].mean(axis=1)
            c7_proj = np.sum((c7_l - c7_d) * axis, axis=1)
            min_edge_proj = np.minimum(
                np.minimum(r0_proj, r7_proj),
                np.minimum(c0_proj, c7_proj),
            )
            edge_factor = np.where(
                min_edge_proj >= between * 0.24,
                1.0,
                np.where(min_edge_proj >= between * 0.08, 0.55, 0.18),
            )
            score = score * edge_factor

            return score, raw, between

        top_candidates: list[tuple[float, int, int, int]] = []
        size_step = max(4, round(minimum_side / 44))
        minimum_candidate = max(44, round(minimum_side * 0.26))
        sizes_to_scan = list(range(minimum_candidate, minimum_side + 1, size_step))
        if sizes_to_scan and sizes_to_scan[-1] != minimum_side:
            sizes_to_scan.append(minimum_side)
        for size in sizes_to_scan:
            position_step = max(3, round(size / 15))
            x_values = np.arange(0, width - size + 1, position_step, dtype=np.int32)
            y_values = np.arange(0, height - size + 1, position_step, dtype=np.int32)
            if x_values.size == 0 or y_values.size == 0:
                continue
            grid_x, grid_y = np.meshgrid(x_values, y_values)
            bx = grid_x.ravel()
            by = grid_y.ravel()
            bs = np.full(bx.size, size, dtype=np.int32)
            c_score, _c_raw, _c_bet = eval_boxes(bx, by, bs, use_median=False)
            c_weighted = c_score * ((size / float(minimum_side)) ** 1.2)
            best_local = int(np.argmax(c_weighted))
            top_candidates.append(
                (
                    float(c_weighted[best_local]),
                    int(bx[best_local]),
                    int(by[best_local]),
                    int(size),
                )
            )

        if not top_candidates:
            return None
        top_candidates.sort(reverse=True)

        best_fine: tuple[float, float, float, int, int, int] | None = None
        for _wscore, cx, cy, cs in top_candidates[:5]:
            pr = max(4, round(cs / 11))
            sr = max(4, size_step * 2)
            s_vals = np.arange(
                max(44, cs - sr), min(minimum_side, cs + sr) + 1, 2, dtype=np.int32
            )
            if cs + sr >= minimum_side - 1 and (s_vals.size == 0 or s_vals[-1] != minimum_side):
                s_vals = np.append(s_vals, np.int32(minimum_side))
            cands: list[np.ndarray] = []
            for s in s_vals:
                ys = np.arange(max(0, cy - pr), min(height - s, cy + pr) + 1, 2, dtype=np.int32)
                xs = np.arange(max(0, cx - pr), min(width - s, cx + pr) + 1, 2, dtype=np.int32)
                if xs.size and ys.size:
                    gx_m, gy_m = np.meshgrid(xs, ys)
                    cands.append(
                        np.column_stack(
                            [gx_m.ravel(), gy_m.ravel(), np.full(gx_m.size, s, dtype=np.int32)]
                        )
                    )
            if not cands:
                continue
            arr = np.vstack(cands)
            score, _raw, _between = eval_boxes(arr[:, 0], arr[:, 1], arr[:, 2], use_median=False)
            weighted = score * ((arr[:, 2] / minimum_side) ** 1.2)
            top_k = np.argsort(weighted)[-28:]
            sub = arr[top_k]
            m_score, m_raw, m_between = eval_boxes(
                sub[:, 0], sub[:, 1], sub[:, 2], use_median=True
            )
            m_weighted = m_score * ((sub[:, 2] / minimum_side) ** 1.2)
            bi = int(np.argmax(m_weighted))
            cand = (
                float(m_weighted[bi]),
                float(m_raw[bi]),
                float(m_between[bi]),
                int(sub[bi, 0]),
                int(sub[bi, 1]),
                int(sub[bi, 2]),
            )
            if best_fine is None or cand[0] > best_fine[0]:
                best_fine = cand

        if best_fine is None or best_fine[1] < 1.05 or best_fine[2] < 8.5:
            return None

        _w, raw_conf, sep, fx, fy, fs = best_fine
        polish_list = [
            (x, y, s)
            for s in range(max(44, fs - 2), min(minimum_side, fs + 2) + 1)
            for y in range(max(0, fy - 2), min(height - s, fy + 2) + 1)
            for x in range(max(0, fx - 2), min(width - s, fx + 2) + 1)
        ]
        if polish_list:
            arr1 = np.array(polish_list, dtype=np.int32)
            m_score, m_raw, m_between = eval_boxes(
                arr1[:, 0], arr1[:, 1], arr1[:, 2], use_median=True
            )
            m_weighted = m_score * ((arr1[:, 2] / minimum_side) ** 0.5)
            bi = int(np.argmax(m_weighted))
            raw_conf = float(m_raw[bi])
            sep = float(m_between[bi])
            fx, fy, fs = int(arr1[bi, 0]), int(arr1[bi, 1]), int(arr1[bi, 2])
            if raw_conf < 1.05 or sep < 8.5 or float(m_score[bi]) < 0.85:
                return None

        inverse_scale = 1.0 / scale
        left0 = max(0, round(fx * inverse_scale))
        top0 = max(0, round(fy * inverse_scale))
        size0 = min(
            max(160, round(fs * inverse_scale)),
            original_width - left0,
            original_height - top0,
        )
        physical_left, physical_top, physical_size = cls._snap_board_fullres(
            image, left0, top0, size0, inverse_scale
        )

        # A tightly selected board should remain pixel exact. This also avoids
        # shaving coordinate glyphs from an already valid calibration image.
        if (
            abs(original_width - original_height) <= max(4, original_width * 0.02)
            and physical_left <= max(3, original_width * 0.02)
            and physical_top <= max(3, original_height * 0.02)
            and physical_size >= min(original_width, original_height) * 0.96
        ):
            return BoardRegion(0, 0, min(original_width, original_height), raw_conf)

        return BoardRegion(
            physical_left,
            physical_top,
            physical_size,
            raw_conf,
        )

    @classmethod
    def board_pattern_score(cls, image: np.ndarray) -> float:
        """Fast validation score for a cached board crop using tile rim colours."""

        sample_size = 256
        canonical = cv2.resize(
            image,
            (sample_size, sample_size),
            interpolation=cv2.INTER_AREA,
        )
        lab = cv2.cvtColor(canonical, cv2.COLOR_BGR2LAB).astype(np.float32)
        blended = 0.5 * canonical.astype(np.float32) + 0.5 * lab
        step = sample_size // 8
        rim_mask = np.ones((step, step), dtype=bool)
        rim_mask[:2, :] = False
        rim_mask[-2:, :] = False
        rim_mask[:, :2] = False
        rim_mask[:, -2:] = False
        rim_mask[8:24, 8:24] = False

        colors = np.array(
            [
                np.median(
                    blended[
                        row * step : (row + 1) * step,
                        col * step : (col + 1) * step,
                    ][rim_mask],
                    axis=0,
                )
                for row in range(8)
                for col in range(8)
            ],
            dtype=np.float32,
        )
        parities = np.array(
            [((index // 8) + (index % 8)) & 1 for index in range(64)]
        )
        bases = [np.median(colors[parities == parity], axis=0) for parity in (0, 1)]
        within = np.mean(
            [
                np.median(
                    np.linalg.norm(colors[parities == parity] - bases[parity], axis=1)
                )
                for parity in (0, 1)
            ]
        )
        between = float(np.linalg.norm(bases[0] - bases[1]))
        return between / (4.5 + float(within))

    def save(self, *, fsync: bool = True) -> None:
        if not self._prototypes:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            f"prototype_{label.replace('.', 'empty')}": value
            for label, value in self._prototypes.items()
        }
        bank_meta: list[dict[str, object]] = []
        for idx, profile in enumerate(self._theme_bank[-MAX_THEME_BANK_SIZE:]):
            bank_meta.append(profile.metadata)
            for label, value in profile.prototypes.items():
                safe = label.replace(".", "empty")
                arrays[f"bank_{idx}_{safe}"] = value
        if bank_meta:
            arrays["theme_bank_meta"] = np.array(json.dumps(bank_meta))

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self._path.parent,
                prefix=f".{self._path.stem}-",
                suffix=".npz",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                np.savez_compressed(
                    temporary,
                    metadata=np.array(json.dumps(self._metadata)),
                    **(
                        {"visual_samples": self._visual_samples}
                        if self._visual_samples is not None
                        else {}
                    ),
                    **arrays,
                )
                temporary.flush()
                if fsync:
                    os.fsync(temporary.fileno())
            os.replace(temporary_path, self._path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def load(self) -> None:
        try:
            with np.load(self._path, allow_pickle=False) as data:
                self._metadata = json.loads(str(data["metadata"].item()))
                self._orientation = self._metadata.get("orientation", "white")
                self._visual_samples = (
                    data["visual_samples"].astype(np.float32)
                    if "visual_samples" in data.files
                    else None
                )
                prototypes: dict[str, np.ndarray] = {}
                for key in data.files:
                    if not key.startswith("prototype_"):
                        continue
                    label = key.removeprefix("prototype_")
                    label = EMPTY_LABEL if label == "empty" else label
                    samples = data[key].astype(np.float32)
                    if samples.ndim == 3:
                        samples = samples[None, ...]
                    prototypes[label] = samples
                self._prototypes = prototypes

                loaded_bank: list[_ThemeProfile] = []
                if "theme_bank_meta" in data.files:
                    raw_bank = json.loads(str(data["theme_bank_meta"].item()))
                    if isinstance(raw_bank, list):
                        for idx, meta_entry in enumerate(raw_bank):
                            prefix = f"bank_{idx}_"
                            prof_protos: dict[str, np.ndarray] = {}
                            for key in data.files:
                                if not key.startswith(prefix):
                                    continue
                                lbl = key.removeprefix(prefix)
                                lbl = EMPTY_LABEL if lbl == "empty" else lbl
                                arr = data[key].astype(np.float32)
                                if arr.ndim == 3:
                                    arr = arr[None, ...]
                                prof_protos[lbl] = arr
                            if prof_protos:
                                loaded_bank.append(
                                    _ThemeProfile(
                                        prototypes=prof_protos,
                                        metadata=(
                                            dict(meta_entry)
                                            if isinstance(meta_entry, dict)
                                            else {}
                                        ),
                                    )
                                )
                self._theme_bank = loaded_bank
                if prototypes and not self._theme_bank:
                    self._upsert_theme_bank(prototypes, self._metadata)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise CalibrationError(f"Không đọc được file hiệu chỉnh {self._path}: {exc}") from exc

    @staticmethod
    def _prepare_board(image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3:
            raise RecognitionError("Ảnh bàn cờ phải là ảnh màu BGR")
        height, width = image.shape[:2]
        if min(height, width) < 160:
            raise RecognitionError("Ảnh bàn cờ quá nhỏ; mỗi chiều phải từ 160 px")
        ratio = width / height
        if not 0.82 <= ratio <= 1.18:
            raise RecognitionError("Vùng chọn phải gần hình vuông và chỉ chứa bàn cờ")
        image = TemplateRecognizer._trim_dark_border(image)
        return cv2.resize(image, (BOARD_SIZE, BOARD_SIZE), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _dark_border_bounds(
        image: np.ndarray,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        column_content = (np.mean(gray, axis=0) > 55.0) | (np.std(gray, axis=0) > 16.0)
        row_content = (np.mean(gray, axis=1) > 55.0) | (np.std(gray, axis=1) > 16.0)

        def bounds(mask: np.ndarray) -> tuple[int, int] | None:
            indices = np.flatnonzero(mask)
            if indices.size == 0:
                return None
            return int(indices[0]), int(indices[-1]) + 1

        x_bounds = bounds(column_content)
        y_bounds = bounds(row_content)
        if x_bounds is None or y_bounds is None:
            return (0, width), (0, height)
        left, right = x_bounds
        top, bottom = y_bounds
        if (right - left) < width * 0.8 or (bottom - top) < height * 0.8:
            return (0, width), (0, height)
        return (left, right), (top, bottom)

    @classmethod
    def _trim_dark_border(cls, image: np.ndarray) -> np.ndarray:
        """Remove a small dark website margin accidentally included in a crop."""

        height, width = image.shape[:2]
        (left, right), (top, bottom) = cls._dark_border_bounds(image)
        if left == 0 and right == width and top == 0 and bottom == height:
            return image
        return image[top:bottom, left:right]

    @staticmethod
    def _split_squares(board_image: np.ndarray) -> list[np.ndarray]:
        step = BOARD_SIZE // 8
        return [
            board_image[row * step : (row + 1) * step, col * step : (col + 1) * step]
            for row in range(8)
            for col in range(8)
        ]

    @staticmethod
    def _signature(square: np.ndarray) -> np.ndarray:
        margin = max(2, square.shape[0] // 28)
        crop = square[margin:-margin, margin:-margin]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # A signed local-contrast image preserves piece edges and whether the
        # piece is light or dark, while removing the board colour and smooth
        # check/last-move glows. This keeps a king recognizable when Lichess
        # removes the red check highlight after the next move.
        blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0)
        local_contrast = gray - blurred
        local_contrast = np.where(
            np.abs(local_contrast) <= WOOD_GRAIN_DEADZONE,
            0.0,
            local_contrast,
        )
        signed_edges = np.clip(local_contrast * 4.0 + 0.5, 0.0, 1.0)
        edge_strength = np.clip(np.abs(local_contrast) * 4.0, 0.0, 1.0)
        signed_edges = cv2.resize(
            signed_edges,
            (SIGNATURE_SIZE, SIGNATURE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        edge_strength = cv2.resize(
            edge_strength,
            (SIGNATURE_SIZE, SIGNATURE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        return np.stack((signed_edges, edge_strength), axis=0).astype(np.float32)

    @staticmethod
    def _visual_index_to_square(index: int, orientation: str) -> chess.Square:
        row, col = divmod(index, 8)
        if orientation == "white":
            return chess.square(col, 7 - row)
        return chess.square(7 - col, row)

    @staticmethod
    def _square_to_visual_index(square: chess.Square, orientation: str) -> int:
        file_index = chess.square_file(square)
        rank = chess.square_rank(square)
        if orientation == "white":
            return (7 - rank) * 8 + file_index
        return rank * 8 + (7 - file_index)

    @classmethod
    def _visual_labels_to_board_fen(
        cls,
        visual_labels: list[str],
        orientation: str,
    ) -> str:
        squares: dict[chess.Square, str] = {}
        for index, label in enumerate(visual_labels):
            if label != EMPTY_LABEL:
                squares[cls._visual_index_to_square(index, orientation)] = label

        ranks: list[str] = []
        for rank in range(7, -1, -1):
            empty = 0
            encoded = ""
            for file_index in range(8):
                label = squares.get(chess.square(file_index, rank))
                if label is None:
                    empty += 1
                else:
                    if empty:
                        encoded += str(empty)
                        empty = 0
                    encoded += label
            if empty:
                encoded += str(empty)
            ranks.append(encoded)
        return "/".join(ranks)

    def _labels_to_board_fen(self, visual_labels: list[str]) -> str:
        return self._visual_labels_to_board_fen(visual_labels, self._orientation)

