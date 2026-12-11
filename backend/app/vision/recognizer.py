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

from app.vision.theme_atlas import extract_live_empty_context, get_builtin_atlas


PIECE_LABELS = tuple("PNBRQKpnbrqk")
EMPTY_LABEL = "."
SIGNATURE_SIZE = 36
BOARD_SIZE = 576
SHIFT_PAD = 3
INNER_SIGNATURE_SIZE = SIGNATURE_SIZE - 2 * SHIFT_PAD
INNER_SIGNATURE_DIM = 2 * INNER_SIGNATURE_SIZE * INNER_SIGNATURE_SIZE
MAX_THEME_BANK_SIZE = 32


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
    proto_version: tuple[object, ...] | None = None
    proto_labels: list[str] | None = None
    proto_min_dists: np.ndarray | None = None
    proto_class_masks: list[np.ndarray] | None = None
    occupancy: OccupancyRecognition | None = None
    highlighted_visual: tuple[int, int] | None = None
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
        for visual_index, square_image in enumerate(self._split_squares(canonical)):
            square = self._visual_index_to_square(visual_index, orientation)
            piece = board.piece_at(square)
            label = piece.symbol() if piece else EMPTY_LABEL
            signature = self._signature(square_image)
            samples[label].append(signature)
            visual_samples.append(signature)

        missing = [label for label in PIECE_LABELS if not samples[label]]
        if not samples[EMPTY_LABEL]:
            raise CalibrationError("Vị trí hiệu chỉnh phải có ít nhất một ô trống")

        prototypes = {
            label: np.stack(label_samples).astype(np.float32)
            for label, label_samples in samples.items()
            if label_samples
        }
        metadata = {
            "fen": fen,
            "orientation": orientation,
            "requested_orientation": requested_orientation,
            "orientation_corrected": orientation != requested_orientation,
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "classes": sorted(prototypes),
            "missing_classes": missing,
        }

        previous_prototypes = self._prototypes
        previous_visual_samples = self._visual_samples
        previous_orientation = self._orientation
        previous_metadata = self._metadata
        self._prototypes = prototypes
        self._visual_samples = np.stack(visual_samples).astype(np.float32)
        self._orientation = orientation
        self._metadata = metadata

        check = self.recognize(image)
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

        # Fine-grained templates can reproduce a wrong FEN when a user enters
        # the starting position for a board that has already moved. Validate
        # occupancy independently before accepting the calibration. This catches
        # e4/e6 versus the start position without trusting the labels learned
        # from the supplied FEN. Piece colors remain part of the normal
        # recognition path because synthetic and low-contrast themes do not
        # expose reliable raw color polarity during calibration.
        try:
            observed_occupancy = self.recognize_occupancy(image)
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

        if colors.confidence < 0.72:
            return False
        total_pieces = int(colors.occupied).bit_count()
        if total_pieces < 10:
            return False

        upper_ranks = int(chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8)
        lower_ranks = int(chess.BB_RANK_1 | chess.BB_RANK_2 | chess.BB_RANK_3)
        white_high = (int(colors.white) & upper_ranks).bit_count()
        white_low = (int(colors.white) & lower_ranks).bit_count()
        black_low = (int(colors.black) & lower_ranks).bit_count()
        black_high = (int(colors.black) & upper_ranks).bit_count()

        if (
            white_high >= 10
            and black_low >= 10
            and white_low <= 2
            and black_high <= 2
        ):
            return True

        if total_pieces >= 12:
            inverted_home = white_high + black_low
            normal_home = white_low + black_high
            if (
                inverted_home >= max(8, int(total_pieces * 0.64))
                and normal_home <= max(2, int(total_pieces * 0.15))
                and white_high >= 4
                and black_low >= 4
            ):
                return True

        if board_fen is not None and total_pieces >= 14:
            try:
                board = chess.Board(f"{board_fen} w - - 0 1")
            except ValueError:
                board = None
            if board is not None:
                wk = board.king(chess.WHITE)
                bk = board.king(chess.BLACK)
                if (
                    wk is not None
                    and bk is not None
                    and chess.square_rank(wk) >= 6
                    and chess.square_rank(bk) <= 1
                    and white_high >= white_low + 2
                    and black_low >= black_high + 2
                ):
                    return True
        return False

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
            if k in {"image_width", "image_height", "classes", "theme"}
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
    ) -> bool:
        """Switch or adapt piece & empty prototypes to best match ``image``."""

        atlas = get_builtin_atlas() if allow_builtin else None
        has_builtin = bool(atlas is not None and atlas.theme_count > 0)
        if not self._theme_bank and not has_builtin and not self._prototypes:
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

            def consider(
                cand_protos: dict[str, np.ndarray],
                cand_meta: dict[str, object],
            ) -> None:
                nonlocal best_protos, best_meta, best_score, best_pconf, best_rconf
                self._prototypes = cand_protos
                c_valid, c_score, c_pconf, c_rconf, _c_mm = evaluate_current()
                if not c_valid or c_pconf < 0.54 or c_rconf < 0.70:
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
                    top_k=6,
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

        if best_protos is None or best_pconf < 0.54 or best_rconf < 0.70:
            self._prototypes = saved_prototypes
            self._metadata = saved_metadata
            return False

        self._prototypes = {lbl: arr.copy() for lbl, arr in best_protos.items()}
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

    def recognize(self, image: np.ndarray) -> BoardRecognition:
        if not self.calibrated:
            raise RecognitionError("Chưa hiệu chỉnh bộ nhận diện")
        _entry, proto_labels, min_d, class_masks = self._compute_prototype_distances(image)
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
        confidences = [float(val) for val in confidences_arr]

        board_fen = self._labels_to_board_fen(labels)
        return BoardRecognition(
            board_fen=board_fen,
            confidence=float(np.mean(confidences_arr)),
            orientation=self._orientation,
            labels=tuple(labels),
            square_confidences=tuple(confidences),
        )

    def recognize_occupancy(self, image: np.ndarray) -> OccupancyRecognition:
        """Recognize occupied squares without deciding the piece class.

        Piece silhouettes can vary between sites and can be confused after a
        theme change. Empty squares are much easier to distinguish. This
        second signal lets the game-state layer follow legal moves even when a
        bishop, queen or king is classified as the wrong piece.
        """

        if not self.calibrated or EMPTY_LABEL not in self._prototypes:
            raise RecognitionError("Chưa có đủ mẫu ô trống để theo dõi bàn cờ")

        has_occupied = any(
            label != EMPTY_LABEL for label in self._prototypes
        )
        if not has_occupied:
            raise RecognitionError("Chưa có mẫu quân cờ để theo dõi bàn cờ")

        _entry, proto_labels, min_d, class_masks = self._compute_prototype_distances(image)
        empty_idx = proto_labels.index(EMPTY_LABEL)
        empty_mask = class_masks[empty_idx]
        occupied_mask = ~empty_mask
        empty_distances = min_d[:, empty_mask].min(axis=1)
        occupied_distances = min_d[:, occupied_mask].min(axis=1)
        denominators = np.maximum(np.maximum(empty_distances, occupied_distances), 1e-8)
        confidences_arr = np.clip(np.abs(empty_distances - occupied_distances) / denominators, 0.0, 1.0)

        occupied_bitboard = 0
        for visual_index in np.flatnonzero(occupied_distances < empty_distances):
            square = self._visual_index_to_square(int(visual_index), self._orientation)
            occupied_bitboard |= chess.BB_SQUARES[square]

        return OccupancyRecognition(
            occupied=occupied_bitboard,
            confidence=float(np.mean(confidences_arr)),
            orientation=self._orientation,
            square_confidences=tuple(float(val) for val in confidences_arr),
        )

    def repair_checked_king_board_fen(
        self,
        image: np.ndarray,
        board_fen: str,
        occupied: int,
        white: int,
        black: int,
    ) -> str:
        """Re-insert a king that the piece classifier missed due to a check highlight.

        When a site paints the king's square with a bright red/orange check glow
        the local-contrast signature drifts away from the calibration prototype
        and the square may be classified as an empty square or as a pawn.  This
        method is called after :meth:`recognize` and uses the independent
        occupancy + piece-colour bitboards (which are check-glow immune) to find
        the most likely square for the missing king.

        Returns the original ``board_fen`` unchanged when both kings are already
        present or when the recognizer is not calibrated.
        """

        if not self.calibrated:
            return board_fen
        try:
            board = chess.Board(f"{board_fen} w - - 0 1")
        except ValueError:
            return board_fen

        white_kings = len(board.pieces(chess.KING, chess.WHITE))
        black_kings = len(board.pieces(chess.KING, chess.BLACK))
        if white_kings == 1 and black_kings == 1:
            return board_fen

        _entry, proto_labels, min_d, class_masks = self._compute_prototype_distances(image)

        for color_side, king_label, army_bb in (
            (chess.WHITE, "K", white),
            (chess.BLACK, "k", black),
        ):
            if len(board.pieces(chess.KING, color_side)) != 0:
                continue
            if king_label not in proto_labels:
                continue
            king_ci = proto_labels.index(king_label)
            king_mask = class_masks[king_ci]
            candidates: list[tuple[float, int]] = []
            for v_idx in range(64):
                sq = self._visual_index_to_square(v_idx, self._orientation)
                sq_bb = int(chess.BB_SQUARES[sq])
                # Square must be visually occupied.
                if not (int(occupied) & sq_bb):
                    continue
                # Never place a king on the opponent's king square.
                existing = board.piece_at(sq)
                if existing is not None and existing.piece_type == chess.KING:
                    continue
                # Must belong to this army, or be plausibly unassigned.
                if not (
                    bool(int(army_bb) & sq_bb)
                    or (existing is not None and existing.color == color_side)
                    or existing is None
                ):
                    continue
                dist = float(min_d[v_idx, king_mask].min())
                candidates.append((dist, sq))

            if candidates:
                best_sq = min(candidates)[1]
                board.set_piece_at(best_sq, chess.Piece.from_symbol(king_label))

        return board.board_fen()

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
            board_raw_colors = self._classify_two_army_colors(fill_labs, occ_visual)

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
                # Strong foreground polarity is independent of the labels stored
                # in the calibration file. This remains correct even if an older
                # calibration was accidentally made with the board direction
                # reversed. Only ambiguous or single-army endgames fall back to
                # the pooled white/black templates.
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
        """Extract theme-free occupancy scores and interior piece CIE-LAB colours.

        For each square, horizontal scanlines between the leftmost and rightmost
        piece silhouette edges isolate the interior body of the piece while
        excluding outer tile background and dark cartoon outlines. Averaging the
        45th–78th lightness band in CIE LAB accurately separates white and black
        armies across standard, 3D, wooden, Lichess and illustrated sets (such
        as cream/gold vs emerald-green themed pieces on bright tiles).
        """

        lab_board = cv2.cvtColor(canonical, cv2.COLOR_BGR2LAB).astype(np.float32)
        edge_energies = signatures[:, 1].mean(axis=(1, 2))
        step = BOARD_SIZE // 8
        margin = max(6, step // 6)
        occ_scores = np.zeros(64, dtype=np.float32)
        fill_labs = np.zeros((64, 3), dtype=np.float32)
        xs = np.arange(SIGNATURE_SIZE)[None, :]

        for idx in range(64):
            row, col = divmod(idx, 8)
            sq = lab_board[row * step : (row + 1) * step, col * step : (col + 1) * step]
            bg = cls._square_background_color(sq)
            diff = np.linalg.norm(sq - bg[None, None, :], axis=2)
            occ_scores[idx] = (
                float(np.percentile(diff[margin:-margin, margin:-margin], 80)) * 0.02
                + float(edge_energies[idx]) * 2.5
            )

            sq36 = cv2.resize(
                sq[2:-2, 2:-2],
                (SIGNATURE_SIZE, SIGNATURE_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            bg_diff36 = np.linalg.norm(sq36 - bg[None, None, :], axis=2)
            edge = signatures[idx, 1].copy()
            edge[:4, :] = 0.0
            edge[-4:, :] = 0.0
            edge[:, :4] = 0.0
            edge[:, -4:] = 0.0
            thr = max(0.14, float(np.percentile(edge[4:-4, 4:-4], 82)) * 0.55)
            em = edge >= thr
            has_row = em.sum(axis=1) >= 2
            x_first = np.argmax(em, axis=1)
            x_last = (SIGNATURE_SIZE - 1) - np.argmax(em[:, ::-1], axis=1)
            span_ok = has_row & ((x_last - x_first) >= 5)
            inside = (
                span_ok[:, None]
                & (xs > (x_first[:, None] + 1))
                & (xs < (x_last[:, None] - 1))
            )
            if np.count_nonzero(inside) >= 12:
                cand = sq36[inside]
                cand_diff = bg_diff36[inside]
                if np.count_nonzero(cand_diff > 11.0) >= 8:
                    cand = cand[cand_diff > 11.0]
                pts = cand
            else:
                box_pts = sq36[8:28, 8:28].reshape(-1, 3)
                box_diff = bg_diff36[8:28, 8:28].reshape(-1)
                if np.count_nonzero(box_diff > 11.0) >= 8:
                    pts = box_pts[box_diff > 11.0]
                else:
                    pts = sq36[10:26, 10:26].reshape(-1, 3)

            order = np.argsort(pts[:, 0])
            lo = int(len(order) * 0.45)
            hi = max(lo + 1, int(len(order) * 0.78))
            fill_labs[idx] = pts[order[lo:hi]].mean(axis=0)

        return occ_scores, fill_labs

    def _get_board_color_features(
        self,
        entry: _FrameCache,
    ) -> tuple[np.ndarray, np.ndarray]:
        if entry.occ_scores is not None and entry.fill_labs is not None:
            return entry.occ_scores, entry.fill_labs
        if entry.signatures is None:
            entry.signatures = self._extract_signatures(entry.canonical)
        occ_scores, fill_labs = self._extract_board_color_features(
            entry.canonical,
            entry.signatures,
        )
        entry.occ_scores = occ_scores
        entry.fill_labs = fill_labs
        return occ_scores, fill_labs

    @staticmethod
    def _classify_two_army_colors(
        fill_labs: np.ndarray,
        occupied_indices: list[int],
    ) -> dict[int, tuple[str, float]]:
        """Cluster occupied squares into dark ('b') and light ('w') armies in 3D CIE LAB."""

        if len(occupied_indices) < 2:
            return {}
        pts = fill_labs[occupied_indices].astype(np.float32, copy=False)
        weights = np.array([1.0, 1.15, 1.15], dtype=np.float32)
        w_pts = pts * weights[None, :]

        # Farthest-pair seeding in 3D LAB handles both lightness and chromatic sets.
        center = w_pts.mean(axis=0)
        idx_a = int(np.argmax(np.linalg.norm(w_pts - center[None, :], axis=1)))
        idx_b = int(np.argmax(np.linalg.norm(w_pts - w_pts[idx_a : idx_a + 1], axis=1)))
        if idx_a == idx_b:
            return {}

        c_a = w_pts[idx_a].copy()
        c_b = w_pts[idx_b].copy()
        for _ in range(10):
            d_a = np.linalg.norm(w_pts - c_a[None, :], axis=1)
            d_b = np.linalg.norm(w_pts - c_b[None, :], axis=1)
            mask_a = d_a <= d_b
            if not np.any(mask_a) or np.all(mask_a):
                break
            c_a = w_pts[mask_a].mean(axis=0)
            c_b = w_pts[~mask_a].mean(axis=0)

        # Also check pure L-seeded clustering and pick the cleaner separation.
        l_dark = w_pts[int(np.argmin(pts[:, 0]))].copy()
        l_light = w_pts[int(np.argmax(pts[:, 0]))].copy()
        for _ in range(8):
            dl_a = np.linalg.norm(w_pts - l_dark[None, :], axis=1)
            dl_b = np.linalg.norm(w_pts - l_light[None, :], axis=1)
            m_l = dl_a <= dl_b
            if not np.any(m_l) or np.all(m_l):
                break
            l_dark = w_pts[m_l].mean(axis=0)
            l_light = w_pts[~m_l].mean(axis=0)

        def cluster_quality(ca: np.ndarray, cb: np.ndarray) -> float:
            da = np.linalg.norm(w_pts - ca[None, :], axis=1)
            db = np.linalg.norm(w_pts - cb[None, :], axis=1)
            within = float(np.mean(np.minimum(da, db)))
            between = float(np.linalg.norm(ca - cb))
            return between / (within + 4.0)

        if cluster_quality(l_dark, l_light) >= cluster_quality(c_a, c_b) * 0.95:
            c_dark, c_light = l_dark, l_light
        else:
            c_dark, c_light = c_a, c_b

        if c_dark[0] > c_light[0]:
            c_dark, c_light = c_light, c_dark

        l_sep = float(c_light[0] - c_dark[0])
        lab_sep = float(np.linalg.norm(c_light - c_dark))
        d_dark_all = np.linalg.norm(w_pts - c_dark[None, :], axis=1)
        d_light_all = np.linalg.norm(w_pts - c_light[None, :], axis=1)
        within_mean = float(np.mean(np.minimum(d_dark_all, d_light_all)))

        if not (
            l_sep >= 28.0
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
        army_map = self._classify_two_army_colors(fill_labs, occ_vis)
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
        """Infer an exact 0..6 ply opening FEN and orientation on any unknown theme.

        Allows ``duckchess`` to auto-calibrate any new board & piece set from the
        start of a game — even if 1 to 6 half-moves were already played before
        the user clicked Sync.
        """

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
        if min(conf for _lbl, conf in army_map.values()) < 0.52:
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

        squares_img = cls._split_squares(canonical)
        hl_vis = cls._infer_highlighted_visual_pair(squares_img)
        highlighted = (
            frozenset(cls._visual_index_to_square(i, orientation) for i in hl_vis)
            if hl_vis is not None
            else frozenset()
        )

        # Pruned legal BFS from STARTING_FEN.
        frontier: list[tuple[chess.Board, tuple[chess.Move, ...]]] = [
            (chess.Board(), ())
        ]
        for depth in range(1, max_plies + 1):
            rem = max_plies - depth
            next_frontier: list[tuple[chess.Board, tuple[chess.Move, ...]]] = []
            matches: list[tuple[chess.Board, tuple[chess.Move, ...]]] = []
            for parent, moves in frontier:
                for move in parent.legal_moves:
                    cand = parent.copy(stack=False)
                    cand.push(move)
                    diff_bits = (
                        (int(cand.occupied_co[chess.WHITE]) ^ obs_white).bit_count()
                        + (int(cand.occupied_co[chess.BLACK]) ^ obs_black).bit_count()
                    )
                    if diff_bits == 0:
                        matches.append((cand, (*moves, move)))
                    elif rem > 0 and diff_bits <= 3 * rem:
                        next_frontier.append((cand, (*moves, move)))

            if matches:
                if highlighted:
                    hl_matches = [
                        item
                        for item in matches
                        if frozenset((item[1][-1].from_square, item[1][-1].to_square))
                        == highlighted
                    ]
                    if hl_matches:
                        matches = hl_matches
                    elif depth < max_plies:
                        # A longer sequence may end on the highlighted squares.
                        frontier = next_frontier
                        continue

                unique: dict[
                    tuple[str, bool], tuple[chess.Board, tuple[chess.Move, ...]]
                ] = {}
                for cand, seq in matches:
                    unique.setdefault((cand.board_fen(), cand.turn), (cand, seq))

                if len(unique) == 1:
                    matched_board, matched_moves = next(iter(unique.values()))
                    bfen = matched_board.board_fen()
                    if all(sym in bfen for sym in PIECE_LABELS):
                        mean_conf = float(np.mean([c for _l, c in army_map.values()]))
                        return OpeningDetection(
                            fen=matched_board.fen(),
                            board_fen=bfen,
                            orientation=orientation,
                            moves_uci=tuple(m.uci() for m in matched_moves),
                            confidence=mean_conf,
                        )
                return None

            frontier = next_frontier
            if not frontier:
                break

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

        colors = np.array(
            [cls._square_background_color(square) for square in squares],
            dtype=np.float32,
        )
        deltas = np.zeros((64, 3), dtype=np.float32)
        distances = np.zeros(64, dtype=np.float32)
        for parity in (0, 1):
            indices = np.array(
                [
                    index
                    for index in range(64)
                    if ((index // 8) + (index % 8)) % 2 == parity
                ]
            )
            base = np.median(colors[indices], axis=0)
            deltas[indices] = colors[indices] - base
            distances[indices] = np.linalg.norm(deltas[indices], axis=1)

        ranked = np.argsort(distances)[::-1]
        first, second, third, fourth = (int(ranked[index]) for index in range(4))

        # ---------------------------------------------------------------------------
        # Premove / check-glow filter: coral-red squares are NOT last-move squares.
        # Chess.com and Lichess paint queued premove squares bright coral/crimson
        # (R channel well above B and G both in absolute terms and relative to the
        # median tile colour).  If any of the top-4 outlier squares is red-tinted
        # the normal tier logic is replaced by a non-red pair search.
        # ---------------------------------------------------------------------------
        def is_red_tint(idx: int) -> bool:
            # deltas is in BGR order: index 0=B, 1=G, 2=R.
            red_shift = float(deltas[idx, 2] - max(deltas[idx, 0], deltas[idx, 1]))
            red_abs = float(colors[idx, 2] - max(colors[idx, 0], colors[idx, 1]))
            return red_shift >= 30.0 and red_abs >= 38.0

        has_red = any(
            distances[int(idx)] >= 18.0 and is_red_tint(int(idx))
            for idx in ranked[:4]
        )

        if has_red:
            non_red = [int(idx) for idx in ranked[:8] if not is_red_tint(int(idx))]
            if len(non_red) < 2:
                return None
            a, b = non_red[0], non_red[1]
            c = non_red[2] if len(non_red) >= 3 else non_red[1]
            if distances[b] < 18.0:
                return None
            cos_ab = float(np.dot(deltas[a], deltas[b])) / (
                float(distances[a] * distances[b]) + 1e-8
            )
            mag_ratio = min(float(distances[a]), float(distances[b])) / max(
                float(distances[a]), float(distances[b]), 1e-8
            )
            if distances[b] >= 25.0 and distances[b] >= max(1.0, distances[c]) * 2.2:
                return (a, b)
            if (
                distances[b] >= max(1.0, distances[c]) * 1.45
                and cos_ab >= 0.84
                and mag_ratio >= 0.52
            ):
                return (a, b)
            return None

        # Tier 1: strong unambiguous 2-square highlight (original threshold).
        if distances[second] >= 25.0 and distances[second] >= max(1.0, distances[third]) * 2.5:
            return (first, second)

        # Tier 2: textured-board 2-square fallback (Chess.com Sky/Clouds etc.).
        # Cloud patches raise distances[third]/[fourth] into the 15-22 range, so
        # we need a lower ratio gate but verify the two candidates share the same
        # chromatic direction and similar magnitude.
        if distances[second] >= 18.0 and distances[second] >= max(1.0, distances[third]) * 1.50:
            cos_01 = float(np.dot(deltas[first], deltas[second])) / (
                float(distances[first] * distances[second]) + 1e-8
            )
            mag_ratio_01 = min(float(distances[first]), float(distances[second])) / max(
                float(distances[first]), float(distances[second]), 1e-8
            )
            if distances[third] > 8.0:
                cos_third = max(
                    float(np.dot(deltas[first], deltas[third])) / (
                        float(distances[first] * distances[third]) + 1e-8
                    ),
                    float(np.dot(deltas[second], deltas[third])) / (
                        float(distances[second] * distances[third]) + 1e-8
                    ),
                )
            else:
                cos_third = 0.0
            if (
                cos_01 >= 0.85
                and mag_ratio_01 >= 0.55
                and (
                    distances[second] >= max(1.0, distances[third]) * 1.85
                    or cos_third < 0.70
                )
            ):
                return (first, second)

        # Tier 3: 3-square check-glow block (lowered entry for textured boards).
        if distances[third] >= 18.0 and distances[third] >= max(1.0, distances[fourth]) * 1.45:
            # A check highlight adds a 3rd tinted square (typically red/orange)
            # alongside the two same-tinted last-move squares. Recover the
            # matching pair if two share color direction & magnitude and the
            # 3rd differs clearly.
            trio = (first, second, third)
            matching_pairs: list[tuple[int, int]] = []
            for a_idx, b_idx, c_idx in (
                (trio[0], trio[1], trio[2]),
                (trio[0], trio[2], trio[1]),
                (trio[1], trio[2], trio[0]),
            ):
                cos_ab = float(np.dot(deltas[a_idx], deltas[b_idx])) / (
                    float(distances[a_idx] * distances[b_idx]) + 1e-8
                )
                cos_ac = float(np.dot(deltas[a_idx], deltas[c_idx])) / (
                    float(distances[a_idx] * distances[c_idx]) + 1e-8
                )
                cos_bc = float(np.dot(deltas[b_idx], deltas[c_idx])) / (
                    float(distances[b_idx] * distances[c_idx]) + 1e-8
                )
                mag_ratio = min(float(distances[a_idx]), float(distances[b_idx])) / max(
                    float(distances[a_idx]), float(distances[b_idx]), 1e-8
                )
                if cos_ab >= 0.84 and mag_ratio >= 0.52 and max(cos_ac, cos_bc) < 0.65:
                    matching_pairs.append((a_idx, b_idx))
            if len(matching_pairs) == 1:
                return matching_pairs[0]
        return None

    def infer_highlighted_squares(
        self,
        image: np.ndarray,
    ) -> tuple[chess.Square, chess.Square] | None:
        """Return the two persistent last-move highlight squares, if clear."""

        entry = self._get_frame_entry(image)
        if entry is self._active_frame_cache and entry.highlighted_computed:
            vis_pair = entry.highlighted_visual
        else:
            vis_pair = self._infer_highlighted_visual_pair(entry.squares)
            if entry is self._active_frame_cache:
                entry.highlighted_visual = vis_pair
                entry.highlighted_computed = True

        if vis_pair is None:
            return None
        return (
            self._visual_index_to_square(vis_pair[0], self._orientation),
            self._visual_index_to_square(vis_pair[1], self._orientation),
        )

    @staticmethod
    def _square_background_color(square: np.ndarray) -> np.ndarray:
        """Estimate tile colour from four corners, away from piece artwork."""

        height, width = square.shape[:2]
        corner = max(4, round(min(height, width) * 0.18))
        inset = max(2, round(min(height, width) * 0.05))
        patches = (
            square[inset:corner, inset:corner],
            square[inset:corner, width - corner : width - inset],
            square[height - corner : height - inset, inset:corner],
            square[
                height - corner : height - inset,
                width - corner : width - inset,
            ],
        )
        corner_colors = np.array(
            [np.median(patch.reshape(-1, 3), axis=0) for patch in patches],
            dtype=np.float32,
        )
        return np.median(corner_colors, axis=0)

    def infer_highlighted_transition(
        self,
        image: np.ndarray,
        occupied: int,
        white: int,
        black: int,
    ) -> tuple[str, chess.Color] | None:
        """Infer the last move and mover colour without piece-class guesses.

        A move highlight contains an empty source square and an occupied
        destination square.  Occupancy and foreground colour are deliberately
        supplied by their independent readers, so confusing a queen with a
        bishop (or loading stale piece templates) can no longer flip the turn.
        """

        highlighted = self.infer_highlighted_squares(image)
        if highlighted is None:
            return None
        source_candidates = [
            square
            for square in highlighted
            if not int(occupied) & int(chess.BB_SQUARES[square])
        ]
        destination_candidates = [
            square
            for square in highlighted
            if int(occupied) & int(chess.BB_SQUARES[square])
        ]
        if len(source_candidates) != 1 or len(destination_candidates) != 1:
            return None

        source = source_candidates[0]
        destination = destination_candidates[0]
        destination_mask = int(chess.BB_SQUARES[destination])
        if int(white) & destination_mask:
            moved_color = chess.WHITE
        elif int(black) & destination_mask:
            moved_color = chess.BLACK
        else:
            return None
        return chess.Move(source, destination).uci(), moved_color

    def infer_highlighted_move(
        self,
        image: np.ndarray,
        board_fen: str,
    ) -> tuple[str, chess.Color] | None:
        """Infer the last move from a site's two full-square highlights.

        Most digital boards keep the source and destination squares tinted
        after a move. The board theme is estimated from the other 62 squares,
        so this works without website-specific colors.
        """

        try:
            board = chess.Board(f"{board_fen} w - - 0 1")
        except ValueError:
            return None

        highlighted_pair = self.infer_highlighted_squares(image)
        if highlighted_pair is None:
            return None
        highlighted = list(highlighted_pair)
        occupied = [square for square in highlighted if board.piece_at(square)]
        empty = [square for square in highlighted if not board.piece_at(square)]
        if len(occupied) != 1 or len(empty) != 1:
            return None

        source, destination = empty[0], occupied[0]
        piece = board.piece_at(destination)
        if piece is None or not self._move_geometry_matches(piece, source, destination):
            return None
        return chess.Move(source, destination).uci(), piece.color

    @staticmethod
    def _move_geometry_matches(
        piece: chess.Piece,
        source: chess.Square,
        destination: chess.Square,
    ) -> bool:
        source_file = chess.square_file(source)
        source_rank = chess.square_rank(source)
        destination_file = chess.square_file(destination)
        destination_rank = chess.square_rank(destination)
        file_delta = abs(destination_file - source_file)
        rank_delta = destination_rank - source_rank
        abs_rank_delta = abs(rank_delta)

        if piece.piece_type == chess.PAWN:
            direction = 1 if piece.color == chess.WHITE else -1
            return rank_delta in {direction, 2 * direction} and file_delta <= 1
        if piece.piece_type == chess.KNIGHT:
            return sorted((file_delta, abs_rank_delta)) == [1, 2]
        if piece.piece_type == chess.BISHOP:
            return file_delta == abs_rank_delta and file_delta > 0
        if piece.piece_type == chess.ROOK:
            return (file_delta == 0) != (abs_rank_delta == 0)
        if piece.piece_type == chess.QUEEN:
            return (
                (file_delta == abs_rank_delta and file_delta > 0)
                or ((file_delta == 0) != (abs_rank_delta == 0))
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
        outer = energies[list(expected_occupied)]
        middle = energies[16:48]
        outer_mean = float(np.mean(outer))
        outer_min = float(np.min(outer))
        middle_max = float(np.max(middle))
        # The opening detector must describe the exact 32 occupied squares.
        # Allowing two displaced pieces made an ordinary first move look like a
        # new game, causing the worker to recalibrate against the wrong FEN.
        return (
            overlap == 32
            and outer_mean >= 0.02
            and outer_min > 0.01
            and middle_max <= outer_min * 0.7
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
        integrals = [cv2.integral(channels[:, :, channel]) for channel in range(3)]
        gx_int = cv2.integral(gx)
        gy_int = cv2.integral(gy)

        rows = np.repeat(np.arange(8), 8)
        columns = np.tile(np.arange(8), 8)
        light_parity = ((rows + columns) & 1) == 0
        ks = np.arange(1, 8, dtype=np.float32)[None, :]

        def eval_boxes(
            bx: np.ndarray,
            by: np.ndarray,
            bs: np.ndarray,
            *,
            use_median: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            bx2 = bx[:, None]
            by2 = by[:, None]
            bs2 = bs[:, None]
            cell = bs2 / 8.0
            inset_out = np.maximum(1, np.rint(cell * 0.06))
            x1 = np.rint(bx2 + columns * cell + inset_out).astype(np.int32)
            x2 = np.rint(bx2 + (columns + 1) * cell - inset_out).astype(np.int32)
            y1 = np.rint(by2 + rows * cell + inset_out).astype(np.int32)
            y2 = np.rint(by2 + (rows + 1) * cell - inset_out).astype(np.int32)
            area_out = np.maximum(1, (x2 - x1) * (y2 - y1))

            # Inner piece box subtracted in O(1) via integral table so piece bodies
            # in the middle of occupied squares do not contaminate tile colours.
            inset_in = np.maximum(2, np.rint(cell * 0.25))
            ix1 = np.minimum(x2, np.rint(bx2 + columns * cell + inset_in).astype(np.int32))
            ix2 = np.maximum(ix1, np.rint(bx2 + (columns + 1) * cell - inset_in).astype(np.int32))
            iy1 = np.minimum(y2, np.rint(by2 + rows * cell + inset_in).astype(np.int32))
            iy2 = np.maximum(iy1, np.rint(by2 + (rows + 1) * cell - inset_in).astype(np.int32))
            area_in = np.maximum(0, (ix2 - ix1) * (iy2 - iy1))
            use_rim = (area_out - area_in) >= 8
            eff_area = np.where(use_rim, np.maximum(1, area_out - area_in), area_out)

            ch_means: list[np.ndarray] = []
            for integral in integrals:
                sum_out = (
                    integral[y2, x2]
                    - integral[y1, x2]
                    - integral[y2, x1]
                    + integral[y1, x1]
                )
                sum_in = (
                    integral[iy2, ix2]
                    - integral[iy1, ix2]
                    - integral[iy2, ix1]
                    + integral[iy1, ix1]
                )
                ch_means.append(np.where(use_rim, sum_out - sum_in, sum_out) / eff_area)
            colors = np.stack(ch_means, axis=2)

            c_light = colors[:, light_parity]
            c_dark = colors[:, ~light_parity]
            if use_median:
                first_color = np.median(c_light, axis=1)
                second_color = np.median(c_dark, axis=1)
                d0 = np.linalg.norm(c_light - first_color[:, None, :], axis=2)
                d1 = np.linalg.norm(c_dark - second_color[:, None, :], axis=2)
                within = 0.5 * (np.median(d0, axis=1) + np.median(d1, axis=1))
                within75 = 0.5 * (
                    np.percentile(d0, 75, axis=1) + np.percentile(d1, 75, axis=1)
                )
                w_comb = 0.6 * within + 0.4 * within75
            else:
                first_color = c_light.mean(axis=1)
                second_color = c_dark.mean(axis=1)
                v0 = np.sqrt(
                    np.mean(np.sum((c_light - first_color[:, None, :]) ** 2, axis=2), axis=1)
                )
                v1 = np.sqrt(
                    np.mean(np.sum((c_dark - second_color[:, None, :]) ** 2, axis=2), axis=1)
                )
                w_comb = 0.5 * (v0 + v1)
            between = np.linalg.norm(first_color - second_color, axis=1)

            vx = np.clip(np.rint(bx2 + ks * cell).astype(np.int32), 1, width - 2)
            vy = np.clip(np.rint(by2 + ks * cell).astype(np.int32), 1, height - 2)
            y_top = np.clip(by, 0, height - 1)[:, None]
            y_bot = np.clip(by + bs, 1, height)[:, None]
            x_lft = np.clip(bx, 0, width - 1)[:, None]
            x_rgt = np.clip(bx + bs, 1, width)[:, None]
            v_band = (
                (
                    gx_int[y_bot, vx + 1]
                    - gx_int[y_top, vx + 1]
                    - gx_int[y_bot, vx - 1]
                    + gx_int[y_top, vx - 1]
                )
                / np.maximum(1, (y_bot - y_top) * 2)
            ).mean(axis=1)
            h_band = (
                (
                    gy_int[vy + 1, x_rgt]
                    - gy_int[vy - 1, x_rgt]
                    - gy_int[vy + 1, x_lft]
                    + gy_int[vy - 1, x_lft]
                )
                / np.maximum(1, (x_rgt - x_lft) * 2)
            ).mean(axis=1)
            total_gx = (
                gx_int[by + bs, bx + bs - 1]
                - gx_int[by, bx + bs - 1]
                - gx_int[by + bs, bx]
                + gx_int[by, bx]
            ) / np.maximum(1, bs * (bs - 1))
            total_gy = (
                gy_int[by + bs - 1, bx + bs]
                - gy_int[by, bx + bs]
                - gy_int[by + bs - 1, bx]
                + gy_int[by, bx]
            ) / np.maximum(1, (bs - 1) * bs)
            grid_ratio = 0.5 * (v_band / (total_gx + 2.0) + h_band / (total_gy + 2.0))

            raw = between / (4.5 + w_comb)
            score = raw * np.clip(grid_ratio, 0.5, 2.5)

            axis = (first_color - second_color) / np.maximum(between[:, None], 1e-6)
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
            bs = np.full_like(bx, size)
            score, _raw, _between = eval_boxes(bx, by, bs, use_median=False)
            weighted = score * ((size / minimum_side) ** 1.2)
            idx = int(np.argmax(weighted))
            top_candidates.append(
                (float(weighted[idx]), int(bx[idx]), int(by[idx]), size)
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

    def _labels_to_board_fen(self, visual_labels: list[str]) -> str:
        squares: dict[chess.Square, str] = {}
        for index, label in enumerate(visual_labels):
            if label != EMPTY_LABEL:
                squares[self._visual_index_to_square(index, self._orientation)] = label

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

