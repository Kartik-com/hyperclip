"""
Dynamic 9:16 Video Compositor, Multi-Modal Subject Tracking & Dynamic Pan-and-Scan Framing for HyperClip.

Architecture:
1. Multi-Modal Focal Attention Tracking:
   - Tier 1 (Neural): YuNet Face Detection with upper-third headroom bias.
   - Tier 2 (Motion): Farneback Dense Optical Flow tracking for gesturing, moving products, or walking subjects.
   - Tier 3 (Visual Saliency): Hou & Zhang Spectral Residual Saliency + Sobel Gradient Energy with center prior.
2. Scene Intelligence & Auto-Layout:
   - Multi-Subject Dialogue Detection: Auto-detects 2-person podcasts/interviews and switches to stacked split-screen.
   - Wide-Content Safeguard: Auto-switches to blurred canvas letterboxing (fit_blur) when content span exceeds 65% frame width.
3. Dynamic Pan-and-Scan Camera Trajectory:
   - Deadband thresholding (suppresses micro-shakes < 5% frame width).
   - Exponential smoothing with smoothstep cubic easing.
   - Native FFmpeg time-varying piecewise crop expression execution.
4. Hardware Accelerated Rendering:
   - NVENC GPU acceleration with CPU libx264 fallback.
   - ASS kinetic subtitle burn-in.
"""

import logging
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("hyperclip.compositor")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
YUNET_MODEL_PATH = ROOT_DIR / "assets" / "models" / "face_detection_yunet_2023mar.onnx"

_SHARED_YUNET_DETECTOR: Optional[cv2.FaceDetectorYN] = None
_SHARED_YUNET_INPUT_SIZE: Optional[Tuple[int, int]] = None


def round_to_even(val: float) -> int:
    """Ensure dimensions and offsets are even for YUV420p video subsampling."""
    res = int(round(val))
    return res if res % 2 == 0 else res - 1


def compute_adaptive_streamer_crop(
    cam_bounds: Tuple[int, int, int, int],
    face_box: Tuple[float, float, float, float],
    panel_w: int = 1080,
    panel_h: int = 960,
    target_occupancy: float = 0.90
) -> Tuple[int, int, int, int, float, float]:
    """
    Subject-aware auto-zoom and adaptive crop calculation for the bottom 50% streamer panel.

    1. Detects subject bounding box B = (x_min, y_min, x_max, y_max) around face, hair, chin, and shoulders.
    2. Calculates zoom factor dynamically so subject occupies approximately 85-95% (default 90%)
       of panel height, regardless of whether original webcam is small or large.
    3. Preserves aspect ratio (1.125 = 1080/960) with subject-aware object-fit: cover.
    4. Positions face in upper-middle region (~30% from panel top), keeping headroom and upper torso.
    5. Retains the original webcam background.
    Returns: (crop_x, crop_y, crop_w, crop_h, zoom_factor, subject_occupancy)
    """
    target_aspect = panel_w / float(panel_h)  # 1.125
    x_cam_min, y_cam_min, x_cam_max, y_cam_max = cam_bounds
    cam_w = x_cam_max - x_cam_min
    cam_h = y_cam_max - y_cam_min

    fx, fy, fw, fh = face_box
    cx_face = fx + fw / 2.0
    cy_face = fy + fh / 2.0

    # 1. Subject bounding box B = (x_min, y_min, x_max, y_max)
    # Head top accounts for hair/headset: ~0.20 * fh above face
    y_min = max(float(y_cam_min), fy - 0.20 * fh)
    # Upper torso extends ~2.80 * fh below face top
    y_max = min(float(y_cam_max), fy + 2.80 * fh)
    # Shoulders span ~3.0 * fw
    x_min = max(float(x_cam_min), cx_face - 1.50 * fw)
    x_max = min(float(x_cam_max), cx_face + 1.50 * fw)

    subject_h = max(10.0, y_max - y_min)
    subject_w = max(10.0, x_max - x_min)

    # 2. Subject-aware auto-zoom calculation:
    # Target subject occupancy: 85-95% of panel height (default 0.90)
    target_occ = max(0.85, min(0.95, target_occupancy))
    ideal_crop_h = subject_h / target_occ
    ideal_crop_w = ideal_crop_h * target_aspect

    # Shoulder visibility guard: ensure crop width accommodates both shoulders
    if ideal_crop_w < subject_w * 1.15:
        ideal_crop_w = subject_w * 1.15
        ideal_crop_h = ideal_crop_w / target_aspect

    # Bounds check against webcam resolution
    if ideal_crop_w > cam_w:
        ideal_crop_w = float(cam_w)
        ideal_crop_h = ideal_crop_w / target_aspect
    if ideal_crop_h > cam_h:
        ideal_crop_h = float(cam_h)
        ideal_crop_w = ideal_crop_h * target_aspect

    crop_w = round_to_even(ideal_crop_w)
    crop_h = round_to_even(ideal_crop_h)

    # 3. Dynamic positioning:
    # Center horizontally: cx_face at 50% of crop_w
    # Position face in upper-middle region: cy_face at 30% of crop_h (leaves headroom, shows torso below)
    x_crop = int(round(cx_face - crop_w * 0.50))
    y_crop = int(round(cy_face - crop_h * 0.30))

    # Clamp to webcam bounds
    if x_crop + crop_w > x_cam_max:
        x_crop = x_cam_max - crop_w
    if x_crop < x_cam_min:
        x_crop = x_cam_min

    if y_crop + crop_h > y_cam_max:
        y_crop = y_cam_max - crop_h
    if y_crop < y_cam_min:
        y_crop = y_cam_min

    # Headroom guard: Ensure head top is not clipped
    if y_crop > y_min:
        y_crop = max(int(y_cam_min), int(y_min - 0.05 * crop_h))

    x_crop = round_to_even(x_crop)
    y_crop = round_to_even(y_crop)
    crop_w = round_to_even(crop_w)
    crop_h = round_to_even(crop_h)

    zoom_factor = panel_h / float(max(1, crop_h))
    actual_occupancy = (subject_h * zoom_factor) / float(panel_h)

    return (x_crop, y_crop, crop_w, crop_h, round(zoom_factor, 2), round(actual_occupancy, 3))


@dataclass
class TrackingAnalysis:
    """Results from multi-modal focal tracking across a clip interval."""
    static_crop_box: Tuple[int, int, int, int]
    crop_expr: Optional[str]
    recommended_layout: str  # "solo", "podcast_split", "gaming_facecam", "fit_blur"
    tracking_mode: str       # "face", "motion", "saliency", "fallback"
    confidence: float
    detected_faces: int
    is_multi_subject: bool
    is_wide_content: bool
    facecam_box: Optional[Tuple[float, float, float, float]] = None
    letterbox_box: Optional[Tuple[int, int, int, int]] = None
    split_crops: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
    primary_face_box: Optional[Tuple[float, float, float, float]] = None
    streamer_zoom_factor: Optional[float] = None
    streamer_occupancy: Optional[float] = None


class VisualSaliencyTracker:
    """
    Multi-Modal Visual Tracker combining Neural Face Detection (YuNet),
    Farneback Dense Optical Flow motion tracking, and Hou & Zhang Spectral
    Residual visual contrast saliency.
    """
    def __init__(
        self,
        model_path: Path = YUNET_MODEL_PATH,
        face_score_threshold: float = 0.50,
        face_nms_threshold: float = 0.3
    ):
        self.model_path = Path(model_path)
        self.face_score_threshold = face_score_threshold
        self.face_nms_threshold = face_nms_threshold
        self._detector = None
        self._input_size = None

    def _get_face_detector(self) -> Optional[cv2.FaceDetectorYN]:
        global _SHARED_YUNET_DETECTOR
        if _SHARED_YUNET_DETECTOR is not None:
            return _SHARED_YUNET_DETECTOR

        if not self.model_path.exists():
            logger.debug(f"YuNet model not found at {self.model_path}. Using motion/saliency tracking.")
            return None

        try:
            _SHARED_YUNET_DETECTOR = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                self.face_score_threshold,
                self.face_nms_threshold,
                top_k=20
            )
            return _SHARED_YUNET_DETECTOR
        except Exception as e:
            logger.debug(f"YuNet initialization skipped ({e}). Falling back to visual saliency.")
            return None

    @staticmethod
    def compute_spectral_saliency(img_gray: np.ndarray) -> np.ndarray:
        """
        Computes Hou & Zhang Spectral Residual visual saliency combined with
        Sobel edge energy and a smooth 2D Gaussian spatial center prior.
        """
        h, w = img_gray.shape
        dft = np.fft.fft2(img_gray)
        dft_shift = np.fft.fftshift(dft)
        mag = np.abs(dft_shift)
        phase = np.angle(dft_shift)
        log_mag = np.log(mag + 1e-6)
        smoothed = cv2.blur(log_mag, (9, 9))
        residual = log_mag - smoothed
        res_shift = np.exp(residual) * np.exp(1j * phase)
        res_unshift = np.fft.ifftshift(res_shift)
        sal = np.abs(np.fft.ifft2(res_unshift)) ** 2
        sal = cv2.GaussianBlur(sal, (11, 11), 3.0)

        # Sobel edge energy
        gx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        grad = cv2.GaussianBlur(grad, (11, 11), 3.0)

        # Normalize
        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-6)
        grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
        combined = sal * 0.6 + grad * 0.4

        # Gaussian spatial center prior: downweight extreme outer 8% frame borders
        y = np.linspace(-1, 1, h)[:, None]
        x = np.linspace(-1, 1, w)[None, :]
        gaussian_prior = np.exp(-(x**2 / 0.85 + y**2 / 0.85))
        return combined * gaussian_prior

    @staticmethod
    def compute_motion_saliency(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[int, int, int, int]], float]:
        """
        Computes Farneback dense optical flow magnitude to detect center of motion
        and active motion bounding box.
        Returns: ((motion_cx, motion_cy), (min_x, min_y, max_x, max_y), motion_energy)
        """
        try:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, curr_gray, None,
                pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            mag = cv2.magnitude(flow[..., 0], flow[..., 1])
            motion_mask = mag > 1.2
            active_count = np.count_nonzero(motion_mask)
            total_pixels = prev_gray.shape[0] * prev_gray.shape[1]

            if active_count > (total_pixels * 0.003):  # at least 0.3% active motion
                y_idx, x_idx = np.nonzero(motion_mask)
                weights = mag[motion_mask]
                cx = float(np.average(x_idx, weights=weights))
                cy = float(np.average(y_idx, weights=weights))
                bbox = (int(np.min(x_idx)), int(np.min(y_idx)), int(np.max(x_idx)), int(np.max(y_idx)))
                energy = float(np.sum(weights))
                return (cx, cy), bbox, energy
        except Exception:
            pass
        return None, None, 0.0

    def detect_frame_focal_point(
        self,
        frame: np.ndarray,
        prev_gray: Optional[np.ndarray],
        orig_w: int,
        orig_h: int
    ) -> Tuple[float, float, Tuple[int, int, int, int], str, float, List[Tuple[float, float, float, float]]]:
        """
        Analyzes a single video frame with Tier 1 (YuNet), Tier 2 (Motion Flow),
        and Tier 3 (Spectral Contrast Saliency).
        Returns: (focal_x, focal_y, content_bbox, mode, confidence, detected_faces_list)
        """
        fh, fw = frame.shape[:2]
        detector = self._get_face_detector()
        detected_faces = []

        # -------------------------------------------------------------
        # TIER 1: Neural Face Detection (YuNet)
        # -------------------------------------------------------------
        if detector is not None:
            max_face_w = 640
            scale = 1.0
            face_img = frame
            if fw > max_face_w:
                scale = max_face_w / float(fw)
                face_img = cv2.resize(frame, (max_face_w, int(round(fh * scale))), interpolation=cv2.INTER_AREA)

            cur_size = (face_img.shape[1], face_img.shape[0])
            if cur_size != self._input_size:
                detector.setInputSize(cur_size)
                self._input_size = cur_size

            try:
                _, faces = detector.detect(face_img)
                if faces is not None and len(faces) > 0:
                    for f in faces:
                        fx, fy, fw_f, fh_f = (float(v) / scale for v in f[:4])
                        score = float(f[-1])
                        area = fw_f * fh_f
                        if area >= (orig_w * orig_h * 0.002) and score >= self.face_score_threshold:
                            detected_faces.append((fx, fy, fw_f, fh_f, score))
            except Exception:
                pass

        if detected_faces:
            # Sort by confidence * area
            detected_faces.sort(key=lambda item: item[2] * item[3] * item[4], reverse=True)
            primary_fx, primary_fy, primary_fw, primary_fh, primary_score = detected_faces[0]
            cx = primary_fx + primary_fw / 2.0
            cy = primary_fy + primary_fh / 2.0

            # Bounding box of all detected faces
            min_x = min(f[0] for f in detected_faces)
            min_y = min(f[1] for f in detected_faces)
            max_x = max(f[0] + f[2] for f in detected_faces)
            max_y = max(f[1] + f[3] for f in detected_faces)
            bbox = (int(min_x), int(min_y), int(max_x), int(max_y))
            faces_tuples = [(f[0], f[1], f[2], f[3]) for f in detected_faces]
            return cx, cy, bbox, "face", primary_score, faces_tuples

        # Downsample for fast optical flow and saliency (320x180)
        proc_w, proc_h = 320, 180
        small_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        curr_gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        scale_x = orig_w / float(proc_w)
        scale_y = orig_h / float(proc_h)

        # -------------------------------------------------------------
        # TIER 2: Farneback Dense Optical Flow (Motion Saliency)
        # -------------------------------------------------------------
        if prev_gray is not None:
            motion_res, motion_bbox, energy = self.compute_motion_saliency(prev_gray, curr_gray)
            if motion_res is not None and motion_bbox is not None:
                cx = motion_res[0] * scale_x
                cy = motion_res[1] * scale_y
                bbox = (
                    int(motion_bbox[0] * scale_x),
                    int(motion_bbox[1] * scale_y),
                    int(motion_bbox[2] * scale_x),
                    int(motion_bbox[3] * scale_y)
                )
                return cx, cy, bbox, "motion", 0.85, []

        # -------------------------------------------------------------
        # TIER 3: Hou & Zhang Spectral Residual + Contrast Saliency
        # -------------------------------------------------------------
        sal_map = self.compute_spectral_saliency(curr_gray)
        thresh = float(np.percentile(sal_map, 92))
        active_mask = sal_map >= thresh

        if np.any(active_mask):
            y_idx, x_idx = np.nonzero(active_mask)
            weights = sal_map[active_mask]
            cx = float(np.average(x_idx, weights=weights)) * scale_x
            cy = float(np.average(y_idx, weights=weights)) * scale_y
            bbox = (
                int(np.min(x_idx) * scale_x),
                int(np.min(y_idx) * scale_y),
                int(np.max(x_idx) * scale_x),
                int(np.max(y_idx) * scale_y)
            )
            return cx, cy, bbox, "saliency", 0.70, []

        # -------------------------------------------------------------
        # Fallback: Frame Center
        # -------------------------------------------------------------
        cx = orig_w / 2.0
        cy = orig_h / 2.0
        bbox = (int(orig_w * 0.25), int(orig_h * 0.25), int(orig_w * 0.75), int(orig_h * 0.75))
        return cx, cy, bbox, "fallback", 0.50, []

    @staticmethod
    def _build_smooth_crop_expr(
        keyframes: List[Tuple[float, int]],
        orig_w: int,
        crop_w: int
    ) -> str:
        """
        Builds a native FFmpeg piecewise smoothstep cubic interpolation expression for crop x(t).
        Guarantees even pixel alignment with 2*trunc(...) and bounds clamping.
        """
        if not keyframes:
            return "0"
        if len(keyframes) == 1:
            return str(keyframes[0][1])

        # Compress consecutive identical points or very close values
        compressed = [keyframes[0]]
        for t, x in keyframes[1:]:
            if abs(x - compressed[-1][1]) >= 8 or (t - compressed[-1][0]) > 4.0:
                compressed.append((t, x))
            else:
                compressed[-1] = (t, compressed[-1][1])

        if len(compressed) == 1:
            return str(compressed[0][1])

        def interval_expr(t0: float, x0: int, t1: float, x1: int) -> str:
            if x0 == x1:
                return f"{x0}"
            dur = max(0.1, t1 - t0)
            u = f"((t-{t0:.2f})/{dur:.2f})"
            smooth = f"({u}*{u}*(3-2*{u}))"
            return f"({x0}+({x1 - x0})*{smooth})"

        expr = f"{compressed[-1][1]}"
        for i in range(len(compressed) - 2, -1, -1):
            t0, x0 = compressed[i]
            t1, x1 = compressed[i + 1]
            interp = interval_expr(t0, x0, t1, x1)
            expr = f"if(lt(t,{t1:.2f}),{interp},{expr})"

        max_x = orig_w - crop_w
        clamped = f"min(max(0,{expr}),{max_x})"
        return f"2*trunc(({clamped})/2)"

    def _refine_pip_box_edges(
        self,
        pip_probe_grays: List[np.ndarray],
        cam_bounds: Tuple[int, int, int, int],
        face_box: Tuple[float, float, float, float]
    ) -> Tuple[int, int, int, int]:
        """
        Detects crisp stationary rectangular PIP webcam borders across sampled frames
        (e.g. OBS rounded webcam box) so background logos or gameplay outside the webcam
        rectangle are excluded, while leaving borderless green-screen cams untouched.
        """
        x0, y0, x1, y1 = cam_bounds
        if len(pip_probe_grays) < 2 or (x1 - x0) < 80 or (y1 - y0) < 80:
            return cam_bounds

        try:
            rois = [g[y0:y1, x0:x1].astype(np.float32) for g in pip_probe_grays]
            mean_roi = np.mean(rois, axis=0)
            gx = np.abs(cv2.Sobel(mean_roi, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(mean_roi, cv2.CV_32F, 0, 1, ksize=3))

            fx, fy, fw, fh = face_box
            rel_fx = max(0, int(fx - x0))
            rel_fy = max(0, int(fy - y0))
            roi_h, roi_w = mean_roi.shape

            # Vertical edge profile across torso/head height band
            v_lo = max(0, int(rel_fy - 0.1 * fh))
            v_hi = min(roi_h, int(rel_fy + 1.8 * fh))
            col_energy = np.mean(gx[v_lo:max(v_lo + 4, v_hi), :], axis=0)
            col_med = max(float(np.median(col_energy)), 1.0)

            # Horizontal edge profile across shoulder width band
            h_lo = max(0, int(rel_fx - 0.6 * fw))
            h_hi = min(roi_w, int(rel_fx + fw + 0.6 * fw))
            row_energy = np.mean(gy[:, h_lo:max(h_lo + 4, h_hi)], axis=1)
            row_med = max(float(np.median(row_energy)), 1.0)

            new_x0, new_y0, new_x1, new_y1 = x0, y0, x1, y1

            # Check right border of PIP box
            r_start = min(roi_w - 2, int(rel_fx + fw + 0.25 * fw))
            if r_start < roi_w - 6:
                right_band = col_energy[r_start:roi_w - 2]
                r_idx = int(np.argmax(right_band))
                if right_band[r_idx] >= col_med * 3.0:
                    cand_x1 = x0 + r_start + r_idx - 4
                    if cand_x1 - new_x0 >= fw * 2.4:
                        new_x1 = cand_x1

            # Check left border of PIP box
            l_end = max(2, int(rel_fx - 0.25 * fw))
            if l_end > 6 and x0 > 0:
                left_band = col_energy[2:l_end]
                l_idx = int(np.argmax(left_band))
                if left_band[l_idx] >= col_med * 3.0:
                    cand_x0 = x0 + 2 + l_idx + 4
                    if new_x1 - cand_x0 >= fw * 2.4:
                        new_x0 = cand_x0

            # Check bottom border of PIP box
            b_start = min(roi_h - 2, int(rel_fy + fh + 0.25 * fh))
            if b_start < roi_h - 6:
                bot_band = row_energy[b_start:roi_h - 2]
                b_idx = int(np.argmax(bot_band))
                if bot_band[b_idx] >= row_med * 3.0:
                    cand_y1 = y0 + b_start + b_idx - 10
                    if cand_y1 - new_y0 >= fh * 2.1:
                        new_y1 = cand_y1

            # Check top border of PIP box
            t_end = max(2, int(rel_fy - 0.10 * fh))
            if t_end > 6 and y0 > 0:
                top_band = row_energy[2:t_end]
                t_idx = int(np.argmax(top_band))
                if top_band[t_idx] >= row_med * 3.0:
                    cand_y0 = y0 + 2 + t_idx + 4
                    if new_y1 - cand_y0 >= fh * 2.0:
                        new_y0 = cand_y0

            return (int(new_x0), int(new_y0), int(new_x1), int(new_y1))
        except Exception:
            return cam_bounds

    def analyze_clip(
        self,
        video_path: str,
        start_time: float,
        end_time: float,
        target_aspect_ratio: float = 9 / 16,
        sample_count: int = 18
    ) -> TrackingAnalysis:
        """
        Samples frames across [start_time, end_time] using reliable frame indexing,
        tracks focal points, detects multi-subject clusters and wide-content safeguards,
        and generates smooth pan-and-scan camera trajectories.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Unable to open video {video_path} for visual tracking.")
            return TrackingAnalysis(
                static_crop_box=(0, 0, 0, 0),
                crop_expr=None,
                recommended_layout="solo",
                tracking_mode="fallback",
                confidence=0.0,
                detected_faces=0,
                is_multi_subject=False,
                is_wide_content=False
            )

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if orig_w <= 0 or orig_h <= 0:
            cap.release()
            return TrackingAnalysis(
                static_crop_box=(0, 0, 0, 0),
                crop_expr=None,
                recommended_layout="solo",
                tracking_mode="fallback",
                confidence=0.0,
                detected_faces=0,
                is_multi_subject=False,
                is_wide_content=False
            )

        # Calculate crop dimensions for 9:16
        orig_aspect = orig_w / orig_h
        if abs(orig_aspect - target_aspect_ratio) < 0.02:
            # Video is already 9:16 vertical (e.g. re-rendering a clip)
            cap.release()
            return TrackingAnalysis(
                static_crop_box=(0, 0, orig_w, orig_h),
                crop_expr=None,
                recommended_layout="solo",
                tracking_mode="passthrough",
                confidence=1.0,
                detected_faces=0,
                is_multi_subject=False,
                is_wide_content=False
            )

        if orig_aspect > target_aspect_ratio:
            crop_h = round_to_even(orig_h)
            crop_w = round_to_even(orig_h * target_aspect_ratio)
        else:
            crop_w = round_to_even(orig_w)
            crop_h = round_to_even(orig_w / target_aspect_ratio)

        duration = max(0.5, end_time - start_time)
        # Adaptive sampling: scale sample count with clip duration (4 to 12 frames)
        effective_samples = max(4, min(12, int(round(duration * 1.5)))) if (sample_count is None or sample_count > 12) else sample_count
        step = duration / (effective_samples + 1)
        sample_timestamps = [start_time + step * (i + 1) for i in range(effective_samples)]

        samples = []  # list of dicts: t_rel, cx, cy, bbox, mode, conf, faces
        prev_small_gray = None
        sampled_top_lb = []
        sampled_bot_lb = []
        pip_probe_grays = []  # up to 4 grayscale frames for static PIP webcam border refinement

        for s_idx, t in enumerate(sample_timestamps):
            target_frame = int(round(t * fps))
            if total_frames > 0:
                target_frame = max(0, min(target_frame, total_frames - 1))

            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            if len(pip_probe_grays) < 4 and (s_idx % max(1, len(sample_timestamps) // 4) == 0):
                try:
                    pip_probe_grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                except Exception:
                    pass

            # Detect horizontal cinematic letterboxing (black bars at top/bottom)
            # Sample central vertical strip away from corner overlays
            try:
                central_strip = frame[:, int(orig_w * 0.40):int(orig_w * 0.60)]
                gray_strip = cv2.cvtColor(central_strip, cv2.COLOR_BGR2GRAY)
                row_means = np.mean(gray_strip, axis=1)

                top_b = 0
                while top_b < orig_h * 0.35 and row_means[top_b] < 16:
                    top_b += 1

                bot_b = orig_h - 1
                while bot_b > orig_h * 0.65 and row_means[bot_b] < 16:
                    bot_b -= 1

                sampled_top_lb.append(top_b)
                sampled_bot_lb.append(bot_b)
            except Exception:
                pass

            cx, cy, bbox, mode, conf, faces = self.detect_frame_focal_point(
                frame=frame,
                prev_gray=prev_small_gray,
                orig_w=orig_w,
                orig_h=orig_h
            )

            # Update prev_small_gray for optical flow in next iteration
            prev_small_gray = cv2.cvtColor(
                cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY
            )

            t_rel = max(0.0, t - start_time)
            samples.append({
                "t_rel": t_rel,
                "cx": cx,
                "cy": cy,
                "bbox": bbox,
                "mode": mode,
                "conf": conf,
                "faces": faces
            })

        cap.release()

        # Compute median letterbox boundaries
        med_top_lb = int(np.median(sampled_top_lb)) if sampled_top_lb else 0
        med_bot_lb = int(np.median(sampled_bot_lb)) if sampled_bot_lb else orig_h
        if med_top_lb > orig_h * 0.05 or (orig_h - med_bot_lb) > orig_h * 0.05:
            letterbox_box = (0, med_top_lb, orig_w, max(100, med_bot_lb - med_top_lb))
        else:
            letterbox_box = (0, 0, orig_w, orig_h)

        if not samples:
            # Fallback to center
            default_x = round_to_even(max(0, (orig_w - crop_w) // 2))
            default_y = round_to_even(max(0, (orig_h - crop_h) // 2))
            return TrackingAnalysis(
                static_crop_box=(default_x, default_y, crop_w, crop_h),
                crop_expr=None,
                recommended_layout="solo",
                tracking_mode="fallback",
                confidence=0.5,
                detected_faces=0,
                is_multi_subject=False,
                is_wide_content=False,
                letterbox_box=letterbox_box
            )

        # -------------------------------------------------------------
        # SCENE INTELLIGENCE: OpenShorts Inset & Split Geometry Engine
        # -------------------------------------------------------------
        total_faces_seen = sum(len(s["faces"]) for s in samples)
        facecam_box = None
        is_gaming_facecam = False
        split_crops = None
        primary_face_box = None
        streamer_zoom_factor = None
        streamer_occupancy = None

        # 1. Universal Streamer Webcam Overlay Detector (All Positions: Corners, Top/Bottom-Center, Mid-Edges)
        # Check if there is a dominant center presenter filling the frame (e.g. full-screen talking head)
        center_presenter_count = sum(
            1 for s in samples if any(
                (
                    f[3] >= orig_h * 0.22
                    and abs((f[0] + f[2] / 2.0) / float(orig_w) - 0.5) <= 0.16
                    and 0.26 <= (f[1] + f[3] / 2.0) / float(orig_h) <= 0.78
                )
                for f in s["faces"]
            )
        )
        has_center_presenter = center_presenter_count >= max(3, int(len(samples) * 0.45))

        # Collect all compact stationary webcam face candidates anywhere near edges or top/bottom center
        webcam_face_obs: List[Tuple[float, float, float, float, float, float]] = []
        if not has_center_presenter:
            for s in samples:
                for f in s["faces"]:
                    fx, fy, fw, fh = f[:4]
                    cx, cy = fx + fw / 2.0, fy + fh / 2.0
                    norm_cx = cx / float(orig_w)
                    norm_cy = cy / float(orig_h)

                    # Reject tiny HUD portraits (< 4.5% frame height) and full-screen close-ups (> 36% height)
                    if fh < orig_h * 0.045 or fh > orig_h * 0.36 or fw > orig_w * 0.44:
                        continue

                    # Exclude central gameplay / presenter zone unless tightly anchored to top or bottom edge
                    in_center_zone = (0.34 < norm_cx < 0.66) and (0.32 < norm_cy < 0.68)
                    if in_center_zone:
                        continue

                    webcam_face_obs.append((fx, fy, fw, fh, cx, cy))

        # Spatial clustering so ANY webcam placement (left/right/top-center/bottom-center/mid-edge) works
        if webcam_face_obs:
            clusters: List[List[Tuple[float, float, float, float, float, float]]] = []
            for obs in webcam_face_obs:
                n_cx = obs[4] / float(orig_w)
                n_cy = obs[5] / float(orig_h)
                placed = False
                for cl in clusters:
                    c_cx = float(np.median([x[4] for x in cl])) / float(orig_w)
                    c_cy = float(np.median([x[5] for x in cl])) / float(orig_h)
                    if math.hypot(n_cx - c_cx, n_cy - c_cy) <= 0.14:
                        cl.append(obs)
                        placed = True
                        break
                if not placed:
                    clusters.append([obs])

            min_cam_frames = max(3, int(len(samples) * 0.30))
            valid_cam_clusters = []
            for cl in clusters:
                if len(cl) < min_cam_frames:
                    continue
                cx_vals = [f[4] for f in cl]
                cy_vals = [f[5] for f in cl]
                cx_spread = (max(cx_vals) - min(cx_vals)) / float(orig_w)
                cy_spread = (max(cy_vals) - min(cy_vals)) / float(orig_h)
                if cx_spread <= 0.15 and cy_spread <= 0.15:
                    med_h = float(np.median([f[3] for f in cl]))
                    # Score prioritizes persistent, genuine streamer webcams over tiny UI avatars
                    cl_score = len(cl) * math.sqrt(max(0.01, med_h / float(orig_h)))
                    valid_cam_clusters.append((cl_score, cl))

            if valid_cam_clusters:
                valid_cam_clusters.sort(key=lambda item: item[0], reverse=True)
                best_cl = valid_cam_clusters[0][1]

                med_x = float(np.median([f[0] for f in best_cl]))
                med_y = float(np.median([f[1] for f in best_cl]))
                med_w = float(np.median([f[2] for f in best_cl]))
                med_h = float(np.median([f[3] for f in best_cl]))
                center_x = med_x + med_w / 2.0
                center_y = med_y + med_h / 2.0

                # Proportional webcam ROI centered around face (works for all 7+ cam positions)
                half_roi_w = max(med_w * 3.0, orig_w * 0.22)
                up_roi_h = max(med_h * 1.6, orig_h * 0.14)
                down_roi_h = max(med_h * 3.2, orig_h * 0.28)

                cam_min_x = 0 if (center_x - half_roi_w) <= orig_w * 0.08 else int(round(max(0, center_x - half_roi_w)))
                cam_max_x = orig_w if (center_x + half_roi_w) >= orig_w * 0.92 else int(round(min(orig_w, center_x + half_roi_w)))
                cam_min_y = 0 if (center_y - up_roi_h) <= orig_h * 0.08 else int(round(max(0, center_y - up_roi_h)))
                cam_max_y = orig_h if (center_y + down_roi_h) >= orig_h * 0.92 else int(round(min(orig_h, center_y + down_roi_h)))

                # Refine bounds to static rectangular PIP webcam border if present
                cam_min_x, cam_min_y, cam_max_x, cam_max_y = self._refine_pip_box_edges(
                    pip_probe_grays=pip_probe_grays,
                    cam_bounds=(cam_min_x, cam_min_y, cam_max_x, cam_max_y),
                    face_box=(med_x, med_y, med_w, med_h)
                )

                cam_bounds = (cam_min_x, cam_min_y, cam_max_x, cam_max_y)
                face_box = (med_x, med_y, med_w, med_h)
                primary_face_box = face_box

                # Subject-aware auto-zoom and adaptive crop calculation
                crop_x, crop_y, crop_w, crop_h, streamer_zoom_factor, streamer_occupancy = compute_adaptive_streamer_crop(
                    cam_bounds=cam_bounds,
                    face_box=face_box,
                    panel_w=1080,
                    panel_h=960,
                    target_occupancy=0.90
                )

                facecam_box = (
                    round(crop_x / orig_w, 4),
                    round(crop_y / orig_h, 4),
                    round(crop_w / orig_w, 4),
                    round(crop_h / orig_h, 4)
                )
                is_gaming_facecam = True
                norm_cx = center_x / float(orig_w)
                norm_cy = center_y / float(orig_h)
                pos_h = "left" if norm_cx < 0.38 else ("right" if norm_cx > 0.62 else "center")
                pos_v = "top" if norm_cy < 0.38 else ("bottom" if norm_cy > 0.62 else "middle")
                logger.info(
                    f"Subject-Aware Adaptive Streamer Panel: pos=({pos_h}, {pos_v}), "
                    f"zoom={streamer_zoom_factor}x, occupancy={streamer_occupancy*100:.1f}%, "
                    f"crop=({crop_x}, {crop_y}, {crop_w}, {crop_h}), box={facecam_box}"
                )

        pip_probe_grays.clear()

        # 2. OpenShorts-Grade Two-Speaker Split Geometry (split_layout.py)
        # Distinguishes genuine 2-person dialogues from solo presenters with wall art/posters:
        #  - Proportional face size: min_w / max_w >= 0.40 (excludes tiny poster/background faces)
        #  - Left/right distribution: left speaker cx < 0.48*W, right speaker cx > 0.52*W
        #  - MIN_SEPARATION = 0.20 * W (not sitting shoulder-to-shoulder)
        #  - Dominant solo presenter guard: has_center_presenter rejects multi-speaker split
        is_multi_subject = False
        if not is_gaming_facecam and not has_center_presenter:
            coexisting_pairs = []
            for s in samples:
                valid_faces = [f for f in s["faces"] if f[2] >= orig_w * 0.05]
                if len(valid_faces) >= 2:
                    valid_faces.sort(key=lambda x: x[2] * x[3], reverse=True)
                    f1, f2 = valid_faces[0], valid_faces[1]
                    # Verify proportional speaker size (rules out tiny photos on walls or background extras)
                    size_ratio = min(f1[2], f2[2]) / max(f1[2], f2[2])
                    if size_ratio < 0.40:
                        continue

                    pair = sorted([f1, f2], key=lambda x: x[0])
                    left_f, right_f = pair[0], pair[1]
                    left_cx = left_f[0] + left_f[2] / 2.0
                    right_cx = right_f[0] + right_f[2] / 2.0

                    # Must straddle the center (one left, one right) with minimum separation
                    if left_cx < (orig_w * 0.48) and right_cx > (orig_w * 0.52) and (right_cx - left_cx) >= (orig_w * 0.20):
                        coexisting_pairs.append((left_f, right_f))

            min_coexist_req = max(2, int(len(samples) * 0.35))
            if len(coexisting_pairs) >= min_coexist_req:
                is_multi_subject = True
                left_cxs = [p[0][0] + p[0][2] / 2.0 for p in coexisting_pairs]
                left_cys = [p[0][1] + p[0][3] / 2.0 for p in coexisting_pairs]
                right_cxs = [p[1][0] + p[1][2] / 2.0 for p in coexisting_pairs]
                right_cys = [p[1][1] + p[1][3] / 2.0 for p in coexisting_pairs]

                med_left_cx = float(np.median(left_cxs))
                med_left_cy = float(np.median(left_cys))
                med_right_cx = float(np.median(right_cxs))
                med_right_cy = float(np.median(right_cys))

                # Split crop: 1080 x 960 (ratio 1.125) with SPLIT_TIGHTNESS = 0.80
                split_h = round_to_even(int(orig_h * 0.80))
                split_w = round_to_even(int(split_h * (1080.0 / 960.0)))
                if split_w > orig_w:
                    split_w = round_to_even(orig_w)
                    split_h = round_to_even(int(split_w / (1080.0 / 960.0)))

                # OpenShorts Golden Headroom Rule: y = cy - crop_h * 0.42
                s1_x = round_to_even(max(0, min(orig_w - split_w, int(med_left_cx - split_w / 2.0))))
                s1_y = round_to_even(max(0, min(orig_h - split_h, int(med_left_cy - split_h * 0.42))))

                s2_x = round_to_even(max(0, min(orig_w - split_w, int(med_right_cx - split_w / 2.0))))
                s2_y = round_to_even(max(0, min(orig_h - split_h, int(med_right_cy - split_h * 0.42))))

                split_crops = (
                    (s1_x, s1_y, split_w, split_h),
                    (s2_x, s2_y, split_w, split_h)
                )
                logger.info(
                    f"OpenShorts 2-Speaker Split Calculated: Speaker1={split_crops[0]}, "
                    f"Speaker2={split_crops[1]} across {len(coexisting_pairs)} frames."
                )

        # 3. Check for Wide Content Safeguard / Zero-face music & action videos
        all_min_x = min(s["bbox"][0] for s in samples)
        all_max_x = max(s["bbox"][2] for s in samples)
        total_content_span_x = all_max_x - all_min_x
        is_wide_content = total_content_span_x > (orig_w * 0.65) or (total_faces_seen == 0 and orig_aspect > 1.2)

        recommended_layout = "solo"
        if is_gaming_facecam:
            recommended_layout = "gaming_facecam"
        elif is_multi_subject:
            recommended_layout = "podcast_split"
        elif is_wide_content and orig_aspect > 1.2:
            recommended_layout = "fit_blur"

        # -------------------------------------------------------------
        # HEAVY TRIPOD DYNAMIC CAMERA TRAJECTORY (OpenShorts SmoothedCameraman)
        # -------------------------------------------------------------
        safe_zone_px = crop_w * 0.20
        jump_threshold_px = crop_w * 0.35
        jump_confirm_count = 2

        current_cam_x = None
        pending_jump_x = None
        pending_jump_repeats = 0
        raw_camera_positions = []

        for s in samples:
            raw_cx = s["cx"]
            # Apply headroom bias for faces: shift crop up by 10% crop_h
            biased_cy = s["cy"]
            if s["mode"] == "face":
                biased_cy = max(0.0, s["cy"] - (crop_h * 0.10))

            target_x = max(0, min(orig_w - crop_w, int(raw_cx - crop_w // 2)))

            if current_cam_x is None:
                current_cam_x = target_x
            else:
                diff = abs(target_x - current_cam_x)
                if diff > safe_zone_px:
                    if diff > jump_threshold_px:
                        if pending_jump_x is not None and abs(target_x - pending_jump_x) <= safe_zone_px:
                            pending_jump_repeats += 1
                        else:
                            pending_jump_x = target_x
                            pending_jump_repeats = 1

                        if pending_jump_repeats >= jump_confirm_count:
                            current_cam_x = target_x
                            pending_jump_x = None
                            pending_jump_repeats = 0
                    else:
                        current_cam_x = target_x
                        pending_jump_x = None
                        pending_jump_repeats = 0

            raw_camera_positions.append((s["t_rel"], current_cam_x, biased_cy))

        # Exponential Smoothing / Moving Average over camera positions
        alpha = 0.35  # Responsiveness vs smoothness weight
        smoothed_keyframes: List[Tuple[float, int]] = []
        smoothed_x = raw_camera_positions[0][1]

        for t_rel, cam_x, _ in raw_camera_positions:
            smoothed_x = alpha * cam_x + (1.0 - alpha) * smoothed_x
            even_x = round_to_even(max(0, min(orig_w - crop_w, smoothed_x)))
            smoothed_keyframes.append((t_rel, even_x))

        # Calculate representative static crop box
        all_smoothed_x = [k[1] for k in smoothed_keyframes]
        median_x = round_to_even(int(np.median(all_smoothed_x)))
        median_y = round_to_even(max(0, min(orig_h - crop_h, int(np.median([p[2] for p in raw_camera_positions]) - crop_h // 2))))
        static_crop_box = (median_x, median_y, crop_w, crop_h)

        # Decide whether to pan or stay static:
        pan_span = max(all_smoothed_x) - min(all_smoothed_x)
        crop_expr = None
        if pan_span >= (orig_w * 0.06):
            crop_expr = self._build_smooth_crop_expr(smoothed_keyframes, orig_w, crop_w)
            logger.info(
                f"Dynamic Pan-and-Scan: Pan span={pan_span}px across {duration:.1f}s. "
                f"Generated smoothstep camera trajectory ({len(smoothed_keyframes)} keypoints)."
            )
        else:
            logger.info(
                f"Steady Subject: Pan span={pan_span}px is within steady deadzone. "
                f"Using locked static crop at x={median_x}, y={median_y}."
            )

        # Primary mode and confidence
        modes = [s["mode"] for s in samples]
        primary_mode = max(set(modes), key=modes.count)
        avg_conf = float(np.mean([s["conf"] for s in samples]))

        logger.info(
            f"Visual Tracking Analysis: mode={primary_mode}, conf={avg_conf:.2f}, "
            f"faces={total_faces_seen}, multi_subject={is_multi_subject}, "
            f"wide={is_wide_content} -> recommendation={recommended_layout}"
        )

        return TrackingAnalysis(
            static_crop_box=static_crop_box,
            crop_expr=crop_expr,
            recommended_layout=recommended_layout,
            tracking_mode=primary_mode,
            confidence=avg_conf,
            detected_faces=total_faces_seen,
            is_multi_subject=is_multi_subject,
            is_wide_content=is_wide_content,
            facecam_box=facecam_box,
            letterbox_box=letterbox_box,
            split_crops=split_crops,
            primary_face_box=primary_face_box,
            streamer_zoom_factor=streamer_zoom_factor,
            streamer_occupancy=streamer_occupancy
        )


class YuNetFaceTracker:
    """
    Backward-compatible Face Tracker wrapper.
    Delegates to the multi-modal VisualSaliencyTracker engine.
    """
    def __init__(self, model_path: Path = YUNET_MODEL_PATH, score_threshold: float = 0.50, nms_threshold: float = 0.3):
        self._tracker = VisualSaliencyTracker(
            model_path=model_path,
            face_score_threshold=score_threshold,
            face_nms_threshold=nms_threshold
        )

    def detect_optimal_crop(
        self,
        video_path: str,
        start_time: float,
        end_time: float,
        target_aspect_ratio: float = 9 / 16,
        sample_count: int = 18
    ) -> Tuple[int, int, int, int]:
        analysis = self._tracker.analyze_clip(
            video_path=video_path,
            start_time=start_time,
            end_time=end_time,
            target_aspect_ratio=target_aspect_ratio,
            sample_count=sample_count
        )
        return analysis.static_crop_box


class LayoutCompositor:
    """
    High-Performance Video Compositor with Multi-Modal Tracking,
    Dynamic Pan-and-Scan Framing, and Hardware-Accelerated NVENC Encoding.
    """
    compute_adaptive_streamer_crop = staticmethod(compute_adaptive_streamer_crop)

    def __init__(self, output_width: int = 1080, output_height: int = 1920):
        self.width = output_width
        self.height = output_height
        self.tracker = VisualSaliencyTracker()
        self.face_tracker = YuNetFaceTracker()  # For backward-compatibility

    def build_filter_graph(
        self,
        layout_type: str,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        facecam_box: Optional[Tuple[float, float, float, float]] = None,
        crop_expr: Optional[str] = None,
        letterbox_box: Optional[Tuple[int, int, int, int]] = None,
        split_crops: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
    ) -> str:
        """
        Generates the FFmpeg -filter_complex string for the requested layout.
        Supports static crop boxes, dynamic pan-and-scan camera expressions,
        OpenShorts 50/50 two-speaker split with headroom bias, and streamer facecam insets.
        """
        W, H = self.width, self.height
        norm_type = (layout_type or "").strip().lower()

        if norm_type in ("gaming_facecam", "gaming", "streamer", "stream_reaction", "reaction"):
            # Golden Reference Stream Reaction True 50/50 Split
            # Top 50%: Gameplay/Trailer completely fills the top 50% box with ZERO black voids,
            # dynamically framed away from the streamer's corner webcam to completely avoid duplicate facecams.
            # Bottom 50%: Streamer reaction facecam completely fills the entire bottom 50% box edge-to-edge.
            top_h = int(H * 0.50)
            bot_h = H - top_h
            target_half_aspect = W / float(top_h)  # e.g. 1080 / 960 = 1.125

            if facecam_box:
                fx, fy, fw, fh = facecam_box
                cam_crop = f"crop=iw*{fw:.4f}:ih*{fh:.4f}:iw*{fx:.4f}:ih*{fy:.4f}"
                cam_cx = fx + fw / 2.0
                cam_cy = fy + fh / 2.0
                # Exclude streamer's region from top gameplay panel across ALL cam positions:
                # right-side, left-side, top-center, or bottom-center
                if cam_cx > 0.62:
                    # Streamer is on right side -> frame gameplay on left side
                    top_crop = f"crop=min(iw\\,ih*{target_half_aspect:.4f}):ih:0:0"
                elif cam_cx < 0.38:
                    # Streamer is on left side -> frame gameplay on right side
                    top_crop = f"crop=min(iw\\,ih*{target_half_aspect:.4f}):ih:max(0\\,iw-ih*{target_half_aspect:.4f}):0"
                elif cam_cy < 0.45:
                    # Streamer is top-center -> crop gameplay cleanly below webcam
                    avail_y = min(0.45, fy + fh)
                    rem_h = max(0.55, 1.0 - avail_y)
                    top_crop = (
                        f"crop=min(iw\\,ih*{rem_h:.4f}*{target_half_aspect:.4f}):ih*{rem_h:.4f}:"
                        f"(iw-min(iw\\,ih*{rem_h:.4f}*{target_half_aspect:.4f}))/2:ih*{avail_y:.4f}"
                    )
                else:
                    # Streamer is bottom-center -> crop gameplay cleanly above webcam
                    avail_h = max(0.55, fy)
                    top_crop = (
                        f"crop=min(iw\\,ih*{avail_h:.4f}*{target_half_aspect:.4f}):ih*{avail_h:.4f}:"
                        f"(iw-min(iw\\,ih*{avail_h:.4f}*{target_half_aspect:.4f}))/2:0"
                    )
            else:
                cam_crop = "crop=iw*0.38:ih*0.48:0:ih*0.52"
                top_crop = f"crop=min(iw\\,ih*{target_half_aspect:.4f}):ih:(iw-min(iw\\,ih*{target_half_aspect:.4f}))/2:0"

            return (
                f"[0:v]split=2[content_in][cam_in];"
                f"[content_in]{top_crop},scale={W}:{top_h}:force_original_aspect_ratio=increase,crop={W}:{top_h}[top];"
                f"[cam_in]{cam_crop},scale={W}:{bot_h}:force_original_aspect_ratio=increase,crop={W}:{bot_h}[bot];"
                f"[top][bot]vstack=inputs=2[v_out]"
            )

        elif norm_type in ("podcast_split", "split", "split-screen", "split_stack"):
            # If facecam detected or recommended, route to streamer split stack
            if facecam_box:
                return self.build_filter_graph("gaming_facecam", crop_box=crop_box, facecam_box=facecam_box, crop_expr=crop_expr, letterbox_box=letterbox_box, split_crops=split_crops)

            # Stack top half and bottom half:
            # Top: Left speaker (OpenShorts 0.42 headroom box)
            # Bottom: Right speaker (OpenShorts 0.42 headroom box)
            top_h = H // 2
            bot_h = H - top_h
            if split_crops and len(split_crops) == 2:
                b1, b2 = split_crops
                crop1 = f"crop={b1[2]}:{b1[3]}:{b1[0]}:{b1[1]}"
                crop2 = f"crop={b2[2]}:{b2[3]}:{b2[0]}:{b2[1]}"
            else:
                crop1 = "crop=iw/2:ih:0:0"
                crop2 = "crop=iw/2:ih:iw/2:0"

            return (
                f"[0:v]split=2[v1][v2];"
                f"[v1]{crop1},scale={W}:{top_h}:force_original_aspect_ratio=increase,crop={W}:{top_h}[top];"
                f"[v2]{crop2},scale={W}:{bot_h}:force_original_aspect_ratio=increase,crop={W}:{bot_h}[bot];"
                f"[top][bot]vstack=inputs=2[v_out]"
            )

        elif norm_type in ("fit_blur", "blur", "letterbox"):
            # Original widescreen centered with blurred matching background filling 9:16 canvas
            return (
                f"[0:v]split=2[bg][fg];"
                f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=25:5[bg_blurred];"
                f"[fg]scale={W}:-2:force_original_aspect_ratio=decrease[fg_scaled];"
                f"[bg_blurred][fg_scaled]overlay=(W-w)/2:(H-h)/2[v_out]"
            )

        else:
            # Solo / Dynamic Pan-and-Scan Framing
            if crop_box and len(crop_box) == 4 and crop_box[2] > 0 and crop_box[3] > 0:
                cx, cy, cw, ch = crop_box
                if crop_expr:
                    return (
                        f"[0:v]crop=w={cw}:h={ch}:x='{crop_expr}':y={cy},"
                        f"scale={W}:{H}:force_original_aspect_ratio=increase,"
                        f"crop={W}:{H}[v_out]"
                    )
                else:
                    return (
                        f"[0:v]crop=w={cw}:h={ch}:x={cx}:y={cy},"
                        f"scale={W}:{H}:force_original_aspect_ratio=increase,"
                        f"crop={W}:{H}[v_out]"
                    )
            else:
                return (
                    f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}[v_out]"
                )

    @staticmethod
    def _detect_encoder() -> Tuple[str, list]:
        """Auto-detects GPU hardware acceleration (NVENC) with CPU fallback."""
        try:
            res = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True, timeout=5)
            if "h264_nvenc" in res.stdout:
                return ("h264_nvenc", ["-preset", "p4", "-cq", "21"])
        except Exception:
            pass
        return ("libx264", ["-preset", "veryfast", "-crf", "19"])

    def resolve_layout(self, requested_layout: str, analysis: TrackingAnalysis) -> str:
        """
        Resolves the true 9:16 layout based on user preference AND scene reality.
        Prevents split-cam cropping on full-screen presenter segments when no webcam inset exists.
        """
        norm_layout = (requested_layout or "").strip().lower()

        if norm_layout in ("auto", "default", ""):
            chosen_layout = analysis.recommended_layout
            logger.info(f"Auto-Layout Selected: {chosen_layout} (confidence={analysis.confidence:.2f})")
            return chosen_layout

        if norm_layout in ("split", "split-screen", "split_stack"):
            if analysis.facecam_box or analysis.recommended_layout == "gaming_facecam":
                chosen_layout = "gaming_facecam"
            elif analysis.is_multi_subject:
                chosen_layout = "podcast_split"
            else:
                chosen_layout = analysis.recommended_layout
            logger.info(f"Split-Screen Mapped: {chosen_layout} (facecam={bool(analysis.facecam_box)})")
            return chosen_layout

        if norm_layout in ("gaming_facecam", "gaming", "streamer", "stream_reaction", "reaction"):
            if analysis.facecam_box:
                return "gaming_facecam"
            # No webcam overlay detected in this clip (e.g. streamer switched to full-screen cam)
            fallback_layout = analysis.recommended_layout or "solo"
            logger.info(
                f"No webcam inset detected in clip -> cleanly routing '{requested_layout}' "
                f"to '{fallback_layout}' (faces={analysis.detected_faces})."
            )
            return fallback_layout

        return requested_layout

    def render_cut(
        self,
        input_video: str,
        start: float,
        end: float,
        layout_type: str,
        output_path: str,
        subtitle_ass_path: str = None,
        precomputed_analysis: Optional[TrackingAnalysis] = None
    ) -> str:
        """
        Executes FFmpeg with multi-modal focal tracking, dynamic pan-and-scan framing,
        and ASS kinetic subtitle burn-in.
        """
        duration = end - start

        # Execute Multi-Modal Visual Tracking Analysis (unless already computed upstream)
        analysis = precomputed_analysis or self.tracker.analyze_clip(
            video_path=input_video,
            start_time=start,
            end_time=end,
            target_aspect_ratio=self.width / self.height
        )

        chosen_layout = self.resolve_layout(layout_type, analysis)

        crop_box = analysis.static_crop_box
        crop_expr = analysis.crop_expr
        facecam_box = analysis.facecam_box

        vf_chain = self.build_filter_graph(
            layout_type=chosen_layout,
            crop_box=crop_box,
            facecam_box=facecam_box,
            crop_expr=crop_expr,
            letterbox_box=analysis.letterbox_box,
            split_crops=analysis.split_crops
        )

        if subtitle_ass_path and Path(subtitle_ass_path).exists():
            clean_sub_path = str(Path(subtitle_ass_path).resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "'\\\\''")
            fonts_dir = Path(__file__).resolve().parent.parent.parent / "assets" / "fonts"
            if fonts_dir.exists():
                clean_fonts_dir = str(fonts_dir.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "'\\\\''")
                vf_chain += f";[v_out]ass='{clean_sub_path}':fontsdir='{clean_fonts_dir}'[final_v]"
            else:
                vf_chain += f";[v_out]ass='{clean_sub_path}'[final_v]"
            map_v = "[final_v]"
        else:
            map_v = "[v_out]"

        encoder, encoder_opts = self._detect_encoder()

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}",
            "-t", f"{duration:.3f}",
            "-i", input_video,
            "-filter_complex", vf_chain,
            "-map", map_v,
            "-map", "0:a?",
            "-c:v", encoder,
            *encoder_opts,
            "-c:a", "aac",
            "-b:a", "192k",
            str(output_path)
        ]

        logger.info(
            f"Rendering 9:16 short ({duration:.1f}s) layout={chosen_layout} "
            f"encoder={encoder} dynamic_pan={'yes' if crop_expr else 'no'}..."
        )
        subprocess.run(cmd, check=True)
        return str(output_path)

