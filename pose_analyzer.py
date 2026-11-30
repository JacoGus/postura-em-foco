"""Análise educativa de postura lateral usando o Pose Landmarker do MediaPipe."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PostureCategory(str, Enum):
    """Categorias visuais estáveis para a interface e para avaliação."""

    ALIGNED = "alignment"
    HEAD_TILT = "head_tilt"
    TRUNK_TILT = "trunk_tilt"
    INCONCLUSIVE = "inconclusive"


CATEGORY_LABELS = {
    PostureCategory.ALIGNED.value: "Alinhamento dentro da referência",
    PostureCategory.HEAD_TILT.value: "Inclinação aparente da cabeça",
    PostureCategory.TRUNK_TILT.value: "Inclinação aparente do tronco",
    PostureCategory.INCONCLUSIVE.value: "Detecção inconclusiva",
}

CATEGORY_COLORS = {
    PostureCategory.ALIGNED.value: (50, 180, 50),
    PostureCategory.HEAD_TILT.value: (0, 165, 255),
    PostureCategory.TRUNK_TILT.value: (40, 40, 220),
    PostureCategory.INCONCLUSIVE.value: (150, 150, 150),
}

LOW_VISIBILITY_MESSAGE = (
    "Detecção Inconclusiva (ajuste a iluminação, roupa ou enquadramento)"
)


@dataclass(frozen=True)
class AnalysisResult:
    """Métricas de uma imagem e resultado da classificação educativa."""

    category: str
    status: str
    side: Optional[str] = None
    visibility: Optional[float] = None
    head_angle: Optional[float] = None
    trunk_angle: Optional[float] = None
    normalized_horizontal_distance: Optional[float] = None
    ear: Optional[tuple[int, int]] = None
    shoulder: Optional[tuple[int, int]] = None
    hip: Optional[tuple[int, int]] = None


class PoseAnalyzer:
    """Encapsula detecção, classificação e anotações de pose para vista lateral."""

    _LANDMARKS = {
        "left": {"ear": 7, "shoulder": 11, "hip": 23},
        "right": {"ear": 8, "shoulder": 12, "hip": 24},
    }

    def __init__(
        self,
        model_path: str | Path,
        side: str = "auto",
        min_pose_detection_confidence: float = 0.5,
    ) -> None:
        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(
                f"Modelo Pose Landmarker não encontrado: {model_file}. "
                "Baixe o arquivo .task conforme as instruções do README.md."
            )
        if side not in {"auto", "left", "right"}:
            raise ValueError("side deve ser 'auto', 'left' ou 'right'.")

        self.side = side
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_pose_detection_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def close(self) -> None:
        """Libera os recursos nativos do modelo."""
        self._landmarker.close()

    @staticmethod
    def _visibility(landmark: object) -> float:
        value = getattr(landmark, "visibility", None)
        return float(value) if value is not None else 0.0

    def _select_side(self, landmarks: list[object]) -> tuple[str, float]:
        scores: dict[str, float] = {}
        for side, indices in self._LANDMARKS.items():
            scores[side] = float(
                np.mean(
                    [
                        self._visibility(landmarks[indices[name]])
                        for name in ("ear", "shoulder", "hip")
                    ]
                )
            )
        if self.side == "auto":
            selected = max(scores, key=scores.get)
        else:
            selected = self.side
        return selected, scores[selected]

    @staticmethod
    def _vertical_angle(
        first: tuple[int, int], second: tuple[int, int]
    ) -> float:
        dx = second[0] - first[0]
        dy = second[1] - first[1]
        return float(np.degrees(np.arctan2(abs(dx), abs(dy))))

    def analyze(
        self,
        frame: np.ndarray,
        min_visibility: float = 0.65,
        head_angle_threshold: float = 20.0,
        trunk_angle_threshold: float = 15.0,
    ) -> AnalysisResult:
        """Detecta pontos e classifica um frame BGR de acordo com limiares configuráveis."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("O frame precisa ser uma imagem BGR válida com 3 canais.")

        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection = self._landmarker.detect(image)
        if not detection.pose_landmarks:
            return AnalysisResult(
                category=PostureCategory.INCONCLUSIVE.value,
                status="Detecção inconclusiva (pessoa não detectada)",
            )

        landmarks = detection.pose_landmarks[0]
        side, visibility = self._select_side(landmarks)
        if visibility < min_visibility:
            return AnalysisResult(
                category=PostureCategory.INCONCLUSIVE.value,
                status=LOW_VISIBILITY_MESSAGE,
                side=side,
                visibility=visibility,
            )

        indices = self._LANDMARKS[side]

        def point(name: str) -> tuple[int, int]:
            landmark = landmarks[indices[name]]
            return (
                int(round(float(landmark.x) * width)),
                int(round(float(landmark.y) * height)),
            )

        ear, shoulder, hip = point("ear"), point("shoulder"), point("hip")
        head_angle = self._vertical_angle(ear, shoulder)
        trunk_angle = self._vertical_angle(shoulder, hip)
        torso_length = float(np.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]))
        normalized_distance = (
            abs(ear[0] - shoulder[0]) / torso_length if torso_length > 0 else 0.0
        )

        if trunk_angle > trunk_angle_threshold:
            category = PostureCategory.TRUNK_TILT.value
        elif head_angle > head_angle_threshold:
            category = PostureCategory.HEAD_TILT.value
        else:
            category = PostureCategory.ALIGNED.value

        return AnalysisResult(
            category=category,
            status=CATEGORY_LABELS[category],
            side=side,
            visibility=visibility,
            head_angle=head_angle,
            trunk_angle=trunk_angle,
            normalized_horizontal_distance=normalized_distance,
            ear=ear,
            shoulder=shoulder,
            hip=hip,
        )

    @staticmethod
    def annotate(frame: np.ndarray, result: AnalysisResult) -> np.ndarray:
        """Desenha somente os pontos principais, segmentos, referências e métricas."""
        annotated = frame.copy()
        color = CATEGORY_COLORS[result.category]
        height = annotated.shape[0]

        for x in (
            result.shoulder[0] if result.shoulder else None,
            result.hip[0] if result.hip else None,
        ):
            if x is not None:
                PoseAnalyzer._draw_dotted_line(
                    annotated, (x, 0), (x, height - 1), (200, 200, 200)
                )

        if result.ear and result.shoulder and result.hip:
            cv2.line(annotated, result.ear, result.shoulder, color, 3)
            cv2.line(annotated, result.shoulder, result.hip, color, 3)
            for name, point in (
                ("Orelha", result.ear),
                ("Ombro", result.shoulder),
                ("Quadril", result.hip),
            ):
                cv2.circle(annotated, point, 7, color, -1)
                cv2.putText(
                    annotated,
                    name,
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        lines = [result.status]
        if result.head_angle is not None and result.trunk_angle is not None:
            lines.extend(
                [
                    f"Cabeca: {result.head_angle:.1f} graus",
                    f"Tronco: {result.trunk_angle:.1f} graus",
                ]
            )
        if result.visibility is not None:
            lines.append(f"Visibilidade: {result.visibility:.2f}")

        for index, text in enumerate(lines):
            y = 28 + index * 27
            cv2.putText(
                annotated,
                text,
                (12, min(y, height - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def _draw_dotted_line(
        frame: np.ndarray,
        start: tuple[int, int],
        end: tuple[int, int],
        color: tuple[int, int, int],
        dash_length: int = 10,
        gap_length: int = 7,
    ) -> None:
        """Desenha uma linha pontilhada sem incluir landmarks adicionais."""
        delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        length = float(np.linalg.norm(delta))
        if length == 0:
            return
        direction = delta / length
        position = 0.0
        while position < length:
            segment_end = min(position + dash_length, length)
            first = tuple(np.round(np.asarray(start) + direction * position).astype(int))
            second = tuple(
                np.round(np.asarray(start) + direction * segment_end).astype(int)
            )
            cv2.line(frame, first, second, color, 1, cv2.LINE_AA)
            position += dash_length + gap_length
