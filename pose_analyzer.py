"""Análise educativa de postura lateral usando o Pose Landmarker do MediaPipe."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from io import BytesIO
from math import isfinite
from pathlib import Path
import re
from statistics import mean, pstdev
from time import monotonic
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.worksheet import Worksheet
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PostureCategory(str, Enum):
    """Níveis educativos de classificação postural."""

    ALIGNED = "alignment"
    MODERATE_TILT = "moderate_tilt"
    SEVERE_TILT = "severe_tilt"
    INCONCLUSIVE = "inconclusive"


MIN_VISIBILITY_THRESHOLD = 0.65
HEAD_GOOD_MAX_DEGREES = 15.0
HEAD_MODERATE_MAX_DEGREES = 25.0
TRUNK_GOOD_MAX_DEGREES = 10.0
TRUNK_MODERATE_MAX_DEGREES = 20.0

CATEGORY_LABELS = {
    PostureCategory.ALIGNED.value: "Alinhamento dentro da referência",
    PostureCategory.MODERATE_TILT.value: "Inclinação moderada",
    PostureCategory.SEVERE_TILT.value: "Inclinação acentuada",
    PostureCategory.INCONCLUSIVE.value: "Detecção inconclusiva",
}

CATEGORY_COLORS = {
    PostureCategory.ALIGNED.value: (50, 180, 50),
    PostureCategory.MODERATE_TILT.value: (0, 165, 255),
    PostureCategory.SEVERE_TILT.value: (40, 40, 220),
    PostureCategory.INCONCLUSIVE.value: (150, 150, 150),
}

LOW_VISIBILITY_MESSAGE = (
    "Detecção Inconclusiva (ajuste a iluminação, roupa ou enquadramento)"
)


def classify_posture(
    head_angle: Optional[float],
    trunk_angle: Optional[float],
    visibility: Optional[float],
    min_visibility: float = MIN_VISIBILITY_THRESHOLD,
) -> str:
    """Classifica pelos limites publicados neste MVP, considerando o pior ângulo."""
    if (
        visibility is None
        or visibility < min_visibility
        or head_angle is None
        or trunk_angle is None
    ):
        return PostureCategory.INCONCLUSIVE.value
    if (
        head_angle > HEAD_MODERATE_MAX_DEGREES
        or trunk_angle > TRUNK_MODERATE_MAX_DEGREES
    ):
        return PostureCategory.SEVERE_TILT.value
    if (
        head_angle > HEAD_GOOD_MAX_DEGREES
        or trunk_angle > TRUNK_GOOD_MAX_DEGREES
    ):
        return PostureCategory.MODERATE_TILT.value
    return PostureCategory.ALIGNED.value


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


class SessionRecorder:
    """Armazena amostras espaçadas e gera uma planilha XLSX da sessão."""

    def __init__(self, participant_id: str, sampling_interval_s: float) -> None:
        if sampling_interval_s <= 0:
            raise ValueError("O intervalo de amostragem deve ser maior que zero.")
        participant_id = participant_id.strip() or "Participante sem identificação"
        if participant_id.startswith(("=", "+", "-", "@")):
            participant_id = f"'{participant_id}"
        self.participant_id = participant_id
        self.sampling_interval_s = float(sampling_interval_s)
        self.started_at = datetime.now().astimezone()
        self._started_monotonic = monotonic()
        self._last_sample_monotonic: Optional[float] = None
        self._stopped_monotonic: Optional[float] = None
        self.stopped_at: Optional[datetime] = None
        self.records: list[dict[str, object]] = []

    @property
    def is_recording(self) -> bool:
        return self._stopped_monotonic is None

    @property
    def sample_count(self) -> int:
        return len(self.records)

    @property
    def file_name(self) -> str:
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", self.participant_id).strip("_")
        return (
            f"postura_em_foco_{safe_id or 'sessao'}_"
            f"{self.started_at.strftime('%Y%m%d_%H%M%S')}.xlsx"
        )

    def record_if_due(self, result: AnalysisResult) -> bool:
        """Registra no máximo uma amostra por intervalo configurado."""
        if not self.is_recording:
            return False

        now = monotonic()
        if (
            self._last_sample_monotonic is not None
            and now - self._last_sample_monotonic < self.sampling_interval_s
        ):
            return False

        self.records.append(
            {
                "Timestamp": datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                ),
                "Tempo_Decorrido_s": round(now - self._started_monotonic, 3),
                "Lado_Detectado": result.side or "",
                "Visibilidade_Media": result.visibility,
                "Angulo_Cabeca_Graus": result.head_angle,
                "Angulo_Tronco_Graus": result.trunk_angle,
                "Classificacao_Postura": CATEGORY_LABELS[result.category],
                "_categoria": result.category,
            }
        )
        self._last_sample_monotonic = now
        return True

    def stop(self) -> None:
        if self.is_recording:
            self._stopped_monotonic = monotonic()
            self.stopped_at = datetime.now().astimezone()

    def to_xlsx(self) -> bytes:
        if self.is_recording or self._stopped_monotonic is None:
            raise RuntimeError("Encerre a gravação antes de gerar o arquivo XLSX.")

        workbook = Workbook()
        raw_sheet = workbook.active
        raw_sheet.title = "Dados_Brutos"
        headers = [
            "Timestamp",
            "Tempo_Decorrido_s",
            "Lado_Detectado",
            "Visibilidade_Media",
            "Angulo_Cabeca_Graus",
            "Angulo_Tronco_Graus",
            "Classificacao_Postura",
        ]
        raw_sheet.append(headers)
        for record in self.records:
            raw_sheet.append([record[header] for header in headers])
        self._format_sheet(raw_sheet, header_row=1)
        raw_sheet.auto_filter.ref = raw_sheet.dimensions

        valid_angles: list[tuple[float, float]] = []
        for record in self.records:
            head_angle = self._finite_float(record["Angulo_Cabeca_Graus"])
            trunk_angle = self._finite_float(record["Angulo_Tronco_Graus"])
            if (
                record["_categoria"] != PostureCategory.INCONCLUSIVE.value
                and head_angle is not None
                and trunk_angle is not None
            ):
                valid_angles.append((head_angle, trunk_angle))
        head_values = [head for head, _ in valid_angles]
        trunk_values = [trunk for _, trunk in valid_angles]
        total_samples = len(self.records)
        elapsed_s = max(0.0, self._stopped_monotonic - self._started_monotonic)

        summary_sheet = workbook.create_sheet("Resumo_Sessao")
        summary_sheet.append(["Métrica", "Valor"])
        summary_rows: list[tuple[str, object]] = [
            ("Identificador da sessão", self.participant_id),
            ("Início da sessão", self.started_at.isoformat(timespec="seconds")),
            (
                "Fim da sessão",
                self.stopped_at.isoformat(timespec="seconds")
                if self.stopped_at
                else "",
            ),
            ("Total de amostras", total_samples),
            ("Total de amostras válidas", len(valid_angles)),
            ("Tempo total monitorado (s)", round(elapsed_s, 3)),
            ("Intervalo nominal de amostragem (s)", self.sampling_interval_s),
            (
                "Média do ângulo da cabeça (graus)",
                mean(head_values) if head_values else None,
            ),
            (
                "Desvio padrão populacional do ângulo da cabeça (graus)",
                pstdev(head_values) if head_values else None,
            ),
            (
                "Média do ângulo do tronco (graus)",
                mean(trunk_values) if trunk_values else None,
            ),
            (
                "Desvio padrão populacional do ângulo do tronco (graus)",
                pstdev(trunk_values) if trunk_values else None,
            ),
        ]
        for category in PostureCategory:
            category_count = sum(
                record["_categoria"] == category.value for record in self.records
            )
            summary_rows.append(
                (
                    f"Percentual estimado do tempo - {CATEGORY_LABELS[category.value]}",
                    category_count / total_samples if total_samples else 0,
                )
            )
        for row in summary_rows:
            summary_sheet.append(row)
        self._format_sheet(summary_sheet, header_row=1)
        summary_sheet.column_dimensions["A"].width = 62
        summary_sheet.column_dimensions["B"].width = 34
        for row in range(2, summary_sheet.max_row + 1):
            if str(summary_sheet.cell(row, 1).value).startswith(
                "Percentual estimado do tempo"
            ):
                summary_sheet.cell(row, 2).number_format = "0.0%"
            elif "(s)" in str(summary_sheet.cell(row, 1).value):
                summary_sheet.cell(row, 2).number_format = "0.000"
            elif "graus)" in str(summary_sheet.cell(row, 1).value):
                summary_sheet.cell(row, 2).number_format = "0.00"

        output = BytesIO()
        workbook.save(output)
        return output.getvalue()

    @staticmethod
    def _format_sheet(sheet: Worksheet, header_row: int) -> None:
        sheet.freeze_panes = f"A{header_row + 1}"
        for cell in sheet[header_row]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="305496")
        for column_cells in sheet.columns:
            column_letter = column_cells[0].column_letter
            if sheet.title == "Dados_Brutos":
                sheet.column_dimensions[column_letter].width = min(
                    max(max(len(str(cell.value or "")) for cell in column_cells) + 2, 16),
                    36,
                )

    @staticmethod
    def _finite_float(value: object) -> Optional[float]:
        if isinstance(value, (int, float)) and isfinite(float(value)):
            return float(value)
        return None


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
        min_visibility: float = MIN_VISIBILITY_THRESHOLD,
    ) -> AnalysisResult:
        """Detecta landmarks e classifica um frame BGR com limites educativos fixos."""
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

        category = classify_posture(head_angle, trunk_angle, visibility, min_visibility)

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
