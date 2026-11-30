"""Avalia imagens e vídeos rotulados usando métricas do scikit-learn."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
from sklearn.metrics import accuracy_score, classification_report

from pose_analyzer import CATEGORY_LABELS, PostureCategory, PoseAnalyzer


VALID_LABELS = [category.value for category in PostureCategory]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def iter_frames(path: Path, video_stride: int) -> Iterable:
    """Entrega uma imagem ou frames espaçados de um vídeo."""
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Não foi possível abrir a imagem: {path}")
        yield image
        return

    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Formato de mídia não suportado: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Não foi possível abrir o vídeo: {path}")
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % video_stride == 0:
                yield frame
            frame_index += 1
    finally:
        capture.release()


def predict_media(
    analyzer: PoseAnalyzer,
    path: Path,
    min_visibility: float,
    head_threshold: float,
    trunk_threshold: float,
    video_stride: int,
) -> str:
    predictions: list[str] = []
    for frame in iter_frames(path, video_stride):
        result = analyzer.analyze(
            frame,
            min_visibility=min_visibility,
            head_angle_threshold=head_threshold,
            trunk_angle_threshold=trunk_threshold,
        )
        predictions.append(result.category)
    if not predictions:
        return PostureCategory.INCONCLUSIVE.value

    # Uma mídia recebe a categoria mais frequente entre os frames amostrados.
    counts = Counter(predictions)
    return max(VALID_LABELS, key=lambda label: counts[label])


def load_labels(csv_path: Path) -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as label_file:
        reader = csv.DictReader(label_file)
        if not reader.fieldnames or not {"path", "label"}.issubset(reader.fieldnames):
            raise ValueError("O CSV deve conter as colunas 'path' e 'label'.")
        for row_number, row in enumerate(reader, start=2):
            label = (row["label"] or "").strip()
            if label not in VALID_LABELS:
                raise ValueError(
                    f"Rótulo inválido na linha {row_number}: {label!r}. "
                    f"Use: {', '.join(VALID_LABELS)}."
                )
            media_path = Path(row["path"])
            if not media_path.is_absolute():
                media_path = csv_path.parent / media_path
            if not media_path.is_file():
                raise FileNotFoundError(
                    f"Mídia da linha {row_number} não encontrada: {media_path}"
                )
            entries.append((media_path, label))
    if not entries:
        raise ValueError("O CSV não contém mídias para avaliar.")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcula métricas de classificação para mídias rotuladas."
    )
    parser.add_argument("--labels", required=True, type=Path, help="CSV path,label")
    parser.add_argument(
        "--model", type=Path, default=Path("pose_landmarker_lite.task")
    )
    parser.add_argument("--output", type=Path, help="Caminho opcional do relatório JSON")
    parser.add_argument("--min-visibility", type=float, default=0.65)
    parser.add_argument("--head-threshold", type=float, default=20.0)
    parser.add_argument("--trunk-threshold", type=float, default=15.0)
    parser.add_argument(
        "--video-stride",
        type=int,
        default=15,
        help="Analisa 1 frame a cada N frames dos vídeos.",
    )
    parser.add_argument(
        "--side",
        choices=["auto", "left", "right"],
        default="auto",
        help="Lado corporal analisado.",
    )
    args = parser.parse_args()
    if args.video_stride < 1:
        parser.error("--video-stride deve ser pelo menos 1.")

    labeled_media = load_labels(args.labels)
    analyzer = PoseAnalyzer(args.model, side=args.side)
    try:
        actual = [label for _, label in labeled_media]
        predicted = [
            predict_media(
                analyzer,
                path,
                args.min_visibility,
                args.head_threshold,
                args.trunk_threshold,
                args.video_stride,
            )
            for path, _ in labeled_media
        ]
    finally:
        analyzer.close()

    report = classification_report(
        actual,
        predicted,
        labels=VALID_LABELS,
        target_names=[CATEGORY_LABELS[label] for label in VALID_LABELS],
        output_dict=True,
        zero_division=0,
    )
    result = {
        "accuracy": accuracy_score(actual, predicted),
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "per_category": {
            CATEGORY_LABELS[label]: report[CATEGORY_LABELS[label]]
            for label in VALID_LABELS
        },
        "samples": [
            {
                "path": str(path),
                "ground_truth": actual_label,
                "prediction": prediction,
            }
            for (path, actual_label), prediction in zip(labeled_media, predicted)
        ],
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nRelatório salvo em: {args.output}")


if __name__ == "__main__":
    main()
