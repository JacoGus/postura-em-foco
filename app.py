"""Interface Streamlit para análise educativa de postura sentada em vista lateral."""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np
import streamlit as st

from pose_analyzer import (
    CATEGORY_LABELS,
    MIN_VISIBILITY_THRESHOLD,
    AnalysisResult,
    PoseAnalyzer,
    SessionRecorder,
)


st.set_page_config(page_title="Postura em Foco", page_icon="🪑", layout="wide")

DEFAULT_MODEL = "pose_landmarker_lite.task"
st.title("Postura em Foco")
st.caption(
    "Ferramenta educativa de análise visual de postura sentada em vista lateral."
)

with st.sidebar:
    st.header("Calibração")
    model_path = st.text_input("Caminho do modelo .task", value=DEFAULT_MODEL)
    side_choice = st.selectbox(
        "Lado analisado", ["Automático", "Esquerdo", "Direito"], index=0
    )
    st.caption(
        "Limites educativos fixos; visibilidade mínima: "
        f"{MIN_VISIBILITY_THRESHOLD:.2f}."
    )

side = {"Automático": "auto", "Esquerdo": "left", "Direito": "right"}[side_choice]


@st.cache_resource
def load_analyzer(path: str, selected_side: str) -> PoseAnalyzer:
    return PoseAnalyzer(path, side=selected_side)


def get_analyzer() -> Optional[PoseAnalyzer]:
    try:
        return load_analyzer(model_path, side)
    except FileNotFoundError as error:
        st.error(str(error))
        st.info("Consulte o README.md para baixar o modelo oficial do MediaPipe.")
        return None


def show_result(result: AnalysisResult) -> None:
    st.subheader(CATEGORY_LABELS[result.category])
    if result.category == "inconclusive":
        st.warning(result.status)
    else:
        st.write(result.status)

    first, second, third = st.columns(3)
    first.metric(
        "Ângulo da cabeça",
        f"{result.head_angle:.1f}°" if result.head_angle is not None else "—",
    )
    second.metric(
        "Ângulo do tronco",
        f"{result.trunk_angle:.1f}°" if result.trunk_angle is not None else "—",
    )
    third.metric(
        "Visibilidade média",
        f"{result.visibility:.2f}" if result.visibility is not None else "—",
    )
    if result.normalized_horizontal_distance is not None:
        st.caption(
            "Distância horizontal orelha–ombro normalizada: "
            f"{result.normalized_horizontal_distance:.3f}"
        )


def analyze(
    analyzer: PoseAnalyzer, frame: np.ndarray
) -> tuple[AnalysisResult, np.ndarray]:
    result = analyzer.analyze(frame)
    return result, analyzer.annotate(frame, result)


def finalize_session() -> None:
    recorder = st.session_state.get("session_recorder")
    if recorder is None:
        return
    recorder.stop()
    st.session_state["recording_xlsx"] = recorder.to_xlsx()
    st.session_state["recording_file_name"] = recorder.file_name
    st.session_state["session_recorder"] = None


@st.fragment(run_every=0.1)
def live_camera_view(capture: cv2.VideoCapture, analyzer: PoseAnalyzer) -> None:
    ok, frame = capture.read()
    if not ok:
        finalize_session()
        capture.release()
        st.session_state["camera_capture"] = None
        st.error("A câmera parou de enviar frames. Inicie-a novamente.")
        return

    result = analyzer.analyze(frame)
    st.session_state["camera_frames_processed"] += 1
    recorder = st.session_state.get("session_recorder")
    if recorder is not None:
        recorder.record_if_due(result)
    annotated = analyzer.annotate(frame, result)
    st.image(annotated, channels="BGR", use_container_width=True)
    st.caption(
        f"Frames capturados e analisados: "
        f"{st.session_state['camera_frames_processed']}"
    )
    if recorder is not None:
        st.caption(
            f"Amostras registradas na sessão: {recorder.sample_count}"
        )
    show_result(result)


source = st.radio(
    "Escolha a entrada",
    ["Webcam ao vivo", "Upload de vídeo/imagem"],
    horizontal=True,
)

if source != "Webcam ao vivo":
    active_capture = st.session_state.get("camera_capture")
    if active_capture is not None:
        finalize_session()
        active_capture.release()
        st.session_state["camera_capture"] = None

if source == "Webcam ao vivo":
    analyzer = get_analyzer()
    if analyzer is not None:
        if "camera_capture" not in st.session_state:
            st.session_state["camera_capture"] = None
            st.session_state["camera_frames_processed"] = 0
        st.session_state.setdefault("session_recorder", None)
        st.session_state.setdefault("recording_xlsx", None)
        st.session_state.setdefault("recording_file_name", None)

        capture = st.session_state["camera_capture"]
        if capture is None:
            if st.button("Iniciar webcam", type="primary"):
                backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
                capture = cv2.VideoCapture(0, backend)
                if not capture.isOpened():
                    capture.release()
                    st.error(
                        "Não foi possível abrir a câmera 0. Feche outros aplicativos "
                        "que estejam usando a webcam ou verifique o índice do dispositivo."
                    )
                else:
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    st.session_state["camera_capture"] = capture
                    st.session_state["camera_frames_processed"] = 0
                    st.rerun()
            st.caption(
                "A webcam é capturada pelo computador que executa o Streamlit. "
                "Para este modo local não é necessária permissão de câmera no navegador."
            )
        else:
            recorder = st.session_state["session_recorder"]
            if recorder is None:
                participant_id = st.text_input(
                    "Identificador da sessão/participante",
                    value="Participante_01",
                )
                sampling_interval = st.selectbox(
                    "Intervalo de amostragem",
                    options=[0.5, 1.0],
                    format_func=lambda value: f"{value:.1f} s",
                )
                if st.button("Iniciar Gravação de Sessão"):
                    st.session_state["recording_xlsx"] = None
                    st.session_state["recording_file_name"] = None
                    st.session_state["session_recorder"] = SessionRecorder(
                        participant_id, sampling_interval
                    )
                    st.rerun()
            else:
                st.success(
                    f"Gravando sessão {recorder.participant_id} "
                    f"a cada {recorder.sampling_interval_s:.1f} s."
                )
                if st.button("Parar e Salvar XLSX"):
                    finalize_session()
                    st.rerun()

            if st.button("Parar webcam"):
                finalize_session()
                capture.release()
                st.session_state["camera_capture"] = None
                st.rerun()
            else:
                live_camera_view(capture, analyzer)
else:
    uploaded = st.file_uploader(
        "Selecione uma imagem ou vídeo",
        type=["jpg", "jpeg", "png", "bmp", "mp4", "mov", "avi", "mkv"],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        analyzer = get_analyzer()
        if analyzer is not None:
            suffix = Path(uploaded.name).suffix.lower()
            if suffix in {".jpg", ".jpeg", ".png", ".bmp"}:
                image_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
                frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
                if frame is None:
                    st.error("Não foi possível abrir a imagem enviada.")
                else:
                    result, annotated = analyze(analyzer, frame)
                    st.image(annotated, channels="BGR", use_container_width=True)
                    show_result(result)
            else:
                temporary_path: Optional[str] = None
                output_path: Optional[str] = None
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=suffix, delete=False
                    ) as temporary:
                        temporary.write(uploaded.getvalue())
                        temporary_path = temporary.name

                    capture = cv2.VideoCapture(temporary_path)
                    if not capture.isOpened():
                        st.error("Não foi possível abrir o vídeo enviado.")
                    else:
                        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps = capture.get(cv2.CAP_PROP_FPS)
                        fps = fps if fps > 0 else 25.0
                        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        output_width = width - width % 2
                        output_height = height - height % 2
                        output = tempfile.NamedTemporaryFile(
                            suffix=".mp4", delete=False
                        )
                        output_path = output.name
                        output.close()
                        try:
                            with av.open(
                                output_path, mode="w", format="mp4"
                            ) as output_container:
                                output_stream = output_container.add_stream(
                                    "libx264",
                                    rate=Fraction(fps).limit_denominator(1001),
                                )
                                output_stream.width = output_width
                                output_stream.height = output_height
                                output_stream.pix_fmt = "yuv420p"
                                output_stream.options = {
                                    "crf": "23",
                                    "preset": "veryfast",
                                }

                                latest_result: Optional[AnalysisResult] = None
                                counts: Counter[str] = Counter()
                                progress = st.progress(0.0)
                                processed = 0
                                while True:
                                    ok, frame = capture.read()
                                    if not ok:
                                        break
                                    latest_result, annotated = analyze(analyzer, frame)
                                    counts[latest_result.category] += 1
                                    video_frame = av.VideoFrame.from_ndarray(
                                        annotated[:output_height, :output_width],
                                        format="bgr24",
                                    )
                                    for packet in output_stream.encode(video_frame):
                                        output_container.mux(packet)
                                    processed += 1
                                    if frame_count > 0:
                                        progress.progress(
                                            min(processed / frame_count, 1.0)
                                        )
                                for packet in output_stream.encode():
                                    output_container.mux(packet)
                        finally:
                            capture.release()

                        if processed == 0:
                            st.error("O vídeo não contém frames legíveis.")
                        else:
                            video_bytes = Path(output_path).read_bytes()
                            st.video(video_bytes, format="video/mp4")
                            st.download_button(
                                "Baixar vídeo anotado",
                                data=video_bytes,
                                file_name="postura_em_foco_anotado.mp4",
                                mime="video/mp4",
                            )
                            st.subheader("Resumo do vídeo")
                            st.write(f"Frames analisados: {processed}")
                            st.write(
                                {
                                    CATEGORY_LABELS[key]: value
                                    for key, value in counts.items()
                                }
                            )
                            if latest_result is not None:
                                show_result(latest_result)
                finally:
                    for temporary_file in (temporary_path, output_path):
                        if temporary_file and os.path.exists(temporary_file):
                            os.unlink(temporary_file)

if st.session_state.get("recording_xlsx") is not None:
    st.download_button(
        "Baixar planilha da sessão (.xlsx)",
        data=st.session_state["recording_xlsx"],
        file_name=st.session_state["recording_file_name"],
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

st.divider()
st.info(
    "Aviso educativo: as métricas e categorias são referências visuais "
    "experimentais. Este sistema não realiza diagnóstico médico e não substitui "
    "avaliação de um profissional de saúde."
)
