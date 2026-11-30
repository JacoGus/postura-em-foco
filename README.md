# Postura em Foco

MVP educativo para estimativa visual de postura sentada em vista lateral. O projeto
usa o MediaPipe Tasks `PoseLandmarker`, OpenCV e Streamlit. Não é uma ferramenta
clínica e não substitui avaliação profissional.

## Requisitos

- Python 3.10 ou superior (recomenda-se Python 3.10–3.12).
- Webcam conectada ao computador que executa o Streamlit para o modo ao vivo.
- Modelo `.task` oficial do MediaPipe Pose Landmarker.

## Instalação e modelo

No PowerShell, na pasta do projeto:

```powershell
# Use Python 3.10+; se py -3.10 não estiver instalado, use `py -m venv .venv`.
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" `
  -OutFile "pose_landmarker_lite.task"
```

O `pyarrow` está fixado em `19.0.1` para ser compatível com o `numpy==1.26.4`
usado pelo projeto. Instalar uma versão mais recente isoladamente pode deixar o
PyArrow instalado, mas impossível de importar nesse ambiente.

Para baixar o modelo `full` no lugar do `lite`, use:

```powershell
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" `
  -OutFile "pose_landmarker_full.task"
```

Informe o caminho do arquivo no campo **Caminho do modelo .task** na barra
lateral.

## Executar a interface

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Selecione webcam ou envie uma imagem/vídeo (`jpg`, `jpeg`, `png`, `bmp`, `mp4`,
`mov`, `avi` ou `mkv`). Os ângulos são valores experimentais em relação ao eixo
vertical; ajuste os limiares e a visibilidade na barra lateral.

No modo webcam, clique em **Iniciar webcam**. A captura é feita pelo OpenCV no
computador que executa o Streamlit; por isso, este modo é para execução local e
não usa a permissão de câmera do navegador. Feche outros aplicativos que possam
estar usando a câmera. Em uma hospedagem remota, esse modo acessaria a webcam do
servidor, não a do navegador do usuário.
Vídeos processados são exportados em MP4/H.264 para compatibilidade com os
navegadores e também podem ser baixados pelo botão exibido abaixo do player.

## Avaliação com rótulos manuais

Crie um CSV UTF-8 com as colunas `path,label`. Caminhos relativos são resolvidos
a partir da pasta do CSV. Use estes identificadores de categoria:

- `alignment`
- `head_tilt`
- `trunk_tilt`
- `inconclusive`

Exemplo `rotulos.csv`:

```csv
path,label
imagens/pessoa_alinhada.jpg,alignment
videos/cabeca_projetada.mp4,head_tilt
```

Execute:

```powershell
.\.venv\Scripts\python.exe evaluate.py --labels rotulos.csv --model pose_landmarker_lite.task --output relatorio.json
```

O script imprime acurácia, precisão e revocação (macro e por categoria). Para
vídeos, agrega a categoria mais frequente entre os frames amostrados; por padrão,
analisa um frame a cada 15. Ajuste essa frequência com `--video-stride`. Os
limiares e o lado também podem ser definidos por `--min-visibility`,
`--head-threshold`, `--trunk-threshold` e `--side`.

## Limitações

A estimativa depende de enquadramento lateral, iluminação, roupa e visibilidade
dos landmarks. Os limiares são parâmetros experimentais para calibração do
projeto; resultados e cores são apenas feedback educativo, não diagnóstico.
