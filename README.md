# Postura em Foco

MVP educativo para estimativa visual de postura sentada em vista lateral. O projeto
usa MediaPipe Tasks `PoseLandmarker`, OpenCV e Streamlit. Não é uma ferramenta
clínica e não substitui avaliação profissional.

## Requisitos

- Python 3.10 ou superior (recomenda-se Python 3.10–3.12).
- Webcam conectada ao computador que executa o Streamlit para o modo ao vivo.
- Modelo `.task` oficial do MediaPipe Pose Landmarker.

## Instalação e modelo

No PowerShell, na pasta do projeto:

```powershell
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
`mov`, `avi` ou `mkv`). Os resultados são estimativas bidimensionais em vista
lateral. Vídeos processados são exportados em MP4/H.264 e podem ser baixados no
botão exibido abaixo do player.

No modo webcam, clique em **Iniciar webcam**. A captura é feita pelo OpenCV no
computador que executa o Streamlit; por isso, este modo é para execução local e
não usa a permissão de câmera do navegador. Em uma hospedagem remota, a aplicação
acessaria a webcam do servidor, não a do navegador do usuário.

## Fundamentação Científica e Métricas de Avaliação Postural

### Referências utilizadas como base

- Yip, C. H. T., Chiu, T. T. W., & Poon, A. T. K. (2008). “The relationship
  between head posture and severity and disability of patients with neck pain.”
  *Manual Therapy*, 13(2), 148–154.
  [https://doi.org/10.1016/j.math.2006.11.002](https://doi.org/10.1016/j.math.2006.11.002)
- Nejati, P., Lotfian, S., Moezy, A., & Nejati, M. (2015). “The study of
  correlation between forward head posture and neck pain in Iranian office
  workers.” *International Journal of Occupational Medicine and Environmental
  Health*, 28(2), 295–303.
  [https://doi.org/10.13075/ijomeh.1896.00352](https://doi.org/10.13075/ijomeh.1896.00352)
- International Organization for Standardization. (2000). *ISO 11226:2000:
  Ergonomics — Evaluation of static working postures*. Geneva: ISO.
  [Catálogo ISO](https://www.iso.org/standard/25573.html).
- McAtamney, L., & Corlett, E. N. (1993). “RULA: a survey method for the
  investigation of work-related upper limb disorders.” *Applied Ergonomics*,
  24(2), 91–99.
  [https://doi.org/10.1016/0003-6870(93)90080-S](https://doi.org/10.1016/0003-6870(93)90080-S)
- Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., &
  Grundmann, M. (2020). “BlazePose: On-device Real-time Body Pose tracking.”
  *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
  Recognition Workshops* (CVPRW); preprint arXiv:2006.10204.
  [https://arxiv.org/abs/2006.10204](https://arxiv.org/abs/2006.10204).
- Brasil. Ministério do Trabalho e Emprego. *Norma Regulamentadora nº 17
  (NR-17) — Ergonomia*.
  [Página oficial da NR-17](https://www.gov.br/trabalho-e-emprego/pt-br/acesso-a-informacao/participacao-social/conselhos-e-orgaos-colegiados/comissao-tripartite-partitaria-permanente/normas-regulamentadora/normas-regulamentadoras-vigentes/norma-regulamentadora-no-17-nr-17).

Esses trabalhos e normas contextualizam avaliação postural, ergonomia e
estimativa de pose. **Eles não validam diretamente os limites numéricos abaixo
para este algoritmo.** ISO 11226 e RULA têm procedimentos e critérios próprios;
o RULA, em particular, considera mais segmentos e fatores que os três ângulos
usados aqui. Os cortes da tabela são parâmetros experimentais deste MVP, e não
limites clínicos nem uma implementação da ISO/RULA.

### Geometria dos ângulos e classificação

O `PoseLandmarker` fornece landmarks em coordenadas normalizadas da imagem. O
aplicativo os converte para pixels e calcula o desvio absoluto em relação à
vertical da imagem:

```text
ângulo_vertical = graus(atan2(|Δx|, |Δy|))
```

- **Cabeça/pescoço (proxy):** segmento entre a orelha e o ombro.
- **Tronco (proxy):** segmento entre o ombro e o quadril.
- A visibilidade média é a média dos valores de visibilidade dos landmarks
  selecionados da orelha, ombro e quadril.

A classificação geral usa o pior nível observado entre cabeça e tronco:

| Classificação | Ângulo da cabeça/pescoço (proxy) | Ângulo do tronco (proxy) |
|---|---:|---:|
| Alinhamento dentro da referência (boa) | `0°` a `15°` (inclusive) | `0°` a `10°` (inclusive) |
| Inclinação moderada (atenção) | `>15°` a `25°` (inclusive) | `>10°` a `20°` (inclusive) |
| Inclinação acentuada (inadequada) | `>25°` | `>20°` |
| Detecção inconclusiva | Visibilidade média `<0,65` | Visibilidade média `<0,65` |

Uma amostra é **inconclusiva** se não houver pessoa detectada ou se a visibilidade
média for inferior a `0,65`. Caso contrário, qualquer ângulo na faixa acentuada
classifica a amostra como acentuada; na ausência disso, qualquer ângulo moderado
classifica como moderada; só os dois ângulos dentro da faixa boa resultam em
alinhamento dentro da referência. Os limites são constantes fixas em
`pose_analyzer.py` e a mesma regra é usada na webcam, nas mídias enviadas e no
avaliador.

#### Relação com o Ângulo Crânio-Vertebral (CVA)

O CVA convencional é medido entre uma linha horizontal de referência (em geral
passando por C7) e a linha C7–tragus. Geometricamente, **para a mesma linha e no
mesmo plano**, um ângulo de `15°` em relação à vertical seria complementar a
`75°` em relação à horizontal. Assim, a regra sugerida de até `15°` não é uma
conversão matemática de CVA `>50°`; sob a mesma geometria ideal, CVA `>50°`
corresponderia a menos de `40°` da vertical.

O aplicativo não mede o CVA: usa a orelha e o ombro (não o tragus e C7), não
estima C7 e não calibra perspectiva ou escala. Portanto, essa relação serve
apenas para explicar referenciais angulares; não se deve interpretar os valores
do aplicativo como CVA clínico. Além disso, o valor absoluto de `Δx` não
distingue inclinação anterior de posterior. Os limites de `15°/25°` e
`10°/20°` são escolhas educativas e experimentais para este projeto, inspiradas
no contexto da literatura e das avaliações ergonômicas, mas **não são pontos de
corte publicados/validados por Yip et al., Nejati et al., ISO 11226 ou RULA**.

### Avaliação com rótulos manuais

Crie um CSV UTF-8 com as colunas `path,label`. Caminhos relativos são resolvidos
a partir da pasta do CSV. Use estes identificadores:

- `alignment`
- `moderate_tilt`
- `severe_tilt`
- `inconclusive`

Exemplo `rotulos.csv`:

```csv
path,label
imagens/pessoa_alinhada.jpg,alignment
videos/inclinacao_moderada.mp4,moderate_tilt
```

Execute:

```powershell
.\.venv\Scripts\python.exe evaluate.py --labels rotulos.csv --model pose_landmarker_lite.task --output relatorio.json
```

O script imprime acurácia, precisão e revocação (macro e por categoria). Para
vídeos, agrega a categoria mais frequente entre os frames amostrados; por padrão,
analisa um frame a cada 15. O lado pode ser definido por `--side`, e o corte de
visibilidade pode ser ajustado por `--min-visibility` (padrão `0.65`). Os limites
angulares da tabela são fixos para manter as categorias comparáveis.

### Gravação e exportação da webcam para XLSX

1. Inicie a webcam e informe, se desejar, o identificador do participante/sessão.
2. Escolha amostrar a cada `0,5 s` ou `1,0 s` e clique em
   **Iniciar Gravação de Sessão**. A análise continua em tempo real, mas só uma
   amostra por intervalo é armazenada.
3. Clique em **Parar e Salvar XLSX**. A gravação é encerrada e aparece o botão
   **Baixar planilha da sessão (.xlsx)**. Parar a webcam durante uma gravação
   também finaliza e disponibiliza a planilha.

O arquivo em memória contém:

- **`Dados_Brutos`:** `Timestamp` (data/hora local com fuso), `Tempo_Decorrido_s`
  (relógio monotônico desde o início), `Lado_Detectado`, `Visibilidade_Media`,
  `Angulo_Cabeca_Graus`, `Angulo_Tronco_Graus` e `Classificacao_Postura`.
  Amostras inconclusivas mantêm ângulos vazios quando não há landmarks válidos.
- **`Resumo_Sessao`:** identificador, início/fim, total de amostras, amostras
  válidas, duração monitorada, intervalo configurado, média e desvio padrão
  populacional dos ângulos (somente amostras válidas) e percentual estimado do
  tempo em cada categoria.

Os percentuais são estimados pela proporção das amostras de cada categoria sobre
todas as amostras registradas, incluindo as inconclusivas. Como a amostragem é
periódica, essa proporção aproxima o tempo observado em cada classe, mas não é
uma medição contínua nem pondera pausas entre amostras. A duração total, por sua
vez, é medida pelo relógio monotônico entre iniciar e parar a gravação.

## Limitações

A estimativa depende de enquadramento lateral, iluminação, roupa e visibilidade
dos landmarks. O método usa coordenadas 2D e não avalia dor, diagnóstico,
atividade muscular, carga, duração da exposição ou todos os fatores exigidos por
avaliações ergonômicas. Use os resultados somente como feedback educativo e
experimental; não substituem avaliação por profissional qualificado.
