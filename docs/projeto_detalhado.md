# Projeto detalhado (README da E1 a E3)

Versão completa do README antes da revisão da E4, mantida como registro do planejamento, da coleta e dos resultados da E2 e E3. O [README](../README.md) atual resume o projeto final. Os links foram ajustados para a pasta docs/.

No Windows, execute `powershell -ExecutionPolicy Bypass -File .\iniciar-app.ps1` na raiz do projeto para abrir o aplicativo com o modelo retreinado de 05/12/2026. O script usa a instalação local do Streamlit quando disponível. Os comandos do treino e os resultados estão no [registro de experimentos](experiments.md#retreino-de-05122026).

Inspeção automatizada de embalagens com MobileNetV2 e PyTorch, para a fábrica de bolachas Produtos Adrião.

Projeto de Tópicos Avançados em IA, 2026.2, Prof. Marcondes Ricarte.

Autores: Vitória Jamile e Eraldo Barros.

## Status do projeto

Entrega atual: **E4, apresentação e entrega final**. O modelo da E4 é a MobileNetV2 com ajuste fino retreinada em 05/12/2026; os resultados estão na seção 13 e as decisões D1 a D8 em [`docs/decisions.md`](decisions.md). O [relatório da E3](report_e3.md) reúne o protocolo de avaliação e o roteiro com o operador.

| Entrega | Conteúdo | Data | Situação |
|---|---|---|---|
| E1 | Definição do projeto | 17/11/2026 | Em revisão |
| E2 | Dados e primeira adaptação | 22/11/2026 | Integrada ao `main` (PR #1) |
| E3 | Aplicação e resultados experimentais | 29/11/2026 | Integrada ao `main` (PR #4). Validação com operador pendente. |
| E4 | Apresentação e entrega final | 07/12/2026 | Em preparação |

## 1. Problema e contexto

O problema foi identificado a partir de um relato de um dos proprietários da Produtos Adrião, fábrica de bolachas que constitui o contexto de aplicação deste projeto. Segundo o proprietário, o processo de embalagem é realizado manualmente. Durante essa etapa, algumas embalagens podem apresentar falhas e, quando não são percebidas, acabam sendo encaixotadas e enviadas aos compradores.

Quando o comprador recebe um produto com a embalagem defeituosa, o item danificado precisa ser descartado e um novo produto é enviado para reposição. Essa ocorrência gera desperdício de mercadoria e de insumos, retrabalho, atrasos na logística e prejuízos diretos ao desempenho operacional da empresa. O relato aponta, portanto, uma oportunidade de realizar uma inspeção visual antes do encaixotamento, para identificar possíveis falhas antes do envio.

**Cliente e contexto de aplicação:** Produtos Adrião, fábrica de bolachas. **Beneficiários:** operadores responsáveis pela embalagem e inspeção, supervisores de qualidade e profissionais envolvidos no armazenamento e na expedição.

**Evidência inicial:** relato de um dos proprietários sobre o processo manual, a ocorrência de embalagens com falhas que seguem para os compradores e a necessidade de descarte do produto avariado com posterior envio de reposição. Essa evidência é inicial e qualitativa; não representa, por si só, uma medição da frequência de defeitos ou dos custos gerados.

**Registro do processo informado em 30/11/2026**

| Pergunta | Resposta |
|---|---|
| Defeitos de embalagem | Seladora com aquecimento insuficiente ou que derrete a embalagem. A Praieira concentra mais falhas no relato. |
| Saída e perdas diárias | Cerca de 3.000–4.000 pacotes e 150–200 perdas por dia. |
| Custo para refazer apenas a embalagem | R$ 0,34 para Praieira e R$ 0,17 para as demais. |
| Reposições mensais e valor unitário | 240–550 reposições. R$ 5,50 para Praieira e R$ 4,00 para as demais, informados pelo grupo como custo unitário de reposição e também como preço do produto. |
| Autorização escrita para uso e compartilhamento das imagens | Pendente de registro. |

**Proposta:** inserir uma etapa de inspeção fotográfica antes do encaixotamento. No protótipo, o operador fotografa ou envia uma imagem. A classificação binária usa **APROVADA** e **RECUSADA**. Perto do limiar, a interface exibe **REVISAR** para conferência manual. A decisão final cabe ao operador.

**Limite da proposta:** o projeto implementa um protótipo de análise de fotografias e não contempla integração automática à linha de produção, acionamento de equipamentos ou inspeção em tempo real.

## 2. Objetivo e escopo

**Objetivo geral:** classificar fotografias de embalagens como íntegras ou danificadas usando a MobileNetV2, adaptada por transferência de aprendizado (*Transfer Learning*) e ajuste fino (*Fine-Tuning*).

**Fluxo previsto:** (1) a embalagem é produzida e fechada manualmente; (2) antes de ser encaixotada, entra na etapa **EM INSPEÇÃO** e é fotografada; (3) o usuário fotografa a embalagem direto do celular na aplicação Streamlit (`st.camera_input`) ou envia uma fotografia; (4) a MobileNetV2 apresenta a classe prevista (**APROVADA** ou **RECUSADA**) e a confiança estimada pelo modelo (saída do *softmax*, não necessariamente calibrada); (5) o operador avalia a indicação e decide se a embalagem pode seguir para o encaixotamento ou se deve ser separada para verificação. No protótipo, não há integração com equipamentos da fábrica.

**Funcionalidades previstas:** captura ou envio de uma fotografia, visualização da imagem e apresentação da classe prevista e da confiança estimada. Quando a confiança ficar perto do limiar de decisão, a interface mostra **"REVISAR"**. O modelo continua binário; muda só a apresentação. No teste de uso da E3, o tempo por pacote é cronometrado.

**Classes de saída do modelo:** a classificação é binária. A expressão **EM INSPEÇÃO** representa apenas uma etapa temporária do fluxo operacional, antes da análise; ela não é uma terceira classe do modelo. O aviso "REVISAR" também não é uma classe: é uma regra de apresentação sobre a confiança.

| Classe | Significado | Identificador no código |
|---|---|---|
| APROVADA | Embalagem íntegra | `aprovada` |
| RECUSADA | Embalagem danificada (classe positiva) | `recusada` |

O catálogo de imagens também aceita `revisar` para amostras pendentes de conferência manual. Essas amostras ficam fora da divisão usada para treinar e avaliar o modelo binário.

**Fora do escopo:** identificar o tipo de defeito, localizar o dano na imagem como produto final (o Grad-CAM é usado apenas como diagnóstico do modelo), detectar múltiplos defeitos, integrar com linhas de produção e inspecionar em tempo real com câmeras industriais.

## 3. Artigo base

SHAHIN, M.; CHEN, F. F.; BOUZARY, H.; HOSSEINZADEH, A. Deploying Convolutional Neural Network to Reduce Waste in Production System. *Manufacturing Letters*, v. 35, p. 1187–1195, 2023. DOI: [10.1016/j.mfglet.2023.08.127](https://doi.org/10.1016/j.mfglet.2023.08.127).

**O que o artigo faz.** Treina um YOLOv7, que é um detector de objetos, para identificar embalagens danificadas e reduzir desperdício. Usa o conjunto público [Industrial Quality Control of Packages](https://www.kaggle.com/datasets/christianvorhemus/industrial-quality-control-of-packages), do Kaggle, com 400 imagens geradas no Blender (vistas de topo e lateral de 200 embalagens), anotadas com LabelMe, divididas 80/20 entre treinamento e teste, em 640 × 640, por 100 épocas no Google Colab. A Tabela 3 reporta precisão de 75%, recall de 69%, F1-score de 70% e acurácia de 67%. Esses números parecem ser médias entre as duas classes: a Tabela 1 indica recall de 94% para embalagens danificadas e 44% para íntegras. Como a Tabela 1 também tem valores que não fecham entre si (por exemplo, TN = 68 na classe "intact"), citamos só a Tabela 3 e não comparamos numericamente com ela.

**O que aproveitamos.** O problema e o contexto de redução de desperdício, e a ideia de usar redes convolucionais para separar embalagens íntegras de danificadas.

**O que fazemos diferente, e por quê.**

- Os autores concluem que são necessários conjuntos de dados reais e maiores. Por isso construímos uma base própria de fotografias reais.
- O artigo não diz se as duas vistas de uma mesma embalagem ficaram no mesmo conjunto na divisão 80/20. Por isso nossa divisão é agrupada por embalagem física.
- Em vez de detecção com YOLOv7 em imagens sintéticas, fazemos classificação binária com MobileNetV2 em fotografias reais. É uma escolha metodológica nossa, e os resultados não serão comparados numericamente com os do artigo.
- Como ponte com o artigo, a MobileNetV2 também será executada no *Industrial Quality Control of Packages* (Kaggle). Isso reforça a correspondência de problema, sem comparar números diretamente.

## 4. Modelo

**Arquitetura:** MobileNetV2 (SANDLER et al., 2018), uma rede convolucional eficiente com blocos residuais invertidos e convoluções separáveis em profundidade. Ela é leve e funciona bem com bases pequenas quando partimos de pesos pré-treinados.

**Pesos pré-treinados:** implementação do torchvision com `MobileNet_V2_Weights.IMAGENET1K_V2`, indicados de forma explícita e não por `DEFAULT`, que pode mudar entre versões da biblioteca. Os pesos são disponibilizados pelo torchvision e foram pré-treinados para a tarefa original de classificação de imagens do ImageNet-1K (1.000 classes). A documentação da implementação e dos pesos está em [MobileNetV2 — torchvision](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html). A licença da implementação do torchvision é BSD-3-Clause; a licença e as condições de uso dos pesos e do conjunto ImageNet deverão ser verificadas e registradas antes da distribuição dos artefatos. A última camada, `Linear(1280, 1000)`, é trocada por `Linear(1280, 2)`, mantendo o dropout existente. As versões de PyTorch e torchvision são fixadas no `requirements.txt`.

**Relação com o artigo e correspondência metodológica:** o artigo e este projeto usam redes convolucionais para separar embalagens íntegras de danificadas a partir de imagens. O artigo resolve a tarefa como detecção (YOLOv7, com caixas delimitadoras). Aqui mantemos só a decisão íntegra ou danificada por imagem, que é o que o operador precisa na etapa de inspeção, com um modelo mais leve, adequado a uma base pequena e a recursos computacionais limitados.

**Experimentos planejados**, com a mesma divisão de dados e as mesmas métricas:

1. **Transfer Learning:** extrator congelado (camadas de normalização em modo de avaliação) e treinamento apenas do novo classificador.
2. **Fine-Tuning parcial:** blocos finais descongelados, a partir de `features[14]` como configuração inicial, treinados com o classificador e com taxa de aprendizado menor. O ponto de corte pode ser ajustado na validação.

O objetivo é saber se ajustar parte das camadas pré-treinadas traz ganho sobre treinar só o classificador. Como a base é pequena, diferenças pequenas serão interpretadas com cautela.

**Comparações adicionais (E3):**

- **Modelo principal:** MobileNetV2, que é o compromisso do projeto.
- **Comparação com detecção de anomalias:** `PatchCore` (Anomalib), que treina apenas com embalagens boas, o que ajuda quando faltam exemplos defeituosos, e gera um mapa de calor do dano. `EfficientAD` é uma alternativa.
- **Baselines sem treino, mais fortes que a classe majoritária:** `WinCLIP` (*zero-shot* e *few-shot*) e `AnomalyDINO` (*few-shot* com `DINOv2`), também do Anomalib.
- **Dados externos:** a categoria `food_package` do **GoodsAD** (pacotes de alimentos de supermercado) serve como teste externo ou etapa intermediária de ajuste antes das fotos próprias; `food_box` serve para embalagens de papel. Datasets de caixas danificadas do Roboflow (como *Damaged Package Detection*) podem servir de ajuste intermediário para embalagens de papel, mas são caixas de logística, não pacotes plásticos. **A licença de cada base deve ser conferida antes do uso.**
- **Contexto para os resultados.** O PatchCore-100% obteve 74,2% de AUROC por imagem em `food_package`, seu menor resultado entre as seis categorias do GoodsAD. [Artigo, Tabela IV](https://arxiv.org/html/2307.04956#S4)

## 5. Dados: estratégia de coleta e estado atual

**Meta original:** 200 fotografias, 100 APROVADAS e 100 RECUSADAS, de embalagens usadas pela fábrica, de dois tipos: pacotes plásticos e embalagens de papel, com cerca de metade de cada tipo por classe. Isso evita que o modelo associe o material à classe. Desvios por falta de material são documentados abaixo.

### Estado da coleta própria em 30/11/2026

| Item | Situação |
|---|---|
| Imagens recebidas | **224**: 46 fotografias e 178 quadros de 7 vídeos |
| Fontes de origem (`id_fonte`) | **53**: 46 arquivos fotográficos e 7 vídeos |
| Grupos de embalagem (`id_embalagem`) | **21** grupos provisórios, definidos por origem e semelhança visual |
| **Aprovada** | **24 imagens / 6 grupos**, plástico, celular de modelo desconhecido |
| **Recusada** | **200 imagens / 15 grupos**, plástico, celular |
| Papel | **0 imagens / 0 grupos** |
| Autorização da empresa | Registro escrito pendente. |
| Conjunto completo | Disponível localmente em `data/raw/` para a equipe. |

**Conferência de rótulos.** O grupo confirmou as 200 imagens do lote original como recusadas e forneceu 24 fotos íntegras em `anexos.zip`. As vistas provavelmente relacionadas ficaram no mesmo grupo, incluindo as fotos Praieira de 23/11 e 30/11 diante da incerteza sobre a identidade física. Os grupos são aproximações e algumas fontes mostram vários pacotes.

**Processo observado.** Segundo o relato de produção de 30/11/2026, são cerca de 3.000 a 4.000 pacotes produzidos e 150 a 200 perdas por dia. O fechamento é manual, com seladora ou araminho. Os problemas mais citados foram aquecimento insuficiente e derretimento da embalagem. A linha Praieira concentra mais falhas no relato. O produtor distingue três tipos de embalagem, ainda sem identificação por imagem. [Detalhes e lacunas da E3](report_e3.md)

**Próxima coleta:** fotografar em cada sessão pacotes íntegros e com falhas de selagem registradas em produção. Intercalar as classes com fundo, luz e celular comparáveis. As três janelas identificadas pelos nomes do ZIP têm apenas íntegras. A sessão das recusadas permanece desconhecida.

**Danos:** priorizar falhas de fechamento associadas a aquecimento insuficiente ou derretimento. Em cada foto nova, registrar em `origem_dano` se o dano é pré-existente ou controlado e registrar sua manifestação visível em `tipo_dano`.

**Critério de rotulagem:** definido por escrito em `docs/decisions.md` (D1) e sujeito a revisão após a conversa com o proprietário e o professor (só a embalagem, ou também defeito visível do produto). Mudar o critério depois de rotular exige revisar os rótulos.

**Captura:** boa iluminação, fundo simples, enquadramento que mostre o estado geral, sem filtros ou edições. As duas classes são fotografadas com os mesmos fundos, iluminação, distâncias e dispositivos. Sempre que possível, a mesma embalagem é fotografada intacta e depois danificada, e as duas versões ficam no mesmo grupo na divisão.

**Formato:** fotografias em JPEG ou PNG (as fotos HEIC de iPhone são convertidas, com a orientação EXIF aplicada).

**Registro:** as imagens são acompanhadas de um `metadata.csv`.

| Coluna | Descrição |
|---|---|
| `arquivo` | Nome do arquivo |
| `id_embalagem` | Embalagem física (obrigatória, base da divisão sem vazamento) |
| `id_fonte` | Foto ou vídeo de origem. Várias fontes podem pertencer ao mesmo grupo. |
| `sessao` | Sessão de captura (para detectar o atalho de sessão) |
| `tipo_embalagem` | `plastico` ou `papel` |
| `classe` | `aprovada` ou `recusada` |
| `tipo_dano` | Só para `recusada`; valores fixos: `solda_aberta`, `solda_enrugada`, `solda_incompleta`, `rasgo`, `furo`, `amassado` (vazio em `aprovada`). Não treina o modelo: serve à análise de erros por estrato |
| `origem_dano` | `controlado`, `pre-existente` ou `sintetico` |
| `dispositivo` | Aparelho usado |
| `responsavel` | Quem fez a captura |

**Origem, acesso e autorização.** A base própria foi produzida pelos integrantes por meio de fotografias das embalagens usadas pela Produtos Adrião. A autorização escrita deverá indicar o escopo de uso e compartilhamento. O comprovante fica em local privado, com data e referência no relatório.

**Onde ficam os dados.** A equipe usa as imagens locais de `data/raw/`. O Git registra `data/fontes.csv` e `data/metadata.csv`. As instruções da E3 indicam os caminhos para reproduzir a avaliação após obter as imagens com a equipe.

## 6. Plano de pré-processamento e avaliação

**Pré-processamento:** verificação dos arquivos e conferência dos rótulos; **redimensionamento com *letterbox*** (mantém a proporção e preenche as bordas, sem deformar a imagem nem cortar o centro); testes de resolução de entrada de **224, 320 e 384 px**, porque com 224 px furos e falhas de selagem pequenas podem sumir; conversão em tensores; normalização com a média e o desvio padrão do ImageNet. O aumento de dados (*data augmentation*) é aplicado somente ao conjunto de treinamento e usa transformações leves que preservam o dano: espelhamento horizontal, rotações pequenas e variação de brilho e contraste.

**Validação e divisão dos dados:**

- **Resultado principal: validação cruzada agrupada**, com `StratifiedGroupKFold` de 5 dobras por `id_embalagem` (seed 42). Fotos da mesma embalagem nunca ficam em dobras diferentes.
- **Conjunto de teste** (cerca de 30 imagens): usado **só como confirmação**, uma vez, depois de fixar a configuração, e nunca para escolher hiperparâmetros.
- A divisão simples treino/validação/teste de ≈70/15/15 (`src/prepare_data.py`) continua disponível. Na E3, treino e validação formam as cinco dobras e o teste permanece reservado.
- Com ≈29 fontes independentes, os resultados são frágeis e os intervalos de confiança serão largos. Isso será dito explicitamente nos resultados.

**Hiperparâmetros iniciais** (sujeitos a ajuste na validação):

| Parâmetro | Valor |
|---|---|
| Entrada | 224 × 224 (testar 320 e 384, com *letterbox*) |
| Perda | CrossEntropyLoss |
| Otimizador | Adam |
| Épocas máximas | 30 |
| Batch size | 16 |
| Early stopping | Perda de validação (paciência 5) |
| Learning rate (classificador) | 0,001 |
| Learning rate (Fine-Tuning) | 0,0001 |

**Baselines**, nas mesmas partições e métricas:

1. **Classe majoritária** do conjunto de treinamento (≈ 50% de acurácia se as classes estiverem equilibradas).
2. **Histograma de cor + regressão logística.** Serve como **alarme de atalho**: se passar muito de 50%, a cor (iluminação, fundo) está separando as classes, e não o dano.
3. Baselines sem treino mais fortes que a classe majoritária (`WinCLIP` e `AnomalyDINO`), ver seção 4.

**Métricas:** acurácia, precisão, recall, F1-score, especificidade, matriz de confusão e ROC-AUC. A classe positiva é RECUSADA, e o recall dela recebe atenção especial, porque um falso negativo é uma embalagem danificada classificada como aprovada.

**Limiar de decisão:** escolhido na validação como o ponto em que o **recall de RECUSADA é ≥ 0,95**; reportamos a **especificidade nesse ponto**. A aplicação mostra "REVISAR" quando a confiança fica perto desse limiar.

**Incerteza:** IC95% por ***bootstrap* sobre embalagens** (`id_embalagem`), e não sobre imagens, porque imagens da mesma embalagem não são independentes.

**Diagnóstico e análise de erros:**

- **Grad-CAM** para confirmar que o modelo olha para o dano, e não para o fundo.
- **Análise de erros por estrato:** `tipo_dano`, `tipo_embalagem`, `origem_dano` e `dispositivo`.

## 7. Riscos e limitações

| Risco | Tratamento |
|---|---|
| Base pequena e poucas fontes independentes (≈29) | Transfer Learning, aumento de dados, validação cruzada agrupada e IC95% por *bootstrap* de embalagens |
| Teste muito pequeno (cerca de 30) | Teste só como confirmação; reportar incerteza |
| Danos provocados de propósito podem não representar o problema real | Confirmar os defeitos reais com o proprietário; priorizar falhas de selagem; registrar `origem_dano` |
| Atalho de sessão (classes fotografadas em momentos diferentes) | Intercalar as classes na mesma sessão; registrar `sessao` |
| Modelo aprender cor, fundo ou material | Baseline de histograma de cor como alarme; Grad-CAM; equilibrar tipos de embalagem entre as classes |
| Variação entre celulares | Registrar dispositivos; análise de erros por dispositivo |
| Variação de iluminação e fundo | Padronizar a captura, com os mesmos fundos nas duas classes |
| Defeitos pequenos desaparecerem em 224 px | *Letterbox* e teste de 320–384 px |
| Desbalanceamento | Conferir a distribuição final por classe e por tipo |
| Sobreajuste | Acompanhar perdas de treinamento e validação; *early stopping* |
| Vazamento de dados | Divisão agrupada por `id_embalagem` (cada vídeo e cada foto é uma fonte) |
| Limitação computacional | Registrar o ambiente (CPU/GPU, memória e tempo); ajustar *batch size* e camadas treináveis |
| Rotulagem inconsistente | Critério escrito, conferência dos rótulos antes do treino |
| Pacotes de alimento são difíceis mesmo para o estado da arte | Contextualizar com os resultados públicos (seção 4) e não generalizar |

O desempenho obtido no projeto não deve ser apresentado como prova de eficácia em ambiente industrial real.

## 8. Estrutura do repositório

```text
src/        prepare_data.py, build_metadata.py, baseline.py, model_utils.py, train.py, evaluate.py, metrics.py (E2)
            preprocess.py (letterbox), stats_utils.py (limiar, bootstrap, estratos), cv_train.py (validação cruzada),
            gradcam.py (diagnóstico), prepare_kaggle.py (base pública do artigo) (E3)
            extract_frames.py (quadros de vídeo, D6), operating_curves.py (ponto de operação) (E4)
app.py      aplicação Streamlit (E3)
tests/      test_utils.py (pytest, sem PyTorch; CI em .github/workflows/tests.yml), app_smoke.py
docs/       decisions.md, experiments.md, report_e2.md, report_e3.md
data/       fontes.csv, metadata.csv e imagens de exemplo; o restante via link externo
notebooks/  análise exploratória (opcional)
```

Pesos e checkpoints (`.pt`, `.safetensors`) também ficam fora do repositório, com link e instruções de download. Chaves de API e credenciais não são versionadas.

## 9. Código existente e créditos

Usamos a MobileNetV2 do torchvision (PyTorch, licença BSD-3-Clause) com pesos pré-treinados no ImageNet, e as bibliotecas NumPy, Pandas, Scikit-learn, Matplotlib e Streamlit. Para a comparação planejada, o Anomalib (`PatchCore`; licença a conferir). O que o grupo desenvolve por conta própria: a base de fotografias e o `metadata.csv`, o pipeline de pré-processamento e divisão agrupada, a adaptação do classificador, os experimentos de Transfer Learning e Fine-Tuning, a avaliação e a interface.

## 10. Divisão de tarefas

- **Vitória Jamile:** coleta de fotos, preparação dos dados, pipeline de pré-processamento, treinamento e avaliação dos modelos.
- **Eraldo Barros:** coleta de fotos, preenchimento e conferência do `metadata.csv`, conferência dos rótulos, interface Streamlit e integração.
- **Ambos:** critério de rotulagem, revisão cruzada do código, análise dos resultados, documentação e apresentação.

## 11. Como executar

Todos os comandos partem da raiz do repositório. Python 3.10+ (a versão usada nos experimentos é registrada em `outputs/<modo>/run_config.json`).

```bash
pip install -r requirements.txt

# 1. Colocar as 200 imagens originais em data/raw/ e extrair as 24 fotos de anexos.zip em data/raw/integras/.
#    Os rótulos e grupos do lote estão em data/metadata.csv.

# 2. Validar e dividir (agrupado por embalagem, sem vazamento); gera data/splits.csv e data/split_report.md
python src/prepare_data.py --metadata data/metadata.csv --images data/raw --seed 42

# 3. Baselines (classe majoritária e histograma de cor + regressão logística)
python src/baseline.py

# 4. Primeira adaptação: Transfer Learning e Fine-Tuning parcial
python src/train.py --mode transfer
python src/train.py --mode finetune

# 5. Métricas por checkpoint (validação). O teste só deve ser avaliado uma vez, ao final:
python src/evaluate.py --mode finetune --checkpoint outputs/finetune/best.pt --split val
python src/evaluate.py --mode finetune --checkpoint outputs/finetune/best.pt --split test
```

### E3: validação cruzada, diagnóstico e aplicação

```bash
# Resultado principal: validação cruzada agrupada (5 dobras), IC95%, limiar por recall >= 0,95
python src/cv_train.py --splits data/splits.csv --mode finetune --size 320 --out outputs/cv_finetune_320
# Repetir com --mode transfer e --size 224 / 384. Acrescentar --final após escolher o modelo.

# Diagnóstico Grad-CAM (relatório, não a interface)
python src/gradcam.py --preds outputs/cv_finetune_320/test_preds.csv --ckpt outputs/cv_finetune_320/model/best.pt --config outputs/cv_finetune_320/model/config.json --out outputs/gradcam

# Aplicação (fotos direto do celular; "REVISAR" perto do limiar; log de tempo em outputs/app_log.csv)
# PowerShell
$env:INSPECAO_MODEL_DIR = "outputs/cv_finetune_320/model"
python -m streamlit run app.py

# Testes rápidos (pip install pytest); também rodam no GitHub Actions a cada push
python -m pytest -q tests/test_utils.py
```

Dependências adicionais no `requirements.txt`: `streamlit` e `matplotlib`.

Para a câmera do celular, acesse o app por uma origem HTTPS aceita pelo navegador e conceda a permissão de câmera. O botão **Iniciar novo pacote** mede a tarefa de captura até a saída do modelo. Consulte o [relatório E3](report_e3.md) para o roteiro com o operador e o trabalho com bases externas.

Os pesos pré-treinados (`MobileNet_V2_Weights.IMAGENET1K_V2`) são baixados pelo torchvision na primeira execução. Checkpoints (`best.pt`) ficam fora do Git; logs, curvas e JSON de métricas em `outputs/` são versionados como evidência. Hardware, tempo de treino e versões ficam em `run_config.json`.

## 12. Resumo da E2

- **Dados:** a E2 registrou 200 imagens recebidas (22 fotos e 178 quadros de 7 vídeos) e 29 fontes. `src/prepare_data.py` valida o `metadata.csv` e divide ≈70/15/15 agrupando por `id_embalagem`, com checagem automática de vazamento. O inventário e a conferência posteriores estão na seção 5.
- **Baseline:** classe majoritária e histograma de cor com regressão logística, nas mesmas partições e métricas do modelo. Código pronto, execução depende da rotulagem.
- **Fine-tuning inicial:** MobileNetV2 (ImageNet-1K V2) em dois modos, com log por época, curvas e configuração/ambiente gravados. Decisões em [`docs/decisions.md`](decisions.md). Código pronto, execução depende da rotulagem.
- **Resultados medidos e limitações:** [`docs/experiments.md`](experiments.md) e [`docs/report_e2.md`](report_e2.md).
- **Versionamento da E2 em `main`:** [Pull Request #1](https://github.com/topicos-ia-upe-2026-2/g6-em-inspecao/pull/1).

## 13. Resultados

### E4 · Modelo final (retreino de 05/12/2026)

MobileNetV2 com ajuste fino, 224 × 224, base de 248 imagens (48 aprovadas e 200 recusadas). Limiar de 0,4223 escolhido nas previsões fora da dobra para recall de RECUSADA ≥ 0,95. Detalhes e comandos em [`docs/experiments.md`](experiments.md#retreino-de-05122026).

| Avaliação | Imagens | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|---:|
| Validação cruzada (5 dobras) | 197 | 93,9% | 96,1% | 85,7% | 0,950 |
| Teste reservado | 51 | 100% | 100% | 100% | 1,000 |
| Histograma RGB + LogReg no teste | 51 | 92,2% | 95,6% | 66,7% | 0,956 |
| Classe majoritária no teste | 51 | 88,2% | 100% | 0% | 0,500 |

O teste reservado tem só três grupos e as 45 recusadas vêm de um único grupo, então o 100% não é prova de desempenho. A validação cruzada é a estimativa principal. O baseline de cor próximo do modelo indica que fundo e iluminação ainda separam as classes (atalho de captura, D8).

**Ponto de operação na linha.** Com cerca de 5% de defeitos (150–200 de 3.000–4.000 pacotes por dia) e as previsões fora da dobra, o limiar atual sinalizaria 18,4% dos pacotes, cerca de 640 por dia, e deixaria passar cerca de 7 defeitos por dia. A faixa A INSPECIONAR, calibrada na validação (D5), encaminha 4,6% das imagens ao operador sem aprovar automaticamente nenhuma recusada da validação cruzada. Isso torna a inspeção integral pesada para o operador; a amostragem (por exemplo, foco na linha Praieira) ou uma nova coleta para elevar a especificidade são os próximos passos. Gerado por `python src/operating_curves.py --run outputs/propria_finetune_2026-12-05` ([curvas](../outputs/propria_finetune_2026-12-05/operacao/curvas_operacao.png), [números](../outputs/propria_finetune_2026-12-05/operacao/operacao.json)).

Na E2 os experimentos não foram executados, por falta de rótulos nas duas classes; os resultados começam na E3.

### E3 · Base própria, validação cruzada agrupada

47 imagens de 18 grupos em cinco dobras, com os limiares calibrados para recall de RECUSADA de pelo menos 95%.

| Método | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|
| Classe majoritária | 68,1% | 100,0% | 0,0% | 50,0% |
| Histograma RGB + LogReg | 70,2% | 100,0% | 6,7% | 67,1% |
| MobileNetV2 Transfer | 68,1% | 100,0% | 0,0% | 42,5% |
| MobileNetV2 Fine-tuning | 68,1% | 96,9% | 6,7% | 45,8% |
| PatchCore | 68,1% | 100,0% | 0,0% | 64,6% |

O teste reservado tem 9 imagens de três grupos. [Métricas, IC95%, erros e limitações](report_e3.md#resultados-da-base-própria)

Os [experimentos complementares](report_e3.md#experimentos-complementares) comparam 224, 320 e 384 px, avaliam modelos com poucas referências aprovadas e incluem o teste externo GoodsAD.

### E3 · Kaggle v2, validação cruzada agrupada

342 imagens, 171 embalagens, cinco dobras. Cada método usa o limiar escolhido nas predições de validação para recall de RECUSADA de pelo menos 95%.

| Método | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|
| Majoritária | 50,3% | 100,0% | 0,0% | 49,5% |
| Histograma RGB + LogReg | 52,3% | 95,9% | 8,2% | 62,1% |
| MobileNetV2 Transfer | 52,3% | 95,3% | 8,8% | 55,3% |
| MobileNetV2 Fine-tuning | 52,3% | 95,9% | 8,2% | 58,3% |

No teste de 58 imagens, o fine-tuning obteve **75,0% de recall**, **33,3% de especificidade** e **59,2% de AUROC**. O alvo de recall não se sustentou no teste. A análise completa está no [relatório E3](report_e3.md#resultados-do-piloto).

## Referências

- SHAHIN, M.; CHEN, F. F.; BOUZARY, H.; HOSSEINZADEH, A. Deploying Convolutional Neural Network to Reduce Waste in Production System. *Manufacturing Letters*, v. 35, p. 1187–1195, 2023. [doi.org/10.1016/j.mfglet.2023.08.127](https://doi.org/10.1016/j.mfglet.2023.08.127)
- SANDLER, M.; HOWARD, A.; ZHU, M.; ZHMOGINOV, A.; CHEN, L.-C. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018, p. 4510–4520. [doi.org/10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474)
- PYTORCH. [MobileNetV2, documentação do torchvision](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html). Acesso em: 10 nov. 2026.
- VORHEMUS, C. [Industrial Quality Control of Packages](https://www.kaggle.com/datasets/christianvorhemus/industrial-quality-control-of-packages). Kaggle. Conjunto usado por Shahin et al. (2023).
- [GoodsAD e Anomalib: fontes, licenças e benchmark](report_e3.md#bases-externas).
