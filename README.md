# Bolacha Adrião Inspeção (g6-em-inspecao)

Protótipo que classifica fotos de embalagens de bolacha como **APROVADA**, **RECUSADA** ou **A INSPECIONAR**, para apoiar o operador antes do encaixotamento na fábrica Produtos Adrião. Usa MobileNetV2 (PyTorch) com ajuste fino e uma interface Streamlit que funciona no celular.

Projeto de Tópicos Avançados em IA, 2026.2, Prof. Marcondes Ricarte. Autores: Vitória Jamile e Eraldo Barros.

| Entrega | Data | Situação |
|---|---|---|
| E1 · Definição do projeto | 17/11/2026 | Em revisão |
| E2 · Dados e primeira adaptação | 22/11/2026 | Integrada ao `main` (PR #1) |
| E3 · Aplicação e resultados | 29/11/2026 | Integrada ao `main` (PR #4) |
| E4 · Apresentação e entrega final | 07/12/2026 | Em preparação |

O planejamento completo da E1 a E3 (escopo, coleta, hiperparâmetros, riscos) está em [`docs/projeto_detalhado.md`](docs/projeto_detalhado.md).

## 1. Problema

A embalagem é fechada manualmente, com seladora ou araminho. Segundo o relato de produção de 30/11/2026, saem de 3.000 a 4.000 pacotes por dia, com 150 a 200 perdas. As falhas mais citadas são aquecimento insuficiente e derretimento na seladora, sobretudo na linha Praieira. Embalagens com falha que chegam ao comprador viram reposição: de 240 a 550 por mês, a R$ 4,00–5,50 cada.

## 2. Fluxo da inspeção

1. O operador fotografa o pacote no app (câmera do celular ou arquivo).
2. O modelo devolve a pontuação de dano e uma decisão:
   - **APROVADA** se a pontuação fica abaixo de 0,3365;
   - **RECUSADA** se fica em 0,4223 ou mais;
   - **A INSPECIONAR** entre os dois, com o motivo exibido (D5).
3. O operador registra a própria decisão (**Operador: APROVAR / RECUSAR**). O app grava as duas decisões e os tempos para medir concordância.
4. O Grad-CAM fica num painel de diagnóstico: mostra as regiões que pesaram na pontuação, mas não é a decisão.

A confiança exibida é a saída do softmax e não é calibrada. A decisão final é sempre do operador. Não há integração com equipamentos da fábrica.

## 3. Como rodar

### Aplicativo (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\iniciar-app.ps1
```

O script abre o app em `http://127.0.0.1:8502` com o modelo de 05/12/2026 (`outputs/propria_finetune_2026-12-05/model`). Para usar a câmera do celular, acesse por uma origem HTTPS e conceda a permissão de câmera.

Os registros ficam em dois arquivos:
- `outputs/app_log.csv`: decisão do modelo e tempos.
- `outputs/app_operador.csv`: decisão do operador, ligada à inspeção pela coluna `data_hora_inspecao`.

### Instalação manual

```bash
pip install -r requirements.txt            # opcional: opencv-python-headless para vídeos e padronização
export INSPECAO_MODEL_DIR=outputs/propria_finetune_2026-12-05/model   # PowerShell: $env:INSPECAO_MODEL_DIR = "..."
python -m streamlit run app.py
```

### Treino em GPU (Google Colab)

O notebook [`notebooks/treino_gpu_colab.ipynb`](notebooks/treino_gpu_colab.ipynb) treina na GPU T4 gratuita com:
- até 30 épocas, parada antecipada com paciência 5;
- augmentation ligado;
- pesos de classe;
- faixa A INSPECIONAR calibrada e curvas de operação.

Ele lê `bolacha_adriao_e4.zip` (código e base padronizada) do Google Drive e devolve `resultado_gpu_e4.zip`. Na mesma sequência:

```bash
python src/prepare_data.py --metadata data/metadata_padronizado.csv --images data/raw/padronizado --out data/split_padronizado
python src/cv_train.py --metadata data/metadata_padronizado.csv --images data/raw/padronizado \
    --splits data/split_padronizado/splits.csv --mode finetune --size 224 --epochs 30 --patience 5 \
    --class-weights --final --out outputs/padronizado_gpu_224
python src/calibrate_band.py --run outputs/padronizado_gpu_224 --max-fn 0
python src/operating_curves.py --run outputs/padronizado_gpu_224 --prevalencia 0.05
```

Um modelo treinado na base padronizada precisa de `"padronizar_entrada": true` no `config.json`, para o app aplicar a mesma correção de luz na foto (o notebook já grava isso).

### Dados

As imagens ficam fora do Git (`data/raw/`). Para regenerar a base padronizada a partir das fotos e vídeos originais:

```bash
python src/padronizar_dataset.py --novas data/raw/novas_2026-11-30/novas.csv   # requer opencv-python-headless
python src/aplicar_revisao.py   # aplica a revisão visual de rótulos (data/revisao_rotulos.csv)
```

### Testes

```bash
python -m pytest -q tests/test_utils.py   # também roda no GitHub Actions a cada push
python tests/app_smoke.py --run outputs/propria_finetune_2026-12-05 --out outputs/propria_finetune_2026-12-05/app_smoke.json
```

## 4. Dados

A base própria tem fotos e vídeos de celular de embalagens plásticas da Produtos Adrião. A versão padronizada (D9) tem as seguintes contagens:

| Classe | Imagens | Grupos (`id_embalagem`) | Fontes independentes (`id_fonte`) |
|---|---:|---:|---:|
| aprovada | 71 | 9 | 30 |
| recusada | 47 | 14 | 25 |
| a_inspecionar | 63 | 12 | 15 |
| **Total** | **181** | **26** | **63** |

Tipos de dano das recusadas:

| Tipo de dano | Imagens |
|---|---:|
| `erro_embalagem` (mal fechada, solda aberta, incompleta ou derretida) | 29 |
| `furo` (perfuração ou rasgo no plástico) | 15 |
| Sem tipo | 3 |

O que a padronização faz:
- **Nomes:** os arquivos se chamam `bolacha_adriao_NNN.jpg` e nenhum nome ou campo menciona o aplicativo de mensagens.
- **Imagens:** todas têm o mesmo tamanho e a mesma correção de luz (balanço de branco, CLAHE e brilho comum).
- **Vídeos:** não entram na base. De cada vídeo sai uma foto a cada 2 segundos (D6). Fotos borradas viram `a_inspecionar`, e todas as fotos de um vídeo ficam no mesmo grupo.
- **Duplicatas:** foram removidas 24 duplicatas de reenvio, fotos de 05/12 que repetiam as de 30/11 em grupos diferentes.

A divisão de treino e teste é agrupada por `id_embalagem`, com checagem automática de vazamento.

## 5. Resultados

### Modelo atual: retreino de 05/12/2026 (CPU, 10 épocas, augmentation)

MobileNetV2 com ajuste fino a partir de `features[14]`, entrada de 224 px com *letterbox*, base anterior à padronização (248 imagens). O limiar foi escolhido nas previsões fora da dobra para recall de RECUSADA ≥ 0,95.

| Avaliação | Imagens | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|---:|
| Validação cruzada (5 dobras) | 197 | 93,9% | 96,1% | 85,7% | 0,950 |
| Teste reservado | 51 | 100% | 100% | 100% | 1,000 |
| Histograma RGB + LogReg no teste | 51 | 92,2% | 95,6% | 66,7% | 0,956 |
| Classe majoritária no teste | 51 | 88,2% | 100% | 0% | 0,500 |

Estes números devem ser lidos com quatro ressalvas:
- **Validação cruzada inflada:** está otimista, porque 24 fotos reenviadas caíram em grupos diferentes dos originais.
- **Teste reservado frágil:** tem só três grupos, e as 45 recusadas vêm de um único grupo.
- **Atalho de captura:** o baseline de cor quase empata com o modelo, sinal de que fundo e luz ainda separam as classes.
- **Próximo passo:** o retreino em GPU na base padronizada e deduplicada corrige o primeiro ponto. Uma coleta controlada corrige os outros dois.

### Faixa A INSPECIONAR (D5, validação cruzada)

| Real \ Decisão | APROVADA | A INSPECIONAR | RECUSADA |
|---|---:|---:|---:|
| aprovada | 33 | 3 | 6 |
| recusada | **0** | 6 | 149 |

- Nenhuma recusada foi aprovada automaticamente.
- 4,6% das imagens vão para o operador.
- As decisões automáticas acertam 96,8%.

### Ponto de operação na linha

Supondo cerca de 5% de defeitos e 3.500 pacotes por dia, o limiar atual teria este efeito:
- sinalizaria 18,4% dos pacotes, cerca de 640 por dia;
- deixaria passar cerca de 7 defeitos por dia.

Inspecionar todos os pacotes ainda pesa para o operador. Os próximos passos são inspecionar por amostragem (por exemplo, foco na Praieira) e elevar a especificidade com uma coleta controlada. Veja as [curvas](outputs/propria_finetune_2026-12-05/operacao/curvas_operacao.png) e os [números](outputs/propria_finetune_2026-12-05/operacao/operacao.json).

### Resultados anteriores

| Experimento | Avaliação | AUROC |
|---|---|---:|
| E3 · base própria inicial | 47 imagens, validação cruzada | 45,8% |
| E3 · Kaggle v2 (fine-tuning) | 342 imagens, validação cruzada | 58,3% |
| E3 · Kaggle v2 (fine-tuning) | 58 imagens, teste | 59,2% |

Esses números vêm de treinos curtos em CPU. Detalhes em [`docs/report_e3.md`](docs/report_e3.md) e [`docs/experiments.md`](docs/experiments.md).

## 6. Limitações

- **Base pequena e pouco independente:** são 26 grupos e 63 fontes. Os intervalos de confiança são largos e não há prova de eficácia em ambiente industrial.
- **Atalho de captura:** aprovadas e recusadas foram fotografadas em sessões, lugares e aparelhos diferentes. A coleta controlada (D8), com um celular, fundo e luz fixos e classes intercaladas, ainda está pendente.
- **Furos pequenos:** não aparecem bem em 224 px nem na resolução das fotos atuais.
- **Rotulagem:** os rótulos foram revisados por uma pessoa. A dupla rotulagem com κ de Cohen ainda está pendente; o kit sai de `python src/kappa.py sortear`.
- **Ensaio com operador:** 20 pacotes cronometrados, pendente. O app já registra a decisão humana para esse ensaio.
- **Autorização:** falta a autorização escrita da Produtos Adrião para exibir as imagens.

## 7. Estrutura

```text
app.py                     interface Streamlit (decisão, A INSPECIONAR com motivo, decisão do operador, Grad-CAM)
iniciar-app.ps1            atalho Windows para abrir o app
src/prepare_data.py        validação do metadata e divisão agrupada sem vazamento
src/cv_train.py            validação cruzada agrupada, limiar por recall, treino final (--class-weights)
src/calibrate_band.py      faixa A INSPECIONAR calibrada (D5)
src/operating_curves.py    curvas recall x especificidade e carga do operador
src/extract_frames.py      uma foto do vídeo a cada 2 s, com marcação de nitidez (D6)
src/padronizar_dataset.py  base padronizada, sem duplicatas e com nomes neutros (D9)
src/aplicar_revisao.py     revisão visual de rótulos (D9)
src/gradcam.py             Grad-CAM de diagnóstico
src/kappa.py               sorteio de 40 imagens para dupla rotulagem e cálculo do κ de Cohen
src/baseline.py            classe majoritária e histograma de cor
notebooks/                 treino em GPU no Colab
tests/                     pytest (CI em .github/workflows/tests.yml) e teste do app
docs/                      decisions.md (D1–D9), experiments.md, relatórios E2/E3, projeto_detalhado.md
```

Os pesos (`best.pt`) não entram no Git. O link do checkpoint final ainda precisa ser publicado pela equipe; até lá, siga a seção 3 para reproduzir o treino.

## Referências

- SHAHIN, M.; CHEN, F. F.; BOUZARY, H.; HOSSEINZADEH, A. Deploying Convolutional Neural Network to Reduce Waste in Production System. *Manufacturing Letters*, v. 35, p. 1187–1195, 2023. [doi.org/10.1016/j.mfglet.2023.08.127](https://doi.org/10.1016/j.mfglet.2023.08.127)
- SANDLER, M. et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018. [doi.org/10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474)
- VORHEMUS, C. [Industrial Quality Control of Packages](https://www.kaggle.com/datasets/christianvorhemus/industrial-quality-control-of-packages). Kaggle.
- [GoodsAD e Anomalib: fontes, licenças e benchmark](docs/report_e3.md#bases-externas).
