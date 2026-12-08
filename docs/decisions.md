# Decisões de projeto

Registro de decisões que afetam dados, rótulos ou experimentos. Cada decisão tem data e responsável.

## D1. Critério de rotulagem (base: README, seção 5, E1; revisado em 07/12/2026)

**RECUSADA**: dano que compromete a integridade da embalagem. O campo `tipo_dano` aceita só dois valores (revisão de 07/12/2026): `furo`, para perfuração ou rasgo no plástico, e `erro_embalagem`, para falha ao embalar ou selar (solda aberta, incompleta, derretida ou enrugada; pacote mal fechado).
**APROVADA**: embalagem íntegra, ou com desgaste leve (pequeno vinco, sujeira superficial).
**A INSPECIONAR** (`a_inspecionar` no catálogo; `revisar` é aceito como nome antigo): a imagem não permite decidir, por exemplo selagem fora do quadro ou coberta, desfoque de movimento, reflexo intenso, vários pacotes na cena ou pacote cortado. Fica fora da divisão binária até ser conferida.

Revisão de 07/12/2026: o relato de produção de 30/11 aponta aquecimento insuficiente e derretimento na seladora como defeitos principais, por isso a selagem passou a constar explicitamente. Na base atual, `tipo_dano` está preenchido só para fontes novas; o lote original de 200 recusadas ainda não tem o tipo registrado.

## D2. Divisão dos dados

- Agrupada por `id_embalagem`, estratificada por classe, seed 42, implementada em `src/prepare_data.py`
  (`StratifiedGroupKFold`: 7 dobras para teste, 6 sobre o restante para validação; proporção real ≈ 71/14/14, reportada em `data/split_report.md`).
- Todas as fotos de uma embalagem física (ângulos e versão intacta/danificada) ficam no mesmo conjunto.
- **Limitação conhecida:** a estratificação é só por classe. O tipo de embalagem (plástico/papel) é reportado por conjunto, mas
  não é garantido equilibrado nos conjuntos pequenos. Conferir a tabela do `split_report.md` antes de treinar.
- O teste só é usado em `src/evaluate.py --split test`, uma vez, após fixar a configuração.

## D3. Baselines

1. Classe majoritária do treino (esperado ≈ 50% de acurácia se as classes estiverem equilibradas).
2. Regressão logística sobre histograma de cor RGB. Serve de piso simples e de alarme: desempenho muito acima do acaso
   com esse modelo sugere diferença de iluminação/fundo entre as classes (viés de captura), não "visão de dano".

## D4. Treinamento

- Transfer Learning: só `classifier[1]` treina; `features` congelado e em modo `eval` (BatchNorm fixo). LR 1e-3.
- Fine-Tuning parcial: `features[14:]` + classificador; blocos anteriores congelados e em modo `eval`. LR 1e-4 (conforme plano da E1).
- Adam, CrossEntropyLoss, batch 16, até 30 épocas, early stopping (paciência 5) na perda de validação; mesma semente nas duas execuções.

## D5. Arquitetura de decisão e faixa A INSPECIONAR (07/12/2026)

Opções avaliadas: (A) três classes com `Linear(1280, 3)`, que exigiria ao menos 15 grupos rotulados como `a_inspecionar`; (B) filtro de qualidade de imagem seguido da classificação binária; (C) classificação binária com faixa de rejeição em torno do limiar.

**Adotada para a E4: opção C.** É a única que não depende de coleta nova nem de retreino. O modelo continua binário e a classe operacional `a_inspecionar` (A INSPECIONAR) substitui o antigo aviso REVISAR, com margem fixa de ±0,10. A faixa foi calibrada nas previsões fora da dobra com `src/calibrate_band.py --max-fn 0`: pontuação abaixo de 0,3365 vira APROVADA, a partir de 0,4223 (o limiar binário) vira RECUSADA, e entre os dois vira A INSPECIONAR. O limite inferior é a menor pontuação de uma recusada na validação cruzada, para que nenhuma recusada dela seja aprovada automaticamente.

| Validação cruzada (197 imagens) | APROVADA | A INSPECIONAR | RECUSADA |
|---|---:|---:|---:|
| aprovada | 33 | 3 | 6 |
| recusada | 0 | 6 | 149 |

Recusadas aprovadas automaticamente: 0. Encaminhamento para inspeção: 4,6% das imagens (com a margem de ±0,10 eram 8,1%). Acurácia nas decisões automáticas: 96,8%. No teste reservado, nenhuma imagem caiu na faixa e as 51 decisões automáticas foram corretas. O limite inferior depende de poucas recusadas com pontuação baixa e deve ser recalibrado após a nova coleta (D8). A matriz 3 × 3 e o κ da dupla rotulagem exigem imagens rotuladas como `a_inspecionar`, que ainda não existem; o app ainda não tem filtro de qualidade de imagem (opção B). Detalhes em `outputs/propria_finetune_2026-12-05/faixa_inspecionar.json`.

## D6. Extração de quadros de vídeo (07/12/2026)

Regra da base: os vídeos não entram na base; de cada vídeo sai uma foto a cada 2 segundos (`src/extract_frames.py`, `--intervalo 2`). Fotos com variância do Laplaciano abaixo de 0,4 × a mediana do próprio vídeo não são descartadas: ficam como `a_inspecionar`. O filtro de semelhança por dHash existe como opção, mas fica desligado. Os 7 vídeos da E2 (V1 a V7) foram reenviados em 07/12, identificados pelo conteúdo (dHash contra os quadros antigos) e refeitos com a regra. Os 178 quadros antigos, tirados com espaçamento bem menor, viraram 34 fotos. Por isso a base caiu de 325 para 181 imagens, mas cada foto agora representa 2 s distintos do vídeo. Todos os quadros de um vídeo têm o mesmo `id_fonte` e o mesmo `id_embalagem`, para não haver vazamento entre treino e teste. Quadros consecutivos do mesmo vídeo não são observações independentes; a unidade de independência continua sendo o grupo.

## D7. Treinamento do modelo da E4 (05/12/2026)

MobileNetV2 com ajuste fino a partir de `features[14]`, 224 × 224, augmentation ativo, até 10 épocas com paciência 3, em CPU (sem GPU disponível). Validação cruzada agrupada de 5 dobras; limiar escolhido nas previsões fora da dobra para recall de RECUSADA ≥ 0,95. Desvio em relação à D4: 10 épocas e paciência 3, no lugar de 30 e 5, por limite de tempo em CPU. O treino de 30 épocas em GPU (Colab ou Kaggle) fica como trabalho futuro.

## D8. Nova coleta controlada (planejada, não realizada até 07/12/2026)

Para eliminar o atalho de captura (classes fotografadas em sessões, fundos e aparelhos diferentes; baseline de cor com 92,2% de acurácia no teste), a próxima coleta deve usar um único celular, fundo e luz fixos, classes intercaladas na mesma sessão, arquivos originais sem passar por aplicativos de mensagem e de 30 a 40 pacotes físicos por classe, com `tipo_dano` preenchido. O teste reservado só deve ser refeito depois dessa coleta.


## D9. Base padronizada e revisão visual de rótulos (07/12/2026)

**Padronização (`src/padronizar_dataset.py`).** Todas as fotos e vídeos foram reunidos numa base única:
- **Nomes:** os arquivos se chamam `bolacha_adriao_NNN.jpg`. As sessões e os ids de fonte são neutros, e nenhum nome, pasta ou campo menciona o aplicativo de mensagens.
- **Tamanho e luz:** cada imagem passa por balanço de branco *gray world*, CLAHE no canal L (clip 2,0, grade 8 × 8) e brilho médio comum (L = 140). Em seguida recebe *letterbox* de 1024 × 1024 com cinza 114. A embalagem não é recortada.
- **Vídeos:** não entram na base; deles sai uma foto a cada 2 segundos (D6), sem filtro de semelhança. Fotos abaixo de 0,4 × a nitidez mediana do vídeo viram `a_inspecionar`.
- **Duplicatas:** são removidas por dHash de 256 bits (distância ≤ 6) entre fontes diferentes, mantendo a maior resolução.
  - 24 fotos de 05/12 eram reenvios das fotos de 30/11 e estavam em grupos diferentes.
  - Isso inflava a validação cruzada do retreino de 05/12. O teste reservado não foi afetado, porque original e cópia caíram ambos no teste.
- **Rastreio:** `data/raw/padronizado/rastreio.csv` liga cada arquivo à origem, e `duplicatas_removidas.csv` lista as remoções.

**Consequência para a inferência.** Um modelo treinado nessa base precisa receber a foto com a mesma correção de luz. O `config.json` traz `"padronizar_entrada": true`, e o app aplica `padronizar_imagem` antes do *letterbox*.

**Revisão visual (`data/revisao_rotulos.csv`, aplicada por `src/aplicar_revisao.py`).** As imagens foram revistas em folhas de miniaturas, e a responsável pelos dados confirmou as mudanças:
- **R06:** recusada com `furo`. A embalagem furada deixou a bolacha mofar, e o mofo é consequência do furo.
- **`erro_embalagem`:** R09, R16, R18, R20, V3, F12 e F15 (pontas abertas ou soltas, mal fechadas).
- **`furo`:** R01, F08 e R21 (plástico rasgado ou rompido), além do R06.
- **Para `a_inspecionar`:** F10, F11 e F13 (sem dano visível), V5 (embalagem-alvo incerta), as fotos de caixa com várias embalagens (020 a 022) e a foto de 30/11 da Sordas com a ponta torcida, sem solda visível (hoje `bolacha_adriao_046.jpg`).
- **Para `aprovada`:** as fotos novas N01 e N02.
- **Confirmações de 07/12:** a imagem 006 é `furo`, a 007 é `erro_embalagem` e as 24 fotos íntegras de 23 e 30/11 são aprovadas.
- **Resultado:** 181 imagens, sendo 75 recusadas (45 `furo`, 29 `erro_embalagem`, 1 sem tipo, a F14), 72 aprovadas e 34 `a_inspecionar`.
- **Revisão de 07/12, noite (Jamile):** no vídeo de furo (R21) o furo só aparece nos quadros 145 e 147; os outros 35 viraram `a_inspecionar`. As fotos 048 (N02) e 013 (F13) foram marcadas como recusadas, sem tipo de dano informado. Base final: 181 imagens, sendo 47 recusadas (15 `furo`, 29 `erro_embalagem`, 3 sem tipo), 71 aprovadas e 63 `a_inspecionar`.

A regra por grupo não altera quadros marcados como `a_inspecionar` por nitidez. Furos pequenos não são visíveis na resolução atual, e a revisão foi feita por uma pessoa: falta a dupla rotulagem com κ (D5).
