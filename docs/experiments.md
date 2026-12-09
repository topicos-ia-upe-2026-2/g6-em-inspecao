# Experimentos

Os resultados medidos após a E2 estão no [relatório E3](report_e3.md#resultados-da-base-própria), com evidências da base própria e do piloto Kaggle.

## Retreino de 05/12/2026

### Demonstração da E4

Abra o Streamlit com `powershell -ExecutionPolicy Bypass -File .\iniciar-app.ps1` e acesse `http://127.0.0.1:8502/`. Clique em **Iniciar novo pacote**, escolha **Arquivo**, envie a foto e clique em **Inspecionar**. Repita a sequência a cada embalagem.

| Exemplo em `data/raw` | Resultado do aplicativo | Pontuação de dano |
|---|---|---:|
| `integras/PHOTO-2026-11-30-15-33-29.jpg` | APROVADA | 24,13% |
| `bolacha_adriao_110.jpg` | RECUSADA | 99,72% |
| `demo_e4/revisar_montagem.png` | REVISAR | 38,64% |

O terceiro arquivo é uma montagem local das duas fotos acima, com 20% da imagem recusada, criada para demonstrar a faixa de revisão. A pontuação foi conferida com o checkpoint final. A montagem fica fora da base e das métricas.

O tempo da tarefa começa no botão **Iniciar novo pacote** e termina após a inferência. O log local `outputs/app_log.csv` distingue o tempo total do tempo de inferência. O teste automatizado de dois casos mediu mediana de inferência de 54,5 ms. Na apresentação, meçam o tempo total ao vivo. Os valores informados pela fábrica para refazer apenas a embalagem foram R$ 0,34 para Praieira e R$ 0,17 para as demais. A economia efetiva depende de medição com o operador.

### Protocolo e resultados

A base tem 248 imagens, sendo 48 aprovadas e 200 recusadas. A divisão agrupada por embalagem reservou 51 imagens para teste e reuniu 197 para a validação cruzada de cinco dobras. O teste reúne três grupos, com 6 fotos aprovadas e 45 recusadas. A divisão foi refeita sobre a base atualizada e as métricas não são diretamente comparáveis às do teste anterior.

Execute na raiz do projeto, com as imagens em `data/raw`.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
python src/prepare_data.py --out data/raw/own_splits_2026-12-05 --seed 42
python src/cv_train.py --splits data/raw/own_splits_2026-12-05/splits.csv --mode finetune --size 224 --folds 5 --epochs 10 --patience 3 --final --out outputs/propria_finetune_2026-12-05
python tests/app_smoke.py --run outputs/propria_finetune_2026-12-05 --out outputs/propria_finetune_2026-12-05/app_smoke.json
.\iniciar-app.ps1
```

O ajuste fino da MobileNetV2 usou imagens de 224 × 224 em CPU, pesos iniciais ImageNet e 10 épocas no modelo final. O limiar binário de 0,4223 foi escolhido pelas previsões fora da dobra.

| Avaliação | Imagens | Acurácia | Recall de recusadas | Especificidade | AUROC |
|---|---:|---:|---:|---:|---:|
| Validação cruzada | 197 | 93,9% | 96,1% | 85,7% | 0,950 |
| Teste reservado | 51 | 100% | 100% | 100% | 1,000 |
| Histograma RGB + regressão logística no teste | 51 | 92,2% | 95,6% | 66,7% | 0,956 |

O modelo acertou 45 recusadas e 6 aprovadas no teste. As 45 fotos recusadas pertencem a um único grupo e as seis aprovadas a dois grupos. Três das novas fotos ficaram no teste, todas do grupo Sordas. O resultado mede o desempenho nesses três grupos.

| Foto no teste reservado | Rótulo real | Pontuação de dano | Decisão |
|---|---|---:|---|
| `bolacha_adriao_009.jpg` | Recusada | 98,09% | RECUSADA |
| `integras/PHOTO-2026-11-30-15-33-07.jpg` | Aprovada | 1,64% | APROVADA |

Nenhuma das 51 pontuações do teste caiu na faixa de revisão. Como exemplo da regra, a foto aprovada `integras/PHOTO-2026-11-30-11-51-55.jpg` recebeu 33,96% fora da dobra e seria exibida como **REVISAR**, dentro da margem de 0,10 em torno do limiar.

Os [mapas Grad-CAM deste retreino](../outputs/propria_finetune_2026-12-05/gradcam) mostram exemplos do teste reservado, que teve 45 verdadeiros positivos, 6 verdadeiros negativos e zero falsos positivos ou negativos. A classe positiva é **RECUSADA**. Um falso positivo é uma foto aprovada que o modelo classificou como recusada. As cores do mapa mostram quais regiões influenciaram a pontuação de dano. Os quatro falsos positivos descritos no [relatório E3](report_e3.md) são do experimento anterior.

Os arquivos [results.json](../outputs/propria_finetune_2026-12-05/results.json) e [test_results.json](../outputs/propria_finetune_2026-12-05/test_results.json) registram as métricas. O arquivo [test_preds.csv](../outputs/propria_finetune_2026-12-05/test_preds.csv) contém as previsões do teste por foto.

No teste automatizado do Streamlit, a câmera simulada retornou **APROVADA** com pontuação de 24,13% e o upload simulado retornou **RECUSADA** com 99,72%. Os dois casos foram registrados no log, com mediana de inferência de 54,5 ms. [Registro do teste do aplicativo](../outputs/propria_finetune_2026-12-05/app_smoke.json)

Preencher **somente com valores medidos**, copiados dos arquivos indicados. Não registrar estimativas.

## Execuções

| ID | Modo | Comando | Commit | Ambiente | Épocas (melhor/total) | Tempo | Evidências |
|---|---|---|---|---|---|---|---|
| E2-transfer | transfer | `python src/train.py --mode transfer` | _(run_config.json → git_commit)_ | _(run_config.json → ambiente)_ | _ | _ | `outputs/transfer/` |
| E2-finetune | finetune | `python src/train.py --mode finetune` | _ | _ | _ | _ | `outputs/finetune/` |

## Resultados na validação (E2)

Fonte: `outputs/<modo>/run_config.json` (`metricas_val_melhor_checkpoint`) e `outputs/baseline/baseline_results.json`.

| Método | Acurácia | Recall (recusada) | Especificidade | Precisão | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Majoritário | _ | _ | _ | _ | _ | _ |
| Histograma + LogReg | _ | _ | _ | _ | _ | _ |
| MobileNetV2 – Transfer | _ | _ | _ | _ | _ | _ |
| MobileNetV2 – Fine-Tuning | _ | _ | _ | _ | _ | _ |

Com poucas dezenas de imagens por conjunto, reportar também o IC95% (presente nos JSON) e evitar concluir a partir de diferenças pequenas.

## Análise de falhas

Listar as imagens erradas (`erro == True` em `predictions.csv`) e descrever padrões (material, iluminação, tipo de dano).

## Obstáculos e plano até a E3

_(preencher)_
