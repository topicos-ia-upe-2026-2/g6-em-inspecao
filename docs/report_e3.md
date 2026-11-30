# E3 · Inspeção de embalagens

## Situação da revisão técnica

| Item | Situação |
|---|---|
| Inventário e links da E2 | Contagem atualizada no README. Links do relatório e dos experimentos são relativos ao branch em uso. |
| Resultados da E2 | A tabela está no README. As 200 imagens do lote original foram confirmadas como recusadas. As 24 imagens aprovadas fornecidas depois compõem a base da E3. |
| Danos reais, reposições, custos e produção | Relato recebido sobre defeitos, perdas diárias e volume de produção. Reposições mensais e custo unitário seguem pendentes. |
| Autorização e ensaio com operador | Pendentes. O roteiro abaixo inclui cronometragem da tarefa e registro de feedback. |
| Sessões de captura | Coluna `sessao` implementada. O lote antigo tem sessão desconhecida. As três janelas do ZIP foram inferidas dos nomes dos arquivos e contêm somente aprovadas. A próxima coleta deve intercalar as classes. |
| Pré-processamento | Letterbox com orientação EXIF. A validação cruzada aceita 224, 320 e 384 px. |
| Comparação e avaliação | Cinco dobras agrupadas por embalagem, teste reservado, baselines majoritário e de cor nas mesmas partições, limiar validado para recall ≥ 0,95, IC95% por embalagem e erros por estrato. |
| Diagnóstico | Grad-CAM executado nos testes próprio e Kaggle. A inspeção encontrou ativações sobre a embalagem e em regiões fora dela. Falta revisar os casos com o operador. |
| Interface | Câmera, upload, botão de inferência, APROVADA/RECUSADA/REVISAR, tempo de inferência e tempo total da tarefa. |
| Bases externas e anomalias | Kaggle executado como ponte ao artigo. PatchCore executado sobre a base própria, com mapas no teste. GoodsAD e Roboflow foram documentados. WinCLIP e AnomalyDINO ainda precisam de execuções próprias. |

## Produção e perdas relatadas em 30/11/2026

| Informação | Relato de produção |
|---|---|
| Volume diário | Aproximadamente 3.000 a 4.000 pacotes, conforme volume do produto Praieira |
| Perdas diárias | Aproximadamente 150 a 200 pacotes. O relato aponta mais falhas no produto Praieira. |
| Variedade | Três tipos físicos de embalagem. Algumas outras versões mudam apenas a arte. Os tipos ainda precisam ser identificados no inventário. |
| Fechamento | Manual, com seladora ou araminho de pão |
| Falhas prioritárias | Seladora que aquece insuficientemente ou derrete a embalagem |
| Reposições e custos | Quantidade mensal e custo por reposição ainda não informados |

Se perdas e volumes se referirem aos mesmos pacotes e períodos, os extremos informados correspondem a **3,75% a 6,67%** do volume. Essa faixa é um cálculo a partir do relato. Faltam medições por turno e dados de reposição para estimar impacto financeiro. Para avaliar inspeção integral, dividir os segundos disponíveis para inspeção pelo volume do turno e comparar com os tempos de captura, inferência e decisão humana.

Na próxima coleta, alternar aprovadas e recusadas dentro da sessão, incluir as situações de baixa selagem e de derretimento já observadas e anotar produto, tipo de embalagem e método de fechamento. Trabalhar com amostras cuja condição foi conferida antes da avaliação.

## Bases externas

- **GoodsAD.** `food_package` contém 540 normais de treino, 253 normais de teste e 230 defeituosas (144 anomalias de superfície e 86 pacotes abertos). `food_box` é uma alternativa para caixas. O repositório inclui GPL-3.0. Antes de redistribuir os arquivos hospedados separadamente, confirmar com os autores a abrangência dessa licença. A Tabela IV do artigo mede 74,2% de AUROC de imagem para PatchCore-100% em `food_package`, o menor valor entre as seis categorias para esse método. O link oficial do OneDrive abriu uma tela de autenticação e o espelho Baidu não estava acessível na auditoria. [Dados](https://github.com/jianzhang96/GoodsAD) · [Licença](https://github.com/jianzhang96/GoodsAD/blob/main/LICENSE) · [Artigo](https://arxiv.org/html/2307.04956#S4)
- **Anomalib.** Comparar PatchCore com MobileNetV2 nos mesmos grupos. Ajustar a memória somente com aprovadas do treino e calibrar o limiar na validação. EfficientAD é uma alternativa. WinCLIP pode ser avaliado com zero ou poucas referências e AnomalyDINO com poucas referências aprovadas. [Modelos](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/) · [Apache-2.0](https://github.com/open-edge-platform/anomalib/blob/main/LICENSE)
- **Roboflow.** O projeto de classificação *Damaged Package Detection* lista 1.000 imagens e BY-NC-SA 4.0, porém registra zero versões exportáveis. Seu domínio é o de caixas e suas classes exigiriam revisão antes de um experimento binário. [Projeto](https://universe.roboflow.com/work-2h96a/damaged-package-detection-1yq4c)
- **Kaggle.** *Industrial Quality Control of Packages*, v2, GPL 2 conforme metadados da plataforma. As vistas simuladas superior e lateral ficam no mesmo grupo por número de série. Avaliação de classificação de imagem separada da detecção de objetos do artigo de Shahin et al. São 200 imagens por classe e 100 números de série por classe. A divisão em seed 42 deixou 342 imagens para as dobras e 58 para confirmação, com zero sobreposição de grupos. [Conjunto](https://www.kaggle.com/datasets/christianvorhemus/industrial-quality-control-of-packages) · [Metadados](https://www.kaggle.com/api/v1/datasets/view/christianvorhemus/industrial-quality-control-of-packages)

### Reprodução com a base pública

Baixe a versão 2 do Kaggle e extraia as pastas `intact` e `damaged` em `data/raw/kaggle`.

```powershell
python src/prepare_kaggle.py --images data/raw/kaggle --out data/raw/kaggle_meta.csv
python src/prepare_data.py --metadata data/raw/kaggle_meta.csv --images data/raw/kaggle --out data/raw/kaggle_splits
$kaggleArgs = @("--base", "Kaggle-v2", "--metadata", "data/raw/kaggle_meta.csv", "--images", "data/raw/kaggle", "--splits", "data/raw/kaggle_splits/splits.csv", "--epochs", "1", "--size", "224", "--cache-frozen")
python src/cv_train.py @kaggleArgs --mode transfer --out outputs/kaggle_transfer
python src/cv_train.py @kaggleArgs --mode finetune --out outputs/kaggle_finetune --final

```

O piloto em CPU fixa uma época por dobra, usa letterbox de 224 px e reutiliza ativações dos blocos congelados, sem augmentation. O fine-tuning foi escolhido para o teste confirmatório antes da leitura dos resultados. A execução exploratória inicial em 320 px foi interrompida devido ao tempo em CPU e não permite comparar tamanhos. Para usar a aplicação, aponte `INSPECAO_MODEL_DIR` a `outputs/kaggle_finetune/model`.

## Reprodução com a base própria

As 224 imagens originais estão referenciadas pelo [metadata](../data/metadata.csv). As 200 recusadas vieram de 22 fotos e 7 vídeos, com 178 quadros extraídos. As 24 aprovadas vieram de `anexos.zip`. As 53 fontes foram agrupadas visualmente em 21 grupos provisórios, sendo seis aprovados e 15 recusados. Os 21 grupos são aproximações, pois algumas cenas contêm vários pacotes. As vistas de Praieira de dias diferentes foram mantidas juntas por incerteza quanto à identidade física. O [registro de fontes](../data/fontes.csv) mantém a relação completa entre origem e grupo.

As imagens ficam fora do Git. Coloque as 200 imagens originais em `data/raw/` e as 24 do ZIP em `data/raw/integras/`, preservando os nomes originais. A avaliação limita cada grupo a quatro imagens e mantém todas as fontes relacionadas na mesma partição.

```powershell
python src/prepare_data.py --metadata data/metadata.csv --images data/raw --out data/raw/own_splits --max-per-group 4
$ownArgs = @("--metadata", "data/metadata.csv", "--images", "data/raw", "--splits", "data/raw/own_splits/splits.csv", "--epochs", "1", "--size", "224", "--cache-frozen")
python src/cv_train.py @ownArgs --mode transfer --out outputs/propria_transfer
python src/cv_train.py @ownArgs --mode finetune --out outputs/propria_finetune --final
# Comparação em ambiente separado, com Anomalib 2.2.0 e requests instalados.
python src/patchcore_eval.py --splits data/raw/own_splits/splits.csv --images data/raw --size 224 --out outputs/propria_patchcore --final
$env:INSPECAO_MODEL_DIR = "outputs/propria_finetune/model"
python -m streamlit run app.py
```

## Resultados da base própria

A base própria é a avaliação principal da E3. O piloto limitou cada grupo a quatro imagens. Foram usadas **47 imagens de 18 grupos** na validação cruzada de cinco dobras e **9 imagens de três grupos** no teste reservado. Um único grupo íntegro entrou no teste. O recorte limita a generalização e explica por que o teste ficou abaixo da meta inicial de cerca de 30 imagens.

### Validação cruzada a partir das predições fora da dobra

| Método | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|
| Classe majoritária | 68,1% | 100,0% | 0,0% | 50,0% |
| Histograma RGB + LogReg | 70,2% | 100,0% | 6,7% | 67,1% |
| MobileNetV2 Transfer | 68,1% | 100,0% | 0,0% | 42,5% |
| MobileNetV2 Fine-tuning | 68,1% | 96,9% | 6,7% | 45,8% |
| PatchCore | 68,1% | 100,0% | 0,0% | 64,6% |

IC95% do fine-tuning em 2.000 reamostragens de grupos, com limiar fixado nas predições de validação (0.3834): AUROC de 17,7% a 74,1%, recall de 90,6% a 100,0%, especificidade de 0,0% a 18,8%. O alvo de recall de 95% seleciona o limiar, portanto a especificidade e o AUROC ajudam a distinguir o desempenho nesse regime. O AUROC do baseline de histograma na validação foi 67,1%. Os registros mostram as aprovadas em janelas diferentes das recusadas. Cor, embalagem, enquadramento e origem de captura podem estar associados ao rótulo.

### Confirmação no teste reservado

| Método | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|
| Classe majoritária | 55,6% | 100,0% | 0,0% | 50,0% |
| Histograma RGB + LogReg | 55,6% | 100,0% | 0,0% | 95,0% |
| MobileNetV2 Fine-tuning | 55,6% | 100,0% | 0,0% | 100,0% |
| PatchCore | 55,6% | 100,0% | 0,0% | 10,0% |

A MobileNetV2 Fine-tuning registrou 5 verdadeiros positivos, 0 verdadeiros negativos, 4 falsos positivos e 0 falsos negativos. As métricas usam o limiar binário. O rótulo REVISAR e sua faixa pertencem à apresentação ao operador. Os CSVs por estrato ficam em [outputs/propria_finetune](../outputs/propria_finetune). No metadata, `tipo_dano` e `origem_dano` estão vazios nas recusadas e todos os materiais foram marcados como plástico. Dispositivo é uma descrição de proveniência, sem identificação do aparelho. Isso impede atribuir erros a um defeito, material ou modelo de celular específicos.

PatchCore usou somente aprovadas das dobras de treino, camadas 2 e 3 da ResNet18 e coreset de 1%. Seu AUROC de validação teve IC95% de 36,9% a 85,4%. Os mapas de anomalia foram gerados para amostras do teste. [Métricas do PatchCore](../outputs/propria_patchcore/results.json)

A verificação automatizada reproduziu os escores do checkpoint nas 9 imagens do teste. A mediana de pré-processamento e inferência foi 234 ms em CPU. Essa medição começa com o arquivo aberto e não inclui captura, upload ou decisão humana. [Evidência da verificação](../outputs/propria_finetune/app_benchmark.json)

O aplicativo retornou 7 RECUSADA e 2 REVISAR nesse teste automatizado. Nenhuma foto recebeu APROVADA. Nos nove mapas Grad-CAM da base própria, a imagem `bolacha_adriao_016.jpg` teve ativação concentrada na embalagem, enquanto `bolacha_adriao_015.jpg` também mostrou ativação sobre o suporte abaixo do pacote. Entre os falsos positivos, o modelo destacou áreas da arte e do fundo em várias vistas do único pacote íntegro de teste. As ativações e o desempenho do histograma reforçam a necessidade de controlar o cenário de captura. O AUROC de 100% no teste próprio vem de apenas três grupos e coexistiu com especificidade de 0% no limiar operacional.

## Resultados do piloto

### Validação cruzada

| Método | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|
| Majoritária | 50,3% | 100,0% | 0,0% | 49,5% |
| Histograma RGB + LogReg | 52,3% | 95,9% | 8,2% | 62,1% |
| MobileNetV2 Transfer | 52,3% | 95,3% | 8,8% | 55,3% |
| MobileNetV2 Fine-tuning | 52,3% | 95,9% | 8,2% | 58,3% |

Os limiares vêm das predições fora da dobra. No fine-tuning, o limiar foi 0.4182, com IC95% por 2.000 reamostragens de embalagens de AUROC 51,3% a 65,4%, recall 92,8% a 98,4%, especificidade 4,2% a 13,2%. O desempenho nessa validação também reflete a calibração do limiar nas mesmas predições. A confirmação abaixo usa dados reservados.

### Teste reservado

| Método | Acurácia | Recall RECUSADA | Especificidade | AUROC |
|---|---:|---:|---:|---:|
| Majoritária | 48,3% | 100,0% | 0,0% | 50,0% |
| Histograma RGB + LogReg | 50,0% | 100,0% | 3,3% | 58,0% |
| MobileNetV2 Fine-tuning | 53,4% | 75,0% | 33,3% | 59,2% |

A matriz da MobileNetV2 teve 21 recusadas detectadas, 7 recusadas perdidas, 20 aprovações sinalizadas incorretamente e 10 aprovações corretas. O recall caiu de 95,9% na validação para 75,0% no teste. O piloto indica que o limiar ainda exige supervisão humana e que o modelo precisa de mais desenvolvimento para o uso proposto.

A câmera lateral teve 6 falsos negativos e 6 falsos positivos em 29 imagens. A câmera de topo teve 1 falso negativo e 14 falsos positivos em 29 imagens. Há uma única origem sintética, um único material cadastrado e nenhum subtipo de dano na base Kaggle. Esses estratos apenas descrevem o lote. A diferença por vista continua sendo um sinal para a coleta e a avaliação.

Exemplos do conjunto de confirmação, identificados pelo caminho relativo no ZIP Kaggle.

- Acerto em recusada. `damaged/side/0163723873967_side.png`, escore de recusa 46,4%.
- Falso negativo. `damaged/side/0185973818825_side.png`, escore de recusa 40,0%.
- Falso positivo. `intact/side/0485110247997_side.png`, escore de recusa 44,2%.

As métricas por dobra, IC95%, predições e erros por estrato estão em [transfer](../outputs/kaggle_transfer/results.json), [fine-tuning](../outputs/kaggle_finetune/results.json) e [teste reservado](../outputs/kaggle_finetune/test_results.json).

Foram gerados 12 mapas Grad-CAM. A inspeção de exemplos laterais mostrou ativação forte na esteira e em regiões fora da caixa, inclusive no acerto `0163723873967_side.png` e no falso negativo `0387573503409_side.png`. Os mapas sugerem que o fundo e o posicionamento influenciam o escore. Essa evidência converge com o AUROC de 62,1% do histograma RGB na validação. O passo seguinte é controlar o enquadramento e intercalar as classes durante a captura.

## Validação de uso

1. Confirmar com o proprietário os defeitos que motivam recusa, as reposições mensais, o custo por reposição, o volume produzido por dia e o tempo disponível para inspeção por turno. Registrar a autorização escrita e seu escopo de uso, armazenamento e compartilhamento. Guardar referência e data, com o documento em local privado.
2. Com pelo menos um representante do público-alvo, usar embalagens autorizadas de condição conhecida. Registrar o papel do participante, dispositivo, iluminação e se a captura foi por câmera ou upload.
3. Para cada pacote, clicar em **Iniciar novo pacote** antes de posicioná-lo, capturar ou enviar a foto, clicar em **Inspecionar** e interpretar a decisão. O log mede do início da tarefa até a conclusão da inferência. Cronometrar também até a conclusão da decisão humana, inclusive nos casos REVISAR.
4. Registrar resultado esperado, decisão do app, decisão do operador, tempo total, dificuldades e comentário do participante. Resumir os tempos por pacote, os casos de revisão e o feedback. Comparar a capacidade por turno com o volume informado para decidir entre inspeção integral e amostragem.

| Data | Pacote anonimizado | Condição conferida | Saída do app | Decisão do operador | Tempo até saída (s) | Tempo até decisão (s) | Dificuldade observada |
|---|---|---|---|---|---:|---:|---|

## Versionamento e alinhamento

O PR da E3 deve incluir o código, o inventário, as instruções e as evidências experimentais. O alinhamento com o professor inclui uma execução ponta a ponta e a situação da validação de uso. Os dados próprios completos e os pesos ficam fora do Git.

Os experimentos foram executados em Windows com Python 3.12.10, PyTorch 2.5.1 CPU e torchvision 0.20.1. A alternativa de resolução maior, a coleta com as classes intercaladas e a validação com o operador são os ajustes prioritários antes da apresentação final.
