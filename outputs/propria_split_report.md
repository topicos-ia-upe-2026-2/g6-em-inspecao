# Relatório da divisão dos dados (seed=42)

## Imagens por conjunto e classe

| Conjunto | Imagens | % | aprovada | recusada | Embalagens (grupos) |
|---|---|---|---|---|---|
| train | 38 | 67.9% | 11 | 27 | 15 |
| val | 9 | 16.1% | 4 | 5 | 3 |
| test | 9 | 16.1% | 4 | 5 | 3 |

## Tipo de embalagem por conjunto e classe

| Conjunto | Classe | plastico | papel |
|---|---|---|---|
| train | aprovada | 11 | 0 |
| train | recusada | 27 | 0 |
| val | aprovada | 4 | 0 |
| val | recusada | 5 | 0 |
| test | aprovada | 4 | 0 |
| test | recusada | 5 | 0 |

## Checagem de vazamento

- Embalagens em mais de um conjunto: **0** (esperado: 0)

## Avisos

- 3 imagem(ns) na pasta sem linha no metadata (ignoradas): ['e3_intact.jpg', 'e3_original.jpg', 'e3_review.jpg']...
- 3 sessao(oes) com uma unica classe
- 200 imagem(ns) com sessao desconhecida
- classes desbalanceadas: 89% recusada
- tipo 'plastico' desbalanceado entre classes (risco de o modelo aprender o material)
