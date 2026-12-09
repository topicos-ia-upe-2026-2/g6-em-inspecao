# Relatório da divisão dos dados (seed=42)

## Imagens por conjunto e classe

| Conjunto | Imagens | % | aprovada | recusada | Embalagens (grupos) |
|---|---|---|---|---|---|
| train | 149 | 60.1% | 36 | 113 | 21 |
| val | 48 | 19.4% | 6 | 42 | 3 |
| test | 51 | 20.6% | 6 | 45 | 3 |

## Tipo de embalagem por conjunto e classe

| Conjunto | Classe | plastico | papel |
|---|---|---|---|
| train | aprovada | 36 | 0 |
| train | recusada | 113 | 0 |
| val | aprovada | 6 | 0 |
| val | recusada | 42 | 0 |
| test | aprovada | 6 | 0 |
| test | recusada | 45 | 0 |

## Checagem de vazamento

- Embalagens em mais de um conjunto: **0** (esperado: 0)

## Avisos

- 3 imagem(ns) na pasta sem linha no metadata (ignoradas): ['e3_intact.jpg', 'e3_original.jpg', 'e3_review.jpg']...
- 4 sessao(oes) com uma unica classe
- 200 imagem(ns) com sessao desconhecida
- classes desbalanceadas: 81% recusada
- tipo 'plastico' desbalanceado entre classes (risco de o modelo aprender o material)
