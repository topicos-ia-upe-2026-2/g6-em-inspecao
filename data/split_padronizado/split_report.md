# Relatório da divisão dos dados (seed=42)

## Imagens por conjunto e classe

| Conjunto | Imagens | % | aprovada | recusada | Embalagens (grupos) |
|---|---|---|---|---|---|
| train | 74 | 62.7% | 39 | 35 | 15 |
| val | 17 | 14.4% | 11 | 6 | 3 |
| test | 27 | 22.9% | 21 | 6 | 5 |

## Tipo de embalagem por conjunto e classe

| Conjunto | Classe | plastico | papel |
|---|---|---|---|
| train | aprovada | 39 | 0 |
| train | recusada | 35 | 0 |
| val | aprovada | 11 | 0 |
| val | recusada | 6 | 0 |
| test | aprovada | 21 | 0 |
| test | recusada | 6 | 0 |

## Checagem de vazamento

- Embalagens em mais de um conjunto: **0** (esperado: 0)

## Avisos

- 2 sessao(oes) com uma unica classe
- 56 imagem(ns) com sessao desconhecida
- classes desbalanceadas: 26% recusada
- tipo 'plastico' desbalanceado entre classes (risco de o modelo aprender o material)
- 63 imagem(ns) em a_inspecionar, fora da divisão binária
