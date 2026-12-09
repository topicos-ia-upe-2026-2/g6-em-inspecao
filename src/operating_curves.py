"""Curvas de operação a partir das previsões fora da dobra (validação cruzada).

Gera recall x especificidade, taxa de sinalização na linha para uma prevalência de defeitos
informada e a carga da faixa REVISAR. Não usa o teste reservado.

Exemplo:
    python src/operating_curves.py --run outputs/propria_finetune_2026-12-05 --prevalencia 0.05
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pontos(y, p, limiares):
    pos, neg = y == 1, y == 0
    rec = np.array([(p[pos] >= t).mean() for t in limiares])
    esp = np.array([(p[neg] < t).mean() for t in limiares])
    return rec, esp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--prevalencia", type=float, default=0.05,
                    help="fração de pacotes com defeito na linha (150-200 de 3.000-4.000 por dia = ~5%%)")
    ap.add_argument("--pacotes", type=int, default=3500, help="pacotes por dia")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.run / "operacao"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.run / "preds.csv")
    cfg = json.loads((a.run / "model" / "config.json").read_text(encoding="utf-8"))
    y, p = df["y"].to_numpy(), df["prob"].to_numpy()
    lim, margem, prev = cfg["limiar"], cfg.get("margem_revisar", 0.10), a.prevalencia

    ts = np.linspace(0, 1, 201)
    rec, esp = pontos(y, p, ts)
    sinal = prev * rec + (1 - prev) * (1 - esp)  # fração dos pacotes que o app manda separar

    def no_ponto(t):
        r, e = pontos(y, p, [t])
        r, e = float(r[0]), float(e[0])
        s = prev * r + (1 - prev) * (1 - e)
        return {"limiar": round(t, 4), "recall": round(r, 4), "especificidade": round(e, 4),
                "taxa_sinalizacao": round(s, 4), "pacotes_sinalizados_dia": round(s * a.pacotes),
                "defeitos_nao_detectados_dia": round(prev * (1 - r) * a.pacotes, 1)}

    # Faixa REVISAR: fração das imagens com |p - limiar| <= margem, ponderada pela prevalência.
    banda = np.abs(p - lim) <= margem
    revisar = prev * banda[y == 1].mean() + (1 - prev) * banda[y == 0].mean()
    resumo = {
        "fonte": "previsões fora da dobra (validação cruzada), n=%d" % len(df),
        "prevalencia": prev, "pacotes_dia": a.pacotes,
        "limiar_atual": no_ponto(lim),
        "limiar_0.5": no_ponto(0.5),
        "faixa_revisar": {"margem": margem, "fracao_imagens_recusadas": round(float(banda[y == 1].mean()), 4),
                          "fracao_imagens_aprovadas": round(float(banda[y == 0].mean()), 4),
                          "pacotes_revisar_dia": round(revisar * a.pacotes)},
    }
    (out / "operacao.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"limiar": ts, "recall": rec, "especificidade": esp, "taxa_sinalizacao": sinal}).to_csv(
        out / "curva_operacao.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(1 - esp, rec, color="#2a6fdb", lw=2)
    r0, e0 = pontos(y, p, [lim])
    ax[0].scatter(1 - e0, r0, color="#d1495b", zorder=3, label=f"limiar {lim:.2f}")
    ax[0].set(xlabel="1 − especificidade (aprovadas sinalizadas)", ylabel="recall de RECUSADA",
              title="Recall × especificidade (fora da dobra)")
    ax[0].legend(loc="lower right"); ax[0].grid(alpha=.3)
    ax[1].plot(ts, sinal * 100, color="#2a6fdb", lw=2, label="pacotes sinalizados")
    ax[1].plot(ts, rec * 100, color="#888", lw=1.5, ls="--", label="recall de RECUSADA")
    ax[1].axvline(lim, color="#d1495b", ls=":", label=f"limiar {lim:.2f}")
    ax[1].set(xlabel="limiar de decisão", ylabel="%", title=f"Taxa de sinalização (defeito = {prev:.0%})")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "curvas_operacao.png", dpi=150)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
