"""Calibra a faixa A INSPECIONAR (D5, opção C) nas previsões fora da dobra.

Regra: p < inferior -> APROVADA; p >= superior -> RECUSADA; entre os dois -> A INSPECIONAR.
O limite inferior é escolhido para que no máximo --max-fn recusadas da validação cruzada
recebam APROVADA automática. O superior é o limiar binário já escolhido (recall >= 0,95).
Grava a faixa no config.json do modelo e um relatório com as matrizes 2 x 3
(rótulo real x decisão) na validação cruzada e no teste reservado.

Exemplo:
    python src/calibrate_band.py --run outputs/propria_finetune_2026-12-05 --max-fn 0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DECISOES = ["APROVADA", "A INSPECIONAR", "RECUSADA"]


def decidir(p, inferior, superior):
    return np.where(p < inferior, "APROVADA", np.where(p >= superior, "RECUSADA", "A INSPECIONAR"))


def resumo(df, inferior, superior):
    d = decidir(df["prob"].to_numpy(), inferior, superior)
    real = np.where(df["y"].to_numpy() == 1, "recusada", "aprovada")
    mat = pd.crosstab(pd.Series(real, name="real"), pd.Series(d, name="decisao")).reindex(
        index=["aprovada", "recusada"], columns=DECISOES, fill_value=0)
    auto = d != "A INSPECIONAR"
    certo = ((d == "APROVADA") & (real == "aprovada")) | ((d == "RECUSADA") & (real == "recusada"))
    return {
        "n": int(len(df)),
        "matriz": {r: {c: int(mat.loc[r, c]) for c in DECISOES} for r in mat.index},
        "recusadas_aprovadas_automaticamente": int(mat.loc["recusada", "APROVADA"]),
        "taxa_encaminhamento_inspecao": round(float((~auto).mean()), 4),
        "acuracia_decisoes_automaticas": round(float(certo[auto].mean()), 4) if auto.any() else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--max-fn", type=int, default=0, help="recusadas aceitas como APROVADA na validação cruzada")
    ap.add_argument("--nao-gravar-config", action="store_true")
    a = ap.parse_args()

    cfg_path = a.run / "model" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    oof = pd.read_csv(a.run / "preds.csv")
    rec = np.sort(oof.loc[oof["y"] == 1, "prob"].to_numpy())
    superior = float(cfg["limiar"])
    inferior = float(min(rec[a.max_fn], superior)) if len(rec) > a.max_fn else superior

    rel = {
        "regra": "p < inferior: APROVADA; p >= superior: RECUSADA; entre os dois: A INSPECIONAR",
        "inferior": round(inferior, 4), "superior": round(superior, 4),
        "criterio": f"no máximo {a.max_fn} recusadas com APROVADA automática nas previsões fora da dobra",
        "validacao_cruzada": resumo(oof, inferior, superior),
    }
    teste = a.run / "test_preds.csv"
    if teste.exists():
        rel["teste_reservado"] = resumo(pd.read_csv(teste), inferior, superior)
    (a.run / "faixa_inspecionar.json").write_text(json.dumps(rel, ensure_ascii=False, indent=2), encoding="utf-8")

    if not a.nao_gravar_config:
        cfg["faixa_inspecionar"] = [round(inferior, 4), round(superior, 4)]
        cfg["faixa_criterio"] = rel["criterio"]
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rel, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
