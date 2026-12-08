"""Dupla rotulagem e κ de Cohen (D5).

1) Sorteio: python src/kappa.py sortear --n 40 --out dist/dupla_rotulagem
   Copia 40 imagens (estratificadas por classe, no máximo 3 por grupo) e cria planilha_segundo_rotulador.csv
   SEM os rótulos atuais. O segundo rotulador preenche a coluna `rotulo` com aprovada, recusada ou a_inspecionar.
2) Cálculo: python src/kappa.py calcular --planilha dist/dupla_rotulagem/planilha_segundo_rotulador.csv
   Compara com data/metadata_padronizado.csv e imprime concordância, κ e a matriz.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

CLASSES = ["aprovada", "recusada", "a_inspecionar"]


def sortear(a):
    meta = pd.read_csv(a.metadata, dtype=str, keep_default_na=False)
    por_grupo = meta.groupby("id_embalagem", group_keys=False).apply(
        lambda g: g.sample(min(len(g), 3), random_state=a.seed))
    cotas = (por_grupo["classe"].value_counts(normalize=True) * a.n).round().astype(int)
    amostra = pd.concat([por_grupo[por_grupo["classe"] == c].sample(min(k, (por_grupo["classe"] == c).sum()),
                                                                   random_state=a.seed) for c, k in cotas.items()])
    amostra = amostra.sample(frac=1, random_state=a.seed)
    destino = a.out / "imagens"
    destino.mkdir(parents=True, exist_ok=True)
    for arq in amostra["arquivo"]:
        shutil.copy2(a.images / arq, destino / arq)
    amostra[["arquivo"]].assign(rotulo="", tipo_dano="", observacao="").to_csv(
        a.out / "planilha_segundo_rotulador.csv", index=False)
    print(f"{len(amostra)} imagens em {destino}; distribuição: {amostra['classe'].value_counts().to_dict()}")


def calcular(a):
    meta = pd.read_csv(a.metadata, dtype=str, keep_default_na=False)[["arquivo", "classe"]]
    seg = pd.read_csv(a.planilha, dtype=str, keep_default_na=False)
    seg = seg[seg["rotulo"].str.strip() != ""].merge(meta, on="arquivo", how="inner")
    r1, r2 = seg["classe"], seg["rotulo"].str.strip().str.lower()
    k = cohen_kappa_score(r1, r2, labels=CLASSES)
    print(f"imagens comparadas: {len(seg)}; concordância: {(r1 == r2).mean():.1%}; kappa de Cohen: {k:.3f}")
    print(pd.DataFrame(confusion_matrix(r1, r2, labels=CLASSES),
                       index=[f"1º {c}" for c in CLASSES], columns=[f"2º {c}" for c in CLASSES]))
    print(seg.loc[r1 != r2, ["arquivo", "classe", "rotulo"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=["sortear", "calcular"])
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata_padronizado.csv"))
    ap.add_argument("--images", type=Path, default=Path("data/raw/padronizado"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("dist/dupla_rotulagem"))
    ap.add_argument("--planilha", type=Path, default=Path("dist/dupla_rotulagem/planilha_segundo_rotulador.csv"))
    a = ap.parse_args()
    sortear(a) if a.acao == "sortear" else calcular(a)


if __name__ == "__main__":
    main()
