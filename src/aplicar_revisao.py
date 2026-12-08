"""Aplica a revisão visual de rótulos (D9) ao metadata padronizado.

Cada linha de --revisao tem um alvo (id_embalagem ou nome de arquivo), a classe, o tipo_dano e o motivo.
Regras por grupo não alteram quadros já marcados como a_inspecionar por falta de nitidez;
regras por arquivo têm precedência sobre as de grupo. Grava a coluna `revisao` com o motivo.

Exemplo:
    python src/aplicar_revisao.py --metadata data/metadata_padronizado.csv --revisao data/revisao_rotulos.csv
"""
import argparse
from pathlib import Path

import pandas as pd


def aplicar(meta, rev):
    meta = meta.copy()
    meta["revisao"] = meta.get("revisao", pd.Series("", index=meta.index)).fillna("")
    por_arquivo = rev["alvo"].str.endswith(".jpg")
    for _, r in pd.concat([rev[~por_arquivo], rev[por_arquivo]]).iterrows():
        if r["alvo"].endswith(".jpg"):
            m = meta["arquivo"] == r["alvo"]
        else:
            m = (meta["id_embalagem"] == r["alvo"]) & ~meta["criterio_extracao"].fillna("").str.contains(
                "abaixo_da_nitidez|nitidez<")
        if not m.any():
            raise SystemExit(f"alvo sem correspondência: {r['alvo']}")
        meta.loc[m, ["classe", "tipo_dano", "revisao"]] = [r["classe"], r["tipo_dano"], r["motivo"]]
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata_padronizado.csv"))
    ap.add_argument("--revisao", type=Path, default=Path("data/revisao_rotulos.csv"))
    a = ap.parse_args()
    meta = pd.read_csv(a.metadata, dtype=str, keep_default_na=False)
    rev = pd.read_csv(a.revisao, dtype=str, keep_default_na=False)
    antes = meta["classe"].value_counts().to_dict()
    novo = aplicar(meta, rev)
    novo.to_csv(a.metadata, index=False)
    print("antes:", antes)
    print("depois:", novo["classe"].value_counts().to_dict())
    print(novo[novo["classe"] == "recusada"]["tipo_dano"].replace("", "(vazio)").value_counts().to_dict())


if __name__ == "__main__":
    main()
