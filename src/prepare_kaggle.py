"""Gera o metadata para Industrial Quality Control of Packages (Kaggle, v2)."""
import argparse
import re
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.images.rglob("*.png")):
        match = re.fullmatch(r"(.+)_(top|side)", path.stem, re.IGNORECASE)
        parts = {part.lower() for part in path.relative_to(args.images).parts[:-1]}
        classes = parts.intersection({"intact", "damaged"})
        if not match or len(classes) != 1:
            continue
        serial, view = match.groups()
        damaged = "damaged" in classes
        rows.append({
            "arquivo": path.relative_to(args.images).as_posix(),
            "id_embalagem": serial,
            "classe": "recusada" if damaged else "aprovada",
            "tipo_embalagem": "papel",
            "tipo_dano": "",
            "origem_dano": "sintetico" if damaged else "",
            "dispositivo": f"camera_virtual_{view.lower()}",
            "responsavel": "Christian Vorhemus",
            "sessao": "blender",
        })
    frame = pd.DataFrame(rows)
    if (len(frame) != 400 or frame["id_embalagem"].nunique() != 200
            or not frame.groupby("id_embalagem").size().eq(2).all()
            or not frame.groupby("id_embalagem")["classe"].nunique().eq(1).all()):
        parser.error("Esperadas 400 imagens em 200 pares top/side da mesma classe.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(frame.groupby("classe")["id_embalagem"].agg(["size", "nunique"]))


if __name__ == "__main__":
    main()
