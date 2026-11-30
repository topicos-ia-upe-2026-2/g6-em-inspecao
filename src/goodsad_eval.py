"""Teste externo do checkpoint da E3 em uma amostra fixa de GoodsAD food_package."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from cv_train import DS, predict
from gradcam import load_model
from metrics import jsonable
from stats_utils import auc, bootstrap_ci, metrics_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/propria_finetune/model"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    rows = []
    for file in manifest["arquivos"]:
        kind, name = file.split("/")
        if kind not in {"good", "broken", "surface_anomaly"} or Path(name).name != name:
            parser.error(f"Caminho ou categoria inválida no manifesto: {file}")
        rows.append({"arquivo": file, "tipo_dano": kind, "id_embalagem": name.split("_")[0],
                     "y": int(kind != "good")})
    data = pd.DataFrame(rows)
    if data["arquivo"].duplicated().any() or data["y"].nunique() != 2:
        parser.error("A amostra precisa de arquivos únicos e das duas classes.")

    device = torch.device("cpu")
    model = load_model(args.model_dir / "best.pt")
    loader = DataLoader(DS(data, args.images, config["tamanho"], False), batch_size=8)
    data["prob"], _, _ = predict(model, loader, device)
    threshold = config["limiar"]
    lo, hi, valid = bootstrap_ci(data, lambda rows: auc(rows["y"], rows["prob"]))
    report = {
        "revision": manifest["revision"], "limiar_fixo": threshold,
        "auc": auc(data["y"], data["prob"]), "ic95_auc_por_produto": [lo, hi, valid],
        **metrics_at(data["y"], data["prob"], threshold),
        "por_categoria": {
            category: metrics_at(group["y"], group["prob"], threshold)
            for category, group in data.groupby("tipo_dano")
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "preds.csv", index=False)
    (args.out / "results.json").write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
