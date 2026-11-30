"""Avalia WinCLIP e AnomalyDINO nas dobras agrupadas da E3."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.transforms.functional import to_tensor

from cv_train import DS, set_seed
from metrics import jsonable
from preprocess import letterbox
from stats_utils import auc, bootstrap_ci, metrics_at, threshold_for_recall


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["winclip", "anomalydino"], required=True)
    parser.add_argument("--shots", type=int, required=True)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.shots < 0 or (args.model == "anomalydino" and args.shots == 0):
        parser.error("O número de referências é inválido para o modelo escolhido.")

    seed = 42
    set_seed(seed)
    data = pd.read_csv(args.splits, dtype={"id_embalagem": str})
    if (data["id_embalagem"].isna().any()
            or not data["classe"].isin(["aprovada", "recusada"]).all()
            or not data["split"].isin(["train", "val", "test"]).all()
            or (data.groupby("id_embalagem")["split"].nunique() > 1).any()):
        parser.error("Confira as classes e a separação por embalagem no CSV.")
    data = data[data["split"] != "test"].reset_index(drop=True)
    data["y"] = (data["classe"] == "recusada").astype(int)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "winclip":
        from anomalib.models.image.winclip.torch_model import WinClipModel

        size = 240
        model = WinClipModel(class_name="food package", apply_transform=True).to(device).eval()
        images = []
        for name in data["arquivo"]:
            with Image.open(args.images / name) as image:
                images.append(to_tensor(letterbox(image, size)))
    else:
        from anomalib.models.image.anomaly_dino.torch_model import AnomalyDINOModel

        size = 252
        model = AnomalyDINOModel().to(device).eval()
        images = [image for image, _ in DS(data, args.images, size, False)]

    predictions = []
    references = {}
    for fold, (train, val) in enumerate(folds.split(data, data["y"], data["id_embalagem"]), 1):
        normal = data.iloc[train].query("y == 0").drop_duplicates("id_embalagem")
        if len(normal) < args.shots:
            parser.error(f"Dobra {fold} tem apenas {len(normal)} grupos aprovados no treino.")
        selected = normal.sample(args.shots, random_state=seed + fold)
        references[str(fold)] = selected["id_embalagem"].tolist()
        if args.shots:
            examples = torch.stack([images[i] for i in selected.index]).to(device)
            if args.model == "winclip":
                model.setup(reference_images=examples)
            else:
                model.train()
                model(examples)
                model.fit()
                model.eval()
        scores = []
        for offset in range(0, len(val), 2):
            batch = torch.stack([images[i] for i in val[offset:offset + 2]]).to(device)
            scores.extend(model(batch).pred_score.cpu().flatten().tolist())
        predictions.append(data.iloc[val].assign(prob=scores, fold=fold))
        print(f"Dobra {fold}/5", flush=True)

    oof = pd.concat(predictions, ignore_index=True)
    threshold, _, _ = threshold_for_recall(oof["y"], oof["prob"])
    lo, hi, valid = bootstrap_ci(oof, lambda rows: auc(rows["y"], rows["prob"]), seed=seed)
    results = {
        "modelo": args.model, "referencias_por_dobra": references, "tamanho": size, "seed": seed,
        "limiar": threshold, "ic95_auc_por_embalagem": [lo, hi, valid],
        "validacao": {"auc": auc(oof["y"], oof["prob"]), **metrics_at(oof["y"], oof["prob"], threshold)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.out / "preds.csv", index=False)
    (args.out / "results.json").write_text(json.dumps(jsonable(results), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
