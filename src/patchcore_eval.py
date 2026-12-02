"""Compara PatchCore com a MobileNetV2 nas partições agrupadas da E3."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from cv_train import DS, set_seed
from metrics import jsonable
from stats_utils import auc, bootstrap_ci, metrics_at, threshold_for_recall


def fit(model, train, args, device):
    normal = train[train["y"] == 0]
    if normal.empty:
        raise ValueError("O treino do PatchCore exige embalagens aprovadas.")
    model.train()
    model.feature_extractor.eval()
    for images, _ in DataLoader(DS(normal, args.images, args.size, False), batch_size=8):
        model(images.to(device))
    model.subsample_embedding(sampling_ratio=0.01)
    model.eval()


def score(model, frame, args, device, save_maps=False):
    loader = DataLoader(DS(frame, args.images, args.size, False), batch_size=8)
    scores = []
    for images, _ in loader:
        result = model(images.to(device))
        if save_maps and not scores:
            from matplotlib import colormaps

            for index, anomaly in enumerate(result.anomaly_map.cpu().numpy()):
                heat = anomaly.squeeze()
                intensity = (heat - heat.min()) / max(float(np.ptp(heat)), 1e-8)
                rgb = (colormaps["inferno"](intensity)[..., :3] * 255).astype(np.uint8)
                name = Path(frame.iloc[index]["arquivo"]).stem
                Image.fromarray(rgb).save(args.out / f"heatmap_{name}.png")
        scores.extend(result.pred_score.detach().cpu().flatten().tolist())
    return frame.assign(prob=scores)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--size", default=320, type=int)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    set_seed(args.seed)
    frame = pd.read_csv(args.splits, dtype={"id_embalagem": str})
    if (frame["id_embalagem"].isna().any()
            or not frame["classe"].isin(["aprovada", "recusada"]).all()
            or not frame["split"].isin(["train", "val", "test"]).all()
            or (frame.groupby("id_embalagem")["split"].nunique() > 1).any()):
        parser.error("Confira as classes e a separação por embalagem no CSV.")
    frame["y"] = (frame["classe"] == "recusada").astype(int)
    dev = frame[frame["split"] != "test"]
    test = frame[frame["split"] == "test"]
    args.out.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PatchcoreModel(backbone="resnet18.tv_in1k", layers=["layer2", "layer3"]).to(device)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
    predictions = []
    for fold, (train, val) in enumerate(folds.split(dev, dev["y"], dev["id_embalagem"]), 1):
        fit(model, dev.iloc[train], args, device)
        predictions.append(score(model, dev.iloc[val], args, device).assign(fold=fold))
        print(f"Dobra {fold}/5")
    oof = pd.concat(predictions, ignore_index=True)
    threshold, _, _ = threshold_for_recall(oof["y"], oof["prob"])
    lo, hi, valid = bootstrap_ci(oof, lambda rows: auc(rows["y"], rows["prob"]), seed=args.seed)
    results = {
        "backbone": "resnet18.tv_in1k",
        "coreset": 0.01,
        "tamanho": args.size,
        "seed": args.seed,
        "limiar": threshold,
        "validacao": {"auc": auc(oof["y"], oof["prob"]), **metrics_at(oof["y"], oof["prob"], threshold)},
        "ic95_auc_por_embalagem": [lo, hi, valid],
    }
    oof.to_csv(args.out / "preds.csv", index=False)
    if args.final:
        if test["y"].nunique() != 2:
            parser.error("O teste deve conter as duas classes.")
        fit(model, dev, args, device)
        held_out = score(model, test, args, device, save_maps=True)
        held_out.to_csv(args.out / "test_preds.csv", index=False)
        results["teste"] = {"auc": auc(held_out["y"], held_out["prob"]),
                            **metrics_at(held_out["y"], held_out["prob"], threshold)}
    report = json.dumps(jsonable(results), indent=2)
    (args.out / "results.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
