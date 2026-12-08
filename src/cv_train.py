"""Validação cruzada agrupada (StratifiedGroupKFold, 5 dobras por id_embalagem).
Resultado principal da E3. Gera predições fora-da-dobra, limiar por recall >= 0,95,
IC95% por bootstrap de embalagens e erros por estrato.

Exemplo com a base de 05/12/2026, após gerar a divisão com prepare_data.py:
    python src/cv_train.py --splits data/raw/own_splits_2026-12-05/splits.csv --mode finetune --size 224 --epochs 10 --patience 3 --final --out outputs/propria_finetune_2026-12-05

results.json reúne as métricas fora da dobra e o limiar escolhido.
test_results.json e test_preds.csv registram o teste reservado com esse limiar.
Veja docs/experiments.md para os comandos completos e os resultados medidos.
"""
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.model_selection import StratifiedGroupKFold
from baseline import hist_features
from metrics import jsonable
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from preprocess import FILL, MEAN, STD, letterbox, load_rgb
from stats_utils import auc, bootstrap_ci, errors_by_stratum, metrics_at, threshold_for_recall

STRATA = ["tipo_dano", "tipo_embalagem", "origem_dano", "dispositivo"]
FROZEN_PREFIX = 14

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class DS(Dataset):
    def __init__(self, df, img_dir, size, train):
        self.df, self.dir, self.size = df.reset_index(drop=True), Path(img_dir), size
        aug = [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10, fill=FILL),
               transforms.ColorJitter(0.2, 0.2)] if train else []
        self.tf = transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(letterbox(load_rgb(self.dir / r["arquivo"]), self.size)), int(r["y"])

def build_model(mode):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
    m.classifier[1] = nn.Linear(1280, 2)
    for p in m.features.parameters(): p.requires_grad = False
    if mode == "finetune":
        for b in m.features[14:]:
            for p in b.parameters(): p.requires_grad = True
    return m

def set_train_mode(m, mode):
    m.train()
    if mode == "transfer": m.features.eval()
    else:
        for b in m.features[:14]: b.eval()

@torch.no_grad()
def predict(m, loader, dev, cached=False):
    m.eval(); probs, ys, loss, n = [], [], 0.0, 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = forward(m, x, cached)
        loss += ce(out, y).item(); n += len(y)
        probs += torch.softmax(out, 1)[:, 1].cpu().tolist(); ys += y.cpu().tolist()
    return np.array(probs), np.array(ys), loss / max(n, 1)

def forward(model, x, cached):
    x = x.contiguous(memory_format=torch.channels_last)
    if not cached:
        return model(x)
    x = model.features[FROZEN_PREFIX:](x)
    return model.classifier(x.mean(dim=(2, 3)))


def dataset(frame, args, train, features):
    if features is None:
        return DS(frame, args.images, args.size, train)
    return [(features[name], y) for name, y in zip(frame["arquivo"], frame["y"])]


@torch.no_grad()
def cache_features(frame, args, device):
    model = build_model("transfer").to(device, memory_format=torch.channels_last).eval()
    prefix = model.features[:FROZEN_PREFIX]
    loader = DataLoader(DS(frame, args.images, args.size, False), batch_size=args.batch)
    tensors = []
    for images, _ in loader:
        images = images.to(device, memory_format=torch.channels_last)
        tensors.extend(prefix(images).cpu().unbind())
    return dict(zip(frame["arquivo"], tensors))


def fit(mode, tr_df, va_df, a, dev, epochs_fixed=None, features=None):
    m = build_model(mode).to(dev, memory_format=torch.channels_last)
    lr = a.lr_transfer if mode == "transfer" else a.lr_finetune
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    peso = None
    if a.class_weights:  # pesos inversos à frequência das classes no treino (D4)
        n_rec = int((tr_df["classe"] == "recusada").sum()); n_apr = len(tr_df) - n_rec
        peso = torch.tensor([len(tr_df) / (2 * max(n_apr, 1)), len(tr_df) / (2 * max(n_rec, 1))],
                            dtype=torch.float32, device=dev)
    ce = nn.CrossEntropyLoss(weight=peso)
    tl = DataLoader(dataset(tr_df, a, True, features), batch_size=a.batch, shuffle=True)
    vl = DataLoader(dataset(va_df, a, False, features), batch_size=a.batch) if va_df is not None else None
    best, best_state, best_ep, wait = float("inf"), None, 0, 0
    n_ep = a.epochs if va_df is not None else min(a.epochs, epochs_fixed)
    for ep in range(1, n_ep + 1):
        set_train_mode(m, mode)
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            ce(forward(m, x, features is not None), y).backward()
            opt.step()
        if vl is not None:
            _, _, vloss = predict(m, vl, dev, features is not None)
            if vloss < best: best, best_state, best_ep, wait = vloss, copy.deepcopy(m.state_dict()), ep, 0
            else:
                wait += 1
                if wait >= a.patience: break
    if best_state is not None: m.load_state_dict(best_state)
    else: best_ep = n_ep
    return m, best_ep

def inner_val(tr_df, seed):
    try:
        sg = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
        i_tr, i_va = next(sg.split(tr_df, tr_df["y"], tr_df["id_embalagem"]))
    except ValueError: return tr_df, None
    a, b = tr_df.iloc[i_tr], tr_df.iloc[i_va]
    return (a, b) if b["y"].nunique() == 2 and a["y"].nunique() == 2 else (tr_df, None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--base", default="propria", help="Origem registrada nos resultados e no aplicativo")
    ap.add_argument("--splits", required=True, help="CSV de prepare_data.py com teste reservado")
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--mode", choices=["transfer", "finetune"], required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr-transfer", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--min-recall", type=float, default=0.95)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--class-weights", action="store_true",
                    help="CrossEntropy com pesos inversos à frequência de cada classe no treino")
    ap.add_argument("--cache-frozen", action="store_true",
                    help="Reutiliza as ativações dos blocos congelados e desativa augmentation")
    a = ap.parse_args()
    set_seed(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = pd.read_csv(a.metadata, dtype={"id_embalagem": str})
    splits = pd.read_csv(a.splits, dtype={"id_embalagem": str})
    fields = ["arquivo", "id_embalagem", "classe"]
    assigned = splits[fields + ["split"]].merge(
        metadata, on=fields, how="left", validate="one_to_one", indicator=True
    )
    if (assigned["_merge"] != "both").any():
        raise SystemExit("Divis?o incompat?vel com os r?tulos do metadata.")
    assigned = assigned.drop(columns="_merge")
    if (assigned["id_embalagem"].isna().any() or assigned["arquivo"].duplicated().any()
            or not assigned["split"].isin(["train", "val", "test"]).all()
            or not assigned["classe"].isin(["aprovada", "recusada"]).all()
            or (assigned.groupby("id_embalagem")["split"].nunique() > 1).any()):
        raise SystemExit("Divis?o inv?lida: confira classes, parti??es e embalagens.")
    assigned["y"] = (assigned["classe"] == "recusada").astype(int)
    test = assigned[assigned["split"] == "test"].reset_index(drop=True)
    df = assigned[assigned["split"] != "test"].reset_index(drop=True)
    if test["y"].nunique() != 2:
        raise SystemExit("O teste reservado deve conter as duas classes.")
    g_por_classe = df.groupby("y")["id_embalagem"].nunique()
    if len(g_por_classe) < 2 or g_por_classe.min() < a.folds:
        raise SystemExit(f"Poucas embalagens por classe para {a.folds} dobras:\n{g_por_classe}")
    # Com poucas embalagens aprovadas, a divisão de uma semente pode deixar uma dobra sem uma classe
    # (e o resultado muda entre versões do scikit-learn). Testa sementes a partir de --seed, em ordem,
    # e registra a usada em results.json, para a divisão ser reproduzível.
    for semente_dobras in range(a.seed, a.seed + 100):
        sg = StratifiedGroupKFold(a.folds, shuffle=True, random_state=semente_dobras)
        folds = list(sg.split(df, df["y"], df["id_embalagem"]))
        if all(df.iloc[i]["y"].nunique() == 2 for pair in folds for i in pair):
            break
    else:
        raise SystemExit("Há dobra sem uma das classes em 100 sementes. Revise a coleta e a divisão.")
    if semente_dobras != a.seed:
        print(f"Semente {a.seed} deixava dobra sem uma classe; usando {semente_dobras} nas dobras.", flush=True)
    preds, best_eps, fold_info = [], [], []
    t0 = time.time()
    features = cache_features(df, a, dev) if a.cache_frozen else None
    print("Calculando o baseline de cor.", flush=True)
    color = np.stack([hist_features(Path(a.images) / name) for name in df["arquivo"]])
    for f, (i_tr, i_te) in enumerate(folds, 1):
        tr, te = df.iloc[i_tr], df.iloc[i_te]
        tr_fit, tr_va = (tr, None) if a.epochs == 1 else inner_val(tr, a.seed + f)
        m, ep = fit(a.mode, tr_fit, tr_va, a, dev, epochs_fixed=10, features=features)
        loader = DataLoader(dataset(te, a, False, features), batch_size=a.batch)
        p, y, _ = predict(m, loader, dev, features is not None)
        d = te.copy(); d["prob"] = p; d["fold"] = f
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=a.seed
        ))
        clf.fit(color[i_tr], tr["y"])
        d["prob_hist"] = clf.predict_proba(color[i_te])[:, 1]
        d["prob_majoritaria"] = float(tr["y"].mean() > 0.5)
        preds.append(d); best_eps.append(ep)
        fold_info.append({"fold": f, "epocas": ep, "n_teste": len(te), "auc": auc(y, p)})
        print(f"dobra {f}/{a.folds}: época {ep}, AUC {fold_info[-1]['auc']:.3f}")
    oof = pd.concat(preds, ignore_index=True); oof.to_csv(out / "preds.csv", index=False)
    thr, rec, esp = threshold_for_recall(oof["y"], oof["prob"], a.min_recall)
    res = {"base": a.base, "modo": a.mode, "tamanho": a.size, "seed": a.seed, "semente_dobras": semente_dobras, "dobras": a.folds,
           "imagens": len(oof), "embalagens": int(oof["id_embalagem"].nunique()),
           "epocas_max": a.epochs, "batch": a.batch, "augmentation": not a.cache_frozen, "pesos_de_classe": a.class_weights,
           "auc": auc(oof["y"], oof["prob"]), "limiar": thr, "recall_no_limiar": rec,
           "especificidade_no_limiar": esp, "metricas_no_limiar": metrics_at(oof["y"], oof["prob"], thr),
           "metricas_limiar_0.5": metrics_at(oof["y"], oof["prob"], 0.5),
           "por_dobra": fold_info, "tempo_s": round(time.time() - t0, 1), "dispositivo_treino": str(dev)}
    ic = {}
    for k, fn in {"auc": lambda d: auc(d["y"], d["prob"]),
                  "recall": lambda d: metrics_at(d["y"], d["prob"], thr)["recall"],
                  "especificidade": lambda d: metrics_at(d["y"], d["prob"], thr)["especificidade"],
                  "acuracia": lambda d: metrics_at(d["y"], d["prob"], thr)["acuracia"]}.items():
        lo, hi, nv = bootstrap_ci(oof, fn, n=a.boot, seed=a.seed)
        ic[k] = {"ic95_inf": lo, "ic95_sup": hi, "reamostragens_validas": nv}
    res["ic95_bootstrap_por_embalagem"] = ic
    res["baselines_validacao"] = {}
    for name in ["prob_hist", "prob_majoritaria"]:
        baseline_threshold, _, _ = threshold_for_recall(oof["y"], oof[name], a.min_recall)
        res["baselines_validacao"][name] = {
            "auc": auc(oof["y"], oof[name]),
            "metricas_limiar_0.5": metrics_at(oof["y"], oof[name], 0.5),
            "limiar": baseline_threshold,
            "metricas_no_limiar": metrics_at(oof["y"], oof[name], baseline_threshold),
        }
    (out / "results.json").write_text(
        json.dumps(jsonable(res), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for col in STRATA:
        if col in oof.columns: errors_by_stratum(oof, col, thr).to_csv(out / f"erros_por_{col}.csv", index=False)
    if a.final:
        ep_final = int(np.median(best_eps))
        m, _ = fit(a.mode, df, None, a, dev, epochs_fixed=ep_final, features=features)
        deployment = out / "model"
        deployment.mkdir(exist_ok=True)
        torch.save(m.state_dict(), deployment / "best.pt")
        (deployment / "config.json").write_text(json.dumps(
            {"limiar": thr, "tamanho": a.size, "margem_revisar": 0.10, "modo": a.mode,
             "epocas": ep_final, "seed": a.seed, "base": a.base}, indent=2), encoding="utf-8")
        loader = DataLoader(DS(test, a.images, a.size, False), batch_size=a.batch)
        test["prob"], y, _ = predict(m, loader, dev)
        test_color = np.stack([hist_features(Path(a.images) / name) for name in test["arquivo"]])
        clf.fit(color, df["y"])
        test["prob_hist"] = clf.predict_proba(test_color)[:, 1]
        test["prob_majoritaria"] = float(df["y"].mean() > 0.5)
        test.to_csv(out / "test_preds.csv", index=False)
        for col in STRATA:
            if col in test.columns:
                errors_by_stratum(test, col, thr).to_csv(out / f"teste_erros_por_{col}.csv", index=False)
        test_results = {"mobilenet": {"auc": auc(y, test["prob"]),
                                     **metrics_at(y, test["prob"], thr)}}
        for name, config in res["baselines_validacao"].items():
            test_results[name] = {"auc": auc(y, test[name]), **metrics_at(y, test[name], config["limiar"])}
        (out / "test_results.json").write_text(json.dumps(jsonable(test_results), indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["auc", "limiar", "recall_no_limiar", "especificidade_no_limiar"]}, indent=2))

if __name__ == "__main__": main()
