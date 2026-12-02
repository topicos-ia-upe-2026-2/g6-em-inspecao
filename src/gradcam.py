"""Grad-CAM como DIAGNÓSTICO."""
import argparse, json
from itertools import zip_longest
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from preprocess import MEAN, STD, letterbox, load_rgb

def load_model(ckpt):
    m = models.mobilenet_v2(weights=None); m.classifier[1] = nn.Linear(1280, 2)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)); return m.eval()

def gradcam(m, x, target=1):
    st = {}
    def fh(_, __, o):
        st["a"] = o; o.register_hook(lambda g: st.__setitem__("g", g))
    h = m.features[-1].register_forward_hook(fh)
    x = x.clone().requires_grad_(True); m.zero_grad(); m(x)[0, target].backward(); h.remove()
    w = st["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * st["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy()

def overlay(img, cam, alpha=0.45):
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    return Image.blend(img.convert("RGB"), Image.fromarray(heat), alpha)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/best.pt")
    ap.add_argument("--config", default="models/config.json")
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--preds", required=True, help="test_preds.csv gerado pelo checkpoint avaliado")
    ap.add_argument("--max", type=int, default=12)
    ap.add_argument("--out", default="outputs/gradcam")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()); thr, size = cfg["limiar"], cfg["tamanho"]
    m = load_model(a.ckpt)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    d = pd.read_csv(a.preds)
    if "split" not in d or not d["split"].eq("test").all():
        ap.error("Use as predi??es do teste reservado produzidas pelo checkpoint informado.")
    d["pred"] = (d["prob"] >= thr).astype(int)
    d["tipo_erro"] = np.where(d["pred"] == d["y"], "acerto",
                              np.where(d["y"] == 1, "falso_negativo", "falso_positivo"))
    categorias = [
        d[d.tipo_erro == "falso_negativo"].index,
        d[d.tipo_erro == "falso_positivo"].index,
        d[(d.tipo_erro == "acerto") & (d.y == 1)].index,
        d[(d.tipo_erro == "acerto") & (d.y == 0)].index,
    ]
    indices = [i for grupo in zip_longest(*categorias) for i in grupo if i is not None]
    d = d.loc[indices[:a.max]]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for _, r in d.iterrows():
        img = letterbox(load_rgb(Path(a.images) / r["arquivo"]), size)
        cam = gradcam(m, tf(img).unsqueeze(0))
        pair = Image.new("RGB", (size * 2, size))
        pair.paste(img, (0, 0)); pair.paste(overlay(img, cam), (size, 0))
        pair.save(out / f"{r['tipo_erro']}__{Path(r['arquivo']).stem}.png")
    print(f"{len(d)} mapas salvos em {out}")

if __name__ == "__main__": main()
