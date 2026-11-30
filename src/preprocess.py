"""Pré-processamento: letterbox (mantém a proporção, sem deformar nem cortar)."""
from pathlib import Path
from PIL import Image, ImageOps

FILL = (114, 114, 114)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_rgb(path):
    """Abre a imagem aplicando a orientação EXIF e converte para RGB."""
    img = Image.open(Path(path))
    return ImageOps.exif_transpose(img).convert("RGB")


def letterbox(img, size=320, fill=FILL):
    """Redimensiona o lado maior para `size` e preenche o resto (quadrado size x size)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas
