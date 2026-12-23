from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "data" / "templates"
GLYPH_W, GLYPH_H = 20, 40

CHARS = "0123456789ABCDEFGHJKLMNOPRSTUVYZ"  # I hariç (isteğe bağlı ekleyebilirsin)

FONT_PATHS = [
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",

]

def render_char(ch, font, morph="none"):
    img = Image.new("L", (140, 140), 0)
    draw = ImageDraw.Draw(img)
    draw.text((20, 10), ch, fill=255, font=font)

    arr = np.array(img)
    _, arr = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    if morph == "dilate":
        arr = cv2.dilate(arr, kernel, iterations=1)
    elif morph == "erode":
        arr = cv2.erode(arr, kernel, iterations=1)

    ys, xs = np.nonzero(arr)
    if ys.size == 0:
        return None
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape

    scale = min(GLYPH_W / float(w), GLYPH_H / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((GLYPH_H, GLYPH_W), dtype=np.uint8)
    y_off = (GLYPH_H - new_h) // 2
    x_off = (GLYPH_W - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.png"):
        old.unlink()

    fonts = [ImageFont.truetype(p, 90) for p in FONT_PATHS if Path(p).exists()]
    if not fonts:
        raise FileNotFoundError("Windows fontları bulunamadı.")

    count = 0
    for ch in CHARS:
        idx = 0
        for font in fonts:
            for morph in ("none", "dilate", "erode"):
                glyph = render_char(ch, font, morph)
                if glyph is None:
                    continue
                ok, buf = cv2.imencode(".png", glyph)
                if ok:
                    buf.tofile(str(OUT_DIR / f"{ch}_{idx}.png"))
                    idx += 1
                    count += 1

    print(f"{count} adet çoklu varyasyon şablonu üretildi -> {OUT_DIR}")


if __name__ == "__main__":
    main()