"""
Gerçek plaka fotoğraflarından karakter şablonu üretir.

Her fotoğraf için plakayı bulur, karakterleri ayırır ve doğru plaka yazısıyla eşleştirip
data/templates/ içine A_1.png, 7_2.png gibi dosyalar yazar. Bir karakter için gerçek şablon
yazıldığında, o karakterin Hershey ile üretilmiş genel şablonu (A.png) silinir; böylece
yanlış eşleşmeye yol açmaz.
"""
from pathlib import Path

import cv2

from src.char_recognizer import _normalize_glyph, _prepare_plate, find_character_boxes
from src.plate_detector import detect_and_crop_plate

OUT_DIR = Path(__file__).resolve().parent / "data" / "templates"

# (fotoğraf yolu, plakanın doğru yazısı) -> kendi fotoğraflarınla doldur
SAMPLES = [
    ("test_images/araba1.jpg", "34MMY22"),
    ("test_images/araba2.jpg", "34UD0690"),
]


def save_png(path, image):
    ok, buf = cv2.imencode(".png", image)
    if ok:
        buf.tofile(str(path))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for image_path, label in SAMPLES:
        plate = detect_and_crop_plate(image_path)
        if plate is None:
            print(f"{image_path}: plaka bulunamadı, atlandı")
            continue
        plate = _prepare_plate(plate)
        boxes = find_character_boxes(plate)
        if len(boxes) != len(label):
            print(f"{image_path}: {len(boxes)} kutu var, '{label}' için {len(label)} bekleniyordu, atlandı")
            continue

        for (x, y, w, h), ch in zip(boxes, label):
            glyph = _normalize_glyph(plate[y:y + h, x:x + w])
            if glyph is None:
                continue
            n = 1
            while (OUT_DIR / f"{ch}_{n}.png").exists():
                n += 1
            save_png(OUT_DIR / f"{ch}_{n}.png", glyph)

            generic = OUT_DIR / f"{ch}.png"   # Hershey şablonu artık gereksiz
            if generic.exists():
                generic.unlink()
        print(f"{image_path}: '{label}' şablonları yazıldı")


if __name__ == "__main__":
    main()