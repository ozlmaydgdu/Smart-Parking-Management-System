import sys
import cv2

from src.char_recognizer import (PROJECT_ROOT, _imread_gray, _prepare_plate,
                                 find_character_boxes)

text = "".join(sys.argv[1:]).upper()
plate = _prepare_plate(_imread_gray(PROJECT_ROOT / "data" / "last_detected_plate.png"))
if plate is None:
    sys.exit("last_detected_plate.png bulunamadi.")

boxes = find_character_boxes(plate)
if len(boxes) != len(text):
    sys.exit(f"Kutu sayisi {len(boxes)}, yazdigin karakter sayisi {len(text)}. Kaydedilmedi.")

folder = PROJECT_ROOT / "data" / "templates"
folder.mkdir(parents=True, exist_ok=True)

for i, (label, (x, y, w, h)) in enumerate(zip(text, boxes)):
    glyph = cv2.copyMakeBorder(plate[y:y + h, x:x + w], 10, 10, 10, 10,
                               cv2.BORDER_CONSTANT, value=0)
    ok, buf = cv2.imencode(".png", glyph)
    if ok:
        buf.tofile(str(folder / f"{label}_gercek_{text}_{i}.png"))

print(f"{len(boxes)} sablon eklendi.")