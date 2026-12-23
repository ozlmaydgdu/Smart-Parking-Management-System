"""
Karakter tanıma modülü (OpenCV + NumPy, harici OCR yok).

Dışarıya açık tek fonksiyon:
    segment_and_recognize(plate_thresh, template_dir="data/templates") -> str

Akış:
    find_character_boxes : 300x80 ikili plakadan karakter kutularını bulur, gürültüyü eler
    score_all_labels     : her karakteri tüm şablonlarla cv2.TM_CCOEFF_NORMED ile puanlar
    choose_best_layout   : 2 rakam + 1-3 harf + 2-4 rakam düzenlerinden en yüksek puanlıyı seçer
"""
import os
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Ayarlar
# --------------------------------------------------------------------------
PLATE_W, PLATE_H = 300, 80   # plate_detector.py çıktısı
GLYPH_W, GLYPH_H = 20, 40    # tüm karakterler ve şablonlar bu boyuta getirilir

DIGITS = "0123456789"
# Türk plakalarında Q, W, X yoktur.
LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"

MIN_CHARS, MAX_CHARS = 5, 9  # 2 + 1 + 2 = 5 (en az), 2 + 3 + 4 = 9 (en çok)
MIN_AVG_SCORE = 0.20         # ortalama benzerlik bunun altındaysa okuma güvenilmez -> ""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEBUG_PATH = PROJECT_ROOT / "data" / "last_recognized_plate.png"
SAVE_DEBUG = True

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
_template_cache = {}  # (klasör, dosya imzası) -> şablonlar


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def _imread_gray(path):
    """Windows'ta Türkçe/özel karakterli yollarda cv2.imread başarısız olabilir; imdecode güvenli."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def _normalize_glyph(binary):
    """Karakteri en-boy oranını BOZMADAN 20x40 siyah tuvale ortalar."""
    _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        return None
    crop = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = crop.shape
    scale = min(GLYPH_W / w, GLYPH_H / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))

    glyph = np.zeros((GLYPH_H, GLYPH_W), dtype=np.uint8)
    x, y = (GLYPH_W - nw) // 2, (GLYPH_H - nh) // 2
    glyph[y:y + nh, x:x + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    return glyph

def _resolve_dir(template_dir):
    """Önce verilen yolu, olmazsa proje köküne göre yolu dener (çalışma klasörü farklı olabilir)."""
    p = Path(template_dir)
    if p.is_dir():
        return p
    alt = PROJECT_ROOT / template_dir
    return alt if alt.is_dir() else None


# --------------------------------------------------------------------------
# 1) Şablonlar
# --------------------------------------------------------------------------
def load_templates(template_dir="data/templates"):
    """
    Şablon klasörünü okur. Dönüş: {etiket: [20x40 görüntü, ...]}.

    Dosya adı: "A.png", "A_1.png", "7_3.png" ... Etiket = uzantısız ad, "_" öncesi.
    (f.split("_")[0] kullanılsaydı "A.png" etiketi "A.png" kalır, hiçbir harfle eşleşmezdi.)
    Şablonlar beyaz karakter / siyah zemin beklenir; çoğunluğu beyaz olan görüntü
    otomatik ters çevrilir.
    """
    folder = _resolve_dir(template_dir)
    if folder is None:
        print(f"Template folder not found: {template_dir}")
        return {}

    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(_IMAGE_EXTENSIONS))
    signature = (str(folder), tuple((f, os.path.getmtime(folder / f)) for f in files))
    if signature in _template_cache:
        return _template_cache[signature]

    valid = set(DIGITS) | set(LETTERS)
    templates = {}
    for f in files:
        label = os.path.splitext(f)[0].split("_")[0].upper()
        if label not in valid:
            continue
        img = _imread_gray(folder / f)
        if img is None:
            continue

        if img.mean() > 150:
           img = cv2.bitwise_not(img)

        glyph = _normalize_glyph(img)
        if glyph is not None:
            templates.setdefault(label, []).append(glyph)

    _template_cache.clear()  # eski klasör sürümlerini bellekte tutma
    _template_cache[signature] = templates
    return templates


# --------------------------------------------------------------------------
# 2) Karakter kutuları
# --------------------------------------------------------------------------
def _split_wide_boxes(boxes):
    """Birbirine yapışmış 2-3 karakteri (genişlik >> medyan) eşit parçalara böler."""
    if len(boxes) < 3:
        return boxes
    med_w = float(np.median([b[2] for b in boxes]))
    out = []
    for x, y, w, h in boxes:
        # "M"/"W" benzeri geniş harf ~1.3x olur; 1.7x üstü büyük ihtimalle yapışık karakterdir.
        if w > 1.7 * med_w:
            k = min(3, max(2, int(round(w / med_w))))
            step = w / float(k)
            out.extend((int(x + i * step), y, int(round(step)), h) for i in range(k))
        else:
            out.append((x, y, w, h))
    return out


def sort_character_boxes(boxes, plate_h):
    """
    Tek satırlı plakada soldan sağa (x),
    iki satırlı (motosiklet) plakada önce üst satır soldan sağa, sonra alt satır soldan sağa sıralar.
    """
    if len(boxes) < 2:
        return boxes

    centers_y = np.array([b[1] + b[3] / 2.0 for b in boxes])
    # Dikey merkezler arasındaki açıklık plaka yüksekliğinin %25'inden büyükse 2 satır vardır.
    if (centers_y.max() - centers_y.min()) > 0.25 * plate_h:
        split_y = float(np.median(centers_y))
        top_row = sorted([b for b in boxes if (b[1] + b[3] / 2.0) < split_y], key=lambda b: b[0])
        bottom_row = sorted([b for b in boxes if (b[1] + b[3] / 2.0) >= split_y], key=lambda b: b[0])
        return top_row + bottom_row

    return sorted(boxes, key=lambda b: b[0])


def find_character_boxes(plate_thresh):
    """
    Tek satırlı (300x80) veya iki satırlı (300x160) ikili plakadan
    karakter kutularını (x, y, w, h) doğru sırada döndürür.
    """
    H, W = plate_thresh.shape
    is_two_line = H > 110
    contours, _ = cv2.findContours(plate_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if is_two_line:
            if not (0.22 * H <= h <= 0.50 * H):
                continue
            if not (0.04 * W <= w <= 0.28 * W):
                continue
        else:
            if not (0.35 * H <= h <= 0.99 * H):
                continue
            if not (0.015 * W <= w <= 0.25 * W):
                continue

        if not (0.12 <= w / float(h) <= 1.2):
            continue
        boxes.append((x, y, w, h))

    # Yükseklik medyan filtresi
    if len(boxes) >= 3:
        med_h = float(np.median([b[3] for b in boxes]))
        boxes = [b for b in boxes if abs(b[3] - med_h) <= 0.28 * med_h]

    # SADECE tek satırlı plakada dikey merkez hizalaması yap!
    if not is_two_line and len(boxes) >= 3:
        centers = np.array([b[1] + b[3] / 2.0 for b in boxes])
        med_c = float(np.median(centers))
        boxes = [b for b, c in zip(boxes, centers) if abs(c - med_c) <= 0.18 * H]

    # Kenara yapışık çok ince parçaları ele
    if len(boxes) >= 3:
        med_w = float(np.median([b[2] for b in boxes]))
        boxes = [
            b for b in boxes
            if not ((b[0] <= 1 or b[0] + b[2] >= W - 1) and b[2] < 0.40 * med_w)
        ]

    # Çok ince ve uzun çerçeve/vida parçaları
    if len(boxes) >= 3:
        med_w = float(np.median([b[2] for b in boxes]))
        boxes = [
            b for b in boxes
            if not (b[2] < 0.45 * med_w and b[2] / float(b[3]) < 0.2)
        ]

    boxes = _split_wide_boxes(boxes)
    while len(boxes) > MAX_CHARS:
        boxes.remove(min(boxes, key=lambda b: b[2] * b[3]))

    # Kopan alt/üst karakter parçalarını aynı x hizasındaki kutuyla birleştir
    merged = []
    for bx, by, bw, bh in boxes:
        nx, ny, nw, nh = bx, by, bw, bh
        for c in contours:
            cx, cy, cw, ch = cv2.boundingRect(c)
            if ch > (0.20 * H if is_two_line else 0.35 * H) or cw > 1.2 * bw:
                continue
            overlap = min(nx + nw, cx + cw) - max(nx, cx)
            if overlap <= 0 or overlap < 0.4 * cw:
                continue
            dist_below = cy - (ny + nh)
            dist_above = ny - (cy + ch)
            if (0 <= dist_below <= 10) or (0 <= dist_above <= 10):
                x1, y1 = min(nx, cx), min(ny, cy)
                x2, y2 = max(nx + nw, cx + cw), max(ny + nh, cy + ch)
                nx, ny, nw, nh = x1, y1, x2 - x1, y2 - y1
        merged.append((nx, ny, nw, nh))

    return sort_character_boxes(merged, H)

# --------------------------------------------------------------------------
# 3) Eşleştirme
# --------------------------------------------------------------------------
def _count_holes(bin_img_u8):
    """Karakterdeki kapalı delik sayısını döndürür (0:1,J,L | 1:0,6,A,D | 2:8,B)."""
    contours, hierarchy = cv2.findContours(
        bin_img_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return 0
    holes = 0
    for i, h in enumerate(hierarchy[0]):
        # h[3] != -1 ise bu bir iç konturdur (deliktir)
        if h[3] != -1 and cv2.contourArea(contours[i]) > 6:
            holes += 1
    return holes

def score_all_labels(glyph, templates):
    """
    Tek karakteri tüm etiketlerle puanlar.
    TM_CCOEFF_NORMED + IoU + yumuşatılmış En-Boy Oranı + delik sayısı uyumu.
    """
    scores = {}
    g_u8 = (glyph > 127).astype(np.uint8) * 255
    g_bin = (g_u8 > 127).astype(np.float32)

    ys, xs = np.nonzero(g_bin)
    g_ratio = (xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1) if ys.size > 0 else 0.5
    g_holes = _count_holes(g_u8)

    for label, samples in templates.items():
        best = -1.0
        for tmpl in samples:
            corr = float(cv2.matchTemplate(glyph, tmpl, cv2.TM_CCOEFF_NORMED)[0][0])
            if np.isnan(corr):
                corr = -1.0

            t_u8 = (tmpl > 127).astype(np.uint8) * 255
            t_bin = (t_u8 > 127).astype(np.float32)
            intersection = float(np.sum(g_bin * t_bin))
            union = float(np.sum((g_bin + t_bin) > 0))
            iou = intersection / union if union > 0 else 0.0

            tys, txs = np.nonzero(t_bin)
            t_ratio = (txs.max() - txs.min() + 1) / float(tys.max() - tys.min() + 1) if tys.size > 0 else 0.5
            t_holes = _count_holes(t_u8)

            # En-boy cezasını 0.35'ten 0.10'a düşürdük (dar fontlar cezalandırılmasın)
            ratio_penalty = 0.10 * abs(g_ratio - t_ratio)
            # Delik sayısı uyuşmuyorsa ceza ver (0->1, B->J, A->J gibi hataları keser)
            hole_penalty = 0.15 if g_holes != t_holes else 0.0

            val = 0.5 * corr + 0.5 * iou - ratio_penalty - hole_penalty
            best = max(best, val)
        scores[label] = best
    return scores

def best_match_for_char(scores, allowed):
    """İzin verilen etiketler arasından en yüksek skorlu olanı döndürür: (etiket, skor)."""
    best_label, best_score = None, -2.0
    for label in allowed:
        score = scores.get(label)
        if score is not None and score > best_score:
            best_label, best_score = label, score
    return best_label, best_score



def choose_best_layout(per_char_scores):
    n = len(per_char_scores)
    if n < 2:
        return "", 0.0

    digit_best = [best_match_for_char(s, DIGITS) for s in per_char_scores]
    letter_best = [best_match_for_char(s, LETTERS) for s in per_char_scores]

    candidates = []

    # A) Standart TR düzeni: 2 rakam (01-81) + 1-3 harf + 2-4 rakam
    for letters in (1, 2, 3):
        tail = n - 2 - letters
        if not (2 <= tail <= 4):
            continue
        layout = "d" * 2 + "l" * letters + "d" * tail
        text, total, ok = "", 0.0, True
        for i, kind in enumerate(layout):
            lbl, sc = digit_best[i] if kind == "d" else letter_best[i]
            if lbl is None:
                ok = False
                break
            text += lbl
            total += sc
        if ok:
            code = int(text[:2])
            tr_bonus = 0.25 * n if 1 <= code <= 81 else -0.5 * n
            candidates.append((text, (total + tr_bonus) / n))

    # B) 1 rakam + 1-3 harf + 2-4 rakam (örn. "1 AUD 53")
    for letters in (1, 2, 3):
        tail = n - 1 - letters
        if not (2 <= tail <= 4):
            continue
        layout = "d" + "l" * letters + "d" * tail
        text, total, ok = "", 0.0, True
        for i, kind in enumerate(layout):
            lbl, sc = digit_best[i] if kind == "d" else letter_best[i]
            if lbl is None:
                ok = False
                break
            text += lbl
            total += sc
        if ok:
            # TR standart 2 rakamlı plakaya hafif öncelik ver, ama skor farkı büyükse bunu seç
            candidates.append((text, (total - 0.05 * n) / n))

    if not candidates:
        return "", 0.0

    best_text, best_avg = max(candidates, key=lambda x: x[1])
    return best_text, best_avg

# --------------------------------------------------------------------------
# 4) Ana fonksiyon
# --------------------------------------------------------------------------
def _prepare_plate(plate_thresh):
    """Tek satırlı (300x80) veya iki satırlı (300x160) ikili görüntüyü korur."""
    if plate_thresh is None:
        return None
    plate = np.asarray(plate_thresh)
    if plate.ndim == 3:
        plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    plate = plate.astype(np.uint8)

    h, w = plate.shape[:2]
    is_two_line = h > 110 or (w / float(h)) < 2.2
    target_h = 160 if is_two_line else PLATE_H

    if plate.shape != (target_h, PLATE_W):
        plate = cv2.resize(plate, (PLATE_W, target_h), interpolation=cv2.INTER_NEAREST)

    _, plate = cv2.threshold(plate, 127, 255, cv2.THRESH_BINARY)
    if plate.mean() > 127:  # çoğunluk beyazsa zemin beyazdır -> ters çevir
        plate = cv2.bitwise_not(plate)

    # Motor plakasında üst/alt satırı yapıştırmaması için daha küçük dikey kapatma kullan
    k_h = 3 if is_two_line else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_h))
    plate = cv2.morphologyEx(plate, cv2.MORPH_CLOSE, kernel)

    return plate


def _save_debug(plate, boxes, text):
    """Kutuları ve okunan metni çizip kaydeder. Hata ana akışı bozmaz."""
    try:
        vis = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR)
        for x, y, w, h in boxes:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 1)
        cv2.putText(vis, text or "?", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", vis)
        if ok:
            buf.tofile(str(DEBUG_PATH))
    except OSError:
        pass


def segment_and_recognize(plate_thresh, template_dir="data/templates"):
    """
    Plaka görüntüsünden metni okur. Başarısızsa "" döndürür.
    cv2.imshow / cv2.waitKey kullanılmaz (Tkinter donmasın).
    """
    plate = _prepare_plate(plate_thresh)
    if plate is None:
        return ""

    templates = load_templates(template_dir)
    if not templates:
        print("No templates loaded; cannot recognize characters.")
        return ""

    boxes = find_character_boxes(plate)
    if SAVE_DEBUG:
        _save_debug(plate, boxes, "")

    if not (MIN_CHARS <= len(boxes) <= MAX_CHARS):
        print(f"Unexpected character count: {len(boxes)}")
        return ""

    per_char_scores = []
    for x, y, w, h in boxes:
        glyph = _normalize_glyph(plate[y:y + h, x:x + w])
        if glyph is None:
            return ""
        per_char_scores.append(score_all_labels(glyph, templates))

    
    text, avg_score = choose_best_layout(per_char_scores)
    if SAVE_DEBUG:
        _save_debug(plate, boxes, text)

    if not text:
        print(f"Rejected: no valid plate layout for {len(boxes)} boxes")
        return ""
    if avg_score < MIN_AVG_SCORE:
        print(f"Rejected '{text}' (avg score {avg_score:.2f} < {MIN_AVG_SCORE})")
        return ""

    print(f"Detected {len(boxes)} boxes -> Recognized: '{text}' (avg score {avg_score:.2f})")
    return text