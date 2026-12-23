"""
Plaka tespit modülü (klasik görüntü işleme: OpenCV + NumPy).

Dışarıya açık tek fonksiyon: detect_and_crop_plate(image_path)
  -> 300x80, siyah zemin üzerine beyaz karakterli ikili görüntü ya da None.

Akış:
  preprocess_image   : yeniden boyutlandır, gri yap, iki farklı kenar haritası üret
  find_plate_box     : aday dikdörtgenleri karakter içeriğine göre puanla
  binarize_plate     : kırpıntıyı 300x80 ikili görüntüye çevir, çerçeveyi temizle
  detect_and_crop_plate : hepsini birleştir, data/last_detected_plate.png kaydet
"""
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Ayarlar (sorun yaşarsan önce bunlara bak)
# --------------------------------------------------------------------------
WORK_WIDTH = 800            # Tüm fotoğraflar bu genişliğe getirilir (oransal sınırlar için)
PLATE_W, PLATE_H = 300, 80  # char_recognizer.py'nin beklediği çıktı boyutu

# Aday kutu geometrisi: hepsi GÖRÜNTÜYE ORANLI (yakın/uzak çekimde çalışsın diye)
MIN_RATIO, MAX_RATIO = 1.1, 6.5    # Türk plakası ~4.7:1; perspektif/mavi şerit payı bırakıldı
MIN_W_FRAC, MAX_W_FRAC = 0.08, 0.98  # uzak çekim 0.08, çok yakın çekim 0.98
MIN_H_FRAC, MAX_H_FRAC = 0.025, 0.50
MAX_CANDIDATES = 80                # Puanlanacak en fazla aday sayısı (hız için)

# Aday içindeki karakter beklentisi
MIN_CHARS, MAX_CHARS = 5, 10       # 2 rakam + 1-3 harf + 2-4 rakam = 5..9, 1 tolerans
MIN_BG_BRIGHTNESS = 120             # Siyah arka cam / koyu bölgeleri elemek için
PAD_LEFT, PAD_RIGHT, PAD_Y = 0.10, 0.04, 0.06   

DEBUG_PATH = Path(__file__).resolve().parent.parent / "data" / "last_detected_plate.png"


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def _order_points(pts):
    """4 köşeyi sol-üst, sağ-üst, sağ-alt, sol-alt sırasına dizer."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_plate_contour(bgr, gray, contour):
    """Eğik plaka konturunu açısını düzelterek dikdörtgen kırpıntıya çevirir."""
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    pts = _order_points(box)

    w = int(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])))
    if w < 30 or h < 15:
        return None, None

    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(pts, dst)
    warped_bgr = cv2.warpPerspective(bgr, M, (w, h))
    warped_gray = cv2.warpPerspective(gray, M, (w, h))
    return warped_bgr, warped_gray



def _read_image(image_path):
    """cv2.imread Windows'ta Türkçe/özel karakterli yollarda None dönebilir; imdecode güvenli."""
    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _save_debug(image):
    """Kontrol amaçlı son plakayı kaydeder. Hata verirse ana akışı bozmaz."""
    try:
        DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", image)
        if ok:
            buf.tofile(str(DEBUG_PATH))
    except OSError:
        pass


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


# --------------------------------------------------------------------------
# 1) Ön işleme
# --------------------------------------------------------------------------
def preprocess_image(image_path):
    """
    Fotoğrafı okur, 800px genişliğe getirir ve iki aday kenar haritası üretir.
    Dönüş: (bgr, gray, [canny_kapali, sobel_kapali]) ya da None.
    """
    img = _read_image(image_path)
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return None

    h0, w0 = img.shape[:2]
    scale = WORK_WIDTH / float(w0)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    bgr = cv2.resize(img, (WORK_WIDTH, max(1, int(round(h0 * scale)))), interpolation=interp)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Bilateral: kenarları korurken doku gürültüsünü (ızgara, asfalt) azaltır.
    smooth = cv2.bilateralFilter(gray, 9, 25, 25)

    # Kaynak A - Canny: plakanın dış çerçevesini yakalar.
    # (7,3) kapatma: harf kenarlarını ve çerçeve kopukluklarını yatayda birleştirir.
    edges = cv2.Canny(smooth, 40, 150)
    canny_closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    )

    # Kaynak B - Sobel-X: harfler dikey kenar bakımından zengindir. Geniş yatay kapatma
    # (görüntü genişliğinin ~%2.5'i) harf dizisini tek bir yatay blok yapar.
    sobel = cv2.convertScaleAbs(cv2.Sobel(smooth, cv2.CV_16S, 1, 0, ksize=3))
    _, sobel_bin = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kw = max(9, int(WORK_WIDTH * 0.025))
    sobel_closed = cv2.morphologyEx(
        sobel_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3))
    )
    # Küçük ince çizgileri (tel, kablo) sil
    sobel_closed = cv2.morphologyEx(
        sobel_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    )

    return bgr, gray, [canny_closed, sobel_closed]


# --------------------------------------------------------------------------
# 2) Mavi TR şeridi (HSV ile, ilk rakama dokunmadan)
# --------------------------------------------------------------------------
def _locate_blue_strip(bgr_roi):
    """
    Plakanın solundaki mavi bandın bittiği x konumunu döndürür (yoksa 0).
    Hem tek satırlı (tam boy) hem iki satırlı (alt yarı) TR şeritlerini yakalar.
    """
    h, w = bgr_roi.shape[:2]
    if w < 30 or h < 8:
        return 0

    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 80, 40), (135, 255, 255))

    # Motor plakasında mavi TR şeridi sadece alt yarıdadır; iki bölgeyi ayrı kontrol et
    is_two_line = (w / float(h)) < 2.2
    check_mask = mask[int(h * 0.45):, :] if is_two_line else mask

    col = check_mask.mean(axis=0) / 255.0
    col = np.convolve(col, np.ones(5) / 5.0, mode="same")

    limit = int(w * 0.30)
    blue = np.where(col[:limit] > 0.35)[0]
    if blue.size == 0 or blue[0] > 0.20 * w:
        return 0

    breaks = np.where(np.diff(blue) > 4)[0]
    end = blue[breaks[0]] if breaks.size else blue[-1]
    width = end - blue[0] + 1
    if not (0.04 * w <= width <= 0.25 * w):
        return 0

    return int(min(w - 1, end + max(2, int(0.01 * w))))

# --------------------------------------------------------------------------
# 3) Plakayı ikilileştirme ve temizleme
# --------------------------------------------------------------------------
def _clean_components(binary):
    """Gürültüyü ve dikey/yatay çerçeve parçalarını bileşen bazında siler."""
    H, W = binary.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 25:  # toz/leke
            continue
        # Sol veya sağ kenara yakın uzun dikey çizgileri (plaka çerçevesi) kesin sil
        touches_side = x <= 12 or x + w >= W - 12
        if touches_side and w <= 0.03 * W and h >= 0.45 * H:
            continue
        # Arta kalan yatay çerçeveleri sil
        if w >= 0.35 * W and h <= 0.22 * H:
            continue
        out[labels == i] = 255
    return out


def binarize_plate(gray_crop):
    h, w = gray_crop.shape[:2]
    target_h = 160 if (w / float(h)) < 2.2 else PLATE_H
    plate = cv2.resize(gray_crop, (PLATE_W, target_h), interpolation=cv2.INTER_CUBIC)
    plate = cv2.normalize(plate, None, 0, 255, cv2.NORM_MINMAX)
    plate = cv2.GaussianBlur(plate, (3, 3), 0)

    binary = cv2.adaptiveThreshold(
        plate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )

    lines = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1))
    )
    lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    binary = cv2.bitwise_and(binary, cv2.bitwise_not(lines))

    # Dış kenarlardan 4 pikseli sıfırla (dikey siyah çerçevenin yapışmasını keser)
    binary[:4, :] = 0
    binary[-4:, :] = 0
    binary[:, :4] = 0
    binary[:, -4:] = 0


    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if target_h == PLATE_H:  # Sadece tek satırlı araba plakasında 3x3 kapatma yap
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return _clean_components(binary)


def _find_char_boxes(binary):
    """Tek satırlı (300x80) veya iki satırlı (300x160) görüntüde karakter kutularını döndürür."""
    H, W = binary.shape
    is_two_line = H > 110  # binarize_plate motor plakası için target_h = 160 yapıyor
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if is_two_line:
            if not (0.18 * H <= h <= 0.58 * H):
                continue
            if not (0.03 * W <= w <= 0.35 * W):
                continue
        else:
            if not (0.28 * H <= h <= 0.95 * H):
                continue
            if not (0.02 * W <= w <= 0.20 * W):
                continue

        if not (0.08 <= w / float(h) <= 1.1):
            continue
        boxes.append((x, y, w, h))

    if len(boxes) >= 3:
        med = np.median([b[3] for b in boxes])
        boxes = [b for b in boxes if abs(b[3] - med) <= 0.25 * med]

    if is_two_line and boxes:
        mid_y = H / 2.0
        top_row = sorted([b for b in boxes if (b[1] + b[3] / 2.0) < mid_y], key=lambda b: b[0])
        bottom_row = sorted([b for b in boxes if (b[1] + b[3] / 2.0) >= mid_y], key=lambda b: b[0])
        return top_row + bottom_row

    boxes.sort(key=lambda b: b[0])
    return boxes


# --------------------------------------------------------------------------
# 4) Aday seçimi
# --------------------------------------------------------------------------
def _candidate_boxes(mask, img_w, img_h):
    """Kenar haritasından oran ve boyut (oransal) sınırlarına uyan kutuları çıkarır."""
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h <= 0:
            continue
        if not (MIN_RATIO <= w / float(h) <= MAX_RATIO):
            continue
        if not (MIN_W_FRAC * img_w <= w <= MAX_W_FRAC * img_w):
            continue
        if not (MIN_H_FRAC * img_h <= h <= MAX_H_FRAC * img_h):
            continue
        boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:MAX_CANDIDATES]


def _dedupe(boxes):
    kept = []
    for b in boxes:
        if all(_iou(b, k) <= 0.85 for k in kept):
            kept.append(b)
    return kept


def _extract_plate_gray(bgr, gray, box):
    """Kutuyu pay ile kırpar, mavi TR şeridini varsa renge göre ayırır. -> (gri_kırpıntı, şerit_px)"""
    x, y, w, h = box
    H, W = gray.shape
    pl, pr = int(round(w * PAD_LEFT)), int(round(w * PAD_RIGHT))
    py = int(round(h * PAD_Y))
    x1, x2 = max(0, x - pl), min(W, x + w + pr)
    y1, y2 = max(0, y - py), min(H, y + h + py)

    roi_gray = gray[y1:y2, x1:x2]
    roi_bgr = bgr[y1:y2, x1:x2]
    if roi_gray.size == 0:
        return None, 0

    strip = _locate_blue_strip(roi_bgr)
    roi_gray = roi_gray[:, strip:]
    if roi_gray.shape[1] < 20 or roi_gray.shape[0] < 10:
        return None, 0
    return roi_gray, strip


def _score_candidate(bgr, gray, box):
    """Adayın plaka olma puanı (0 = elendi). Hangi kuralın elediğini yazdırır."""
    roi_gray, strip = _extract_plate_gray(bgr, gray, box)
    if roi_gray is None:
        return 0.0

    bg = float(np.percentile(roi_gray, 75))
    if bg < MIN_BG_BRIGHTNESS:
        print(f"  ELENDİ [bg={bg:.1f}] box={box}")
        return 0.0

    binary = binarize_plate(roi_gray)
    bh = float(binary.shape[0])
    is_two_line = bh > 110

    ink = float(np.count_nonzero(binary)) / binary.size
    if not (0.08 <= ink <= 0.55):
        print(f"  ELENDİ [ink={ink:.2f}] box={box}")
        return 0.0

    boxes = _find_char_boxes(binary)
    n = len(boxes)
    if not (MIN_CHARS <= n <= MAX_CHARS):
        print(f"  ELENDİ [n={n}] two_line={is_two_line} box={box}")
        return 0.0

    min_x = min(b[0] for b in boxes)
    max_x = max(b[0] + b[2] for b in boxes)
    span = (max_x - min_x) / float(PLATE_W)
    if span < (0.45 if is_two_line else 0.55):
        print(f"  ELENDİ [span={span:.2f}] n={n} box={box}")
        return 0.0

    centers = [b[1] + b[3] / 2.0 for b in boxes]
    if is_two_line:
        mid_y = bh / 2.0
        top_n = sum(1 for c in centers if c < mid_y)
        bot_n = len(centers) - top_n
        if top_n < 1 or bot_n < 1:
            print(f"  ELENDİ [satir top={top_n}, bot={bot_n}] box={box}")
            return 0.0
    else:
        if np.std(centers) > 0.26 * bh:
            print(f"  ELENDİ [std={np.std(centers):.1f}] box={box}")
            return 0.0

    count_score = 1.0 - abs(n - 7.5) / 4.0
    brightness = bg / 255.0
    span_score = min(1.0, span / 0.9)
    area_bonus = 1.0 + 0.35 * np.sqrt(box[2] * box[3] / float(gray.shape[0] * gray.shape[1]))
    score = count_score * (0.5 + 0.5 * brightness) * span_score * area_bonus
    if strip > 0:
        score *= 1.60
    print(f"  GEÇTİ [score={score:.2f}, n={n}, span={span:.2f}, two_line={is_two_line}] box={box}")
    return float(score)


def find_plate_box(bgr, gray, edge_masks):
    """Tüm adaylar içinden en yüksek puanlı plaka kutusunu (x, y, w, h) döndürür."""
    img_h, img_w = gray.shape
    candidates = []
    for mask in edge_masks:
        candidates.extend(_candidate_boxes(mask, img_w, img_h))
    candidates = _dedupe(sorted(candidates, key=lambda b: b[2] * b[3], reverse=True))
    print(f"[DEBUG] Toplam aday sayısı: {len(candidates)}")  # <-- BUNU EKLE

    best_box, best_score = None, 0.0
    for box in candidates:
        score = _score_candidate(bgr, gray, box)
        if score > best_score:
            best_score, best_box = score, box
    print(f"[DEBUG] En iyi skor: {best_score:.2f}, box: {best_box}")  # <-- BUNU EKLE
    return best_box


# --------------------------------------------------------------------------
# 5) Sıkılaştırma ve ana fonksiyon
# --------------------------------------------------------------------------

def _tighten_to_characters(roi_gray, binary):
    boxes = _find_char_boxes(binary)
    if len(boxes) < MIN_CHARS:
        return roi_gray

    bh, bw = binary.shape
    med_w = float(np.median([b[2] for b in boxes]))
    med_h = float(np.median([b[3] for b in boxes]))
    left = max(0.0, min(b[0] for b in boxes) - 1.8 * med_w)
    right = min(float(bw), max(b[0] + b[2] for b in boxes) + 0.7 * med_w)
    top = max(0.0, min(b[1] for b in boxes) - 0.15 * med_h)
    bottom = min(float(bh), max(b[1] + b[3] for b in boxes) + 0.15 * med_h)

    rh, rw = roi_gray.shape
    fx, fy = rw / float(bw), rh / float(bh)
    x1, x2 = int(left * fx), int(np.ceil(right * fx))
    y1, y2 = int(top * fy), int(np.ceil(bottom * fy))
    if x2 - x1 < 20 or y2 - y1 < 10:
        return roi_gray
    return roi_gray[y1:y2, x1:x2]


def detect_and_crop_plate(image_path):
    """
    Ana fonksiyon: plakayı bulur ve 300x80 (siyah zemin, beyaz karakter) döndürür.
    Plaka bulunamazsa None. cv2.imshow/waitKey kullanılmaz (Tkinter donmasın).
    """
    prep = preprocess_image(image_path)
    if prep is None:
        return None
    bgr, gray, edge_masks = prep

    box = find_plate_box(bgr, gray, edge_masks)
    if box is None:
        print("License plate not found.")
        return None

    roi_gray, _ = _extract_plate_gray(bgr, gray, box)
    if roi_gray is None:
        print("License plate not found.")
        return None

    plate = binarize_plate(roi_gray)
    tight = _tighten_to_characters(roi_gray, plate)
    if tight is not roi_gray:
        plate = binarize_plate(tight)

    _save_debug(plate)
    return plate