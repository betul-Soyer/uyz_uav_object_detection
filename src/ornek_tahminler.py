"""Başarılı ve başarısız tahmin örnekleri: aynı görüntüde dört modelin tahminlerini yan yana çizer.

Görüntü seçimi: referans modelin (varsayılan: o veri setinde en yüksek AP'li model) her test görüntüsündeki
F1 skoru hesaplanır (IoU ≥ 0.5, güven ≥ 0.3, aynı sınıf). En az --min-nesne gerçek kutusu olan görüntüler
arasından F1'i en yüksek olan "başarılı", en düşük olan "başarısız" örnek seçilir.

Yeşil kutular: gerçek etiketler. Kırmızı kutular: modelin tahminleri (güven ≥ 0.3).

Çalıştırma:
  python src\\ornek_tahminler.py --veri visdrone
  python src\\ornek_tahminler.py --veri uavdt
Çıktı: reports/figures/ornek_<veri>_basarili.png, ornek_<veri>_basarisiz.png
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

MODELLER = {"yolov8s": "YOLOv8s", "yolov8s_sahi_512": "YOLOv8s + SAHI", "frcnn": "Faster R-CNN + FPN", "ssd": "SSD300"}
REFERANS = {"visdrone": "yolov8s_sahi_512", "uavdt": "frcnn"}   # test AP'si en yüksek modeller
ESIK_SKOR, ESIK_IOU = 0.3, 0.5


def iou_matrisi(a, b):
    """a: [N,4], b: [M,4] (x, y, w, h) → [N,M] IoU."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    kesisim = iw * ih
    return kesisim / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - kesisim + 1e-9)


def eslestir(gercek, tahmin):
    """Skor sırasıyla açgözlü, sınıf duyarlı eşleştirme → (TP, FP, FN)."""
    tahmin = sorted(tahmin, key=lambda t: -t["score"])
    kullanildi = set(); tp = 0
    for sinif in {t["category_id"] for t in tahmin}:
        g_idx = [i for i, g in enumerate(gercek) if g["category_id"] == sinif]
        t_sinif = [t for t in tahmin if t["category_id"] == sinif]
        if not g_idx:
            continue
        m = iou_matrisi([t["bbox"] for t in t_sinif], [gercek[i]["bbox"] for i in g_idx])
        for ti in range(len(t_sinif)):
            for gj in np.argsort(-m[ti]):
                if m[ti, gj] < ESIK_IOU:
                    break
                if g_idx[gj] not in kullanildi:
                    kullanildi.add(g_idx[gj]); tp += 1
                    break
    return tp, len(tahmin) - tp, len(gercek) - tp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--bolum", default="test")
    p.add_argument("--min-nesne", type=int, default=20)
    a = p.parse_args()

    kok = Path("data/yolo") / a.veri
    gt = json.loads((kok / f"coco_{a.bolum}.json").read_text(encoding="utf-8"))
    goruntuler = {g["id"]: g for g in gt["images"]}
    sinif_adi = {c["id"]: c["name"] for c in gt["categories"]}
    gercek = defaultdict(list)
    for an in gt["annotations"]:
        gercek[an["image_id"]].append(an)

    tahminler = {}
    for m in MODELLER:
        f = Path("data/tahminler") / f"{a.veri}_{a.bolum}_{m}.json"
        if not f.exists():
            print("Bulunamadı, atlanıyor:", f); continue
        d = defaultdict(list)
        for t in json.loads(f.read_text(encoding="utf-8")):
            if t["score"] >= ESIK_SKOR:
                d[t["image_id"]].append(t)
        tahminler[m] = d
    referans = REFERANS[a.veri] if REFERANS[a.veri] in tahminler else next(iter(tahminler))

    # Referans modele göre görüntü başına F1
    skorlar = []
    for img_id, g in gercek.items():
        if len(g) < a.min_nesne:
            continue
        tp, fp, fn = eslestir(g, tahminler[referans][img_id])
        skorlar.append((2 * tp / max(2 * tp + fp + fn, 1), img_id))
    skorlar.sort()
    if not skorlar:
        raise SystemExit("Seçilecek görüntü yok (--min-nesne değerini düşürün).")
    secim = {"basarili": skorlar[-1][1], "basarisiz": skorlar[0][1]}

    for tur, img_id in secim.items():
        bilgi = goruntuler[img_id]
        img = Image.open(kok / "images" / a.bolum / bilgi["file_name"]).convert("RGB")
        n = len(tahminler)
        sutun = 2 if n > 2 else n
        satir = int(np.ceil(n / sutun))
        oran = img.height / img.width
        fig, eksenler = plt.subplots(satir, sutun, figsize=(6 * sutun, 6 * sutun * oran * satir / sutun + 0.6 * satir), squeeze=False)
        for ax, (m, d) in zip(eksenler.flat, tahminler.items()):
            ax.imshow(img); ax.axis("off")
            for g in gercek[img_id]:
                x, y, w, h = g["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#00c853", linewidth=0.8))
            for t in d[img_id]:
                x, y, w, h = t["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#ff1744", linewidth=0.8))
            tp, fp, fn = eslestir(gercek[img_id], d[img_id])
            ax.set_title(f"{MODELLER[m]} — TP {tp}, FP {fp}, FN {fn}", fontsize=10)
        for ax in list(eksenler.flat)[n:]:
            ax.axis("off")
        fig.suptitle(f"{bilgi['file_name']} ({len(gercek[img_id])} gerçek nesne) — yeşil: gerçek kutu (GT), kırmızı: tahmin (güven ≥ {ESIK_SKOR})", fontsize=10)
        fig.tight_layout()
        Path("reports/figures").mkdir(parents=True, exist_ok=True)
        hedef = Path("reports/figures") / f"ornek_{a.veri}_{tur}.png"
        fig.savefig(hedef, dpi=150)
        plt.close(fig)
        sayim = defaultdict(int)
        for g in gercek[img_id]:
            sayim[sinif_adi[g["category_id"]]] += 1
        print(f"{tur}: {bilgi['file_name']}  sınıflar {dict(sayim)} → {hedef}")


if __name__ == "__main__":
    main()
