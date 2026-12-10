"""YOLOv8s + SAHI: görüntüyü örtüşen dilimlere bölerek tahmin ve COCO AP değerlendirmesi.

Model yeniden eğitilmez: YOLOv8s'in eğitilmiş ağırlıkları aynen kullanılır, yalnızca çıkarım
(tahmin) şekli değişir. Böylece YOLOv8s ile aradaki fark doğrudan SAHI'ye bağlanabilir.

Örnekler:
  python src\\sahi_cikarim.py --veri visdrone --bolum val --agirlik runs\\yolo\\visdrone_yolov8s_640\\weights\\best.pt --dilim 640 --sinir 20
  python src\\sahi_cikarim.py --veri visdrone --bolum val --agirlik runs\\yolo\\visdrone_yolov8s_640\\weights\\best.pt --dilim 640
"""

import argparse
import json
import time
from pathlib import Path

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from tqdm import tqdm

from degerlendir import GUVEN_ESIGI, MAKS_TESPIT, coco_degerlendir, sonuclari_kaydet


def sahi_tahmin(agirlik, gt_json, goruntu_klasoru, dilim, ortusme, maks_tespit, sinir=None):
    """Her görüntüyü dilimleyerek tahmin eder; COCO formatında tahmin listesi ve FPS döndürür."""
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(agirlik),
        confidence_threshold=GUVEN_ESIGI,   # diğer modellerle aynı eşik
        device="cuda:0",
        image_size=640,                     # her dilim modele 640 piksel olarak verilir
    )

    gt = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    goruntuler = gt["images"][:sinir] if sinir else gt["images"]

    tahminler = []
    baslangic = time.perf_counter()
    for g in tqdm(goruntuler, desc=f"SAHI dilim={dilim}"):
        sonuc = get_sliced_prediction(
            str(Path(goruntu_klasoru) / g["file_name"]),
            model,
            slice_height=dilim,
            slice_width=dilim,
            overlap_height_ratio=ortusme,
            overlap_width_ratio=ortusme,
            perform_standard_pred=True,      # tüm görüntüyle bir tahmin daha: büyük nesneler kaçmasın
            postprocess_type="GREEDYNMM",    # dilim sınırında bölünen kutuları birleştir (SAHI makalesi)
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        kutular = sorted(sonuc.object_prediction_list, key=lambda o: o.score.value, reverse=True)
        for o in kutular[:maks_tespit]:      # görüntü başına en fazla maks_tespit tahmin
            x, y, w, h = o.bbox.to_xywh()
            tahminler.append({
                "image_id": g["id"],
                "category_id": int(o.category.id) + 1,   # YOLO 0 → COCO 1
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "score": round(float(o.score.value), 4),
            })
    sure = time.perf_counter() - baslangic
    return tahminler, len(goruntuler) / sure, [g["id"] for g in goruntuler]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--bolum", required=True, choices=["val", "test"])
    p.add_argument("--agirlik", required=True)
    p.add_argument("--dilim", type=int, default=640, help="Dilim kenar uzunluğu (piksel)")
    p.add_argument("--ortusme", type=float, default=0.2, help="Komşu dilimlerin örtüşme oranı")
    p.add_argument("--ad", default=None, help="Sonuç dosyası adı (varsayılan yolov8s_sahi_<dilim>)")
    p.add_argument("--sinir", type=int, default=None, help="Hızlı deneme: yalnızca ilk N görüntü")
    a = p.parse_args()

    kok = Path("data/yolo") / a.veri
    gt_json = kok / f"coco_{a.bolum}.json"
    maks = MAKS_TESPIT[a.veri]
    tahminler, fps, kullanilan = sahi_tahmin(a.agirlik, gt_json, kok / "images" / a.bolum,
                                             a.dilim, a.ortusme, maks, a.sinir)
    print(f"{len(tahminler)} tahmin, {fps:.1f} görüntü/sn")

    if a.sinir:  # deneme modunda yalnızca kullanılan görüntülerin gerçek kutularıyla değerlendir
        gt = json.loads(gt_json.read_text(encoding="utf-8"))
        secili = set(kullanilan)
        gt["images"] = [g for g in gt["images"] if g["id"] in secili]
        gt["annotations"] = [k for k in gt["annotations"] if k["image_id"] in secili]
        gt_json = Path("data/tahminler/_deneme_gt.json")
        gt_json.parent.mkdir(parents=True, exist_ok=True)
        gt_json.write_text(json.dumps(gt), encoding="utf-8")

    genel, sinif_ap = coco_degerlendir(gt_json, tahminler, maks)
    print("\nGenel:", {k: round(v * 100, 1) for k, v in genel.items()})
    print("Sınıf bazında AP (%):")
    for ad, d in sinif_ap.items():
        print(f"  {ad:16s} AP={d['AP'] * 100:5.1f}  AP50={d['AP50'] * 100:5.1f}")

    if not a.sinir:  # deneme sonuçları kaydedilmez
        ad = a.ad or f"yolov8s_sahi_{a.dilim}"
        sonuclari_kaydet(ad, a.veri, a.bolum, genel, sinif_ap, fps, maks, tahminler)


if __name__ == "__main__":
    main()