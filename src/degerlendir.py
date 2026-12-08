"""Ortak değerlendirme: bir modelin tahminlerini COCO AP ile ölçer.

Dört modelin hepsi aynı fonksiyondan (coco_degerlendir) geçer; böylece sonuçlar hem
birbiriyle hem de literatürle (COCO AP) karşılaştırılabilir.

Örnek (YOLOv8s):
  python src\\degerlendir.py --veri visdrone --bolum val --agirlik runs\\yolo\\visdrone_yolov8s_640\\weights\\best.pt --ad yolov8s
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Tüm modeller için aynı ayarlar (raporda belirtilecek)
GUVEN_ESIGI = 0.01      # bu skorun altındaki tahminler değerlendirmeye alınmaz
# Görüntü başına en fazla tahmin: VisDrone resmi değerlendirmesi 500, UAVDT literatürü COCO varsayılanı 100 kullanır
MAKS_TESPIT = {"visdrone": 500, "uavdt": 100}


def coco_degerlendir(gt_json, tahminler, maks_tespit):
    """Tahminleri (COCO formatında sözlük listesi) gerçek kutularla karşılaştırır.
    Genel metrikleri ve sınıf bazında AP'leri döndürür."""
    gt = COCO(str(gt_json))
    if not tahminler:
        raise ValueError("Hiç tahmin yok: model çıktısını kontrol edin.")
    dt = gt.loadRes(tahminler)

    e = COCOeval(gt, dt, iouType="bbox")
    e.params.maxDets = [1, 10, maks_tespit]    # AP'ler son değerle hesaplanır
    e.evaluate()
    e.accumulate()
    e.summarize()

    s = e.stats
    adlar = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    genel = {ad: float(s[i]) for i, ad in enumerate(adlar)}
    genel["AR"] = float(s[8])   # en büyük maxDet ile ortalama recall
        # COCO'nun özet tablosu genel AP'yi her zaman maxDets=100 ile basar; biz en büyük maxDet ile hesaplıyoruz
    tum_p = e.eval["precision"][:, :, :, 0, -1]
    genel["AP"] = float(np.mean(tum_p[tum_p > -1]))

    # Sınıf bazında AP: precision dizisi [IoU, recall, sınıf, alan, maxDet]
    p = e.eval["precision"]
    sinif_ap = {}
    for k, kat_id in enumerate(e.params.catIds):
        ad = gt.cats[int(kat_id)]["name"]
        tum = p[:, :, k, 0, -1]          # tüm IoU eşikleri, tüm alanlar, en büyük maxDet
        iou50 = p[0, :, k, 0, -1]        # yalnızca IoU=0.50
        sinif_ap[ad] = {
            "AP": float(np.mean(tum[tum > -1])) if (tum > -1).any() else float("nan"),
            "AP50": float(np.mean(iou50[iou50 > -1])) if (iou50 > -1).any() else float("nan"),
        }
    return genel, sinif_ap


def yolo_tahmin(agirlik, gt_json, goruntu_klasoru, maks_tespit, imgsz=640):
    """Ultralytics modeliyle tahmin yapar, COCO formatında tahmin listesi ve FPS döndürür."""
    from ultralytics import YOLO

    gt = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    ad_to_id = {g["file_name"]: g["id"] for g in gt["images"]}
    model = YOLO(str(agirlik))

    yollar = [Path(goruntu_klasoru) / ad for ad in ad_to_id]
    tahminler = []
    baslangic = time.perf_counter()
    for sonuc in model.predict(source=str(goruntu_klasoru), stream=True, imgsz=imgsz, batch=1,
                               conf=GUVEN_ESIGI, iou=0.7, max_det=maks_tespit, verbose=False):
        gid = ad_to_id[Path(sonuc.path).name]
        kutular = sonuc.boxes
        for (x1, y1, x2, y2), skor, sinif in zip(kutular.xyxy.tolist(), kutular.conf.tolist(), kutular.cls.tolist()):
            tahminler.append({
                "image_id": gid,
                "category_id": int(sinif) + 1,            # YOLO 0 → COCO 1
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(skor, 4),
            })
    sure = time.perf_counter() - baslangic
    return tahminler, len(yollar) / sure


def sonuclari_kaydet(ad, veri, bolum, genel, sinif_ap, fps, maks_tespit, tahminler=None):
    """Metrikleri reports/sonuclar/<veri>_<bolum>_<ad>.json dosyasına yazar."""
    klasor = Path("reports/sonuclar")
    klasor.mkdir(parents=True, exist_ok=True)
    kayit = {"model": ad, "veri": veri, "bolum": bolum, "fps": fps, "genel": genel, "sinif": sinif_ap,
             "ayarlar": {"guven_esigi": GUVEN_ESIGI, "maks_tespit": maks_tespit}}
    hedef = klasor / f"{veri}_{bolum}_{ad}.json"
    hedef.write_text(json.dumps(kayit, indent=2, ensure_ascii=False), encoding="utf-8")
    if tahminler is not None:   # büyük olduğu için git dışında, data/ altında tutulur
        (Path("data/tahminler")).mkdir(parents=True, exist_ok=True)
        Path(f"data/tahminler/{veri}_{bolum}_{ad}.json").write_text(json.dumps(tahminler), encoding="utf-8")
    print("Kaydedildi:", hedef)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--bolum", required=True, choices=["val", "test"])
    p.add_argument("--agirlik", required=True)
    p.add_argument("--ad", required=True, help="Sonuç dosyası için model adı, ör. yolov8s")
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()

    kok = Path("data/yolo") / a.veri
    gt_json = kok / f"coco_{a.bolum}.json"
    maks = MAKS_TESPIT[a.veri]
    tahminler, fps = yolo_tahmin(a.agirlik, gt_json, kok / "images" / a.bolum, maks, a.imgsz)
    print(f"{len(tahminler)} tahmin, {fps:.1f} görüntü/sn")
    genel, sinif_ap = coco_degerlendir(gt_json, tahminler, maks)

    print("\nGenel:", {k: round(v * 100, 1) for k, v in genel.items()})
    print("Sınıf bazında AP (%):")
    for ad, d in sinif_ap.items():
        print(f"  {ad:16s} AP={d['AP'] * 100:5.1f}  AP50={d['AP50'] * 100:5.1f}")
    sonuclari_kaydet(a.ad, a.veri, a.bolum, genel, sinif_ap, fps, maks, tahminler)


if __name__ == "__main__":
    main()