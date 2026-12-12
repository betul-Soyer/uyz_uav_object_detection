"""Yok sayılacak bölgeleri (ignore regions) COCO etiket dosyalarına ekler ve kayıtlı tahminleri yeniden değerlendirir.

Neden gerekli: Her iki veri seti de etiketlenemeyecek kadar kalabalık ya da belirsiz alanları ayrıca işaretler
(VisDrone: kategori 0 "ignored regions"; UAVDT: <dizi>_gt_ignore.txt). Resmi değerlendirme araçları bu alanlara
düşen tahminleri ne doğru ne yanlış sayar; yok sayar. Bu bölgeler değerlendirmeye katılmazsa, modelin bu
alanlarda gerçekten var olan taşıtları bulması "yanlış pozitif" sayılır ve AP olduğundan düşük çıkar.

Yöntem: Bölgeler COCO dosyasına "iscrowd": 1 olarak (her sınıf için birer kopya) eklenir. pycocotools,
bir gerçek nesneyle eşleşmeyen ama alanının ≥ IoU eşiği kadarı böyle bir bölgenin içinde kalan tahmini yok sayar.

Çalıştırma:
  python src\\yoksay_bolgeleri.py
Çıktılar:
  data/yolo/<veri>/coco_<bolum>_yoksay.json
  reports/sonuclar_yoksay/<veri>_<bolum>_<model>.json   (data/tahminler/ içindeki her tahmin dosyası için)
"""

import json
from collections import defaultdict
from pathlib import Path

from degerlendir import MAKS_TESPIT, coco_degerlendir

VISDRONE_KLASOR = {"val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}
UAVDT_GT = Path("data/UAVDT/UAV-benchmark-MOTD_v1.0/GT")


def visdrone_bolgeleri(bolum):
    """{dosya_adı: [[x, y, w, h], ...]} — etiket dosyalarındaki kategori 0 kutuları."""
    bolgeler = defaultdict(list)
    for f in (Path("data") / VISDRONE_KLASOR[bolum] / "annotations").glob("*.txt"):
        for satir in f.read_text(encoding="utf-8").splitlines():
            d = satir.strip().rstrip(",").split(",")
            if len(d) >= 6 and int(d[5]) == 0:
                bolgeler[f.stem + ".jpg"].append([float(v) for v in d[:4]])
    return bolgeler


def uavdt_bolgeleri():
    """{"M0601_img000260.jpg": [[x, y, w, h], ...]} — <dizi>_gt_ignore.txt satırları (kare, id, x, y, w, h, ...)."""
    bolgeler = defaultdict(list)
    for f in UAVDT_GT.glob("*_gt_ignore.txt"):
        dizi = f.name[:5]
        for satir in f.read_text(encoding="utf-8").splitlines():
            d = satir.strip().split(",")
            if len(d) >= 6:
                bolgeler[f"{dizi}_img{int(d[0]):06d}.jpg"].append([float(v) for v in d[2:6]])
    return bolgeler


def yoksay_dosyasi_olustur(veri, bolum):
    kaynak = Path("data/yolo") / veri / f"coco_{bolum}.json"
    gt = json.loads(kaynak.read_text(encoding="utf-8"))
    bolgeler = visdrone_bolgeleri(bolum) if veri == "visdrone" else uavdt_bolgeleri()
    kat_idler = [c["id"] for c in gt["categories"]]
    sonraki_id = max(a["id"] for a in gt["annotations"]) + 1
    bolge_sayisi = goruntu_sayisi = 0
    for img in gt["images"]:
        b = bolgeler.get(img["file_name"], [])
        if b:
            goruntu_sayisi += 1
        for x, y, w, h in b:
            if w <= 0 or h <= 0:
                continue
            bolge_sayisi += 1
            for k in kat_idler:            # yok sayma sınıftan bağımsızdır → her sınıf için bir kopya
                gt["annotations"].append({"id": sonraki_id, "image_id": img["id"], "category_id": k,
                                          "bbox": [x, y, w, h], "area": w * h, "iscrowd": 1})
                sonraki_id += 1
    hedef = kaynak.with_name(f"coco_{bolum}_yoksay.json")
    hedef.write_text(json.dumps(gt), encoding="utf-8")
    print(f"{hedef}: {goruntu_sayisi}/{len(gt['images'])} görüntüde {bolge_sayisi} yok sayılacak bölge")
    return hedef


def main():
    cikti = Path("reports/sonuclar_yoksay")
    cikti.mkdir(parents=True, exist_ok=True)
    for veri, bolumler in {"visdrone": ["val", "test"], "uavdt": ["test"]}.items():
        for bolum in bolumler:
            gt_json = yoksay_dosyasi_olustur(veri, bolum)
            for f in sorted(Path("data/tahminler").glob(f"{veri}_{bolum}_*.json")):
                eski = Path("reports/sonuclar") / f.name
                if not eski.exists():
                    continue
                kayit = json.loads(eski.read_text(encoding="utf-8"))
                genel, sinif_ap = coco_degerlendir(gt_json, json.loads(f.read_text(encoding="utf-8")), MAKS_TESPIT[veri])
                print(f"  {f.stem:34s} AP {kayit['genel']['AP'] * 100:5.1f} → {genel['AP'] * 100:5.1f}")
                kayit.update(genel=genel, sinif=sinif_ap)
                kayit["ayarlar"]["yok_sayilan_bolgeler"] = True
                (cikti / f.name).write_text(json.dumps(kayit, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
