"""YOLO formatındaki etiketleri COCO formatına (tek bir .json dosyası) çevirir.

Neden gerekli: Dört modelin (YOLOv8s, YOLOv8s + SAHI, Faster R-CNN, SSD300) sonuçlarını
literatürle aynı ölçüyle (COCO AP) değerlendirebilmek için gerçek kutuların COCO
formatında olması gerekir. Değerlendirmeyi pycocotools bu dosya üzerinden yapacak.
"""

import json
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm


def sinif_adlarini_oku(veri_kok):
    """veri.yaml dosyasından sınıf adlarını sırayla okur: ['pedestrian', 'people', ...]."""
    with open(Path(veri_kok) / "veri.yaml", encoding="utf-8") as f:
        ayarlar = yaml.safe_load(f)
    adlar = ayarlar["names"]
    return [adlar[i] for i in sorted(adlar)]


def yolo_bolumunu_cocoya_cevir(veri_kok, bolum):
    """Bir bölümün (train/val/test) YOLO etiketlerini COCO sözlüğüne çevirir."""
    veri_kok = Path(veri_kok)
    sinif_adlari = sinif_adlarini_oku(veri_kok)

    coco = {
        "images": [],
        "annotations": [],
        # COCO'da sınıf numaraları 1'den başlar: YOLO 0 → COCO 1
        "categories": [{"id": i + 1, "name": ad} for i, ad in enumerate(sinif_adlari)],
    }

    goruntuler = sorted((veri_kok / "images" / bolum).glob("*.jpg"))
    kutu_no = 1
    for goruntu_no, yol in enumerate(tqdm(goruntuler, desc=f"{veri_kok.name} {bolum}"), start=1):
        with Image.open(yol) as img:
            gen, yuk = img.size
        coco["images"].append({"id": goruntu_no, "file_name": yol.name, "width": gen, "height": yuk})

        etiket = veri_kok / "labels" / bolum / f"{yol.stem}.txt"
        if not etiket.exists():
            continue
        for satir in etiket.read_text(encoding="utf-8").splitlines():
            if not satir.strip():
                continue
            s, cx, cy, w, h = satir.split()
            w_px = float(w) * gen
            h_px = float(h) * yuk
            x_px = float(cx) * gen - w_px / 2   # merkezden sol üst köşeye
            y_px = float(cy) * yuk - h_px / 2
            coco["annotations"].append({
                "id": kutu_no,
                "image_id": goruntu_no,
                "category_id": int(s) + 1,
                "bbox": [round(x_px, 2), round(y_px, 2), round(w_px, 2), round(h_px, 2)],
                "area": round(w_px * h_px, 2),   # küçük/orta/büyük ayrımı bu alana göre yapılır
                "iscrowd": 0,
            })
            kutu_no += 1
    return coco


def veri_setini_cevir(veri_kok, bolumler=("val", "test")):
    """Verilen bölümleri çevirir ve her birini veri_kok/coco_<bolum>.json olarak kaydeder."""
    for bolum in bolumler:
        coco = yolo_bolumunu_cocoya_cevir(veri_kok, bolum)
        hedef = Path(veri_kok) / f"coco_{bolum}.json"
        hedef.write_text(json.dumps(coco), encoding="utf-8")
        print(f"{hedef}: {len(coco['images'])} görüntü, {len(coco['annotations'])} kutu")


if __name__ == "__main__":
    for ad in ["visdrone", "uavdt"]:
        veri_setini_cevir(Path("data/yolo") / ad)