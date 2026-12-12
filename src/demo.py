"""Sunum demosu: eğitilmiş dört modeli tek bir görüntüde çalıştırır ve tahminleri çizer.

Örnekler:
  python src\\demo.py --veri visdrone --goruntu data\\yolo\\visdrone\\images\\test\\9999938_00000_d_0000029.jpg
  python src\\demo.py --veri uavdt --goruntu data\\yolo\\uavdt\\images\\test\\M1303_img000245.jpg --model frcnn
Çıktı: reports/demo/<görüntü>_<model>.png (birden fazla modelde yan yana) ve ekranda tespit sayısı ile süre.
"""

import argparse
import time
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

ESIK = 0.3                                       # çizim için güven eşiği
AGIRLIK = {
    ("visdrone", "yolov8s"): "runs/yolo/visdrone_yolov8s_640/weights/best.pt",
    ("uavdt", "yolov8s"): "runs/yolo/uavdt_yolov8s_640_e50/weights/last.pt",
}
AD = {"yolov8s": "YOLOv8s", "sahi": "YOLOv8s + SAHI", "frcnn": "Faster R-CNN + FPN", "ssd": "SSD300"}
RENK = {"yolov8s": (37, 125, 224), "sahi": (244, 114, 48), "frcnn": (0, 184, 148), "ssd": (242, 166, 0)}


def sinif_adlari(veri):
    with open(Path("data/yolo") / veri / "veri.yaml", encoding="utf-8") as f:
        adlar = yaml.safe_load(f)["names"]
    return [adlar[i] for i in sorted(adlar)]


def tahmin_et(model_ad, veri, yol, cihaz):
    """[(x1, y1, x2, y2, skor, sınıf_no)] listesi (sınıf 0'dan başlar) ve süre (sn) döndürür."""
    if model_ad in ("yolov8s", "sahi"):
        agirlik = AGIRLIK[(veri, "yolov8s")]
        if model_ad == "yolov8s":
            from ultralytics import YOLO
            model = YOLO(agirlik)
            t0 = time.perf_counter()
            r = model.predict(str(yol), imgsz=640, conf=ESIK, verbose=False)[0]
            sure = time.perf_counter() - t0
            return [(*b, s, int(c)) for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())], sure
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=agirlik, confidence_threshold=ESIK,
                                                   device="cuda:0" if cihaz.type == "cuda" else "cpu", image_size=640)
        t0 = time.perf_counter()
        r = get_sliced_prediction(str(yol), model, slice_height=512, slice_width=512, overlap_height_ratio=0.2,
                                  overlap_width_ratio=0.2, perform_standard_pred=True, verbose=0)
        sure = time.perf_counter() - t0
        return [(*o.bbox.to_xyxy(), o.score.value, o.category.id) for o in r.object_prediction_list], sure

    from egit_torchvision import model_olustur      # Faster R-CNN ve SSD300
    from torchvision.io import ImageReadMode, read_image
    model = model_olustur(model_ad, len(sinif_adlari(veri)), veri).to(cihaz)
    ck = torch.load(Path("runs/tv") / f"{veri}_{model_ad}" / "weights" / "last.pt", map_location=cihaz)
    model.load_state_dict(ck["model"])
    model.eval()
    img = read_image(str(yol), ImageReadMode.RGB).float().div(255).to(cihaz)
    with torch.no_grad():
        t0 = time.perf_counter()
        c = model([img])[0]
        if cihaz.type == "cuda":
            torch.cuda.synchronize()
        sure = time.perf_counter() - t0
    return [(*b, s, int(l) - 1) for b, s, l in zip(c["boxes"].tolist(), c["scores"].tolist(), c["labels"].tolist()) if s >= ESIK], sure


def yazi_tipi(boy):
    try:
        return ImageFont.load_default(size=boy)      # Pillow ≥ 10.1
    except TypeError:
        return ImageFont.load_default()


def ciz(img, tahminler, adlar, renk):
    img = img.copy()
    d = ImageDraw.Draw(img)
    kalin = max(2, img.width // 700)
    font = yazi_tipi(max(12, img.width // 110))
    for x1, y1, x2, y2, s, c in tahminler:
        d.rectangle([x1, y1, x2, y2], outline=renk, width=kalin)
        d.text((x1 + 2, max(0, y1 - font.size - 2) if hasattr(font, "size") else max(0, y1 - 12)), f"{adlar[c]} {s:.2f}", fill=renk, font=font)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--goruntu", required=True)
    p.add_argument("--model", default="hepsi", choices=["hepsi", *AD])
    a = p.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adlar = sinif_adlari(a.veri)
    yol = Path(a.goruntu)
    img = Image.open(yol).convert("RGB")
    modeller = list(AD) if a.model == "hepsi" else [a.model]

    paneller = []
    for m in modeller:
        tahminler, sure = tahmin_et(m, a.veri, yol, cihaz)
        print(f"{AD[m]:20s} {len(tahminler):4d} tespit (güven ≥ {ESIK})  {sure * 1000:7.1f} ms")
        panel = ciz(img, tahminler, adlar, RENK[m])
        d = ImageDraw.Draw(panel)
        baslik_font = yazi_tipi(max(20, img.width // 35))
        metin = f"{AD[m]}: {len(tahminler)} tespit"
        x0, y0, x1, y1 = d.textbbox((12, 12), metin, font=baslik_font)
        d.rectangle([x0 - 8, y0 - 6, x1 + 8, y1 + 6], fill=(20, 33, 61))
        d.text((12, 12), metin, fill=(255, 255, 255), font=baslik_font)
        paneller.append(panel)

    sutun = 2 if len(paneller) > 1 else 1
    satir = (len(paneller) + sutun - 1) // sutun
    tuval = Image.new("RGB", (img.width * sutun, img.height * satir), "white")
    for i, panel in enumerate(paneller):
        tuval.paste(panel, ((i % sutun) * img.width, (i // sutun) * img.height))
    hedef = Path("reports/demo") / f"{yol.stem}_{a.model}.png"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    tuval.save(hedef)
    print("Kaydedildi:", hedef)


if __name__ == "__main__":
    main()