"""YOLOv8s eğitimi (Ultralytics).

Örnekler:
  python src\\egit_yolo.py --veri visdrone --epoch 100
  python src\\egit_yolo.py --veri visdrone --devam      (yarıda kalan eğitimi sürdür)
  python src\\egit_yolo.py --veri uavdt --epoch 50 --patience 0 --ad uavdt_yolov8s_640_e50
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2, help="Veri yükleyici işlem sayısı (RAM'e göre)")
    p.add_argument("--patience", type=int, default=20, help="Erken durdurma sabrı; 0 = kapalı")
    p.add_argument("--ad", default=None, help="Çıktı klasörünün adı (runs/yolo/<ad>)")
    p.add_argument("--devam", action="store_true", help="Yarıda kalan eğitimi last.pt'den sürdür")
    a = p.parse_args()

    proje = Path("runs/yolo").resolve()
    ad = a.ad or f"{a.veri}_yolov8s_{a.imgsz}"

    if a.devam:
        son = proje / ad / "weights" / "last.pt"
        print("Eğitim kaldığı yerden sürdürülüyor:", son)
        YOLO(str(son)).train(resume=True, workers=a.workers)
        return

    model = YOLO("yolov8s.pt")          # COCO'da önceden eğitilmiş ağırlıklarla başla
    model.train(
        data=str(Path("data/yolo") / a.veri / "veri.yaml"),
        epochs=a.epoch,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        seed=42,                        # tekrarlanabilirlik için sabit tohum
        deterministic=True,
        patience=a.patience,            # bu kadar epoch iyileşme olmazsa erken dur
        amp=True,                       # karışık hassasiyet: daha az bellek, daha hızlı
        project=str(proje),
        name=ad,
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()