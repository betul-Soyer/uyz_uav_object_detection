"""YOLOv8s eğitimi (Ultralytics). Örnek: python src\\egit_yolo.py --veri visdrone --epoch 1 --ad deneme"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ad", default=None, help="Çıktı klasörünün adı (runs/yolo/<ad>)")
    a = p.parse_args()

    veri_yaml = Path("data/yolo") / a.veri / "veri.yaml"
    model = YOLO("yolov8s.pt")          # COCO'da önceden eğitilmiş ağırlıklarla başla
    model.train(
        data=str(veri_yaml),
        epochs=a.epoch,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=4,
        seed=42,                        # tekrarlanabilirlik için sabit tohum
        deterministic=True,
        patience=20,                    # 20 epoch iyileşme olmazsa erken dur
        amp=True,                       # karışık hassasiyet: daha az bellek, daha hızlı
        project=str(Path("runs/yolo").resolve()),
        name=a.ad or f"{a.veri}_yolov8s_{a.imgsz}",
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()