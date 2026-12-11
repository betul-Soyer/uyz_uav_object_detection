"""Faster R-CNN + FPN ve SSD300 eğitimi / değerlendirmesi (torchvision).

İki model de COCO'da önceden eğitilmiş ağırlıklarla başlar; yalnızca sınıf sayısına bağlı
çıkış katmanları yeniden oluşturulup veri setimizde ince ayar yapılır. Veri olarak YOLO
dönüşümünde ürettiğimiz data/yolo/<veri>/ klasörleri (aynı bölmeler) kullanılır.

Örnekler:
  python src\\egit_torchvision.py egit --model frcnn --veri visdrone --epoch 12
  python src\\egit_torchvision.py egit --model frcnn --veri visdrone --epoch 1 --sinir 50 --ad deneme
  python src\\egit_torchvision.py egit --model frcnn --veri visdrone --devam
  python src\\egit_torchvision.py degerlendir --model frcnn --veri visdrone --bolum val
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    SSD300_VGG16_Weights,
    fasterrcnn_resnet50_fpn,
    ssd300_vgg16,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.ops import box_iou
from tqdm import tqdm

from degerlendir import GUVEN_ESIGI, MAKS_TESPIT, coco_degerlendir, sonuclari_kaydet

# Model başına eğitim ayarları (raporun parametre tablosuna girecek)
AYARLAR = {
    # torchvision referansı: 16 görüntülük batch için lr 0.02 → batch 2 için doğrusal ölçek 0.0025
    "frcnn": {"batch": 2, "lr": 0.0025, "momentum": 0.9, "weight_decay": 1e-4, "epoch": 12,
              "adimlar": (8, 11)},
    # torchvision referansı: lr 0.002, momentum 0.9, weight decay 5e-4
    # COCO ağırlıklarından ince ayar + donanım süresi sınırı nedeniyle 24 epoch (raporda belirtilecek)
    "ssd": {"batch": 16, "lr": 0.002, "momentum": 0.9, "weight_decay": 5e-4, "epoch": 24,
            "adimlar": (16, 22)},
}


# --------------------------------------------------------------------------- veri
class YoloKlasorVeriSeti(Dataset):
    """data/yolo/<veri>/images/<bolum> ve labels/<bolum> klasörlerini okur.
    Hedefler torchvision'un beklediği biçimde: kutular piksel (x1, y1, x2, y2), sınıf 1'den başlar
    (0 numara torchvision'da arka plana ayrılmıştır)."""

    def __init__(self, kok, bolum, egitim=False, sinir=None):
        self.goruntuler = sorted((Path(kok) / "images" / bolum).glob("*.jpg"))[:sinir]
        self.etiketler = Path(kok) / "labels" / bolum
        self.egitim = egitim

    def __len__(self):
        return len(self.goruntuler)

    def __getitem__(self, i):
        yol = self.goruntuler[i]
        img = read_image(str(yol), ImageReadMode.RGB).float() / 255.0   # [3, Y, G], 0–1 aralığı
        _, yuk, gen = img.shape

        kutular, siniflar = [], []
        etiket = self.etiketler / f"{yol.stem}.txt"
        if etiket.exists():
            for satir in etiket.read_text(encoding="utf-8").splitlines():
                if not satir.strip():
                    continue
                s, cx, cy, w, h = map(float, satir.split())
                x1, y1 = (cx - w / 2) * gen, (cy - h / 2) * yuk
                x2, y2 = (cx + w / 2) * gen, (cy + h / 2) * yuk
                if x2 - x1 >= 1 and y2 - y1 >= 1:          # 1 pikselden küçük kutular kararsızlık yaratır
                    kutular.append([x1, y1, x2, y2])
                    siniflar.append(int(s) + 1)
        kutular = torch.tensor(kutular, dtype=torch.float32).reshape(-1, 4)
        siniflar = torch.tensor(siniflar, dtype=torch.int64)

        if self.egitim and random.random() < 0.5:           # veri artırma: yatay çevirme (yalnızca eğitimde)
            img = img.flip(-1)
            kutular[:, [0, 2]] = gen - kutular[:, [2, 0]]

        return img, {"boxes": kutular, "labels": siniflar}, yol.name


def birlestir(batch):
    """Farklı boyuttaki görüntüleri liste olarak bir arada tutar (detection modelleri böyle ister)."""
    return tuple(zip(*batch))


# --------------------------------------------------------------------------- model
def sinif_adlari(veri):
    with open(Path("data/yolo") / veri / "veri.yaml", encoding="utf-8") as f:
        adlar = yaml.safe_load(f)["names"]
    return [adlar[i] for i in sorted(adlar)]


def parcali_iou(kutular1, kutular2, parca=64):
    """box_iou'nun bellek dostu hâli: gerçek kutuları 64'lük parçalar hâlinde işler.
    VisDrone'da bazı görüntülerde ~900 kutu var; bunların ~250.000 çapa ile IoU'su tek seferde
    hesaplanınca ara tensörler 6 GB GPU belleğini aşıyor (CUDA out of memory). Sonuç aynıdır."""
    if len(kutular1) <= parca:
        return box_iou(kutular1, kutular2)
    return torch.cat([box_iou(kutular1[i:i + parca], kutular2) for i in range(0, len(kutular1), parca)])


def model_olustur(ad, sinif_sayisi, veri):
    """COCO ön eğitimli modeli alır, çıkış katmanını (sinif_sayisi + arka plan) için yeniden kurar."""
    maks = MAKS_TESPIT[veri]
    if ad == "frcnn":
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                                        box_score_thresh=GUVEN_ESIGI, box_detections_per_img=maks)
        giris = model.roi_heads.box_predictor.cls_score.in_features      # 1024
        model.roi_heads.box_predictor = FastRCNNPredictor(giris, sinif_sayisi + 1)
        model.rpn.box_similarity = parcali_iou      # bellek taşmasını önler (yukarıdaki açıklama)
    elif ad == "ssd":
        model = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1)
        kanallar = det_utils.retrieve_out_channels(model.backbone, (300, 300))
        capa_sayisi = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDClassificationHead(kanallar, capa_sayisi, sinif_sayisi + 1)
        model.score_thresh = GUVEN_ESIGI
        model.detections_per_img = maks
    else:
        raise ValueError(ad)
    return model


# --------------------------------------------------------------------------- eğitim
def egit(a):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)      # tekrarlanabilirlik
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ayar = AYARLAR[a.model]
    epoch_sayisi = a.epoch or ayar["epoch"]
    kok = Path("data/yolo") / a.veri
    adlar = sinif_adlari(a.veri)
    cikti = Path("runs/tv") / (a.ad or f"{a.veri}_{a.model}")
    (cikti / "weights").mkdir(parents=True, exist_ok=True)

    egitim_veri = YoloKlasorVeriSeti(kok, "train", egitim=True, sinir=a.sinir)
    yukleyici = DataLoader(egitim_veri, batch_size=ayar["batch"], shuffle=True,
                           num_workers=a.workers, collate_fn=birlestir, persistent_workers=a.workers > 0)

    model = model_olustur(a.model, len(adlar), a.veri).to(cihaz)
    parametreler = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(parametreler, lr=ayar["lr"], momentum=ayar["momentum"],
                          weight_decay=ayar["weight_decay"])
    olcek = torch.amp.GradScaler("cuda", enabled=cihaz.type == "cuda")   # karışık hassasiyet

    baslangic_epoch = 0
    if a.devam:
        ck = torch.load(cikti / "weights" / "last.pt", map_location=cihaz)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        olcek.load_state_dict(ck["olcek"])
        baslangic_epoch = ck["epoch"] + 1
        print(f"Kaldığı yerden sürdürülüyor: epoch {baslangic_epoch + 1}")

    log = cikti / "results.csv"
    if baslangic_epoch == 0:
        with open(log, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "sure_sn", "lr", "kayip_toplam", "kayip_detay", "val_AP", "val_AP50"])
        (cikti / "ayarlar.json").write_text(json.dumps(
            {"model": a.model, "veri": a.veri, "epoch": epoch_sayisi, **ayar, "seed": 42,
             "workers": a.workers, "egitim_goruntu": len(egitim_veri)}, indent=2), encoding="utf-8")

    isinma = max(1, min(500, len(yukleyici) - 1))   # ilk 500 adımda öğrenme oranını sıfırdan yavaşça artır
    for ep in range(baslangic_epoch, epoch_sayisi):
        model.train()
        t0 = time.time()
        toplam, detay, n = 0.0, {}, 0
        # Öğrenme oranı planı: "adimlar"daki epoch'lara gelince 10'a bölünür (adım planı)
        temel_lr = ayar["lr"] * 0.1 ** sum(ep >= m for m in ayar["adimlar"])
        for i, (imgs, hedefler, _) in enumerate(tqdm(yukleyici, desc=f"{a.model} {a.veri} {ep + 1}/{epoch_sayisi}")):
            # Isınma: ilk epoch'un ilk adımlarında öğrenme oranı sıfıra yakın başlayıp temel değere çıkar
            carpan = 0.001 + 0.999 * i / isinma if (ep == 0 and i < isinma) else 1.0
            for g in opt.param_groups:
                g["lr"] = temel_lr * carpan
            imgs = [x.to(cihaz) for x in imgs]
            hedefler = [{k: v.to(cihaz) for k, v in h.items()} for h in hedefler]
            with torch.autocast(device_type=cihaz.type, enabled=cihaz.type == "cuda"):
                kayiplar = model(imgs, hedefler)          # eğitim modunda model kayıp sözlüğü döndürür
                kayip = sum(kayiplar.values())
            if not math.isfinite(kayip.item()):
                print("Kayıp sonsuz/NaN oldu, bu batch atlandı:", {k: v.item() for k, v in kayiplar.items()})
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            toplam += kayip.item(); n += 1
            for k, v in kayiplar.items():
                detay[k] = detay.get(k, 0.0) + v.item()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "olcek": olcek.state_dict(), "epoch": ep}, cikti / "weights" / "last.pt")

        val_ap = val_ap50 = ""
        if not a.sinir and (ep + 1) % a.val_aralik == 0:            # doğrulama eğrisi için
            genel, _, _, _ = tahmin_ve_degerlendir(model, a.veri, "val", cihaz)
            val_ap, val_ap50 = round(genel["AP"], 4), round(genel["AP50"], 4)
        with open(log, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep + 1, round(time.time() - t0), opt.param_groups[0]["lr"],
                                    round(toplam / max(n, 1), 4),
                                    json.dumps({k: round(v / max(n, 1), 4) for k, v in detay.items()}),
                                    val_ap, val_ap50])
        print(f"epoch {ep + 1}: kayıp {toplam / max(n, 1):.4f}  val AP {val_ap}  ({time.time() - t0:.0f} sn)")
    print("Eğitim bitti:", cikti / "weights" / "last.pt")


# --------------------------------------------------------------------------- değerlendirme
@torch.no_grad()
def tahmin_ve_degerlendir(model, veri, bolum, cihaz):
    """Modeli bir bölümde çalıştırır, COCO AP ile değerlendirir."""
    model.eval()
    kok = Path("data/yolo") / veri
    gt_json = kok / f"coco_{bolum}.json"
    gt = json.loads(gt_json.read_text(encoding="utf-8"))
    ad_to_id = {g["file_name"]: g["id"] for g in gt["images"]}
    veri_seti = YoloKlasorVeriSeti(kok, bolum)
    yukleyici = DataLoader(veri_seti, batch_size=1, num_workers=2, collate_fn=birlestir)

    tahminler = []
    if cihaz.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for imgs, _, adlar in tqdm(yukleyici, desc=f"tahmin {veri} {bolum}"):
        with torch.autocast(device_type=cihaz.type, enabled=cihaz.type == "cuda"):
            cikti = model([imgs[0].to(cihaz)])[0]
        for (x1, y1, x2, y2), skor, s in zip(cikti["boxes"].float().tolist(), cikti["scores"].float().tolist(),
                                              cikti["labels"].tolist()):
            tahminler.append({"image_id": ad_to_id[adlar[0]], "category_id": int(s),   # zaten 1'den başlıyor
                              "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                              "score": round(skor, 4)})
    if cihaz.type == "cuda":
        torch.cuda.synchronize()
    fps = len(veri_seti) / (time.perf_counter() - t0)
    genel, sinif_ap = coco_degerlendir(gt_json, tahminler, MAKS_TESPIT[veri])
    return genel, sinif_ap, fps, tahminler


def degerlendir(a):
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adlar = sinif_adlari(a.veri)
    model = model_olustur(a.model, len(adlar), a.veri).to(cihaz)
    agirlik = Path(a.agirlik) if a.agirlik else Path("runs/tv") / (a.ad or f"{a.veri}_{a.model}") / "weights" / "last.pt"
    model.load_state_dict(torch.load(agirlik, map_location=cihaz)["model"])
    genel, sinif_ap, fps, tahminler = tahmin_ve_degerlendir(model, a.veri, a.bolum, cihaz)
    print(f"{len(tahminler)} tahmin, {fps:.1f} görüntü/sn")
    print("\nGenel:", {k: round(v * 100, 1) for k, v in genel.items()})
    print("Sınıf bazında AP (%):")
    for ad, d in sinif_ap.items():
        print(f"  {ad:16s} AP={d['AP'] * 100:5.1f}  AP50={d['AP50'] * 100:5.1f}")
    sonuclari_kaydet(a.model, a.veri, a.bolum, genel, sinif_ap, fps, MAKS_TESPIT[a.veri], tahminler)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("islem", choices=["egit", "degerlendir"])
    p.add_argument("--model", required=True, choices=["frcnn", "ssd"])
    p.add_argument("--veri", required=True, choices=["visdrone", "uavdt"])
    p.add_argument("--epoch", type=int, default=None, help="Varsayılan: AYARLAR'daki değer")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--val-aralik", type=int, default=1, help="Kaç epoch'ta bir doğrulama AP'si ölçülsün")
    p.add_argument("--sinir", type=int, default=None, help="Hızlı deneme: yalnızca ilk N eğitim görüntüsü")
    p.add_argument("--ad", default=None, help="Çıktı klasörü adı (runs/tv/<ad>)")
    p.add_argument("--devam", action="store_true", help="last.pt'den sürdür")
    p.add_argument("--bolum", default="val", choices=["val", "test"])
    p.add_argument("--agirlik", default=None)
    a = p.parse_args()
    egit(a) if a.islem == "egit" else degerlendir(a)


if __name__ == "__main__":
    main()