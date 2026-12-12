# İHA Görüntülerinde Derin Öğrenme Tabanlı Nesne Tespiti Yöntemlerinin Karşılaştırılması

- **Ders:** Uygulamalı Yapay Zeka (Dönem Projesi) – Dr. Öğr. Üyesi Hayri İncekara
- **Öğrenci:** Betül Soyer – 241230016
- **Bölüm:** Yapay Zeka ve Makine Öğrenmesi, Konya Teknik Üniversitesi

## Özet

Drone (İHA) görüntülerinde nesne tespiti için dört yöntem, iki kamuya açık veri setinde **aynı ön işleme, aynı veri bölümleri ve aynı değerlendirme koduyla** karşılaştırılmıştır:

| Model | Tür | Seçilme gerekçesi |
|---|---|---|
| YOLOv8s | Tek aşamalı, çapasız (Ultralytics) | Hızlı temel model, çok ölçekli başlıklar |
| YOLOv8s + SAHI | Aynı ağırlıklar + dilimlemeli çıkarım | Küçük nesne baskınlığına doğrudan çözüm |
| Faster R-CNN + FPN (ResNet-50) | İki aşamalı (torchvision) | Literatürde (ClusDet, DMNet) temel dedektör |
| SSD300 (VGG-16) | Tek aşamalı, 300×300 giriş (torchvision) | Bu veri setlerine "uygun olmayan" model |

## Sonuçlar (COCO metrikleri, %)

Yok sayılacak bölgeler (ignore regions) resmi değerlendirme araçlarındaki gibi hesaba katılmıştır. Tüm tablolar: [`reports/sonuc_tablolari.md`](reports/sonuc_tablolari.md).

| Model | VisDrone test-dev AP | AP_S | UAVDT test AP | AP_S | FPS (VisDrone / UAVDT) |
|---|---|---|---|---|---|
| YOLOv8s | 17.1 | 7.8 | 15.9 | 11.3 | 112.9 / 124.4 |
| YOLOv8s + SAHI (dilim 512) | **21.3** | **13.8** | 15.2 | 11.3 | 1.7 / 9.6 |
| Faster R-CNN + FPN | 19.1 | 9.6 | **17.3** | **12.3** | 11.5 / 13.6 |
| SSD300 | 5.3 | 0.9 | 7.1 | 4.0 | 42.7 / 74.6 |

VisDrone doğrulama kümesinde (literatür protokolü): YOLOv8s 21.8, YOLOv8s + SAHI 27.3, Faster R-CNN + FPN 24.8, SSD300 6.6 AP. FPS: RTX 4050 Laptop GPU, batch 1, veri okuma ve son işleme dahil.

**Ana bulgular:** SAHI, VisDrone'da küçük nesne başarımını belirgin biçimde artırırken düşük çözünürlüklü UAVDT karelerinde katkı sağlamamıştır. UAVDT'de truck sınıfı dört modelde de çökmektedir (az örnek + eğitim–test ölçek farkı). SSD300 küçük nesneleri neredeyse hiç bulamamaktadır.

## Veri Setleri

- **VisDrone2019-DET** – 6 471 / 548 / 1 610 (train / val / test-dev) görüntü, 10 sınıf.
  Zhu vd., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI, 2022. İndirme: https://github.com/VisDrone/VisDrone-Dataset (Task 1)
- **UAVDT (UAV-benchmark-M)** – 50 dizi, 40 735 kare, 3 sınıf (car, truck, bus).
  Du vd., "The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking", ECCV 2018. İndirme: https://sites.google.com/view/grli-uavdt/

Veri setleri depoya eklenmemiştir; `data/VisDrone2019-DET-train`, `data/VisDrone2019-DET-val`, `data/VisDrone2019-DET-test-dev` ve `data/UAVDT/` altına açılır.

### Ön işleme ve bölme

- VisDrone: "ignored regions" (0) ve "others" (11) kutuları ile geçersiz kutular çıkarıldı.
- UAVDT: doğrulama için 6 eğitim dizisi **dizi bazında** ayrıldı (ardışık kareler arasında sızıntı olmasın diye; tohum 42). Eğitim/doğrulamada 10 karede bir örnekleme, test kümesi tamamen kullanıldı (1 884 / 511 / 16 580 kare). Etiketsiz kareler çıkarıldı.
- Etiketler YOLO biçimine (eğitim) ve COCO JSON biçimine (değerlendirme) çevrildi.

## Proje Yapısı

```
uyz_uav_object_detection/
├── notebooks/
│   ├── 01_visdrone_eda.ipynb        # VisDrone keşifsel veri analizi
│   ├── 02_uavdt_eda.ipynb           # UAVDT keşifsel veri analizi
│   └── 03_on_isleme.ipynb           # ön işleme ve YOLO biçimine dönüştürme
├── src/
│   ├── visdrone_okuma.py, uavdt_okuma.py   # ham etiketleri okuma
│   ├── yolo_formatina_cevir.py      # ön işleme, bölme, YOLO biçimi
│   ├── coco_donustur.py             # val/test etiketleri → COCO JSON
│   ├── egit_yolo.py                 # YOLOv8s eğitimi
│   ├── egit_torchvision.py          # Faster R-CNN + FPN ve SSD300 eğitimi/değerlendirmesi
│   ├── degerlendir.py               # ortak COCO değerlendirmesi (YOLOv8s)
│   ├── sahi_cikarim.py              # YOLOv8s + SAHI dilimlemeli çıkarım
│   ├── yoksay_bolgeleri.py          # yok sayılacak bölgelerle yeniden değerlendirme
│   ├── sonuc_analizi.py             # sonuç tabloları ve grafikler
│   ├── ornek_tahminler.py           # başarılı / başarısız tahmin örnekleri
│   ├── diyagramlar.py               # iş akışı ve mimari blok diyagramları
│   └── demo.py                      # tek görüntüde dört modelin canlı tahmini
└── reports/
    ├── sonuclar/, sonuclar_yoksay/  # her model × küme için metrikler (JSON)
    ├── egitim_egrileri/             # epoch başına kayıp ve doğrulama metrikleri (CSV)
    ├── figures/                     # tüm grafikler, örnekler ve diyagramlar
    ├── sonuc_tablolari.md, literatur.md, yontem_secimi.md
    └── Faz1_Raporu_Betul_Soyer.docx
```

## Kurulum

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```

Deneyler: Windows 11, Python 3.12, PyTorch 2.15 (CUDA), RTX 4050 Laptop 6 GB, 16 GB RAM.

## Deneylerin Yeniden Üretilmesi

```
# 1) Ön işleme: notebooks/03_on_isleme.ipynb, ardından COCO etiketleri
python src\coco_donustur.py

# 2) Eğitim
python src\egit_yolo.py --veri visdrone
python src\egit_yolo.py --veri uavdt --epoch 50 --patience 0 --ad uavdt_yolov8s_640_e50
python src\egit_torchvision.py egit --model frcnn --veri visdrone      # ve --veri uavdt
python src\egit_torchvision.py egit --model ssd --veri visdrone --val-aralik 2   # ve --veri uavdt

# 3) Değerlendirme (örnek: VisDrone test-dev)
python src\degerlendir.py --veri visdrone --bolum test --agirlik runs\yolo\visdrone_yolov8s_640\weights\best.pt --ad yolov8s
python src\sahi_cikarim.py --veri visdrone --bolum test --agirlik runs\yolo\visdrone_yolov8s_640\weights\best.pt --dilim 512
python src\egit_torchvision.py degerlendir --model frcnn --veri visdrone --bolum test
python src\yoksay_bolgeleri.py

# 4) Tablolar, grafikler, örnekler, diyagramlar
python src\sonuc_analizi.py
python src\ornek_tahminler.py --veri visdrone
python src\diyagramlar.py
```

Yarıda kalan eğitimler aynı komutun sonuna `--devam` eklenerek sürdürülebilir.

## Demo

Eğitilmiş dört modeli tek bir görüntüde çalıştırır, tespit sayısını ve süreyi yazar, tahminleri yan yana çizer (`reports/demo/`):

```
python src\demo.py --veri visdrone --goruntu data\yolo\visdrone\images\test\9999938_00000_d_0000029.jpg
python src\demo.py --veri uavdt --goruntu data\yolo\uavdt\images\test\M1303_img000245.jpg --model frcnn
```

## Kapsam Değişikliği

29 Eylül 2026'da yüklenen proje önerisinin konusu "çoklu İHA formasyon kontrolünde derin pekiştirmeli öğrenme algoritmalarının karşılaştırılması" idi. Faz 1 rapor şablonu hazır veri setlerinin analizini ve aynı veri setlerini kullanan çalışmalarla karşılaştırmayı istediği için proje, aynı alanda kalarak İHA görüntülerinde nesne tespitine çevrilmiştir. Değişiklik 31 Ekim 2026'da ders sorumlusuna bildirilmiş ve onaylanmıştır.

## Proje Durumu

- [x] Faz 1: veri analizi, ön işleme, literatür taraması, yöntem seçimi (sunum: 10 Kasım 2026)
- [x] Faz 2: dört modelin eğitimi ve değerlendirilmesi, sonuç analizi, bildiri ve sunum

## Not

Kodların yazılmasında ve rapor taslağının hazırlanmasında yapay zekâ asistanı (Anthropic Claude) desteği alınmıştır; deneyler, sonuçların kontrolü ve son metin yazarın sorumluluğundadır.
