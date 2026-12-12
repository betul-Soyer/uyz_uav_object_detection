"""İş akışı (pipeline) ve dört modelin mimari blok diyagramlarını çizer.

Çıktılar reports/figures/ altına iki biçimde yazılır:
  diyagram_<ad>_dikey.png  – bildiri (tek sütun) için yukarıdan aşağı
  diyagram_<ad>_yatay.png  – sunum için soldan sağa
Çalıştırma: python src\\diyagramlar.py
"""

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Blok türüne göre dolgu rengi (açık tonlar, metin koyu)
RENK = {"giris": "#eeeeee", "veri": "#e3eefc", "omurga": "#d6e6fb", "boyun": "#d4f2ea",
        "bas": "#fde3d4", "cikti": "#eeeeee", "islem": "#fff1cc"}
KENAR, MURE, GRI = "#555555", "#191919", "#555555"

DIYAGRAMLAR = {
    "pipeline": ("Genel iş akışı", [
        ("veri", "Veri setleri", "VisDrone2019-DET: 8 629 görüntü, 10 sınıf\nUAVDT-M: 50 dizi, 40 735 kare, 3 sınıf"),
        ("islem", "Veri analizi (EDA)", "sınıf dağılımı, kutu boyutu, görüntü boyutu,\neksik/boş etiket, RGB kontrolü"),
        ("islem", "Ön işleme", "ignored/others ve geçersiz kutuları çıkar · etiketsiz kareleri çıkar\nYOLO (eğitim) + COCO JSON (değerlendirme) biçimi"),
        ("islem", "Bölme", "VisDrone: resmi train / val / test-dev\nUAVDT: val için 6 dizi ayrıldı (dizi bazında → sızıntı yok)\ntrain/val 1/10 örnekleme, test tamamı"),
        ("omurga", "Eğitim ve doğrulama", "4 model, COCO ön eğitimli ağırlıklardan ince ayar\nveri artırma yalnızca eğitim kümesinde · tohum 42"),
        ("bas", "Test", "COCO AP, AP50, AP75, AP_S/M/L, AR, FPS\nyok sayılacak bölgeler hariç · güven ≥ 0.01"),
        ("cikti", "Analiz ve karşılaştırma", "sınıf bazında AP · doğruluk–hız · eğitim eğrileri\nbaşarılı/başarısız örnekler · literatür"),
    ]),
    "yolov8s": ("YOLOv8s (tek aşamalı, çapasız)", [
        ("giris", "Giriş", "640 × 640 × 3 (oran korunarak doldurma)"),
        ("omurga", "Omurga: CSPDarknet", "Conv 3×3 (adım 2) + C2f blokları, 5 aşama\nSPPF (hızlı uzamsal piramit havuzlama)"),
        ("boyun", "Boyun: PAN-FPN", "yukarı örnekleme + birleştirme, aşağı yol\nP3 80×80×128 · P4 40×40×256 · P5 20×20×512"),
        ("bas", "Ayrık başlık (her ölçek için)", "kutu dalı: 4 × 16 kutu dağılımı (DFL)\nsınıf dalı: C sınıf olasılığı (sigmoid)"),
        ("cikti", "Çıkış", "8 400 aday → NMS (IoU 0.7)\nkutu (x1, y1, x2, y2), skor, sınıf"),
    ]),
    "sahi": ("YOLOv8s + SAHI (dilimlemeli çıkarım)", [
        ("giris", "Giriş", "tam çözünürlüklü görüntü\n(ör. 2000 × 1500)"),
        ("islem", "Dilimleme", "512 × 512 dilimler, %20 örtüşme\n+ tam görüntü (büyük nesneler için)"),
        ("omurga", "YOLOv8s (aynı ağırlıklar)", "her dilim ayrı ayrı 640 × 640 girişe\n→ küçük nesneler büyür"),
        ("boyun", "Koordinat dönüşümü", "dilim tahminleri tam görüntü\nkoordinatlarına taşınır"),
        ("cikti", "Birleştirme ve çıkış", "NMS (IoU 0.5) · görüntü başına\nen yüksek skorlu tahminler"),
    ]),
    "frcnn": ("Faster R-CNN + FPN (iki aşamalı)", [
        ("giris", "Giriş", "kısa kenar 800, uzun kenar ≤ 1333\nImageNet normalizasyonu"),
        ("omurga", "Omurga: ResNet-50", "C2–C5: 256, 512, 1024, 2048 kanal\n(adım 4, 8, 16, 32)"),
        ("boyun", "FPN", "P2–P6, her biri 256 kanal\nyukarıdan aşağı yol + yanal bağlantılar"),
        ("bas", "1. aşama: RPN", "3×3 conv, konum başına 3 çapa (0.5, 1, 2)\nnesnellik + kutu düzeltmesi → öneriler"),
        ("bas", "2. aşama: RoI başlığı", "RoIAlign 7 × 7 × 256 → 2 × FC 1024 (ReLU)\nsınıf (K+1, softmax) + kutu regresyonu (4K)"),
        ("cikti", "Çıkış", "NMS → kutu, skor, sınıf"),
    ]),
    "ssd": ("SSD300 (tek aşamalı, düşük çözünürlük)", [
        ("giris", "Giriş", "300 × 300 × 3 (oran korunmaz)\n1400 px'lik görüntü ≈ 4.7 kat küçülür"),
        ("omurga", "Omurga: VGG-16", "conv1–conv5 (3×3, ReLU), conv4_3 → 38×38×512\nfc6/fc7 → genişletilmiş conv, 19×19×1024"),
        ("boyun", "Ek öznitelik katmanları", "10×10×512 · 5×5×256 · 3×3×256 · 1×1×256\n(toplam 6 ölçek)"),
        ("bas", "Tahmin başlıkları", "her ölçekte 3×3 conv, konum başına 4–6 varsayılan kutu\nsınıf (K+1) + 4 kutu düzeltmesi"),
        ("cikti", "Çıkış", "8 732 varsayılan kutu → softmax + NMS\nkutu, skor, sınıf"),
    ]),
}


def ciz(ad, yon):
    baslik, bloklar = DIYAGRAMLAR[ad]
    n = len(bloklar)
    if yon == "dikey":
        gen, blok_y, aralik = 3.3, 0.62, 0.22
        yuk = n * blok_y + (n - 1) * aralik + 0.35
        fig = plt.figure(figsize=(gen, yuk))
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, gen); ax.set_ylim(0, yuk); ax.axis("off")
        konumlar = []
        for i, (tur, t, d) in enumerate(bloklar):
            y = yuk - 0.3 - (i + 1) * blok_y - i * aralik
            ax.add_patch(FancyBboxPatch((0.08, y), gen - 0.16, blok_y, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=RENK[tur], edgecolor=KENAR, linewidth=0.6))
            ax.text(gen / 2, y + blok_y - 0.11, t, ha="center", va="center", fontsize=6.6, fontweight="bold", color=MURE)
            ax.text(gen / 2, y + (blok_y - 0.16) / 2, d, ha="center", va="center", fontsize=5.4, color=GRI, linespacing=1.2)
            konumlar.append(y)
        for i in range(n - 1):
            ax.add_patch(FancyArrowPatch((gen / 2, konumlar[i]), (gen / 2, konumlar[i + 1] + blok_y),
                                         arrowstyle="-|>", mutation_scale=7, color=KENAR, linewidth=0.8))
        ax.text(gen / 2, yuk - 0.14, baslik, ha="center", va="center", fontsize=7.2, fontweight="bold", color=MURE)
    else:
        blok_g, aralik, blok_y = 2.25, 0.35, 1.45
        gen = n * blok_g + (n - 1) * aralik + 0.2
        yuk = blok_y + 0.75
        fig = plt.figure(figsize=(gen, yuk))
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, gen); ax.set_ylim(0, yuk); ax.axis("off")
        for i, (tur, t, d) in enumerate(bloklar):
            x = 0.1 + i * (blok_g + aralik)
            ax.add_patch(FancyBboxPatch((x, 0.1), blok_g, blok_y, boxstyle="round,pad=0,rounding_size=0.08",
                                        facecolor=RENK[tur], edgecolor=KENAR, linewidth=0.8))
            ax.text(x + blok_g / 2, 0.1 + blok_y - 0.2, t, ha="center", va="center", fontsize=10, fontweight="bold", color=MURE)
            satirlar = [s for parca in d.replace(" · ", "\n").split("\n") for s in textwrap.wrap(parca, 30)]
            ax.text(x + blok_g / 2, 0.1 + (blok_y - 0.3) / 2, "\n".join(satirlar), ha="center", va="center",
                    fontsize=7.4, color=GRI, linespacing=1.2)
            if i < n - 1:
                ax.add_patch(FancyArrowPatch((x + blok_g, 0.1 + blok_y / 2), (x + blok_g + aralik, 0.1 + blok_y / 2),
                                             arrowstyle="-|>", mutation_scale=12, color=KENAR, linewidth=1.2))
        ax.text(gen / 2, yuk - 0.25, baslik, ha="center", va="center", fontsize=12, fontweight="bold", color=MURE)
    hedef = Path("reports/figures") / f"diyagram_{ad}_{yon}.png"
    fig.savefig(hedef, dpi=300)
    plt.close(fig)
    return hedef


if __name__ == "__main__":
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    for ad in DIYAGRAMLAR:
        for yon in ["dikey", "yatay"]:
            print(ciz(ad, yon))
