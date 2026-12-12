"""Sonuç tabloları ve grafikleri: reports/sonuclar_yoksay/*.json ve reports/egitim_egrileri/*.csv dosyalarından.

Ana protokol, yok sayılacak bölgelerin hesaba katıldığı değerlendirmedir (src/yoksay_bolgeleri.py).
O klasör yoksa reports/sonuclar/ kullanılır.

Çıktılar:
  reports/sonuc_tablolari.md                  – test, val (literatür) ve sınıf bazında AP tabloları
  reports/figures/sinif_ap_<veri>.png         – sınıf bazında AP (test), dört model
  reports/figures/dogruluk_hiz.png            – AP – FPS ödünleşimi (test)
  reports/figures/egitim_egrileri_<veri>.png  – eğitim kaybı ve doğrulama AP'si (epoch'a göre)

Çalıştırma:  python src\\sonuc_analizi.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

SONUC = Path("reports/sonuclar_yoksay") if Path("reports/sonuclar_yoksay").exists() else Path("reports/sonuclar")
EGRI = Path("reports/egitim_egrileri")
SEKIL = Path("reports/figures")

# Modeller sabit sırada ve sabit renkte (renk modele bağlı, sıraya değil)
MODELLER = {
    "yolov8s": ("YOLOv8s", "#257de0"),
    "yolov8s_sahi_512": ("YOLOv8s + SAHI", "#f47230"),
    "frcnn": ("Faster R-CNN + FPN", "#00b894"),
    "ssd": ("SSD300", "#f2a600"),
}
VERI_AD = {"visdrone": "VisDrone", "uavdt": "UAVDT"}
TEST_BOLUM = {"visdrone": "test-dev", "uavdt": "test"}
METRIKLER = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR"]
MURE, GRI, IZGARA = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRI, "axes.labelcolor": GRI, "xtick.color": GRI,
                     "ytick.color": GRI, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6, "axes.axisbelow": True})


def oku(veri, bolum, model):
    f = SONUC / f"{veri}_{bolum}_{model}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def yuzde(x):
    return round(x * 100, 1)


# --------------------------------------------------------------------------- tablolar
def tablolar():
    md = [f"# Sonuç tabloları (COCO metrikleri, %) — kaynak: {SONUC.as_posix()}\n"]
    for veri in ["visdrone", "uavdt"]:
        md.append(f"## {VERI_AD[veri]} {TEST_BOLUM[veri]}\n")
        md.append("| Model | " + " | ".join(METRIKLER) + " | FPS |")
        md.append("|---" * (len(METRIKLER) + 2) + "|")
        for m, (ad, _) in MODELLER.items():
            d = oku(veri, "test", m)
            if d:
                md.append(f"| {ad} | " + " | ".join(str(yuzde(d['genel'][k])) for k in METRIKLER) + f" | {d['fps']:.1f} |")
        md.append("")
    md.append("## VisDrone val (literatürle karşılaştırma protokolü)\n")
    md.append("| Model | " + " | ".join(METRIKLER) + " | FPS |")
    md.append("|---" * (len(METRIKLER) + 2) + "|")
    for m in ["yolov8s", "yolov8s_sahi_512", "yolov8s_sahi_640", "yolov8s_sahi_800", "frcnn", "ssd"]:
        d = oku("visdrone", "val", m)
        if d:
            ad = MODELLER.get(m, (f"YOLOv8s + SAHI {m.split('_')[-1]}",))[0]
            md.append(f"| {ad} | " + " | ".join(str(yuzde(d['genel'][k])) for k in METRIKLER) + f" | {d['fps']:.1f} |")
    md.append("")
    for veri in ["visdrone", "uavdt"]:
        md.append(f"## Sınıf bazında AP – {VERI_AD[veri]} {TEST_BOLUM[veri]}\n")
        veriler = {MODELLER[m][0]: oku(veri, "test", m) for m in MODELLER}
        siniflar = list(next(d for d in veriler.values() if d)["sinif"])
        md.append("| Sınıf | " + " | ".join(veriler) + " |")
        md.append("|---" * (len(veriler) + 1) + "|")
        for s in siniflar:
            md.append(f"| {s} | " + " | ".join(str(yuzde(d['sinif'][s]['AP'])) if d else "–" for d in veriler.values()) + " |")
        md.append("")
    Path("reports/sonuc_tablolari.md").write_text("\n".join(md), encoding="utf-8")
    print("Yazıldı: reports/sonuc_tablolari.md")


# --------------------------------------------------------------------------- grafikler
def sinif_ap_grafigi(veri):
    veriler = {m: oku(veri, "test", m) for m in MODELLER}
    siniflar = list(next(d for d in veriler.values() if d)["sinif"])
    n = len(MODELLER)
    genislik = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(5.5, 0.75 * len(siniflar) + 1.5), 3.2))
    for i, (m, (ad, renk)) in enumerate(MODELLER.items()):
        d = veriler[m]
        if not d:
            continue
        x = [j + (i - (n - 1) / 2) * genislik for j in range(len(siniflar))]
        y = [yuzde(d["sinif"][s]["AP"]) for s in siniflar]
        cubuk = ax.bar(x, y, genislik * 0.9, color=renk, label=ad)
        if len(siniflar) <= 4:                       # az sınıfta değerleri doğrudan yaz
            ax.bar_label(cubuk, fmt="%.1f", padding=2, fontsize=7, color=MURE)
    ax.set_xticks(range(len(siniflar)), siniflar, rotation=30 if len(siniflar) > 4 else 0, ha="right" if len(siniflar) > 4 else "center")
    ax.set_ylabel("AP (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=n, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(SEKIL / f"sinif_ap_{veri}.png", dpi=200)
    plt.close(fig)


def dogruluk_hiz_grafigi():
    fig, eksenler = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=False)
    for ax, veri in zip(eksenler, ["visdrone", "uavdt"]):
        for m, (ad, renk) in MODELLER.items():
            d = oku(veri, "test", m)
            if not d:
                continue
            x, y = d["fps"], yuzde(d["genel"]["AP"])
            ax.scatter(x, y, s=55, color=renk, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(ad, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=MURE)
        ax.set_xscale("log")
        ax.set_xlabel("Hız (görüntü/sn, log ölçek)")
        ax.set_ylabel("AP (%)")
        ax.set_title(f"{VERI_AD[veri]} {TEST_BOLUM[veri]}", fontsize=9, color=MURE)
        ax.margins(x=0.25, y=0.2)
    fig.tight_layout()
    fig.savefig(SEKIL / "dogruluk_hiz.png", dpi=200)
    plt.close(fig)


def egitim_egrisi_oku(veri, model):
    """(epoch, kayıp, val AP, AP etiketi) döndürür. YOLO için Ultralytics results.csv kopyası kullanılır."""
    if model == "yolov8s":
        f = EGRI / f"{veri}_yolov8s.csv"
        if not f.exists():
            return None
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        kayip = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
        return df["epoch"], kayip, df["metrics/mAP50-95(B)"] * 100, "val mAP50-95 (Ultralytics)"
    f = EGRI / f"{veri}_{model}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    val = df.dropna(subset=["val_AP"])
    return (df["epoch"], df["kayip_toplam"], (val["epoch"], val["val_AP"] * 100)), None, None, "val AP (COCO)"


def egitim_egrileri_grafigi(veri):
    modeller = [m for m in ["yolov8s", "frcnn", "ssd"] if egitim_egrisi_oku(veri, m)]
    fig, eksenler = plt.subplots(2, len(modeller), figsize=(2.6 * len(modeller), 4.2), squeeze=False)
    for j, m in enumerate(modeller):
        ad, renk = MODELLER[m]
        sonuc = egitim_egrisi_oku(veri, m)
        if m == "yolov8s":
            ep, kayip, ap, etiket = sonuc
            ep_ap = ep
        else:
            (ep, kayip, (ep_ap, ap)), _, _, etiket = sonuc
        ust, alt = eksenler[0, j], eksenler[1, j]
        ust.plot(ep, kayip, color=renk, linewidth=2)
        ust.set_title(ad, fontsize=9, color=MURE)
        alt.plot(ep_ap, ap, color=renk, linewidth=2, marker="o" if len(ep_ap) <= 30 else None, markersize=4)
        alt.set_xlabel("Epoch")
        for e in (ust, alt):
            e.xaxis.set_major_locator(MaxNLocator(integer=True))
        if j == 0:
            ust.set_ylabel("Eğitim kaybı")
        alt.set_ylabel(etiket, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(SEKIL / f"egitim_egrileri_{veri}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    SEKIL.mkdir(parents=True, exist_ok=True)
    tablolar()
    for veri in ["visdrone", "uavdt"]:
        sinif_ap_grafigi(veri)
        egitim_egrileri_grafigi(veri)
    dogruluk_hiz_grafigi()
    print("Grafikler reports/figures/ klasörüne kaydedildi.")