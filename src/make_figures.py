"""
make_figures.py - Makaledeki sonuç şekillerini (Şekil 4, 5 ve 6) çizer.

KULLANIM:
    python make_figures.py

ÇIKTILAR (figures/ klasörüne, her biri .png ve .pdf olarak):
    Figure4_per_class_f1        -> sınıf bazında F1 (5 fold ortalaması ± SD)
    Figure5_confusion_matrices  -> 5 test foldunun toplamı üzerinden karışıklık matrisleri
    Figure6_training_curves     -> fold 0 için epoch'a göre doğrulama macro-F1
"""

import os

import matplotlib
matplotlib.use("Agg")   # ekran olmadan (dosyaya) çizim yap
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import config
from summarize import load_results

# Her yöntem için sabit renk, desen ve çizgi biçimi (siyah-beyaz baskıda da ayırt edilsin diye)
COLORS = {"full_ft": "#191919", "linear_probe": "#f47230", "bitfit": "#f2a600", "lora": "#257de0",
          "dora": "#6a4ce2", "adapter": "#00b894", "vpt_deep": "#ec4647"}
HATCHES = {"full_ft": "", "linear_probe": "////", "bitfit": "\\\\\\\\", "lora": "",
           "dora": "....", "adapter": "xxx", "vpt_deep": "---"}
LINESTYLES = {"full_ft": "-", "linear_probe": (0, (1, 1.2)), "bitfit": (0, (4, 1.5)), "lora": "-",
              "dora": "-", "adapter": (0, (4, 1.5, 1, 1.5)), "vpt_deep": (0, (2, 1.2))}
MARKERS = {"full_ft": "o", "linear_probe": "v", "bitfit": "^", "lora": "s", "dora": "D",
           "adapter": "P", "vpt_deep": "X"}
CLASS_LABELS = ["Dyed-lifted\npolyps", "Dyed resection\nmargins", "Esophagitis", "Normal\ncecum",
                "Normal\npylorus", "Normal\nZ-line", "Polyps", "Ulcerative\ncolitis"]
CLASS_SHORT = ["DLP", "DRM", "ESO", "CEC", "PYL", "ZL", "POL", "UC"]
CLASS_FULL = ["Dyed-lifted polyps", "Dyed resection margins", "Esophagitis", "Normal cecum",
              "Normal pylorus", "Normal Z-line", "Polyps", "Ulcerative colitis"]
PAGE_WIDTH = 17 / 2.54   # 17 cm genişlik (inç cinsinden)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "hatch.linewidth": 0.5, "pdf.fonttype": 42})


def save(fig, name):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(config.FIGURES_DIR, f"{name}.{ext}"), dpi=600)
    plt.close(fig)
    print(f"Kaydedildi: figures/{name}.png ve .pdf")


def figure4_per_class_f1(results):
    """Gruplanmış çubuk grafik: her sınıf için 7 yöntemin F1 değeri."""
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, PAGE_WIDTH * 0.45))
    x = np.arange(len(CLASS_LABELS))   # sınıfların x konumları
    width = 0.115                      # her çubuğun genişliği
    for i, method in enumerate(results):
        # Boyut [5 fold, 8 sınıf]
        f1 = np.array([run["test_metrics"]["per_class_f1"] for run in results[method]])
        ax.bar(x + (i - 3) * width, f1.mean(axis=0), width * 0.92, yerr=f1.std(axis=0, ddof=1),
               color=COLORS[method], hatch=HATCHES[method], edgecolor="white", linewidth=0.3,
               label=config.METHOD_NAMES[method],
               error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor="#555555"))
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_LABELS, fontsize=7)
    ax.set_ylabel("Per-class F1 (mean ± SD, 5 folds)")
    ax.set_ylim(0.75, 1.0)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(ncol=7, frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              handlelength=1.6, columnspacing=0.9)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.88, bottom=0.17)
    save(fig, "Figure4_per_class_f1")


def figure5_confusion_matrices(results):
    """Her yöntem için karışıklık matrisi (5 test foldu toplanır: yöntem başına 8.000 görüntü)."""
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe2f8", "#7fb0ea", "#257de0", "#0b3f7a"])
    fig, axes = plt.subplots(3, 3, figsize=(PAGE_WIDTH, PAGE_WIDTH * 1.02))
    for i, method in enumerate(results):
        ax = axes.flat[i]
        counts = sum(np.array(run["test_metrics"]["confusion_matrix"]) for run in results[method])
        rates = counts / counts.sum(axis=1, keepdims=True)   # her satırı 1'e normalize et (renk için)
        ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
        for row in range(8):
            for col in range(8):
                if counts[row, col] > 0:   # sıfır olan hücrelere sayı yazma
                    ax.text(col, row, str(counts[row, col]), ha="center", va="center",
                            fontsize=6.3 if counts[row, col] < 1000 else 5.6,
                            color="white" if rates[row, col] > 0.55 else "#191919")
        accuracy = np.trace(counts) / counts.sum()
        ax.set_title(f"{config.METHOD_NAMES[method]}  (acc. {accuracy:.3f})", fontsize=8.5, pad=4)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(CLASS_SHORT, fontsize=6.5, rotation=90)
        ax.set_yticklabels(CLASS_SHORT, fontsize=6.5)
        ax.tick_params(length=0, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i % 3 == 0:
            ax.set_ylabel("True class", fontsize=7.5)
        if i >= 4:
            ax.set_xlabel("Predicted class", fontsize=7.5)

    # Son iki kutu: kısaltmaların açıklaması ve renk ölçeği
    for ax in axes.flat[7:]:
        ax.axis("off")
    legend_ax = axes.flat[7]
    legend_ax.text(0, 1, "Class abbreviations", fontsize=8, fontweight="bold", va="top",
                   transform=legend_ax.transAxes)
    for j, (short, full) in enumerate(zip(CLASS_SHORT, CLASS_FULL)):
        legend_ax.text(0, 0.86 - j * 0.105, short, fontsize=7.5, fontweight="bold", va="top",
                       transform=legend_ax.transAxes)
        legend_ax.text(0.22, 0.86 - j * 0.105, full, fontsize=7.5,
                       va="top", transform=legend_ax.transAxes)
    colorbar_ax = axes.flat[8].inset_axes([0.08, 0.30, 0.84, 0.07])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)),
                            cax=colorbar_ax, orientation="horizontal")
    colorbar.set_label("Row-normalized proportion\n(cell numbers are image counts)", fontsize=7.5)
    colorbar.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.07, wspace=0.32, hspace=0.42)
    save(fig, "Figure5_confusion_matrices")


def figure6_training_curves(results, fold=0):
    """Fold 0 için doğrulama macro-F1 eğrileri. Yıldız = erken durdurmanın seçtiği epoch."""
    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(PAGE_WIDTH, PAGE_WIDTH * 0.42))
    for method in results:
        run = results[method][fold]
        f1 = run["history"]["val_macro_f1"]
        epochs = np.arange(1, len(f1) + 1)
        best = run["best_epoch"]   # 1'den başlar
        for ax in (ax_all, ax_zoom):
            ax.plot(epochs, f1, color=COLORS[method], linestyle=LINESTYLES[method], linewidth=1.3,
                    marker=MARKERS[method], markersize=3.2, markevery=3, label=config.METHOD_NAMES[method])
            ax.plot(best, f1[best - 1], marker="*", color=COLORS[method], markersize=8,
                    markeredgecolor="white", markeredgewidth=0.5, linestyle="none", zorder=5)
    for ax, title in ((ax_all, "(a) All epochs"), (ax_zoom, "(b) Detail: macro-F1 0.86–0.96")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation macro-F1")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.grid(color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(0.5, config.MAX_EPOCHS + 0.5)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax_all.set_ylim(0.28, 0.97)
    ax_zoom.set_ylim(0.86, 0.96)
    handles, labels = ax_all.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="*", color="#666666", linestyle="none", markersize=8))
    labels.append("Selected checkpoint")
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.15, wspace=0.28)
    save(fig, "Figure6_training_curves")


if __name__ == "__main__":
    all_results = load_results()
    if len(all_results) != len(config.ALL_METHODS):
        raise SystemExit("Şekiller için 7 yöntemin de 5 foldu tamamlanmış olmalı.")
    figure4_per_class_f1(all_results)
    figure5_confusion_matrices(all_results)
    figure6_training_curves(all_results)
