"""
summarize.py - 35 deneyin sonuçlarını toplar ve makaledeki tabloları üretir.

KULLANIM:
    python summarize.py

ÇIKTILAR (tables/ klasörüne):
    table5_efficiency.csv   -> Tablo 5: parametre sayısı, eğitim süresi, epoch, bellek, çıkarım süresi
    table6_performance.csv  -> Tablo 6: accuracy, macro-F1, macro-AUC, Cohen's kappa (ortalama ± SD)

Her değer 5 fold'un ortalamasıdır; "±" sonrası 5 fold arasındaki standart sapmadır (SD).
"""

import csv
import json
import os

import config
from metrics import mean_sd


def load_results():
    """results/ klasöründeki bütün JSON dosyalarını okur.
    Dönüş: {yöntem: [fold0_sonucu, fold1_sonucu, ...]}"""
    results = {}
    for method in config.ALL_METHODS:
        runs = []
        for fold in range(config.NUM_FOLDS):
            path = os.path.join(config.RESULTS_DIR, method, f"fold_{fold}.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    runs.append(json.load(f))
        if len(runs) == config.NUM_FOLDS:
            results[method] = runs
        elif runs:
            print(f"Uyarı: {method} için yalnızca {len(runs)} fold var; tabloya eklenmedi.")
    return results


def fmt(values, digits):
    """[0.93, 0.94, ...] -> '0.9350 ± 0.0050'"""
    mean, sd = mean_sd(values)
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def save_and_print(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    widths = [max(len(str(r[i])) for r in [header] + rows) + 2 for i in range(len(header))]
    for r in [header] + rows:
        print("".join(str(c).ljust(w) for c, w in zip(r, widths)))
    print(f"-> {path}\n")


def main():
    results = load_results()
    if not results:
        print("Hiç sonuç bulunamadı. Önce run_all.py ile deneyleri çalıştırın.")
        return

    # ---------------- Tablo 5: verimlilik ----------------
    header = ["Method", "Trainable params", "Train. %", "Epochs", "Train time (min)",
              "Peak GPU (MB)", "Inference (ms/image)"]
    rows = []
    for method, runs in results.items():
        eff = [r["efficiency"] for r in runs]
        rows.append([
            config.METHOD_NAMES[method],
            f"{eff[0]['trainable_params']:,}",                # her foldda aynı
            f"{eff[0]['trainable_pct']:.2f}%" if method == "full_ft" else f"{eff[0]['trainable_pct']:.4f}%",
            fmt([r["epochs_trained"] for r in runs], 1),
            fmt([e["train_time_minutes"] for e in eff], 1),
            f"{mean_sd([e['peak_gpu_memory_mb'] for e in eff])[0]:,.0f}",
            f"{mean_sd([e['inference_ms_per_sample'] for e in eff])[0]:.2f}",
        ])
    print("TABLO 5 - Verimlilik (5 fold ortalaması)")
    save_and_print(os.path.join(config.TABLES_DIR, "table5_efficiency.csv"), header, rows)

    # ---------------- Tablo 6: sınıflandırma başarısı ----------------
    header = ["Method", "Accuracy", "Macro-F1", "Macro-AUC", "Cohen's kappa"]
    rows = []
    for method, runs in results.items():
        test = [r["test_metrics"] for r in runs]
        rows.append([config.METHOD_NAMES[method]] +
                    [fmt([t[key] for t in test], 4)
                     for key in ("accuracy", "macro_f1", "macro_auc", "cohen_kappa")])
    print("TABLO 6 - Sınıflandırma başarısı (ortalama ± SD, 5 fold)")
    save_and_print(os.path.join(config.TABLES_DIR, "table6_performance.csv"), header, rows)


if __name__ == "__main__":
    main()
