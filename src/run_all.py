"""
run_all.py - Bütün deneyleri (7 yöntem x 5 fold = 35 deney) sırayla çalıştırır.

KULLANIM:
    python run_all.py                       # hepsini çalıştır
    python run_all.py --methods lora dora   # yalnızca bazı yöntemleri çalıştır
    python run_all.py --folds 0 1           # yalnızca bazı foldları çalıştır

Kaldığı yerden devam eder: sonucu zaten kaydedilmiş bir deney tekrar çalıştırılmaz.
Bir deneyi baştan yapmak isterseniz results/<yöntem>/fold_<k>.json dosyasını silin.
"""

import argparse
import gc
import os
import time

import torch

import config
from train import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Bütün deneyleri çalıştır")
    parser.add_argument("--methods", nargs="+", default=config.ALL_METHODS, choices=config.ALL_METHODS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(config.NUM_FOLDS)))
    args = parser.parse_args()

    # Yapılacak deneylerin listesi (sonucu olanlar atlanır)
    todo = [(m, k) for m in args.methods for k in args.folds
            if not os.path.exists(os.path.join(config.RESULTS_DIR, m, f"fold_{k}.json"))]
    print(f"Çalıştırılacak deney sayısı: {len(todo)}")

    start = time.time()
    for i, (method, fold) in enumerate(todo, start=1):
        print(f"\n######## Deney {i}/{len(todo)} ########")
        run_experiment(method, fold)
        # Bir sonraki deneyden önce belleği temizle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Geçen toplam süre: {(time.time() - start) / 60:.1f} dk")

    print("\nBütün deneyler tamamlandı. Tablolar için: python summarize.py")


if __name__ == "__main__":
    main()
