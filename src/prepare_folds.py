"""
prepare_folds.py - 5 katlı çapraz doğrulama için fold (kat) dosyasını hazırlar.

ÇIKTI: splits/cv_splits.json
Bu dosya, her fold'da hangi görüntünün eğitim (train), doğrulama (val) ya da
test kümesinde olduğunu söyler. Bütün yöntemler AYNI dosyayı kullanır; böylece
yöntemler arasındaki fark verinin bölünmesinden değil, yöntemin kendisinden gelir.

İKİ KULLANIM ŞEKLİ VAR:

1) Makaledeki foldların AYNISINI kullanmak (önerilen):
       python prepare_folds.py --from-csv Supplementary_Fold_Assignments.csv

2) Aynı yöntemle sıfırdan yeni foldlar oluşturmak:
       python prepare_folds.py
   Bu durumda foldlar makaledekilerle aynı mantıkla kurulur, ama görüntülerin
   hangi folda düştüğü birebir aynı olmayabilir.

Bölme mantığı (makale, Bölüm 3.1):
  - 8.000 görüntü, sınıf oranları korunarak 5 eşit parçaya bölünür.
  - Her fold'da 1 parça (%20 = 1.600 görüntü) test kümesidir.
  - Kalan %80'in 800 görüntüsü doğrulama, 5.600 görüntüsü eğitim kümesidir.
  - Her görüntü 5 fold boyunca tam olarak 1 kez test kümesinde yer alır.
"""

import argparse
import csv
import json
import os

from sklearn.model_selection import StratifiedKFold, train_test_split

import config


def list_images():
    """Veri klasöründeki tüm görüntüleri ve etiketlerini (0-7) listeler."""
    paths, labels = [], []
    for label, class_name in enumerate(config.CLASS_NAMES):
        class_dir = os.path.join(config.DATA_DIR, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"'{class_dir}' klasörü bulunamadı. config.py içindeki DATA_DIR yolunu kontrol edin."
            )
        for file_name in sorted(os.listdir(class_dir)):
            if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                # Yolu 'sınıf/dosya.jpg' biçiminde (veri klasörüne göre) saklarız
                paths.append(f"{class_name}/{file_name}")
                labels.append(label)
    return paths, labels


def make_new_folds():
    """Sıfırdan, sınıf dengesini koruyan 5 fold oluşturur."""
    paths, labels = list_images()
    print(f"{len(paths)} görüntü bulundu.")

    # StratifiedKFold: her parçada her sınıftan eşit sayıda görüntü olmasını sağlar
    skf = StratifiedKFold(n_splits=config.NUM_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)

    folds = {}
    for fold_idx, (rest_idx, test_idx) in enumerate(skf.split(paths, labels)):
        # Test dışında kalanları (%80) eğitim ve doğrulama olarak ikiye ayır
        rest_paths = [paths[i] for i in rest_idx]
        rest_labels = [labels[i] for i in rest_idx]
        train_p, val_p, train_l, val_l = train_test_split(
            rest_paths, rest_labels,
            test_size=config.VAL_SIZE,
            stratify=rest_labels,               # sınıf oranlarını koru
            random_state=config.RANDOM_SEED,
        )
        folds[f"fold_{fold_idx}"] = {
            "train": {"paths": train_p, "labels": train_l},
            "val": {"paths": val_p, "labels": val_l},
            "test": {"paths": [paths[i] for i in test_idx], "labels": [labels[i] for i in test_idx]},
        }
    return folds


def folds_from_csv(csv_path):
    """Makaleyle birlikte verilen CSV dosyasından foldları okur.

    CSV sütunları: image, class, label, fold_0, fold_1, ..., fold_4
    fold_k sütunundaki değer 'train', 'val' veya 'test' olur.
    """
    folds = {f"fold_{k}": {s: {"paths": [], "labels": []} for s in ("train", "val", "test")}
             for k in range(config.NUM_FOLDS)}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in range(config.NUM_FOLDS):
                part = row[f"fold_{k}"]          # 'train' / 'val' / 'test'
                folds[f"fold_{k}"][part]["paths"].append(row["image"])
                folds[f"fold_{k}"][part]["labels"].append(int(row["label"]))
    return folds


def check_folds(folds):
    """Foldların doğru kurulduğunu kontrol eder ve özet yazdırır."""
    test_count = {}
    for name, fold in folds.items():
        sizes = {part: len(fold[part]["paths"]) for part in ("train", "val", "test")}
        print(f"  {name}: train={sizes['train']}, val={sizes['val']}, test={sizes['test']}")
        # Aynı fold içinde bir görüntü iki kümede birden olmamalı
        all_paths = fold["train"]["paths"] + fold["val"]["paths"] + fold["test"]["paths"]
        assert len(all_paths) == len(set(all_paths)), f"{name}: aynı görüntü iki kümede var!"
        for p in fold["test"]["paths"]:
            test_count[p] = test_count.get(p, 0) + 1
    # Her görüntü tam 1 kez test edilmiş olmalı
    assert all(c == 1 for c in test_count.values()), "Bazı görüntüler birden fazla kez test edilmiş!"
    print(f"  Kontrol tamam: {len(test_count)} görüntünün her biri tam 1 kez test kümesinde.")


def main():
    parser = argparse.ArgumentParser(description="Fold dosyasını hazırla")
    parser.add_argument("--from-csv", default=None,
                        help="Makaledeki foldları kullanmak için Supplementary CSV dosyasının yolu")
    args = parser.parse_args()

    if args.from_csv:
        print(f"Foldlar CSV dosyasından okunuyor: {args.from_csv}")
        folds = folds_from_csv(args.from_csv)
    else:
        print("Foldlar sıfırdan oluşturuluyor...")
        folds = make_new_folds()

    check_folds(folds)

    os.makedirs(os.path.dirname(config.SPLITS_FILE), exist_ok=True)
    with open(config.SPLITS_FILE, "w", encoding="utf-8") as f:
        json.dump(folds, f)
    print(f"Kaydedildi: {config.SPLITS_FILE}")


if __name__ == "__main__":
    main()
