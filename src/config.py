"""
config.py - Projenin TÜM ayarları bu dosyadadır.

Başka hiçbir dosyada sayı (öğrenme oranı, batch boyutu vb.) yazılı değildir.
Bir ayarı değiştirmek isterseniz yalnızca bu dosyayı düzenlemeniz yeterli.

Buradaki değerler makaledeki Tablo 4 ile birebir aynıdır.
"""

import os

# ---------------------------------------------------------------------------
# 1) KLASÖR YOLLARI
# ---------------------------------------------------------------------------
# Bu dosyanın bulunduğu klasör (projenin ana klasörü)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Kvasir v2 veri setini indirip açtığınız klasör.
# İçinde 8 alt klasör olmalı: dyed-lifted-polyps, dyed-resection-margins, ...
# İndirme adresi: https://datasets.simula.no/kvasir/  (kvasir-dataset-v2.zip)
DATA_DIR = os.path.join(PROJECT_DIR, "data", "kvasir-dataset-v2")

SPLITS_FILE = os.path.join(PROJECT_DIR, "splits", "cv_splits.json")  # fold atamaları
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")       # her deneyin sonuç dosyası (.json)
CHECKPOINTS_DIR = os.path.join(PROJECT_DIR, "checkpoints")  # eğitilmiş model ağırlıkları (.pt)
TABLES_DIR = os.path.join(PROJECT_DIR, "tables")         # özet tablolar (.csv)
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")       # şekiller (.png / .pdf)

# ---------------------------------------------------------------------------
# 2) VERİ SETİ
# ---------------------------------------------------------------------------
# Sınıf adları = veri setindeki klasör adları. Sıra önemlidir:
# 0. sınıf 'dyed-lifted-polyps', 1. sınıf 'dyed-resection-margins', ...
CLASS_NAMES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]
NUM_CLASSES = len(CLASS_NAMES)  # 8

NUM_FOLDS = 5      # 5 katlı çapraz doğrulama (5-fold cross-validation)
VAL_SIZE = 800     # her fold'da doğrulama (validation) için ayrılan görüntü sayısı
RANDOM_SEED = 42   # rastgeleliği sabitlemek için kullanılan sayı

# ---------------------------------------------------------------------------
# 3) MODEL
# ---------------------------------------------------------------------------
# ImageNet-21k üzerinde ön-eğitilmiş, ImageNet-1k üzerinde ince ayarlanmış ViT-B/16.
# İlk çalıştırmada Hugging Face'ten otomatik indirilir (yaklaşık 350 MB).
MODEL_NAME = "google/vit-base-patch16-224"
IMAGE_SIZE = 224   # görüntüler 224x224 piksele küçültülür

# ImageNet istatistikleri: ön-eğitimde kullanılan normalizasyonun aynısı
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# 4) EĞİTİM AYARLARI
# ---------------------------------------------------------------------------
BATCH_SIZE = 128              # bir adımda modele verilen görüntü sayısı
MAX_EPOCHS = 25               # en fazla kaç tur (epoch) eğitilecek
EARLY_STOPPING_PATIENCE = 5   # doğrulama macro-F1 5 epoch boyunca iyileşmezse dur
WEIGHT_DECAY = 0.01           # AdamW ağırlık azaltma katsayısı
WARMUP_RATIO = 0.1            # adımların ilk %10'unda öğrenme oranı 0'dan yavaşça yükselir
GRAD_CLIP_NORM = 1.0          # gradyan normu 1.0'ı aşarsa kırpılır (eğitimi kararlı tutar)
NUM_WORKERS = 4               # görüntüleri paralel okuyan işlem sayısı (Windows'ta 0 yapın)
USE_MIXED_PRECISION = True    # GPU'da bfloat16 kullan (daha hızlı, daha az bellek)

# Her yöntemin öğrenme oranı. Veri üzerinde AYARLANMADI: literatürdeki tipik
# değerler (batch 64 için) alındı ve batch 128 için doğrusal ölçekleme kuralıyla
# ikiyle çarpıldı (ör. LoRA: 5e-4 x 2 = 1e-3).
LEARNING_RATES = {
    "full_ft": 2e-5,
    "linear_probe": 2e-3,
    "bitfit": 2e-4,
    "lora": 1e-3,
    "dora": 1e-3,
    "adapter": 2e-4,
    "vpt_deep": 2e-3,
}

# ---------------------------------------------------------------------------
# 5) YÖNTEMLER (PEFT AYARLARI)
# ---------------------------------------------------------------------------
# Programın içinde kullanılan kısa adlar -> makaledeki adlar
METHOD_NAMES = {
    "full_ft": "Full FT",
    "linear_probe": "Linear Probing",
    "bitfit": "BitFit",
    "lora": "LoRA",
    "dora": "DoRA",
    "adapter": "Houlsby Adapter",
    "vpt_deep": "VPT-Deep",
}
ALL_METHODS = list(METHOD_NAMES.keys())

# LoRA ve DoRA (ikisi aynı ayarları kullanır)
LORA_RANK = 8                         # r: küçük matrislerin "genişliği"
LORA_ALPHA = 16                       # ölçek katsayısı (güncelleme alpha/r = 2 ile çarpılır)
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["query", "value"]  # dikkat (attention) katmanındaki Q ve V matrisleri

# Houlsby Adapter
ADAPTER_BOTTLENECK = 64   # 768 boyut -> 64 boyuta indir -> tekrar 768'e çıkar
ADAPTER_DROPOUT = 0.1

# VPT-Deep (Visual Prompt Tuning)
VPT_NUM_PROMPTS = 10      # her katmana eklenen öğrenilebilir "prompt" token sayısı
VPT_DROPOUT = 0.1

# ---------------------------------------------------------------------------
# 6) VERİ ÇOĞALTMA (yalnızca eğitim görüntülerine uygulanır)
# ---------------------------------------------------------------------------
AUG_HFLIP_PROB = 0.5        # %50 olasılıkla yatay çevir
AUG_ROTATION_DEGREES = 15   # -15 ile +15 derece arasında rastgele döndür
AUG_BRIGHTNESS = 0.2        # parlaklık / kontrast / doygunluk ±%20 değişebilir
AUG_CONTRAST = 0.2
AUG_SATURATION = 0.2
