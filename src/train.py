"""
train.py - Bir yöntemi bir fold üzerinde eğitir, test eder ve sonucu kaydeder.

KULLANIM (terminalden):
    python train.py --method lora --fold 0

Yöntem seçenekleri: full_ft, linear_probe, bitfit, lora, dora, adapter, vpt_deep
Fold seçenekleri  : 0, 1, 2, 3, 4

ÇIKTILAR:
    results/<yöntem>/fold_<k>.json      -> metrikler, eğitim geçmişi, verimlilik ölçümleri
    checkpoints/<yöntem>/fold_<k>.pt    -> en iyi epoch'ta eğitilen parametreler

EĞİTİM ADIMLARI (makale, Bölüm 3.4):
  1. Model ve veri hazırlanır.
  2. Her epoch'ta: eğitim kümesiyle bir tur eğitilir, doğrulama kümesinde macro-F1 ölçülür.
  3. Doğrulama macro-F1 en yüksek olan epoch'un ağırlıkları saklanır.
  4. 5 epoch boyunca iyileşme olmazsa eğitim erken durdurulur (early stopping).
  5. Saklanan en iyi ağırlıklarla test kümesi değerlendirilir.
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

import config
from dataset import get_dataloaders
from methods import build_model, count_parameters
from metrics import compute_metrics


def set_seed(seed):
    """Rastgele sayı üreteçlerini sabitler, böylece sonuçlar tekrarlanabilir olur.
    (GPU üzerindeki bazı işlemler yine de çok küçük farklar üretebilir.)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer_and_scheduler(model, method, total_steps):
    """AdamW optimizer + öğrenme oranı planı (warmup + cosine).

    Öğrenme oranı planı:
      - İlk %10 adım (warmup): 0'dan hedef değere doğrusal olarak çıkar.
      - Kalan adımlar: kosinüs eğrisiyle yavaşça 0'a iner.
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=config.LEARNING_RATES[method],
                      weight_decay=config.WEIGHT_DECAY)

    warmup_steps = int(total_steps * config.WARMUP_RATIO)

    def lr_factor(step):
        # Öğrenme oranının hedef değere göre çarpanı (0 ile 1 arası)
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optimizer, LambdaLR(optimizer, lr_factor)


def autocast(device):
    """GPU'da karışık hassasiyet (bfloat16) kullanır; CPU'da hiçbir şey yapmaz."""
    enabled = config.USE_MIXED_PRECISION and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    """Eğitim kümesinin tamamı üzerinden bir tur geçer. Ortalama kaybı döndürür."""
    model.train()   # dropout gibi katmanları eğitim moduna al
    total_loss, total_images = 0.0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        with autocast(device):
            logits = model(pixel_values=images).logits   # her sınıf için ham skor
            loss = loss_fn(logits, labels)                # çapraz entropi kaybı

        optimizer.zero_grad()      # önceki adımın gradyanlarını sil
        loss.backward()            # gradyanları hesapla
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                       config.GRAD_CLIP_NORM)
        optimizer.step()           # parametreleri güncelle
        scheduler.step()           # öğrenme oranını bir adım ilerlet

        total_loss += loss.item() * images.size(0)
        total_images += images.size(0)

    return total_loss / total_images


@torch.no_grad()   # değerlendirmede gradyan hesaplanmaz (daha hızlı, daha az bellek)
def evaluate(model, loader, loss_fn, device):
    """Doğrulama ya da test kümesindeki metrikleri hesaplar."""
    model.eval()    # dropout kapalı
    total_loss, all_labels, all_preds, all_probs = 0.0, [], [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with autocast(device):
            logits = model(pixel_values=images).logits
            loss = loss_fn(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)   # skorları olasılığa çevir
        total_loss += loss.item() * images.size(0)
        all_labels += labels.cpu().tolist()
        all_preds += probs.argmax(dim=1).cpu().tolist()   # en yüksek olasılıklı sınıf
        all_probs += probs.cpu().tolist()

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    # Ortalama çapraz entropi = negatif log-olabilirlik (NLL)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def run_experiment(method, fold):
    """Bir (yöntem, fold) deneyini baştan sona çalıştırır ve sonucu kaydeder."""
    set_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== {config.METHOD_NAMES[method]} | fold {fold} | cihaz: {device} ===")

    # --- 1) Veri ve model
    loaders = get_dataloaders(fold)
    model = build_model(method).to(device)
    trainable, total = count_parameters(model)
    print(f"Eğitilen parametre: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    loss_fn = nn.CrossEntropyLoss()
    total_steps = config.MAX_EPOCHS * len(loaders["train"])
    optimizer, scheduler = make_optimizer_and_scheduler(model, method, total_steps)

    # --- 2) Bellek ölçümünü sıfırla. Tepe (peak) GPU belleği bu andan sonra ölçülür.
    #        Not: max_memory_allocated() PyTorch'un ayırıp ayırmadığı (reserved) önbelleği
    #        saymaz; bu yüzden nvidia-smi'de görülen değerden düşüktür.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_epoch, epochs_without_improvement, best_weights = -1.0, 0, 0, None
    start_time = time.time()

    # --- 3) Eğitim döngüsü
    for epoch in range(config.MAX_EPOCHS):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scheduler, loss_fn, device)
        val = evaluate(model, loaders["val"], loss_fn, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["accuracy"])
        history["val_macro_f1"].append(val["macro_f1"])
        print(f"Epoch {epoch + 1:2d}: train_loss={train_loss:.4f}  "
              f"val_acc={val['accuracy']:.4f}  val_macro_f1={val['macro_f1']:.4f}")

        if val["macro_f1"] > best_f1:
            # Yeni en iyi sonuç: ağırlıkların bir kopyasını sakla
            best_f1, best_epoch, epochs_without_improvement = val["macro_f1"], epoch, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"Erken durdurma: {config.EARLY_STOPPING_PATIENCE} epoch boyunca iyileşme yok.")
                break

    train_time = time.time() - start_time
    peak_memory_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0

    # --- 4) En iyi ağırlıkları geri yükle ve test et
    model.load_state_dict(best_weights)
    test_start = time.time()
    test = evaluate(model, loaders["test"], loss_fn, device)
    test_time = time.time() - test_start
    print(f"TEST (en iyi epoch {best_epoch + 1}): accuracy={test['accuracy']:.4f}  "
          f"macro_f1={test['macro_f1']:.4f}  macro_auc={test['macro_auc']:.4f}")

    # --- 5) Sonuçları kaydet
    results = {
        "method": method,
        "fold": fold,
        "history": history,
        "test_metrics": test,
        "best_epoch": best_epoch + 1,                       # 1'den başlayarak sayılır
        "epochs_trained": len(history["train_loss"]),       # erken durdurmaya kadar geçen epoch
        "efficiency": {
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": 100 * trainable / total,
            "train_time_minutes": train_time / 60,
            # Görüntü başına çıkarım süresi = test kümesinin toplam süresi / görüntü sayısı
            # (batch 128, veri okuma dahil)
            "inference_ms_per_sample": 1000 * test_time / len(loaders["test"].dataset),
            "peak_gpu_memory_mb": peak_memory_mb,
        },
    }
    result_path = os.path.join(config.RESULTS_DIR, method, f"fold_{fold}.json")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Yalnızca EĞİTİLEN parametreler kaydedilir (donuk omurga zaten ön-eğitilmiş modelde var).
    # Böylece ör. LoRA dosyası ~1.2 MB olur; Full FT dosyası ise ~343 MB.
    # Geri yüklemek için:  model = build_model(method)
    #                      model.load_state_dict(torch.load(dosya_yolu), strict=False)
    trained_names = {name for name, p in model.named_parameters() if p.requires_grad}
    checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, method, f"fold_{fold}.pt")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save({k: v for k, v in best_weights.items() if k in trained_names}, checkpoint_path)
    print(f"Kaydedildi: {result_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bir yöntemi bir fold üzerinde eğit")
    parser.add_argument("--method", required=True, choices=config.ALL_METHODS)
    parser.add_argument("--fold", required=True, type=int, choices=range(config.NUM_FOLDS))
    args = parser.parse_args()
    run_experiment(args.method, args.fold)
