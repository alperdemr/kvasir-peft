"""
metrics.py - Modelin tahminlerinden başarı ölçütlerini hesaplar (makale, Bölüm 3.5).

Girdiler:
  y_true : gerçek sınıflar          (ör. [0, 3, 7, ...])
  y_pred : modelin tahmin ettiği sınıflar
  y_prob : her görüntü için 8 sınıfın olasılıkları (softmax çıktısı), boyut [N, 8]
"""

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, roc_auc_score)


def compute_metrics(y_true, y_pred, y_prob):
    y_true, y_pred, y_prob = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)
    return {
        # Doğruluk: doğru tahmin edilen görüntülerin oranı
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # Dengeli doğruluk: her sınıfın duyarlılığının (recall) ortalaması
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        # Macro-F1: önce her sınıf için F1 hesaplanır, sonra 8 sınıfın düz ortalaması alınır
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        # Her sınıfın ayrı F1 değeri (Şekil 4 için)
        "per_class_f1": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        # Cohen's kappa: şans eseri uyum düzeltilmiş uyum ölçüsü
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        # Macro-AUC: her sınıf için "bu sınıf mı, değil mi" (one-vs-rest) AUC hesaplanır,
        # sonra 8 değerin ortalaması alınır
        "macro_auc": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")),
        # Karışıklık matrisi: satır = gerçek sınıf, sütun = tahmin edilen sınıf (Şekil 5 için)
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def mean_sd(values):
    """5 fold'un ortalamasını ve standart sapmasını (SD) döndürür.
    ddof=1: örneklem standart sapması (n-1'e bölünür)."""
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))
