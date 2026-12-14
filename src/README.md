# Kvasir v2 üzerinde ViT için PEFT yöntemlerinin karşılaştırılması

Bu klasör, "Comparative Evaluation of Parameter-Efficient Fine-Tuning Methods for Vision
Transformers on Gastrointestinal Endoscopic Image Classification" makalesindeki deneylerin
kodudur.

Kod, aynı ön-eğitilmiş Vision Transformer'ı (ViT-B/16) **7 farklı yöntemle** 8 sınıflı
endoskopi görüntüsü sınıflandırmasına uyarlar ve yöntemleri hem **başarı** (accuracy,
macro-F1, macro-AUC, Cohen's kappa) hem **verimlilik** (eğitilen parametre sayısı, eğitim
süresi, GPU belleği, çıkarım süresi) açısından karşılaştırır.

| Yöntem | Kısaca ne yapar? |
|---|---|
| Full FT | Modelin bütün parametrelerini eğitir (üst referans). |
| Linear Probing | Modeli dondurur, yalnızca son sınıflandırma katmanını eğitir (alt referans). |
| BitFit | Yalnızca "bias" terimlerini ve son katmanı eğitir. |
| LoRA | Dikkat katmanındaki Q ve V matrislerine küçük, eğitilebilir matrisler ekler. |
| DoRA | LoRA'nın geliştirilmiş hâli: ağırlığı büyüklük ve yön olarak ayırır. |
| Houlsby Adapter | Her bloğa küçük "darboğaz" ağları ekler ve yalnızca onları eğitir. |
| VPT-Deep | Her katmanın girdisine 10 öğrenilebilir "prompt" token ekler. |

---

## Dosyalar

| Dosya | Görevi |
|---|---|
| `config.py` | **Bütün ayarlar** (yollar, öğrenme oranları, batch boyutu, PEFT ayarları). |
| `prepare_folds.py` | 5 katlı çapraz doğrulama için fold dosyasını hazırlar. |
| `dataset.py` | Görüntüleri okur, boyutlandırır, eğitim görüntülerine veri çoğaltma uygular. |
| `methods.py` | 7 yöntemin model kurulumu (`build_model('lora')` gibi). |
| `metrics.py` | Başarı ölçütlerinin hesaplanması. |
| `train.py` | **Bir** yöntemi **bir** fold üzerinde eğitir ve test eder. |
| `run_all.py` | 35 deneyin hepsini (7 yöntem × 5 fold) sırayla çalıştırır. |
| `summarize.py` | Sonuçlardan Tablo 5 ve Tablo 6'yı üretir. |
| `make_figures.py` | Şekil 4, 5 ve 6'yı çizer. |

Çalıştırınca oluşan klasörler: `splits/`, `results/`, `checkpoints/`, `tables/`, `figures/`.

---

## Adım adım çalıştırma

### 0) Gerekenler
- Python 3.12 (3.10–3.12 arası çalışır)
- NVIDIA GPU (makalede H100 80GB kullanıldı; en çok bellek isteyen Full FT ~11 GB kullandı)
- İnternet bağlantısı (ilk çalıştırmada ViT ağırlıkları Hugging Face'ten indirilir, ~350 MB)

### 1) Kütüphaneleri kurun
```bash
pip install -r requirements.txt
```

### 2) Veri setini indirin
1. https://datasets.simula.no/kvasir/ adresinden `kvasir-dataset-v2.zip` dosyasını indirin.
2. Proje klasöründe `data/` adında bir klasör açın ve zip'i oraya çıkarın.
   Sonuçta şöyle görünmeli:
   ```
   data/kvasir-dataset-v2/dyed-lifted-polyps/...
   data/kvasir-dataset-v2/dyed-resection-margins/...
   ... (toplam 8 klasör, her birinde 1.000 görüntü)
   ```
   Başka bir yere çıkardıysanız `config.py` içindeki `DATA_DIR` satırını değiştirin.

### 3) Fold dosyasını hazırlayın
Makaledeki foldların **aynısını** kullanmak için (önerilen):
```bash
python prepare_folds.py --from-csv Supplementary_Fold_Assignments.csv
```
Ya da aynı kurallarla yeni foldlar oluşturmak için:
```bash
python prepare_folds.py
```

### 4) Her şeyin çalıştığını tek bir deneyle kontrol edin
```bash
python methods.py                        # her yöntemin parametre sayısını yazar (Tablo 3)
python train.py --method lora --fold 0   # LoRA'yı fold 0'da eğitir (H100'de ~4 dk)
```

### 5) Bütün deneyleri çalıştırın
```bash
python run_all.py
```
35 deney H100'de toplam yaklaşık 2,5–3 saat sürer. Daha zayıf bir GPU'da daha uzun sürer.
Program yarıda kesilirse aynı komutu tekrar çalıştırın; biten deneyler atlanır.

### 6) Tabloları ve şekilleri üretin
```bash
python summarize.py      # tables/table5_efficiency.csv ve tables/table6_performance.csv
python make_figures.py   # figures/Figure4..., Figure5..., Figure6...
```

---

## Bir deney sırasında ne olur? (`train.py`)
1. Ön-eğitilmiş ViT yüklenir, son katmanı 8 sınıflık yeni bir katmanla değiştirilir.
2. Seçilen yönteme göre modelin hangi kısımlarının eğitileceği belirlenir.
3. En fazla 25 epoch eğitilir. Her epoch sonunda doğrulama kümesinde macro-F1 ölçülür.
4. Doğrulama macro-F1 en yüksek olan epoch'un ağırlıkları saklanır. 5 epoch boyunca
   iyileşme olmazsa eğitim durdurulur (early stopping).
5. Saklanan en iyi ağırlıklarla test kümesi değerlendirilir. Sonuç
   `results/<yöntem>/fold_<k>.json` dosyasına yazılır.

Ölçümlerle ilgili notlar:
- **Macro-AUC:** Her sınıf için "bu sınıf mı, değil mi" AUC'si hesaplanır ve 8 değerin
  ortalaması alınır (`roc_auc_score(..., multi_class='ovr', average='macro')`).
- **Tepe GPU belleği:** Her deneyin başında sıfırlanıp `torch.cuda.max_memory_allocated()`
  ile ölçülür. PyTorch'un ayırıp kullanmadığı önbelleği saymadığı için `nvidia-smi`'de
  görülen değerden düşüktür.
- **Çıkarım süresi:** Test kümesinin toplam değerlendirme süresi / görüntü sayısı
  (batch 128, veri okuma dahil).

---

## Eğitilmiş bir modeli geri yüklemek
`checkpoints/` klasörüne yalnızca **eğitilen** parametreler kaydedilir (ör. LoRA için
~1,2 MB). Modeli geri kurmak için:
```python
import torch
from methods import build_model

model = build_model("lora")
model.load_state_dict(torch.load("checkpoints/lora/fold_0.pt"), strict=False)
model.eval()
```

---

## Sık karşılaşılan sorunlar
- **`CUDA out of memory`:** `config.py` içinde `BATCH_SIZE` değerini küçültün (ör. 64).
  Bu durumda öğrenme oranlarını da yarıya indirin (doğrusal ölçekleme kuralı). Sonuçlar
  makaledekilerden biraz farklı olabilir.
- **Windows'ta DataLoader hatası:** `config.py` içinde `NUM_WORKERS = 0` yapın.
- **`FileNotFoundError: ... klasörü bulunamadı`:** `config.py` içindeki `DATA_DIR`
  yolunu kontrol edin.
- **Sonuçlar makaledekiyle birebir aynı değil:** Rastgele sayı tohumu (42) sabit olsa da
  GPU üzerindeki bazı işlemler ve kütüphane/donanım farkları küçük sapmalara yol açar.
  Farklar genellikle fold'lar arası standart sapmanın içinde kalır.
