"""
methods.py - Karşılaştırılan 7 eğitim yöntemini hazırlar.

TEMEL FİKİR
-----------
Hepsi aynı ön-eğitilmiş ViT-B/16 modelinden başlar. Modelin sonundaki
1.000 sınıflık ImageNet katmanı, 8 sınıflık yeni bir katmanla (classifier) değiştirilir.
Yöntemler arasındaki tek fark: eğitim sırasında HANGİ parametrelerin
güncellendiği (requires_grad=True) ve modele yeni parça eklenip eklenmediği.

  Yöntem            Eğitilen kısım                                   Eğitilen parametre
  ----------------  -----------------------------------------------  ------------------
  Full FT           her şey                                          85.804.808 (%100)
  Linear Probing    yalnızca sınıflandırıcı                          6.152
  BitFit            bias (sapma) terimleri + sınıflandırıcı          109.064
  LoRA              Q,V matrislerine eklenen küçük matrisler + sın.  301.064
  DoRA              LoRA + yön/büyüklük ayrıştırması + sın.          319.496
  Houlsby Adapter   her bloğa eklenen küçük "adapter" ağları + sın.  2.385.416
  VPT-Deep          her katmana eklenen 10 prompt token + sın.       98.312

Bu dosyayı doğrudan çalıştırırsanız (python methods.py) her yöntemin
eğitilen parametre sayısını yazdırır (makaledeki Tablo 3).

NOT: Adapter ve VPT kodu, transformers 4.44.2 sürümündeki ViT iç yapısına göre
yazılmıştır. Başka bir sürüm kullanırsanız requirements.txt'deki sürümü kurun.
"""

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import ViTForImageClassification
from transformers.modeling_outputs import BaseModelOutput

import config


# ===========================================================================
# Ortak yardımcı fonksiyonlar
# ===========================================================================
def load_pretrained_vit():
    """Ön-eğitilmiş ViT-B/16'yı yükler ve son katmanı 8 sınıfa göre yeniler."""
    return ViTForImageClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_CLASSES,
        ignore_mismatched_sizes=True,  # 1000 sınıflık eski katman atılır, 8 sınıflık yeni katman rastgele başlar
    )


def freeze_all(model):
    """Modeldeki bütün parametreleri dondurur (eğitimde değişmezler)."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_where(model, keywords):
    """Adında verilen kelimelerden biri geçen parametreleri eğitilebilir yapar."""
    for name, param in model.named_parameters():
        if any(word in name for word in keywords):
            param.requires_grad = True


def count_parameters(model):
    """Eğitilen ve toplam parametre sayılarını döndürür."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ===========================================================================
# 1) Full Fine-Tuning: bütün parametreler eğitilir (üst referans)
# ===========================================================================
def build_full_ft():
    model = load_pretrained_vit()
    for param in model.parameters():
        param.requires_grad = True
    return model


# ===========================================================================
# 2) Linear Probing: omurga donuk, yalnızca son katman eğitilir (alt referans)
# ===========================================================================
def build_linear_probe():
    model = load_pretrained_vit()
    freeze_all(model)
    unfreeze_where(model, ["classifier"])
    return model


# ===========================================================================
# 3) BitFit: yalnızca bias (sapma) terimleri ve son katman eğitilir
# ===========================================================================
def build_bitfit():
    model = load_pretrained_vit()
    freeze_all(model)
    unfreeze_where(model, ["bias", "classifier"])
    return model


# ===========================================================================
# 4) LoRA ve 5) DoRA: peft kütüphanesi ile
# ===========================================================================
# LoRA: Donuk bir W matrisine, iki küçük matrisin çarpımı olan bir güncelleme ekler:
#       W_yeni = W + (alpha / r) * B @ A     (A: r x 768, B: 768 x r, r = 8)
#       Yalnızca A ve B eğitilir. Burada Q (query) ve V (value) matrislerine uygulanır.
# DoRA: Ağırlığı "büyüklük" ve "yön" olarak ikiye ayırır; yöne LoRA uygular,
#       büyüklüğü ayrıca öğrenir. peft'te use_dora=True demek yeterli.
def build_lora(use_dora=False):
    model = load_pretrained_vit()
    lora_config = LoraConfig(
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        modules_to_save=["classifier"],  # yeni 8 sınıflık katman da eğitilsin
        use_dora=use_dora,
    )
    # get_peft_model: modelin geri kalanını dondurur, LoRA parçalarını ekler
    return get_peft_model(model, lora_config)


# ===========================================================================
# 6) Houlsby Adapter
# ===========================================================================
class Adapter(nn.Module):
    """Küçük bir "darboğaz" (bottleneck) ağı:
         768 boyut -> 64 boyut -> GELU -> dropout -> 768 boyut, sonra girdiyle toplanır.
    Başlangıçta çıktısı sıfır olacak şekilde kurulur; yani eğitim başında model,
    ön-eğitilmiş modelin aynısı gibi davranır.
    """

    def __init__(self, hidden_dim, bottleneck_dim, dropout):
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck_dim)   # boyutu küçült
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, hidden_dim)     # boyutu geri büyüt

        nn.init.normal_(self.down.weight, std=1e-3)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)   # up = 0 olduğu için başlangıçta adapter çıktısı = girdisi
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        h = self.up(self.dropout(self.activation(self.down(x))))
        return x + h   # artık (residual) bağlantı


class ViTLayerWithAdapters(nn.Module):
    """Bir ViT bloğunu sarar ve içine iki adapter ekler:
         1) dikkat (attention) alt katmanının çıktısına,
         2) ileri beslemeli (FFN/MLP) alt katmanın çıktısına.
    Her iki adapter da artık bağlantıdan (residual) ÖNCE uygulanır (Houlsby yerleşimi).
    """

    def __init__(self, vit_layer, hidden_dim, bottleneck_dim, dropout):
        super().__init__()
        self.original_layer = vit_layer   # orijinal (donuk) ViT bloğu
        self.adapter_attn = Adapter(hidden_dim, bottleneck_dim, dropout)
        self.adapter_ffn = Adapter(hidden_dim, bottleneck_dim, dropout)

    def forward(self, hidden_states, head_mask=None, output_attentions=False):
        layer = self.original_layer

        # --- 1) Dikkat alt katmanı: LayerNorm -> Attention -> Adapter -> + girdi
        attn_outputs = layer.attention(layer.layernorm_before(hidden_states), head_mask,
                                       output_attentions=output_attentions)
        attn_out = self.adapter_attn(attn_outputs[0])
        hidden_states = attn_out + hidden_states

        # --- 2) FFN alt katmanı: LayerNorm -> FFN -> Adapter -> + girdi
        # Not: ViT'in 'output' modülü FFN sonucunu girdiyle kendisi toplar.
        # Adapter'ı toplamadan önce uygulamak için önce girdiyi geri çıkarıyoruz.
        ffn_in = hidden_states
        ffn_out = layer.output(layer.intermediate(layer.layernorm_after(ffn_in)), ffn_in) - ffn_in
        hidden_states = self.adapter_ffn(ffn_out) + ffn_in

        return (hidden_states,) + attn_outputs[1:]


def build_adapter():
    model = load_pretrained_vit()
    freeze_all(model)
    hidden = model.config.hidden_size   # 768
    # 12 ViT bloğunun her birini adapter'lı sürümüyle değiştir
    model.vit.encoder.layer = nn.ModuleList([
        ViTLayerWithAdapters(layer, hidden, config.ADAPTER_BOTTLENECK, config.ADAPTER_DROPOUT)
        for layer in model.vit.encoder.layer
    ])
    unfreeze_where(model, ["adapter", "classifier"])
    return model


# ===========================================================================
# 7) VPT-Deep (Visual Prompt Tuning)
# ===========================================================================
class ViTEncoderWithPrompts(nn.Module):
    """ViT kodlayıcısını (encoder) sarar.

    Normalde her bloğun girdisi: [CLS] + 196 görüntü parçası (patch) = 197 token.
    VPT-Deep her bloğun girdisine 10 öğrenilebilir "prompt" token ekler:
        [CLS] + 10 prompt + 196 patch = 207 token.
    "Deep" olması: 12 bloğun her birinin KENDİ prompt'ları vardır; bir blokta
    üretilen prompt çıktıları atılır, sonraki bloğa o bloğun prompt'ları konur.
    """

    def __init__(self, original_encoder, num_layers, hidden_dim, num_prompts, dropout):
        super().__init__()
        self.original_encoder = original_encoder
        self.num_prompts = num_prompts
        # Boyut: [12 blok, 10 prompt, 768]
        self.prompt_tokens = nn.Parameter(torch.zeros(num_layers, num_prompts, hidden_dim))
        nn.init.xavier_uniform_(self.prompt_tokens)
        self.prompt_dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, head_mask=None, output_attentions=False,
                output_hidden_states=False, return_dict=True):
        batch_size = hidden_states.shape[0]
        all_hidden = () if output_hidden_states else None
        all_attn = () if output_attentions else None

        for i, layer in enumerate(self.original_encoder.layer):
            if output_hidden_states:
                all_hidden += (hidden_states,)

            # Bu bloğun prompt'larını batch'teki her görüntü için çoğalt: [B, 10, 768]
            prompts = self.prompt_dropout(self.prompt_tokens[i].unsqueeze(0).expand(batch_size, -1, -1))

            cls_token = hidden_states[:, :1, :]
            # İlk blokta henüz prompt yok; sonrakilerde önceki prompt çıktılarını atla
            start = 1 if i == 0 else 1 + self.num_prompts
            patch_tokens = hidden_states[:, start:, :]
            hidden_states = torch.cat([cls_token, prompts, patch_tokens], dim=1)

            layer_outputs = layer(hidden_states, head_mask[i] if head_mask is not None else None,
                                  output_attentions)
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_attn += (layer_outputs[1],)

        if output_hidden_states:
            all_hidden += (hidden_states,)
        if not return_dict:
            return tuple(v for v in (hidden_states, all_hidden, all_attn) if v is not None)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden,
                               attentions=all_attn)


def build_vpt_deep():
    model = load_pretrained_vit()
    freeze_all(model)
    model.vit.encoder = ViTEncoderWithPrompts(
        model.vit.encoder,
        num_layers=model.config.num_hidden_layers,   # 12
        hidden_dim=model.config.hidden_size,         # 768
        num_prompts=config.VPT_NUM_PROMPTS,
        dropout=config.VPT_DROPOUT,
    )
    unfreeze_where(model, ["prompt_tokens", "classifier"])
    return model


# ===========================================================================
# Yöntem adından modeli kuran tek giriş noktası
# ===========================================================================
BUILDERS = {
    "full_ft": build_full_ft,
    "linear_probe": build_linear_probe,
    "bitfit": build_bitfit,
    "lora": lambda: build_lora(use_dora=False),
    "dora": lambda: build_lora(use_dora=True),
    "adapter": build_adapter,
    "vpt_deep": build_vpt_deep,
}


def build_model(method):
    """Örnek: model = build_model('lora')"""
    if method not in BUILDERS:
        raise ValueError(f"Bilinmeyen yöntem '{method}'. Seçenekler: {list(BUILDERS)}")
    return BUILDERS[method]()


if __name__ == "__main__":
    # Tablo 3: her yöntemin eğitilen parametre sayısı
    print(f"{'Yöntem':<18}{'Eğitilen param.':>16}{'Toplam param.':>16}{'Oran':>10}")
    for method in config.ALL_METHODS:
        trainable, total = count_parameters(build_model(method))
        print(f"{config.METHOD_NAMES[method]:<18}{trainable:>16,}{total:>16,}{100 * trainable / total:>9.3f}%")
