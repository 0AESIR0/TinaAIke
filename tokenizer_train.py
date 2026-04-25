# tokenizer_train.py  —  DÜZELTİLMİŞ SÜRÜM
"""
2025 itibarıyla çalışan datasetler:
  - wikimedia/wikipedia (tr)
  - uonlp/CulturaX (tr)
  - allenai/c4 (tr)
  - Helsinki-NLP/opus_books (tr, fallback)
"""

import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders
from tokenizers.normalizers import NFC
from datasets import load_dataset

SPECIAL_TOKENS = [
    "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
    "<|user|>", "<|assistant|>", "<|system|>", "<|sep|>",
]

VOCAB_SIZE     = 32000
SAVE_PATH      = "./turkish_tokenizer"
MAX_PER_SOURCE = 200_000   # Her kaynaktan max kaç metin


def get_training_corpus():
    total = 0

    # ── 1. Wikimedia/Wikipedia Türkçe ───────────────────────────────────────
    # Yeni format: wikimedia/wikipedia, "20231101.tr"
    try:
        print("📖 Wikipedia Türkçe yükleniyor...")
        wiki = load_dataset(
            "wikimedia/wikipedia",
            "20231101.tr",
            split="train",
            trust_remote_code=False,
        )
        count = 0
        for item in wiki:
            text = item["text"].strip()
            if len(text) > 50:
                yield text
                count += 1
                total += 1
                if count >= MAX_PER_SOURCE:
                    break
        print(f"  ✓ Wikipedia: {count:,} makale")
    except Exception as e:
        print(f"  ✗ Wikipedia: {e}")

    # ── 2. CulturaX Türkçe (OSCAR yerine, gated değil) ───────────────────
    try:
        print("📖 CulturaX Türkçe yükleniyor...")
        cx = load_dataset(
            "uonlp/CulturaX",
            "tr",
            split="train",
            streaming=True,
            trust_remote_code=False,
        )
        count = 0
        for item in cx:
            text = item["text"].strip()
            if len(text) > 50:
                yield text
                count += 1
                total += 1
            if count >= MAX_PER_SOURCE:
                break
        print(f"  ✓ CulturaX: {count:,} metin")
    except Exception as e:
        print(f"  ✗ CulturaX: {e}")

    # ── 3. AllenAI C4 Türkçe (mC4 yerine) ───────────────────────────────
    try:
        print("📖 C4 Türkçe yükleniyor...")
        c4 = load_dataset(
            "allenai/c4",
            "tr",
            split="train",
            streaming=True,
            trust_remote_code=False,
        )
        count = 0
        for item in c4:
            text = item["text"].strip()
            if len(text) > 50:
                yield text
                count += 1
                total += 1
            if count >= MAX_PER_SOURCE:
                break
        print(f"  ✓ C4: {count:,} metin")
    except Exception as e:
        print(f"  ✗ C4: {e}")

    # ── 4. OPUS Books Türkçe (fallback) ──────────────────────────────────
    try:
        print("📖 OPUS Books Türkçe yükleniyor...")
        books = load_dataset(
            "Helsinki-NLP/opus_books",
            "en-tr",
            split="train",
            trust_remote_code=False,
        )
        count = 0
        for item in books:
            text = item["translation"].get("tr", "").strip()
            if len(text) > 30:
                yield text
                count += 1
                total += 1
        print(f"  ✓ OPUS Books: {count:,} cümle")
    except Exception as e:
        print(f"  ✗ OPUS Books: {e}")

    print(f"\n📊 Toplam tokenizer eğitim verisi: {total:,} metin")


def train_tokenizer():
    print("=" * 60)
    print("🇹🇷 Türkçe BPE Tokenizer Eğitimi")
    print("=" * 60)

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    print("\n🚀 Tokenizer eğitimi başlıyor...\n")
    tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)

    # Post-processor
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    sep_id = tokenizer.token_to_id("<|sep|>")

    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|bos|> $A <|eos|>",
        pair="<|bos|> $A <|sep|> $B:1 <|eos|>:1",
        special_tokens=[
            ("<|bos|>", bos_id),
            ("<|eos|>", eos_id),
            ("<|sep|>", sep_id),
        ],
    )
    tokenizer.decoder = decoders.ByteLevel()

    # Kaydet
    os.makedirs(SAVE_PATH, exist_ok=True)
    tokenizer.save(os.path.join(SAVE_PATH, "tokenizer.json"))

    import json
    config = {
        "model_type": "turkish-gpt",
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS},
    }
    with open(os.path.join(SAVE_PATH, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    vs = tokenizer.get_vocab_size()
    print(f"\n✅ Tokenizer kaydedildi → {SAVE_PATH}")
    print(f"   Vocab size: {vs:,}")

    # Test
    tests = [
        "Merhaba! Nasılsın?",
        "Yapay zeka çok ilginç bir konu.",
        "Türkçe dil modeli eğitiyoruz.",
        "Bu cümle kaç token oluyor acaba?",
    ]
    print("\n🧪 Tokenizer testi:")
    for t in tests:
        enc = tokenizer.encode(t)
        preview = enc.tokens[:8]
        print(f"  '{t}'")
        print(f"  → {preview}... ({len(enc.ids)} token)")

    if vs < 5000:
        print("\n⚠️  UYARI: Vocab size çok küçük!")
        print("   Veri hiç gelmemiş olabilir. Yukarıdaki ✗ hatalarını kontrol et.")
    elif vs >= 30000:
        print("\n✅ Vocab size iyi görünüyor, eğitime geçebilirsin.")

    return tokenizer


if __name__ == "__main__":
    train_tokenizer()