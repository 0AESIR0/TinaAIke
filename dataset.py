# dataset.py - TAM YENİDEN YAZILMIŞ (2025 uyumlu)
"""
Türkçe sohbet verisi yükleyici - sadece çalışan datasetler.
"""

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from tokenizers import Tokenizer
import numpy as np
import os
import json
from tqdm import tqdm


def load_turkish_chat_data():
    all_conversations = []

    # ── 1. AYA COLLECTION (Türkçe) ─────────────────────────────────────────
    try:
        print("📦 Aya Collection (Türkçe) yükleniyor...")
        aya = load_dataset("CohereForAI/aya_collection_language_split",
                           "Turkish", split="train")
        for item in aya:
            inputs  = (item.get("inputs")  or "").strip()
            targets = (item.get("targets") or "").strip()
            if inputs and targets:
                all_conversations.append({
                    "messages": [
                        {"role": "user",      "content": inputs},
                        {"role": "assistant", "content": targets},
                    ]
                })
        print(f"  ✓ Aya Collection: {len(aya)} sohbet")
    except Exception as e:
        print(f"  ✗ Aya Collection: {e}")

    # ── 2. AYA DATASET (zaten var, tekrar çek ama aya_collection'dan farklı) ─
    try:
        print("📦 Aya Dataset (Türkçe) yükleniyor...")
        aya2 = load_dataset("CohereForAI/aya_dataset", split="train")
        aya2_tr = aya2.filter(lambda x: x.get("language") == "Turkish")
        for item in aya2_tr:
            inputs  = (item.get("inputs")  or "").strip()
            targets = (item.get("targets") or "").strip()
            if inputs and targets:
                all_conversations.append({
                    "messages": [
                        {"role": "user",      "content": inputs},
                        {"role": "assistant", "content": targets},
                    ]
                })
        print(f"  ✓ Aya Dataset TR: {len(aya2_tr)} sohbet")
    except Exception as e:
        print(f"  ✗ Aya Dataset: {e}")

    # ── 3. TURKISH NLI → sohbete çevir ────────────────────────────────────
    try:
        print("📦 Turkish NLI yükleniyor...")
        nli = load_dataset("nli_tr", "multinli_tr", split="train",
                           trust_remote_code=False)
        count = 0
        for item in nli:
            premise    = (item.get("premise")    or "").strip()
            hypothesis = (item.get("hypothesis") or "").strip()
            label      = item.get("label", -1)
            if not premise or not hypothesis:
                continue
            if label == 0:
                answer = f"{hypothesis} — bu doğrudur, çünkü: {premise}"
            elif label == 2:
                answer = f"{hypothesis} — bu yanlıştır. Aslında: {premise}"
            else:
                answer = f"Bu konu tartışmalı: {premise} / {hypothesis}"
            all_conversations.append({
                "messages": [
                    {"role": "user",      "content": f"Şu cümle doğru mu? {hypothesis}"},
                    {"role": "assistant", "content": answer},
                ]
            })
            count += 1
        print(f"  ✓ Turkish NLI: {count} örnek")
    except Exception as e:
        print(f"  ✗ Turkish NLI: {e}")

    # ── 4. WIKIMEDIA / TURKISH WIKIPEDIA ─────────────────────────────────
    try:
        print("📦 Wikimedia Turkish Wikipedia yükleniyor...")
        wiki = load_dataset("wikimedia/wikipedia", "20231101.tr",
                            split="train", streaming=True)
        count = 0
        for item in wiki:
            text  = (item.get("text")  or "").strip()
            title = (item.get("title") or "").strip()
            if len(text) < 200:
                continue
            # İlk paragrafı al
            paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 80]
            if not paragraphs:
                continue
            first_para = paragraphs[0][:600]
            all_conversations.append({
                "messages": [
                    {"role": "user",
                     "content": f"{title} hakkında bilgi ver."},
                    {"role": "assistant",
                     "content": first_para},
                ]
            })
            # Ek paragraflar: soru-cevap formatı
            for para in paragraphs[1:3]:
                if len(para) > 100:
                    all_conversations.append({
                        "messages": [
                            {"role": "user",
                             "content": f"{title} konusunda daha fazla açıkla."},
                            {"role": "assistant",
                             "content": para[:600]},
                        ]
                    })
            count += 1
            if count >= 80000:
                break
        print(f"  ✓ Wikipedia TR: {count} makale → ~{count*2} sohbet")
    except Exception as e:
        print(f"  ✗ Wikipedia TR: {e}")

    # ── 5. CULTURAX TURKISH → completion sohbet ───────────────────────────
    try:
        print("📦 CulturaX Türkçe yükleniyor...")
        cx = load_dataset("uonlp/CulturaX", "tr",
                          split="train", streaming=True)
        count = 0
        for item in cx:
            text = (item.get("text") or "").strip()
            if len(text) < 150:
                continue
            sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if len(s.strip()) > 30]
            if len(sentences) < 3:
                continue
            mid = len(sentences) // 2
            prompt   = ". ".join(sentences[:mid]) + "."
            response = ". ".join(sentences[mid:mid+3]) + "."
            all_conversations.append({
                "messages": [
                    {"role": "user",      "content": prompt[:400]},
                    {"role": "assistant", "content": response[:400]},
                ]
            })
            count += 1
            if count >= 50000:
                break
        print(f"  ✓ CulturaX TR: {count} metin")
    except Exception as e:
        print(f"  ✗ CulturaX TR: {e}")

    # ── 6. OPUS MT TR-EN çeviri → Türkçe açıklama sohbeti ─────────────────
    try:
        print("📦 OPUS Tatoeba (TR) yükleniyor...")
        tatoeba = load_dataset("Helsinki-NLP/tatoeba_mt",
                               language_pair="eng-tur", split="test")
        count = 0
        for item in tatoeba:
            tr_text = (item.get("targetString") or "").strip()
            en_text = (item.get("sourceString") or "").strip()
            if tr_text and en_text and len(tr_text) > 15:
                all_conversations.append({
                    "messages": [
                        {"role": "user",
                         "content": f"'{en_text}' cümlesini Türkçeye çevir."},
                        {"role": "assistant",
                         "content": tr_text},
                    ]
                })
                count += 1
        print(f"  ✓ Tatoeba TR: {count} çeviri")
    except Exception as e:
        print(f"  ✗ Tatoeba: {e}")

    # ── 7. TURKISH TWEETS NLP ─────────────────────────────────────────────
    try:
        print("📦 Turkish Tweets NLP yükleniyor...")
        tweets = load_dataset("winvoker/turkish-sentiment-analysis-dataset",
                              split="train")
        for item in tweets:
            text  = (item.get("text")  or "").strip()
            label = (item.get("label") or "").strip()
            if not text or not label:
                continue
            if label == "positive":
                label_tr = "olumlu"
            elif label == "negative":
                label_tr = "olumsuz"
            else:
                label_tr = "nötr"
            all_conversations.append({
                "messages": [
                    {"role": "user",
                     "content": f"Şu metnin duygu analizi: '{text[:200]}'"},
                    {"role": "assistant",
                     "content": f"Bu metin {label_tr} bir duygu ifade ediyor."},
                ]
            })
        print(f"  ✓ Turkish Tweets: {len(tweets)} örnek")
    except Exception as e:
        print(f"  ✗ Turkish Tweets: {e}")

    # ── 8. EL-TUR / TURKISH QA ────────────────────────────────────────────
    try:
        print("📦 Turkish-English Parallel Corpus yükleniyor...")
        parallel = load_dataset("opus100", "en-tr", split="train",
                                streaming=True)
        count = 0
        for item in parallel:
            tr = (item.get("translation", {}).get("tr") or "").strip()
            en = (item.get("translation", {}).get("en") or "").strip()
            if tr and en and len(tr) > 20:
                all_conversations.append({
                    "messages": [
                        {"role": "user",
                         "content": f"Bu İngilizce cümleyi Türkçeye çevir: {en[:200]}"},
                        {"role": "assistant",
                         "content": tr[:300]},
                    ]
                })
                count += 1
            if count >= 30000:
                break
        print(f"  ✓ OPUS100 TR: {count} çeviri")
    except Exception as e:
        print(f"  ✗ OPUS100: {e}")

    # ── 9. TURKISH STORIES / EDEBİYAT ────────────────────────────────────
    try:
        print("📦 Turkish stories yükleniyor...")
        stories = load_dataset("turkish-nlp-suite/turkish-stories",
                               split="train")
        for item in stories:
            text  = (item.get("story") or item.get("text") or "").strip()
            title = (item.get("title") or "Hikaye").strip()
            if len(text) < 200:
                continue
            chunks = [text[i:i+500] for i in range(0, min(len(text), 2000), 500)]
            if chunks:
                all_conversations.append({
                    "messages": [
                        {"role": "user",
                         "content": f"'{title}' adlı hikayeyi anlat."},
                        {"role": "assistant",
                         "content": chunks[0]},
                    ]
                })
        print(f"  ✓ Turkish Stories: {len(stories)} hikaye")
    except Exception as e:
        print(f"  ✗ Turkish Stories: {e}")

    # ── 10. GENEL TÜRKÇE SORULAR (sabit seed veri) ────────────────────────
    print("📦 Sabit Türkçe sohbet seed verisi ekleniyor...")
    seed_conversations = _get_seed_conversations()
    all_conversations.extend(seed_conversations)
    print(f"  ✓ Seed data: {len(seed_conversations)} sohbet")

    print(f"\n{'='*50}")
    print(f"📊 TOPLAM SOHBET: {len(all_conversations):,}")
    print(f"{'='*50}")
    return all_conversations


def _get_seed_conversations():
    """
    Elle yazılmış Türkçe sohbet örnekleri.
    Model için temel sohbet kalıplarını öğretir.
    """
    return [
        {"messages": [
            {"role": "user", "content": "Merhaba, nasılsın?"},
            {"role": "assistant", "content": "Merhaba! İyiyim, teşekkür ederim. Siz nasılsınız? Size nasıl yardımcı olabilirim?"}
        ]},
        {"messages": [
            {"role": "user", "content": "Adın ne?"},
            {"role": "assistant", "content": "Benim adım Tina. Türkçe konuşabilen bir yapay zeka asistanıyım. Sorularınızı yanıtlamaktan memnuniyet duyarım."}
        ]},
        {"messages": [
            {"role": "user", "content": "Yapay zeka nedir?"},
            {"role": "assistant", "content": "Yapay zeka, bilgisayar sistemlerinin insan zekasını taklit etmesini sağlayan bir teknoloji dalıdır. Makine öğrenmesi, derin öğrenme ve doğal dil işleme gibi alt dalları içerir. Yapay zeka sistemleri veri analizi, görüntü tanıma, dil çevirisi ve karar verme gibi görevleri yerine getirebilir."}
        ]},
        {"messages": [
            {"role": "user", "content": "Türkiye'nin başkenti neresi?"},
            {"role": "assistant", "content": "Türkiye'nin başkenti Ankara'dır. Ankara, İç Anadolu Bölgesi'nde yer alır ve ülkenin en büyük ikinci şehridir. 1923 yılında Türkiye Cumhuriyeti'nin kurulmasıyla birlikte başkent ilan edilmiştir."}
        ]},
        {"messages": [
            {"role": "user", "content": "Python programlama dili hakkında bilgi ver."},
            {"role": "assistant", "content": "Python, 1991 yılında Guido van Rossum tarafından geliştirilen yüksek seviyeli bir programlama dilidir. Sade sözdizimi, geniş kütüphane ekosistemi ve okunabilirliği sayesinde dünya genelinde en popüler programlama dillerinden biri haline gelmiştir. Veri bilimi, yapay zeka, web geliştirme ve otomasyon gibi birçok alanda yaygın olarak kullanılmaktadır."}
        ]},
        {"messages": [
            {"role": "user", "content": "Bana bir şiir yaz."},
            {"role": "assistant", "content": "Sabahın erken saatlerinde,\nGüneş doğar ufuktan usulca.\nKuşlar şakır dallarda neşeyle,\nYeni bir gün başlar umutla.\n\nBu dizelerde hayatın güzelliği,\nAnlık bir tebessüm gibi geçer.\nUnut dertleri, bak ileri,\nYarın her zaman daha güzel."}
        ]},
        {"messages": [
            {"role": "user", "content": "İstanbul hakkında ne biliyorsun?"},
            {"role": "assistant", "content": "İstanbul, Türkiye'nin en kalabalık şehri ve ülkenin kültürel, ekonomik merkezidir. Boğaziçi ile Avrupa ve Asya kıtalarını birbirine bağlayan eşsiz bir konuma sahiptir. Tarihi yarımadada Ayasofya, Topkapı Sarayı, Kapalıçarşı ve Sultanahmet Camii gibi dünyaca ünlü yapılar bulunmaktadır. Şehir, binlerce yıllık tarihi ile pek çok medeniyete ev sahipliği yapmıştır."}
        ]},
        {"messages": [
            {"role": "user", "content": "Matematik öğrenmek için önerilerin var mı?"},
            {"role": "assistant", "content": "Matematik öğrenmek için birkaç önerim var: Öncelikle temel kavramları sağlam öğrenin, çünkü ileri konular bunların üzerine inşa edilir. Her gün düzenli pratik yapın, çünkü matematik tekrar gerektiren bir disiplindir. Anlamadan ezber yapmaktan kaçının; her formülün neden çalıştığını anlamaya çalışın. Hata yapmaktan korkmayın, hatalar öğrenmenin en iyi yoludur. Khan Academy, Brilliant gibi ücretsiz kaynakları kullanabilirsiniz."}
        ]},
        {"messages": [
            {"role": "user", "content": "Bugün hava nasıl olacak?"},
            {"role": "assistant", "content": "Üzgünüm, gerçek zamanlı hava durumu bilgisine erişimim yok. Hava durumu için weather.com, Meteoroloji Genel Müdürlüğü'nün sitesi (mgm.gov.tr) veya telefonunuzdaki hava durumu uygulamasını kontrol edebilirsiniz."}
        ]},
        {"messages": [
            {"role": "user", "content": "Sağlıklı beslenme için öneriler nelerdir?"},
            {"role": "assistant", "content": "Sağlıklı beslenme için temel öneriler şunlardır: Bol sebze ve meyve tüketin, günde en az 5 porsiyon hedefleyin. Tam tahıllı ürünleri tercih edin, beyaz undan yapılmış ürünler yerine. Sağlıklı protein kaynakları olarak baklagiller, balık ve yumurta tüketin. Şeker ve işlenmiş gıda tüketimini azaltın. Günde en az 2 litre su için. Öğün atlamayın, özellikle sabah kahvaltısını. Porsiyon kontrolüne dikkat edin."}
        ]},
        {"messages": [
            {"role": "user", "content": "Türkçe dilinin özellikleri nelerdir?"},
            {"role": "assistant", "content": "Türkçe, Ural-Altay dil ailesine mensup, eklemeli yapıda bir dildir. Temel özellikleri şunlardır: Kelime köklerine ekler getirilerek yeni anlamlar ve dilbilgisi işlevleri oluşturulur. Ünlü uyumu kuralı gereği eklerdeki ünlüler, kelimenin son ünlüsüne uyar. Türkçede özne-nesne-fiil söz dizimi esastır. Kelime köklerinin büyük çoğunluğu tek heceli olup eklerle genişler. Arapça ve Farsçadan alınan sözcükler dilin kelime hazinesini zenginleştirmiştir."}
        ]},
        {"messages": [
            {"role": "user", "content": "Teşekkür ederim, çok yardımcı oldun."},
            {"role": "assistant", "content": "Rica ederim! Yardımcı olabildiğime sevindim. Başka sorularınız olursa her zaman sorabilirsiniz. İyi günler dilerim!"}
        ]},
        {"messages": [
            {"role": "user", "content": "Bir şey anlamadım, tekrar açıklar mısın?"},
            {"role": "assistant", "content": "Tabii ki! Hangi konuyu daha ayrıntılı açıklamamı istersiniz? Konuyu farklı bir şekilde anlatmaya çalışırım, örnek vermek de işe yarayabilir. Lütfen çekinmeden sorun."}
        ]},
        {"messages": [
            {"role": "user", "content": "Türk mutfağının en ünlü yemekleri nelerdir?"},
            {"role": "assistant", "content": "Türk mutfağı dünya genelinde en zengin mutfaklardan biri kabul edilir. En ünlü yemekler arasında kebaplar (Adana, Urfa, şiş), lahmacun, pide, döner, mantı, mercimek çorbası, köfte, dolma ve sarma sayılabilir. Tatlı olarak baklava, künefe, sütlaç ve lokum dünyaca tanınmıştır. Kahvaltı kültürü de Türk mutfağının önemli bir parçasıdır; peynir, zeytin, menemen ve çay sofranın vazgeçilmezleridir."}
        ]},
        {"messages": [
            {"role": "user", "content": "Programlamaya nasıl başlamalıyım?"},
            {"role": "assistant", "content": "Programlamaya başlamak için önce bir dil seçin; yeni başlayanlar için Python en iyi seçenektir çünkü sözdizimi sade ve anlaşılırdır. Ücretsiz kaynaklardan başlayabilirsiniz: Codecademy, freeCodeCamp, CS50 (Harvard'ın ücretsiz kursu) gibi platformlar mükemmeldir. Teorik öğrenmenin yanı sıra küçük projeler yapın; hesap makinesi, yapılacaklar listesi gibi basit uygulamalar hem pratik hem de motive edicidir. Hata mesajlarından korkmayın, her hatayı bir öğrenme fırsatı olarak görün. Düzenli ve sabırlı olmak programlamada en önemli etkendir."}
        ]},
        {"messages": [
            {"role": "user", "content": "Osmanlı İmparatorluğu ne zaman kuruldu?"},
            {"role": "assistant", "content": "Osmanlı İmparatorluğu, geleneksel olarak 1299 yılında Osman Bey tarafından kurulduğu kabul edilir. Osman Bey, Anadolu'nun kuzeybatısında küçük bir beylik kurarak devletin temelini atmıştır. İmparatorluk, 1453'te İstanbul'un fethiyle birlikte büyük bir güce ulaşmış; 16. yüzyılda Kanuni Sultan Süleyman döneminde en geniş sınırlarına kavuşmuştur. Birinci Dünya Savaşı'nın ardından 1922'de son bulan imparatorluk yaklaşık 600 yıl hüküm sürmüştür."}
        ]},
        {"messages": [
            {"role": "user", "content": "İngilizce öğrenmek için ne yapmalıyım?"},
            {"role": "assistant", "content": "İngilizce öğrenmek için en etkili yöntemler şunlardır: Her gün düzenli pratik yapın, tutarlılık çok önemlidir. Dinleme becerinizi geliştirmek için İngilizce podcast, dizi ve film izleyin. Kelime haznenizi genişletmek için her gün yeni kelimeler öğrenin ve bunları cümle içinde kullanın. Duolingo, BBC Learning English gibi uygulamalar ve siteler ücretsiz olarak kullanılabilir. Mümkünse anadili İngilizce olan biriyle ya da İngilizce öğrenen biriyle pratik konuşmalar yapın. Okuma alışkanlığı edinin; önce basit metinlerle başlayıp zamanla daha karmaşık metinlere geçin."}
        ]},
        {"messages": [
            {"role": "user", "content": "Deprem sırasında ne yapmalıyım?"},
            {"role": "assistant", "content": "Deprem sırasında yapmanız gerekenler: ÇÖK-KAPAN-TUTUN kuralını uygulayın; yere çökün, başınızı ve boynunuzu koruyun, sağlam bir nesneye tutunun. Masa altına veya iç duvara yakın bir yere sığının, pencere ve dış duvarlardan uzak durun. Asansörü kesinlikle kullanmayın. Deprem durduğunda binayı hızlıca terk edin ve açık alanlara çıkın. Elektrik ve gaz vanalarını kapatın. Deprem çantanızı (su, ilaç, belgeler, el feneri) önceden hazır bulundurun."}
        ]},
        {"messages": [
            {"role": "user", "content": "En güzel Türk şairleri kimlerdir?"},
            {"role": "assistant", "content": "Türk edebiyatının önemli şairleri arasında Yunus Emre öne çıkar; 13. yüzyıl halk ozanı olup sevgi ve insanlık temalı şiirleriyle tanınır. Fuzuli, Azerbaycan kökenli 16. yüzyıl şairidir ve aşk şiirleriyle ünlüdür. Namık Kemal, Tanzimat döneminin önemli şair ve yazarıdır. Tevfik Fikret, Servet-i Fünun akımının öncüsüdür. Ahmet Haşim, sembolist şiiriyle tanınan önemli bir isimdir. Yakup Kadri Karaosmanoğlu, Nazım Hikmet ise modern Türk şiirinin önemli temsilcilerindendir; Nazım Hikmet özellikle toplumcu ve yenilikçi şiirleriyle dünya genelinde tanınmaktadır."}
        ]},
        {"messages": [
            {"role": "user", "content": "Uyku düzenini nasıl düzeltebilirim?"},
            {"role": "assistant", "content": "Uyku düzenini düzeltmek için şu önerileri uygulayabilirsiniz: Her gün aynı saatte yatıp kalkın, hafta sonları da dahil olmak üzere bu düzeni koruyun. Yatak odanızı serin, karanlık ve sessiz tutun. Yatmadan 1-2 saat önce telefon, bilgisayar gibi ekranlardan uzak durun; mavi ışık melatonin üretimini baskılar. Kafein ve alkolü özellikle akşam saatlerinde tüketmekten kaçının. Düzenli egzersiz yapın, ancak yatmadan hemen önce yoğun egzersizden kaçının. Yatmadan önce kitap okumak veya meditasyon yapmak zihni sakinleştirir."}
        ]},
        {"messages": [
            {"role": "user", "content": "Çevre kirliliğini azaltmak için neler yapabiliriz?"},
            {"role": "assistant", "content": "Çevre kirliliğini azaltmak için bireysel düzeyde yapabileceklerimiz: Geri dönüşüm alışkanlığı edinin; kağıt, plastik, cam ve metali ayrıştırın. Plastik kullanımını azaltın; bez çanta, tekrar kullanılabilir su şişesi tercih edin. Toplu taşıma veya bisiklet kullanımını artırın. Enerji tasarrufu yapın; gereksiz ışıkları söndürün, enerji tasarruflu cihazlar kullanın. Gıda israfını önleyin; fazla satın almayın, artıkları değerlendirin. Ağaç dikme etkinliklerine katılın. Çevre dostu ürünleri tercih edin ve bilinçli tüketici olun."}
        ]},
    ]


def format_conversation(messages, tokenizer):
    text = ""
    for msg in messages:
        role    = msg.get("role", "")
        content = msg.get("content", "").strip()
        if role == "system":
            text += f"<|system|>{content}<|sep|>"
        elif role == "user":
            text += f"<|user|>{content}<|sep|>"
        elif role == "assistant":
            text += f"<|assistant|>{content}<|eos|>"
    encoded = tokenizer.encode(text)
    return encoded.ids


class TurkishChatDataset(Dataset):

    def __init__(self, data_path, tokenizer_path, block_size,
                 split="train", train_ratio=0.95):
        self.block_size = block_size
        self.tokenizer  = Tokenizer.from_file(
            os.path.join(tokenizer_path, "tokenizer.json")
        )

        cache_file = data_path.replace(".json", f"_{split}_tokens.npy")

        if os.path.exists(cache_file):
            print(f"✅ Cache bulundu: {cache_file}")
            self.tokens = np.load(cache_file, allow_pickle=False)
        else:
            self._build_cache(data_path, cache_file, split, train_ratio)

        print(f"📊 {split} seti: {len(self.tokens):,} token")

    def _build_cache(self, data_path, cache_file, split, train_ratio):
        print(f"🔨 Token cache oluşturuluyor ({split})...")
        with open(data_path, encoding="utf-8") as f:
            conversations = json.load(f)

        n         = len(conversations)
        split_idx = int(n * train_ratio)
        if split == "train":
            conversations = conversations[:split_idx]
        else:
            conversations = conversations[split_idx:]

        all_tokens = []
        for conv in tqdm(conversations, desc=f"Tokenize ({split})"):
            ids = format_conversation(conv["messages"], self.tokenizer)
            all_tokens.extend(ids)

        self.tokens = np.array(all_tokens, dtype=np.int32)
        np.save(cache_file, self.tokens)
        print(f"  ✅ Cache kaydedildi: {cache_file} "
              f"({len(self.tokens):,} token)")

    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)

    def __getitem__(self, idx):
        chunk = self.tokens[idx: idx + self.block_size + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:],  dtype=torch.long)
        return x, y


def prepare_data(save_path="./data/conversations.json"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if os.path.exists(save_path):
        with open(save_path, encoding="utf-8") as f:
            existing = json.load(f)
        print(f"✅ Mevcut veri: {len(existing):,} sohbet ({save_path})")
        print("   Yeniden indirmek için dosyayı silin.")
        return

    conversations = load_turkish_chat_data()

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(conversations, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Veri kaydedildi: {save_path}")
    print(f"   Toplam: {len(conversations):,} sohbet")


if __name__ == "__main__":
    prepare_data()