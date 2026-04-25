# chat.py
"""
Eğitilmiş Türkçe GPT ile terminal sohbet arayüzü.
"""

import torch
from tokenizers import Tokenizer
import os
from model import TurkishGPT


class TurkishChatBot:
    def __init__(self, model_dir: str = "./checkpoints/best",
                 tokenizer_dir: str = "./turkish_tokenizer"):
        
        print("🤖 TürkGPT yükleniyor...")
        self.model = TurkishGPT.from_pretrained(model_dir)
        self.model.eval()

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        
        self.model = self.model.to(self.device)

        self.tokenizer = Tokenizer.from_file(
            os.path.join(tokenizer_dir, "tokenizer.json")
        )

        # Özel token ID'leri
        self.user_token    = "<|user|>"
        self.asst_token    = "<|assistant|>"
        self.eos_token     = "<|eos|>"
        self.sep_token     = "<|sep|>"
        self.eos_id = self.tokenizer.token_to_id(self.eos_token)

        self.conversation_history = []
        print("✅ Hazır! ('çıkış' yazarak çıkabilirsiniz)\n")

    def encode_history(self):
        """Sohbet geçmişini token ID'lerine çevir."""
        text = ""
        for msg in self.conversation_history:
            if msg["role"] == "user":
                text += f"<|user|>{msg['content']}<|sep|>"
            else:
                text += f"<|assistant|>{msg['content']}<|eos|>"
        # Modelin devam etmesi için assistant başlangıcını ekle
        text += "<|assistant|>"
        return self.tokenizer.encode(text).ids

    @torch.no_grad()
    def chat(self, user_input: str, max_new_tokens: int = 256,
             temperature: float = 0.8, top_k: int = 50, top_p: float = 0.9):
        
        self.conversation_history.append({
            "role": "user", "content": user_input
        })

        # Context window'a sığdır (son N token)
        max_ctx = self.model.config.n_positions - max_new_tokens
        while True:
            ids = self.encode_history()
            if len(ids) <= max_ctx or len(self.conversation_history) <= 2:
                break
            # En eski mesajı çıkar
            self.conversation_history.pop(0)

        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)

        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=self.eos_id,
        )

        # Sadece yeni üretilen kısmı decode et
        new_ids = output_ids[0][len(ids):].tolist()
        
        # EOS temizle
        if self.eos_id in new_ids:
            new_ids = new_ids[:new_ids.index(self.eos_id)]

        response = self.tokenizer.decode(new_ids)
        
        # Özel token kalıntılarını temizle
        for tok in ["<|user|>", "<|assistant|>", "<|eos|>", "<|sep|>", "<|bos|>"]:
            response = response.replace(tok, "")
        response = response.strip()

        self.conversation_history.append({
            "role": "assistant", "content": response
        })

        return response

    def reset(self):
        self.conversation_history = []
        print("🔄 Sohbet geçmişi temizlendi.\n")


def main():
    bot = TurkishChatBot()

    print("=" * 50)
    print("🇹🇷 TürkGPT Sohbet Arayüzü")
    print("=" * 50)
    print("Komutlar: 'çıkış' → kapat | 'sıfırla' → geçmişi temizle")
    print("=" * 50 + "\n")

    while True:
        try:
            user_input = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGüle güle!")
            break

        if not user_input:
            continue
        if user_input.lower() in ["çıkış", "exit", "quit"]:
            print("Güle güle!")
            break
        if user_input.lower() in ["sıfırla", "reset"]:
            bot.reset()
            continue

        response = bot.chat(user_input)
        print(f"\nTürkGPT: {response}\n")


if __name__ == "__main__":
    main()