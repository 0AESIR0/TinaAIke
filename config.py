# config.py
from dataclasses import dataclass

@dataclass
class GPTConfig:
    # Model mimarisi
    vocab_size: int = 32000
    n_positions: int = 512
    n_embd: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_inner: int = 2048
    dropout: float = 0.1
    bias: bool = True

    # RTX 3050 (4GB VRAM) için optimize edilmiş
    batch_size: int = 8           # 16'dan 8'e düşür (VRAM için)
    grad_accum_steps: int = 8     # Efektif batch = 64 korunuyor
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_iters: int = 50000
    warmup_iters: int = 1000
    lr_decay_iters: int = 50000
    min_lr: float = 3e-5
    grad_clip: float = 1.0

    block_size: int = 512
    train_split: float = 0.95

    save_dir: str = "./checkpoints"
    save_interval: int = 500
    eval_interval: int = 250
    eval_iters: int = 30
    log_interval: int = 25

    tokenizer_path: str = "./turkish_tokenizer"
    tokenizer_vocab_size: int = 32000