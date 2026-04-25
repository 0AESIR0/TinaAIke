# train.py
import os
import math
import time
import json
import argparse
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import GPTConfig
from model import TurkishGPT
from dataset import TurkishChatDataset, prepare_data


def get_lr(config: GPTConfig, it: int) -> float:
    if it < config.warmup_iters:
        return config.learning_rate * it / max(1, config.warmup_iters)
    if it > config.lr_decay_iters:
        return config.min_lr
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def estimate_loss(model, val_loader, config, device):
    model.eval()
    losses = []
    val_iter = iter(val_loader)
    for i in range(config.eval_iters):
        try:
            x, y = next(val_iter)
        except StopIteration:
            break
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float('inf')


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=int(os.environ.get('LOCAL_RANK', 0)))
    args = parser.parse_args()

    # Distributed setup (works with `torchrun --nproc_per_node=... train.py`)
    distributed = False
    if 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1:
        distributed = True
        dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo', init_method='env://')
    local_rank = args.local_rank

    config = GPTConfig()

    # Basit otomatik optimizasyon: eğer multi-GPU (ör. 2xT4) çalışıyorsan
    # daha büyük `batch_size` ve daha küçük `grad_accum_steps` ile throughput artar.
    # world_size burada bilinmiyor henüz; ama env'den alabiliriz.
    world_size_env = int(os.environ.get('WORLD_SIZE', '1'))
    if world_size_env > 1:
        # conservative defaults for 2x T4: per-GPU batch 16, accum 4
        if config.batch_size < 16:
            config.batch_size = 16
        if config.grad_accum_steps > 4:
            config.grad_accum_steps = 4
        # daha fazla iş parçacığı veri yükleme için
        suggested_num_workers = 4
    else:
        suggested_num_workers = 0

    # ── Device ──────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cuda")
        # RTX 3050 için tf32 aç (Ampere ve üzeri)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if not distributed or dist.get_rank() == 0:
            print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Basit bir CUDA testi: bazı environment'larda PyTorch ile GPU uyumsuz olabilir
        # (ör. P100 ile prebuilt wheel uyumsuzluğu). Hata alırsak CPU'ya düş.
        try:
            torch.zeros(1, device=device)
        except Exception as e:
            if not distributed or dist.get_rank() == 0:
                print("⚠️ CUDA test failed, falling back to CPU:", e)
            device = torch.device("cpu")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("💻 CPU modu")

    torch.manual_seed(42)

    # ── Veri ────────────────────────────────────────────────────────────────
    data_path = "./data/conversations.json"
    prepare_data(data_path)

    train_dataset = TurkishChatDataset(
        data_path, config.tokenizer_path, config.block_size, split="train"
    )
    val_dataset = TurkishChatDataset(
        data_path, config.tokenizer_path, config.block_size, split="val"
    )

    num_workers = suggested_num_workers if distributed else 0
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
        train_loader = DataLoader(
            train_dataset, batch_size=config.batch_size,
            sampler=train_sampler, num_workers=num_workers,
            pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config.batch_size,
            sampler=val_sampler, num_workers=num_workers, drop_last=True
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=config.batch_size,
            shuffle=True, num_workers=0,   # Windows'ta 0 daha stabil
            pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config.batch_size,
            shuffle=False, num_workers=0, drop_last=True
        )

    # ── Model ────────────────────────────────────────────────────────────────
    checkpoint_dir = os.path.join(config.save_dir, "latest")
    train_state_path = os.path.join(checkpoint_dir, "train_state.json")

    if not distributed or dist.get_rank() == 0:
        ckpt_exists = os.path.exists(os.path.join(checkpoint_dir, "model.safetensors"))
    else:
        ckpt_exists = False

    if ckpt_exists:
        print(f"♻️  Checkpoint bulundu, devam ediliyor...")
        model = TurkishGPT.from_pretrained(checkpoint_dir)
        with open(train_state_path) as f:
            train_state = json.load(f)
        start_iter    = train_state["iter"]
        best_val_loss = train_state["best_val_loss"]
        print(f"   → iter {start_iter} | best_val_loss {best_val_loss:.4f}")
    else:
        if not distributed or dist.get_rank() == 0:
            print("🆕 Yeni model oluşturuluyor...")
        model = TurkishGPT(config)
        start_iter    = 0
        best_val_loss = float('inf')

    model = model.to(device)
    if distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    # Model boyutunu doğrula
    n_params = sum(p.numel() for p in model.parameters())
    if not distributed or dist.get_rank() == 0:
        print(f"📊 Parametre: {n_params/1e6:.1f}M")

    # ── Optimizer ────────────────────────────────────────────────────────────
    decay_params   = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() < 2]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,   "weight_decay": config.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate, betas=(0.9, 0.95), eps=1e-8,
        fused=True  # CUDA fused optimizer — daha hızlı
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))
    world_size = dist.get_world_size() if distributed else 1
    if not distributed or dist.get_rank() == 0:
        print(f"\n{'='*60}")
        print(f"🇹🇷 TürkGPT Eğitimi — {'Distributed' if distributed else 'Single GPU'}")
        print(f"{'='*60}")
        print(f"  Batch: {config.batch_size} × {config.grad_accum_steps} = "
              f"{config.batch_size * config.grad_accum_steps} efektif")
        print(f"  Train token: {len(train_dataset.tokens):,}")
        print(f"  Max iter:    {config.max_iters:,}")
        print(f"  LR:          {config.learning_rate}")
        print(f"{'='*60}\n")

    # ── Eğitim Döngüsü ───────────────────────────────────────────────────────
    model.train()
    train_iter   = iter(train_loader)
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    t0           = time.perf_counter()

    for iteration in range(start_iter, config.max_iters):

        # LR
        lr = get_lr(config, iteration)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # ── Gradient accumulation ─────────────────────────────────────────
        loss_accum = 0.0
        for micro_step in range(config.grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                _, loss = model(x, y)
                loss = loss / config.grad_accum_steps

            loss_accum += loss.item()
            scaler.scale(loss).backward()

        # ── Gradient clip + step ──────────────────────────────────────────
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.grad_clip
        )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        running_loss += loss_accum

        # ── Log ───────────────────────────────────────────────────────────
        if iteration % config.log_interval == 0:
            t1  = time.perf_counter()
            dt  = t1 - t0
            t0  = t1
            avg = running_loss / max(1, config.log_interval)
            running_loss = 0.0

            tokens_per_sec = (
                config.log_interval *
                config.batch_size *
                config.grad_accum_steps *
                config.block_size / max(dt, 1e-6)
            )
            # if distributed, multiply by world size to show global throughput
            if distributed:
                tokens_per_sec = tokens_per_sec * dist.get_world_size()
            # VRAM kullanımı
            vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0

            if not distributed or dist.get_rank() == 0:
                print(
                    f"iter {iteration:6d} | loss {avg:.4f} | "
                    f"lr {lr:.2e} | norm {grad_norm:.2f} | "
                    f"{tokens_per_sec/1000:.0f}k tok/s | "
                    f"vram {vram_gb:.2f}GB"
                )

        # ── Validation ────────────────────────────────────────────────────
        if iteration % config.eval_interval == 0 and iteration > 0:
            # run eval only on main process to avoid duplicate work
            if not distributed or dist.get_rank() == 0:
                val_loss = estimate_loss(model, val_loader, config, device)
                print(f"\n  📊 Val loss: {val_loss:.4f}   "
                      f"(perplexity: {math.exp(min(val_loss, 20)):.1f})\n")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_dir = os.path.join(config.save_dir, "best")
                    model_to_save = model.module if hasattr(model, 'module') else model
                    model_to_save.save_pretrained(best_dir)
                    print(f"  ⭐ Yeni best model! loss={val_loss:.4f}\n")

        # ── Checkpoint ────────────────────────────────────────────────────
        if iteration % config.save_interval == 0 and iteration > 0:
            if not distributed or dist.get_rank() == 0:
                latest_dir = os.path.join(config.save_dir, "latest")
                model_to_save = model.module if hasattr(model, 'module') else model
                model_to_save.save_pretrained(latest_dir)
                with open(os.path.join(latest_dir, "train_state.json"), "w") as f:
                    json.dump({
                        "iter": iteration,
                        "best_val_loss": best_val_loss,
                        "lr": lr,
                    }, f)
                print(f"  💾 Checkpoint: iter {iteration}")

    # ── Bitti ────────────────────────────────────────────────────────────────
    if not distributed or dist.get_rank() == 0:
        print("\n🎉 Eğitim tamamlandı!")
        final_dir = os.path.join(config.save_dir, "final")
        model_to_save = model.module if hasattr(model, 'module') else model
        model_to_save.save_pretrained(final_dir)
        print(f"✅ Final model: {final_dir}/model.safetensors")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
