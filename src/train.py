"""
Phase 3 & 4: 字符级 GPT 完整训练脚本
功能：
  1. 读取 JSON 配置文件，固定全部随机种子；
  2. 支持混合精度 (L4/A100 自动 bfloat16, T4 自动 float16 + GradScaler)；
  3. 线性 Warmup + Cosine 学习率衰减 + 梯度裁剪；
  4. 每 eval_interval 步在完整 val.bin 上做确定性全量验证（零抽样噪声），并保存最佳 checkpoint；
  5. 自动导出原始 step 日志、定期 eval 日志及训练环境/成本汇总 JSON。
"""

import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CharGPT, GPTConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, lr: float, min_lr: float, warmup_iters: int, max_iters: int) -> float:
    """线性 Warmup + Cosine Decay 学习率调度。"""
    if step < warmup_iters:
        return lr * (step + 1) / max(warmup_iters, 1)
    if step >= max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(max_iters - warmup_iters, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


def sample_batch(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: str,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在指定分区内部随机抽取一个 Batch（右移一位构造 target，绝不跨分区）。"""
    max_start = len(data) - block_size - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def evaluate_full_split(
    model: CharGPT,
    data: np.memmap,
    block_size: int,
    batch_size: int,
    device: str,
    amp_ctx,
) -> tuple[float, float, int]:
    """
    确定性遍历整个验证/测试分区（连续不重叠分块 + 保留尾部余块），
    返回 (按有效 token 加权平均的交叉熵 loss [自然对数], perplexity, 有效 token 总数)。
    """
    model.eval()
    total_len = len(data)
    n_full_blocks = (total_len - 1) // block_size
    total_nll = 0.0
    total_tokens = 0

    # 1. 批量评估所有长度为 block_size 的完整块
    for b_start in range(0, n_full_blocks, batch_size):
        b_end = min(b_start + batch_size, n_full_blocks)
        xs, ys = [], []
        for idx in range(b_start, b_end):
            pos = idx * block_size
            xs.append(torch.from_numpy(data[pos : pos + block_size].astype(np.int64)))
            ys.append(torch.from_numpy(data[pos + 1 : pos + 1 + block_size].astype(np.int64)))
        x = torch.stack(xs).to(device, non_blocking=True)
        y = torch.stack(ys).to(device, non_blocking=True)
        with amp_ctx:
            logits, _ = model(x)
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
        total_nll += nll.item()
        total_tokens += y.numel()

    # 2. 评估最后不足 block_size 的尾部余块（确保 100% 覆盖）
    rem_start = n_full_blocks * block_size
    if rem_start < total_len - 1:
        x = torch.from_numpy(data[rem_start : total_len - 1].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(data[rem_start + 1 : total_len].astype(np.int64)).unsqueeze(0).to(device)
        with amp_ctx:
            logits, _ = model(x)
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
        total_nll += nll.item()
        total_tokens += y.numel()

    mean_loss = total_nll / total_tokens
    ppl = math.exp(mean_loss)
    model.train()
    return mean_loss, ppl, total_tokens


@torch.no_grad()
def evaluate_train_subset(
    model: CharGPT,
    train_data: np.memmap,
    block_size: int,
    batch_size: int,
    num_batches: int,
    device: str,
    amp_ctx,
) -> tuple[float, float]:
    """用固定种子的子集抽样估算平滑的评估期 train_loss（不影响主训练随机流）。"""
    model.eval()
    eval_rng = np.random.default_rng(12345)
    losses = []
    for _ in range(num_batches):
        x, y = sample_batch(train_data, batch_size, block_size, device, eval_rng)
        with amp_ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    mean_loss = float(np.mean(losses))
    ppl = math.exp(mean_loss)
    model.train()
    return mean_loss, ppl


def main() -> None:
    parser = argparse.ArgumentParser(description="训练字符级 GPT 模型")
    parser.add_argument("--config", type=str, required=True, help="JSON 配置文件路径")
    parser.add_argument("--seed", type=int, default=None, help="可选：覆盖配置文件中的随机种子")
    parser.add_argument("--exp_id", type=str, default=None, help="可选：覆盖实验编号")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.exp_id is not None:
        cfg["exp_id"] = args.exp_id

    exp_id = cfg["exp_id"]
    set_seed(cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            amp_dtype_name = "bfloat16"
        else:
            amp_dtype = torch.float16
            amp_dtype_name = "float16"
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        use_scaler = amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        gpu_name = "CPU"
        amp_dtype_name = "float32"
        amp_ctx = nullcontext()
        scaler = None

    print("=" * 65)
    print(f"启动实验: {exp_id} | 配置文件: {cfg_path}")
    print(f"设备: {device} ({gpu_name}) | 精度: {amp_dtype_name} | PyTorch: {torch.__version__}")
    print(f"说明: {cfg.get('description', '')}")
    print("=" * 65)

    # 加载 Phase 1 生成的物理隔离二进制数据
    train_data = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/val.bin", dtype=np.uint16, mode="r")

    # 初始化模型与优化器
    model_cfg = GPTConfig(
        vocab_size=cfg["vocab_size"],
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg["dropout"],
    )
    model = CharGPT(model_cfg).to(device)
    param_stats = model.count_parameters()
    optimizer = model.configure_optimizers(
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    print(f"参数统计: total={param_stats['total_params']:,}, trainable={param_stats['trainable_params']:,}")

    # 准备输出目录与 CSV 日志文件
    logs_dir = Path("logs")
    ckpt_dir = Path("checkpoints")
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    eval_csv_path = logs_dir / f"{exp_id}_eval.csv"
    step_csv_path = logs_dir / f"{exp_id}_step.csv"
    best_ckpt_path = ckpt_dir / f"{exp_id}_best.pt"
    summary_path = logs_dir / f"{exp_id}_summary.json"

    eval_file = open(eval_csv_path, "w", newline="", encoding="utf-8")
    step_file = open(step_csv_path, "w", newline="", encoding="utf-8")
    eval_writer = csv.writer(eval_file)
    step_writer = csv.writer(step_file)

    eval_writer.writerow(
        ["exp_id", "step", "tokens_seen", "train_loss", "val_loss", "train_ppl", "val_ppl", "lr", "elapsed_sec"]
    )
    step_writer.writerow(["exp_id", "step", "tokens_seen", "raw_train_loss", "lr", "elapsed_sec"])

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_rng = np.random.default_rng(cfg["seed"])
    tokens_per_step = cfg["batch_size"] * cfg["block_size"]
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    best_step = -1
    last_train_loss = float("inf")
    last_val_loss = float("inf")

    t0 = time.perf_counter()

    # Step 0 初始基线评估（记录训练前状态）
    tr_loss0, tr_ppl0 = evaluate_train_subset(
        model, train_data, cfg["block_size"], cfg["batch_size"], cfg["eval_train_batches"], device, amp_ctx
    )
    va_loss0, va_ppl0, val_tokens = evaluate_full_split(
        model, val_data, cfg["block_size"], cfg["batch_size"], device, amp_ctx
    )
    elapsed0 = time.perf_counter() - t0
    eval_writer.writerow([exp_id, 0, 0, f"{tr_loss0:.6f}", f"{va_loss0:.6f}", f"{tr_ppl0:.4f}", f"{va_ppl0:.4f}", "0.0", f"{elapsed0:.2f}"])
    eval_file.flush()
    print(f"Step    0 | Train Loss: {tr_loss0:.4f} (PPL {tr_ppl0:6.2f}) | Val Loss: {va_loss0:.4f} (PPL {va_ppl0:6.2f}) | ValTokens={val_tokens:,}")

    # 正式训练主循环
    model.train()
    for step in range(1, cfg["max_iters"] + 1):
        lr = get_lr(step - 1, cfg["learning_rate"], cfg["min_lr"], cfg["warmup_iters"], cfg["max_iters"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = sample_batch(train_data, cfg["batch_size"], cfg["block_size"], device, train_rng)
        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            _, loss = model(x, y)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

        tokens_seen = step * tokens_per_step
        elapsed = time.perf_counter() - t0

        # 记录原始 step 训练 loss（供后续画图保留原始波动值）
        if step % cfg["step_log_interval"] == 0 or step == 1:
            step_writer.writerow([exp_id, step, tokens_seen, f"{loss.item():.6f}", f"{lr:.6e}", f"{elapsed:.2f}"])

        # 定期做全量确定性验证并更新最佳 Checkpoint
        if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"]:
            tr_loss, tr_ppl = evaluate_train_subset(
                model, train_data, cfg["block_size"], cfg["batch_size"], cfg["eval_train_batches"], device, amp_ctx
            )
            va_loss, va_ppl, _ = evaluate_full_split(
                model, val_data, cfg["block_size"], cfg["batch_size"], device, amp_ctx
            )
            elapsed = time.perf_counter() - t0
            last_train_loss, last_val_loss = tr_loss, va_loss

            eval_writer.writerow(
                [exp_id, step, tokens_seen, f"{tr_loss:.6f}", f"{va_loss:.6f}", f"{tr_ppl:.4f}", f"{va_ppl:.4f}", f"{lr:.6e}", f"{elapsed:.2f}"]
            )
            eval_file.flush()
            step_file.flush()

            tag = ""
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_val_ppl = va_ppl
                best_step = step
                torch.save(
                    {
                        "exp_id": exp_id,
                        "step": step,
                        "best_val_loss": best_val_loss,
                        "best_val_ppl": best_val_ppl,
                        "model_config": model_cfg.__dict__,
                        "train_config": cfg,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
                tag = "  <-- [已保存最佳权重]"

            print(
                f"Step {step:4d} | lr={lr:.2e} | Train: {tr_loss:.4f} (PPL {tr_ppl:6.2f}) | "
                f"Val: {va_loss:.4f} (PPL {va_ppl:6.2f}) | {elapsed:6.1f}s{tag}"
            )

    eval_file.close()
    step_file.close()

    total_time = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0

    summary = {
        "exp_id": exp_id,
        "config_path": str(cfg_path),
        "description": cfg.get("description", ""),
        "seed": cfg["seed"],
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_ppl": round(best_val_ppl, 4),
        "final_train_loss": round(last_train_loss, 6),
        "final_val_loss": round(last_val_loss, 6),
        "total_steps": cfg["max_iters"],
        "tokens_seen": cfg["max_iters"] * tokens_per_step,
        "val_tokens_evaluated": val_tokens,
        "total_time_sec": round(total_time, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "device": device,
        "gpu_name": gpu_name,
        "amp_dtype": amp_dtype_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        **param_stats,
        "best_checkpoint": str(best_ckpt_path),
        "eval_log": str(eval_csv_path),
        "step_log": str(step_csv_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 65)
    print(f"实验 {exp_id} 训练完成！")
    print(f"  最佳验证 Step: {best_step} | Best Val Loss: {best_val_loss:.4f} | Best Val PPL: {best_val_ppl:.2f}")
    print(f"  总耗时: {total_time:.1f}s | 显存峰值: {peak_vram_mb:.1f} MB")
    print(f"  已保存日志与汇总至: logs/{exp_id}_*.csv / .json")
    print("=" * 65)


if __name__ == "__main__":
    main()