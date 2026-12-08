"""
Phase 5: 固定种子多维度文本生成脚本
生成 4 组可读样例并保存至 samples/，用于报告中的定性评估与失败模式分析：
  1. 无条件自由生成 (3 个不同固定种子)
  2. 给定经典角色前缀续写
  3. 温度参数消融 (temp = 0.4 / 0.8 / 1.3，观察复读 vs 均衡 vs 崩坏)
  4. 基线 exp01 与最佳模型 exp02 同种子同前缀定性对比
"""

import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CharGPT, GPTConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(ckpt_path: Path, device: str) -> tuple[CharGPT, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = GPTConfig(**ckpt["model_config"])
    model = CharGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_generation(
    model: CharGPT,
    stoi: dict,
    itos: list[str],
    unk_id: int,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k,
    seed: int,
    device: str,
) -> tuple[str, float]:
    set_seed(seed)
    ids = [stoi.get(ch, unk_id) for ch in prompt]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    out_idx = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    elapsed = time.perf_counter() - t0

    text = "".join(itos[i] for i in out_idx[0].tolist())
    return text, elapsed


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.loads(Path("checkpoints/vocab.json").read_text(encoding="utf-8"))
    stoi, itos, unk_id = vocab["stoi"], vocab["itos"], vocab["unk_id"]

    best_path = Path("checkpoints/exp02_drop02_best.pt")
    base_path = Path("checkpoints/exp01_base_drop0_best.pt")
    best_model, best_ckpt = load_model(best_path, device)
    base_model, base_ckpt = load_model(base_path, device)

    samples_dir = Path("samples")
    samples_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    # ------------------------------------------------------------
    # 组 1：无条件自由生成（3 个不同种子）
    # ------------------------------------------------------------
    lines = ["=== 组 1：无条件自由生成 (exp02_drop02_best, temp=0.8, top_k=40) ===\n"]
    for seed in (101, 102, 103):
        text, dt = run_generation(best_model, stoi, itos, unk_id, "\n", 500, 0.8, 40, seed, device)
        header = f"\n--- [Sample seed={seed} | prompt='\\n' | max_new_tokens=500 | temp=0.8 | top_k=40 | time={dt:.2f}s] ---\n"
        lines.append(header + text + "\n")
        summary.append({"group": "unconditional", "model": best_ckpt["exp_id"], "seed": seed, "prompt": "\n", "temp": 0.8, "top_k": 40, "time_sec": round(dt, 3)})
    (samples_dir / "01_unconditional_seeds.txt").write_text("".join(lines), encoding="utf-8")

    # ------------------------------------------------------------
    # 组 2：给定剧本角色前缀续写
    # ------------------------------------------------------------
    lines = ["=== 组 2：给定角色前缀续写 (exp02_drop02_best, temp=0.8, top_k=40, seed=2026) ===\n"]
    for prompt in ("ROMEO:\n", "KING RICHARD:\n"):
        text, dt = run_generation(best_model, stoi, itos, unk_id, prompt, 500, 0.8, 40, 2026, device)
        header = f"\n--- [Prompt={repr(prompt)} | seed=2026 | max_new_tokens=500 | temp=0.8 | top_k=40 | time={dt:.2f}s] ---\n"
        lines.append(header + text + "\n")
        summary.append({"group": "prompt_continuation", "model": best_ckpt["exp_id"], "seed": 2026, "prompt": prompt, "temp": 0.8, "top_k": 40, "time_sec": round(dt, 3)})
    (samples_dir / "02_prompt_continuation.txt").write_text("".join(lines), encoding="utf-8")

    # ------------------------------------------------------------
    # 组 3：温度参数对照（纯测 temperature，top_k=None）
    # ------------------------------------------------------------
    lines = ["=== 组 3：采样温度对照 (exp02_drop02_best, prompt='First Citizen:\\n', seed=42, top_k=None) ===\n"]
    for temp in (0.4, 0.8, 1.3):
        text, dt = run_generation(best_model, stoi, itos, unk_id, "First Citizen:\n", 450, temp, None, 42, device)
        header = f"\n--- [temperature={temp} | top_k=None | seed=42 | max_new_tokens=450 | time={dt:.2f}s] ---\n"
        lines.append(header + text + "\n")
        summary.append({"group": "temperature_ablation", "model": best_ckpt["exp_id"], "seed": 42, "prompt": "First Citizen:\n", "temp": temp, "top_k": None, "time_sec": round(dt, 3)})
    (samples_dir / "03_temperature_ablation.txt").write_text("".join(lines), encoding="utf-8")

    # ------------------------------------------------------------
    # 组 4：基线 exp01 vs 最佳 exp02 同种子定性对比
    # ------------------------------------------------------------
    lines = ["=== 组 4：基线 exp01 vs 最佳 exp02 定性对比 (prompt='ROMEO:\\n', seed=42, temp=0.8, top_k=40) ===\n"]
    for name, mdl in ((base_ckpt["exp_id"], base_model), (best_ckpt["exp_id"], best_model)):
        text, dt = run_generation(mdl, stoi, itos, unk_id, "ROMEO:\n", 400, 0.8, 40, 42, device)
        header = f"\n--- [Model={name} | prompt='ROMEO:\\n' | seed=42 | temp=0.8 | top_k=40 | time={dt:.2f}s] ---\n"
        lines.append(header + text + "\n")
        summary.append({"group": "model_comparison", "model": name, "seed": 42, "prompt": "ROMEO:\n", "temp": 0.8, "top_k": 40, "time_sec": round(dt, 3)})
    (samples_dir / "04_model_comparison.txt").write_text("".join(lines), encoding="utf-8")

    (samples_dir / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 65)
    print("Phase 5 文本生成完成！已保存 4 组样例至 samples/ 目录。")
    print("下面预览组 2 (ROMEO 续写) 片段：")
    print("=" * 65)
    preview = (samples_dir / "02_prompt_continuation.txt").read_text(encoding="utf-8")
    print(preview[:750])


if __name__ == "__main__":
    main()