"""
Phase 5: 独立测试集唯一一次最终评估脚本
严格遵循“只依据验证集选模型，选定后在 test.bin 上评测一次”的原则。
使用 float32 确定性遍历整个 test.bin，计算按有效 token 平均的交叉熵 (自然对数 ln) 与 Perplexity。
"""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CharGPT, GPTConfig
from train import evaluate_full_split


def main() -> None:
    ckpt_path = Path("checkpoints/exp02_drop02_best.pt")
    assert ckpt_path.exists(), f"找不到最佳权重文件: {ckpt_path}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_cfg = GPTConfig(**ckpt["model_config"])
    model = CharGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_data = np.memmap("data/test.bin", dtype=np.uint16, mode="r")

    t0 = time.perf_counter()
    # 最终测试采用 float32 精确评测，保证跨设备数值可复现
    test_loss, test_ppl, valid_tokens = evaluate_full_split(
        model=model,
        data=test_data,
        block_size=model_cfg.block_size,
        batch_size=64,
        device=device,
        amp_ctx=nullcontext(),
    )
    elapsed = time.perf_counter() - t0

    result = {
        "selected_exp_id": ckpt["exp_id"],
        "selected_checkpoint": str(ckpt_path),
        "selected_step": ckpt["step"],
        "val_loss_at_selection": round(float(ckpt["best_val_loss"]), 6),
        "val_ppl_at_selection": round(float(ckpt["best_val_ppl"]), 4),
        "test_total_chars": int(len(test_data)),
        "test_valid_tokens": int(valid_tokens),
        "test_loss_nats": round(float(test_loss), 6),
        "test_perplexity": round(float(test_ppl), 4),
        "log_base": "natural logarithm (e)",
        "eval_dtype": "float32",
        "eval_protocol": "连续不重叠分块遍历全部 test.bin（含尾部余块），按有效预测 token 总数加权平均",
        "eval_time_sec": round(elapsed, 3),
        "device": device,
        "comparability_note": "Perplexity 依赖字符级词表 (V=66) 与上下文窗口 (block_size=256)，不可与其他词表/分词或上下文协议直接横向比较。",
    }

    out_path = Path("logs/final_test_result.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 65)
    print("Phase 5 独立测试集最终评估完成！")
    print(f"  所选模型: {ckpt['exp_id']} (Step {ckpt['step']})")
    print(f"  验证集 Best Val Loss: {ckpt['best_val_loss']:.4f} | Val PPL: {ckpt['best_val_ppl']:.2f}")
    print(f"  测试集有效 Token 数 : {valid_tokens:,} (共 {len(test_data):,} 字符)")
    print(f"  最终 Test Loss (ln) : {test_loss:.4f}")
    print(f"  最终 Test Perplexity: {test_ppl:.2f}")
    print(f"  评测耗时: {elapsed:.2f}s | 结果已保存至: {out_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()