"""
Phase 2 开训前 4 项主动自检脚本：
  1. 逐层张量形状追踪与参数量清单（可直接用于报告第 2 节表格）
  2. 随机初始化 Loss 检查（理论值应接近 ln(vocab_size)）
  3. 因果掩码防未来信息泄漏测试（篡改末尾字符，验证前面 logits 误差是否为 0）
  4. 单 Batch 过拟合自检（确认梯度、反向传播与参数更新链条 100% 正常）
"""

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

# 确保无论从哪个目录运行都能正确导入同目录下的 model.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CharGPT, GPTConfig


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[环境] 运行设备: {device} | PyTorch: {torch.__version__}")

    # 读取 Phase 1 的词表大小
    vocab_path = Path("checkpoints/vocab.json")
    vocab_size = 66
    if vocab_path.exists():
        vocab_size = json.loads(vocab_path.read_text(encoding="utf-8"))["vocab_size"]

    # 使用正式基线模型结构进行体检
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=256,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.0,
    )
    model = CharGPT(config).to(device)

    # ------------------------------------------------------------
    # 自检 1：参数量清单与关键张量形状
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("自检 1：参数量统计与关键张量形状")
    print("=" * 60)
    stats = model.count_parameters()
    for k, v in stats.items():
        print(f"  {k}: {v:,}")

    B, T = 4, 64
    x = torch.randint(1, vocab_size, (B, T), device=device)
    y = torch.randint(1, vocab_size, (B, T), device=device)
    logits, init_loss = model(x, y)
    print(f"\n  输入 x 形状: {tuple(x.shape)} (dtype={x.dtype})")
    print(f"  目标 y 形状: {tuple(y.shape)} (右移一位真实下一字符)")
    print(f"  输出 logits 形状: {tuple(logits.shape)} -> (B, T, V)")

    # ------------------------------------------------------------
    # 自检 2：初始 Loss 校验
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("自检 2：随机初始化 Loss 校验")
    print("=" * 60)
    expected_loss = math.log(vocab_size)
    print(f"  实测初始 Loss: {init_loss.item():.4f}")
    print(f"  理论均匀分布 Loss = ln({vocab_size}) = {expected_loss:.4f}")
    assert abs(init_loss.item() - expected_loss) < 0.3, "初始 Loss 偏离理论值过多，请检查初始化！"
    print("  [通过] 初始 Loss 与理论值高度吻合。")

    # ------------------------------------------------------------
    # 自检 3：因果掩码防未来信息泄漏测试
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("自检 3：因果掩码防未来信息泄漏验证")
    print("=" * 60)
    model.eval()
    with torch.no_grad():
        logits_orig, _ = model(x)
        x_modified = x.clone()
        # 仅修改序列最后一个位置的 token，检验前 T-1 个位置的输出是否丝毫不受影响
        x_modified[:, -1] = (x_modified[:, -1] + 1) % vocab_size
        logits_mod, _ = model(x_modified)

        max_diff_prefix = (logits_orig[:, :-1, :] - logits_mod[:, :-1, :]).abs().max().item()
        max_diff_last = (logits_orig[:, -1, :] - logits_mod[:, -1, :]).abs().max().item()

    print(f"  篡改最后 1 个字符后，前 {T-1} 个位置 logits 最大差异: {max_diff_prefix:.2e}")
    print(f"  最后 1 个位置 logits 最大差异 (应显著大于 0): {max_diff_last:.4f}")
    assert max_diff_prefix < 1e-5, "警告：检测到未来信息泄漏到历史位置！"
    assert max_diff_last > 1e-3, "警告：修改输入后输出未发生变化！"
    print("  [通过] 因果掩码严格生效，零未来信息泄漏。")

    # ------------------------------------------------------------
    # 自检 4：单 Batch 过拟合自检（验证真实数据 + 反向传播链路）
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("自检 4：单 Batch 过拟合自检 (120 steps)")
    print("=" * 60)
    train_bin = Path("data/train.bin")
    if train_bin.exists():
        data = np.memmap(train_bin, dtype=np.uint16, mode="r")
        starts = [0, 100, 200, 300]
        bx = torch.stack([torch.from_numpy(data[i : i + T].astype(np.int64)) for i in starts]).to(device)
        by = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + T].astype(np.int64)) for i in starts]).to(device)
        print("  使用 data/train.bin 真实文本片段构造单 Batch (B=4, T=64)。")
    else:
        bx, by = x, y
        print("  未检测到 data/train.bin，使用随机张量构造单 Batch。")

    model.train()
    optimizer = model.configure_optimizers(learning_rate=3e-3, weight_decay=0.0)
    for step in range(1, 121):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(bx, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, 30, 60, 90, 120):
            print(f"  Step {step:3d} | Loss = {loss.item():.4f}")

    assert loss.item() < 0.1, f"单 Batch 未能过拟合，最终 Loss={loss.item():.4f}"
    print("  [通过] 单 Batch 成功过拟合至接近 0，前向/反向/梯度更新链路完全正常！")


if __name__ == "__main__":
    main()