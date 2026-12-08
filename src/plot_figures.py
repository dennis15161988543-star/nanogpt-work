"""
Phase 6: 由原始日志自动绘制高清论文级图表 (300 DPI)
输入：logs/exp01_base_drop0_*.csv, logs/exp02_drop02_*.csv, logs/final_test_result.json
输出：
  - figures/fig1_loss_comparison.png   (双子图：Train/Val Loss 对照 + Raw/Smoothed Step Loss)
  - figures/fig2_ppl_and_lr.png        (双子图：Validation Perplexity 对照 + Learning Rate 调度)
  - figures/fig3_overfitting_gap.png   (泛化差距 Val Loss - Train Loss 演化对比)
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_csv(path: Path) -> dict[str, np.ndarray]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    cols = {}
    for key in rows[0].keys():
        if key == "exp_id":
            continue
        cols[key] = np.array([float(r[key]) for r in rows], dtype=np.float64)
    return cols


def moving_average(arr: np.ndarray, window: int = 9) -> np.ndarray:
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def main() -> None:
    logs_dir = Path("logs")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    e1_eval = load_csv(logs_dir / "exp01_base_drop0_eval.csv")
    e2_eval = load_csv(logs_dir / "exp02_drop02_eval.csv")
    e1_step = load_csv(logs_dir / "exp01_base_drop0_step.csv")
    e2_step = load_csv(logs_dir / "exp02_drop02_step.csv")

    test_res_path = logs_dir / "final_test_result.json"
    test_res = json.loads(test_res_path.read_text(encoding="utf-8")) if test_res_path.exists() else None

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    c1 = "#d62728"  # 红：基线 exp01 (dropout=0.0)
    c2 = "#1f77b4"  # 蓝：对照 exp02 (dropout=0.2)

    # ============================================================
    # 图 1：Train/Val Loss 对比 + Raw/Smoothed Step Loss（保留原始值）
    # ============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # 左图：从 Step >= 100 聚焦展示收敛与过拟合分化（Step 0 约 4.24 在标题中注明）
    m1 = e1_eval["step"] >= 100
    m2 = e2_eval["step"] >= 100

    ax1.plot(e1_eval["step"][m1], e1_eval["train_loss"][m1], color=c1, linestyle="--", linewidth=1.6, alpha=0.8, label="exp01 Train (dropout=0.0)")
    ax1.plot(e1_eval["step"][m1], e1_eval["val_loss"][m1], color=c1, linestyle="-", linewidth=2.2, label="exp01 Val (dropout=0.0)")
    ax1.plot(e2_eval["step"][m2], e2_eval["train_loss"][m2], color=c2, linestyle="--", linewidth=1.6, alpha=0.8, label="exp02 Train (dropout=0.2)")
    ax1.plot(e2_eval["step"][m2], e2_eval["val_loss"][m2], color=c2, linestyle="-", linewidth=2.2, label="exp02 Val (dropout=0.2)")

    # 标出各自最佳验证点
    b1_idx = int(np.argmin(e1_eval["val_loss"]))
    b2_idx = int(np.argmin(e2_eval["val_loss"]))
    ax1.scatter([e1_eval["step"][b1_idx]], [e1_eval["val_loss"][b1_idx]], color=c1, marker="*", s=130, zorder=5)
    ax1.annotate(
        f"Best: {e1_eval['val_loss'][b1_idx]:.4f}\n(step {int(e1_eval['step'][b1_idx])})",
        xy=(e1_eval["step"][b1_idx], e1_eval["val_loss"][b1_idx]),
        xytext=(e1_eval["step"][b1_idx] - 380, e1_eval["val_loss"][b1_idx] + 0.16),
        arrowprops=dict(arrowstyle="->", color=c1, lw=1.0),
        fontsize=8.8, color=c1, fontweight="bold",
    )
    ax1.scatter([e2_eval["step"][b2_idx]], [e2_eval["val_loss"][b2_idx]], color=c2, marker="*", s=130, zorder=5)
    ax1.annotate(
        f"Best: {e2_eval['val_loss'][b2_idx]:.4f}\n(step {int(e2_eval['step'][b2_idx])})",
        xy=(e2_eval["step"][b2_idx], e2_eval["val_loss"][b2_idx]),
        xytext=(e2_eval["step"][b2_idx] - 620, e2_eval["val_loss"][b2_idx] - 0.24),
        arrowprops=dict(arrowstyle="->", color=c2, lw=1.0),
        fontsize=8.8, color=c2, fontweight="bold",
    )

    ax1.set_title("(a) Train & Val Loss Comparison (Step 0 Init ≈ 4.24)", fontweight="bold")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Cross-Entropy Loss (nats)")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # 右图：全过程 Step Loss（半透明保留原始值 + 滑动平均平滑曲线）
    ax2.plot(e1_step["step"], e1_step["raw_train_loss"], color=c1, alpha=0.25, linewidth=1.0, label="exp01 Raw Step Loss")
    ax2.plot(e1_step["step"], moving_average(e1_step["raw_train_loss"], 9), color=c1, linewidth=2.0, label="exp01 Smoothed (MA-9)")
    ax2.plot(e2_step["step"], e2_step["raw_train_loss"], color=c2, alpha=0.25, linewidth=1.0, label="exp02 Raw Step Loss")
    ax2.plot(e2_step["step"], moving_average(e2_step["raw_train_loss"], 9), color=c2, linewidth=2.0, label="exp02 Smoothed (MA-9)")

    ax2.set_title("(b) Step-Level Training Loss (Raw & Smoothed)", fontweight="bold")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Batch Cross-Entropy Loss (nats)")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_loss_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ============================================================
    # 图 2：Validation Perplexity 对照 + Learning Rate 调度
    # ============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    p1 = e1_eval["step"] >= 200
    p2 = e2_eval["step"] >= 200
    ax1.plot(e1_eval["step"][p1], e1_eval["val_ppl"][p1], color=c1, marker="o", markersize=3.5, linewidth=2.0, label="exp01 Val PPL (dropout=0.0)")
    ax1.plot(e2_eval["step"][p2], e2_eval["val_ppl"][p2], color=c2, marker="s", markersize=3.5, linewidth=2.0, label="exp02 Val PPL (dropout=0.2)")

    if test_res is not None:
        ax1.axhline(
            test_res["test_perplexity"],
            color="#2ca02c",
            linestyle=":",
            linewidth=1.8,
            label=f"Selected exp02 Final Test PPL = {test_res['test_perplexity']:.2f}",
        )

    ax1.set_title("(a) Validation Perplexity Trajectory (Step ≥ 200)", fontweight="bold")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Perplexity = exp(Loss)")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax2.plot(e2_step["step"], e2_step["lr"] * 1e3, color="#9467bd", linewidth=2.2, label="Warmup (150) + Cosine Decay")
    ax2.axvline(150, color="gray", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(190, 0.92, "Warmup End\n(Step 150)", fontsize=8.8, color="dimgray")
    ax2.set_title("(b) Learning Rate Schedule (Identical for Both Runs)", fontweight="bold")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Learning Rate (× 10⁻³)")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_ppl_and_lr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ============================================================
    # 图 3：泛化差距 (Val Loss - Train Loss) 随训练步数演化
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    gap1 = e1_eval["val_loss"][m1] - e1_eval["train_loss"][m1]
    gap2 = e2_eval["val_loss"][m2] - e2_eval["train_loss"][m2]

    ax.plot(e1_eval["step"][m1], gap1, color=c1, marker="o", markersize=4, linewidth=2.1, label="exp01 Gap (dropout=0.0)")
    ax.plot(e2_eval["step"][m2], gap2, color=c2, marker="s", markersize=4, linewidth=2.1, label="exp02 Gap (dropout=0.2)")
    ax.axhline(0.0, color="black", linewidth=0.9, alpha=0.5)
    ax.fill_between(e1_eval["step"][m1], gap2, gap1, where=(gap1 >= gap2), color=c1, alpha=0.10, label="Overfitting Reduced by Dropout")

    ax.set_title("Generalization Gap (Val Loss − Train Loss) Over Training", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Val Loss − Train Loss (nats)")
    ax.legend(loc="upper left", fontsize=9, frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_overfitting_gap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Phase 6 绘图完成！已生成 3 张 300 DPI 图表：")
    for p in sorted(fig_dir.glob("*.png")):
        print(f"  - {p}")


if __name__ == "__main__":
    main()