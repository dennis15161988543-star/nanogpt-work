"""
Phase 1: 数据下载、防泄漏连续三分 (90%/5%/5%) 与字符词表构建
说明：参考 karpathy/nanoGPT 的字符级准备思路，但针对大作业要求做了以下改造：
  1. 将原版 90/10 二分改造为 90/5/5 连续无重叠三分 (train / val / test)，且对齐段落边界；
  2. 仅依据 train 分区构建词表，显式预留 <UNK> 处理未见字符 (OOV) 并统计出现次数；
  3. 自动导出 vocab.json 与 split_info.json，确保数据划分 100% 可追溯复现。
"""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = Path("data")
CONFIG_DIR = Path("configs")
CKPT_DIR = Path("checkpoints")
RAW_FILE = DATA_DIR / "input.txt"
UNK_TOKEN = "<UNK>"


def download_corpus(url: str, save_path: Path) -> None:
    """若本地不存在语料文件，则自动从公开地址下载。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if save_path.exists():
        print(f"[信息] 检测到本地已有语料文件: {save_path}")
        return
    print(f"[信息] 正在下载 Tiny Shakespeare 语料: {url}")
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"[信息] 下载完成，保存至: {save_path}")
    except Exception as e:
        raise RuntimeError(
            f"下载失败 ({e})。若本地网络无法直连 GitHub，可把代码推到 GitHub 后在 Colab 运行本脚本。"
        ) from e


def snap_to_paragraph_boundary(text: str, target_idx: int, window: int = 1000) -> int:
    """将切分点微调到目标位置附近最近的段落空行('\\n\\n')之后，避免截断台词。"""
    left = max(0, target_idx - window)
    right = min(len(text), target_idx + window)
    # 优先向后找最近的空行，找不到则向前找
    pos_after = text.find("\n\n", target_idx, right)
    pos_before = text.rfind("\n\n", left, target_idx)

    candidates = []
    if pos_after != -1:
        candidates.append(pos_after + 2)
    if pos_before != -1:
        candidates.append(pos_before + 2)

    if not candidates:
        return target_idx
    return min(candidates, key=lambda p: abs(p - target_idx))


def encode_text(text: str, stoi: dict, unk_id: int = 0) -> tuple[list[int], int, list[str]]:
    """使用训练集词表将字符串编码为整数列表，同时统计未见字符 (OOV)。"""
    ids = []
    oov_count = 0
    oov_chars = set()
    for ch in text:
        if ch in stoi:
            ids.append(stoi[ch])
        else:
            ids.append(unk_id)
            oov_count += 1
            oov_chars.add(ch)
    return ids, oov_count, sorted(oov_chars)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 下载并读取原始语料
    download_corpus(DATA_URL, RAW_FILE)
    raw_bytes = RAW_FILE.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    total_chars = len(text)
    total_lines = text.count("\n") + 1

    # 统计段落级重复情况（为保持戏剧上下文连续性，不做打乱去重，仅如实检查记录）
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    unique_paragraphs = len(set(paragraphs))

    # 2. 连续无重叠三分：90% train / 5% val / 5% test（并对齐段落边界）
    n1 = snap_to_paragraph_boundary(text, int(total_chars * 0.90))
    n2 = snap_to_paragraph_boundary(text, int(total_chars * 0.95))

    train_text = text[:n1]
    val_text = text[n1:n2]
    test_text = text[n2:]

    # 严格防泄漏断言：拼接后与原文一字不差，绝无重叠或遗漏
    assert train_text + val_text + test_text == text, "数据切分校验失败！"

    # 3. 仅根据训练集构建字符词表，索引 0 固定为 <UNK>
    train_chars = sorted(set(train_text))
    itos = [UNK_TOKEN] + train_chars
    stoi = {ch: idx for idx, ch in enumerate(itos)}
    unk_id = stoi[UNK_TOKEN]
    vocab_size = len(itos)

    # 4. 分别编码并保存为 uint16 二进制文件（各分区物理隔离，后续滑窗绝不跨分区）
    train_ids, train_oov, train_oov_chars = encode_text(train_text, stoi, unk_id)
    val_ids, val_oov, val_oov_chars = encode_text(val_text, stoi, unk_id)
    test_ids, test_oov, test_oov_chars = encode_text(test_text, stoi, unk_id)

    np.array(train_ids, dtype=np.uint16).tofile(DATA_DIR / "train.bin")
    np.array(val_ids, dtype=np.uint16).tofile(DATA_DIR / "val.bin")
    np.array(test_ids, dtype=np.uint16).tofile(DATA_DIR / "test.bin")

    # 5. 保存词表 (checkpoints/vocab.json) 与划分元数据 (configs/split_info.json)
    vocab_data = {
        "unk_token": UNK_TOKEN,
        "unk_id": unk_id,
        "vocab_size": vocab_size,
        "itos": itos,
        "stoi": stoi,
    }
    with open(CKPT_DIR / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, ensure_ascii=False, indent=2)

    split_info = {
        "dataset_name": "Tiny Shakespeare",
        "source_url": DATA_URL,
        "raw_file_sha256": file_sha256,
        "encoding": "utf-8",
        "newline_normalized": "\\n",
        "dedup_policy": "保留剧本原始连贯顺序，不做打乱去重；已检查段落重复统计",
        "total_chars": total_chars,
        "total_lines": total_lines,
        "total_paragraphs": len(paragraphs),
        "unique_paragraphs": unique_paragraphs,
        "vocab_size": vocab_size,
        "unk_token": UNK_TOKEN,
        "splits": {
            "train": {
                "start_idx": 0,
                "end_idx": n1,
                "num_chars": len(train_text),
                "ratio": round(len(train_text) / total_chars, 6),
                "oov_count": train_oov,
                "oov_chars": train_oov_chars,
            },
            "val": {
                "start_idx": n1,
                "end_idx": n2,
                "num_chars": len(val_text),
                "ratio": round(len(val_text) / total_chars, 6),
                "oov_count": val_oov,
                "oov_chars": val_oov_chars,
            },
            "test": {
                "start_idx": n2,
                "end_idx": total_chars,
                "num_chars": len(test_text),
                "ratio": round(len(test_text) / total_chars, 6),
                "oov_count": test_oov,
                "oov_chars": test_oov_chars,
            },
        },
    }
    with open(CONFIG_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)

    # 打印验收摘要
    print("\n" + "=" * 55)
    print("Phase 1 数据准备完成！汇总如下：")
    print(f"  总字符数: {total_chars:,} | 总行数: {total_lines:,}")
    print(f"  段落数: {len(paragraphs):,} (唯一段落: {unique_paragraphs:,})")
    print(f"  词表大小: {vocab_size} (含索引 0 的 {UNK_TOKEN})")
    print(f"  Train: {len(train_text):,} 字符 ({len(train_text)/total_chars:.2%}) | OOV: {train_oov}")
    print(f"  Val  : {len(val_text):,} 字符 ({len(val_text)/total_chars:.2%}) | OOV: {val_oov}")
    print(f"  Test : {len(test_text):,} 字符 ({len(test_text)/total_chars:.2%}) | OOV: {test_oov}")
    print("=" * 55)
    print("\n[边界抽查] Train 末尾 60 字符:", repr(train_text[-60:]))
    print("[边界抽查] Val   开头 60 字符:", repr(val_text[:60]))
    print("[边界抽查] Test  开头 60 字符:", repr(test_text[:60]))


if __name__ == "__main__":
    main()