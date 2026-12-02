"""
Phase 2: Decoder-only 字符级 GPT 模型 (nanoGPT 风格, Pre-LN 结构)
核心组件：
  - Token Embedding (wte) + 可学习位置编码 (wpe)
  - N 层 Transformer Block（Pre-LN + 多头因果自注意力 + 前馈网络 MLP + 残差连接）
  - 最终 LayerNorm + 输出线性头 lm_head（与 wte 权重共享 Weight Tying）
"""

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 66        # 词表大小（Phase 1 得出 66，含 <UNK>）
    block_size: int = 256       # 最大上下文长度 T
    n_layer: int = 4            # Transformer 层数
    n_head: int = 4             # 多头注意力头数
    n_embd: int = 256           # 隐藏维度 C（需能被 n_head 整除）
    dropout: float = 0.0        # Dropout 比例（受控对照的核心变量）


class CausalSelfAttention(nn.Module):
    """多头因果自注意力：保证第 t 个字符只能看到 <= t 的历史，绝不偷看未来。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd 必须能被 n_head 整除"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        # 一次性线性投影得到 Q, K, V：(B, T, C) -> (B, T, 3C)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # 多头拼接后的输出投影：(B, T, C) -> (B, T, C)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # 是否可用 PyTorch 2.x 高效融合算子 FlashAttention / SDPA
        self.use_sdpa = hasattr(F, "scaled_dot_product_attention")
        if not self.use_sdpa:
            # 备用显式下三角因果掩码矩阵：(1, 1, block_size, block_size)
            mask = torch.tril(torch.ones(config.block_size, config.block_size))
            self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        # 计算并拆分 Q, K, V，变形为 (B, n_head, T, head_dim)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_sdpa:
            # 评估模式下必须将 dropout_p 设为 0.0
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, n_head, T, head_dim)

        # 拼接多头输出回 (B, T, C) 并做线性投影
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """逐位置前馈网络：升维 4 倍 -> GELU 激活 -> 降维回 C。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """单个 Pre-LN Transformer 残差块。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class CharGPT(nn.Module):
    """字符级自回归语言模型。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 权重共享 (Weight Tying)：输入嵌入矩阵与输出分类头共享参数
        self.wte.weight = self.lm_head.weight

        # 应用 GPT-2 风格随机初始化（绝不加载任何预训练权重）
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.size()
        assert T <= self.config.block_size, f"输入序列长度 {T} 超过了 block_size {self.config.block_size}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.wte(idx)          # (B, T, C)
        pos_emb = self.wpe(pos)          # (T, C)
        x = self.drop(tok_emb + pos_emb) # (B, T, C)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)                 # (B, T, C)
        logits = self.lm_head(x)         # (B, T, V)

        loss = None
        if targets is not None:
            # targets 为 idx 右移一位后的真实下一字符；F.cross_entropy 默认使用自然对数 ln
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        """统计唯一参数量、可训练参数量与权重共享详情（PyTorch parameters() 已自动去重）。"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        tied = self.wte.weight.numel()
        return {
            "total_params": total,
            "trainable_params": trainable,
            "pretrained_params": 0,
            "tied_wte_lm_head_params": tied,
        }

    def configure_optimizers(
        self,
        learning_rate: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.99),
    ) -> torch.optim.AdamW:
        """仅对 2D 及以上权重矩阵施加 weight_decay，1D 参数（bias、LayerNorm）不做衰减。"""
        decay_params = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """自回归采样生成新字符（推理前请确保已调用 model.eval()）。"""
        for _ in range(max_new_tokens):
            # 若序列超过最大上下文长度，仅保留末尾 block_size 个字符作为上下文
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # 取最后一个位置并按温度缩放

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx