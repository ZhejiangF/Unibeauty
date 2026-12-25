"""
UniBeautyNet 模型定义模块（可独立导入供训练、推理、Web 服务或批量打分脚本使用）。
"""

import math
from typing import Dict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class UniBeautyNet(nn.Module):
    """
    多源多范式统一颜值预测网络 (UniBeautyNet)。

    输入:
        x: 归一化后的 RGB 人脸图像张量 (B, 3, 224, 224)
        domain_id: 可选数据源域编号 (0=SCUT-FBP5500, 1=MEBeauty, 2=CFD3, 3=SCUT-FBP500, 4=CelebA)
    输出字典:
        univ_score: 无域偏置的通用归一化颜值分 in (0, 1)
        cal_score: 指定域校准后的归一化颜值分 in (0, 1)
        dist_probs: 5 档审美评分概率分布 (B, 5)
        pred_uncertainty: 审美争议度 / 归一化预测标准差 (B,)
        bin_logit: 高吸引力二元判别 logit (B,)
    """

    def __init__(self, backbone_name: str, num_domains: int = 5, pretrained: bool = False):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features

        self.neck = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.25),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
        )

        self.univ_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        self.domain_emb = nn.Embedding(num_domains, 32)
        self.ldl_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(512 + 32, 128),
            nn.GELU(),
            nn.Linear(128, 5),
        )

        init_raw_alpha = math.log(math.exp(0.9) - 1.0)
        self.raw_alpha = nn.Parameter(torch.full((num_domains,), init_raw_alpha))
        self.beta = nn.Parameter(torch.zeros(num_domains))
        self.ldl_mix_logit = nn.Parameter(torch.zeros(num_domains))

        self.bin_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(512, 1),
        )

        self.register_buffer("bin_anchors", torch.linspace(0.0, 1.0, 5))

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x)
        h32 = self.neck(feat).float()

        z_univ = self.univ_head(h32).squeeze(-1)
        univ_score = torch.sigmoid(z_univ)
        bin_logit = self.bin_head(h32).squeeze(-1)

        if domain_id is None:
            domain_id = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        d_emb = self.domain_emb(domain_id).float()
        ldl_logits = self.ldl_head(torch.cat([h32, d_emb], dim=-1))
        dist_log_probs = F.log_softmax(ldl_logits, dim=-1)
        dist_probs = torch.softmax(ldl_logits, dim=-1)

        anchors = self.bin_anchors.float().unsqueeze(0)
        ldl_exp = (dist_probs * anchors).sum(dim=-1)
        ldl_var = (dist_probs * (anchors - ldl_exp.unsqueeze(-1)) ** 2).sum(dim=-1)
        pred_uncertainty = torch.sqrt(ldl_var + 1e-6)

        alpha = F.softplus(self.raw_alpha[domain_id].float()) + 0.1
        beta = self.beta[domain_id].float()
        reg_cal = torch.sigmoid(alpha * z_univ + beta)

        w_mix = torch.sigmoid(self.ldl_mix_logit[domain_id].float())
        cal_score = w_mix * reg_cal + (1.0 - w_mix) * ldl_exp

        return {
            "univ_score": univ_score,
            "cal_score": cal_score,
            "dist_log_probs": dist_log_probs,
            "dist_probs": dist_probs,
            "pred_uncertainty": pred_uncertainty,
            "bin_logit": bin_logit,
        }
