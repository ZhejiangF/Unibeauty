"""
UniBeauty-v3 (HybridBeautyNet-10) 核心模型架构与损失函数模块。

融合五大设计：
1. 自监督几何基座 (DINOv2-Small) + 多尺度表观主干 (ConvNeXt-Tiny) + LSFBD BeautyNet 式 MFM (Max-Feature-Map) 稀疏融合颈；
2. 空间可见性门控注意力池化 (Visibility-Gated Spatial Attention Pooling)：自动抑制侧脸阴影、刘海、手部与镜框遮挡区域；
3. 抗美颜/过曝偏倚三保险：8维伪影生物标志物 + 梯度反转层 (GRL) 对抗去偏 + 非对称防虚高一致性损失；
4. 32维姿态补偿 3D 骨相锚定支路：输出不受磨皮与打光干扰的独立骨相分 (bone_score_10)，并在重度滤镜/大侧脸时动态稳住总分；
5. 统一 0.0~10.0 分制 41-bin 标签分布学习 (LDL) + LSFBD 极端长尾样本重加权 + 成对排序损失 (ComboLoss)。
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


NUM_BINS = 41  # 0.00, 0.25, 0.50, ..., 10.00


class _GradReverseFn(torch.autograd.Function):
    """梯度反转算子 (GRL)：前向恒等传递，反向乘以 -lambd，迫使主干抹除磨皮与过曝捷径特征。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 0.25) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class MFMConv2d(nn.Module):
    """
    LSFBD / BeautyNet 核心组件：Max-Feature-Map (MFM) 2D 竞争性稀疏激活卷积块。
    卷积输出 2*out_channels，沿通道对半切分取逐元素最大值，抑制小样本噪声通道并防止过拟合。
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 2, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.conv(x))
        a, b = torch.chunk(h, 2, dim=1)
        return torch.maximum(a, b)


class MFMLinear(nn.Module):
    """全连接版 Max-Feature-Map (MFM) 竞争激活层。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim * 2, bias=False)
        self.norm = nn.LayerNorm(out_dim * 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.fc(self.drop(x)))
        a, b = torch.chunk(h, 2, dim=-1)
        return torch.maximum(a, b)


class VisibilityGatedSpatialPool(nn.Module):
    """
    空间可见性门控池化：
    为每个局部空间 Patch 预测可见度置信度 v_i in (0, 1) 与审美重要性权重 a_i，
    局部遮挡（手、刘海、镜框、侧脸暗部）获得低可见度权重，避免全局均值池化导致分数雪崩。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.vis_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.attn_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        tokens: [B, N, D]
        返回:
          pooled: [B, D]
          vis_prob: [B, N] in (0, 1)
        """
        vis_prob = torch.sigmoid(self.vis_head(tokens).float()).squeeze(-1)  # [B, N]
        attn_logits = self.attn_head(tokens).float().squeeze(-1)             # [B, N]
        # 用 log(vis_prob) 调制注意力，被遮挡 Patch 权重指数衰减
        gated_logits = attn_logits + torch.log(vis_prob.clamp(min=1e-3))
        weights = F.softmax(gated_logits, dim=-1).to(tokens.dtype).unsqueeze(-1)  # [B, N, 1]
        pooled = torch.sum(tokens * weights, dim=1)                  # [B, D]
        return pooled, vis_prob


class HybridBeautyNet10(nn.Module):
    """
    UniBeauty-v3: 0.0~10.0 统一标尺、抗美颜磨皮过曝、抗侧脸遮挡的多模态人脸美学评估网络。
    """

    def __init__(
        self,
        dino_name: str = "vit_small_patch14_dinov2.lvd142m",
        conv_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        pretrained: bool = True,
        geom_dim: int = 32,
        artifact_dim: int = 8,
        num_domains: int = 4,
    ):
        super().__init__()
        self.dino_name = dino_name
        self.conv_name = conv_name
        self.geom_dim = geom_dim
        self.artifact_dim = artifact_dim

        # 41 个离散分数锚点: 0.00, 0.25, ..., 10.00
        self.register_buffer("bin_centers", torch.linspace(0.0, 10.0, NUM_BINS))

        # 1. 自监督空间几何基座 (DINOv2-Small, 224x224 -> 16x16 = 256 patch tokens, dim=384)
        self.dino = timm.create_model(
            dino_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        )
        dino_dim = self.dino.num_features  # 384

        # LSFBD 分阶段迁移：冻结 DINOv2 前 8 个 Block，保留纯粹无偏三维表面几何先验，仅微调顶部 4 个 Block
        for name, param in self.dino.named_parameters():
            if any(name.startswith(p) for p in ("patch_embed", "cls_token", "pos_embed")) or any(
                f"blocks.{i}." in name for i in range(8)
            ):
                param.requires_grad = False

        self.dino_pool = VisibilityGatedSpatialPool(dino_dim)

        # 2. 多尺度局部-全局表观主干 (ConvNeXt-Tiny stages 1, 2, 3 -> 28x28, 14x14, 7x7)
        self.conv_stages = timm.create_model(
            conv_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),
        )
        chs = self.conv_stages.feature_info.channels()  # [192, 384, 768]

        # BeautyNet 多尺度 MFM 竞争压缩颈
        self.mfm_s1 = MFMConv2d(chs[0], 128, kernel_size=3, padding=1)
        self.mfm_s2 = MFMConv2d(chs[1], 160, kernel_size=1, padding=0)
        self.mfm_s3 = MFMConv2d(chs[2], 192, kernel_size=1, padding=0)
        self.mfm_fuse_2d = MFMConv2d(128 + 160 + 192, 320, kernel_size=3, padding=1)
        self.conv_pool = VisibilityGatedSpatialPool(320)

        # 3. 32维姿态补偿 3D 骨相几何编码支路（完全不受磨皮、美白、曝光影响）
        self.bone_net = nn.Sequential(
            nn.LayerNorm(geom_dim),
            nn.Linear(geom_dim, 128),
            nn.GELU(),
            MFMLinear(128, 128, dropout=0.05),
        )
        self.bone_dist_head = nn.Linear(128 + dino_dim, NUM_BINS)

        # 4. 视觉美学融合与 GRL 抗美颜/过曝对抗去偏
        self.visual_mfm = MFMLinear(dino_dim + 320, 384, dropout=0.15)

        # 对抗分支：通过 GRL 迫使 visual_mfm 无法区分原图与过度磨皮/过曝图
        self.grl_retouch_cls = nn.Sequential(
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Linear(128, 2),  # [retouch_logit, overexposure_logit]
        )

        # 显式伪影诊断分支（不反传破坏主干，专门结合 8 维生物标志物输出客观美颜/过曝程度）
        self.artifact_diag_head = nn.Sequential(
            nn.LayerNorm(artifact_dim + 320),
            nn.Linear(artifact_dim + 320, 64),
            nn.GELU(),
            nn.Linear(64, 2),  # [est_retouch_level, est_overexp_level]
        )

        # 5. 动态稳分融合门控 + 数据集标尺校准嵌入
        # 当检测到重度磨皮过曝或大角度侧脸/遮挡时，自适应提高骨相几何锚点权重
        self.domain_emb = nn.Embedding(num_domains, 32)
        nn.init.zeros_(self.domain_emb.weight)

        self.anchor_gate = nn.Sequential(
            nn.Linear(geom_dim + artifact_dim + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self.final_head = nn.Sequential(
            MFMLinear(384 + 128 + 32, 256, dropout=0.15),
            nn.Linear(256, NUM_BINS),
        )

    def forward(
        self,
        img_dino: torch.Tensor,
        img_conv: torch.Tensor,
        geom_32d: torch.Tensor,
        artifact_8d: torch.Tensor,
        domain_id: Optional[torch.Tensor] = None,
        grl_lambda: float = 0.25,
    ) -> Dict[str, torch.Tensor]:
        B = img_dino.shape[0]
        if domain_id is None:
            domain_id = torch.zeros(B, dtype=torch.long, device=img_dino.device)

        # 1. DINOv2 空间 Patch 特征与可见性门控池化
        dino_feats = self.dino.forward_features(img_dino)  # [B, 1+N, 384] 或 [B, 1+reg+N, 384]
        n_patches = (img_dino.shape[-2] // 14) * (img_dino.shape[-1] // 14)
        dino_spatial = dino_feats[:, -n_patches:, :]       # [B, 256, 384]
        dino_pooled, dino_vis = self.dino_pool(dino_spatial)

        # 2. ConvNeXt 多尺度 + MFM 融合颈
        s1, s2, s3 = self.conv_stages(img_conv)
        f1 = F.adaptive_avg_pool2d(self.mfm_s1(s1), (14, 14))
        f2 = self.mfm_s2(s2)
        f3 = F.interpolate(self.mfm_s3(s3), size=(14, 14), mode="bilinear", align_corners=False)
        f_ms = self.mfm_fuse_2d(torch.cat([f1, f2, f3], dim=1))  # [B, 320, 14, 14]
        conv_tokens = f_ms.flatten(2).transpose(1, 2)            # [B, 196, 320]
        conv_pooled, conv_vis = self.conv_pool(conv_tokens)

        # 3. 骨相几何锚定分支（结合纯几何 32D 与冻结底层的 DINO 空间几何特征 .detach() 以防表观磨皮污染）
        bone_emb = self.bone_net(geom_32d)  # [B, 128]
        bone_logits = self.bone_dist_head(torch.cat([bone_emb, dino_pooled.detach()], dim=-1)).float()
        bone_prob = F.softmax(bone_logits, dim=-1)
        bins_f32 = self.bin_centers.float()[None, :]
        bone_score_10 = torch.sum(bone_prob * bins_f32, dim=-1)

        # 4. 表观+几何融合与 GRL 抗磨皮对抗分支
        vis_aes = self.visual_mfm(torch.cat([dino_pooled, conv_pooled], dim=-1))  # [B, 384]
        adv_retouch_logits = self.grl_retouch_cls(grad_reverse(vis_aes, grl_lambda)).float()

        # 客观伪影估计（阻断向主干回传梯度）
        diag_art_logits = self.artifact_diag_head(torch.cat([artifact_8d, conv_pooled.detach()], dim=-1)).float()
        diag_art_prob = torch.sigmoid(diag_art_logits)  # [B, 2]: retouch_prob, overexp_prob

        # 5. 最终 41-bin 0~10 分分布预测 + 骨相自适应稳分锚定
        dom_vec = self.domain_emb(domain_id)
        raw_logits = self.final_head(torch.cat([vis_aes, bone_emb, dom_vec], dim=-1)).float()

        # 自适应锚定门控：在轻度正常拍摄下以全模态分布为主，在重度美颜/大侧脸/遮挡下平滑掺入骨相分布防止失真
        gate_in = torch.cat([geom_32d, artifact_8d, diag_art_prob.detach().to(geom_32d.dtype)], dim=-1)
        bone_blend = (0.12 + 0.28 * torch.sigmoid(self.anchor_gate(gate_in))).float()  # [B, 1] in (0.12, 0.40)

        main_prob = F.softmax(raw_logits, dim=-1)
        final_prob = (1.0 - bone_blend) * main_prob + bone_blend * bone_prob
        final_prob = final_prob / final_prob.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        score_10 = torch.sum(final_prob * bins_f32, dim=-1)
        var_10 = torch.sum(final_prob * ((bins_f32 - score_10[:, None]) ** 2), dim=-1)
        uncertainty_10 = torch.sqrt(var_10.clamp(min=1e-4))

        return {
            "prob_41": final_prob,
            "main_prob_41": main_prob,
            "bone_prob_41": bone_prob,
            "score_10": score_10,
            "bone_score_10": bone_score_10,
            "uncertainty_10": uncertainty_10,
            "adv_retouch_logits": adv_retouch_logits,
            "diag_art_logits": diag_art_logits,
            "retouch_prob": diag_art_prob[:, 0],
            "overexp_prob": diag_art_prob[:, 1],
            "dino_vis": dino_vis,  # [B, 256]
            "conv_vis": conv_vis,  # [B, 196]
        }


def gaussian_target_distribution(
    mean_10: torch.Tensor,
    std_10: torch.Tensor,
    bin_centers: torch.Tensor,
) -> torch.Tensor:
    """将 0~10 分均值与评分标准差编码为 41-bin 离散概率直方图（用于无完整直方图的样本）。"""
    sigma = std_10.clamp(min=0.45, max=2.5).unsqueeze(-1)
    diff = bin_centers.unsqueeze(0) - mean_10.unsqueeze(-1)
    logits = -0.5 * ((diff / sigma) ** 2)
    return F.softmax(logits, dim=-1)


def compute_extreme_sample_weights(target_score_10: torch.Tensor) -> torch.Tensor:
    """
    LSFBD 极端长尾重平衡权重：
    数据集中大量人脸扎堆在 4.5~6.2 分，对高分(>7.2)和低分(<3.2)样本赋予最高 2.4 倍损失权重，
    打破“高分天花板锁死”和趋中回归效应。
    """
    dist_from_center = torch.abs(target_score_10 - 5.2)
    weights = 1.0 + 0.32 * (dist_from_center ** 1.35)
    return weights.clamp(min=1.0, max=2.5)


def compute_combo_ldl_loss(
    pred_prob: torch.Tensor,
    pred_score: torch.Tensor,
    target_prob: torch.Tensor,
    target_score: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    ComboLoss 复合审美分布损失：
      1. KL 散度分布损失 (学习审美共识与分歧直方图)
      2. 累积分布 EMD (Earth Mover's Distance) 1-范数损失 (利用 0~10 有序标尺几何距离)
      3. Smooth-L1 期望回归损失
      4. Pairwise Ranking 成对排序损失 (拉开高分段细粒度区分度)
    """
    if sample_weights is None:
        sample_weights = compute_extreme_sample_weights(target_score)

    eps = 1e-6
    kl_per = torch.sum(
        target_prob * (torch.log(target_prob.clamp(min=eps)) - torch.log(pred_prob.clamp(min=eps))),
        dim=-1,
    )
    cdf_p = torch.cumsum(pred_prob, dim=-1)
    cdf_t = torch.cumsum(target_prob, dim=-1)
    emd_per = torch.mean(torch.abs(cdf_p - cdf_t), dim=-1) * 10.0
    l1_per = F.smooth_l1_loss(pred_score, target_score, reduction="none", beta=0.25)

    weighted_main = torch.mean(sample_weights * (1.0 * kl_per + 0.35 * emd_per + 0.65 * l1_per))

    # 成对排序损失：保证真实分差 > 0.35 的样本对保持严格单调序关系
    diff_t = target_score.unsqueeze(1) - target_score.unsqueeze(0)
    diff_p = pred_score.unsqueeze(1) - pred_score.unsqueeze(0)
    valid_pairs = (diff_t > 0.35).float()
    margin_violation = F.relu(0.85 * diff_t - diff_p) * valid_pairs
    num_pairs = valid_pairs.sum().clamp(min=1.0)
    rank_loss = margin_violation.sum() / num_pairs

    total = weighted_main + 0.45 * rank_loss
    return total, {
        "kl": float(kl_per.mean().detach()),
        "emd": float(emd_per.mean().detach()),
        "l1": float(l1_per.mean().detach()),
        "rank": float(rank_loss.detach()),
    }


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    m = 0.5 * (p + q)
    kl_pm = torch.sum(p * (torch.log(p.clamp(min=eps)) - torch.log(m.clamp(min=eps))), dim=-1)
    kl_qm = torch.sum(q * (torch.log(q.clamp(min=eps)) - torch.log(m.clamp(min=eps))), dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def anti_retouch_invariance_loss(
    clean_out: Dict[str, torch.Tensor],
    retouch_out: Dict[str, torch.Tensor],
    allow_upward_margin: float = 0.0,
) -> torch.Tensor:
    """
    抗过度美颜/磨皮/过曝非对称防虚高损失 (Requirement 1)：
    1. JS 分布一致性：美颜前后分布不应发生剧烈偏移；
    2. 非对称防膨胀惩罚：若美颜过曝后的分数高于原图 (s_retouch > s_clean)，施加高权重二次惩罚！
    3. 骨相分严格不变性：磨皮前后骨相分必须保持一致。
    """
    p_clean = clean_out["prob_41"].detach()
    s_clean = clean_out["score_10"].detach()
    b_clean = clean_out["bone_score_10"].detach()

    js_loss = js_divergence(p_clean, retouch_out["prob_41"]).mean()
    inflation = F.relu(retouch_out["score_10"] - s_clean - allow_upward_margin)
    anti_inflate_loss = torch.mean(inflation ** 2) * 3.0
    sym_drift = F.smooth_l1_loss(retouch_out["score_10"], s_clean, beta=0.15) * 0.5
    bone_cons = F.mse_loss(retouch_out["bone_score_10"], b_clean) * 0.5

    return js_loss + anti_inflate_loss + sym_drift + bone_cons


def bounded_pose_occlusion_loss(
    clean_out: Dict[str, torch.Tensor],
    pert_out: Dict[str, torch.Tensor],
    vis_mask_224: Optional[torch.Tensor] = None,
    tolerance_10: float = 0.35,
) -> torch.Tensor:
    """
    有界侧脸/遮挡平滑稳定性损失 (Requirement 2)：
    允许 ±0.35 分（0-10分制）以内的自然视角/遮挡小幅波动（epsilon-insensitive tube），
    严厉惩罚超过 0.35 分的大幅跳水或暴涨，同时用真实可见性掩码监督空间注意力门控。
    """
    s_clean = clean_out["score_10"].detach()
    p_clean = clean_out["prob_41"].detach()

    abs_diff = torch.abs(pert_out["score_10"] - s_clean)
    excess_drift = F.relu(abs_diff - tolerance_10)
    tube_loss = torch.mean(excess_drift ** 2) * 2.5

    # 软化分布一致性（允许不确定性适度变宽，但概率质量中心不崩塌）
    soft_js = js_divergence(p_clean, pert_out["prob_41"]).mean() * 0.65

    vis_sup_loss = torch.tensor(0.0, device=s_clean.device)
    if vis_mask_224 is not None:
        # 将 (B, 224, 224) 可见性掩码下采样到 16x16 和 14x14，监督空间可见性注意力头
        m_16 = F.adaptive_avg_pool2d(vis_mask_224.unsqueeze(1), (16, 16)).flatten(1)
        m_14 = F.adaptive_avg_pool2d(vis_mask_224.unsqueeze(1), (14, 14)).flatten(1)
        vis_sup_loss = 0.3 * (
            F.mse_loss(pert_out["dino_vis"], m_16) + F.mse_loss(pert_out["conv_vis"], m_14)
        )

    return tube_loss + soft_js + vis_sup_loss


def flash_hair_invariance_loss(
    clean_out: Dict[str, torch.Tensor],
    fh_out: Dict[str, torch.Tensor],
    vis_mask_224: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    抗媒体直闪油光斑点 + 黑发切脸严格不变性损失：
    1. 概率分布与期望分双向锚定干净原图（直闪油光反光点与垂落切脸黑发属于瞬态打光/发型干扰，绝非皮肤杂乱瑕疵）；
    2. 非对称防误杀惩罚：若施加“油光斑点 + 黑发切脸”后分数低于干净原图 (s_fh < s_clean)，施加高权重二次惩罚，根治生图掉分；
    3. 空间可见性门控监督：引导 DINOv2 与 ConvNeXt 可见性注意力自动抑制被黑发丝切过的局部 Patch。
    """
    p_clean = clean_out["prob_41"].detach()
    s_clean = clean_out["score_10"].detach()
    b_clean = clean_out["bone_score_10"].detach()

    js_loss = js_divergence(p_clean, fh_out["prob_41"]).mean() * 1.25
    sym_l1 = F.smooth_l1_loss(fh_out["score_10"], s_clean, beta=0.12) * 1.20
    unfair_drop = F.relu(s_clean - fh_out["score_10"] - 0.03)
    anti_drop_loss = torch.mean(unfair_drop ** 2) * 3.80
    bone_cons = F.mse_loss(fh_out["bone_score_10"], b_clean) * 0.50

    vis_sup_loss = torch.tensor(0.0, device=s_clean.device)
    if vis_mask_224 is not None:
        m_16 = F.adaptive_avg_pool2d(vis_mask_224.unsqueeze(1), (16, 16)).flatten(1)
        m_14 = F.adaptive_avg_pool2d(vis_mask_224.unsqueeze(1), (14, 14)).flatten(1)
        vis_sup_loss = 0.30 * (
            F.mse_loss(fh_out["dino_vis"], m_16) + F.mse_loss(fh_out["conv_vis"], m_14)
        )

    return js_loss + sym_l1 + anti_drop_loss + bone_cons + vis_sup_loss


def low_quality_anti_hallucination_loss(
    clean_out: Dict[str, torch.Tensor],
    lq_out: Dict[str, torch.Tensor],
    hard_cap_10: float = 4.30,
    min_drop_10: float = 0.85,
) -> torch.Tensor:
    """
    严重失焦模糊/暗黑废片防高分幻觉损失：
    当图像退化为五官模糊不清的暗沉低清图 (lap_var < 22) 时，预测分严禁超过 min(s_clean - 0.85, 4.30)，
    彻底杜绝模型因模糊图缺乏高频瑕疵而将其误判为 6.0+ 清秀高分！
    """
    s_clean = clean_out["score_10"].detach()
    cap = torch.clamp(s_clean - min_drop_10, min=1.50, max=hard_cap_10)
    over_pred = F.relu(lq_out["score_10"] - cap)
    return torch.mean(over_pred ** 2) * 3.50
