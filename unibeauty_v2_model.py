"""
Unibeauty v2 核心模型定义：
1. FaRLVisionBackbone: 纯 PyTorch 实现的 20M 人脸图文预训练基础模型 (FacePerceiver/FaRL ViT-B/16)，
   原生支持位置编码双线性插值适配 384x384 高清输入。
2. BidirectionalCrossAttentionBlock: 特征层双向多头交叉注意力融合模块 (FaRL 人脸语义 Tokens <-> ConvNeXt 局部肤质 Tokens)。
3. UniBeautyV2Teacher:
   - 双骨干特征交互 (FaRL-Base @ 384 + ConvNeXt-Tiny @ 384) + 8 维几何比例特征 Token 注入
   - 拍摄干扰正交解耦分支 (光照 / 姿态 / 遮挡 / 年龄阶段 -> z_nuisance ⊥ z_face)
   - 33-bin 连续高斯核分布学习头 (LDL + EMD 有序损失)
   - 双分值输出: 当前照片综合颜值分 (score_10) + 排除抓拍干扰后的骨相基准分 (bone_score_10)
4. UniBeautyV2Student:
   - 轻量化高速单骨干 (MobileNetV4-Conv-Medium @ 384) 接受 Teacher 特征、33-bin 分布、骨相分与综合分四重知识蒸馏。
"""

import math
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class FaRLResBlock(nn.Module):
    def __init__(self, d_model: int = 768, n_head: int = 12):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=False)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            QuickGELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.ln_1(x)
        x = x + self.attn(xn, xn, xn, need_weights=False)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class FaRLVisionBackbone(nn.Module):
    """纯 PyTorch CLIP ViT-B/16 人脸基础模型编码器，支持从官方 .pth 加载并插值适配 384x384。"""

    def __init__(self, img_size: int = 384, width: int = 768, layers: int = 12, heads: int = 12, patch: int = 16):
        super().__init__()
        self.img_size = img_size
        self.width = width
        self.grid_size = img_size // patch  # 384 / 16 = 24
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch, stride=patch, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(self.grid_size ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.ModuleList([FaRLResBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)

    def load_farl_checkpoint(self, ckpt_path: str):
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        st = sd.get("state_dict", sd)
        own = self.state_dict()
        loaded = 0
        for k, v in st.items():
            if not k.startswith("visual."):
                continue
            sub_k = k[len("visual."):]
            if sub_k == "positional_embedding":
                # (197, 768) -> 双线性插值到 (grid_size^2 + 1, 768)
                cls_pos = v[:1]
                patch_pos = v[1:]
                old_g = int(round(math.sqrt(patch_pos.shape[0])))
                if old_g != self.grid_size:
                    p_2d = patch_pos.reshape(1, old_g, old_g, self.width).permute(0, 3, 1, 2).float()
                    p_new = F.interpolate(p_2d, size=(self.grid_size, self.grid_size), mode="bicubic", align_corners=False)
                    patch_pos = p_new.permute(0, 2, 3, 1).reshape(self.grid_size ** 2, self.width).to(v.dtype)
                own[sub_k].copy_(torch.cat([cls_pos, patch_pos], dim=0))
                loaded += 1
                continue
            if sub_k.startswith("transformer.resblocks."):
                # 映射 CLIP resblocks.{i}.mlp.c_fc -> transformer.{i}.mlp.0, c_proj -> mlp.2
                parts = sub_k.split(".")
                blk_i = parts[2]
                rest = ".".join(parts[3:])
                rest = rest.replace("mlp.c_fc.", "mlp.0.").replace("mlp.c_proj.", "mlp.2.")
                target_k = f"transformer.{blk_i}.{rest}"
                if target_k in own and own[target_k].shape == v.shape:
                    own[target_k].copy_(v)
                    loaded += 1
                continue
            if sub_k in own and own[sub_k].shape == v.shape:
                own[sub_k].copy_(v)
                loaded += 1
        print(f"FaRL 人脸基础模型权重加载完成: 匹配参数张量 {loaded} 个 (适配 {self.img_size}x{self.img_size})", flush=True)

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        feat = self.conv1(x)  # (B, 768, 24, 24)
        feat = feat.reshape(B, self.width, -1).permute(0, 2, 1)  # (B, 576, 768)
        cls_tok = self.class_embedding.to(feat.dtype).unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
        tokens = torch.cat([cls_tok, feat], dim=1) + self.positional_embedding.to(feat.dtype).unsqueeze(0)
        tokens = self.ln_pre(tokens).permute(1, 0, 2)  # (N, B, C)
        for blk in self.transformer:
            tokens = blk(tokens)
        tokens = tokens.permute(1, 0, 2)  # (B, N, C)
        tokens = self.ln_post(tokens)
        cls_out = tokens[:, 0, :]
        # 将 24x24 patch tokens 池化至 12x12 = 144 个语义区域 token，与 ConvNeXt-384 输出网格完美对齐
        patch_2d = tokens[:, 1:, :].permute(0, 2, 1).reshape(B, self.width, self.grid_size, self.grid_size)
        patch_12 = F.avg_pool2d(patch_2d, kernel_size=2, stride=2).flatten(2).transpose(1, 2)  # (B, 144, 768)
        return cls_out, patch_12


class BidirectionalCrossAttention(nn.Module):
    """双向多头交叉注意力模块：实现 FaRL 人脸语义 Token 与 ConvNeXt 局部肤质 Token 的特征层深度交互。"""

    def __init__(self, dim: int = 384, num_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.norm_a1 = nn.LayerNorm(dim)
        self.norm_b1 = nn.LayerNorm(dim)
        self.attn_a2b = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_b2a = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_a2 = nn.LayerNorm(dim)
        self.norm_b2 = nn.LayerNorm(dim)
        self.ffn_a = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.ffn_b = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, tok_a: torch.Tensor, tok_b: torch.Tensor):
        na, nb = self.norm_a1(tok_a), self.norm_b1(tok_b)
        a_out = tok_a + self.attn_a2b(na, nb, nb, need_weights=False)[0]
        b_out = tok_b + self.attn_b2a(nb, na, na, need_weights=False)[0]
        a_out = a_out + self.ffn_a(self.norm_a2(a_out))
        b_out = b_out + self.ffn_b(self.norm_b2(b_out))
        return a_out, b_out


class MultiParadigmV2Head(nn.Module):
    """
    Unibeauty v2 / v2.5 统一解耦与 33-bin 细粒度预测头（Teacher 与 Student 共享一致的输出接口）。
    - v2 默认: num_nuis=4 ([光照, 姿态, 遮挡, 年龄]), geom_anchor=False
    - v2.5 升级: num_nuis=5 (+清晰度/模糊代理), geom_dim=48, geom_anchor=True（纯 3D 几何骨相残差锚定）
    """

    def __init__(
        self,
        in_dim: int = 512,
        num_domains: int = 5,
        num_bins: int = 33,
        num_nuis: int = 4,
        geom_dim: int = 8,
        geom_anchor: bool = False,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.num_nuis = num_nuis
        self.geom_dim = geom_dim
        self.geom_anchor = geom_anchor

        # 骨相/美学核心表征 z_face 与拍摄干扰表征 z_nuisance 解耦投影
        self.face_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.20),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.nuis_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.20),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )

        # v2.5 专属：48 维纯五官/脸型几何结构直接锚定至 z_face（对模糊与画质退化天然免疫）
        if geom_anchor:
            self.geom_face_anchor = nn.Sequential(
                nn.LayerNorm(geom_dim),
                nn.Linear(geom_dim, 128),
                nn.GELU(),
                nn.Linear(128, 256),
                nn.LayerNorm(256),
            )
            self.geom_anchor_gate = nn.Parameter(torch.tensor(0.0))
            self.z_face_norm = nn.LayerNorm(256)

        # 拍摄干扰显式回归头: v2 为 4 维, v2.5 为 5 维 (+sharpness_proxy)
        self.nuis_head = nn.Linear(128, num_nuis)

        # 纯骨相基准分头 (排除光线/姿态/遮挡干扰)
        self.bone_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # 干扰调制残差 (当前照片综合分 = bone_logit + gamma * nuis_residual)
        self.nuis_res_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # 33-bin 连续高斯核分布头 (细粒度 0.0 ~ 10.0, 步长 0.3125 分)
        self.domain_emb = nn.Embedding(num_domains, 32)
        self.ldl_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(256 + 128 + 32, 192),
            nn.GELU(),
            nn.Linear(192, num_bins),
        )
        # 域条件单调仿射校准
        init_raw_a = math.log(math.exp(0.9) - 1.0)
        self.raw_alpha = nn.Parameter(torch.full((num_domains,), init_raw_a))
        self.beta = nn.Parameter(torch.zeros(num_domains))
        self.ldl_mix_logit = nn.Parameter(torch.zeros(num_domains))

        # 辅助二元吸引力头
        self.bin_head = nn.Linear(256 + 128, 1)

        self.register_buffer("bin_anchors", torch.linspace(0.0, 1.0, num_bins))

    def forward(
        self,
        fused: torch.Tensor,
        domain_id: Optional[torch.Tensor] = None,
        geom_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        f32 = fused.float()
        if domain_id is None:
            domain_id = torch.zeros(f32.size(0), dtype=torch.long, device=f32.device)

        z_face = self.face_proj(f32)     # (B, 256)
        if self.geom_anchor and geom_feat is not None:
            g_anchor = self.geom_face_anchor(geom_feat.float())
            z_face = self.z_face_norm(z_face + torch.sigmoid(self.geom_anchor_gate) * g_anchor)
        z_nuis = self.nuis_proj(f32)     # (B, 128)
        nuis_pred = torch.sigmoid(self.nuis_head(z_nuis))  # (B, 4)

        bone_logit = self.bone_head(z_face).squeeze(-1)
        bone_score = torch.sigmoid(bone_logit)
        nuis_delta = self.nuis_res_head(z_nuis).squeeze(-1)
        z_univ = bone_logit + 0.5 * torch.tanh(nuis_delta)
        univ_score = torch.sigmoid(z_univ)

        d_emb = self.domain_emb(domain_id).float()
        ldl_logits = self.ldl_head(torch.cat([z_face, z_nuis, d_emb], dim=-1))
        dist_log_probs = F.log_softmax(ldl_logits, dim=-1)
        dist_probs = torch.softmax(ldl_logits, dim=-1)

        anchors = self.bin_anchors.float().unsqueeze(0)
        ldl_exp = (dist_probs * anchors).sum(dim=-1)
        ldl_var = (dist_probs * (anchors - ldl_exp.unsqueeze(-1)) ** 2).sum(dim=-1)
        pred_unc = torch.sqrt(ldl_var + 1e-6)

        alpha = F.softplus(self.raw_alpha[domain_id].float()) + 0.1
        beta = self.beta[domain_id].float()
        reg_cal = torch.sigmoid(alpha * z_univ + beta)
        w_mix = torch.sigmoid(self.ldl_mix_logit[domain_id].float())
        cal_score = w_mix * reg_cal + (1.0 - w_mix) * ldl_exp

        bin_logit = self.bin_head(torch.cat([z_face, z_nuis], dim=-1)).squeeze(-1)

        return {
            "fused_feat": f32,
            "z_face": z_face,
            "z_nuis": z_nuis,
            "nuis_pred": nuis_pred,
            "bone_score": bone_score,
            "univ_score": univ_score,
            "cal_score": cal_score,
            "dist_log_probs": dist_log_probs,
            "dist_probs": dist_probs,
            "pred_uncertainty": pred_unc,
            "bin_logit": bin_logit,
        }


class UniBeautyV2Teacher(nn.Module):
    """
    Unibeauty v2 双流交叉注意力教师模型：
    FaRL-Base (20M 人脸基础模型, 384x384) + ConvNeXt-Tiny-384 (高频肤质细节) + 8D 几何比例 Token
    """

    def __init__(
        self,
        farl_ckpt: Optional[str] = None,
        conv_backbone: str = "convnext_tiny.fb_in22k_ft_in1k_384",
        num_domains: int = 5,
        num_bins: int = 33,
        pretrained_conv: bool = True,
        geom_dim: int = 8,
        num_nuis: int = 4,
        geom_anchor: bool = False,
    ):
        super().__init__()
        self.conv_backbone_name = conv_backbone
        self.geom_dim = geom_dim
        self.num_nuis = num_nuis
        self.geom_anchor = geom_anchor
        self.farl = FaRLVisionBackbone(img_size=384)
        if farl_ckpt:
            self.farl.load_farl_checkpoint(farl_ckpt)

        self.conv_net = timm.create_model(conv_backbone, pretrained=pretrained_conv, features_only=True, out_indices=(3,))
        conv_dim = self.conv_net.feature_info.channels()[-1]  # 768

        d_fuse = 384
        self.proj_farl_tok = nn.Linear(768, d_fuse)
        self.proj_conv_tok = nn.Linear(conv_dim, d_fuse)
        if geom_dim == 8:
            self.geom_proj = nn.Sequential(nn.Linear(8, 128), nn.GELU(), nn.Linear(128, 128))
        else:
            self.geom_proj = nn.Sequential(
                nn.LayerNorm(geom_dim),
                nn.Linear(geom_dim, 128),
                nn.GELU(),
                nn.Linear(128, 128),
            )

        self.xattn = BidirectionalCrossAttention(dim=d_fuse, num_heads=6, dropout=0.1)
        self.fuse_neck = nn.Sequential(
            nn.Linear(768 + d_fuse + d_fuse + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        self.head = MultiParadigmV2Head(
            in_dim=512,
            num_domains=num_domains,
            num_bins=num_bins,
            num_nuis=num_nuis,
            geom_dim=geom_dim,
            geom_anchor=geom_anchor,
        )

    def forward(
        self,
        x_clip: torch.Tensor,
        x_inet: torch.Tensor,
        geom_feat: Optional[torch.Tensor] = None,
        domain_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        farl_cls, farl_p12 = self.farl(x_clip)                  # (B,768), (B,144,768)
        conv_map = self.conv_net(x_inet)[-1]                     # (B,768,12,12)
        conv_tok = conv_map.flatten(2).transpose(1, 2)           # (B,144,768)

        ta = self.proj_farl_tok(farl_p12)
        tb = self.proj_conv_tok(conv_tok)
        ta_f, tb_f = self.xattn(ta, tb)

        ga = ta_f.mean(dim=1)
        gb = tb_f.mean(dim=1)
        if geom_feat is None:
            if self.geom_dim == 8:
                geom_feat = torch.tensor([[0.35, 0.0, 0.0, 0.25, 0.25, 0.85, 1.0, 0.0]], device=x_clip.device).expand(x_clip.size(0), -1)
            else:
                geom_feat = torch.full((x_clip.size(0), self.geom_dim), 0.5, device=x_clip.device)
        g_emb = self.geom_proj(geom_feat.to(ga.dtype))

        fused_in = torch.cat([farl_cls.to(ga.dtype), ga, gb, g_emb], dim=-1)
        fused = self.fuse_neck(fused_in)
        return self.head(fused, domain_id=domain_id, geom_feat=geom_feat)


class UniBeautyV2Student(nn.Module):
    """
    Unibeauty v2 轻量高速蒸馏学生模型 (MobileNetV4-Conv-Medium @ 384x384)，
    通过特征蒸馏 + 33-bin 分布蒸馏 + 双分值蒸馏继承 Teacher 能力，体积小且本地 CPU 推理极快。
    """

    def __init__(
        self,
        backbone_name: str = "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k",
        num_domains: int = 5,
        num_bins: int = 33,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        # 实测前向输出维度（eval 模式下避免 BatchNorm 对 batch_size=1 报错）
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            feat_dim = int(self.backbone(torch.zeros(1, 3, 384, 384)).shape[-1])
        self.backbone.train(was_training)
        self.feat_dim = feat_dim
        self.geom_proj = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64))
        self.fuse_neck = nn.Sequential(
            nn.Linear(feat_dim + 64, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        self.head = MultiParadigmV2Head(in_dim=512, num_domains=num_domains, num_bins=num_bins)

    def forward(
        self,
        x_inet: torch.Tensor,
        geom_feat: Optional[torch.Tensor] = None,
        domain_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x_inet)
        if geom_feat is None:
            geom_feat = torch.tensor([[0.35, 0.0, 0.0, 0.25, 0.25, 0.85, 1.0, 0.0]], device=x_inet.device).expand(x_inet.size(0), -1)
        g_emb = self.geom_proj(geom_feat.to(feat.dtype))
        fused = self.fuse_neck(torch.cat([feat, g_emb], dim=-1))
        return self.head(fused, domain_id=domain_id)
