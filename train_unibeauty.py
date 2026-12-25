"""
UniBeautyNet：面向多源公开人脸颜值数据集的统一多范式深度学习架构与训练评估脚本。

核心设计亮点：
1. 囊括五大公开开源数据集联合训练 (共 10,688 张图像)：
   SCUT-FBP5500、MEBeauty、CFD 3.0、SCUT-FBP-500、CelebA-Attractiveness。
2. 多范式协同预测头 (Multi-Paradigm Heads)：
   - 通用无偏颜值回归头 (Universal Continuous Score Head, 无需域 ID 即可推理任意新图统一输出 0~10 分)
   - 5 档软标签概率分布学习头 (Label Distribution Learning Head, 建模主观审美分布与争议度/标准差)
   - 域条件仿射校准融合层 (Domain-Calibrated Fusion Layer, 消除不同数据集评分员严苛度与量表差异)
   - 辅助二元吸引力判别头 (Auxiliary Binary Attractiveness Head, 吸收 CelebA 野外人脸先验)
3. 复合损失函数 (全 FP32 高精度数值计算)：
   Smooth L1 回归损失 + KL 散度分布损失 + 同域组内 Pearson 相关排序损失 + 二元 BCE 损失。
4. 异构双骨干训练与集成：依次训练现代纯卷积骨干 (ConvNeXt-Small) 与层次化视觉 Transformer 骨干 (Swin-Small)，
   支持镜像翻转测试时增强 (2x Flip TTA) 与异构双流融合 (UniBeauty-Ensemble)。
"""

import copy
import json
import math
import os
import random
import shutil
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATA_DIR = "/content/fbp_unified"
WORK_DIR = "/content/fbp_project"
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)


def seed_everything(seed: int = 42):
    """固定全局随机种子以保证实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_backbone_name(candidates: List[str]) -> str:
    """从候选列表中自动解析当前 timm 版本支持的预训练骨干名称。"""
    avail = set(timm.list_models(pretrained=True))
    for name in candidates:
        if name in avail:
            return name
    # 退化为前缀模糊匹配
    base = candidates[-1]
    if base in timm.list_models():
        return base
    raise ValueError(f"未找到可用骨干模型: {candidates}")


class UnifiedBeautyDataset(Dataset):
    """支持五大公开颜值数据源联合加载的 PyTorch Dataset。"""

    def __init__(self, df: pd.DataFrame, img_size: int = 224, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        if is_train:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.86, 1.0), ratio=(0.92, 1.08)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        self.paths = self.df["image_path"].tolist()
        self.domain_ids = self.df["domain_id"].astype(int).tolist()
        self.norm_scores = self.df["norm_score"].astype(np.float32).tolist()
        self.raw_scores = self.df["raw_score"].astype(np.float32).tolist()
        self.scale_mins = self.df["scale_min"].astype(np.float32).tolist()
        self.scale_maxs = self.df["scale_max"].astype(np.float32).tolist()
        self.has_cont = self.df["has_continuous"].astype(np.float32).tolist()
        self.bin_labels = self.df["binary_label"].astype(np.float32).tolist()
        self.dists = [np.array(json.loads(s), dtype=np.float32) for s in self.df["dist_5bin"]]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            img_tensor = self.transform(im)

        return {
            "image": img_tensor,
            "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
            "norm_score": torch.tensor(self.norm_scores[idx], dtype=torch.float32),
            "raw_score": torch.tensor(self.raw_scores[idx], dtype=torch.float32),
            "scale_min": torch.tensor(self.scale_mins[idx], dtype=torch.float32),
            "scale_max": torch.tensor(self.scale_maxs[idx], dtype=torch.float32),
            "has_cont": torch.tensor(self.has_cont[idx], dtype=torch.float32),
            "bin_label": torch.tensor(self.bin_labels[idx], dtype=torch.float32),
            "dist_5bin": torch.tensor(self.dists[idx], dtype=torch.float32),
        }


class UniBeautyNet(nn.Module):
    """
    多源多范式统一颜值预测网络 (UniBeautyNet)。
    """

    def __init__(self, backbone_name: str, num_domains: int = 5, pretrained: bool = True):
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

        # 1. 通用无偏颜值潜变量头 (推理未知来源图片时直接使用)
        self.univ_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # 2. 数据源域嵌入 + 5 档软标签概率分布头 (LDL Head)
        self.domain_emb = nn.Embedding(num_domains, 32)
        self.ldl_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(512 + 32, 128),
            nn.GELU(),
            nn.Linear(128, 5),
        )

        # 3. 域条件仿射校准参数 (消除不同公开库评分员基准偏移)
        init_raw_alpha = math.log(math.exp(0.9) - 1.0)
        self.raw_alpha = nn.Parameter(torch.full((num_domains,), init_raw_alpha))
        self.beta = nn.Parameter(torch.zeros(num_domains))
        self.ldl_mix_logit = nn.Parameter(torch.zeros(num_domains))

        # 4. 辅助二元吸引力判别头
        self.bin_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(512, 1),
        )

        self.register_buffer("bin_anchors", torch.linspace(0.0, 1.0, 5))

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor = None):
        feat = self.backbone(x)
        h = self.neck(feat)

        # 预测头升回 FP32，彻底避免混合精度下 softmax/方差数值下溢或上溢
        h32 = h.float()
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


class ModelEMA:
    """指数移动平均权重维护器（内置非有限值保护）。"""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for p in msd.values():
            if p.dtype.is_floating_point and not torch.isfinite(p).all():
                return
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def compute_multi_paradigm_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], model: UniBeautyNet):
    """在 FP32 下计算多范式联合损失。"""
    has_cont = batch["has_cont"] > 0.5
    device = batch["image"].device
    total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

    if has_cont.any():
        y_true = batch["norm_score"][has_cont].float()
        y_cal = out["cal_score"][has_cont].float()
        y_univ = out["univ_score"][has_cont].float()
        p_true = batch["dist_5bin"][has_cont].float()
        log_p_pred = out["dist_log_probs"][has_cont].float()
        d_ids = batch["domain_id"][has_cont]

        loss_cal = F.smooth_l1_loss(y_cal, y_true, beta=0.04)
        loss_univ = F.smooth_l1_loss(y_univ, y_true, beta=0.04)
        loss_reg = loss_cal + 0.35 * loss_univ

        loss_kl = F.kl_div(log_p_pred, p_true, reduction="batchmean")

        corr_losses = []
        for d in torch.unique(d_ids):
            mask_d = d_ids == d
            if mask_d.sum() >= 4:
                pred_d = y_cal[mask_d]
                true_d = y_true[mask_d]
                vp = pred_d - pred_d.mean()
                vt = true_d - true_d.mean()
                denom = torch.sqrt((vp ** 2).sum() * (vt ** 2).sum() + 1e-8)
                if denom > 1e-5:
                    r_d = torch.clamp((vp * vt).sum() / denom, -1.0, 1.0)
                    corr_losses.append(1.0 - r_d)
        loss_corr = torch.stack(corr_losses).mean() if corr_losses else torch.tensor(0.0, device=device)

        total_loss = total_loss + 1.0 * loss_reg + 0.30 * loss_kl + 0.20 * loss_corr

    bin_lbl = batch["bin_label"].float()
    bin_weights = torch.where(has_cont, torch.full_like(bin_lbl, 0.15), torch.ones_like(bin_lbl))
    bce_raw = F.binary_cross_entropy_with_logits(out["bin_logit"].float(), bin_lbl, reduction="none")
    loss_bin = (bce_raw * bin_weights).mean()

    alpha_all = F.softplus(model.raw_alpha[:4].float()) + 0.1
    loss_cal_reg = ((alpha_all - 1.0) ** 2).mean() + (model.beta[:4].float() ** 2).mean()

    total_loss = total_loss + 0.20 * loss_bin + 0.005 * loss_cal_reg
    return total_loss


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_tta: bool = False):
    """在验证或测试集上执行推理（可选 2x 水平镜像翻转 TTA）。"""
    model.eval()
    cal_preds, univ_preds, uncert_preds, bin_probs, dist_preds = [], [], [], [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        d_ids = batch["domain_id"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out1 = model(imgs, d_ids)
            if use_tta:
                out2 = model(torch.flip(imgs, dims=[-1]), d_ids)
                cal = 0.5 * (out1["cal_score"] + out2["cal_score"])
                univ = 0.5 * (out1["univ_score"] + out2["univ_score"])
                unc = 0.5 * (out1["pred_uncertainty"] + out2["pred_uncertainty"])
                b_prob = 0.5 * (torch.sigmoid(out1["bin_logit"]) + torch.sigmoid(out2["bin_logit"]))
                d_prob = 0.5 * (out1["dist_probs"] + out2["dist_probs"])
            else:
                cal = out1["cal_score"]
                univ = out1["univ_score"]
                unc = out1["pred_uncertainty"]
                b_prob = torch.sigmoid(out1["bin_logit"])
                d_prob = out1["dist_probs"]

        cal_preds.append(cal.float().cpu().numpy())
        univ_preds.append(univ.float().cpu().numpy())
        uncert_preds.append(unc.float().cpu().numpy())
        bin_probs.append(b_prob.float().cpu().numpy())
        dist_preds.append(d_prob.float().cpu().numpy())

    return {
        "cal_norm": np.concatenate(cal_preds),
        "univ_norm": np.concatenate(univ_preds),
        "uncertainty": np.concatenate(uncert_preds),
        "bin_prob": np.concatenate(bin_probs),
        "dist_probs": np.concatenate(dist_preds, axis=0),
    }


def evaluate_predictions(df_eval: pd.DataFrame, preds: Dict[str, np.ndarray]) -> Dict:
    """按各公开数据集的原始评分量表计算评测指标 (PC, SRCC, MAE, RMSE, AUC, Acc)。"""
    res = {}
    df_tmp = df_eval.copy().reset_index(drop=True)
    df_tmp["pred_cal_norm"] = np.clip(preds["cal_norm"], 0.0, 1.0)
    df_tmp["pred_univ_norm"] = np.clip(preds["univ_norm"], 0.0, 1.0)
    df_tmp["pred_raw"] = df_tmp["scale_min"] + df_tmp["pred_cal_norm"] * (df_tmp["scale_max"] - df_tmp["scale_min"])
    df_tmp["pred_bin_prob"] = preds["bin_prob"]

    pcs = []
    for ds_name in ["scut_fbp5500", "mebeauty", "cfd3", "scut_fbp500"]:
        sub = df_tmp[df_tmp["dataset"] == ds_name]
        if len(sub) < 5:
            continue
        y_true = sub["raw_score"].values
        y_pred = sub["pred_raw"].values
        y_univ_raw = (sub["scale_min"] + sub["pred_univ_norm"] * (sub["scale_max"] - sub["scale_min"])).values
        pc = float(pearsonr(y_true, y_pred)[0])
        srcc = float(spearmanr(y_true, y_pred)[0])
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        pc_univ = float(pearsonr(y_true, y_univ_raw)[0])
        res[ds_name] = {
            "n": int(len(sub)),
            "PC": round(pc, 4),
            "SRCC": round(srcc, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "PC_universal_no_domain": round(pc_univ, 4),
        }
        pcs.append(pc)

    scut_sub = df_tmp[df_tmp["dataset"] == "scut_fbp5500"]
    if len(scut_sub) > 0:
        subgroups = {}
        for grp_key, grp_df in scut_sub.groupby(scut_sub["ethnicity"] + "_" + scut_sub["gender"]):
            if len(grp_df) >= 10:
                yt, yp = grp_df["raw_score"].values, grp_df["pred_raw"].values
                subgroups[grp_key] = {
                    "n": int(len(grp_df)),
                    "PC": round(float(pearsonr(yt, yp)[0]), 4),
                    "MAE": round(float(np.mean(np.abs(yt - yp))), 4),
                    "RMSE": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
                }
        res["scut_fbp5500_subgroups"] = subgroups

    celeb_sub = df_tmp[df_tmp["dataset"] == "celeba_attr"]
    if len(celeb_sub) >= 10:
        yb = celeb_sub["binary_label"].astype(int).values
        pb = celeb_sub["pred_bin_prob"].values
        pred_cls = (pb >= 0.5).astype(int)
        res["celeba_attr"] = {
            "n": int(len(celeb_sub)),
            "AUC": round(float(roc_auc_score(yb, pb)), 4),
            "Accuracy": round(float(accuracy_score(yb, pred_cls)), 4),
            "F1": round(float(f1_score(yb, pred_cls)), 4),
        }

    res["mean_continuous_PC"] = round(float(np.mean(pcs)), 4) if pcs else 0.0
    return res


def train_one_backbone(
    tag: str,
    backbone_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    df_val: pd.DataFrame,
    epochs: int = 12,
    lr_backbone: float = 1e-4,
    lr_head: float = 5e-4,
):
    """训练单个骨干网络，保存验证集综合表现最佳的模型权重。"""
    device = torch.device("cuda")
    print(f"\n=======================================================", flush=True)
    print(f"开始训练模型 [{tag}] | Backbone: {backbone_name} | Epochs: {epochs}", flush=True)
    print(f"=======================================================", flush=True)

    model = UniBeautyNet(backbone_name=backbone_name, num_domains=5, pretrained=True).to(device)
    ema = ModelEMA(model, decay=0.994)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": 1e-2},
            {"params": head_params, "lr": lr_head, "weight_decay": 5e-3},
        ]
    )

    total_steps = epochs * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_ckpt = os.path.join(CKPT_DIR, f"unibeauty_{tag}_best.pt")
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        valid_steps = 0
        for step, batch in enumerate(train_loader, start=1):
            imgs = batch["image"].to(device, non_blocking=True)
            d_ids = batch["domain_id"].to(device, non_blocking=True)
            batch_gpu = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs, d_ids)
            loss = compute_multi_paradigm_loss(out, batch_gpu, model)

            if not torch.isfinite(loss):
                continue

            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if scaler.get_scale() >= old_scale:
                ema.update(model)

            running_loss += float(loss.item())
            valid_steps += 1
            if step == len(train_loader) // 2:
                print(
                    f"  [{tag}] Epoch {epoch:02d} step {step}/{len(train_loader)} | avg_loss={running_loss/valid_steps:.4f}",
                    flush=True,
                )

        avg_loss = running_loss / max(1, valid_steps)
        preds_ema = predict_loader(ema.ema, val_loader, device, use_tta=False)
        metrics_ema = evaluate_predictions(df_val, preds_ema)
        preds_cur = predict_loader(model, val_loader, device, use_tta=False)
        metrics_cur = evaluate_predictions(df_val, preds_cur)

        if metrics_ema["mean_continuous_PC"] >= metrics_cur["mean_continuous_PC"]:
            val_metrics = metrics_ema
            chosen_state = copy.deepcopy(ema.ema.state_dict())
            src_tag = "EMA"
        else:
            val_metrics = metrics_cur
            chosen_state = copy.deepcopy(model.state_dict())
            src_tag = "RAW"

        scut_pc = val_metrics.get("scut_fbp5500", {}).get("PC", 0.0)
        meb_pc = val_metrics.get("mebeauty", {}).get("PC", 0.0)
        cfd_pc = val_metrics.get("cfd3", {}).get("PC", 0.0)
        scut500_pc = val_metrics.get("scut_fbp500", {}).get("PC", 0.0)
        celeb_auc = val_metrics.get("celeba_attr", {}).get("AUC", 0.0)
        sel_score = 0.55 * val_metrics["mean_continuous_PC"] + 0.25 * scut_pc + 0.20 * meb_pc

        dt = time.time() - t0
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] {dt:4.1f}s | loss={avg_loss:.4f} ({src_tag}) | "
            f"MeanPC={val_metrics['mean_continuous_PC']:.4f} | SCUT5500={scut_pc:.4f} | "
            f"MEBeauty={meb_pc:.4f} | SCUT500={scut500_pc:.4f} | CFD3={cfd_pc:.4f} | CelebA_AUC={celeb_auc:.4f}",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "source": src_tag,
            "val_metrics": val_metrics,
        })

        if sel_score > best_score:
            best_score = sel_score
            torch.save(
                {
                    "tag": tag,
                    "backbone_name": backbone_name,
                    "epoch": epoch,
                    "state_dict": chosen_state,
                    "val_metrics": val_metrics,
                },
                best_ckpt,
            )

    return best_ckpt, history


def main():
    seed_everything(42)
    manifest_path = os.path.join(DATA_DIR, "unified_manifest.csv")
    shutil.copy2(manifest_path, os.path.join(WORK_DIR, "unified_manifest.csv"))
    df = pd.read_csv(manifest_path)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    print(f"加载统一清单: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}", flush=True)

    train_ds = UnifiedBeautyDataset(df_train, img_size=224, is_train=True)
    val_ds = UnifiedBeautyDataset(df_val, img_size=224, is_train=False)
    test_ds = UnifiedBeautyDataset(df_test, img_size=224, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=48, shuffle=True, num_workers=2, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True
    )

    convnext_name = resolve_backbone_name([
        "convnext_small.fb_in22k_ft_in1k",
        "convnext_small.in12k_ft_in1k",
        "convnext_small",
    ])
    swin_name = resolve_backbone_name([
        "swin_small_patch4_window7_224.ms_in22k_ft_in1k",
        "swin_small_patch4_window7_224",
        "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    ])

    configs = [
        ("convnext_small", convnext_name, 12, 1e-4, 5e-4),
        ("swin_small", swin_name, 12, 1e-4, 5e-4),
    ]

    device = torch.device("cuda")
    all_histories = {}
    test_preds_by_model = {}
    test_reports = {}

    for tag, bname, ep, lr_b, lr_h in configs:
        ckpt_path, hist = train_one_backbone(
            tag=tag,
            backbone_name=bname,
            train_loader=train_loader,
            val_loader=val_loader,
            df_val=df_val,
            epochs=ep,
            lr_backbone=lr_b,
            lr_head=lr_h,
        )
        all_histories[tag] = hist

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        best_model = UniBeautyNet(backbone_name=bname, num_domains=5, pretrained=False).to(device)
        best_model.load_state_dict(ckpt["state_dict"])
        preds_test = predict_loader(best_model, test_loader, device, use_tta=True)
        test_preds_by_model[tag] = preds_test
        rep = evaluate_predictions(df_test, preds_test)
        test_reports[tag] = rep
        print(f"\n>>> [{tag}] (best epoch={ckpt['epoch']}) 独立测试集 (2x TTA) 评估结果:\n", json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

        del best_model
        torch.cuda.empty_cache()

    ens_preds = {
        k: 0.5 * test_preds_by_model["convnext_small"][k] + 0.5 * test_preds_by_model["swin_small"][k]
        for k in test_preds_by_model["convnext_small"]
    }
    ens_report = evaluate_predictions(df_test, ens_preds)
    test_reports["unibeauty_ensemble"] = ens_report
    print("\n=======================================================", flush=True)
    print(">>> [UniBeauty-Ensemble (ConvNeXt-Small + Swin-Small)] 最终独立测试集结果:", flush=True)
    print(json.dumps(ens_report, ensure_ascii=False, indent=2), flush=True)
    print("=======================================================", flush=True)

    df_out = df_test.copy()
    df_out["pred_norm_convnext"] = np.round(test_preds_by_model["convnext_small"]["cal_norm"], 5)
    df_out["pred_norm_swin"] = np.round(test_preds_by_model["swin_small"]["cal_norm"], 5)
    df_out["pred_norm_ensemble"] = np.round(np.clip(ens_preds["cal_norm"], 0.0, 1.0), 5)
    df_out["pred_score_10"] = np.round(np.clip(ens_preds["univ_norm"], 0.0, 1.0) * 10.0, 3)
    df_out["pred_raw_ensemble"] = np.round(
        df_out["scale_min"] + df_out["pred_norm_ensemble"] * (df_out["scale_max"] - df_out["scale_min"]), 4
    )
    df_out["pred_uncertainty"] = np.round(ens_preds["uncertainty"], 4)
    df_out["pred_attractive_prob"] = np.round(ens_preds["bin_prob"], 4)
    df_out.to_csv(os.path.join(WORK_DIR, "test_predictions.csv"), index=False)

    final_summary = {
        "models_trained": {c[0]: c[1] for c in configs},
        "histories": all_histories,
        "test_reports": test_reports,
    }
    with open(os.path.join(WORK_DIR, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
