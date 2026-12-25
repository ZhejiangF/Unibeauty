"""
Unibeauty v2 双阶段训练与知识蒸馏管线：
Phase 1: 训练 FaRL-Base (20M 人脸基础模型) + ConvNeXt-Tiny-384 双向交叉注意力 Teacher (8 Epochs)
         启用 5 关键点旋转对齐 384x384、4 维干扰正交解耦、33-bin 连续高斯核分布 (EMD + KL)。
Phase 2: 缓存 Teacher 软目标，高速知识蒸馏训练轻量化 MobileNetV4-Conv-Medium-384 Student (14 Epochs)。
Phase 3: 在全部 1,932 张独立测试集上对比评测 v1 vs v2 Teacher vs v2 Distilled Student，测速并导出 FP16 权重。
"""

import copy
import json
import math
import os
import random
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, "/content")
from unibeauty_v2_model import UniBeautyV2Student, UniBeautyV2Teacher

DATA_DIR = "/content/fbp_v2"
WORK_DIR = "/content/fbp_v2_project"
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
FARL_CKPT = "/content/pretrained/FaRL-Base-Patch16-LAIONFace20M-ep64.pth"

# CLIP/FaRL 归一化 vs ImageNet 归一化
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
INET_MEAN, INET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AlignedV2Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = True, kd_cache: dict = None):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.kd_cache = kd_cache
        if is_train:
            self.geom_aug = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.015),
                transforms.ToTensor(),
            ])
        else:
            self.geom_aug = transforms.ToTensor()

        self.norm_clip = transforms.Normalize(CLIP_MEAN, CLIP_STD)
        self.norm_inet = transforms.Normalize(INET_MEAN, INET_STD)

        self.paths = self.df["aligned_path"].tolist()
        self.sample_ids = self.df["sample_id"].tolist()
        self.domain_ids = self.df["domain_id"].astype(int).tolist()
        self.norm_scores = self.df["norm_score"].astype(np.float32).tolist()
        self.raw_scores = self.df["raw_score"].astype(np.float32).tolist()
        self.has_cont = self.df["has_continuous"].astype(np.float32).tolist()
        self.bin_labels = self.df["binary_label"].astype(np.float32).tolist()
        self.dists = [np.array(json.loads(s), dtype=np.float32) for s in self.df["dist_33bin"]]
        self.geoms = [np.array(json.loads(s), dtype=np.float32) for s in self.df["geom_feat"]]
        self.nuis = self.df[["light_quality", "pose_dev", "occlusion_proxy", "age_proxy"]].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            if im.size != (384, 384):
                im = im.resize((384, 384), Image.Resampling.BICUBIC)
            t = self.geom_aug(im)

        item = {
            "sample_id": self.sample_ids[idx],
            "x_clip": self.norm_clip(t),
            "x_inet": self.norm_inet(t),
            "geom": torch.tensor(self.geoms[idx], dtype=torch.float32),
            "nuis": torch.tensor(self.nuis[idx], dtype=torch.float32),
            "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
            "norm_score": torch.tensor(self.norm_scores[idx], dtype=torch.float32),
            "has_cont": torch.tensor(self.has_cont[idx], dtype=torch.float32),
            "bin_label": torch.tensor(self.bin_labels[idx], dtype=torch.float32),
            "dist_33": torch.tensor(self.dists[idx], dtype=torch.float32),
        }
        if self.kd_cache is not None:
            sid = self.sample_ids[idx]
            kd = self.kd_cache[sid]
            item["kd_feat"] = torch.tensor(kd["feat"], dtype=torch.float32)
            item["kd_dist"] = torch.tensor(kd["dist"], dtype=torch.float32)
            item["kd_univ"] = torch.tensor(kd["univ"], dtype=torch.float32)
            item["kd_bone"] = torch.tensor(kd["bone"], dtype=torch.float32)
        return item


def emd_1d_loss(p_pred: torch.Tensor, p_true: torch.Tensor) -> torch.Tensor:
    """1D Earth Mover's Distance (Wasserstein-2 CDF 损失)，显式惩罚有序评分距离误差。"""
    cdf_pred = torch.cumsum(p_pred, dim=-1)
    cdf_true = torch.cumsum(p_true, dim=-1)
    return ((cdf_pred - cdf_true) ** 2).mean(dim=-1).mean()


def orthogonality_loss(z_face: torch.Tensor, z_nuis: torch.Tensor) -> torch.Tensor:
    """批内交叉协方差正交解耦损失，驱使骨相表征 z_face 与拍摄干扰表征 z_nuis 统计独立。"""
    if z_face.size(0) < 4:
        return torch.tensor(0.0, device=z_face.device)
    zf = F.normalize(z_face - z_face.mean(dim=0, keepdim=True), dim=0)
    zn = F.normalize(z_nuis - z_nuis.mean(dim=0, keepdim=True), dim=0)
    cc = zf.T @ zn  # (256, 128)
    return (cc ** 2).mean()


def compute_v2_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], head_module, is_kd: bool = False):
    has_cont = batch["has_cont"] > 0.5
    device = batch["x_inet"].device
    total = torch.tensor(0.0, device=device, dtype=torch.float32)

    if has_cont.any():
        yt = batch["norm_score"][has_cont].float()
        y_cal = out["cal_score"][has_cont].float()
        y_univ = out["univ_score"][has_cont].float()
        y_bone = out["bone_score"][has_cont].float()
        pt = batch["dist_33"][has_cont].float()
        pp = out["dist_probs"][has_cont].float()
        lpp = out["dist_log_probs"][has_cont].float()
        d_ids = batch["domain_id"][has_cont]

        loss_reg = (
            F.smooth_l1_loss(y_cal, yt, beta=0.035)
            + 0.40 * F.smooth_l1_loss(y_univ, yt, beta=0.035)
            + 0.25 * F.smooth_l1_loss(y_bone, yt, beta=0.05)
        )
        loss_emd = emd_1d_loss(pp, pt)
        loss_kl = F.kl_div(lpp, pt, reduction="batchmean")

        corr_ls = []
        for d in torch.unique(d_ids):
            md = d_ids == d
            if md.sum() >= 4:
                vp = y_cal[md] - y_cal[md].mean()
                vt = yt[md] - yt[md].mean()
                den = torch.sqrt((vp ** 2).sum() * (vt ** 2).sum() + 1e-8)
                if den > 1e-5:
                    corr_ls.append(1.0 - torch.clamp((vp * vt).sum() / den, -1.0, 1.0))
        loss_corr = torch.stack(corr_ls).mean() if corr_ls else torch.tensor(0.0, device=device)

        total = total + loss_reg + 1.2 * loss_emd + 0.15 * loss_kl + 0.22 * loss_corr

    # 拍摄干扰 4 维显式回归 + 骨相/干扰正交解耦约束
    loss_nuis = F.smooth_l1_loss(out["nuis_pred"].float(), batch["nuis"].float(), beta=0.05)
    loss_ortho = orthogonality_loss(out["z_face"].float(), out["z_nuis"].float())

    # 二元吸引力辅助损失
    bl = batch["bin_label"].float()
    bw = torch.where(has_cont, torch.full_like(bl, 0.15), torch.ones_like(bl))
    loss_bin = (F.binary_cross_entropy_with_logits(out["bin_logit"].float(), bl, reduction="none") * bw).mean()

    alpha_all = F.softplus(head_module.raw_alpha[:4].float()) + 0.1
    cal_reg = ((alpha_all - 1.0) ** 2).mean() + (head_module.beta[:4].float() ** 2).mean()

    total = total + 0.18 * loss_nuis + 0.25 * loss_ortho + 0.18 * loss_bin + 0.005 * cal_reg

    # 知识蒸馏损失项 (仅 Student 训练开启)
    if is_kd:
        cos_f = 1.0 - F.cosine_similarity(out["fused_feat"].float(), batch["kd_feat"].float(), dim=-1).mean()
        mse_f = F.mse_loss(out["fused_feat"].float(), batch["kd_feat"].float())
        kd_emd = emd_1d_loss(out["dist_probs"].float(), batch["kd_dist"].float())
        kd_kl = F.kl_div(out["dist_log_probs"].float(), batch["kd_dist"].float(), reduction="batchmean")
        kd_sc = F.smooth_l1_loss(out["univ_score"].float(), batch["kd_univ"].float(), beta=0.03) + \
                F.smooth_l1_loss(out["bone_score"].float(), batch["kd_bone"].float(), beta=0.03)
        total = total + 0.35 * cos_f + 0.08 * mse_f + 0.8 * kd_emd + 0.20 * kd_kl + 0.45 * kd_sc

    return total


@torch.no_grad()
def predict_model(model, loader, device, is_teacher=True, use_tta=False):
    model.eval()
    cal_ls, univ_ls, bone_ls, unc_ls, bin_ls, dist_ls, feat_ls, sids = [], [], [], [], [], [], [], []
    for b in loader:
        xi = b["x_inet"].to(device, non_blocking=True)
        g = b["geom"].to(device, non_blocking=True)
        d = b["domain_id"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if is_teacher:
                xc = b["x_clip"].to(device, non_blocking=True)
                o1 = model(xc, xi, g, d)
                if use_tta:
                    o2 = model(torch.flip(xc, [-1]), torch.flip(xi, [-1]), g, d)
            else:
                o1 = model(xi, g, d)
                if use_tta:
                    o2 = model(torch.flip(xi, [-1]), g, d)

        if use_tta:
            cal = 0.5 * (o1["cal_score"] + o2["cal_score"])
            univ = 0.5 * (o1["univ_score"] + o2["univ_score"])
            bone = 0.5 * (o1["bone_score"] + o2["bone_score"])
            unc = 0.5 * (o1["pred_uncertainty"] + o2["pred_uncertainty"])
            bp = 0.5 * (torch.sigmoid(o1["bin_logit"]) + torch.sigmoid(o2["bin_logit"]))
            dp = 0.5 * (o1["dist_probs"] + o2["dist_probs"])
            ft = 0.5 * (o1["fused_feat"] + o2["fused_feat"])
        else:
            cal, univ, bone, unc = o1["cal_score"], o1["univ_score"], o1["bone_score"], o1["pred_uncertainty"]
            bp = torch.sigmoid(o1["bin_logit"])
            dp = o1["dist_probs"]
            ft = o1["fused_feat"]

        cal_ls.append(cal.float().cpu().numpy())
        univ_ls.append(univ.float().cpu().numpy())
        bone_ls.append(bone.float().cpu().numpy())
        unc_ls.append(unc.float().cpu().numpy())
        bin_ls.append(bp.float().cpu().numpy())
        dist_ls.append(dp.float().cpu().numpy())
        feat_ls.append(ft.float().cpu().numpy())
        sids.extend(b["sample_id"])

    return {
        "sample_ids": sids,
        "cal_norm": np.concatenate(cal_ls),
        "univ_norm": np.concatenate(univ_ls),
        "bone_norm": np.concatenate(bone_ls),
        "uncertainty": np.concatenate(unc_ls),
        "bin_prob": np.concatenate(bin_ls),
        "dist_33": np.concatenate(dist_ls, axis=0),
        "fused_feat": np.concatenate(feat_ls, axis=0),
    }


def evaluate_preds(df_eval: pd.DataFrame, preds: dict) -> dict:
    res = {}
    dft = df_eval.copy().reset_index(drop=True)
    dft["p_cal"] = np.clip(preds["cal_norm"], 0.0, 1.0)
    dft["p_univ"] = np.clip(preds["univ_norm"], 0.0, 1.0)
    dft["p_raw"] = dft["scale_min"] + dft["p_cal"] * (dft["scale_max"] - dft["scale_min"])
    dft["p_bin"] = preds["bin_prob"]

    pcs = []
    for ds_name in ["scut_fbp5500", "mebeauty", "cfd3", "scut_fbp500"]:
        sub = dft[dft["dataset"] == ds_name]
        if len(sub) < 5:
            continue
        yt, yp = sub["raw_score"].values, sub["p_raw"].values
        yu = (sub["scale_min"] + sub["p_univ"] * (sub["scale_max"] - sub["scale_min"])).values
        pc = float(pearsonr(yt, yp)[0])
        srcc = float(spearmanr(yt, yp)[0])
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        res[ds_name] = {
            "n": int(len(sub)),
            "PC": round(pc, 4),
            "SRCC": round(srcc, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "PC_universal": round(float(pearsonr(yt, yu)[0]), 4),
        }
        pcs.append(pc)

    cs = dft[dft["dataset"] == "celeba_attr"]
    if len(cs) >= 10:
        yb, pb = cs["binary_label"].astype(int).values, cs["p_bin"].values
        pc_b = (pb >= 0.5).astype(int)
        res["celeba_attr"] = {
            "n": int(len(cs)),
            "AUC": round(float(roc_auc_score(yb, pb)), 4),
            "Accuracy": round(float(accuracy_score(yb, pc_b)), 4),
            "F1": round(float(f1_score(yb, pc_b)), 4),
        }
    res["mean_continuous_PC"] = round(float(np.mean(pcs)), 4) if pcs else 0.0
    return res


def ema_update(ema_model, model, decay=0.994):
    with torch.no_grad():
        msd = model.state_dict()
        for p in msd.values():
            if p.dtype.is_floating_point and not torch.isfinite(p).all():
                return
        for k, v in ema_model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(msd[k].detach(), alpha=1.0 - decay)
            else:
                v.copy_(msd[k])


def train_teacher(df_train, df_val, df_test, device):
    print("\n=================================================================", flush=True)
    print("PHASE 1: 训练 Unibeauty v2 Teacher (FaRL-Base + ConvNeXt-Tiny-384 + Cross-Attn)", flush=True)
    print("=================================================================", flush=True)

    tr_ds = AlignedV2Dataset(df_train, is_train=True)
    va_ds = AlignedV2Dataset(df_val, is_train=False)
    te_ds = AlignedV2Dataset(df_test, is_train=False)

    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = UniBeautyV2Teacher(farl_ckpt=FARL_CKPT).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    farl_p = list(model.farl.parameters())
    conv_p = list(model.conv_net.parameters())
    seen_ids = {id(p) for p in farl_p + conv_p}
    head_p = [p for p in model.parameters() if id(p) not in seen_ids]

    epochs = 8
    grad_accum = 2
    optimizer = torch.optim.AdamW([
        {"params": farl_p, "lr": 2.5e-5, "weight_decay": 0.02},
        {"params": conv_p, "lr": 1.0e-4, "weight_decay": 0.01},
        {"params": head_p, "lr": 4.0e-4, "weight_decay": 0.005},
    ])
    total_opt_steps = (len(tr_loader) // grad_accum) * epochs
    warm_steps = max(20, total_opt_steps // 10)

    def lr_fn(s):
        if s < warm_steps:
            return float(s + 1) / float(warm_steps)
        prog = float(s - warm_steps) / float(max(1, total_opt_steps - warm_steps))
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    scaler = torch.amp.GradScaler("cuda")

    best_sel = -1.0
    best_ckpt = os.path.join(CKPT_DIR, "unibeauty_v2_teacher_best.pt")
    hist = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, v_steps = 0.0, 0
        for step, batch in enumerate(tr_loader, start=1):
            bg = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(bg["x_clip"], bg["x_inet"], bg["geom"], bg["domain_id"])
            loss = compute_v2_loss(out, bg, model.head, is_kd=False) / grad_accum
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            run_loss += float(loss.item() * grad_accum)
            v_steps += 1
            if step % grad_accum == 0 or step == len(tr_loader):
                old_s = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if scaler.get_scale() >= old_s:
                    ema_update(ema, model, decay=0.992)

        avg_l = run_loss / max(1, v_steps)
        m_ema = evaluate_preds(df_val, predict_model(ema, va_loader, device, is_teacher=True, use_tta=False))
        m_raw = evaluate_preds(df_val, predict_model(model, va_loader, device, is_teacher=True, use_tta=False))
        if m_ema["mean_continuous_PC"] >= m_raw["mean_continuous_PC"]:
            vm, chosen_sd, tag = m_ema, copy.deepcopy(ema.state_dict()), "EMA"
        else:
            vm, chosen_sd, tag = m_raw, copy.deepcopy(model.state_dict()), "RAW"

        sc55 = vm["scut_fbp5500"]["PC"]
        meb = vm["mebeauty"]["PC"]
        cfd = vm["cfd3"]["PC"]
        sc50 = vm["scut_fbp500"]["PC"]
        auc = vm.get("celeba_attr", {}).get("AUC", 0.0)
        sel = 0.5 * vm["mean_continuous_PC"] + 0.25 * sc55 + 0.25 * meb
        print(
            f"[Teacher Ep {ep:02d}/{epochs:02d}] {time.time()-t0:5.1f}s | loss={avg_l:.4f} ({tag}) | "
            f"MeanPC={vm['mean_continuous_PC']:.4f} | SCUT55={sc55:.4f} | MEB={meb:.4f} | SCUT500={sc50:.4f} | CFD3={cfd:.4f} | AUC={auc:.4f}",
            flush=True,
        )
        hist.append({"epoch": ep, "loss": round(avg_l, 5), "source": tag, "val": vm})
        if sel > best_sel:
            best_sel = sel
            torch.save({"epoch": ep, "state_dict": chosen_sd, "val": vm}, best_ckpt)

    # 加载最佳 Teacher 评测测试集 + 测速 + 缓存训练集软目标
    ckpt_b = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_b["state_dict"])
    t_inf = time.time()
    te_preds = predict_model(model, te_loader, device, is_teacher=True, use_tta=True)
    te_ms = (time.time() - t_inf) / len(df_test) * 1000.0
    te_rep = evaluate_preds(df_test, te_preds)
    te_rep["gpu_ms_per_img_2xtta"] = round(te_ms, 2)
    print(f"\n>>> [v2 Teacher] (best ep={ckpt_b['epoch']}) 测试集 (2x TTA, {te_ms:.2f}ms/img):\n", json.dumps(te_rep, ensure_ascii=False, indent=2), flush=True)

    # 缓存训练集 Teacher 软目标供 Student 高速蒸馏
    tr_eval_loader = DataLoader(AlignedV2Dataset(df_train, is_train=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    tr_soft = predict_model(model, tr_eval_loader, device, is_teacher=True, use_tta=True)
    kd_cache = {}
    for i, sid in enumerate(tr_soft["sample_ids"]):
        kd_cache[sid] = {
            "feat": tr_soft["fused_feat"][i].astype(np.float16),
            "dist": tr_soft["dist_33"][i].astype(np.float16),
            "univ": float(tr_soft["univ_norm"][i]),
            "bone": float(tr_soft["bone_norm"][i]),
        }

    # 导出紧凑 FP16 Teacher 权重
    sd_fp16 = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in ckpt_b["state_dict"].items()}
    fp16_path = os.path.join(CKPT_DIR, "unibeauty_v2_teacher_fp16.pt")
    torch.save({"epoch": ckpt_b["epoch"], "conv_backbone": model.conv_backbone_name, "state_dict": sd_fp16}, fp16_path)
    print(f"已导出 Teacher FP16: {os.path.getsize(fp16_path)/1e6:.2f} MB", flush=True)

    del model, ema
    torch.cuda.empty_cache()
    return kd_cache, te_rep, te_preds, hist


def train_student(df_train, df_val, df_test, kd_cache, device):
    print("\n=================================================================", flush=True)
    print("PHASE 2: 知识蒸馏训练轻量高速 v2 Student (MobileNetV4-Conv-Medium @ 384x384)", flush=True)
    print("=================================================================", flush=True)

    tr_ds = AlignedV2Dataset(df_train, is_train=True, kd_cache=kd_cache)
    va_ds = AlignedV2Dataset(df_val, is_train=False)
    te_ds = AlignedV2Dataset(df_test, is_train=False)

    tr_loader = DataLoader(tr_ds, batch_size=48, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    model = UniBeautyV2Student().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    epochs = 14
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    warm_steps = len(tr_loader)

    def lr_fn(s):
        if s < warm_steps:
            return float(s + 1) / float(warm_steps)
        prog = float(s - warm_steps) / float(max(1, total_steps - warm_steps))
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    scaler = torch.amp.GradScaler("cuda")

    best_sel = -1.0
    best_ckpt = os.path.join(CKPT_DIR, "unibeauty_v2_student_best.pt")
    hist = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, v_steps = 0.0, 0
        for batch in tr_loader:
            bg = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(bg["x_inet"], bg["geom"], bg["domain_id"])
            loss = compute_v2_loss(out, bg, model.head, is_kd=True)
            if not torch.isfinite(loss):
                continue
            old_s = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if scaler.get_scale() >= old_s:
                ema_update(ema, model, decay=0.992)
            run_loss += float(loss.item())
            v_steps += 1

        avg_l = run_loss / max(1, v_steps)
        m_ema = evaluate_preds(df_val, predict_model(ema, va_loader, device, is_teacher=False, use_tta=False))
        m_raw = evaluate_preds(df_val, predict_model(model, va_loader, device, is_teacher=False, use_tta=False))
        if m_ema["mean_continuous_PC"] >= m_raw["mean_continuous_PC"]:
            vm, chosen_sd, tag = m_ema, copy.deepcopy(ema.state_dict()), "EMA"
        else:
            vm, chosen_sd, tag = m_raw, copy.deepcopy(model.state_dict()), "RAW"

        sc55 = vm["scut_fbp5500"]["PC"]
        meb = vm["mebeauty"]["PC"]
        cfd = vm["cfd3"]["PC"]
        sc50 = vm["scut_fbp500"]["PC"]
        auc = vm.get("celeba_attr", {}).get("AUC", 0.0)
        sel = 0.5 * vm["mean_continuous_PC"] + 0.25 * sc55 + 0.25 * meb
        print(
            f"[Student Ep {ep:02d}/{epochs:02d}] {time.time()-t0:5.1f}s | loss={avg_l:.4f} ({tag}) | "
            f"MeanPC={vm['mean_continuous_PC']:.4f} | SCUT55={sc55:.4f} | MEB={meb:.4f} | SCUT500={sc50:.4f} | CFD3={cfd:.4f} | AUC={auc:.4f}",
            flush=True,
        )
        hist.append({"epoch": ep, "loss": round(avg_l, 5), "source": tag, "val": vm})
        if sel > best_sel:
            best_sel = sel
            torch.save({"epoch": ep, "backbone_name": model.backbone_name, "state_dict": chosen_sd, "val": vm}, best_ckpt)

    ckpt_b = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_b["state_dict"])
    t_inf = time.time()
    te_preds = predict_model(model, te_loader, device, is_teacher=False, use_tta=True)
    te_ms = (time.time() - t_inf) / len(df_test) * 1000.0
    te_rep = evaluate_preds(df_test, te_preds)
    te_rep["gpu_ms_per_img_2xtta"] = round(te_ms, 2)
    print(f"\n>>> [v2 Distilled Student] (best ep={ckpt_b['epoch']}) 测试集 (2x TTA, {te_ms:.2f}ms/img):\n", json.dumps(te_rep, ensure_ascii=False, indent=2), flush=True)

    sd_fp16 = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in ckpt_b["state_dict"].items()}
    fp16_path = os.path.join(CKPT_DIR, "unibeauty_v2_student_fp16.pt")
    torch.save({"epoch": ckpt_b["epoch"], "backbone_name": model.backbone_name, "state_dict": sd_fp16}, fp16_path)
    print(f"已导出 Student FP16: {os.path.getsize(fp16_path)/1e6:.2f} MB", flush=True)
    return te_rep, te_preds, hist


def main():
    seed_everything(42)
    device = torch.device("cuda")
    df = pd.read_csv(os.path.join(DATA_DIR, "unified_v2_manifest.csv"))
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"加载 Unibeauty v2 对齐清单 (384x384): train={len(df_train)}, val={len(df_val)}, test={len(df_test)}", flush=True)

    kd_cache, t_rep, t_preds, t_hist = train_teacher(df_train, df_val, df_test, device)
    s_rep, s_preds, s_hist = train_student(df_train, df_val, df_test, kd_cache, device)

    report = {
        "v1_baseline_ensemble": {
            "scut_fbp5500": {"PC": 0.9281, "SRCC": 0.9191, "MAE": 0.1937, "RMSE": 0.2588},
            "mebeauty": {"PC": 0.7760, "SRCC": 0.7451, "MAE": 0.6870, "RMSE": 0.8878},
            "scut_fbp500": {"PC": 0.9133, "MAE": 0.1986, "RMSE": 0.2578},
            "cfd3": {"PC": 0.6772, "MAE": 0.4475, "RMSE": 0.5236},
            "celeba_attr": {"AUC": 0.9015, "Accuracy": 0.8400},
            "mean_continuous_PC": 0.8236,
        },
        "v2_teacher_farl_convnext_xattn": t_rep,
        "v2_student_mobilenetv4_distilled": s_rep,
        "teacher_history": t_hist,
        "student_history": s_hist,
    }
    with open(os.path.join(WORK_DIR, "training_v2_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 保存测试集明细 (含综合分 vs 骨相基准分对比)
    df_out = df_test[["dataset", "sample_id", "raw_score", "scale_min", "scale_max", "light_quality", "pose_dev", "occlusion_proxy"]].copy()
    df_out["t_score_10"] = np.round(np.clip(t_preds["univ_norm"], 0, 1) * 10, 3)
    df_out["t_bone_10"] = np.round(np.clip(t_preds["bone_norm"], 0, 1) * 10, 3)
    df_out["t_unc_10"] = np.round(t_preds["uncertainty"] * 10, 3)
    df_out["s_score_10"] = np.round(np.clip(s_preds["univ_norm"], 0, 1) * 10, 3)
    df_out["s_bone_10"] = np.round(np.clip(s_preds["bone_norm"], 0, 1) * 10, 3)
    df_out["s_unc_10"] = np.round(s_preds["uncertainty"] * 10, 3)
    df_out.to_csv(os.path.join(WORK_DIR, "test_v2_predictions.csv"), index=False)
    print("\n=== Unibeauty v2 全流程训练与知识蒸馏圆满完成 ===", flush=True)


if __name__ == "__main__":
    main()
