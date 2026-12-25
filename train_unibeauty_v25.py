"""
Unibeauty v2.5 联合微调脚本（方案 1 + 方案 2）：
- 方案 1（画质不变性与清晰/模糊一致性）：
  * 训练期施加随机光学失焦模糊、低清下采样放大（模拟老港星胶片/远景截图）与 JPEG 压缩退化，标签严格保持不变
  * 引入双视图 EMA 一致性损失：强迫模糊/低清图的分数、33-bin 分布及骨相特征 z_face 与高清原图一致
  * 5 维干扰解耦分支新增 Laplacian 清晰度维度，与 z_face 正交解耦，彻底消除“高清照虚高、糊图掉分”
- 方案 2（48 维稠密 3D 五官/脸型几何锚定）：
  * 接入 MediaPipe 478 点提取的 48 维三庭五眼/下颌轮廓/眼鼻唇比例/左右对称几何向量
  * 通过 geom_anchor 残差门控直接锚定至 z_face，让打分核心聚焦于真实五官与脸型结构
- 评测：在全部 1,932 张独立测试集上同步评测【高清原图】、【失焦模糊 (r=3.0)】与【低清截图 (112px->384px)】三套指标，
  直接定量检验画质不变性。
"""

import copy
import io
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
from PIL import Image, ImageFilter
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, "/content")
from face_geometry import GEOM_DIM_V25, compute_sharpness_proxy
from unibeauty_v2_model import UniBeautyV2Teacher

DATA_DIR = "/content/fbp_v2"
WORK_DIR = "/content/fbp_v25_project"
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
FARL_CKPT = "/content/pretrained/FaRL-Base-Patch16-LAIONFace20M-ep64.pth"

CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
INET_MEAN, INET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def degrade_photo(pil_rgb: Image.Image, mode: str = "random") -> Image.Image:
    """对输入 384x384 人脸施加真实拍摄退化（失焦模糊 / 低分辨率老图 / JPEG 压缩），不改变五官与脸型几何。"""
    im = pil_rgb
    if mode == "blur3":
        return im.filter(ImageFilter.GaussianBlur(radius=3.0))
    if mode == "lowres112":
        return im.resize((112, 112), Image.Resampling.BILINEAR).resize((384, 384), Image.Resampling.BICUBIC)

    # 随机组合真实退化
    kind = random.choice(["blur", "lowres", "jpeg", "blur_jpeg", "lowres_blur"])
    if kind in ("blur", "blur_jpeg"):
        r = random.uniform(0.8, 3.6)
        im = im.filter(ImageFilter.GaussianBlur(radius=r))
    if kind in ("lowres", "lowres_blur"):
        s = random.choice([72, 96, 112, 144, 176])
        im = im.resize((s, s), Image.Resampling.BILINEAR).resize((384, 384), Image.Resampling.BICUBIC)
        if kind == "lowres_blur":
            im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.8)))
    if kind in ("jpeg", "blur_jpeg"):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=random.randint(18, 55))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    return im


class V25Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = True, dual_view: bool = False, eval_degrade: str = "none"):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.dual_view = dual_view
        self.eval_degrade = eval_degrade

        self.color_aug = transforms.ColorJitter(brightness=0.14, contrast=0.14, saturation=0.14, hue=0.02)
        self.to_t = transforms.ToTensor()
        self.norm_clip = transforms.Normalize(CLIP_MEAN, CLIP_STD)
        self.norm_inet = transforms.Normalize(INET_MEAN, INET_STD)

        self.paths = self.df["aligned_path"].tolist()
        self.sample_ids = self.df["sample_id"].tolist()
        self.domain_ids = self.df["domain_id"].astype(int).tolist()
        self.norm_scores = self.df["norm_score"].astype(np.float32).tolist()
        self.has_cont = self.df["has_continuous"].astype(np.float32).tolist()
        self.bin_labels = self.df["binary_label"].astype(np.float32).tolist()
        self.dists = [np.array(json.loads(s), dtype=np.float32) for s in self.df["dist_33bin"]]
        self.geoms = [np.array(json.loads(s), dtype=np.float32) for s in self.df["geom_feat_48"]]
        self.nuis4 = self.df[["light_quality", "pose_dev", "occlusion_proxy", "age_proxy"]].values.astype(np.float32)
        self.sharp0 = self.df["sharpness_proxy"].astype(np.float32).tolist()

    def __len__(self):
        return len(self.df)

    def _pack_img(self, pil_im: Image.Image):
        t = self.to_t(pil_im)
        return self.norm_clip(t), self.norm_inet(t)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as raw_im:
            im_clean = raw_im.convert("RGB")
            if im_clean.size != (384, 384):
                im_clean = im_clean.resize((384, 384), Image.Resampling.BICUBIC)

        nuis_base = self.nuis4[idx]
        sharp_clean = self.sharp0[idx]

        if self.is_train:
            if random.random() < 0.5:
                im_clean = im_clean.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            im_aug = self.color_aug(im_clean)

            if self.dual_view:
                # 双视图：主分支必吃清晰/轻微增强，退化分支吃随机失焦/低清/JPEG
                im_deg = degrade_photo(im_aug, mode="random")
                sharp_deg = compute_sharpness_proxy(np.array(im_deg))
                xc_c, xi_c = self._pack_img(im_aug)
                xc_d, xi_d = self._pack_img(im_deg)
                return {
                    "sample_id": self.sample_ids[idx],
                    "x_clip": xc_c,
                    "x_inet": xi_c,
                    "x_clip_deg": xc_d,
                    "x_inet_deg": xi_d,
                    "geom": torch.tensor(self.geoms[idx], dtype=torch.float32),
                    "nuis": torch.tensor(np.append(nuis_base, sharp_clean), dtype=torch.float32),
                    "nuis_deg": torch.tensor(np.append(nuis_base, sharp_deg), dtype=torch.float32),
                    "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
                    "norm_score": torch.tensor(self.norm_scores[idx], dtype=torch.float32),
                    "has_cont": torch.tensor(self.has_cont[idx], dtype=torch.float32),
                    "bin_label": torch.tensor(self.bin_labels[idx], dtype=torch.float32),
                    "dist_33": torch.tensor(self.dists[idx], dtype=torch.float32),
                }
            else:
                # 55% 概率在单视图阶段直接施加随机模糊/低清/JPEG 退化，并实时更新清晰度干扰标签
                if random.random() < 0.55:
                    im_use = degrade_photo(im_aug, mode="random")
                    sharp_use = compute_sharpness_proxy(np.array(im_use))
                else:
                    im_use = im_aug
                    sharp_use = sharp_clean
                xc, xi = self._pack_img(im_use)
                return {
                    "sample_id": self.sample_ids[idx],
                    "x_clip": xc,
                    "x_inet": xi,
                    "geom": torch.tensor(self.geoms[idx], dtype=torch.float32),
                    "nuis": torch.tensor(np.append(nuis_base, sharp_use), dtype=torch.float32),
                    "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
                    "norm_score": torch.tensor(self.norm_scores[idx], dtype=torch.float32),
                    "has_cont": torch.tensor(self.has_cont[idx], dtype=torch.float32),
                    "bin_label": torch.tensor(self.bin_labels[idx], dtype=torch.float32),
                    "dist_33": torch.tensor(self.dists[idx], dtype=torch.float32),
                }
        else:
            im_eval = im_clean if self.eval_degrade == "none" else degrade_photo(im_clean, mode=self.eval_degrade)
            sharp_eval = sharp_clean if self.eval_degrade == "none" else compute_sharpness_proxy(np.array(im_eval))
            xc, xi = self._pack_img(im_eval)
            return {
                "sample_id": self.sample_ids[idx],
                "x_clip": xc,
                "x_inet": xi,
                "geom": torch.tensor(self.geoms[idx], dtype=torch.float32),
                "nuis": torch.tensor(np.append(nuis_base, sharp_eval), dtype=torch.float32),
                "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
                "norm_score": torch.tensor(self.norm_scores[idx], dtype=torch.float32),
                "has_cont": torch.tensor(self.has_cont[idx], dtype=torch.float32),
                "bin_label": torch.tensor(self.bin_labels[idx], dtype=torch.float32),
                "dist_33": torch.tensor(self.dists[idx], dtype=torch.float32),
            }


def emd_1d_loss(p_pred: torch.Tensor, p_true: torch.Tensor) -> torch.Tensor:
    return ((torch.cumsum(p_pred, dim=-1) - torch.cumsum(p_true, dim=-1)) ** 2).mean(dim=-1).mean()


def orthogonality_loss(z_face: torch.Tensor, z_nuis: torch.Tensor) -> torch.Tensor:
    if z_face.size(0) < 4:
        return torch.tensor(0.0, device=z_face.device)
    zf = F.normalize(z_face - z_face.mean(dim=0, keepdim=True), dim=0)
    zn = F.normalize(z_nuis - z_nuis.mean(dim=0, keepdim=True), dim=0)
    return ((zf.T @ zn) ** 2).mean()


def compute_supervised_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], nuis_target: torch.Tensor, head_module):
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
            + 0.45 * F.smooth_l1_loss(y_univ, yt, beta=0.035)
            + 0.35 * F.smooth_l1_loss(y_bone, yt, beta=0.045)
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

    loss_nuis = F.smooth_l1_loss(out["nuis_pred"].float(), nuis_target.float(), beta=0.05)
    loss_ortho = orthogonality_loss(out["z_face"].float(), out["z_nuis"].float())

    bl = batch["bin_label"].float()
    bw = torch.where(has_cont, torch.full_like(bl, 0.15), torch.ones_like(bl))
    loss_bin = (F.binary_cross_entropy_with_logits(out["bin_logit"].float(), bl, reduction="none") * bw).mean()

    alpha_all = F.softplus(head_module.raw_alpha[:4].float()) + 0.1
    cal_reg = ((alpha_all - 1.0) ** 2).mean() + (head_module.beta[:4].float() ** 2).mean()

    return total + 0.22 * loss_nuis + 0.30 * loss_ortho + 0.18 * loss_bin + 0.005 * cal_reg


def compute_consistency_loss(out_deg: Dict[str, torch.Tensor], out_clean_ref: Dict[str, torch.Tensor]) -> torch.Tensor:
    """画质一致性损失：强迫模糊/低清图与高清原图输出相同的评分、骨相分、33-bin 分布及骨相表征 z_face。"""
    l_univ = F.smooth_l1_loss(out_deg["univ_score"].float(), out_clean_ref["univ_score"].detach().float(), beta=0.015)
    l_bone = F.smooth_l1_loss(out_deg["bone_score"].float(), out_clean_ref["bone_score"].detach().float(), beta=0.015)
    l_cal = F.smooth_l1_loss(out_deg["cal_score"].float(), out_clean_ref["cal_score"].detach().float(), beta=0.015)
    l_cos = 1.0 - F.cosine_similarity(out_deg["z_face"].float(), out_clean_ref["z_face"].detach().float(), dim=-1).mean()
    l_emd = emd_1d_loss(out_deg["dist_probs"].float(), out_clean_ref["dist_probs"].detach().float())
    return 1.2 * l_univ + 1.2 * l_bone + 0.8 * l_cal + 0.35 * l_cos + 0.6 * l_emd


@torch.no_grad()
def predict_v25(model, loader, device, use_tta=False):
    model.eval()
    cal_ls, univ_ls, bone_ls, unc_ls, bin_ls, sids = [], [], [], [], [], []
    for b in loader:
        xc = b["x_clip"].to(device, non_blocking=True)
        xi = b["x_inet"].to(device, non_blocking=True)
        g = b["geom"].to(device, non_blocking=True)
        d = b["domain_id"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            o1 = model(xc, xi, g, d)
            if use_tta:
                o2 = model(torch.flip(xc, [-1]), torch.flip(xi, [-1]), g, d)
        if use_tta:
            cal = 0.5 * (o1["cal_score"] + o2["cal_score"])
            univ = 0.5 * (o1["univ_score"] + o2["univ_score"])
            bone = 0.5 * (o1["bone_score"] + o2["bone_score"])
            unc = 0.5 * (o1["pred_uncertainty"] + o2["pred_uncertainty"])
            bp = 0.5 * (torch.sigmoid(o1["bin_logit"]) + torch.sigmoid(o2["bin_logit"]))
        else:
            cal, univ, bone, unc = o1["cal_score"], o1["univ_score"], o1["bone_score"], o1["pred_uncertainty"]
            bp = torch.sigmoid(o1["bin_logit"])
        cal_ls.append(cal.float().cpu().numpy())
        univ_ls.append(univ.float().cpu().numpy())
        bone_ls.append(bone.float().cpu().numpy())
        unc_ls.append(unc.float().cpu().numpy())
        bin_ls.append(bp.float().cpu().numpy())
        sids.extend(b["sample_id"])
    return {
        "sample_ids": sids,
        "cal_norm": np.concatenate(cal_ls),
        "univ_norm": np.concatenate(univ_ls),
        "bone_norm": np.concatenate(bone_ls),
        "uncertainty": np.concatenate(unc_ls),
        "bin_prob": np.concatenate(bin_ls),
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


def ema_update(ema_model, model, decay=0.992):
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


def main():
    seed_everything(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    df = pd.read_csv(os.path.join(DATA_DIR, "unified_v25_manifest.csv"))
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"加载 Unibeauty v2.5 48D 几何清单: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}", flush=True)

    va_clean_loader = DataLoader(V25Dataset(df_val, is_train=False, eval_degrade="none"), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    va_blur_loader = DataLoader(V25Dataset(df_val, is_train=False, eval_degrade="blur3"), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = UniBeautyV2Teacher(
        farl_ckpt=FARL_CKPT,
        geom_dim=GEOM_DIM_V25,
        num_nuis=5,
        geom_anchor=True,
    ).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    farl_p = list(model.farl.parameters())
    conv_p = list(model.conv_net.parameters())
    seen = {id(p) for p in farl_p + conv_p}
    head_p = [p for p in model.parameters() if id(p) not in seen]

    epochs = 8
    grad_accum = 2
    optimizer = torch.optim.AdamW([
        {"params": farl_p, "lr": 2.5e-5, "weight_decay": 0.02},
        {"params": conv_p, "lr": 1.0e-4, "weight_decay": 0.01},
        {"params": head_p, "lr": 4.2e-4, "weight_decay": 0.005},
    ])

    steps_per_ep = len(df_train) // 16
    total_opt_steps = (steps_per_ep // grad_accum) * epochs
    warm_steps = max(20, total_opt_steps // 10)

    def lr_fn(s):
        if s < warm_steps:
            return float(s + 1) / float(warm_steps)
        prog = float(s - warm_steps) / float(max(1, total_opt_steps - warm_steps))
        return max(0.04, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    scaler = torch.amp.GradScaler("cuda")

    best_sel = -1.0
    best_ckpt = os.path.join(CKPT_DIR, "unibeauty_v25_teacher_best.pt")
    hist = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        use_dual = ep >= 5  # Ep 1-4: 退化增强单视图快速收敛; Ep 5-8: 显式双视图画质一致性精调
        tr_ds = V25Dataset(df_train, is_train=True, dual_view=use_dual)
        tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, v_steps = 0.0, 0
        for step, batch in enumerate(tr_loader, start=1):
            bg = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            if not use_dual:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(bg["x_clip"], bg["x_inet"], bg["geom"], bg["domain_id"])
                loss = compute_supervised_loss(out, bg, bg["nuis"], model.head) / grad_accum
                if not torch.isfinite(loss):
                    continue
                scaler.scale(loss).backward()
                run_loss += float(loss.item() * grad_accum)
                v_steps += 1
            else:
                # 双视图分步反向传播：先释放 clean 计算图再前向 degraded，显存峰值减半避免 T4 OOM
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    ref_clean = ema(bg["x_clip"], bg["x_inet"], bg["geom"], bg["domain_id"])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_clean = model(bg["x_clip"], bg["x_inet"], bg["geom"], bg["domain_id"])
                l_c = (0.50 * compute_supervised_loss(out_clean, bg, bg["nuis"], model.head)) / grad_accum
                if torch.isfinite(l_c):
                    scaler.scale(l_c).backward()
                del out_clean
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_deg = model(bg["x_clip_deg"], bg["x_inet_deg"], bg["geom"], bg["domain_id"])
                l_d = (0.50 * compute_supervised_loss(out_deg, bg, bg["nuis_deg"], model.head) + 1.05 * compute_consistency_loss(out_deg, ref_clean)) / grad_accum
                if torch.isfinite(l_d):
                    scaler.scale(l_d).backward()
                del out_deg, ref_clean
                if torch.isfinite(l_c) and torch.isfinite(l_d):
                    run_loss += float((l_c.item() + l_d.item()) * grad_accum)
                    v_steps += 1
            if step % grad_accum == 0 or step == len(tr_loader):
                old_s = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_s:
                    scheduler.step()
                    ema_update(ema, model, decay=0.992)

        avg_l = run_loss / max(1, v_steps)
        p_ema_c = predict_v25(ema, va_clean_loader, device, use_tta=False)
        p_raw_c = predict_v25(model, va_clean_loader, device, use_tta=False)
        m_ema = evaluate_preds(df_val, p_ema_c)
        m_raw = evaluate_preds(df_val, p_raw_c)

        if m_ema["mean_continuous_PC"] >= m_raw["mean_continuous_PC"]:
            chosen_m, vm, p_c, chosen_sd, tag = ema, m_ema, p_ema_c, copy.deepcopy(ema.state_dict()), "EMA"
        else:
            chosen_m, vm, p_c, chosen_sd, tag = model, m_raw, p_raw_c, copy.deepcopy(model.state_dict()), "RAW"

        # 同步在验证集模糊图 (r=3.0) 上监测掉分与一致性 MAE！
        p_b = predict_v25(chosen_m, va_blur_loader, device, use_tta=False)
        vm_b = evaluate_preds(df_val, p_b)
        blur_delta = float(np.mean((p_b["univ_norm"] - p_c["univ_norm"]) * 10.0))
        blur_mae = float(np.mean(np.abs((p_b["univ_norm"] - p_c["univ_norm"]) * 10.0)))

        sc55 = vm["scut_fbp5500"]["PC"]
        meb = vm["mebeauty"]["PC"]
        cfd = vm["cfd3"]["PC"]
        sc50 = vm["scut_fbp500"]["PC"]
        # 综合选择分：高清精度 + 模糊精度 - 模糊漂移惩罚
        sel = 0.45 * vm["mean_continuous_PC"] + 0.25 * vm_b["mean_continuous_PC"] + 0.15 * sc55 + 0.15 * meb - 0.15 * blur_mae
        mode_tag = "DUAL-CONS" if use_dual else "SINGLE-DEG"
        print(
            f"[v2.5 Ep {ep:02d}/{epochs:02d} {mode_tag}] {time.time()-t0:5.1f}s | loss={avg_l:.4f} ({tag}) | "
            f"CleanPC={vm['mean_continuous_PC']:.4f} (S55={sc55:.4f} MEB={meb:.4f} S500={sc50:.4f} CFD={cfd:.4f}) | "
            f"BlurPC={vm_b['mean_continuous_PC']:.4f} | BlurΔ={blur_delta:+.3f} MAE={blur_mae:.3f}",
            flush=True,
        )
        hist.append({
            "epoch": ep, "mode": mode_tag, "loss": round(avg_l, 5), "source": tag,
            "val_clean": vm, "val_blur3": vm_b,
            "val_blur_mean_delta_10": round(blur_delta, 4), "val_blur_mae_10": round(blur_mae, 4),
        })
        if sel > best_sel:
            best_sel = sel
            torch.save({"epoch": ep, "state_dict": chosen_sd, "val_clean": vm, "val_blur3": vm_b}, best_ckpt)

    # 独立测试集 3 路严格评测：Clean / Blur(r=3.0) / LowRes(112->384)
    ckpt_b = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_b["state_dict"])
    model.eval()

    te_c_loader = DataLoader(V25Dataset(df_test, is_train=False, eval_degrade="none"), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    te_b_loader = DataLoader(V25Dataset(df_test, is_train=False, eval_degrade="blur3"), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    te_l_loader = DataLoader(V25Dataset(df_test, is_train=False, eval_degrade="lowres112"), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    t_inf = time.time()
    p_te_c = predict_v25(model, te_c_loader, device, use_tta=True)
    te_ms = (time.time() - t_inf) / len(df_test) * 1000.0
    p_te_b = predict_v25(model, te_b_loader, device, use_tta=True)
    p_te_l = predict_v25(model, te_l_loader, device, use_tta=True)

    rep_c = evaluate_preds(df_test, p_te_c)
    rep_b = evaluate_preds(df_test, p_te_b)
    rep_l = evaluate_preds(df_test, p_te_l)

    blur_diff = (p_te_b["univ_norm"] - p_te_c["univ_norm"]) * 10.0
    lowres_diff = (p_te_l["univ_norm"] - p_te_c["univ_norm"]) * 10.0

    inv_stats = {
        "blur3_mean_delta_10": round(float(np.mean(blur_diff)), 4),
        "blur3_mae_vs_clean_10": round(float(np.mean(np.abs(blur_diff))), 4),
        "blur3_p95_abs_10": round(float(np.percentile(np.abs(blur_diff), 95)), 4),
        "lowres112_mean_delta_10": round(float(np.mean(lowres_diff)), 4),
        "lowres112_mae_vs_clean_10": round(float(np.mean(np.abs(lowres_diff))), 4),
        "lowres112_p95_abs_10": round(float(np.percentile(np.abs(lowres_diff), 95)), 4),
    }

    print(f"\n>>> [v2.5 Best Ep={ckpt_b['epoch']}] Clean Test (2x TTA, {te_ms:.2f}ms/img):\n", json.dumps(rep_c, ensure_ascii=False, indent=2), flush=True)
    print(f"\n>>> [v2.5 Blur r=3.0 Test]:\n", json.dumps(rep_b, ensure_ascii=False, indent=2), flush=True)
    print(f"\n>>> [v2.5 LowRes 112px Test]:\n", json.dumps(rep_l, ensure_ascii=False, indent=2), flush=True)
    print(f"\n>>> [v2.5 画质不变性核心指标]:\n", json.dumps(inv_stats, ensure_ascii=False, indent=2), flush=True)

    # 导出 FP16 紧凑权重
    sd_fp16 = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in ckpt_b["state_dict"].items()}
    fp16_path = os.path.join(CKPT_DIR, "unibeauty_v25_teacher_fp16.pt")
    torch.save({
        "version": "v2.5",
        "epoch": ckpt_b["epoch"],
        "conv_backbone": model.conv_backbone_name,
        "geom_dim": GEOM_DIM_V25,
        "num_nuis": 5,
        "geom_anchor": True,
        "state_dict": sd_fp16,
    }, fp16_path)
    sz_mb = os.path.getsize(fp16_path) / 1e6
    print(f"已导出 v2.5 Teacher FP16: {fp16_path} ({sz_mb:.2f} MB)", flush=True)

    report = {
        "version": "v2.5",
        "best_epoch": int(ckpt_b["epoch"]),
        "fp16_size_mb": round(sz_mb, 2),
        "gpu_ms_per_img_2xtta": round(te_ms, 2),
        "test_clean": rep_c,
        "test_blur3": rep_b,
        "test_lowres112": rep_l,
        "invariance_stats": inv_stats,
        "history": hist,
    }
    with open(os.path.join(WORK_DIR, "training_v25_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    df_out = df_test[["dataset", "sample_id", "raw_score", "scale_min", "scale_max", "sharpness_proxy"]].copy()
    df_out["clean_score_10"] = np.round(np.clip(p_te_c["univ_norm"], 0, 1) * 10, 3)
    df_out["clean_bone_10"] = np.round(np.clip(p_te_c["bone_norm"], 0, 1) * 10, 3)
    df_out["blur3_score_10"] = np.round(np.clip(p_te_b["univ_norm"], 0, 1) * 10, 3)
    df_out["lowres112_score_10"] = np.round(np.clip(p_te_l["univ_norm"], 0, 1) * 10, 3)
    df_out.to_csv(os.path.join(WORK_DIR, "test_v25_predictions.csv"), index=False)
    print("\n=== Unibeauty v2.5 联合微调与画质不变性评测圆满完成 ===", flush=True)


if __name__ == "__main__":
    main()
