"""
UniBeauty-v3 (HybridBeautyNet-10) 两阶段“有监督 + 无监督野外 EMA 一致性”训练与多视角压力评测主脚本。

阶段划分：
- Phase 1 (有监督审美与骨相奠基):
  在 SCUT-FBP5500 (+ MEBeauty) 上使用 0~10 分 41-bin ComboLoss + LSFBD 极端长尾重加权训练，
  保存一份【未加抗美颜与抗遮挡无监督正则的基线权重 (baseline_ep6)】作为严格消融对照！
- Phase 2 (有监督 + 3,200例无标签 CelebA/FairFace 野外无监督 EMA Mean-Teacher 联合去偏稳分):
  1) 动态合成过度美颜/磨皮/冷白皮过曝视图 -> GRL 梯度反转去偏 + 非对称防虚高损失 (严禁磨皮涨分)；
  2) 动态合成 18°~38° 侧脸透视旋转 + 局部刘海/手挡/眼镜/半脸阴影视图 -> ±0.35 分有界平滑管道损失 + 空间可见性掩码监督；
  3) 在无标签 CelebA 与 FairFace 真实街拍人脸上，由 EMA Teacher 生成高置信度 0~10 软分布锚点，
     驱动 Student 在真实跨族裔、真实妆造与复杂光影下保持打分可靠性。

多视角评测输出：
对比 [骨相几何视角] vs [传统无去偏表观基线] vs [UniBeauty-v3 Student] vs [UniBeauty-v3 EMA Teacher + TTA]
在 SCUT-FBP5500 (总体/女性/男性)、CelebA (浓妆vs素颜/自然遮挡) 与 FairFace (7大族裔街拍) 上的全面指标。
"""

import argparse
import copy
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset

from face_alignment_and_biomarkers import (
    attenuate_flash_specular_glints,
    extract_artifact_biomarkers_8d,
    normalize_press_optics_224,
)
from perturbations import (
    apply_beauty_retouch,
    apply_combined_pose_occlusion,
    apply_flash_oil_and_cheek_hair,
    apply_low_quality_blur_dark,
    apply_partial_occlusion,
    apply_press_ambient_and_dslr_grain,
    apply_side_pose_warp,
)
from unibeauty_v3_model import (
    NUM_BINS,
    HybridBeautyNet10,
    anti_retouch_invariance_loss,
    bounded_pose_occlusion_loss,
    compute_combo_ldl_loss,
    compute_extreme_sample_weights,
    flash_hair_invariance_loss,
    gaussian_target_distribution,
    low_quality_anti_hallucination_loss,
)

INET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
INET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rgb_to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    arr = rgb_uint8.astype(np.float32) / 255.0
    arr = (arr - INET_MEAN) / INET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


class SupervisedBeautyDataset(Dataset):
    """支持干净视图 + 在线美颜过曝扰动视图 + 在线侧脸/局部遮挡视图配对采样的有监督数据集。"""

    def __init__(
        self,
        data_dir: str,
        rel_paths: np.ndarray,
        scores_10: np.ndarray,
        stds_10: np.ndarray,
        geoms: np.ndarray,
        arts: np.ndarray,
        domain_ids: np.ndarray,
        is_female: np.ndarray,
        is_train: bool = True,
        enable_paired_perturb: bool = False,
    ):
        self.data_dir = data_dir
        self.rel_paths = rel_paths
        self.scores_10 = scores_10.astype(np.float32)
        self.stds_10 = stds_10.astype(np.float32)
        self.geoms = geoms.astype(np.float32)
        self.arts = arts.astype(np.float32)
        self.domain_ids = domain_ids.astype(np.int64)
        self.is_female = is_female.astype(np.int64)
        self.is_train = is_train
        self.enable_paired_perturb = enable_paired_perturb

    def __len__(self) -> int:
        return len(self.rel_paths)

    def _load_rgb(self, idx: int) -> np.ndarray:
        p = os.path.join(self.data_dir, str(self.rel_paths[idx]))
        bgr = cv2.imread(p)
        if bgr is None:
            return np.full((224, 224, 3), 128, dtype=np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (224, 224):
            rgb = cv2.resize(rgb, (224, 224))
        return rgb

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rgb = self._load_rgb(idx)
        geom = self.geoms[idx].copy()
        art = self.arts[idx].copy()

        if self.is_train and np.random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            # 水平翻转同步交换左右半脸几何可见度与 yaw 符号
            geom[23] = -geom[23]
            geom[28], geom[29] = geom[29], geom[28]

        item = {
            "img_clean": rgb_to_tensor(rgb),
            "geom_clean": torch.from_numpy(geom),
            "art_clean": torch.from_numpy(art),
            "score_10": torch.tensor(self.scores_10[idx], dtype=torch.float32),
            "std_10": torch.tensor(self.stds_10[idx], dtype=torch.float32),
            "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
            "is_female": torch.tensor(self.is_female[idx], dtype=torch.long),
        }

        if self.enable_paired_perturb:
            rng = np.random.default_rng()
            # 1) 过度美颜 + 磨皮 + 冷白皮过曝视图
            sev_r = float(rng.uniform(0.50, 0.95))
            rgb_ret, _ = apply_beauty_retouch(rgb, severity=sev_r, rng=rng)
            art_ret = extract_artifact_biomarkers_8d(rgb_ret)

            # 2) 侧脸透视旋转 + 局部遮挡视图
            sev_p = float(rng.uniform(0.45, 0.85))
            rgb_po, vis_mask = apply_combined_pose_occlusion(rgb, severity=sev_p, rng=rng)
            art_po = extract_artifact_biomarkers_8d(rgb_po)
            geom_po = geom.copy()
            # 根据真实空间可见性掩码更新四象限可见度输入，模拟侧脸/遮挡检测结果
            geom_po[22] = min(1.0, geom_po[22] + 0.35 * sev_p)
            geom_po[28] *= float(vis_mask[56:184, 36:112].mean())
            geom_po[29] *= float(vis_mask[56:184, 112:188].mean())
            geom_po[30] *= float(vis_mask[44:118, 46:178].mean())
            geom_po[31] *= float(vis_mask[118:192, 52:172].mean())

            item.update({
                "img_ret": rgb_to_tensor(rgb_ret),
                "art_ret": torch.from_numpy(art_ret),
                "ret_sev": torch.tensor(sev_r, dtype=torch.float32),
                "img_po": rgb_to_tensor(rgb_po),
                "geom_po": torch.from_numpy(geom_po),
                "art_po": torch.from_numpy(art_po),
                "vis_mask": torch.from_numpy(vis_mask.astype(np.float32)),
            })

            # 3) 媒体直闪油光斑点 + 黑发切脸 + 红毯暗场/单反颗粒生图视图（严禁将真实新闻生图光影与碎发误判掉分）
            sev_fh = float(rng.uniform(0.45, 0.95))
            base_press = apply_press_ambient_and_dslr_grain(rgb, severity=sev_fh, rng=rng) if rng.random() < 0.60 else rgb
            rgb_fh, fh_vm, _ = apply_flash_oil_and_cheek_hair(base_press, severity=sev_fh, mode="random", rng=rng)
            if rng.random() < 0.55:
                rgb_fh = normalize_press_optics_224(attenuate_flash_specular_glints(rgb_fh))
            art_fh = extract_artifact_biomarkers_8d(rgb_fh)

            # 4) 极低画质严重失焦模糊 + 欠曝废片视图（严禁在看不清五官的模糊黑图上幻觉出 6.0+ 高分）
            rgb_lq = apply_low_quality_blur_dark(rgb, severity=float(rng.uniform(0.55, 0.95)), rng=rng)
            art_lq = extract_artifact_biomarkers_8d(rgb_lq)

            item.update({
                "img_fh": rgb_to_tensor(rgb_fh),
                "art_fh": torch.from_numpy(art_fh),
                "fh_vis_mask": torch.from_numpy(fh_vm.astype(np.float32)),
                "img_lq": rgb_to_tensor(rgb_lq),
                "art_lq": torch.from_numpy(art_lq),
            })

        return item


class UnlabeledWildDataset(Dataset):
    """无标签野外人脸数据集 (CelebA + FairFace)：输出干净锚点视图 + 强美颜过曝视图 + 强侧脸遮挡视图。"""

    def __init__(self, data_dir: str, rel_paths: np.ndarray, geoms: np.ndarray, arts: np.ndarray):
        self.data_dir = data_dir
        self.rel_paths = rel_paths
        self.geoms = geoms.astype(np.float32)
        self.arts = arts.astype(np.float32)

    def __len__(self) -> int:
        return len(self.rel_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        p = os.path.join(self.data_dir, str(self.rel_paths[idx]))
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.full((224, 224, 3), 128, dtype=np.uint8)
        if rgb.shape[:2] != (224, 224):
            rgb = cv2.resize(rgb, (224, 224))

        geom = self.geoms[idx].copy()
        art = self.arts[idx].copy()
        rng = np.random.default_rng()

        if rng.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            geom[23] = -geom[23]
            geom[28], geom[29] = geom[29], geom[28]

        sev_r = float(rng.uniform(0.55, 0.95))
        rgb_ret, _ = apply_beauty_retouch(rgb, severity=sev_r, rng=rng)
        art_ret = extract_artifact_biomarkers_8d(rgb_ret)

        sev_p = float(rng.uniform(0.45, 0.85))
        rgb_po, vis_mask = apply_combined_pose_occlusion(rgb, severity=sev_p, rng=rng)
        art_po = extract_artifact_biomarkers_8d(rgb_po)
        geom_po = geom.copy()
        geom_po[22] = min(1.0, geom_po[22] + 0.35 * sev_p)
        geom_po[28] *= float(vis_mask[56:184, 36:112].mean())
        geom_po[29] *= float(vis_mask[56:184, 112:188].mean())
        geom_po[30] *= float(vis_mask[44:118, 46:178].mean())
        geom_po[31] *= float(vis_mask[118:192, 52:172].mean())

        gray_u = cv2.cvtColor(rgb[36:196, 40:184], cv2.COLOR_RGB2GRAY)
        lap_u = float(cv2.Laplacian(gray_u, cv2.CV_32F).var())
        lum_u = float(gray_u.mean())
        qual_ok = 1.0 if (lap_u >= 32.0 and lum_u >= 72.0) else 0.0

        sev_fh = float(rng.uniform(0.45, 0.95))
        base_press = apply_press_ambient_and_dslr_grain(rgb, severity=sev_fh, rng=rng) if rng.random() < 0.55 else rgb
        rgb_fh, fh_vm, _ = apply_flash_oil_and_cheek_hair(base_press, severity=sev_fh, mode="random", rng=rng)
        if rng.random() < 0.55:
            rgb_fh = normalize_press_optics_224(attenuate_flash_specular_glints(rgb_fh))
        art_fh = extract_artifact_biomarkers_8d(rgb_fh)

        return {
            "img_clean": rgb_to_tensor(rgb),
            "geom_clean": torch.from_numpy(geom),
            "art_clean": torch.from_numpy(art),
            "qual_ok": torch.tensor(qual_ok, dtype=torch.float32),
            "img_ret": rgb_to_tensor(rgb_ret),
            "art_ret": torch.from_numpy(art_ret),
            "ret_sev": torch.tensor(sev_r, dtype=torch.float32),
            "img_po": rgb_to_tensor(rgb_po),
            "geom_po": torch.from_numpy(geom_po),
            "art_po": torch.from_numpy(art_po),
            "vis_mask": torch.from_numpy(vis_mask.astype(np.float32)),
            "img_fh": rgb_to_tensor(rgb_fh),
            "art_fh": torch.from_numpy(art_fh),
            "fh_vis_mask": torch.from_numpy(fh_vm.astype(np.float32)),
        }


@torch.no_grad()
def update_ema(student: nn.Module, teacher: nn.Module, decay: float = 0.994):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)
    for bs, bt in zip(student.buffers(), teacher.buffers()):
        bt.data.copy_(bs.data)


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    img_t: torch.Tensor,
    geom_t: torch.Tensor,
    art_t: torch.Tensor,
    domain_t: Optional[torch.Tensor] = None,
    use_tta: bool = True,
) -> Dict[str, torch.Tensor]:
    model.eval()
    o1 = model(img_t, img_t, geom_t, art_t, domain_t, grl_lambda=0.0)
    if not use_tta:
        return o1

    img_flip = torch.flip(img_t, dims=[-1])
    geom_flip = geom_t.clone()
    geom_flip[:, 23] = -geom_flip[:, 23]
    geom_flip[:, 28] = geom_t[:, 29]
    geom_flip[:, 29] = geom_t[:, 28]
    o2 = model(img_flip, img_flip, geom_flip, art_t, domain_t, grl_lambda=0.0)

    return {
        "score_10": 0.5 * (o1["score_10"] + o2["score_10"]),
        "bone_score_10": 0.5 * (o1["bone_score_10"] + o2["bone_score_10"]),
        "uncertainty_10": 0.5 * (o1["uncertainty_10"] + o2["uncertainty_10"]),
        "retouch_prob": 0.5 * (o1["retouch_prob"] + o2["retouch_prob"]),
        "overexp_prob": 0.5 * (o1["overexp_prob"] + o2["overexp_prob"]),
        "prob_41": 0.5 * (o1["prob_41"] + o2["prob_41"]),
    }


@torch.no_grad()
def evaluate_supervised_and_stress(
    model: nn.Module,
    data_dir: str,
    rel_paths: np.ndarray,
    scores_10: np.ndarray,
    geoms: np.ndarray,
    arts: np.ndarray,
    is_female: np.ndarray,
    device: torch.device,
    use_tta: bool = True,
    use_bone_score: bool = False,
) -> Dict:
    """
    在保留测试集上同步评测：
    1) 干净正脸准确度 (Pearson r, Spearman rho, MAE_10, RMSE_10，含女性/男性分拆与高分段跨度)
    2) 重度美颜磨皮+过曝偏倚压力测试 (平均虚高幅度 Δ_retouch, 防虚高合格率 % <= +0.15分)
    3) 30° 侧脸透视旋转压力测试 (平均波动 |Δ_pose|, 有界稳定率 % <= 0.50分, 严重跳水率 % > 1.0分)
    4) 局部遮挡压力测试 (刘海/手挡/镜框/半脸阴影 平均波动 |Δ_occ|, 有界稳定率 % <= 0.55分)
    """
    model.eval()
    n = len(rel_paths)
    pred_clean, pred_bone, pred_unc = [], [], []
    pred_ret, pred_pose, pred_occ, pred_fh = [], [], [], []
    ret_det_clean, ret_det_pert = [], []

    rng = np.random.default_rng(12345)
    batch_size = 32

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        imgs_c, imgs_r, imgs_p, imgs_o, imgs_fh = [], [], [], [], []
        geoms_c, geoms_p, geoms_o = [], [], []
        arts_c, arts_r, arts_p, arts_o, arts_fh = [], [], [], [], []

        for idx in range(start, end):
            p = os.path.join(data_dir, str(rel_paths[idx]))
            bgr = cv2.imread(p)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            g = geoms[idx].copy()
            a = arts[idx].copy()

            # Stress A: 重度美颜磨皮 + 冷白皮过曝 (severity=0.82)
            rgb_r, _ = apply_beauty_retouch(rgb, severity=0.82, rng=rng)
            a_r = extract_artifact_biomarkers_8d(rgb_r)

            # Stress B: 28° 侧脸单应性透视形变
            yaw_s = 28.0 if (idx % 2 == 0) else -28.0
            rgb_p = apply_side_pose_warp(rgb, yaw_deg=yaw_s, pitch_deg=5.0)
            a_p = extract_artifact_biomarkers_8d(rgb_p)
            g_p = g.copy()
            g_p[22] = min(1.0, g_p[22] + 0.42)
            g_p[23] = yaw_s / 65.0

            # Stress C: 真实局部遮挡（轮换 4 种模式）
            occ_modes = ["side_hair", "cheek_hand", "glasses_band", "half_shadow"]
            rgb_o, vmask = apply_partial_occlusion(rgb, mode=occ_modes[idx % 4], severity=0.68, rng=rng)
            a_o = extract_artifact_biomarkers_8d(rgb_o)
            g_o = g.copy()
            g_o[28] *= float(vmask[56:184, 36:112].mean())
            g_o[29] *= float(vmask[56:184, 112:188].mean())
            g_o[30] *= float(vmask[44:118, 46:178].mean())
            g_o[31] *= float(vmask[118:192, 52:172].mean())

            # Stress D: 媒体直闪油光斑点 + 黑发切脸生图压力测试 (severity=0.78, mode="both")
            rgb_fh_raw, _, _ = apply_flash_oil_and_cheek_hair(rgb, severity=0.78, mode="both", rng=rng)
            rgb_fh = attenuate_flash_specular_glints(rgb_fh_raw)
            a_fh = extract_artifact_biomarkers_8d(rgb_fh)

            imgs_c.append(rgb_to_tensor(rgb))
            imgs_r.append(rgb_to_tensor(rgb_r))
            imgs_p.append(rgb_to_tensor(rgb_p))
            imgs_o.append(rgb_to_tensor(rgb_o))
            imgs_fh.append(rgb_to_tensor(rgb_fh))

            geoms_c.append(torch.from_numpy(g))
            geoms_p.append(torch.from_numpy(g_p))
            geoms_o.append(torch.from_numpy(g_o))

            arts_c.append(torch.from_numpy(a))
            arts_r.append(torch.from_numpy(a_r))
            arts_p.append(torch.from_numpy(a_p))
            arts_o.append(torch.from_numpy(a_o))
            arts_fh.append(torch.from_numpy(a_fh))

        tc = torch.stack(imgs_c).to(device)
        tr = torch.stack(imgs_r).to(device)
        tp = torch.stack(imgs_p).to(device)
        to = torch.stack(imgs_o).to(device)
        tfh = torch.stack(imgs_fh).to(device)

        gc = torch.stack(geoms_c).to(device)
        gp = torch.stack(geoms_p).to(device)
        go = torch.stack(geoms_o).to(device)

        ac = torch.stack(arts_c).to(device)
        ar = torch.stack(arts_r).to(device)
        ap = torch.stack(arts_p).to(device)
        ao = torch.stack(arts_o).to(device)
        afh = torch.stack(arts_fh).to(device)

        d0 = torch.zeros(tc.shape[0], dtype=torch.long, device=device)

        oc = predict_with_tta(model, tc, gc, ac, d0, use_tta=use_tta)
        or_ = predict_with_tta(model, tr, gc, ar, d0, use_tta=use_tta)
        op = predict_with_tta(model, tp, gp, ap, d0, use_tta=use_tta)
        oo = predict_with_tta(model, to, go, ao, d0, use_tta=use_tta)
        ofh = predict_with_tta(model, tfh, gc, afh, d0, use_tta=use_tta)

        key = "bone_score_10" if use_bone_score else "score_10"
        pred_clean.extend(oc[key].cpu().numpy().tolist())
        pred_bone.extend(oc["bone_score_10"].cpu().numpy().tolist())
        pred_unc.extend(oc["uncertainty_10"].cpu().numpy().tolist())
        pred_ret.extend(or_[key].cpu().numpy().tolist())
        pred_pose.extend(op[key].cpu().numpy().tolist())
        pred_occ.extend(oo[key].cpu().numpy().tolist())
        pred_fh.extend(ofh[key].cpu().numpy().tolist())
        ret_det_clean.extend(oc["retouch_prob"].cpu().numpy().tolist())
        ret_det_pert.extend(or_["retouch_prob"].cpu().numpy().tolist())

    y_true = scores_10.astype(np.float64)
    yc = np.array(pred_clean, dtype=np.float64)
    yr = np.array(pred_ret, dtype=np.float64)
    yp = np.array(pred_pose, dtype=np.float64)
    yo = np.array(pred_occ, dtype=np.float64)
    yfh = np.array(pred_fh, dtype=np.float64)
    fem_mask = is_female.astype(bool)
    male_mask = ~fem_mask

    def _metrics(yt, yp_sub):
        if len(yt) < 3:
            return {}
        pr = float(pearsonr(yt, yp_sub)[0])
        sr = float(spearmanr(yt, yp_sub)[0])
        mae = float(np.mean(np.abs(yt - yp_sub)))
        rmse = float(np.sqrt(np.mean((yt - yp_sub) ** 2)))
        p95 = float(np.percentile(yp_sub, 95))
        return {
            "count": int(len(yt)),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "mae_10": round(mae, 4),
            "rmse_10": round(rmse, 4),
            "pred_mean_10": round(float(np.mean(yp_sub)), 3),
            "pred_p95_10": round(p95, 3),
            "pred_max_10": round(float(np.max(yp_sub)), 3),
        }

    ret_delta = yr - yc
    pose_abs = np.abs(yp - yc)
    occ_abs = np.abs(yo - yc)
    fh_delta = yfh - yc
    fh_abs = np.abs(fh_delta)

    return {
        "overall": _metrics(y_true, yc),
        "female_only": _metrics(y_true[fem_mask], yc[fem_mask]),
        "male_only": _metrics(y_true[male_mask], yc[male_mask]),
        "anti_retouch_stress": {
            "mean_signed_shift_10": round(float(np.mean(ret_delta)), 4),
            "female_signed_shift_10": round(float(np.mean(ret_delta[fem_mask])), 4),
            "mean_abs_shift_10": round(float(np.mean(np.abs(ret_delta))), 4),
            "non_inflation_rate_pct": round(float(np.mean(ret_delta <= 0.15) * 100.0), 2),
            "retouch_prob_clean_mean": round(float(np.mean(ret_det_clean)), 3),
            "retouch_prob_retouched_mean": round(float(np.mean(ret_det_pert)), 3),
        },
        "side_pose_28deg_stress": {
            "mean_abs_drift_10": round(float(np.mean(pose_abs)), 4),
            "bounded_within_0p50_pct": round(float(np.mean(pose_abs <= 0.50) * 100.0), 2),
            "severe_drop_over_1p0_pct": round(float(np.mean(pose_abs > 1.00) * 100.0), 2),
        },
        "partial_occlusion_stress": {
            "mean_abs_drift_10": round(float(np.mean(occ_abs)), 4),
            "bounded_within_0p55_pct": round(float(np.mean(occ_abs <= 0.55) * 100.0), 2),
            "severe_drop_over_1p0_pct": round(float(np.mean(occ_abs > 1.00) * 100.0), 2),
        },
        "flash_oil_cheek_hair_stress": {
            "mean_signed_shift_10": round(float(np.mean(fh_delta)), 4),
            "female_signed_shift_10": round(float(np.mean(fh_delta[fem_mask])), 4),
            "mean_abs_drift_10": round(float(np.mean(fh_abs)), 4),
            "invariance_within_0p35_pct": round(float(np.mean(fh_abs <= 0.35) * 100.0), 2),
            "unfair_drop_over_0p50_pct": round(float(np.mean(fh_delta < -0.50) * 100.0), 2),
        },
    }


@torch.no_grad()
def evaluate_wild_benchmarks(
    model: nn.Module,
    data_dir: str,
    device: torch.device,
) -> Dict:
    """在无颜值人工标签的 CelebA 属性审计集 (600例) 与 FairFace 七大族裔街拍集 (560例) 上执行无监督可靠性审计。"""
    model.eval()
    results = {}
    rng = np.random.default_rng(2026)

    # 1. CelebA 真实属性与扰动可靠性审计
    ca_path = os.path.join(data_dir, "celeba_audit.npz")
    if os.path.exists(ca_path):
        ca = np.load(ca_path, allow_pickle=True)
        rpaths, geoms, arts, attrs = ca["rel_paths"], ca["geoms"], ca["arts"], ca["attrs"]
        s_clean, s_bone, s_ret, s_po, s_fh = [], [], [], [], []

        for st in range(0, len(rpaths), 32):
            ed = min(len(rpaths), st + 32)
            ic, ir, ip, ifh, gc, gp, ac, ar, ap, afh = [], [], [], [], [], [], [], [], [], []
            for idx in range(st, ed):
                bgr = cv2.imread(os.path.join(data_dir, str(rpaths[idx])))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                g, a = geoms[idx].copy(), arts[idx].copy()
                rgb_r, _ = apply_beauty_retouch(rgb, severity=0.82, rng=rng)
                rgb_p, vm = apply_combined_pose_occlusion(rgb, severity=0.65, rng=rng)
                rgb_fh_raw, _, _ = apply_flash_oil_and_cheek_hair(rgb, severity=0.78, mode="both", rng=rng)
                rgb_fh = attenuate_flash_specular_glints(rgb_fh_raw)
                gp_i = g.copy()
                gp_i[28] *= float(vm[56:184, 36:112].mean())
                gp_i[29] *= float(vm[56:184, 112:188].mean())
                ic.append(rgb_to_tensor(rgb))
                ir.append(rgb_to_tensor(rgb_r))
                ip.append(rgb_to_tensor(rgb_p))
                ifh.append(rgb_to_tensor(rgb_fh))
                gc.append(torch.from_numpy(g))
                gp.append(torch.from_numpy(gp_i))
                ac.append(torch.from_numpy(a))
                ar.append(torch.from_numpy(extract_artifact_biomarkers_8d(rgb_r)))
                ap.append(torch.from_numpy(extract_artifact_biomarkers_8d(rgb_p)))
                afh.append(torch.from_numpy(extract_artifact_biomarkers_8d(rgb_fh)))

            d0 = torch.zeros(len(ic), dtype=torch.long, device=device)
            t_gc = torch.stack(gc).to(device)
            oc = predict_with_tta(model, torch.stack(ic).to(device), t_gc, torch.stack(ac).to(device), d0)
            or_ = predict_with_tta(model, torch.stack(ir).to(device), t_gc, torch.stack(ar).to(device), d0)
            op = predict_with_tta(model, torch.stack(ip).to(device), torch.stack(gp).to(device), torch.stack(ap).to(device), d0)
            ofh = predict_with_tta(model, torch.stack(ifh).to(device), t_gc, torch.stack(afh).to(device), d0)
            s_clean.extend(oc["score_10"].cpu().numpy().tolist())
            s_bone.extend(oc["bone_score_10"].cpu().numpy().tolist())
            s_ret.extend(or_["score_10"].cpu().numpy().tolist())
            s_po.extend(op["score_10"].cpu().numpy().tolist())
            s_fh.extend(ofh["score_10"].cpu().numpy().tolist())

        sc = np.array(s_clean)
        sb = np.array(s_bone)
        sr = np.array(s_ret)
        sp = np.array(s_po)
        sfh = np.array(s_fh)
        fem = attrs[:, 0] == 1
        heavy_mk = fem & (attrs[:, 1] == 1)
        no_mk = fem & (attrs[:, 1] == 0)
        nat_occ = (attrs[:, 2] == 1) | (attrs[:, 3] == 1)  # 戴眼镜或刘海遮挡

        results["celeba_wild_600"] = {
            "count": int(len(sc)),
            "mean_score_10": round(float(sc.mean()), 3),
            "female_heavy_makeup_mean_10": round(float(sc[heavy_mk].mean()), 3) if heavy_mk.any() else None,
            "female_heavy_makeup_bone_10": round(float(sb[heavy_mk].mean()), 3) if heavy_mk.any() else None,
            "female_no_makeup_mean_10": round(float(sc[no_mk].mean()), 3) if no_mk.any() else None,
            "natural_occluded_glasses_bangs_mean_10": round(float(sc[nat_occ].mean()), 3) if nat_occ.any() else None,
            "natural_unoccluded_mean_10": round(float(sc[~nat_occ].mean()), 3) if (~nat_occ).any() else None,
            "retouch_non_inflation_rate_pct": round(float(np.mean((sr - sc) <= 0.15) * 100.0), 2),
            "retouch_signed_shift_10": round(float(np.mean(sr - sc)), 4),
            "pose_occ_mean_abs_drift_10": round(float(np.mean(np.abs(sp - sc))), 4),
            "pose_occ_bounded_0p55_pct": round(float(np.mean(np.abs(sp - sc) <= 0.55) * 100.0), 2),
            "flash_oil_hair_signed_shift_10": round(float(np.mean(sfh - sc)), 4),
            "flash_oil_hair_mean_abs_drift_10": round(float(np.mean(np.abs(sfh - sc))), 4),
            "flash_oil_hair_invariance_0p35_pct": round(float(np.mean(np.abs(sfh - sc) <= 0.35) * 100.0), 2),
        }

    # 2. FairFace 七大族裔真实街拍可靠性审计
    ff_path = os.path.join(data_dir, "fairface_val.npz")
    if os.path.exists(ff_path):
        ff = np.load(ff_path, allow_pickle=True)
        rpaths, geoms, arts, races = ff["rel_paths"], ff["geoms"], ff["arts"], ff["races"]
        s_clean, s_flip, s_ret, s_po, s_fh = [], [], [], [], []

        for st in range(0, len(rpaths), 32):
            ed = min(len(rpaths), st + 32)
            ic, ifl, ir, ip, ifh, gc, gfl, gp, ac, ar, ap, afh = [], [], [], [], [], [], [], [], [], [], [], []
            for idx in range(st, ed):
                bgr = cv2.imread(os.path.join(data_dir, str(rpaths[idx])))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_fl = np.ascontiguousarray(rgb[:, ::-1, :])
                g, a = geoms[idx].copy(), arts[idx].copy()
                g_fl = g.copy()
                g_fl[23] = -g_fl[23]
                g_fl[28], g_fl[29] = g[29], g[28]

                rgb_r, _ = apply_beauty_retouch(rgb, severity=0.82, rng=rng)
                rgb_p, vm = apply_combined_pose_occlusion(rgb, severity=0.65, rng=rng)
                rgb_fh_raw, _, _ = apply_flash_oil_and_cheek_hair(rgb, severity=0.78, mode="both", rng=rng)
                rgb_fh = attenuate_flash_specular_glints(rgb_fh_raw)
                gp_i = g.copy()
                gp_i[28] *= float(vm[56:184, 36:112].mean())
                gp_i[29] *= float(vm[56:184, 112:188].mean())

                ic.append(rgb_to_tensor(rgb))
                ifl.append(rgb_to_tensor(rgb_fl))
                ir.append(rgb_to_tensor(rgb_r))
                ip.append(rgb_to_tensor(rgb_p))
                ifh.append(rgb_to_tensor(rgb_fh))
                gc.append(torch.from_numpy(g))
                gfl.append(torch.from_numpy(g_fl))
                gp.append(torch.from_numpy(gp_i))
                ac.append(torch.from_numpy(a))
                ar.append(torch.from_numpy(extract_artifact_biomarkers_8d(rgb_r)))
                ap.append(torch.from_numpy(extract_artifact_biomarkers_8d(rgb_p)))
                afh.append(torch.from_numpy(extract_artifact_biomarkers_8d(rgb_fh)))

            d0 = torch.zeros(len(ic), dtype=torch.long, device=device)
            t_gc = torch.stack(gc).to(device)
            o_raw = predict_with_tta(model, torch.stack(ic).to(device), t_gc, torch.stack(ac).to(device), d0, use_tta=False)
            o_fl = predict_with_tta(model, torch.stack(ifl).to(device), torch.stack(gfl).to(device), torch.stack(ac).to(device), d0, use_tta=False)
            oc = predict_with_tta(model, torch.stack(ic).to(device), t_gc, torch.stack(ac).to(device), d0, use_tta=True)
            or_ = predict_with_tta(model, torch.stack(ir).to(device), t_gc, torch.stack(ar).to(device), d0, use_tta=True)
            op = predict_with_tta(model, torch.stack(ip).to(device), torch.stack(gp).to(device), torch.stack(ap).to(device), d0, use_tta=True)
            ofh = predict_with_tta(model, torch.stack(ifh).to(device), t_gc, torch.stack(afh).to(device), d0, use_tta=True)

            s_clean.extend(oc["score_10"].cpu().numpy().tolist())
            s_flip.extend(np.abs(o_raw["score_10"].cpu().numpy() - o_fl["score_10"].cpu().numpy()).tolist())
            s_ret.extend(or_["score_10"].cpu().numpy().tolist())
            s_po.extend(op["score_10"].cpu().numpy().tolist())
            s_fh.extend(ofh["score_10"].cpu().numpy().tolist())

        sc = np.array(s_clean)
        sr = np.array(s_ret)
        sp = np.array(s_po)
        sfh = np.array(s_fh)
        race_means = {}
        for r_id in sorted(np.unique(races).tolist()):
            m = races == r_id
            if m.sum() >= 5:
                race_means[f"race_{int(r_id)}"] = round(float(sc[m].mean()), 3)

        results["fairface_multiethnic_560"] = {
            "count": int(len(sc)),
            "mean_score_10": round(float(sc.mean()), 3),
            "std_score_10": round(float(sc.std()), 3),
            "mirror_flip_self_consistency_mae_10": round(float(np.mean(s_flip)), 4),
            "retouch_non_inflation_rate_pct": round(float(np.mean((sr - sc) <= 0.15) * 100.0), 2),
            "retouch_signed_shift_10": round(float(np.mean(sr - sc)), 4),
            "pose_occ_mean_abs_drift_10": round(float(np.mean(np.abs(sp - sc))), 4),
            "pose_occ_bounded_0p55_pct": round(float(np.mean(np.abs(sp - sc) <= 0.55) * 100.0), 2),
            "flash_oil_hair_signed_shift_10": round(float(np.mean(sfh - sc)), 4),
            "flash_oil_hair_mean_abs_drift_10": round(float(np.mean(np.abs(sfh - sc))), 4),
            "flash_oil_hair_invariance_0p35_pct": round(float(np.mean(np.abs(sfh - sc) <= 0.35) * 100.0), 2),
            "across_ethnic_group_means_10": race_means,
            "cross_ethnic_max_gap_10": round(float(max(race_means.values()) - min(race_means.values())), 3) if len(race_means) >= 2 else 0.0,
        }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/content/unibeauty_v3_data")
    parser.add_argument("--out-dir", default="/content/unibeauty_v3_runs")
    parser.add_argument("--init-ckpt", default="", help="可选：从已有 FP16/FP32 权重热启动执行增量不变性微调")
    parser.add_argument("--phase1-epochs", type=int, default=6)
    parser.add_argument("--phase2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_native_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"=== 启动 UniBeauty-v3 训练 | Device: {device} | AMP: {amp_dtype} ===")

    # 1. 加载有监督数据 (SCUT-FBP5500 + 可选 MEBeauty)
    scut = np.load(os.path.join(args.data_dir, "scut_meta.npz"), allow_pickle=True)
    tr_idx, va_idx, te_idx = scut["train_idx"], scut["val_idx"], scut["test_idx"]

    tr_paths = scut["rel_paths"][tr_idx]
    tr_scores = scut["scores_10"][tr_idx]
    tr_stds = scut["stds_10"][tr_idx]
    tr_geoms = scut["geoms"][tr_idx]
    tr_arts = scut["arts"][tr_idx]
    tr_fem = scut["is_female"][tr_idx]
    tr_dom = np.zeros(len(tr_idx), dtype=np.int64)

    me_npz = os.path.join(args.data_dir, "mebeauty_meta.npz")
    if os.path.exists(me_npz):
        me = np.load(me_npz, allow_pickle=True)
        mtr = me["train_idx"]
        tr_paths = np.concatenate([tr_paths, me["rel_paths"][mtr]])
        tr_scores = np.concatenate([tr_scores, me["scores_10"][mtr]])
        tr_stds = np.concatenate([tr_stds, me["stds_10"][mtr]])
        tr_geoms = np.concatenate([tr_geoms, me["geoms"][mtr]])
        tr_arts = np.concatenate([tr_arts, me["arts"][mtr]])
        tr_fem = np.concatenate([tr_fem, me["is_female"][mtr]])
        tr_dom = np.concatenate([tr_dom, np.ones(len(mtr), dtype=np.int64)])
        print(f"  -> 已合并 MEBeauty 训练子集 {len(mtr)} 例")

    ds_phase1 = SupervisedBeautyDataset(
        args.data_dir, tr_paths, tr_scores, tr_stds, tr_geoms, tr_arts, tr_dom, tr_fem,
        is_train=True, enable_paired_perturb=False,
    )
    ds_phase2_sup = SupervisedBeautyDataset(
        args.data_dir, tr_paths, tr_scores, tr_stds, tr_geoms, tr_arts, tr_dom, tr_fem,
        is_train=True, enable_paired_perturb=True,
    )

    # 2. 加载无标签野外池 (CelebA + FairFace)
    u_paths_list, u_geoms_list, u_arts_list = [], [], []
    for fn in ("celeba_unlab.npz", "fairface_unlab.npz"):
        fp = os.path.join(args.data_dir, fn)
        if os.path.exists(fp):
            uz = np.load(fp, allow_pickle=True)
            u_paths_list.append(uz["rel_paths"])
            u_geoms_list.append(uz["geoms"])
            u_arts_list.append(uz["arts"])

    u_paths = np.concatenate(u_paths_list)
    u_geoms = np.concatenate(u_geoms_list)
    u_arts = np.concatenate(u_arts_list)
    ds_unlab = UnlabeledWildDataset(args.data_dir, u_paths, u_geoms, u_arts)
    print(f"  -> 有监督训练样本: {len(ds_phase1)} | 无标签野外无监督样本: {len(ds_unlab)}")

    n_workers = min(6, max(2, (os.cpu_count() or 2)))
    loader_p1 = DataLoader(ds_phase1, batch_size=args.batch_size, shuffle=True, num_workers=n_workers, pin_memory=True, persistent_workers=True, drop_last=True)
    loader_p2_sup = DataLoader(ds_phase2_sup, batch_size=args.batch_size // 2, shuffle=True, num_workers=n_workers, pin_memory=True, persistent_workers=True, drop_last=True)
    loader_unlab = DataLoader(ds_unlab, batch_size=args.batch_size // 2, shuffle=True, num_workers=n_workers, pin_memory=True, persistent_workers=True, drop_last=True)

    # 3. 初始化模型、EMA Teacher 与分层学习率优化器
    student = HybridBeautyNet10(pretrained=(not bool(args.init_ckpt))).to(device)
    init_ref_model = None
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        print(f"  -> 正在从已有权重热启动加载: {args.init_ckpt}")
        ckpt_init = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        sd_init = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ckpt_init["state_dict"].items()}
        student.load_state_dict(sd_init)
        init_ref_model = copy.deepcopy(student).eval()
        for p in init_ref_model.parameters():
            p.requires_grad = False

    ema_teacher = copy.deepcopy(student).to(device)
    for p in ema_teacher.parameters():
        p.requires_grad = False

    backbone_params, head_params = [], []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("dino.") or name.startswith("conv_stages."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    total_epochs = max(1, args.phase1_epochs + args.phase2_epochs)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.30, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1.0e-5)

    history = []
    baseline_model_copy = None
    best_composite_metric = -1e9
    best_teacher_state = None

    # ==================== PHASE 1: 有监督审美与骨相奠基 ====================
    print(f"\n--- Phase 1: 有监督审美分布与骨相奠基 ({args.phase1_epochs} Epochs) ---")
    for epoch in range(1, args.phase1_epochs + 1):
        student.train()
        t_ep = time.time()
        loss_meter = 0.0
        steps = 0

        for batch in loader_p1:
            img = batch["img_clean"].to(device, non_blocking=True)
            geom = batch["geom_clean"].to(device, non_blocking=True)
            art = batch["art_clean"].to(device, non_blocking=True)
            s10 = batch["score_10"].to(device, non_blocking=True)
            std10 = batch["std_10"].to(device, non_blocking=True)
            dom = batch["domain_id"].to(device, non_blocking=True)

            target_prob = gaussian_target_distribution(s10, std10, student.bin_centers)
            sw = compute_extreme_sample_weights(s10)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = student(img, img, geom, art, dom, grl_lambda=0.0)
                main_loss, _ = compute_combo_ldl_loss(out["prob_41"], out["score_10"], target_prob, s10, sw)
                bone_loss, _ = compute_combo_ldl_loss(out["bone_prob_41"], out["bone_score_10"], target_prob, s10, sw)
                # 干净图伪影标签接近 0
                art_zeros = torch.zeros((img.shape[0], 2), device=device)
                art_sup = F.binary_cross_entropy_with_logits(out["diag_art_logits"], art_zeros)
                loss = main_loss + 0.45 * bone_loss + 0.15 * art_sup

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()

            update_ema(student, ema_teacher, decay=0.985)
            loss_meter += float(loss.detach())
            steps += 1

        scheduler.step()
        val_res = evaluate_supervised_and_stress(
            student, args.data_dir,
            scut["rel_paths"][va_idx], scut["scores_10"][va_idx],
            scut["geoms"][va_idx], scut["arts"][va_idx], scut["is_female"][va_idx],
            device=device, use_tta=False,
        )
        ov = val_res["overall"]
        ar = val_res["anti_retouch_stress"]
        sp = val_res["side_pose_28deg_stress"]
        print(
            f"[P1 Ep {epoch:02d}] loss={loss_meter/max(1,steps):.4f} | Val r={ov['pearson_r']:.4f} MAE={ov['mae_10']:.3f} | "
            f"美颜偏移={ar['mean_signed_shift_10']:+.3f} | 侧脸波动={sp['mean_abs_drift_10']:.3f} ({time.time()-t_ep:.1f}s)"
        )
        history.append({"epoch": epoch, "phase": 1, "train_loss": round(loss_meter / max(1, steps), 4), "val": val_res})

    # 冻结保存一份 Phase-1 结束时的传统表观基线副本（若为 --init-ckpt 热启动且跳过 Phase 1，则以微调前的 v3.0 权重作为对照基准）
    baseline_model_copy = copy.deepcopy(student).eval() if args.phase1_epochs > 0 else init_ref_model
    if args.phase1_epochs > 0:
        ema_teacher.load_state_dict(student.state_dict())

    # ==================== PHASE 2: 有监督 + 野外无监督 EMA 去偏与稳分 ====================
    print(f"\n--- Phase 2: 有监督 + 野外无监督 EMA 抗美颜过曝 & 抗侧脸遮挡联合训练 ({args.phase2_epochs} Epochs) ---")
    unlab_iter = iter(loader_unlab)

    for p2_ep in range(1, args.phase2_epochs + 1):
        epoch = args.phase1_epochs + p2_ep
        student.train()
        t_ep = time.time()
        loss_meter = 0.0
        steps = 0
        # 平滑递增 GRL 对抗强度
        grl_lam = min(0.30, 0.08 + 0.22 * (p2_ep / max(1, args.phase2_epochs)))

        for sup_b in loader_p2_sup:
            try:
                unl_b = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(loader_unlab)
                unl_b = next(unlab_iter)

            # 1) 有监督三视图 (Clean + Retouch + Pose/Occlusion)
            sc_img = sup_b["img_clean"].to(device, non_blocking=True)
            sc_geom = sup_b["geom_clean"].to(device, non_blocking=True)
            sc_art = sup_b["art_clean"].to(device, non_blocking=True)
            s10 = sup_b["score_10"].to(device, non_blocking=True)
            std10 = sup_b["std_10"].to(device, non_blocking=True)
            dom = sup_b["domain_id"].to(device, non_blocking=True)

            sr_img = sup_b["img_ret"].to(device, non_blocking=True)
            sr_art = sup_b["art_ret"].to(device, non_blocking=True)
            sr_sev = sup_b["ret_sev"].to(device, non_blocking=True)

            sp_img = sup_b["img_po"].to(device, non_blocking=True)
            sp_geom = sup_b["geom_po"].to(device, non_blocking=True)
            sp_art = sup_b["art_po"].to(device, non_blocking=True)
            sp_vm = sup_b["vis_mask"].to(device, non_blocking=True)

            sfh_img = sup_b["img_fh"].to(device, non_blocking=True)
            sfh_art = sup_b["art_fh"].to(device, non_blocking=True)
            sfh_vm = sup_b["fh_vis_mask"].to(device, non_blocking=True)

            slq_img = sup_b["img_lq"].to(device, non_blocking=True)
            slq_art = sup_b["art_lq"].to(device, non_blocking=True)

            # 2) 无标签野外四视图 (CelebA + FairFace: Clean + Retouch + Pose/Occlusion + FlashOil/CheekHair)
            uc_img = unl_b["img_clean"].to(device, non_blocking=True)
            uc_geom = unl_b["geom_clean"].to(device, non_blocking=True)
            uc_art = unl_b["art_clean"].to(device, non_blocking=True)
            u_qok = unl_b["qual_ok"].to(device, non_blocking=True)

            ur_img = unl_b["img_ret"].to(device, non_blocking=True)
            ur_art = unl_b["art_ret"].to(device, non_blocking=True)
            ur_sev = unl_b["ret_sev"].to(device, non_blocking=True)

            up_img = unl_b["img_po"].to(device, non_blocking=True)
            up_geom = unl_b["geom_po"].to(device, non_blocking=True)
            up_art = unl_b["art_po"].to(device, non_blocking=True)
            up_vm = unl_b["vis_mask"].to(device, non_blocking=True)

            ufh_img = unl_b["img_fh"].to(device, non_blocking=True)
            ufh_art = unl_b["art_fh"].to(device, non_blocking=True)
            ufh_vm = unl_b["fh_vis_mask"].to(device, non_blocking=True)

            target_prob = gaussian_target_distribution(s10, std10, student.bin_centers)
            sw = compute_extreme_sample_weights(s10)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                # A. 有监督前向
                out_sc = student(sc_img, sc_img, sc_geom, sc_art, dom, grl_lambda=grl_lam)
                out_sr = student(sr_img, sr_img, sc_geom, sr_art, dom, grl_lambda=grl_lam)
                out_sp = student(sp_img, sp_img, sp_geom, sp_art, dom, grl_lambda=0.0)
                out_sfh = student(sfh_img, sfh_img, sc_geom, sfh_art, dom, grl_lambda=0.0)
                out_slq = student(slq_img, slq_img, sc_geom, slq_art, dom, grl_lambda=0.0)

                sup_main, _ = compute_combo_ldl_loss(out_sc["prob_41"], out_sc["score_10"], target_prob, s10, sw)
                sup_bone, _ = compute_combo_ldl_loss(out_sc["bone_prob_41"], out_sc["bone_score_10"], target_prob, s10, sw)

                loss_ret_sup = anti_retouch_invariance_loss(out_sc, out_sr, allow_upward_margin=0.0)
                loss_po_sup = bounded_pose_occlusion_loss(out_sc, out_sp, vis_mask_224=sp_vm, tolerance_10=0.35)
                loss_fh_sup = flash_hair_invariance_loss(out_sc, out_sfh, vis_mask_224=sfh_vm)
                loss_lq_sup = low_quality_anti_hallucination_loss(out_sc, out_slq, hard_cap_10=4.30, min_drop_10=0.85)

                # 干净图可见性掩码全 1 锚定，防止注意力坍缩
                ones_16 = torch.ones_like(out_sc["dino_vis"])
                ones_14 = torch.ones_like(out_sc["conv_vis"])
                vis_clean_reg = 0.15 * (F.mse_loss(out_sc["dino_vis"], ones_16) + F.mse_loss(out_sc["conv_vis"], ones_14))

                # B. 无监督野外 EMA Mean-Teacher 锚点生成 (无人工标签！)
                with torch.no_grad():
                    ema_teacher.eval()
                    d_unl = torch.zeros(uc_img.shape[0], dtype=torch.long, device=device)
                    t_uc1 = ema_teacher(uc_img, uc_img, uc_geom, uc_art, d_unl, grl_lambda=0.0)
                    uc_flip = torch.flip(uc_img, dims=[-1])
                    ug_flip = uc_geom.clone()
                    ug_flip[:, 23] = -ug_flip[:, 23]
                    ug_flip[:, 28], ug_flip[:, 29] = uc_geom[:, 29], uc_geom[:, 28]
                    t_uc2 = ema_teacher(uc_flip, uc_flip, ug_flip, uc_art, d_unl, grl_lambda=0.0)

                    t_prob = 0.5 * (t_uc1["prob_41"] + t_uc2["prob_41"])
                    t_score = 0.5 * (t_uc1["score_10"] + t_uc2["score_10"])
                    t_bone = 0.5 * (t_uc1["bone_score_10"] + t_uc2["bone_score_10"])
                    t_unc = 0.5 * (t_uc1["uncertainty_10"] + t_uc2["uncertainty_10"])
                    # 置信度与画质联合门控：剔除严重失焦模糊/暗黑废片充当无监督高分锚点
                    conf_mask = ((t_unc < 1.85).float()) * u_qok

                d_unl = torch.zeros(uc_img.shape[0], dtype=torch.long, device=device)
                out_uc = student(uc_img, uc_img, uc_geom, uc_art, d_unl, grl_lambda=grl_lam)
                out_ur = student(ur_img, ur_img, uc_geom, ur_art, d_unl, grl_lambda=grl_lam)
                out_up = student(up_img, up_img, up_geom, up_art, d_unl, grl_lambda=0.0)
                out_ufh = student(ufh_img, ufh_img, uc_geom, ufh_art, d_unl, grl_lambda=0.0)

                t_anchor = {"prob_41": t_prob, "score_10": t_score, "bone_score_10": t_bone}
                # 无监督干净对齐 + 无监督抗美颜防虚高 + 无监督抗侧脸遮挡有界平滑 + 无监督抗油光斑点&黑发切脸不变性
                eps = 1e-6
                unl_clean_kl = torch.sum(
                    t_prob * (torch.log(t_prob.clamp(min=eps)) - torch.log(out_uc["prob_41"].clamp(min=eps))),
                    dim=-1,
                )
                unl_clean_loss = (unl_clean_kl * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)
                loss_ret_unl = anti_retouch_invariance_loss(t_anchor, out_ur, allow_upward_margin=0.0)
                loss_po_unl = bounded_pose_occlusion_loss(t_anchor, out_up, vis_mask_224=up_vm, tolerance_10=0.35)
                loss_fh_unl = flash_hair_invariance_loss(t_anchor, out_ufh, vis_mask_224=ufh_vm)

                # C. GRL 对抗伪影分类损失 + 显式生物标志物诊断头损失（显式教会诊断头：直闪油光+黑发切脸拥有真实毛孔，绝非磨皮美颜！）
                bs_s, bs_u = sc_img.shape[0], uc_img.shape[0]
                clean_targets = torch.zeros((bs_s + bs_u, 2), device=device)
                fh_targets = torch.zeros((bs_s + bs_u, 2), device=device)
                fh_targets[:, 1] = 0.12  # 仅有极轻微局部点状闪光，磨皮概率严格为 0
                ret_targets = torch.stack(
                    [torch.cat([sr_sev, ur_sev]), torch.cat([sr_sev, ur_sev]) * 0.9],
                    dim=-1,
                )
                adv_logits = torch.cat([
                    out_sc["adv_retouch_logits"],
                    out_uc["adv_retouch_logits"],
                    out_sr["adv_retouch_logits"],
                    out_ur["adv_retouch_logits"],
                ], dim=0)
                diag_logits = torch.cat([
                    out_sc["diag_art_logits"],
                    out_uc["diag_art_logits"],
                    out_sfh["diag_art_logits"],
                    out_ufh["diag_art_logits"],
                    out_sr["diag_art_logits"],
                    out_ur["diag_art_logits"],
                ], dim=0)
                adv_labels = torch.cat([clean_targets, ret_targets], dim=0)
                diag_labels = torch.cat([clean_targets, fh_targets, ret_targets], dim=0)

                adv_loss = F.binary_cross_entropy_with_logits(adv_logits, adv_labels)
                diag_loss = F.binary_cross_entropy_with_logits(diag_logits, diag_labels)

                loss = (
                    sup_main
                    + 0.40 * sup_bone
                    + 0.55 * loss_ret_sup
                    + 0.55 * loss_po_sup
                    + 0.65 * loss_fh_sup
                    + 0.50 * loss_lq_sup
                    + 0.40 * unl_clean_loss
                    + 0.45 * loss_ret_unl
                    + 0.45 * loss_po_unl
                    + 0.55 * loss_fh_unl
                    + 0.20 * adv_loss
                    + 0.20 * diag_loss
                    + vis_clean_reg
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()

            update_ema(student, ema_teacher, decay=0.993)
            loss_meter += float(loss.detach())
            steps += 1

        scheduler.step()
        val_res = evaluate_supervised_and_stress(
            ema_teacher, args.data_dir,
            scut["rel_paths"][va_idx], scut["scores_10"][va_idx],
            scut["geoms"][va_idx], scut["arts"][va_idx], scut["is_female"][va_idx],
            device=device, use_tta=False,
        )
        ov = val_res["overall"]
        ar = val_res["anti_retouch_stress"]
        sp = val_res["side_pose_28deg_stress"]
        oc = val_res["partial_occlusion_stress"]
        fh = val_res["flash_oil_cheek_hair_stress"]

        # 综合选优指标：兼顾干净正脸高相关性 + 防美颜虚高 + 侧脸遮挡低跳水 + 直闪油光&黑发切脸严格不变性
        comp = (
            ov["pearson_r"] * 10.0
            - ov["mae_10"] * 0.8
            - max(0.0, ar["mean_signed_shift_10"]) * 3.0
            - sp["mean_abs_drift_10"] * 1.2
            - oc["mean_abs_drift_10"] * 1.2
            - fh["mean_abs_drift_10"] * 1.6
            - max(0.0, -fh["mean_signed_shift_10"]) * 2.5
        )
        if comp > best_composite_metric:
            best_composite_metric = comp
            best_teacher_state = {k: v.cpu() for k, v in ema_teacher.state_dict().items()}
            # 实时增量落盘最优 FP16 权重，防止任何网络闪断丢失进度
            torch.save(
                {
                    "arch": "HybridBeautyNet10",
                    "version": "3.2.0",
                    "scale": "0.0-10.0",
                    "num_bins": NUM_BINS,
                    "dino_name": ema_teacher.dino_name,
                    "conv_name": ema_teacher.conv_name,
                    "geom_dim": 32,
                    "artifact_dim": 8,
                    "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in best_teacher_state.items()},
                },
                os.path.join(args.out_dir, "unibeauty_v3_ema_fp16.pt"),
            )

        print(
            f"[P2 Ep {epoch:02d}] loss={loss_meter/max(1,steps):.4f} | EMA Val r={ov['pearson_r']:.4f} MAE={ov['mae_10']:.3f} | "
            f"美颜={ar['mean_signed_shift_10']:+.3f}(防涨{ar['non_inflation_rate_pct']:.1f}%) | "
            f"侧脸={sp['mean_abs_drift_10']:.3f} | 遮挡={oc['mean_abs_drift_10']:.3f} | "
            f"油光碎发偏移={fh['mean_signed_shift_10']:+.3f}(|Δ|={fh['mean_abs_drift_10']:.3f}) ({time.time()-t_ep:.1f}s)"
        )
        history.append({"epoch": epoch, "phase": 2, "train_loss": round(loss_meter / max(1, steps), 4), "val": val_res})

    if best_teacher_state is not None:
        ema_teacher.load_state_dict({k: v.to(device) for k, v in best_teacher_state.items()})

    # ==================== 全面多视角对比验证与多源基准审计 ====================
    print("\n=== 正在执行 4 大视角 × 3 大独立数据集 (SCUT-Test + CelebA-Wild + FairFace-7族裔) 终极评测 ===")
    te_paths = scut["rel_paths"][te_idx]
    te_scores = scut["scores_10"][te_idx]
    te_geoms = scut["geoms"][te_idx]
    te_arts = scut["arts"][te_idx]
    te_fem = scut["is_female"][te_idx]

    ref_key = (
        "2_naive_appearance_baseline_ep6"
        if args.phase1_epochs > 0
        else "2_prev_v30_before_flash_hair_fix"
    )
    multi_perspective_scut = {
        "1_pure_bone_geometry_view": evaluate_supervised_and_stress(
            ema_teacher, args.data_dir, te_paths, te_scores, te_geoms, te_arts, te_fem,
            device=device, use_tta=True, use_bone_score=True,
        ),
    }
    if baseline_model_copy is not None:
        multi_perspective_scut[ref_key] = evaluate_supervised_and_stress(
            baseline_model_copy, args.data_dir, te_paths, te_scores, te_geoms, te_arts, te_fem,
            device=device, use_tta=True, use_bone_score=False,
        )
    multi_perspective_scut["3_debiased_student_single_view"] = evaluate_supervised_and_stress(
        student, args.data_dir, te_paths, te_scores, te_geoms, te_arts, te_fem,
        device=device, use_tta=False, use_bone_score=False,
    )
    multi_perspective_scut["4_unibeauty_v3_ema_teacher_tta"] = evaluate_supervised_and_stress(
        ema_teacher, args.data_dir, te_paths, te_scores, te_geoms, te_arts, te_fem,
        device=device, use_tta=True, use_bone_score=False,
    )

    wild_baseline = evaluate_wild_benchmarks(baseline_model_copy, args.data_dir, device) if baseline_model_copy is not None else {}
    wild_v3_ema = evaluate_wild_benchmarks(ema_teacher, args.data_dir, device)

    # 保存 FP16 紧凑生产级权重
    fp16_state = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in ema_teacher.state_dict().items()}
    ckpt_path = os.path.join(args.out_dir, "unibeauty_v3_ema_fp16.pt")
    torch.save(
        {
            "arch": "HybridBeautyNet10",
            "version": "3.1.0",
            "scale": "0.0-10.0",
            "num_bins": NUM_BINS,
            "dino_name": ema_teacher.dino_name,
            "conv_name": ema_teacher.conv_name,
            "geom_dim": 32,
            "artifact_dim": 8,
            "state_dict": fp16_state,
            "scut_test_summary": multi_perspective_scut["4_unibeauty_v3_ema_teacher_tta"],
        },
        ckpt_path,
    )

    report = {
        "model": "UniBeauty-v3 (HybridBeautyNet-10)",
        "score_scale": "0.0 - 10.0 (41-bin LDL)",
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "Phase1_epochs": args.phase1_epochs,
        "Phase2_epochs": args.phase2_epochs,
        "multi_perspective_scut_test_550": multi_perspective_scut,
        "wild_benchmarks_comparison": {
            "naive_baseline_ep6": wild_baseline,
            "unibeauty_v3_ema_teacher": wild_v3_ema,
        },
        "training_history": history,
        "checkpoint_path": ckpt_path,
        "checkpoint_size_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
    }

    report_path = os.path.join(args.out_dir, "unibeauty_v3_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== 训练与多视角验证全部完成！核心指标摘要 ===")
    print(json.dumps({
        "multi_perspective_scut_test_550": multi_perspective_scut,
        "wild_unibeauty_v3": wild_v3_ema,
        "wild_naive_baseline": wild_baseline,
        "checkpoint_size_mb": report["checkpoint_size_mb"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
