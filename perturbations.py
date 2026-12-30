"""
可控伪影与真实姿态/遮挡扰动引擎（用于一致性正则化训练 + 抗偏倚/抗遮挡压力测试）。

包含两类正交物理退化算子：
1. 过度美颜/皮肤过曝/磨皮造影算子 (apply_beauty_retouch)：
   - 保边双边滤波磨皮（抹除皮肤毛孔与微瑕疵，但保留眉眼唇锐利边界）
   - 冷白皮高调 Gamma 提亮与高光过曝截断
   - 柔焦光晕 (Soft-bloom) + 唇颊饱和度拉升
   训练约束：施加该算子后，预测颜值分【严禁虚高上涨】（非对称防膨胀一致性损失）。

2. 侧脸透视旋转与局部遮挡算子 (apply_pose_and_occlusion)：
   - 三维偏航/俯仰单应性透视投影形变（模拟 18°~38° 侧拍近大远小透视）
   - 刘海/侧发遮挡、手部/物体挡脸颊下巴、眼镜框条带、半脸侧逆光阴影
   训练约束：施加该算子后，预测颜值分【允许 ±0.35 分以内的自然小幅波动，严惩大幅跳水】。
"""

import math
from typing import Tuple

import cv2
import numpy as np


def apply_beauty_retouch(
    img_rgb: np.ndarray,
    severity: float = 0.75,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, float]:
    """
    对输入 RGB 人脸图施加逼真的“网红美颜磨皮 + 冷白皮过曝 + 柔焦滤镜”。
    返回 (retouched_rgb_uint8, actual_severity_float)。
    """
    if rng is None:
        rng = np.random.default_rng()

    sev = float(np.clip(severity, 0.15, 1.0))
    H, W = img_rgb.shape[:2]

    # 1. 保边双边滤波磨皮（224x224 分辨率下 d=5/7 即可精准抹平毛孔纹理并保留五官边缘，吞吐提升 3 倍）
    d = 5 if sev < 0.6 else 7
    sigma_color = 30.0 + 48.0 * sev
    sigma_space = 8.0 + 10.0 * sev
    smooth = cv2.bilateralFilter(img_rgb, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    if sev > 0.72:
        smooth = cv2.bilateralFilter(smooth, d=5, sigmaColor=sigma_color * 0.8, sigmaSpace=sigma_space * 0.8)

    # 构造软皮肤掩码（重点磨皮皮肤，减少对眼球高光的过度涂抹）
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Cr, Cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin_mask = (
        np.clip(1.0 - np.abs(Cr - 150.0) / 32.0, 0.0, 1.0)
        * np.clip(1.0 - np.abs(Cb - 108.0) / 32.0, 0.0, 1.0)
    )
    skin_mask = cv2.GaussianBlur(skin_mask, (15, 15), 5.0)[:, :, None]
    blend_alpha = (0.55 + 0.40 * sev) * skin_mask
    out = img_rgb.astype(np.float32) * (1.0 - blend_alpha) + smooth.astype(np.float32) * blend_alpha

    # 2. 冷白皮 Gamma 过曝提亮 + 轻微去黄增粉蓝调
    out_norm = np.clip(out / 255.0, 0.0, 1.0)
    gamma = max(0.56, 1.0 - 0.36 * sev)  # gamma < 1 显著提亮中暗部并推高皮肤曝光
    gain = 1.0 + 0.16 * sev
    out_norm = np.clip((out_norm ** gamma) * gain, 0.0, 1.0)

    # 冷白皮色温偏移（微升 R/B，微压黄调）
    out_norm[:, :, 0] = np.clip(out_norm[:, :, 0] * (1.0 + 0.03 * sev), 0.0, 1.0)
    out_norm[:, :, 2] = np.clip(out_norm[:, :, 2] * (1.0 + 0.05 * sev), 0.0, 1.0)

    # 3. 柔焦高光晕染 (Soft Glow Bloom)
    glow = cv2.GaussianBlur(out_norm, (0, 0), sigmaX=6.0)
    bloom_w = 0.12 + 0.18 * sev
    out_norm = np.clip(out_norm * (1.0 - 0.4 * bloom_w) + glow * bloom_w, 0.0, 1.0)

    # 4. 局部边缘微锐化（模拟美颜 App 磨皮后再加清晰度锐化眼睫毛和唇线）
    blur_small = cv2.GaussianBlur(out_norm, (3, 3), 0.8)
    detail = out_norm - blur_small
    non_skin = 1.0 - 0.85 * skin_mask
    out_norm = np.clip(out_norm + detail * (0.45 * sev) * non_skin, 0.0, 1.0)

    return (out_norm * 255.0).round().astype(np.uint8), sev


def apply_side_pose_warp(
    img_rgb: np.ndarray,
    yaw_deg: float = 28.0,
    pitch_deg: float = 6.0,
) -> np.ndarray:
    """
    通过虚拟相机平面三维旋转单应性投影 (3D Planar Perspective Homography)，
    逼真模拟侧脸角度拍照引起的半脸透视压缩与近大远小效应。
    """
    H, W = img_rgb.shape[:2]
    f = 1.15 * max(H, W)
    cx, cy = W * 0.5, H * 0.5

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    cy_w, sy_w = math.cos(yaw), math.sin(yaw)
    cp_w, sp_w = math.cos(pitch), math.sin(pitch)

    Ry = np.array(
        [[cy_w, 0.0, sy_w], [0.0, 1.0, 0.0], [-sy_w, 0.0, cy_w]],
        dtype=np.float64,
    )
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, cp_w, -sp_w], [0.0, sp_w, cp_w]],
        dtype=np.float64,
    )
    R = Rx @ Ry

    src_corners = np.array(
        [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]],
        dtype=np.float32,
    )
    pts_3d = np.zeros((4, 3), dtype=np.float64)
    pts_3d[:, 0] = src_corners[:, 0] - cx
    pts_3d[:, 1] = src_corners[:, 1] - cy
    pts_3d[:, 2] = 0.0

    rot_3d = (R @ pts_3d.T).T
    z_proj = f + rot_3d[:, 2]
    dst_corners = np.zeros((4, 2), dtype=np.float32)
    dst_corners[:, 0] = (rot_3d[:, 0] * f / np.maximum(60.0, z_proj)) + cx
    dst_corners[:, 1] = (rot_3d[:, 1] * f / np.maximum(60.0, z_proj)) + cy

    H_mat = cv2.getPerspectiveTransform(src_corners, dst_corners)
    warped = cv2.warpPerspective(
        img_rgb,
        H_mat,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped


def apply_partial_occlusion(
    img_rgb: np.ndarray,
    mode: str = "random",
    severity: float = 0.6,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    对对齐人脸施加真实生活场景中的局部遮挡（侧刘海/手挡脸颊/墨镜镜框/半脸阴阳脸阴影），
    同时返回空间可见性软掩码 visibility_mask (H, W) in [0, 1]。
    """
    if rng is None:
        rng = np.random.default_rng()

    H, W = img_rgb.shape[:2]
    out = img_rgb.copy().astype(np.float32)
    vis_mask = np.ones((H, W), dtype=np.float32)
    sev = float(np.clip(severity, 0.2, 1.0))

    modes = ["side_hair", "cheek_hand", "glasses_band", "half_shadow"]
    chosen = rng.choice(modes) if mode == "random" else mode

    if chosen == "side_hair":
        # 单侧斜刘海/碎发遮挡额角与单侧眼尾脸颊
        is_left = bool(rng.integers(0, 2) == 0)
        hair_color = np.array([rng.uniform(18, 55), rng.uniform(15, 45), rng.uniform(12, 38)], dtype=np.float32)
        occ_w = int(round(W * (0.20 + 0.14 * sev)))
        poly = np.zeros((H, W), dtype=np.float32)
        if is_left:
            pts = np.array([[0, 0], [occ_w + 35, 0], [occ_w - 8, int(H * 0.78)], [0, int(H * 0.90)]], dtype=np.int32)
        else:
            pts = np.array([[W, 0], [W - occ_w - 35, 0], [W - occ_w + 8, int(H * 0.78)], [W, int(H * 0.90)]], dtype=np.int32)
        cv2.fillConvexPoly(poly, pts, 1.0)
        poly = cv2.GaussianBlur(poly, (19, 19), 6.0)
        out = out * (1.0 - poly[:, :, None]) + hair_color[None, None, :] * poly[:, :, None]
        vis_mask *= (1.0 - 0.85 * poly)

    elif chosen == "cheek_hand":
        # 托腮/拿手机/水杯遮挡单侧下脸颊或下巴局部（保留眉眼与鼻梁可见）
        cx = int(rng.uniform(W * 0.24, W * 0.76))
        cy = int(rng.uniform(H * 0.62, H * 0.84))
        rx = int(round(W * (0.14 + 0.09 * sev)))
        ry = int(round(H * (0.13 + 0.09 * sev)))
        block = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(block, (cx, cy), (rx, ry), float(rng.uniform(-25, 25)), 0, 360, 1.0, -1)
        block = cv2.GaussianBlur(block, (13, 13), 4.0)
        fill_col = np.array([rng.uniform(60, 190), rng.uniform(60, 180), rng.uniform(60, 180)], dtype=np.float32)
        out = out * (1.0 - block[:, :, None]) + fill_col[None, None, :] * block[:, :, None]
        vis_mask *= (1.0 - 0.90 * block)

    elif chosen == "glasses_band":
        # 粗框眼镜/刘海压眉或局部条带遮挡
        band = np.zeros((H, W), dtype=np.float32)
        y_c = int(round(H * 0.38))
        r_eye = int(round(W * (0.11 + 0.03 * sev)))
        frame_th = max(3, int(round(4 + 4 * sev)))
        cv2.circle(band, (int(W * 0.33), y_c), r_eye, 1.0, frame_th)
        cv2.circle(band, (int(W * 0.67), y_c), r_eye, 1.0, frame_th)
        cv2.line(band, (int(W * 0.33 + r_eye), y_c), (int(W * 0.67 - r_eye), y_c), 1.0, frame_th)
        if sev > 0.65:
            # 半透明茶色墨镜镜片
            lens = np.zeros((H, W), dtype=np.float32)
            cv2.circle(lens, (int(W * 0.33), y_c), r_eye - 1, 0.55, -1)
            cv2.circle(lens, (int(W * 0.67), y_c), r_eye - 1, 0.55, -1)
            band = np.maximum(band, lens)
        band = cv2.GaussianBlur(band, (5, 5), 1.2)
        frame_col = np.array([28.0, 26.0, 26.0], dtype=np.float32)
        out = out * (1.0 - band[:, :, None]) + frame_col[None, None, :] * band[:, :, None]
        vis_mask *= (1.0 - 0.70 * band)

    else:  # half_shadow
        # 强烈侧逆光/阴阳脸环境阴影（不改变真实骨相，但严重干扰传统 CNN 全局亮度）
        xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        if rng.integers(0, 2) == 0:
            xs = 1.0 - xs
        shadow = np.clip(0.28 + (0.72 * (xs ** (0.8 + 0.9 * sev))), 0.25, 1.0)
        out = out * shadow[:, :, None]
        vis_mask *= np.clip(shadow + 0.25, 0.4, 1.0)

    return np.clip(out, 0.0, 255.0).round().astype(np.uint8), vis_mask


def apply_combined_pose_occlusion(
    img_rgb: np.ndarray,
    severity: float = 0.65,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """组合侧脸透视旋转 + 局部遮挡，用于训练有界平滑一致性 (|Δscore| <= 0.35)。"""
    if rng is None:
        rng = np.random.default_rng()
    sign = -1.0 if rng.integers(0, 2) == 0 else 1.0
    yaw = sign * float(rng.uniform(18.0, 20.0 + 18.0 * severity))
    pitch = float(rng.uniform(-10.0, 10.0)) * severity
    warped = apply_side_pose_warp(img_rgb, yaw_deg=yaw, pitch_deg=pitch)
    if rng.random() < 0.80:
        warped, vis_mask = apply_partial_occlusion(warped, mode="random", severity=severity, rng=rng)
    else:
        vis_mask = np.ones(img_rgb.shape[:2], dtype=np.float32)
    return warped, vis_mask
