"""
可控伪影与真实姿态/遮挡/闪光油光碎发扰动引擎（用于一致性正则化训练 + 抗偏倚/抗遮挡/抗生图伪影压力测试）。

包含三类正交物理退化算子：
1. 过度美颜/皮肤过曝/磨皮造影算子 (apply_beauty_retouch)：
   - 保边双边滤波磨皮（抹除皮肤毛孔与微瑕疵，但保留眉眼唇锐利边界）
   - 冷白皮高调 Gamma 提亮与高光过曝截断
   - 柔焦光晕 (Soft-bloom) + 唇颊饱和度拉升
   训练约束：施加该算子后，预测颜值分【严禁虚高上涨】（非对称防膨胀一致性损失）。

2. 侧脸透视旋转与局部遮挡算子 (apply_pose_and_occlusion)：
   - 三维偏航/俯仰单应性透视投影形变（模拟 18°~38° 侧拍近大远小透视）
   - 刘海/侧发遮挡、手部/物体挡脸颊下巴、眼镜框条带、半脸侧逆光阴影
   训练约束：施加该算子后，预测颜值分【允许 ±0.35 分以内的自然小幅波动，严惩大幅跳水】。

3. 媒体直闪油光斑点 + 黑发切脸生图算子 (apply_flash_oil_and_cheek_hair)：
   - 模拟红毯/发布会直闪灯在苹果肌、鼻梁鼻尖、额头 T 区与下巴处产生的双尺度水光/油光高光斑与微颗粒反光点（保留真实皮肤毛孔）；
   - 2 倍超采样亚像素抗锯齿三次贝塞尔曲线模拟垂落横切苹果肌、眼尾、额头与下颌线的黑色细碎发丝与发束。
   训练约束：油光反光与碎发切脸属于瞬态打光/发型干扰而非杂乱皮肤瑕疵，施加后预测颜值分【必须严格保持不变，严禁误判掉分】。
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


def _eval_cubic_bezier(p0, p1, p2, p3, num_pts: int = 64) -> np.ndarray:
    """计算二维三次贝塞尔平滑曲线采样点 (num_pts, 2)，用于高速绘制自然垂落的黑发细丝。"""
    t = np.linspace(0.0, 1.0, num_pts, dtype=np.float32)[:, None]
    u = 1.0 - t
    pts = (
        (u ** 3) * p0[None, :]
        + 3.0 * (u ** 2) * t * p1[None, :]
        + 3.0 * u * (t ** 2) * p2[None, :]
        + (t ** 3) * p3[None, :]
    )
    return pts


def apply_flash_oil_and_cheek_hair(
    img_rgb: np.ndarray,
    severity: float = 0.72,
    mode: str = "both",
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    对 224x224 对齐人脸施加逼真的“媒体直闪水光/油光斑点 + 黑发切脸碎发”复合生图扰动（保留真实皮肤毛孔）：
      - mode="oil_only":  仅施加苹果肌/T区/鼻尖/下巴直闪油光高光斑 + 微颗粒油光反光点；
      - mode="hair_only": 仅施加横切苹果肌、眉眼外侧与额头的亚像素抗锯齿黑色发束与碎发丝；
      - mode="both":      同时施加直闪油光斑点 + 黑发切脸（复现典型韩日媒体红毯直闪生图）；
      - mode="random":    按 65% both / 20% oil_only / 15% hair_only 随机采样。
    返回 (perturbed_rgb_uint8, visibility_mask_224_float32, actual_severity_float)。
    """
    if rng is None:
        rng = np.random.default_rng()

    H, W = img_rgb.shape[:2]
    sev = float(np.clip(severity, 0.20, 1.0))
    out = img_rgb.astype(np.float32).copy()
    vis_mask = np.ones((H, W), dtype=np.float32)

    if mode == "random":
        r_draw = float(rng.random())
        chosen = "both" if r_draw < 0.65 else ("oil_only" if r_draw < 0.85 else "hair_only")
    else:
        chosen = mode

    # 软肤色门控（确保直闪油光斑只落在真实皮肤表面，不漂浮在瞳孔、眉毛或背景上）
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Cr, Cb, Y_ch = ycrcb[:, :, 1], ycrcb[:, :, 2], ycrcb[:, :, 0]
    skin_gate = (
        np.clip(1.0 - np.abs(Cr - 151.0) / 30.0, 0.0, 1.0)
        * np.clip(1.0 - np.abs(Cb - 108.0) / 30.0, 0.0, 1.0)
        * np.clip((Y_ch - 55.0) / 45.0, 0.0, 1.0)
    )
    # 排除双眼眼球框，避免油光覆盖瞳孔
    eye_guard = np.ones((H, W), dtype=np.float32)
    eye_guard[72:98, 52:98] = 0.0
    eye_guard[72:98, 126:172] = 0.0
    skin_gate = skin_gate * cv2.GaussianBlur(eye_guard, (7, 7), 1.8)

    # -------------------- 1. 媒体直闪油光斑点 / 水光肌颗粒高光 --------------------
    if chosen in ("both", "oil_only"):
        sx = W / 224.0
        sy = H / 224.0
        # 典型凸面法线朝向镜头的解剖学高光区：(cx, cy, rx, ry, weight)
        zones = [
            # 左苹果肌高光区
            (rng.uniform(57, 73) * sx, rng.uniform(114, 136) * sy, rng.uniform(8, 15) * sx, rng.uniform(10, 18) * sy, rng.uniform(0.75, 1.0)),
            # 右苹果肌高光区
            (rng.uniform(151, 167) * sx, rng.uniform(114, 136) * sy, rng.uniform(8, 15) * sx, rng.uniform(10, 18) * sy, rng.uniform(0.75, 1.0)),
            # 鼻梁高光条
            (rng.uniform(109, 115) * sx, rng.uniform(98, 113) * sy, rng.uniform(2.5, 4.8) * sx, rng.uniform(9, 15) * sy, rng.uniform(0.65, 0.95)),
            # 鼻尖油光点
            (rng.uniform(109, 115) * sx, rng.uniform(123, 130) * sy, rng.uniform(4.0, 6.8) * sx, rng.uniform(3.5, 6.0) * sy, rng.uniform(0.80, 1.05)),
            # 额头 T 区中心高光
            (rng.uniform(98, 126) * sx, rng.uniform(44, 60) * sy, rng.uniform(13, 22) * sx, rng.uniform(7, 13) * sy, rng.uniform(0.60, 0.95)),
            # 下巴高光包
            (rng.uniform(106, 118) * sx, rng.uniform(183, 194) * sy, rng.uniform(6, 11) * sx, rng.uniform(4, 7.5) * sy, rng.uniform(0.45, 0.80)),
        ]

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sheen_map = np.zeros((H, W), dtype=np.float32)
        speckle_map = np.zeros((H, W), dtype=np.float32)

        for (cx, cy, rx, ry, zw) in zones:
            if rng.random() < 0.12:
                continue
            ang = math.radians(float(rng.uniform(-18.0, 18.0)))
            ca, sa = math.cos(ang), math.sin(ang)
            dx = xx - cx
            dy = yy - cy
            xr = ca * dx + sa * dy
            yr = -sa * dx + ca * dy
            d2 = (xr / max(1.5, rx)) ** 2 + (yr / max(1.5, ry)) ** 2
            lobe = np.exp(-0.5 * d2) * float(zw)
            sheen_map = np.maximum(sheen_map, lobe)

            # 在高光核内部撒播高频不规则微颗粒油光斑点（精准复现被 CNN 误判为痘印/皮肤杂乱瑕疵的油光斑！）
            n_glints = int(rng.integers(7, 18))
            for _ in range(n_glints):
                gx = int(round(cx + rng.normal(0.0, rx * 0.48)))
                gy = int(round(cy + rng.normal(0.0, ry * 0.48)))
                if 2 <= gx < W - 2 and 2 <= gy < H - 2:
                    r_dot = int(rng.choice([1, 1, 2]))
                    amp = float(rng.uniform(0.45, 1.0)) * float(zw)
                    cv2.circle(speckle_map, (gx, gy), r_dot, amp, -1, lineType=cv2.LINE_AA)

        # 叠加高频微毛孔镜面闪烁调制（让油光具有真实皮肤起伏颗粒感而非平滑雾化块）
        micro_noise = rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32)
        micro_peaks = np.clip((micro_noise - 0.72) / 0.28, 0.0, 1.0)
        speckle_smooth = cv2.GaussianBlur(speckle_map, (3, 3), 0.75)
        oil_total = (
            (0.24 + 0.26 * sev) * sheen_map
            + (0.35 + 0.42 * sev) * speckle_smooth
            + (0.16 + 0.22 * sev) * (sheen_map ** 1.4) * cv2.GaussianBlur(micro_peaks, (3, 3), 0.55)
        ) * skin_gate
        oil_total = np.clip(oil_total, 0.0, 0.92)

        # 暖白闪光灯镜面高光色 (251, 246, 243)：压低局部色度并拉升亮度，同时在下唇叠加水光唇釉高光点
        flash_rgb = np.array([251.0, 246.0, 243.0], dtype=np.float32)
        out = out * (1.0 - oil_total[:, :, None]) + flash_rgb[None, None, :] * oil_total[:, :, None]

        if rng.random() < 0.75:
            lip_glint = np.zeros((H, W), dtype=np.float32)
            for _ in range(int(rng.integers(4, 10))):
                lx = int(rng.uniform(92 * sx, 132 * sx))
                ly = int(rng.uniform(166 * sy, 176 * sy))
                cv2.circle(lip_glint, (lx, ly), 1, float(rng.uniform(0.45, 0.85)) * sev, -1, lineType=cv2.LINE_AA)
            lip_glint = cv2.GaussianBlur(lip_glint, (3, 3), 0.6)
            out = out * (1.0 - lip_glint[:, :, None]) + flash_rgb[None, None, :] * lip_glint[:, :, None]

        # 模拟新闻直闪硬光微反差与单反高感微颗粒（复现红毯/媒体生图硬朗质感，避免模型将相机颗粒当成皮肤粗糙）
        if rng.random() < 0.65:
            contrast = 1.0 + 0.10 * sev
            out = (out - 128.0) * contrast + 128.0
            grain_sigma = 1.4 + 2.6 * sev
            grain = rng.normal(0.0, grain_sigma, size=out.shape).astype(np.float32)
            out = out + grain

    # -------------------- 2. 亚像素抗锯齿黑发切脸（垂落发束 + 飘散细碎黑发丝） --------------------
    if chosen in ("both", "hair_only"):
        # 使用 2x 超采样画布绘制再 INTER_AREA 缩回，获得真实相机光学级亚像素发丝边缘
        H2, W2 = H * 2, W * 2
        hair_alpha_hi = np.zeros((H2, W2), dtype=np.float32)
        hair_color_hi = np.zeros((H2, W2, 3), dtype=np.float32)

        # 自然东亚深黑/黑棕发色基底
        base_r = float(rng.uniform(14.0, 44.0))
        base_g = float(base_r * rng.uniform(0.80, 0.94))
        base_b = float(base_g * rng.uniform(0.85, 0.98))

        # 决定单侧切脸或双侧切脸（如宋慧乔 #084 左右脸颊均有垂落发丝切过）
        side_choice = int(rng.choice([0, 1, 2], p=[0.30, 0.30, 0.40]))  # 0:左, 1:右, 2:双侧
        active_sides = [0, 1] if side_choice == 2 else [side_choice]

        for side in active_sides:
            # 主垂落切脸发束：从额顶发际线出发，向内弯曲切过眉尾/眼角/苹果肌核心区，再垂向下颌/颈侧
            if side == 0:  # 图像左侧脸颊 (cheek_l x in [46, 82])
                p0 = np.array([rng.uniform(0.14, 0.36) * W2, rng.uniform(-0.02, 0.08) * H2], dtype=np.float32)
                p1 = np.array([rng.uniform(0.14, 0.34) * W2, rng.uniform(0.26, 0.42) * H2], dtype=np.float32)
                p2 = np.array([rng.uniform(0.16, 0.36) * W2, rng.uniform(0.52, 0.70) * H2], dtype=np.float32)
                p3 = np.array([rng.uniform(0.10, 0.35) * W2, rng.uniform(0.82, 1.02) * H2], dtype=np.float32)
            else:          # 图像右侧脸颊 (cheek_r x in [142, 178])
                p0 = np.array([rng.uniform(0.64, 0.86) * W2, rng.uniform(-0.02, 0.08) * H2], dtype=np.float32)
                p1 = np.array([rng.uniform(0.66, 0.86) * W2, rng.uniform(0.26, 0.42) * H2], dtype=np.float32)
                p2 = np.array([rng.uniform(0.64, 0.84) * W2, rng.uniform(0.52, 0.70) * H2], dtype=np.float32)
                p3 = np.array([rng.uniform(0.65, 0.90) * W2, rng.uniform(0.82, 1.02) * H2], dtype=np.float32)

            # 每缕切脸发束由 1 根主干 + 2~4 根紧邻伴生细发丝构成，呈现真实羽毛状半透明发缕质感
            n_sub = int(rng.integers(3, 6))
            for s_i in range(n_sub):
                jitter = np.array([
                    [rng.normal(0.0, 3.2), rng.normal(0.0, 1.5)],
                    [rng.normal(0.0, 5.5), rng.normal(0.0, 3.0)],
                    [rng.normal(0.0, 6.5), rng.normal(0.0, 3.0)],
                    [rng.normal(0.0, 8.5), rng.normal(0.0, 2.5)],
                ], dtype=np.float32)
                curve = _eval_cubic_bezier(p0 + jitter[0], p1 + jitter[1], p2 + jitter[2], p3 + jitter[3], num_pts=64)
                pts_i32 = np.round(curve).astype(np.int32).reshape((-1, 1, 2))

                if s_i == 0:
                    th = int(round(rng.uniform(3.0, 4.5 + 4.5 * sev)))
                    op = float(rng.uniform(0.76, 0.95))
                else:
                    th = int(rng.choice([1, 2, 2, 3]))
                    op = float(rng.uniform(0.32, 0.72))

                layer = np.zeros((H2, W2), dtype=np.float32)
                cv2.polylines(layer, [pts_i32], isClosed=False, color=op, thickness=max(1, th), lineType=cv2.LINE_AA)
                shade = float(rng.uniform(0.85, 1.22))
                c_rgb = np.array([base_r * shade, base_g * shade, base_b * shade], dtype=np.float32)
                mask_upd = layer > hair_alpha_hi
                hair_color_hi[mask_upd] = c_rgb
                hair_alpha_hi = np.maximum(hair_alpha_hi, layer)

        # 额外绘制 2~4 根沿额角/太阳穴自然 C 型弧线垂落切过外眼角或苹果肌的飘散碎黑发丝（避开鼻梁正中直线划痕感）
        n_wisps = int(rng.integers(2, 5))
        for _ in range(n_wisps):
            from_left = bool(rng.integers(0, 2) == 0)
            if from_left:
                x_start = rng.uniform(0.14, 0.44) * W2
                y_start = rng.uniform(-0.02, 0.10) * H2
                x_end = rng.uniform(0.08, 0.36) * W2
                y_end = y_start + rng.uniform(0.28, 0.66) * H2
                bow_x = rng.uniform(-0.12, 0.10) * W2
            else:
                x_start = rng.uniform(0.56, 0.86) * W2
                y_start = rng.uniform(-0.02, 0.10) * H2
                x_end = rng.uniform(0.64, 0.92) * W2
                y_end = y_start + rng.uniform(0.28, 0.66) * H2
                bow_x = rng.uniform(-0.10, 0.12) * W2

            xm1 = 0.68 * x_start + 0.32 * x_end + bow_x
            ym1 = 0.68 * y_start + 0.32 * y_end + rng.normal(0.0, 6.0)
            xm2 = 0.32 * x_start + 0.68 * x_end + bow_x * 0.85
            ym2 = 0.32 * y_start + 0.68 * y_end + rng.normal(0.0, 6.0)

            curve = _eval_cubic_bezier(
                np.array([x_start, y_start], dtype=np.float32),
                np.array([xm1, ym1], dtype=np.float32),
                np.array([xm2, ym2], dtype=np.float32),
                np.array([x_end, y_end], dtype=np.float32),
                num_pts=56,
            )
            pts_i32 = np.round(curve).astype(np.int32).reshape((-1, 1, 2))
            layer = np.zeros((H2, W2), dtype=np.float32)
            th_w = int(rng.choice([1, 1, 2]))
            op_w = float(rng.uniform(0.35, 0.78))
            cv2.polylines(layer, [pts_i32], isClosed=False, color=op_w, thickness=th_w, lineType=cv2.LINE_AA)
            shade = float(rng.uniform(0.88, 1.25))
            c_rgb = np.array([base_r * shade, base_g * shade, base_b * shade], dtype=np.float32)
            mask_upd = layer > hair_alpha_hi
            hair_color_hi[mask_upd] = c_rgb
            hair_alpha_hi = np.maximum(hair_alpha_hi, layer)

        hair_alpha_hi = cv2.GaussianBlur(hair_alpha_hi, (3, 3), 0.55)
        hair_alpha = cv2.resize(hair_alpha_hi, (W, H), interpolation=cv2.INTER_AREA)
        hair_color = cv2.resize(hair_color_hi, (W, H), interpolation=cv2.INTER_AREA)
        hair_alpha = np.clip(hair_alpha, 0.0, 0.96)

        out = out * (1.0 - hair_alpha[:, :, None]) + hair_color * hair_alpha[:, :, None]
        vis_mask = np.clip(1.0 - 0.82 * hair_alpha, 0.15, 1.0)

    out_u8 = np.clip(out, 0.0, 255.0).round().astype(np.uint8)
    return out_u8, vis_mask, sev


def apply_press_ambient_and_dslr_grain(
    img_rgb: np.ndarray,
    severity: float = 0.70,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    模拟红毯/发布会真实生图与棚拍证件照之间的光学域差异（不改变真实五官与皮肤好坏）：
      1) 室内暗场或侧向聚光灯微阴影渐变（避免暗光女星照片被误判掉分）；
      2) 单反镜头 Unsharp-Mask 微锐化与传感器微颗粒；
      3) 轻微暖黄/冷青现场白平衡色温漂移。
    训练约束：预测颜值分应与柔和棚拍原图保持一致。
    """
    if rng is None:
        rng = np.random.default_rng()

    H, W = img_rgb.shape[:2]
    sev = float(np.clip(severity, 0.20, 1.0))
    out = img_rgb.astype(np.float32) / 255.0

    # 1. 暗场环境光或轻微方向性光影
    gamma = float(rng.uniform(1.05, 1.12 + 0.24 * sev))
    out = np.clip(out ** gamma, 0.0, 1.0)
    if rng.random() < 0.70:
        xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        if rng.integers(0, 2) == 0:
            xs = 1.0 - xs
        grad_light = (1.0 - 0.14 * sev) + (0.20 * sev) * xs
        out = np.clip(out * grad_light[:, :, None], 0.0, 1.0)

    # 2. 现场白平衡微偏移
    wb_r = float(rng.uniform(1.0 - 0.05 * sev, 1.0 + 0.06 * sev))
    wb_b = float(rng.uniform(1.0 - 0.06 * sev, 1.0 + 0.05 * sev))
    out[:, :, 0] = np.clip(out[:, :, 0] * wb_r, 0.0, 1.0)
    out[:, :, 2] = np.clip(out[:, :, 2] * wb_b, 0.0, 1.0)

    # 3. 单反镜头微锐化 + 高感颗粒
    blur = cv2.GaussianBlur(out, (3, 3), 0.9)
    out = np.clip(out + (0.35 + 0.55 * sev) * (out - blur), 0.0, 1.0)
    noise = rng.normal(0.0, (0.008 + 0.014 * sev), size=out.shape).astype(np.float32)
    out = np.clip(out + noise, 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


def apply_low_quality_blur_dark(
    img_rgb: np.ndarray,
    severity: float = 0.80,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    模拟极低画质严重失焦模糊 + 欠曝暗沉废片 (lap_var < 22, lum < 75)：
    用于正则化约束模型在无法看清五官细节的严重模糊黑图上绝不能幻觉出 6.0+ 的高分！
    """
    if rng is None:
        rng = np.random.default_rng()

    H, W = img_rgb.shape[:2]
    sev = float(np.clip(severity, 0.40, 1.0))
    small_sz = max(28, int(round(62 - 28 * sev)))
    tiny = cv2.resize(img_rgb, (small_sz, small_sz), interpolation=cv2.INTER_AREA)
    blurry = cv2.resize(tiny, (W, H), interpolation=cv2.INTER_LINEAR)
    blurry = cv2.GaussianBlur(blurry, (7, 7), 1.4 + 1.2 * sev)

    out = blurry.astype(np.float32) * float(rng.uniform(0.36, 0.62 - 0.14 * sev))
    blotch = rng.normal(0.0, 6.0 + 6.0 * sev, size=(H // 4, W // 4, 3)).astype(np.float32)
    blotch_up = cv2.resize(blotch, (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.clip(out + blotch_up, 0.0, 255.0)
    return out.round().astype(np.uint8)
