"""
人脸姿态容忍抗锯齿对齐、局部闪光油光软抑制、3D姿态补偿骨相几何特征（32维）与去碎发/油光干扰的美颜伪影生物标志物（8维）提取模块。

核心设计目标：
1. 解决高分辨率近景下采样混叠与“油光斑点 + 黑发切脸”误判：
   - 引入尺度自适应高斯抗锯齿预滤波 + 三次样条重采样 (warp_affine_antialiased)，消除大图缩至 224x224 时的奈奎斯特高频锯齿噪点；
   - 引入保毛孔的孤立镜面闪光油光软滚降 (attenuate_flash_specular_glints)，仅对局部凸面点状过饱和油光峰值做偏振式柔和回落，不触碰真实毛孔、眼神光及全局冷白皮滤镜；
   - 在 8 维皮肤伪影标志物计算中通过形态学黑帽 (Black-Hat) 细暗丝检测与局部高光峰值掩码剔除黑发切脸边缘与点状水光，防止将发丝与油光误判为杂乱皮肤瑕疵。
2. 解决侧脸拍照大幅掉分：放宽正脸死板裁切，支持大角度侧脸（Yaw ±60°）对齐，
   并在计算左右对称度时显式扣除一阶偏航透视缩放项，避免侧脸被误判为“五官不对称”。
3. 降低过度美颜、皮肤过曝与磨皮偏倚：在纯净皮肤有效像素区与眉眼结构边缘区分别计算高频纹理比、
   全局高光过曝截断率、微对比度熵与柔光晕染指数，为模型提供显式去偏信号。
"""

import math
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


# 标准 224x224 人脸对齐五点模板（双眼中心、鼻尖、左右嘴角）
TEMPLATE_5PT_224 = np.array(
    [
        [74.0, 86.0],   # 左眼（图像左侧）
        [150.0, 86.0],  # 右眼（图像右侧）
        [112.0, 128.0], # 鼻尖
        [82.0, 166.0],  # 左嘴角
        [142.0, 166.0], # 右嘴角
    ],
    dtype=np.float32,
)


def estimate_similarity_transform(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """使用 Umeyama 算法求解二维相似变换矩阵 (2x3)，避免侧脸透视点导致仿射拉伸变形。"""
    num = src_pts.shape[0]
    dim = src_pts.shape[1]
    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    src_demean = src_pts - src_mean
    dst_demean = dst_pts - dst_mean

    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1

    T = np.eye(dim + 1, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            T[:dim, :dim] = U @ Vt
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ Vt
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ Vt

    var_src = np.var(src_demean, axis=0).sum()
    scale = 1.0 if var_src < 1e-8 else float(1.0 / var_src * (S @ d))
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T[:2, :].astype(np.float32)


def warp_affine_antialiased(rgb: np.ndarray, M: np.ndarray, out_size: int = 224) -> np.ndarray:
    """
    保毛孔抗混叠仿射对齐：
    配合上游 LANCZOS 预缩放到 <=512px 的金字塔采样，仅在极端特写 (scale < 0.72) 时施加极轻度抗混叠预滤波，
    避免高斯核抹平真实毛孔微纹理而误触发抗磨皮惩罚，同时彻底消除高分辨率图像的下采样锯齿噪点。
    """
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    src = rgb
    if scale < 0.72:
        sigma = float(np.clip(0.32 * (1.0 / max(scale, 0.15) - 1.0), 0.25, 1.6))
        ksize = int(2 * round(2.0 * sigma) + 1)
        if ksize >= 3:
            src = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return cv2.warpAffine(
        src,
        M,
        (out_size, out_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def attenuate_flash_specular_glints(img_rgb_224: np.ndarray) -> np.ndarray:
    """
    双尺度保毛孔偏振式直闪油光软滚降（同时覆盖 2px 油光微斑点与 25~35px 苹果肌/T区大片水光反光）：
    将亮度分解为 L = L_base_mid + L_pore_detail：
      1) 利用大尺度 (45x45) 与中尺度 (17x17) 双邻域极小基底 L_basal 检测凸面直闪油光凸起 (L - L_basal > 8.0 且 L > 186)；
      2) 仅当面部基底肤色未处于全局死白过曝 (median_skin_L < 218) 时才激活，绝不替网红全局冷白皮过曝滤镜“洗白”；
      3) 严格回填真实高频毛孔细节 L_pore_detail（仅削平单像素极端镜面爆点），并完整保护眼神光与唇部中心。
    """
    if img_rgb_224.shape[:2] != (224, 224):
        return img_rgb_224

    lab = cv2.cvtColor(img_rgb_224, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    # 检测整脸皮肤基底中位亮度：若整脸已被美颜拉成冷白死白过曝 (>=218)，则不予滚降，交由去偏模块严查
    skin_probe = (
        (a >= 130.0) & (a <= 165.0) &
        (b >= 127.0) & (b <= 168.0) &
        (L >= 80.0)
    )
    face_skin_box = np.zeros((224, 224), dtype=bool)
    face_skin_box[38:195, 38:186] = True
    probe_pixels = L[skin_probe & face_skin_box]
    if probe_pixels.size < 120 or float(np.median(probe_pixels)) >= 218.0:
        return img_rgb_224

    # 分离高频毛孔微纹理 (5x5) 与中大尺度基底肤色 (17x17 & 45x45)
    L_smooth5 = cv2.GaussianBlur(L, (5, 5), 1.0)
    L_pore = L - L_smooth5
    L_bg17 = cv2.GaussianBlur(L, (17, 17), 4.5)
    L_bg45 = cv2.GaussianBlur(L, (45, 45), 12.5)
    L_basal = np.minimum(L_bg17, L_bg45)

    a_bg = cv2.GaussianBlur(a, (25, 25), 6.5)
    b_bg = cv2.GaussianBlur(b, (25, 25), 6.5)

    prom = L - L_basal
    chroma = np.hypot(a - 128.0, b - 128.0)

    skin_surround = (
        (a_bg >= 130.0) & (a_bg <= 163.0) &
        (b_bg >= 128.0) & (b_bg <= 167.0) &
        (L_basal >= 90.0) & (L_basal <= 216.0)
    ).astype(np.float32)
    skin_surround = cv2.GaussianBlur(skin_surround, (9, 9), 2.2)

    # 严格保护双眼框（眼神光）与唇齿区
    protect = np.ones((224, 224), dtype=np.float32)
    protect[68:103, 46:178] = 0.0
    protect[148:184, 80:144] = 0.0
    protect = cv2.GaussianBlur(protect, (7, 7), 1.8)

    glint_w = (
        np.clip((prom - 8.0) / 22.0, 0.0, 1.0)
        * np.clip((L - 186.0) / 36.0, 0.0, 1.0)
        * np.clip((32.0 - chroma) / 18.0, 0.0, 1.0)
        * skin_surround
        * protect
    )
    if float(glint_w.max()) < 0.02:
        return img_rgb_224

    glint_w = cv2.GaussianBlur(glint_w, (5, 5), 1.1)
    # 压平大中尺度油光鼓包，同时回填真实毛孔微起伏（仅钳制 >6.0 的极端点状镜面爆点颗粒）
    L_mid_rolled = L_smooth5 - 0.58 * glint_w * np.maximum(0.0, L_smooth5 - (L_basal + 6.5))
    L_pore_clean = np.where(glint_w > 0.25, np.clip(L_pore, -10.0, 4.5), L_pore)
    lab[:, :, 0] = L_mid_rolled + L_pore_clean
    lab[:, :, 1] = a * (1.0 - 0.55 * glint_w) + a_bg * (0.55 * glint_w)
    lab[:, :, 2] = b * (1.0 - 0.55 * glint_w) + b_bg * (0.55 * glint_w)
    lab_u8 = np.clip(lab, 0.0, 255.0).round().astype(np.uint8)
    return cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)


def normalize_press_optics_224(img_rgb_224: np.ndarray) -> np.ndarray:
    """
    媒体单反生图光学带宽与暗场曝光自适应校准（消除 SCUT 柔和棚拍域与新闻特写生图域之间的传感器偏差）：
      1) 超高频单反锐化/背景 LED 摩尔纹软收敛：SCUT-FBP5500 棚拍拉普拉斯方差约 45~165，
         而部分媒体特写或背景屏幕网格高达 300~1000，仅对 >185 的超高频传感器颗粒做保边微收敛，保留真实毛孔；
      2) 清晰暗场环境光自适应提亮：当人像清晰对焦 (lap_var >= 45) 但处于室内/红毯背光暗场 (皮肤中位 L in [75, 132]) 时，
         模拟相机点测光做温和中灰 Gamma 补偿（严禁对失焦模糊黑图 lap_var < 45 提亮，亦不触碰正常曝光与过曝滤镜图）。
    """
    if img_rgb_224.shape[:2] != (224, 224):
        return img_rgb_224

    out = img_rgb_224
    gray_face = cv2.cvtColor(out[36:196, 40:184], cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray_face, cv2.CV_32F).var())

    if lap_var > 185.0:
        w_degrain = float(np.clip((lap_var - 185.0) / 480.0, 0.0, 0.56))
        soft = cv2.GaussianBlur(out, (3, 3), sigmaX=0.68, sigmaY=0.68)
        out = np.clip(out.astype(np.float32) * (1.0 - w_degrain) + soft.astype(np.float32) * w_degrain, 0.0, 255.0).round().astype(np.uint8)
        gray_face = cv2.cvtColor(out[36:196, 40:184], cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray_face, cv2.CV_32F).var())

    if lap_var >= 45.0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        skin_m = (a >= 130.0) & (a <= 165.0) & (b >= 127.0) & (b <= 168.0) & (L >= 45.0)
        box_m = np.zeros((224, 224), dtype=bool)
        box_m[44:188, 44:180] = True
        sp = L[skin_m & box_m]
        if sp.size >= 120:
            med_L = float(np.median(sp))
            if 74.0 <= med_L < 133.0:
                target_L = 138.0
                gamma = float(np.clip(math.log(target_L / 255.0) / math.log(max(med_L, 40.0) / 255.0), 0.78, 1.0))
                lab[:, :, 0] = np.clip(((L / 255.0) ** gamma) * 255.0, 0.0, 255.0)
                out = cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2RGB)

    return out


def extract_yunet_19d_features(
    best_face: np.ndarray,
    aligned_224: np.ndarray,
) -> np.ndarray:
    """
    从 YuNet 5点关键点、检测框及对齐后人像轮廓梯度中提取 19 维尺度不变几何特征（含常数偏置项 1.0），
    用于通过最小二乘校准矩阵精准映射至 MediaPipe 468点 3D 骨相空间，消除无 MediaPipe 环境下的骨相分漂移。
    """
    bw = max(1e-4, float(best_face[2]))
    bh = max(1e-4, float(best_face[3]))
    e_left = np.array([best_face[4], best_face[5]], dtype=np.float32)
    e_right = np.array([best_face[6], best_face[7]], dtype=np.float32)
    nose = np.array([best_face[8], best_face[9]], dtype=np.float32)
    m_left = np.array([best_face[10], best_face[11]], dtype=np.float32)
    m_right = np.array([best_face[12], best_face[13]], dtype=np.float32)

    dx_eye = float(e_right[0] - e_left[0])
    dy_eye = float(e_right[1] - e_left[1])
    eye_dist = float(np.hypot(dx_eye, dy_eye)) + 1e-4
    roll_rad = math.atan2(dy_eye, max(1e-4, abs(dx_eye)))
    roll_deg = math.degrees(roll_rad)

    nose_rx = (float(nose[0]) - float(e_left[0])) / max(1e-4, dx_eye)
    yaw_deg = float(np.clip((nose_rx - 0.50) * 125.0, -60.0, 60.0))
    yaw_cos = max(0.45, math.cos(math.radians(yaw_deg)))

    eye_mid = 0.5 * (e_left + e_right)
    mouth_mid = 0.5 * (m_left + m_right)
    em_dist = float(np.linalg.norm(mouth_mid - eye_mid)) + 1e-4
    nose_ry = float(nose[1] - eye_mid[1]) / em_dist
    pitch_deg = float(np.clip((nose_ry - 0.56) * 85.0, -45.0, 45.0))

    mouth_w = float(np.linalg.norm(m_right - m_left))
    top_to_eye = (float(eye_mid[1]) - float(best_face[1])) / bh
    mouth_to_chin = (float(best_face[1] + bh) - float(mouth_mid[1])) / bh
    em_to_bh = em_dist / bh
    eye_to_bw = eye_dist / bw
    mouth_to_eye = mouth_w / eye_dist
    wh_comp = (bw / yaw_cos) / bh
    lr_mouth_sym = 1.0 - min(1.0, abs(float(nose[0] - m_left[0]) - float(m_right[0] - nose[0])) / (mouth_w + 1e-4))

    # 在对齐后的 224x224 图像上通过肤色掩码宽度直接实测颊骨宽度与下颌内收比例（不再使用死板常数！）
    ycrcb = cv2.cvtColor(aligned_224, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    skin_m = (
        (ycrcb[:, :, 1] >= 129.0) & (ycrcb[:, :, 1] <= 180.0) &
        (ycrcb[:, :, 2] >= 75.0) & (ycrcb[:, :, 2] <= 133.0) &
        (ycrcb[:, :, 0] >= 35.0)
    ).astype(np.float32)
    cheek_span = float(skin_m[110:132, 24:200].mean())
    jaw_span = float(skin_m[154:176, 32:192].mean())
    jaw_taper_est = float(np.clip(jaw_span / max(0.15, cheek_span), 0.45, 1.08))

    gray = cv2.cvtColor(aligned_224, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lr_tex_sym = 1.0 - float(np.clip(np.mean(np.abs(gray[64:176, 44:112] - gray[64:176, 112:180][:, ::-1])) * 2.5, 0.0, 1.0))

    return np.array([
        1.0,
        top_to_eye,
        em_to_bh,
        mouth_to_chin,
        nose_ry,
        eye_to_bw,
        mouth_to_eye,
        mouth_w / bw,
        wh_comp,
        cheek_span,
        jaw_span,
        jaw_taper_est,
        lr_mouth_sym,
        lr_tex_sym,
        abs(yaw_deg) / 65.0,
        yaw_deg / 65.0,
        abs(pitch_deg) / 45.0,
        abs(roll_deg) / 45.0,
        yaw_cos,
    ], dtype=np.float32)


def _compute_clean_skin_roi_mask(
    gray: np.ndarray,
    ycrcb: np.ndarray,
    L_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在 224x224 对齐图上提取剔除了“黑发切脸细丝”与“孤立闪光油光斑点”的纯净皮肤有效掩码：
    返回:
      - valid_skin_mask (224, 224) bool：既非黑发/暗色遮挡边缘，也非孤立镜面闪光点的真实皮肤像素；
      - non_hair_skin_mask (224, 224) bool：仅剔除黑发/暗物遮挡（用于评估全局高光过曝比例）。
    """
    Cr = ycrcb[:, :, 1]
    Cb = ycrcb[:, :, 2]

    # 形态学黑帽算子专门捕获横切亮肤色的 1~5px 深色细发丝（即使亚像素混合后灰度仍达 0.45 也能检出）
    k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)

    is_hair_or_non_skin = (
        (gray < 0.30)
        | (blackhat > 0.065)
        | (Cr < 127.0) | (Cr > 182.0)
        | (Cb < 73.0) | (Cb > 135.0)
    ).astype(np.uint8)

    # 膨胀 3x3 以彻底剥离黑发切过脸颊两侧的陡峭梯度过渡带
    k3 = np.ones((3, 3), np.uint8)
    hair_dilated = cv2.dilate(is_hair_or_non_skin, k3, iterations=1) > 0
    non_hair_skin = ~hair_dilated

    # 区分局部点状闪光油光斑点 (L_norm 显著高于局部邻域，且邻域未整体死白过曝) 与整脸冷白皮过曝
    L_bg = cv2.GaussianBlur(L_norm, (17, 17), 4.5)
    is_local_glint = (
        ((L_norm - L_bg) > 0.042)
        & (L_norm > 0.80)
        & (L_bg < 0.87)
    ).astype(np.uint8)
    glint_dilated = cv2.dilate(is_local_glint, k3, iterations=1) > 0

    valid_skin = non_hair_skin & (~glint_dilated)
    return valid_skin, non_hair_skin


def extract_artifact_biomarkers_8d(img_rgb_224: np.ndarray) -> np.ndarray:
    """
    提取 8 维无监督皮肤美颜/磨皮/过曝/柔光伪影指标（已对黑发切脸与局部闪光油光点去敏）：
      0: pore_to_edge_ratio   - 纯净脸颊额头皮肤高频能量 / 眉眼结构梯度比（越低说明越可能被强行磨皮）
      1: skin_micro_entropy   - 纯净皮肤微纹理局部标准差（剔除发丝边缘与油光点干扰后的磨皮塑料感检测）
      2: overexp_clip_ratio   - 皮肤区大面积高光过曝比例（区分整脸冷白皮过曝与局部微小油光点）
      3: skin_lum_mean        - 纯净皮肤区平均亮度 (冷白皮/强补光提亮水平)
      4: skin_lum_std         - 纯净皮肤区明暗立体对比度（平光/过曝会压扁立体度，且不被黑发拉爆方差）
      5: halo_bloom_index     - 柔光滤镜光晕指数（高斯中频差比值）
      6: chroma_vividness     - 唇颊色彩饱和度异常增幅
      7: global_sharpness     - 全局清晰度（区分对焦模糊与局部选择性美颜磨皮）
    """
    if img_rgb_224.shape[0] != 224 or img_rgb_224.shape[1] != 224:
        interp = cv2.INTER_AREA if img_rgb_224.shape[0] > 224 else cv2.INTER_CUBIC
        img = cv2.resize(img_rgb_224, (224, 224), interpolation=interp)
    else:
        img = img_rgb_224

    img_f = img.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_norm = lab[:, :, 0] / 255.0
    ab_chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0) / 128.0

    valid_skin, non_hair_skin = _compute_clean_skin_roi_mask(gray, ycrcb, L_norm)

    # 固定解剖学皮肤 ROI 掩码（左右脸颊 + 额头中下部）
    roi_mask = np.zeros((224, 224), dtype=bool)
    roi_mask[108:152, 46:82] = True
    roi_mask[108:152, 142:178] = True
    roi_mask[42:68, 84:140] = True

    clean_roi = roi_mask & valid_skin
    if int(clean_roi.sum()) < 80:
        clean_roi = roi_mask & non_hair_skin
    if int(clean_roi.sum()) < 60:
        clean_roi = roi_mask

    non_hair_roi = roi_mask & non_hair_skin
    if int(non_hair_roi.sum()) < 60:
        non_hair_roi = roi_mask

    eye_band = gray[72:102, 54:170]

    # 高频微纹理（仅在剔除了黑发细丝边缘与闪光油光尖峰的纯净皮肤像素上统计）
    high_pass = np.abs(gray - cv2.GaussianBlur(gray, (5, 5), 1.0))
    hp_vals = high_pass[clean_roi]
    hp_skin = float(np.mean(hp_vals))

    gx = cv2.Sobel(eye_band, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(eye_band, cv2.CV_32F, 0, 1, ksize=3)
    edge_eye = float(np.mean(np.hypot(gx, gy))) + 1e-4

    # 1. 皮肤毛孔高频与五官锐度比
    pore_to_edge = float(np.clip((hp_skin / edge_eye) * 4.5, 0.0, 1.5))

    # 2. 纯净皮肤微对比度局部波动
    skin_micro_entropy = float(np.clip(np.std(hp_vals) * 28.0, 0.0, 1.5))

    # 3. 皮肤区大面积过曝高光比例（若整脸皮肤中位数亮度正常 < 0.80，则对小面积点状闪光油光做平滑折减）
    L_clean = L_norm[clean_roi]
    L_nh = L_norm[non_hair_roi]
    rgb_max_nh = np.max(img_f, axis=-1)[non_hair_roi]
    raw_overexp = 0.5 * float(np.mean(L_nh > 0.88)) + 0.5 * float(np.mean(rgb_max_nh > 0.94))
    median_skin_L = float(np.median(L_nh))
    if median_skin_L < 0.80 and raw_overexp < 0.22:
        # 典型直闪点状水光/油光：周围基底肤色正常且高光占比小，折减点状高光误报
        raw_overexp *= 0.35
    overexp_ratio = float(np.clip(raw_overexp, 0.0, 1.0))

    # 4 & 5. 纯净皮肤亮度均值与明暗立体感标准差
    skin_lum_mean = float(np.clip(np.mean(L_clean), 0.0, 1.0))
    skin_lum_std = float(np.clip(np.std(L_clean) * 4.0, 0.0, 1.5))

    # 6. 柔光/朦胧光晕指数
    blur_mid = cv2.GaussianBlur(gray, (15, 15), 4.0)
    blur_wide = cv2.GaussianBlur(gray, (31, 31), 9.0)
    mid_band = float(np.mean(np.abs(blur_mid - blur_wide)[clean_roi])) + 1e-4
    halo_bloom = float(np.clip(mid_band / (hp_skin + 0.008) * 0.25, 0.0, 1.5))

    # 7. 唇颊色彩饱和度增幅（脸颊同样采用剔除黑发后的纯净皮肤区）
    lip_chroma = float(np.mean(ab_chroma[152:180, 84:140]))
    cheek_mask = np.zeros((224, 224), dtype=bool)
    cheek_mask[108:152, 46:82] = True
    cheek_mask[108:152, 142:178] = True
    cheek_clean = cheek_mask & valid_skin
    cheek_chroma = float(np.mean(ab_chroma[cheek_clean])) if int(cheek_clean.sum()) >= 30 else float(np.mean(ab_chroma[cheek_mask]))
    chroma_vividness = float(np.clip(1.6 * lip_chroma + 1.2 * cheek_chroma, 0.0, 1.5))

    # 8. 全局清晰度（拉普拉斯方差对数映射）
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    global_sharpness = float(np.clip(math.log1p(lap_var * 1000.0) / 5.0, 0.0, 1.5))

    return np.array(
        [
            pore_to_edge,
            skin_micro_entropy,
            overexp_ratio,
            skin_lum_mean,
            skin_lum_std,
            halo_bloom,
            chroma_vividness,
            global_sharpness,
        ],
        dtype=np.float32,
    )


class PoseAwareFaceProcessor:
    """
    姿态容忍型人脸对齐 + 32 维三维姿态补偿骨相几何特征提取器。
    优先使用 MediaPipe FaceMesh (468 3D 关键点)，当极端侧脸/重度遮挡未检出时自动平滑回退到中心几何估计，
    绝不因侧脸或局部遮挡直接报错崩溃。
    """

    def __init__(self, task_model_path: Optional[str] = None):
        self._mp_mesh = None
        self._mp_landmarker = None
        self._mp_module = None
        self._yunet = None
        self._yunet_calib = None
        self._haar = None
        try:
            import mediapipe as mp
            self._mp_module = mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._mp_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.35,
                )
            elif hasattr(mp, "tasks"):
                import urllib.request
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                t_path = task_model_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
                if not os.path.exists(t_path):
                    urllib.request.urlretrieve(
                        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                        t_path,
                    )
                base_opts = mp_python.BaseOptions(model_asset_path=t_path)
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=base_opts,
                    num_faces=1,
                    min_face_detection_confidence=0.35,
                    min_face_presence_confidence=0.35,
                )
                self._mp_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        except Exception:
            self._mp_mesh = None
            self._mp_landmarker = None

        # OpenCV 内置 YuNet 5点人脸检测器（无需 mediapipe 即可实现精确五点 Umeyama 相似变换对齐）
        try:
            if hasattr(cv2, "FaceDetectorYN"):
                base_dir = os.path.dirname(os.path.abspath(__file__))
                yunet_candidates = [
                    os.path.join(base_dir, "checkpoints", "face_detection_yunet_2023mar.onnx"),
                    os.path.join(base_dir, "face_detection_yunet_2023mar.onnx"),
                ]
                yunet_path = next((p for p in yunet_candidates if os.path.exists(p)), yunet_candidates[0])
                if not os.path.exists(yunet_path) or os.path.getsize(yunet_path) < 50000:
                    os.makedirs(os.path.dirname(yunet_path), exist_ok=True)
                    import urllib.request
                    urllib.request.urlretrieve(
                        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                        yunet_path,
                    )
                if os.path.exists(yunet_path):
                    self._yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.6, 0.3, 5000)
                calib_candidates = [
                    os.path.join(base_dir, "checkpoints", "yunet_to_mesh32_calib.npz"),
                    os.path.join(base_dir, "yunet_to_mesh32_calib.npz"),
                ]
                for cp in calib_candidates:
                    if os.path.exists(cp):
                        z = np.load(cp)
                        self._yunet_calib = {
                            "W": z["W"].astype(np.float32),
                            "g_min": z["g_min"].astype(np.float32),
                            "g_max": z["g_max"].astype(np.float32),
                        }
                        break
        except Exception:
            self._yunet = None

        try:
            cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(cascade_path):
                self._haar = cv2.CascadeClassifier(cascade_path)
        except Exception:
            self._haar = None

    def close(self):
        if self._mp_mesh is not None:
            try:
                self._mp_mesh.close()
            except Exception:
                pass
            self._mp_mesh = None
        if self._mp_landmarker is not None:
            try:
                self._mp_landmarker.close()
            except Exception:
                pass
            self._mp_landmarker = None

    def process(self, pil_or_np, out_size: int = 224) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        输入 PIL.Image 或 RGB ndarray，输出：
          - aligned_rgb: (out_size, out_size, 3) uint8
          - geom_32d:    (32,) float32 姿态补偿骨相几何与可见性特征
          - artifact_8d: (8,)  float32 美颜/磨皮/过曝生物标志物
          - meta:        诊断字典 (yaw_deg, pitch_deg, roll_deg, detected)
        """
        if isinstance(pil_or_np, Image.Image):
            rgb = np.array(pil_or_np.convert("RGB"))
        else:
            rgb = np.asarray(pil_or_np, dtype=np.uint8)
            if rgb.ndim == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            elif rgb.shape[2] == 4:
                rgb = rgb[:, :, :3]

        H, W = rgb.shape[:2]
        # 对超清大图 (>540px) 先用高质量 LANCZOS 金字塔抗锯齿预缩放至长边 512px：
        # 既匹配 YuNet/MediaPipe 最佳关键点检测尺度，又在保留真实皮肤微毛孔的前提下彻底消除直采混叠噪点
        if max(H, W) > 540:
            scale_pre = 512.0 / float(max(H, W))
            new_w = max(64, int(round(W * scale_pre)))
            new_h = max(64, int(round(H * scale_pre)))
            rgb = np.array(Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.LANCZOS))
            H, W = rgb.shape[:2]

        pts_3d = None
        if self._mp_mesh is not None:
            try:
                res = self._mp_mesh.process(rgb)
                if res.multi_face_landmarks:
                    lms = res.multi_face_landmarks[0].landmark
                    n_pts = min(len(lms), 468)
                    pts_3d = np.array(
                        [[lms[i].x * W, lms[i].y * H, lms[i].z * W] for i in range(n_pts)],
                        dtype=np.float32,
                    )
            except Exception:
                pts_3d = None
        elif self._mp_landmarker is not None and self._mp_module is not None:
            try:
                mp_img = self._mp_module.Image(
                    image_format=self._mp_module.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb),
                )
                res = self._mp_landmarker.detect(mp_img)
                if res.face_landmarks:
                    lms = res.face_landmarks[0]
                    n_pts = min(len(lms), 468)
                    pts_3d = np.array(
                        [[lms[i].x * W, lms[i].y * H, lms[i].z * W] for i in range(n_pts)],
                        dtype=np.float32,
                    )
            except Exception:
                pts_3d = None

        if pts_3d is not None and len(pts_3d) >= 468:
            aligned_224, geom_32d, meta = self._align_and_measure_from_mesh(rgb, pts_3d)
        else:
            aligned_224, geom_32d, meta = self._fallback_align_and_measure(rgb)

        # 1) 对孤立点状闪光灯油光尖峰执行保毛孔偏振式软滚降；2) 对超高频单反颗粒与清晰暗场环境光执行光学带宽校准
        aligned_224 = attenuate_flash_specular_glints(aligned_224)
        aligned_224 = normalize_press_optics_224(aligned_224)
        artifact_8d = extract_artifact_biomarkers_8d(aligned_224)
        if out_size != 224:
            aligned_out = cv2.resize(aligned_224, (out_size, out_size), interpolation=cv2.INTER_AREA if out_size < 224 else cv2.INTER_CUBIC)
        else:
            aligned_out = aligned_224

        return aligned_out, geom_32d, artifact_8d, meta

    def _align_and_measure_from_mesh(self, rgb: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
        # 关键解剖学索引 (MediaPipe Canonical Face Mesh)
        left_eye = 0.5 * (pts[33, :2] + pts[133, :2])
        right_eye = 0.5 * (pts[362, :2] + pts[263, :2])
        nose_tip = pts[1, :2]
        mouth_l = pts[61, :2]
        mouth_r = pts[291, :2]

        src_5pt = np.stack([left_eye, right_eye, nose_tip, mouth_l, mouth_r], axis=0).astype(np.float32)
        M = estimate_similarity_transform(src_5pt, TEMPLATE_5PT_224)
        aligned_224 = warp_affine_antialiased(rgb, M, out_size=224)

        # 估计三维姿态角 (Yaw, Pitch, Roll)
        dx_eye = float(right_eye[0] - left_eye[0])
        dy_eye = float(right_eye[1] - left_eye[1])
        roll_rad = math.atan2(dy_eye, max(1e-4, abs(dx_eye)))
        roll_deg = math.degrees(roll_rad)

        # 利用左右颊骨边界 (234, 454) 与鼻尖投影比例 + Z 深度联合估计偏航角 Yaw
        cheek_l = pts[234]
        cheek_r = pts[454]
        forehead_top = pts[10]
        chin_bottom = pts[152]
        brow_mid = pts[9]
        subnasale = pts[2]
        upper_lip = pts[13]
        lower_lip = pts[14]
        jaw_l = pts[172]
        jaw_r = pts[397]

        face_w_3d = float(np.linalg.norm(cheek_r - cheek_l)) + 1e-4
        face_h_3d = float(np.linalg.norm(chin_bottom - forehead_top)) + 1e-4
        eye_dist_3d = float(np.linalg.norm(pts[263] - pts[33])) + 1e-4

        dist_l_nose_2d = float(np.linalg.norm(nose_tip - cheek_l[:2]))
        dist_r_nose_2d = float(np.linalg.norm(cheek_r[:2] - nose_tip))
        lr_asym_raw = (dist_l_nose_2d - dist_r_nose_2d) / (dist_l_nose_2d + dist_r_nose_2d + 1e-4)
        dz_cheeks = float(cheek_r[2] - cheek_l[2]) / face_w_3d
        yaw_est_deg = float(np.clip(38.0 * lr_asym_raw + 32.0 * dz_cheeks, -65.0, 65.0))
        yaw_cos = max(0.45, math.cos(math.radians(yaw_est_deg)))

        eye_mid_3d = 0.5 * (pts[33] + pts[263])
        mouth_mid_3d = 0.5 * (pts[61] + pts[291])
        nose_rel_y = float(pts[1, 1] - eye_mid_3d[1]) / max(1e-4, float(mouth_mid_3d[1] - eye_mid_3d[1]))
        pitch_est_deg = float(np.clip((nose_rel_y - 0.56) * 90.0, -45.0, 45.0))

        # 3D 欧氏距离对平面旋转与轻中度偏航天然具有强鲁棒性，再辅以 yaw_cos 透视补偿
        upper_third = float(np.linalg.norm(brow_mid - forehead_top)) / face_h_3d
        mid_third = float(np.linalg.norm(subnasale - brow_mid)) / face_h_3d
        lower_third = float(np.linalg.norm(chin_bottom - subnasale)) / face_h_3d

        # 三庭均衡偏离度（越小越均衡）
        thirds_balance = 1.0 - float(np.clip(abs(upper_third - 0.33) + abs(mid_third - 0.33) + abs(lower_third - 0.34), 0.0, 1.0))

        # 人中与下巴比例（幼态/骨相协调核心指标，理想约 0.45~0.55）
        philtrum_len = float(np.linalg.norm(upper_lip - subnasale))
        chin_len = float(np.linalg.norm(chin_bottom - lower_lip)) + 1e-4
        philtrum_chin_ratio = float(np.clip(philtrum_len / chin_len, 0.1, 1.5))

        # 五眼与眼型性二态指标
        eye_l_w = float(np.linalg.norm(pts[133] - pts[33]))
        eye_r_w = float(np.linalg.norm(pts[263] - pts[362]))
        eye_l_h = float(np.linalg.norm(pts[159] - pts[145]))
        eye_r_h = float(np.linalg.norm(pts[386] - pts[374]))
        intercanthal = float(np.linalg.norm(pts[362] - pts[133]))

        eye_w_mean = 0.5 * (eye_l_w + eye_r_w)
        eye_h_mean = 0.5 * (eye_l_h + eye_r_h)
        eye_aspect = float(np.clip(eye_h_mean / (eye_w_mean + 1e-4), 0.05, 0.65))
        eye_to_face_w = float(np.clip((eye_w_mean * 5.0) / (face_w_3d / yaw_cos), 0.5, 1.5))
        intercanthal_ratio = float(np.clip(intercanthal / (eye_w_mean + 1e-4), 0.6, 1.8))

        # 鼻翼宽度、鼻梁长度与唇部饱满度
        nose_alar_w = float(np.linalg.norm(pts[358] - pts[129])) / face_w_3d
        nose_bridge_l = float(np.linalg.norm(pts[1] - pts[168])) / face_h_3d
        mouth_w = float(np.linalg.norm(pts[291] - pts[61])) / face_w_3d
        upper_lip_h = float(np.linalg.norm(pts[0] - pts[13]))
        lower_lip_h = float(np.linalg.norm(pts[17] - pts[14]))
        lip_fullness = float(np.clip((upper_lip_h + lower_lip_h) / (mouth_w * face_w_3d + 1e-4), 0.05, 0.85))

        # 下颌骨内收度与颅面立体度（虎扑“骨相抗打”核心几何指标）
        jaw_w = float(np.linalg.norm(jaw_r - jaw_l))
        jaw_to_cheek_taper = float(np.clip(jaw_w / face_w_3d, 0.45, 1.05))
        face_wh_ratio = float(np.clip((face_w_3d / yaw_cos) / face_h_3d, 0.55, 1.25))
        nose_prominence_z = float(np.clip(abs(pts[1, 2] - 0.5 * (cheek_l[2] + cheek_r[2])) / face_w_3d, 0.0, 0.6))
        cheek_prominence_z = float(np.clip(abs(0.5 * (pts[116, 2] + pts[345, 2]) - 0.5 * (jaw_l[2] + jaw_r[2])) / face_w_3d, 0.0, 0.5))

        # 姿态补偿后的结构对称度（扣除 yaw 造成的表观单侧缩放，只衡量垂直对齐与比例残差！）
        yaw_scale_ratio = (1.0 - 0.55 * lr_asym_raw) / max(0.35, 1.0 + 0.55 * lr_asym_raw)
        eye_sym_comp = 1.0 - min(1.0, abs((eye_l_w / max(1e-4, eye_r_w)) * yaw_scale_ratio - 1.0))
        eye_h_sym = 1.0 - min(1.0, abs(eye_l_h - eye_r_h) / (eye_h_mean + 1e-4))
        jaw_l_d = float(np.linalg.norm(jaw_l - chin_bottom))
        jaw_r_d = float(np.linalg.norm(jaw_r - chin_bottom))
        jaw_sym_comp = 1.0 - min(1.0, abs(jaw_l_d - jaw_r_d) / (0.5 * (jaw_l_d + jaw_r_d) + 1e-4) * yaw_cos)
        overall_sym = float(np.clip((eye_sym_comp + eye_h_sym + jaw_sym_comp) / 3.0, 0.0, 1.0))

        # 眉眼间距与内轮廓紧凑度
        brow_l_h = float(np.linalg.norm(pts[105] - pts[159])) / face_h_3d
        brow_r_h = float(np.linalg.norm(pts[334] - pts[386])) / face_h_3d
        brow_eye_ratio = 0.5 * (brow_l_h + brow_r_h)
        inner_face_compact = float(np.clip(eye_dist_3d / face_w_3d, 0.25, 0.75))

        # 局部区域可见性置信度估计（利用对齐图左右半脸光照/纹理一致性检测局部遮挡）
        vis_feats = self._estimate_region_visibility(aligned_224, yaw_est_deg)

        geom_32d = np.array(
            [
                upper_third,
                mid_third,
                lower_third,
                thirds_balance,
                philtrum_chin_ratio,
                eye_aspect,
                eye_to_face_w,
                intercanthal_ratio,
                nose_alar_w,
                nose_bridge_l,
                mouth_w,
                lip_fullness,
                jaw_to_cheek_taper,
                face_wh_ratio,
                nose_prominence_z,
                cheek_prominence_z,
                eye_sym_comp,
                eye_h_sym,
                jaw_sym_comp,
                overall_sym,
                brow_eye_ratio,
                inner_face_compact,
                abs(yaw_est_deg) / 65.0,
                yaw_est_deg / 65.0,
                abs(pitch_est_deg) / 45.0,
                abs(roll_deg) / 45.0,
                yaw_cos,
                1.0,  # mesh_detected flag
                vis_feats[0],  # left_hemi_vis
                vis_feats[1],  # right_hemi_vis
                vis_feats[2],  # upper_face_vis
                vis_feats[3],  # lower_face_vis
            ],
            dtype=np.float32,
        )
        geom_32d = np.nan_to_num(geom_32d, nan=0.5, posinf=1.0, neginf=0.0)
        return aligned_224, geom_32d, {
            "detected": True,
            "yaw_deg": round(yaw_est_deg, 2),
            "pitch_deg": round(pitch_est_deg, 2),
            "roll_deg": round(roll_deg, 2),
        }

    def _estimate_region_visibility(self, aligned_224: np.ndarray, yaw_deg: float) -> Tuple[float, float, float, float]:
        """基于肤色色度一致性与局部遮挡突变估计四象限面部可见性（无关键点时同样工作）。"""
        ycrcb = cv2.cvtColor(aligned_224, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        Cr = ycrcb[:, :, 1]
        Cb = ycrcb[:, :, 2]
        Y = ycrcb[:, :, 0]
        # 宽容度很高的跨族裔自然肤色/人像色度区间（排除纯黑/纯白遮挡块、深色墨镜口罩、手部阴影块）
        skin_like = (
            (Cr >= 126.0) & (Cr <= 182.0) &
            (Cb >= 72.0) & (Cb <= 135.0) &
            (Y >= 24.0) & (Y <= 250.0)
        ).astype(np.float32)

        left_v = float(skin_like[56:184, 36:112].mean())
        right_v = float(skin_like[56:184, 112:188].mean())
        upper_v = float(skin_like[44:118, 46:178].mean())
        lower_v = float(skin_like[118:192, 52:172].mean())

        # 若向一侧偏转，背向镜头的半脸可见度自然降低
        if yaw_deg > 15.0:
            right_v *= max(0.35, 1.0 - (yaw_deg - 15.0) / 80.0)
        elif yaw_deg < -15.0:
            left_v *= max(0.35, 1.0 - (-yaw_deg - 15.0) / 80.0)

        return (
            float(np.clip(left_v * 1.25, 0.1, 1.0)),
            float(np.clip(right_v * 1.25, 0.1, 1.0)),
            float(np.clip(upper_v * 1.25, 0.1, 1.0)),
            float(np.clip(lower_v * 1.25, 0.1, 1.0)),
        )

    def _fallback_align_and_measure(self, rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """当未安装 MediaPipe 或极端遮挡未命中 468 点时，优先采用 OpenCV YuNet 精确五点对齐并估算三维姿态与几何比例。"""
        H, W = rgb.shape[:2]
        if self._yunet is not None:
            try:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                self._yunet.setInputSize((W, H))
                _, faces = self._yunet.detect(bgr)
                if faces is not None and len(faces) > 0:
                    # 选择面积×置信度最大的主脸
                    best = max(faces, key=lambda f: float(f[2] * f[3]) * float(f[14]))
                    conf = float(best[14])
                    if conf >= 0.65 and best[2] >= 40 and best[3] >= 40:
                        # YuNet 5点顺序: 右眼(图像左侧), 左眼(图像右侧), 鼻尖, 右嘴角(图像左侧), 左嘴角(图像右侧)
                        e_left = np.array([best[4], best[5]], dtype=np.float32)
                        e_right = np.array([best[6], best[7]], dtype=np.float32)
                        nose = np.array([best[8], best[9]], dtype=np.float32)
                        m_left = np.array([best[10], best[11]], dtype=np.float32)
                        m_right = np.array([best[12], best[13]], dtype=np.float32)

                        src_5pt = np.stack([e_left, e_right, nose, m_left, m_right], axis=0)
                        M = estimate_similarity_transform(src_5pt, TEMPLATE_5PT_224)
                        aligned_224 = warp_affine_antialiased(rgb, M, out_size=224)

                        dx_eye = float(e_right[0] - e_left[0])
                        dy_eye = float(e_right[1] - e_left[1])
                        roll_deg = math.degrees(math.atan2(dy_eye, max(1e-4, abs(dx_eye))))
                        eye_dist = float(np.hypot(dx_eye, dy_eye)) + 1e-4
                        nose_ratio = (float(nose[0]) - float(e_left[0])) / max(1e-4, dx_eye)
                        yaw_est_deg = float(np.clip((nose_ratio - 0.50) * 125.0, -60.0, 60.0))
                        yaw_cos = max(0.45, math.cos(math.radians(yaw_est_deg)))

                        eye_mid = 0.5 * (e_left + e_right)
                        mouth_mid = 0.5 * (m_left + m_right)
                        em_dist = float(np.linalg.norm(mouth_mid - eye_mid)) + 1e-4
                        nose_rel_y = float(nose[1] - eye_mid[1]) / em_dist
                        pitch_est_deg = float(np.clip((nose_rel_y - 0.56) * 85.0, -45.0, 45.0))

                        bw, bh = float(best[2]), float(best[3])
                        mouth_w_ratio = float(np.clip(np.linalg.norm(m_right - m_left) / max(1e-4, bw), 0.22, 0.65))
                        face_wh = float(np.clip((bw / yaw_cos) / max(1e-4, bh), 0.60, 1.15))
                        inner_compact = float(np.clip(eye_dist / max(1e-4, bw), 0.28, 0.68))
                        vis_feats = self._estimate_region_visibility(aligned_224, yaw_est_deg)

                        geom_prior = np.array(
                            [
                                0.33,
                                float(np.clip(0.30 + 0.08 * nose_rel_y, 0.25, 0.42)),
                                float(np.clip(0.37 - 0.08 * nose_rel_y, 0.26, 0.44)),
                                float(np.clip(1.0 - abs(nose_rel_y - 0.55) * 0.6, 0.65, 0.98)),
                                0.48,
                                0.29,
                                float(np.clip(inner_compact * 2.15, 0.72, 1.25)),
                                1.04,
                                0.24,
                                float(np.clip(nose_rel_y * 0.50, 0.20, 0.38)),
                                mouth_w_ratio,
                                0.33,
                                0.76,
                                face_wh,
                                0.17,
                                0.13,
                                0.91,
                                0.91,
                                0.90,
                                0.91,
                                0.08,
                                inner_compact,
                                abs(yaw_est_deg) / 65.0,
                                yaw_est_deg / 65.0,
                                abs(pitch_est_deg) / 45.0,
                                abs(roll_deg) / 45.0,
                                yaw_cos,
                                1.0,
                            ],
                            dtype=np.float32,
                        )
                        if self._yunet_calib is not None:
                            f19 = extract_yunet_19d_features(best, aligned_224)
                            # 钳制礼服露肩导致的下颌肤色宽度虚高（避免抹胸礼服女星被误判为宽下颌）
                            f19[10] = min(f19[10], f19[9] * 0.86)
                            f19[11] = min(f19[11], 0.86)
                            pred_28 = f19 @ self._yunet_calib["W"]
                            pred_28 = np.clip(pred_28, self._yunet_calib["g_min"], self._yunet_calib["g_max"])
                            blended_28 = 0.50 * pred_28 + 0.50 * geom_prior
                            blended_28[22:28] = geom_prior[22:28]
                            geom_32d = np.concatenate([blended_28, np.array(vis_feats, dtype=np.float32)], axis=0).astype(np.float32)
                        else:
                            geom_32d = np.concatenate([geom_prior, np.array(vis_feats, dtype=np.float32)], axis=0).astype(np.float32)
                        return aligned_224, geom_32d, {
                            "detected": True,
                            "detector": "yunet_5pt",
                            "confidence": round(conf, 4),
                            "yaw_deg": round(yaw_est_deg, 2),
                            "pitch_deg": round(pitch_est_deg, 2),
                            "roll_deg": round(roll_deg, 2),
                            "face_box_px": [int(best[0]), int(best[1]), int(best[2]), int(best[3])],
                        }
            except Exception:
                pass

        crop_box = None
        if self._haar is not None:
            try:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(36, 36))
                if len(faces) > 0:
                    x, y, bw, bh = max(faces, key=lambda b: b[2] * b[3])
                    cx, cy = x + bw * 0.5, y + bh * 0.48
                    side = max(bw, bh) * 1.42
                    crop_box = (
                        max(0, int(round(cx - side * 0.5))),
                        max(0, int(round(cy - side * 0.5))),
                        min(W, int(round(cx + side * 0.5))),
                        min(H, int(round(cy + side * 0.5))),
                    )
            except Exception:
                crop_box = None

        if crop_box is None:
            side = int(round(min(H, W) * 0.88))
            cx, cy = W // 2, int(round(H * 0.48))
            x1 = max(0, cx - side // 2)
            y1 = max(0, cy - side // 2)
            crop_box = (x1, y1, min(W, x1 + side), min(H, y1 + side))

        x1, y1, x2, y2 = crop_box
        patch = rgb[y1:max(y1 + 2, y2), x1:max(x1 + 2, x2)]
        interp_fb = cv2.INTER_AREA if min(patch.shape[0], patch.shape[1]) > 240 else cv2.INTER_CUBIC
        aligned_224 = cv2.resize(patch, (224, 224), interpolation=interp_fb)
        vis_feats = self._estimate_region_visibility(aligned_224, 0.0)

        # 中性群体先验几何向量 + mesh_detected=0.0 标志，让网络自动提高视觉注意力权重且不崩盘
        geom_32d = np.array(
            [
                0.33, 0.33, 0.34, 0.88, 0.48,
                0.28, 0.96, 1.05, 0.24, 0.28,
                0.38, 0.32, 0.76, 0.82, 0.16,
                0.12, 0.88, 0.88, 0.88, 0.88,
                0.08, 0.46, 0.35, 0.0, 0.15,
                0.08, 0.82, 0.0,
                vis_feats[0], vis_feats[1], vis_feats[2], vis_feats[3],
            ],
            dtype=np.float32,
        )
        return aligned_224, geom_32d, {
            "detected": False,
            "yaw_deg": 22.0,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
        }

