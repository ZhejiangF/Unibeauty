"""
Unibeauty 精修照 / 棚拍宣传照 / 精致全妆取证检测器 (retouch_detector.py v2)

核心原理（基于 MediaPipe 478 点 3D 人脸网格区域分割 + 二阶拉普拉斯频域分离取证，纯 CPU ~8ms/张）：
1. 眼部二阶拉普拉斯清晰度硬门控 (eye_lap_var >= 2500 & eye_sharp >= 175):
   - 彻底杜绝失焦模糊照、低清老图（拉普拉斯二阶边缘方差会暴跌 10~30 倍）和黑白复古胶片被误判为现代数码精修磨皮；
2. 频域分离磨皮特征 (airbrush_score):
   - 真实高清生图：眼部睫毛锐利，面颊同样保留皮肤毛孔与细微色度起伏；
   - 高度精修/磨皮照：眼部二阶锐度极高，但面颊微纹理方差与 Lab 色度起伏被异常抹平 -> 眼颊拉普拉斯能量比飙升；
3. 眼下与法令纹零纹理平滑度 (crease_smooth):
   - 定位双侧泪沟/眼袋与法令纹区域，评估局部高频纹理与眼下阴影落差（精修照通常零眼袋、零法令纹、无黑眼圈落差）；
4. 棚拍均匀柔光与纯色背景特征 (studio_light_score):
   - 评估高亮度正面柔光、左右脸亮度对称性（排除侧光抓拍）、面颊无硬阴影均匀度，以及纯色/蓝底/大光圈纯净背景；
5. 精致全妆/红毯妆造特征 (makeup_score):
   - 评估唇部红度与饱和度增益（口红/唇彩）、精细画眉对比度，即使高清红毯照保留了传感器颗粒（未重度磨皮），
     也能准确识别出精致全妆与补光带来的画面加成。
"""

from typing import Dict, List, Optional

import cv2
import numpy as np

# MediaPipe 478 点人脸区域索引
LEFT_CHEEK_IDX = [50, 101, 118, 119, 123, 187, 205, 207, 147]
RIGHT_CHEEK_IDX = [280, 330, 347, 348, 352, 411, 425, 427, 376]
FOREHEAD_IDX = [10, 67, 69, 104, 108, 109, 151, 297, 299, 333, 337, 338]
LEFT_UNDER_EYE_IDX = [111, 117, 118, 119, 120, 121, 128, 229, 230, 231]
RIGHT_UNDER_EYE_IDX = [340, 346, 347, 348, 349, 350, 357, 449, 450, 451]
LEFT_NASOLABIAL_IDX = [36, 142, 203, 205, 206, 207, 216]
RIGHT_NASOLABIAL_IDX = [266, 371, 423, 425, 426, 427, 436]
LEFT_EYE_BOX_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_BOX_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_BROW_IDX = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
RIGHT_BROW_IDX = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
LIPS_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FACE_OVAL_IDX = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def _poly_mask(h: int, w: int, pts_px: np.ndarray, indices: List[int], dilate_px: int = 0) -> np.ndarray:
    poly = pts_px[indices].astype(np.int32)
    hull = cv2.convexHull(poly)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask > 0


def _highfreq_energy(gray_f: np.ndarray, mask: np.ndarray) -> float:
    """计算区域内中高频皮肤微纹理能量（去除低频光照渐变后的局部残差均值）。"""
    if mask.sum() < 25:
        return 0.0
    blur = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=2.2)
    hf = np.abs(gray_f - blur)
    return float(np.mean(hf[mask]))


def _edge_energy(gray_f: np.ndarray, mask: np.ndarray) -> float:
    """计算眼部一阶 Sobel 结构边缘梯度能量（85 分位）。"""
    if mask.sum() < 25:
        return 0.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return float(np.percentile(mag[mask], 85))


def analyze_retouch_and_studio(aligned_rgb: np.ndarray, landmarks_norm: Optional[np.ndarray]) -> Dict:
    """
    对 384x384 对齐人脸 RGB 图与 MediaPipe 478x3 归一化坐标执行精修/棚拍/全妆取证。
    返回结构化指标、级别（natural / refined_makeup_studio / heavy_studio_retouch）与中文触发原因列表。
    """
    h, w = aligned_rgb.shape[:2]
    if landmarks_norm is None or len(landmarks_norm) < 468:
        return {
            "retouch_level": "natural",
            "retouch_score": 0.0,
            "is_retouched_or_studio": False,
            "reasons": [],
            "metrics": {},
        }

    pts_px = np.stack([landmarks_norm[:, 0] * w, landmarks_norm[:, 1] * h], axis=-1)
    gray_f = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)

    m_lcheek = _poly_mask(h, w, pts_px, LEFT_CHEEK_IDX)
    m_rcheek = _poly_mask(h, w, pts_px, RIGHT_CHEEK_IDX)
    m_cheek = m_lcheek | m_rcheek
    m_fore = _poly_mask(h, w, pts_px, FOREHEAD_IDX)
    m_ueye = _poly_mask(h, w, pts_px, LEFT_UNDER_EYE_IDX, dilate_px=3) | _poly_mask(h, w, pts_px, RIGHT_UNDER_EYE_IDX, dilate_px=3)
    m_naso = _poly_mask(h, w, pts_px, LEFT_NASOLABIAL_IDX, dilate_px=2) | _poly_mask(h, w, pts_px, RIGHT_NASOLABIAL_IDX, dilate_px=2)
    m_eyes = _poly_mask(h, w, pts_px, LEFT_EYE_BOX_IDX, dilate_px=5) | _poly_mask(h, w, pts_px, RIGHT_EYE_BOX_IDX, dilate_px=5)
    m_brows = _poly_mask(h, w, pts_px, LEFT_BROW_IDX, dilate_px=2) | _poly_mask(h, w, pts_px, RIGHT_BROW_IDX, dilate_px=2)
    m_lips = _poly_mask(h, w, pts_px, LIPS_IDX)
    m_face = _poly_mask(h, w, pts_px, FACE_OVAL_IDX, dilate_px=12)
    m_bg = ~m_face

    # 0. 二阶拉普拉斯清晰度与黑白老片门控（彻底防止糊图、低清老图、黑白复古胶片误报！）
    eye_lap_var = float(np.var(lap[m_eyes])) if m_eyes.sum() >= 25 else 0.0
    eye_sharp = _edge_energy(gray_f, m_eyes)
    cheek_lap_std = float(np.std(lap[m_cheek])) if m_cheek.sum() >= 25 else 20.0
    cheek_ab_std = (
        float(np.std(lab[:, :, 1][m_cheek]) + np.std(lab[:, :, 2][m_cheek]))
        if m_cheek.sum() >= 25 else 10.0
    )
    is_grayscale = cheek_ab_std < 0.8
    is_sharp_eyes = (eye_lap_var >= 2500.0) and (eye_sharp >= 175.0)

    # 1. 频域分离磨皮特征（眼部二阶边缘清晰 vs 面颊零毛孔极度平滑）
    cheek_hf = _highfreq_energy(gray_f, m_cheek)
    lap_ratio = eye_lap_var / max(1.0, cheek_lap_std ** 2)
    if is_sharp_eyes and not is_grayscale:
        lap_r_norm = float(np.clip((lap_ratio - 55.0) / 100.0, 0.0, 1.0))
        porcelain = float(np.clip((1.65 - cheek_hf) / 0.95, 0.0, 1.0))
        chroma_flat = float(np.clip((6.0 - cheek_ab_std) / 3.5, 0.0, 1.0))
        airbrush_score = 0.50 * lap_r_norm + 0.35 * porcelain + 0.15 * chroma_flat
    else:
        airbrush_score = 0.0

    # 2. 眼下（眼袋/黑眼圈）与法令纹区域零纹理平滑度
    ueye_hf = _highfreq_energy(gray_f, m_ueye)
    naso_hf = _highfreq_energy(gray_f, m_naso)
    cheek_L = float(np.mean(lab[:, :, 0][m_cheek])) if m_cheek.sum() > 20 else 150.0
    ueye_L = float(np.mean(lab[:, :, 0][m_ueye])) if m_ueye.sum() > 20 else cheek_L
    ueye_shadow = max(0.0, cheek_L - ueye_L)
    crease_hf = 0.5 * (ueye_hf + naso_hf)
    if is_sharp_eyes and not is_grayscale:
        crease_smooth = (
            0.65 * float(np.clip((1.85 - crease_hf) / 0.90, 0.0, 1.0))
            + 0.35 * float(np.clip((8.5 - ueye_shadow) / 8.5, 0.0, 1.0))
        )
    else:
        crease_smooth = 0.0

    # 3. 棚拍均匀柔光与纯净背景（含纯蓝/纯白棚拍背板特征）
    l_L = float(np.mean(lab[:, :, 0][m_lcheek])) if m_lcheek.sum() > 20 else cheek_L
    r_L = float(np.mean(lab[:, :, 0][m_rcheek])) if m_rcheek.sum() > 20 else cheek_L
    lr_diff = abs(l_L - r_L)
    cheek_L_std = float(np.std(lab[:, :, 0][m_cheek])) if m_cheek.sum() > 20 else 20.0

    bright_face = float(np.clip((cheek_L - 155.0) / 42.0, 0.0, 1.0))
    even_lr = float(np.clip((22.0 - lr_diff) / 20.0, 0.0, 1.0))
    even_cheek = float(np.clip((18.0 - cheek_L_std) / 11.0, 0.0, 1.0))

    bg_ring = m_bg.copy()
    bg_ring[int(h * 0.80):, :] = False  # 排除肩部衣服
    bg_hf = _highfreq_energy(gray_f, bg_ring) if bg_ring.sum() > 200 else 5.0
    bg_clean = float(np.clip((4.8 - bg_hf) / 3.5, 0.0, 1.0))
    # 检测蓝底/青底等高纯度均匀棚拍背景
    is_blue_studio_bg = False
    if bg_ring.sum() > 200 and not is_grayscale:
        bg_h = hsv[:, :, 0][bg_ring]
        bg_s = hsv[:, :, 1][bg_ring]
        bg_v = hsv[:, :, 2][bg_ring]
        blue_mask = (bg_h >= 85) & (bg_h <= 130) & (bg_s >= 55) & (bg_v >= 90)
        if float(np.mean(blue_mask)) >= 0.45 and bg_hf < 5.5:
            is_blue_studio_bg = True
            bg_clean = max(bg_clean, 0.90)

    studio_light_score = 0.35 * bright_face + 0.30 * even_lr + 0.20 * even_cheek + 0.15 * bg_clean

    # 4. 精致全妆特征（口红/唇彩红度与饱和度增量 + 精细深眉对比）
    if not is_grayscale:
        cheek_a = float(np.mean(lab[:, :, 1][m_cheek])) if m_cheek.sum() > 20 else 135.0
        lip_a = float(np.mean(lab[:, :, 1][m_lips])) if m_lips.sum() > 20 else cheek_a
        lip_sat = float(np.mean(hsv[:, :, 1][m_lips])) if m_lips.sum() > 20 else 80.0
        cheek_sat = float(np.mean(hsv[:, :, 1][m_cheek])) if m_cheek.sum() > 20 else 60.0
        brow_L = float(np.mean(lab[:, :, 0][m_brows])) if m_brows.sum() > 20 else 100.0
        fore_L = float(np.mean(lab[:, :, 0][m_fore])) if m_fore.sum() > 20 else cheek_L

        lip_boost = float(np.clip(((lip_a - cheek_a) - 8.5) / 12.0, 0.0, 1.0))
        lip_sat_boost = float(np.clip(((lip_sat - cheek_sat) - 35.0) / 65.0, 0.0, 1.0))
        brow_contrast = float(np.clip(((fore_L - brow_L) - 52.0) / 48.0, 0.0, 1.0))
        makeup_score = 0.45 * lip_boost + 0.30 * lip_sat_boost + 0.25 * brow_contrast
    else:
        makeup_score = 0.0

    # 综合精修/棚拍指数 [0, 1]
    if is_sharp_eyes and not is_grayscale:
        retouch_score = float(
            0.36 * airbrush_score
            + 0.22 * crease_smooth
            + 0.22 * studio_light_score
            + 0.20 * makeup_score
        )
    else:
        retouch_score = 0.0

    reasons: List[str] = []
    if airbrush_score >= 0.50:
        reasons.append("零毛孔级平滑磨皮")
    if crease_smooth >= 0.45:
        reasons.append("眼袋与法令纹近乎零纹理")
    if is_blue_studio_bg:
        reasons.append("均匀蓝底棚拍柔光")
    elif studio_light_score >= 0.62:
        reasons.append("均匀棚拍/补光柔光")
    if makeup_score >= 0.50:
        reasons.append("精致全妆/高对比眉眼唇妆")

    # 严格分级判定（糊图、低清老图、黑白胶片、无妆自然生图一律保持 natural）
    if not is_sharp_eyes or is_grayscale:
        level = "natural"
        reasons = []
    elif (
        (airbrush_score >= 0.55 and makeup_score >= 0.42 and (crease_smooth >= 0.30 or studio_light_score >= 0.55))
        or (airbrush_score >= 0.68 and crease_smooth >= 0.50 and studio_light_score >= 0.60)
    ):
        level = "heavy_studio_retouch"
    elif (
        (makeup_score >= 0.62 and (studio_light_score >= 0.45 or ueye_shadow <= 3.5))
        or (airbrush_score >= 0.40 and makeup_score >= 0.45 and studio_light_score >= 0.55)
    ):
        level = "refined_makeup_studio"
    else:
        level = "natural"
        reasons = []

    return {
        "retouch_level": level,
        "retouch_score": round(retouch_score, 3),
        "is_retouched_or_studio": level != "natural",
        "is_blue_studio_bg": is_blue_studio_bg,
        "reasons": reasons,
        "metrics": {
            "eye_lap_var": round(eye_lap_var, 1),
            "eye_sharp": round(eye_sharp, 1),
            "cheek_hf": round(cheek_hf, 3),
            "lap_ratio": round(lap_ratio, 1),
            "cheek_ab_std": round(cheek_ab_std, 2),
            "airbrush_score": round(airbrush_score, 3),
            "crease_smooth": round(crease_smooth, 3),
            "studio_light_score": round(studio_light_score, 3),
            "makeup_score": round(makeup_score, 3),
            "cheek_L": round(cheek_L, 1),
            "lr_diff": round(lr_diff, 1),
            "bg_hf": round(bg_hf, 2),
        },
    }


def build_retouch_explanation(retouch_info: Dict, score_10: float) -> str:
    """当高分照片 (>=6.8) 触发高度精修/棚拍/精致全妆检测时，生成客观透明的解释说明。"""
    if not retouch_info or not retouch_info.get("is_retouched_or_studio") or score_10 < 6.8:
        return ""
    level = retouch_info.get("retouch_level", "natural")
    reasons = retouch_info.get("reasons") or []
    detail = "、".join(reasons[:3]) if reasons else "棚拍柔光与高平滑肤质"
    if level == "heavy_studio_retouch":
        return (
            f"【精修/棚拍解释：检测到当前照片疑似高度精修宣传照（{detail}），"
            "此类精修磨皮、均匀棚拍打光与完整妆造通常会带来约 +0.5~1.2 分的额外画面红利，日常自然生图实测通常会略低。】"
        )
    return (
        f"【精致妆造/补光解释：检测到当前照片带有较明显的精致全妆与活动/棚拍打光特征（{detail}），"
        "高对比眉眼唇妆与均匀面光会对当前单张照片评分带来一定正向加成。】"
    )
