"""
Unibeauty v2.5 稠密 3D 人脸几何结构特征提取器 (48 维纯五官与脸型结构向量)：
- 基于 MediaPipe FaceLandmarker (478 个 3D 人脸网格关键点)，纯 CPU 约 ~8ms/张
- 全部特征严格满足尺度、平移、旋转、光照、肤色与画质不变性：
  * 0..7   : 8 维基础 MTCNN 关键点几何比例（与 v2 兼容）
  * 8..15  : 8 维三庭五眼黄金比例（上/中/下庭、脸宽长比、五眼横向分布）
  * 16..25 : 10 维脸型轮廓与下颌曲线（额宽/颧宽、下颌角宽/颧宽、下巴收窄度、下颌角角度、颧骨位置）
  * 26..35 : 10 维眼部形态与眉眼结构（左右眼裂长宽比、眼角倾斜角、眉眼距、眉弓弧度、眼间距比）
  * 36..43 : 8 维鼻部与唇部精细结构（鼻长/宽比、3D 鼻梁立体度 z-depth、人中比、唇宽/厚比）
  * 44..47 : 4 维全脸左右镜像对称误差 + 网格检测标志位
- 同时提供 Laplacian 清晰度代理特征 compute_sharpness_proxy，供 5 维干扰解耦分支显式剥离模糊干扰。
"""

import math
import os
from typing import Optional

import cv2
import numpy as np

GEOM_DIM_V25 = 48

# 左右对称关键点对（16 对：外眼角、内眼角、眉峰、颧骨、下颌角、嘴角、鼻翼、面颊）
SYMMETRY_PAIRS = [
    (33, 263), (133, 362), (159, 386), (145, 374),
    (70, 300), (105, 334), (55, 285), (234, 454),
    (127, 356), (93, 323), (132, 361), (172, 397),
    (149, 378), (148, 377), (61, 291), (129, 358),
]


def compute_sharpness_proxy(rgb_arr: np.ndarray) -> float:
    """计算图像中心人脸区域 Laplacian 方差归一化清晰度代理 [0, 1]（越大越高清）。"""
    h, w = rgb_arr.shape[:2]
    y1, y2 = int(h * 0.15), int(h * 0.88)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    roi = rgb_arr[y1:y2, x1:x2]
    if roi.size == 0:
        roi = rgb_arr
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    # 统一缩放到 256 评估清晰度，消除分辨率绝对尺度偏差
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(math.log1p(max(0.0, lap_var)) / 7.0, 0.0, 1.0))


def _dist2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def _angle_cos(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a[:2] - b[:2]
    v2 = c[:2] - b[:2]
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
    return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))


def extract_40d_from_landmarks(pts: np.ndarray) -> np.ndarray:
    """
    从 MediaPipe 478x3 归一化坐标（x, y, z）计算 40 维尺度/旋转/亮度不变的人脸纯几何特征。
    """
    # 关键锚点
    p_top = pts[10]       # 额头顶缘
    p_brow = pts[168]     # 眉心山根
    p_nose = pts[1]       # 鼻尖
    p_nbase = pts[2]      # 鼻底
    p_chin = pts[152]     # 下巴尖
    p_l_cheek = pts[234]  # 左颧骨外缘
    p_r_cheek = pts[454]  # 右颧骨外缘
    p_l_fore = pts[54]    # 左额角
    p_r_fore = pts[284]   # 右额角
    p_l_jaw = pts[172]    # 左下颌角
    p_r_jaw = pts[397]    # 右下颌角
    p_l_j2 = pts[149]     # 左下颌中段
    p_r_j2 = pts[378]     # 右下颌中段
    p_l_chin = pts[148]   # 左下巴侧
    p_r_chin = pts[377]   # 右下巴侧

    # 眼部关键点
    le_out, le_in, le_top, le_bot = pts[33], pts[133], pts[159], pts[145]
    re_in, re_out, re_top, re_bot = pts[362], pts[263], pts[386], pts[374]
    lb_in, lb_mid, lb_out = pts[55], pts[105], pts[70]
    rb_in, rb_mid, rb_out = pts[285], pts[334], pts[300]

    # 鼻翼与嘴唇
    n_left, n_right = pts[129], pts[358]
    m_left, m_right = pts[61], pts[291]
    u_lip_top, u_lip_bot = pts[0], pts[13]
    l_lip_top, l_lip_bot = pts[14], pts[17]

    face_h = max(1e-4, _dist2(p_top, p_chin))
    face_w = max(1e-4, _dist2(p_l_cheek, p_r_cheek))

    # 旋转摆正到水平眼线坐标系，用于精确测量垂直三庭与镜像对称
    le_c = 0.5 * (le_out[:2] + le_in[:2])
    re_c = 0.5 * (re_in[:2] + re_out[:2])
    eye_vec = re_c - le_c
    angle = -math.atan2(float(eye_vec[1]), float(eye_vec[0]) + 1e-6)
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    mid_xy = 0.5 * (le_c + re_c)
    xy_rot = (pts[:, :2] - mid_xy) @ rot.T

    # --- 1) 三庭五眼 (8维) ---
    upper_t = max(0.0, float(xy_rot[168, 1] - xy_rot[10, 1])) / face_h
    mid_t = max(0.0, float(xy_rot[2, 1] - xy_rot[168, 1])) / face_h
    lower_t = max(0.0, float(xy_rot[152, 1] - xy_rot[2, 1])) / face_h
    wh_ratio = face_w / face_h

    le_w = _dist2(le_out, le_in)
    re_w = _dist2(re_in, re_out)
    inter_eye = _dist2(le_in, re_in)
    l_temple = _dist2(p_l_cheek, le_out)
    r_temple = _dist2(re_out, p_r_cheek)
    avg_eye_w = max(1e-4, 0.5 * (le_w + re_w))

    f_three_five = [
        np.clip(upper_t, 0.0, 1.0),
        np.clip(mid_t, 0.0, 1.0),
        np.clip(lower_t, 0.0, 1.0),
        np.clip(wh_ratio, 0.4, 1.4),
        np.clip(le_w / face_w, 0.05, 0.4),
        np.clip(inter_eye / face_w, 0.05, 0.45),
        np.clip(re_w / face_w, 0.05, 0.4),
        np.clip(0.5 * (l_temple + r_temple) / face_w, 0.02, 0.35),
    ]

    # --- 2) 脸型轮廓与下颌曲线 (10维) ---
    fore_w = _dist2(p_l_fore, p_r_fore)
    jaw_w = _dist2(p_l_jaw, p_r_jaw)
    j2_w = _dist2(p_l_j2, p_r_j2)
    chin_w = _dist2(p_l_chin, p_r_chin)
    l_jaw_cos = _angle_cos(p_l_cheek, p_l_jaw, p_chin)
    r_jaw_cos = _angle_cos(p_r_cheek, p_r_jaw, p_chin)
    chin_tip_cos = _angle_cos(p_l_chin, p_chin, p_r_chin)
    chin_h = _dist2(l_lip_bot, p_chin) / max(1e-4, _dist2(p_nbase, p_chin))
    cheek_y_rel = (0.5 * (xy_rot[234, 1] + xy_rot[454, 1]) - xy_rot[10, 1]) / face_h
    jaw_y_rel = (0.5 * (xy_rot[172, 1] + xy_rot[397, 1]) - xy_rot[10, 1]) / face_h

    f_contour = [
        np.clip(fore_w / face_w, 0.4, 1.2),
        np.clip(jaw_w / face_w, 0.4, 1.2),
        np.clip(j2_w / max(1e-4, jaw_w), 0.3, 1.1),
        np.clip(chin_w / max(1e-4, jaw_w), 0.15, 0.9),
        np.clip(l_jaw_cos, -1.0, 1.0),
        np.clip(r_jaw_cos, -1.0, 1.0),
        np.clip(chin_tip_cos, -1.0, 1.0),
        np.clip(chin_h, 0.1, 0.9),
        np.clip(cheek_y_rel, 0.1, 0.9),
        np.clip(jaw_y_rel, 0.3, 1.0),
    ]

    # --- 3) 眼部形态与眉眼结构 (10维) ---
    le_h = _dist2(le_top, le_bot)
    re_h = _dist2(re_top, re_bot)
    le_ar = le_h / max(1e-4, le_w)
    re_ar = re_h / max(1e-4, re_w)
    le_tilt = float(xy_rot[133, 1] - xy_rot[33, 1]) / max(1e-4, le_w)
    re_tilt = float(xy_rot[362, 1] - xy_rot[263, 1]) / max(1e-4, re_w)
    l_brow_gap = max(0.0, float(xy_rot[159, 1] - xy_rot[105, 1])) / face_h
    r_brow_gap = max(0.0, float(xy_rot[386, 1] - xy_rot[334, 1])) / face_h
    l_brow_arch = float(0.5 * (xy_rot[55, 1] + xy_rot[70, 1]) - xy_rot[105, 1]) / face_h
    r_brow_arch = float(0.5 * (xy_rot[285, 1] + xy_rot[300, 1]) - xy_rot[334, 1]) / face_h
    inter_eye_ratio = inter_eye / avg_eye_w
    eye_size_face = (le_h * le_w + re_h * re_w) / (face_h * face_w)

    f_eyes = [
        np.clip(le_ar, 0.05, 0.8),
        np.clip(re_ar, 0.05, 0.8),
        np.clip(le_tilt, -0.5, 0.5),
        np.clip(re_tilt, -0.5, 0.5),
        np.clip(l_brow_gap, 0.0, 0.25),
        np.clip(r_brow_gap, 0.0, 0.25),
        np.clip(l_brow_arch, -0.1, 0.15),
        np.clip(r_brow_arch, -0.1, 0.15),
        np.clip(inter_eye_ratio, 0.4, 2.2),
        np.clip(eye_size_face * 20.0, 0.0, 1.5),
    ]

    # --- 4) 鼻部与唇部精细结构 (8维) ---
    nose_len = _dist2(p_brow, p_nbase) / face_h
    nose_w = _dist2(n_left, n_right)
    nose_w_face = nose_w / face_w
    nose_w_inter = nose_w / max(1e-4, inter_eye)
    # 3D 鼻梁突出立体度（MediaPipe z 朝镜头为负，取眼面颊平面 z - 鼻尖 z）
    cheek_z = 0.5 * (float(pts[234, 2]) + float(pts[454, 2]))
    nose_depth = (cheek_z - float(p_nose[2])) / face_w

    philtrum = _dist2(p_nbase, u_lip_top) / max(1e-4, _dist2(p_nbase, p_chin))
    mouth_w = _dist2(m_left, m_right)
    u_lip_h = _dist2(u_lip_top, u_lip_bot)
    l_lip_h = _dist2(l_lip_top, l_lip_bot)

    f_nose_lip = [
        np.clip(nose_len, 0.1, 0.6),
        np.clip(nose_w_face, 0.1, 0.5),
        np.clip(nose_w_inter, 0.5, 2.2),
        np.clip(nose_depth, -0.2, 1.2),
        np.clip(philtrum, 0.05, 0.6),
        np.clip(mouth_w / max(1e-4, nose_w), 0.7, 2.5),
        np.clip(u_lip_h / max(1e-4, l_lip_h), 0.2, 2.5),
        np.clip((u_lip_h + l_lip_h) / max(1e-4, mouth_w), 0.08, 0.8),
    ]

    # --- 5) 全脸左右对称误差 + 网格置信标志 (4维) ---
    # 用鼻根-鼻尖-下巴中轴线 x_mid 衡量镜像误差
    x_axis = float(np.median([xy_rot[168, 0], xy_rot[1, 0], xy_rot[2, 0], xy_rot[152, 0]]))
    eye_errs, contour_errs, all_errs = [], [], []
    for k, (li, ri) in enumerate(SYMMETRY_PAIRS):
        lx, ly = xy_rot[li, 0] - x_axis, xy_rot[li, 1]
        rx, ry = xy_rot[ri, 0] - x_axis, xy_rot[ri, 1]
        err = math.hypot(lx + rx, ly - ry) / face_w
        all_errs.append(err)
        if k < 4:
            eye_errs.append(err)
        elif k >= 7 and k <= 13:
            contour_errs.append(err)

    f_sym = [
        np.clip(float(np.mean(eye_errs)) * 5.0, 0.0, 1.5),
        np.clip(float(np.mean(contour_errs)) * 5.0, 0.0, 1.5),
        np.clip(float(np.mean(all_errs)) * 5.0, 0.0, 1.5),
        1.0,  # has_dense_mesh = 1.0
    ]

    return np.array(f_three_five + f_contour + f_eyes + f_nose_lip + f_sym, dtype=np.float32)


class DenseFaceGeometryExtractor:
    """封装 MediaPipe FaceLandmarker（478 点 3D 网格）并提供稳定 48 维融合特征输出。"""

    def __init__(self, task_model_path: Optional[str] = None):
        self.landmarker = None
        if task_model_path is None:
            task_model_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "checkpoints",
                "face_landmarker.task",
            )
        if os.path.exists(task_model_path):
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_opts = mp_python.BaseOptions(model_asset_path=task_model_path)
            opts = vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(opts)
            self._mp = mp

    def extract_48d_with_landmarks(self, aligned_rgb: np.ndarray, geom_8d: np.ndarray):
        """输入 384x384 RGB uint8 对齐图与 8 维基础几何特征，同时返回 (48 维结构向量, 478x3 归一化关键点或 None)。"""
        g8 = np.asarray(geom_8d, dtype=np.float32).reshape(-1)
        if g8.size != 8:
            g8 = np.array([0.35, 0.0, 0.0, 0.25, 0.25, 0.85, 1.0, 0.0], dtype=np.float32)

        g40 = np.full(40, 0.5, dtype=np.float32)
        g40[-1] = 0.0  # has_dense_mesh = 0.0
        pts = None

        if self.landmarker is not None:
            try:
                rgb_c = np.ascontiguousarray(aligned_rgb, dtype=np.uint8)
                mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_c)
                res = self.landmarker.detect(mp_img)
                if res.face_landmarks and len(res.face_landmarks) > 0:
                    lms = res.face_landmarks[0]
                    pts_cand = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
                    if pts_cand.shape[0] >= 468:
                        pts = pts_cand
                        g40 = extract_40d_from_landmarks(pts)
            except Exception:
                pass

        return np.concatenate([g8, g40], axis=0).astype(np.float32), pts

    def extract_48d(self, aligned_rgb: np.ndarray, geom_8d: np.ndarray) -> np.ndarray:
        """输入 384x384 RGB uint8 对齐图与 8 维基础几何特征，输出 48 维结构向量。"""
        g48, _ = self.extract_48d_with_landmarks(aligned_rgb, geom_8d)
        return g48

    def close(self):
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
