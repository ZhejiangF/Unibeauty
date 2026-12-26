"""
Unibeauty v2 统一推理脚本：
- 支持 MTCNN 5 关键点相似变换 (旋转摆正) 对齐至 384x384 高清输入
- 支持两种模型模式:
    * --mode student (默认，极速轻量 MobileNetV4-384 蒸馏模型，CPU 毫秒级打分)
    * --mode teacher (高精度 FaRL-Base + ConvNeXt-Tiny-384 交叉注意力融合模型)
- 统一输出 0.0 ~ 10.0 综合颜值分 (score_10)、干扰解耦后的骨相基准分 (bone_score_10)、
  审美争议度 (controversy_std_10)、拍摄干扰诊断与 33-bin 连续分布期望。
"""

import argparse
import json
import math
import os
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from retouch_detector import analyze_retouch_and_studio, build_retouch_explanation
from unibeauty_v2_model import UniBeautyV2Student, UniBeautyV2Teacher

CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
INET_MEAN, INET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

_BASE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
_CENTER = np.array([56.0, 62.0], dtype=np.float32)
TEMPLATE_384 = (_CENTER + (_BASE_112 - _CENTER) * 0.78) * (384.0 / 112.0)


def align_5pt_384(pil_rgb: Image.Image, mtcnn) -> Tuple[bool, Image.Image, np.ndarray, dict]:
    """使用 MTCNN 5 关键点旋转仿射对齐至 384x384 并校验正脸几何角度。"""
    arr = np.array(pil_rgb)
    H, W = arr.shape[:2]
    if W < 48 or H < 48:
        return False, pil_rgb, np.zeros(8, dtype=np.float32), {"reason": "image_too_small"}

    boxes, probs, pts = mtcnn.detect(pil_rgb, landmarks=True)
    if boxes is None or len(boxes) == 0:
        return False, pil_rgb, np.zeros(8, dtype=np.float32), {"reason": "no_face_detected"}

    valid = []
    for b, p, lm in zip(boxes, probs, pts):
        if p is None or float(p) < 0.85:
            continue
        bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
        if bw < 48 or bh < 48:
            continue
        lx, ly = float(lm[0][0]), float(lm[0][1])
        rx, ry = float(lm[1][0]), float(lm[1][1])
        nx, ny = float(lm[2][0]), float(lm[2][1])
        ml_y, mr_y = float(lm[3][1]), float(lm[4][1])
        dx, dy = rx - lx, ry - ly
        eye_dist = math.hypot(dx, dy)
        if eye_dist < max(16.0, bw * 0.22):
            continue
        roll_deg = abs(math.degrees(math.atan2(dy, abs(dx) + 1e-6)))
        min_ex, max_ex = min(lx, rx), max(lx, rx)
        nose_ratio = (nx - min_ex) / max(1e-5, max_ex - min_ex)
        eye_mid_y = 0.5 * (ly + ry)
        mouth_mid_y = 0.5 * (ml_y + mr_y)
        is_frontal = (roll_deg <= 30.0) and (0.15 <= nose_ratio <= 0.85) and (eye_mid_y < ny < mouth_mid_y)
        if not is_frontal:
            continue
        valid.append((bw * bh * float(p), b, float(p), np.asarray(lm, dtype=np.float32), roll_deg, nose_ratio))

    if not valid:
        return False, pil_rgb, np.zeros(8, dtype=np.float32), {"reason": "no_frontal_face"}

    _, b, det_prob, lm, roll_deg, nose_ratio = max(valid, key=lambda t: t[0])
    M, _ = cv2.estimateAffinePartial2D(lm, TEMPLATE_384, method=cv2.LMEDS)
    if M is not None:
        arr_aligned = cv2.warpAffine(arr, M, (384, 384), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        aligned_ok = 1.0
    else:
        arr_aligned = cv2.resize(arr, (384, 384), interpolation=cv2.INTER_CUBIC)
        aligned_ok = 0.0

    bw, bh = max(1.0, float(b[2] - b[0])), max(1.0, float(b[3] - b[1]))
    dx, dy = float(lm[1, 0] - lm[0, 0]), float(lm[1, 1] - lm[0, 1])
    eye_dist = max(1.0, math.hypot(dx, dy))
    roll_rad = math.atan2(dy, abs(dx) + 1e-6)
    eye_mid_y = float(0.5 * (lm[0, 1] + lm[1, 1]))
    mouth_mid_y = float(0.5 * (lm[3, 1] + lm[4, 1]))
    mouth_w = math.hypot(float(lm[4, 0] - lm[3, 0]), float(lm[4, 1] - lm[3, 1]))

    geom_vec = np.array([
        np.clip(eye_dist / bw, 0.0, 1.0),
        np.clip(roll_rad / (math.pi / 4), -1.0, 1.0),
        np.clip((nose_ratio - 0.5) * 2.0, -1.0, 1.0),
        np.clip((float(lm[2, 1]) - eye_mid_y) / bh, 0.0, 1.0),
        np.clip((mouth_mid_y - float(lm[2, 1])) / bh, 0.0, 1.0),
        np.clip(mouth_w / eye_dist, 0.0, 2.0),
        np.clip(bw / bh, 0.3, 1.8),
        aligned_ok,
    ], dtype=np.float32)

    diag = {
        "confidence": round(det_prob, 4),
        "roll_deg": round(roll_deg, 2),
        "nose_ratio": round(nose_ratio, 3),
        "aligned_5pt": bool(aligned_ok > 0.5),
    }
    return True, Image.fromarray(arr_aligned), geom_vec, diag


@torch.no_grad()
def run_inference(args):
    from facenet_pytorch import MTCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mtcnn = MTCNN(keep_all=True, device=device)

    ckpt_dir = args.ckpt_dir
    is_teacher = args.mode in ("teacher", "teacher_v25")
    geom_extractor = None
    geom_dim = 8
    num_nuis = 4
    if is_teacher:
        v25_p = os.path.join(ckpt_dir, "unibeauty_v25_teacher_fp16.pt")
        v2_p = os.path.join(ckpt_dir, "unibeauty_v2_teacher_fp16.pt")
        ckpt_p = v25_p if (args.mode == "teacher_v25" or (args.mode == "teacher" and os.path.exists(v25_p))) else v2_p
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        geom_dim = int(ckpt.get("geom_dim", 8))
        num_nuis = int(ckpt.get("num_nuis", 4))
        geom_anchor = bool(ckpt.get("geom_anchor", False))
        model = UniBeautyV2Teacher(
            farl_ckpt=None,
            conv_backbone=ckpt.get("conv_backbone", "convnext_tiny.fb_in22k_ft_in1k_384"),
            pretrained_conv=False,
            geom_dim=geom_dim,
            num_nuis=num_nuis,
            geom_anchor=geom_anchor,
        ).to(device)
        sd_f32 = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(sd_f32)
    else:
        ckpt_p = os.path.join(ckpt_dir, "unibeauty_v2_student_fp16.pt")
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = UniBeautyV2Student(backbone_name=ckpt.get("backbone_name", "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k"), pretrained=False).to(device)
        sd_f32 = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(sd_f32)
    model.eval()

    # 若存在 face_landmarker.task，则同步启用 48 维 3D 几何锚定（v2.5）与精修/棚拍取证检测
    task_p = os.path.join(ckpt_dir, "face_landmarker.task")
    if os.path.exists(task_p):
        try:
            from face_geometry import DenseFaceGeometryExtractor
            geom_extractor = DenseFaceGeometryExtractor(task_p)
        except Exception:
            geom_extractor = None

    if os.path.isdir(args.input):
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        img_paths = sorted([os.path.join(r, f) for r, _, fs in os.walk(args.input) for f in fs if f.lower().endswith(exts)])
    else:
        img_paths = [args.input]

    to_t = transforms.ToTensor()
    norm_clip = transforms.Normalize(CLIP_MEAN, CLIP_STD)
    norm_inet = transforms.Normalize(INET_MEAN, INET_STD)

    rows = []
    for p in img_paths:
        with Image.open(p) as im:
            pil_rgb = im.convert("RGB")
        ok, aligned, geom_vec, diag = align_5pt_384(pil_rgb, mtcnn)
        if not ok:
            rows.append({
                "image_path": p,
                "has_frontal_face": False,
                "score_10": None,
                "bone_score_10": None,
                "controversy_std_10": None,
                "reply_hint": "请提供人物正面图片。",
            })
            continue

        t = to_t(aligned)
        xi = norm_inet(t).unsqueeze(0).to(device)
        aligned_arr = np.array(aligned)
        lms_norm = None
        if geom_extractor is not None:
            geom_48, lms_norm = geom_extractor.extract_48d_with_landmarks(aligned_arr, geom_vec)
            geom_in = geom_48 if geom_dim == 48 else geom_vec
        else:
            geom_in = geom_vec
        retouch_info = analyze_retouch_and_studio(aligned_arr, lms_norm)
        g = torch.tensor(geom_in, dtype=torch.float32, device=device).unsqueeze(0)
        d0 = torch.zeros(1, dtype=torch.long, device=device)

        if is_teacher:
            xc = norm_clip(t).unsqueeze(0).to(device)
            o1 = model(xc, xi, g, d0)
            o2 = model(torch.flip(xc, [-1]), torch.flip(xi, [-1]), g, d0)
        else:
            o1 = model(xi, g, d0)
            o2 = model(torch.flip(xi, [-1]), g, d0)

        sc10 = round(float(0.5 * (o1["univ_score"].item() + o2["univ_score"].item()) * 10.0), 2)
        bone10 = round(float(0.5 * (o1["bone_score"].item() + o2["bone_score"].item()) * 10.0), 2)
        unc10 = round(float(0.5 * (o1["pred_uncertainty"].item() + o2["pred_uncertainty"].item()) * 10.0), 2)
        nuis = (0.5 * (o1["nuis_pred"][0] + o2["nuis_pred"][0])).cpu().numpy()
        retouch_note = build_retouch_explanation(retouch_info, sc10)

        row_item = {
            "image_path": p,
            "has_frontal_face": True,
            "score_10": sc10,
            "bone_score_10": bone10,
            "controversy_std_10": unc10,
            "light_quality": round(float(nuis[0]), 3),
            "pose_dev": round(float(nuis[1]), 3),
            "occlusion_proxy": round(float(nuis[2]), 3),
            "age_proxy": round(float(nuis[3]), 3),
            "aligned_5pt": diag["aligned_5pt"],
            "retouch_level": retouch_info["retouch_level"],
            "retouch_score": retouch_info["retouch_score"],
            "retouch_reasons": "、".join(retouch_info["reasons"]),
            "retouch_note": retouch_note,
        }
        if len(nuis) >= 5:
            row_item["sharpness_proxy"] = round(float(nuis[4]), 3)
        rows.append(row_item)

    if geom_extractor is not None and geom_extractor.landmarker is not None:
        try:
            geom_extractor.landmarker.close()
        except Exception:
            pass

    df_res = pd.DataFrame(rows)
    df_res.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Unibeauty v2 ({args.mode}) 推理完成 -> {args.output}")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unibeauty v2 (5点对齐384 + 干扰解耦 + 33-bin) 推理工具")
    parser.add_argument("--input", required=True)
    parser.add_argument("--ckpt-dir", default="./checkpoints")
    parser.add_argument("--mode", choices=["student", "teacher", "teacher_v25"], default="student")
    parser.add_argument("--output", default="./beauty_scores_v2.csv")
    run_inference(parser.parse_args())
