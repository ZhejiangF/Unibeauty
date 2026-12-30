"""
UniBeauty-v3 (0.0~10.0 分) 离线单图/批量推理与可解释诊断脚本。

输出：
- score_10:        0.00 ~ 10.00 综合颜值评分（抗磨皮过曝去偏、抗侧脸局部遮挡稳分后）
- bone_score_10:   0.00 ~ 10.00 剥离表观滤镜的 3D 骨相几何基准分
- uncertainty_10:  审美分歧标准差（衡量“大众共识型”还是“高辨识度分歧型”）
- retouch_prob:    0~1 过度美颜/磨皮伪影概率
- overexp_prob:    0~1 皮肤冷白皮高光过曝概率
- pose_diag:       检测到的偏航角 (Yaw)、俯仰角 (Pitch)、翻滚角 (Roll) 与局部可见性
"""

import argparse
import json
import os
from typing import Dict

import numpy as np
import torch
from PIL import Image

from face_alignment_and_biomarkers import PoseAwareFaceProcessor
from train_and_eval_v3 import predict_with_tta, rgb_to_tensor
from unibeauty_v3_model import HybridBeautyNet10


class UniBeautyV3Predictor:
    def __init__(self, ckpt_path: str, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = HybridBeautyNet10(
            dino_name=ckpt.get("dino_name", "vit_small_patch14_dinov2.lvd142m"),
            conv_name=ckpt.get("conv_name", "convnext_tiny.fb_in22k_ft_in1k"),
            pretrained=False,
            geom_dim=int(ckpt.get("geom_dim", 32)),
            artifact_dim=int(ckpt.get("artifact_dim", 8)),
        ).to(self.device)

        sd = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ckpt["state_dict"].items()}
        self.model.load_state_dict(sd)
        self.model.eval()
        self.processor = PoseAwareFaceProcessor()

    def close(self):
        self.processor.close()

    def score_image(self, image_path: str, use_tta: bool = True) -> Dict:
        with Image.open(image_path) as im:
            pil_img = im.convert("RGB")

        aligned_224, geom_32d, art_8d, meta = self.processor.process(pil_img, out_size=224)
        img_t = rgb_to_tensor(aligned_224).unsqueeze(0).to(self.device)
        geom_t = torch.from_numpy(geom_32d).unsqueeze(0).to(self.device)
        art_t = torch.from_numpy(art_8d).unsqueeze(0).to(self.device)
        dom_t = torch.zeros(1, dtype=torch.long, device=self.device)

        out = predict_with_tta(self.model, img_t, geom_t, art_t, dom_t, use_tta=use_tta)
        score_10 = round(float(np.clip(out["score_10"].item(), 0.0, 10.0)), 2)
        bone_10 = round(float(np.clip(out["bone_score_10"].item(), 0.0, 10.0)), 2)
        unc_10 = round(float(out["uncertainty_10"].item()), 2)
        ret_p = round(float(out["retouch_prob"].item()), 3)
        exp_p = round(float(out["overexp_prob"].item()), 3)

        notes = []
        if ret_p >= 0.55 or exp_p >= 0.55:
            notes.append("检测到较明显磨皮或高光过曝特征，已启用骨相锚定抑制滤镜虚高")
        if abs(meta.get("yaw_deg", 0.0)) >= 20.0:
            notes.append(f"检测到侧脸拍摄角度 (Yaw≈{meta['yaw_deg']}°)，已启用姿态透视补偿与可见性注意力稳分")

        return {
            "score_10": score_10,
            "bone_score_10": bone_10,
            "uncertainty_10": unc_10,
            "retouch_artifact_prob": ret_p,
            "overexposure_prob": exp_p,
            "pose_and_alignment": meta,
            "diagnostic_notes": notes,
        }


def main():
    parser = argparse.ArgumentParser(description="UniBeauty-v3 0-10分抗美颜与抗侧脸遮挡人脸评分推理")
    parser.add_argument("--ckpt", default="checkpoints/unibeauty_v3_ema_fp16.pt")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    predictor = UniBeautyV3Predictor(args.ckpt)
    try:
        res = predictor.score_image(args.image)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
