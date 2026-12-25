"""
UniBeautyNet 批量/单图颜值打分生产推理脚本。
支持单张图像或几万张图像目录的高吞吐 GPU 批量推理、可选自动人脸检测裁剪、双骨干异构集成与 2x 镜像翻转 TTA。

用法示例:
    python inference.py --input ./images --ckpt-dir ./checkpoints --output scores.csv --auto-crop-face
"""

import argparse
import glob
import json
import os
from typing import List

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from unibeauty_model import UniBeautyNet


class InferenceImageDataset(Dataset):
    """支持可选 OpenCV 人脸居中扩展裁剪的批量推理数据集。"""

    def __init__(self, image_paths: List[str], img_size: int = 224, auto_crop_face: bool = False):
        self.image_paths = image_paths
        self.auto_crop_face = auto_crop_face
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._mtcnn = None
        if auto_crop_face:
            try:
                from facenet_pytorch import MTCNN
                self._mtcnn = MTCNN(keep_all=True, device="cpu")
            except Exception:
                self._mtcnn = None

    def _detect_and_crop(self, pil_img: Image.Image) -> Image.Image:
        W, H = pil_img.size
        if self._mtcnn is not None:
            boxes, probs = self._mtcnn.detect(pil_img)
            if boxes is not None and len(boxes) > 0:
                valid = [
                    (box, p)
                    for box, p in zip(boxes, probs)
                    if p is not None and p >= 0.88
                ]
                if valid:
                    box, _ = max(valid, key=lambda bp: (bp[0][2] - bp[0][0]) * (bp[0][3] - bp[0][1]))
                    x1, y1, x2, y2 = box
                    bw, bh = x2 - x1, y2 - y1
                    cx, cy = (x1 + x2) / 2.0, y1 + bh * 0.47
                    side = max(bw, bh) * 1.62
                    return pil_img.crop((
                        max(0, int(cx - side / 2)),
                        max(0, int(cy - side / 2)),
                        min(W, int(cx + side / 2)),
                        min(H, int(cy + side / 2)),
                    ))

        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            arr = np.array(pil_img)
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                cx, cy = x + w / 2.0, y + h / 2.0
                side = max(w, h) * 1.70
                return pil_img.crop((
                    max(0, int(cx - side / 2)),
                    max(0, int(cy - side / 2)),
                    min(W, int(cx + side / 2)),
                    min(H, int(cy + side / 2)),
                ))
        return pil_img

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            if self.auto_crop_face:
                im = self._detect_and_crop(im)
            tensor = self.transform(im)
        return tensor, path


def load_checkpoints(ckpt_dir: str, device: torch.device) -> List[UniBeautyNet]:
    """加载目录下所有训练好的 UniBeautyNet 骨干权重以构建集成推理器。"""
    ckpt_files = sorted(glob.glob(os.path.join(ckpt_dir, "unibeauty_*_best.pt")))
    if not ckpt_files:
        raise FileNotFoundError(f"在 {ckpt_dir} 中未找到 unibeauty_*_best.pt 权重文件")

    models = []
    for fp in ckpt_files:
        ckpt = torch.load(fp, map_location=device, weights_only=False)
        bname = ckpt["backbone_name"]
        m = UniBeautyNet(backbone_name=bname, num_domains=5, pretrained=False).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
        print(f"已加载权重: {os.path.basename(fp)} (backbone={bname}, epoch={ckpt.get('epoch')})")
    return models


@torch.no_grad()
def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.isdir(args.input):
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        img_paths = sorted([
            os.path.join(r, f)
            for r, _, fs in os.walk(args.input)
            for f in fs
            if f.lower().endswith(exts)
        ])
    else:
        img_paths = [args.input]

    if not img_paths:
        raise ValueError(f"未在 {args.input} 中找到任何图片")

    models = load_checkpoints(args.ckpt_dir, device)
    ds = InferenceImageDataset(img_paths, img_size=224, auto_crop_face=args.auto_crop_face)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    rows = []
    use_amp = device.type == "cuda"
    for imgs, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        d_default = torch.zeros(imgs.size(0), dtype=torch.long, device=device)

        univ_list, unc_list, bin_list, dist_list = [], [], [], []
        for m in models:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                o1 = m(imgs, d_default)
                if not args.no_tta:
                    imgs_f = torch.flip(imgs, dims=[-1])
                    o2 = m(imgs_f, d_default)
                    univ = 0.5 * (o1["univ_score"] + o2["univ_score"])
                    unc = 0.5 * (o1["pred_uncertainty"] + o2["pred_uncertainty"])
                    b_p = 0.5 * (torch.sigmoid(o1["bin_logit"]) + torch.sigmoid(o2["bin_logit"]))
                    d_p = 0.5 * (o1["dist_probs"] + o2["dist_probs"])
                else:
                    univ = o1["univ_score"]
                    unc = o1["pred_uncertainty"]
                    b_p = torch.sigmoid(o1["bin_logit"])
                    d_p = o1["dist_probs"]

            univ_list.append(univ.cpu().numpy())
            unc_list.append(unc.cpu().numpy())
            bin_list.append(b_p.cpu().numpy())
            dist_list.append(d_p.cpu().numpy())

        univ_m = np.clip(np.mean(univ_list, axis=0), 0.0, 1.0)
        unc_m = np.mean(unc_list, axis=0)
        bin_m = np.mean(bin_list, axis=0)
        dist_m = np.mean(dist_list, axis=0)

        for i, p in enumerate(paths):
            rows.append({
                "image_path": p,
                "score_10": round(float(univ_m[i] * 10.0), 3),
                "attractive_probability": round(float(bin_m[i]), 4),
                "aesthetic_controversy_std": round(float(unc_m[i] * 10.0), 4),
                "dist_5bin": json.dumps([round(float(x), 4) for x in dist_m[i]]),
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"推理完成！共打分 {len(df_res)} 张图片，结果已保存至: {args.output}")
    print(df_res.head(10).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UniBeautyNet 多源颜值打分批量推理工具")
    parser.add_argument("--input", required=True, help="单张图片路径或包含图片的文件夹路径")
    parser.add_argument("--ckpt-dir", default="./checkpoints", help="包含 unibeauty_*_best.pt 的权重目录")
    parser.add_argument("--output", default="./beauty_scores.csv", help="输出评分 CSV 路径")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU 批量推理 Batch Size")
    parser.add_argument("--auto-crop-face", action="store_true", help="对未裁剪生活照自动执行人脸检测与居中裁剪")
    parser.add_argument("--no-tta", action="store_true", help="关闭 2x 水平翻转测试时增强以追求极致速度")
    run_inference(parser.parse_args())
