"""
Unibeauty v2 数据构建管线：
1. 在 Colab 拉取五大公开开源颜值数据集：SCUT-FBP5500、MEBeauty、CFD 3.0、SCUT-FBP-500、CelebA-Attractiveness (含 Young 年轻度标签)。
2. 统一执行 64-bit dHash 跨代去重防泄漏过滤。
3. 使用 MTCNN 5 关键点 (双眼、鼻尖、双嘴角) 执行相似变换旋转仿射对齐，输出 384x384 高清对齐图像。
4. 真实提取 4 维拍摄干扰解耦监督量 (光照质量、姿态偏差、遮挡代理、年龄/年轻度标签) 与 8 维几何比例特征。
5. 将原先 5-bin 离散分布升级为 33-bin 连续高斯核密度分布 (KDE Gaussian Soft Distribution)。
"""

import json
import math
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_ROOT = "/content/fbp_raw"
OUT_ROOT = "/content/fbp_v2"
ALIGN_DIR = os.path.join(OUT_ROOT, "aligned_384")
CELEB_RAW_DIR = os.path.join(OUT_ROOT, "celeba_raw")
os.makedirs(RAW_ROOT, exist_ok=True)
os.makedirs(ALIGN_DIR, exist_ok=True)
os.makedirs(CELEB_RAW_DIR, exist_ok=True)

REPOS = {
    "scut_fbp5500_v2": "https://github.com/qijialiv-cell/fine-tune-SCUT-FBP5500-Beauty-Score-with-fastai.git",
    "mebeauty": "https://github.com/fbplab/MEBeauty-database.git",
    "scut_fbp500": "https://github.com/InnovativeCoder/Attractiveness_level_DL.git",
    "cfd3_repo": "https://github.com/ybarrima/hsieh-2023-replication.git",
}

# 标准 ArcFace 112x112 模板 (以 (56, 62) 缩放 0.78 倍留出完整发际线、耳朵与下颌轮廓，再映射至 384x384)
_BASE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
_CENTER = np.array([56.0, 62.0], dtype=np.float32)
_EXPANDED_112 = _CENTER + (_BASE_112 - _CENTER) * 0.78
TEMPLATE_384 = _EXPANDED_112 * (384.0 / 112.0)

ANCHORS_33 = np.linspace(0.0, 1.0, 33, dtype=np.float64)


def clone_one(item):
    name, url = item
    dest = os.path.join(RAW_ROOT, name)
    if os.path.exists(dest) and os.listdir(dest):
        return name, "exists"
    res = subprocess.run(["git", "clone", "--depth", "1", "-q", url, dest], capture_output=True, text=True)
    return (name, "ok") if res.returncode == 0 else (name, f"fail:{res.stderr.strip()[:120]}")


def compute_dhash(img_path, hash_size=8):
    with Image.open(img_path) as im:
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        px = np.asarray(im, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return int(val)


def gaussian_33_from_mean_std(mu: float, sigma: float) -> list:
    s = max(float(sigma), 0.055)
    logits = -0.5 * ((ANCHORS_33 - float(mu)) / s) ** 2
    logits -= logits.max()
    p = np.exp(logits)
    p /= p.sum()
    return [round(float(x), 6) for x in p]


def kde_33_from_ratings(norm_ratings: np.ndarray, bw: float = 0.055) -> list:
    """对真人逐条评分执行 33-bin 连续高斯核密度估计 (保留多峰与偏态审美分歧)。"""
    r = np.asarray(norm_ratings, dtype=np.float64).clip(0.0, 1.0)
    if len(r) == 0:
        return gaussian_33_from_mean_std(0.5, 0.15)
    diffs = ANCHORS_33[None, :] - r[:, None]
    kern = np.exp(-0.5 * (diffs / bw) ** 2)
    p = kern.mean(axis=0)
    p_sum = p.sum()
    if p_sum <= 1e-12:
        return gaussian_33_from_mean_std(float(r.mean()), max(float(r.std()), 0.055))
    p /= p_sum
    return [round(float(x), 6) for x in p]


def build_raw_manifest():
    print(">>> [1/3] 并发拉取五大公开数据集并构建统一元数据清单 ...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for name, st in ex.map(clone_one, REPOS.items()):
            print(f"  git {name}: {st}", flush=True)

    # 1. SCUT-FBP5500
    base55 = os.path.join(RAW_ROOT, "scut_fbp5500_v2", "SCUT-FBP5500_v2")
    img55 = os.path.join(base55, "Images")
    df_r = pd.read_excel(os.path.join(base55, "All_Ratings.xlsx"), sheet_name="ALL")
    dist55, std55 = {}, {}
    for fn, grp in df_r.groupby("Filename"):
        vals = grp["Rating"].dropna().astype(float).values
        nvals = np.clip((vals - 1.0) / 4.0, 0.0, 1.0)
        key = str(fn).strip()
        dist55[key] = kde_33_from_ratings(nvals, bw=0.055)
        std55[key] = float(np.std(vals))

    f1 = os.path.join(base55, "train_test_files", "5_folders_cross_validations_files", "cross_validation_1")
    tr_it = [l.strip().split() for l in open(os.path.join(f1, "train_1.txt")) if l.strip()]
    te_it = [l.strip().split() for l in open(os.path.join(f1, "test_1.txt")) if l.strip()]
    tr_df = pd.DataFrame([(a, float(b)) for a, b in tr_it], columns=["fn", "sc"])
    tr_df["grp"] = tr_df["fn"].str[:2] + "_" + pd.qcut(tr_df["sc"], 5, labels=False).astype(str)
    tr_sub, val_sub = train_test_split(tr_df, test_size=0.10, random_state=42, stratify=tr_df["grp"])
    sp55 = {fn: "train" for fn in tr_sub["fn"]}
    sp55.update({fn: "val" for fn in val_sub["fn"]})
    sp55.update({a: "test" for a, _ in te_it})

    recs = []
    vt_hashes = []
    for fn, sc_s in tr_it + te_it:
        sc = float(sc_s)
        fp = os.path.join(img55, fn)
        if not os.path.exists(fp):
            continue
        sp = sp55[fn]
        if sp in ("val", "test"):
            vt_hashes.append(compute_dhash(fp))
        ns = float(np.clip((sc - 1.0) / 4.0, 0.0, 1.0))
        raw_sd = std55.get(fn, 0.65)
        recs.append({
            "dataset": "scut_fbp5500", "domain_id": 0, "sample_id": f"scut5500_{fn}",
            "image_path": fp, "split": sp, "raw_score": sc, "scale_min": 1.0, "scale_max": 5.0,
            "norm_score": ns, "raw_std": raw_sd, "norm_std": raw_sd / 4.0,
            "dist_33bin": json.dumps(dist55.get(fn, gaussian_33_from_mean_std(ns, raw_sd / 4.0))),
            "binary_label": 1 if ns >= 0.5 else 0, "has_continuous": 1,
            "age_target": -1.0, "has_age_label": 0,
            "gender": "female" if fn[:2] in ("AF", "CF") else "male",
            "ethnicity": "asian" if fn[:2] in ("AF", "AM") else "caucasian",
        })
    print(f"  SCUT-FBP5500: {len(recs)}", flush=True)

    # 2. MEBeauty
    base_me = os.path.join(RAW_ROOT, "mebeauty")
    proots = [
        os.path.join(base_me, "cropped_images", "images_crop_align_mtcnn"),
        os.path.join(base_me, "cropped_images", "images_crop_align_opencv"),
        os.path.join(base_me, "original_images"),
    ]
    by_tail, by_base = {}, {}
    for pr in reversed(proots):
        if not os.path.exists(pr):
            continue
        for r, _, fs in os.walk(pr):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    full = os.path.join(r, f)
                    by_tail[os.path.relpath(full, pr).replace("\\", "/").lower()] = full
                    by_base[f.lower()] = full

    df_g = pd.read_excel(os.path.join(base_me, "scores", "generic_scores_all_2022.xlsx"))
    meta_c = {"mean", "image", "path", "Unnamed: 0", "Unnamed: 0.1"}
    r_cols = [c for c in df_g.columns if c not in meta_c]
    me_dist, me_std = {}, {}
    for _, row in df_g.iterrows():
        key = str(row.get("image", "")).strip().strip('"').lower()
        vals = pd.to_numeric(row[r_cols], errors="coerce").dropna().values
        if len(vals) >= 3:
            nvals = np.clip((vals - 1.0) / 9.0, 0.0, 1.0)
            me_dist[key] = kde_33_from_ratings(nvals, bw=0.06)
            me_std[key] = float(np.std(vals))

    seen_me = set()
    me_cnt = 0
    for sp, fname in [("train", "train_2022.txt"), ("val", "val_2022.txt"), ("test", "test_2022.txt")]:
        with open(os.path.join(base_me, "scores", fname), errors="replace") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                raw_p, sc_s = parts[0].strip().strip('"'), parts[1].strip().strip('"')
                try:
                    sc = float(sc_s)
                except ValueError:
                    continue
                rel = raw_p.lstrip("./")
                fp = os.path.join(base_me, rel)
                if not os.path.exists(fp):
                    segs = rel.replace("\\", "/").split("/")
                    tail3 = "/".join(segs[-3:]).lower() if len(segs) >= 3 else ""
                    fp = by_tail.get(tail3) or by_base.get(segs[-1].lower())
                if not fp or not os.path.exists(fp) or fp in seen_me:
                    continue
                seen_me.add(fp)
                bk = os.path.basename(fp).lower()
                ns = float(np.clip((sc - 1.0) / 9.0, 0.0, 1.0))
                raw_sd = me_std.get(bk, 1.6)
                low_p = fp.lower().replace("\\", "/")
                gender = "female" if "/female/" in low_p else ("male" if "/male/" in low_p else "unknown")
                eth = next((e for e in ["asian", "black", "caucasian", "hispanic", "indian", "mideastern"] if f"/{e}/" in low_p), "unknown")
                recs.append({
                    "dataset": "mebeauty", "domain_id": 1, "sample_id": f"mebeauty_{sp}_{idx}",
                    "image_path": fp, "split": sp, "raw_score": sc, "scale_min": 1.0, "scale_max": 10.0,
                    "norm_score": ns, "raw_std": raw_sd, "norm_std": raw_sd / 9.0,
                    "dist_33bin": json.dumps(me_dist.get(bk, gaussian_33_from_mean_std(ns, raw_sd / 9.0))),
                    "binary_label": 1 if ns >= 0.5 else 0, "has_continuous": 1,
                    "age_target": -1.0, "has_age_label": 0,
                    "gender": gender, "ethnicity": eth,
                })
                me_cnt += 1
    print(f"  MEBeauty: {me_cnt}", flush=True)

    # 3. CFD 3.0 (同时提取真实 Age 常模字段!)
    dest_c = os.path.join(RAW_ROOT, "cfd3_repo")
    xl = pd.ExcelFile(os.path.join(dest_c, "CFD 3.0 Norming Data and Codebook.xlsx"))
    m_info = {}
    for sh in ["CFD U.S. Norming Data", "CFD-MR U.S. Norming Data", "CFD-I U.S. Norming Data"]:
        if sh not in xl.sheet_names:
            continue
        df = xl.parse(sh, header=7)
        if "Model" not in df.columns or "Attractive" not in df.columns:
            continue
        age_cols = [c for c in df.columns if str(c).strip().lower() == "age"]
        for _, row in df.iterrows():
            mid = str(row["Model"]).strip()
            sc = pd.to_numeric(row["Attractive"], errors="coerce")
            if not mid or mid == "nan" or pd.isna(sc):
                continue
            age_v = -1.0
            if age_cols:
                av = pd.to_numeric(row[age_cols[0]], errors="coerce")
                if not pd.isna(av) and 10 <= av <= 90:
                    age_v = float(np.clip((av - 15.0) / 55.0, 0.0, 1.0))
            if mid not in m_info:
                m_info[mid] = (float(sc), 0.85, age_v)

    before_d = os.path.join(dest_c, "img_for_experiment_before_editing")
    m_imgs = defaultdict(list)
    for r, _, fs in os.walk(before_d):
        for f in fs:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            full = os.path.join(r, f)
            parent = os.path.basename(r)
            if parent in m_info:
                m_imgs[parent].append(full)
            else:
                mm = re.match(r"^CFD-([A-Z]{2,3}-\d+)", f)
                if mm and mm.group(1) in m_info:
                    m_imgs[mm.group(1)].append(full)

    cfd_rows = []
    for mid, paths in sorted(m_imgs.items()):
        neut = [p for p in paths if "-N." in os.path.basename(p).upper()]
        chosen = sorted(neut)[0] if neut else sorted(paths)[0]
        sc, sd, age_v = m_info[mid]
        cfd_rows.append((mid, chosen, sc, sd, age_v))
    dfc = pd.DataFrame(cfd_rows, columns=["mid", "path", "sc", "sd", "age"])
    dfc["qb"] = pd.qcut(dfc["sc"], 5, labels=False, duplicates="drop")
    trc, tmpc = train_test_split(dfc, test_size=0.30, random_state=42, stratify=dfc["qb"])
    valc, tec = train_test_split(tmpc, test_size=0.50, random_state=42, stratify=tmpc["qb"])
    spc = {r["mid"]: "train" for _, r in trc.iterrows()}
    spc.update({r["mid"]: "val" for _, r in valc.iterrows()})
    spc.update({r["mid"]: "test" for _, r in tec.iterrows()})

    for mid, fp, sc, sd, age_v in cfd_rows:
        ns = float(np.clip((sc - 1.0) / 6.0, 0.0, 1.0))
        recs.append({
            "dataset": "cfd3", "domain_id": 2, "sample_id": f"cfd3_{mid}",
            "image_path": fp, "split": spc[mid], "raw_score": sc, "scale_min": 1.0, "scale_max": 7.0,
            "norm_score": ns, "raw_std": sd, "norm_std": sd / 6.0,
            "dist_33bin": json.dumps(gaussian_33_from_mean_std(ns, sd / 6.0)),
            "binary_label": 1 if ns >= 0.5 else 0, "has_continuous": 1,
            "age_target": age_v, "has_age_label": 1 if age_v >= 0 else 0,
            "gender": "female" if mid.split("-")[0].endswith("F") else "male",
            "ethnicity": "multiracial",
        })
    print(f"  CFD 3.0: {len(cfd_rows)}", flush=True)

    # 4. SCUT-FBP-500 (dHash 防泄漏去重)
    base500 = os.path.join(RAW_ROOT, "scut_fbp500")
    df_lbl = pd.read_excel(os.path.join(base500, "Attractiveness label.xlsx"))
    df_rt = pd.read_excel(os.path.join(base500, "Rating_Collection", "Ratings of all raters.xlsx"))
    dist500 = {}
    for iid, grp in df_rt.groupby("#image"):
        vals = grp["Rating"].dropna().astype(float).values
        nvals = np.clip((vals - 1.0) / 4.0, 0.0, 1.0)
        dist500[int(iid)] = kde_33_from_ratings(nvals, bw=0.055)

    cands500 = []
    for _, row in df_lbl.iterrows():
        no = int(row["#Image"])
        sc = float(row["Attractiveness label"])
        sd = float(row["Standard Deviation"])
        fp = os.path.join(base500, "resized_Aug", f"SCUT-FBP-{no}_resized", "0.jpg")
        if not os.path.exists(fp):
            continue
        h = compute_dhash(fp)
        if any((h ^ hv).bit_count() <= 8 for hv in vt_hashes):
            continue
        cands500.append((no, fp, sc, sd))
    df5 = pd.DataFrame(cands500, columns=["no", "fp", "sc", "sd"])
    df5["qb"] = pd.qcut(df5["sc"], 5, labels=False, duplicates="drop")
    tr5, tmp5 = train_test_split(df5, test_size=0.30, random_state=42, stratify=df5["qb"])
    val5, te5 = train_test_split(tmp5, test_size=0.50, random_state=42, stratify=tmp5["qb"])
    sp5 = {int(r["no"]): "train" for _, r in tr5.iterrows()}
    sp5.update({int(r["no"]): "val" for _, r in val5.iterrows()})
    sp5.update({int(r["no"]): "test" for _, r in te5.iterrows()})

    for no, fp, sc, sd in cands500:
        ns = float(np.clip((sc - 1.0) / 4.0, 0.0, 1.0))
        recs.append({
            "dataset": "scut_fbp500", "domain_id": 3, "sample_id": f"scut500_{no}",
            "image_path": fp, "split": sp5[no], "raw_score": sc, "scale_min": 1.0, "scale_max": 5.0,
            "norm_score": ns, "raw_std": sd, "norm_std": sd / 4.0,
            "dist_33bin": json.dumps(dist500.get(no, gaussian_33_from_mean_std(ns, sd / 4.0))),
            "binary_label": 1 if ns >= 0.5 else 0, "has_continuous": 1,
            "age_target": -1.0, "has_age_label": 0,
            "gender": "female", "ethnicity": "asian",
        })
    print(f"  SCUT-FBP-500 (dedup): {len(cands500)}", flush=True)

    # 5. CelebA-Attractiveness (提取真实 Young 年轻度属性标签用于年龄解耦分支!)
    from datasets import load_dataset
    ds = load_dataset("huggan/CelebA-faces-with-attributes", split="train", streaming=True)
    counts = {0: 0, 1: 0}
    idx = 0
    for item in ds:
        b_lbl = 1 if item.get("Attractive") in (1, True, "1") else 0
        if counts[b_lbl] >= 1000:
            if counts[0] >= 1000 and counts[1] >= 1000:
                break
            continue
        young_val = item.get("Young")
        has_y = 1 if young_val is not None else 0
        age_t = 0.22 if young_val in (1, True, "1") else (0.78 if has_y else -1.0)
        fp = os.path.join(CELEB_RAW_DIR, f"celeba_{idx:05d}_b{b_lbl}.jpg")
        if not os.path.exists(fp):
            item["image"].convert("RGB").save(fp, quality=94)
        c_i = counts[b_lbl]
        sp = "train" if c_i < 800 else ("val" if c_i < 900 else "test")
        counts[b_lbl] += 1
        idx += 1
        recs.append({
            "dataset": "celeba_attr", "domain_id": 4, "sample_id": f"celeba_{idx:05d}",
            "image_path": fp, "split": sp, "raw_score": float(b_lbl), "scale_min": 0.0, "scale_max": 1.0,
            "norm_score": -1.0, "raw_std": -1.0, "norm_std": -1.0,
            "dist_33bin": json.dumps([round(1.0 / 33.0, 6)] * 33),
            "binary_label": b_lbl, "has_continuous": 0,
            "age_target": age_t, "has_age_label": has_y,
            "gender": "male" if item.get("Male") in (1, True, "1") else "female",
            "ethnicity": "diverse",
        })
    print(f"  CelebA-Attractiveness (含 Young 年龄标签): {idx}", flush=True)
    return recs


def extract_nuisance_and_align(records):
    """批量执行 MTCNN 5 关键点旋转仿射对齐 (384x384) 与真实光照/姿态/遮挡/几何特征提取。"""
    import torch
    from facenet_pytorch import MTCNN

    print(f"\n>>> [2/3] 在 GPU 上执行 MTCNN 5 关键点相似变换对齐 -> 384x384 (共 {len(records)} 张) ...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mtcnn = MTCNN(keep_all=True, device=device, thresholds=[0.5, 0.6, 0.7])

    aligned_ok_cnt = 0
    out_recs = []

    for i, rec in enumerate(records):
        src_p = rec["image_path"]
        out_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", rec["sample_id"]) + ".jpg"
        dst_p = os.path.join(ALIGN_DIR, out_name)

        try:
            with Image.open(src_p) as im:
                pil_rgb = im.convert("RGB")
        except Exception:
            continue

        arr_rgb = np.array(pil_rgb)
        H, W = arr_rgb.shape[:2]

        aligned_ok = 0
        det_prob = 0.0
        roll_rad = 0.0
        yaw_dev = 0.0
        border_pad = 0.0
        geom_vec = [0.35, 0.0, 0.0, 0.25, 0.25, 0.85, 1.0, 0.0]

        boxes, probs, pts = mtcnn.detect(pil_rgb, landmarks=True)
        chosen = None
        if boxes is not None and len(boxes) > 0:
            valid = []
            for b, p, lm in zip(boxes, probs, pts):
                if p is None or float(p) < 0.65:
                    continue
                bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
                valid.append((bw * bh * float(p), b, float(p), lm))
            if valid:
                chosen = max(valid, key=lambda t: t[0])

        if chosen is not None:
            _, b, det_prob, lm = chosen
            lm = np.asarray(lm, dtype=np.float32)  # (5, 2)
            lx, ly = lm[0]
            rx, ry = lm[1]
            nx, ny = lm[2]
            mlx, mly = lm[3]
            mrx, mry = lm[4]

            # 相似变换旋转摆正对齐到 384x384
            M, _ = cv2.estimateAffinePartial2D(lm, TEMPLATE_384, method=cv2.LMEDS)
            if M is not None:
                arr_aligned = cv2.warpAffine(
                    arr_rgb, M, (384, 384),
                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
                )
                # 计算有效边界内比例 (用于真实遮挡/裁切代理)
                mask_ones = np.ones((H, W), dtype=np.uint8)
                warped_mask = cv2.warpAffine(mask_ones, M, (384, 384), flags=cv2.INTER_NEAREST)
                border_pad = float(1.0 - warped_mask.mean())
                aligned_ok = 1
                aligned_ok_cnt += 1
            else:
                arr_aligned = cv2.resize(arr_rgb, (384, 384), interpolation=cv2.INTER_CUBIC)

            # 8 维真实几何比例特征
            bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
            dx, dy = float(rx - lx), float(ry - ly)
            eye_dist = max(1.0, math.hypot(dx, dy))
            roll_rad = math.atan2(dy, abs(dx) + 1e-6)
            min_ex, max_ex = min(lx, rx), max(lx, rx)
            nose_ratio = float((nx - min_ex) / max(1e-5, max_ex - min_ex))
            yaw_dev = float(np.clip(abs(nose_ratio - 0.5) * 2.0, 0.0, 1.0))
            eye_mid_y = 0.5 * (ly + ry)
            mouth_mid_y = 0.5 * (mly + mry)
            mouth_w = math.hypot(float(mrx - mlx), float(mry - mly))

            geom_vec = [
                round(float(np.clip(eye_dist / bw, 0.0, 1.0)), 4),
                round(float(np.clip(roll_rad / (math.pi / 4), -1.0, 1.0)), 4),
                round(float(np.clip((nose_ratio - 0.5) * 2.0, -1.0, 1.0)), 4),
                round(float(np.clip((ny - eye_mid_y) / bh, 0.0, 1.0)), 4),
                round(float(np.clip((mouth_mid_y - ny) / bh, 0.0, 1.0)), 4),
                round(float(np.clip(mouth_w / eye_dist, 0.0, 2.0)), 4),
                round(float(np.clip(bw / bh, 0.3, 1.8)), 4),
                float(aligned_ok),
            ]
        else:
            arr_aligned = cv2.resize(arr_rgb, (384, 384), interpolation=cv2.INTER_CUBIC)

        cv2.imwrite(dst_p, cv2.cvtColor(arr_aligned, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

        # 计算真实光照质量代理 [0, 1] (基于面部中心 ROI 的 LAB 亮度、过/欠曝与左右亮度对称性)
        roi = arr_aligned[80:310, 96:288]
        lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0].astype(np.float32)
        l_mean = float(L.mean())
        l_std = float(L.std())
        over_exp = float((L > 242).mean())
        under_exp = float((L < 25).mean())
        half_w = L.shape[1] // 2
        lr_diff = abs(float(L[:, :half_w].mean() - L[:, half_w:].mean())) / 128.0
        mean_pen = abs(l_mean - 145.0) / 145.0
        contrast_bonus = float(np.clip(l_std / 55.0, 0.0, 1.0))
        light_q = float(np.clip(1.0 - 0.38 * mean_pen - 0.30 * lr_diff - 0.45 * (over_exp + under_exp) + 0.12 * (contrast_bonus - 0.5), 0.0, 1.0))

        # 真实姿态偏差代理 [0, 1] (越小越正脸)
        pose_dev = float(np.clip(0.58 * yaw_dev + 0.42 * min(abs(math.degrees(roll_rad)) / 30.0, 1.0), 0.0, 1.0))

        # 真实遮挡代理 [0, 1] (结合边缘截断 + 检测置信度损失 + 眼部低对比异常)
        eye_band = L[35:95, :]
        eye_dark = float((eye_band < 38).mean())
        occ_proxy = float(np.clip(0.45 * border_pad + 0.35 * (1.0 - det_prob) + 0.20 * min(eye_dark * 2.2, 1.0), 0.0, 1.0))

        # 肤质纹理年龄代理 (当无真实 age_target 时使用 Laplacian 纹理能量归一化作为辅助解耦目标)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray_roi, cv2.CV_32F).var())
        tex_age_proxy = float(np.clip(np.log1p(lap_var) / 8.5, 0.0, 1.0))
        age_final = rec["age_target"] if rec["has_age_label"] == 1 else tex_age_proxy

        rec_out = dict(rec)
        rec_out["aligned_path"] = dst_p
        rec_out["aligned_ok"] = aligned_ok
        rec_out["det_prob"] = round(det_prob, 4)
        rec_out["light_quality"] = round(light_q, 4)
        rec_out["pose_dev"] = round(pose_dev, 4)
        rec_out["occlusion_proxy"] = round(occ_proxy, 4)
        rec_out["age_proxy"] = round(age_final, 4)
        rec_out["geom_feat"] = json.dumps(geom_vec)
        out_recs.append(rec_out)

        if (i + 1) % 1500 == 0 or (i + 1) == len(records):
            print(f"  对齐进度: {i+1}/{len(records)} | 5关键点成功对齐率: {aligned_ok_cnt/(i+1)*100:.1f}%", flush=True)

    df = pd.DataFrame(out_recs)
    manifest_p = os.path.join(OUT_ROOT, "unified_v2_manifest.csv")
    df.to_csv(manifest_p, index=False)
    print(f"\n>>> [3/3] v2 384x384 对齐数据集构建完成！总计 {len(df)} 张 -> {manifest_p}")
    print(pd.crosstab(df["dataset"], df["split"], margins=True))


if __name__ == "__main__":
    all_recs = build_raw_manifest()
    extract_nuisance_and_align(all_recs)
