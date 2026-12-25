"""
构建囊括五大 Git / Hugging Face 公开开源人脸颜值数据集的统一标准化数据管线：
1. SCUT-FBP5500 v2 (5,500 张，[1, 5] 连续评分 + 60 人真实评分分布，官方 Fold-1 划分)
2. MEBeauty Database (~2,530 张，[1, 10] 多族裔野外连续评分 + 多评分员统计，官方 2022 划分)
3. Chicago Face Database CFD 3.0 (独立个体高清正脸，[1, 7] 心理测量学常模评分，按个体分层划分)
4. SCUT-FBP-500 (500 位独立个体，[1, 5] 连续评分 + 70 人真实评分分布，经 dHash 跨集防泄漏校验)
5. CelebA-Attractiveness (Hugging Face 公开仓库均衡采样 2,000 张，{0, 1} 二元吸引力标签，用于辅助多任务学习)
"""

import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_ROOT = "/content/fbp_raw"
OUT_ROOT = "/content/fbp_unified"
os.makedirs(OUT_ROOT, exist_ok=True)


def compute_dhash(img_path, hash_size=8):
    """计算图像 64-bit 差值感知哈希 (dHash)，用于跨数据集近重复检测与防测试集泄漏。"""
    with Image.open(img_path) as im:
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = np.asarray(im, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return int(val)


def hamming_dist(h1, h2):
    """计算两个 64-bit 整数的汉明距离。"""
    return (h1 ^ h2).bit_count()


def gaussian_soft_dist(norm_mean, norm_std, num_bins=5):
    """当仅有均值与标准差时，在 [0, 1] 空间的 K 个等距锚点上构造高斯软标签概率分布。"""
    anchors = np.linspace(0.0, 1.0, num_bins)
    sigma = max(float(norm_std), 0.08)
    logits = -0.5 * ((anchors - float(norm_mean)) / sigma) ** 2
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return probs.tolist()


def build_scut5500():
    """解析 SCUT-FBP5500 v2：图像、均值、标准差、真实 5 档评分分布与官方 Fold-1 划分。"""
    print(">>> [1/5] 处理 SCUT-FBP5500 v2 ...")
    base = os.path.join(RAW_ROOT, "scut_fbp5500_v2", "SCUT-FBP5500_v2")
    img_dir = os.path.join(base, "Images")

    # 读取 60 名评分员逐条记录，计算每张图的真实 1~5 档概率分布与标准差
    xlsx_path = os.path.join(base, "All_Ratings.xlsx")
    df_r = pd.read_excel(xlsx_path, sheet_name="ALL")
    dist_map = {}
    std_map = {}
    for fname, grp in df_r.groupby("Filename"):
        ratings = grp["Rating"].dropna().astype(int).values
        counts = np.bincount(np.clip(ratings, 1, 5) - 1, minlength=5).astype(np.float64)
        probs = (counts / max(counts.sum(), 1.0)).tolist()
        dist_map[str(fname).strip()] = probs
        std_map[str(fname).strip()] = float(np.std(ratings))

    # 读取官方 Fold 1 划分
    f1_dir = os.path.join(
        base, "train_test_files", "5_folders_cross_validations_files", "cross_validation_1"
    )
    train_items = []
    with open(os.path.join(f1_dir, "train_1.txt")) as f:
        for line in f:
            if line.strip():
                fn, sc = line.strip().split()
                train_items.append((fn, float(sc)))
    test_items = []
    with open(os.path.join(f1_dir, "test_1.txt")) as f:
        for line in f:
            if line.strip():
                fn, sc = line.strip().split()
                test_items.append((fn, float(sc)))

    # 从官方 4400 训练集中按人口学前缀 (AF/AM/CF/CM) + 分数分桶分层划分 10% 作为验证集
    tr_df = pd.DataFrame(train_items, columns=["fname", "score"])
    tr_df["group"] = tr_df["fname"].str[:2] + "_" + pd.qcut(tr_df["score"], 5, labels=False).astype(str)
    tr_sub, val_sub = train_test_split(tr_df, test_size=0.10, random_state=42, stratify=tr_df["group"])
    split_lookup = {fn: "train" for fn in tr_sub["fname"]}
    split_lookup.update({fn: "val" for fn in val_sub["fname"]})
    split_lookup.update({fn: "test" for fn, _ in test_items})

    records = []
    for fn, sc in train_items + test_items:
        fpath = os.path.join(img_dir, fn)
        if not os.path.exists(fpath):
            continue
        prefix = fn[:2]
        gender = "female" if prefix in ("AF", "CF") else "male"
        ethnicity = "asian" if prefix in ("AF", "AM") else "caucasian"
        norm_sc = (sc - 1.0) / 4.0
        raw_std = std_map.get(fn, 0.65)
        norm_std = raw_std / 4.0
        probs = dist_map.get(fn, gaussian_soft_dist(norm_sc, norm_std, 5))
        records.append({
            "dataset": "scut_fbp5500",
            "domain_id": 0,
            "sample_id": f"scut5500_{fn}",
            "image_path": fpath,
            "split": split_lookup[fn],
            "raw_score": float(sc),
            "scale_min": 1.0,
            "scale_max": 5.0,
            "norm_score": float(np.clip(norm_sc, 0.0, 1.0)),
            "raw_std": float(raw_std),
            "norm_std": float(norm_std),
            "dist_5bin": json.dumps([round(x, 6) for x in probs]),
            "binary_label": 1 if norm_sc >= 0.5 else 0,
            "has_continuous": 1,
            "gender": gender,
            "ethnicity": ethnicity,
        })
    print(f"    SCUT-FBP5500 完成: {len(records)} 条")
    return records


def build_mebeauty():
    """解析 MEBeauty Database：多级路径匹配、官方 2022 划分与多评分员分布构建。"""
    print(">>> [2/5] 处理 MEBeauty Database ...")
    base = os.path.join(RAW_ROOT, "mebeauty")

    # 建立全库文件名索引（优先级：mtcnn 对齐图 > opencv 对齐图 > original_images 原图）
    priority_roots = [
        os.path.join(base, "cropped_images", "images_crop_align_mtcnn"),
        os.path.join(base, "cropped_images", "images_crop_align_opencv"),
        os.path.join(base, "original_images"),
    ]
    by_rel_tail = {}  # gender/ethnicity/filename -> full_path
    by_basename = {}  # filename -> full_path
    for p_root in reversed(priority_roots):  # 低优先级先写，高优先级覆盖
        if not os.path.exists(p_root):
            continue
        for r, _, fs in os.walk(p_root):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    full = os.path.join(r, f)
                    rel_tail = os.path.relpath(full, p_root).replace("\\", "/").lower()
                    by_rel_tail[rel_tail] = full
                    by_basename[f.lower()] = full

    # 读取 generic_scores_all_2022.xlsx 提取逐评分员 1~10 分原始评分分布与标准差
    gen_xlsx = os.path.join(base, "scores", "generic_scores_all_2022.xlsx")
    df_g = pd.read_excel(gen_xlsx)
    meta_cols = {"mean", "image", "path", "Unnamed: 0", "Unnamed: 0.1"}
    rater_cols = [c for c in df_g.columns if c not in meta_cols]
    me_dist = {}
    me_std = {}
    for _, row in df_g.iterrows():
        im_name = str(row.get("image", "")).strip().strip('"').lower()
        vals = pd.to_numeric(row[rater_cols], errors="coerce").dropna().values
        if len(vals) >= 3:
            # 将 [1, 10] 评分归一化到 [0, 1] 后投影到 5 个等宽区间（与统一 5-bin LDL 头对齐）
            norm_vals = np.clip((vals - 1.0) / 9.0, 0.0, 0.999999)
            bins = np.floor(norm_vals * 5).astype(int)
            cnt = np.bincount(bins, minlength=5).astype(np.float64)
            me_dist[im_name] = (cnt / cnt.sum()).tolist()
            me_std[im_name] = float(np.std(vals))

    records = []
    seen_paths = set()
    for split_tag, fname in [("train", "train_2022.txt"), ("val", "val_2022.txt"), ("test", "test_2022.txt")]:
        fp = os.path.join(base, "scores", fname)
        with open(fp, errors="replace") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                raw_p, sc_str = parts[0].strip().strip('"'), parts[1].strip().strip('"')
                try:
                    sc = float(sc_str)
                except ValueError:
                    continue
                clean_rel = raw_p.lstrip("./")
                full_p = os.path.join(base, clean_rel)
                if not os.path.exists(full_p):
                    # 提取 gender/ethnicity/filename 后缀匹配
                    segs = clean_rel.replace("\\", "/").split("/")
                    tail3 = "/".join(segs[-3:]).lower() if len(segs) >= 3 else ""
                    bname = segs[-1].lower()
                    full_p = by_rel_tail.get(tail3) or by_basename.get(bname)
                if not full_p or not os.path.exists(full_p) or full_p in seen_paths:
                    continue
                seen_paths.add(full_p)

                # 解析 gender 与 ethnicity
                low_p = full_p.lower().replace("\\", "/")
                gender = "female" if "/female/" in low_p else ("male" if "/male/" in low_p else "unknown")
                ethnicity = "unknown"
                for eth in ["asian", "black", "caucasian", "hispanic", "indian", "mideastern"]:
                    if f"/{eth}/" in low_p:
                        ethnicity = eth
                        break

                bname_key = os.path.basename(full_p).lower()
                norm_sc = float(np.clip((sc - 1.0) / 9.0, 0.0, 1.0))
                raw_std = me_std.get(bname_key, 1.6)
                norm_std = raw_std / 9.0
                probs = me_dist.get(bname_key, gaussian_soft_dist(norm_sc, norm_std, 5))

                records.append({
                    "dataset": "mebeauty",
                    "domain_id": 1,
                    "sample_id": f"mebeauty_{split_tag}_{idx}",
                    "image_path": full_p,
                    "split": split_tag,
                    "raw_score": sc,
                    "scale_min": 1.0,
                    "scale_max": 10.0,
                    "norm_score": norm_sc,
                    "raw_std": float(raw_std),
                    "norm_std": float(norm_std),
                    "dist_5bin": json.dumps([round(x, 6) for x in probs]),
                    "binary_label": 1 if norm_sc >= 0.5 else 0,
                    "has_continuous": 1,
                    "gender": gender,
                    "ethnicity": ethnicity,
                })
    print(f"    MEBeauty 完成: {len(records)} 条")
    return records


def build_cfd3():
    """解析 Chicago Face Database (CFD 3.0)：合并多族裔常模表并按个体唯一匹配中性正脸图。"""
    print(">>> [3/5] 处理 Chicago Face Database (CFD 3.0) ...")
    dest = os.path.join(RAW_ROOT, "cfd3_repo")
    xlsx_path = os.path.join(dest, "CFD 3.0 Norming Data and Codebook.xlsx")
    xl = pd.ExcelFile(xlsx_path)

    model_scores = {}
    for sh in ["CFD U.S. Norming Data", "CFD-MR U.S. Norming Data", "CFD-I U.S. Norming Data"]:
        if sh not in xl.sheet_names:
            continue
        df = xl.parse(sh, header=7)
        if "Model" not in df.columns or "Attractive" not in df.columns:
            continue
        # 检查是否有 AttractiveSD 或类似标准差列
        sd_cols = [c for c in df.columns if "attract" in str(c).lower() and ("sd" in str(c).lower() or "std" in str(c).lower())]
        for _, row in df.iterrows():
            m_id = str(row["Model"]).strip()
            sc = pd.to_numeric(row["Attractive"], errors="coerce")
            if not m_id or m_id == "nan" or pd.isna(sc):
                continue
            sd_val = 0.85
            if sd_cols:
                v = pd.to_numeric(row[sd_cols[0]], errors="coerce")
                if not pd.isna(v) and v > 0:
                    sd_val = float(v)
            if m_id not in model_scores:
                model_scores[m_id] = (float(sc), sd_val)

    # 扫描 img_for_experiment_before_editing，按 Model ID 归组，优先选中性表情 (-N.jpg)
    before_dir = os.path.join(dest, "img_for_experiment_before_editing")
    model_imgs = defaultdict(list)
    for r, _, fs in os.walk(before_dir):
        for f in fs:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            full = os.path.join(r, f)
            parent = os.path.basename(r)
            if parent in model_scores:
                model_imgs[parent].append(full)
            else:
                # 尝试从文件名 CFD-AF-200-228-N.jpg 提取 AF-200
                m = re.match(r"^CFD-([A-Z]{2,3}-\d+)", f)
                if m and m.group(1) in model_scores:
                    model_imgs[m.group(1)].append(full)

    matched = []
    for m_id, paths in sorted(model_imgs.items()):
        # 优先取中性正脸 (-N.)
        neutral = [p for p in paths if "-N." in os.path.basename(p).upper()]
        chosen = sorted(neutral)[0] if neutral else sorted(paths)[0]
        sc, sd_val = model_scores[m_id]
        prefix = m_id.split("-")[0]
        gender = "female" if prefix.endswith("F") else ("male" if prefix.endswith("M") else "unknown")
        eth_map = {"A": "asian", "B": "black", "L": "hispanic", "W": "caucasian", "M": "multiracial", "I": "indian"}
        ethnicity = eth_map.get(prefix[0], "unknown")
        matched.append((m_id, chosen, sc, sd_val, gender, ethnicity))

    df_m = pd.DataFrame(matched, columns=["m_id", "path", "sc", "sd", "gender", "ethnicity"])
    df_m["qbin"] = pd.qcut(df_m["sc"], 5, labels=False, duplicates="drop")
    tr_df, temp_df = train_test_split(df_m, test_size=0.30, random_state=42, stratify=df_m["qbin"])
    val_df, te_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["qbin"])
    sp_map = {r["m_id"]: "train" for _, r in tr_df.iterrows()}
    sp_map.update({r["m_id"]: "val" for _, r in val_df.iterrows()})
    sp_map.update({r["m_id"]: "test" for _, r in te_df.iterrows()})

    records = []
    for m_id, chosen, sc, sd_val, gender, ethnicity in matched:
        norm_sc = float(np.clip((sc - 1.0) / 6.0, 0.0, 1.0))
        norm_std = float(sd_val / 6.0)
        probs = gaussian_soft_dist(norm_sc, norm_std, 5)
        records.append({
            "dataset": "cfd3",
            "domain_id": 2,
            "sample_id": f"cfd3_{m_id}",
            "image_path": chosen,
            "split": sp_map[m_id],
            "raw_score": sc,
            "scale_min": 1.0,
            "scale_max": 7.0,
            "norm_score": norm_sc,
            "raw_std": sd_val,
            "norm_std": norm_std,
            "dist_5bin": json.dumps([round(x, 6) for x in probs]),
            "binary_label": 1 if norm_sc >= 0.5 else 0,
            "has_continuous": 1,
            "gender": gender,
            "ethnicity": ethnicity,
        })
    print(f"    CFD 3.0 完成: {len(records)} 位独立个体")
    return records


def build_scut500(scut5500_val_test_hashes):
    """解析 SCUT-FBP (第一代 500)，使用 dHash 剔除任何与 SCUT-FBP5500 验证/测试集近似的图像。"""
    print(">>> [4/5] 处理 SCUT-FBP-500 (含跨代 dHash 防泄漏过滤) ...")
    base = os.path.join(RAW_ROOT, "scut_fbp500")
    df_lbl = pd.read_excel(os.path.join(base, "Attractiveness label.xlsx"))
    df_raters = pd.read_excel(os.path.join(base, "Rating_Collection", "Ratings of all raters.xlsx"))

    dist_map = {}
    for img_id, grp in df_raters.groupby("#image"):
        vals = grp["Rating"].dropna().astype(int).values
        cnt = np.bincount(np.clip(vals, 1, 5) - 1, minlength=5).astype(np.float64)
        dist_map[int(img_id)] = (cnt / max(cnt.sum(), 1.0)).tolist()

    candidates = []
    removed_leak = 0
    for _, row in df_lbl.iterrows():
        img_no = int(row["#Image"])
        sc = float(row["Attractiveness label"])
        sd = float(row["Standard Deviation"])
        fpath = os.path.join(base, "resized_Aug", f"SCUT-FBP-{img_no}_resized", "0.jpg")
        if not os.path.exists(fpath):
            continue
        h = compute_dhash(fpath)
        # 检查与 SCUT-FBP5500 val/test 最小汉明距离
        if any(hamming_dist(h, h_vt) <= 8 for h_vt in scut5500_val_test_hashes):
            removed_leak += 1
            continue
        candidates.append((img_no, fpath, sc, sd))

    print(f"    SCUT-FBP-500 跨集相似图剔除数: {removed_leak}, 保留独立个体数: {len(candidates)}")
    df_c = pd.DataFrame(candidates, columns=["img_no", "fpath", "sc", "sd"])
    df_c["qbin"] = pd.qcut(df_c["sc"], 5, labels=False, duplicates="drop")
    tr_df, temp_df = train_test_split(df_c, test_size=0.30, random_state=42, stratify=df_c["qbin"])
    val_df, te_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["qbin"])
    sp_map = {int(r["img_no"]): "train" for _, r in tr_df.iterrows()}
    sp_map.update({int(r["img_no"]): "val" for _, r in val_df.iterrows()})
    sp_map.update({int(r["img_no"]): "test" for _, r in te_df.iterrows()})

    records = []
    for img_no, fpath, sc, sd in candidates:
        norm_sc = float(np.clip((sc - 1.0) / 4.0, 0.0, 1.0))
        norm_std = float(sd / 4.0)
        probs = dist_map.get(img_no, gaussian_soft_dist(norm_sc, norm_std, 5))
        records.append({
            "dataset": "scut_fbp500",
            "domain_id": 3,
            "sample_id": f"scut500_{img_no}",
            "image_path": fpath,
            "split": sp_map[img_no],
            "raw_score": sc,
            "scale_min": 1.0,
            "scale_max": 5.0,
            "norm_score": norm_sc,
            "raw_std": sd,
            "norm_std": norm_std,
            "dist_5bin": json.dumps([round(x, 6) for x in probs]),
            "binary_label": 1 if norm_sc >= 0.5 else 0,
            "has_continuous": 1,
            "gender": "female",
            "ethnicity": "asian",
        })
    return records


def build_celeba_subset(target_per_class=1000):
    """从 Hugging Face 公开仓库流式采样均衡的 CelebA-Attractiveness 子集作为第 5 数据源。"""
    print(">>> [5/5] 流式拉取 CelebA-Attractiveness 均衡公开子集 ...")
    celeb_dir = os.path.join(OUT_ROOT, "celeba_images")
    os.makedirs(celeb_dir, exist_ok=True)
    records = []
    try:
        from datasets import load_dataset
        ds = load_dataset("huggan/CelebA-faces-with-attributes", split="train", streaming=True)
        counts = {0: 0, 1: 0}
        idx = 0
        for item in ds:
            attr_val = item.get("Attractive")
            # huggan/CelebA 中属性通常为 0/1 或 -1/1
            b_lbl = 1 if attr_val in (1, True, "1") else 0
            if counts[b_lbl] >= target_per_class:
                if counts[0] >= target_per_class and counts[1] >= target_per_class:
                    break
                continue
            im = item["image"].convert("RGB")
            male_val = item.get("Male")
            gender = "male" if male_val in (1, True, "1") else "female"
            fname = f"celeba_{idx:05d}_b{b_lbl}.jpg"
            fpath = os.path.join(celeb_dir, fname)
            if not os.path.exists(fpath):
                im.save(fpath, quality=92)
            # 按序号确定性划分 80% train / 10% val / 10% test
            c_idx = counts[b_lbl]
            if c_idx < int(target_per_class * 0.8):
                sp = "train"
            elif c_idx < int(target_per_class * 0.9):
                sp = "val"
            else:
                sp = "test"

            counts[b_lbl] += 1
            idx += 1
            records.append({
                "dataset": "celeba_attr",
                "domain_id": 4,
                "sample_id": f"celeba_{idx:05d}",
                "image_path": fpath,
                "split": sp,
                "raw_score": float(b_lbl),
                "scale_min": 0.0,
                "scale_max": 1.0,
                "norm_score": -1.0,  # 标记无连续 MOS 分值，仅监督二元吸引力辅助头
                "raw_std": -1.0,
                "norm_std": -1.0,
                "dist_5bin": json.dumps([0.2, 0.2, 0.2, 0.2, 0.2]),
                "binary_label": b_lbl,
                "has_continuous": 0,
                "gender": gender,
                "ethnicity": "diverse",
            })
        print(f"    CelebA-Attractiveness 完成: {len(records)} 条 (正负样本: {counts})")
    except Exception as e:
        print(f"    CelebA 流式采样跳过或部分完成: {e}")
    return records


def verify_and_save(all_records):
    """校验所有图像可读性，保存统一 manifest 并输出统计摘要。"""
    print(">>> 校验全部图像可读性 ...")
    valid_records = []
    bad_cnt = 0
    for rec in all_records:
        try:
            with Image.open(rec["image_path"]) as im:
                w, h = im.size
                if w >= 16 and h >= 16:
                    valid_records.append(rec)
                else:
                    bad_cnt += 1
        except Exception:
            bad_cnt += 1

    df = pd.DataFrame(valid_records)
    manifest_csv = os.path.join(OUT_ROOT, "unified_manifest.csv")
    df.to_csv(manifest_csv, index=False)

    print(f"\n=== 统一多源颜值数据集构建完成 ===")
    print(f"总有效图像数: {len(df)} (剔除损坏图: {bad_cnt})")
    pivot = pd.crosstab(df["dataset"], df["split"], margins=True)
    print("\n各数据源 × 数据划分统计表:\n", pivot)

    cont_df = df[df["has_continuous"] == 1]
    stats = cont_df.groupby("dataset").agg(
        count=("raw_score", "count"),
        raw_min=("raw_score", "min"),
        raw_max=("raw_score", "max"),
        raw_mean=("raw_score", "mean"),
        raw_std=("raw_score", "std"),
        norm_mean=("norm_score", "mean"),
        norm_std=("norm_score", "std"),
    ).round(4)
    print("\n连续评分数据源分值分布统计:\n", stats)

    summary = {
        "total_images": int(len(df)),
        "continuous_mos_images": int(len(cont_df)),
        "binary_attr_images": int(len(df) - len(cont_df)),
        "split_table": pivot.to_dict(),
        "continuous_stats": stats.to_dict(orient="index"),
    }
    with open(os.path.join(OUT_ROOT, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    rec_scut5500 = build_scut5500()
    # 计算 SCUT-FBP5500 验证集与测试集的 dHash，供 SCUT-FBP-500 跨集防泄漏使用
    vt_hashes = [
        compute_dhash(r["image_path"])
        for r in rec_scut5500
        if r["split"] in ("val", "test")
    ]
    rec_mebeauty = build_mebeauty()
    rec_cfd3 = build_cfd3()
    rec_scut500 = build_scut500(vt_hashes)
    rec_celeba = build_celeba_subset(target_per_class=1000)

    all_recs = rec_scut5500 + rec_mebeauty + rec_cfd3 + rec_scut500 + rec_celeba
    verify_and_save(all_recs)
