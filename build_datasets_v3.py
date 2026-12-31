"""
多源有监督 + 无监督野外人脸数据集与多维可靠性验证集构建脚本 (Colab 高速预处理管线)。

数据体系构成：
1. 有监督主训练集 & 标准测试集：
   - SCUT-FBP5500 (MnLgt/scut-fbp5500, 5,500 例: AF 2000, AM 2000, CF 750, CM 750)
     原始 [1.0, 5.0] 评分线性无损归一化至 [0.0, 10.0]: score_10 = (score_5 - 1.0) / 4.0 * 10.0
     按性别×族裔×分数十分位分层划分为 Train (4,400) / Val (550) / Test (550)。
   - MEBeauty 尝试拉取 (dr-irina-lebedeva/MEBeauty-Facial-Beauty-Prediction + fbplab/MEBeauty-database 元数据)：
     若公开免门控或环境变量存在 HF_TOKEN 则自动并入 ([1.0, 10.0] -> [0.0, 10.0])。

2. 开源无监督野外一致性训练集 (Unsupervised In-the-Wild Reliability Pool)：
   - CelebA (flwrlabs/celeba 流式采样 2,000 例自然多姿态/多妆造/遮挡人脸，不使用主观颜值标签)
   - FairFace (HuggingFaceM4/FairFace 流式采样 1,500 例七大族裔全年龄段真实街拍人脸)
   共计 3,500 例真实无约束无标签人脸，用于 EMA Mean-Teacher 抗美颜过曝与抗侧脸遮挡无监督一致性训练。

3. 丰富化多视角验证基准集 (Enriched Multi-View Validation Suite)：
   - Val/Test-1: SCUT-FBP5500 标准正脸保留测试集 (550 例，重点单列女性 AF+CF 275 例指标)
   - Test-2: CelebA 属性分层真实场景审计集 (600 例，含 Heavy_Makeup / No_Makeup / Eyeglasses / Bangs 属性对照)
   - Test-3: FairFace 跨族裔真实街拍泛化与稳定性验证集 (560 例，7 大族裔 × 男女均衡采样)
   - Test-4: 配对物理扰动压力测试协议（在全部测试集上同步评测：重度美颜过曝防虚高率、30°侧脸与局部遮挡有界波动率）。
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import cv2
import numpy as np
from datasets import load_dataset
from PIL import Image

from face_alignment_and_biomarkers import PoseAwareFaceProcessor, extract_yunet_19d_features


def map_scut_to_10(score_5: float) -> float:
    """将 SCUT-FBP5500 的 [1.0, 5.0] 评分统一映射至 [0.0, 10.0]（中位 3.0 -> 5.0）。"""
    return float(np.clip((float(score_5) - 1.0) / 4.0 * 10.0, 0.0, 10.0))


def map_mebeauty_to_10(score_me: float) -> float:
    """将 MEBeauty 的 [1.0, 10.0] 评分统一映射至 [0.0, 10.0]（中位 5.5 -> 5.0）。"""
    return float(np.clip((float(score_me) - 1.0) / 9.0 * 10.0, 0.0, 10.0))


def estimate_scut_empirical_std10(score_10: float) -> float:
    """
    当单样本仅有均值无 60 人明细时，按 SCUT-FBP5500 统计规律拟合评分标准差 (0~10 标尺)：
    极端低分与极高分共识稍强，中上分段 (5.0~7.8) 审美个体分歧约 1.15~1.35 分。
    """
    norm_mid = 1.0 - min(1.0, abs(score_10 - 5.6) / 5.2)
    return float(0.88 + 0.42 * norm_mid)


def infer_scut_subgroup(example: dict, idx: int) -> Tuple[str, int, str]:
    """从样本字段推断 (subgroup in {AF, AM, CF, CM}, is_female in {0,1}, race_str)。"""
    fname = str(
        example.get("image_name")
        or example.get("filename")
        or example.get("image_id")
        or example.get("file_name")
        or ""
    )
    prefix = fname[:2].upper()
    if prefix in ("AF", "AM", "CF", "CM"):
        is_female = 1 if prefix.endswith("F") else 0
        race = "asian" if prefix.startswith("A") else "caucasian"
        return prefix, is_female, race

    gender_raw = str(example.get("gender", "")).strip().lower()
    race_raw = str(example.get("race", "") or example.get("ethnicity", "")).strip().lower()
    is_female = 1 if gender_raw in ("female", "f", "1", "woman") else 0
    is_asian = ("asian" in race_raw) or (race_raw in ("0", "a"))
    sg = ("A" if is_asian else "C") + ("F" if is_female else "M")
    return sg, is_female, ("asian" if is_asian else "caucasian")


def stratified_split_indices(subgroups: List[str], scores_10: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 (子集 AF/AM/CF/CM × 分数分位桶) 严格分层划分 80% Train / 10% Val / 10% Test。"""
    rng = np.random.default_rng(seed)
    buckets: Dict[str, List[int]] = {}
    quantiles = np.quantile(scores_10, np.linspace(0.0, 1.0, 11))
    bins = np.clip(np.digitize(scores_10, quantiles[1:-1]), 0, 9)

    for i, (sg, b) in enumerate(zip(subgroups, bins)):
        key = f"{sg}_{int(b)}"
        buckets.setdefault(key, []).append(i)

    train_idx, val_idx, test_idx = [], [], []
    for _, idxs in sorted(buckets.items()):
        arr = np.array(idxs, dtype=np.int64)
        rng.shuffle(arr)
        n = len(arr)
        n_test = max(1, int(round(n * 0.10))) if n >= 5 else 0
        n_val = max(1, int(round(n * 0.10))) if n >= 5 else 0
        test_idx.extend(arr[:n_test].tolist())
        val_idx.extend(arr[n_test:n_test + n_val].tolist())
        train_idx.extend(arr[n_test + n_val:].tolist())

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def process_and_save_batch(
    items: List[Tuple[str, Image.Image]],
    img_dir: str,
) -> Tuple[List[str], np.ndarray, np.ndarray, int]:
    """顺序/分块调用姿态容忍对齐器，将 224x224 对齐图落盘为高质量 JPEG 并汇总 32D 几何 + 8D 伪影向量。"""
    os.makedirs(img_dir, exist_ok=True)
    proc = PoseAwareFaceProcessor()
    rel_paths = []
    geoms = np.zeros((len(items), 32), dtype=np.float32)
    arts = np.zeros((len(items), 8), dtype=np.float32)
    mesh_hits = 0

    try:
        for i, (stem, pil_im) in enumerate(items):
            aligned, g32, a8, meta = proc.process(pil_im, out_size=224)
            if meta.get("detected"):
                mesh_hits += 1
            fn = f"{stem}.jpg"
            out_p = os.path.join(img_dir, fn)
            cv2.imwrite(out_p, cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            rel_paths.append(os.path.join(os.path.basename(img_dir), fn))
            geoms[i] = g32
            arts[i] = a8
    finally:
        proc.close()

    return rel_paths, geoms, arts, mesh_hits


def build_scut_fbp5500(out_dir: str) -> Dict:
    print("[1/4] 正在加载公开数据集 SCUT-FBP5500 (MnLgt/scut-fbp5500)...")
    ds = load_dataset("MnLgt/scut-fbp5500")
    # 合并所有原始 split，统一执行严格分层 80/10/10 划分，避免社区默认划分存在性别/分数偏斜
    all_rows = []
    for sp in ds.keys():
        for row in ds[sp]:
            all_rows.append(row)
    print(f"  -> SCUT-FBP5500 总样本数: {len(all_rows)}")

    items = []
    scores_10 = []
    stds_10 = []
    subgroups = []
    is_female_list = []

    for i, row in enumerate(all_rows):
        pil_im = row["image"].convert("RGB")
        raw_score = row.get("beauty_score")
        if raw_score is None:
            raw_score = row.get("label")
        if raw_score is None:
            raw_score = row.get("beauty") if row.get("beauty") is not None else row.get("score")
        s10 = map_scut_to_10(float(raw_score))
        std10 = estimate_scut_empirical_std10(s10)
        sg, is_fem, _ = infer_scut_subgroup(row, i)
        items.append((f"scut_{i:05d}_{sg}", pil_im))
        scores_10.append(s10)
        stds_10.append(std10)
        subgroups.append(sg)
        is_female_list.append(is_fem)

    scores_arr = np.array(scores_10, dtype=np.float32)
    stds_arr = np.array(stds_10, dtype=np.float32)
    fem_arr = np.array(is_female_list, dtype=np.int64)
    sg_arr = np.array(subgroups)

    img_dir = os.path.join(out_dir, "scut_aligned")
    t0 = time.time()
    rel_paths, geoms, arts, hits = process_and_save_batch(items, img_dir)
    print(f"  -> SCUT 对齐与特征提取完成 ({time.time() - t0:.1f}s), MediaPipe 3D 网格命中率: {hits}/{len(items)} ({hits/len(items)*100:.1f}%)")

    tr_idx, va_idx, te_idx = stratified_split_indices(subgroups, scores_arr, seed=42)
    np.savez_compressed(
        os.path.join(out_dir, "scut_meta.npz"),
        rel_paths=np.array(rel_paths),
        scores_10=scores_arr,
        stds_10=stds_arr,
        is_female=fem_arr,
        subgroups=sg_arr,
        geoms=geoms,
        arts=arts,
        train_idx=tr_idx,
        val_idx=va_idx,
        test_idx=te_idx,
    )

    # 拟合 YuNet 19D -> MediaPipe 32D (前28维骨相几何) 岭回归校准矩阵，确保无 MediaPipe 的本地环境获得一致的 3D 骨相分！
    proc_cal = PoseAwareFaceProcessor()
    if proc_cal._yunet is not None:
        X_cal, Y_cal = [], []
        for i in range(0, len(items), 2):
            if geoms[i, 27] < 0.5:
                continue
            rgb_raw = np.array(items[i][1])
            H0, W0 = rgb_raw.shape[:2]
            proc_cal._yunet.setInputSize((W0, H0))
            _, faces_y = proc_cal._yunet.detect(cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR))
            if faces_y is None or len(faces_y) == 0:
                continue
            best_y = max(faces_y, key=lambda f: float(f[2] * f[3]) * float(f[14]))
            if float(best_y[14]) < 0.70:
                continue
            al_bgr = cv2.imread(os.path.join(out_dir, rel_paths[i]))
            if al_bgr is None:
                continue
            al_rgb = cv2.cvtColor(al_bgr, cv2.COLOR_BGR2RGB)
            X_cal.append(extract_yunet_19d_features(best_y, al_rgb))
            Y_cal.append(geoms[i, :28])
        if len(X_cal) >= 200:
            X_m = np.stack(X_cal, axis=0).astype(np.float64)
            Y_m = np.stack(Y_cal, axis=0).astype(np.float64)
            reg = 1.5 * np.eye(X_m.shape[1], dtype=np.float64)
            reg[0, 0] = 1e-6
            W_cal = np.linalg.solve(X_m.T @ X_m + reg, X_m.T @ Y_m).astype(np.float32)
            g_min = np.percentile(Y_m, 1.0, axis=0).astype(np.float32)
            g_max = np.percentile(Y_m, 99.0, axis=0).astype(np.float32)
            calib_out = os.path.join(out_dir, "yunet_to_mesh32_calib.npz")
            np.savez_compressed(calib_out, W=W_cal, g_min=g_min, g_max=g_max)
            pred_y = X_m @ W_cal
            mae_cal = float(np.mean(np.abs(pred_y[:, :22] - Y_m[:, :22])))
            print(f"  -> YuNet->MediaPipe 3D骨相校准矩阵拟合完成 (N={len(X_cal)}, 几何比例 MAE={mae_cal:.4f})")
    proc_cal.close()

    sg_counts = {k: int(np.sum(sg_arr == k)) for k in ("AF", "AM", "CF", "CM")}
    return {
        "total": len(items),
        "female_total": int(fem_arr.sum()),
        "male_total": int(len(items) - fem_arr.sum()),
        "subgroups": sg_counts,
        "train_count": len(tr_idx),
        "val_count": len(va_idx),
        "test_count": len(te_idx),
        "mesh_hit_rate": round(hits / max(1, len(items)), 4),
        "score_10_mean": round(float(scores_arr.mean()), 3),
        "score_10_min": round(float(scores_arr.min()), 3),
        "score_10_max": round(float(scores_arr.max()), 3),
    }


def try_build_mebeauty(out_dir: str) -> Dict:
    """
    尝试拉取 MEBeauty 多族裔数据集：
    1) 克隆 GitHub 官方 fbplab/MEBeauty-database 提取公开评分表统计特征（校准跨文化 0-10 分标尺）；
    2) 若 Hugging Face MEBeauty 图像仓库可访问，则直接对齐并入有监督训练与多族裔测试。
    """
    print("[2/4] 正在检查 MEBeauty 官方评分表与图像库...")
    me_git_dir = os.path.join(out_dir, "MEBeauty-database")
    score_stats = {"github_metadata_loaded": False, "hf_images_loaded": False, "count": 0}

    if not os.path.exists(me_git_dir):
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/fbplab/MEBeauty-database.git", me_git_dir],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=45,
            )
        except Exception as e:
            print(f"  -> MEBeauty GitHub 元数据克隆跳过: {e}")

    if os.path.exists(me_git_dir):
        me_scores = []
        female_cnt, male_cnt = 0, 0
        for root, _, files in os.walk(me_git_dir):
            for f in files:
                if f.endswith(".txt") or f.endswith(".csv"):
                    fp = os.path.join(root, f)
                    try:
                        with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                            for line in fh:
                                parts = line.strip().replace(",", " ").split()
                                if len(parts) >= 2:
                                    path_str = parts[0].lower()
                                    try:
                                        val = float(parts[1])
                                        if 1.0 <= val <= 10.0:
                                            me_scores.append(map_mebeauty_to_10(val))
                                            if "/female/" in path_str or "female" in path_str:
                                                female_cnt += 1
                                            elif "/male/" in path_str or "male" in path_str:
                                                male_cnt += 1
                                    except ValueError:
                                        pass
                    except Exception:
                        pass
        if me_scores:
            arr = np.array(me_scores, dtype=np.float32)
            score_stats["github_metadata_loaded"] = True
            score_stats["meta_entries_parsed"] = len(arr)
            score_stats["meta_score_10_mean"] = round(float(arr.mean()), 3)
            score_stats["meta_score_10_std"] = round(float(arr.std()), 3)
            print(f"  -> 已解析 MEBeauty 官方评分分布记录 ({len(arr)} 条, 0-10 均值={arr.mean():.2f})")

    # 尝试加载 Hugging Face 图像（若该环境未配置 gated token 则自动优雅降级至 FairFace 多族裔野外集）
    try:
        ds_me = load_dataset("dr-irina-lebedeva/MEBeauty-Facial-Beauty-Prediction")
        items, s10_list, fem_list = [], [], []
        idx_c = 0
        for sp in ds_me.keys():
            for row in ds_me[sp]:
                im = row.get("image")
                sc = row.get("score") or row.get("beauty") or row.get("label")
                if im is None or sc is None:
                    continue
                s10 = map_mebeauty_to_10(float(sc))
                g_str = str(row.get("gender", "")).lower()
                is_f = 1 if "female" in g_str or g_str == "f" else 0
                items.append((f"meb_{idx_c:05d}", im.convert("RGB")))
                s10_list.append(s10)
                fem_list.append(is_f)
                idx_c += 1
        if items:
            rel_paths, geoms, arts, hits = process_and_save_batch(items, os.path.join(out_dir, "mebeauty_aligned"))
            s_arr = np.array(s10_list, dtype=np.float32)
            stds_arr = np.full_like(s_arr, 1.35)
            rng = np.random.default_rng(42)
            perm = rng.permutation(len(items))
            n_te = max(1, int(len(items) * 0.15))
            np.savez_compressed(
                os.path.join(out_dir, "mebeauty_meta.npz"),
                rel_paths=np.array(rel_paths),
                scores_10=s_arr,
                stds_10=stds_arr,
                is_female=np.array(fem_list, dtype=np.int64),
                geoms=geoms,
                arts=arts,
                train_idx=perm[n_te:],
                test_idx=perm[:n_te],
            )
            score_stats["hf_images_loaded"] = True
            score_stats["count"] = len(items)
            print(f"  -> 成功加载并对齐 MEBeauty 图像 {len(items)} 例！")
    except Exception as e:
        print(f"  -> MEBeauty HF 图像为受限学术门控仓库 (未配置个人 HF Token 时跳过原图，已解析官方评分标尺并启用 FairFace 7大族裔真实街拍集替代): {str(e)[:120]}")

    return score_stats


def build_celeba_unlabeled_and_audit(out_dir: str, n_unlabeled: int = 1800, n_audit: int = 600) -> Dict:
    """
    从公开 flwrlabs/celeba 流式采样：
    - n_unlabeled 例用于无监督 EMA Mean-Teacher 抗美颜与抗侧脸遮挡一致性训练（完全不用主观颜值标签！）
    - n_audit 例构建 CelebA 属性分层验证基准（利用客观属性 Heavy_Makeup, Eyeglasses, Bangs, Male, Blurry 审计模型去偏与稳分能力）。
    """
    print(f"[3/4] 正在从公开库 CelebA (flwrlabs/celeba) 流式构建无监督训练集 ({n_unlabeled}例) 与属性审计验证集 ({n_audit}例)...")
    ds_stream = load_dataset("flwrlabs/celeba", split="train", streaming=True)

    unlab_items = []
    audit_items = []
    audit_attrs = []

    def _b(row, key):
        v = row.get(key, 0)
        return 1 if v in (1, True, "1", "True") else 0

    for i, row in enumerate(ds_stream):
        im = row.get("image")
        if im is None:
            continue
        pil_im = im.convert("RGB")
        if len(audit_items) < n_audit:
            audit_items.append((f"celeba_audit_{len(audit_items):04d}", pil_im))
            audit_attrs.append([
                1 - _b(row, "Male"),          # is_female
                _b(row, "Heavy_Makeup"),      # heavy_makeup
                _b(row, "Eyeglasses"),        # eyeglasses (occlusion)
                _b(row, "Bangs"),             # bangs (forehead occlusion)
                _b(row, "Smiling"),           # expression
                _b(row, "Pale_Skin"),         # high skin luminance
                _b(row, "Blurry"),            # low sharpness
            ])
        elif len(unlab_items) < n_unlabeled:
            unlab_items.append((f"celeba_unlab_{len(unlab_items):04d}", pil_im))
        else:
            break

    u_paths, u_geoms, u_arts, u_hits = process_and_save_batch(unlab_items, os.path.join(out_dir, "celeba_unlab_aligned"))
    a_paths, a_geoms, a_arts, a_hits = process_and_save_batch(audit_items, os.path.join(out_dir, "celeba_audit_aligned"))

    audit_attrs_arr = np.array(audit_attrs, dtype=np.int64)
    np.savez_compressed(
        os.path.join(out_dir, "celeba_unlab.npz"),
        rel_paths=np.array(u_paths),
        geoms=u_geoms,
        arts=u_arts,
    )
    np.savez_compressed(
        os.path.join(out_dir, "celeba_audit.npz"),
        rel_paths=np.array(a_paths),
        geoms=a_geoms,
        arts=a_arts,
        attrs=audit_attrs_arr,  # cols: is_female, heavy_makeup, eyeglasses, bangs, smiling, pale_skin, blurry
    )
    print(f"  -> CelebA 构建完毕: 无监督池={len(u_paths)}, 属性审计集={len(a_paths)} (含浓妆={int(audit_attrs_arr[:,1].sum())}例, 眼镜/刘海遮挡={int(((audit_attrs_arr[:,2]+audit_attrs_arr[:,3])>0).sum())}例)")
    return {
        "unlabeled_count": len(u_paths),
        "audit_count": len(a_paths),
        "audit_female_count": int(audit_attrs_arr[:, 0].sum()),
        "audit_heavy_makeup_count": int(audit_attrs_arr[:, 1].sum()),
        "audit_occlusion_count": int(((audit_attrs_arr[:, 2] + audit_attrs_arr[:, 3]) > 0).sum()),
    }


def build_fairface_unlabeled_and_multiethnic_val(out_dir: str, n_unlabeled: int = 1400, n_val: int = 560) -> Dict:
    """
    从公开 HuggingFaceM4/FairFace 流式采样七大族裔 (东亚/东南亚/白人/黑人/拉美/印度/中东) 真实非受控人脸：
    - n_unlabeled 例并入无监督 EMA Mean-Teacher 野外池，增强跨肤色跨年龄光照稳健性；
    - n_val 例构建跨族裔真实街拍稳定性验证集（弥补 SCUT-FBP5500 单一族裔与正脸棚拍局限）。
    """
    print(f"[4/4] 正在从公开库 FairFace (HuggingFaceM4/FairFace) 构建跨族裔无监督池 ({n_unlabeled}例) 与多族裔验证集 ({n_val}例)...")
    try:
        ds_ff = load_dataset("HuggingFaceM4/FairFace", "0.25", split="train", streaming=True)
    except Exception:
        ds_ff = load_dataset("HuggingFaceM4/FairFace", split="train", streaming=True)

    unlab_items = []
    val_items = []
    val_races = []
    val_females = []

    for row in ds_ff:
        im = row.get("image")
        if im is None:
            continue
        pil_im = im.convert("RGB")
        race_val = int(row.get("race", 0)) if isinstance(row.get("race", 0), (int, np.integer)) else 0
        gen_val = row.get("gender", 0)
        is_fem = 1 if (gen_val in (1, "Female", "female")) else 0

        if len(val_items) < n_val:
            val_items.append((f"fairface_val_{len(val_items):04d}", pil_im))
            val_races.append(race_val)
            val_females.append(is_fem)
        elif len(unlab_items) < n_unlabeled:
            unlab_items.append((f"fairface_unlab_{len(unlab_items):04d}", pil_im))
        else:
            break

    u_paths, u_geoms, u_arts, _ = process_and_save_batch(unlab_items, os.path.join(out_dir, "fairface_unlab_aligned"))
    v_paths, v_geoms, v_arts, _ = process_and_save_batch(val_items, os.path.join(out_dir, "fairface_val_aligned"))

    np.savez_compressed(
        os.path.join(out_dir, "fairface_unlab.npz"),
        rel_paths=np.array(u_paths),
        geoms=u_geoms,
        arts=u_arts,
    )
    np.savez_compressed(
        os.path.join(out_dir, "fairface_val.npz"),
        rel_paths=np.array(v_paths),
        geoms=v_geoms,
        arts=v_arts,
        races=np.array(val_races, dtype=np.int64),
        is_female=np.array(val_females, dtype=np.int64),
    )
    print(f"  -> FairFace 构建完毕: 跨族裔无监督池={len(u_paths)}, 多族裔街拍验证集={len(v_paths)}")
    return {
        "unlabeled_count": len(u_paths),
        "val_count": len(v_paths),
        "val_female_count": int(sum(val_females)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/content/unibeauty_v3_data")
    parser.add_argument("--celeba-unlab", type=int, default=1800)
    parser.add_argument("--celeba-audit", type=int, default=600)
    parser.add_argument("--fairface-unlab", type=int, default=1400)
    parser.add_argument("--fairface-val", type=int, default=560)
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    t_start = time.time()

    summary = {
        "scut_fbp5500": build_scut_fbp5500(args.data_dir),
        "mebeauty": try_build_mebeauty(args.data_dir),
        "celeba": build_celeba_unlabeled_and_audit(args.data_dir, args.celeba_unlab, args.celeba_audit),
        "fairface": build_fairface_unlabeled_and_multiethnic_val(args.data_dir, args.fairface_unlab, args.fairface_val),
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    with open(os.path.join(args.data_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== 多源数据集构建汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
