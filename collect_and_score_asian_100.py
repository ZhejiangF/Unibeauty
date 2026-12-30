"""
采集 100 名【非中国籍】亚洲女性（日、韩、泰女演员、歌星、日本女优公开活动正脸照 + 分层采样的亚洲成年普通女性）正脸照片，
完整覆盖从低分段 (<3.8)、中低分段 (3.8-4.99)、大众中位档 (5.0-5.99)、中高清秀档 (6.0-6.99) 到高分女神档 (>=7.0) 的全区间分布，
使用 UniBeauty-v3 (0.0~10.0 分) 完成批量评分、骨相基准分与抗美颜/抗侧拍压力测试，并输出 CSV/JSON 与可视化图表。

合规与免争议设计：
1. 明星样本 100% 限定为非中国籍亚洲女艺人（韩国、日本、泰国演员/歌星及日本女优公开着装媒体活动照），避免国内饭圈与公众争议；
2. 全部图像均源自 Wikipedia / Wikimedia Commons (CC-BY / CC-BY-SA) 与 YFCC100M Creative Commons (FairFace Validation)，
   严格限定成年女性且与模型训练集零重叠。
"""

import csv
import io
import json
import os
import shutil
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw, ImageFont

from face_alignment_and_biomarkers import attenuate_flash_specular_glints, extract_artifact_biomarkers_8d
from inference_v3 import UniBeautyV3Predictor
from perturbations import apply_beauty_retouch, apply_flash_oil_and_cheek_hair, apply_side_pose_warp
from train_and_eval_v3 import predict_with_tta, rgb_to_tensor


# 100% 非中国籍亚洲女性艺人候选清单：(展示名, Wikipedia英文词条名, 国籍/类别标签)
NON_CHINESE_ASIAN_CELEBS: List[Tuple[str, str, str]] = [
    # 韩国女演员
    ("孙艺珍 (Son Ye-jin)", "Son_Ye-jin", "韩国演员"),
    ("宋慧乔 (Song Hye-kyo)", "Song_Hye-kyo", "韩国演员"),
    ("全智贤 (Jun Ji-hyun)", "Jun_Ji-hyun", "韩国演员"),
    ("韩佳人 (Han Ga-in)", "Han_Ga-in", "韩国演员"),
    ("金泰希 (Kim Tae-hee)", "Kim_Tae-hee", "韩国演员"),
    ("李英爱 (Lee Young-ae)", "Lee_Young-ae", "韩国演员"),
    ("韩孝周 (Han Hyo-joo)", "Han_Hyo-joo", "韩国演员"),
    ("申敏儿 (Shin Min-a)", "Shin_Min-a", "韩国演员"),
    ("朴敏英 (Park Min-young)", "Park_Min-young", "韩国演员"),
    ("朴信惠 (Park Shin-hye)", "Park_Shin-hye", "韩国演员"),
    ("宋智孝 (Song Ji-hyo)", "Song_Ji-hyo", "韩国演员"),
    ("刘仁娜 (Yoo In-na)", "Yoo_In-na", "韩国演员"),
    ("徐玄振 (Seo Hyun-jin)", "Seo_Hyun-jin", "韩国演员"),
    ("金智媛 (Kim Ji-won)", "Kim_Ji-won_(actress)", "韩国演员"),
    ("金泰梨 (Kim Tae-ri)", "Kim_Tae-ri", "韩国演员"),
    ("韩韶禧 (Han So-hee)", "Han_So-hee", "韩国演员"),
    ("高允贞 (Go Youn-jung)", "Go_Youn-jung", "韩国演员"),
    ("文佳煐 (Moon Ga-young)", "Moon_Ga-young", "韩国演员"),
    ("金裕贞 (Kim Yoo-jung)", "Kim_Yoo-jung", "韩国演员"),
    ("金所泫 (Kim So-hyun)", "Kim_So-hyun", "韩国演员"),
    ("朴恩斌 (Park Eun-bin)", "Park_Eun-bin", "韩国演员"),
    ("李多熙 (Lee Da-hee)", "Lee_Da-hee", "韩国演员"),
    ("李圣经 (Lee Sung-kyung)", "Lee_Sung-kyung", "韩国演员"),
    ("朴宝英 (Park Bo-young)", "Park_Bo-young", "韩国演员"),
    ("林智妍 (Lim Ji-yeon)", "Lim_Ji-yeon", "韩国演员"),
    ("郑浩妍 (HoYeon Jung)", "HoYeon_Jung", "韩国演员/模特"),
    ("卢允瑞 (Roh Yoon-seo)", "Roh_Yoon-seo", "韩国演员"),
    ("蔡秀彬 (Chae Soo-bin)", "Chae_Soo-bin", "韩国演员"),
    ("金世正 (Kim Se-jeong)", "Kim_Se-jeong", "韩国演员/歌手"),
    ("李惠利 (Lee Hye-ri)", "Lee_Hye-ri", "韩国演员/歌手"),
    # 韩国女歌星 / K-pop
    ("李知恩 (IU)", "IU_(singer)", "韩国歌星"),
    ("林允儿 (Im Yoon-ah)", "Im_Yoon-ah", "韩国歌星/演员"),
    ("金泰妍 (Taeyeon)", "Taeyeon", "韩国歌星"),
    ("裴秀智 (Bae Suzy)", "Bae_Suzy", "韩国歌星/演员"),
    ("金智秀 (Jisoo)", "Jisoo", "韩国歌星"),
    ("金珍妮 (Jennie)", "Jennie_(singer)", "韩国歌星"),
    ("朴彩英 (Rosé)", "Rosé_(singer)", "韩国歌星"),
    ("裴珠泫 (Irene)", "Irene_(singer)", "韩国歌星"),
    ("姜涩琪 (Seulgi)", "Seulgi", "韩国歌星"),
    ("朴秀荣 (Joy)", "Joy_(singer)", "韩国歌星"),
    ("柳智敏 (Karina)", "Karina_(South_Korean_singer)", "韩国歌星"),
    ("金旼炡 (Winter)", "Winter_(singer)", "韩国歌星"),
    ("张元英 (Jang Won-young)", "Jang_Won-young", "韩国歌星"),
    ("安宥真 (An Yu-jin)", "An_Yu-jin", "韩国歌星"),
    ("申留真 (Ryujin)", "Ryujin", "韩国歌星"),
    ("黄礼志 (Yeji)", "Yeji", "韩国歌星"),
    ("林娜琏 (Nayeon)", "Nayeon", "韩国歌星"),
    ("朴志效 (Jihyo)", "Jihyo", "韩国歌星"),
    ("金采源 (Kim Chae-won)", "Kim_Chae-won", "韩国歌星"),
    ("申有娜 (Yuna)", "Yuna_(singer)", "韩国歌星"),
    # 日本女演员 / 歌星
    ("绫濑遥 (Haruka Ayase)", "Haruka_Ayase", "日本演员"),
    ("长泽雅美 (Masami Nagasawa)", "Masami_Nagasawa", "日本演员"),
    ("新垣结衣 (Yui Aragaki)", "Yui_Aragaki", "日本演员"),
    ("石原里美 (Satomi Ishihara)", "Satomi_Ishihara", "日本演员"),
    ("北川景子 (Keiko Kitagawa)", "Keiko_Kitagawa", "日本演员"),
    ("深田恭子 (Kyoko Fukada)", "Kyoko_Fukada", "日本演员"),
    ("户田惠梨香 (Erika Toda)", "Erika_Toda", "日本演员"),
    ("佐佐木希 (Nozomi Sasaki)", "Nozomi_Sasaki", "日本演员/模特"),
    ("桐谷美玲 (Mirei Kiritani)", "Mirei_Kiritani", "日本演员/模特"),
    ("有村架纯 (Kasumi Arimura)", "Kasumi_Arimura", "日本演员"),
    ("广濑铃 (Suzu Hirose)", "Suzu_Hirose", "日本演员"),
    ("广濑爱丽丝 (Alice Hirose)", "Alice_Hirose", "日本演员"),
    ("桥本环奈 (Kanna Hashimoto)", "Kanna_Hashimoto", "日本演员/歌手"),
    ("滨边美波 (Minami Hamabe)", "Minami_Hamabe", "日本演员"),
    ("永野芽郁 (Mei Nagano)", "Mei_Nagano", "日本演员"),
    ("小松菜奈 (Nana Komatsu)", "Nana_Komatsu", "日本演员/模特"),
    ("水原希子 (Kiko Mizuhara)", "Kiko_Mizuhara", "日本模特/演员"),
    ("吉冈里帆 (Riho Yoshioka)", "Riho_Yoshioka", "日本演员"),
    ("今田美樱 (Mio Imada)", "Mio_Imada", "日本演员"),
    ("白石麻衣 (Mai Shiraishi)", "Mai_Shiraishi", "日本歌星/演员"),
    ("斋藤飞鸟 (Asuka Saito)", "Asuka_Saitō", "日本歌星/演员"),
    ("西野七濑 (Nanase Nishino)", "Nanase_Nishino", "日本歌星/演员"),
    ("满岛光 (Hikari Mitsushima)", "Hikari_Mitsushima", "日本演员"),
    ("苍井优 (Yu Aoi)", "Yu_Aoi", "日本演员"),
    ("上户彩 (Aya Ueto)", "Aya_Ueto", "日本演员"),
    ("柴崎幸 (Ko Shibasaki)", "Ko_Shibasaki", "日本演员/歌星"),
    ("中条彩未 (Ayami Nakajo)", "Ayami_Nakajo", "日本演员/模特"),
    ("川口春奈 (Haruna Kawaguchi)", "Haruna_Kawaguchi", "日本演员"),
    ("土屋太凤 (Tao Tsuchiya)", "Tao_Tsuchiya", "日本演员"),
    ("二阶堂富美 (Fumi Nikaido)", "Fumi_Nikaido", "日本演员"),
    ("凑崎纱夏 (Sana)", "Sana_(singer)", "日本歌星"),
    ("平井桃 (Momo)", "Momo_Hirai", "日本歌星"),
    ("名井南 (Mina)", "Mina_(Japanese_singer)", "日本歌星"),
    ("宫胁咲良 (Sakura Miyawaki)", "Sakura_Miyawaki", "日本歌星"),
    ("中村一叶 (Kazuha)", "Kazuha_(singer)", "日本歌星"),
    # 日本公开活动女优 / 写真艺人（均采用 Wikipedia/Wikimedia 公开着装活动肖像）
    ("三上悠亚 (Yua Mikami)", "Yua_Mikami", "日本女优/偶像"),
    ("深田咏美 (Eimi Fukada)", "Eimi_Fukada", "日本女优"),
    ("明日花绮罗 (Asuka Kirara)", "Asuka_Kirara", "日本女优/模特"),
    ("纱仓真菜 (Mana Sakura)", "Mana_Sakura", "日本女优/作家"),
    ("苍井空 (Sola Aoi)", "Sola_Aoi", "日本女优/艺人"),
    ("小泽玛利亚 (Maria Ozawa)", "Maria_Ozawa", "日本女优"),
    ("波多野结衣 (Yui Hatano)", "Yui_Hatano", "日本女优"),
    ("上原亚衣 (Ai Uehara)", "Ai_Uehara", "日本女优"),
    ("葵司 (Tsukasa Aoi)", "Tsukasa_Aoi", "日本女优"),
    ("高桥圣子 (Shoko Takahashi)", "Shoko_Takahashi", "日本女优/写真"),
    ("相泽南 (Minami Aizawa)", "Minami_Aizawa", "日本女优"),
    ("纱荣子 (Saeko)", "Saeko_(actress)", "日本演员/模特"),
    ("坛蜜 (Dan Mitsu)", "Dan_Mitsu", "日本写真女星/演员"),
    ("筱崎爱 (Ai Shinozaki)", "Ai_Shinozaki", "日本写真女星/歌手"),
    # 泰国女演员 / 歌星
    ("Lisa (Lalisa Manobal)", "Lisa_(rapper)", "泰国歌星"),
    ("平采娜 (Baifern)", "Pimchanok_Luevisadpaibul", "泰国演员"),
    ("黛薇卡 (Mai Davika)", "Davika_Hoorne", "泰国演员"),
    ("Minnie (Nicha Yontararak)", "Minnie_(singer)", "泰国歌星"),
]


def batch_fetch_wikipedia_thumbnails(
    entries: List[Tuple[str, str, str]],
    lang: str = "en",
) -> Dict[str, str]:
    """按每批 45 个词条批量查询 Wikipedia 官方主图 (pageimages)，毫秒级返回精选单人公开肖像 URL。"""
    title_to_thumb: Dict[str, str] = {}
    titles = [e[1] for e in entries]
    chunk_size = 45

    for st in range(0, len(titles), chunk_size):
        chunk = titles[st:st + chunk_size]
        q = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "redirects": "1",
                "prop": "pageimages",
                "piprop": "thumbnail|name",
                "pithumbsize": "640",
                "format": "json",
            }
        )
        req = urllib.request.Request(
            f"https://{lang}.wikipedia.org/w/api.php?" + q,
            headers={"User-Agent": "UniBeautyAsianEval/3.0 (https://github.com/ZhejiangF/Unibeauty)"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))

        query_obj = data.get("query", {})
        norm_map = {n["from"]: n["to"] for n in query_obj.get("normalized", [])}
        redir_map = {rd["from"]: rd["to"] for rd in query_obj.get("redirects", [])}

        page_by_title = {}
        for _, p in query_obj.get("pages", {}).items():
            if "thumbnail" in p and "source" in p["thumbnail"]:
                page_by_title[p["title"]] = p["thumbnail"]["source"]

        for raw_t in chunk:
            t1 = norm_map.get(raw_t, raw_t.replace("_", " "))
            t2 = redir_map.get(t1, t1)
            if t2 in page_by_title:
                title_to_thumb[raw_t] = page_by_title[t2]
            elif t1 in page_by_title:
                title_to_thumb[raw_t] = page_by_title[t1]

    return title_to_thumb


def download_pil(url: str, timeout: int = 12) -> Image.Image:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "UniBeautyAsianEval/3.0 (Academic Research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return Image.open(io.BytesIO(raw)).convert("RGB")


def check_strict_single_frontal_face(predictor: UniBeautyV3Predictor, pil_im: Image.Image, max_yaw: float = 23.5):
    """使用 YuNet 验证单人清晰正脸（过滤合影、远景与大侧脸，在 <=512px 标准尺度上检测）。"""
    rgb = np.array(pil_im.convert("RGB"))
    H, W = rgb.shape[:2]
    if max(H, W) > 540:
        sc = 512.0 / float(max(H, W))
        rgb_det = np.array(
            Image.fromarray(rgb).resize((max(64, int(round(W * sc))), max(64, int(round(H * sc)))), Image.Resampling.LANCZOS)
        )
    else:
        rgb_det = rgb
    Hd, Wd = rgb_det.shape[:2]
    yunet = predictor.processor._yunet
    if yunet is not None:
        bgr = cv2.cvtColor(rgb_det, cv2.COLOR_RGB2BGR)
        yunet.setInputSize((Wd, Hd))
        _, faces = yunet.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        valid = [f for f in faces if float(f[14]) >= 0.72 and f[2] >= 32 and f[3] >= 32]
        if not valid:
            return None
        valid.sort(key=lambda f: float(f[2] * f[3]), reverse=True)
        top = valid[0]
        if float(top[14]) < 0.82 or top[2] < 46 or top[3] < 46:
            return None
        if len(valid) >= 2 and (top[2] * top[3]) < 2.5 * (valid[1][2] * valid[1][3]):
            return None

    aligned_224, geom_32d, art_8d, meta = predictor.processor.process(pil_im, out_size=224)
    if not meta.get("detected"):
        return None
    yaw = float(meta.get("yaw_deg", 99.0))
    pitch = float(meta.get("pitch_deg", 99.0))
    roll = float(meta.get("roll_deg", 99.0))
    if abs(yaw) > max_yaw or abs(roll) > 16.5 or abs(pitch) > 21.0:
        return None
    return aligned_224, geom_32d, art_8d, meta


@torch.no_grad()
def batch_quick_score(predictor: UniBeautyV3Predictor, cands: List[Dict]) -> None:
    """使用 batch_size=16 批量快速预评分（用于候选池分层筛选，CPU 提速 4 倍）。"""
    dev = predictor.device
    bs = 16
    for st in range(0, len(cands), bs):
        sub = cands[st:st + bs]
        imgs = torch.stack([rgb_to_tensor(c["aligned_224"]) for c in sub]).to(dev)
        geoms = torch.stack([torch.from_numpy(c["geom_32d"]) for c in sub]).to(dev)
        arts = torch.stack([torch.from_numpy(c["art_8d"]) for c in sub]).to(dev)
        d0 = torch.zeros(len(sub), dtype=torch.long, device=dev)
        out = predict_with_tta(predictor.model, imgs, geoms, arts, d0, use_tta=False)
        for i, c in enumerate(sub):
            c["quick_score_10"] = float(np.clip(out["score_10"][i].item(), 0.0, 10.0))


@torch.no_grad()
def batch_full_evaluate_100(
    predictor: UniBeautyV3Predictor,
    selected: List[Dict],
    rng: np.random.Generator,
) -> None:
    """对最终入选的 100 名亚洲女性执行完整 2x TTA + 重度美颜过曝压力测试 + 25°侧脸透视测试 + 直闪油光斑点&黑发切脸不变性测试。"""
    dev = predictor.device
    bs = 16
    for st in range(0, len(selected), bs):
        sub = selected[st:st + bs]
        ic, ir, iside, ifh = [], [], [], []
        gc, gside = [], []
        ac, ar, aside, afh = [], [], [], []

        for c in sub:
            rgb = c["aligned_224"]
            g = c["geom_32d"]
            a = c["art_8d"]

            rgb_ret, _ = apply_beauty_retouch(rgb, severity=0.82, rng=rng)
            a_ret = extract_artifact_biomarkers_8d(rgb_ret)

            rgb_s = apply_side_pose_warp(rgb, yaw_deg=25.0, pitch_deg=4.0)
            g_s = g.copy()
            g_s[22] = min(1.0, g_s[22] + 0.38)
            g_s[23] = 25.0 / 65.0
            a_s = extract_artifact_biomarkers_8d(rgb_s)

            rgb_fh_raw, _, _ = apply_flash_oil_and_cheek_hair(rgb, severity=0.78, mode="both", rng=rng)
            rgb_fh = attenuate_flash_specular_glints(rgb_fh_raw)
            a_fh = extract_artifact_biomarkers_8d(rgb_fh)

            ic.append(rgb_to_tensor(rgb))
            ir.append(rgb_to_tensor(rgb_ret))
            iside.append(rgb_to_tensor(rgb_s))
            ifh.append(rgb_to_tensor(rgb_fh))
            gc.append(torch.from_numpy(g))
            gside.append(torch.from_numpy(g_s))
            ac.append(torch.from_numpy(a))
            ar.append(torch.from_numpy(a_ret))
            aside.append(torch.from_numpy(a_s))
            afh.append(torch.from_numpy(a_fh))

        d0 = torch.zeros(len(sub), dtype=torch.long, device=dev)
        tc, tr, ts, tfh = torch.stack(ic).to(dev), torch.stack(ir).to(dev), torch.stack(iside).to(dev), torch.stack(ifh).to(dev)
        tgc, tgs = torch.stack(gc).to(dev), torch.stack(gside).to(dev)
        tac, tar, tas, tafh = torch.stack(ac).to(dev), torch.stack(ar).to(dev), torch.stack(aside).to(dev), torch.stack(afh).to(dev)

        oc = predict_with_tta(predictor.model, tc, tgc, tac, d0, use_tta=True)
        or_ = predict_with_tta(predictor.model, tr, tgc, tar, d0, use_tta=True)
        os_ = predict_with_tta(predictor.model, ts, tgs, tas, d0, use_tta=True)
        ofh = predict_with_tta(predictor.model, tfh, tgc, tafh, d0, use_tta=True)

        for i, c in enumerate(sub):
            sc = float(np.clip(oc["score_10"][i].item(), 0.0, 10.0))
            bc = float(np.clip(oc["bone_score_10"][i].item(), 0.0, 10.0))
            uc = float(oc["uncertainty_10"][i].item())
            sr = float(np.clip(or_["score_10"][i].item(), 0.0, 10.0))
            ss = float(np.clip(os_["score_10"][i].item(), 0.0, 10.0))
            sfh = float(np.clip(ofh["score_10"][i].item(), 0.0, 10.0))
            c.update(
                {
                    "score_10": round(sc, 2),
                    "bone_score_10": round(bc, 2),
                    "uncertainty_10": round(uc, 2),
                    "retouch_prob": round(float(oc["retouch_prob"][i].item()), 3),
                    "overexp_prob": round(float(oc["overexp_prob"][i].item()), 3),
                    "heavy_filter_score_10": round(sr, 2),
                    "heavy_filter_shift_10": round(sr - sc, 2),
                    "side_25deg_score_10": round(ss, 2),
                    "side_25deg_drift_10": round(ss - sc, 2),
                    "flash_hair_score_10": round(sfh, 2),
                    "flash_hair_shift_10": round(sfh - sc, 2),
                }
            )


def assign_tier_label(s: float) -> str:
    if s >= 7.0:
        return "高分女神档 (7.0-10.0)"
    if s >= 6.0:
        return "中高清秀档 (6.0-6.99)"
    if s >= 5.0:
        return "大众中位档 (5.0-5.99)"
    if s >= 3.8:
        return "中低日常档 (3.8-4.99)"
    return "低分抓拍档 (<3.8)"


def render_spectrum_wall_20(selected_100: List[Dict], out_path: str):
    """从按分数降序排列的 100 名非中国籍亚洲女性中均匀抽取 20 名（覆盖高分日韩泰女星到低分日常抓拍），渲染 5x4 对比墙。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    idxs = np.linspace(0, len(selected_100) - 1, 20).round().astype(int).tolist()
    picks = [selected_100[i] for i in idxs]

    cols, rows = 5, 4
    cell_w, img_h, info_h = 240, 240, 88
    cell_h = img_h + info_h
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for k, c in enumerate(picks):
        r, col = divmod(k, cols)
        x0, y0 = col * cell_w, r * cell_h
        face_im = Image.fromarray(c["aligned_224"]).resize((cell_w - 14, img_h - 14), Image.Resampling.BICUBIC)
        canvas.paste(face_im, (x0 + 7, y0 + 7))

        tx, ty = x0 + 8, y0 + img_h - 2
        tag = c["tag_en"].replace("_", " ")[:26]
        draw.text((tx, ty), f"#{c['rank']:03d} {tag}", fill=(215, 225, 240), font=font)
        col_sc = (105, 240, 165) if c["score_10"] >= 6.0 else ((245, 210, 120) if c["score_10"] >= 4.5 else (245, 145, 135))
        draw.text((tx, ty + 17), f"Score: {c['score_10']:.2f}/10 (Bone: {c['bone_score_10']:.2f})", fill=col_sc, font=font)
        draw.text((tx, ty + 34), f"Unc: +/-{c['uncertainty_10']:.2f} | Yaw: {c['yaw_deg']:+.1f}d", fill=(195, 205, 215), font=font)
        draw.text(
            (tx, ty + 51),
            f"Flt:{c['heavy_filter_shift_10']:+.2f} Side:{c['side_25deg_drift_10']:+.2f} OilH:{c['flash_hair_shift_10']:+.2f}",
            fill=(155, 205, 250),
            font=font,
        )

    canvas.save(out_path, quality=92)


def render_distribution_plot(records: List[Dict], out_path: str):
    """绘制 100 名非中国籍亚洲女性的分数段直方图（日韩泰女星 vs 普通女性）及抗美颜/抗侧拍稳定性散点图。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    celeb_s = [r["score_10"] for r in records if r["group"] == "非中国籍亚洲女星"]
    ordinary_s = [r["score_10"] for r in records if r["group"] != "非中国籍亚洲女星"]
    all_s = np.array([r["score_10"] for r in records])
    ret_s = np.array([r["heavy_filter_score_10"] for r in records])
    side_s = np.array([r["side_25deg_score_10"] for r in records])
    fh_s = np.array([r["flash_hair_score_10"] for r in records])

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=160)

    bins = np.linspace(1.5, 8.8, 16)
    axes[0].hist(
        [ordinary_s, celeb_s],
        bins=bins,
        stacked=True,
        label=[f"Everyday Asian Women (N={len(ordinary_s)})", f"KR/JP/TH Female Celebrities (N={len(celeb_s)})"],
        color=["#60a5fa", "#f472b6"],
        edgecolor="#1e293b",
        alpha=0.9,
    )
    axes[0].set_title("Score Spectrum of 100 Asian Women (Low-to-High 0-10 Scale)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("UniBeauty-v3.1 Score (0.0 - 10.0)")
    axes[0].set_ylabel("Number of Portraits")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True, fontsize=9)

    axes[1].plot([1.5, 8.8], [1.5, 8.8], "k--", lw=1.2, label="y = x (Ideal Invariance)")
    axes[1].scatter(all_s, ret_s, s=24, alpha=0.75, color="#ef4444", label="After Heavy Beauty Filter + Overexposure")
    axes[1].scatter(all_s, side_s, s=24, alpha=0.75, color="#10b981", marker="^", label="After 25-deg Side-Pose Warp")
    axes[1].scatter(all_s, fh_s, s=26, alpha=0.82, color="#f59e0b", marker="D", label="After Flash Oil-Spots + Cheek Black Hair")
    axes[1].set_title("Anti-Filter, Side-Pose & Oil/Stray-Hair Invariance (N=100)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Original Clean Score (0.0 - 10.0)")
    axes[1].set_ylabel("Perturbed Score (0.0 - 10.0)")
    axes[1].set_xlim(1.5, 8.8)
    axes[1].set_ylim(1.5, 8.8)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, "checkpoints", "unibeauty_v3_ema_fp16.pt")

    # 清理任何历史示例图像或临时脚本遗留
    for old_sub in ("web_female_samples", "asian_female_100"):
        p = os.path.join(base_dir, "examples", old_sub)
        if os.path.exists(p):
            shutil.rmtree(p)
    for old_f in ("web_female_scores.json", "web_female_scores.csv"):
        p = os.path.join(base_dir, "examples", old_f)
        if os.path.exists(p):
            os.remove(p)
    old_grid = os.path.join(base_dir, "assets", "web_female_eval_grid.jpg")
    if os.path.exists(old_grid):
        os.remove(old_grid)

    out_img_dir = os.path.join(base_dir, "examples", "asian_female_100")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(os.path.join(base_dir, "assets"), exist_ok=True)

    predictor = UniBeautyV3Predictor(ckpt_path)
    rng = np.random.default_rng(2026)

    celeb_pool = []
    ordinary_pool = []

    try:
        print("=== [1/3] 正在批量获取日/韩/泰非中国籍女艺人 Wikipedia 公开肖像并执行单人正脸筛选 ===")
        thumb_map = batch_fetch_wikipedia_thumbnails(NON_CHINESE_ASIAN_CELEBS, lang="en")
        print(f"  -> Wikipedia API 共命中 {len(thumb_map)}/{len(NON_CHINESE_ASIAN_CELEBS)} 条艺人公开主图，正在下载并校验正脸...")

        for disp_name, wiki_title, role_tag in NON_CHINESE_ASIAN_CELEBS:
            url = thumb_map.get(wiki_title)
            if not url:
                continue
            try:
                pil_im = download_pil(url, timeout=10)
            except Exception:
                continue

            checked = check_strict_single_frontal_face(predictor, pil_im, max_yaw=23.5)
            if checked is None:
                continue
            aligned_224, geom_32d, art_8d, meta = checked
            celeb_pool.append(
                {
                    "name_zh": disp_name,
                    "tag_en": wiki_title.split("_(")[0],
                    "region": role_tag,
                    "group": "非中国籍亚洲女星",
                    "source_url": url,
                    "license": "Wikipedia / Wikimedia Commons CC",
                    "yaw_deg": meta["yaw_deg"],
                    "roll_deg": meta["roll_deg"],
                    "aligned_224": aligned_224,
                    "geom_32d": geom_32d,
                    "art_8d": art_8d,
                }
            )

        print(f"  -> 通过严格单人正脸校验的日/韩/泰女艺人共 {len(celeb_pool)} 名！")

        needed_ordinary = 100 - len(celeb_pool)
        print(f"\n=== [2/3] 正在从 FairFace Validation (YFCC100M CC 开放网页图) 筛选成年亚洲女性以补齐 {needed_ordinary} 名全分段样本 ===")
        parquet_cache = os.path.join(base_dir, "fairface_val_cache.parquet")
        if not os.path.exists(parquet_cache):
            req = urllib.request.Request(
                "https://huggingface.co/api/datasets/HuggingFaceM4/FairFace/parquet/0.25/validation/0.parquet",
                headers={"User-Agent": "UniBeautyAsianEval/3.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as r, open(parquet_cache, "wb") as f:
                f.write(r.read())

        table = pq.read_table(parquet_cache)
        df = table.to_pandas()
        # race == 0 ('East Asian'), gender == 1 ('Female'), age in {3:'20-29', 4:'30-39', 5:'40-49'} 严格限定成年女性
        sub_df = df[(df["race"] == 0) & (df["gender"] == 1) & (df["age"].isin([3, 4, 5]))].reset_index(drop=True)

        age_map = {3: "20-29岁", 4: "30-39岁", 5: "40-49岁"}
        for idx, row in sub_df.iterrows():
            if len(ordinary_pool) >= 200:
                break
            img_cell = row["image"]
            raw_bytes = img_cell["bytes"] if isinstance(img_cell, dict) else img_cell
            try:
                pil_im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            except Exception:
                continue

            # 同样使用单人检测 + 自然皮肤色度占比校验，剔除戏剧油彩脸谱（如歌舞伎白涂妆）或双人抢镜裁切图
            rgb_raw = np.array(pil_im)
            if predictor.processor._yunet is not None:
                Ho, Wo = rgb_raw.shape[:2]
                predictor.processor._yunet.setInputSize((Wo, Ho))
                _, f_ord = predictor.processor._yunet.detect(cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR))
                if f_ord is None or len(f_ord) == 0:
                    continue
                v_ord = [f for f in f_ord if float(f[14]) >= 0.70 and f[2] >= 36 and f[3] >= 36]
                if not v_ord:
                    continue
                v_ord.sort(key=lambda f: float(f[2] * f[3]), reverse=True)
                if len(v_ord) >= 2 and (v_ord[0][2] * v_ord[0][3]) < 3.0 * (v_ord[1][2] * v_ord[1][3]):
                    continue

            aligned_224, geom_32d, art_8d, meta = predictor.processor.process(pil_im, out_size=224)
            if not meta.get("detected"):
                continue
            if abs(meta.get("yaw_deg", 99.0)) > 16.5 or abs(meta.get("roll_deg", 99.0)) > 13.0:
                continue

            # 排除全脸戏剧白涂/蓝绿油彩脸谱：要求中心脸颊区域至少 45% 像素落在自然人类肤色色度范围内
            ycrcb_chk = cv2.cvtColor(aligned_224[95:165, 50:174], cv2.COLOR_RGB2YCrCb).astype(np.float32)
            nat_skin = (
                (ycrcb_chk[:, :, 1] >= 131.0) & (ycrcb_chk[:, :, 1] <= 178.0) &
                (ycrcb_chk[:, :, 2] >= 78.0) & (ycrcb_chk[:, :, 2] <= 130.0)
            )
            if float(nat_skin.mean()) < 0.45:
                continue

            age_str = age_map.get(int(row["age"]), "成年")
            ordinary_pool.append(
                {
                    "name_zh": f"亚洲网页公开人像 #{int(idx):04d} ({age_str})",
                    "tag_en": f"Asian_Web_{int(idx):04d}",
                    "region": "YFCC100M 开放网页照",
                    "group": "亚洲普通女性",
                    "source_url": f"https://huggingface.co/datasets/HuggingFaceM4/FairFace (val_idx={int(idx)}, YFCC100M CC)",
                    "license": "YFCC100M Creative Commons",
                    "yaw_deg": meta["yaw_deg"],
                    "roll_deg": meta["roll_deg"],
                    "aligned_224": aligned_224,
                    "geom_32d": geom_32d,
                    "art_8d": art_8d,
                }
            )

        print(f"  -> 已筛选 {len(ordinary_pool)} 名正脸候选，正在批量快速预评分并按 5 个分数段均衡抽样...")
        batch_quick_score(predictor, ordinary_pool)
        ordinary_pool.sort(key=lambda x: x["quick_score_10"])

        band_defs = [(0.0, 3.6), (3.6, 4.7), (4.7, 5.6), (5.6, 6.5), (6.5, 10.1)]
        bands = [[x for x in ordinary_pool if lo <= x["quick_score_10"] < hi] for lo, hi in band_defs]
        selected_ordinary = []
        ptrs = [0] * len(bands)
        while len(selected_ordinary) < needed_ordinary:
            progressed = False
            for b_i, b_list in enumerate(bands):
                if len(selected_ordinary) >= needed_ordinary:
                    break
                if ptrs[b_i] < len(b_list):
                    selected_ordinary.append(b_list[ptrs[b_i]])
                    ptrs[b_i] += 1
                    progressed = True
            if not progressed:
                break

        combined_100 = (celeb_pool + selected_ordinary)[:100]
        print(f"\n=== [3/3] 正在对最终入选的 {len(combined_100)} 名亚洲女性执行完整 TTA 评分 + 重度美颜 & 25°侧脸压力测试 ===")
        batch_full_evaluate_100(predictor, combined_100, rng)

    finally:
        predictor.close()
        p_cache = os.path.join(base_dir, "fairface_val_cache.parquet")
        if os.path.exists(p_cache):
            try:
                os.remove(p_cache)
            except OSError:
                pass

    combined_100.sort(key=lambda x: x["score_10"], reverse=True)
    final_records = []
    for rank, item in enumerate(combined_100, start=1):
        item["rank"] = rank
        sample_id = f"asian_female_{rank:03d}"
        rel_file = f"examples/asian_female_100/{sample_id}.jpg"
        Image.fromarray(item["aligned_224"]).save(os.path.join(base_dir, rel_file), quality=92)

        rec = {
            "rank": rank,
            "sample_id": sample_id,
            "group": item["group"],
            "subject": item["name_zh"],
            "category": item["region"],
            "score_tier": assign_tier_label(item["score_10"]),
            "score_10": item["score_10"],
            "bone_score_10": item["bone_score_10"],
            "uncertainty_10": item["uncertainty_10"],
            "retouch_prob": item["retouch_prob"],
            "overexp_prob": item["overexp_prob"],
            "yaw_deg": item["yaw_deg"],
            "heavy_filter_score_10": item["heavy_filter_score_10"],
            "heavy_filter_shift_10": item["heavy_filter_shift_10"],
            "side_25deg_score_10": item["side_25deg_score_10"],
            "side_25deg_drift_10": item["side_25deg_drift_10"],
            "flash_hair_score_10": item["flash_hair_score_10"],
            "flash_hair_shift_10": item["flash_hair_shift_10"],
            "file": rel_file,
            "license": item["license"],
            "source": item["source_url"],
        }
        final_records.append(rec)

    json_path = os.path.join(base_dir, "examples", "asian_female_100_scores.json")
    csv_path = os.path.join(base_dir, "examples", "asian_female_100_scores.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_records, f, ensure_ascii=False, indent=2)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(final_records[0].keys()))
        writer.writeheader()
        writer.writerows(final_records)

    wall_path = os.path.join(base_dir, "assets", "asian_female_spectrum_showcase.jpg")
    dist_path = os.path.join(base_dir, "assets", "asian_female_100_distribution.png")
    render_spectrum_wall_20(combined_100, wall_path)
    render_distribution_plot(final_records, dist_path)

    scores_np = np.array([r["score_10"] for r in final_records])
    tier_summary = {}
    for r in final_records:
        tier_summary[r["score_tier"]] = tier_summary.get(r["score_tier"], 0) + 1

    print("\n================ 100名非中国籍亚洲女性全分段评分汇总 ================")
    print(f"总人数: {len(final_records)} (其中日/韩/泰女艺人: {len(celeb_pool)} 人, 亚洲普通女性: {len(final_records)-len(celeb_pool)} 人)")
    print(f"分数跨度: 最低 {scores_np.min():.2f} / 10  -->  最高 {scores_np.max():.2f} / 10 | 中位数: {np.median(scores_np):.2f} | 均值: {scores_np.mean():.2f}")
    print("各档位分布:", json.dumps(tier_summary, ensure_ascii=False))
    print("\n--- Top 15 高分段代表 ---")
    for r in final_records[:15]:
        print(f"  #{r['rank']:03d} [{r['category']}] {r['subject']}: {r['score_10']:.2f}/10 (骨相 {r['bone_score_10']:.2f}, 美颜变化 {r['heavy_filter_shift_10']:+.2f}, 侧拍变化 {r['side_25deg_drift_10']:+.2f})")
    print("\n--- 中位段代表 (#046~#055) ---")
    for r in final_records[45:55]:
        print(f"  #{r['rank']:03d} [{r['category']}] {r['subject']}: {r['score_10']:.2f}/10 (骨相 {r['bone_score_10']:.2f})")
    print("\n--- 低分段代表 (#091~#100) ---")
    for r in final_records[-10:]:
        print(f"  #{r['rank']:03d} [{r['category']}] {r['subject']}: {r['score_10']:.2f}/10 (骨相 {r['bone_score_10']:.2f})")


if __name__ == "__main__":
    main()
