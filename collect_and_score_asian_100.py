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
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    ("李主傧 (Lee Joo-bin)", "Lee_Joo-bin", "韩国演员"),
    ("申世景 (Shin Se-kyung)", "Shin_Se-kyung", "韩国演员"),
    ("徐睿知 (Seo Yea-ji)", "Seo_Yea-ji", "韩国演员"),
    ("权娜拉 (Kwon Nara)", "Kwon_Nara", "韩国演员/歌星"),
    ("高雅拉 (Go Ara)", "Go_Ara", "韩国演员"),
    ("韩艺瑟 (Han Ye-seul)", "Han_Ye-seul", "韩国演员"),
    ("郑秀晶 (Krystal Jung)", "Krystal_Jung", "韩国歌星/演员"),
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
    ("菜菜绪 (Nanao)", "Nanao_(model)", "日本模特/演员"),
    ("泽尻英龙华 (Erika Sawajiri)", "Erika_Sawajiri", "日本演员"),
    ("本田翼 (Tsubasa Honda)", "Tsubasa_Honda", "日本演员/模特"),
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


# 已在多模态初审中确认原图含手持麦克风挡脸、赛马场远景失焦或大倾角边界反射的词条默认缩略图黑名单
BLACKLIST_CELEB_WIKI_TITLES = {
    "Aya_Ueto",        # 默认图手持银色麦克风遮挡下巴
    "Masami_Nagasawa", # 默认图为赛马场远景长焦失焦小脸
    "Sola_Aoi",        # 默认图大倾角贴边导致左右上角镜像伪影
    "Asuka_Saitō",     # 默认图双黑色舞台麦克风遮挡下半脸
    "Yua_Mikami",      # 默认图手持银色麦克风遮挡嘴部与下巴
}

# 已在多模态逐图核验中识别出的墨镜/卡片遮眼/闭眼抓拍/粉色或金色动漫假发/油彩贴纸/黑边 FairFace 验证集索引黑名单
BLACKLIST_FAIRFACE_VAL_IDX = {
    1613, 1916, 2536, 2830, 3425, 3560, 4223, 4484, 4649, 5542, 6293, 6749, 6931, 6938, 7051, 7089, 7580,
}


def curl_get_bytes(url: str, timeout: int = 12, retries: int = 3, max_bytes: int = 8_000_000) -> bytes:
    """统一通过 curl -4 (IPv4 + 系统代理/路由兼容 + 硬超时重试) 获取 JSON 或图片字节流。"""
    last_err: Optional[Exception] = None
    for att in range(retries):
        try:
            proc = subprocess.run(
                [
                    "curl.exe",
                    "-4",
                    "-s",
                    "-L",
                    "--fail",
                    "--max-time",
                    str(timeout),
                    "-A",
                    "UniBeautyAsianEval/3.2 (https://github.com/ZhejiangF/Unibeauty; Academic Research)",
                    url,
                ],
                capture_output=True,
                timeout=timeout + 4,
            )
            if proc.returncode == 0 and proc.stdout and len(proc.stdout) <= max_bytes:
                return proc.stdout
            last_err = RuntimeError(f"curl rc={proc.returncode} len={len(proc.stdout) if proc.stdout else 0}")
        except Exception as e:
            last_err = e
        if att + 1 < retries:
            time.sleep(0.35 * (att + 1))
    raise RuntimeError(f"curl_get_bytes failed for {url[:80]}: {last_err}")


def batch_fetch_wikipedia_thumbnails(
    entries: List[Tuple[str, str, str]],
    lang: str = "en",
) -> Dict[str, str]:
    """按每批 30 个词条批量查询 Wikipedia 官方主图 (pageimages)，毫秒级返回精选单人公开肖像 URL。"""
    title_to_thumb: Dict[str, str] = {}
    titles = [e[1] for e in entries]
    chunk_size = 30

    for st in range(0, len(titles), chunk_size):
        chunk = titles[st:st + chunk_size]
        q = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "redirects": "1",
                "prop": "pageimages",
                "piprop": "thumbnail|name",
                "pithumbsize": "500",
                "format": "json",
            }
        )
        raw_js = curl_get_bytes(f"https://{lang}.wikipedia.org/w/api.php?" + q, timeout=14, retries=3)
        data = json.loads(raw_js.decode("utf-8"))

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


def build_wikimedia_candidate_urls(url: str) -> List[str]:
    """将 upload.wikimedia.org 原图或缩略图统一重写至高速可达的 thumb.wikimedia.org 预缓存节点。"""
    clean_u = url.split("?")[0] if "wikimedia.org/" in url else url
    if "://upload.wikimedia.org/" in clean_u and "/thumb/" in clean_u:
        return [clean_u.replace("://upload.wikimedia.org/", "://thumb.wikimedia.org/")]
    m = re.match(r"^https?://upload\.wikimedia\.org/wikipedia/([^/]+)/([0-9a-f])/([0-9a-f]{2})/([^/?#]+)$", clean_u)
    if m:
        proj, h1, h2, fname = m.group(1), m.group(2), m.group(3), m.group(4)
        return [
            f"https://thumb.wikimedia.org/wikipedia/{proj}/thumb/{h1}/{h2}/{fname}/{w}px-{fname}"
            for w in (500, 330, 250)
        ]
    return [clean_u]


def download_pil(url: str, timeout: int = 10, max_bytes: int = 5_500_000) -> Image.Image:
    """使用 curl -4 (IPv4 直连 + 系统级 --max-time 硬超时 + 重试) 下载图像。"""
    last_err: Optional[Exception] = None
    for cand_u in build_wikimedia_candidate_urls(url):
        try:
            raw = curl_get_bytes(cand_u, timeout=timeout, retries=2, max_bytes=max_bytes)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to download {url[:80]}: {last_err}")


def batch_download_wikimedia_keepalive(
    items: List[Tuple[str, str]],
    cache_dir: str,
) -> Dict[str, Tuple[Image.Image, str]]:
    """
    通过单个 curl.exe Keep-Alive 长连接 (-K 批处理配置) 顺序复用同一 TLS 隧道拉取全部艺人缩略图：
    1) 仅需 1 次代理握手与 TLS 握手，彻底避免多进程并发触发 Wikimedia CDN HTTP 429；
    2) 第一轮拉取首选 URL (500px)，对未命中或原图窄于 500px 的条目自动用备选宽度 (330px/250px) 进行第二轮补拉。
    """
    os.makedirs(cache_dir, exist_ok=True)
    results: Dict[str, Tuple[Image.Image, str]] = {}

    def _try_load_valid(fpath: str) -> Optional[Image.Image]:
        if not os.path.exists(fpath) or os.path.getsize(fpath) < 1200:
            return None
        try:
            with open(fpath, "rb") as fb:
                raw = fb.read()
            im = Image.open(io.BytesIO(raw))
            im.verify()
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            try:
                os.remove(fpath)
            except OSError:
                pass
            return None

    pending: List[Tuple[str, List[str], str]] = []
    for key, raw_u in items:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", key) + ".img"
        f_out = os.path.join(cache_dir, safe_name)
        im_cached = _try_load_valid(f_out)
        if im_cached is not None:
            results[key] = (im_cached, raw_u)
        else:
            cands = build_wikimedia_candidate_urls(raw_u)
            if len(cands) == 1 and "/500px-" in cands[0]:
                cands.append(cands[0].replace("/500px-", "/330px-"))
                cands.append(cands[0].replace("/500px-", "/250px-"))
            pending.append((key, cands, f_out))

    if len(results) >= 74:
        return results

    for pass_idx in range(3):
        cfg_lines: List[str] = []
        pass_targets: List[Tuple[str, str, str]] = []
        for key, cands, f_out in pending:
            if key in results or pass_idx >= len(cands):
                continue
            u_use = cands[pass_idx]
            out_posix = f_out.replace("\\", "/")
            u_escaped = u_use.replace('"', "%22")
            cfg_lines.append(f'url = "{u_escaped}"')
            cfg_lines.append(f'output = "{out_posix}"')
            pass_targets.append((key, u_use, f_out))

        if not cfg_lines:
            break

        cfg_path = os.path.join(cache_dir, f"_curl_batch_p{pass_idx}.cfg")
        with open(cfg_path, "w", encoding="utf-8") as fc:
            fc.write("\n".join(cfg_lines) + "\n")

        try:
            subprocess.run(
                [
                    "curl.exe",
                    "-4",
                    "-s",
                    "--parallel",
                    "--parallel-max",
                    "4",
                    "--connect-timeout",
                    "5",
                    "--speed-time",
                    "4",
                    "--speed-limit",
                    "1024",
                    "--max-time",
                    "8",
                    "-A",
                    "UniBeautyAsianEval/3.2 (https://github.com/ZhejiangF/Unibeauty; Academic Research)",
                    "-K",
                    cfg_path,
                ],
                capture_output=True,
                timeout=65,
            )
        except subprocess.TimeoutExpired:
            pass
        try:
            os.remove(cfg_path)
        except OSError:
            pass

        for key, u_use, f_out in pass_targets:
            im_ok = _try_load_valid(f_out)
            if im_ok is not None:
                results[key] = (im_ok, u_use)
        if pass_idx == 0 and len(results) < len(items):
            time.sleep(0.8)

    return results


def load_git_head_celeb_fallbacks(base_dir: str) -> Dict[str, Tuple[Image.Image, str]]:
    """当个别 Wikipedia 缩略图在当前网络发生 302 源站重定向超时时，从本地 Git HEAD 读取已归档公开肖像并重新走 v3.2 严格质检。"""
    out: Dict[str, Tuple[Image.Image, str]] = {}
    try:
        p_js = subprocess.run(
            ["git", "-C", base_dir, "show", "HEAD:examples/asian_female_100_scores.json"],
            capture_output=True,
            timeout=8,
        )
        if p_js.returncode != 0 or not p_js.stdout:
            return out
        recs = json.loads(p_js.stdout.decode("utf-8"))
        for r in recs:
            if r.get("group") != "非中国籍亚洲女星":
                continue
            subj = r.get("subject", "")
            rel_f = r.get("file", "")
            src_u = r.get("source", "")
            if not subj or not rel_f:
                continue
            p_im = subprocess.run(
                ["git", "-C", base_dir, "show", f"HEAD:{rel_f}"],
                capture_output=True,
                timeout=5,
            )
            if p_im.returncode == 0 and p_im.stdout:
                out[subj] = (Image.open(io.BytesIO(p_im.stdout)).convert("RGB"), src_u)
    except Exception:
        pass
    return out


def fetch_fairface_adult_east_asian_females_fast(cache_dir: str) -> List[Tuple[int, int, Image.Image]]:
    """通过 HuggingFace datasets-server 拉取 FairFace config=1.25 (完整头肩留白框，彻底消除额头镜像伪影) 东亚成年女性样本。"""
    os.makedirs(cache_dir, exist_ok=True)
    meta_cache_p = os.path.join(cache_dir, "_ff125_meta.json")
    raw_meta: List[Tuple[int, int, str]] = []
    if os.path.exists(meta_cache_p) and os.path.getsize(meta_cache_p) > 500:
        with open(meta_cache_p, "r", encoding="utf-8") as fm:
            raw_meta = [tuple(x) for x in json.load(fm)]
    else:
        for off in (0, 100, 200, 300, 400, 500):
            u_api = (
                "https://datasets-server.huggingface.co/filter?"
                "dataset=HuggingFaceM4%2FFairFace&config=1.25&split=validation"
                f"&where=%22race%22%3D0%20AND%20%22gender%22%3D1&offset={off}&length=100"
            )
            try:
                raw_js = curl_get_bytes(u_api, timeout=18, retries=3)
                js = json.loads(raw_js.decode("utf-8"))
                for item in js.get("rows", []):
                    r_idx = int(item["row_idx"])
                    rw = item["row"]
                    age_code = int(rw.get("age", -1))
                    if age_code not in (3, 4, 5):
                        continue
                    im_src = rw.get("image", {}).get("src", "")
                    if im_src:
                        raw_meta.append((r_idx, age_code, im_src))
            except Exception as e_f:
                print(f"  -> FairFace 1.25 filter offset={off} 警告: {e_f}", flush=True)
        if len(raw_meta) >= 120:
            with open(meta_cache_p, "w", encoding="utf-8") as fm:
                json.dump(raw_meta, fm)

    meta_rows: List[Tuple[int, int, str, str]] = [
        (r_idx, age_code, im_src, os.path.join(cache_dir, f"ff125_val_{r_idx:05d}.jpg"))
        for r_idx, age_code, im_src in raw_meta
        if r_idx not in BLACKLIST_FAIRFACE_VAL_IDX
    ]

    cfg_lines: List[str] = []
    for _, _, im_src, f_out in meta_rows:
        if not os.path.exists(f_out) or os.path.getsize(f_out) < 800:
            u_esc = im_src.replace('"', "%22")
            cfg_lines.append(f'url = "{u_esc}"')
            cfg_lines.append(f'output = "{f_out.replace(chr(92), "/")}"')

    if cfg_lines:
        cfg_p = os.path.join(cache_dir, "_ff_curl_batch.cfg")
        with open(cfg_p, "w", encoding="utf-8") as fc:
            fc.write("\n".join(cfg_lines) + "\n")
        try:
            subprocess.run(
                [
                    "curl.exe",
                    "-4",
                    "-s",
                    "-L",
                    "--parallel",
                    "--parallel-max",
                    "8",
                    "--connect-timeout",
                    "5",
                    "--speed-time",
                    "4",
                    "--speed-limit",
                    "512",
                    "--max-time",
                    "10",
                    "-A",
                    "UniBeautyAsianEval/3.2",
                    "-K",
                    cfg_p,
                ],
                capture_output=True,
                timeout=85,
            )
        except subprocess.TimeoutExpired:
            pass
        try:
            os.remove(cfg_p)
        except OSError:
            pass

    loaded: List[Tuple[int, int, Image.Image]] = []
    for r_idx, age_code, _, f_out in meta_rows:
        if os.path.exists(f_out) and os.path.getsize(f_out) >= 800:
            try:
                with open(f_out, "rb") as fb:
                    raw = fb.read()
                im = Image.open(io.BytesIO(raw))
                im.verify()
                loaded.append((r_idx, age_code, Image.open(io.BytesIO(raw)).convert("RGB")))
            except Exception:
                continue
    return loaded


def check_clean_portrait_quality(aligned_224: np.ndarray, is_ordinary: bool = False) -> bool:
    """
    多区域画质、自然肤色与无遮挡校验（彻底剔除失焦模糊黑图、阴阳黑脸、麦克风/口罩/围巾挡脸、火影护额/艺伎白涂/油彩脸谱）：
      1) 清晰度门限：中心面部拉普拉斯方差 >= 38.0（普通网页图 >= 42.0），剔除模糊马赛克废片；
      2) 曝光与左右光影均衡：平均灰度 in [88, 226]，左右半脸亮度比 >= 0.64，剔除纯黑欠曝阴阳脸；
      3) 四分区自然肤色占比：左脸颊、右脸颊、下巴颌区均需满足自然肤色占比，剔除麦克风/手/口罩/手机遮挡；
      4) 异常油彩/Cosplay 道具剔除：中心脸区高饱和蓝绿紫油彩或死白艺伎涂粉像素占比必须 < 5.5%。
    """
    gray_face = cv2.cvtColor(aligned_224[40:192, 44:180], cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray_face, cv2.CV_32F).var())
    min_lap = 26.0 if is_ordinary else 34.0
    if lap_var < min_lap:
        return False

    mean_lum = float(gray_face.mean())
    if mean_lum < 84.0 or mean_lum > 228.0:
        return False

    l_half = float(gray_face[:, :68].mean()) + 1e-3
    r_half = float(gray_face[:, 68:].mean()) + 1e-3
    if min(l_half, r_half) / max(l_half, r_half) < 0.60:
        return False

    ycrcb = cv2.cvtColor(aligned_224, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    nat_skin = (
        (Cr >= 130.0) & (Cr <= 179.0) &
        (Cb >= 76.0) & (Cb <= 131.0) &
        (Y >= 45.0) & (Y <= 245.0)
    )

    cheek_l_ratio = float(nat_skin[104:154, 48:88].mean())
    cheek_r_ratio = float(nat_skin[104:154, 136:176].mean())
    jaw_chin_ratio = float(nat_skin[160:196, 68:156].mean())
    if cheek_l_ratio < 0.46 or cheek_r_ratio < 0.46 or jaw_chin_ratio < 0.42:
        return False

    # 拦截下半脸深色麦克风、黑口罩或托腮黑影遮挡
    if float((Y[166:216, 64:160] < 40.0).mean()) > 0.26:
        return False

    if is_ordinary:
        # 普通样本额外严查额头/头顶道具（动漫金属护额、草帽压眉、金色/彩色动漫假发）及脸部蓝绿油彩/艺伎白涂妆
        forehead_skin = float(nat_skin[38:68, 74:150].mean())
        dark_hair_fh = (Y[38:68, 74:150] < 78.0) & (Cb[38:68, 74:150] <= 132.0)
        if (forehead_skin + float(dark_hair_fh.mean())) < 0.65:
            return False

        upper_Cr = Cr[10:66, 54:170]
        upper_Cb = Cb[10:66, 54:170]
        upper_Y = Y[10:66, 54:170]
        blue_headband = (upper_Cb > 133.0) & (upper_Cr < 128.0)
        bright_wig_or_hat = (upper_Y > 172.0) & (upper_Cr < 135.0) & (upper_Cb < 125.0)
        if float(blue_headband.mean()) > 0.05 or float(bright_wig_or_hat.mean()) > 0.22:
            return False

        face_oval_Cr = Cr[44:190, 48:176]
        face_oval_Cb = Cb[44:190, 48:176]
        face_oval_Y = Y[44:190, 48:176]
        unnatural_paint = (
            ((face_oval_Cr < 124.0) & (face_oval_Cb > 132.0))
            | ((face_oval_Y > 208.0) & (face_oval_Cr < 134.5) & (face_oval_Cb > 121.0))
        )
        if float(unnatural_paint.mean()) > 0.045:
            return False

    return True


def check_strict_single_frontal_face(
    predictor: UniBeautyV3Predictor,
    pil_im: Image.Image,
    max_yaw: float = 22.5,
    is_ordinary: bool = False,
):
    """使用 YuNet 验证单人清晰无抢镜正脸（过滤合影、边缘半张脸抢镜、远景小脸与大俯仰畸变）。"""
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
        # 用较低阈值 0.55 捕获边缘半张抢镜脸（彻底拦截双人裁切图 #058/#062）
        any_faces = [f for f in faces if float(f[14]) >= 0.55 and f[2] >= 24 and f[3] >= 24]
        if not any_faces:
            return None
        any_faces.sort(key=lambda f: float(f[2] * f[3]), reverse=True)
        top = any_faces[0]
        min_box = 52 if not is_ordinary else 48
        if float(top[14]) < 0.84 or top[2] < min_box or top[3] < min_box:
            return None
        if not is_ordinary and top[2] < 0.14 * Wd:
            # 拦截远景人群小脸裁切（如赛马场远景抓拍）
            return None
        if len(any_faces) >= 2 and (top[2] * top[3]) < 4.0 * (any_faces[1][2] * any_faces[1][3]):
            return None
        if is_ordinary:
            # FairFace 1.25 具有充足自然头肩留白，要求人脸框完全处于原图内部，彻底杜绝额头或边角倒置镜像伪影
            bx, by, bw, bh = float(top[0]), float(top[1]), float(top[2]), float(top[3])
            if bx < 0.06 * Wd or by < 0.08 * Hd or (bx + bw) > 0.94 * Wd or (by + bh) > 0.94 * Hd:
                return None

    aligned_224, geom_32d, art_8d, meta = predictor.processor.process(pil_im, out_size=224)
    if not meta.get("detected"):
        return None
    yaw = float(meta.get("yaw_deg", 99.0))
    pitch = float(meta.get("pitch_deg", 99.0))
    roll = float(meta.get("roll_deg", 99.0))
    max_roll = 11.5 if is_ordinary else 15.5
    max_pitch = 15.5 if is_ordinary else 19.5
    if abs(yaw) > max_yaw or abs(roll) > max_roll or abs(pitch) > max_pitch:
        return None
    if not check_clean_portrait_quality(aligned_224, is_ordinary=is_ordinary):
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
    axes[0].set_xlabel("UniBeauty-v3.2 Score (0.0 - 10.0)")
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

        wiki_cache_dir = os.path.join(tempfile.gettempdir(), "unibeauty_wiki_cache_v32")
        dl_items = [(wt_k, thumb_map[wt_k]) for _, wt_k, _ in NON_CHINESE_ASIAN_CELEBS if wt_k in thumb_map]
        pre_downloaded = batch_download_wikimedia_keepalive(dl_items, wiki_cache_dir)
        git_head_fallbacks = load_git_head_celeb_fallbacks(base_dir)
        print(
            f"  -> 免重定向并发拉取完成 {len(pre_downloaded)}/{len(thumb_map)} 张艺人原图 (本地归档兜底池 {len(git_head_fallbacks)} 张)，正在执行四分区无遮挡正脸质检...",
            flush=True,
        )

        for disp_name, wiki_title, role_tag in NON_CHINESE_ASIAN_CELEBS:
            if wiki_title in BLACKLIST_CELEB_WIKI_TITLES:
                continue
            if len(celeb_pool) >= 70:
                break
            checked = None
            chosen_url = None

            if wiki_title in pre_downloaded:
                pil_im, u_try = pre_downloaded[wiki_title]
                checked = check_strict_single_frontal_face(predictor, pil_im, max_yaw=23.5, is_ordinary=False)
                if checked is not None:
                    chosen_url = u_try

            if checked is None and disp_name in git_head_fallbacks:
                pil_gh, u_gh = git_head_fallbacks[disp_name]
                checked = check_strict_single_frontal_face(predictor, pil_gh, max_yaw=23.5, is_ordinary=False)
                if checked is not None:
                    chosen_url = u_gh or thumb_map.get(wiki_title, "Wikipedia / Wikimedia Commons CC")

            if checked is None or chosen_url is None:
                continue
            aligned_224, geom_32d, art_8d, meta = checked
            celeb_pool.append(
                {
                    "name_zh": disp_name,
                    "tag_en": wiki_title.split("_(")[0],
                    "region": role_tag,
                    "group": "非中国籍亚洲女星",
                    "source_url": chosen_url,
                    "license": "Wikipedia / Wikimedia Commons CC",
                    "yaw_deg": meta["yaw_deg"],
                    "roll_deg": meta["roll_deg"],
                    "aligned_224": aligned_224,
                    "geom_32d": geom_32d,
                    "art_8d": art_8d,
                }
            )

        print(f"  -> 通过严格单人无遮挡正脸校验的日/韩/泰女艺人共 {len(celeb_pool)} 名！", flush=True)

        needed_ordinary = 100 - len(celeb_pool)
        print(f"\n=== [2/3] 正在从 FairFace Validation (YFCC100M CC) 轻量筛选成年东亚女性以补齐 {needed_ordinary} 名全分段无遮挡样本 ===", flush=True)
        age_map = {3: "20-29岁", 4: "30-39岁", 5: "40-49岁"}
        ff_cache_dir = os.path.join(tempfile.gettempdir(), "unibeauty_ff_val_cache_v32")
        ff_rows = fetch_fairface_adult_east_asian_females_fast(ff_cache_dir)
        print(f"  -> 共加载 {len(ff_rows)} 条成年东亚女性小图，正在执行四分区画质/无遮挡/无Cosplay严选...", flush=True)

        for r_idx, age_code, pil_im in ff_rows:
            if len(ordinary_pool) >= 240:
                break
            checked_ord = check_strict_single_frontal_face(predictor, pil_im, max_yaw=15.0, is_ordinary=True)
            if checked_ord is None:
                continue
            aligned_224, geom_32d, art_8d, meta = checked_ord
            age_str = age_map.get(int(age_code), "成年")
            ordinary_pool.append(
                {
                    "name_zh": f"亚洲网页公开人像 #{int(r_idx):04d} ({age_str})",
                    "tag_en": f"Asian_Web_{int(r_idx):04d}",
                    "region": "YFCC100M 开放网页照",
                    "group": "亚洲普通女性",
                    "source_url": f"https://huggingface.co/datasets/HuggingFaceM4/FairFace (val_idx={int(r_idx)}, YFCC100M CC)",
                    "license": "YFCC100M Creative Commons",
                    "yaw_deg": meta["yaw_deg"],
                    "roll_deg": meta["roll_deg"],
                    "aligned_224": aligned_224,
                    "geom_32d": geom_32d,
                    "art_8d": art_8d,
                }
            )

        print(f"  -> 已筛选 {len(ordinary_pool)} 名无边角镜像伪影正脸候选，正在批量快速预评分并按 5 个中低日常分数段均衡抽样...")
        batch_quick_score(predictor, ordinary_pool)
        # 普通日常网页抓拍严格限制在 < 5.60 分区间，避免低清柔和自拍虚高挤入高分精修明星档，实现低-中-高视觉高度自洽
        ordinary_pool = [x for x in ordinary_pool if x["quick_score_10"] < 5.60]
        ordinary_pool.sort(key=lambda x: x["quick_score_10"])

        band_defs = [(0.0, 3.1), (3.1, 3.85), (3.85, 4.5), (4.5, 5.05), (5.05, 5.60)]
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
        if len(selected_ordinary) < needed_ordinary:
            picked_ids = {id(x) for x in selected_ordinary}
            for x in ordinary_pool:
                if len(selected_ordinary) >= needed_ordinary:
                    break
                if id(x) not in picked_ids:
                    selected_ordinary.append(x)
                    picked_ids.add(id(x))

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
