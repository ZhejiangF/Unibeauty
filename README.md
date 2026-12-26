# Unibeauty — 多源开源人脸颜值统一评分系统 (0.0 – 10.0)

<p align="center">
  <img src="https://img.shields.io/badge/Scale-0.0%20--%2010.0%20Unified-db2777?style=flat-square" alt="Scale"/>
  <img src="https://img.shields.io/badge/Datasets-5%20Open%20Benchmarks%20(10%2C688%20Faces)-2563eb?style=flat-square" alt="Datasets"/>
  <img src="https://img.shields.io/badge/Backbones-ConvNeXt--Small%20%2B%20Swin--Small-7c3aed?style=flat-square" alt="Backbones"/>
  <img src="https://img.shields.io/badge/SCUT--FBP5500%20PC-0.9281-059669?style=flat-square" alt="PC"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?style=flat-square" alt="PyTorch"/>
</p>

**Unibeauty** 是一个囊括 GitHub 与 Hugging Face 公开生态中 **五大主流人脸颜值 / 吸引力基准数据集**（共 **10,688 张**经跨集防泄漏去重的人脸图像）联合训练而成的深度学习颜值打分系统。模型采用 **现代纯卷积网络 (`ConvNeXt-Small`) + 层次化视觉 Transformer (`Swin-Small`)** 异构双骨干融合架构，将不同学术数据集的多元评分量表统一归纳至 **`0.0 ~ 10.0` 分**，开箱即支持单图及数万张规模图片文件夹的高吞吐批量打分。

> 🎬 **9:16 手机竖屏 60 位中外明星单人实测视频（1080×1920 · 真人感配音 · 含免责声明、精修/妆造自动标注与训练缺陷说明）**：[**点击查看 / 下载 `assets/unibeauty_intro_demo.mp4`**](assets/unibeauty_intro_demo.mp4)

---

## 🌟 全分段中外名人实测颜值图鉴（`0.0 – 10.0` 统一量表）

> [!IMPORTANT]
> **📌 评分说明与审美免责声明**
> - **仅代表当前所选单张照片**：当前评分仅采用该人物**此次所选特定照片**（受限于抓拍瞬间、现场光线、角度与表情）进行推理，**不代表该人物在其他成长时期、不同年龄阶段，以及不同妆造、化妆与造型效果下的评分**。
> - **公开数据集标注差异**：本次评分模型完全基于公开学术数据集训练，不同公开库在采样人群与主观打分上可能存在标注性差异与分布偏好。
> - **仅供技术参考**：审美具有高度主观性与多元性，以下结果仅供算法分布演示参考——**自己喜欢的肯定是满分 💯！**

以下全部评分均由仓库内置权重 **`UniBeauty-Ensemble`（开启 `MTCNN` 自动正脸对齐 + `2x` 镜像翻转 TTA）** 对维基共享资源（Wikimedia Commons）开放许可肖像**真实推理生成，未经任何人工干预或改分**，完整覆盖从低分段到高分段的全部真实评分梯度（包含 **11 位中国名人 + 11 位外国名人，共 22 位**）：

<p align="center">
  <img src="assets/celebrity_score_spectrum.png" width="100%" alt="Unibeauty 全分段中外名人实测颜值光谱"/>
</p>

### 分梯度中外名人照片与实测评分明细

#### 1. `8.0 – 10.0` 典范高颜段（精致骨相 / 经典青年正脸肖像）

| <img src="assets/celebrities/vivien_leigh.jpg" width="160"/><br>**费雯·丽**<br>`Vivien Leigh` | <img src="assets/celebrities/taylor_swift.jpg" width="160"/><br>**泰勒·斯威夫特**<br>`Taylor Swift` | <img src="assets/celebrities/gulnazar.jpg" width="160"/><br>**古力娜扎**<br>`Gulnazar` | <img src="assets/celebrities/audrey_hepburn.jpg" width="160"/><br>**奥黛丽·赫本**<br>`Audrey Hepburn` |
| :---: | :---: | :---: | :---: |
| 🌍 外国 · **`8.45 / 10`**<br>争议度 `±1.66` | 🌍 外国 · **`8.22 / 10`**<br>争议度 `±1.78` | 🇨🇳 中国 · **`8.20 / 10`**<br>争议度 `±1.72` | 🌍 外国 · **`8.17 / 10`**<br>争议度 `±1.71` |

#### 2. `7.5 – 8.0` 惊艳出众段（高对称度 / 清透正脸光影）

| <img src="assets/celebrities/liu_yifei.jpg" width="160"/><br>**刘亦菲**<br>`Liu Yifei` | <img src="assets/celebrities/yang_yang.jpg" width="160"/><br>**杨洋**<br>`Yang Yang` | <img src="assets/celebrities/emma_watson.jpg" width="160"/><br>**艾玛·沃特森**<br>`Emma Watson` | <img src="assets/celebrities/hu_ge.jpg" width="160"/><br>**胡歌**<br>`Hu Ge` |
| :---: | :---: | :---: | :---: |
| 🇨🇳 中国 · **`7.93 / 10`**<br>争议度 `±1.75` | 🇨🇳 中国 · **`7.93 / 10`**<br>争议度 `±1.75` | 🌍 外国 · **`7.59 / 10`**<br>争议度 `±1.84` | 🇨🇳 中国 · **`7.52 / 10`**<br>争议度 `±1.79` |

#### 3. `6.0 – 7.5` 俊朗与气质魅力段（青年影展抓拍 / 活动现场照或局部遮挡风采）

| <img src="assets/celebrities/wang_leehom.jpg" width="160"/><br>**王力宏**<br>`Wang Leehom` | <img src="assets/celebrities/leonardo_dicaprio_young.jpg" width="160"/><br>**莱昂纳多 (青年)**<br>`Leonardo DiCaprio (2000)` | <img src="assets/celebrities/gao_yuanyuan.jpg" width="160"/><br>**高圆圆**<br>`Gao Yuanyuan` |
| :---: | :---: | :---: |
| 🇨🇳 中国 · **`7.14 / 10`**<br>争议度 `±1.87` | 🌍 外国 · **`6.95 / 10`**<br>争议度 `±1.90` | 🇨🇳 中国 · **`6.90 / 10`**<br>争议度 `±1.98` |

| <img src="assets/celebrities/henry_cavill.jpg" width="160"/><br>**亨利·卡维尔**<br>`Henry Cavill` | <img src="assets/celebrities/louis_koo.jpg" width="160"/><br>**古天乐**<br>`Louis Koo` | <img src="assets/celebrities/brad_pitt.jpg" width="160"/><br>**布拉德·皮特**<br>`Brad Pitt` |
| :---: | :---: | :---: |
| 🌍 外国 · **`6.56 / 10`**<br>争议度 `±1.95` | 🇨🇳 中国 · **`6.07 / 10`**<br>争议度 `±1.90` | 🌍 外国 · **`6.04 / 10`**<br>争议度 `±1.97` |

#### 4. `3.7 – 6.0` 端正写实段（自然抓拍光影 / 成熟年龄纹理）

| <img src="assets/celebrities/andy_lau.jpg" width="160"/><br>**刘德华**<br>`Andy Lau` | <img src="assets/celebrities/elon_musk.jpg" width="160"/><br>**埃隆·马斯克**<br>`Elon Musk` | <img src="assets/celebrities/jackie_chan.jpg" width="160"/><br>**成龙**<br>`Jackie Chan` | <img src="assets/celebrities/steve_buscemi.jpg" width="160"/><br>**史蒂夫·布西密**<br>`Steve Buscemi` |
| :---: | :---: | :---: | :---: |
| 🇨🇳 中国 · **`5.60 / 10`**<br>争议度 `±1.93` | 🌍 外国 · **`4.50 / 10`**<br>争议度 `±1.95` | 🇨🇳 中国 · **`4.12 / 10`**<br>争议度 `±1.99` | 🌍 外国 · **`3.78 / 10`**<br>争议度 `±2.05` |

#### 5. `0.0 – 3.7` 个性特型段（强烈喜剧张力 / 粗犷硬汉或岁月特型肖像）

| <img src="assets/celebrities/huang_bo.jpg" width="160"/><br>**黄渤**<br>`Huang Bo` | <img src="assets/celebrities/danny_devito.jpg" width="160"/><br>**丹尼·德维托**<br>`Danny DeVito` | <img src="assets/celebrities/wang_baoqiang.jpg" width="160"/><br>**王宝强**<br>`Wang Baoqiang` | <img src="assets/celebrities/danny_trejo.jpg" width="160"/><br>**丹尼·特乔**<br>`Danny Trejo` |
| :---: | :---: | :---: | :---: |
| 🇨🇳 中国 · **`3.59 / 10`**<br>争议度 `±2.32` | 🌍 外国 · **`3.23 / 10`**<br>争议度 `±2.04` | 🇨🇳 中国 · **`2.56 / 10`**<br>争议度 `±1.95` | 🌍 外国 · **`1.95 / 10`**<br>争议度 `±1.86` |

> **关于 `0.0 – 10.0` 全量表分布的统计说明**：
> 1. 公开人脸美学基准（如 60 人打分的 `SCUT-FBP5500`、约 300 人打分的 `MEBeauty`）的监督真值为**多人主观评分均值（Mean Opinion Score, MOS）**。根据中心极限定理，多人平均分呈钟形集中趋势，真实正常人像的物理均值天然分布在 `~1.5` 至 `~8.8` 之间（`0.0 ~ 1.5` 与 `8.8 ~ 10.0` 对应全员一致给出最低或最高分的渐近统计尾部）。
> 2. 模型针对**单张输入图像**的视觉特征（骨相比例、左右对称性、皮肤光影平整度、拍摄角度、年龄阶段与表情姿态）打分。所有示例肖像均取自 Wikimedia Commons 开放许可词条图，仅用于展示算法在全评分范围内的客观区分度，不代表对任何人物艺术成就与个人价值的评判。

---

## 📚 囊括的五大公开开源数据集

本仓库将 GitHub 与 Hugging Face 上可公开获取的五大代表性人脸颜值 / 吸引力数据集整合为统一的 `10,688` 张训练评估基准，并通过 **64-bit 差值感知哈希 (`dHash`)** 自动剔除跨代近似重叠图像，杜绝测试集数据泄漏：

| 数据集名称 | 公开来源仓库 | 有效样本数 | 划分 (`train / val / test`) | 原始量表 | 统一归纳方式 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **SCUT-FBP5500 v2** | `HCIILAB/SCUT-FBP5500-Database-Release` | 5,500 | `3,960 / 440 / 1,100` (官方 Fold-1) | `[1.0, 5.0]` | 线性归一化至 `[0, 1]` → 推理映射 `0–10` |
| **MEBeauty Database** | `fbplab/MEBeauty-database` | 2,527 | `1,768 / 227 / 532` (官方 2022 划分) | `[1.0, 10.0]` | 线性归一化至 `[0, 1]` → 推理映射 `0–10` |
| **SCUT-FBP-500** | `InnovativeCoder/Attractiveness_level_DL` | 461 | `322 / 69 / 70` (dHash 跨集防泄漏过滤) | `[1.0, 5.0]` | 线性归一化至 `[0, 1]` → 推理映射 `0–10` |
| **Chicago Face DB (CFD 3.0)** | `ybarrima/hsieh-2023-replication` | 200 | `140 / 30 / 30` (按模特个体分层) | `[1.0, 7.0]` | 线性归一化至 `[0, 1]` → 推理映射 `0–10` |
| **CelebA-Attractiveness** | `huggan/CelebA-faces-with-attributes` | 2,000 | `1,600 / 200 / 200` (正负样本 1:1 均衡) | `{0, 1}` | 监督高吸引力二元辅助分支 |
| **合计** | — | **10,688** | **`7,790 / 966 / 1,932`** | — | **统一输出 `0.0 – 10.0` 分** |

---

## 🧠 网络架构与多范式联合训练 (`UniBeautyNet`)

1. **异构双骨干特征互补**：
   - **`ConvNeXt-Small` (`convnext_small.fb_in22k_ft_in1k`)**：现代纯卷积架构，擅长提取皮肤质感、五官边缘清晰度等高频局部细节。
   - **`Swin-Small` (`swin_small_patch4_window7_224.ms_in22k_ft_in1k`)**：移位窗口层次化 Transformer，擅长建模三庭五眼比例、面部对称性与全局轮廓协调度。
2. **四大协同预测头**：
   - **通用无偏颜值回归头 (`univ_head`)**：无需指定数据集域 ID，对任意输入人脸直接输出统一的 **`0.0 ~ 10.0` 综合颜值分**。
   - **5 档软标签概率分布学习头 (`ldl_head`)**：通过 KL 散度拟合数十至数百位真人的投票分布，同步给出**审美争议度（`0 ~ 10` 量纲下的预测标准差）**。
   - **域条件单调仿射校准层**：在训练阶段自动吸收不同公开库评分员群体的严苛度基线差异。
   - **二元吸引力辅助头 (`bin_head`)**：引入 CelebA 多姿态野外人脸先验，提升复杂光照与角度鲁棒性。
3. **复合损失函数**：`Smooth L1 回归损失 + 0.30 * KL 散度分布损失 + 0.20 * 同域组内 Pearson 相关排序损失 + 0.20 * 加权 BCE 损失`。

---

## 📊 独立测试集评测结果

模型在全部 **1,932 张独立测试集图像**（开启 `2x` 水平翻转 TTA）上的定量评测结果如下：

| 独立测试基准 | 测试样本数 | 模型 | Pearson `PC` ↑ | Spearman `SRCC` ↑ | `MAE` ↓ | `RMSE` ↓ | 无域 ID 通用头 `PC` ↑ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **SCUT-FBP5500** (`[1, 5]`) | 1,100 | ConvNeXt-Small | 0.9271 | 0.9176 | 0.1962 | 0.2606 | 0.9269 |
| **SCUT-FBP5500** (`[1, 5]`) | 1,100 | Swin-Small | 0.9201 | 0.9101 | 0.2015 | 0.2710 | 0.9197 |
| **SCUT-FBP5500** (`[1, 5]`) | 1,100 | **UniBeauty-Ensemble** | **0.9281** | **0.9191** | **0.1937** | **0.2588** | **0.9279** |
| **MEBeauty 2022** (`[1, 10]`) | 532 | ConvNeXt-Small | 0.7706 | 0.7381 | 0.6926 | 0.9024 | 0.7692 |
| **MEBeauty 2022** (`[1, 10]`) | 532 | Swin-Small | 0.7632 | 0.7328 | 0.7075 | 0.9070 | 0.7602 |
| **MEBeauty 2022** (`[1, 10]`) | 532 | **UniBeauty-Ensemble** | **0.7760** | **0.7451** | **0.6870** | **0.8878** | **0.7741** |
| **SCUT-FBP-500** (`[1, 5]`) | 70 | **UniBeauty-Ensemble** | **0.9133** | **0.8506** | **0.1986** | **0.2578** | **0.9072** |
| **CFD 3.0** (`[1, 7]`) | 30 | **UniBeauty-Ensemble** | **0.6772** | **0.5924** | **0.4475** | **0.5236** | **0.6704** |

- **CelebA-Attractiveness 二分类测试集（N=200）**：`ROC-AUC = 0.9015`、`Accuracy = 84.00%`、`F1 = 0.8476`。

<p align="center">
  <img src="assets/training_curves.png" width="96%" alt="训练损失与验证集相关系数收敛曲线"/>
</p>

<p align="center">
  <img src="assets/test_scatter_benchmarks.png" width="92%" alt="四大公开测试集真实评分与预测拟合散点图"/>
</p>

---

## 🆕 Unibeauty v2.5 / v2 架构升级（画质不变性 · 48 维 3D 几何锚定 · FaRL · 5点对齐 384 · 33-bin）

在 v2 升级之上，**v2.5** 进一步完成了两项针对“老图/失焦掉分”与“五官脸型锚定”的联合微调（[face_geometry.py](face_geometry.py) + [train_unibeauty_v25.py](train_unibeauty_v25.py)）：
- **画质不变性与双视图一致性精调**：训练期施加随机失焦模糊、低清下采样放大（模拟老港星胶片/远景截图）与 JPEG 压缩，并在后 4 轮启用高清 EMA ↔ 退化双视图一致性约束，同时将 **Laplacian 清晰度**并入 **5 维干扰正交解耦分支**。
- **48 维稠密 3D 五官与脸型几何锚定**：接入 MediaPipe 478 点 3D 人脸网格（[checkpoints/face_landmarker.task](checkpoints/face_landmarker.task)），提取三庭五眼比例、下颌轮廓弧度、颧/下颌宽比、眼裂/鼻梁 3D 立体度/唇比例与 16 对全脸左右对称误差，通过残差门控直接锚定至骨相表征 `z_face`。

### v2.5 独立测试集画质抗干扰实测（`N=1,932`, `2× TTA`, `30.34 ms/img`）

| 测试条件 | `SCUT-FBP5500` PC | `MEBeauty` PC | `CFD 3.0` PC | `CelebA` AUC | `Mean PC` | 相对高清原图平均偏移 / MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **高清原图 (Clean)** | **0.9406** | **0.7834** *(新高)* | 0.7123 | 0.8969 | 0.8411 | 基准 |
| **低清老图 (`112px → 384px`，丢 91% 像素)** | **0.9408** | **0.7828** | 0.7000 | 0.8973 | **0.8361** | **`+0.013 分` / MAE `0.124 分`** |
| **重度失焦模糊 (`GaussianBlur r=3.0`)** | 0.9355 | 0.7780 | 0.6334 | **0.9008** | 0.8156 | **`+0.002 分` / MAE `0.208 分`** |

> **单变量控制对比（6 位跨分段明星）**：失焦模糊（`r=3.5`）平均绝对波动从 v2 的 `0.433 分`（极端掉 `-1.19 分`）骤降至 **`0.171 分`**（下降 **60.5%**），而对真实脸型变形（拉宽 `1.25×`）的敏感度从 `0.263 分` 提升至 **`0.366 分`**（远大于模糊波动与单纯提亮 `+0.033 分`），真正做到以五官与脸型结构为核心、不因高清精修虚高或老图糊图吃亏。

### 精修宣传照与精致妆造自动识别解释（[`retouch_detector.py`](retouch_detector.py)）

针对部分高度精修宣传照（零毛孔磨皮、零眼袋/法令纹、均匀蓝底/纯色棚拍柔光）或精致红毯全妆可能给单张照片带来的 `+0.5 ~ 1.2` 分画面红利，仓库新增了基于 MediaPipe 478 点人脸区域分割与二阶拉普拉斯频域取证的轻量检测器（纯 CPU ~8ms/张）：
- **眼部二阶拉普拉斯清晰度硬门控**：严格区分「真高清锐利眼部 + 异常零毛孔平滑面颊」与「失焦模糊 / 低清老图 / 黑白复古胶片」，在 `GaussianBlur r=2.0 / 3.0` 对照测试中实现 **`0/12`（0%）误报率**；
- **两级透明分级提示**：对 `>= 6.8` 分的高分照片自动区分 **`heavy_studio_retouch`（高度精修宣传照）** 与 **`refined_makeup_studio`（精致全妆 / 活动补光）**，并在 `inference_v2.py` 输出 CSV、抖音评论自动回复及 9:16 实测视频画面中自动附带客观解释，避免将精修宣传照红利与日常生图直接混为一谈。

---

### Unibeauty v2 核心架构升级（基础架构）

在 v1 异构双骨干基线之上，v2 版本完成了 5 项核心架构升级，并提供了 **高精度 Teacher (`236.23 MB FP16`)** 与 **超轻量蒸馏 Student (`19.18 MB FP16`)** 双模型形态：

1. **人脸专属预训练基础模型 (`FaRL-Base`)**：将通用视觉主干升级为在 2,000 万图文人脸对上预训练的 `FaRL-Base-Patch16-LAIONFace20M`，位置编码双三次插值适配 `384×384` 高清输入。
2. **5 关键点旋转仿射对齐 + `384×384` 高清分辨率**：使用 `MTCNN` 5 关键点相似变换摆正人脸（10,688 张图像对齐成功率 `99.9%`），并注入 8 维几何比例特征 Token。
3. **拍摄干扰正交解耦分支**：显式建模 `[光照质量, 姿态偏移, 遮挡代理, 年龄代理]` 4 维干扰表征，通过批内交叉协方差正交约束（`z_nuisance ⊥ z_face`）同步输出 **当前照片综合分 `score_10`** 与 **剥离抓拍干扰后的骨相基准分 `bone_score_10`**。
4. **特征层双向交叉注意力融合 + 知识蒸馏**：升级后期分数平均为 `FaRL` 人脸语义 Tokens ↔ `ConvNeXt-Tiny-384` 局部肤质 Tokens 的**双向多头交叉注意力交互**，并向轻量高速 `MobileNetV4-Conv-Medium-384` Student 执行四重蒸馏（特征余弦/MSE + 33-bin 分布 + 综合分 + 骨相分）。
5. **33-bin 连续高斯核分布学习 + 1D EMD 损失**：从 5-bin 升级为 `0.0 ~ 10.0` 步长 `0.3125` 分的 33-bin 连续高斯核概率分布，联合 1D Wasserstein-2 CDF（EMD）与 KL 散度损失优化有序审美分布。

### v1 vs v2 Teacher vs v2 Student 独立测试集对比（`N=1,932`, `2× TTA`）

| 评估指标 | v1 Ensemble (`ConvNeXt+Swin`) | **v2 Teacher (`FaRL+ConvNeXt-384` 交叉注意力)** | v2 Student (`MobileNetV4-384` 蒸馏) |
| :--- | ---: | ---: | ---: |
| **SCUT-FBP5500 `PC` / `MAE`** | 0.9281 / 0.1937 | **0.9408 / 0.1733** (`+0.0127`) | 0.9076 / 0.2168 |
| **MEBeauty 2022 `PC` / `MAE`** | 0.7760 / 0.6870 | **0.7775 / 0.6612** (`+0.0015`) | 0.7006 / 0.7852 |
| **SCUT-FBP-500 `PC` / `MAE`** | 0.9133 / 0.1986 | **0.9389 / 0.1685** (`+0.0256`) | 0.8813 / 0.2214 |
| **CFD 3.0 `PC` / `MAE`** | 0.6772 / 0.4475 | **0.7128 / 0.4048** (`+0.0356`) | 0.3319 / 0.5538 |
| **连续基准平均 `Mean PC`** | 0.8236 | **0.8425 (`+0.0189`)** | 0.7054 |
| **CelebA 二分类 `ROC-AUC`** | 0.9015 | 0.8840 | **0.9083** |
| **GPU 推理延迟 (`2× TTA`)** | — | 31.14 ms/img | **10.02 ms/img (`3.1×` 更快)** |
| **FP16 权重体积** | ~190 MiB (双文件) | 236.23 MB (超出 GitHub 单文件 100 MB 限制) | **19.18 MB (仓库内置)** |

> **实测结论与选型建议**：`v2 Teacher` 在全部 4 个连续颜值基准上全面刷新最佳记录（平均 `PC` 提升 `+0.0189`，`SCUT-FBP5500` 达 `0.9408`，`CFD 3.0` 提升 `+0.0356`）；`v2 Student` 仅 `19.18 MB`、速度提升 `3.1×` 且 `CelebA AUC=0.9083`，但受轻量骨干容量与 14 轮蒸馏限制，小样本域 `CFD 3.0` 与连续 `Mean PC` 仍有明显差距，建议**高精度场景优先使用 `v2 Teacher`（本地离线推理或后续挂载至 GitHub Releases），边缘高速初筛使用内置 `v2 Student` 或 v1 集成权重**。

<p align="center">
  <img src="assets/v2_benchmarks_comparison.png" width="100%" alt="Unibeauty v2 与 v1 评测对比、33-bin 分布及干扰解耦分析"/>
</p>

```bash
# Unibeauty v2 推理（支持 student 内置极速模式 / teacher 高精度模式）
python inference_v2.py \
    --input ./assets/celebrities \
    --ckpt-dir ./checkpoints \
    --mode student \
    --output ./beauty_scores_v2.csv
```

> *注：`unibeauty_v2_teacher_fp16.pt`（236.23 MB）因超过 GitHub 单文件 100 MB 上限未直接提交至 Git 分支，可通过 `build_v2_dataset.py` + `train_unibeauty_v2.py` 在 Colab T4 复现，或后续通过 GitHub Releases / Hugging Face Hub 单独分发。*

---

## 🚀 快速开始（开箱即用，内置双骨干权重）

本仓库已在 `checkpoints/` 目录内置了训练完成的双骨干紧凑权重（单文件约 95 MiB，克隆后无需额外下载即可直接推理）：

```bash
git clone https://github.com/ZhejiangF/Unibeauty.git
cd Unibeauty
pip install -r requirements.txt

# 对单张图片或包含数万张图片的文件夹执行 0-10 分批量打分
# (--auto-crop-face 会自动使用 MTCNN 检测并居中裁剪人脸，适合生活照/半身照)
python inference.py \
    --input ./assets/celebrities \
    --ckpt-dir ./checkpoints \
    --output ./beauty_scores.csv \
    --batch-size 64 \
    --auto-crop-face
```

### 输出 CSV 字段说明

| 字段名 | 范围 | 含义 |
| :--- | :--- | :--- |
| `image_path` | 字符串 | 输入图片路径 |
| `score_10` | **`0.000 ~ 10.000`** | **统一综合颜值评分（核心输出）** |
| `attractive_probability` | `0.0000 ~ 1.0000` | 高吸引力判别概率 |
| `aesthetic_controversy_std` | `0.0000 ~ 5.0000` | `0 ~ 10` 量纲下的审美争议度（预测评分标准差） |
| `dist_5bin` | 5 维概率数组 | 从低到高 5 个审美档位的预测投票概率分布 |

---

## 📁 仓库目录结构

```text
Unibeauty/
├── assets/
│   ├── unibeauty_intro_demo.mp4       # 1080p 原理与全分段名人实测有声解说视频
│   ├── celebrity_score_spectrum.png   # 0.0-10.0 全分段中外名人颜值光谱总览图
│   ├── training_curves.png            # 双骨干训练收敛曲线
│   ├── test_scatter_benchmarks.png    # 四大公开基准测试集散点拟合图
│   └── celebrities/                   # 22 位中外名人裁剪头像与实测评分 CSV
├── checkpoints/
│   ├── unibeauty_convnext_small_best.pt  # ConvNeXt-Small 最佳训练权重
│   └── unibeauty_swin_small_best.pt      # Swin-Small 最佳训练权重
├── unibeauty_model.py                 # UniBeautyNet 核心网络定义
├── inference.py                       # 单图 / 大规模目录 0-10 分批量推理工具
├── build_unified_dataset.py           # 五大公开开源数据集清洗、dHash 去重与统一对齐脚本
├── train_unibeauty.py                 # 异构双骨干多范式训练与 TTA 集成评测脚本
├── generate_visuals.py                # 实验诊断图表绘制脚本
├── colab_training_session.ipynb       # Colab GPU 云端完整训练会话记录 Notebook
├── training_report.json               # 逐轮训练指标与独立测试集完整评测报告
├── test_predictions.csv               # 1,932 张独立测试集逐样本预测明细
└── requirements.txt                   # Python 环境依赖清单
```

---

## 📜 开源协议与伦理声明

- 本项目代码采用 [MIT License](LICENSE) 开源；所引用的公开学术数据集（`SCUT-FBP5500`、`MEBeauty`、`SCUT-FBP`、`CFD 3.0`、`CelebA`）请遵循各自原始发布的非商业学术研究许可条款。
- 模型输出仅反映特定训练数据分布下的二维图像表观美学统计相关性，受拍摄光照、镜头焦段、表情姿态等因素显著影响，请勿将其用于任何带有歧视性或违背公序良俗的场景。
