"""
生成 UniBeautyNet 训练收敛曲线与四大连续评分测试集预测拟合散点图。
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

WORK_DIR = "/content/fbp_project"


def plot_diagnostics():
    """绘制训练过程验证集相关系数曲线与独立测试集真实值-预测值散点图。"""
    with open(os.path.join(WORK_DIR, "training_report.json"), encoding="utf-8") as f:
        report = json.load(f)
    df_test = pd.read_csv(os.path.join(WORK_DIR, "test_predictions.csv"))

    # 1. 绘制双骨干训练损失与验证集 PC 收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    colors = {"convnext_small": "#2563eb", "swin_small": "#db2777"}
    labels = {"convnext_small": "ConvNeXt-Small (CNN)", "swin_small": "Swin-Small (ViT)"}

    for tag, hist in report["histories"].items():
        eps = [h["epoch"] for h in hist]
        losses = [h["train_loss"] for h in hist]
        mean_pcs = [h["val_metrics"]["mean_continuous_PC"] for h in hist]
        scut_pcs = [h["val_metrics"]["scut_fbp5500"]["PC"] for h in hist]
        axes[0].plot(eps, losses, marker="o", linewidth=2, color=colors.get(tag), label=labels.get(tag, tag))
        axes[1].plot(eps, scut_pcs, marker="o", linewidth=2, color=colors.get(tag), label=f"{labels.get(tag, tag)} - SCUT5500")
        axes[1].plot(eps, mean_pcs, marker="s", linestyle="--", linewidth=1.8, color=colors.get(tag), alpha=0.75, label=f"{labels.get(tag, tag)} - 4-Bench Mean")

    axes[0].set_title("Multi-Paradigm Training Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Combined Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Pearson Correlation (PC)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pearson r")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    curves_path = os.path.join(WORK_DIR, "training_curves.png")
    plt.savefig(curves_path)
    plt.close(fig)

    # 2. 绘制四大连续公开数据集独立测试集的 Ground Truth vs Ensemble Prediction 散点拟合图
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10), dpi=160)
    ds_configs = [
        ("scut_fbp5500", "SCUT-FBP5500 Test (Scale 1-5)", (1.0, 5.0), "#2563eb"),
        ("mebeauty", "MEBeauty 2022 Test (Scale 1-10)", (1.0, 10.0), "#059669"),
        ("scut_fbp500", "SCUT-FBP-500 Dedup Test (Scale 1-5)", (1.0, 5.0), "#7c3aed"),
        ("cfd3", "Chicago Face DB 3.0 Test (Scale 1-7)", (1.0, 7.0), "#d97706"),
    ]
    for ax, (ds_key, title, lims, col) in zip(axes.flatten(), ds_configs):
        sub = df_test[df_test["dataset"] == ds_key]
        if len(sub) == 0:
            continue
        yt = sub["raw_score"].values
        yp = sub["pred_raw_ensemble"].values
        r_val = pearsonr(yt, yp)[0]
        mae_val = np.mean(np.abs(yt - yp))
        rmse_val = np.sqrt(np.mean((yt - yp) ** 2))

        ax.scatter(yt, yp, alpha=0.45, s=22, color=col, edgecolors="none")
        ax.plot([lims[0], lims[1]], [lims[0], lims[1]], "r--", linewidth=1.6, label="Ideal y = x")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"{title}\nN={len(sub)} | PC={r_val:.4f} | MAE={mae_val:.3f} | RMSE={rmse_val:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Human Ground-Truth Mean Score")
        ax.set_ylabel("UniBeauty-Ensemble Predicted Score")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    plt.tight_layout()
    scatter_path = os.path.join(WORK_DIR, "test_scatter_benchmarks.png")
    plt.savefig(scatter_path)
    plt.close(fig)
    print("可视化图表生成完成:", curves_path, scatter_path)


if __name__ == "__main__":
    plot_diagnostics()
