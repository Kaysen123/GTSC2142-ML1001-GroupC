"""Generate the delivered Chinese experiment report from saved test results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    experiments = Path("experiments")
    scores = pd.read_csv(experiments / "evaluation_results.csv").set_index("model")
    study = pd.read_csv(experiments / "study/comparison.csv").set_index("model")
    labels = {
        "rgb": "多任务 EfficientNet-B0，224 px",
        "mass_only": "仅重量",
        "calories_only": "仅热量",
        "paired_rgb": "配对 RGB",
        "paired_rgbd": "配对 RGB-D",
        "paired_rgbd_ingredients": "配对 RGB-D + 预测食材",
        "rgb_160": "多任务 EfficientNet-B0，160 px",
        "rgb_top50": "Top-50 食材",
        "rgb_top75": "Top-75 食材",
        "resnet18": "ResNet-18",
        "random_forest": "Random Forest",
        "train_mean": "训练集均值",
    }
    columns = ["mass_mae", "mass_rmse", "calories_mae", "calories_rmse", "micro_f1"]
    header = "| 模型 | 重量 MAE (g) | 重量 RMSE (g) | 热量 MAE (kcal) | 热量 RMSE (kcal) | Micro-F1 |\n|---|---:|---:|---:|---:|---:|"

    def row(label, data):
        return "| " + " | ".join([label, *(f"{data.get(col):.3f}" if pd.notna(data.get(col)) else "—"
                                           for col in columns)]) + " |"

    model = scores.loc["efficientnet_b0"]
    depth = study.loc["paired_rgbd"]
    paired_rgb = study.loc["paired_rgb"]
    fusion = study.loc["paired_rgbd_ingredients"]
    text = [
        "# NutriVision AI 实验结果",
        "", "## 产品模型与常数基线（E1）",
        "", "使用 507 张独立 Nutrition5k 顶部测试图。产品模型端到端微调并识别 100 类食材。食材阈值由验证集校准。",
        "", header, row("训练集均值", scores.loc["train_mean"]), row("EfficientNet-B0 产品模型", model),
        "", f"蛋白质、脂肪、碳水 MAE 分别为 {model.protein_mae:.2f}、{model.fat_mae:.2f}、{model.carb_mae:.2f} g。"
        f"食材 Macro-F1 为 {model.macro_f1:.3f}，Precision 为 {model.precision:.3f}，Recall 为 {model.recall:.3f}，mAP 为 {model['map']:.3f}。"
        f"在真实热量大于零的样本中，热量 MAPE 为 {model.calories_mape_pct:.2f}%。mAP 对测试集中有正例的类别取均值。",
        "", "## 控制变量实验（E2–E6）",
        "", "各对照使用冻结预训练 RGB 特征和可训练预测头。分类使用 0.5 阈值。"
        "E2 比较单任务和多任务，E3 比较三种配对输入，E4 比较分辨率，E5 比较食材类别数，E6 比较骨干和 Random Forest。",
        "", header, *(row(labels[name], study.loc[name]) for name in labels),
        "", f"在相同的配对测试样本上，加入深度使重量 MAE 从 {paired_rgb.mass_mae:.2f} g 降至 {depth.mass_mae:.2f} g，"
        f"热量 MAE 从 {paired_rgb.calories_mae:.2f} kcal 降至 {depth.calories_mae:.2f} kcal。"
        f"继续加入预测食材概率后，重量和热量 MAE 分别为 {fusion.mass_mae:.2f} g 和 {fusion.calories_mae:.2f} kcal。",
        "", "原始指标、逐盘预测、训练日志、配置和模型权重均保存在 experiments 或 checkpoints 中。"
        "配对实验使用同一测试样本，划分详情见数据说明。"
    ]
    Path("docs/results.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    models = study.loc[["paired_rgb", "paired_rgbd", "paired_rgbd_ingredients"]]
    for ax, key, label in zip(axes, ("mass_mae", "calories_mae"), ("Weight MAE (g)", "Calories MAE (kcal)")):
        bars = ax.bar(["RGB", "RGB-D", "RGB-D + food"], models[key], color=["#819F95", "#167354", "#A87E45"])
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_ylim(0, models[key].max() * 1.2)
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(experiments / "rgbd_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
