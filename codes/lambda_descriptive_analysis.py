import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


"""
对 lambda_data_24_25.csv 做描述性统计和可视化，输出论文友好的表格与图片。

假定 CSV 列包括（已从示例确认）：
- SecurityID
- Kyle1985_Lambda_V1, Kyle1985_Lambda_V2, Kyle1985_Lambda_V3
- Kyle1985_Sigma0, Kyle1985_Sigma0_Return, Kyle1985_SigmaU2
- Kyle1985_InfoAsymmetry, Kyle1985_NoiseIntensity
- Aldridge_Lambda_OLS_LR 及其 OLS 统计量
- Aldridge_Lambda_OLS_Trade 及其 OLS 统计量
- Aldridge_Lambda_OLS_LR_Classic 及其 OLS 统计量
- Date, Source_File

运行方式：
在当前项目根目录（与 lambda_data 文件夹同级）下：
    python lambda_descriptive_analysis.py
"""


# 全局参数
DATA_PATH = os.path.join("lambda_data", "lambda_data_24_25.csv")
OUTPUT_DIR = "storage/lambda_descriptive_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def read_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    # 解析日期
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # 去除完全缺失的行（对主要 λ 指标）
    main_lambda_cols = [
        "Kyle1985_Lambda_V3",
        "Aldridge_Lambda_OLS_LR",
        "Aldridge_Lambda_OLS_Trade",
        "Aldridge_Lambda_OLS_LR_Classic",
    ]
    existing = [c for c in main_lambda_cols if c in df.columns]
    df = df.dropna(subset=existing, how="all")

    return df


def describe_lambda_levels(df: pd.DataFrame) -> None:
    """全样本水平上的 λ 描述性统计。"""
    lambda_cols = [
        "Kyle1985_Lambda_V1",
        "Kyle1985_Lambda_V2",
        "Kyle1985_Lambda_V3",
        "Aldridge_Lambda_OLS_LR",
        "Aldridge_Lambda_OLS_Trade",
        "Aldridge_Lambda_OLS_LR_Classic",
    ]
    lambda_cols = [c for c in lambda_cols if c in df.columns]

    desc = df[lambda_cols].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
    desc = desc.rename(
        columns={
            "count": "N",
            "mean": "Mean",
            "std": "Std",
            "min": "Min",
            "10%": "P10",
            "25%": "P25",
            "50%": "Median",
            "75%": "P75",
            "90%": "P90",
            "max": "Max",
        }
    )

    desc_path = os.path.join(OUTPUT_DIR, "lambda_descriptive_stats_all.csv")
    desc.to_csv(desc_path, encoding="utf-8-sig")
    print(f"全样本 λ 描述性统计已保存至: {desc_path}")


def daily_cross_section_stats(df: pd.DataFrame) -> None:
    """基于日度截面均值的时间序列与描述性统计。"""
    if "Date" not in df.columns:
        print("Data has no Date column; skip daily stats.")
        return

    lambda_cols = [
        "Kyle1985_Lambda_V3",
        "Aldridge_Lambda_OLS_LR",
        "Aldridge_Lambda_OLS_Trade",
        "Aldridge_Lambda_OLS_LR_Classic",
    ]
    lambda_cols = [c for c in lambda_cols if c in df.columns]

    daily_mean = df.groupby("Date")[lambda_cols].mean()

    # 描述性统计
    desc_daily = daily_mean.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
    desc_daily = desc_daily.rename(
        columns={
            "count": "TradingDays",
            "mean": "Mean",
            "std": "Std",
            "min": "Min",
            "10%": "P10",
            "25%": "P25",
            "50%": "Median",
            "75%": "P75",
            "90%": "P90",
            "max": "Max",
        }
    )
    path_daily = os.path.join(OUTPUT_DIR, "lambda_descriptive_stats_daily_mean.csv")
    desc_daily.to_csv(path_daily, encoding="utf-8-sig")
    print(f"日度截面均值描述性统计已保存至: {path_daily}")

    # 时间序列图
    plt.style.use("seaborn-v0_8")
    sns.set(font_scale=1.1)

    plt.figure(figsize=(10, 6))
    for col in lambda_cols:
        plt.plot(daily_mean.index, daily_mean[col], label=col)
    plt.xlabel("Date")
    plt.ylabel("Daily cross-sectional mean of λ")
    plt.title("Time series of daily average λ (cross-sectional means)")
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, "lambda_daily_mean_timeseries.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"日度 λ 均值时间序列图已保存至: {fig_path}")


def lambda_distributions(df: pd.DataFrame) -> None:
    """各 λ 指标的一维分布（直方图+核密度）。"""
    plt.style.use("seaborn-v0_8")
    sns.set(font_scale=1.1)

    lambda_cols = [
        "Kyle1985_Lambda_V3",
        "Aldridge_Lambda_OLS_LR",
        "Aldridge_Lambda_OLS_Trade",
        "Aldridge_Lambda_OLS_LR_Classic",
    ]
    lambda_cols = [c for c in lambda_cols if c in df.columns]

    for col in lambda_cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col].dropna(), kde=True, bins=50)
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        fig_path = os.path.join(OUTPUT_DIR, f"{col}_distribution.png")
        plt.savefig(fig_path, dpi=300)
        plt.close()
        print(f"{col} 分布图已保存至: {fig_path}")


def lambda_correlations(df: pd.DataFrame) -> None:
    """不同 λ 指标之间的相关性矩阵及其热力图。"""
    lambda_cols = [
        "Kyle1985_Lambda_V1",
        "Kyle1985_Lambda_V2",
        "Kyle1985_Lambda_V3",
        "Aldridge_Lambda_OLS_LR",
        "Aldridge_Lambda_OLS_Trade",
        "Aldridge_Lambda_OLS_LR_Classic",
    ]
    lambda_cols = [c for c in lambda_cols if c in df.columns]

    corr_mat = df[lambda_cols].corr()
    corr_path = os.path.join(OUTPUT_DIR, "lambda_correlation_matrix.csv")
    corr_mat.to_csv(corr_path, encoding="utf-8-sig")
    print(f"λ 相关系数矩阵已保存至: {corr_path}")

    plt.style.use("seaborn-v0_8")
    sns.set(font_scale=1.0)

    plt.figure(figsize=(7, 6))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation matrix of λ measures")
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, "lambda_correlation_heatmap.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"λ 相关性热力图已保存至: {fig_path}")


def by_size_or_other(df: pd.DataFrame) -> None:
    """如果后续加入市值/Amihud/换手率列，可在此扩展分组统计或散点图。

    目前 CSV 中尚未包含这些列，因此预留接口，方便以后扩展。
    """
    pass


def write_text_summary(df: pd.DataFrame) -> None:
    """输出一个简单的文字摘要草稿，方便直接用于论文中的描述。"""
    lambda_cols = [
        "Kyle1985_Lambda_V1",
        "Aldridge_Lambda_OLS_LR",
        "Aldridge_Lambda_OLS_Trade",
        "Aldridge_Lambda_OLS_LR_Classic",
    ]
    lambda_cols = [c for c in lambda_cols if c in df.columns]

    desc = df[lambda_cols].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T

    corr_mat = df[lambda_cols].corr()

    lines = []
    lines.append("【λ 指标的整体分布特征（原始样本）】\n")
    lines.append(desc.to_string())
    lines.append("\n\n【不同 λ 指标之间的相关性】\n")
    lines.append(corr_mat.to_string())
    lines.append(
        "\n\n说明：上述表格可用于论文中描述四类 λ 指标的量级、波动程度以及相互之间的一致性。"
    )

    out_path = os.path.join(OUTPUT_DIR, "lambda_descriptive_summary.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"文字摘要草稿已保存至: {out_path}")


def main() -> None:
    df = read_and_clean()
    print(f"读入样本规模：{len(df)} 行, {df['SecurityID'].nunique()} 只股票")

    describe_lambda_levels(df)
    daily_cross_section_stats(df)
    lambda_distributions(df)
    lambda_correlations(df)
    by_size_or_other(df)
    write_text_summary(df)

    print(f"全部分析完成，结果输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
