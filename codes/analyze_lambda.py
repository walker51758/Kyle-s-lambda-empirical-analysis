"""
Lambda数据全面分析脚本
分析内容：
1. 每个股票的lambda正态性检验
2. 每天所有股票的lambda正态性检验
3. 每个股票的lambda稳定性分析（波动性）
4. 市场整体lambda相关性分析（同涨同跌）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, kstest, normaltest
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

import argparse
from pathlib import Path


# 读取数据（支持命令行参数或脚本目录自动查找）
print("=" * 80)
print("读取Lambda数据...")

parser = argparse.ArgumentParser(description='Analyze lambda CSV')
default_path = Path(__file__).resolve().parent / 'lambda_data_24_25(1).csv'
parser.add_argument('-f', '--file', default=str(default_path), help='路径到 lambda_data_24_25.csv')
args = parser.parse_args()
csv_path = Path(args.file)

if not csv_path.exists():
    raise FileNotFoundError(f"找不到 CSV 文件: {csv_path}. 请确认文件存在或使用 -f 指定正确路径。")

df = pd.read_csv(csv_path)
print(f"读取文件: {csv_path}")
print(f"数据shape: {df.shape}")
print(f"日期范围: {df['Date'].min()} 到 {df['Date'].max()}")
print(f"股票数量: {df['SecurityID'].nunique()}")

# 选择要分析的lambda列
lambda_cols = [
    'Kyle1985_Lambda_V1',
    'Aldridge_Lambda_OLS_LR',
    'Aldridge_Lambda_OLS_Trade',
    'Aldridge_Lambda_OLS_LR_Classic',
    'Aldridge_Lambda_Advanced',
    'Aldridge_Lambda_SquareRoot'
]

print(f"\n分析的Lambda指标: {lambda_cols}")

# ============================================================================
# 1. 每个股票的Lambda正态性检验
# ============================================================================
print("\n" + "=" * 80)
print("1. 每个股票的Lambda正态性检验")
print("=" * 80)

stock_normality_results = []

for stock in df['SecurityID'].unique()[:10]:  # 先分析前10只股票作为示例
    stock_data = df[df['SecurityID'] == stock]
    
    for col in lambda_cols:
        values = stock_data[col].dropna()
        
        if len(values) < 3:
            continue
            
        # Shapiro-Wilk检验 (样本量<5000时推荐)
        if len(values) <= 5000:
            sw_stat, sw_pval = shapiro(values)
        else:
            sw_stat, sw_pval = np.nan, np.nan
        
        # Kolmogorov-Smirnov检验
        ks_stat, ks_pval = kstest(values, 'norm', args=(values.mean(), values.std()))
        
        # D'Agostino-Pearson检验
        try:
            dp_stat, dp_pval = normaltest(values)
        except:
            dp_stat, dp_pval = np.nan, np.nan
        
        # 偏度和峰度
        skewness = stats.skew(values)
        kurtosis = stats.kurtosis(values)
        
        # 对数正态检验：对log(values)进行正态性检验
        # 过滤掉负值和零值
        lognorm_sw_pval = np.nan
        lognorm_ks_pval = np.nan
        values_positive = values[values > 0]
        if len(values_positive) >= 3:  # 需要足够的正值样本
            log_values = np.log(values_positive)
            if len(log_values) <= 5000:
                _, lognorm_sw_pval = shapiro(log_values)
            _, lognorm_ks_pval = kstest(log_values, 'norm', args=(log_values.mean(), log_values.std()))
        
        stock_normality_results.append({
            'SecurityID': stock,
            'Lambda': col,
            'N': len(values),
            'Mean': values.mean(),
            'Std': values.std(),
            'Skewness': skewness,
            'Kurtosis': kurtosis,
            'SW_stat': sw_stat,
            'SW_pval': sw_pval,
            'KS_pval': ks_pval,
            'DP_pval': dp_pval,
            'IsNormal_SW': sw_pval > 0.05 if not np.isnan(sw_pval) else None,
            'IsNormal_KS': ks_pval > 0.05,
            'IsNormal_DP': dp_pval > 0.05 if not np.isnan(dp_pval) else None,
            'LogNorm_SW_pval': lognorm_sw_pval,
            'LogNorm_KS_pval': lognorm_ks_pval,
            'IsLogNormal_SW': lognorm_sw_pval > 0.05 if not np.isnan(lognorm_sw_pval) else None,
            'IsLogNormal_KS': lognorm_ks_pval > 0.05 if not np.isnan(lognorm_ks_pval) else None
        })

stock_norm_df = pd.DataFrame(stock_normality_results)
print("\n股票Lambda正态性检验结果（前10只股票示例）:")
print(stock_norm_df[['SecurityID', 'Lambda', 'N', 'SW_pval', 'KS_pval', 'DP_pval', 
                      'IsNormal_SW', 'LogNorm_SW_pval', 'IsLogNormal_SW', 'Skewness', 'Kurtosis']].to_string())

# 统计正态性和对数正态性比例
print("\n各Lambda指标的正态性比例（Shapiro-Wilk, p>0.05）:")
for col in lambda_cols:
    subset = stock_norm_df[stock_norm_df['Lambda'] == col]
    normal_pct = subset['IsNormal_SW'].mean() * 100
    
    # 计算对数正态时，只统计有效值（排除nan）
    lognormal_valid = subset['IsLogNormal_SW'].dropna()
    if len(lognormal_valid) > 0:
        lognormal_pct = lognormal_valid.mean() * 100
        lognormal_n = len(lognormal_valid)
        total_n = len(subset)
        print(f"  {col}:")
        print(f"    正态分布: {normal_pct:.1f}%")
        print(f"    对数正态分布: {lognormal_pct:.1f}% (有效样本: {lognormal_n}/{total_n})")
    else:
        print(f"  {col}:")
        print(f"    正态分布: {normal_pct:.1f}%")
        print(f"    对数正态分布: N/A (包含负值，无法计算)")

# 保存详细结果
stock_norm_df.to_csv('lambda_stock_normality_test.csv', index=False, encoding='utf-8-sig')

# ============================================================================
# 2. 每天所有股票的Lambda正态性检验
# ============================================================================
print("\n" + "=" * 80)
print("2. 每天所有股票的Lambda正态性检验")
print("=" * 80)

daily_normality_results = []

for date in df['Date'].unique()[:20]:  # 先分析前20个交易日作为示例
    daily_data = df[df['Date'] == date]
    
    for col in lambda_cols:
        values = daily_data[col].dropna()
        
        if len(values) < 3:
            continue
        
        # Shapiro-Wilk检验
        if len(values) <= 5000:
            sw_stat, sw_pval = shapiro(values)
        else:
            sw_stat, sw_pval = np.nan, np.nan
        
        # KS检验
        ks_stat, ks_pval = kstest(values, 'norm', args=(values.mean(), values.std()))
        
        # 偏度峰度
        skewness = stats.skew(values)
        kurtosis = stats.kurtosis(values)
        
        # 对数正态检验
        # 过滤掉负值和零值
        lognorm_sw_pval = np.nan
        lognorm_ks_pval = np.nan
        values_positive = values[values > 0]
        if len(values_positive) >= 3:  # 需要足够的正值样本
            log_values = np.log(values_positive)
            if len(log_values) <= 5000:
                _, lognorm_sw_pval = shapiro(log_values)
            _, lognorm_ks_pval = kstest(log_values, 'norm', args=(log_values.mean(), log_values.std()))
        
        daily_normality_results.append({
            'Date': date,
            'Lambda': col,
            'N': len(values),
            'Mean': values.mean(),
            'Std': values.std(),
            'Skewness': skewness,
            'Kurtosis': kurtosis,
            'SW_pval': sw_pval,
            'KS_pval': ks_pval,
            'IsNormal_SW': sw_pval > 0.05 if not np.isnan(sw_pval) else None,
            'IsNormal_KS': ks_pval > 0.05,
            'LogNorm_SW_pval': lognorm_sw_pval,
            'LogNorm_KS_pval': lognorm_ks_pval,
            'IsLogNormal_SW': lognorm_sw_pval > 0.05 if not np.isnan(lognorm_sw_pval) else None,
            'IsLogNormal_KS': lognorm_ks_pval > 0.05 if not np.isnan(lognorm_ks_pval) else None
        })

daily_norm_df = pd.DataFrame(daily_normality_results)
print("\n每日Lambda正态性检验结果（前20个交易日示例）:")
print(daily_norm_df[['Date', 'Lambda', 'N', 'SW_pval', 'KS_pval', 
                      'IsNormal_SW', 'LogNorm_SW_pval', 'IsLogNormal_SW', 'Skewness', 'Kurtosis']].head(20).to_string())

# 统计正态性和对数正态性比例
print("\n各Lambda指标每日横截面的正态性比例（Shapiro-Wilk, p>0.05）:")
for col in lambda_cols:
    subset = daily_norm_df[daily_norm_df['Lambda'] == col]
    normal_pct = subset['IsNormal_SW'].mean() * 100
    
    # 计算对数正态时，只统计有效值（排除nan）
    lognormal_valid = subset['IsLogNormal_SW'].dropna()
    if len(lognormal_valid) > 0:
        lognormal_pct = lognormal_valid.mean() * 100
        lognormal_n = len(lognormal_valid)
        total_n = len(subset)
        print(f"  {col}:")
        print(f"    正态分布: {normal_pct:.1f}%")
        print(f"    对数正态分布: {lognormal_pct:.1f}% (有效样本: {lognormal_n}/{total_n})")
    else:
        print(f"  {col}:")
        print(f"    正态分布: {normal_pct:.1f}%")
        print(f"    对数正态分布: N/A (包含负值，无法计算)")

daily_norm_df.to_csv('lambda_daily_normality_test.csv', index=False, encoding='utf-8-sig')

# ============================================================================
# 3. 每个股票的Lambda稳定性分析
# ============================================================================
print("\n" + "=" * 80)
print("3. 每个股票的Lambda稳定性分析（波动性）")
print("=" * 80)

stability_results = []

for stock in df['SecurityID'].unique():
    stock_data = df[df['SecurityID'] == stock].sort_values('Date')
    
    for col in lambda_cols:
        values = stock_data[col].dropna()
        
        if len(values) < 2:
            continue
        
        # 计算稳定性指标
        mean_val = values.mean()
        std_val = values.std()
        cv = std_val / abs(mean_val) if mean_val != 0 else np.inf  # 变异系数
        
        # 计算日变化率
        pct_change = values.pct_change().dropna()
        
        stability_results.append({
            'SecurityID': stock,
            'Lambda': col,
            'N': len(values),
            'Mean': mean_val,
            'Std': std_val,
            'CV': cv,  # 变异系数，越小越稳定
            'Min': values.min(),
            'Max': values.max(),
            'Range': values.max() - values.min(),
            'Range_pct': (values.max() - values.min()) / abs(mean_val) * 100 if mean_val != 0 else np.inf,
            'Avg_PctChange': pct_change.mean() if len(pct_change) > 0 else np.nan,
            'Std_PctChange': pct_change.std() if len(pct_change) > 0 else np.nan,
            'Max_PctChange': pct_change.abs().max() if len(pct_change) > 0 else np.nan
        })

stability_df = pd.DataFrame(stability_results)
print("\nLambda稳定性分析结果（前20只股票）:")
print(stability_df[['SecurityID', 'Lambda', 'Mean', 'CV', 'Range_pct', 
                     'Std_PctChange', 'Max_PctChange']].head(20).to_string())

# 分类稳定性
print("\n稳定性分类（按变异系数CV）:")
for col in lambda_cols:
    subset = stability_df[stability_df['Lambda'] == col]
    cv_median = subset['CV'].median()
    cv_mean = subset['CV'].mean()
    
    # 排除异常值后的统计
    cv_clean = subset[subset['CV'] < subset['CV'].quantile(0.95)]['CV']
    
    print(f"\n{col}:")
    print(f"  中位CV: {cv_median:.3f}")
    print(f"  平均CV: {cv_mean:.3f}")
    print(f"  平均CV(去除5%异常值): {cv_clean.mean():.3f}")
    print(f"  稳定(CV<0.5): {(subset['CV'] < 0.5).sum()} 只 ({(subset['CV'] < 0.5).mean()*100:.1f}%)")
    print(f"  中等(0.5<=CV<1): {((subset['CV'] >= 0.5) & (subset['CV'] < 1)).sum()} 只")
    print(f"  波动(CV>=1): {(subset['CV'] >= 1).sum()} 只 ({(subset['CV'] >= 1).mean()*100:.1f}%)")

stability_df.to_csv('lambda_stability_analysis.csv', index=False, encoding='utf-8-sig')

# ============================================================================
# 4. 市场整体Lambda相关性分析（同涨同跌）
# ============================================================================
print("\n" + "=" * 80)
print("4. 市场整体Lambda相关性分析（同涨同跌）")
print("=" * 80)

# 构建每日Lambda的宽表（每列是一只股票）
for col in lambda_cols:
    print(f"\n分析 {col}:")
    
    # 透视表：日期 x 股票
    pivot_df = df.pivot(index='Date', columns='SecurityID', values=col)
    
    # 计算日变化率
    pct_change_df = pivot_df.pct_change().dropna()
    
    # 计算相关性矩阵
    corr_matrix = pct_change_df.corr()
    
    # 去除对角线（自相关=1）
    corr_values = corr_matrix.values
    mask = np.triu(np.ones_like(corr_values, dtype=bool), k=1)
    corr_flat = corr_values[mask].flatten()
    corr_flat = corr_flat[~np.isnan(corr_flat)]
    
    print(f"  股票对数: {len(corr_flat)}")
    print(f"  平均相关系数: {corr_flat.mean():.4f}")
    print(f"  中位相关系数: {np.median(corr_flat):.4f}")
    print(f"  相关系数标准差: {corr_flat.std():.4f}")
    print(f"  正相关比例: {(corr_flat > 0).mean()*100:.1f}%")
    print(f"  强正相关(r>0.5)比例: {(corr_flat > 0.5).mean()*100:.1f}%")
    print(f"  负相关比例: {(corr_flat < 0).mean()*100:.1f}%")
    print(f"  强负相关(r<-0.5)比例: {(corr_flat < -0.5).mean()*100:.1f}%")
    
    # 计算每日的"市场lambda"（所有股票的中位数/均值）
    market_lambda_median = pivot_df.median(axis=1)
    market_lambda_mean = pivot_df.mean(axis=1)
    
    # 计算市场lambda的变化趋势
    market_pct_change_median = market_lambda_median.pct_change().dropna()
    market_pct_change_mean = market_lambda_mean.pct_change().dropna()
    
    print(f"\n  市场整体Lambda统计（中位数）:")
    print(f"    均值: {market_lambda_median.mean():.6f}")
    print(f"    标准差: {market_lambda_median.std():.6f}")
    print(f"    变异系数: {market_lambda_median.std()/market_lambda_median.mean():.4f}")
    
    # 计算个股与市场的相关性
    individual_market_corr = []
    for stock in pct_change_df.columns:
        stock_changes = pct_change_df[stock].dropna()
        if len(stock_changes) > 10:
            corr = stock_changes.corr(market_pct_change_median.loc[stock_changes.index])
            if not np.isnan(corr):
                individual_market_corr.append(corr)
    
    print(f"\n  个股Lambda与市场Lambda的相关性:")
    print(f"    平均相关系数: {np.mean(individual_market_corr):.4f}")
    print(f"    中位相关系数: {np.median(individual_market_corr):.4f}")
    print(f"    与市场正相关的股票: {(np.array(individual_market_corr) > 0).sum()} 只 ({(np.array(individual_market_corr) > 0).mean()*100:.1f}%)")
    
    # 保存市场lambda时间序列
    market_lambda_df = pd.DataFrame({
        'Date': market_lambda_median.index,
        'Market_Lambda_Median': market_lambda_median.values,
        'Market_Lambda_Mean': market_lambda_mean.values
    })
    market_lambda_df.to_csv(f'market_lambda_{col}.csv', index=False, encoding='utf-8-sig')

# ============================================================================
# 5. 可视化分析
# ============================================================================
print("\n" + "=" * 80)
print("5. 生成可视化图表...")
print("=" * 80)

# 5.1 正态性Q-Q图（选取几只代表性股票）
sample_stocks = df['SecurityID'].unique()[:4]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Lambda分布的Q-Q图（正态性检验）', fontsize=14, fontweight='bold')

for idx, stock in enumerate(sample_stocks):
    stock_data = df[df['SecurityID'] == stock]['Kyle1985_Lambda_V1'].dropna()
    stats.probplot(stock_data, dist="norm", plot=axes[idx//2, idx%2])
    axes[idx//2, idx%2].set_title(f'{stock}')
    axes[idx//2, idx%2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lambda_qq_plots.png', dpi=300, bbox_inches='tight')
print("已保存: lambda_qq_plots.png")

# 5.2 Lambda稳定性可视化（时间序列）
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('代表性股票的Lambda时间序列（稳定性）', fontsize=14, fontweight='bold')

for idx, stock in enumerate(sample_stocks):
    stock_data = df[df['SecurityID'] == stock].sort_values('Date')
    ax = axes[idx//2, idx%2]
    
    for col in lambda_cols[:2]:  # 只画前两个lambda
        ax.plot(stock_data['Date'], stock_data[col], marker='o', markersize=3, 
                label=col.replace('Aldridge_Lambda_', '').replace('Kyle1985_Lambda_', 'Kyle_'), 
                alpha=0.7)
    
    ax.set_title(f'{stock}')
    ax.set_xlabel('日期')
    ax.set_ylabel('Lambda值')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    # 优化日期显示：只显示部分刻度
    dates = stock_data['Date'].values
    if len(dates) > 10:
        step = len(dates) // 8
        ax.set_xticks(range(0, len(dates), step))
        ax.set_xticklabels([dates[i] for i in range(0, len(dates), step)], rotation=45, ha='right')

plt.tight_layout()
plt.savefig('lambda_stability_timeseries.png', dpi=300, bbox_inches='tight')
print("已保存: lambda_stability_timeseries.png")

# 5.3 Lambda相关性热力图
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Lambda相关性热力图（前20只股票）', fontsize=14, fontweight='bold')

for idx, col in enumerate(lambda_cols):
    pivot_df = df.pivot(index='Date', columns='SecurityID', values=col)
    pct_change_df = pivot_df.pct_change().dropna()
    
    # 只取前20只股票
    subset = pct_change_df.iloc[:, :20]
    corr_matrix = subset.corr()
    
    row, col_idx = divmod(idx, 3)
    ax = axes[row, col_idx]
    sns.heatmap(corr_matrix, cmap='RdBu_r', center=0, vmin=-1, vmax=1, 
                square=True, ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title(col.replace('Aldridge_Lambda_', '').replace('Kyle1985_Lambda_', 'Kyle_'))

plt.tight_layout()
plt.savefig('lambda_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("已保存: lambda_correlation_heatmap.png")

# 5.4 Lambda分布直方图（正态性可视化）- 整体混合分布
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Lambda分布直方图（全市场所有数据混合）', fontsize=14, fontweight='bold')

for idx, col in enumerate(lambda_cols):
    values = df[col].dropna()
    row, col_idx = divmod(idx, 3)
    ax = axes[row, col_idx]
    
    # 计算合适的bin数（使用Freedman-Diaconis规则）
    q75, q25 = np.percentile(values, [75, 25])
    iqr = q75 - q25
    bin_width = 2 * iqr / (len(values) ** (1/3))
    n_bins = int((values.max() - values.min()) / bin_width) if bin_width > 0 else 150
    n_bins = min(max(n_bins, 80), 300)  # 限制在80-300之间，增加细致度
    
    # 直方图
    counts, bins, patches = ax.hist(values, bins=n_bins, density=True, alpha=0.6, 
                                     color='steelblue', edgecolor='white', linewidth=0.5)
    
    # 拟合正态分布曲线
    mu, sigma = values.mean(), values.std()
    x = np.linspace(values.min(), values.max(), 500)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2.5, label='正态分布拟合', zorder=10)

    # 拟合对数正态分布曲线 (绿色虚线)
    try:
        # 对数正态要求数据为正，过滤掉负值和零值
        values_positive = values[values > 0]
        
        if len(values_positive) >= 10:  # 需要足够的样本
            # 拟合对数正态分布（只用正值）
            shape, loc, scale = stats.lognorm.fit(values_positive, floc=0)  # floc=0 标准对数正态
            
            # 绘制拟合曲线（只在正值范围）
            x_positive = x[x > 0]
            if len(x_positive) > 0:
                ax.plot(x_positive, stats.lognorm.pdf(x_positive, shape, loc, scale), 
                        'g--', linewidth=2.5, label=f'对数正态拟合(n={len(values_positive)})', zorder=11)
    except Exception as e:
        print(f"无法拟合对数正态分布 ({col}): {e}")
    
    # 计算偏度和峰度
    skewness = stats.skew(values)
    kurtosis = stats.kurtosis(values)
    
    # 限制X轴范围：去除极端异常值，使主要分布区域放大
    # 使用99%分位数作为X轴上限，去除1%极端值
    x_min = values.min()
    x_max = np.percentile(values, 99)  # 99分位数
    ax.set_xlim(x_min, x_max)
    
    ax.set_title(f"{col.replace('Aldridge_Lambda_', '').replace('Kyle1985_Lambda_', 'Kyle_')}\n"
                 f"μ={mu:.6f}, σ={sigma:.6f}, 偏度={skewness:.2f}, 峰度={kurtosis:.2f}", fontsize=10)
    ax.set_xlabel('Lambda值')
    ax.set_ylabel('概率密度')
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('lambda_distribution_histograms.png', dpi=300, bbox_inches='tight')
print("已保存: lambda_distribution_histograms.png")

# 5.4B Lambda横截面分布（选某一天）
print("\n生成横截面分布图（某一天所有股票）...")
sample_date = df['Date'].unique()[len(df['Date'].unique())//2]  # 选中间的日期

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(f'Lambda横截面分布（日期: {sample_date}，所有股票）', fontsize=14, fontweight='bold')

for idx, col in enumerate(lambda_cols):
    daily_data = df[df['Date'] == sample_date]
    values = daily_data[col].dropna()
    row, col_idx = divmod(idx, 3)
    ax = axes[row, col_idx]
    
    if len(values) < 3:
        ax.text(0.5, 0.5, '数据不足', ha='center', va='center', transform=ax.transAxes)
        continue
    
    # 计算bin数
    q75, q25 = np.percentile(values, [75, 25])
    iqr = q75 - q25
    bin_width = 2 * iqr / (len(values) ** (1/3))
    n_bins = int((values.max() - values.min()) / bin_width) if bin_width > 0 else 60
    n_bins = min(max(n_bins, 50), 150)  # 限制在50-150之间
    
    # 直方图
    ax.hist(values, bins=n_bins, density=True, alpha=0.6, color='coral', edgecolor='white', linewidth=0.5)
    
    # 拟合曲线
    mu, sigma = values.mean(), values.std()
    x = np.linspace(values.min(), values.max(), 300)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='正态拟合')
    
    # 对数正态拟合
    values_positive = values[values > 0]
    if len(values_positive) >= 10:
        shape, loc, scale = stats.lognorm.fit(values_positive, floc=0)
        x_pos = x[x > 0]
        ax.plot(x_pos, stats.lognorm.pdf(x_pos, shape, loc, scale), 'g--', linewidth=2, label='对数正态拟合')
    
    # 限制X轴范围
    x_min = values.min()
    x_max = np.percentile(values, 99)
    ax.set_xlim(x_min, x_max)
    
    ax.set_title(f"{col.replace('Aldridge_Lambda_', '').replace('Kyle1985_Lambda_', 'Kyle_')}\nn={len(values)}")
    ax.set_xlabel('Lambda值')
    ax.set_ylabel('概率密度')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lambda_distribution_crosssection.png', dpi=300, bbox_inches='tight')
print("已保存: lambda_distribution_crosssection.png")

# 5.4C Lambda时序分布（选某只股票）
print("\n生成时序分布图（某只股票所有日期）...")
sample_stock = df['SecurityID'].unique()[0]  # 选第一只股票

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(f'Lambda时序分布（股票: {sample_stock}，所有日期）', fontsize=14, fontweight='bold')

for idx, col in enumerate(lambda_cols):
    stock_data = df[df['SecurityID'] == sample_stock]
    values = stock_data[col].dropna()
    row, col_idx = divmod(idx, 3)
    ax = axes[row, col_idx]
    
    if len(values) < 3:
        ax.text(0.5, 0.5, '数据不足', ha='center', va='center', transform=ax.transAxes)
        continue
    
    # 计算bin数
    q75, q25 = np.percentile(values, [75, 25])
    iqr = q75 - q25
    bin_width = 2 * iqr / (len(values) ** (1/3))
    n_bins = int((values.max() - values.min()) / bin_width) if bin_width > 0 else 60
    n_bins = min(max(n_bins, 50), 150)  # 限制在50-150之间
    
    # 直方图
    ax.hist(values, bins=n_bins, density=True, alpha=0.6, color='lightseagreen', edgecolor='white', linewidth=0.5)
    
    # 拟合曲线
    mu, sigma = values.mean(), values.std()
    x = np.linspace(values.min(), values.max(), 300)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='正态拟合')
    
    # 对数正态拟合
    values_positive = values[values > 0]
    if len(values_positive) >= 10:
        shape, loc, scale = stats.lognorm.fit(values_positive, floc=0)
        x_pos = x[x > 0]
        ax.plot(x_pos, stats.lognorm.pdf(x_pos, shape, loc, scale), 'g--', linewidth=2, label='对数正态拟合')
    
    # 限制X轴范围
    x_min = values.min()
    x_max = np.percentile(values, 99)
    ax.set_xlim(x_min, x_max)
    
    ax.set_title(f"{col.replace('Aldridge_Lambda_', '').replace('Kyle1985_Lambda_', 'Kyle_')}\nn={len(values)}")
    ax.set_xlabel('Lambda值')
    ax.set_ylabel('概率密度')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lambda_distribution_timeseries.png', dpi=300, bbox_inches='tight')
print("已保存: lambda_distribution_timeseries.png")

# 5.5 市场整体Lambda走势
for col in lambda_cols:
    pivot_df = df.pivot(index='Date', columns='SecurityID', values=col)
    market_lambda_median = pivot_df.median(axis=1)
    market_lambda_mean = pivot_df.mean(axis=1)
    std_values = pivot_df.std(axis=1)
    
    plt.figure(figsize=(14, 6))
    # plot median and mean
    plt.plot(market_lambda_median.index, market_lambda_median.values, label='Median', linewidth=2)
    plt.plot(market_lambda_mean.index, market_lambda_mean.values, label='Mean', linewidth=1.5, alpha=0.8)
    # fill ±1 standard deviation around the mean
    plt.fill_between(std_values.index, 
                     market_lambda_mean.values - std_values.values,
                     market_lambda_mean.values + std_values.values,
                     alpha=0.2, label='±1标准差')
    
    # 优化日期显示
    dates = market_lambda_median.index
    if len(dates) > 15:
        step = max(1, len(dates) // 12)
        plt.xticks([dates[i] for i in range(0, len(dates), step)], rotation=45, ha='right')
    else:
        plt.xticks(rotation=45, ha='right')
    
    plt.title(f"市场整体{col}走势", fontsize=14, fontweight='bold')
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('Lambda值', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename = f"market_lambda_trend_{col}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"已保存: {filename}")
    plt.close()

print("\n" + "=" * 80)
print("分析完成！")
print("=" * 80)
print("\n生成的文件:")
print("  1. lambda_stock_normality_test.csv - 个股正态性检验详细结果")
print("  2. lambda_daily_normality_test.csv - 每日横截面正态性检验结果")
print("  3. lambda_stability_analysis.csv - 个股稳定性分析结果")
print("  4. market_lambda_*.csv - 市场整体lambda时间序列")
print("  5. lambda_qq_plots.png - Q-Q图")
print("  6. lambda_stability_timeseries.png - 稳定性时间序列图")
print("  7. lambda_correlation_heatmap.png - 相关性热力图")
print("  8. lambda_distribution_histograms.png - 分布直方图")
print("  9. market_lambda_trend_*.png - 市场lambda走势图")
