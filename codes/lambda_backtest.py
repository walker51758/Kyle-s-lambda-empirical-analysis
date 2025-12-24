"""
Lambda因子分组回测框架
======================
基于已有的lambda_data目录下的CSV文件进行分组回测
支持:
- 多个lambda因子的分组回测
- IC/RankIC分析
- 分组收益率对比
- 多空收益分析
- 综合可视化报告

数据来源: lambda_data/*.csv
因子字段: Kyle1985_Lambda_V1, Aldridge_Lambda_OLS_LR, 等
收益计算: 使用米筐数据获取次日收益率
"""

import rqdatac
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from datetime import datetime, timedelta
from scipy import stats
import warnings
import os
import glob

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 第一部分: 数据加载模块
# ============================================================================

class LambdaDataLoader:
    """Lambda数据加载器"""
    
    def __init__(self, data_dir='lambda_data'):
        """
        初始化数据加载器
        
        参数:
            data_dir: str, lambda数据目录路径
        """
        self.data_dir = data_dir
        self.lambda_data = None
        
    def load_all_data(self):
        """
        加载所有lambda CSV文件并合并
        
        返回:
            pd.DataFrame: 合并后的数据,包含所有日期
        """
        print(f"正在加载 {self.data_dir} 目录下的所有CSV文件...")
        
        csv_files = glob.glob(os.path.join(self.data_dir, 'lambdaResult*.csv'))
        
        if len(csv_files) == 0:
            print(f"⚠ 警告: 在 {self.data_dir} 目录下未找到lambdaResult*.csv文件")
            return None
        
        print(f"找到 {len(csv_files)} 个CSV文件")
        
        dfs = []
        for file in sorted(csv_files):
            try:
                df = pd.read_csv(file)
                # 确保Date列为日期格式
                df['Date'] = pd.to_datetime(df['Date'])
                dfs.append(df)
                print(f"  ✓ 加载: {os.path.basename(file)} ({len(df)} 行)")
            except Exception as e:
                print(f"  ✗ 加载失败: {os.path.basename(file)} - {str(e)}")
        
        if len(dfs) == 0:
            print("⚠ 没有成功加载任何文件")
            return None
        
        # 合并所有数据
        self.lambda_data = pd.concat(dfs, ignore_index=True)
        
        # 数据清洗
        self.lambda_data = self.lambda_data.sort_values('Date')
        print(f"\n✓ 数据加载完成:")
        print(f"  总记录数: {len(self.lambda_data)}")
        print(f"  日期范围: {self.lambda_data['Date'].min()} 至 {self.lambda_data['Date'].max()}")
        print(f"  股票数量: {self.lambda_data['SecurityID'].nunique()}")
        print(f"  可用因子列: {[col for col in self.lambda_data.columns if 'Lambda' in col or 'lambda' in col]}")
        
        return self.lambda_data
    
    def get_factor_on_date(self, date, factor_name):
        """
        获取指定日期的因子值
        
        参数:
            date: str or datetime, 日期
            factor_name: str, 因子列名
            
        返回:
            pd.Series: 因子值, index为股票代码
        """
        if self.lambda_data is None:
            print("⚠ 请先调用 load_all_data() 加载数据")
            return None
        
        date = pd.to_datetime(date)
        
        # 筛选指定日期的数据
        date_data = self.lambda_data[self.lambda_data['Date'] == date]
        
        if len(date_data) == 0:
            return None
        
        # 检查因子列是否存在
        if factor_name not in date_data.columns:
            print(f"⚠ 因子 {factor_name} 不存在于数据中")
            return None
        
        # 返回因子值
        factor_series = date_data.set_index('SecurityID')[factor_name]
        
        # 过滤无效值
        factor_series = factor_series.replace([np.inf, -np.inf], np.nan)
        factor_series = factor_series.dropna()
        
        # 转换股票代码格式 (600000 -> 600000.XSHG, 000001 -> 000001.XSHE)
        factor_series.index = factor_series.index.map(self._convert_stock_code)
        
        return factor_series
    
    @staticmethod
    def _convert_stock_code(code):
        """
        转换股票代码格式
        
        参数:
            code: str or int, 股票代码 (如 '600000' 或 600000)
            
        返回:
            str: 米筐格式代码 (如 '600000.XSHG')
        """
        code_str = str(code).zfill(6)
        
        if code_str.startswith('6'):
            return f"{code_str}.XSHG"
        elif code_str.startswith(('0', '3')):
            return f"{code_str}.XSHE"
        else:
            return code_str
    
    def get_available_dates(self):
        """
        获取所有可用的日期列表
        
        返回:
            list: 日期列表
        """
        if self.lambda_data is None:
            return []
        
        return sorted(self.lambda_data['Date'].unique())


# ============================================================================
# 第二部分: 数据处理模块
# ============================================================================

class DataProcessor:
    """数据获取和预处理"""
    
    def __init__(self):
        """初始化米筐连接"""
        rqdatac.init('pkulab','PKUlab2021','222.29.71.3:16010')
        print("✓ 米筐数据已连接")
    
    @staticmethod
    def get_market_cap(stock_list, date):
        """获取单日市值(总市值market_cap_3)

        参数:
            stock_list: list, rqdatac股票代码列表
            date: str, 日期(因子日期t)
        返回:
            pd.Series: index为股票代码, 值为市值
        """
        try:
            date = pd.to_datetime(date).strftime('%Y-%m-%d')
            mc = rqdatac.get_factor(
                order_book_ids=stock_list,
                factor='market_cap_3',
                start_date=date,
                end_date=date
            )
            if mc is None or len(mc) == 0:
                return pd.Series(dtype=float)
            if isinstance(mc.index, pd.MultiIndex):
                mc = mc.reset_index()
            # 列名可能是'market_cap_3'
            if 'order_book_id' in mc.columns and 'date' in mc.columns:
                mc = mc.pivot(index='date', columns='order_book_id', values='market_cap_3')
                s = mc.iloc[0]
            else:
                # 已经是 Series: index=(order_book_id, date)
                s = mc.unstack().iloc[0]
            s = s.replace([np.inf, -np.inf], np.nan).dropna()
            return s
        except Exception as e:
            print(f"  ⚠ 获取市值失败: {e}")
            return pd.Series(dtype=float)

    @staticmethod
    def get_returns(stock_list, date):
        """
        获取指定日期到次日的收益率
        
        时间线:
        - date: t日 (因子计算日)
        - next_date: t+1日 (买入日)
        - next_next_date: t+2日 (卖出日)
        - 收益率 = (close_{t+2} - close_{t+1}) / close_{t+1}
        
        参数:
            stock_list: list, 股票代码列表
            date: str or datetime, 因子计算日
            
        返回:
            pd.Series: 收益率, index为股票代码
        """
        try:
            date = pd.to_datetime(date).strftime('%Y-%m-%d')
            
            # 获取t+1和t+2交易日
            next_date = rqdatac.get_next_trading_date(date)
            if next_date is None:
                print(f"  ⚠ {date} 没有下一个交易日")
                return None
            
            next_date_str = next_date.strftime('%Y-%m-%d')
            next_next_date = rqdatac.get_next_trading_date(next_date_str)
            
            if next_next_date is None:
                print(f"  ⚠ {next_date_str} 没有下一个交易日")
                return None
            
            next_next_date_str = next_next_date.strftime('%Y-%m-%d')
            
            # 获取close价格数据
            prices = rqdatac.get_price(
                stock_list,
                start_date=next_date_str,
                end_date=next_next_date_str,
                fields='close',
                expect_df=True
            )
            
            if prices is None or len(prices) == 0:
                return None
            
            # 重置索引
            if isinstance(prices.index, pd.MultiIndex):
                prices = prices.reset_index()
            
            # 转换为宽格式
            if 'order_book_id' in prices.columns and 'date' in prices.columns:
                prices_wide = prices.pivot(index='date', columns='order_book_id', values='close')
            else:
                return None
            
            # 计算收益率
            if len(prices_wide) >= 2:
                returns = prices_wide.pct_change().iloc[-1]
            else:
                return None
            
            return returns.dropna()
            
        except Exception as e:
            print(f"  ✗ 获取收益率失败: {str(e)}")
            return None
    
    @staticmethod
    def filter_suspended_stocks(stock_list, date):
        """
        剔除停牌股票
        
        参数:
            stock_list: list, 股票列表
            date: str, 检查日期
            
        返回:
            list: 剔除停牌后的股票列表
        """
        try:
            # 获取成交量数据
            volume = rqdatac.get_price(
                stock_list,
                start_date=date,
                end_date=date,
                fields='volume',
                expect_df=True
            )
            
            if volume is None or len(volume) == 0:
                return stock_list
            
            # 重置索引
            if isinstance(volume.index, pd.MultiIndex):
                volume = volume.reset_index()
            
            # 筛选有成交量的股票
            active_stocks = volume[volume['volume'] > 0]['order_book_id'].unique().tolist()
            
            removed = len(stock_list) - len(active_stocks)
            if removed > 0:
                print(f"  剔除停牌股票: {removed}只")
            
            return active_stocks
            
        except Exception as e:
            print(f"  ⚠ 停牌检查失败: {str(e)}, 返回原列表")
            return stock_list
    
    @staticmethod
    def process_factor(factor_series, method='mad'):
        """
        因子预处理: 去极值 + 标准化
        
        参数:
            factor_series: pd.Series, 原始因子值
            method: str, 处理方法
                    'mad': MAD去极值 + Z-score标准化
                    'gauss': 高斯秩变换
            
        返回:
            pd.Series: 处理后的因子值
        """
        valid = factor_series.dropna()
        if len(valid) < 10:
            return pd.Series(np.nan, index=factor_series.index)
        
        if method == 'gauss':
            # 高斯秩变换
            n = len(valid)
            rank_pct = valid.rank(method='average', pct=True)
            rank_pct = rank_pct * (n / (n + 1))
            
            from scipy.stats import norm
            standardized = pd.Series(norm.ppf(rank_pct), index=valid.index)
            
            result = pd.Series(np.nan, index=factor_series.index)
            result[standardized.index] = standardized
            return result
        
        # MAD去极值
        median = valid.median()
        mad = (valid - median).abs().median()
        
        if mad > 1e-10:
            upper = median + 3 * 1.4826 * mad
            lower = median - 3 * 1.4826 * mad
            valid = valid.clip(lower, upper)
        
        # Z-score标准化
        mean_val = valid.mean()
        std_val = valid.std()
        
        if std_val < 1e-10 or np.isnan(std_val):
            return pd.Series(np.nan, index=factor_series.index)
        
        standardized = (valid - mean_val) / std_val
        
        result = pd.Series(np.nan, index=factor_series.index)
        result[standardized.index] = standardized
        return result


# ============================================================================
# 第三部分: 因子评价模块
# ============================================================================

class FactorEvaluator:
    """因子评价分析"""
    
    @staticmethod
    def calculate_ic(factor_values, returns, method='pearson'):
        """
        计算IC (信息系数)
        
        参数:
            factor_values: pd.Series, 因子值
            returns: pd.Series, 收益率
            method: str, 相关系数类型 ('pearson' 或 'spearman')
            
        返回:
            float: IC值
        """
        # 对齐数据
        aligned = pd.concat([factor_values, returns], axis=1, join='inner')
        aligned.columns = ['factor', 'return']
        aligned = aligned.dropna()
        
        if len(aligned) < 10:
            return np.nan
        
        if method == 'pearson':
            ic = aligned['factor'].corr(aligned['return'], method='pearson')
        else:
            ic = aligned['factor'].corr(aligned['return'], method='spearman')
        
        return ic
    
    @staticmethod
    def calculate_ic_series(factor_df, return_df, method='pearson'):
        """
        计算IC时间序列
        
        参数:
            factor_df: pd.DataFrame, 因子值矩阵 (日期×股票)
            return_df: pd.DataFrame, 收益率矩阵 (日期×股票)
            method: str, 相关系数类型
            
        返回:
            pd.Series: IC时间序列
        """
        ic_series = []
        dates = factor_df.index
        
        for date in dates:
            factor_values = factor_df.loc[date].dropna()
            if date in return_df.index:
                return_values = return_df.loc[date]
                ic = FactorEvaluator.calculate_ic(factor_values, return_values, method)
                ic_series.append(ic)
            else:
                ic_series.append(np.nan)
        
        result_series = pd.Series(ic_series, index=dates, name=f'{method}_ic')
        result_series.index = pd.to_datetime(result_series.index)
        return result_series
    
    @staticmethod
    def ic_statistics(ic_series):
        """
        IC统计指标
        
        参数:
            ic_series: pd.Series, IC时间序列
            
        返回:
            dict: IC统计指标
        """
        ic_clean = ic_series.dropna()
        
        if len(ic_clean) == 0:
            return {
                'IC均值': np.nan,
                'IC标准差': np.nan,
                'ICIR': np.nan,
                'IC胜率': np.nan,
                't统计量': np.nan,
                'p值': np.nan
            }
        
        ic_mean = ic_clean.mean()
        ic_std = ic_clean.std()
        icir = ic_mean / ic_std if ic_std != 0 else np.nan
        ic_win_rate = (ic_clean > 0).sum() / len(ic_clean)
        
        # t检验
        t_stat, p_value = stats.ttest_1samp(ic_clean, 0)
        
        return {
            'IC均值': ic_mean,
            'IC标准差': ic_std,
            'ICIR': icir,
            'IC胜率': ic_win_rate,
            't统计量': t_stat,
            'p值': p_value
        }
    
    @staticmethod
    def group_backtest(factor_values, returns, n_groups=10):
        """
        分组回测
        
        参数:
            factor_values: pd.Series, 因子值
            returns: pd.Series, 收益率
            n_groups: int, 分组数量
            
        返回:
            dict: 各组收益率和统计信息
        """
        # 对齐数据
        aligned = pd.concat([factor_values, returns], axis=1, join='inner')
        aligned.columns = ['factor', 'return']
        aligned = aligned.dropna()
        
        if len(aligned) < n_groups * 5:
            return None
        
        # 收益率异常值截断
        r = aligned['return']
        low, high = r.quantile(0.01), r.quantile(0.99)
        aligned['return'] = r.clip(low, high)
        
        # 按因子值分组
        aligned = aligned.sort_values('factor')
        aligned['group'] = pd.cut(range(len(aligned)), n_groups, labels=False)
        
        # 计算各组收益
        group_returns = aligned.groupby('group')['return'].mean()
        group_counts = aligned.groupby('group').size()
        
        # 确保返回完整的n_groups个分组
        full_group_returns = pd.Series(0.0, index=range(n_groups))
        full_group_returns.update(group_returns)
        
        return {
            'group_returns': full_group_returns,
            'group_counts': group_counts,
            'long_short': full_group_returns.iloc[-1] - full_group_returns.iloc[0]
        }
    
    @staticmethod
    def double_sort_once(factor_values, returns, mcap, mcap_groups=3, n_groups=10):
        """单日: 市值三分组 + 组内lambda分组的双重分组回测

        返回:
            dict or None: {
                'mean_ret': DataFrame(行=市值组[0,1,2], 列=lambda组[0..n_groups-1]),
                'long_short': Series(各市值组内Qhigh-Qlow)
            }
        """
        df = pd.concat([factor_values, returns, mcap], axis=1, join='inner')
        df.columns = ['factor', 'ret', 'mcap']
        df = df.dropna()
        if len(df) < mcap_groups * n_groups * 3:
            return None
        # 市值分组: 按mcap排序+等分
        df = df.sort_values('mcap')
        df['mcap_grp'] = pd.qcut(
            df['mcap'].rank(method='first'),
            q=mcap_groups,
            labels=False
        )
        # 在每个市值组内按因子再分组
        def _within(g):
            g = g.sort_values('factor')
            g['lambda_grp'] = pd.qcut(
                g['factor'].rank(method='first'),
                q=n_groups,
                labels=False
            )
            return g
        df = df.groupby('mcap_grp', group_keys=False).apply(_within)
        mean_ret = df.groupby(['mcap_grp', 'lambda_grp'])['ret'].mean().unstack('lambda_grp')
        # 各市值组内多空
        long_short = mean_ret.iloc[:, -1] - mean_ret.iloc[:, 0]
        return {'mean_ret': mean_ret, 'long_short': long_short}


# ============================================================================
# 第四部分: 可视化模块
# ============================================================================

class Visualizer:
    """因子可视化"""
    
    @staticmethod
    def plot_comprehensive_report(factor_df, return_df, ic_stats, group_backtest_results,
                                  output_dir, factor_name='因子'):
        """
        生成综合可视化报告
        
        参数:
            factor_df: pd.DataFrame, 因子值时间序列
            return_df: pd.DataFrame, 收益率时间序列
            ic_stats: dict, IC统计结果
            group_backtest_results: dict, 分组回测结果
            output_dir: str, 输出目录
            factor_name: str, 因子名称
        """
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)
        
        # 1. IC时间序列
        ax1 = fig.add_subplot(gs[0, :2])
        Visualizer._plot_ic_series(ax1, ic_stats['ic_series'], ic_stats['rank_ic_series'])
        
        # 2. IC统计表
        ax2 = fig.add_subplot(gs[0, 2])
        Visualizer._plot_ic_table(ax2, ic_stats)
        
        # 3. 分组累计收益
        ax3 = fig.add_subplot(gs[1, :2])
        Visualizer._plot_group_cumulative_returns(ax3, group_backtest_results['cumulative'])
        
        # 4. 分组收益柱状图
        ax4 = fig.add_subplot(gs[1, 2])
        Visualizer._plot_group_bar(ax4, group_backtest_results['mean_returns'])
        
        # 5. 因子分布
        ax5 = fig.add_subplot(gs[2, 0])
        Visualizer._plot_factor_distribution(ax5, factor_df)
        
        # 6. IC分布
        ax6 = fig.add_subplot(gs[2, 1])
        Visualizer._plot_ic_distribution(ax6, ic_stats['ic_series'])
        
        # 7. 多空收益
        ax7 = fig.add_subplot(gs[2, 2])
        Visualizer._plot_long_short_returns(ax7, group_backtest_results['long_short_series'])
        
        plt.suptitle(f'{factor_name} - Lambda因子综合评价报告', fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(os.path.join(output_dir, f'{factor_name}_综合报告.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ 综合报告已保存")
    
    @staticmethod
    def _plot_ic_series(ax, ic_series, rank_ic_series):
        """绘制IC时间序列"""
        ic_clean = ic_series.dropna()
        rank_ic_clean = rank_ic_series.dropna()
        
        if len(ic_clean) > 0:
            ax.plot(ic_clean.index, ic_clean.values, label='IC', linewidth=1.8, alpha=0.85, color='steelblue')
            colors_ic = ['green' if x > 0 else 'red' for x in ic_clean.values]
            ax.bar(ic_clean.index, ic_clean.values, alpha=0.2, color=colors_ic, width=1)
        
        if len(rank_ic_clean) > 0:
            ax.plot(rank_ic_clean.index, rank_ic_clean.values, label='RankIC',
                   linewidth=1.8, alpha=0.85, color='coral')
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.6)
        ax.set_title('IC时间序列', fontsize=13, fontweight='bold')
        ax.set_xlabel('日期', fontsize=11)
        ax.set_ylabel('IC值', fontsize=11)
        ax.legend(loc='best', fontsize=10, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 优化日期轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)
    
    @staticmethod
    def _plot_ic_table(ax, ic_stats):
        """绘制IC统计表"""
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [
            ['指标', 'IC', 'RankIC'],
            ['均值', f"{ic_stats['IC均值']:.4f}", f"{ic_stats['RankIC均值']:.4f}"],
            ['标准差', f"{ic_stats['IC标准差']:.4f}", f"{ic_stats['RankIC标准差']:.4f}"],
            ['ICIR', f"{ic_stats['ICIR']:.4f}", f"{ic_stats['RankICIR']:.4f}"],
            ['胜率', f"{ic_stats['IC胜率']:.2%}", f"{ic_stats['RankIC胜率']:.2%}"],
            ['t统计量', f"{ic_stats['t统计量']:.2f}", f"{ic_stats['Rank_t统计量']:.2f}"],
            ['p值', f"{ic_stats['p值']:.4f}", f"{ic_stats['Rank_p值']:.4f}"]
        ]
        
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                        colWidths=[0.3, 0.35, 0.35])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        for i in range(3):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax.set_title('IC统计指标', fontsize=12, fontweight='bold', pad=20)
    
    @staticmethod
    def _plot_group_cumulative_returns(ax, cumulative_returns_df):
        """绘制分组累计收益"""
        n_groups = cumulative_returns_df.shape[1]
        colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, n_groups))
        
        cumulative_returns_df = cumulative_returns_df.sort_index(axis=1)
        
        for i, col in enumerate(cumulative_returns_df.columns):
            if not cumulative_returns_df[col].isna().all():
                ax.plot(cumulative_returns_df.index, cumulative_returns_df[col],
                       label=f'Q{int(col)+1}', linewidth=1.5 if i in [0, n_groups-1] else 1.0,
                       color=colors[i], alpha=0.9 if i in [0, n_groups-1] else 0.6)
        
        ax.set_title('分组累计收益率曲线 (Q1=最低λ, Q10=最高λ)', fontsize=13, fontweight='bold')
        ax.set_xlabel('日期', fontsize=11)
        ax.set_ylabel('累计收益率', fontsize=11)
        ax.legend(loc='upper left', ncol=2, fontsize=9, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.axhline(y=1, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{(y-1)*100:.1f}%'))
    
    @staticmethod
    def _plot_group_bar(ax, mean_returns):
        """绘制分组收益柱状图"""
        groups = [f'Q{i+1}' for i in range(len(mean_returns))]
        colors = ['red' if x < 0 else 'green' for x in mean_returns.values]
        
        bars = ax.bar(groups, mean_returns.values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_title('分组平均收益', fontsize=12, fontweight='bold')
        ax.set_ylabel('平均收益率')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='y', alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom' if height > 0 else 'top',
                   fontsize=8)
    
    @staticmethod
    def _plot_factor_distribution(ax, factor_df):
        """绘制因子分布"""
        vals = factor_df.values.flatten()
        vals = vals[~np.isnan(vals)]
        
        if len(vals) == 0:
            ax.text(0.5, 0.5, '无有效因子数据', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('因子分布', fontsize=12, fontweight='bold')
            return
        
        ax.hist(vals, bins=50, color='steelblue', alpha=0.6, edgecolor='black', density=True)
        
        try:
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(vals)
            xs = np.linspace(vals.min(), vals.max(), 200)
            ax.plot(xs, kde(xs), color='darkblue', linewidth=1.8, label='KDE')
        except:
            pass
        
        mean_val = np.mean(vals)
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f'均值={mean_val:.2f}')
        
        ax.set_title('因子分布', fontsize=12, fontweight='bold')
        ax.set_xlabel('标准化因子值')
        ax.set_ylabel('密度')
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
    
    @staticmethod
    def _plot_ic_distribution(ax, ic_series):
        """绘制IC分布"""
        ic_values = ic_series.dropna().values
        
        if len(ic_values) == 0:
            ax.text(0.5, 0.5, '无有效IC数据', ha='center', va='center', transform=ax.transAxes)
            return
        
        ax.hist(ic_values, bins=30, color='orange', alpha=0.7, edgecolor='black')
        ax.set_title('IC分布', fontsize=12, fontweight='bold')
        ax.set_xlabel('IC值')
        ax.set_ylabel('频数')
        ax.axhline(0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='y', alpha=0.3)
        
        positive_ratio = (ic_values > 0).sum() / len(ic_values)
        ax.text(0.05, 0.95, f'正IC占比: {positive_ratio:.1%}',
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    @staticmethod
    def _plot_long_short_returns(ax, long_short_series):
        """绘制多空收益"""
        long_short_clean = long_short_series.dropna()
        
        if len(long_short_clean) == 0:
            ax.text(0.5, 0.5, '无有效数据', ha='center', va='center', transform=ax.transAxes)
            return
        
        cumulative = (1 + long_short_clean).cumprod()
        
        ax.plot(cumulative.index, cumulative.values, linewidth=2.5, color='darkviolet', alpha=0.9)
        ax.fill_between(cumulative.index, 1, cumulative.values, alpha=0.2, color='darkviolet')
        
        ax.set_title('多空组合累计净值 (Q10多-Q1空)', fontsize=13, fontweight='bold')
        ax.set_xlabel('日期', fontsize=11)
        ax.set_ylabel('净值', fontsize=11)
        ax.axhline(y=1, color='black', linestyle='-', linewidth=1, alpha=0.6)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)
        
        # 添加统计信息
        final_return = cumulative.iloc[-1] - 1
        max_dd = (cumulative / cumulative.cummax() - 1).min()
        
        info_text = f'最终收益: {final_return:.2%}\n最大回撤: {max_dd:.2%}'
        ax.text(0.05, 0.95, info_text,
               transform=ax.transAxes, fontsize=9,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    @staticmethod
    def _plot_double_sort_heatmap(ax, mean_ret, title='市值×Lambda 双重分组平均收益'):
        """绘制市值×Lambda 双重分组平均收益热力图

        参数:
            mean_ret: DataFrame, index=市值组(0,1,2), columns=lambda组(0..n-1)
        """
        if mean_ret is None or mean_ret.size == 0:
            ax.text(0.5, 0.5, '无双重分组结果', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=12, fontweight='bold')
            return

        data = mean_ret.values
        mcap_cnt, lambda_cnt = data.shape

        # 行列标签
        if mcap_cnt == 3:
            mcap_labels = ['Small', 'Mid', 'Large']
        else:
            mcap_labels = [f'Mcap{i+1}' for i in range(mcap_cnt)]
        lambda_labels = [f'Q{i+1}' for i in range(lambda_cnt)]

        im = ax.imshow(data, cmap='RdYlGn', aspect='auto')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks(range(lambda_cnt))
        ax.set_xticklabels(lambda_labels, rotation=45, ha='right')
        ax.set_yticks(range(mcap_cnt))
        ax.set_yticklabels(mcap_labels)

        # 在格子里标注数值
        for i in range(mcap_cnt):
            for j in range(lambda_cnt):
                val = data[i, j]
                ax.text(j, i, f'{val:.4f}',
                        ha='center', va='center', fontsize=8, color='black')

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='平均收益')

    @staticmethod
    def plot_double_sort_report(double_sort_mean_ret, double_sort_ls_cum,
                                output_dir, factor_name='因子'):
        """绘制双重分组报告(热力图 + 各市值组多空累计净值)

        参数:
            double_sort_mean_ret: DataFrame, 3×n_groups 平均收益
            double_sort_ls_cum: DataFrame, 各市值组多空累计净值
        """
        if double_sort_mean_ret is None or double_sort_ls_cum is None:
            print("⚠ 双重分组结果为空, 跳过双重分组可视化")
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 1. 热力图
        Visualizer._plot_double_sort_heatmap(axes[0], double_sort_mean_ret,
                                             title='市值×Lambda 双重分组平均收益')

        # 2. 各市值组多空累计净值
        ls_cum = double_sort_ls_cum.copy()
        ls_cum.index = pd.to_datetime(ls_cum.index)

        mcap_cnt = ls_cum.shape[1]
        if mcap_cnt == 3:
            mcap_labels = ['Small', 'Mid', 'Large']
        else:
            mcap_labels = [f'Mcap{i+1}' for i in range(mcap_cnt)]

        for i, col in enumerate(ls_cum.columns):
            axes[1].plot(ls_cum.index, ls_cum[col].values,
                         label=mcap_labels[i], linewidth=1.8)

        axes[1].set_title('各市值组内 λ 多空组合累计净值', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('日期')
        axes[1].set_ylabel('净值')
        axes[1].axhline(y=1, color='black', linestyle='--', linewidth=1, alpha=0.6)
        axes[1].grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        axes[1].legend(loc='best', fontsize=9)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

        plt.suptitle(f'{factor_name} - 市值×Lambda 双重分组分析', fontsize=15, fontweight='bold')
        plt.savefig(os.path.join(output_dir, f'{factor_name}_双重分组报告.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 双重分组报告已保存")


# ============================================================================
# 第五部分: 主回测流程
# ============================================================================

class LambdaBacktest:
    """Lambda因子回测主流程"""
    
    def __init__(self, data_dir='lambda_data', output_dir='backtest_results'):
        """
        初始化回测系统
        
        参数:
            data_dir: str, lambda数据目录
            output_dir: str, 结果输出目录
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        self.loader = LambdaDataLoader(data_dir)
        self.processor = DataProcessor()
        
        print(f"✓ Lambda回测系统初始化完成")
    
    def run_backtest(self, factor_name, start_date=None, end_date=None,
                    n_groups=10, preprocess_method='mad',
                    enable_double_sort=False):
        """运行Lambda因子回测
        参数中新增:
            enable_double_sort: bool, 是否启用市值×lambda双重分组
        """
        print(f"\n{'='*60}")
        print(f"开始Lambda因子回测: {factor_name}")
        print(f"{'='*60}\n")
        
        # 1. 加载数据
        lambda_data = self.loader.load_all_data()
        if lambda_data is None:
            print("✗ 数据加载失败")
            return None
        
        # 2. 获取可用日期
        available_dates = self.loader.get_available_dates()
        
        # 筛选日期范围
        if start_date:
            available_dates = [d for d in available_dates if d >= pd.to_datetime(start_date)]
        if end_date:
            available_dates = [d for d in available_dates if d <= pd.to_datetime(end_date)]
        
        print(f"\n回测日期范围: {available_dates[0]} 至 {available_dates[-1]}")
        print(f"总交易日数: {len(available_dates)}\n")
        
        # 3. 逐日计算因子和收益
        factor_dict = {}
        return_dict = {}
        mcap_dict = {}  # 保存每天的市值截面
        
        for i, date in enumerate(available_dates):
            date_str = date.strftime('%Y-%m-%d')
            print(f"\n[{i+1}/{len(available_dates)}] 处理日期: {date_str}")
            
            # 获取因子值
            factor_values = self.loader.get_factor_on_date(date, factor_name)
            
            if factor_values is None or len(factor_values) < 20:
                print(f"  ✗ 因子值不足20只, 跳过")
                continue
            
            print(f"  ✓ 获取因子值: {len(factor_values)}只股票")
            
            # 剔除停牌
            stock_list = factor_values.index.tolist()
            stock_list = self.processor.filter_suspended_stocks(stock_list, date_str)
            factor_values = factor_values[factor_values.index.isin(stock_list)]
            
            if len(factor_values) < 20:
                print(f"  ✗ 剔除停牌后不足20只, 跳过")
                continue
            
            # 因子预处理
            factor_processed = DataProcessor.process_factor(factor_values, method=preprocess_method)
            valid_count = factor_processed.dropna().shape[0]
            
            if valid_count < 20:
                print(f"  ✗ 预处理后有效因子不足20只, 跳过")
                continue
            
            print(f"  ✓ 因子预处理完成: {valid_count}只有效")
            
            # 获取市值
            mcap_series = None
            if enable_double_sort:
                mcap_series = self.processor.get_market_cap(factor_processed.index.tolist(), date_str)
                if mcap_series is None or len(mcap_series) == 0:
                    print("  ⚠ 当日市值为空, 双重分组该日将被跳过")
            
            # 获取收益率
            returns = self.processor.get_returns(factor_processed.index.tolist(), date_str)
            
            if returns is None or len(returns) < 20:
                print(f"  ✗ 收益率数据不足, 跳过")
                continue
            
            print(f"  ✓ 获取收益率: {len(returns)}只股票")
            
            # 保存结果
            factor_dict[date_str] = factor_processed
            return_dict[date_str] = returns
            if enable_double_sort and mcap_series is not None and len(mcap_series) > 0:
                # 只保留与因子交集的市值
                mcap_series = mcap_series[mcap_series.index.isin(factor_processed.index)]
                mcap_dict[date_str] = mcap_series
            print(f"  ✓ 成功加入结果集")
        
        print(f"\n{'='*60}")
        print(f"✓ 数据处理完成: {len(factor_dict)}天有效数据")
        print(f"{'='*60}\n")
        
        if len(factor_dict) == 0:
            print("✗ 没有有效数据, 回测失败")
            return None
        
        # 4. 转换为DataFrame
        factor_df = pd.DataFrame(factor_dict).T
        return_df = pd.DataFrame(return_dict).T
        mcap_df = pd.DataFrame(mcap_dict).T if enable_double_sort and len(mcap_dict) > 0 else None
        
        factor_df.index = pd.to_datetime(factor_df.index)
        return_df.index = pd.to_datetime(return_df.index)
        if mcap_df is not None:
            mcap_df.index = pd.to_datetime(mcap_df.index)
        
        # 5. 计算IC
        print("正在计算IC指标...")
        ic_series = FactorEvaluator.calculate_ic_series(factor_df, return_df, 'pearson')
        rank_ic_series = FactorEvaluator.calculate_ic_series(factor_df, return_df, 'spearman')
        
        ic_stats_ic = FactorEvaluator.ic_statistics(ic_series)
        ic_stats_rank = FactorEvaluator.ic_statistics(rank_ic_series)
        
        ic_stats = {
            'IC均值': ic_stats_ic['IC均值'],
            'IC标准差': ic_stats_ic['IC标准差'],
            'ICIR': ic_stats_ic['ICIR'],
            'IC胜率': ic_stats_ic['IC胜率'],
            't统计量': ic_stats_ic['t统计量'],
            'p值': ic_stats_ic['p值'],
            'RankIC均值': ic_stats_rank['IC均值'],
            'RankIC标准差': ic_stats_rank['IC标准差'],
            'RankICIR': ic_stats_rank['ICIR'],
            'RankIC胜率': ic_stats_rank['IC胜率'],
            'Rank_t统计量': ic_stats_rank['t统计量'],
            'Rank_p值': ic_stats_rank['p值'],
            'ic_series': ic_series,
            'rank_ic_series': rank_ic_series
        }
        
        print("✓ IC计算完成")
        
        # 6. 分组回测
        print(f"\n正在进行{n_groups}分组回测...")
        group_returns_list = []
        long_short_returns = []
        
        # 若启用双重分组, 额外收集double sort结果
        double_mean_list = []  # 每日 3×n_groups
        double_ls_list = []    # 每日 3 维多空
        double_ic_list = []    # 每日 3 维IC统计
        double_dates = []
        
        for date in factor_df.index:
            factor_values = factor_df.loc[date].dropna()
            return_values = return_df.loc[date]
            
            result = FactorEvaluator.group_backtest(factor_values, return_values, n_groups)
            if result is not None:
                group_returns_list.append(result['group_returns'])
                long_short_returns.append(result['long_short'])
            
            if enable_double_sort and (mcap_df is not None) and (date in mcap_df.index):
                mcap_values = mcap_df.loc[date]
                ds = FactorEvaluator.double_sort_once(factor_values, return_values, mcap_values,
                                                      mcap_groups=3, n_groups=n_groups)
                if ds is not None:
                    double_mean_list.append(ds['mean_ret'])
                    double_ls_list.append(ds['long_short'])
                    
                    # 计算每个市值组的IC指标
                    ic_stats_by_mcap = []
                    for mcap_grp in range(3):
                        # 获取该市值组内的股票数据
                        mcap_mask = (mcap_values.index.isin(factor_values.index)) & (mcap_values.notna())
                        mcap_grp_stocks = mcap_values[mcap_mask]
                        
                        # 市值分组
                        if len(mcap_grp_stocks) >= 3:
                            mcap_grp_labels = pd.qcut(mcap_grp_stocks.rank(method='first'), q=3, labels=False)
                            # 获取当前市值组的股票
                            current_mcap_stocks = mcap_grp_stocks[mcap_grp_labels == mcap_grp]
                            
                            if len(current_mcap_stocks) > 0:
                                # 获取这些股票的因子值和收益率
                                common_stocks = current_mcap_stocks.index.intersection(factor_values.index).intersection(return_values.index)
                                if len(common_stocks) > 0:
                                    factor_sub = factor_values[common_stocks]
                                    ret_sub = return_values[common_stocks]
                                    
                                    # 计算IC
                                    ic_val = FactorEvaluator.calculate_ic(factor_sub, ret_sub, method='pearson')
                                    rank_ic_val = FactorEvaluator.calculate_ic(factor_sub, ret_sub, method='spearman')
                                    
                                    ic_stats_by_mcap.append({
                                        'IC': ic_val,
                                        'RankIC': rank_ic_val,
                                        'date': date,
                                        'mcap_group': mcap_grp
                                    })
                    
                    double_ic_list.append(ic_stats_by_mcap)
                    double_dates.append(date)
        
        group_returns_df = pd.DataFrame(group_returns_list, index=factor_df.index[:len(group_returns_list)])
        group_returns_df.index = pd.to_datetime(group_returns_df.index)
        group_mean_returns = group_returns_df.mean()
        group_cumulative = (1 + group_returns_df).cumprod()
        
        # 添加基准点
        if len(group_cumulative) > 0:
            first_date = group_cumulative.index[0]
            base_date = first_date - pd.Timedelta(days=1)
            base_row = pd.DataFrame([[1.0] * len(group_cumulative.columns)],
                                   index=[base_date],
                                   columns=group_cumulative.columns)
            group_cumulative = pd.concat([base_row, group_cumulative])
        
        long_short_series = pd.Series(long_short_returns, index=group_returns_df.index)
        
        group_backtest_results = {
            'mean_returns': group_mean_returns,
            'cumulative': group_cumulative,
            'long_short_series': long_short_series,
            'returns_df': group_returns_df
        }
        
        # 若启用双重分组, 计算整体平均 3×n_groups 矩阵及多空
        if enable_double_sort and len(double_mean_list) > 0:
            # 时间平均
            mean_ret_all = sum(double_mean_list) / len(double_mean_list)
            ls_df = pd.DataFrame(double_ls_list, index=pd.to_datetime(double_dates))
            ls_cum = (1 + ls_df).cumprod()
            group_backtest_results['double_sort_mean_ret'] = mean_ret_all
            group_backtest_results['double_sort_ls_daily'] = ls_df
            group_backtest_results['double_sort_ls_cum'] = ls_cum
            
            # 计算双重分组的IC统计
            if len(double_ic_list) > 0:
                # 按市值组整理IC数据
                ic_by_mcap = {0: [], 1: [], 2: []}
                rank_ic_by_mcap = {0: [], 1: [], 2: []}
                
                for daily_ic_stats in double_ic_list:
                    for ic_stat in daily_ic_stats:
                        mcap_grp = ic_stat['mcap_group']
                        ic_by_mcap[mcap_grp].append(ic_stat['IC'])
                        rank_ic_by_mcap[mcap_grp].append(ic_stat['RankIC'])
                
                # 计算每个市值组的IC统计
                double_sort_ic_stats = []
                for mcap_grp in range(3):
                    if len(ic_by_mcap[mcap_grp]) > 0:
                        ic_series = pd.Series(ic_by_mcap[mcap_grp])
                        rank_ic_series = pd.Series(rank_ic_by_mcap[mcap_grp])
                        
                        ic_stats_ic = FactorEvaluator.ic_statistics(ic_series)
                        ic_stats_rank = FactorEvaluator.ic_statistics(rank_ic_series)
                        
                        # 合并IC和RankIC统计结果
                        ic_stats_mcap = {
                            'IC均值': ic_stats_ic['IC均值'],
                            'IC标准差': ic_stats_ic['IC标准差'],
                            'ICIR': ic_stats_ic['ICIR'],
                            'IC胜率': ic_stats_ic['IC胜率'],
                            't统计量': ic_stats_ic['t统计量'],
                            'p值': ic_stats_ic['p值'],
                            'RankIC均值': ic_stats_rank['IC均值'],
                            'RankIC标准差': ic_stats_rank['IC标准差'],
                            'RankICIR': ic_stats_rank['ICIR'],
                            'RankIC胜率': ic_stats_rank['IC胜率'],
                            'Rank_t统计量': ic_stats_rank['t统计量'],
                            'Rank_p值': ic_stats_rank['p值'],
                        }
                        double_sort_ic_stats.append(ic_stats_mcap)
                    else:
                        double_sort_ic_stats.append(None)
                
                group_backtest_results['double_sort_ic_stats'] = double_sort_ic_stats
        
        print("✓ 分组回测完成")
        
        # 7. 生成报告
        print("\n正在生成可视化报告...")
        factor_dir = os.path.join(self.output_dir, f'{factor_name}_Backtest')
        if not os.path.exists(factor_dir):
            os.makedirs(factor_dir)
        
        Visualizer.plot_comprehensive_report(
            factor_df, return_df, ic_stats, group_backtest_results,
            factor_dir, factor_name
        )

        # 若有双重分组结果, 再画一张双重分组报告
        if enable_double_sort and 'double_sort_mean_ret' in group_backtest_results:
            Visualizer.plot_double_sort_report(
                group_backtest_results['double_sort_mean_ret'],
                group_backtest_results['double_sort_ls_cum'],
                factor_dir,
                factor_name
            )
        
        # 8. 保存数据
        self._save_results(factor_df, return_df, ic_stats, group_backtest_results,
                          factor_name, factor_dir)
        
        # 9. 打印汇总
        self._print_summary(ic_stats, group_backtest_results, factor_dir, factor_name)
        
        print(f"\n{'='*60}")
        print(f"回测完成! 结果已保存至: {factor_dir}")
        print(f"{'='*60}\n")
        
        return {
            'factor_df': factor_df,
            'return_df': return_df,
            'ic_stats': ic_stats,
            'group_results': group_backtest_results
        }
    
    def _save_results(self, factor_df, return_df, ic_stats, group_results,
                     factor_name, output_dir):
        """保存回测结果"""
        # 保存因子值
        factor_df.to_csv(os.path.join(output_dir, f'{factor_name}_因子值.csv'))
        
        # 保存IC序列
        ic_df = pd.DataFrame({
            'IC': ic_stats['ic_series'],
            'RankIC': ic_stats['rank_ic_series']
        })
        ic_df.to_csv(os.path.join(output_dir, f'{factor_name}_IC序列.csv'))
        
        # 保存分组收益
        group_results['returns_df'].to_csv(
            os.path.join(output_dir, f'{factor_name}_分组收益.csv')
        )
        
        # 保存统计摘要
        summary = pd.DataFrame({
            'IC': [ic_stats['IC均值'], ic_stats['IC标准差'], ic_stats['ICIR'], ic_stats['IC胜率']],
            'RankIC': [ic_stats['RankIC均值'], ic_stats['RankIC标准差'],
                      ic_stats['RankICIR'], ic_stats['RankIC胜率']]
        }, index=['均值', '标准差', 'IR', '胜率'])
        
        summary.to_csv(os.path.join(output_dir, f'{factor_name}_统计摘要.csv'))
        
        print(f"✓ 数据文件已保存")
    
    def _print_summary(self, ic_stats, group_results, output_dir=None, factor_name=None):
        """打印回测摘要，并可选写入日志文件"""
        lines = []
        lines.append(f"{'='*60}")
        lines.append("回测结果摘要")
        lines.append(f"{'='*60}")
        
        lines.append("\n【IC指标】")
        lines.append(f"  IC均值: {ic_stats['IC均值']:>8.4f}  |  RankIC均值: {ic_stats['RankIC均值']:>8.4f}")
        lines.append(f"  ICIR:   {ic_stats['ICIR']:>8.4f}  |  RankICIR:   {ic_stats['RankICIR']:>8.4f}")
        lines.append(f"  IC胜率: {ic_stats['IC胜率']:>7.2%}  |  RankIC胜率: {ic_stats['RankIC胜率']:>7.2%}")
        lines.append(f"  t统计量: {ic_stats['t统计量']:>7.2f}  |  p值: {ic_stats['p值']:>12.4f}")
        
        lines.append("\n【分组回测】")
        mr = group_results['mean_returns']
        for i, ret in enumerate(mr):
            lines.append(f"  Q{i+1}: {ret:>8.4f}")
        lines.append(f"\n  多空收益: {mr.iloc[-1] - mr.iloc[0]:>8.4f}")
        
        if len(group_results['long_short_series']) > 0:
            ls_mean = group_results['long_short_series'].mean()
            ls_std = group_results['long_short_series'].std()
            if ls_std != 0:
                sharpe = ls_mean / ls_std * np.sqrt(252)
                lines.append(f"  多空夏普: {sharpe:>8.4f}")
        
        # 双重分组摘要
        if 'double_sort_mean_ret' in group_results:
            lines.append("\n【双重分组（市值×Lambda）】")
            mean_ret_ds = group_results['double_sort_mean_ret']  # 行=市值组, 列=lambda组
            
            # 各市值组内详细分组回测数据
            for m_idx in range(mean_ret_ds.shape[0]):
                row = mean_ret_ds.iloc[m_idx]
                ls_m = row.iloc[-1] - row.iloc[0]
                
                # 市值组标题
                lines.append(f"\n  市值组{m_idx+1}:")
                
                # 详细分组收益
                for i, ret in enumerate(row):
                    lines.append(f"    Q{i+1}: {ret:>8.4f}")
                
                # 多空收益
                lines.append(f"    多空收益: {ls_m:>8.4f}")
                
                # 计算该市值组内的IC指标（简化版）
                if 'double_sort_ic_stats' in group_results and m_idx < len(group_results['double_sort_ic_stats']):
                    ic_stats_ds = group_results['double_sort_ic_stats'][m_idx]
                    lines.append(f"    IC均值: {ic_stats_ds['IC均值']:>8.4f} | RankIC均值: {ic_stats_ds['RankIC均值']:>8.4f}")
                    lines.append(f"    ICIR: {ic_stats_ds['ICIR']:>8.4f} | RankICIR: {ic_stats_ds['RankICIR']:>8.4f}")
                    lines.append(f"    IC胜率: {ic_stats_ds['IC胜率']:>7.2%} | RankIC胜率: {ic_stats_ds['RankIC胜率']:>7.2%}")
                    lines.append(f"    t统计量: {ic_stats_ds['t统计量']:>7.2f} | p值: {ic_stats_ds['p值']:>12.4f}")
                else:
                    # 如果没有计算IC，显示基本信息
                    lines.append("    IC指标: 需单独计算")
                
                lines.append("    " + "-" * 40)
        
        # 终端打印
        print("\n" + "\n".join(lines))
        
        # 写入日志文件
        if output_dir is not None and factor_name is not None:
            log_path = os.path.join(output_dir, f"{factor_name}_回测摘要.log")
            with open(log_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))
            print(f"✓ 回测摘要已写入日志: {log_path}")


# ============================================================================
# 第六部分: 使用示例
# ============================================================================

if __name__ == "__main__":
    # 创建回测实例
    backtest = LambdaBacktest(
        data_dir='lambda_data',
        output_dir='backtest_results'
    )
    
    # 可选的因子列表
    factor_list = [
'Aldridge_Lambda_SquareRoot'
    ]
    
    # ============================================================
    # 方案1: 运行单个因子回测 (Kyle1985)
    # ============================================================
    print("开始回测 Aldridge_Lambda_Advanced...")
    results = backtest.run_backtest(
        factor_name='Aldridge_Lambda_Advanced',
        start_date='2024-09-01',  # 可选,留空则使用所有数据
        end_date='2025-10-31',     # 可选
        n_groups=10,
        preprocess_method='gauss'    # 'mad' 或 'gauss'
    )
    
    # ============================================================
    # 方案2: 批量运行Aldridge Lambda三个因子
    # ============================================================
    # aldridge_factors = [
    #     'Aldridge_Lambda_OLS_LR',
    #     'Aldridge_Lambda_OLS_Trade',
    #     'Aldridge_Lambda_OLS_LR_Classic'
    # ]
    
    # print("\n" + "="*80)
    # print("开始批量回测 Aldridge Lambda 因子")
    # print("="*80 + "\n")
    
    # for factor in aldridge_factors:
    #     print(f"\n{'='*80}")
    #     print(f"开始回测: {factor}")
    #     print(f"{'='*80}")
        
    #     results = backtest.run_backtest(
    #         factor_name=factor,
    #         start_date='2024-09-01',  # 可选,留空则使用所有数据
    #         end_date='2025-10-31',     # 可选
    #         n_groups=10,
    #         preprocess_method='mad'    # 'mad' 或 'gauss'
    #     )
        
    #     if results is None:
    #         print(f"✗ {factor} 回测失败")
    #     else:
    #         print(f"✓ {factor} 回测成功")
    
    # print("\n" + "="*80)
    # print("所有Aldridge Lambda因子回测完成!")
    # print("="*80 + "\n")
    
    # ============================================================
    # 方案3: 批量运行所有因子 (可选)
    # ============================================================
    # for factor in factor_list:
    #     print(f"\n{'='*80}")
    #     print(f"开始回测: {factor}")
    #     print(f"{'='*80}")
        
    #     results = backtest.run_backtest(
    #         factor_name=factor,
    #         n_groups=10,
    #         preprocess_method='gauss',
    #         enable_double_sort=True   # 开启双重分组与热力图
    #     )
        
    #     if results is None:
    #         print(f"✗ {factor} 回测失败")
    #     else:
    #         print(f"✓ {factor} 回测成功")