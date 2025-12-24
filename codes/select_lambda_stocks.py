#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
选择lambda最大和最小的各10支股票
使用四种lambda因子分别选择：
- Kyle1985_Lambda_V1
- Aldridge_Lambda_OLS_LR  
- Aldridge_Lambda_OLS_Trade
- Aldridge_Lambda_OLS_LR_Classic

同时获取股票名称和行业信息（使用米筐API）
"""

import pandas as pd
import numpy as np
try:
    import rqdatac as rq
except ImportError:
    print("警告: 未安装rqdatac包，无法获取股票名称和行业信息")
    rq = None

def get_stock_info(stock_codes, start_date=None, end_date=None):
    """
    获取股票基础信息（名称、行业、价格、市值、涨幅等）
    使用rqdatac接口获取股票的名称、行业、价格、市值和涨幅信息
    
    参数:
        stock_codes: 股票代码列表
        start_date: 起始日期，格式为'YYYY-MM-DD'或'YYYY.MM.DD'
        end_date: 结束日期，格式为'YYYY-MM-DD'或'YYYY.MM.DD'
    """
    stock_info = {}
    
    # 检查rqdatac是否可用
    if rq is None:
        print("警告: rqdatac包不可用，无法获取股票详细信息")
        # 当rqdatac不可用时，至少返回包含股票代码的基本信息
        for stock_code in stock_codes:
            stock_code_str = str(stock_code)
            stock_info[stock_code] = {
                'symbol': f'股票{stock_code_str}',
                'industry': '未知',
                'end_price': 0.0,
                'market_cap': 0.0,
                'price_change': 0.0
            }
        return stock_info
    
    try:
        # 初始化rqdatac（与lambda_backtest.py使用相同的参数）
        rq.init('pkulab','PKUlab2021','222.29.71.3:16010')
        print("✓ 米筐数据已连接")
        
        # 处理股票代码，添加市场后缀
        def get_full_stock_code(stock_code):
            """根据股票代码前缀添加对应的市场后缀"""
            stock_code_str = str(stock_code)
            
            # 确保所有股票代码都是6位数字格式
            stock_code_str = stock_code_str.zfill(6)
            
            if stock_code_str.startswith('60') or stock_code_str.startswith('688'):
                # 上交所股票：60开头的主板，688开头的科创板
                return f"{stock_code_str}.XSHG"
            elif stock_code_str.startswith('00') or stock_code_str.startswith('30'):
                # 深交所股票：00开头的主板，30开头的创业板
                return f"{stock_code_str}.XSHE"
            elif stock_code_str.startswith('2') or stock_code_str.startswith('8'):
                # 香港股票：2或8开头的代码
                return f"{stock_code_str}.XHKG"
            else:
                # 默认返回原代码
                return stock_code_str
        
        # 1. 获取股票名称和行业信息
        for stock_code in stock_codes:
            stock_code_str = str(stock_code)
            full_code = get_full_stock_code(stock_code)
            
            try:
                # 分别获取每个股票的信息
                instrument = rq.instruments(full_code)

                symbol = f'股票{stock_code_str}'
                industry = '未知'

                # 处理instrument的不同返回类型（可能是列表或单个对象）
                if instrument:
                    if isinstance(instrument, list):
                        # 列表情况，取第一个有效对象
                        if len(instrument) > 0:
                            symbol = instrument[0].symbol
                    else:
                        # 单个对象情况
                        symbol = instrument.symbol

                # 获取行业信息
                try:
                    # 根据市场类型设置market参数
                    market = 'hk' if full_code.endswith('.XHKG') else 'cn'
                    industry_result = rq.get_instrument_industry(
                        full_code,
                        source='citics' if market == 'cn' else 'citics_2019',
                        level=1,
                        market=market
                    )

                    if industry_result is not None:
                        if isinstance(industry_result, dict):
                            # 单个代码的情况
                            industry_data = industry_result.get(full_code, {})
                            if isinstance(industry_data, pd.Series):
                                industry = industry_data.get('first_industry_name', '未知')
                            else:
                                industry = industry_data
                        elif isinstance(industry_result, pd.DataFrame):
                            # DataFrame情况
                            if not industry_result.empty:
                                industry = industry_result.iloc[0].get('first_industry_name', '未知')
                            else:
                                industry = '未知'
                        elif isinstance(industry_result, pd.Series):
                            # Series情况
                            industry = industry_result.get('first_industry_name', '未知')
                        else:
                            # 其他情况
                            industry = str(industry_result)
                except Exception as e:
                    print(f"  ⚠ 获取 {full_code} 行业信息失败: {e}")

            except Exception as e:
                print(f"  ⚠ 处理股票 {stock_code_str} 失败: {e}")
                symbol = f'股票{stock_code_str}'
                industry = '未知'

            # 获取价格和市值信息
            end_price = 0.0
            market_cap = 0.0
            price_change = 0.0
            
            try:
                if end_date:
                    # 获取期末价格
                    end_price_data = rq.get_price(full_code, start_date=end_date, end_date=end_date, fields=['close'])
                    if not end_price_data.empty:
                        end_price = end_price_data['close'].iloc[0]
                        
                    # 获取期末市值
                    market_cap_data = rq.get_factor(full_code, factor='market_cap_3', start_date=end_date, end_date=end_date)
                    if not market_cap_data.empty:
                        market_cap = market_cap_data['market_cap_3'].iloc[0] / 1e8  # 转换为亿元单位
                
                # 计算时间范围内的涨幅
                if start_date and end_date:
                    price_data = rq.get_price(full_code, start_date=start_date, end_date=end_date, fields=['open', 'close'])
                    if not price_data.empty:
                        start_price = price_data['open'].iloc[0]
                        final_price = price_data['close'].iloc[-1]
                        if start_price > 0:
                            price_change = ((final_price - start_price) / start_price) * 100
            except Exception as e:
                print(f"  ⚠ 获取 {full_code} 价格/市值/涨幅信息失败: {e}")
            
            stock_info[stock_code] = {
                'symbol': symbol,
                'industry': industry,
                'end_price': end_price,
                'market_cap': market_cap,
                'price_change': price_change
            }
    except Exception as e:
        print(f"获取股票信息失败: {e}")
        # 异常情况下，返回基本信息
        for stock_code in stock_codes:
            stock_code_str = str(stock_code)
            stock_info[stock_code] = {
                'symbol': f'股票{stock_code_str}',
                'industry': '未知',
                'end_price': 0.0,
                'market_cap': 0.0,
                'price_change': 0.0
            }
    
    return stock_info

def select_lambda_stocks(start_date=None, end_date=None):
    """选择每种lambda因子最大和最小的各10支股票
    
    Parameters:
    start_date (str): 起始日期，格式为'YYYY-MM-DD'或'YYYY.MM.DD'，默认为None
    end_date (str): 结束日期，格式为'YYYY-MM-DD'或'YYYY.MM.DD'，默认为None
    
    Note:
    - 若指定了start_date和end_date，将筛选介于两者之间的数据
    - 若只指定start_date不指定end_date，将筛选从start_date至今的数据
    - 若只指定end_date不指定start_date，将筛选从最早数据至end_date的数据
    - 若不指定任何日期参数，将使用全部数据
    """
    
    # 读取数据
    file_path = r"c:\Users\Lenovo\Desktop\workspace\hf_groupwork\lambda_data\lambda_data_24_25.csv"
    
    try:
        df = pd.read_csv(file_path)
        print(f"成功读取数据，共{len(df)}行，{len(df.columns)}列")
        print(f"列名: {list(df.columns)}")
        
        # 检查是否已有Date列
        if 'Date' in df.columns:
            print("✓ 已找到Date列，直接使用")
        else:
            # 尝试查找包含日期信息的列
            date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
            if date_cols:
                df['Date'] = df[date_cols[0]]
                print(f"✓ 使用{date_cols[0]}列作为Date列")
            else:
                # 不假设最后一列是日期
                print("⚠ 未找到日期列，跳过日期筛选")
                df['Date'] = ''
        
        # 定义日期格式转换函数（确保在整个函数中可用）
        def api_date_format(date_str):
            if date_str is None:
                return None
            return str(date_str).replace('.', '-')
        
        def normalize_date(date_str):
            if date_str is None:
                return None
            return str(date_str).replace('-', '.')
        
        # 从数据中获取日期范围（如果未指定）
        if start_date is None or end_date is None:
            if 'Date' in df.columns and not df['Date'].empty:
                # 获取所有非空日期
                valid_dates = df['Date'].dropna()
                if len(valid_dates) > 0:
                    # 提取最早和最晚的日期
                    if start_date is None:
                        start_date = valid_dates.min()
                        print(f"自动获取起始日期: {start_date}")
                    if end_date is None:
                        end_date = valid_dates.max()
                        print(f"自动获取结束日期: {end_date}")
                else:
                    print("⚠ 数据中没有有效日期")
            else:
                print("⚠ 数据中没有Date列")
    
        # 转换日期格式用于API调用
        api_start_date = api_date_format(start_date)
        api_end_date = api_date_format(end_date)
        
        # 时间范围筛选逻辑
        filtered_df = df.copy()
    
        # 使用自定义时间范围
        if api_start_date is not None and api_end_date is not None:
            # 转换日期格式用于数据筛选
            start_date_norm = normalize_date(start_date)
            end_date_norm = normalize_date(end_date)
            
            # 筛选日期在指定范围内的数据
            if not df['Date'].empty and pd.api.types.is_string_dtype(df['Date']):
                try:
                    # 转换日期为字符串格式进行比较
                    df['Date_str'] = df['Date'].astype(str)
                    
                    if start_date_norm and end_date_norm:
                        # 筛选日期大于等于start_date且小于等于end_date的数据
                        filtered_df = df[(df['Date_str'] >= start_date_norm) & (df['Date_str'] <= end_date_norm)]
                        # 如果没有找到匹配的日期，使用全部数据
                        if filtered_df.empty:
                            print(f"未找到{start_date_norm}至{end_date_norm}范围内的日期，使用全部数据")
                            filtered_df = df
                    elif start_date_norm:
                        filtered_df = df[df['Date_str'] >= start_date_norm]
                        if filtered_df.empty:
                            print(f"未找到包含{start_date_norm}的日期，使用全部数据")
                            filtered_df = df
                    elif end_date_norm:
                        filtered_df = df[df['Date_str'] <= end_date_norm]
                        if filtered_df.empty:
                            print(f"未找到包含{end_date_norm}的日期，使用全部数据")
                            filtered_df = df
                            
                    # 删除临时列
                    if 'Date_str' in filtered_df.columns:
                        filtered_df = filtered_df.drop('Date_str', axis=1)
                except Exception as e:
                    print(f"日期筛选出错: {e}")
                    filtered_df = df
            
            if len(filtered_df) > 0:
                df = filtered_df
                print(f"筛选{start_date}至{end_date}数据后，剩余{len(df)}行")
            else:
                print(f"未找到{start_date}至{end_date}的数据，使用全部数据")
        
        # 更新全局变量为API格式的日期
        start_date = api_start_date
        end_date = api_end_date
    except Exception as e:
        print(f"读取数据失败: {e}")
        return
    
    # 检查所需的列是否存在
    lambda_columns = [
        'Kyle1985_Lambda_V1',
        'Aldridge_Lambda_OLS_LR', 
        'Aldridge_Lambda_OLS_Trade',
        'Aldridge_Lambda_OLS_LR_Classic'
    ]
    
    missing_columns = [col for col in lambda_columns if col not in df.columns]
    if missing_columns:
        print(f"缺少以下列: {missing_columns}")
        print(f"可用的列有: {[col for col in df.columns if 'Lambda' in col]}")
        return
    
    # 确保有股票代码列
    if 'SecurityID' not in df.columns:
        print("缺少股票代码列 'SecurityID'")
        # 尝试找到股票代码列
        security_cols = [col for col in df.columns if 'Security' in col or 'ID' in col or 'Code' in col]
        if security_cols:
            print(f"可能的股票代码列: {security_cols}")
            # 使用第一个可能的股票代码列
            security_col = security_cols[0]
            df = df.rename(columns={security_col: 'SecurityID'})
        else:
            print("未找到股票代码列，使用索引作为股票代码")
            df['SecurityID'] = df.index.astype(str)
    
    # 检查数据质量
    print("\n数据质量检查:")
    for col in lambda_columns:
        non_null_count = df[col].notna().sum()
        print(f"{col}: {non_null_count}个非空值")
    
    # 按股票代码分组，计算每种lambda的平均值
    print("\n计算每种lambda的平均值...")
    
    # 确保lambda列是数值类型
    for col in lambda_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 按股票代码计算平均值
    stock_lambda_means = df.groupby('SecurityID')[lambda_columns].mean()
    
    # 收集所有需要查询信息的股票代码
    all_selected_stocks = set()
    
    # 对每种lambda因子分别选择最大和最小的10支股票
    results = {}
    
    for lambda_col in lambda_columns:
        print(f"\n处理 {lambda_col}:")
        
        # 移除空值
        valid_data = stock_lambda_means[lambda_col].dropna()
        
        if len(valid_data) < 20:
            print(f"  可用股票数量不足20支，只有{len(valid_data)}支")
            continue
        
        # 选择最大的10支股票
        top_10_largest = valid_data.nlargest(10)
        # 选择最小的10支股票
        top_10_smallest = valid_data.nsmallest(10)
        
        results[lambda_col] = {
            'largest_10': top_10_largest,
            'smallest_10': top_10_smallest
        }
        
        # 收集股票代码
        all_selected_stocks.update(top_10_largest.index)
        all_selected_stocks.update(top_10_smallest.index)
    
    # 获取股票基础信息
    print("\n获取股票基础信息...")
    stock_info = get_stock_info(list(all_selected_stocks), start_date, end_date)
    
    # 显示结果（包含股票信息）
    for lambda_col, selection in results.items():
        print(f"\n{lambda_col}:")
        
        print(f"  最大的10支股票:")
        for stock, value in selection['largest_10'].items():
            info = stock_info.get(stock, {'symbol': '未知', 'industry': '未知', 'end_price': 0.0, 'market_cap': 0.0, 'price_change': 0.0})
            # 确保股票代码输出时是6位格式
            formatted_stock = str(stock).zfill(6)
            print(f"    {formatted_stock} ({info['symbol']}) - 行业: {info['industry']} - Lambda: {value:.6f} - 期末价格: {info['end_price']:.2f} - 市值: {info['market_cap']:.2f}亿 - 涨幅: {info['price_change']:.2f}%")
        
        print(f"  最小的10支股票:")
        for stock, value in selection['smallest_10'].items():
            info = stock_info.get(stock, {'symbol': '未知', 'industry': '未知', 'end_price': 0.0, 'market_cap': 0.0, 'price_change': 0.0})
            # 确保股票代码输出时是6位格式
            formatted_stock = str(stock).zfill(6)
            print(f"    {formatted_stock} ({info['symbol']}) - 行业: {info['industry']} - Lambda: {value:.6f} - 期末价格: {info['end_price']:.2f} - 市值: {info['market_cap']:.2f}亿 - 涨幅: {info['price_change']:.2f}%")
    
    # 保存结果到文本文件
    # 根据时间段生成不同的文件名
    if start_date and end_date:
        # 替换日期中的特殊字符，使其适合作为文件名
        start_date_safe = start_date.replace('-', '').replace('.', '')
        end_date_safe = end_date.replace('-', '').replace('.', '')
        output_file = f'c:\\Users\\Lenovo\\Desktop\\workspace\\hf_groupwork\\lambda_selection_results_{start_date_safe}_to_{end_date_safe}.txt'
    elif start_date:
        start_date_safe = start_date.replace('-', '').replace('.', '')
        output_file = f'c:\\Users\\Lenovo\\Desktop\\workspace\\hf_groupwork\\lambda_selection_results_from_{start_date_safe}.txt'
    elif end_date:
        end_date_safe = end_date.replace('-', '').replace('.', '')
        output_file = f'c:\\Users\\Lenovo\\Desktop\\workspace\\hf_groupwork\\lambda_selection_results_to_{end_date_safe}.txt'
    else:
        output_file = r'c:\\Users\\Lenovo\\Desktop\\workspace\\hf_groupwork\\lambda_selection_results_all.txt'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # 重定向print输出到文件
        import sys
        original_stdout = sys.stdout
        sys.stdout = f
        
        print("=" * 80)
        print("Lambda因子最大/最小10支股票选择结果")
        print("=" * 80)
        print(f"分析的Lambda因子:")
        for lambda_name in lambda_columns:
            print(f"  - {lambda_name}")
        print()
        
        # 创建top_10和bottom_10字典来存储结果
        top_10 = {}
        bottom_10 = {}
        
        for lambda_name in lambda_columns:
            # 提取top 10和bottom 10数据
            top_10[lambda_name] = list(results[lambda_name]['largest_10'].items())
            bottom_10[lambda_name] = list(results[lambda_name]['smallest_10'].items())
            
            print(f"\n{lambda_name} - 最大的10支股票:")
            print("-" * 60)
            for i, (stock_code, avg_lambda) in enumerate(top_10[lambda_name], 1):
                info = stock_info.get(stock_code, {'symbol': '未知', 'industry': '未知', 'end_price': 0.0, 'market_cap': 0.0, 'price_change': 0.0})
                symbol = info['symbol']
                industry = info['industry']
                end_price = info['end_price']
                market_cap = info['market_cap']
                price_change = info['price_change']
                formatted_code = str(stock_code).zfill(6)
                print(f"{i:2d}. 股票代码: {formatted_code:>6} | 股票名称: {symbol:<8} | 行业: {industry:<6} | 平均Lambda值: {avg_lambda:.6f} | 期末价格: {end_price:.2f} | 市值: {market_cap:.2f}亿 | 涨幅: {price_change:.2f}%")
            
            print(f"\n{lambda_name} - 最小的10支股票:")
            print("-" * 60)
            for i, (stock_code, avg_lambda) in enumerate(bottom_10[lambda_name], 1):
                info = stock_info.get(stock_code, {'symbol': '未知', 'industry': '未知', 'end_price': 0.0, 'market_cap': 0.0, 'price_change': 0.0})
                symbol = info['symbol']
                industry = info['industry']
                end_price = info['end_price']
                market_cap = info['market_cap']
                price_change = info['price_change']
                formatted_code = str(stock_code).zfill(6)
                print(f"{i:2d}. 股票代码: {formatted_code:>6} | 股票名称: {symbol:<8} | 行业: {industry:<6} | 平均Lambda值: {avg_lambda:.6f} | 期末价格: {end_price:.2f} | 市值: {market_cap:.2f}亿 | 涨幅: {price_change:.2f}%")
            
            # 计算差异倍数
            if top_10[lambda_name] and bottom_10[lambda_name]:
                max_value = top_10[lambda_name][0][1]
                min_value = bottom_10[lambda_name][0][1]
                if abs(min_value) > 1e-10:  # 避免除零错误
                    ratio = abs(max_value / min_value)
                    print(f"\n最大值与最小值的差异倍数: {ratio:.2f}倍")
            
            print("\n" + "=" * 80)
        
        # 打印行业分布统计
        print("\n各Lambda因子最大/最小10支股票的行业分布:")
        print("-" * 60)
        for lambda_name in lambda_columns:
            industries_top = [stock_info.get(code, {}).get('industry', '未知') for code, _ in top_10[lambda_name]]
            industries_bottom = [stock_info.get(code, {}).get('industry', '未知') for code, _ in bottom_10[lambda_name]]
            
            from collections import Counter
            top_counter = Counter(industries_top)
            bottom_counter = Counter(industries_bottom)
            
            print(f"\n{lambda_name}:")
            print(f"  最大10支股票行业分布:")
            for industry, count in top_counter.most_common():
                print(f"    {industry}: {count}支")
            print(f"  最小10支股票行业分布:")
            for industry, count in bottom_counter.most_common():
                print(f"    {industry}: {count}支")
        
        sys.stdout = original_stdout
    
    print(f"\n结果已保存到: {output_file}")
    print("请查看该文件获取详细的分析结果")
    
    # 生成汇总统计
    print("\n汇总统计:")
    for lambda_col, selection in results.items():
        largest_mean = selection['largest_10'].mean()
        smallest_mean = selection['smallest_10'].mean()
        print(f"{lambda_col}:")
        print(f"  最大10支平均: {largest_mean:.6f}")
        print(f"  最小10支平均: {smallest_mean:.6f}")
        if smallest_mean != 0:
            print(f"  差异倍数: {largest_mean/smallest_mean:.2f}")
        else:
            print(f"  差异倍数: 无穷大")
        
        # 显示行业分布
        largest_industries = [stock_info.get(stock, {'industry': '未知'})['industry'] 
                             for stock in selection['largest_10'].index]
        smallest_industries = [stock_info.get(stock, {'industry': '未知'})['industry'] 
                              for stock in selection['smallest_10'].index]
        
        print(f"  最大10支行业分布: {', '.join(set(largest_industries))}")
        print(f"  最小10支行业分布: {', '.join(set(smallest_industries))}")

if __name__ == "__main__":
    # 默认使用全部数据
    select_lambda_stocks()
    
    # 使用自定义时间范围筛选功能（2024年9月1日至2024年10月31日）
    # select_lambda_stocks(start_date='2024-09-01', end_date='2024-10-31')
    
    # 使用自定义时间范围筛选功能（2024年11月至今）
    # select_lambda_stocks(start_date='2024-11-01')
    
    # 使用自定义时间范围筛选功能（截止到2024年8月31日）
    # select_lambda_stocks(end_date='2024-08-31')
    
    # 使用自定义时间范围筛选功能（2024年全年）
    # select_lambda_stocks(start_date='2024-11-01', end_date='2024-12-31')
    # select_lambda_stocks(start_date='2025-03-01', end_date='2025-04-01')