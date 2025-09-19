#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
波段趋势策略模块 - 用于震荡向上市场的低买高卖策略

"""

import logging
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from strategies.base import StrategyBase

logger = logging.getLogger(__name__)

class WaveTrendStrategy(StrategyBase):
    """波段趋势策略 - 适用于波动性市场的回调买入策略"""
    
    def __init__(self, config=None, evaluator=None, visualizer=None, optimizer=None, verbose=True):
        """
        初始化波段趋势策略
        
        参数:
            config: 策略配置字典，包含以下字段：
                - retracement_threshold: 回调阈值，触发买入信号的回调百分比
                - trend_confirmation_threshold: 趋势确认阈值(已弱化)
                - profit_target_ratio: 目标获利比例
                - volume_signal_threshold: 交易量信号阈值
                - symbol: 交易对符号
                - max_signals_per_period: 单个周期最大信号数量
                - max_sideways_duration: 最大横盘持续时间（小时）
                - min_cycle_duration: 最小周期持续时间（小时）
                - rpvr_buy_threshold: RPVR低位买入阈值，默认0.2
                - oscillation_score_threshold: 连续性波动评分阈值，默认0.6
                - price_stabilizing_threshold: 价格稳定阈值，用于判断价格动能是否减缓，默认0.02
            evaluator: 策略评估器实例
            visualizer: 策略可视化器实例
            optimizer: 策略优化器实例
            verbose: 是否打印初始化日志，默认为True
        """
        super().__init__(config, evaluator, visualizer, optimizer)
        
        # 确保config是字典
        self.config = config if config else {}
        
        # 从配置中获取参数
        self.retracement_threshold = self.config.get('retracement_threshold', 0.05)  # 5%回调
        self.trend_confirmation_threshold = self.config.get('trend_confirmation_threshold', 0.5)  # 已弱化为50%
        self.profit_target_ratio = self.config.get('profit_target_ratio', 0.8)  # 目标获利为典型上涨的80%
        self.volume_signal_threshold = self.config.get('volume_signal_threshold', 1.2)  # 交易量信号阈值
        self.symbol = self.config.get('symbol', 'BTC/USDT')
        
        # 自定义周期检测算法参数
        self.max_sideways_duration = self.config.get('max_sideways_duration', 24)  # 最大横盘持续时间（小时）
        self.min_cycle_duration = self.config.get('min_cycle_duration', 3)  # 最小周期持续时间（小时）
        
        # 新增RPVR和波动评分参数
        self.rpvr_buy_threshold = self.config.get('rpvr_buy_threshold', 0.2)  # RPVR低位买入阈值
        self.oscillation_score_threshold = self.config.get('oscillation_score_threshold', 0.6)  # 连续性波动评分阈值
        self.price_stabilizing_threshold = self.config.get('price_stabilizing_threshold', 0.02)  # 价格稳定阈值
        
        # 信号控制参数
        self.max_signals_per_period = self.config.get('max_signals_per_period', 3)  # 单个周期最大信号数量
        
        # 内部状态
        self.cycles = []  # 存储识别到的市场周期
        self.typical_rise = 0.05  # 默认目标涨幅为5%
        self.data_insufficient_logged = False  # 用于跟踪是否已经记录了数据不足的警告
        self.last_signal_time = 0  # 上次产生信号的时间点
        self.period_buy_count = 0  # 当前周期买入信号计数
        self.period_sell_count = 0  # 当前周期卖出信号计数
        self.current_period = None  # 当前周期标识
        
        # 只在verbose为True时打印初始化日志
        if verbose:
            logger.info(f"初始化波段趋势策略: "
                       f"回调阈值={self.retracement_threshold*100}%, "
                       f"趋势确认阈值={self.trend_confirmation_threshold*100}%, "
                       f"目标获利比例={self.profit_target_ratio*100}%, "
                       f"交易量信号阈值={self.volume_signal_threshold}, "
                       f"单周期最大信号数量={self.max_signals_per_period}, "
                       f"最大横盘持续时间={self.max_sideways_duration}小时, "
                       f"最小周期持续时间={self.min_cycle_duration}小时, "
                       f"RPVR低位买入阈值={self.rpvr_buy_threshold}, "
                       f"连续性波动评分阈值={self.oscillation_score_threshold}, "
                       f"价格稳定阈值={self.price_stabilizing_threshold}")
    
    def detect_trend_change(self, prices):
        """
        检测价格趋势变化点
        
        参数:
            prices: numpy.array, 价格序列
            
        返回:
            list of dict: 趋势变化点列表，每个点包含索引和类型（高点/低点）
        """
        trend_points = []
        trend = None  # 'up' or 'down'
        
        # 至少需要3个点才能形成趋势
        if len(prices) < 3:
            return trend_points
        
        # 初始化趋势
        if prices[1] > prices[0]:
            trend = 'up'
        else:
            trend = 'down'
        
        for i in range(1, len(prices) - 1):
            # 上升趋势中的高点（当前价格高于前一个和后一个价格）
            if trend == 'up' and prices[i] > prices[i-1] and prices[i] > prices[i+1]:
                trend_points.append({'index': i, 'type': 'peak', 'value': prices[i]})
                trend = 'down'
            
            # 下降趋势中的低点（当前价格低于前一个和后一个价格）
            elif trend == 'down' and prices[i] < prices[i-1] and prices[i] < prices[i+1]:
                trend_points.append({'index': i, 'type': 'trough', 'value': prices[i]})
                trend = 'up'
        
        return trend_points
    
    def filter_by_retracement(self, trend_points, prices):
        """
        根据回撤幅度过滤趋势变化点
        
        参数:
            trend_points: list of dict, 趋势变化点列表
            prices: numpy.array, 价格序列
            
        返回:
            list of dict: 过滤后的趋势变化点列表
        """
        if len(trend_points) < 2:
            return trend_points
        
        filtered_points = [trend_points[0]]  # 保留第一个点
        
        for i in range(1, len(trend_points)):
            current = trend_points[i]
            previous = filtered_points[-1]
            
            # 计算回撤幅度
            if current['type'] == 'trough' and previous['type'] == 'peak':
                retracement = (previous['value'] - current['value']) / previous['value']
            elif current['type'] == 'peak' and previous['type'] == 'trough':
                retracement = (current['value'] - previous['value']) / current['value']
            else:
                # 连续的同类型点，保留更极端的一个
                if (current['type'] == 'peak' and current['value'] > previous['value']) or \
                   (current['type'] == 'trough' and current['value'] < previous['value']):
                    filtered_points[-1] = current  # 替换前一个点
                continue
            
            # 如果回撤幅度大于阈值，保留该点
            if retracement >= self.retracement_threshold:
                filtered_points.append(current)
            else:
                # 检查持续时间
                duration = current['index'] - previous['index']
                if duration > self.max_sideways_duration:
                    # 持续时间较长的小幅震荡被视为独立周期
                    filtered_points.append(current)
        
        return filtered_points
    
    def merge_short_cycles(self, trend_points):
        """
        合并持续时间短的周期
        
        参数:
            trend_points: list of dict, 趋势变化点列表
            
        返回:
            list of dict: 合并后的趋势变化点列表
        """
        if len(trend_points) < 3:
            return trend_points
        
        merged_points = [trend_points[0]]
        
        i = 1
        while i < len(trend_points) - 1:
            current = trend_points[i]
            previous = merged_points[-1]
            next_point = trend_points[i+1]
            
            # 检查周期持续时间
            cycle_duration = next_point['index'] - previous['index']
            
            if cycle_duration < self.min_cycle_duration:
                # 周期太短，跳过中间点，直接连接前后点
                if (previous['type'] == 'peak' and next_point['type'] == 'peak' and next_point['value'] > previous['value']) or \
                   (previous['type'] == 'trough' and next_point['type'] == 'trough' and next_point['value'] < previous['value']):
                    # 如果下一个点更极端，替换前一个点
                    merged_points[-1] = next_point
                i += 2  # 跳过两个点
            else:
                merged_points.append(current)
                i += 1
        
        # 添加最后一个点（如果还没处理）
        if i < len(trend_points):
            merged_points.append(trend_points[i])
        
        return merged_points
    
    def construct_cycles(self, trend_points, data):
        """
        构建完整的市场周期
        
        参数:
            trend_points: list of dict, 趋势变化点列表
            data: pandas.DataFrame, 市场数据
            
        返回:
            list of dict: 市场周期列表
        """
        cycles = []
        
        # 确保趋势变化点足够形成周期
        if len(trend_points) < 3:
            return cycles
        
        # 确保第一个点是高点
        start_idx = 0
        if trend_points[0]['type'] != 'peak':
            start_idx = 1
        
        # 遍历趋势变化点，构建周期
        for i in range(start_idx, len(trend_points) - 2, 2):
            # 确保序列是 peak -> trough -> peak
            if i + 2 >= len(trend_points):
                break
                
            if (trend_points[i]['type'] == 'peak' and 
                trend_points[i+1]['type'] == 'trough' and
                trend_points[i+2]['type'] == 'peak'):
                
                peak_idx = trend_points[i]['index']
                trough_idx = trend_points[i+1]['index']
                next_peak_idx = trend_points[i+2]['index']
                
                peak_value = trend_points[i]['value']
                trough_value = trend_points[i+1]['value']
                next_peak_value = trend_points[i+2]['value']
                
                # 计算回撤比例
                retracement = (peak_value - trough_value) / peak_value
                
                # 计算盈利目标
                profit_target = peak_value + (peak_value - trough_value) * self.profit_target_ratio
                
                # 创建周期字典
                cycle = {
                    'peak_idx': peak_idx,
                    'trough_idx': trough_idx,
                    'next_peak_idx': next_peak_idx,
                    'peak_value': peak_value,
                    'trough_value': trough_value,
                    'next_peak_value': next_peak_value,
                    'retracement': retracement,
                    'profit_target': profit_target,
                    'dates': {
                        'peak_date': data.index[peak_idx],
                        'trough_date': data.index[trough_idx],
                        'next_peak_date': data.index[next_peak_idx]
                    }
                }
                
                cycles.append(cycle)
        
        return cycles
    
    def detect_cycles(self, data):
        """
        检测市场周期 - 使用自定义周期检测算法
        
        参数:
            data: pandas.DataFrame, 市场数据
            
        返回:
            list: 检测到的周期信息
        """
        # 快速检查数据量是否足够，不足则提前返回
        if len(data) < self.min_cycle_duration * 3:
            return []
        
        try:
            # 使用高低点检测趋势变化
            highs = data['high'].values
            lows = data['low'].values
            
            # 分别检测高点和低点的趋势变化
            high_trend_points = self.detect_trend_change(highs)
            low_trend_points = self.detect_trend_change(-lows)  # 对低点取反
            
            # 将低点趋势变化点转换回原始值
            for point in low_trend_points:
                point['value'] = -point['value']
                point['type'] = 'trough' if point['type'] == 'peak' else 'peak'
            
            # 合并高点和低点的趋势变化点
            all_trend_points = high_trend_points + low_trend_points
            all_trend_points.sort(key=lambda x: x['index'])
            
            # 根据回撤幅度过滤趋势变化点
            filtered_points = self.filter_by_retracement(all_trend_points, data['close'].values)
            
            # 合并持续时间短的周期
            merged_points = self.merge_short_cycles(filtered_points)
            
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"检测到 {len(all_trend_points)} 个趋势变化点")
                logger.debug(f"过滤后剩余 {len(filtered_points)} 个点")
                logger.debug(f"合并后剩余 {len(merged_points)} 个点")
            
            # 构建完整的市场周期
            cycles = self.construct_cycles(merged_points, data)
            
            return cycles
        except Exception as e:
            logger.error(f"检测市场周期时发生错误: {e}")
            return []
    
    def analyze_trend(self, cycles, n_check=5):
        """
        分析最近N个周期的趋势
        
        参数:
            cycles: list, 周期列表
            n_check: int, 检查的周期数量
            
        返回:
            float: 趋势确认比例(0-1)
        """
        if len(cycles) < 2:
            return 0.0
        
        # 获取最近n_check个周期(或全部周期如果不足n_check个)
        recent_cycles = cycles[-min(n_check, len(cycles)):]
        
        # 设置容差系数 - 允许轻微的重合或小幅下降
        tolerance_factor = 0.99  # 容差系数，允许1%的下降
        
        # 检查高点趋势 - 添加容差范围
        higher_peaks_count = 0
        for i in range(1, len(recent_cycles)):
            # 当前高点至少要达到前一个高点的99%
            if recent_cycles[i]['peak_value'] >= recent_cycles[i-1]['peak_value'] * tolerance_factor:
                higher_peaks_count += 1
        
        # 检查回调低点趋势 - 添加容差范围
        higher_retracements_count = 0
        for i in range(1, len(recent_cycles)):
            # 当前回调低点至少要达到前一个回调低点的99%
            if recent_cycles[i]['trough_value'] >= recent_cycles[i-1]['trough_value'] * tolerance_factor:
                higher_retracements_count += 1
        
        # 计算趋势确认比例(高点和回调低点各占一半权重)
        if len(recent_cycles) <= 1:
            trend_confirmation = 0.0
        else:
            peak_trend = higher_peaks_count / (len(recent_cycles) - 1)
            retracement_trend = higher_retracements_count / (len(recent_cycles) - 1)
            trend_confirmation = (peak_trend + retracement_trend) / 2
        
        return trend_confirmation
    
    def detect_current_state(self, data, cycles):
        """
        检测当前市场状态
        
        参数:
            data: pandas.DataFrame, 市场数据
            cycles: list, 检测到的周期
            
        返回:
            dict: 当前市场状态
        """
        if not cycles or len(cycles) < 1:
            return {
                'in_retracement': False,
                'approaching_target': False,
                'volume_ratio': 1.0,
                'rise_from_low': 0.0,
                'retracement_pct': 0.0,
                'rpvr': 0.5,  # 添加默认RPVR值
            }
        
        # 获取最后一个周期
        last_cycle = cycles[-1]
        current_idx = len(data) - 1  # 当前位置
        current_price = data['close'].iloc[-1]  # 当前收盘价
        
        # 1. 判断是否处于回调阶段
        in_retracement = False
        retracement_pct = 0.0
        # 如果当前价格低于最后一个高点，并且时间在最后一个高点之后
        if current_idx > last_cycle['peak_idx']:
            # 高点价格
            peak_price = last_cycle['peak_value']
            # 计算回撤百分比
            retracement_pct = (peak_price - current_price) / peak_price
            # 如果回撤超过阈值，视为有效回调(cycle 会合并小于retracement_threshold的回调)
            in_retracement = retracement_pct >= self.retracement_threshold * 1.5
        
        # 2. 计算从最低点到当前价格的涨幅
        rise_from_low = 0
        
        # 判断当前是否超过了低点位置
        if len(cycles) >= 2 and current_idx > last_cycle['trough_idx']:
            # 获取低点之后的数据
            price_since_retracement = data.iloc[last_cycle['trough_idx']:current_idx+1]
            
            # 计算从低点到当前价格的上涨百分比
            lowest_price = price_since_retracement['low'].min()
            rise_from_low = (current_price - lowest_price) / lowest_price
        
        # 3. 判断是否接近目标价位 (降低阈值从0.95到0.85，更容易触发卖出)
        approaching_target = False
        if 'profit_target' in last_cycle:
            target_price = last_cycle['profit_target']
            # 降低阈值，如果当前价格接近目标价位的85%以上，视为接近目标
            price_ratio_to_target = current_price / target_price
            approaching_target = price_ratio_to_target >= 0.85
        
        # 4. 分析当前成交量
        volume_ratio = 1.0
        
        # 先计算最近几个交易日的成交量
        recent_n = min(5, current_idx)
        if recent_n > 0:
            recent_volume_avg = data['volume'].iloc[-recent_n:].mean()
            # 获取过去一段时间的平均成交量
            if current_idx >= 20:
                past_volume_avg = data['volume'].iloc[-20:-recent_n].mean()
                volume_ratio = recent_volume_avg / past_volume_avg if past_volume_avg > 0 else 1.0
        
        # 5. 计算基于周期的RPVR (相对波动区间定位)
        rpvr = self.calculate_cycle_based_rpvr(data, cycles)
        
        return {
            'in_retracement': in_retracement,
            'approaching_target': approaching_target,
            'volume_ratio': volume_ratio,
            'rise_from_low': rise_from_low,
            'retracement_pct': retracement_pct,
            'rpvr': rpvr,  # 添加RPVR到返回结果
        }
    
    def calculate_cycle_based_rpvr(self, data, cycles, n_recent_cycles=3):
        """
        计算基于周期的相对波动区间定位(RPVR)
        
        参数:
            data: pandas.DataFrame, 市场数据
            cycles: list, 检测到的周期
            n_recent_cycles: int, 使用的最近周期数量
            
        返回:
            float: RPVR值，范围[0,1]，值越小表示价格在波动区间中的位置越低
        """
        if len(cycles) < n_recent_cycles:
            return 0.5  # 默认中间位置，周期数据不足
        
        # 获取最近N个周期的高点和低点
        recent_cycles = cycles[-n_recent_cycles:]
        recent_peaks = [cycle['peak_value'] for cycle in recent_cycles]
        recent_troughs = [cycle['trough_value'] for cycle in recent_cycles]
        
        # 取最高点和最低点
        recent_high = max(recent_peaks)
        recent_low = min(recent_troughs)
        
        current_price = data['close'].iloc[-1]
        range_size = recent_high - recent_low
        
        # 避免除以零
        if range_size == 0:
            return 0.5  # 默认中间位置
            
        # 计算RPVR，确保不会为负值
        if current_price < recent_low:
            # 价格跌破最低点，设置为0或接近0的值
            rpvr = 0.0
        else:
            rpvr = (current_price - recent_low) / range_size
            
        return rpvr
    
    def evaluate_oscillation_pattern(self, cycles, min_cycles=4):
        """
        评估市场是否处于规律的波动模式
        
        参数:
            cycles: list, 检测到的周期
            min_cycles: int, 最小需要的周期数量
            
        返回:
            float: 连续性波动评分，范围[0,1]，值越高表示波动越规律
            float: 平均波动幅度
        """
        if len(cycles) < min_cycles:
            return 0.6, 0  # 默认值，周期数据不足
        
        # 计算周期波动幅度
        amplitudes = []
        for cycle in cycles:
            if 'peak_value' in cycle and 'trough_value' in cycle:
                amplitude = (cycle['peak_value'] - cycle['trough_value']) / cycle['trough_value']
                amplitudes.append(amplitude)
        
        # 计算周期时长
        durations = []
        for i in range(1, len(cycles)):
            if 'peak_idx' in cycles[i] and 'peak_idx' in cycles[i-1]:
                peak_duration = cycles[i]['peak_idx'] - cycles[i-1]['peak_idx']
                durations.append(peak_duration)
        
        # 计算一致性指标
        if not amplitudes or not durations:
            return 0.6, 0
            
        avg_amplitude = sum(amplitudes) / len(amplitudes)
        std_amplitude = np.std(amplitudes) if len(amplitudes) > 1 else 0
        amp_consistency = 1 - (std_amplitude / avg_amplitude if avg_amplitude > 0 else 1)
        
        avg_duration = sum(durations) / len(durations)
        std_duration = np.std(durations) if len(durations) > 1 else 0
        dur_consistency = 1 - (std_duration / avg_duration if avg_duration > 0 else 1)
        
        # 连续性波动评分
        oscillation_score = (amp_consistency + dur_consistency) / 2
        
        return oscillation_score, avg_amplitude
    
    def detect_momentum_weakening(self, data):
        """
        检测价格上涨动能是否减弱，可能出现大回调
        
        参数:
            data: pandas.DataFrame, 市场数据
            
        返回:
            bool: 是否检测到动能减弱
        """
        if len(data) < 10:
            return False
        
        # 获取最近的价格数据
        recent_data = data.iloc[-10:].copy()
        
        # 1. 检查价格形态 - 连续阴线或上影线较长
        recent_candles = recent_data.iloc[-3:]
        bearish_candles = sum(1 for i in range(len(recent_candles)) 
                             if recent_candles['close'].iloc[i] < recent_candles['open'].iloc[i])
        
        # 上影线比例 = 上影线长度 / 实体长度
        upper_shadows = []
        for i in range(len(recent_candles)):
            high = recent_candles['high'].iloc[i]
            close = recent_candles['close'].iloc[i]
            open_price = recent_candles['open'].iloc[i]
            body = abs(close - open_price)
            upper_shadow = (high - max(close, open_price)) / (body if body > 0 else 1)
            upper_shadows.append(upper_shadow)
        
        long_upper_shadows = sum(1 for shadow in upper_shadows if shadow > 1.0)
        
        # 2. 检查成交量变化 - 放量上涨后量能萎缩
        volume_trend = recent_data['volume'].pct_change().mean()
        
        # 3. 检查价格与短期均线关系 - 价格跌破短期均线
        if len(data) >= 20:
            recent_data['ma5'] = recent_data['close'].rolling(5).mean()
            price_below_ma = recent_data['close'].iloc[-1] < recent_data['ma5'].iloc[-1]
        else:
            price_below_ma = False
        
        # 4. 检查RSI指标 - RSI高位见顶回落
        if len(data) >= 14:
            delta = recent_data['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            recent_data['rsi'] = 100 - (100 / (1 + rs))
            rsi_falling = (recent_data['rsi'].iloc[-1] < recent_data['rsi'].iloc[-2] and
                          recent_data['rsi'].iloc[-1] > 70)
        else:
            rsi_falling = False
        
        # 综合判断动能减弱的条件
        momentum_weakening = (
            (bearish_candles >= 2 or long_upper_shadows >= 2) or  # 形态条件
            (volume_trend < -0.05) or                            # 成交量萎缩
            price_below_ma or                                    # 跌破均线
            rsi_falling                                          # RSI高位回落
        )
        
        return momentum_weakening
    
    def check_flash_crash_buy_condition(self, data):
        """
        检测是否满足瞬时大跌买入条件
        
        参数:
            data: pandas.DataFrame, 市场数据
            
        返回:
            bool: 是否满足瞬时大跌买入条件
            dict: 瞬时大跌特征和结果
        """
        if len(data) < 30:  # 至少需要30个数据点
            return False, {}
            
        # 获取最近数据
        recent_data = data.iloc[-10:].copy()
        current_price = recent_data['close'].iloc[-1]
        
        # 1. 检测是否发生明显下跌(> 2倍标准差)
        returns = data['close'].pct_change(1).iloc[-30:]
        mean_return = returns.mean()
        std_return = returns.std()
        
        recent_return = returns.iloc[-1]
        drop_severity = (recent_return - mean_return) / std_return
        
        # 判断是否是明显下跌
        is_significant_drop = drop_severity < -2.0
        
        if not is_significant_drop:
            return False, {}
            
        # 2. 构建当前瞬时大跌特征向量
        daily_drop = recent_return  # 当日跌幅
        intraday_range = (recent_data['high'].iloc[-1] - recent_data['low'].iloc[-1]) / recent_data['open'].iloc[-1]  # 日内波动
        volume_ratio = recent_data['volume'].iloc[-1] / recent_data['volume'].iloc[-10:].mean()  # 成交量比
        low_to_history_ratio = recent_data['low'].iloc[-1] / data['low'].iloc[-20:].min()  # 最低价比率
        
        current_features = {
            'daily_drop': daily_drop,
            'intraday_range': intraday_range,
            'volume_ratio': volume_ratio,
            'low_to_history_ratio': low_to_history_ratio
        }
        
        # 3. 根据下跌幅度直接判断买入条件，不依赖历史数据
        # 下跌越严重，信号强度越高
        signal_strength = 0.0
        
        if drop_severity < -3.5:  # 极端大跌
            signal_strength = 0.9
            flash_crash_buy_condition = True
        elif drop_severity < -3.0:  # 严重大跌
            signal_strength = 0.8
            flash_crash_buy_condition = True
        elif drop_severity < -2.5:  # 中等大跌
            signal_strength = 0.7
            flash_crash_buy_condition = True
        else:  # 轻微大跌
            signal_strength = 0.6
            flash_crash_buy_condition = True
        
        result = {
            'features': current_features,
            'drop_severity': drop_severity,
            'signal_strength': signal_strength,
            'condition_met': flash_crash_buy_condition
        }
        
        return flash_crash_buy_condition, result
        
    def generate_retracement_buy_signal(self, data, current_state, trend_confirmation, oscillation_score):
        """
        生成常规回调买入信号
        
        参数:
            data: pandas.DataFrame, 市场数据
            current_state: dict, 当前市场状态
            trend_confirmation: float, 趋势确认度
            oscillation_score: float, 连续性波动评分
            
        返回:
            dict: 买入信号
        """
        latest = data.iloc[-1]
        
        # 计算回调深度得分 (0-1)
        retracement_pct = current_state['retracement_pct']
        if retracement_pct < self.retracement_threshold:
            # 回调不足
            retracement_score = retracement_pct / self.retracement_threshold
        elif retracement_pct < self.retracement_threshold * 2:
            # 理想回调区间
            retracement_score = 1.0
        else:
            # 回调过深，可能是趋势反转
            retracement_score = max(0, 1.0 - (retracement_pct - self.retracement_threshold * 2) / self.retracement_threshold)
        
        # 计算交易量得分 (0-1)
        volume_ratio = current_state['volume_ratio']
        volume_score = min(1.0, volume_ratio / self.volume_signal_threshold)
        
        # 计算RPVR得分 (0-1)
        rpvr = current_state['rpvr']
        # 价格越低，得分越高，但确保得分在0-1范围内
        if rpvr <= 0:  # 价格跌破最低点，给予最高分
            rpvr_score = 1.0
        else:
            rpvr_score = max(0, min(1.0, 1.0 - (rpvr / 0.3)))
        
        # 计算价格动能减缓得分
        # 简单起见，使用1天价格变化率的绝对值
        price_change = data['close'].pct_change(1).iloc[-1]
        momentum_score = 1.0 - min(1.0, abs(price_change) / self.price_stabilizing_threshold)  # 变化率越小得分越高
        
        # 计算信号强度 (各因子的加权平均)
        signal_strength = (
            0.3 * retracement_score +  # 回调深度评分
            0.3 * momentum_score +     # 价格动能减缓评分
            0.2 * rpvr_score +         # 相对位置评分
            0.1 * oscillation_score +  # 连续性波动评分
            0.1 * volume_score         # 成交量评分
        )
        
        # 确保信号强度在合理范围内
        signal_strength = max(0, min(1.0, signal_strength))
        
        # 根据信号强度确定买入级别
        if signal_strength >= 0.8:
            strength_level = "strong"
            strength_name = "强"
        elif signal_strength >= 0.6:
            strength_level = "medium"
            strength_name = "中"
        else:
            strength_level = "weak"
            strength_name = "弱"
        
        return {
            'symbol': self.symbol,
            'type': 'buy',
            'price': latest['close'],
            'timestamp': latest.name,
            'strength': strength_level,
            'signal_strength': signal_strength,
            'reason': f"回调买入 ({strength_name}) "
                      f"(强度: {signal_strength:.2f}, "
                      f"回调幅度: {retracement_pct*100:.2f}%, "
                      f"RPVR: {rpvr:.2f}, "
                      f"趋势确认: {trend_confirmation*100:.2f}%)"
        }
        
    def generate_flash_crash_buy_signal(self, data, flash_crash_result):
        """
        生成瞬时大跌买入信号
        
        参数:
            data: pandas.DataFrame, 市场数据
            flash_crash_result: dict, 瞬时大跌检测结果
            
        返回:
            dict: 买入信号
        """
        latest = data.iloc[-1]
        
        # 使用信号强度
        signal_strength = flash_crash_result['signal_strength']
        
        # 根据信号强度确定买入级别
        if signal_strength >= 0.7:
            strength_level = "strong"
            strength_name = "强"
        elif signal_strength >= 0.6:
            strength_level = "medium"
            strength_name = "中"
        else:
            strength_level = "weak"
            strength_name = "弱"
        
        return {
            'symbol': self.symbol,
            'type': 'buy',
            'price': latest['close'],
            'timestamp': latest.name,
            'strength': strength_level,
            'signal_strength': signal_strength,
            'reason': f"闪崩买入 ({strength_name}) "
                      f"(强度: {signal_strength:.2f}, "
                      f"跌幅倍数: {flash_crash_result['drop_severity']:.2f}倍标准差)"
        }
    
    def generate_signals(self, data, debug=False):
        """
        基于波段趋势策略生成交易信号
        
        参数:
            data: pandas.DataFrame, 包含市场数据的DataFrame
            debug: bool, 是否打印详细的信号生成日志，默认为False
            
        返回:
            list: 交易信号列表
        """
        if data.empty:
            logger.warning("没有数据可用于生成信号")
            return []
        
        # 确保数据足够计算指标
        min_required_points = self.min_cycle_duration * 3
        
        if len(data) < min_required_points:
            # 只有在初次调用或数据量发生变化时记录警告
            if not self.data_insufficient_logged:
                if debug:
                    logger.warning(f"数据点数量({len(data)})不足以进行有效的周期检测，最少需要{min_required_points}个点")
                self.data_insufficient_logged = True
            return []
        
        # 数据充足时重置警告标志
        self.data_insufficient_logged = False
        
        # 检测市场周期
        self.cycles = self.detect_cycles(data)
        
        # 生成信号
        signals = []
        
        # 至少需要2个周期才能生成信号
        if len(self.cycles) < 2:
            return signals
        
        # 分析趋势
        trend_confirmation = self.analyze_trend(self.cycles)
        
        # 评估连续性波动模式
        oscillation_score, avg_amplitude = self.evaluate_oscillation_pattern(self.cycles)
        
        # 检测当前市场状态
        current_state = self.detect_current_state(data, self.cycles)
        
        # 获取最新数据点
        latest = data.iloc[-1]
        current_time = len(data) - 1
        
        # 检查是否进入新周期
        current_period_id = f"{latest.name.date()}"  # 使用日期作为周期标识
        if self.current_period != current_period_id:
            self.current_period = current_period_id
            self.period_buy_count = 0
            self.period_sell_count = 0
            if debug:
                logger.debug(f"进入新周期: {self.current_period}, 重置信号计数")
        
        # 每100个点记录一次市场状态，用于调试
        if len(data) % 100 == 0 and debug:
            logger.info(f"周期性状态检查 - 当前时间: {latest.name}, 价格: {latest['close']:.4f}")
            logger.info(f"趋势确认: {trend_confirmation*100:.2f}%, 波动连续性: {oscillation_score:.2f}, "
                       f"回调状态: {current_state['in_retracement']}, 回调深度: {current_state['retracement_pct']*100:.2f}%, "
                       f"RPVR: {current_state['rpvr']:.2f}, 交易量比率: {current_state['volume_ratio']:.2f}")
        
        # 1. 检查常规回调买入条件
        # 修改后的回调买入条件，使用RPVR和连续性波动评分
        retracement_conditions = (
            len(self.cycles) >= 2 and  # 至少2个完整周期
            oscillation_score > self.oscillation_score_threshold and  # 连续性波动评分高
            (current_state['rpvr'] < self.rpvr_buy_threshold or current_state['in_retracement']) and  # RPVR低位或回调中
            self.period_buy_count < self.max_signals_per_period
        )

        # 短期价格变化是否稳定(回调末期的特征)
        price_stabilizing = False
        if len(data) >= 3:
            short_price_change = data['close'].pct_change(1).iloc[-1]
            price_stabilizing = abs(short_price_change) < self.price_stabilizing_threshold  # 价格变化率在±2%范围内
        
        # 综合常规回调买入条件
        if retracement_conditions and price_stabilizing:
            # 生成回调买入信号
            buy_signal = self.generate_retracement_buy_signal(
                data, 
                current_state, 
                trend_confirmation,
                oscillation_score
            )
            signals.append(buy_signal)
            
            # 更新买入信号计数
            self.period_buy_count += 1
            self.last_signal_time = current_time
            
            if debug:
                logger.info(f"生成回调买入信号: {self.symbol}, 价格={latest['close']}, "
                           f"信号强度={buy_signal['signal_strength']:.2f}, "
                           f"RPVR={current_state['rpvr']:.2f}, "
                           f"回调幅度={current_state['retracement_pct']*100:.2f}%, "
                           f"当前周期买入信号数: {self.period_buy_count}/{self.max_signals_per_period}")
        
        # 2. 检查瞬时大跌买入条件
        flash_crash_condition, flash_crash_result = self.check_flash_crash_buy_condition(data)
        
        if flash_crash_condition and self.period_buy_count < self.max_signals_per_period:
            # 生成瞬时大跌买入信号
            flash_crash_signal = self.generate_flash_crash_buy_signal(data, flash_crash_result)
            signals.append(flash_crash_signal)
            
            # 更新买入信号计数
            self.period_buy_count += 1
            self.last_signal_time = current_time
            
            if debug:
                logger.info(f"生成闪崩买入信号: {self.symbol}, 价格={latest['close']}, "
                           f"信号强度={flash_crash_signal['signal_strength']:.2f}, "
                           f"跌幅倍数={flash_crash_result['drop_severity']:.2f}倍标准差, "
                           f"当前周期买入信号数: {self.period_buy_count}/{self.max_signals_per_period}")
        
        # 卖出条件 - 两种情况
        # 情况1: 接近目标价格的常规卖出
        target_sell_condition = (
              current_state['approaching_target'] and
            self.period_sell_count < self.max_signals_per_period
        )

        # 情况2: 趋势反转预警卖出
        reversal_warning_condition = (
            not current_state['approaching_target'] and  # 未接近目标价格
            current_state['rise_from_low'] > 0.02 and    # 至少有一定上涨(2%)
            self.detect_momentum_weakening(data) and     # 检测到动能减弱
            self.period_sell_count < self.max_signals_per_period
        )

        # 合并两种卖出条件
        sell_base_conditions = target_sell_condition or reversal_warning_condition
        
        # 如果满足卖出条件，计算卖出信号强度
        if sell_base_conditions:
            # 确定是哪种卖出类型
            is_target_sell = target_sell_condition
            is_reversal_sell = reversal_warning_condition
            
            # 根据卖出类型计算不同的信号强度
            if is_target_sell:
                # 目标价格卖出的信号强度计算
                # 1. 计算价格接近目标程度得分 (0-1)
                if 'profit_target' in self.cycles[-1]:
                    target_price = self.cycles[-1]['profit_target']
                    price_ratio = latest['close'] / target_price
                    target_score = min(1.0, max(0, (price_ratio - 0.85) / 0.15))
                else:
                    target_score = 0.5
                
                # 2. 计算上涨幅度得分
                rise_pct = current_state['rise_from_low']
                if rise_pct < 0.05:
                    rise_score = rise_pct / 0.05
                elif rise_pct < 0.15:
                    rise_score = 1.0
                else:
                    rise_score = max(0.7, 1.0 - (rise_pct - 0.15) / 0.30)
                
                # 3. 计算交易量得分
                volume_ratio = current_state['volume_ratio']
                if volume_ratio < 0.8:
                    volume_score = 0.5
                elif volume_ratio > 1.5:
                    volume_score = 1.0
                else:
                    volume_score = 0.8
                
                # 加权平均计算信号强度
                signal_strength = (target_score * 0.5) + (rise_score * 0.3) + (volume_score * 0.2)
                reason = f"接近目标价格卖出 (强度: {signal_strength:.2f}, 价格/目标价: {price_ratio:.2f}, 上涨幅度: {rise_pct*100:.2f}%)"
            else:
                # 反转预警卖出的信号强度计算
                # 1. 价格上涨幅度得分
                rise_pct = current_state['rise_from_low']
                if rise_pct < 0.05:
                    rise_score = 0.5
                elif rise_pct < 0.10:
                    rise_score = 0.7
                else:
                    rise_score = 0.9
                
                # 2. 当前价格对比前期高点
                if 'peak_value' in self.cycles[-1]:
                    high_ratio = latest['close'] / self.cycles[-1]['peak_value']
                    high_score = min(1.0, high_ratio)
                else:
                    high_score = 0.5
                
                # 加权平均计算信号强度
                signal_strength = (rise_score * 0.7) + (high_score * 0.3)
                reason = f"动能减弱卖出 (强度: {signal_strength:.2f}, 上涨幅度: {rise_pct*100:.2f}%, 成交量比: {current_state['volume_ratio']:.2f})"
            
            # 根据信号强度确定卖出级别
            if signal_strength >= 0.8:
                strength_level = "strong"
            elif signal_strength >= 0.6:
                strength_level = "medium"
            else:
                strength_level = "weak"
            
            # 记录卖出信号
            if debug:
                logger.info(f"生成卖出信号: {self.symbol}, 价格={latest['close']}, 强度={signal_strength:.2f}, 原因: {reason}")
            
            # 增加当前周期卖出信号计数
            self.period_sell_count += 1
            
            signals.append({
                'symbol': self.symbol,
                'type': 'sell',
                'price': latest['close'],
                'timestamp': latest.name,
                'strength': strength_level,
                'signal_strength': signal_strength,
                'reason': reason
            })
        
        return signals
    

        """
        使用历史数据进行回测
        
        参数:
            historical_data: pandas.DataFrame, 历史市场数据
            initial_capital: float, 初始资金
            verbose: 是否打印回测结果日志，默认为True
            
        返回:
            pandas.DataFrame: 回测结果，包含附加的周期信息
        """
        if historical_data.empty:
            logger.warning("没有历史数据可用于回测")
            return pd.DataFrame()
        
        # 如果数据点太少，提前返回
        min_required_points = self.min_cycle_duration * 3
        if len(historical_data) < min_required_points:
            if verbose:
                logger.warning(f"数据点数量({len(historical_data)})不足以进行有效回测，最少需要{min_required_points}个点")
            # 返回空结果
            empty_result = pd.DataFrame(index=historical_data.index)
            empty_result['close'] = historical_data['close']
            return empty_result
            
        # 复制历史数据，避免修改原始数据
        data = historical_data.copy()
        
        # 初始化结果DataFrame
        result = pd.DataFrame(index=data.index)
        result['close'] = data['close']
        result['signal'] = 0  # 0: no signal, 1: buy, -1: sell
        
        # 重置策略状态
        self.current_period = None
        self.period_buy_count = 0
        self.period_sell_count = 0
        self.last_signal_time = 0
        
        # 处理每个时间点
        for i in range(min_required_points, len(data)):
            # 获取当前数据切片
            current_data = data.iloc[:i+1]
            
            # 生成信号 - 传递debug=False参数，避免打印每个信号的详细信息
            signals = self.generate_signals(current_data, debug=False)
            
            # 处理信号
            for signal in signals:
                if signal['type'] == 'buy':
                    # 记录买入信号
                    result.loc[signal['timestamp'], 'signal'] = 1
                    
                elif signal['type'] == 'sell':
                    # 记录卖出信号
                    result.loc[signal['timestamp'], 'signal'] = -1
        
        # 添加额外的策略相关信息(如周期高点、回调低点等)
        # 检测最终的市场周期
        final_data = data
        self.cycles = self.detect_cycles(final_data)
        
        # 添加周期信息
        if self.cycles:
            # 使用浮点数类型初始化周期相关列
            result['cycle_peak'] = np.nan
            result['cycle_trough'] = np.nan
            
            for cycle in self.cycles:
                peak_idx = cycle['peak_idx']
                trough_idx = cycle['trough_idx']
                
                if peak_idx < len(result) and peak_idx >= 0:
                    result.iloc[peak_idx, result.columns.get_loc('cycle_peak')] = float(cycle['peak_value'])
                
                if trough_idx < len(result) and trough_idx >= 0:
                    result.iloc[trough_idx, result.columns.get_loc('cycle_trough')] = float(cycle['trough_value'])
        
        # 计算信号统计
        if len(result) > 0:
            # 统计信号
            buy_signals = (result['signal'] == 1).sum()
            sell_signals = (result['signal'] == -1).sum()
            
            if verbose:
                logger.info(f"回测结果:")
                logger.info(f"买入信号数量: {buy_signals}")
                logger.info(f"卖出信号数量: {sell_signals}")
        
        return result

  
        """
        评估回测结果，计算性能指标
        
        参数:
            backtest_results: 回测结果DataFrame
            
        返回:
            dict: 性能指标字典
        """
        if backtest_results is None or backtest_results.empty:
            return {
                'buy_signals': 0,
                'sell_signals': 0,
                'signal_ratio': 0.0,
                'total_return': 0.0,
                'max_drawdown': 0.0
            }
        
        try:
            # 统计信号
            buy_signals = (backtest_results['signal'] == 1).sum() if 'signal' in backtest_results.columns else 0
            sell_signals = (backtest_results['signal'] == -1).sum() if 'signal' in backtest_results.columns else 0
            
            # 计算买卖信号比例
            signal_ratio = buy_signals / sell_signals if sell_signals > 0 else float('inf')
            
            # 计算收益率和回撤
            # 假设初始资金为10000，单次操作金额为初始资金除以最大信号数
            initial_capital = 10000.0
            position_size = initial_capital / self.max_signals_per_period
            
            # 创建资金和持仓跟踪列
            backtest_results = backtest_results.copy()
            backtest_results['cash'] = initial_capital
            backtest_results['position'] = 0.0  # 使用0.0而不是0，确保列是浮点数类型
            backtest_results['equity'] = initial_capital
            backtest_results['drawdown'] = 0.0
            
            # 跟踪当前持仓
            current_positions = []  # 存储(价格, 数量)元组
            
            # 处理每个信号
            for i in range(len(backtest_results)):
                # 如果有买入信号
                if backtest_results.iloc[i]['signal'] == 1:
                    # 计算可以买入的数量
                    price = backtest_results.iloc[i]['close']
                    quantity = position_size / price
                    
                    # 更新现金
                    backtest_results.iloc[i:, backtest_results.columns.get_loc('cash')] -= position_size
                    
                    # 添加持仓
                    current_positions.append((price, quantity))
                
                # 如果有卖出信号且有持仓
                elif backtest_results.iloc[i]['signal'] == -1 and current_positions:
                    # 卖出最早买入的持仓
                    buy_price, quantity = current_positions.pop(0)
                    sell_price = backtest_results.iloc[i]['close']
                    
                    # 更新现金
                    backtest_results.iloc[i:, backtest_results.columns.get_loc('cash')] += sell_price * quantity
                
                # 更新持仓价值
                position_value = sum(backtest_results.iloc[i]['close'] * qty for _, qty in current_positions)
                backtest_results.iloc[i, backtest_results.columns.get_loc('position')] = position_value
                
                # 更新总资产
                backtest_results.iloc[i, backtest_results.columns.get_loc('equity')] = (
                    backtest_results.iloc[i]['cash'] + position_value
                )
            
            # 计算最大回撤
            backtest_results['peak'] = backtest_results['equity'].cummax()
            backtest_results['drawdown'] = (backtest_results['peak'] - backtest_results['equity']) / backtest_results['peak']
            max_drawdown = backtest_results['drawdown'].max() * 100  # 转换为百分比
            
            # 计算总收益率
            if len(backtest_results) > 0:
                final_equity = backtest_results.iloc[-1]['equity']
                total_return = ((final_equity / initial_capital) - 1) * 100  # 转换为百分比
            else:
                total_return = 0.0
            
            return {
                'buy_signals': buy_signals,
                'sell_signals': sell_signals,
                'signal_ratio': signal_ratio,
                'total_return': total_return,
                'max_drawdown': max_drawdown
            }
        except Exception as e:
            logger.warning(f"评估性能指标失败: {e}")
            return {
                'buy_signals': 0,
                'sell_signals': 0,
                'signal_ratio': 0.0,
                'total_return': 0.0,
                'max_drawdown': 0.0
            } 