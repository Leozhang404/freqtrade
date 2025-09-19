# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these imports ---
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from pandas import DataFrame
from typing import Dict, Optional, Union, Tuple
from scipy.signal import find_peaks

from freqtrade.strategy import (
    IStrategy,
    Trade,
    Order,
    PairLocks,
    informative,  # @informative decorator
    # Hyperopt Parameters
    BooleanParameter,
    CategoricalParameter,
    DecimalParameter,
    IntParameter,
    RealParameter,
    # timeframe helpers
    timeframe_to_minutes,
    timeframe_to_next_date,
    timeframe_to_prev_date,
    # Strategy helper functions
    merge_informative_pair,
    stoploss_from_absolute,
    stoploss_from_open,
    AnnotationType,
)

# --------------------------------
# Add your lib to import here
import talib.abstract as ta
from technical import qtpylib
import logging

logger = logging.getLogger(__name__)


class WaveStrategy(IStrategy):
    """
    WaveStrategy - 波段趋势策略 v2.1
    
    适用于波动性市场的回调买入策略，寻找市场中的波段机会。
    策略通过检测市场周期、回调深度、价格稳定性和交易量变化来生成交易信号。
    
    v2.0 新增功能：
    - 多时间框架趋势一致性检查
    - 环境自适应参数设置
    - 动态止损和分层获利
    
    v2.1 Flash买入增强：
    - 传统Flash：基于价格急速下跌的z-score检测
    - 突破Flash：基于RPVR极低位(≤0.05) + 当期下跌1.5%+ + 高成交量
    - 智能融合：将RPVR"失效"状态转化为有价值的买入信号
    - 精准过滤：避免低位时信号过于频繁，确保买入时机的精准性
    
    v2.2 实时信号优化：
    - 实时友好：当前K线即可产生信号，不等待下一根K线确认
    - 差异化去重：闪崩信号保持高敏感度，回调信号适度去重
    - 智能冷却：闪崩冷却期减半，避免错过瞬间机会
    - 企稳检测：综合价格、下影线等多重因素判断底部企稳
    - 下跌趋势检测：可选的严格模式，只在明显下跌后企稳时产生回调信号
    - 参数可调：可通过超参数优化调整冷却期、企稳阈值和趋势要求
    """
    
    # Strategy interface version - allow new iterations of the strategy interface.
    # Check the documentation or the Sample strategy to get the latest version.
    INTERFACE_VERSION = 3

    # ===========================================
    # 1. 核心配置属性 (Core Configuration Attributes)
    # ===========================================
    
    # Optimal timeframe for the strategy.
    timeframe = "5m"

    # Can this strategy go short?
    can_short: bool = False
    
    # 启用多次买入功能
    position_adjustment_enable: bool = True
    max_entry_position_adjustment: int = 2  # 最多3次额外买入

    # Minimal ROI designed for the strategy.
    # This attribute will be overridden if the config file contains "minimal_roi".
    minimal_roi = {
        "0":   0.20,    # 开仓即刻：20%强制退出 (降低门槛)
        "60":  0.1,    # 60分钟后：10%强制退出
        "180": 0.08,    # 3小时后：8%强制退出  
        "360": 0.05,    # 6小时后：5%强制退出
        "720": 0.03,    # 12小时后：3%强制退出
        "1440": 0.025    # 24小时后：2.5%强制退出 (保底线)
    }

    # Optimal stoploss designed for the strategy.
    # This attribute will be overridden if the config file contains "stoploss".
    stoploss = -0.15  # 默认15%止损，将通过custom_stoploss动态调整

    # Max open trades for the strategy
    max_open_trades: int = 15

    # ===========================================
    # 可选配置属性 (Optional Configuration Attributes)
    # ===========================================
    
    # Trailing stoploss - 启用内置移动止损 (优化版)
    trailing_stop = True
    trailing_only_offset_is_reached = True     # 只在达到盈利阈值后启动
    trailing_stop_positive = 0.015             # 盈利时保持1%的止损距离 (从2%降低)
    trailing_stop_positive_offset = 0.04       # 盈利10%后启动移动止损 (从12%大幅降低)

    # Run "populate_indicators()" only for new candle.
    # 暂时设置为False以解决周期值固定不变的问题
    process_only_new_candles = False  # 原值：True
    use_custom_stoploss = True

    # These values can be overridden in the config.
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = True

    # Number of candles the strategy requires before producing valid signals
    # 优化：减少启动蜡烛数量以提高性能
    startup_candle_count: int = 200

    # ===========================================
    # 波段趋势策略参数 (Wave Strategy Parameters)
    # ===========================================
    
    # 策略参数 - 可通过超参数优化 (调整为更合理的默认值)
    retracement_threshold = DecimalParameter(0.01, 0.1, default=0.05, space="buy", optimize=True)
    # profit_target_ratio = DecimalParameter(0.6, 1.0, default=0.809, space="sell", optimize=True)  # 未在策略中使用，已禁用
    window_size = IntParameter(100, 300, default=520, space="buy", optimize=True)
    flash_crash_strength_threshold = DecimalParameter(0.4, 0.9, default=0.721, space="buy", optimize=True)
    
    # ===========================================
    # ⭐ 重要参数 - 建议优化（6个）
    # ===========================================
    volume_signal_threshold = DecimalParameter(1.0, 2.0, default=1.8, space="buy", optimize=True)
    rpvr_buy_threshold = DecimalParameter(0.1, 0.9, default=0.651, space="buy", optimize=True)
    # oscillation_score_threshold = DecimalParameter(0.2, 0.8, default=0.539, space="buy", optimize=False)  # 未使用，已移除
    min_cycle_duration = IntParameter(3, 8, default=6, space="buy", optimize=True)
    volume_decline_threshold = DecimalParameter(-0.15, -0.02, default=-0.05, space="sell", optimize=True)
    rsi_high_threshold = IntParameter(65, 80, default=74, space="sell", optimize=True)
    
    # ===========================================
    # ❓ 可选参数 - 固定值（3个）
    # ===========================================
    # price_stabilizing_threshold = DecimalParameter(0.005, 0.02, default=0.01, space="buy", optimize=False)  # 未使用，已移除
    max_sideways_duration = IntParameter(12, 48, default=24, space="buy", optimize=False)
    momentum_lookback_period = IntParameter(20, 60, default=40, space="sell", optimize=False)  # 15m框架：40期=10小时
    
    # ===========================================
    # ❌ 细节参数 - 固定值（2个）  
    # ===========================================
    min_bearish_candles = IntParameter(1, 5, default=2, space="sell", optimize=False)
    upper_shadow_ratio_threshold = DecimalParameter(0.8, 2.0, default=1.0, space="sell", optimize=False)
    
    # ===========================================
    # 信号去重控制参数 (Signal Deduplication Parameters)
    # ===========================================
    enable_signal_deduplication = BooleanParameter(default=True, space="buy", optimize=False)  # 是否启用信号去重
    signal_cooldown_period = IntParameter(2, 6, default=3, space="buy", optimize=False)  # 信号冷却期（K线数）
    price_stabilizing_threshold = DecimalParameter(0.001, 0.005, default=0.002, space="buy", optimize=False)  # 价格企稳阈值
    require_downtrend_for_retracement = BooleanParameter(default=True, space="buy", optimize=False)  # 回调信号是否要求明显下跌趋势
    # ===========================================
    # 分层止盈控制参数 (Layered Exit Parameters)
    # ===========================================
    enable_layered_exit = BooleanParameter(default=True, space="sell", optimize=False)  # 启用分层止盈
    early_exit_base_probability = DecimalParameter(0.02, 0.06, default=0.06, space="sell", optimize=True)  # 早期止盈基础概率

    # ===========================================
    # 2. informative 时间框架方法 (Multi-Timeframe Analysis)
    # ===========================================
    
    @informative('1h')
    def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        1小时时间框架指标计算 - 主趋势判断和市场周期检测
        """
        logger.info("populate_indicators_1h - 1h dataframe shape: {}".format(dataframe.shape))
        # 1. 主趋势判断 (Existing logic)
        dataframe['ma20'] = ta.SMA(dataframe, timeperiod=20)
        dataframe['ma20_slope'] = dataframe['ma20'].diff(5) / dataframe['ma20'].shift(5)

        # 2. 市场周期检测 (New logic, moved from detect_market_cycles)
        # 直接在完整的1h dataframe上检测周期
        cycles = self.detect_cycles(dataframe)
        
        # 添加調試日志
        logger.debug(f"populate_indicators_1h - 1h dataframe shape: {dataframe.shape}, detected cycles: {len(cycles) if cycles else 0}")
        if cycles:
            cycle_info = "; ".join([f"Cycle{i+1}: peak={c.get('peak_value', 'N/A'):.4f}, trough={c.get('trough_value', 'N/A'):.4f}" for i, c in enumerate(cycles)])
            logger.debug(f"All Cycles: {cycle_info}")

        # 记录RPVR计算方法分布
        if 'rpvr_calculation_method' in dataframe.columns:
            method_counts = dataframe['rpvr_calculation_method'].value_counts()
            logger.info(f"populate_indicators_1h - RPVR calculation methods: {method_counts.to_dict()}")

        # 初始化周期相关列
        dataframe['cycle_peak_value'] = np.nan
        dataframe['cycle_trough_value'] = np.nan
        # dataframe['cycle_profit_target'] = np.nan  # 未在策略中使用，已禁用
        dataframe['in_retracement'] = 0
        # dataframe['approaching_target'] = 0  # 未在策略中使用，已禁用
        dataframe['retracement_pct'] = 0.0
        dataframe['rise_from_low'] = 0.0
        dataframe['rpvr'] = 0.5
        # dataframe['oscillation_score'] = 0.7  # 未使用，已移除

        if cycles and len(cycles) >= 1:
            # Simple uniform cycle filling: each cycle gets fixed peak/trough values
            logger.debug(f"Found {len(cycles)} cycles for cycle value filling")
            
            # Initialize all values to NaN first
            dataframe['cycle_peak_value'] = np.nan
            dataframe['cycle_trough_value'] = np.nan
            
            # Apply detected cycles: assign uniform values for each complete cycle
            for i, cycle in enumerate(cycles):
                peak_idx = cycle['peak_idx']
                peak_value = cycle['peak_value']
                trough_value = cycle['trough_value']
                
                # Determine cycle end: next cycle's peak or end of data
                if i + 1 < len(cycles):
                    cycle_end = cycles[i + 1]['peak_idx']
                else:
                    cycle_end = len(dataframe)
                
                # Assign uniform values across the entire cycle period
                dataframe.iloc[peak_idx:cycle_end, dataframe.columns.get_loc('cycle_peak_value')] = peak_value
                dataframe.iloc[peak_idx:cycle_end, dataframe.columns.get_loc('cycle_trough_value')] = trough_value
            
            # Fill any remaining NaN values (before first cycle) with simple rolling max/min
            first_cycle_start = cycles[0]['peak_idx'] if cycles else 0
            if first_cycle_start > 0:
                # Use 24-hour rolling window for pre-cycle data
                rolling_window = min(24, first_cycle_start)
                for idx in range(first_cycle_start):
                    start_idx = max(0, idx - rolling_window + 1)
                    if pd.isna(dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')]):
                        dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')] = dataframe.iloc[start_idx:idx+1]['high'].max()
                        dataframe.iloc[idx, dataframe.columns.get_loc('cycle_trough_value')] = dataframe.iloc[start_idx:idx+1]['low'].min()
            
            logger.debug(f"Uniform cycle values applied. Sample: peak={dataframe['cycle_peak_value'].iloc[-1]:.4f}, trough={dataframe['cycle_trough_value'].iloc[-1]:.4f}")
        else:
            # No cycles detected - use simple rolling max/min for all data
            logger.debug("No cycles detected, using rolling window for all data")
            rolling_window = 48  # 48-hour rolling window
            for idx in range(len(dataframe)):
                start_idx = max(0, idx - rolling_window + 1)
                dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')] = dataframe.iloc[start_idx:idx+1]['high'].max()
                dataframe.iloc[idx, dataframe.columns.get_loc('cycle_trough_value')] = dataframe.iloc[start_idx:idx+1]['low'].min()
            
        # 4. 计算并存储RPVR所需的波动范围 (确保所有行都有有效值)
        # 先用滚动窗口作为基础，确保没有NaN
        base_period = max(20, len(dataframe) // 10)  # 基础窗口：至少20小时
        base_rolling_high = dataframe['high'].rolling(window=base_period, min_periods=1).max()
        base_rolling_low = dataframe['low'].rolling(window=base_period, min_periods=1).min()
        
        # 初始化为基础值，确保所有行都有值
        dataframe['volatility_range_high'] = base_rolling_high
        dataframe['volatility_range_low'] = base_rolling_low
        dataframe['rpvr_calculation_method'] = 'rolling_base'  # 默认方法
    
        n_recent_cycles = 3
        if len(cycles) >= n_recent_cycles:
            # 优先使用周期方法，覆盖部分基础值
            recent_cycles = cycles[-n_recent_cycles:]
            recent_high = max(c['peak_value'] for c in recent_cycles)
            recent_low = min(c['trough_value'] for c in recent_cycles)
            
            # 从第一个周期开始覆盖
            start_idx = recent_cycles[0]['peak_idx']
            dataframe.loc[dataframe.index[start_idx]:, 'volatility_range_high'] = recent_high
            dataframe.loc[dataframe.index[start_idx]:, 'volatility_range_low'] = recent_low
            dataframe.loc[dataframe.index[start_idx]:, 'rpvr_calculation_method'] = 'cycles'
        elif len(cycles) >= 1:
            # 周期不足时，使用可用周期 + 滚动范围的组合
            available_cycles = cycles
            cycle_high = max(c['peak_value'] for c in available_cycles)
            cycle_low = min(c['trough_value'] for c in available_cycles)
            
            # 使用较长的滚动窗口
            rolling_period = max(48, len(dataframe) // 4)
            rolling_high = dataframe['high'].rolling(window=rolling_period, min_periods=1).max()
            rolling_low = dataframe['low'].rolling(window=rolling_period, min_periods=1).min()
            
            # 从第一个周期开始使用组合方法
            start_idx = available_cycles[0]['peak_idx']
            combined_high = np.maximum(cycle_high, rolling_high[start_idx:])
            combined_low = np.minimum(cycle_low, rolling_low[start_idx:])
            
            dataframe.loc[dataframe.index[start_idx]:, 'volatility_range_high'] = combined_high
            dataframe.loc[dataframe.index[start_idx]:, 'volatility_range_low'] = combined_low
            dataframe.loc[dataframe.index[start_idx]:, 'rpvr_calculation_method'] = 'hybrid'

        # # 5. 计算连续性波动评分 (与volatility_range同级)
        # oscillation_score = self.evaluate_oscillation_pattern(cycles)
        # dataframe['oscillation_score'] = oscillation_score
        
        # 移除未使用的1h momentum_weakening计算以提高性能
        # 注释原因：momentum_weakening_1h在买卖逻辑中未被使用，只使用15m和5m版本
        # dataframe['momentum_weakening'] = 0
        # start_idx = max(self.momentum_lookback_period.value, len(dataframe) - 100)
        # for i in range(start_idx, len(dataframe)):
        #     if self.detect_momentum_weakening_at_index(dataframe, i):
        #         dataframe.loc[dataframe.index[i], 'momentum_weakening'] = 1

        return dataframe
    
    @informative('15m')
    def populate_indicators_15m(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        15分钟时间框架指标计算 - 中期趋势确认 + 动能减弱检测
        
        v2.1 重要优化：将核心创新算法从1h迁移到15m
        
        优势对比：
        - 1h版本：精确度⭐⭐⭐⭐⭐ 时效性⭐⭐ (最多60分钟滞后)
        - 15m版本：精确度⭐⭐⭐⭐⭐ 时效性⭐⭐⭐⭐ (最多15分钟滞后)
        - 算法完全相同，只是时间框架更及时
        """
        logger.info("populate_indicators_15m - 15m dataframe shape: {}".format(dataframe.shape))
        # 计算15分钟MA20用于中期趋势确认
        dataframe['ma20'] = ta.SMA(dataframe, timeperiod=20)
        dataframe['ma20_slope'] = dataframe['ma20'].diff(5) / dataframe['ma20'].shift(5)
        
        # 计算RSI用于动能减弱检测
        dataframe['rsi'] = ta.RSI(dataframe)
        
        # 计算布林带用于动能减弱检测
        bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe['bb_middleband'] = bollinger['mid']
        
        # 动能减弱检测 (在15m上计算) - 性能优化：只检测最近50个点
        # 回看期：40个15分钟 = 10小时 (与原1h版本的10小时等效)
        dataframe['momentum_weakening'] = 0
        start_idx = max(self.momentum_lookback_period.value, len(dataframe) - 50)
        for i in range(start_idx, len(dataframe)):
            if self.detect_momentum_weakening_at_index(dataframe, i):
                dataframe.loc[dataframe.index[i], 'momentum_weakening'] = 1
        
        return dataframe

    # ===========================================
    # 3. 核心方法 (必须实现) (Core Methods - Must be Implemented)
    # ===========================================

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        计算技术指标 - 必须实现的方法
        
        Performance Note: For the best performance be frugal on the number of indicators
        you are using. Let uncomment only the indicator you are using in your strategies
        or your hyperopt configuration, otherwise you will waste your memory and CPU usage.
        
        :param dataframe: Dataframe with data from the exchange
        :param metadata: Additional information, like the currently traded pair
        :return: a Dataframe with all mandatory indicators for the strategies
        """
        import time
        start_time = time.time()
        
        # Convert index to DatetimeIndex right away
        if not isinstance(dataframe.index, pd.DatetimeIndex):
            dataframe.index = pd.to_datetime(dataframe['date'], utc=True)
            dataframe.index.name = 'date'

        # 性能监控：只在日志级别为DEBUG时打印详细信息
        pair = metadata.get('pair', 'unknown') if metadata else 'unknown'
        
        # 添加时间框架诊断
        # logger.info(f"populate_indicators - Strategy timeframe: {self.timeframe}")
        # logger.info(f"populate_indicators - Input dataframe columns: {list(dataframe.columns)}")

        # --- Data Quality & Sanitization ---
        # Fix for intermittent NaN in count columns from data source
        count_cols = [col for col in dataframe.columns if '_count' in col]
        if count_cols and any(dataframe[c].isnull().any() for c in count_cols):
            logger.info(f"Sanitizing count columns with NaNs: {[c for c in count_cols if dataframe[c].isnull().any()]}")
            for col in count_cols:
                # Use forward fill, then backfill for any NaNs at the start
                dataframe[col] = dataframe[col].ffill().bfill()
                # If still NaN (entire column is NaN), fill with 0
                if dataframe[col].isnull().all():
                    dataframe[col] = 0
        
        # --- Base Indicator Calculation ---
        dataframe['price_change'] = dataframe['close'].pct_change()
        dataframe['ma20'] = ta.SMA(dataframe, timeperiod=20)
        dataframe['ma20_slope'] = dataframe['ma20'].pct_change()
        dataframe['rsi'] = ta.RSI(dataframe)
        bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe['bb_lowerband'] = bollinger['lower']
        dataframe['bb_middleband'] = bollinger['mid']
        dataframe['bb_upperband'] = bollinger['upper']
        
        dataframe = self.calculate_statistical_indicators(dataframe)
        dataframe = self.analyze_multi_timeframe_trends(dataframe)
        dataframe = self.apply_adaptive_parameters(dataframe)

        # 添加实时动能减弱检测 (5m) - 性能优化：只在最近数据上运行
        if len(dataframe) > 100:
            # 只对最近100个点进行实时检测以提高性能
            recent_df = dataframe.tail(100).copy()
            recent_df = self.detect_realtime_momentum_weakening(recent_df)
            # 初始化整个列，然后只更新最近的部分
            if 'realtime_momentum_weakening' not in dataframe.columns:
                dataframe['realtime_momentum_weakening'] = 0
            dataframe.loc[recent_df.index, 'realtime_momentum_weakening'] = recent_df['realtime_momentum_weakening']
        else:
            dataframe = self.detect_realtime_momentum_weakening(dataframe)

        # 性能监控：记录总耗时
        total_time = time.time() - start_time
        if total_time > 5.0:  # 只有当耗时超过5秒时才警告
            logger.warning(f"WARNING {pair} - populate_indicators took {total_time:.2f}s (shape: {dataframe.shape})")
        
        return dataframe

    
    def analyze_multi_timeframe_trends(self, dataframe: DataFrame) -> DataFrame:
        """
        多时间框架趋势分析 - v2.0新增,时间框架判断依据综合趋势强度和一致性
        分析1h、15m、5m三个时间框架的趋势一致性，
        并根据趋势强度和一致性确定市场环境

        """
        
        # 实时计算回调状态和百分比 (使用主timeframe收盘价和1h周期高点)
        if 'cycle_peak_value_1h' in dataframe.columns:
            dataframe['in_retracement_1h'] = np.where(
                dataframe['close'] < dataframe['cycle_peak_value_1h'], 1, 0
            )
            dataframe['retracement_pct_1h'] = (
                (dataframe['cycle_peak_value_1h'] - dataframe['close']) /
                dataframe['cycle_peak_value_1h']
            ).fillna(0.0)
            # 确保百分比不会是负数 (当价格超过上一个高点时)
            dataframe.loc[dataframe['retracement_pct_1h'] < 0, 'retracement_pct_1h'] = 0.0
            
            # 新增：回调趋势强度判断
            # 检查最近几根K线是否呈现回调趋势 (价格逐步走低)
            dataframe['retracement_trending'] = np.where(
                (dataframe['in_retracement_1h'] > 0) & 
                (dataframe['close'] < dataframe['close'].shift(1) * 0.999) &  # 当前价格需要真正低于前一期
                (dataframe['close'].shift(1) < dataframe['close'].shift(2) * 0.999) &  # 前一期也要真正低于前前期
                (dataframe['close'] < dataframe['close'].shift(3) * 0.995),  # 新增：当前价格需要明显低于3期前
                1, 0
            )
        else:
            # 周期检测失败时的备用逻辑：使用简化的回调检测
            # 当价格低于20期最高价时认为是回调
            dataframe['recent_high'] = dataframe['high'].rolling(window=20).max()
            dataframe['in_retracement_1h'] = np.where(
                dataframe['close'] < dataframe['recent_high'] * 0.98, 1, 0  # 价格低于最近高点2%
            )
            dataframe['retracement_pct_1h'] = (
                (dataframe['recent_high'] - dataframe['close']) / dataframe['recent_high']
            ).fillna(0.0).clip(0.0, 1.0)
            
            # 备用的趋势判断
            dataframe['retracement_trending'] = np.where(
                (dataframe['in_retracement_1h'] > 0) & 
                (dataframe['close'] < dataframe['close'].shift(1) * 0.999) &  # 当前价格需要真正低于前一期
                (dataframe['close'].shift(1) < dataframe['close'].shift(2) * 0.999) &  # 前一期也要真正低于前前期  
                (dataframe['close'] < dataframe['close'].shift(3) * 0.995),  # 新增：当前价格需要明显低于3期前
                1, 0
            )

        # 计算从1h周期低点到实时收盘价的涨幅
        if 'cycle_trough_value_1h' in dataframe.columns:
            dataframe['rise_from_low_1h'] = (
                (dataframe['close'] - dataframe['cycle_trough_value_1h']) /
                dataframe['cycle_trough_value_1h']
            )
            # 确保涨幅不会是负数
            dataframe.loc[dataframe['rise_from_low_1h'] < 0, 'rise_from_low_1h'] = 0.0
        else:
            dataframe['recent_low'] = dataframe['low'].rolling(window=20).min()
            dataframe['rise_from_low_1h'] = (
                (dataframe['close'] - dataframe['recent_low']) / dataframe['recent_low']
            ).fillna(0.0).clip(0.0, None)
        
        # 实时判断是否接近1h周期的目标价位（已禁用，未在策略中使用）
        # if 'cycle_profit_target_1h' in dataframe.columns:
        #     # 使用1m的收盘价 dataframe['close'] 和 1h的周期目标 dataframe['cycle_profit_target_1h']
        #     dataframe['approaching_target_1h'] = np.where(
        #         (dataframe['cycle_profit_target_1h'] > 0) &
        #         (dataframe['close'] >= dataframe['cycle_profit_target_1h'] * 0.9), 1, 0
        #     )
        # else:
        #     dataframe['approaching_target_1h'] = 0
            

        if 'volatility_range_high_1h' in dataframe.columns:
            range_high = dataframe['volatility_range_high_1h']
            range_low = dataframe['volatility_range_low_1h']
            range_size = range_high - range_low
            current_price = dataframe['close']
            
            # 检测价格突破情况并动态扩展范围
            price_above_range = current_price > range_high
            price_below_range = current_price < range_low
            
            # 动态调整范围以包含当前价格
            adjusted_high = np.where(price_above_range, current_price, range_high)
            adjusted_low = np.where(price_below_range, current_price, range_low)
            adjusted_range_size = adjusted_high - adjusted_low
            
            # 计算扩展RPVR
            rpvr_raw = (current_price - adjusted_low) / adjusted_range_size
            
            # 处理特殊情况
            rpvr_raw = np.where(np.isinf(rpvr_raw), np.nan, rpvr_raw)
            
            # 对于零范围的情况，给予中性值
            zero_range_mask = (adjusted_range_size == 0) | np.isnan(adjusted_range_size)
            rpvr_raw = np.where(np.isnan(rpvr_raw), 0.5, rpvr_raw)
            rpvr_raw = np.where(zero_range_mask, 0.5, rpvr_raw)
            
            # 扩展RPVR: 支持 >1.0 和 <0.0 的情况
            # 但为了策略稳定性，仍然限制在合理范围内
            dataframe['rpvr_1h'] = np.clip(rpvr_raw, -0.5, 1.5)  # 允许-50%到150%的范围
            
            # 移除调试指标以提高性能 (这些指标仅用于调试，未在买卖逻辑中使用)
            # dataframe['rpvr_breakthrough_up'] = price_above_range.astype(int)
            # dataframe['rpvr_breakthrough_down'] = price_below_range.astype(int)
            # dataframe['rpvr_original'] = np.clip(rpvr_original_raw, 0.0, 1.0)
        else:
            dataframe['rpvr_1h'] = 0.5
            # 移除调试指标赋值
            # dataframe['rpvr_breakthrough_up'] = 0
            # dataframe['rpvr_breakthrough_down'] = 0
            # dataframe['rpvr_original'] = 0.5
            
        # 计算趋势强度 (基于MA20斜率)
        dataframe['trend_strength_1h'] = abs(dataframe['ma20_slope_1h']) * 100
        dataframe['trend_strength_15m'] = abs(dataframe['ma20_slope_15m']) * 100  
        dataframe['trend_strength_5m'] = abs(dataframe['ma20_slope']) * 100
        
        # 计算趋势方向 (1=上升, 0=平稳, -1=下降)
        dataframe['trend_direction_1h'] = np.where(dataframe['ma20_slope_1h'] > 0.001, 1,
                                                  np.where(dataframe['ma20_slope_1h'] < -0.001, -1, 0))
        dataframe['trend_direction_15m'] = np.where(dataframe['ma20_slope_15m'] > 0.001, 1,
                                                   np.where(dataframe['ma20_slope_15m'] < -0.001, -1, 0))
        dataframe['trend_direction_5m'] = np.where(dataframe['ma20_slope'] > 0.001, 1,
                                                  np.where(dataframe['ma20_slope'] < -0.001, -1, 0))
        
        # 计算综合趋势强度 (0-100)
        dataframe['combined_trend_strength'] = (
            dataframe['trend_strength_1h'] * 0.5 +
            dataframe['trend_strength_15m'] * 0.3 + 
            dataframe['trend_strength_5m'] * 0.2
        ).clip(0, 100)
        
        # 计算趋势一致性 (0-100)
        # 三个时间框架方向相同程度
        direction_sum = abs(dataframe['trend_direction_1h'] + dataframe['trend_direction_15m'] + dataframe['trend_direction_5m'])
        dataframe['trend_consistency'] = np.where(direction_sum == 3, 100,  # 完全一致
                                                 np.where(direction_sum == 2, 70,   # 2个一致
                                                         np.where(direction_sum == 1, 40, 10)))  # 1个或0个一致
        
        # 计算综合趋势信号 (0-10000)
        dataframe['trend_signal'] = dataframe['combined_trend_strength'] * dataframe['trend_consistency']
        
        # 确定市场环境 (强熊市, 弱熊市, 震荡, 弱牛市, 强牛市)
        dataframe['market_regime'] = 'sideways'  # 默认震荡
        
        # 添加调试信息：查看实际数值分布
        if len(dataframe) > 0:
            trend_strength_stats = {
                'min': dataframe['combined_trend_strength'].min(),
                'max': dataframe['combined_trend_strength'].max(), 
                'mean': dataframe['combined_trend_strength'].mean(),
                'median': dataframe['combined_trend_strength'].median()
            }
            consistency_stats = {
                'min': dataframe['trend_consistency'].min(),
                'max': dataframe['trend_consistency'].max(),
                'mean': dataframe['trend_consistency'].mean(), 
                'median': dataframe['trend_consistency'].median()
            }
            logger.debug(f"Trend Strength Stats: {trend_strength_stats}")
            logger.debug(f"Trend Consistency Stats: {consistency_stats}")
            
            # 查看方向分布
            direction_1h_dist = dataframe['trend_direction_1h'].value_counts().to_dict()
            direction_15m_dist = dataframe['trend_direction_15m'].value_counts().to_dict()
            direction_5m_dist = dataframe['trend_direction_5m'].value_counts().to_dict()
            logger.debug(f"Direction Distribution - 1h: {direction_1h_dist}, 15m: {direction_15m_dist}, 5m: {direction_5m_dist}")
        
        # 极大降低门槛，适应真实市场数据特征
        # 强牛市: 趋势强度>5, 一致性>70, 1h+15m都向上
        strong_bull = ((dataframe['combined_trend_strength'] > 5) & 
                      (dataframe['trend_consistency'] > 70) &
                      (dataframe['trend_direction_1h'] == 1) &
                      (dataframe['trend_direction_15m'] == 1))
        dataframe.loc[strong_bull, 'market_regime'] = 'strong_bull'
        
        # 弱牛市: 趋势强度>2, 一致性>40, 1h向上
        weak_bull = ((dataframe['combined_trend_strength'] > 2) &
                    (dataframe['trend_consistency'] > 40) &
                    (dataframe['trend_direction_1h'] == 1))
        dataframe.loc[weak_bull, 'market_regime'] = 'weak_bull'
        
        # 强熊市: 趋势强度>5, 一致性>70, 1h+15m都向下
        strong_bear = ((dataframe['combined_trend_strength'] > 5) &
                      (dataframe['trend_consistency'] > 70) &
                      (dataframe['trend_direction_1h'] == -1) &
                      (dataframe['trend_direction_15m'] == -1))
        dataframe.loc[strong_bear, 'market_regime'] = 'strong_bear'
        
        # 弱熊市: 趋势强度>2, 一致性>40, 1h向下
        weak_bear = ((dataframe['combined_trend_strength'] > 2) &
                    (dataframe['trend_consistency'] > 40) &
                    (dataframe['trend_direction_1h'] == -1))
        dataframe.loc[weak_bear, 'market_regime'] = 'weak_bear'
        
        # 补充判断：基于方向一致性的简化识别（任何趋势强度）
        # 如果1h和15m方向一致且非0，优先判断为对应方向的弱趋势
        direction_consistent_bull = (
            (dataframe['trend_direction_1h'] == 1) & 
            (dataframe['trend_direction_15m'] == 1) &
            (dataframe['market_regime'] == 'sideways')  # 只在还未分类时补充
        )
        dataframe.loc[direction_consistent_bull, 'market_regime'] = 'weak_bull'
        
        direction_consistent_bear = (
            (dataframe['trend_direction_1h'] == -1) & 
            (dataframe['trend_direction_15m'] == -1) &
            (dataframe['market_regime'] == 'sideways')  # 只在还未分类时补充
        )
        dataframe.loc[direction_consistent_bear, 'market_regime'] = 'weak_bear'
        
        # 最后简化判断：仅基于1h方向（任何趋势强度）
        simple_bull = (
            (dataframe['trend_direction_1h'] == 1) &
            (dataframe['market_regime'] == 'sideways')  # 只在还未分类时补充
        )
        dataframe.loc[simple_bull, 'market_regime'] = 'weak_bull'
        
        simple_bear = (
            (dataframe['trend_direction_1h'] == -1) &
            (dataframe['market_regime'] == 'sideways')  # 只在还未分类时补充  
        )
        dataframe.loc[simple_bear, 'market_regime'] = 'weak_bear'
        
        # 震荡: 其他情况保持默认值sideways（仅当1h方向为0时）
        
        return dataframe

    def apply_adaptive_parameters(self, dataframe: DataFrame) -> DataFrame:
        """
        根据市场环境应用自适应参数 - v2.0新增
        """
        # 环境自适应乘数矩阵 (基准为'sideways'=1.0)
        param_multipliers = {
            # 参数: [强熊市, 弱熊市, 震荡, 弱牛市, 强牛市]
            # 熊市要求更严格的信号(乘数>1), 牛市放宽信号要求(乘数<1)
            'retracement_threshold': {
                'strong_bear': 1.6, 'weak_bear': 1.3, 'sideways': 1.0, 
                'weak_bull': 0.8, 'strong_bull': 0.7
            },
            # rpvr越低越好, 所以牛市乘数>1(放宽), 熊市<1(收紧)
            'rpvr_threshold': {
                'strong_bear': 0.4, 'weak_bear': 0.7, 'sideways': 1.0, 
                'weak_bull': 1.3, 'strong_bull': 1.6
            },
            # 'oscillation_threshold': {  # 移除未使用的参数
            #     'strong_bear': 1.3, 'weak_bear': 1.15, 'sideways': 1.0, 
            #     'weak_bull': 0.85, 'strong_bull': 0.7
            # },
            'flash_threshold': {
                'strong_bear': 1.15, 'weak_bear': 1.1, 'sideways': 1.0, 
                'weak_bull': 0.9, 'strong_bull': 0.8
            },
            'volume_threshold': {
                'strong_bear': 1.4, 'weak_bear': 1.2, 'sideways': 1.0, 
                'weak_bull': 0.9, 'strong_bull': 0.8
            }
        }

        # 将矩阵键映射到策略中的参数属性名
        param_mapping = {
            'retracement_threshold': self.retracement_threshold,
            'rpvr_threshold': self.rpvr_buy_threshold,
            # 'oscillation_threshold': self.oscillation_score_threshold,  # 移除未使用的参数
            'flash_threshold': self.flash_crash_strength_threshold,
            'volume_threshold': self.volume_signal_threshold
        }

        # 根据market_regime应用相应参数
        for param_key, regime_multipliers in param_multipliers.items():
            # 获取参数的基准值
            base_value = param_mapping[param_key].value
            
            # 计算自适应乘数
            multiplier = dataframe['market_regime'].map(regime_multipliers).fillna(1.0)
            
            # 计算并应用最终的自适应参数
            dataframe[f'adaptive_{param_key}'] = base_value * multiplier
        
        return dataframe
    
    def get_trend_filter(self, dataframe: DataFrame) -> dict:
        """
        获取基于趋势一致性的交易过滤条件 - v2.0新增
        """
        # 添加市场环境统计调试
        regime_counts = dataframe['market_regime'].value_counts()
        logger.info(f"Market regime distribution: {regime_counts.to_dict()}")
        
        # 允许回调买入的条件：修改为更宽松的条件
        # 原来只允许牛市，现在允许牛市+震荡市场
        allow_retracement = (dataframe['market_regime'].isin(['weak_bull', 'strong_bull', 'sideways']))
        
        # 允许闪崩买入的条件：除强下降趋势外都允许
        allow_flash = (dataframe['market_regime'] != 'strong_bear')  # 非强熊市
        
        logger.info(f"Trend filter - allow_retracement: {allow_retracement.sum()}/{len(allow_retracement)}, allow_flash: {allow_flash.sum()}/{len(allow_flash)}")
        
        return {
            'allow_retracement_buy': allow_retracement,
            'allow_flash_buy': allow_flash
        }

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        生成入场信号 - 必须实现的方法 (v2.0 环境自适应版本)
        
        Based on TA indicators, populates the entry signal for the given dataframe
        :param dataframe: DataFrame
        :param metadata: Additional information, like the currently traded pair
        :return: DataFrame with entry columns populated
        """
        
        # 初始化入场信号列
        dataframe.loc[:, 'enter_long'] = 0
        
        # 应用环境自适应参数
        # dataframe = self.apply_adaptive_parameters(dataframe) # This is now called in populate_indicators
        
        # 获取趋势过滤条件
        trend_filter = self.get_trend_filter(dataframe)
        
        # 1. 回调买入条件 (优化版 - 放宽条件以增加信号)
        
        # 主回调条件 (原严格版本)
        strict_retracement = (
            (dataframe['retracement_trending'] > 0) &
            (dataframe['rpvr_1h'] < dataframe['adaptive_rpvr_threshold']) &
            (dataframe['smart_volume_confirmation'] > 0) &
            (
                (dataframe['retracement_trending'].shift(1) > 0) |
                (dataframe['price_change'].abs() < 0.015)
            ) &
            trend_filter['allow_retracement_buy'] &
            (dataframe['volume'] > 0)
        )
        
        # 备用回调条件 (放宽版本 - 当1h数据不可用时)
        relaxed_retracement = (
            # 使用5m数据的简化回调判断
            (dataframe['close'] < dataframe['close'].rolling(20).max() * 0.97) &  # 价格低于20期高点3%
            (dataframe['close'] < dataframe['close'].shift(6)) &  # 价格连续下降
            (dataframe['rsi'] < 45) &  # RSI偏低
            (dataframe['smart_volume_confirmation'] > 0) &  # 成交量确认
            trend_filter['allow_retracement_buy'] &
            (dataframe['volume'] > 0)
        )
        
        # 组合回调条件
        retracement_conditions = strict_retracement | relaxed_retracement
        
        # 2. 闪崩买入条件 (环境自适应 + 突破低位)
        
        # Flash信号1: 传统价格闪崩
        traditional_flash = (
            (dataframe['flash_crash_strength'] >= dataframe['adaptive_flash_threshold']) &
            # 智能交易量确认：根据信号强度动态调整交易量要求
            (
                ((dataframe['flash_crash_strength'] >= 0.8) & (dataframe['volume_ratio'] > 0.8)) |  # 强信号，低volume要求
                ((dataframe['flash_crash_strength'] >= 0.7) & (dataframe['volume_ratio'] > 0.9)) |  # 中等信号
                ((dataframe['flash_crash_strength'] >= 0.6) & (dataframe['volume_ratio'] > 1.0)) |  # 较弱信号
                ((dataframe['flash_crash_strength'] >= 0.5) & (dataframe['volume_ratio'] > 1.1)) |  # 更弱信号
                ((dataframe['flash_crash_strength'] >= 0.4) & (dataframe['volume_ratio'] > 1.2))    # 最弱信号
            )
        )
        
        # Flash信号2: 突破极低位 (rpvr_1h失效状态利用) - 严格过滤版本
        rpvr_flash = (
            (dataframe['rpvr_1h'] <= 0.05) &  # rpvr极低位基础条件
            (dataframe['price_change'] < -0.015) &  # 必须有当期1.5%+下跌确认
            (dataframe['volume_ratio'] > 1.2) &  # 提高成交量要求，避免低量信号
            (dataframe['smart_volume_confirmation'] > 0)  # 智能成交量确认
        )
        
        # 组合Flash条件
        flash_crash_conditions = (
            (traditional_flash | rpvr_flash) &  # 任一Flash信号触发
            trend_filter['allow_flash_buy'] &   # 环境过滤
            (dataframe['volume'] > 0)          # 基础过滤
        )
        
        # === 分层企稳确认（方案1）===
        # 设计原则：根据信号强度采用不同的企稳要求
        
        # 1. 识别极强Flash信号（跳过企稳确认）
        extreme_flash = (
            (dataframe['flash_crash_strength'] >= 0.8) |  # 极强传统flash
            ((dataframe['rpvr_1h'] <= 0.03) & (dataframe['price_change'] < -0.025))  # 极低位+大跌2.5%+
        )
        
        # 2. 识别强Flash信号（宽松企稳确认）
        strong_flash = (
            (dataframe['flash_crash_strength'] >= 0.6) |  # 强传统flash
            ((dataframe['rpvr_1h'] <= 0.05) & (dataframe['price_change'] < -0.015))  # 低位+标准跌幅
        )
        
        # 3. 宽松企稳确认（用于强信号）
        loose_stabilizing = (
            (dataframe['close'] >= dataframe['close'].shift(1) * 0.99) |  # 跌幅不超过1%
            (dataframe['price_change'] > dataframe['price_change'].shift(1)) |  # 跌速减缓
            (dataframe['volume'] < dataframe['volume'].shift(1) * 1.2)  # 成交量不暴增20%+
        )
        
        # 4. 标准企稳确认（用于普通信号）
        standard_stabilizing = (
            (dataframe['close'] >= dataframe['close'].shift(1) * 0.995) |  # 跌幅不超过0.5%
            (dataframe['close'] > dataframe['low'].rolling(2).min() * 1.001) |  # 2期最低价+0.1%
            (dataframe['price_change'] > dataframe['price_change'].shift(1)) |  # 跌速减缓
            (dataframe['low'] < dataframe['close'] * 0.999) |  # 存在下影线
            (dataframe['volume'] < dataframe['volume'].shift(1))  # 成交量减少
        )

        # 5. 分层应用企稳确认
        flash_crash_conditions_with_stabilizing = (
            # 极强信号：直接通过，无需企稳确认
            (extreme_flash & flash_crash_conditions) |
            # 强信号：宽松企稳确认
            (strong_flash & flash_crash_conditions & loose_stabilizing) |
            # 普通信号：标准企稳确认
            ((~extreme_flash) & (~strong_flash) & flash_crash_conditions & standard_stabilizing)
        )
        
        # === 实时信号去重机制 ===
        # 设计原则：
        # 1. 闪崩信号：保持高敏感度，只做轻度去重
        # 2. 回调信号：适度去重，避免连续信号
        # 3. 实时友好：当前K线就能产生信号，不依赖未来数据
        # 4. 可配置：允许完全关闭去重机制
        
        if not self.enable_signal_deduplication.value:
            # 如果禁用去重，但可能仍需要下跌趋势检测
            if self.require_downtrend_for_retracement.value:
                # 计算下跌趋势（即使禁用去重也要检测）
                in_downtrend = (
                    (dataframe['close'] < dataframe['close'].shift(1)) &
                    (dataframe['close'].shift(1) < dataframe['close'].shift(2)) &
                    (dataframe['close'] < dataframe['close'].shift(3) * 0.995)  # 较前3期下跌0.5%+
                )
                # 企稳检测
                stabilizing_threshold = 1.0 + self.price_stabilizing_threshold.value
                price_stabilizing = (
                    (dataframe['close'] >= dataframe['close'].shift(1) * 0.999) |
                    (dataframe['close'] > dataframe['low'].rolling(3).min() * stabilizing_threshold) |
                    ((dataframe['low'] < dataframe['close'] * 0.995) & 
                     (dataframe['close'] > (dataframe['high'] + dataframe['low']) / 2))
                )
                final_retracement_signal = retracement_conditions & price_stabilizing & in_downtrend
            else:
                # 完全使用原始条件
                final_retracement_signal = retracement_conditions
            final_flash_signal = flash_crash_conditions_with_stabilizing
        else:
            cooldown_period = self.signal_cooldown_period.value
            
            # 计算最近N期是否已有任何买入信号（不区分类型）
            recent_any_signals = pd.Series(False, index=dataframe.index)
            for i in range(1, cooldown_period + 1):
                if 'enter_long' in dataframe.columns:
                    recent_any_signals |= dataframe['enter_long'].shift(i).fillna(0).astype(bool)
            
            # === 闪崩信号处理：保持高敏感度 ===
            # 闪崩是瞬间事件，需要快速响应，只做最小化去重
            flash_minimal_cooldown = max(1, cooldown_period // 2)  # 闪崩冷却期减半
            recent_flash_signals = pd.Series(False, index=dataframe.index)
            
            # 优先使用历史实际信号（更准确）
            for i in range(1, flash_minimal_cooldown + 1):
                if 'enter_long' in dataframe.columns:
                    # 直接查看前期是否有实际的买入信号
                    recent_flash_signals |= dataframe['enter_long'].shift(i).fillna(0).astype(bool)
            
            # 如果没有历史信号，使用完整的闪崩条件重新计算（保持一致性）
            if recent_flash_signals.sum() == 0:
                for i in range(1, flash_minimal_cooldown + 1):
                    if len(dataframe) > i:
                        # 重新计算完整的闪崩条件（与当前逻辑保持一致）
                        prev_traditional = (
                            (dataframe['flash_crash_strength'].shift(i) >= dataframe['adaptive_flash_threshold'].shift(i)) &
                            (dataframe['volume_ratio'].shift(i) > 1.0)
                        )
                        prev_rpvr = (
                            (dataframe['rpvr_1h'].shift(i) <= 0.05) &
                            (dataframe['price_change'].shift(i) < -0.015) &
                            (dataframe['volume_ratio'].shift(i) > 1.2) &
                            (dataframe['smart_volume_confirmation'].shift(i) > 0)
                        )
                        # 组合完整条件（但不包括trend_filter，因为这是动态的）
                        prev_flash_conditions = (prev_traditional | prev_rpvr) & (dataframe['volume'].shift(i) > 0)
                        recent_flash_signals |= prev_flash_conditions.fillna(False)
            
            # 闪崩最终信号：轻度去重
            final_flash_signal = flash_crash_conditions_with_stabilizing & (~recent_flash_signals)
            
            # === 回调信号处理：适度去重 ===
            # 回调买入可以有更严格的去重，避免在同一个回调过程中多次买入
            
            # 检测当前是否在明显的下跌趋势中（连续下跌）
            in_downtrend = (
                (dataframe['close'] < dataframe['close'].shift(1)) &
                (dataframe['close'].shift(1) < dataframe['close'].shift(2)) &
                (dataframe['close'] < dataframe['close'].shift(3) * 0.995)  # 较前3期下跌0.5%+
            )
            
            # 价格企稳检测（实时版本）
            stabilizing_threshold = 1.0 + self.price_stabilizing_threshold.value
            price_stabilizing = (
                # 当前收盘价相对前期有企稳迹象
                (dataframe['close'] >= dataframe['close'].shift(1) * 0.999) |  # 几乎不再下跌
                # 或者已经从最近低点反弹
                (dataframe['close'] > dataframe['low'].rolling(3).min() * stabilizing_threshold) |
                # 或者下影线较长（可能是探底）
                ((dataframe['low'] < dataframe['close'] * 0.995) & 
                 (dataframe['close'] > (dataframe['high'] + dataframe['low']) / 2))  # 收盘价在中位线上方
            )
            
            # 回调信号：根据配置决定是否要求明显下跌趋势
            if self.require_downtrend_for_retracement.value:
                # 严格模式：要求明显下跌趋势 + 原始回调条件 + 开始企稳 + 适度冷却
                retracement_with_timing = retracement_conditions & price_stabilizing & in_downtrend
            else:
                # 标准模式：原始回调条件 + 开始企稳（不要求明显下跌趋势）
                retracement_with_timing = retracement_conditions & price_stabilizing
            
            final_retracement_signal = retracement_with_timing & (~recent_any_signals)
        
        # === 合并最终信号 ===
        dataframe.loc[final_retracement_signal, 'enter_long'] = 1
        dataframe.loc[final_flash_signal, 'enter_long'] = 1

        #---------------下面是调试信息------------------
        # 性能优化：简化调试统计，只在有信号时输出详细信息
        total_signals = dataframe['enter_long'].sum()
        
        # 只有当有信号或者需要调试时才计算详细统计
        if total_signals > 0 or logger.isEnabledFor(logging.DEBUG):
            # 原始条件统计
            retracement_signals = retracement_conditions.sum()
            strict_signals = strict_retracement.sum()
            relaxed_signals = relaxed_retracement.sum()
            flash_signals = flash_crash_conditions_with_stabilizing.sum()
            traditional_flash_signals = traditional_flash.sum()
            rpvr_flash_signals = rpvr_flash.sum()
            
            # 去重后的信号统计
            final_retracement_signals = final_retracement_signal.sum()
            final_flash_signals = final_flash_signal.sum()
            
            # 冷却期统计（只在启用去重时计算）
            if self.enable_signal_deduplication.value:
                recent_signals_count = recent_any_signals.sum() if 'recent_any_signals' in locals() else 0
                recent_flash_count = recent_flash_signals.sum() if 'recent_flash_signals' in locals() else 0
                
                # 检查冷却期使用的方法
                if 'recent_flash_signals' in locals():
                    # 检查是否使用了历史实际信号
                    cooldown_method = "历史信号" if any(dataframe.get('enter_long', pd.Series(0, index=dataframe.index)).shift(1)) else "重新计算"
                else:
                    cooldown_method = "未计算"
            else:
                recent_signals_count = 0
                recent_flash_count = 0
                cooldown_method = "去重禁用"
            
            pair_name = metadata.get('pair', '未知') if metadata else '未知'
            
            if total_signals > 0:
                dedup_status = "启用去重" if self.enable_signal_deduplication.value else "禁用去重"
                downtrend_status = "要求下跌趋势" if self.require_downtrend_for_retracement.value else "不要求下跌趋势"
                logger.info(f"SIGNAL {pair_name} - 实时信号({dedup_status},{downtrend_status}): 总计={total_signals}, 回调={final_retracement_signals}, 闪崩={final_flash_signals}")
                logger.info(f"CONDITIONS {pair_name} - 原始条件: 回调={retracement_signals}(严格={strict_signals},放宽={relaxed_signals}), 闪崩={flash_signals}(传统={traditional_flash_signals},突破={rpvr_flash_signals})")
                if self.enable_signal_deduplication.value:
                    logger.info(f"COOLDOWN {pair_name} - 冷却过滤({cooldown_method}): 通用冷却={recent_signals_count}, 闪崩冷却={recent_flash_count}")
                    if self.require_downtrend_for_retracement.value:
                        downtrend_count = in_downtrend.sum()
                        logger.info(f"DOWNTREND {pair_name} - 下跌趋势检测: 当前下跌趋势={downtrend_count}个K线")
                else:
                    if self.require_downtrend_for_retracement.value and 'in_downtrend' in locals():
                        downtrend_count = in_downtrend.sum()
                        logger.info(f"ENABLED {pair_name} - 去重已禁用，但启用下跌趋势检测: 下跌趋势={downtrend_count}个K线")
                    else:
                        logger.info(f"DISABLED {pair_name} - 去重已禁用，使用原始信号强度")
                
                # 当突破型Flash信号占主导时，提供额外说明
                if rpvr_flash_signals > traditional_flash_signals and rpvr_flash_signals > 0:
                    logger.info(f"BREAKTHROUGH {pair_name} - 突破型Flash主导: 价格突破1h波动区间下边界，RPVR失效转为Flash买入机会")
            
            # 详细分析只在DEBUG级别输出
            if logger.isEnabledFor(logging.DEBUG):
                trending_signals = (dataframe.get('retracement_trending', pd.Series(0, index=dataframe.index)) > 0).sum()
                rpvr_signals = (dataframe['rpvr_1h'] < dataframe['adaptive_rpvr_threshold']).sum() if 'rpvr_1h' in dataframe.columns else 0
                volume_signals = (dataframe.get('smart_volume_confirmation', pd.Series(0, index=dataframe.index)) > 0).sum()
                logger.debug(f"DETAIL {pair_name} - 详细: 趋势={trending_signals}, RPVR={rpvr_signals}, 成交量={volume_signals}")
            
            # 当回调信号为0时，强制输出调试信息分析原因
            if retracement_signals == 0 and total_signals > 0:
                # 分析回调买入的各个条件
                trending_count = (dataframe.get('retracement_trending', pd.Series(0, index=dataframe.index)) > 0).sum()
                rpvr_count = (dataframe['rpvr_1h'] < dataframe['adaptive_rpvr_threshold']).sum() if 'rpvr_1h' in dataframe.columns else 0
                volume_count = (dataframe.get('smart_volume_confirmation', pd.Series(0, index=dataframe.index)) > 0).sum()
                env_filter_count = trend_filter['allow_retracement_buy'].sum()
                
                # 检查稳定性条件
                stability_condition = (
                    (dataframe.get('retracement_trending', pd.Series(0, index=dataframe.index)).shift(1) > 0) |
                    (dataframe['price_change'].abs() < 0.015)
                )
                stability_count = stability_condition.sum()
                
                # 新增：检查rpvr突破情况的详细条件
                rpvr_very_low_count = (dataframe['rpvr_1h'] <= 0.05).sum() if 'rpvr_1h' in dataframe.columns else 0
                price_drop_count = (dataframe['price_change'] < -0.015).sum()
                high_volume_count = (dataframe['volume_ratio'] > 1.2).sum()
                
                logger.info(f"ANALYSIS {pair_name} - 回调买入条件分析: 趋势={trending_count}, RPVR={rpvr_count}, 成交量={volume_count}, 稳定性={stability_count}, 环境={env_filter_count}")
                logger.info(f"RPVR {pair_name} - RPVR突破条件分析: 极低位={rpvr_very_low_count}, 价格下跌1.5%+={price_drop_count}, 高成交量={high_volume_count}, 最终突破信号={rpvr_flash_signals}")
                
                # 检查1h周期数据是否正确
                if 'retracement_trending' in dataframe.columns:
                    retracement_stats = dataframe['retracement_trending'].value_counts().to_dict()
                    logger.info(f"RETRACEMENT {pair_name} - retracement_trending分布: {retracement_stats}")
                
                if 'rpvr_1h' in dataframe.columns:
                    rpvr_stats = {
                        'min': dataframe['rpvr_1h'].min(),
                        'max': dataframe['rpvr_1h'].max(),
                        'mean': dataframe['rpvr_1h'].mean(),
                        'threshold': dataframe['adaptive_rpvr_threshold'].iloc[-1] if 'adaptive_rpvr_threshold' in dataframe.columns else 'N/A',
                        'very_low_count': rpvr_very_low_count
                    }
                    logger.info(f"RPVR_STATS {pair_name} - RPVR统计: {rpvr_stats}")
        
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        生成出场信号 - 必须实现的方法 (v2.1 简化版本)
        
        修改思路：只保留最强的趋势反转信号，大幅提高触发门槛
        
        Based on TA indicators, populates the exit signal for the given dataframe
        :param dataframe: DataFrame
        :param metadata: Additional information, like the currently traded pair
        :return: DataFrame with exit columns populated
        """

        # 初始化出场信号列
        dataframe.loc[:, 'exit_long'] = 0
        
        # === 改进的趋势反转检测 - 过滤技术性回调 ===
        
        # 1. 计算回调深度（从近期高点的回调幅度）
        recent_high = dataframe['high'].rolling(20).max()  # 最近20期(100分钟)高点
        pullback_from_high = (recent_high - dataframe['close']) / recent_high
        
        # 2. 动能减弱持续性确认（避免单期误判）
        momentum_15m_persistent = dataframe['momentum_weakening_15m'].rolling(2).sum() >= 2  # 最近2期中至少2次
        momentum_5m_persistent = dataframe['realtime_momentum_weakening'].rolling(3).sum() >= 2  # 最近3期中至少2次
        
        # 3. 恐慌性抛售vs获利了结区分
        panic_selling = (
            (dataframe['volume_ratio'] > 2.5) &  # 提高成交量门槛
            (dataframe['close'] < dataframe['close'].shift(1) * 0.985) &  # 单期跌1.5%+
            (dataframe['close'].shift(1) < dataframe['close'].shift(2) * 0.99)  # 连续下跌趋势
        )
        
        # 4. 组合条件 - 更严格的反转确认
        reversal_warning_conditions = (
            # 基础涨幅要求（保持原有）
            (dataframe['rise_from_low_1h'] > 0.05) &
            # 深度回调确认（新增）- 技术性回调通常<8%
            (pullback_from_high > 0.08) &
            # 持续动能减弱（改进）- 避免单期误判
            (momentum_15m_persistent | momentum_5m_persistent) &
            # 恐慌性抛售确认（改进）- 区分技术性回调
            panic_selling &
            # 基本过滤条件
            (dataframe['volume'] > 0)
        )
        
        # 合并卖出条件
        dataframe.loc[reversal_warning_conditions, 'exit_long'] = 1
        
        # ---------------性能优化的调试信息------------------
        # 只在有出场信号时记录详细信息
        exit_signal_count = (dataframe['exit_long'] == 1).sum()
        
        if exit_signal_count > 0:
            total_candles = len(dataframe)
            exit_ratio = exit_signal_count / total_candles
            pair = metadata.get('pair', 'unknown') if metadata and isinstance(metadata, dict) else 'unknown'
            
            logger.info(f"EXIT {pair} - 出场信号: {exit_signal_count}/{total_candles} = {exit_ratio:.2%}")
            
            # 只在信号过多时警告
            if exit_ratio > 0.3:  
                logger.warning(f"WARNING {pair} - 出场信号过多: {exit_ratio:.2%}")
                
            # 详细动能检测统计只在DEBUG模式下显示
            if logger.isEnabledFor(logging.DEBUG):
                momentum_15m_signals = (dataframe.get('momentum_weakening_15m', pd.Series(0, index=dataframe.index)) > 0).sum()
                momentum_5m_signals = (dataframe.get('realtime_momentum_weakening', pd.Series(0, index=dataframe.index)) > 0).sum()
                logger.debug(f"MOMENTUM {pair} - 动能检测: 15m={momentum_15m_signals}, 5m={momentum_5m_signals}")

        return dataframe

    # ===========================================
    # 3. 波段趋势策略核心算法 (Wave Strategy Core Algorithms)
    # ===========================================
    
    def calculate_statistical_indicators(self, dataframe: DataFrame) -> DataFrame:
        """
        计算统计指标用于闪崩检测 - 改进滚动窗口版本
        
        :param dataframe: 输入的DataFrame
        :return: 添加了统计指标的DataFrame
        """
        window = self.window_size.value
        
        # === 方法1：标准滚动窗口（当前方法）===
        dataframe['returns_mean'] = dataframe['price_change'].rolling(window=window, min_periods=window).mean()
        dataframe['returns_std'] = dataframe['price_change'].rolling(window=window, min_periods=window).std()

        # === 方法2：自适应短期滚动窗口（新增）===
        # 使用较短的窗口来捕捉更多近期信号
        short_window = min(50, window // 3)  # 50或window的1/3，取较小值
        dataframe['returns_mean_short'] = dataframe['price_change'].rolling(window=short_window, min_periods=short_window).mean()
        dataframe['returns_std_short'] = dataframe['price_change'].rolling(window=short_window, min_periods=short_window).std()

        # 计算z-score时，使用前一个周期的统计数据与当前价格变化比较
        dataframe['returns_mean_prev'] = dataframe['returns_mean'].shift(1)
        dataframe['returns_std_prev'] = dataframe['returns_std'].shift(1)
        dataframe['returns_mean_short_prev'] = dataframe['returns_mean_short'].shift(1)
        dataframe['returns_std_short_prev'] = dataframe['returns_std_short'].shift(1)
        
        # === 计算双重z-score：长期和短期 ===
        drop_severity_long = (dataframe['price_change'] - dataframe['returns_mean_prev']) / dataframe['returns_std_prev']
        drop_severity_short = (dataframe['price_change'] - dataframe['returns_mean_short_prev']) / dataframe['returns_std_short_prev']

        # === 长期窗口Flash检测（原逻辑）===
        conditions_long = [
            drop_severity_long < -3.5,  # 极端大跌
            drop_severity_long < -3.0,  # 严重大跌
            drop_severity_long < -2.5,  # 中等大跌
            drop_severity_long < -2.0,  # 轻微大跌
        ]
        choices_long = [0.9, 0.8, 0.7, 0.6]
        flash_long = np.select(conditions_long, choices_long, default=0.0)
        
        # === 短期窗口Flash检测（更敏感）===
        conditions_short = [
            drop_severity_short < -3.0,  # 降低阈值，更敏感
            drop_severity_short < -2.5,  
            drop_severity_short < -2.0,  
            drop_severity_short < -1.5,  # 新增较低阈值
        ]
        choices_short = [0.8, 0.7, 0.6, 0.5]  # 相应降低强度
        flash_short = np.select(conditions_short, choices_short, default=0.0)
        
        # === 组合Flash信号：取最大值 ===
        dataframe['flash_crash_strength'] = np.maximum(flash_long, flash_short)
        
        # 处理NaN和异常值
        dataframe.loc[dataframe['returns_std_prev'] == 0, 'flash_crash_strength'] = 0.0
        dataframe.loc[dataframe['returns_std_prev'].isna(), 'flash_crash_strength'] = 0.0
        dataframe.loc[dataframe['returns_std_short_prev'] == 0, 'flash_crash_strength'] = 0.0
        dataframe.loc[dataframe['returns_std_short_prev'].isna(), 'flash_crash_strength'] = 0.0
        dataframe['flash_crash_strength'] = dataframe['flash_crash_strength'].fillna(0.0)
        
        # 计算交易量比率 (Volume Ratio)
        dataframe['volume_mean_10'] = dataframe['volume'].rolling(window=10).mean()
        dataframe['volume_ratio'] = dataframe['volume'] / dataframe['volume_mean_10']
        dataframe['volume_ratio'] = dataframe['volume_ratio'].fillna(1.0) # 用1.0填充开头的NaN

        # 新增：智能成交量分析 - 用于回调底部买入确认
        # 1. 价格-成交量关系分析
        price_change = dataframe['close'].pct_change()
        volume_change = dataframe['volume'].pct_change()
        
        # 2. 买入压力指标 (价格下跌但成交量增加 = 可能的抄底买入)
        buying_pressure = (
            (price_change < -0.005) &  # 价格下跌超过0.5%
            (volume_change > 0.1) &    # 成交量增加超过10%
            (dataframe['volume_ratio'] > 1.1)  # 成交量高于平均水平
        ).astype(int)
        
        # 3. 抛售枯竭指标 (价格下跌但成交量减少 = 卖压减弱)
        selling_exhaustion = (
            (price_change < -0.002) &  # 价格小幅下跌
            (volume_change < -0.1) &   # 成交量明显减少
            (dataframe['volume_ratio'] < 0.8)  # 成交量低于平均水平
        ).astype(int)
        
        # 4. 成交量趋势分析 (最近3期成交量变化趋势) - 内联计算减少存储
        volume_trend_3 = (
            dataframe['volume'].rolling(3).mean() / 
            dataframe['volume'].rolling(6).mean()
        ).fillna(1.0)
        
        # 内联计算，不存储中间结果
        bottom_volume_signal = np.maximum(buying_pressure, selling_exhaustion)
        volume_trending_up = (volume_trend_3 > 1.05).astype(int)
        
        # 6. 组合成交量确认信号 - 优化版本
        # 原版本过于严格，改为分层确认机制
        
        # 基础成交量要求（降低门槛）
        basic_volume = dataframe['volume_ratio'] > 0.9  # 从1.1降低到0.9
        
        # 高质量成交量信号（原严格条件）
        high_quality_volume = (
            (dataframe['volume_ratio'] > 1.1) &
            (bottom_volume_signal > 0) &
            (volume_trending_up > 0)
        )
        
        # 中等质量成交量信号（部分条件满足）
        medium_quality_volume = (
            (dataframe['volume_ratio'] > 1.0) &
            (
                (bottom_volume_signal > 0) |  # 改为OR：任一条件满足即可
                (volume_trending_up > 0)
            )
        )
        
        # 基础成交量信号（最宽松条件）
        basic_quality_volume = (
            basic_volume &
            (
                (bottom_volume_signal > 0) |
                (volume_trending_up > 0) |
                (dataframe['volume_ratio'] > 1.05)  # 或者成交量稍高于平均
            )
        )
        
        # 综合成交量确认：任一层级满足即可
        dataframe['smart_volume_confirmation'] = (
            high_quality_volume |
            medium_quality_volume |
            basic_quality_volume
        ).astype(int)
        
        # 移除调试专用的volume_quality_level计算以提高性能
        # 注释原因：volume_quality_level仅用于调试日志，未在买卖逻辑中使用
        # dataframe['volume_quality_level'] = 0
        # dataframe.loc[basic_quality_volume, 'volume_quality_level'] = 1
        # dataframe.loc[medium_quality_volume, 'volume_quality_level'] = 2
        # dataframe.loc[high_quality_volume, 'volume_quality_level'] = 3
        
        # 清理临时列
        temp_cols = ['returns_mean_prev', 'returns_std_prev', 'returns_mean_short_prev', 'returns_std_short_prev']
        dataframe.drop(temp_cols, axis=1, inplace=True)
        
        # 性能优化：只在DEBUG模式下输出详细统计
        if logger.isEnabledFor(logging.DEBUG):
            non_zero_flash = (dataframe['flash_crash_strength'] > 0).sum()
            total_rows = len(dataframe)
            logger.debug(f"Flash signals: {non_zero_flash}/{total_rows}, Max: {dataframe['flash_crash_strength'].max():.3f}")
            
            ## 成交量分层统计
            # volume_stats = {
            #     'high': (dataframe['volume_quality_level'] == 3).sum(),
            #     'medium': (dataframe['volume_quality_level'] == 2).sum(), 
            #     'basic': (dataframe['volume_quality_level'] == 1).sum(),
            #     'total': (dataframe['smart_volume_confirmation'] > 0).sum()
            # }
            # logger.debug(f"Volume: High={volume_stats['high']}, Med={volume_stats['medium']}, Basic={volume_stats['basic']}, Total={volume_stats['total']}")
            
            # 简化成交量统计 - 只显示最重要的指标
            total_smart_volume = (dataframe['smart_volume_confirmation'] > 0).sum()
            logger.debug(f"Volume: Smart_volume_total={total_smart_volume}")
        
        # 只在有Flash信号且为INFO级别时输出简要信息
        non_zero_flash = (dataframe['flash_crash_strength'] > 0).sum()
        if non_zero_flash > 0:
            logger.info(f"Flash信号检测: {non_zero_flash}个")
        
        return dataframe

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
            if retracement >= self.retracement_threshold.value:
                filtered_points.append(current)
            else:
                # 检查持续时间
                duration = current['index'] - previous['index']
                if duration > self.max_sideways_duration.value:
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
            
            if cycle_duration < self.min_cycle_duration.value:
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
    
    def construct_cycles(self, trend_points, dataframe):
        """
        构建完整的市场周期
        
        参数:
            trend_points: list of dict, 趋势变化点列表
            dataframe: pandas.DataFrame, 市场数据
            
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
                profit_target = trough_value + (peak_value - trough_value) * 0.809  # 简化为固定值，节省参数计算
                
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
                        'peak_date': dataframe.index[peak_idx],
                        'trough_date': dataframe.index[trough_idx],
                        'next_peak_date': dataframe.index[next_peak_idx]
                    }
                }
                
                cycles.append(cycle)
        
        return cycles
    
    def detect_cycles(self, dataframe):
        """
        检测市场周期 - 使用自定义周期检测算法 (性能优化版)
        
        参数:
            dataframe: pandas.DataFrame, 市场数据
            
        返回:
            list: 检测到的周期信息
        """
        # 性能优化：限制分析的数据量，只分析最近500个点
        max_analysis_points = 500
        if len(dataframe) > max_analysis_points:
            analysis_df = dataframe.tail(max_analysis_points).copy()
            # 记录偏移量，用于将分析结果映射回原始dataframe
            index_offset = len(dataframe) - max_analysis_points
        else:
            analysis_df = dataframe
            index_offset = 0
            
        # 快速检查数据量是否足够，不足则提前返回
        if len(analysis_df) < self.min_cycle_duration.value * 10:
            return []
        
        try:
            # 使用高低点检测趋势变化 - 在优化后的数据集上操作
            highs = analysis_df['high'].values
            lows = analysis_df['low'].values
            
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
            filtered_points = self.filter_by_retracement(all_trend_points, analysis_df['close'].values)
            
            # 合并持续时间短的周期
            merged_points = self.merge_short_cycles(filtered_points)
            
            # 构建完整的市场周期 - 使用analysis_df来保持索引一致性
            cycles = self.construct_cycles(merged_points, analysis_df)
            
            # 调整周期索引以匹配原始dataframe
            if index_offset > 0:
                for cycle in cycles:
                    cycle['peak_idx'] += index_offset
                    cycle['trough_idx'] += index_offset
                    cycle['next_peak_idx'] += index_offset
                logger.debug(f"Index offset applied: {index_offset}, adjusted {len(cycles)} cycles")
            
            # 验证索引是否正确
            if cycles:
                last_cycle = cycles[-1]
                if last_cycle['peak_idx'] >= len(dataframe) or last_cycle['trough_idx'] >= len(dataframe):
                    logger.warning(f"Cycle index out of bounds: peak_idx={last_cycle['peak_idx']}, trough_idx={last_cycle['trough_idx']}, dataframe_len={len(dataframe)}")
                else:
                    logger.debug(f"Cycle indices validated: peak_idx={last_cycle['peak_idx']}, trough_idx={last_cycle['trough_idx']}, dataframe_len={len(dataframe)}")
            
            return cycles
        except Exception as e:
            logger.error(f"检测市场周期时发生错误: {e}")
            return []
    
    def calculate_cycle_based_rpvr(self, dataframe: DataFrame, cycles: list, n_recent_cycles=3) -> pd.Series:
        """
        计算基于周期的相对波动区间定位(RPVR) - 向量化版本
        
        参数:
            dataframe: pandas.DataFrame, 市场数据
            cycles: list, 检测到的周期
            n_recent_cycles: int, 使用的最近周期数量
            
        返回:
            pandas.Series: 包含每一行RPVR值的Series
        """
        # 如果周期数据不足，返回一个填充了默认值的Series
        if len(cycles) < n_recent_cycles:
            return pd.Series(0.5, index=dataframe.index)
        
        # 获取最近N个周期的高点和低点
        recent_cycles = cycles[-n_recent_cycles:]
        recent_peaks = [cycle['peak_value'] for cycle in recent_cycles]
        recent_troughs = [cycle['trough_value'] for cycle in recent_cycles]
        
        # 取最高点和最低点
        recent_high = max(recent_peaks)
        recent_low = min(recent_troughs)
        
        range_size = recent_high - recent_low
        
        # 避免除以零
        if range_size == 0:
            return pd.Series(0.5, index=dataframe.index)
            
        # 向量化计算RPVR
        rpvr_series = (dataframe['close'] - recent_low) / range_size
        
        # 将结果限制在 [0, 1] 区间
        rpvr_series = rpvr_series.clip(lower=0.0, upper=1.0)
            
        return rpvr_series


    
    def detect_momentum_weakening_at_index(self, dataframe, i):
        """
        检测指定位置的价格上涨动能是否减弱（改进版）
        
        参数:
            dataframe: pandas.DataFrame, 市场数据
            i: int, 检测位置的索引
            
        返回:
            bool: 是否检测到动能减弱
        """
        lookback_period = self.momentum_lookback_period.value
        if i < lookback_period:
            return False
        
        # 获取最近的价格数据
        recent_data = dataframe.iloc[i-lookback_period:i+1].copy()
        
        # 1. 改进的价格形态分析 - 连续阴线或上影线较长
        recent_candles = recent_data.iloc[-3:]
        bearish_candles = sum(1 for j in range(len(recent_candles)) 
                             if recent_candles['close'].iloc[j] < recent_candles['open'].iloc[j])
        
        # 改进的上影线分析 - 使用可优化的阈值
        upper_shadows = []
        for j in range(len(recent_candles)):
            high = recent_candles['high'].iloc[j]
            close = recent_candles['close'].iloc[j]
            open_price = recent_candles['open'].iloc[j]
            body = abs(close - open_price)
            # 避免除零错误，使用更合理的默认值
            if body > 0:
                upper_shadow = (high - max(close, open_price)) / body
            else:
                # 十字星形态，上影线相对于价格的比例
                upper_shadow = (high - max(close, open_price)) / close if close > 0 else 0
            upper_shadows.append(upper_shadow)
        
        long_upper_shadows = sum(1 for shadow in upper_shadows 
                                if shadow > self.upper_shadow_ratio_threshold.value)
        
        # 形态信号强度评分（0-1）
        pattern_score = 0.0
        if bearish_candles >= self.min_bearish_candles.value:
            pattern_score += 0.5
        if long_upper_shadows >= self.min_bearish_candles.value:
            pattern_score += 0.5
        
        # 2. 改进的成交量分析 - 多层次检测
        volume_trend = recent_data['volume'].pct_change().mean()
        
        # 额外检查：成交量是否连续下降
        recent_volume_changes = recent_data['volume'].pct_change().iloc[-3:]
        consecutive_volume_decline = sum(1 for change in recent_volume_changes if change < 0)
        
        # 成交量信号强度评分（0-1）
        volume_score = 0.0
        if volume_trend < self.volume_decline_threshold.value:
            volume_score += 0.6
        if consecutive_volume_decline >= 2:
            volume_score += 0.4
        
        # 3. 改进的均线关系分析 - 多重均线确认
        ma_score = 0.0
        current_close = dataframe.iloc[i]['close']
        
        if 'bb_middleband' in dataframe.columns:
            # 布林带中轨
            if current_close < dataframe.iloc[i]['bb_middleband']:
                ma_score += 0.5
            
            # 检查价格相对于中轨的距离变化趋势
            if i >= 2:
                prev_distance = (dataframe.iloc[i-1]['close'] - dataframe.iloc[i-1]['bb_middleband']) / dataframe.iloc[i-1]['bb_middleband']
                curr_distance = (current_close - dataframe.iloc[i]['bb_middleband']) / dataframe.iloc[i]['bb_middleband']
                if curr_distance < prev_distance:  # 距离中轨越来越近
                    ma_score += 0.5
        
        # 4. 改进的RSI动量分析 - 多周期确认
        rsi_score = 0.0
        if 'rsi' in dataframe.columns and i >= 2:
            current_rsi = dataframe.iloc[i]['rsi']
            prev_rsi = dataframe.iloc[i-1]['rsi']
            prev2_rsi = dataframe.iloc[i-2]['rsi']
            
            # RSI高位回落
            if current_rsi > self.rsi_high_threshold.value and current_rsi < prev_rsi:
                rsi_score += 0.5
            
            # RSI连续下降
            if current_rsi < prev_rsi < prev2_rsi and current_rsi > self.rsi_high_threshold.value:
                rsi_score += 0.5
        
        # 5. 新增：价格动量分析
        momentum_score = 0.0
        if len(recent_data) >= 5:
            # 计算短期和中期价格动量
            short_momentum = (recent_data['close'].iloc[-1] - recent_data['close'].iloc[-3]) / recent_data['close'].iloc[-3]
            mid_momentum = (recent_data['close'].iloc[-1] - recent_data['close'].iloc[-5]) / recent_data['close'].iloc[-5]
            
            # 动量递减
            if short_momentum < mid_momentum and short_momentum < 0.01:  # 短期动量弱于中期且较小
                momentum_score += 0.5
            
            # 价格震荡加剧（波动率增加但涨幅有限）
            recent_volatility = recent_data['close'].pct_change().std()
            if recent_volatility > 0.02 and short_momentum < 0.02:  # 高波动但涨幅有限
                momentum_score += 0.5
        
        # 6. 综合评分和权重分配
        total_score = (
            pattern_score * 0.25 +      # 形态权重25%
            volume_score * 0.40 +       # 成交量权重40%（最重要）
            ma_score * 0.15 +           # 均线权重15%
            rsi_score * 0.10 +          # RSI权重10%
            momentum_score * 0.10       # 价格动量权重10%
        )
        
        # 动态阈值：根据市场波动性调整
        volatility = recent_data['close'].pct_change().std()
        if volatility > 0.03:  # 高波动市场，提高阈值
            threshold = 0.6
        elif volatility < 0.01:  # 低波动市场，降低阈值
            threshold = 0.4
        else:  # 正常波动市场
            threshold = 0.5
        
        return total_score >= threshold

    # ===========================================
    # 可选方法 (Optional Methods)
    # ===========================================

    def informative_pairs(self):
        """
        定义额外的信息对/时间间隔组合，用于从交易所缓存数据
        这些对/时间间隔组合不可交易，除非它们也是白名单的一部分
        :return: 格式为 (pair, interval) 的元组列表
        """
        return []


    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                   current_rate: float, current_profit: float, **kwargs) -> str | bool | None:
        """
        智能分层止盈策略 - v3.0
        
        核心思路：
        1. 3-5%时按概率早期止盈（模拟部分平仓）
        2. 保留60%仓位博取更高收益
        3. 随着收益增加，逐步提高止盈概率
        4. 根据市场环境动态调整策略
        
        :param pair: 当前分析的对
        :param trade: 交易对象
        :param current_time: 当前时间
        :param current_rate: 当前价格
        :param current_profit: 当前利润（比率）
        :return: 要执行出场，返回带有自定义出场原因的字符串或True。否则返回None或False
        """
        import random
        
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        
        # 获取当前市场环境
        market_regime = last_candle.get('market_regime', 'sideways')
        
        # 计算持仓时间（分钟）
        trade_duration = (current_time - trade.open_date_utc).total_seconds() / 60
        
        # =================== 1. 智能分层止盈系统 ===================
        
        # 定义分层止盈参数
        layered_profit_config = {
            # 市场环境: [早期止盈区间, 中期止盈区间, 晚期止盈区间, 最终止盈]
            'strong_bear': {
                'early': {'range': (0.025, 0.04), 'probability': 0.5},    # 2.5-4%，50%概率
                'mid': {'range': (0.04, 0.07), 'probability': 0.7},       # 4-7%，70%概率
                'late': {'range': (0.07, 0.12), 'probability': 0.9},      # 7-12%，90%概率
                'final': 0.15,  # 15%强制止盈
                'min_hold': 30  # 最少持仓30分钟
            },
            'weak_bear': {
                'early': {'range': (0.04, 0.05), 'probability': 0.45},   # 3-4.5%，45%概率
                'mid': {'range': (0.05, 0.08), 'probability': 0.65},     # 4.5-8%，65%概率
                'late': {'range': (0.08, 0.14), 'probability': 0.85},     # 8-14%，85%概率
                'final': 0.18,  # 18%强制止盈
                'min_hold': 45
            },
            'sideways': {
                'early': {'range': (0.045, 0.06), 'probability': 0.4},     # 3-5%，40%概率
                'mid': {'range': (0.06, 0.09), 'probability': 0.6},       # 5-9%，60%概率
                'late': {'range': (0.09, 0.15), 'probability': 0.8},      # 9-15%，80%概率
                'final': 0.20,  # 20%强制止盈
                'min_hold': 60
            },
            'weak_bull': {
                'early': {'range': (0.05, 0.065), 'probability': 0.35},  # 3.5-5.5%，35%概率
                'mid': {'range': (0.065, 0.10), 'probability': 0.55},     # 5.5-10%，55%概率
                'late': {'range': (0.10, 0.18), 'probability': 0.75},     # 10-18%，75%概率
                'final': 0.25,  # 25%强制止盈
                'min_hold': 90
            },
            'strong_bull': {
                'early': {'range': (0.06, 0.07), 'probability': 0.3},     # 4-6%，30%概率
                'mid': {'range': (0.07, 0.12), 'probability': 0.5},       # 6-12%，50%概率
                'late': {'range': (0.12, 0.22), 'probability': 0.7},      # 12-22%，70%概率
                'final': 0.30,  # 30%强制止盈
                'min_hold': 120
            }
        }
        
        config = layered_profit_config.get(market_regime, layered_profit_config['sideways'])
        
        # 检查最小持仓时间
        if trade_duration < config['min_hold']:
            return None
        
        # =================== 2. 分层止盈判断 ===================
        
        # 时间加成：持仓越久，止盈概率越高
        time_multiplier = 1.0
        if trade_duration > 360:  # 6小时后
            time_multiplier = 1.2
        elif trade_duration > 720:  # 12小时后
            time_multiplier = 1.4
        elif trade_duration > 1440:  # 24小时后
            time_multiplier = 1.6
        
        # 早期止盈检查 (3-5%区间)
        if not self.enable_layered_exit.value:
            return None  # 如果禁用分层止盈，直接返回
            
        early_range = config['early']['range']
        if early_range[0] <= current_profit <= early_range[1]:
            # 使用可优化的基础概率
            base_probability = self.early_exit_base_probability.value
            probability = base_probability * time_multiplier
            if random.random() < probability:
                return f"早期分层止盈_{market_regime}_{current_profit:.1%}_概率{probability:.1%}"
        
        # 中期止盈检查 (5-9%区间)
        mid_range = config['mid']['range']
        if mid_range[0] <= current_profit <= mid_range[1]:
            probability = config['mid']['probability'] * time_multiplier
            if random.random() < probability:
                return f"中期分层止盈_{market_regime}_{current_profit:.1%}_概率{probability:.1%}"
        
        # 晚期止盈检查 (9-15%区间)
        late_range = config['late']['range']
        if late_range[0] <= current_profit <= late_range[1]:
            probability = config['late']['probability'] * time_multiplier
            if random.random() < probability:
                return f"晚期分层止盈_{market_regime}_{current_profit:.1%}_概率{probability:.1%}"
        
        # 最终强制止盈
        if current_profit >= config['final']:
            return f"最终强制止盈_{market_regime}_{current_profit:.1%}"
        
        # =================== 3. 风险保护机制 ===================
        
        # 重大环境切换保护 (从牛市切换到熊市时保护利润)
        if hasattr(trade, 'custom_info') and trade.custom_info:
            entry_regime = trade.custom_info.get('entry_regime', 'sideways')
            if (entry_regime in ['weak_bull', 'strong_bull'] and 
                market_regime in ['strong_bear', 'weak_bear'] and 
                current_profit > 0.02):  # 有2%+利润就保护
                return f"环境切换保护_{entry_regime}_to_{market_regime}_{current_profit:.1%}"
        
        # 超长持仓风险控制
        max_hold_times = {
            'strong_bear': 240,   # 4小时
            'weak_bear': 2880,     # 12小时
            'sideways': 2880,      # 18小时
            'weak_bull': 2880,    # 24小时
            'strong_bull': 2880   # 30小时
        }
        
        max_hold = max_hold_times.get(market_regime, 1080)
        if trade_duration > max_hold:
            if current_profit > 0.025:  # 有1%+利润就止盈
                return f"超时保护止盈_{market_regime}_{current_profit:.1%}"
            elif current_profit < -0.08:  # 亏损超过8%就止损
                return f"超时风险止损_{market_regime}_{current_profit:.1%}"
        
        # 其他情况继续持仓
        return None

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                       current_rate: float, current_profit: float, **kwargs) -> float:
        """
        放宽持仓的环境感知动态止损 - v2.1
        
        职责分工：
        - trailing_stop: 负责盈利保护（内置移动止损）
        - custom_stoploss: 负责环境感知的基础止损
        :return: 返回止损水平（负数），如果返回None则使用默认stoploss
        """
        try:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe is None or len(dataframe) == 0:
                return self.stoploss
                
            last_candle = dataframe.iloc[-1].squeeze() #将DataFrame行转换为更易操作的Series对象
            market_regime = last_candle.get('market_regime', 'sideways')
            trade_duration = (current_time - trade.open_date_utc).total_seconds() / 60
            
            # =================== 环境感知基础止损 ===================
            base_stops = {
                'strong_bear': -0.05,   # 强熊市: -5%
                'weak_bear':   -0.08,   # 弱熊市: -7%  
                'sideways':    -0.10,   # 震荡市: -10%
                'weak_bull':   -0.13,   # 弱牛市: -13%
                'strong_bull': -0.18    # 强牛市: -18% (最宽松)
            }
            
            base_stop = base_stops.get(market_regime, self.stoploss)
            
            # =================== 风险事件紧急止损 ===================
            # 超长持仓且深度亏损时的额外保护
            if trade_duration > 4320 and current_profit < -0.10:  # 24小时+亏损>10%
                emergency_stop = base_stop * 0.8  # 收紧20%
                return emergency_stop
                
            return base_stop
            
        except Exception as e:
            logger.warning(f"custom_stoploss error: {e}")
            return self.stoploss

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                           time_in_force: str, current_time: datetime, entry_tag: Optional[str],
                          side: str, **kwargs) -> bool:
        """
        确认交易入场并记录市场环境 - v2.0新增
        """
        
        try:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            
            if dataframe is not None and len(dataframe) > 0:
                last_candle = dataframe.iloc[-1].squeeze()
                market_regime = last_candle.get('market_regime', 'sideways')
                
                # logger.info(f"TRADE CONFIRMED! {pair} in {market_regime} regime")
                return True
            else:
                logger.warning(f"TRADE REJECTED - No dataframe for {pair}")
                return False
                
        except Exception as e:
            logger.error(f"TRADE REJECTED - Error for {pair}: {e}")
            return False

    def detect_realtime_momentum_weakening(self, dataframe: DataFrame) -> DataFrame:
        """
        实时动能减弱检测 (5m) - 作为1h版本的补充
        
        设计原则：
        1. 快速响应 - 5-10个5m K线的短期分析
        2. 高阈值 - 只检测明显的动能减弱信号
        3. 核心指标 - RSI下降 + 价格动量衰减 + 成交量确认
        4. 互补性 - 与1h的复杂分析形成互补，不替代
        
        :param dataframe: 5m时间框架的DataFrame
        :return: 添加了realtime_momentum_weakening列的DataFrame
        """
        # 初始化
        dataframe['realtime_momentum_weakening'] = 0
        
        if len(dataframe) < 10:
            return dataframe
        
        # === 1. RSI快速下降检测 ===
        # 检测RSI在高位(>75)快速下降
        rsi_rapid_decline = (
            (dataframe['rsi'] > 75) &  # RSI仍在高位
            (dataframe['rsi'] < dataframe['rsi'].shift(1)) &  # 当前 < 前1期
            (dataframe['rsi'].shift(1) < dataframe['rsi'].shift(2)) &  # 前1期 < 前2期
            (dataframe['rsi'] < dataframe['rsi'].shift(3))  # 当前 < 前3期 (连续下降)
        )
        
        # === 2. 价格动量快速衰减 ===
        # 5分钟级别的动量对比
        momentum_5m = dataframe['close'].pct_change(25)  # 25分钟涨幅
        momentum_10m = dataframe['close'].pct_change(50)  # 50分钟涨幅
        
        # 短期动量明显弱于中期动量
        momentum_weakening = (
            (momentum_5m < momentum_10m * 0.4) &  # 短期动量<中期的40%
            (momentum_10m > 0.01) &  # 中期仍在上涨
            (momentum_5m < 0.005)  # 短期动量很小
        )
        
        # === 3. 成交量快速萎缩 ===
        # 检测成交量的快速下降
        volume_recent = dataframe['volume'].rolling(5).mean()  # 最近5期平均
        volume_baseline = dataframe['volume'].rolling(15).mean()  # 基准15期平均
        
        volume_drying_up = (
            (volume_recent < volume_baseline * 0.7) &  # 最近成交量<基准的70%
            (dataframe['volume'] < dataframe['volume'].shift(1)) &  # 当前成交量下降
            (dataframe['volume_ratio'] < 1.0)  # 成交量低于10期均值
        )
        
        # === 4. 价格行为异常 ===
        # 检测上影线增长或价格震荡加剧
        body_size = abs(dataframe['close'] - dataframe['open'])
        upper_shadow = dataframe['high'] - dataframe[['close', 'open']].max(axis=1)
        shadow_ratio = upper_shadow / (body_size + 0.001)  # 避免除零
        
        price_hesitation = (
            (shadow_ratio > 1.5) |  # 上影线长
            (body_size < dataframe['close'] * 0.002)  # 实体很小(震荡)
        )
        
        # === 5. 综合判断（AND逻辑，确保高质量信号）===
        # 需要至少2个主要信号 + 成交量确认
        primary_signals = (
            rsi_rapid_decline.astype(int) +
            momentum_weakening.astype(int) +
            price_hesitation.astype(int)
        )
        
        # 实时动能减弱信号：至少2个主要信号 + 成交量确认
        dataframe['realtime_momentum_weakening'] = (
            (primary_signals >= 2) &  # 至少2个主要信号
            volume_drying_up  # 成交量确认
        ).astype(int)
        
        return dataframe

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                             current_rate: float, current_profit: float,
                             min_stake: Optional[float], max_stake: float,
                             current_entry_rate: float, current_exit_rate: float,
                             current_entry_profit: float, current_exit_profit: float,
                             **kwargs) -> Optional[float]:
        """
        简单的DCA（美元成本平均）追加买入策略
        
        当价格下跌时进行追加买入，降低平均成本
        """
        # 防止过于频繁的调整（至少间隔10分钟）
        if (current_time - trade.open_date_utc).total_seconds() < 600:
            return None
        
        # 智能DCA逻辑：价格下跌时追加买入
        if current_profit < -0.068:  # 亏损超过8%时
            # 确保还有追加买入次数
            if trade.nr_of_successful_entries <= self.max_entry_position_adjustment:
                try:
                    # 智能计算DCA金额
                    if self.config["stake_amount"] != "unlimited":
                        # 固定金额模式：直接使用用户配置的金额
                        effective_stake = float(self.config["stake_amount"])
                    else:
                        # unlimited模式：使用动态分配逻辑
                        # 计算每个交易的理想分配金额
                        total_stake = self.wallets.get_total_stake_amount()
                        max_trades = self.config["max_open_trades"]
                        effective_stake = total_stake / max_trades
                    
                    # 最终确保不超过可用余额
                    return min(effective_stake, max_stake)
                    
                except (ValueError, TypeError, AttributeError, KeyError):
                    # 如果获取配置失败，使用原逻辑作为备用
                    return min(min_stake, max_stake) if min_stake else max_stake
        
        return None

