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
from sklearn.cluster import DBSCAN
import warnings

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
    - 突破Flash：基于RPVR极低位(≤0.1，包括负值突破) + 当期下跌1.5%+ + 高成交量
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
    timeframe = "15m"

    # Can this strategy go short?
    can_short: bool = True
    
    # 启用多次买入功能
    position_adjustment_enable: bool = True
    max_entry_position_adjustment: int = 1  # 最多2次额外买入

    # Minimal ROI designed for the strategy.
    # This attribute will be overridden if the config file contains "minimal_roi".
    minimal_roi = {
        "0":   0.20,    # 开仓即刻：20%强制退出 (降低门槛)
        "60":  0.1,    # 60分钟后：10%强制退出
        "180": 0.08,    # 3小时后：8%强制退出  
        "360": 0.05,    # 6小时后：5%强制退出
        "720": 0.03,    # 12小时后：3%强制退出
    }

    # Optimal stoploss designed for the strategy.
    # This attribute will be overridden if the config file contains "stoploss".
    stoploss = -0.2  # 默认15%止损，将通过custom_stoploss动态调整

    # Max open trades for the strategy
    max_open_trades: int = 15

    # ===========================================
    # 可选配置属性 (Optional Configuration Attributes)
    # ===========================================
    
    # Trailing stoploss - 优化版：减少小幅下跌误触发
    trailing_stop = True
    trailing_only_offset_is_reached = True     # 只在达到盈利阈值后启动
    trailing_stop_positive = 0.015             # 盈利时保持3.5%的止损距离 (增加容错空间)
    trailing_stop_positive_offset = 0.1       # 盈利15%后启动移动止损 (提高门槛)

    # Run "populate_indicators()" only for new candle.
    # 暂时设置为False以解决周期值固定不变的问题
    process_only_new_candles = False  # 原值：True
    use_custom_stoploss = True

    # These values can be overridden in the config.
    use_exit_signal = True
    exit_profit_only = True
    ignore_roi_if_entry_signal = True

    # Number of candles the strategy requires before producing valid signals
    # 优化：减少启动蜡烛数量以提高性能
    startup_candle_count: int = 200

    # ===========================================
    # 波段趋势策略参数 - 简化版 (Simplified Wave Strategy Parameters)
    # ===========================================
    
    # 核心参数 - 精选10个重要参数
    retracement_threshold = DecimalParameter(0.03, 0.08, default=0.05, space="buy", optimize=True)
    window_size = IntParameter(100, 500, default=200, space="buy", optimize=True)
    volume_signal_threshold = DecimalParameter(1.2, 2.5, default=1.6, space="buy", optimize=True)
    min_cycle_duration = IntParameter(4, 8, default=6, space="buy", optimize=True)
    # volume_decline_threshold = DecimalParameter(-0.12, -0.05, default=-0.08, space="sell", optimize=True)
    rsi_high_threshold = IntParameter(70, 80, default=75, space="sell", optimize=True)
    
    # V3.1 Simplified Buy Logic Parameters (reusing old names)
    flash_crash_strength_threshold = DecimalParameter(0.4, 0.7, default=0.55, space="buy", optimize=True)
    flash_crash_strong_threshold = DecimalParameter(0.7, 1.0, default=0.85, space="buy", optimize=True) # New
    rpvr_buy_threshold = DecimalParameter(0.15, 0.35, default=0.25, space="buy", optimize=True)
    rsi_buy_threshold = IntParameter(20, 35, default=30, space="buy", optimize=True)
    
    # Volume thresholds
    vz_volume_signal_threshold = DecimalParameter(1.0, 1.8, default=1.2, space="buy", optimize=True) # New for Value Zone
    
    # V3.2 Scoring System Parameter
    buy_condition_score_threshold = IntParameter(2, 4, default=3, space="buy", optimize=True)
    
    # ATR-based slope filter for 1h timeframe
    atr_slope_threshold_1h = DecimalParameter(-0.5, 0.5, default=-0.1, decimals=2, space='buy')
    # More permissive slope filter for Value Zone entries
    vz_atr_slope_threshold_1h = DecimalParameter(-0.8, -0.2, default=-0.4, decimals=2, space='buy')
        
    # --- Statistical Indicators Parameters (Reduced for Overfitting) ---
    # Robust volatility clipping (Optimization disabled by default)
    vol_clip_min_multiplier = DecimalParameter(0.3, 0.7, default=0.5, decimals=2, space='buy', optimize=False)
    vol_clip_max_multiplier = DecimalParameter(2.5, 4.0, default=3.0, decimals=2, space='buy', optimize=False)

    # Z-Score levels for flash crash detection (Consolidated)
    zscore_base = DecimalParameter(-4.0, -3.0, default=-3.5, decimals=2, space='buy')
    zscore_short_offset = DecimalParameter(0.2, 1.0, default=0.5, decimals=2, space='buy')
    zscore_step = DecimalParameter(0.2, 1.0, default=0.5, decimals=2, space='buy')

    # Flash crash strength weights
    flash_long_weight = DecimalParameter(0.5, 0.8, default=0.6, decimals=2, space='buy')

    # Downtrend filter for flash crash
    downtrend_std_multiplier = DecimalParameter(0.3, 0.8, default=0.5, decimals=2, space='buy')

    # --- Smart Volume Analysis Parameters (Reduced) ---
    # Buying pressure
    pressure_price_atr_multiplier = DecimalParameter(0.3, 0.8, default=0.5, decimals=2, space='buy')
    pressure_vol_change_threshold = DecimalParameter(0.05, 0.2, default=0.1, decimals=2, space='buy', optimize=False)
    
    # Selling exhaustion
    exhaustion_price_atr_multiplier = DecimalParameter(0.1, 0.4, default=0.2, decimals=2, space='buy')
    exhaustion_vol_change_threshold = DecimalParameter(-0.2, -0.05, default=-0.1, decimals=2, space='buy', optimize=False)

    # Volume ratio thresholds for different quality signals (Base + Step approach)
    vol_ratio_base = DecimalParameter(0.9, 1.1, default=1.0, decimals=2, space='buy')
    vol_ratio_step = DecimalParameter(0.05, 0.2, default=0.1, decimals=2, space='buy')

    # Volume trend thresholds
    vol_trend_threshold = DecimalParameter(1.0, 1.2, default=1.05, decimals=2, space='buy', optimize=False)

    # --- Protection Parameters ---
    stoploss_atr_multiplier = DecimalParameter(1.5, 150.0, default=100.0, decimals=2, space='protection', optimize=False)
    
    # V3.9 简化版: 动态止损控制参数
    # 基于持仓时间的止损收紧系数
    stoploss_time_threshold_hours = IntParameter(12, 48, default=240, space='protection', optimize=True)
    leverage_default = DecimalParameter(1.0, 5.0, default=5.0, space='protection', optimize=False) # V5.7 新增
    
    # 信号控制参数 - 简化版 (Signal Control Parameters)
    signal_cooldown_period = IntParameter(2, 8, default=5, space="buy", optimize=False)
    
    # 实时补充机制参数 - 极简版延迟修复
    realtime_supplement_window = IntParameter(24, 72, default=48, space="buy", optimize=False)
    supplement_confidence_threshold = DecimalParameter(0.7, 1.0, default=0.85, space="buy", optimize=False)

    # === V4.0 Exit信号优化参数 (Exit Signal Optimization Parameters) ===
    # Flash Rally衰竭检测阈值 - 防山腰核心参数
    flash_rally_exhaustion_threshold = DecimalParameter(0.2, 0.5, default=0.3, decimals=2, space="sell", optimize=True)
    
    # 模式区分阈值 - 确保信号独立性
    flash_rally_mode_separation_threshold = DecimalParameter(0.1, 0.3, default=0.2, decimals=2, space="sell", optimize=True)
    
    # 动态冷却期波动率阈值
    volatility_low_threshold = DecimalParameter(0.01, 0.03, default=0.02, decimals=3, space="sell", optimize=True)
    volatility_high_threshold = DecimalParameter(0.04, 0.08, default=0.06, decimals=3, space="sell", optimize=True)
    
    # 位置过滤阈值
    rpvr_position_filter_threshold = DecimalParameter(0.3, 0.6, default=0.4, decimals=2, space="sell", optimize=True)
    
    # 极端信号检测参数
    rsi_extreme_increment = IntParameter(5, 10, default=7, space="sell", optimize=True)
    volume_extreme_multiplier = DecimalParameter(1.2, 2.0, default=1.5, decimals=2, space="sell", optimize=True)

    # V4.1 动量衰竭模式参数
    momentum_slope_threshold = DecimalParameter(-0.001, 0.001, default=0.0005, decimals=4, space="sell", optimize=True)
    uptrend_exhaustion_slope_multiplier = DecimalParameter(0.05, 0.3, default=0.15, space='sell', optimize=True, decimals=2)  # V4.4 进一步收紧
    long_trend_protection_slope = DecimalParameter(0.002, 0.006, default=0.003, space='sell', optimize=True, decimals=3)  # V4.4 更严格的长期趋势保护
    
    # V4.4 新增: 价格动量确认参数
    price_momentum_lookback = IntParameter(8, 20, default=12, space='sell', optimize=True)  # 回看周期
    momentum_decline_threshold = DecimalParameter(0.02, 0.06, default=0.03, space='sell', optimize=True, decimals=3)  # 动量衰退阈值

    # V5.22 New Parameter for Top Structure Confirmation
    top_structure_lookback = IntParameter(5, 20, default=10, space='sell', optimize=False)

    # ===========================================
    # V5.0 做空策略新增参数 (New Parameters for Shorting Strategy)
    # ===========================================
    # 宏观环境过滤器开关
    use_macro_filter = BooleanParameter(default=False, space="protection", optimize=False)
    
    # DBSCAN 聚类算法参数
    dbscan_eps_pct = DecimalParameter(0.005, 0.02, default=0.008, space='protection', optimize=False) # eps 作为价格的百分比
    dbscan_min_samples = IntParameter(3, 8, default=4, space='protection', optimize=False)
    
    # 保守做空确认的回看期
    short_lookback_period = IntParameter(5, 20, default=6, space='sell', optimize=False)
    
    # 阻力位跌破做空开关
    enable_resistance_breakdown_short = BooleanParameter(default=False, space="sell", optimize=False)

    # ===========================================
    # 2. informative 时间框架方法 (Multi-Timeframe Analysis)
    # ===========================================
    
    @informative('1h')
    def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        1小时时间框架指标计算 - 主趋势判断和市场周期检测
        """
        logger.info("populate_indicators_1h - 1h dataframe shape: {}".format(dataframe.shape))

        # 0. ATR for normalization
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)

        # 1. 主趋势判断
        dataframe['ma20'] = ta.SMA(dataframe, timeperiod=20)
        dataframe['ma20_slope'] = dataframe['ma20'].diff(5) / dataframe['ma20'].shift(5)
        
        # V4.3 新增: 长期趋势线 (72周期)
        dataframe['ma_long'] = ta.SMA(dataframe, timeperiod=72)
        dataframe['ma_long_slope'] = dataframe['ma_long'].diff(5)

        # ATR-normalized slope
        dataframe['ma20_slope_normalized'] = dataframe['ma20_slope'] / dataframe['atr']
        dataframe['ma_long_slope_normalized'] = dataframe['ma_long_slope'] / dataframe['atr']

        # 2. 市场周期检测
        cycles = self.detect_cycles(dataframe)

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
            # === 原有逻辑保持不变 ===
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
            
            # === 新增：实时补充机制 ===
            # 检查最新数据是否被严格周期覆盖
            last_cycle_end = cycles[-1]['peak_idx'] if cycles else 0
            uncovered_start = max(last_cycle_end, len(dataframe) - self.realtime_supplement_window.value)
            
            if uncovered_start < len(dataframe):
                # 对未覆盖的最新数据，使用实时补充
                self.apply_realtime_supplement(dataframe, uncovered_start, cycles)
            
            # 原有的NaN填充逻辑保持不变
            first_cycle_start = cycles[0]['peak_idx'] if cycles else 0
            if first_cycle_start > 0:
                rolling_window = min(24, first_cycle_start)
                for idx in range(first_cycle_start):
                    start_idx = max(0, idx - rolling_window + 1)
                    if pd.isna(dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')]):
                        dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')] = dataframe.iloc[start_idx:idx+1]['high'].max()
                        dataframe.iloc[idx, dataframe.columns.get_loc('cycle_trough_value')] = dataframe.iloc[start_idx:idx+1]['low'].min()
        else:
            # 原有的无周期情况处理保持不变
            # No cycles detected - use simple rolling max/min for all data
            rolling_window = 48  # 48-hour rolling window
            for idx in range(len(dataframe)):
                start_idx = max(0, idx - rolling_window + 1)
                dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')] = dataframe.iloc[start_idx:idx+1]['high'].max()
                dataframe.iloc[idx, dataframe.columns.get_loc('cycle_trough_value')] = dataframe.iloc[start_idx:idx+1]['low'].min()
            
        # 4. 简化版波动范围计算 - 基于周期高低点
        if len(cycles) >= 1:
            # 情况1: 有周期 - 使用最近2个周期的最高最低点
            n_cycles = min(2, len(cycles))  # 最多使用2个最近周期
            recent_cycles = cycles[-n_cycles:]
            
            # 从最近周期中获取最高最低点
            cycle_high = max(c['peak_value'] for c in recent_cycles)
            cycle_low = min(c['trough_value'] for c in recent_cycles)
            
            # 从第一个周期开始覆盖
            start_idx = recent_cycles[0]['peak_idx']
            # dataframe.loc[:dataframe.index[start_idx-1], 'volatility_range_high'] = dataframe['high'].rolling(window=24, min_periods=1).max().loc[:dataframe.index[start_idx-1]]
            # dataframe.loc[:dataframe.index[start_idx-1], 'volatility_range_low'] = dataframe['low'].rolling(window=24, min_periods=1).min().loc[:dataframe.index[start_idx-1]]
            
            # 周期开始后：使用周期值
            dataframe.loc[dataframe.index[start_idx]:, 'volatility_range_high'] = cycle_high
            dataframe.loc[dataframe.index[start_idx]:, 'volatility_range_low'] = cycle_low
        else:
            # 情况2: 无周期 - 使用简单滚动窗口
            rolling_window = 48  # 48小时滚动窗口
            dataframe['volatility_range_high'] = dataframe['high'].rolling(window=rolling_window, min_periods=1).max()
            dataframe['volatility_range_low'] = dataframe['low'].rolling(window=rolling_window, min_periods=1).min()
        return dataframe
    
    @informative('4h')
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        V5.8 - Advanced S/R System using DBSCAN-first approach
        
        1. Identifies all price clusters first using DBSCAN.
        2. Scores each cluster by volume and touch count to find significant levels.
        3. Dynamically classifies the top N levels as Support or Resistance based on current price.
        4. Outputs the 2 nearest supports (s1, s2) and resistances (r1, r2).
        This is backtest-safe and robust in both trending and ranging markets.
        """
        lookback_window = 180

        # Columns for the new S/R levels
        new_sr_columns = {
            'support_1': [np.nan] * len(dataframe), 'support_2': [np.nan] * len(dataframe),
            'resistance_1': [np.nan] * len(dataframe), 'resistance_2': [np.nan] * len(dataframe)
        }

        # Loop for backtesting correctness
        for i in range(lookback_window, len(dataframe)):
            data_slice = dataframe.iloc[i - lookback_window : i].copy()
            
            s1, s2, r1, r2 = np.nan, np.nan, np.nan, np.nan
            
            try:
                # Step 1: DBSCAN First on all mid-prices
                prices = ((data_slice['high'] + data_slice['low']) / 2).values.reshape(-1, 1)
                
                # Use a dynamic eps value for better adaptation
                eps_value = data_slice['close'].iloc[-1] * self.dbscan_eps_pct.value
                
                dbscan = DBSCAN(eps=eps_value, min_samples=self.dbscan_min_samples.value)
                clusters = dbscan.fit_predict(prices)
                
                valid_clusters_mask = (clusters != -1)
                if np.any(valid_clusters_mask):
                    unique_clusters = np.unique(clusters[valid_clusters_mask])
                    
                    # Step 2 & 3: Score clusters and select the most important ones
                    cluster_info = []
                    for cluster_id in unique_clusters:
                        cluster_mask = (clusters == cluster_id)
                        cluster_prices = prices[cluster_mask]
                        # Use .values to prevent index alignment issues
                        cluster_volume = data_slice['volume'].values[cluster_mask].sum()
                        cluster_touches = len(cluster_prices)
                        
                        # Importance Score: Weighted sum of volume and touch count
                        # Normalizing helps to balance the two factors
                        if data_slice['volume'].sum() > 0:
                            vol_score = cluster_volume / data_slice['volume'].sum()
                        else:
                            vol_score = 0
                        touch_score = cluster_touches / lookback_window
                        importance_score = vol_score * 0.7 + touch_score * 0.3
                        
                        cluster_info.append({
                            'level': np.mean(cluster_prices),
                            'score': importance_score
                        })
                    
                    # Take top 5 most important levels
                    top_levels = sorted(cluster_info, key=lambda x: x['score'], reverse=True)[:5]
                    key_sr_levels = [lvl['level'] for lvl in top_levels]
                    
                    # Step 4: Dynamically classify and assign to s1, s2, r1, r2
                    current_price = data_slice['close'].iloc[-1]
                    supports = sorted([lvl for lvl in key_sr_levels if lvl < current_price], reverse=True)
                    resistances = sorted([lvl for lvl in key_sr_levels if lvl >= current_price])
                    
                    s1 = supports[0] if len(supports) > 0 else np.nan
                    s2 = supports[1] if len(supports) > 1 else np.nan
                    r1 = resistances[0] if len(resistances) > 0 else np.nan
                    r2 = resistances[1] if len(resistances) > 1 else np.nan

            except Exception as e:
                logger.warning(f"Advanced S/R calculation failed at index {i} for {metadata['pair']}: {e}")

            # Assign results for this iteration
            new_sr_columns['support_1'][i] = s1
            new_sr_columns['support_2'][i] = s2
            new_sr_columns['resistance_1'][i] = r1
            new_sr_columns['resistance_2'][i] = r2

        # Assign the calculated lists back to the dataframe
        for col, data in new_sr_columns.items():
            dataframe[col] = data

        # Forward-fill to handle NaNs at the beginning and from any calculation failures
        dataframe[['support_1', 'support_2', 'resistance_1', 'resistance_2']] = dataframe[['support_1', 'support_2', 'resistance_1', 'resistance_2']].ffill()

        # Drop old columns to avoid confusion
        dataframe.drop(columns=['macro_resistance', 'macro_support'], inplace=True, errors='ignore')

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

        # V5.2 Refactor: Pre-calculate top signals to avoid delay
        dataframe = self.calculate_top_signals(dataframe, metadata)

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
        
        # 简化版RPVR计算 - 删除复杂的动态扩展逻辑
        if 'volatility_range_high_1h' in dataframe.columns:
            range_high = dataframe['volatility_range_high_1h']
            range_low = dataframe['volatility_range_low_1h']
            range_size = range_high - range_low
            current_price = dataframe['close']
            
            # 基础RPVR计算 (可为负值或大于1，反映突破情况)
            rpvr_raw = (current_price - range_low) / range_size
            
            # 处理特殊情况
            rpvr_raw = np.where(np.isinf(rpvr_raw), 0.5, rpvr_raw)
            zero_range_mask = (range_size == 0) | np.isnan(range_size)
            rpvr_raw = np.where(np.isnan(rpvr_raw), 0.5, rpvr_raw)
            rpvr_raw = np.where(zero_range_mask, 0.5, rpvr_raw)
            
            # RPVR: 保留突破信息，允许负值和大于1的值
            # < 0: 跌破低点(超卖), > 1: 突破高点(超买)
            dataframe['rpvr_1h'] = np.clip(rpvr_raw, -10.0, 10.0)  # 合理范围防止极端值
        else:
            dataframe['rpvr_1h'] = 0.5
        
        return dataframe



    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        V3.6 二次解耦与信号增强 (Secondary Decoupling & Signal Enhancement)
        
        核心思路:
        针对V3.5信号依然偏少的问题，对"价值区企稳"路径进行二次解耦。
        原先的"价值区 AND 超卖 AND 放量"强耦合条件被分解，允许更灵活的组合，
        并为该路径应用一个专属的、更宽松的成交量阈值。

        增强路径一 (经典闪崩): 逻辑不变，追求高质量的极端信号。
        路径一: 经典闪崩抄底 (Classic Flash Crash)
        - 核心驱动: 极强的闪崩信号 (flash_crash_strength)。
        - 逻辑: 只要闪崩信号足够强，配合任意一个其他维度的确认即可。

        增强路径二 (价值区企稳):
        路径二: 价值区企稳 (Value Zone Accumulation)
        - 核心驱动: 价格进入价值区 (rpvr_1h) 且市场超卖 (rsi)。
        - 逻辑: 在价值区和超卖的双重条件下，只要有成交量确认即可，无需等待剧烈闪崩。
        - 核心前提: 必须在价值区内 (is_in_buy_zone)。
        - 确认条件 (满足其一即可): 市场超卖 (is_oversold) 或 有温和放量 (has_volume_confirmation_vz)。
        """
        
        # 初始化入场信号列
        dataframe.loc[:, 'enter_long'] = 0
        
        # --- 1. 计算所有基础维度条件 ---
        #a) 位置维度: 市场必须处于底部价值区域
        is_in_buy_zone = (dataframe['rpvr_1h'] <= self.rpvr_buy_threshold.value)

        # b) 事件维度: 必须检测到显著的闪崩信号
        has_flash_signal = (dataframe['flash_crash_strength'] >= self.flash_crash_strength_threshold.value)
        # 很强的闪崩
        has_strong_flash_signal = (dataframe['flash_crash_strength'] >= self.flash_crash_strong_threshold.value)

        # c) 动量维度: 市场必须处于超卖状态
        is_oversold = (dataframe['rsi'] < self.rsi_buy_threshold.value)

        # d) 力量维度: 必须有成交量确认
        has_volume_confirmation = (dataframe['volume_ratio'] > self.volume_signal_threshold.value)
        # 价值区专属的、更宽松的成交量确认
        has_volume_confirmation_vz = (dataframe['volume_ratio'] > self.vz_volume_signal_threshold.value)

        # --- 2. 定义不同的入场"剧本" ---
        
        # 路径一: 经典闪崩抄底 (逻辑不变)
        other_confirmations_score = (is_in_buy_zone.astype(int) + is_oversold.astype(int) + has_volume_confirmation.astype(int))
        entry_reason_1 = (has_strong_flash_signal & (other_confirmations_score >= 1))

        # 路径二: 价值区企稳 (二次解耦)
        # 逻辑: 价值区内 & (超卖 OR 温和放量)
        entry_reason_2 = (
            is_in_buy_zone &
            (is_oversold | has_volume_confirmation_vz)
        )
        
        # 路径三: 原始评分系统 (逻辑不变)
        original_score = (is_in_buy_zone.astype(int) + has_flash_signal.astype(int) + is_oversold.astype(int) + has_volume_confirmation.astype(int))
        entry_reason_3 = (original_score >= self.buy_condition_score_threshold.value)

        # --- 3. 定义通用的和专属的安全过滤器 (V3.8 - Wick-Catching Logic) ---
        # 不再要求收盘价低于均线，而是要求最低价触及均线，以捕捉V型反转
        is_below_short_term_ma = (dataframe['low'] < dataframe['bb_middleband'])
        is_below_1h_ma = (dataframe['low'] < dataframe['ma20_1h'])

        # 标准趋势过滤器 (用于路径3)
        is_1h_slope_ok_std = (dataframe['ma20_slope_normalized_1h'] > self.atr_slope_threshold_1h.value)
        is_1h_trend_ok_std = is_1h_slope_ok_std & is_below_1h_ma

        # 宽松趋势过滤器 (用于路径2: 价值区企稳)
        is_1h_slope_ok_vz = (dataframe['ma20_slope_normalized_1h'] > self.vz_atr_slope_threshold_1h.value)
        is_1h_trend_ok_vz = is_1h_slope_ok_vz & is_below_1h_ma

        # 闪崩专属过滤器 (用于路径1: 豁免斜率检查)
        is_1h_trend_ok_flash = is_below_1h_ma # 只检查位置，不检查斜率

        # --- 4. 将"剧本"与各自的"过滤器"组合 ---
        buy_cond_1 = entry_reason_1 & is_below_short_term_ma & is_1h_trend_ok_flash
        buy_cond_2 = entry_reason_2 & is_below_short_term_ma & is_1h_trend_ok_vz
        buy_cond_3 = entry_reason_3 & is_below_short_term_ma & is_1h_trend_ok_std

        # --- 5. 组合最终的买入条件 (OR逻辑) ---
        buy_conditions = (
            buy_cond_1 |
            buy_cond_2 |
            buy_cond_3
        )

        # --- 6. 应用冷却期去重 ---
        cooldown_period = self.signal_cooldown_period.value
        
        shifted_buys = buy_conditions.shift(1).fillna(0).astype(int)

        # 在冷却期窗口内计算过去是否有信号 (sum > 0)
        is_in_cooldown = shifted_buys.rolling(window=cooldown_period, min_periods=1).sum() > 0

        # 最终信号 = 满足买入条件 & 当前不处于冷却期
        final_buy_signal = buy_conditions & ~is_in_cooldown

        # --- 7. 应用最终信号 ---
        # V5.6: Add enter_tags for long signals - Initialize before setting signals
        if 'enter_tag' not in dataframe.columns:
            dataframe['enter_tag'] = ''
        
        dataframe.loc[final_buy_signal, 'enter_long'] = 1
            
        # Set tags only for final, un-suppressed signals.
        # Precedence: flash_crash > value_zone > scoring.
        dataframe.loc[final_buy_signal & buy_cond_3, 'enter_tag'] = 'buy_scoring'
        dataframe.loc[final_buy_signal & buy_cond_2, 'enter_tag'] = 'buy_value_zone'
        dataframe.loc[final_buy_signal & buy_cond_1, 'enter_tag'] = 'buy_flash_crash'
        
        # V5.6+: Verification - Check for signals without tags
        untagged_long_signals = (dataframe['enter_long'] == 1) & (dataframe['enter_tag'] == '')
        if untagged_long_signals.any():
            pair_name = metadata.get('pair', '未知') if metadata else '未知'
            untagged_count = untagged_long_signals.sum()
            logger.warning(f"⚠️  {pair_name} - 发现 {untagged_count} 个没有tag的long入场信号！")
            # Assign a fallback tag for untagged signals
            dataframe.loc[untagged_long_signals, 'enter_tag'] = 'untagged_long'
        
        # 调试信息
        total_signals = dataframe['enter_long'].sum()
        if total_signals > 0:
            pair_name = metadata.get('pair', '未知') if metadata else '未知'
            scoring_count = (dataframe.loc[dataframe['enter_long'] == 1, 'enter_tag'] == 'buy_scoring').sum()
            value_zone_count = (dataframe.loc[dataframe['enter_long'] == 1, 'enter_tag'] == 'buy_value_zone').sum()
            flash_crash_count = (dataframe.loc[dataframe['enter_long'] == 1, 'enter_tag'] == 'buy_flash_crash').sum()
            logger.info(
                f"ENTER_LONG {pair_name} - 总信号:{total_signals} ["
                f"评分买入:{scoring_count}, 价值区买入:{value_zone_count}, "
                f"闪崩买入:{flash_crash_count}]"
            )
        
        # ==============================================================================
        # V5.0 做空入场逻辑 (Short Entry Logic)
        # ==============================================================================
        dataframe['enter_short'] = 0
        if 'enter_tag' not in dataframe.columns:
            dataframe['enter_tag'] = ''

        # V5.9 - Long signal priority: If a long signal exists, do not allow a short signal.
        short_allowed = (dataframe['enter_long'] != 1)

        # --- 1. 宏观环境过滤器 ---
        if self.use_macro_filter.value:
            # V5.13 - Re-add resistance_1_4h for a stricter filter on direct shorts
            macro_filter = ((dataframe['close'] < dataframe['cycle_peak_value_1h']) & 
                            (dataframe['close'] < dataframe['resistance_1_4h']))
        else:
            macro_filter = pd.Series(True, index=dataframe.index)

        # --- **2. 激进做空 (Direct Short) ---
        # V5.14 - Apply macro_filter to direct short triggers
        # V5.23 - Add gradual_top to direct short signals
        # 说明：此处已经包含了Long Exit的gradual_top信号作为Short Enter的触发条件
        # 当Long持仓遇到gradual_top信号时，在populate_exit_trend中会产生exit_long信号
        # 同时，这里的gradual_top信号会产生enter_short信号，实现了同时退出Long和进入Short
        direct_short_trigger = (
            ((dataframe['is_mandatory_top'] == 1) | 
             (dataframe['is_flash_top'] == 1) | 
             (dataframe['is_gradual_top'] == 1)) &  # gradual_top = Long Exit信号同时作为Short Enter信号
            macro_filter
        )
        
        # V5.11 - Refactor entry tags for direct short
        # V5.14 - Apply macro_filter to individual signals for correct tagging
        is_flash_top_signal = ((dataframe['is_flash_top'] == 1) & macro_filter)
        is_mandatory_top_signal = ((dataframe['is_mandatory_top'] == 1) & macro_filter)
        is_gradual_top_signal = ((dataframe['is_gradual_top'] == 1) & macro_filter)

        dataframe.loc[direct_short_trigger & short_allowed, 'enter_short'] = 1
        dataframe.loc[is_flash_top_signal & short_allowed, 'enter_tag'] = 'flash_top_short'
        dataframe.loc[is_mandatory_top_signal & short_allowed, 'enter_tag'] = 'mandatory_top_short'
        dataframe.loc[is_gradual_top_signal & short_allowed, 'enter_tag'] = 'gradual_top_short'

        # --- 3. 保守做空 (Confirmation Short) ---
        # V5.17 - Split conservative short alerts
        gradual_alert_in_lookback = (dataframe['is_gradual_top'] == 1).rolling(
            window=self.short_lookback_period.value, min_periods=1
        ).max() > 0

        momentum_alert_in_lookback = (dataframe['is_momentum_fading_top'] == 1).rolling(
            window=self.short_lookback_period.value, min_periods=1
        ).max() > 0
   
        # 模式A: 阻力位二次测试失败 (V5.15 - Dual resistance check)
        rejection_at_1h_peak = (
            (dataframe['high'] >= dataframe['cycle_peak_value_1h']) & 
            (dataframe['close'] < dataframe['cycle_peak_value_1h'])
        )
        rejection_at_4h_res = (
            (dataframe['high'] >= dataframe['resistance_1_4h']) &
            (dataframe['close'] < dataframe['resistance_1_4h'])
        )
        rejection_confirmation = rejection_at_1h_peak | rejection_at_4h_res

        # 模式B: 支撑位确认跌破 (V5.16 - Dual support check)
        breakdown_at_1h_trough = qtpylib.crossed_below(
            dataframe['close'], dataframe['cycle_trough_value_1h']
        )
        breakdown_at_4h_sup = qtpylib.crossed_below(
            dataframe['close'], dataframe['support_1_4h']
        )
        breakdown_confirmation = breakdown_at_1h_trough | breakdown_at_4h_sup
        
        confirmation_triggered = rejection_confirmation | breakdown_confirmation

        # V5.17 - Create separate triggers for each conservative short type
        gradual_short_trigger = (
            gradual_alert_in_lookback &
            confirmation_triggered &
            macro_filter
        )
        momentum_short_trigger = (
            momentum_alert_in_lookback &
            confirmation_triggered &
            macro_filter
        )

        # V5.18 - Resistance Breakdown Short (renamed in V5.19)
        if self.enable_resistance_breakdown_short.value:
            res_1h_breakdown_trigger = qtpylib.crossed_below(
                dataframe['close'], dataframe['cycle_peak_value_1h'] * 1.0005
            )
        else:
            res_1h_breakdown_trigger = pd.Series(False, index=dataframe.index)

        # V5.19 - 4h Resistance Breakdown Short
        if self.enable_resistance_breakdown_short.value:
            res_4h_breakdown_trigger = qtpylib.crossed_below(
                dataframe['close'], dataframe['resistance_1_4h'] * 1.0005
            )
        else:
            res_4h_breakdown_trigger = pd.Series(False, index=dataframe.index)

        # V5.22 - Apply Top Structure Confirmation Filter (只在开关启用时应用)
        if self.enable_resistance_breakdown_short.value:
            lookback = self.top_structure_lookback.value
            
            # Filter for res_1h_breakdown_trigger
            if res_1h_breakdown_trigger.any():
                for index in dataframe[res_1h_breakdown_trigger].index:
                    signal_iloc = dataframe.index.get_loc(index)
                    res_level = dataframe.at[index, 'cycle_peak_value_1h'] * 1.0005
                    if not self.confirm_top_structure(dataframe, signal_iloc, res_level, lookback):
                        res_1h_breakdown_trigger.at[index] = False

            # Filter for res_4h_breakdown_trigger
            if res_4h_breakdown_trigger.any():
                for index in dataframe[res_4h_breakdown_trigger].index:
                    signal_iloc = dataframe.index.get_loc(index)
                    res_level = dataframe.at[index, 'resistance_1_4h'] * 1.0005
                    if not self.confirm_top_structure(dataframe, signal_iloc, res_level, lookback):
                        res_4h_breakdown_trigger.at[index] = False

        conservative_short_trigger = gradual_short_trigger | momentum_short_trigger

        # Combine all short triggers
        dataframe.loc[(conservative_short_trigger | direct_short_trigger | res_1h_breakdown_trigger | res_4h_breakdown_trigger) & short_allowed, 'enter_short'] = 1
        
        # Set tags with priority (direct > breakdown_1h > breakdown_4h > gradual > momentum to handle overlaps)
        dataframe.loc[momentum_short_trigger & short_allowed, 'enter_tag'] = 'confirm_momentum_short'
        dataframe.loc[gradual_short_trigger & short_allowed, 'enter_tag'] = 'confirm_gradual_short'
        dataframe.loc[res_4h_breakdown_trigger & short_allowed, 'enter_tag'] = 'res_4h_breakdown_short'
        dataframe.loc[res_1h_breakdown_trigger & short_allowed, 'enter_tag'] = 'res_1h_breakdown_short'
        dataframe.loc[is_flash_top_signal & short_allowed, 'enter_tag'] = 'flash_top_short'
        dataframe.loc[is_mandatory_top_signal & short_allowed, 'enter_tag'] = 'mandatory_top_short'


        # --- 4. 信号去重与最终确认 ---
        # 防止直接做空和保守做空信号在同一根K线上重叠（保守优先）
        # V5.19 - Update override logic for all breakdown types (只在开关启用时应用)
        # V5.23 - Add gradual_top_short override logic
        if self.enable_resistance_breakdown_short.value:
            dataframe.loc[is_flash_top_signal & res_4h_breakdown_trigger & short_allowed, 'enter_tag'] = 'override_f_res4h'
            dataframe.loc[is_mandatory_top_signal & res_4h_breakdown_trigger & short_allowed, 'enter_tag'] = 'override_m_res4h'
            dataframe.loc[is_gradual_top_signal & res_4h_breakdown_trigger & short_allowed, 'enter_tag'] = 'override_g_res4h'
            dataframe.loc[is_flash_top_signal & res_1h_breakdown_trigger & short_allowed, 'enter_tag'] = 'override_f_res1h'
            dataframe.loc[is_mandatory_top_signal & res_1h_breakdown_trigger & short_allowed, 'enter_tag'] = 'override_m_res1h'
            dataframe.loc[is_gradual_top_signal & res_1h_breakdown_trigger & short_allowed, 'enter_tag'] = 'override_g_res1h'
        dataframe.loc[is_flash_top_signal & momentum_short_trigger & short_allowed, 'enter_tag'] = 'override_f_mom'
        dataframe.loc[is_mandatory_top_signal & momentum_short_trigger & short_allowed, 'enter_tag'] = 'override_m_mom'
        dataframe.loc[is_gradual_top_signal & momentum_short_trigger & short_allowed, 'enter_tag'] = 'override_g_mom'
        dataframe.loc[is_flash_top_signal & gradual_short_trigger & short_allowed, 'enter_tag'] = 'override_f_grad'
        dataframe.loc[is_mandatory_top_signal & gradual_short_trigger & short_allowed, 'enter_tag'] = 'override_m_grad'
        dataframe.loc[is_gradual_top_signal & gradual_short_trigger & short_allowed, 'enter_tag'] = 'override_g_grad'
        
        final_short_triggers = (dataframe['enter_short'] == 1)
        if final_short_triggers.any():
            is_in_cooldown = final_short_triggers.shift(1).rolling(
                window=self.signal_cooldown_period.value, min_periods=1
            ).sum() > 0
            
            final_short_signal = final_short_triggers & ~is_in_cooldown
            # 只清空被冷却期抑制的short信号，不影响long信号的enter_tag
            suppressed_short_signals = final_short_triggers & ~final_short_signal
            dataframe.loc[suppressed_short_signals, 'enter_short'] = 0
            dataframe.loc[suppressed_short_signals, 'enter_tag'] = ''

        # 详细调试信息
        total_short_signals = dataframe['enter_short'].sum()
        if total_short_signals > 0:
            pair_name = metadata.get('pair', '未知')
            final_short_signals_df = dataframe[dataframe['enter_short'] == 1]
            flash_top_count = (final_short_signals_df['enter_tag'] == 'flash_top_short').sum()
            mandatory_top_count = (final_short_signals_df['enter_tag'] == 'mandatory_top_short').sum()
            gradual_top_count = (final_short_signals_df['enter_tag'] == 'gradual_top_short').sum()
            confirm_gradual_count = (final_short_signals_df['enter_tag'] == 'confirm_gradual_short').sum()
            confirm_momentum_count = (final_short_signals_df['enter_tag'] == 'confirm_momentum_short').sum()
            res_1h_breakdown_count = (final_short_signals_df['enter_tag'] == 'res_1h_breakdown_short').sum()
            res_4h_breakdown_count = (final_short_signals_df['enter_tag'] == 'res_4h_breakdown_short').sum()
            
            # 根据开关决定override_tags内容
            if self.enable_resistance_breakdown_short.value:
                override_tags = ['override_m_grad', 'override_m_mom', 'override_f_grad', 'override_f_mom', 'override_g_grad', 'override_g_mom',
                                 'override_f_res1h', 'override_m_res1h', 'override_g_res1h', 'override_f_res4h', 'override_m_res4h', 'override_g_res4h']
            else:
                override_tags = ['override_m_grad', 'override_m_mom', 'override_f_grad', 'override_f_mom', 'override_g_grad', 'override_g_mom']
            override_count = final_short_signals_df['enter_tag'].isin(override_tags).sum()
            
            # 根据开关决定日志内容
            if self.enable_resistance_breakdown_short.value:
                logger.info(
                    f"ENTER_SHORT {pair_name} - 总信号:{total_short_signals} ["
                    f"快速顶:{flash_top_count}, 强制顶:{mandatory_top_count}, 缓慢顶:{gradual_top_count}, "
                    f"确认-缓慢:{confirm_gradual_count}, 确认-动能:{confirm_momentum_count}, "
                    f"1h阻力跌破:{res_1h_breakdown_count}, 4h阻力跌破:{res_4h_breakdown_count}, "
                    f"覆盖:{override_count}]"
                )
            else:
                logger.info(
                    f"ENTER_SHORT {pair_name} - 总信号:{total_short_signals} ["
                    f"快速顶:{flash_top_count}, 强制顶:{mandatory_top_count}, 缓慢顶:{gradual_top_count}, "
                    f"确认-缓慢:{confirm_gradual_count}, 确认-动能:{confirm_momentum_count}, "
                    f"覆盖:{override_count}] (阻力跌破已关闭)"
                )

        return dataframe

    def calculate_top_signals(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        优化版Exit Long策略 - 专注技术高点识别
        
        核心改进：
        1. Flash Rally强度检测 - 防止卖在山腰
        2. 三种独立模式 - 减少重叠，提高独立性
        3. 动态冷却期 - 根据波动率调整信号频率
        
        职责定位：
        - 专注技术面高点识别，不负责收益保护
        - 收益保护交给ROI和trailing_stop处理
        
        :param dataframe: DataFrame with analyzed data
        :param metadata: Additional information about the pair
        :return: DataFrame with exit_long signals
        
        V5.2 Refactor: Calculates all top signal indicators.
        This method is called from populate_indicators to ensure that
        top signal indicators are available for both entry and exit trend logic
        without a one-candle delay.
        """
        # --- 策略说明与调优指南 ---
        # 本部分退出逻辑设计得非常严格，旨在捕捉明确的技术顶部，因此信号可能不频繁。
        # 这是为了让利润尽可能奔跑，避免过早退出。
        # 如果您希望增加信号频率，可以考虑放宽以下参数的条件：
        #
        # 1. 上涨趋势衰竭过滤器 (uptrend_exhaustion - 核心过滤器):
        #    - `flash_rally_exhaustion_threshold`: (默认0.3) 上调此值可更容易满足"上涨衰竭"条件。
        #    - `rpvr_position_filter_threshold`: (默认0.4) 降低此值可让策略在价格尚未达到很高位置时就考虑退出。
        #
        # 2. 缓慢顶部模式 (gradual_top):
        #    - `rsi_high_threshold`: (默认75) 降低此值使RSI更容易达到超买区域。
        #
        # 3. 强制顶部模式 (mandatory_top):
        #    - `rsi_extreme_increment`: (默认7) 降低此值使RSI更容易达到"极度超买"。
        #    - `volume_extreme_multiplier`: (默认1.5) 降低此值使成交量更容易达到"极度放量"。
        #
        # 修改这些参数会增加信号数量，但也可能降低信号质量，请谨慎测试。
        

        
        # === 计算核心指标 ===
        # Flash Rally强度已在populate_indicators中计算
        
        # 计算动态冷却期
        dataframe = self.calculate_dynamic_cooldown(dataframe)
        
        # === 上涨趋势衰竭过滤器（防止卖在山腰的核心逻辑）===
        uptrend_exhaustion = (
            # 条件1：上涨强度明显减弱（参数化优化）
            (dataframe['flash_rally_strength'] < self.flash_rally_exhaustion_threshold.value) &
            # 条件2：1h趋势斜率减弱（相比买入时的要求）- V4.3 优化: 大幅收紧
            (dataframe['ma20_slope_normalized_1h'] < self.atr_slope_threshold_1h.value * self.uptrend_exhaustion_slope_multiplier.value) &
            # 条件3：价格至少在中位以上（参数化优化）
            (dataframe['rpvr_1h'] > self.rpvr_position_filter_threshold.value)
        )
        
        # === 三种独立高点识别模式 ===
        
        # 模式1：快速顶部（Flash Top）- 暴涨后快速衰竭
        # 适用场景：FOMO情绪推动的急速上涨后的快速反转
        flash_top = (
            # 检测到显著暴涨（复用闪崩检测阈值0.65）
            (dataframe['flash_rally_strength'] > self.flash_crash_strength_threshold.value) &
            # 伴随放量确认（复用成交量阈值2.03）
            (dataframe['volume_ratio'] > self.volume_signal_threshold.value) &
            # 1h趋势斜率减弱 (from uptrend_exhaustion, removed conflicting flash_rally_strength check)
            (dataframe['ma20_slope_normalized_1h'] < self.atr_slope_threshold_1h.value * self.uptrend_exhaustion_slope_multiplier.value) &
            # 价格至少在中位以上 (from uptrend_exhaustion)
            (dataframe['rpvr_1h'] > self.rpvr_position_filter_threshold.value)
        )
        
        # 模式2：缓慢顶部（Gradual Top）- 高位区间震荡顶部
        # 适用场景：机构缓慢出货形成的震荡顶部
        gradual_top = (
            # 价格进入高位区间（复用RPVR阈值逻辑）
            (dataframe['rpvr_1h'] > (1 - self.rpvr_buy_threshold.value)) &  # >0.763
            # RSI进入超买区域（复用RSI阈值73）
            (dataframe['rsi'] > self.rsi_high_threshold.value) &
            # 没有强烈暴涨（参数化优化，避免与flash_top重叠）
            (dataframe['flash_rally_strength'] < self.flash_rally_mode_separation_threshold.value) &
            # 上涨趋势衰竭
            uptrend_exhaustion
        )
        
        # 模式3：强制顶部（Mandatory Top）- 极端信号强制退出
        # 适用场景：多重极端技术指标确认的危险信号
        mandatory_top = (
            # 极度超买（RSI > 73 + 7 = 80, 参数化优化）
            (dataframe['rsi'] > self.rsi_high_threshold.value + self.rsi_extreme_increment.value) &
            # 极度放量（是正常放量阈值的1.5倍, 参数化优化）
            (dataframe['volume_ratio'] > self.volume_signal_threshold.value * self.volume_extreme_multiplier.value) &
            # 趋势明确转弱（负斜率）
            (dataframe['ma20_slope_normalized_1h'] < -self.atr_slope_threshold_1h.value) &
            # 不限制位置（与前两个模式区分, 参数化优化）
            # 复用flash_rally_exhaustion_threshold (默认0.3) 作为此模式独立的、较宽松的位置阈值
            (dataframe['rpvr_1h'] > self.flash_rally_exhaustion_threshold.value)
        )
        
        # V4.4 新增: 价格动量衰退确认,用于确认动量衰竭顶
        recent_high = dataframe['high'].rolling(window=self.price_momentum_lookback.value).max()
        momentum_decline = (recent_high - dataframe['close']) / recent_high
        price_momentum_declining = momentum_decline > self.momentum_decline_threshold.value
        
        # 模式4：动量衰竭顶 (Momentum Fading Top) - V4.4 进一步优化
        # 适用场景：上涨动能减弱，价格在高位横盘或开始缓慢回落，尤其针对震荡行情
        momentum_fading_top = (
            # 条件1: 价格处于相对高位 (复用现有逻辑)
            (dataframe['rpvr_1h'] > self.rpvr_position_filter_threshold.value) &
            # 条件2: 5m级别的短期趋势走平或向下 (参数化优化) - V4.3 优化: 要求明确向下
            (dataframe['ma20_slope'] < -self.momentum_slope_threshold.value * 0.5) &
            # 条件3: 价格在最近2根K线内触碰或超过布林带上轨，但未能维持
            (dataframe['high'].rolling(2).max() >= dataframe['bb_upperband'].rolling(2).max()) &
            # 条件4: 当前收盘价低于短期均线，确认回调
            (dataframe['close'] < dataframe['bb_middleband']) &
            # 条件5: RSI未处于极端超买，避免与gradual_top或mandatory_top重叠
            (dataframe['rsi'] < self.rsi_high_threshold.value) &
            # V4.2 新增过滤器: 只有在没有强劲上涨信号时，才启用此敏感模式
            (dataframe['flash_rally_strength'] < self.flash_rally_mode_separation_threshold.value) &
            # V4.3 新增: 强趋势保护过滤器
            (dataframe['ma_long_slope_normalized_1h'] < self.long_trend_protection_slope.value) &
            # V4.4 新增: 价格动量确认 - 要求价格从近期高点有明显回落
            price_momentum_declining
        )
        
        # === 信号组合与分级 (V5.0) ===
        # 将各模式信号分别存入DataFrame，用于后续的信号分级
        dataframe['is_flash_top'] = flash_top
        dataframe['is_gradual_top'] = gradual_top
        dataframe['is_mandatory_top'] = mandatory_top
        dataframe['is_momentum_fading_top'] = momentum_fading_top

        # === V5.5 Refactor: Cooldown logic moved here ===
        # The cooldown logic is now applied here to ensure that both enter_short and exit_long
        # use the same, final, de-duplicated signals.
        raw_exit_signals = (
            dataframe['is_flash_top'] | 
            dataframe['is_gradual_top'] | 
            dataframe['is_mandatory_top'] | 
            dataframe['is_momentum_fading_top']
        )

        final_exit_signals = raw_exit_signals.copy()
        if len(dataframe) > 10:
            for i in range(len(dataframe)):
                if raw_exit_signals.iloc[i]:
                    current_cooldown = int(dataframe['dynamic_cooldown'].iloc[i])
                    lookback_start = max(0, i - current_cooldown)
                    if raw_exit_signals.iloc[lookback_start:i].any():
                        # Suppress the current signal and its underlying type flags
                        final_exit_signals.iloc[i] = False
                        dataframe.loc[dataframe.index[i], 'is_flash_top'] = False
                        dataframe.loc[dataframe.index[i], 'is_gradual_top'] = False
                        dataframe.loc[dataframe.index[i], 'is_mandatory_top'] = False
                        dataframe.loc[dataframe.index[i], 'is_momentum_fading_top'] = False
        
        return dataframe

    def calculate_dynamic_cooldown(self, dataframe: DataFrame) -> DataFrame:
        """
        基于波动率动态调整冷却期
        
        设计思路：
        1. 高波动环境：延长冷却期，避免噪音信号
        2. 低波动环境：缩短冷却期，提高敏感度
        3. 使用ATR衡量波动率，自适应市场环境
        
        :param dataframe: 输入的DataFrame
        :return: 添加了dynamic_cooldown列的DataFrame
        """
        # 确保ATR已计算
        if 'atr' not in dataframe.columns:
            dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)
        
        # 计算相对波动率（ATR相对于价格的比例）
        dataframe['volatility_ratio'] = dataframe['atr'] / dataframe['close']
        
        # 基础冷却期（来自现有参数）
        base_cooldown = self.signal_cooldown_period.value  # 默认5
        
        # 波动率分级阈值（参数化优化）
        low_vol_threshold = self.volatility_low_threshold.value   # 可优化的低波动率阈值
        high_vol_threshold = self.volatility_high_threshold.value  # 可优化的高波动率阈值
        
        # 动态冷却期计算
        conditions = [
            dataframe['volatility_ratio'] > high_vol_threshold,  # 高波动环境
            dataframe['volatility_ratio'] < low_vol_threshold,   # 低波动环境
        ]
        choices = [
            base_cooldown * 2,              # 高波动：延长冷却期（10期）
            max(2, base_cooldown // 2),     # 低波动：缩短冷却期（2-3期）
        ]
        
        # 应用动态冷却期
        dataframe['dynamic_cooldown'] = np.select(conditions, choices, default=base_cooldown)
        
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        优化版Exit Long策略 - 专注技术高点识别
        
        V5.2 Refactor: Now uses pre-calculated indicators from `calculate_top_signals`.
        This method is now responsible for combining signals and applying cooldown logic.

        核心改进：
        1. Flash Rally强度检测 - 防止卖在山腰
        2. 三种独立模式 - 减少重叠，提高独立性
        3. 动态冷却期 - 根据波动率调整信号频率
        
        职责定位：
        - 专注技术面高点识别，不负责收益保护
        - 收益保护交给ROI和trailing_stop处理
        
        :param dataframe: DataFrame with analyzed data
        :param metadata: Additional information about the pair
        :return: DataFrame with exit_long signals
        """
        # --- 策略说明与调优指南 ---
        # 本部分退出逻辑设计得非常严格，旨在捕捉明确的技术顶部，因此信号可能不频繁。
        # 这是为了让利润尽可能奔跑，避免过早退出。
        # 如果您希望增加信号频率，可以考虑放宽以下参数的条件：
        #
        # 1. 上涨趋势衰竭过滤器 (uptrend_exhaustion - 核心过滤器):
        #    - `flash_rally_exhaustion_threshold`: (默认0.3) 上调此值可更容易满足"上涨衰竭"条件。
        #    - `rpvr_position_filter_threshold`: (默认0.4) 降低此值可让策略在价格尚未达到很高位置时就考虑退出。
        #
        # 2. 缓慢顶部模式 (gradual_top):
        #    - `rsi_high_threshold`: (默认75) 降低此值使RSI更容易达到超买区域。
        #
        # 3. 强制顶部模式 (mandatory_top):
        #    - `rsi_extreme_increment`: (默认7) 降低此值使RSI更容易达到"极度超买"。
        #    - `volume_extreme_multiplier`: (默认1.5) 降低此值使成交量更容易达到"极度放量"。
        #
        # 修改这些参数会增加信号数量，但也可能降低信号质量，请谨慎测试。
        
        # 初始化出场信号列
        dataframe.loc[:, 'exit_long'] = 0
        
        # V5.5: Cooldown is now pre-calculated in `calculate_top_signals`. We just combine the final flags.
        if 'exit_tag' not in dataframe.columns:
            dataframe['exit_tag'] = ''
        dataframe.loc[dataframe['is_flash_top'], ['exit_long', 'exit_tag']] = (1, 'flash_top')
        dataframe.loc[dataframe['is_gradual_top'], ['exit_long', 'exit_tag']] = (1, 'gradual_top')
        dataframe.loc[dataframe['is_mandatory_top'], ['exit_long', 'exit_tag']] = (1, 'mandatory_top')
        dataframe.loc[dataframe['is_momentum_fading_top'], ['exit_long', 'exit_tag']] = (1, 'momentum_fading_top')

        # === 详细调试信息 ===
        exit_signal_count = dataframe['exit_long'].sum()

        if exit_signal_count > 0:
            pair = metadata.get('pair', 'unknown') if metadata and isinstance(metadata, dict) else 'unknown'
            
            # 分类统计各模式信号数量
            # The is_*_top flags are already de-duplicated, so we can just sum them up.
            flash_count = (dataframe['is_flash_top']).sum()
            gradual_count = (dataframe['is_gradual_top']).sum()
            mandatory_count = (dataframe['is_mandatory_top']).sum()
            momentum_fading_count = (dataframe['is_momentum_fading_top']).sum()
            
            # 输出详细信息
            logger.info(
                f"EXIT_LONG {pair} - 总信号:{exit_signal_count} ["
                f"快速顶部:{flash_count}, 缓慢顶部:{gradual_count}, "
                f"强制顶部:{mandatory_count}, 动量衰竭:{momentum_fading_count}]"
            )
            
            # 波动率环境信息
            avg_volatility = dataframe['volatility_ratio'].tail(20).mean()
            avg_cooldown = dataframe['dynamic_cooldown'].tail(20).mean()
            logger.debug(f"EXIT_LONG {pair} - 平均波动率:{avg_volatility:.4f}, 平均冷却期:{avg_cooldown:.1f}")

        # ==============================================================================
        # V5.0 做空出场逻辑 (Short Exit Logic)
        # ==============================================================================
        dataframe['exit_short'] = 0
        if 'exit_tag' not in dataframe.columns:
            dataframe['exit_tag'] = ''

        # 1. 止盈离场 (Take Profit)
        # V5.8 - 目标更新为最近的支撑位S1
        # tp_condition = (dataframe['close'] <= dataframe['support_1_4h'])
        tp_condition = (
            (dataframe['low'] <= dataframe['support_1_4h']) & 
            (dataframe['low'] <= dataframe['resistance_1_4h'])
        )
        dataframe.loc[tp_condition, 'exit_short'] = 1
        dataframe.loc[tp_condition, 'exit_tag'] = 'short_tp'

        # 2. 止损离场 (Stop Loss) - V5.7 增加缓冲以减少噪音
        # V5.12 - Confirmed to use 1h cycle peak, consistent with entry filter
        stoploss_buffer = 1.005  # 增加0.5%的缓冲带
        sl_condition = qtpylib.crossed_above(
            dataframe['close'], dataframe['cycle_peak_value_1h'] * stoploss_buffer
        )
        dataframe.loc[sl_condition, 'exit_short'] = 1
        dataframe.loc[sl_condition, 'exit_tag'] = 'short_sl'

        # 3. 反转信号离场 (Reversal Signal)
        reversal_condition = (dataframe['enter_long'] == 1)
        dataframe.loc[reversal_condition, 'exit_short'] = 1
        dataframe.loc[reversal_condition, 'exit_tag'] = 'short_reversal'

        # 详细调试信息
        total_exit_short_signals = dataframe['exit_short'].sum()
        if total_exit_short_signals > 0:
            pair_name = metadata.get('pair', '未知')
            final_exit_short_df = dataframe[dataframe['exit_short'] == 1]
            tp_count = (final_exit_short_df['exit_tag'] == 'short_tp').sum()
            sl_count = (final_exit_short_df['exit_tag'] == 'short_sl').sum()
            reversal_count = (final_exit_short_df['exit_tag'] == 'short_reversal').sum()
            
            logger.info(
                f"EXIT_SHORT {pair_name} - 总信号:{total_exit_short_signals} ["
                f"止盈:{tp_count}, 止损:{sl_count}, "
                f"反转:{reversal_count}]"
            )

        return dataframe

    # ===========================================
    # 3. 波段趋势策略核心算法 (Wave Strategy Core Algorithms)
    # ===========================================
    
    def calculate_statistical_indicators(self, dataframe: DataFrame) -> DataFrame:
        """
        计算统计指标用于闪崩检测 - 改进滚动窗口版本 V3.1 (Hyperparameter-driven)
        
        :param dataframe: 输入的DataFrame
        :return: 添加了统计指标的DataFrame
        """
        # --- 0. Ensure ATR is calculated for dynamic thresholds ---
        if 'atr' not in dataframe.columns:
            dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)

        # --- 优化 V3.0 ---
        # 1. 定义长短窗口
        long_window = self.window_size.value
        short_window = min(50, long_window // 3)

        # 2. 计算基础回报率和波动率
        dataframe['price_change'] = dataframe['close'].pct_change()
        dataframe['returns_std_long'] = dataframe['price_change'].rolling(window=long_window).std()
        dataframe['returns_std_short'] = dataframe['price_change'].rolling(window=short_window).std()
        dataframe['returns_mean_long'] = dataframe['price_change'].rolling(window=long_window).mean()

        # 3. 【优化核心1: 稳健的波动率】 - 解决波动率污染/低波动率陷阱
        baseline_std = dataframe['returns_std_long'].median()
        min_std = baseline_std * self.vol_clip_min_multiplier.value
        max_std = baseline_std * self.vol_clip_max_multiplier.value
        dataframe['returns_std_long_robust'] = dataframe['returns_std_long'].clip(min_std, max_std)
        dataframe['returns_std_short_robust'] = dataframe['returns_std_short'].clip(min_std, max_std)

        # 使用前一期的统计数据
        dataframe['returns_std_long_robust_prev'] = dataframe['returns_std_long_robust'].shift(1)
        dataframe['returns_std_short_robust_prev'] = dataframe['returns_std_short_robust'].shift(1)
        dataframe['returns_mean_long_prev'] = dataframe['returns_mean_long'].shift(1)

        # 4. 【优化核心2: 去趋势化的Z-Score】- 解决"温水煮青蛙"陷阱-不再减去移动平均值，而是假设在正常市场中平均回报接近于0。
        # 这使得Z-Score衡量的是当前下跌相对于其"正常"波动的剧烈程度，而不是相对于"近期也在跌"的趋势。
        drop_severity_long = dataframe['price_change'] / dataframe['returns_std_long_robust_prev']
        drop_severity_short = dataframe['price_change'] / dataframe['returns_std_short_robust_prev']

        # 5. Z-Score到强度的映射 (使用合并后的参数)
        zlong_base = self.zscore_base.value
        zshort_base = zlong_base + self.zscore_short_offset.value
        zstep = self.zscore_step.value

        conditions_long = [
            drop_severity_long < zlong_base - (2 * zstep),  # Most severe condition first
            drop_severity_long < zlong_base - zstep,
            drop_severity_long < zlong_base,
        ]
        # Note: Choices are kept static as they represent qualitative levels
        choices_long = [0.9, 0.75, 0.6]
        flash_long = np.select(conditions_long, choices_long, default=0.0)
        
        conditions_short = [
            drop_severity_short < zshort_base - (2 * zstep), # Most severe condition first
            drop_severity_short < zshort_base - zstep,
            drop_severity_short < zshort_base,
        ]
        choices_short = [0.8, 0.65, 0.5]
        flash_short = np.select(conditions_short, choices_short, default=0.0)
        
        # 6. 【优化核心3: 信号加权与趋势过滤】
        long_weight = self.flash_long_weight.value
        dataframe['flash_crash_strength'] = (flash_long * long_weight) + (flash_short * (1 - long_weight))

        # 【下跌趋势过滤器】: 如果长期平均回报显著为负 (例如，低于0减去一个标准差)，
        # 说明市场处于明确的下跌趋势中，此时的"闪崩"很可能只是半山腰的加速，而不是底部。
        # 我们在这种情况下抑制信号。
        downtrend_threshold = -dataframe['returns_std_long_robust_prev'] * self.downtrend_std_multiplier.value
        is_in_downtrend = dataframe['returns_mean_long_prev'] < downtrend_threshold
        dataframe.loc[is_in_downtrend, 'flash_crash_strength'] = 0.0

        # --- 清理与收尾 ---
        dataframe['flash_crash_strength'] = dataframe['flash_crash_strength'].fillna(0.0)
        
        # 计算交易量比率 (Volume Ratio)
        dataframe['volume_mean_10'] = dataframe['volume'].rolling(window=10).mean()
        dataframe['volume_ratio'] = dataframe['volume'] / dataframe['volume_mean_10']
        dataframe['volume_ratio'] = dataframe['volume_ratio'].fillna(1.0)

        # --- 新增：智能成交量分析 V3.1 (Hyperparameter-driven) ---
        price_change_abs = dataframe['price_change']
        volume_change = dataframe['volume'].pct_change()
        
        # Dynamic threshold based on ATR
        price_drop_threshold_buy = (dataframe['atr'] / dataframe['close']) * self.pressure_price_atr_multiplier.value
        price_drop_threshold_exhaust = (dataframe['atr'] / dataframe['close']) * self.exhaustion_price_atr_multiplier.value

        # 2. 买入压力指标
        buying_pressure = (
            (price_change_abs < -price_drop_threshold_buy) &
            (volume_change > self.pressure_vol_change_threshold.value)
        ).astype(int)
        
        # 3. 抛售枯竭指标
        selling_exhaustion = (
            (price_change_abs < -price_drop_threshold_exhaust) &
            (volume_change < self.exhaustion_vol_change_threshold.value)
        ).astype(int)
        
        # 4. 成交量趋势分析
        volume_trend_3 = (
            dataframe['volume'].rolling(3).mean() / 
            dataframe['volume'].rolling(6).mean()
        ).fillna(1.0)
        
        bottom_volume_signal = np.maximum(buying_pressure, selling_exhaustion)
        volume_trending_up = (volume_trend_3 > self.vol_trend_threshold.value).astype(int)
        
        # 6. 组合成交量确认信号 (使用"基准+步长"参数)
        high_quality_volume = (
            (dataframe['volume_ratio'] > self.vol_ratio_base.value + self.vol_ratio_step.value) &
            (bottom_volume_signal > 0) &
            (volume_trending_up > 0)
        )
        
        medium_quality_volume = (
            (dataframe['volume_ratio'] > self.vol_ratio_base.value) &
            ((bottom_volume_signal > 0) | (volume_trending_up > 0))
        )
        
        basic_quality_volume = (
            (dataframe['volume_ratio'] > self.vol_ratio_base.value - self.vol_ratio_step.value)
        )
        
        dataframe['smart_volume_confirmation'] = (
            high_quality_volume |
            medium_quality_volume |
            basic_quality_volume
        ).astype(int)
        
        # === 计算Flash Rally强度（在清理临时变量前完成）===
        # 复用现有Z-Score参数，但取正值检测上涨
        zlong_base = abs(self.zscore_base.value)  # 将-3.02转为3.02
        zshort_base = zlong_base + self.zscore_short_offset.value  # 3.02 + 0.55 = 3.57
        zstep = self.zscore_step.value  # 0.48
        
        # 计算上涨的Z-Score强度（检测异常上涨）
        rally_severity_long = dataframe['price_change'] / dataframe['returns_std_long_robust_prev']
        rally_severity_short = dataframe['price_change'] / dataframe['returns_std_short_robust_prev']
        
        # 长周期上涨强度分级
        conditions_long = [
            rally_severity_long > zlong_base + (2 * zstep),  # 最强上涨: >3.98
            rally_severity_long > zlong_base + zstep,        # 强上涨: >3.50
            rally_severity_long > zlong_base,                # 中等上涨: >3.02
        ]
        choices_long = [0.9, 0.75, 0.6]
        rally_long = np.select(conditions_long, choices_long, default=0.0)
        
        # 短周期上涨强度分级
        conditions_short = [
            rally_severity_short > zshort_base + (2 * zstep),  # 最强上涨: >4.53
            rally_severity_short > zshort_base + zstep,        # 强上涨: >4.05
            rally_severity_short > zshort_base,                # 中等上涨: >3.57
        ]
        choices_short = [0.8, 0.65, 0.5]
        rally_short = np.select(conditions_short, choices_short, default=0.0)
        
        # 组合Flash Rally强度（复用现有权重）
        rally_weight = self.flash_long_weight.value  # 0.68
        dataframe['flash_rally_strength'] = (rally_long * rally_weight) + (rally_short * (1 - rally_weight))
        dataframe['flash_rally_strength'] = dataframe['flash_rally_strength'].fillna(0.0)
        
        # 清理临时列
        temp_cols = [
            'returns_std_long', 'returns_std_short', 'returns_mean_long',
            'returns_std_long_robust', 'returns_std_short_robust',
            'returns_std_long_robust_prev', 'returns_std_short_robust_prev', 'returns_mean_long_prev',
            'volume_mean_10', 'price_change'
        ]
        dataframe.drop(columns=temp_cols, inplace=True, errors='ignore')
        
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
                max_sideways_duration = 15  # 固定横盘持续期：15个1h周期 = 15小时
                if duration > max_sideways_duration:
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
    


    # ===========================================
    # 可选方法 (Optional Methods)
    # ===========================================

    def informative_pairs(self):
        """
        定义额外的信息对/时间间隔组合，用于从交易所缓存数据
        这些对/时间间隔组合不可交易，除非它们也是白名单的一部分
        :return: 格式为 (pair, interval) 的元组列表
        """
        pairs = self.dp.current_whitelist()
        informative_pairs = []
        for pair in pairs:
            informative_pairs.append((pair, '1h'))
            informative_pairs.append((pair, '4h'))
        return informative_pairs

    def plot_config(self):
        """
        V5.8 - Plotting configuration for Advanced S/R levels
        """
        return {
            "main_plot": {
                # Existing plots can be here
            },
            "subplots": {
                "S/R Levels": {
                    "support_1_4h": {"color": "green", "type": "line"},
                    "support_2_4h": {"color": "green", "type": "line", "linestyle": "dashed"},
                    "resistance_1_4h": {"color": "red", "type": "line"},
                    "resistance_2_4h": {"color": "red", "type": "line", "linestyle": "dashed"},
                }
            }
        }

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, side: str,
                 **kwargs) -> float:
        """
        V5.7 - 自定义杠杆
        :return: 返回预设的杠杆值
        """
        return self.leverage_default.value


    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                   current_rate: float, current_profit: float, **kwargs) -> str | bool | None:
        """
        V5.13 - Conservative Take Profit for Direct Shorts
        
        Exits direct short trades with a smaller, fixed profit target to protect gains,
        as these are considered higher-risk entries.
        """
        # --- V5.20: Custom exit for breakdown entries ---
        if trade.is_short and trade.enter_tag in ['res_1h_breakdown_short', 'res_4h_breakdown_short']:
            trade_duration = (current_time - trade.open_date_utc).total_seconds() / 60
            if trade_duration > 10 and current_profit > 0.03:
                return f"breakdown_tp_time_profit_{current_profit:.1%}"
        
        # --- V5.13: Conservative Take Profit for Direct Shorts ---
        conservative_profit_target = 0.05

        if trade.is_short and trade.enter_tag in ['flash_top_short', 'mandatory_top_short','gradual_top_short']:
            if current_profit > conservative_profit_target:
                return f"short_tp_conservative_{current_profit:.1%}"
        
        return None

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                       current_rate: float, current_profit: float, **kwargs) -> float:
        """
        V3.9 简化版动态止损
        V5.20 - Added custom stoploss for breakdown entries
        
        设计理念：
        1. 基础止损位由入场时的ATR决定，反映当时的市场波动性。
        2. 随着持仓时间增加，止损距离逐渐收紧，保护已有利润或减少亏损。
        3. 逻辑简单、清晰，易于理解和调整。
        """
        # --- V5.20: Custom stoploss for breakdown entries ---
        if trade.is_short and trade.enter_tag in ['res_1h_breakdown_short', 'res_4h_breakdown_short']:
            return -0.15

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return self.stoploss
        
        try:
            # 1. 获取入场蜡烛信息
            trade_date = trade.open_date_utc
            entry_candle = dataframe.loc[dataframe['date'] < trade_date].iloc[-1]
            
            # 检查ATR值是否存在且有效
            if 'atr' not in entry_candle or pd.isna(entry_candle['atr']) or entry_candle['atr'] == 0:
                return self.stoploss

            # 2. 计算基础ATR止损
            atr_multiplier = self.stoploss_atr_multiplier.value
            stoploss_price = entry_candle['low'] - (entry_candle['atr'] * atr_multiplier)
            
            # 3. 基于持仓时间收紧止损
            trade_duration_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
            time_threshold = self.stoploss_time_threshold_hours.value

            if trade_duration_hours > time_threshold:
                # 超过阈值时间后，将止损位移动到入场价 - 0.5 * ATR
                # 这是一个比较保守的保护性止损
                adjusted_stop_price = trade.open_rate - (entry_candle['atr'] * 0.5)
                
                # 取两者中较高的一个（更严格的止损）
                stoploss_price = max(stoploss_price, adjusted_stop_price)

            # 4. 将止损价格转换为相对值
            if current_rate > stoploss_price:
                stoploss_pct = (stoploss_price / current_rate) - 1
            else:
                # 安全回退
                stoploss_pct = self.stoploss

            # 5. 返回最终止损值，确保不宽于初始设定
            return max(self.stoploss, stoploss_pct)

        except Exception as e:
            logger.warning(f"CUSTOM_STOPLOSS {pair} - 计算失败: {e}, 使用默认止损")
            return self.stoploss

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                           time_in_force: str, current_time: datetime, entry_tag: Optional[str],
                          side: str, **kwargs) -> bool:
        """
        确认交易入场 - 简化版
        """
        try:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe is not None and len(dataframe) > 0:
                return True
            else:
                logger.warning(f"TRADE REJECTED - No dataframe for {pair}")
                return False
        except Exception as e:
            logger.error(f"TRADE REJECTED - Error for {pair}: {e}")
            return False


    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                             current_rate: float, current_profit: float,
                             min_stake: Optional[float], max_stake: float,
                             current_entry_rate: float, current_exit_rate: float,
                             current_entry_profit: float, current_exit_profit: float,
                             **kwargs) -> Optional[float]:
        """
        V3.10 智能DCA策略
        
        当价格下跌且再次出现买入信号时进行追加买入，降低平均成本
        """
        # 防止过于频繁的调整（至少间隔1小时）
        if (current_time - trade.open_date_utc).total_seconds() < 3600:
            return None
        
        # 新增: 获取DataFrame以检查当前的买入信号
        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if dataframe.empty:
            return None
        
        # 检查当前K线是否有买入信号
        has_entry_signal = dataframe['enter_long'].iloc[-1] == 1

        # 智能DCA逻辑：当满足亏损条件，并且再次出现买入信号时，才进行补仓
        if current_profit < -0.1 and has_entry_signal:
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

    def confirm_top_structure(self, dataframe: DataFrame, signal_iloc: int, res_level: float, lookback: int) -> bool:
        """
        V5.22 - 在响应跌破做空信号前，确认顶部结构的有效性。
        - 检查在回看周期内，是否存在至少2根K线的收盘价高于阻力位。
        - 检查从回看期内的最高点到当前K线的斜率是否为负。
        - 确保当前K线不是回看期内的最高点。
        """
        if signal_iloc < lookback:
            return False

        # 回看窗口(用于检查结构): 不包括当前K线，只看历史结构
        lookback_slice_for_structure = dataframe.iloc[signal_iloc - lookback : signal_iloc]

        # 1. 确认结构有效性 (had_two_closes_above)
        closes_above_res = lookback_slice_for_structure[lookback_slice_for_structure['close'] > res_level]
        if len(closes_above_res) < 2:
            return False

        # 回看窗口(用于寻找最高点): 包括当前K线
        lookback_slice_for_peak = dataframe.iloc[signal_iloc - lookback : signal_iloc + 1]

        # 2. 在回看期内找到最高价
        highest_candle_absolute_index = lookback_slice_for_peak['close'].idxmax()
        highest_candle_row = dataframe.loc[highest_candle_absolute_index]
        
        # 3. 保护性检查 (is_not_highest_candle)
        if highest_candle_row.name == dataframe.iloc[signal_iloc].name:
            return False

        # 4. 确认短期下跌趋势 (slope_is_down)
        current_candle_row = dataframe.iloc[signal_iloc]

        highest_candle_mid_price = (highest_candle_row['open'] + highest_candle_row['close']) / 2
        current_candle_mid_price = (current_candle_row['open'] + current_candle_row['close']) / 2
        
        if current_candle_mid_price >= highest_candle_mid_price:
            return False

        return True

    def apply_realtime_supplement(self, dataframe, start_idx, existing_cycles):
        """
        实时补充机制 - 极简版
        当严格周期检测滞后时，用最新的高低点数据补充
        """
        if start_idx >= len(dataframe):
            return
        
        # 获取最新的滚动窗口高低点
        window = self.realtime_supplement_window.value
        
        for idx in range(start_idx, len(dataframe)):
            lookback_start = max(0, idx - window + 1)
            
            # 计算滚动窗口内的最高最低价
            rolling_high = dataframe.iloc[lookback_start:idx+1]['high'].max()
            rolling_low = dataframe.iloc[lookback_start:idx+1]['low'].min()
            
            # 获取最近确认周期的值作为基准
            if existing_cycles:
                last_cycle = existing_cycles[-1]
                confirmed_peak = last_cycle['peak_value']
                confirmed_trough = last_cycle['trough_value']
                
                # 智能融合：如果新的高低点显著突破确认值，则使用新值
                confidence = self.supplement_confidence_threshold.value
                
                # 高点决策：如果滚动高点显著高于确认高点，使用滚动高点
                if rolling_high > confirmed_peak * (1 + (1 - confidence) * 0.1):
                    final_peak = rolling_high
                else:
                    final_peak = confirmed_peak * confidence + rolling_high * (1 - confidence)
                
                # 低点决策：如果滚动低点显著低于确认低点，使用滚动低点
                if rolling_low < confirmed_trough * (1 - (1 - confidence) * 0.1):
                    final_trough = rolling_low
                else:
                    final_trough = confirmed_trough * confidence + rolling_low * (1 - confidence)
            else:
                # 没有确认周期时，直接使用滚动值
                final_peak = rolling_high
                final_trough = rolling_low
            
            # 应用补充值
            dataframe.iloc[idx, dataframe.columns.get_loc('cycle_peak_value')] = final_peak
            dataframe.iloc[idx, dataframe.columns.get_loc('cycle_trough_value')] = final_trough

