# --- Do not remove these libs ---
from freqtrade.strategy import IStrategy
from pandas import DataFrame
import talib.abstract as ta
import logging
from freqtrade.configuration import Configuration
import requests
import numpy as np
from freqtrade.persistence import Trade
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# 这是一个7x24小时的盯盘助理策略
# 功能:
# 1. 监控单根K线内的价格涨幅和成交量激增，并在满足条件时发送Telegram通知。
# 2. 可以在不实际下单的情况下发送信号。
# 3. 提供定期市场报告。
# 4. 可配置是否在回测中发送真实Telegram通知。
class TgSignalStrategy(IStrategy):
    """
    TOS_Enterprise: 窄幅盘整突破策略 (Narrow Range Breakout Strategy)

    **策略理念:**
    本策略旨在捕捉加密货币市场中常见的“横有多长，竖有多高”的行情。
    它假设在一段长时间的、波动率极低的窄幅盘整（能量积蓄）之后，一旦出现带量的向上突破，
    后续往往会跟随意一波强劲的惯性上涨。策略的核心就是精确识别这种“从压缩到释放”的临界点。

    **功能:**
    1.  **信号监控:** 7x24小时监控所有交易对，寻找符合“窄幅盘整突破”形态的机会。
    2.  **Telegram通知:** 一旦发现信号，立即发送详细的Telegram通知，即使在不开启实际交易的情况下。
    3.  **自动交易:** 可配置开启或关闭实际的买卖下单功能。
    4.  **快进快出:** 采用动态的利润锁定退出机制，旨在捕捉短期暴涨的利润。

    **买入逻辑 (四重验证):**
    必须同时满足以下所有条件，才会触发买入信号：
    1.  **前提: 窄幅盘整**
        - 在过去 `buy_lookback_period` (默认100根) K线内，
        - 市场最高收盘价相对最低收盘价的涨幅，必须小于 `buy_max_range_pct` (默认10%)。
        - 这确保了突破前市场处于极度压缩的“发射台”状态。
    2.  **信号: 放量阳线**
        - 当前K线必须是上涨的 (收盘价 > 开盘价)。
        - 当前K线的成交量必须显著大于近期均量 (默认 > 3倍)。
    3.  **确认: 向上突破**
        - 当前收盘价必须高于整个盘整期间的最高收盘价。
        - 这确认了价格已经成功“点火”，脱离了“发射台”。

    **卖出逻辑:**
    - (可选) **动态利润锁定**: 当 `use_exit_signal` 为True时启用。
        - 一旦当前价格相比过去 `exit_profit_lookback` (默认20根) K线的最低点，
          涨幅超过了 `exit_profit_threshold` (默认40%)，就立即止盈卖出。
        - 目的是在价格短期内大幅拉升后，及时锁定利润。
    - **常规离场**: 依赖于框架的 `minimal_roi` (投资回报率) 和 `trailing_stop` (移动止损) 配置。
    """
    # --- 策略元数据 ---
    timeframe = '5m'

    # --- 策略配置 ---
    use_exit_signal = False
    stoploss = -0.99
    minimal_roi = {
        "0": 0.5,
        "29":0.2,
        "60":0.1,
        "1440": 0.05
        }
    trailing_stop = True
    trailing_only_offset_is_reached = True     # 只在达到盈利阈值后启动
    trailing_stop_positive = 0.02             # 盈利时保持2%的止损距离
    trailing_stop_positive_offset = 0.05       # 盈利5%后启动移动止损

    process_only_new_candles = True
    startup_candle_count: int = 300 # 只需要前一根K线的数据

    # --- “窄幅盘整突破”策略 ---
    # 1. 盘整期定义
    buy_lookback_period = 120 # 回看N根K线
    buy_max_range_pct = 0.20  # 在此期间，最高收盘价/最低收盘价的涨幅不能超过12%
    #   - (新增) 布林带相关
    buy_bb_window = 20
    buy_bb_stddev = 2.0
    buy_bb_width_min_factor = 1.1 # 当前BBW必须 < (周期内最小BBW * N)

    # 2. 突破确认
    #   - 成交量必须超过N周期平均成交量 和 上一根K线成交量 的倍数
    buy_volume_lookback = 20
    buy_volume_factor = 1.8
    #   - (新增) 单根K线实体涨幅不能超过此阈值，防止一步到位
    buy_max_candle_body_pct = 0.25 # 涨幅>15% 不考虑
    #   - (新增) 突破时成交额必须大于此阈值 (USD)
    buy_min_volume_usd = 300
    #   - (新增) 检查N根K线的持续成交额
    buy_sustained_volume_period = 6
    #   - (新增) 当前成交量必须是上一根K线的N倍
    buy_prev_volume_factor = 2.0
    #   - (新增) 突破因子，收盘价 > 前期最高价 * N
    buy_breakout_factor = 0.99
    #   - (新增) 使用 high 价进行突破判断
    buy_use_high_for_breakout = True
    #   - (新增) 突破K线强度 (收盘价在K线实体中的位置 > N)
    buy_breakout_candle_strength = 0.3

    # --- (新增) 开关 ---
    buy_enable_candle_strength_check = True

    # --- A: ATR Channel Filter (宏观位置) ---
    buy_enable_atr_filter = True
    buy_atr_ema_period = 50
    buy_atr_period = 14
    buy_atr_multiplier = 3.5 # ATR倍数，越高越宽松

    # --- B: Upper Wick Filter (K线形态) ---
    buy_enable_wick_filter = True
    buy_max_upper_wick_pct = 0.40 # 上影线不能超过K线总长度的45%

    # --- (新增) D: Body Ratio Filter (K线实体占比) ---
    buy_enable_body_ratio_filter = True
    buy_min_body_ratio = 0.35 # K线实体至少占K线总长度的25%

    # --- C: Next Candle Confirmation (时机确认) ---
    buy_enable_next_candle_confirmation = False
    # -- (新增) 为确认K线设置专属的宽松标准 --
    buy_confirmation_max_upper_wick_pct = 0.60 # 确认K线的上影线标准

    # 3. Cooldown
    buy_cooldown_period = 8  # N根K线内不能有信号

    # --- 退出策略 ---
    exit_profit_lookback = 20
    exit_profit_threshold = 0.35

    # --- (新增) 可视化调试面板 ---
    plot_config = {
        'main_plot': {
            'atr_upper_band': {'color': 'orange'},
        },
        'subplots': {
            "Debug Panel": {
                'debug_is_in_range': {'color': 'blue'},
                'debug_is_breakout': {'color': 'green'},
                'debug_volume_ok': {'color': 'cyan'},
                'debug_candle_props_ok': {'color': 'magenta'},
                'debug_filters_ok': {'color': 'yellow'},
                'raw_buy_signal': {'color': 'red', 'type': 'bar'},
            }
        }
    }


    trade_signals_enabled = True # 如果为True,将实际生成买卖信号,否则只发送通知

    # 通知控制
    _last_notification_time = {}  # 记录上次通知时间
    _notification_interval = 3600*5  # 通知间隔(秒), 1小时

    # 通知配置 - 可根据需要调整
    NOTIFY_ON_SURGE = True        # 价格和成交量激增时通知
    NOTIFY_REGULAR_REPORT = True  # 定期报告
    SEND_TELEGRAM_IN_BACKTEST = False    # 回测时也发送真实Telegram通知

    def __init__(self, config: dict):
        super().__init__(config)
        self.telegram_config = config.get('telegram', {})

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # --- “窄幅盘整突破”指标 ---
        # 1. 计算盘整期指标
        #   - 方法A: 基于价格范围
        rolling_close = dataframe['close'].shift(1).rolling(window=self.buy_lookback_period)
        rolling_max = rolling_close.max()
        rolling_min = rolling_close.min()
        dataframe['range_pct'] = (rolling_max - rolling_min) / rolling_min
        dataframe['rolling_max'] = rolling_max # 用于后续判断


        # 2. 计算突破确认指标
        dataframe['volume_mean'] = dataframe['volume'].rolling(window=self.buy_volume_lookback).mean()
        dataframe['is_green_candle'] = dataframe['close'] > dataframe['open']
        dataframe['candle_body_pct'] = (dataframe['close'] - dataframe['open']) / dataframe['open']
        dataframe['volume_usd'] = dataframe['volume'] * dataframe['close']
        # 检查过去N根K线的最低成交额是否都大于阈值 (如果最低的都>，说明所有都>)
        dataframe['is_volume_sustained'] = dataframe['volume_usd'].rolling(
            window=self.buy_sustained_volume_period
        ).min() > self.buy_min_volume_usd
        # (新增) 突破K线强度
        dataframe['breakout_candle_strong'] = ((dataframe['close'] - dataframe['low']) / (dataframe['high'] - dataframe['low'] + 1e-9)) > self.buy_breakout_candle_strength

        # --- 新增风控指标 ---
        # A: ATR通道，判断是否过热
        if self.buy_enable_atr_filter:
            dataframe['ema_long'] = ta.EMA(dataframe, timeperiod=self.buy_atr_ema_period)
            dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.buy_atr_period)
            dataframe['atr_upper_band'] = dataframe['ema_long'] + (dataframe['atr'] * self.buy_atr_multiplier)
            dataframe['is_not_overheated_atr'] = dataframe['high'] < dataframe['atr_upper_band']

        # B: 上影线，判断抛压
        if self.buy_enable_wick_filter:
            candle_range = dataframe['high'] - dataframe['low']
            upper_wick = dataframe['high'] - dataframe['close']
            dataframe['upper_wick_pct'] = upper_wick / (candle_range + 1e-9)
            dataframe['has_acceptable_wick'] = dataframe['upper_wick_pct'] < self.buy_max_upper_wick_pct
            # --- (新增) 为确认K线准备专属指标 ---
            if self.buy_enable_next_candle_confirmation:
                dataframe['has_acceptable_wick_for_confirmation'] = dataframe['upper_wick_pct'] < self.buy_confirmation_max_upper_wick_pct

        # D: K线实体占比，判断犹豫K线
        if self.buy_enable_body_ratio_filter:
            candle_range = dataframe['high'] - dataframe['low']
            body_size = abs(dataframe['close'] - dataframe['open'])
            dataframe['body_ratio'] = body_size / (candle_range + 1e-9)
            dataframe['has_strong_body'] = dataframe['body_ratio'] > self.buy_min_body_ratio


        # --- (新增) 调试绘图部分 ---
        # 为了绘图,我们将每个条件都转换为0/1的整数
        dataframe['debug_is_in_range'] = (dataframe['range_pct'] < self.buy_max_range_pct).astype(int)
        breakout_price = dataframe['high'] if self.buy_use_high_for_breakout else dataframe['close']
        dataframe['debug_is_breakout'] = (breakout_price > dataframe['rolling_max'] * self.buy_breakout_factor).astype(int)
        dataframe['debug_volume_ok'] = (
            (dataframe['volume'] > dataframe['volume_mean'] * self.buy_volume_factor) &
            (dataframe['volume'] > dataframe['volume'].shift(1) * self.buy_volume_factor) &
            (dataframe['is_volume_sustained'])
        ).astype(int)
        dataframe['debug_candle_props_ok'] = (
            (dataframe['is_green_candle']) &
            (dataframe['breakout_candle_strong'] if self.buy_enable_candle_strength_check else True) &
            (dataframe['candle_body_pct'] < self.buy_max_candle_body_pct)
        ).astype(int)
        dataframe['debug_filters_ok'] = (
            (dataframe['is_not_overheated_atr'] if self.buy_enable_atr_filter else True) &
            (dataframe['has_acceptable_wick'] if self.buy_enable_wick_filter else True) &
            (dataframe['has_strong_body'] if self.buy_enable_body_ratio_filter else True)
        ).astype(int)


        # --- (新增) RSI 指标 ---
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)


        # 3. 计算退出指标
        exit_rolling_low = dataframe['low'].rolling(window=self.exit_profit_lookback).min()
        dataframe['gain_from_low'] = (dataframe['close'] - exit_rolling_low) / exit_rolling_low

        # --- 冷却机制 CoolDown ---
        # 1. 根据所有条件定义原始买入信号
        conditions = (
            dataframe['debug_is_in_range'] &
            dataframe['debug_is_breakout'] &
            dataframe['debug_volume_ok'] &
            dataframe['debug_candle_props_ok'] &
            dataframe['debug_filters_ok']
        )
        dataframe['raw_buy_signal'] = conditions.astype(int)

        # 2. 检查过去N根K线内是否有信号 (不含当前K线)
        dataframe['cooldown_active'] = dataframe['raw_buy_signal'].shift(1).rolling(
            window=self.buy_cooldown_period, min_periods=1
        ).sum().gt(0)

        # 3. 移除临时列
        # dataframe.drop('raw_buy_signal', axis=1, inplace=True)

        # 智能通知系统 - 不需要下单也能通知
        self._send_smart_notification(metadata['pair'], dataframe)

        return dataframe

    def _send_smart_notification(self, pair: str, dataframe: DataFrame):
        """智能通知系统 - 可以在不下单的情况下发送通知"""
        if dataframe.empty or len(dataframe) < 101:
            return

        current_row = dataframe.iloc[-1]

        # --- 获取所需指标 ---
        range_pct = current_row.get('range_pct', np.nan)
        is_green_candle = current_row.get('is_green_candle', False)
        volume_mean = current_row.get('volume_mean', np.nan)
        current_volume = current_row.get('volume', 0)
        rolling_max = current_row.get('rolling_max', np.nan)
        
        is_backtesting = self.dp.runmode.value == 'backtest'
        
        if not hasattr(self, 'dp'):
            return

        import time
        current_time = time.time()
        
        open_trades_count = 0
        max_trades = self.config.get('max_open_trades', 3)
        if not is_backtesting:
            open_trades_count = len(Trade.get_open_trades())
        
        trades_full = open_trades_count >= max_trades
        
        # 检查是否需要发送通知
        should_notify = False
        notification_type = ""
        priority_level = 0
        message_details = {}

        # --- “窄幅盘整突破”信号判断 ---
        if self.NOTIFY_ON_SURGE and not np.isnan(volume_mean) and volume_mean > 0:
            
            # 1. 检查前提
            is_in_range = range_pct < self.buy_max_range_pct
            
            # 2. 检查信号和确认
            is_volume_spike = (current_row['volume'] / volume_mean) > self.buy_volume_factor
            prev_volume = dataframe.iloc[-2]['volume']
            is_prev_volume_spike = current_row['volume'] > prev_volume * self.buy_volume_factor

            breakout_price = current_row['high'] if self.buy_use_high_for_breakout else current_row['close']
            is_breakout = breakout_price > rolling_max * self.buy_breakout_factor
            
            # (新增) 检查风控
            candle_body_pct = current_row.get('candle_body_pct', np.inf)
            is_not_one_candle_wonder = candle_body_pct < self.buy_max_candle_body_pct
            is_volume_sustained = current_row.get('is_volume_sustained', False)
            breakout_candle_strong = current_row.get('breakout_candle_strong', False)
            cooldown_active = current_row.get('cooldown_active', True) # 安全起见，默认冷却

            # -- 应用新增风控 --
            is_not_overheated_atr = current_row.get('is_not_overheated_atr', False)
            has_acceptable_wick = current_row.get('has_acceptable_wick', False)
            has_strong_body = current_row.get('has_strong_body', False)

            if ((is_in_range) and
                (is_green_candle) and
                (is_volume_spike and is_prev_volume_spike and is_breakout) and
                (is_not_one_candle_wonder and is_volume_sustained) and
                (breakout_candle_strong if self.buy_enable_candle_strength_check else True) and
                (is_not_overheated_atr if self.buy_enable_atr_filter else True) and
                (has_acceptable_wick if self.buy_enable_wick_filter else True) and
                (has_strong_body if self.buy_enable_body_ratio_filter else True) and
                (not cooldown_active)):
                should_notify = True
                notification_type = "🚀 窄幅盘整突破"
                priority_level = 2
                message_details = {
                    "盘整幅度": f"{range_pct:.2%}",
                    "成交量放大": f"{(current_row['volume'] / volume_mean):.1f}倍",
                    "K线涨幅": f"{candle_body_pct:.2%}",
                }

        # 条件: 定期报告
        if not should_notify and 'BTC' in pair and self.NOTIFY_REGULAR_REPORT:
            last_time = self._last_notification_time.get(f"{pair}_report", 0)
            if current_time - last_time > self._notification_interval:
                should_notify = True
                notification_type = "📊 定期监控报告"
                priority_level = 0
                self._last_notification_time[f"{pair}_report"] = current_time
        
        if should_notify:
            interval = 180 if priority_level >= 2 else 3600  # 紧急信号3分钟内不重复，常规报告1小时
            last_time = self._last_notification_time.get(f"{pair}_{notification_type}", 0)
            
            if current_time - last_time > interval:
                try:
                    message = f"**{notification_type}**\n\n"
                    message += f"**币种:** `{pair}`\n"
                    
                    if "突破" in notification_type:
                        for key, value in message_details.items():
                            message += f"**{key}:** `{value}`\n"
                    else: # 定期报告
                        message += f"**当前价格:** `{current_row['close']}`\n"
                    
                    message += f"**时间框架:** `{self.timeframe}`\n"
                    message += f"**时间:** `{current_row['date']}`\n"

                    if not is_backtesting:
                        message += f"**当前持仓:** `{open_trades_count}/{max_trades}`\n"
                        if trades_full:
                            message += "⚠️ **注意:** 仓位已满，无法开新仓。\n"
                    
                    if "突破" in notification_type:
                        if not is_backtesting and trades_full:
                            message += "**建议:** `考虑平掉部分盈利仓位以抓住机会。`"
                        else:
                            message += "**建议:** `🚀 强烈关注，潜在入场机会！`"

                    # 根据模式发送消息
                    if is_backtesting and self.SEND_TELEGRAM_IN_BACKTEST:
                        backtest_message = f"**[回测模式]**\n{message}"
                        self._send_telegram_message(backtest_message)
                        logger.info(f"[BACKTEST] Telegram通知已发送: {notification_type}")
                    elif is_backtesting:
                        logger.info(f"\n--- [BACKTEST 模拟通知] ---\n{message}\n--------------------------")
                    else:
                        # 实时模式：发送到Telegram
                        self.dp.send_msg(message)

                    self._last_notification_time[f"{pair}_{notification_type}"] = current_time
                    logger.debug(f"{notification_type} 已{'模拟' if is_backtesting else ''}发送给 {pair} (优先级: {priority_level})")

                except Exception as e:
                    logger.error(f"发送通知失败: {e}")

    def _send_telegram_message(self, message: str):
        """直接发送Telegram消息的方法 - 用于回测时发送真实通知"""
        if not self.telegram_config or not self.telegram_config.get('enabled'):
            logger.warning("Telegram配置未启用，无法在回测中发送消息。")
            return

        token = self.telegram_config.get('token')
        chat_id = self.telegram_config.get('chat_id')

        if not token or not chat_id:
            logger.warning("Telegram token或chat_id未配置。")
            return

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "Markdown"
        }

        try:
            response = requests.post(url, data=data, timeout=10)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            logger.error(f"Telegram API错误: {e}")


    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs)-> str | bool | None:
        """
        自定义止损逻辑：
        - 如果持仓超过24小时
        - 并且亏损在5%以内
        - 则止损退出，释放资金
        """
        # 检查持仓时间是否超过24小时
        if (current_time - trade.open_date_utc) > timedelta(hours=24):
            # 检查亏损是否小于5% (即利润 > -0.05)
            if -0.05 < current_profit:
                return 'loss_timeout_24h - ' + str(current_profit)
        return None

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.trade_signals_enabled:
            if self.buy_enable_next_candle_confirmation:
                # --- C: 方案三：下一根K线确认机制 (高级版) ---
                # K1("信号员")标准严格, K2("确认员")标准宽松
                confirmation_conditions = (
                    # 1. 回顾过去: K1是一个有效的原始信号 (标准严格)
                    (dataframe['raw_buy_signal'].shift(1) == 1) &

                    # 2. 确认突破: K2的收盘价依然高于K1时的突破高点
                    (dataframe['close'] > dataframe['rolling_max'].shift(1) * self.buy_breakout_factor) &

                    # 3. 审查现在: K2本身也必须是“健康”的 (标准宽松)
                    (dataframe['is_green_candle']) &
                    # (不再要求强壮实体)
                    (dataframe['candle_body_pct'] < self.buy_max_candle_body_pct) &
                    (dataframe['is_not_overheated_atr'] if self.buy_enable_atr_filter else True) &
                    # (使用专属的宽松上影线标准)
                    (dataframe['has_acceptable_wick_for_confirmation'] if self.buy_enable_wick_filter else True) &

                    # 4. 冷却: 当前没有处于冷却期
                    (~dataframe['cooldown_active'])
                )
                dataframe.loc[confirmation_conditions, 'enter_long'] = 1
            else:
                # --- 原始逻辑：信号出现立即买入 ---
                no_confirmation_conditions = (
                    (dataframe['raw_buy_signal'] == 1) &
                    (~dataframe['cooldown_active'])
                )
                dataframe.loc[no_confirmation_conditions, 'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                # 利润锁定退出: 当前价格相比近期低点涨幅过大
                (dataframe['gain_from_low'] > self.exit_profit_threshold)
            ),
            'exit_long'] = 1
        return dataframe