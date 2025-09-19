# WaveStrategy 波段趋势策略 v2.1 技术文档

## 📋 策略概览

**WaveStrategy** 是一个适用于波动性市场的智能交易策略，专注于在市场回调和极端下跌时寻找买入机会，通过多时间框架分析、环境自适应参数调整和智能风险控制来实现稳定收益。

### 核心特性
- 🔄 **双重买入机制**：回调买入 + Flash买入
- 🎯 **分层智能止盈**：概率性多层退出
- 🛡️ **环境感知风险控制**：动态止损 + 超时保护
- 📊 **多时间框架分析**：1h + 15m + 5m 协同
- 🤖 **自适应参数调整**：根据市场环境动态优化

---

## 🏗️ 策略整体架构

### 系统架构图

```mermaid
graph TB
    A[市场数据输入] --> B[多时间框架分析]
    
    B --> C[1h时间框架]
    B --> D[15m时间框架] 
    B --> E[5m时间框架]
    
    C --> C1[市场周期检测]
    C --> C2[RPVR计算]
    C --> C3[趋势强度分析]
    
    D --> D1[中期趋势确认]
    D --> D2[动能减弱检测]
    
    E --> E1[实时价格分析]
    E --> E2[Flash检测]
    E --> E3[智能成交量分析]
    
    C1 --> F[环境识别系统]
    C2 --> F
    C3 --> F
    D1 --> F
    D2 --> F
    
    F --> G[市场环境分类]
    G --> G1[强牛市]
    G --> G2[弱牛市] 
    G --> G3[震荡市]
    G --> G4[弱熊市]
    G --> G5[强熊市]
    
    G --> H[自适应参数调整]
    H --> I[交易信号生成]
    
    I --> J[买入信号系统]
    I --> K[卖出信号系统]
    
    J --> J1[回调买入]
    J --> J2[Flash买入]
    
    K --> K1[技术指标退出]
    K --> K2[分层智能止盈]
    K --> K3[动态止损]
    
    style F fill:#e8f5e8
    style I fill:#fff3e0
    style J fill:#e3f2fd
    style K fill:#fce4ec
```

### 核心参数表

| 参数类别 | 关键参数 | 默认值 | 优化空间 | 作用 |
|----------|----------|--------|----------|------|
| **买入控制** | retracement_threshold | 0.05 | ⭐⭐⭐ | 回调深度阈值 |
| | rpvr_buy_threshold | 0.651 | ⭐⭐⭐ | 波动区间低位 |
| | flash_crash_strength_threshold | 0.721 | ⭐⭐⭐ | 闪崩强度阈值 |
| **卖出控制** | early_exit_base_probability | 0.23 | ⭐⭐⭐ | 早期止盈概率 |
| | profit_target_ratio | 0.809 | ❌禁用 | 利润目标比例（未使用） |
| **风险控制** | stoploss | -0.15 | ⭐⭐ | 基础止损 |
| | max_open_trades | 10 | ⭐ | 最大持仓数 |

---

## 🔍 买入信号系统

### 买入信号架构

```mermaid
graph TD
    A[买入信号检测] --> B[回调买入路径]
    A --> C[Flash买入路径]
    
    B --> B1[严格回调条件]
    B --> B2[放宽回调条件]
    B1 --> B11[retracement_trending > 0]
    B1 --> B12[rpvr_1h < adaptive_threshold]
    B1 --> B13[smart_volume_confirmation]
    B1 --> B14[信号稳定性检查]
    
    B2 --> B21[价格低于20期高点3%]
    B2 --> B22[连续下降6期]
    B2 --> B23[RSI < 45]
    B2 --> B24[成交量确认]
    
    C --> C1[传统Flash]
    C --> C2[突破Flash]
    
    C1 --> C11[flash_crash_strength >= threshold]
    C1 --> C12[动态成交量要求]
    
    C2 --> C21[rpvr_1h <= 0.05]
    C2 --> C22[价格下跌 > 1.5%]
    C2 --> C23[volume_ratio > 1.2]
    C2 --> C24[smart_volume_confirmation]
    
    B --> D[环境过滤]
    C --> D
    D --> D1[允许回调: 牛市+震荡]
    D --> D2[允许Flash: 非强熊市]
    
    D --> E[最终买入信号]
    
    style B fill:#e8f5e8
    style C fill:#fff3e0
    style E fill:#ffcdd2
```

### 买入条件详解

#### 1️⃣ 回调买入条件

**严格回调模式 (基于1h周期分析)**
```python
strict_retracement = (
    retracement_trending > 0 &           # ✅ 真正的回调趋势
    rpvr_1h < adaptive_threshold &       # ✅ 在波动区间低位 
    smart_volume_confirmation > 0 &     # ✅ 智能成交量确认
    信号稳定性检查 &                    # ✅ 避免假突破
    环境允许回调买入                     # ✅ 牛市+震荡环境
)
```

**放宽回调模式 (基于5m数据备用)**
```python
relaxed_retracement = (
    close < rolling_20_max * 0.97 &     # 价格低于近期高点3%
    close < close.shift(6) &             # 连续6期下降
    rsi < 45 &                           # RSI偏低
    smart_volume_confirmation > 0        # 成交量确认
)
```

#### 2️⃣ Flash买入条件

**传统Flash (价格急跌检测)**
```python
traditional_flash = (
    flash_crash_strength >= adaptive_threshold &  # Z-score检测
    动态成交量要求分级确认                        # 根据强度调整volume要求
)
```

**突破Flash (RPVR失效利用)**
```python
rpvr_flash = (
    rpvr_1h <= 0.05 &                   # 极低位突破
    price_change < -0.015 &             # 当期下跌1.5%+
    volume_ratio > 1.2 &                # 高成交量
    smart_volume_confirmation > 0        # 智能确认
)
```

---

## 📈 卖出信号系统

### 卖出信号架构

```mermaid
graph TD
    A[卖出信号系统] --> B[技术指标退出]
    A --> C[分层智能止盈]
    A --> D[动态止损保护]
    
    B --> B1[趋势反转预警]
    B1 --> B11[涨幅 > 5%]
    B1 --> B12[双重动能减弱]
    B1 --> B13[成交量放大2倍]
    
    C --> C1[分层止盈系统]
    C1 --> C11[早期止盈<br/>4-6% @ 23-50%概率]
    C1 --> C12[中期止盈<br/>5-12% @ 50-65%概率]
    C1 --> C13[晚期止盈<br/>9-22% @ 70-85%概率]
    C1 --> C14[强制止盈<br/>18-30% @ 100%概率]
    
    C --> C2[风险保护机制]
    C2 --> C21[环境切换保护]
    C2 --> C22[超时保护 4-30小时]
    
    D --> D1[环境感知止损]
    D1 --> D11[强熊市: -5%]
    D1 --> D12[弱熊市: -7%]
    D1 --> D13[震荡市: -10%]
    D1 --> D14[弱牛市: -13%]
    D1 --> D15[强牛市: -18%]
    
    D --> D2[紧急止损]
    D2 --> D21[24h + 亏损>10%]
    
    style B fill:#ffebee
    style C fill:#e8f5e8
    style D fill:#fff3e0
```

### 分层止盈算法详解

#### 🎲 概率性止盈机制

**环境自适应配置矩阵**
```python
layered_profit_config = {
    'strong_bear': {
        'early': (2.5-4%, 50%概率),    # 熊市快速止盈
        'final': 15%,                   # 保守目标
        'min_hold': 30分钟
    },
    'strong_bull': {
        'early': (5-6%, 30%概率),      # 牛市延迟止盈  
        'final': 30%,                   # 激进目标
        'min_hold': 120分钟
    }
}
```

**时间加成机制**
```python
time_multiplier = 1.0
if trade_duration > 6小时:   time_multiplier = 1.2
elif trade_duration > 12小时: time_multiplier = 1.4  
elif trade_duration > 24小时: time_multiplier = 1.6
```

**止盈概率计算**
```python
final_probability = base_probability * time_multiplier
if random.random() < final_probability:
    execute_exit()
```

---

## 🌍 环境感知系统

### 市场环境识别算法

```mermaid
graph LR
    A[多时间框架数据] --> B[趋势强度计算]
    A --> C[趋势方向计算]
    A --> D[趋势一致性计算]
    
    B --> E[combined_trend_strength<br/>= 1h*0.5 + 15m*0.3 + 5m*0.2]
    C --> F[trend_direction<br/>1=上升, 0=平稳, -1=下降]
    D --> G[trend_consistency<br/>三时间框架方向一致程度]
    
    E --> H[环境判断逻辑]
    F --> H
    G --> H
    
    H --> I1[强牛市<br/>强度>5 & 一致性>70 & 1h+15m向上]
    H --> I2[弱牛市<br/>强度>2 & 一致性>40 & 1h向上]
    H --> I3[震荡市<br/>其他情况]
    H --> I4[弱熊市<br/>强度>2 & 一致性>40 & 1h向下]
    H --> I5[强熊市<br/>强度>5 & 一致性>70 & 1h+15m向下]
    
    style H fill:#e8f5e8
```

### 自适应参数调整矩阵

| 参数 | 强熊市 | 弱熊市 | 震荡市 | 弱牛市 | 强牛市 |
|------|--------|--------|--------|--------|--------|
| **retracement_threshold** | ×1.6 | ×1.3 | ×1.0 | ×0.8 | ×0.7 |
| **rpvr_threshold** | ×0.4 | ×0.7 | ×1.0 | ×1.3 | ×1.6 |
| **flash_threshold** | ×1.15 | ×1.1 | ×1.0 | ×0.9 | ×0.8 |
| **volume_threshold** | ×1.4 | ×1.2 | ×1.0 | ×0.9 | ×0.8 |

**设计哲学：**
- 🐻 **熊市**：提高买入门槛，降低风险
- 🐂 **牛市**：放宽买入条件，抓住机会
- ⚖️ **震荡**：保持平衡，基准参数

---

## 🔄 DCA智能加仓系统

### DCA触发与金额计算

```mermaid
graph TD
    A[持仓监控] --> B{亏损 >= 3%?}
    B -->|否| A
    B -->|是| C{还有加仓次数?}
    C -->|否| A
    C -->|是| D[计算DCA金额]
    
    D --> E{stake_amount != unlimited?}
    E -->|是| F[使用配置固定金额]
    E -->|否| G[动态分配算法]
    
    F --> H["effective_stake = config_stake_amount"]
    G --> I["effective_stake = total_wallet / max_trades"]
    
    H --> J["final_amount = min(effective_stake, available_balance)"]
    I --> J
    
    J --> K[执行DCA买入]
    K --> L[更新加仓计数]
    L --> A
    
    style D fill:#e8f5e8
    style J fill:#fff3e0
```

### DCA参数配置

| 配置方式 | stake_amount | 效果 | 适用场景 |
|----------|--------------|------|----------|
| **固定金额** | 20 | 每次DCA固定20 USDT | 稳定资金管理 |
| **比例分配** | "unlimited" | 总资金/最大持仓数 | 动态资金管理 |

**触发条件优化：**
- 亏损阈值：-5% → **-3%** (更早介入)
- 最大次数：2次额外加仓
- 间隔控制：10分钟防重复

---

## 🛡️ 风险控制体系

### 多层风险控制架构

```mermaid
graph TB
    A[风险控制体系] --> B[止损层]
    A --> C[止盈层]
    A --> D[时间层]
    A --> E[环境层]
    
    B --> B1[环境感知止损<br/>-5% to -18%]
    B --> B2[紧急止损<br/>24h + 亏损>10%]
    B --> B3[内置移动止损<br/>盈利4%后启动]
    
    C --> C1[技术指标止盈<br/>趋势反转信号]
    C --> C2[分层概率止盈<br/>4层递进式]
    C --> C3[强制止盈<br/>18-30%]
    
    D --> D1[最小持仓时间<br/>30-120分钟]
    D --> D2[最大持仓时间<br/>4-30小时]
    D --> D3[超时保护机制]
    
    E --> E1[环境切换保护<br/>牛转熊快速止盈]
    E --> E2[市场状态过滤<br/>不同环境不同策略]
    
    style A fill:#ffebee
    style B fill:#fff3e0
    style C fill:#e8f5e8
    style D fill:#e3f2fd
    style E fill:#f3e5f5
```

### 风险控制参数表

| 风险类型 | 控制机制 | 参数设置 | 触发条件 |
|----------|----------|----------|----------|
| **基础止损** | 环境感知 | -5% ~ -18% | 实时监控 |
| **移动止损** | 内置trailing | 盈利4%后1.5%距离 | 盈利保护 |
| **超时止损** | 时间控制 | 4-30小时 | 环境相关 |
| **强制止盈** | 利润保护 | 18-30% | 100%概率 |
| **环境保护** | 切换检测 | 牛转熊>2%止盈 | 趋势变化 |

---

## 📊 核心技术指标

### 1. RPVR (相对波动区间定位)

**计算逻辑：**
```python
# 基于1h周期的市场周期检测
cycles = detect_cycles(1h_dataframe)

# 波动区间计算
if len(cycles) >= 3:
    recent_high = max(recent_cycles.peak_values)
    recent_low = min(recent_cycles.trough_values)
else:
    # 备用：滚动窗口
    recent_high = rolling_max(period)
    recent_low = rolling_min(period)

# RPVR计算  
rpvr = (current_price - recent_low) / (recent_high - recent_low)
```

**失效处理：**
- 当价格突破下边界时：rpvr ≈ 0
- 策略应对：转为Flash买入信号

### 2. Flash Crash强度检测

**双重检测机制：**
```python
# 长期窗口检测 (520期)
z_score_long = (price_change - mean_long) / std_long

# 短期窗口检测 (更敏感)  
z_score_short = (price_change - mean_short) / std_short

# 强度等级
if z_score < -3.5: strength = 0.9     # 极端
elif z_score < -3.0: strength = 0.8   # 严重
elif z_score < -2.5: strength = 0.7   # 中等
elif z_score < -2.0: strength = 0.6   # 轻微

flash_strength = max(strength_long, strength_short)
```

### 3. 动能减弱检测

**双时间框架算法：**
```python
# 15m精确检测 (核心创新)
momentum_weakening_15m = detect_at_15m_timeframe(
    lookback_period=40,  # 10小时
    rsi_threshold=74,
    volume_decline=-5%,
    pattern_analysis=True
)

# 5m实时检测 (解决滞后)  
realtime_momentum = detect_at_5m_timeframe(
    rsi_rapid_decline=True,
    momentum_decay=True,
    volume_drying=True
)

# 综合判断
momentum_signal = momentum_15m OR realtime_momentum
```

---

## 📈 性能特征

### 策略适用性分析

| 市场条件 | 适用度 | 主要机制 | 风险控制 |
|----------|--------|----------|----------|
| **上升趋势** | ⭐⭐⭐⭐⭐ | 回调买入主导 | 宽松止损(-18%) |
| **震荡市场** | ⭐⭐⭐⭐ | 双重买入并行 | 平衡止损(-10%) |
| **下降趋势** | ⭐⭐⭐ | Flash买入主导 | 严格止损(-5%) |
| **极端波动** | ⭐⭐⭐⭐ | 突破Flash激活 | 快速止盈 |

### 预期表现指标

| 指标 | 目标值 | 实现机制 |
|------|--------|----------|
| **年化收益率** | 15-25% | 分层止盈 + DCA |
| **最大回撤** | <15% | 多层风险控制 |
| **夏普比率** | >1.2 | 风险调整收益 |
| **胜率** | 65-75% | 智能买入时机 |
| **盈亏比** | >1.5 | 概率性止盈 |

---

## ⚙️ 配置建议

### 推荐配置文件

```json
{
    "strategy": "WaveStrategy",
    "timeframe": "5m",
    "stake_amount": 25,
    "max_open_trades": 10,
    "tradable_balance_ratio": 0.9,
    
    "minimal_roi": {
        "0": 0.20,
        "60": 0.10,
        "180": 0.08,
        "360": 0.05,
        "720": 0.03,
        "1440": 0.02
    },
    
    "stoploss": -0.15,
    "trailing_stop": true,
    "trailing_stop_positive": 0.015,
    "trailing_stop_positive_offset": 0.04,
    
    "position_adjustment_enable": true,
    "max_entry_position_adjustment": 2
}
```

### 不同风险偏好配置

#### 🛡️ 保守型
```json
{
    "stake_amount": 15,
    "max_open_trades": 5,
    "stoploss": -0.10,
    "early_exit_base_probability": 0.4
}
```

#### ⚡ 激进型  
```json
{
    "stake_amount": 50,
    "max_open_trades": 15,
    "stoploss": -0.20,
    "early_exit_base_probability": 0.15
}
```

---

## 🔧 部署与监控

### 关键监控指标

1. **信号质量监控**
   - 回调信号 vs Flash信号比例
   - RPVR突破频率
   - 环境识别准确性

2. **风险控制监控**
   - 止损触发频率
   - 超时保护触发
   - DCA使用情况

3. **性能指标监控**
   - 分层止盈分布
   - 持仓时间分布
   - 市场环境表现差异

### 优化建议

1. **参数优化重点**
   - retracement_threshold (回调阈值)
   - rpvr_buy_threshold (区间定位)
   - early_exit_base_probability (止盈概率)

2. **环境适应性调整**
   - 根据不同币种特性调整
   - 市场周期性参数调整
   - 波动率环境参数优化

---

## 📝 版本更新记录

### v2.1 更新内容
- ✅ Flash买入增强：突破Flash + 传统Flash
- ✅ 分层止盈优化：降低早期止盈概率
- ✅ DCA智能化：配置感知金额计算
- ✅ 环境识别改进：降低门槛提高识别率
- ✅ 风险控制强化：多层保护机制

### v2.0 核心特性
- 🎯 多时间框架趋势一致性检查
- 🤖 环境自适应参数设置  
- 💎 动态止损和分层获利
- 🔄 智能DCA追加买入
- 📊 RPVR波动区间定位技术

---

**策略设计哲学**：在控制风险的前提下，通过智能的买入时机选择和概率性止盈机制，实现稳定的长期收益增长。

**核心优势**：多时间框架协同、环境自适应、风险控制完善、参数可优化空间大。 