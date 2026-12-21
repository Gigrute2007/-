# 从股票到类期货的多智能体仿真实验

**最新复验见第 13 节。** 读[方向混淆图](example/accounts/accounts.png)可以看到原模型为何没有识别出买入，以及改用不同账户字段后，卖出识别率又怎样变化。[配对结果](example/accounts/paired.csv)可按市场、指标和对照方式筛选。

**第 12 节给出了神经网络训练前的完整流程**，包括[五档盘口图](example/book/imbalance.png)、[行为样本字典](example/book/dictionary.csv)、[配对结果](example/book/paired.csv)和可复查的失败案例。运行 `python prepare.py --quick --output results/check` 可以先做一次小规模检查。项目目前没有训练神经网络。

第 1 至 9 节介绍默认单步股票市场。第 10 节说明股票向类期货迁移的首次预实验，第 11 节介绍[制度与行为对照](example/sensitivity/sensitivity.png)。三个阶段分别使用独立的实验设置。

想直接看结果，可打开[单次委托明细](example/orders.csv)和[四组对照图](example/comparison/comparison.png)。下文第 6 节给出命令行与网页端的运行方法，第 7 节用实际数据解释申报量、成交量和到期量的关系。

## 1. 设计思路与技术路线

默认实验有 10 名投资者和一只股票。每个时间步，投资者分别根据同一个期初时点的信息给出指令。市场检查预算和持仓、撮合可成交的订单并结算，再保存期末状态。这样可以从一条价格曲线追溯到具体成交，再追溯到双方的订单和账户。

| 项目中的概念 | 在实验里观察什么 | 例子 |
|---|---|---|
| 金融主体 | 有编号、现金、持仓和策略的投资者 | 投资者 2 持有现金 310 分 |
| 金融产品 | 有编号、价格和固定发行量的股票 | 初始参考价 100 分/股 |
| 金融操作 | 主体主动发出的指令 | 愿以每股最多 102 分买入 3 股 |
| 金融规则 | 指令能否受理、与谁成交、怎样结算 | 买方须能支付整张订单的最高金额 |
| 外部环境 | 决策时可见的外生条件 | 默认仓位信号为 0 个百分点 |

**金融原子事件**是本项目在当前建模粒度下，可独立记录、发生条件明确、具有可说明的前后状态或处置结果的基础金融事件。例如，买入指令通过验资后产生买单提交事件，之后可能部分成交，余量可能到期。**市场状态**是某时刻的价格、账户和交易统计。拒单也是可观察的处置结果，其事件记录保留相同的前后经济状态。

实验用 Python 对象表达主体、股票和订单，用 NumPy 的带种子随机数发生器驱动随机策略，用 Pandas 把日志与快照对齐，用 Matplotlib 绘制价格、成交量、投资组合与守恒检查。研究状态转移时，可以直接把指令、环境和两期状态配对，追查每个样本背后的事件。

## 2. 数学模型与主要假设

### 一个时间步的输入和输出

令 $t=0$ 表示初始化完毕，$i=1,\ldots,N$ 表示投资者在数学表达式中的索引，具体主体由代码的 `agent_id` 标识。给定初值后，系统按下式演化。

$$
S(t+1)=F_{R,\pi_t}\big(S(t), A(t), E(t)\big).
$$

| 数学量 | 定义与取值 | 对应的 Python 实现 |
|---|---|---|
| $S(t)$ | 最近成交价 $P_t$、刚结束的一步的成交量 $V_t$ 与成交笔数 $K_t$、每人现金 $C_{i,t}$ 与持股 $H_{i,t}$。初始价取配置值，$V_0=K_0=0$ | `Market.snapshot()` 另附时间及两个总量。个人字段如 `a2_cash_cents`、`a2_shares` |
| $A(t)$ | 全体投资者的联合操作。每人一个三元组 $(d_i,L_i,q_i)$，即方向、限价、数量。买为 $+1$，卖为 $-1$，持有为 $(0,0,0)$。买卖的限价与数量均须为正整数 | `Side`、`Action`；`Strategy.decide()` 从期初的 `DecisionView` 生成指令 |
| $E(t)$ | 当期外部信号，单位为百分点，默认恒为 0。规则策略把它加到基础仓位，默认仓位范围为 0% 至 100%。启用做空时，负信号可使目标仓位降到零以下 | `Environment.signal`；`environment_at(t)` 可提供每期环境 |
| $R,\pi_t$ | 本次实验的市场规则和本步处理主体的先后顺序。默认按编号升序，可切换为每步独立随机排列 | `Config.rules`、`Config.arrival_mode` 与 `SimulationResult.arrival_orders` |
| $F$ | 给定规则、处理顺序和联合操作后，验资、撮合、结算、更新价格并清除未成交余量 | `Market.step(actions, environment, arrival_order=...)`。环境通过决策影响本期指令 |
| $S(t+1)$ | 本步清算完毕的状态，作为下一步决策可用的期初值 | 再次调用 `Market.snapshot()`。该步所有事件的 `timestamp` 均为 $t+1$ |

股票以股计，价格以分/股计，现金与成交额以分计。默认交易费、利息、分红和外部资金流均为零，发行量固定。初始时每名投资者默认有 100,000 分和 100 股，初始价为 1,000 分/股，因此默认市场共有 1,000,000 分和 1,000 股。下面的公式和手算例子使用零费率股票规则，计费和合约规则见第 10 节。

### 验资、成交与守恒

1. 所有人先各做一次决策，仅观察自己的账户、公共价格、时点和环境。随机策略等概率选择买、卖、持有；规则策略根据目标股票仓位调整持仓。卖出所得在下一步决策时可用。
2. 市场在期初账户上检查整笔委托。买单须满足 $L_iq_i\le C_{i,t}$，卖单须满足 $H_{i,t}-q_i\ge -M$，其中 $M$ 默认为零，启用做空时为每人的最大空头股数。若设涨跌幅，还需检查限价。合法单进入待撮合队列，非法单记录拒绝原因。每人每步至多一单，持有指令只记入联合动作。
3. 所有人决策完毕后，市场按本步顺序受理委托。固定模式按编号升序，随机模式使用独立随机流排列主体。买单优先匹配**已经入簿**的最低卖价，卖单优先匹配**已经入簿**的最高买价，同价先到先成交。只有买价不低于卖价时才成交，成交价 $p$ 取较早入簿的对手单限价。即使报价完全相同，更换先后顺序也可能改变成交价。例如下面的买单若先到，双方会按 102 分成交。
4. 成交量 $q$ 取双方剩余股数的较小值。新单有余量时继续与下一个最优对手匹配，无法成交的余量留在簿中，供本步后续订单匹配。步末将全部余量记为到期，下一步从空簿开始。
5. 一笔成交使本步成交量增加 $q$，笔数增加 1。最近成交价更新为 $p$；若本步有多笔成交，步末价格取末笔价格，整步无成交则 $P_{t+1}=P_t$。

对一笔买方 $b$、卖方 $s$ 的成交，结算可逐笔手算。撇号表示这一笔完成后，其他主体的账户保持原值。

$$
\begin{aligned}
C'_b &= C_b-pq, & C'_s &= C_s+pq,\\
H'_b &= H_b+q,  & H'_s &= H_s-q .
\end{aligned}
$$

每个账户满足 $C_{i,t}\ge0$、$H_{i,t}\ge -M$。两个守恒量为 $\sum_i C_{i,t}=\sum_i C_{i,0}$ 与 $\sum_i H_{i,t}=Q$，其中 $Q$ 为发行量，持仓按带符号的净股数相加。程序每步复核这四个约束。投资者总资产 $W_{i,t}=C_{i,t}+P_tH_{i,t}$ 按市价估值，价格变动会引起账面财富变动。

### 手算一笔成交并核对事件

取两人小实验，初始参考价为 100 分/股。投资者 1 有 1,000 分和 5 股，申报以每股至少 99 分卖出 4 股；投资者 2 有 310 分和 0 股，申报以每股至多 102 分买入 3 股。买方可支付限价金额 $102\times3=306$ 分。卖单先入簿，两单以 99 分成交 3 股，实付 $99\times3=297$ 分。

| 账户或市场量 | 期初 | 期末 |
|---|---:|---:|
| 投资者 1 的现金、持股 | 1,000 分、5 股 | 1,297 分、2 股 |
| 投资者 2 的现金、持股 | 310 分、0 股 | 13 分、3 股 |
| 现金总量、股票总量 | 1,310 分、5 股 | 1,310 分、5 股 |
| 价格、该步成交量、该步成交笔数 | 100 分/股、0 股、0 笔 | 99 分/股、3 股、1 笔 |

如果这是实验的第一步，日志如下。只有 `trade` 行计入成交量与成交笔数，`related_event_id` 用于追溯关联记录。

| event_id | event_type | related_event_id | 前后状态或结果 |
|---:|---|---:|---|
| 1 | `sell_order_submitted` | 空 | 卖单 1 建立，待成交 4 股 |
| 2 | `buy_order_submitted` | 空 | 买单 2 建立，待成交 3 股 |
| 3 | `trade` | 空 | 买单剩余 3→0，卖单剩余 4→1，成交量 0→3 |
| 4 | `cash_transfer` | 3 | 投资者 2 向投资者 1 支付 297 分 |
| 5 | `asset_transfer` | 3 | 投资者 1 向投资者 2 交付 3 股 |
| 6 | `price_update` | 3 | 最近成交价由 100 变为 99 分/股 |
| 7 | `order_expired` | 1 | 卖单剩余 1 股到期，可继续撮合的股数归零 |

有效买卖委托各产生一条提交事件；非法指令单独产生 `order_rejected`，可从 `parameters.reason` 读取原因。一笔成交的两个原始订单号在 `trade.parameters` 中，子事件用父成交的事件号串联。每笔成交都有现金与股票转移记录，成交价发生数值变化时才额外记录价格更新。每个实验内事件号唯一，跨实验用 `experiment_id` 与 `event_id` 共同定位。

## 3. 系统架构与模块关系

```text
main.py（单次命令行）、experiments.py（四组对照）、app.py（交互式单次实验）
  ├─ config.py       读取实验参数，确定初始条件
  ├─ simulation.py   建立 Agent、Stock、Market 和 EventLog，推进时间
  │    ├─ strategy.py    各主体根据期初观察生成 Action
  │    ├─ market.py      联合动作 → 验资 → Order → 撮合与结算
  │    │    ├─ book.py              多步挂单预留及五档统计
  │    │    ├─ margin.py            合约的盯市结算与配对减仓
  │    │    ├─ agent.py、asset.py    更新账户及最近成交价
  │    │    └─ event.py             保存逐笔事件和关联编号
  │    └─ SimulationResult   返回动作、环境、事件及每个时间步的状态快照
  ├─ dataset.py         对齐事件、订单、状态、转移四张表并提供 X、Y 提取函数
  ├─ replay.py          由初始状态和事件重建账户，核对每个时间步
  ├─ prepare.py         调用 representation.py 与 fields.py 生成样本、字典和基线
  └─ visualization.py   命令行生成市场图、账户图或批量对照图
```

`run_simulation` 接受 `Config`、实验编号及可选的 `strategy_factory`、`environment_at`。前者为各主体装配策略，后者按时间步产生环境。策略只返回动作，市场负责修改账户，数据模块读取已有结果；可分别替换决策逻辑、市场规则和样本整理方式。实验执行 $T$ 步会得到 $T+1$ 个状态截面和 $T$ 行联合状态转移。

## 4. 项目文件目录

```text
stock_abm/
├── agent.py
├── asset.py
├── strategy.py
├── order.py
├── event.py
├── market.py
├── book.py
├── replay.py
├── simulation.py
├── dataset.py
├── visualization.py
├── config.py
├── main.py
├── experiments.py
├── study.py
├── sensitivity.py
├── margin.py
├── representation.py
├── fields.py
├── prepare.py
├── account_study.py
├── app.py
├── run_app.cmd
├── stop_app.cmd
├── requirements.txt
├── README.md
├── tests/
│   ├── test_experiments.py
│   ├── test_study.py
│   ├── test_sensitivity.py
│   ├── test_book.py
│   ├── test_prepare.py
│   ├── test_account_study.py
│   ├── test_market.py
│   └── test_simulation.py
└── example/
    ├── events.csv
    ├── orders.csv
    ├── comparison/    # 四组对照的三张汇总表和一张图
    ├── study/         # 跨规则实验汇总、配置、行为样本节选和配对图
    ├── sensitivity/   # 单因素规则、行为对照与策略分组检验
    ├── book/          # 持续订单簿实验设置、字典、指标与图
    ├── accounts/      # 冻结股票模型的账户字段复验
    ├── market_states.csv
    ├── transitions.csv
    ├── experiment.json
    ├── market_overview.png
    └── investor_portfolios.png
```

项目保留了原有模块划分。`example/` 随附基准实验和批量实验汇总，逐次实验的完整日志可按第 6 节的命令生成。

## 5. 从源码追踪一次决策

目录中的每个 `.py` 都是完整源码。第一次读代码时，可以沿着投资者 2 的第一张买单走一遍。

1. 打开 [simulation.py](simulation.py) 中的 `run_simulation`，找到 `DecisionView`。此时初始股价为 1,000 分，2 号投资者有 100 股、100,000 分现金，账面总资产是 200,000 分。
2. 在 [strategy.py](strategy.py) 的 `RuleStrategy.decide` 中，2 号的目标股票仓位为 60%，对应 120 股。它比目标少 20 股。规则限制每步最多调整 8 股，所以这次申买 8 股，限价为 1,010 分。
3. 在 [market.py](market.py) 的 `_submit` 中，整单预算为 8,080 分，核验通过。示例日志内它是订单 1。4 号随后申卖 8 股，限价 990 分，两者按在簿买价 1,010 分成交。
4. 打开 [示例事件表](example/events.csv)，在 `event_id=10` 找到这笔成交。筛选 `related_event_id=10` 可以找到 8,080 分的现金划转、8 股的所有权转移及相应的价格更新。该步后来又有两笔成交，故第 1 步收盘价为 1,008 分。

## 6. 安装与运行

使用 Python 3.12。先解压项目，在**能看到 `main.py` 和 `requirements.txt` 的文件夹**打开终端。Windows PowerShell 中运行以下命令。虚拟环境把本项目的依赖放在自己的 `.venv` 文件夹内。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --seed 42 --steps 100 --experiment-id baseline-42 --output results
```

若电脑装有多个 Python，可用 `py -3.12 -m venv .venv` 创建虚拟环境。macOS 或 Linux 的对应命令如下。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --seed 42 --steps 100 --experiment-id baseline-42 --output results
```

运行结束后，在 `results/` 打开两张 PNG。`market_overview.png` 包含价格、当步成交量、各类事件计数和两个守恒偏差。`investor_portfolios.png` 用相同的投资者颜色展示现金、持股和按末价计算的总资产。图中金额以元为单位，守恒检查的现金偏差以分为单位。

用 `--agents` 可改变人数，用 `--no-plots` 可跳过绘图。不同实验请使用各自的 `--experiment-id` 和 `--output` 目录，写入同一目录会覆盖其中的同名结果。`example/` 是交付时生成的参考结果。三个直接依赖版本固定在 `requirements.txt`；本次 Python 版本、种子、策略分配和初始条件均记录在 `example/experiment.json`。

例如，运行下面的实验可允许每人最多做空 5 股，并把每步买卖限价限定在步初参考价的 ±5% 内。

```powershell
.\.venv\Scripts\python.exe main.py --allow-short --max-short-shares 5 --price-limit-bps 500 --output results_short
```

合法价格以整数分计算，边界向区间内取整。参考价为 101 分时，500 基点的合法价格为 96 至 106 分，0 基点仅允许 101 分。规则策略会裁剪自己的报价，市场对越界委托记录 `price_out_of_limit`。做空按净持仓记账。例如使用 `environment_at` 将信号设为 −70 个百分点，基础仓位为 60% 的规则投资者会以 −10% 为目标，再按股数上限约束；净值非正时以零持仓为目标。

当前规则保存在 `experiment.json` 的 `config.rules` 内。调用 `dataset.tables_from_result(result)` 会把本次规则和实际入簿顺序写入转移表。`rule_allow_short`、`rule_max_short_shares`、`rule_price_limit_bps` 是规则元数据。涨跌幅一列为空表示不限幅，0 表示锁价。

### 运行外部冲击与四组对照实验

以下两条命令分别运行单次随机入簿实验和完整的四组对照。批量输出目录须为空或尚未创建。复跑时请更换目录名，以便保留两次结果。

```powershell
.\.venv\Scripts\python.exe main.py --arrival-mode random --signal 5 --shock-start 50 --experiment-id random-shock-42 --output results/single
.\.venv\Scripts\python.exe experiments.py --seed-start 42 --seeds 20 --steps 100 --shock-start 50 --signal 5 --window 20 --output results/comparison_01
```

- 每个种子各跑四遍，分别组合固定或随机入簿、无冲击或有冲击。入簿顺序从第一步开始按所选模式生成，随机排序使用独立的随机流。同一种子同一模式的两次实验在冲击前具有相同轨迹，冲击后继续采用相同的排列序列。
- 信号从决策时点 50 起持续到实验结束，规则投资者的目标仓位从 40% 或 60% 提高到 45% 或 65%。价格仍由实际成交产生。`--window 20` 只选取决策时点 50 至 69 统计，事件时间戳为 51 至 70，价格变化用第 70 步末价减第 50 步末价。
- 每次实验的四张 CSV 和 `experiment.json` 在 `runs/<实验编号>/` 内。顶层的 [experiment_summary.csv](example/comparison/experiment_summary.csv) 每行对应一次实验。其中 `final_price_cents`、`full_volume_shares` 及守恒偏差覆盖全程，其余交易指标取观察窗口。
- [paired_effects.csv](example/comparison/paired_effects.csv) 对每个种子分别计算五组差值。`shock_effect_fixed` 和 `shock_effect_random` 分别在两种入簿模式下用冲击组减对照组。`arrival_effect_control` 和 `arrival_effect_shock` 分别在两种信号下用随机组减固定组。`interaction` 为随机入簿的冲击效应减去固定入簿的冲击效应。
- [effect_summary.csv](example/comparison/effect_summary.csv) 对每种差值给出有效种子数、均值、中位数及第 25、75 百分位数。买方成交率等于买单已成交股数除以受理买单股数，卖方同理。分母为零时留空，对应差值不参与汇总。成交率之差乘 100 即为百分点变化。
- `rule_buy_requested_shares` 与 `rule_sell_requested_shares` 统计偶数编号规则投资者的申报股数，包含被拒数量。全市场的 `buy_accepted_shares`、`sell_accepted_shares` 只统计通过校验的申报。每步重新申报都会计入，累计申报量不能解释为新增持仓。

### 使用网页端

网页端沿用单次实验的撮合和导出逻辑。安装基础依赖后，可按以下命令启动。只运行命令行实验时无需安装 Streamlit。

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit==1.68.0
.\.venv\Scripts\python.exe -m streamlit run app.py
```

在左侧设置入簿顺序、信号、冲击时点和交易规则，点击“运行仿真”。在“数据账本”中可按成交结果筛选委托并下载完整明细。批量实验使用上面的 `experiments.py` 命令。

## 7. 测试与基准实验结果

在项目目录下执行下面的命令。Windows 使用同一个虚拟环境，macOS 或 Linux 把可执行程序换成 `.venv/bin/python`。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| 测试文件 | 实际核对的内容 |
|---|---|
| [test_market.py](tests/test_market.py) | 双边静置单定价、买卖两侧的价格与时间优先、部分成交、一单跨多个价位、非法指令与超额申报、到期余量、无成交沿价。测试还按事件重建现金、持股及订单余量 |
| [test_simulation.py](tests/test_simulation.py) | 相同种子复现、改变种子后的决策差异、每步守恒、成交与末价核对、策略接收的期初观察、环境时点、零步与全持有、CSV 回读及 X/Y 对齐 |
| [test_experiments.py](tests/test_experiments.py) | 委托跨价成交与到期、拒单、损坏日志、跨实验回读、零分母、冲击窗口、配对差值、复现及防止覆盖已有数据 |
| [test_study.py](tests/test_study.py) | 手续费预留与拆单、跨期盈亏、保证金拒单与减仓、时间泄露、比例变换、训练预算和目标种子隔离 |
| [test_sensitivity.py](tests/test_sensitivity.py) | 单因素配对、零费率等价、随机流、突破策略、成交率分母、混淆矩阵、重采样和完整实验 |
| [test_book.py](tests/test_book.py) | 跨步成交、预留、撤改、时段限幅、保证金复核、盘口及回放 |
| [test_prepare.py](tests/test_prepare.py) | 标签可见时点、跨种子隔离、特征对照、等量训练、标准化和损坏文件检测 |
| [test_account_study.py](tests/test_account_study.py) | 训练等价性、账户时点、未见种子、概率重建与逐策略核对 |

随附示例使用默认规则、10 名投资者和种子 42，共运行 100 步。

| 观测量 | 数值 |
|---|---:|
| 状态快照 / 联合状态转移 | 101 行 / 100 行 |
| 提交买单 / 提交卖单 / 拒单 | 260 / 252 / 0 条 |
| 全部成交 / 部分成交 / 全部到期 | 201 / 65 / 246 张委托 |
| 成交 / 现金转移 / 股票转移 | 各 175 条 |
| 订单余量到期 / 价格更新 | 311 / 121 条 |
| 全部事件记录 | 1,469 条 |
| 累计成交量 / 无成交的时间步 | 351 股 / 27 步 |
| 初始价格 / 期末价格 | 10.00 / 10.22 元 |
| 现金总额 / 各步最大绝对偏差 | 1,000,000 分 / 0 分 |
| 股票总量 / 各步最大绝对偏差 | 1,000 股 / 0 股 |

示例中的 0 次拒单是这组资金和种子下的观察值。测试另行构造了现金不足、持仓不足、价格或数量非法等场景，可单独观察拒单行为。

### 示例研究问题：目标仓位提高后，新增买单有多少能成交？

以下使用第 6 节的 20 个种子（42 至 61），对每个种子先计算冲击组减去无冲击组的差值，再取**均值**。每个实验有 10 名投资者，沿用默认交易规则。80 次仿真中的现金和股票总量最大偏差均为零。

| 入簿方式 | 受理买单量变化（股） | 买单到期余量变化（股） | 成交量变化（股） | 买方成交率变化（百分点） |
|---|---:|---:|---:|---:|
| 按编号固定 | +222.75 | +195.25 | +27.50 | −12.99 |
| 每步随机 | +211.00 | +188.40 | +22.60 | −14.17 |

以随机入簿为例，受理的买单平均多出 211 股，其中成交量增加 22.6 股，到期余量增加 188.4 股。买方成交率下降，说明买单增加的速度超过了实际成交量的增长。两种入簿方式下都观察到了这一现象。它只描述这组模拟条件，尚未用真实交易验证。

![各个种子的冲击组与对照组之差](example/comparison/comparison.png)

图中用中位数展示典型差值，横线为四分位区间。表中用均值方便核对数量加总关系。各列单独求中位数后，通常无法直接相加。

## 8. 核心模块与数据读法

| 模块 | 工作原理 |
|---|---|
| `config.py` | `Config` 校验并保存种子、时间步、主体数量、产品编号和初始禀赋。不可变的 `Environment` 保存当期环境信号 |
| `agent.py`、`asset.py` | `Agent` 保存个人账本和策略，`wealth_cents` 按给定价格估值。`Stock` 保存标的编号、固定发行量与最近成交价 |
| `strategy.py` | `Strategy.decide(view, rng)` 是策略接口。奇数编号等概率选买、卖、持有，买卖限价围绕期初价格上下约 2% 取整，数量为 1 到 8 股。偶数编号的两组规则投资者以 40% 或 60% 为目标仓位，加上环境信号后按偏离程度调整 |
| `order.py` | 不可变的 `Action` 可供事后回看原始指令；受理后的 `Order` 另有订单号及可变的 `remaining`，支持拆分成交 |
| `event.py` | `FinancialEvent` 统一事件字段。`EventLog.record` 分配事件号并拷贝前后状态，后续成交不会覆盖已有日志 |
| `market.py` | `step` 先检查价格与账户额度再撮合。`_settle` 在双方账本上对称结算，并记录成交及其子事件。`_check_invariants` 在每步结算后检查现金、持仓下限和两个守恒量 |
| `simulation.py` | 用 `SeedSequence.spawn` 给每名主体和排序过程单独分配随机流。每步收集指令，按实际排列调用 `Market.step`，再保存期末快照 |
| `dataset.py` | `tables_from_result` 对齐事件、快照和转移，`build_order_table` 由事件还原订单，`export_tables` 写入四张 CSV，`supervised_xy` 提取输入与目标 |
| `experiments.py`、`app.py` | 前者用相同种子运行四种条件并计算差值，后者提供单次实验的参数、图表与账本筛选 |
| `visualization.py`、`main.py` | 绘图直接读取事件和状态表；命令行入口把初始化、运行、导出和绘图串起来，并打印最终对账结果 |

### 四张表怎么连起来

| 文件 | 每行的含义 | 连接和计量方法 |
|---|---|---|
| [events.csv](example/events.csv) | 一条事件 | `(experiment_id,event_id)` 唯一。`event_type` 表示类型，`timestamp` 为本步结束时点，`asset_id` 为股票编号，`action` 为关联操作。`agent_id` 对提交、拒绝和到期指订单所有者，对成交指新到单主体，对划转指转出方，对全市场价格更新为空。`parameters`、`pre_state`、`post_state` 是 JSON，对应参数和发生前后的局部状态。`related_event_id` 指向同一实验的父事件 |
| [market_states.csv](example/market_states.csv) | 含期初的一个全市场截面 | 按 `(experiment_id,time)` 取一行。`price_cents` 是该时点最近成交价，`volume` 和 `trade_count` 仅计刚完成的一步。`a2_cash_cents`、`a2_shares` 分别是 2 号账户的现金与持股 |
| [orders.csv](example/orders.csv) | 一次申报，含拒单，持有不产生订单 | 用 `(experiment_id,order_id)` 定位。`order_event_id` 指向提交或拒绝事件，`first_trade_event_id`、`last_trade_event_id` 分别指向首末笔成交，`expiry_event_id` 指向到期事件。全部成交用 `filled`，部分成交后余量到期用 `partial`，全量到期用 `expired`，拒绝用 `rejected` |
| [transitions.csv](example/transitions.csv) | 市场从 `time` 到 `end_time` 的一次转移 | `state_*` 表示期初量，`action_a2_*` 表示 2 号的指令，`env_signal` 表示本步的外部信号，`next_*` 表示期末量。用实验号加 `first_event_id` 至 `last_event_id` 的闭区间可调出本步全部事件。全体持有时 `event_count=0`，两个编号均留空 |

`arrival_rank_a2` 是 2 号在当步全体主体中的处理顺位，从 1 开始，含持有者。`orders.attempt_rank` 仅在实际申报中编号，包含拒单。成交事件中的 `buy_order_id` 和 `sell_order_id` 可以找回双方委托。对每个受理订单，申报股数等于成交股数加到期股数。汇总全市场成交量时只取买方、只取卖方或直接取成交事件，避免双重计数。

在项目目录进入 Python 解释器，运行以下代码即可读出学习样本并重算累计成交量。这里用交付时的 `example/`，换成 `results/` 即读取自己刚跑的实验。

```python
import json
import pandas as pd
from dataset import supervised_xy

transitions = pd.read_csv("example/transitions.csv")
X, Y = supervised_xy(transitions)
print(X.shape, Y.shape)                         # (100, 56) (100, 25)
print(X.loc[0, ["state_price_cents", "action_a2_side", "action_a2_quantity"]])
print(Y.loc[0, "next_price_cents"])             # 第 1 步末价，1008 分

events = pd.read_csv("example/events.csv", dtype={"related_event_id": "Int64"})
trades = events.loc[events["event_type"] == "trade", "parameters"].map(json.loads)
print(sum(trade["quantity"] for trade in trades))  # 351 股
orders = pd.read_csv("example/orders.csv")
print(orders.groupby("side")["filled_quantity"].sum())  # 买、卖各 351 股
```

## 9. 当前边界与后续研究接口

- **状态转移学习。** 默认 10 人实验的 X 包括 25 列状态、30 列联合操作和 1 列环境，Y 包括 25 列期末状态。主体编号在列名中，实验号、时间和本步事件编号留作索引。尤其不能把本步 `event_count` 或成交价更新事件作为预测本步结果的输入。将来若考察单步价格，可单取 `Y["next_price_cents"]`。按独立实验留出测试集或按时间先后切分，有助于检验换种子和换策略后的表现。
- **更换主体与策略。** `Config(num_agents=...)` 可调整人数。新策略实现 `decide(view, rng)`，通过 `strategy_factory(agent_id)` 选配。后续可把 `DecisionView` 映射为智能体观测，把 `Action` 作为动作，通过 `Market.step` 联合推进；训练用的奖励、终止规则和学习算法仍需实现。不同人数对应不同宽表列数，跨人数研究需定义统一的样本表示。
- **外部冲击与真实数据。** `environment_at(t)` 只需返回一个 `Environment`。例如 `run_simulation(Config(), "shock", environment_at=lambda t: Environment(signal=5 if t >= 50 else 0))` 会从决策时点 50 起将规则投资者的目标仓位提高 5 个百分点。接入真实信息时应按当时可见时间对齐，再把新字段加入环境和导出表。涉及手续费、停牌等制度变化时，还需在 `Market.step` 中实现相应规则和记账。
- **产品与事件扩展。** `Config.asset_id` 可指定当前实验标的，`Market` 接收独立的 `Stock` 实例，事件带产品编号。一个市场内同时交易多只股票仍需按 `asset_id` 管理持仓、路由订单和分设订单簿，并检查共享现金的预留。新事件可以复用 `EventLog.record`；在规则发生处提供前后状态与父事件号，再补充类型说明、作图标签和相应测试。
- **入簿顺序与可见信息。** `supervised_xy` 继续只提取 `state_*`、`action_*`、`env_*` 作为输入。实际随机入簿顺位在决策完成后生成，事前预测不能使用它。若研究已知顺序下的撮合重放，应另传顺位和交易规则。跨规则训练还需将已知规则数值化，区分无限幅与零涨跌幅。
- **解释范围。** 每个市场仅有一种标的，每人每步至多一条指令。默认订单仅当步有效，第 12 节可以开启持续订单簿。默认策略与编号绑定，固定入簿可能让不同策略的排队位置存在系统差异。随机入簿可以检验结果对顺序的敏感度。当前只使用模拟数据和简单统计对照。

## 10. 多规则行为预测预实验

### 运行方式

安装第 6 节的依赖后，在项目目录运行以下命令。第一条生成单次含手续费的股票实验，第二条复现随附的跨规则结果。每次批量复跑请换用空目录。测试可直接运行 `python -m unittest discover -s tests -v`。

```powershell
.\.venv\Scripts\python.exe main.py --agents 12 --heterogeneous --arrival-mode random --fee-bps 20 --output results/fee_demo
.\.venv\Scripts\python.exe study.py --test-first-seed 100 --test-seeds 30 --output results/study_replay
```

直接执行 `python study.py` 可用 6 个测试种子快速检查流程。安装 Matplotlib 后默认同时生成配对图，`--no-plots` 可跳过。网页端可调现货手续费并切换四类策略。类期货与跨规则比较使用命令行。四类策略分别为随机申报、跟随上一步涨跌、向最近五个已知价格的均值回归、按随机费率容忍度决定是否申报。该组合不使用仓位信号。

### 资金与合约怎样记账

| 基础元素 | 实现及核对方法 |
|---|---|
| 资产转移 | 现货按成交价转钱和转股。买卖双方分别按每张订单累计成交额乘费率、向上取整到分，分笔成交只扣差额。买方预留限价金额及手续费。核对 `orders.fee_cents`、`fee_transfer` 和手续费账户。 |
| 跨期义务 | [margin.py](margin.py) 中的线性合约乘数为 1，初始净合约为零。成交只改变签约头寸和费用。未平头寸跨步持有，按每步末价盯市，累计盈亏计入现金。 |
| 条件触发 | 无成交沿用上期价格。保证金不足时按结算价与最大反向头寸配对减仓，记录 `margin_reduction`，不重复计费或增加成交量。 |
| 约束边界 | 按期初价检查单步价格带、净空头上限和保证金。合约以限价为最差成交价，检查零成交及全成交在价格带两端的损失，另预留手续费。 |

每步现金守恒式为 **投资者现金之和 + 手续费账户 = 初始现金之和**。`total_cash_cents` 已包含费用，零费率时省略 `fee_account_cents`，按零读取。保证金属于账户现金的一部分，不能再相加。现货净股数之和等于发行量，类期货共用的 `shares` 字段表示有符号合约份数，全市场相加为零。

合约盈亏为“期初净头寸 × 本步价差 + 各笔有符号成交量 ×（期末价 − 成交价）”。买入成交量取正，卖出取负。全体盈亏和必须为零。合约账户期末权益等于盯市后的现金，不能再加名义本金。这里的保证金率和价格带是实验参数，尚未模拟到期交割、展期、真实强平撮合或不同合约乘数。

### 样本和测试设计

每次仿真有 12 名主体，每类 3 人，初始价格 1,000 分，初始权益每人 20,000 分。股票初始为 10 股和 10,000 分现金，合约为零头寸和 20,000 分现金。全部采用随机入簿。

| 数据用途 | 场景 | 单边费率 / 单步限幅（基点） | 空头与保证金 |
|---|---|---|---|
| 股票训练 | base、fee、tight | 0 / 200，40 / 200，0 / 100 | 禁止做空 |
| 同规则新种子测试 | seen | 0 / 200 | 禁止做空 |
| 未见参数测试 | unseen | 20 / 150 | 禁止做空 |
| 放开净空头测试 | short_stock | 20 / 150 | 单人最多净空 100 股 |
| 合约测试 | contract | 20 / 150 | 单人最多净空 100 份，保证金率 20% |

训练种子 42 至 53，每个种子分别运行 3 种股票规则。每条轨迹的前 60 步供训练，随后 20 步供验证，最后 20 步作为源市场检查。单规则组每个种子只选 base，多规则组每个种子按 base、fee、tight 循环选一种。两组各 8,640 条样本，共享部分基准轨迹。所有随机流按主体和入簿过程分开。

测试种子 100 至 129，每个种子分别跑 4 种场景。每条轨迹前 80 步只预热，最后 20 步才评分。同一步的 12 位主体全部属于同一集合。共 156 次仿真、187,200 行行为样本，其中测试行 28,800 条。**不要把全部 train 行直接拿来比较**，请使用 `train_single` 或 `train_multi` 选择等量样本。

旧接口 `supervised_xy` 研究给定动作后的状态变化。新接口 [behavior_xy](representation.py) 用 21 个决策前可见的比例化特征和标记预测行动。以下例子读取上面的正式复跑目录。

```python
import pandas as pd
from representation import behavior_xy

data = pd.read_csv("results/study_replay/behavior_samples.csv")
X, y = behavior_xy(data.loc[data["train_multi"]])
print(X.shape, y.shape)  # (8640, 21) (8640, 4)
```

- 输入包括上一步收益率、相对均值偏离、上一动作、持仓名义价值与现金占初始权益比例、可用现金、规则向量等。价差和失衡取**上一步到期前**的残余委托，缺失时配合可用性标记。当前限幅每步重置，距边界的距离主要反映限幅和分位取整，不能用于证明持续逼近涨跌停的行为。
- 目标 `y_side` 为卖、持有、买（−1、0、1），包括后续被拒的申报。`y_aggressiveness` 为方向乘以相对报价偏离，`y_size` 为按期初价格换算的订单名义金额占初始权益比例。持有者的后两项填零，训练时用 `y_has_order` 屏蔽。实验号、主体号、当期成交和随机顺序均排除在输入之外。
- `runs/` 下保留每次实验的四表与配置。[study.json](example/study/study.json) 记录设置，[样本节选](example/study/sample_preview.csv) 用于核对字段。[runs.csv](example/study/runs.csv) 包含账户检查、拒单、减仓与保持价格不变的预测误差（基点）。
- [逐种子评分](example/study/scores_by_seed.csv) 和 [均值汇总](example/study/baseline_summary.csv) 比较历史频率、重复上一次方向和条件频率。条件频率表只用上次方向、收益符号、均值偏离符号分组，每类加 1 个伪计数，未见组合使用全局频率。方向准确率越高越好，多分类 Brier 分数为三个类别的概率误差平方和的均值，越低越好。[配对差值](example/study/paired_scores.csv) 均为多规则减单规则，图中将 Brier 差值取反以统一改善方向。

![多规则股票样本和单规则样本的同种子对照](example/study/study.png)

这次对照只研究模拟主体的单步申报方向。条件频率表没有使用完整规则向量，也没有训练神经网络。市场之间仍共享相同的策略生成程序。结果不能证明模型已学到真实市场机制，不能据此断言跨市场迁移普遍有效。

## 11. 单因素规则实验与未见策略检验

在项目目录运行 [sensitivity.py](sensitivity.py)。沿用第 6 节的 Python 环境，结果必须写入新目录。下面的命令复现 420 次测试仿真。快速检查时可加 `--seeds 2`，这时不宜据此解释统计区间。

```powershell
.\.venv\Scripts\python.exe sensitivity.py --first-seed 200 --seeds 30 --output results/sensitivity_replay --save-runs
```

省略 `--save-runs` 会保留分析结果，不保存每次仿真的原始四张表和配置。安装 Matplotlib 后会生成 `sensitivity.png`，也可用 `--no-plots` 跳过。可单独运行 `python -m unittest discover -s tests -p test_sensitivity.py -v` 检查本节实验。

### 实验如何配对

程序复建第 10 节的两张条件频率表，各用 8,640 条股票训练样本，测试期间保持冻结。测试使用 200 至 229 号种子。每个种子跑 14 种场景，每场 12 人、100 步，使用相同的初始权益和入簿序列。各主体有独立随机流，市场路径分化后，行为反馈仍会改变后续决策。

| 检验 | 对照设置 | 单独改变的条件 |
|---|---|---|
| 手续费 | 股票、单步限幅 150 基点、禁止做空 | 单边费率取 0、20、40 基点。在 0 和 40 基点下另设关闭费率过滤的场景，合计 5 组 |
| 单步限幅 | 股票、单边费率 20 基点、禁止做空 | 从 150 基点改为 75 或 300 基点 |
| 净空头上限 | 股票、费率 20 基点、限幅 150 基点 | 每人净空头上限从 0 改为 10 或 100 股 |
| 保证金率 | 类期货、费率 20 基点、限幅 150 基点、净空头最多 100 份 | 从 20% 改为 10% 或 40% |
| 未见策略 | 分别固定股票与类期货的基准参数 | 将 3 名追涨者替换为突破型投资者。最新已知价严格高于或低于此前 4 个价格的区间才跟随交易，其余时点持有 |

### 主要观察

![手续费分解和未见策略测试](example/sensitivity/sensitivity.png)

**预设行为解释了大部分成交量变化。** 单边费用从 0 到 40 基点后，每次 100 步的股票成交量平均减少 157.50 股。先关闭成本敏感主体的过滤器，单纯扣费与验资对应 −11.17 股。再在 40 基点下打开过滤器，对应 −146.33 股。零费率下两种开关的全部动作和状态相同。分解依赖这里指定的切换顺序，包含后续市场反馈。它不能用来估算真实投资者的费用敏感性。

**总体表现可能掩盖个体差异。** 换入突破型投资者后，多规则条件频率表在类期货上的整体准确率由 51.54% 变为 48.54%，Brier 分数从 0.5907 增至 0.6458。仅看新增的突破型主体，方向准确率为 60.17%，始终预测持有也有 60.67%。模型相对持有基准的差为 −0.50 个百分点，按种子重采样的区间约为 −4.50 至 +4.00 个百分点，目前看不出稳定优势。

### 文件和指标

- [design.json](example/sensitivity/design.json) 记录参数、训练和评分时点、差值方向与抽样设置。[scenario_summary.csv](example/sensitivity/scenario_summary.csv) 为各场景均值，运行时另生成逐种子的 `runs.csv`。成交量只统计一次。股票单位为股，类期货为合约份数，不直接比较两者的数量水平。
- [strategy_summary.csv](example/sensitivity/strategy_summary.csv) 和 `strategy_by_seed.csv` 统计整场交易。参与率为申报次数除以决策次数，拒单率为拒单数除以申报数，成交率按成交数量除以受理申报数量计算。分母为零时留空。峰值杠杆取每次实验所有期末账户中最大的名义头寸绝对值与盯市后现金之比，再对种子取均值。
- [performance_summary.csv](example/sensitivity/performance_summary.csv) 和 `confusion_by_seed.csv` 仅按最后 20 步的买、持有、卖意图评分，包含遭拒的申报。混淆矩阵按实际方向分行、预测方向分列。策略标签只用于分组统计。准确率以 % 计，`vs_hold_pp` 为模型减始终持有的百分点差值，`accuracy_gain_pp` 为多规则减单规则的百分点差值。
- [paired.csv](example/sensitivity/paired.csv) 是每个种子的处理组减对照组。[effects.csv](example/sensitivity/effects.csv) 给出均值、四分位数、正负方向次数及均值的 95% 百分位重采样区间。每次重采样完整的种子差值，共 5,000 次。区间描述测试种子的波动，未涵盖重新训练或多重比较的影响。只有 1 个有效种子时不报告区间。

## 12. 持续订单簿与神经网络训练前验收

**研究问题**　同一套股票行为模型，换交易规则后还能分清买入、卖出和无方向申报吗？先在可回放的模拟市场检验数据，再用简单模型测量困难程度。这里预测的是程序生成的申报意图。真实行情和神经网络均未接入。

### 最短运行路径

在项目目录中用第 6 节的环境运行。每次运行 `prepare.py` 生成数据需指定空目录。只想查阅已有数据可以直接用 `--verify-only`。

```bash
python -m unittest discover -s tests -v
python main.py --book --heterogeneous --agents 12 --arrival-mode random --price-limit-bps 150 --fee-bps 20 --ttl-steps 5 --session-steps 20 --output results/book_demo
python replay.py results/book_demo
python prepare.py --output results/book_ready --save-runs
python prepare.py --output results/book_ready --verify-only
python replay.py results/book_ready/runs/test-unseen-360
python replay.py results/book_ready/runs/test-contract-360
```

- 第一条仿真命令演示单个股票市场，采用 `main.py` 默认初始账户。批量实验另按第 10 节配平个人初始权益，使用 12 名投资者、四种各 3 人的策略和随机入簿。两者的账户设置不同。
- `prepare.py` 默认完整运行，保留每个分区各场景首个种子的逐笔文件。`--save-runs` 保留全部 174 条轨迹。`--quick` 仅运行 18 条，测试只有一个种子，区间留空。`--no-plots` 跳过画图。
- 网页端沿用第 6 节的 Streamlit 环境。运行 `python -m streamlit run app.py` 或双击 `run_app.cmd`，勾选“持续订单簿”后运行。在盘口页拖动时点，核对五档、可用余额及对应事件。批量和合约实验使用命令行。
- [replay.py](replay.py) 从初始账户和事件重算逐步结果，核对订单优先级、成交前后状态、转账、费用、盯市、净头寸及盘口。若提供 `orders.csv`、`book.csv`，也核对这两张派生表。回放复用预留与深度公式，不重跑策略，也不判断每条被拒指令是否本应被拒。这个检查与从种子重新仿真互为补充。

### 挂单怎样跨越时间步

1. 不开 `--book` 时保留旧逻辑。开启后，`MarketRules.book=BookRules(5, 20)` 让订单最多存续 5 步，含提交当步。时段长度为 20 步，整个时段按开场参考价限幅。每个时段最后一步先完成撮合，再清理挂单，以下一时段开场前的最后成交价重设参考价。没有成交时价格保持不变。
2. 第 t 次决策只读快照 t，交易结果记录在 t+1。各人每步可持有、提交、撤单或撤旧重报。市场先校验撤改、预留和新单，再按到达序号逐笔撮合。旧单按价格优先、同价按入簿顺序优先，成交使用先入簿者的限价。改量、改价或换向成功后获得新编号，排队时间重算。越权、资金不足或改价越界均保留原单。账户不能与自己的挂单交叉成交。
3. [book.py](book.py) 汇总同价剩余量，展示最优五档。第六档及更深委托仍参与撮合。买单按剩余限价金额加累计手续费增量预留，卖单占用持仓及许可的空头额度。冻结额仍属原账户，统计现金总量时不可重复相加。合约还核验头寸保证金和价格带两端的最坏损失，结算后如需释放风险，先撤最新挂单。
4. [strategy.py](strategy.py) 的 `ManagedStrategy` 为每人管理一张有效单。首次挂单后多等一轮，此后若底层策略选择持有则申请撤单，同向且价差不超过当前价的 0.5% 时保留原单，其他情形尝试撤旧重报。自定义策略可跨步累积多张挂单，交易所按合计金额和数量检查。
5. `order_cancelled` 是主动撤单，`order_replaced` 通过新旧编号关联替换，`order_control_rejected` 是撤改请求失败，`order_risk_cancelled` 是风险复核撤单。`order_expired` 的原因区分有效期结束和时段结束。仿真若恰好在时段中间结束，未到期余量记入 `remaining_quantity`。只统计 `trade` 计算成交量。
6. 完整市场状态还包含队列、每张单的余量、优先次序、累计成交额及到期时点。五档快照是有限观测，单靠五档无法还原全部队列。重建队列要用逐笔事件。

### 两笔可手算的交易

从首个测试种子的文件中抽查了以下记录。金额均以分计，费率为每侧 20 基点。

| 文件夹与编号 | 计算 | 快照结果 |
|---|---|---|
| `test-unseen-360`，3 号投资者，买单 504 | 第 76 步成交事件 1975 买 3 股，每股 992。第 77 步事件 1987 再买 4 股，每股 1,008。总价 7,008，整单费向上取整为 15，分两次扣 6 和 9。 | 第 76 步现金 14,145，冻结 4,041，可用 10,104。第 77 步余量为零，持股由初始核对时的 3 股增至 10 股。现金 17,127 − 7,008 − 15 = 10,104。 |
| `test-contract-360`，1 号投资者，成交事件 484 | 第 19 步末多头 4 份，结算价 1,008。第 20 步按 991 卖出全部 4 份。盈亏 4 × (991 − 1,008) = −68，另扣手续费 8。 | 现金 19,961 − 68 − 8 = 19,885，净头寸与保证金归零。名义成交额 3,964 不计为现金收入。 |

### 样本、字段和数据划分

[实验清单](example/book/manifest.json)保留全部规则。每条轨迹跑 100 步，先走完预热期，再按下表截取。不同分区不共享种子，同一时点的 12 个主体全部留在同一分区。相同种子的各个场景共享入簿顺序，市场反馈可以改变后续决策。

| 用途 | 种子 | 取用的决策时点 | 轨迹 | 样本行数 |
|---|---|---|---:|---:|
| 训练候选池 | 300–311 | 0–59 | 36 | 25,920 |
| 验证 | 330–335 | 60–79 | 18 | 4,320 |
| 测试 | 360–379 | 80–99 | 120 | 28,800 |

训练和验证使用第 10 节的 `base`、`fee`、`tight` 三种股票规则。单规则训练只选 `base`，多规则训练按种子轮流选三种规则之一。双方各用 **8,640 行**，共享部分基准轨迹。测试场景在原有四组上增加两组对照。三组股票都用 20 基点费率与 150 基点限幅，`rolling` 每步重设参考价、有效 1 步，`fixed` 每 20 步重设、有效 1 步，`unseen` 每 20 步重设、有效 5 步。前两组决策时盘口必为空，不表示交易中没有报价。

- `behavior_samples.csv` 共 59,040 行。[字典](example/book/dictionary.csv)标明全部 58 列的含义、可见时点和单位。`sample_index.csv` 的行序与 `ready.npz` 完全相同。主键为实验号、决策时点和主体编号。输入白名单排除了身份、策略名、当期入簿顺序和当期结果。
- `y_side` 依次用 −1、0、1 表示卖、无方向申报、买。0 同时含持有与撤单。`y_operation` 用 0、1、2、3 区别持有、新单、撤单、替换。方向包含被拒的申报意图。只有 `y_has_order=1` 才使用报价积极度和相对规模两个目标。
- `ratio_rules` 使用 30 列比例化或无量纲特征，`raw_rules` 把其中 15 列换成分、股或合约份数等原量纲。`ratio_plain` 和 `raw_plain` 各留 15 列，同时去掉规则与直接派生的边界距离、可用额度、冻结及时段进度。其余状态仍可能间接体现规则。
- 每种训练方案单独计算均值和总体标准差，常数列使用缩放系数 1。训练、验证、测试均沿用所选训练统计量。原始数组还未标准化，下面的读取函数会完成标准化。用 `--verify-only` 核对样本表、索引、清单行数、矩阵、标签、划分及训练统计量。

```python
from pathlib import Path
import numpy as np
from prepare import load_split

path = Path("results/book_ready/ready.npz")
for split in ("train", "validation", "test"):
    X, Y = load_split(path, "multi", "ratio_rules", split)
    print(split, X.shape, Y.shape)  # 8640、4320、28800 行，30 列输入，5 列目标
with np.load(path, allow_pickle=False) as arrays:
    print(arrays["targets"])  # y_side, y_aggressiveness, y_size, y_has_order, y_operation
```

### 结果与失败案例

本轮 [174 条轨迹](example/book/runs.csv)共 17,400 步、58,398 笔成交。逐步回放后，含手续费账户的现金总量最大偏差为 0 分，股票净股数和合约多空净额最大偏差均为 0。主动撤单 4,462 次，成功替换 10,746 次，到期 13,781 次。正式样本没有触发风险撤单，该分支另有手算测试。

![未见参数股票和类期货的五档失衡分组](example/book/imbalance.png)

[盘口统计](example/book/liquidity.csv)以决策时点为分母，价差只在双边同时存在时计算。未见参数股票与类期货分别有 74.0% 和 73.5% 的时点缺少双边报价，空簿占比均为 6.0%。[分组表](example/book/imbalance.csv)分别列全体决策和本人没有旧单的决策。图中每个时点贡献 12 条相关记录，不能把它们当成独立观测。策略和历史路径都能影响盘口，图只描述关联。

[方向基线](example/book/baseline_summary.csv)比较始终预测无方向、训练频率、重复上一方向、条件频率，以及四组输入的岭回归。后者用 NumPy 对三列独热目标求闭式解，惩罚系数固定为训练行数的 0.01 倍。预测得分负值截为零，再按行归一化。Brier 分数按三类概率平方误差之和取均值，越低越好。价格沿用前值的平均绝对误差另以基点记录在盘口统计中。

| 多规则训练 | 未见参数股票准确率 | 类期货准确率 | 类期货 Brier |
|---|---:|---:|---:|
| 始终无方向 | 40.92% | 42.02% | 1.1596 |
| 条件频率 | 44.56% | 45.08% | 0.6222 |
| 比例化，去掉规则及直接派生量 | 52.08% | 50.17% | 0.6148 |
| 比例化，含规则及直接派生量 | 52.67% | 39.73% | 0.8763 |

[按种子配对](example/book/paired.csv)后，加入规则及直接派生量在未见参数股票上平均提升 0.58 个百分点，95% 重采样区间约为 0.00 至 1.17。在类期货上平均下降 10.44 个百分点，区间为 −12.10 至 −8.71，20 个种子全部下降。区间固定训练结果，以同一测试种子的差值整体重采样 5,000 次。表中准确率上升和 Brier 下降均记为正向改善。

**为什么要看每一类预测？** 类期货 4,800 次决策中有 1,417 次实际买入申报，含规则的比例化模型一次也没预测为买入。[取值范围检查](example/book/feature_shift.csv)显示，可卖额度比例 `x_free_sell` 有 99.98% 超出股票训练范围。它在归一化前对平均买卖得分差的贡献约为 −1.61，是目前观察到的主要偏移。不同市场还同时改变了初始持仓、空头额度和结算方式，这个分解只解释线性模型的输出。

种子 360 至 379 的结果已经查看。后续可在开发数据中分别检验空头额度、可卖余额与保证金占用的表示方式，预先固定指标与规则，另留未查看种子复核。未来的模型可直接读取上述 X、Y。现阶段没有训练神经网络，也没有验证真实市场预测能力。

## 13. 为什么原模型从不预测买入？

第 12 节有一个值得复验的异常。无做空股票训练中，可卖量主要来自已有持仓。进入允许做空的市场后，哪怕账户净头寸为零，只要规则允许净空 100 份，账户也可能显示可卖 100 份。模型容易把做空许可误读成已有大量头寸。为检验这个解释，[account_study.py](account_study.py) 固定股票模型，只改变它看到的数值。

### 运行与复查

```bash
python account_study.py --quick --output results/account_check
python account_study.py --save-runs --output results/account_study
python replay.py results/account_study/runs/account-contract-400
python -m unittest discover -s tests -v
```

程序独立生成数据，无需先运行第 12 节。请使用新目录。快速模式只用 3 个训练种子和开发种子 390、391，适合验证代码。正式模式重建第 12 节多规则训练所选的 12 条股票轨迹，逐项核对过 8,640 条训练样本的原输入和方向标签。测试使用 400 至 419 号种子，各运行 4 个场景，每条轨迹只用时点 80 至 99 的 240 条决策，共 19,200 条。默认只保留分析文件，`--save-runs` 另保留 92 组逐笔文件。可以用 `--no-plots` 跳过画图。

[设计文件](example/accounts/design.json)先于正式测试生成。主指标是同一种子下类期货原模型的 Brier 分数减去联合拆分后的 Brier 分数，正数表示误差下降。其余比较用于解释结果。每个种子有一条完整路径，95% 区间按种子配对重采样 5,000 次，未计入重新训练的变动。

### 对照组如何构造

| 版本 | 模型可见的账户信息 |
|---|---|
| `original` | 沿用第 12 节，单独记录空头上限的同时，可卖量也含此上限。冻结总额含挂单冻结和持仓保证金。 |
| `sell_split` | 从可卖量中扣除制度允许的空头上限，得到净头寸减去挂单预留卖出量。该值可以为负。保留空头上限列。 |
| `margin_split` | 将挂单冻结、持仓保证金分开，提供扣除挂单冻结后的账面现金。该余额仍含保证金，不能用于验资。 |
| `joint` | 同时采用以上两项变换。 |
| `plain` | 延续第 12 节去掉规则和直接派生量的 15 列对照，在同样的股票样本上单独拟合。 |

持仓和可卖数量按当前价折算，金额均除以个人初始权益。前四组共享同一组均值、标准差和岭回归系数，使用完全一致的决策、成交与市场轨迹。训练股票没有做空额度和持仓保证金，因此四组训练矩阵数值完全相同。新增的持仓保证金占比 `x_margin_used` 在训练集恒为 0，学习到的系数也为 0。本实验只能检验已有权重对账户字段变化的反应。市场引擎的真实可用资金和卖出上限始终按原规则计算。

### 复验发现

![同批类期货申报在原模型、联合拆分和无规则对照上的混淆矩阵](example/accounts/accounts.png)

| 类期货，4,800 次决策 | 准确率 | Brier，越低越好 | 识别买入 / 1,372 | 识别卖出 / 1,424 |
|---|---:|---:|---:|---:|
| 原字段 | 40.06% | 0.8718 | 0 | 1,154 |
| 仅拆可卖量 | 42.96% | 0.7226 | 680 | 206 |
| 仅拆保证金 | 40.25% | 0.8656 | 0 | 1,126 |
| 联合拆分 | 41.81% | 0.7462 | 713 | 144 |
| 去掉规则及派生量 | 48.60% | 0.6331 | 699 | 375 |

**可卖量的计算方式影响了方向判断。** 单独拆开可卖量后重新出现买入预测，单拆保证金时仍没有买入预测。[线性得分分解](example/accounts/contributions.csv)显示，可卖量这一列对平均买入减卖出得分的贡献从约 −1.621 变为 +0.182。这个量位于截断和归一化之前，不能当作概率或经济因果效应。

**买卖识别仍然失衡。** 联合拆分后类期货 Brier 在 20 个种子均下降，平均下降 0.1257，95% 区间为 0.1053 至 0.1474。准确率平均提高 1.75 个百分点，区间为 −0.33 至 3.75 个百分点。此时 1,424 次实际卖出中有 653 次被预测为买入。联合拆分的 Brier 在 20 个种子中均差于只拆可卖量，也均差于去掉规则及派生量的对照。尚不能认定新表示已经解决跨市场迁移问题。

**其他市场提供了对照。** 两组禁止做空的股票场景中，前四种表示给出相同的预测。允许做空的股票上，联合拆分的 Brier 由 0.8270 降至 0.5805，去掉规则及派生量为 0.5816，两者差异的区间跨零。类期货市场还改变了初始头寸和结算方式，不能从这里单独识别杠杆效应。

**进一步按决策前净头寸复核。** 在查看主结果后，追加了[头寸分组](example/accounts/position_confusion.csv)。联合拆分将 653 次类期货卖出误判为买入，其中 575 次发生在净空头账户。净多头的 696 次卖出中有 572 次被判为无方向。两类账户的常见误判不同。该分组是事后探索，尚未用独立数据复核。

### 文件与下一步

- [逐次运行](example/accounts/runs.csv)共 9,200 步、31,424 笔成交，逐步回放的现金与净头寸最大偏差均为 0。[汇总](example/accounts/summary.csv)给出整体和四种策略各自的准确率、类别召回、预测占比及 Brier。召回率按种子先算再平均，[混淆矩阵](example/accounts/confusion.csv)合并所有计数后按实际类别分行计算。
- [配对表](example/accounts/paired.csv)中的 `new` 和 `old` 标明比较对象。Brier 改善取旧值减新值，准确率和召回改善取新值减旧值。准确率以百分点计，召回改善为比例差。
- 本地生成的 `account_inputs.npz` 含原始输入、联合拆分、去掉规则三组矩阵及冻结参数，`Y_train` 和 `Y_evaluation` 只存方向。复验行序与 `predictions.csv` 一致，后者记录每次决策的真实方向及五组预测概率。`diagnose()` 从磁盘读回矩阵并重建五组预测，核对通过才写出混淆矩阵和得分贡献。每个种子的分数见 `scores_by_seed.csv`。
- 400 至 419 号种子已查看。后续应在开发数据里固定策略与持仓分组，分别核对继续加空、买入平空、卖出减多的方向错误。预先固定买卖两类的评价标准并另留新种子，保留无规则对照。当前仍为合成市场及线性模型实验。
