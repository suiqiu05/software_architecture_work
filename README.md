# software_architecture_work

软件体系结构课程作业仓库。当前包含一个子项目：

- **`ai-mape-k-controller/`**：基于 MAPE-K 控制环的 Kubernetes 弹性伸缩控制器对比实验平台。

---

## ai-mape-k-controller

用一套可复现的仿真实验，横向对比四类控制器在**同一段流量**下的表现：

| 控制器 | Monitor | Analyze | Plan | 在线学习 |
|---|---|---|---|---|
| `Static` | ✔ | ✗ 无预测 | 按峰值固定预留 | ✗ |
| `HPA` | ✔ | ✗ 无预测 | K8s 原生比值控制律 + 稳定窗口 | ✗ |
| `NoAI-MAPE` | ✔ | 指数平滑 + 线性趋势外推 | 阈值规则 + 固定安全余量 | ✗ |
| `AI-MAPE` | ✔ | 在线集成预测（Hedge，4 个基预测器） | 分位数上界 + 自适应安全边际 + 迟滞防抖 | ✔ |

> 说明：`AI-MAPE` 的 "AI" 指**运行在控制环内部的本地在线学习算法**（毫秒级、不依赖外部服务、无需 API Key）。
> 大模型（`llm_advisor.py`）只作为低频顾问，负责实验前推荐参数与实验后生成结论报告，不参与实时决策。

### 目录与模块

| 文件 | 作用 |
|---|---|
| `main_exp.py` | 实验总调度：预生成流量 → 进程池并行跑四组 → 统一评估 → 自动出图 |
| `knowledge.py` | MAPE-K 的 **K**：SLO/系统常量、观测与决策数据结构、历史时序与在线模型状态 |
| `monitor.py` | **M** 环节 + 被管系统仿真（M/M/N 排队近似算 p95 时延、CPU、错误率） |
| `analyze.py` | **A** 环节：启发式分析器 vs 在线集成分析器，以及 RMSE / MAPE 等误差度量 |
| `plan.py` | **P** 环节：四类规划器，把分析结论转成副本数决策 |
| `execute.py` | **E** 环节：仿真执行器 / kubectl 真实集群执行器（同一接口） |
| `controller_pool.py` | 四组控制器的封装与统一接口 `observe()` / `decide()` |
| `traffic_generator.py` | 8 种负载形态 + composite 组合 + CSV 流量回放（含阿里云 PTS 导出适配） |
| `traffic_source.py` | PTS/外部 CSV 解析、时间轴校验、缺口处理与双向重采样 |
| `workload_features.py` | LLM 因果/全量流量特征提取 |
| `strategy_card.py` | 结构化策略候选、安全参数钳制、去重与选择门槛 |
| `evaluator.py` | 采集服务质量（SLO 违反率、p95）、资源成本、预测误差并落盘 |
| `visual_compare.py` | 输出 `comparison.png`（四组叠加对比）与 `forecast_error.png`（预测误差专项） |
| `webui.py` + `web/index.html` | 零第三方依赖的 Web 操作控制台（标准库 `http.server`） |
| `llm_advisor.py` | 可选的大模型顾问（OpenAI 兼容协议，无 Key 自动降级） |
| `bootstrap.py` | 运行环境自举：注入 `sys.path` + 依赖预检，缺失时给出修复指引 |
| `jsonutil.py` | 严格 JSON 序列化：把 `NaN` / `Infinity` 转为 `null`，保证浏览器可解析 |
| `pack.py` / `pack.bat` | 一键打包成不含任何本机路径的 zip |
| `setup_env.*` / `run.*` / `webui.bat` | 一键建虚拟环境、跑实验、开控制台（Windows / Linux 均提供） |
| `k8s/` | `demo-app.yaml`、`hpa.yaml`、`rbac.yaml`：真实集群验证用清单 |

### 快速开始

Windows（双击即可）：

```
setup_env.bat      # 建 .venv 并安装 numpy / matplotlib
run.bat            # 跑默认实验（composite 形态 720 步 ≈ 60 分钟）
webui.bat          # 打开 Web 控制台 http://127.0.0.1:8765
```

Linux / macOS：

```bash
bash setup_env.sh
bash run.sh
python3 webui.py --port 8765
```

手动运行（已有 Python 3.9+ 与依赖时）：

```bash
python main_exp.py                              # 默认：composite 形态 720 步
python main_exp.py --profile burst --steps 600  # 单一形态
python main_exp.py --seed 7 --outdir results/run7
python main_exp.py --sequential                 # 关闭并行，便于调试
python main_exp.py --traffic-csv my.csv         # 回放真实流量
```

常用参数：`--profile`(steady/diurnal/burst/random_walk/staircase/ramp/oscillation/spike/composite)、
`--steps`、`--seed`、`--slo`、`--pod-capacity`、`--workers`、`--outdir`、`--no-plot`、`--llm`；
评分口径：`--slo-budget`（违反率预算，默认 5%）、`--w-quality`（默认 0.7）、`--w-cost`（默认 0.3）。

#### 接入外部真实流量（阿里云 PTS 导出）

做真实流量回放时，直接把 PTS 导出的 CSV 交给 `--traffic-csv`，无需手工改成内部格式：

```bash
python main_exp.py --traffic-csv pts_export.csv
python main_exp.py --traffic-csv pts_export.csv --src-step-seconds 1
```

- 内部格式 `step,arrival_rps`（一行一个控制周期）行为完全不变；
- 外部格式：自动跳过报告标题行定位表头，识别时间列与速率列（`RPS` / `QPS` / `TPS` /
  `请求数/s` / `平均RPS` 等），也支持 `请求数` 计数列（累计型自动差分）；
- 容错：逗号 / 分号 / 制表符分隔均可，编码支持 UTF-8(BOM) / GBK / UTF-16，无表头
  （首行即数据）也能识别；数值必须是完整数字，`2026-11-28 14:00:00` 这类时间串不会被
  截成 `2026`；
- 采样粒度优先由时间列推断，推断失败时用 `--src-step-seconds` 指定；1s 导出会按
  `--step-seconds`（默认 5s）取均值聚合，等价于“窗口内总请求 / 窗口时长”；
- 列名识别不了或有歧义时，用 `--traffic-column RPS` 显式指定流量列；仍失败时会报错
  并打印实际表头与候选数值列；
- `.xlsx` / HTML 报表会直接提示“请另存为 CSV”，不会被当成 CSV 解析出垃圾数据。

对外 API 与验收：

```python
from traffic_generator import load_alibaba_pts
sc = load_alibaba_pts("pts.csv")        # → TrafficScenario
sc.source_meta                          # 识别到的列 / 源粒度 / 重采样方向 / 跳过行数
sc.to_manifest("manifest.json")         # 溯源清单：来源口径 + 统计量
```

导入期强校验（**不静默通过**）：重复时间、时间倒序、负值、长缺口（间隔 > 源粒度×3）
一律抛 `ValueError`；源粒度比控制周期粗时插值**上采样**（10s 数据接 5s 周期 → 长度翻倍）。
回归用例：`python tests/test_pts_adapter.py`（11 例，无需 pytest）。

结果默认输出在脚本所在目录的 `results/`（不污染当前工作目录）：`comparison.csv/json`、
`trace_*.csv`、两张 PNG 与 `comparison` 指标摘要。

### 典型结果（默认参数，720 步）

| 控制器 | SLO 违反率 | 成本/千请求 | 平均副本 | 综合分 | 预测 RMSE@h=1 |
|---|---|---|---|---|---|
| Static | **0.56%** | 10.20 | 12.99 | **75.9** | — |
| K8s HPA | 8.06% | 6.27 | 6.87 | 22.3 | — |
| NoAI-MAPE | 11.25% | **4.66** | 5.42 | 30.0 | 60.03 |
| AI-MAPE | 3.33% | 7.37 | 8.58 | 42.3 | **51.09** |

**综合分口径**（0–100，越高越好，`evaluator.py`）：

```
quality    = 100 × clip(1 − 违反率 / SLO预算, 0, 1)      # SLO预算默认 5%
efficiency = 100 × (最低成本组成本 / 该组成本)            # 相对效率
composite  = 0.7 × quality + 0.3 × efficiency            # 权重可用 --w-quality/--w-cost 调整
```

两个指标先归一化到 0–100 再加权，避免"违反率(%) + 系数×成本/千请求"这种跨量纲裸加和
（成本项的绝对大小取决于 `pod_cost_per_step` 的标定值，换一个成本常数排序就会变）。

读法：

- **AI-MAPE** 用 3.33% 的违反率（NoAI 的 30%）、成本仅为 Static 的 72%，综合分 42.3，
  在三组**自适应控制器**里最高（HPA 22.3 < NoAI 30.0 < AI 42.3）；
  同视界（h=1）预测 RMSE 比 NoAI-MAPE 低 14.9%。
- **Static** 综合分最高（75.9），因为它的违反率接近 0；但它用 12.99 个常驻副本换来这个成绩，
  单位请求成本是 NoAI 的 2.19 倍。若按 5% 的 SLO 预算做**硬约束**筛选，仅 Static 与 AI-MAPE 达标，
  其中 AI-MAPE 成本最低（7.37 vs 10.20），是"达标前提下的成本最优解"。
- **稳定性**：以上排序在 `--seed 7 / 42 / 123 / 2024` 上完全一致（AI-MAPE 恒为 #2、
  恒为达标组中成本最低），结论不依赖单一种子。
- 四组在（违反率, 成本）平面上**互不支配**，构成一条 trade-off 曲线，因此任何排名都依赖权重选择，
  建议同时看 `--w-quality/--w-cost` 的敏感性，而不是只引用一个总分。

### 冗余预算：三个安全系数不能各自为政

AI-MAPE 的副本数由三个独立的安全系数共同决定，它们在代码里是**串联相乘**的：

```
needed = ceil( upper(≤1.5×point) × margin(1.05~1.35) / (pod_capacity × target_util(0.82~0.97)) )
```

三者单独看都合理（上界覆盖预测不确定性、边际补偿模型偏差、目标利用率留余量），但叠加后
最多可达理论需求的 **2.9 倍**。实测在 burst 段曾扩到 35 个副本，而当时需求仅约 14 个——
这部分冗余对 SLO 毫无贡献，纯属浪费（AI 成本一度是 NoAI 的 1.83 倍）。

为此 `AdaptivePlanner` 做了三件事：

1. **修掉一个真 bug**：`_adapt()` 的"止损"分支写的是 `margin × (2 − decay)`，即 ×1.015，
   方向与注释相反（本该回收却持续加码），且该分支绕过了 `margin_max` 钳制，使 margin
   一路涨到 1.745（比声明的上限 1.35 高 29%）。已改为 ×`decay` 并同样受上限约束。
2. **收紧目标利用率下限**：`target_util_min` 0.70 → 0.82。因为它与 margin 由**同一个反馈
   信号**（滚动违反率）驱动，同时压到极限等于对同一件事做了两次保守处理。
3. **加总冗余硬上限**：`max_overprovision=2.0`，所需副本不得超过"按当前观测算出的理论需求"
   的 2 倍。2 倍足以覆盖突发跃升的前瞻需求，同时截断复合放大失控。

效果（seed 42）：成本 8.54 → **7.37**（−13.7%），违反率 2.92% → 3.33%（+0.41 pp），
副本峰值 35 → 23。这是有意识的权衡——用 0.4 个百分点的质量换取近 14% 的资源节省，
且仍在 5% SLO 预算内。三个参数（`margin_max` / `target_util_min` / `max_overprovision`）
都可由 `llm_advisor` 在实验前建议调整。

### 适用边界：AI-MAPE 在什么时候才有优势

换 `--profile` 重跑同一套实验（`--steps 720`，seed 42），结论会明显变化：

| 流量形态 | Static 违反率 / 成本 / 综合分 | AI-MAPE 违反率 / 成本 / 综合分 | 差距 |
|---|---|---|---|
| `burst` 突发 | 0.00% / 15.60 / **80.1** | 8.06% / 12.45 / 12.6 | AI 大幅落后 |
| `spike` 尖峰 | 1.25% / 11.44 / 65.2 | 2.92% / 6.18 / 52.7 | AI 略逊（此形态 HPA 最优，75.1） |
| `diurnal` 昼夜周期 | 0.28% / 8.03 / 83.2 | 1.25% / **4.80** / 81.1 | **AI 几乎追平，成本省 40%** |

这解释了 adaptive 控制的本质边界：**预测能力只在"模式可学"时才有价值**。昼夜周期是可学习的，
突发和尖峰在上升沿之前没有任何先兆，等 Monitor 观测到时已经来不及——而副本冷启动还要
`startup_steps=2` 个周期，这段时间必然产生 SLO 违反。

因此写结论时建议这样表述，而不是只引用一个总分排名：

- **按帕累托前沿看**：四组在（违反率, 成本）平面上互不支配。AI-MAPE 的意义不是"全面最优"，
  而是把 trade-off 曲线向内推进——同等质量下更便宜，或同等成本下更稳。
- **按 SLO 预算硬约束看**：在 5% 预算内，AI-MAPE 是成本最低的一组（7.37 vs Static 10.20）。
- **按场景看**：可预测负载（diurnal）下 AI-MAPE 用 40% 更低的成本做到 1.25% 违反率，
  与 Static 的综合分只差 2.1 分；不可预测突发下则应配合预热副本池，而非依赖预测。

**对 Static 排第一的公平性说明**（这是答辩时最容易被追问的点）：

1. Static 的副本数由**整段流量的 p99 × 1.15** 算出，等于离线偷看了未来一个小时的峰值。
   真实部署时无从获得这个数字，在线控制器没有这个信息优势。这是它最强但也最"不公平"的地方。
2. 即便消除资源差异（`--static-replicas 8`，与 AI-MAPE 平均副本 8.58 相当），
   Static 仍以 2.92% / 6.27 / 51.5 胜过 AI-MAPE 的 3.33% / 7.37 / 42.3。
   说明它的优势**不只来自资源无上限**，更来自**副本常驻 = 零冷启动延迟**——这是物理优势，
   任何"观测后再扩容"的控制器都无法完全消除，只能靠预测提前量或预热池来缓解。

### 大模型：三种模式与公平性边界

大模型**不进控制环**：5s 实时控制始终由本地在线学习（Hedge 集成 + 自适应安全边际）完成，
控制周期内不发起任何网络调用。LLM 只在实验**开始前**被低频调用，负责策略选择；
`search` 模式的调用次数有硬上限 `1 + --llm-retries`，默认最多 2 次。

| 模式 | 行为 | 参数 |
|---|---|---|
| `off`（默认） | 完全不调用 LLM | `--llm-mode off` |
| `advise` | 单次提示，建议一组 margin / target_util / horizon | `--llm-mode advise` 或旧的 `--llm` |
| `search` | 每轮生成 2~4 个 `StrategyCard`，评估后限次反馈再提案 | `--llm-mode search --llm-candidates 3 --llm-retries 1` |

`search` 的流程（全部离线）：

1. `workload_features.py` 提取确定性流量特征（均值/分位/标准差、峰值比、趋势、波动率、
   变化点、自相关主周期与周期性强度、突发比例）；
2. LLM 一次返回 2~4 个结构化候选：`strategy_id`（固定枚举
   `steady_conservative` / `periodic_follow` / `burst_guard` / `conservative_fallback`）、
   `margin`、`target_util`、`horizon`、`rationale`、`risk_flags`；
3. 所有数值复用 `AdaptivePlanner.param_spec()` 的安全边界并钳制，越界值被夹回而非静默接受；
4. 用**同一段完整目标轨迹**依次只跑 AI-MAPE 候选（这一步必然看到未来，属离线评估），
   按「SLO 预算硬约束 → 综合分 → 成本」选优；**若无任何候选满足 SLO 预算，返回
   `no_compliant_candidate` 并回退默认 AI-MAPE，不会挑一个违反候选**；
5. 把选中的 StrategyCard 注入最终四控制器对比实验。

**公平性边界（重要，写结论时必须区分）**：

- `--llm-feature-mode full`：特征用整段轨迹，LLM **看到了未来**，只能做离线分析/上限评估；
- `--llm-feature-mode causal`（默认）：只表示 **LLM 的输入**不使用未来（仅前导窗口，默认
  前 20%，可 `--llm-prefix-steps` 指定）。它**不代表整个流程在线可用**——`search` 在候选
  比较阶段仍要用**完整目标轨迹**回放每个候选（`selection_visibility=full_target_replay`），
  因此 search 的定位是**离线策略优化器**，不能称为"在线可用"；
- 产物中 `online_claim_allowed` 恒为 `false`：search 与 advise 都不允许声称做了在线因果
  决策。项目里真正在线运行的是本地学习控制器，它与 LLM 无关。

LLM 只做**低频策略选择**，不负责逐周期数值预测——后者始终由本地在线学习完成。

**LLM 对在线预测器的影响方式**：`StrategyCard` 可选带 `ensemble_prior`（只允许
`last / ewma / holt / fourier_rls`，权重非负、自动归一化）与 `season_period`
（8~720 控制周期）。它只设置集成预测器的**初始权重与季节周期**，后续每个控制周期
仍由本地 Hedge 在线学习按真实损失更新；LLM 在控制周期内**不会被调用**，也不锁定权重。

**默认基线防护与接受门槛**：每次 `search` 都先评估「无 hints 的默认 AI-MAPE」并记为
`origin=default` 基线；每个候选（含基线）用 `--llm-eval-seeds` 个噪声种子（默认 3，
1~5）重复评估，聚合指标取中位数，SLO 合规要求至少 `ceil(seeds×2/3)` 次达标。
LLM 候选必须**同时**满足：合规次数达标、中位综合分 ≥ 基线 + `--llm-min-uplift`
（默认 0.5）、中位成本增幅 ≤ `--llm-max-cost-increase-pct`（默认 5%），才允许注入；
否则一律回退默认 AI-MAPE（`fallback_default=true`、`applied_hints={}`），不会挑
"最不差的 LLM"。LLM 候选按 `(margin, target_util, horizon)` 去重，去重后少于 2 组
不同参数即判失败。

> 这是**离线样本内搜索**：候选比较与接受判定都用完整目标轨迹回放，结论只对这段
> 回放流量的样本成立，不能声称在线可用。

**反馈式再提案（offline refinement）**：若某一轮 LLM 候选全部被门槛拒绝，会把
**紧凑评估反馈**（流量特征摘要、默认基线的 base/median 指标、每个被拒候选的参数与
base/median uplift、成本增幅、合规率、拒绝原因、当前门槛）交回模型，请它避开已试
参数再提一批。调用预算是硬上限：`--llm-retries`（默认 1，钳制 0~2），总轮数 ≤
1+retries；一旦某轮出现通过者立即停止，不做多余调用；达到上限仍无通过者则
`fallback_default=true`、`applied_hints={}`。跨轮会累计已见参数组合，重试轮不得
重复前轮候选；网络错误 / 无 Key / 非法 JSON 只安全回退，不会无限重试。反馈内容
不含 API Key、文件内容或原始轨迹。产物 `llm_strategy.json` / `llm_trials.json`
按 `rounds` 结构记录每轮候选、replicates、aggregate、acceptance、feedback_summary、
是否触发 retry，以及 `rounds_used` / `total_llm_calls`。

产物：`outdir/llm_strategy.json`（候选、选中策略、应用后参数、选择依据、模型名、
causal/full 模式、失败原因）、`outdir/llm_trials.json`（每个候选的试验指标）。
Key 永不写入任何产物。未配置 Key、超时、返回非法 JSON 或候选不合格时，自动回退默认
AI-MAPE 参数并照常完成实验（`fallback_default=true`）。

真实 DeepSeek 验证结果、反馈轮次效果和限制见
[`ai-mape-k-controller/VALIDATION.md`](ai-mape-k-controller/VALIDATION.md)。

### 可移植性

所有路径均由 `__file__` 推导，代码中不含任何绝对路径；`pack.py` 打包时排除 `.venv`、`results`、
`__pycache__`、`.git`，因此 zip 可直接拷到任意机器：解压 → `setup_env` 装依赖 → `run` 跑实验。

### 安全约定

API Key 只在运行时提供（Web 页面录入或环境变量 `AI_MAPE_LLM_API_KEY`），仅驻留进程内存，
不写入源码、结果文件或日志（展示一律脱敏）。不配置 Key 时全部功能照常可用。
