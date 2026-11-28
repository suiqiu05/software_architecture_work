# AI-MAPE-K 最终验证报告

## 验证范围

本次验证针对最新 `main` 中的以下能力：

- 阿里云 PTS 导出数据离线导入；
- LLM 因果流量特征与结构化策略卡；
- 默认 AI-MAPE 基线；
- 3 个 plant/monitor 噪声种子的稳健评估；
- SLO 合规率、base/median 收益和成本接受门槛；
- LLM 反馈式再提案；
- Hedge 初始权重与 Fourier 季节周期先验；
- 无 Key、非法输出、无合格候选时的安全回退。

真实的 PTS 发压、Prometheus 监控和 Kubernetes 闭环不在本次验证范围内。

## 自动化测试

```text
python -W error::ResourceWarning -m unittest discover -s tests -v
```

结果：**56 项测试全部通过**。

## 真实 DeepSeek 验证

- 验证日期：2026-11-28
- 模型：`deepseek-chat`
- 流量：`diurnal / burst / spike / composite`
- 种子：`42 / 123`
- 每段流量：720 个控制周期
- LLM 输入：causal 前 144 步
- 每轮候选：3
- 最多搜索轮数：2

| 流量 | 种子 | 轮数 | 选中策略 | 综合分变化 | 成本变化 | SLO违反率变化 |
|---|---:|---:|---|---:|---:|---:|
| diurnal | 42 | 2 | periodic_follow | **+9.93** | -0.72% | -0.69 pp |
| diurnal | 123 | 2 | steady_conservative | **+17.25** | -6.15% | -1.11 pp |
| burst | 42 | 2 | 安全回退 | 0.00 | 0.00% | 0.00 pp |
| burst | 123 | 2 | 安全回退 | 0.00 | 0.00% | 0.00 pp |
| spike | 42 | 1 | periodic_follow | **+12.27** | -2.49% | -0.83 pp |
| spike | 123 | 1 | periodic_follow | **+8.23** | -1.92% | -0.56 pp |
| composite | 42 | 2 | 安全回退 | 0.00 | 0.00% | 0.00 pp |
| composite | 123 | 2 | periodic_follow | **+0.37** | -2.04% | 0.00 pp |

汇总：

- 5 次综合分提升；
- 0 次负收益；
- 3 次安全回退；
- 6 个案例使用第二轮反馈；
- 其中 3 个案例在第二轮成功获得可接受策略；
- 8 组搜索共调用模型 16 次，约 17,293 tokens，模型调用耗时约 22.4 秒。

## 反馈再提案效果

第二轮成功案例的首轮与第二轮收益对比：

| 案例 | 首轮最佳 base uplift | 第二轮 base uplift | 第二轮中位 uplift |
|---|---:|---:|---:|
| diurnal / 42 | -4.21 | +9.94 | +10.16 |
| diurnal / 123 | +9.83（中位 -4.52） | +17.34 | +2.08 |
| composite / 123 | -1.04（中位 +3.13） | +0.58 | +0.72 |

这说明拒绝原因反馈确实能帮助模型避开不合格参数并生成可接受策略。

## 策略先验验证

真实模型生成的获胜策略中已出现受控的预测器先验，例如：

```text
diurnal / 42:
periodic_follow
ensemble_prior = Fourier 70%, EWMA 20%, Holt 10%
season_period = 144

composite / 123:
periodic_follow
ensemble_prior = Fourier 75%, EWMA 25%
season_period = 8
```

先验只影响初始 Hedge 权重和 Fourier 周期；运行期间仍由本地上线学习更新。

## 安全与公平性结论

- 默认 AI-MAPE 始终作为候选基线；
- 最终实验只使用 base seed，因此 base seed 也必须独立通过收益和成本门槛；
- 所有 LLM 策略必须使用同一段流量、相同噪声种子进行比较；
- 无可接受策略时回退默认参数，不会选择“最不差的 LLM”；
- 搜索仍使用完整目标轨迹比较候选，`online_claim_allowed=false`；
- 本报告只能证明离线样本内优化有效，不能证明在线因果增益；
- API Key 未写入任何结果文件。

## 结果文件

本地复验产物位于：

```text
results/llm_feedback_validation_20261128/validation_report.csv
results/llm_feedback_validation_20261128/validation_report.json
```

这些文件被 `.gitignore` 排除，可由相同参数和新的 API Key 重新生成。
