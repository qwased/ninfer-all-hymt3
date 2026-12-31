# HY-MT3 本次会话 handoff：本机性能极限评估（2026-12-22，已归档）

> 归档时间：2026-12-22 22:00 +08:00，由[本轮交接](../../handoff.md)接替。该轮结论已被下一轮采纳的部分：D4b 是 null experiment（未被证伪）；非逐位边界经用户批准后可用于提速。
> 用途：本文件是本次会话的独立交接记录，保存核对过的事实、判断、待办和停止条件，避免后续上下文压缩后把旧计划状态误当成当前状态。完整评估见[本机硬件性能极限评估与下一步建议](HY-MT3-本机硬件性能极限评估与下一步建议-2026-12-22.md)。
>
> 本次只做只读核对和文档整理；没有改动 HYV3/NInfer 源码、运行新 GPU benchmark、重编译或改写原始测量数据。进入本次会话前工作树已包含多处未提交改动；这些既有改动均予保留。

## 当前状态

- 仓库分支为 hymt3，HEAD 为 1e4694534。仓库中已有第五轮计划 v7、现行 handoff、2026-12-20 第五轮执行审计以及 2026-12-19 r3 profile 和第五轮 D4b 归档。
- 本机目标卡为 RTX 5070 Ti 16 GB（sm_120a），Driver 621.47，CUDA Toolkit 13.3.33，Windows WDDM。会话核对时 GPU 空闲：30°C、11 W、23 MiB、0% 利用率。该空闲状态不是性能结果，本会话没有重跑性能测量。
- 目标 workload 是 HY-MT3-30B-A3B IQ2 artifact 的 12 路真实翻译回放，配置为 INT8 KV、31,232 KV tokens、2,048-token prefill chunk、每轮一次 decode/prefill 调度、device experts；100 条 temp 0 回放是第五轮的端到端主测量。
- 原始 workload 和 profile/ABAB 数据位于 docs/hy-mt3/data 下，本地忽略、不随普通文档提交；引用时优先使用解释报告，勿把真实翻译原文复制到新文档或公开提交。

## 已核对的结论

1. **不能据现有数据宣称已达到 RTX 5070 Ti 的硬件极限。** 当前实现已有大量实测优化，但“已接近极限”不是本轮数据证明的结论。现有 profile 识别了热点，仍有内核利用率差异、WDDM 调度成本和未验证方向；本机空闲状态也不回答这些问题。
2. **第五轮的 3.0% 目标目前没有已批准、已通过门禁的候选路径。** D1a、D2、D3 的最终探针均未给出可采纳的正净收益；D1b（非逐位）和 P1（third_party IQ3_S 路线）未获批准、未探测。D4b 只覆盖约 0.5–0.6% 的潜在 end-to-end 收益。
3. **D4b 的 kernel 方向没有被证伪，产品集成和验证无效。** 独立 T=9–12 probe 显示局部 kernel 提速 28.17–33.45%，输出逐位一致；但 spike 没模拟真实 ggml_bridge.cu 的模板定义可见性。当前 ninfer-serve.exe（SHA-256 86299FC7…AA2E）没有 q8_singlepass 符号，nsys 也确认仍调用旧 jobs_kernel。源文件 ggml_vec_q8_0.cu 有未提交候选代码，但真实产品没有运行它。
   审计中报告通过的核心单测、HYV3 测试和 sanitizer 均使用缺少该符号的 binary，不能作为新 kernel 的正确性或安全性证据；4 个其他家族的 real-artifact 测试因未配置 artifacts 而跳过。
4. **现有 D4b ABAB 是 null experiment，不是新核的端到端性能结论。** 5 对 100 条回放的 wall 差为 -0.063%、+0.183%、+0.034%、-0.053%、-0.107%，配对中位 -0.053%；A/B 两臂都跑旧核。summary 的 output_diffs 9–16 指输入请求运行间的输出长度/finish 字段差异，不是文本逐字 diff；decode 字段为 null，因为脚本读错 counter key。未来重测前要修正报告口径和 harness。
5. **当前 r3 profile 的主要机会按请求类型不同。** 100 条目标回放的 graph/step kernel 账本中 compact experts 占约 44.74% 的 all-graphs kernel time；D128 attention+reduce 约 10.88%，Q6_K MMQ+fixup 约 10.28%，shared/Block0 BF16 GEMV 约 10.91%，D4b Q8_0 旧核约 3.02%。Prefill eager profile 中 IQ2_S 约 34.84%、IQ3_S 约 11.61%、Q4_K 约 8.06%。这些是 profiler 归因份额，不是可相加的 wall 收益。

## 推荐续接动作

### A. 先把 D4b 的既有候选正确闭环

若要保留本地可用的逐位收益，按一个明确的小 Issue/任务修正集成声明：优先评估在 ggml_bridge.cu 的实际调用点声明 Q8_0 显式特化，避免先改共享头并触发一批无关 TU 重编；实际编译范围和 wall 时间须现场记录，不能把约 26 分钟估值当实测。

进入真实负载前需满足：

- 最终 serve 和测试 binary 中能找到 q8_singlepass kernel/特化符号；
- Nsight Systems 在真实 9–12 列路径观察到新核确实被调用；
- Q8_0 vector row 的数值测试、相关 HYV3 real-weight/oracle 检查和适用 sanitizer 真正运行到新核；再覆盖所有使用共享 GGUF vector 机制的模型家族/构建合同；
- 修正 ABAB harness 的 counter 名称并保留原始逐次结果，检查两臂输出 token 数与完成条件；随后按相同 artifact、输入和配置完成至少 5×100 条配对 wall。

判定边界：预期端到端收益约 0.5–0.6%，与第五轮 3.0% 验收分开报告。若新核未实际调度、数值检查失败或配对 wall 没有可信改善，关闭/撤回候选；不要引用旧的 null ABAB 代替有效结果。第五轮 v7 §2.4b/§5 的重编止损门需要随继续该工作而明确更新。

### B. 再决定是否开启下一条性能路线

- 若目标仍是 12 路总吞吐，优先围绕 compact expert 的当前 44.74% profile 占比做一次新的、有限范围瓶颈归因。D3 的 heat/cold 分桶已经实测为退化，不得换名重扫；先确认当前实现下真实 T/pair 分布、SM/L1/指令或访存瓶颈，再写出一个能被单独反驳的不同假设。
- 若目标改为长 prompt/TTFT，单独研究当前输入分布下的 prefill IQ2_S 矩阵专家路径；旧 J=64/J=8 结论和旧 24-request profile 不得当作新路线收益。先取得目标 workload 下的 route/tile 计数及 NCU 归因，再选一个候选。
- 若必须继续冲第五轮 ≥3.0%，应先明确批准和质量边界。D1b 涉及非逐位 FP32/FP64 数值路径及语义质量门；P1 涉及 third_party 修改、跨平台回归。计划表中的折算值是估值，不能算已经存在的 3% 路线。
- WDDM gap 与 D128 也只能作为已知待核方向。旧 profile 的 gap 百分比和 2026-12-17 的 D128 空 CTA 估算不等于最新 100 条无 profiler wall 证据；没有新的可行假设时不要直接写产品实现。

## 交接后状态

- 新的最终总结和建议：[HY-MT3 本机硬件性能极限评估与下一步建议](HY-MT3-本机硬件性能极限评估与下一步建议-2026-12-22.md)。
- 当前第五轮计划：[第五轮优化计划（v7）](../../plans/HY-MT3-30B-A3B-第五轮优化计划-2026-12-19.md)。
- 当前第五轮原始 handoff：[第五轮优化 handoff](../implementation/HY-MT3-第五轮优化2026-12-20handoff.md)；其中“compile/link spike 通过”的表述应结合 [第五轮执行审计](HY-MT3-第五轮优化计划执行审计-2026-12-20.md) 理解，真实桥接 TU 的单 TU 隔离并未通过。
- 本会话下一步只需维护本 handoff 和建议报告；代码执行、耗时构建或新 GPU benchmark 均不在本轮交付内。
