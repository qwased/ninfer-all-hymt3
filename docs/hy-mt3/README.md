# HY-MT3 / HYV3 文档与实验索引

HY-MT3-30B-A3B 在 NInfer 中以独立模型族 **HYV3**（`HYV3ForCausalLM`、`hy_v3`）实现。此目录收纳当前产品说明、真实负载工具和适配/性能工作的历史证据；它不是另一套模型实现或运行接口。

## 当前入口

| 目标 | 入口 |
|---|---|
| 模型几何、GGUF 转换、运行配置、KV/专家执行、已知限制和现有测量 | [产品文档](product/hyv3.md) |
| 复现真实翻译负载、参数映射和结果分析 | [工作负载套件](workload-suite/README.md) |
| 读取工作负载来源及使用限制 | [数据说明](workload-suite/data/README.md) |
| 核对 HYV3 与 llama.cpp 的数值语义 | [数值语义对照](reference/HY-MT3-30B-A3B-llama.cpp数值语义对照.md) |
| 查阅历史优化方向、判停和阶段结论 | [性能分析与报告](reports/)；后续修复以 [第八轮与项目现状修复复核（2026-12-26）](reports/review/HY-MT3-第八轮与项目现状修复复核-2026-12-26.md) 为基线；首次审阅见 [第八轮优化独立审阅](reports/review/HY-MT3-第八轮优化独立审阅-2026-12-26.md)；上一轮见 [第三轮算子优化独立审阅（2026-12-19）](reports/review/HY-MT3-第三轮算子优化独立审阅报告-2026-12-19.md) |
| **HY-MT3 APEX 接入入口（已归档）** | [归档交接](reports/implementation/HY-MT3-APEX接入2026-12-27handoff.md) · [已完成清单](reports/implementation/HY-MT3-APEX接入已完成2026-12-26.md) · [未完成与风险](reports/implementation/HY-MT3-APEX接入未完成与风险2026-12-26.md) · [产品文档](product/hyv3.md) · [跨架构编译报告](reports/measurement/HY-MT3-APEX-compact核跨架构编译验证2026-12-26.md)。新增 APEX-I-Mini / APEX-I-Compact 两个 artifact；转换、字节核对、compact 专家核、真实 artifact/engine 测试与显存实测均已完成；Compact/Mini 吞吐已测（2026-12-27，24 条真实负载、temp 0），翻译质量未测 |
| **HY-MT3 APEX 性能提升（2026-12-27 → 2026-12-30，已归档）** | [验收报告](reports/review/HY-MT3-APEX性能提升验收报告-2026-12-30.md) · [归档交接](reports/implementation/HY-MT3-APEX性能提升2026-12-29handoff.md) · [上一阶段交接](reports/implementation/HY-MT3-APEX性能提升2026-12-28handoff.md) · [计划（历史）](plans/HY-MT3-APEX性能提升计划-2026-12-27.md) · [共享专家并行层银行（No-Go）](reports/measurement/HY-MT3-APEX-共享专家并行层银行-2026-12-29.md) · [候选 7（No-Go）](reports/measurement/HY-MT3-APEX-router-tile8-候选7-2026-12-29.md) · [候选 8（No-Go）](reports/measurement/HY-MT3-APEX-residual-rmsnorm-候选8-2026-12-29.md)。基线刷新完成；2.2/候选 7/候选 8 均 No-Go；NVTX 可干预上界 <1% 仅记录；未改产品路径 |
| **下一轮性能优化（已收口）** | [当前交接](handoff.md) · [验收报告](reports/review/HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md) · [下一轮计划](plans/HY-MT3-APEX下一轮性能优化计划-2026-12-30.md) · [剩余优化空间评估](reports/analysis/HY-MT3-APEX-剩余优化空间评估-2026-12-29.md) · [N1 BF16 行复用（Go）](reports/measurement/HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md) · [N2 norm→q8 融合（Go）](reports/measurement/HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md) · [N3 route 分派插桩（No-Go）](reports/measurement/HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md) · [N6 收尾两制品 profile/回归](reports/measurement/HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md) · [N4 Q3_K gate/up 4-pair 资源检查（No-Go）](reports/measurement/HY-MT3-APEX-Compact-Q3K-gate-up-4pair资源检查-2026-12-31.md) · [N5 Q3_K prefill padded cp.async（Go）](reports/measurement/HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md) · [N5 Q6_K padded cp.async（No-Go）](reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md)。N1（IQ2 BF16 行复用非 12 宽/dense0）与 N2（两制品 D=2048 norm→q8 融合）已实测 Go 并采用；N3 实测 route 分派 host 耗时仅 ≤0.042% wall，判停不实施缓存；N6 两制品 24 条回归与轻量 nsys profile 已完成（IQ2 wall 23.873 s/decode 696.14，Compact 27.311 s/607.85，24/24 stop、active_kv_tokens=0、Graphs 24/16）；N4 Q3_K 4-pair 因 T=4 同占用档 spill（104 B stack、248/360 B spill），无 spill 需 4 blocks/SM，资源不闭合直接 No-Go；N5 第一项 Compact Q3_K prefill padded 128 B cp.async 完成探针/逐位/oracle/sanitizer/跨族编译/产品测试与 Compact 5×100 配对（Δwall −5.194%，5/5 胜，2σ 0.205%；Δprefill −19.336%；Δdecode +0.272% 稳定小幅退化已披露；IQ2 24 条回归/输出一致），Go 并封存 `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`；N5 第二项 IQ2 Q6_K padded 224 B cp.async 探针逐位/oracle/sanitizer 通过但 J16 decode 主核 0.00%（48/100 胜）、完整产品 −0.34%/+0.00%，J128 shared 104,960 B > 101,376 B，J64 async 替代 J128 sync 对 query +4.08%，判 No-Go、未接产品、补丁已还原，第三项 Q6_K J16 fixup 不启动；N4 D128 split cap 用户 2026-12-31 明确不做并关闭；验收补充已完成最终 N5 两制品轻量 profile、Compact 5×100 复跑（Δwall −5.222%，5/5，2σ 0.185%，Δdecode +0.171%）与两制品 24 条翻译质量盲评（deepseek1017，未见可归因于改动的系统性退化），详见验收报告 |
| **64-token KV 前缀缓存复评（2026-12-31）** | [当前构建复评报告](reports/measurement/HY-MT3-64token-KV前缀缓存当前构建复评-2026-12-31.md)：技术核验通过；IQ2 12 路 0→1 MiB wall −1.118%（5/5，2σ 0.286%）、Compact 8 路 −0.893%（5/5，2σ 0.367%）；旧 §6.4 严格门槛复核后仍 No-Go，按用户补充实用标准选 1 MiB；IQ2/Compact 标准启动脚本与部署配置默认 1 MiB，全局默认与 APEX-I-Mini 仍 0 |
| 查阅 2026-12-25 → 2026-12-26 第八轮结果 | [归档 handoff](reports/implementation/HY-MT3-第八轮优化2026-12-26handoff.md) · [收口报告](reports/implementation/HY-MT3-第八轮优化与收口报告-2026-12-26.md) · [首次独立审阅](reports/review/HY-MT3-第八轮优化独立审阅-2026-12-26.md) · [项目现状修复复核](reports/review/HY-MT3-第八轮与项目现状修复复核-2026-12-26.md)。P1/P4 可保留（cache 0、显式正数 `max_tokens`）；P5 1w ring 2→3 No-Go；P6a 有 1 MiB 性能收益信号，但原质量 No-Go 的 Q074 证据不成立，质量待重评，缓存保持 0 |
| 查阅 2026-12-23 → 2026-12-25 第七轮结果 | [第七轮归档 handoff](reports/implementation/HY-MT3-第七轮优化2026-12-25handoff.md) · [第七轮收口报告](reports/implementation/HY-MT3-第七轮优化与收口报告-2026-12-23.md)（P1–P4 无接受改动；P5 opt-in −1.029%） |
| 查阅 2026-12-22 → 2026-12-23 第六轮结果 | [收口报告](reports/implementation/HY-MT3-第六轮优化与收口报告-2026-12-23.md) · [归档 handoff](reports/implementation/HY-MT3-第六轮优化2026-12-23handoff.md)（D4b + P1 + R1 + Q1 + Q2；最终产物 `serve-q2.exe`） |
| 查阅 2026-12-19 算子优化轮次报告与交接 | [第一轮基线](reports/measurement/HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md) · [第二轮闭环](reports/implementation/HY-MT3-第二轮算子极限优化与审阅闭环报告-2026-12-19.md) · [第三轮报告](reports/implementation/HY-MT3-第三轮算子探针与门控优化报告-2026-12-19.md) · [真实负载与盲测交付](reports/measurement/HY-MT3-第三轮真实负载与盲测交付报告-2026-12-19.md) · [第四轮交接（已终止）](reports/implementation/HY-MT3-第四轮优化与终止2026-12-19handoff.md) |
| **本机极限优化评估** | [下一步评估与建议（2026-12-22）](reports/review/HY-MT3-本机硬件性能极限评估与下一步建议-2026-12-22.md) · [compact 归因与候选假设（2026-12-22）](reports/analysis/compact-expert-归因与候选假设-2026-12-22.md) · [评估会话 handoff（已归档）](reports/review/HY-MT3-本机极限评估2026-12-22handoff.md) · [第五轮交接（已归档）](reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md) · [第五轮计划 v7（历史）](plans/HY-MT3-30B-A3B-第五轮优化计划-2026-12-19.md) |
| **第六轮实施报告** | [第六轮优化与收口报告](reports/implementation/HY-MT3-第六轮优化与收口报告-2026-12-23.md) · [R1 非逐位快路数值报告](reports/implementation/HY-MT3-FP32权重D2048-norm快路实施与数值报告-2026-12-23.md) |
| 查阅归档文件清单 | [MANIFEST.csv](MANIFEST.csv) |

新工作以产品文档记录当前可用行为，以测试套件和同机、同负载配对测量支撑性能结论。旧计划、报告和实验结果仅作历史证据；除非重新验证，不代表当前代码或当前默认配置。

## 内容分类

- `product/`：唯一当前 HYV3 产品说明。模型行为、支持状态和当前测量以此为入口；历史细节不在此另建平行“最终版”。
- `workload-suite/`：可复用的回放/录制工具、配置和脱敏后的验证产物（真实翻译负载不随仓库分发，需自行在 `data/` 准备），是当前性能复测入口。`runs/` 是运行输出目录，不纳入版本控制。
- `reference/`：数值语义对照、SGLang 外部基线资料和启动示例。SGLang 部署参数及 llama.cpp 的 Q4_K_M 调优属于外部/旧版本对照，不是 NInfer 的当前运行规范。
- `plans/`：阶段性适配、运行和调优方案，作为决策背景保留；部分方向已实施、判停或回退。**第五轮计划（2026-12-19 v7）已按[执行审计](reports/review/HY-MT3-第五轮优化计划执行审计-2026-12-20.md)收口；第六轮（2026-12-22 → 2026-12-23）已收口，见[收口报告](reports/implementation/HY-MT3-第六轮优化与收口报告-2026-12-23.md)；第七轮（2026-12-23 → 2026-12-25）已收口，见[归档 handoff](reports/implementation/HY-MT3-第七轮优化2026-12-25handoff.md)；第八轮（2026-12-25 → 2026-12-26）已收口，见[归档 handoff](reports/implementation/HY-MT3-第八轮优化2026-12-26handoff.md)。APEX 接入已收口并归档为 [HY-MT3-APEX接入2026-12-27handoff.md](reports/implementation/HY-MT3-APEX接入2026-12-27handoff.md)；APEX 性能提升（2026-12-27 → 2026-12-30）已收口归档，验收见 [HY-MT3-APEX性能提升验收报告-2026-12-30.md](reports/review/HY-MT3-APEX性能提升验收报告-2026-12-30.md)，归档交接为 [HY-MT3-APEX性能提升2026-12-29handoff.md](reports/implementation/HY-MT3-APEX性能提升2026-12-29handoff.md)；当前在行工作是 [下一轮性能优化计划](plans/HY-MT3-APEX下一轮性能优化计划-2026-12-30.md)，执行账本为 [handoff.md](handoff.md)。** 不要仅凭计划中的旧阶段状态继续施工，应先核对相应报告和当前代码。
- `reports/`：分析、实施、测量和审阅的历史记录。报告可能包含已判停或回退的候选，实施报告不自动意味着相关改动仍在当前版本中。
- `data/`：原始测量、探针和运行档案。该目录按 `.gitignore` 排除，不随文档提交；`MANIFEST.csv` 可用于查看归档清单。复现时遵守数据说明中的使用限制。

## 仍适用的通用工程合同

HYV3 复用 NInfer 的通用 artifact、GGUF、分页 KV、资源调度、算子和服务路径。对这些路径的改动仍遵守仓库的工程规则，并阅读对应权威文档：

- [Engine 架构](../maintainer/engine-architecture.md)
- [Paged KV](../maintainer/paged-kv-cache.md) 与 [资源调度/上下文缓存](../maintainer/resource-scheduling-and-context-cache.md)
- [Op 开发、数值验证与性能证据](../maintainer/op-development.md)
- [GGUF 格式](../gguf.md)、[权重转换](../weight-conversion.md)
- [Windows 构建](../build-windows.md) 与 [设备配置](../device-profiles.md)

全仓的模型、平台和验证要求见 [`AGENTS.md`](../../AGENTS.md) 与 [`CONTRIBUTING.md`](../../CONTRIBUTING.md)。本索引不替代这些当前合同，也不建议从总 README 或 `docs/README.md` 移除其他产品文档。

## 数据与归档约定

- `MANIFEST.csv` 是脱敏后的归档文件清单（仅保留分类、归档相对路径、状态、大小和修改时间），不是当前产品事实来源。
- 本公开分支已脱敏：文档与配置中的 `<repo>`、`<workspace>`、`<user-home>`、`<wsl-*>` 等为占位符；真实翻译语料与录制请求原文不随仓库分发。
- `data/` 中的原始测量记录不改写；需要引用时优先链接到有解释和结论的报告，而不是复制原始输出。
- `reports/review/_history/` 中的备份草稿仅供历史对照，不作为当前建议。
- 新的当前产品事实更新 `product/hyv3.md`；新的测量结论写成有条件、有基线的报告，并从本索引添加入口。阶段性方案和判停/回退记录保留为历史，不并列维护多个当前计划。
- 真实翻译负载可能含有受限文本，按 [数据说明](workload-suite/data/README.md) 管理，不应将其当作可公开再分发的数据集。
