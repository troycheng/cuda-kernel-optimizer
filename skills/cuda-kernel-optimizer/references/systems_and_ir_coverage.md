# 系统层与中间表示

瓶颈不一定在 kernel。分析完整 workload 时，应先根据时间占比和可移除上限判断层级，再决定是否深入到 Triton IR、PTX 或 SASS。

## 系统层检查

- CPU launch、Python 或框架调度；
- host-to-device / device-to-host 传输；
- kernel 间空隙、同步和 stream 依赖；
- allocator、数据准备、I/O 和预处理；
- 多 GPU 通信、拓扑和负载不均；
- batch、queue、cache、路由和服务依赖；
- 共享宿主机上的频率、温度和其他进程干扰。

Nsys 可查看 launch、系统调用和 GPU 时间线。本地解析器保留同一份 [Nsys SQLite 报告](https://archive.docs.nvidia.com/nsight-systems/2026.2/AnalysisGuide/index.html#sqlite-schema) 的 kernel 起止时间，方便区分串行和重叠；不能把两份报告的时间戳直接对齐。PyTorch Profiler 可关联框架算子和 CPU/GPU 事件；`execution_map.py` 的时间覆盖计算使用 PyTorch 完整事件，不从时长推断瓶颈。

## 编译与 IR

Triton 或 CUDA 候选可按需要检查：

- 高层算子和 shape-specialization；
- Triton TTIR/TTGIR/LLVM IR；
- PTX；
- cubin 与 SASS。

`compiler_evidence.py` 读取显式冻结的阶段产物；`sass_check.py` 对显式 binary 做受控反汇编。两者只提取事实，不触发 workload 构建，也不选择需要优化的 kernel。

不同层之间需要可追溯关联：源码变体、编译参数、产物摘要、kernel 名称、dispatch shape 和运行结果必须指向同一个 Experiment。只看到某条指令或某个 IR 形态，不能证明它是主要瓶颈或带来完整 workload 收益。

要确认生产路径是否融合，先找同一编译变体的 lowered/generated code 或编译器的规则命中记录，再核对实际 dispatch。源码、符号表里的名字和整个 binary 的 opcode 计数，都不能证明目标 kernel 执行过某项优化。

对 TorchInductor，优先读已有的 `tlparse` 报告：[Provenance Tracking](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/user_guide/torch_compiler/torch.compiler_inductor_provenance.md) 可沿输入图、post-grad 图追到生成代码。已有 trace 含映射时，可用 `tlparse <log> --inductor-provenance` 查看。没有映射不等于没有融合；仅当这个疑点会改变决定，且部署版本支持时，才在匹配的编译运行中启用 `TORCH_TRACE` 和 `INDUCTOR_PROVENANCE=1`。编译映射不能代替运行记录，trace 可能含模型源码，留在本地分析。

## 知识覆盖

`knowledge_query.py` 可按精确 GPU、CUDA、框架、claim layer 和观测查询 `references/knowledge/cards.json`。返回的机制卡用于补充检查点和反例，不是完整候选列表。空结果不限制 ChatGPT 从源码和实测证据中提出新方向。
