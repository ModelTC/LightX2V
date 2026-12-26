# LightX2V tools

## Checkpoint tools · 权重工具

Choose a task under [`convert/`](convert/). Read its Skill for examples and model-specific steps. Run scripts from the repository root with `--help` to see options.

在 [`convert/`](convert/) 下按任务选择工具。示例和模型特有的处理方法见对应 Skill。从仓库根目录运行脚本，加 `--help` 查看参数。

| Task | 中文 | Script · 脚本 |
| --- | --- | --- |
| [Map checkpoint keys](convert/map_keys/SKILL.md) | [权重键名映射](convert/map_keys/SKILL_ZH.md) | [map_wan_dit_keys.py](convert/map_keys/map_wan_dit_keys.py) |
| [Merge LoRA adapters](convert/merge_lora/SKILL.md) | [合并 LoRA](convert/merge_lora/SKILL_ZH.md) | [merge_lora.py](convert/merge_lora/merge_lora.py) |
| [Quantize weights](convert/quantize/SKILL.md) | [权重量化](convert/quantize/SKILL_ZH.md) | [Wan DiT](convert/quantize/quantize_wan_dit.py) · [H3 DiT](convert/quantize/quantize_minimax_h3_dit.py) · [H3 Video VAE](convert/quantize/quantize_minimax_h3_vae.py) · [H3 Text](convert/quantize/quantize_minimax_h3_text.py) |
| [Split weights by block](convert/shard/SKILL.md) | [按 Block 分片](convert/shard/SKILL_ZH.md) | [shard_weights.py](convert/shard/shard_weights.py) |
| [Export dummy metadata](convert/export_dummy_meta/SKILL.md) | [导出 Dummy 元数据](convert/export_dummy_meta/SKILL_ZH.md) | [export_dummy_meta.py](convert/export_dummy_meta/export_dummy_meta.py) |

## 性能工具导航

进行性能分析、benchmark 或优化前，先从以下正式入口查找可复用工具，阅读相关目录的 AGENTS 和 README，并按当前实现核对输入、输出与支持边界。

| 任务 | 入口 |
|---|---|
| 真实函数/模块采集、计算量关联与性能分析 | [Profiler 指南](profile/AGENTS.md) · [接口与指标](profile/README.md) |
| Benchmark 与计算量 | [Benchmark 指南](benchmarks/AGENTS.md) · [接口与指标](benchmarks/README.md) |
| GPU 资源观测 | [运行指南](runtime/AGENTS.md) · [工具用法](runtime/README.md) |

沿目标模型的 `scripts/`、配置和真实调用链确定接入位置。按任务流程组合已有能力，明确需要补的模型接线及验证；工具缺少能力、需要模型接线和已有能力尚未验证分别处理。

任务特有的输入捕获、重建与状态恢复放在任务脚本；稳定、可复用的精确操作按职责补入工具。源码足以判断或已有证据仍适用时复用，不重复运行完整测试矩阵。

交付时区分工具产生的事实、Agent 补写的接线与解释、实际执行的验证范围。任务条件、进程、命令和产物保存到当前工作包；不改变已有资源权限或质量取舍。
