---
name: remove-ai-code-smell
description: 审查并简化过度设计的代码、模型启动脚本、请求接口和配置。适用于去除代码中的 AI 味、精简过度防御的检查、减少对公共代码的不必要改动，以及审查冗余的条件判断、校验、默认值和注释。保留公共接口约定和防止静默错误的必要检查。
---

# 去 AI 味代码审查

英文版见 [SKILL.md](SKILL.md)。

## 核心原则

相信已经确认的调用契约。不要把项目内部配置当成不可信的公共 API，也不要为调用方不会传入的格式穷举分支。

先区分两类检查：

- **格式防御**：兼容 `None`、大小写变体、`bool`、任意错误类型或项目不会产生的配置组合。删除这类检查；必要时用一句话写明输入约定。
- **真实边界**：防止除零、越界、重复索引、静默选择错误策略、数据损坏或资源安全问题。保留这类检查。

不要以“更安全”为由保留所有 guard。判断它失败时会发生什么：如果只是让内部错误更早并更啰嗦地报出，通常不值得；如果会继续运行并产生悄无声息的错误结果，就应保留。

在 LightX2V 中，启动 JSON 与请求数据是两个不同契约。先检查 `lightx2v/utils/cli.py` 的参数拆分、`lightx2v/utils/set_config.py` 的 `build_startup_config()`，以及 `lightx2v/models/runners/base_runner.py` 的 `prepare_request()`。该公共边界上的 task 和字段校验不属于冗余内部防御。

## 审查步骤

1. 对照仓库中最接近的现有实现审查本次改动。查看调用点、配置文件和默认值，确认输入由谁控制。
2. 找出 `isinstance` 链、`None` 回退、大小写归一化、重复 `hasattr`、能力组合拦截和长异常信息。
3. 检查 `config.get` 等可选配置读取是否显式提供符合配置语义、调用契约和现有缺省行为的默认值。必填配置使用 `config[key]`，不要用任意默认值掩盖缺失，也不要用 `or default` 覆盖合法的 `False`、`0` 等值。
4. 删除不属于实际输入空间的分支，让代码直接表达正常路径。
5. 对不明显但稳定的约定，只留一句简短注释；不要用注释复述代码。
6. 保留会阻止静默错误的最小边界检查。
7. 检查完整 diff，找出无关改动和对公共行为的影响。运行相应的语法检查、lint 和针对性测试。

## 公共代码、请求接口与配置

- 模型专用逻辑放在对应的 runner、请求定义或配置加载器中，沿用已有文件命名和注册约定。现有扩展点能满足需求时，移除公共代码中的模型专用分支。确需修改公共代码时，说明现有机制缺少什么，并检查对已有调用方的影响。
- 新增字段前，沿 CLI 和 HTTP 请求的调用链检查模型实际接收的输入。已有字段的类型和语义匹配时直接复用。移除 runner 中重复的解析、转换和校验。沿用框架统一的请求校验，避免添加专门的禁用开关、兼容分支和报错逻辑。保留公共接口的边界检查。
- 核对各项设置实际生效的位置。部署选项写在启动 JSON 中，共用的请求默认值放在 `request_defaults` 中，示例输入放在 CLI 脚本或请求客户端中。移除会覆盖配置的硬编码参数，以及仅用于切换编译或预热的冗余 JSON 文件。运行需求确有差异时保留独立配置。

## 模型启动示例

以下约定适用于 `scripts/<model>/` 下的 CLI 和服务启动示例。

- 直接写 `lightx2v_path=/path/to/LightX2V` 和 `model_path=/path/to/Model`，避免使用 `${LIGHTX2V_PATH:-/path/to/LightX2V}` 等 Shell 默认值展开写法。引用路径时保留双引号，例如 `"$lightx2v_path/configs/<model>/<model>.json"`。
- 直接调用 `python` 或 `torchrun`。省去 `set -e`、`set -euo pipefail`、`"$@"`、`"${launcher[@]}"` 等启动器数组写法和自定义参数解析。不同变体需要不同启动命令时，分别提供脚本。
- 启动流程中不加入自动选卡、安装依赖、下载权重或加载特定机器环境脚本的逻辑。准备步骤写进 README。
- 框架或公共脚本已为环境变量提供默认值时，只有当前示例确需覆盖该默认值，才在启动脚本中显式设置。例如，省略 `export LIGHTX2V_CACHE_DIR=...`，让 [ServerConfig](../../../lightx2v/server/config.py) 沿用调用方的设置或使用默认目录 `save_results/server_cache`。

## 常见简化

将内部配置的格式穷举：

```python
if value is None:
    value = 0
if isinstance(value, str):
    if value.lower() != "all":
        raise ValueError(...)
    count = num_blocks
elif isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(...)
else:
    count = value
```

改成契约加正常路径：

```python
# Resident block counts are integers or "all".
count = num_blocks if value == "all" else value
```

某个组合尚未使用或测试，不代表调用方不能选择它。保护计算语义或资源生命周期的不支持模式检查应保留，不能用注释代替。

## 应当保留的检查

保留由算法本身要求的边界。例如 resident block 数量超过总层数会产生重复索引或错误布局，因此范围检查不是过度防御：

```python
if not 0 <= count <= num_blocks:
    raise ValueError(...)
```

同样保留以下检查：

- 公共 API、用户输入、网络数据和不可信文件的校验。
- 分布式 collective、显存容量、文件覆盖和数据持久化等安全边界。
- 错误输入会被继续接受并产生错误结果的策略或枚举检查。

不要机械删除防御。先证明调用契约，再精简代码。
