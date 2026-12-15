# workflows：Agent 任务编排速查

组合业务步骤，不负责 HTTP 契约或数据库连接。**先按任务查索引，再读对应章节。** 标准服务入口见 [components](../components/README.md)，底层工具见 [utils](../utils/README.md)。所有示例使用虚构数据。

## W0 选哪种模块

| 要做什么 | 首选类 / 方法 | 先读 |
| --- | --- | --- |
| 处理一个输入 | `Module.on_process` | W1 |
| 多步骤串联 | `Pipeline(A(), B())` | W2 |
| 一批数据逐条执行同一流程 | `Sequential(...)` | W2 |
| 根据条件只执行一路 | `SwitchPipeline.switch` | W2 |
| 失败重试、跳过、循环 | `RetryModule`、`SkipModule`、`LoopModule` 及对应 Pipeline | W3 |
| 执行前后记录、失败通知 | `callbacks.Module`，注册到处理步骤 | W4 |
| 异步、迭代、并发处理 | `AsyncModule`、`IterSequential`、`MultiThreadDataSequential` 等 | W5 |
| 看流程结构和图 | `module_info()`、`flow_chat()` | W6 |

主要实现集中于 [skeletons.py](skeletons.py)；需要源码时搜索目标 `class`，只读取该定义及其父类有关方法，不通读整个文件。

## W1 一个步骤的契约

```python
from workflows import skeletons


class AddValue(skeletons.Module):
    def on_process(self, obj, **kwargs):
        return {**obj, 'value': obj['value'] + 1}


assert AddValue()({'value': 1}) == {'value': 2}
```

- `module(obj, **context)` 才执行；`__init__` 负责配置、依赖与组装。
- 默认顺序为 `gen_kwargs` → `on_process_start` → `on_process` → `on_process_end`，一般只覆写 `on_process`。`gen_kwargs` 不在普通回调异常包装内。
- 各阶段返回值成为下一阶段输入；原地修改后也需返回。默认 `inplace=False`，不要忽略返回值。
- `obj` 是业务数据，`**kwargs` 是上下文。普通 Module 不会自动拆出 HTTP 的 `kwargs`，此能力由服务入口提供。
- 构造参数通过基类写入实例属性；自定义构造方法应调用 `super().__init__`。
- 共享实例不保存当前用户、任务或临时结果；通过 `obj` 或上下文传递。

`from_configs(cfgs, name=None, **kwargs)` 按实例名/类名取配置；例如 `AddValue.from_configs({'AddValue': {'inplace': False}})`。自定义实例名通过 `name=` 参数传入，不在该配置块中重复放 `name`。配置驱动装配优先遵守此约定，不自行实现另一个调度器。

## W2 串联、逐条与分支

以下示例承接 W1 的 `AddValue`：

```python
flow = skeletons.Pipeline(AddValue(), AddValue())
assert flow({'value': 1}) == {'value': 3}

batch = skeletons.Sequential(AddValue())
assert batch([{'value': 1}, {'value': 2}]) == [{'value': 2}, {'value': 3}]

keep = skeletons.Sequential(AddValue(), skeletons.KeepSequentialOutput())
assert keep([{'value': 1}]) == [{'value': 1}]
```

`Pipeline` 把整个输入依次交给每一步。`Sequential` 默认补 `BaseSequentialInput` 和 `BaseSequentialOutput`，逐条执行后返回结果列表。自定义输入继承 `BaseSequentialInput`，在 `on_process` 中 `yield` 每条数据；不要把普通字典直接当批量列表传入。

`KeepSequentialOutput` 返回本轮原始输入，不负责深拷贝；子步骤如果修改了原对象，返回值也会反映修改。`BatchSequentialInput(batch_size=...)` 把输入打成小批，后续步骤应接收列表。

```python
class SelectPath(skeletons.SwitchPipeline):
    def switch(self, obj, **kwargs):
        return 0 if obj['value'] < 2 else 1


branch = SelectPath(AddValue(), skeletons.Module())
assert branch({'value': 1}) == {'value': 2}
assert branch({'value': 3}) == {'value': 3}
```

`switch` 返回从 0 开始的序号或已注册步骤名。找不到分支时默认抛 `ValueError`，可通过 `fail_module` 提供明确的默认分支。重复类实例的注册名称由框架处理，不猜测名称，直接用序号或查看 `modules`。

## W3 重试、循环与错误策略

| 类 / 配置 | 覆写点与边界 |
| --- | --- |
| `RetryModule` | `on_process`；`retry_count=3` 含首次、`retry_wait=15` 秒，默认 `err_type=Exception` |
| `RetryPipeline` | 重跑整个子流程，不是只重跑失败的一步；写入和外部调用可能被再次执行 |
| `LoopModule` / `LoopPipeline` | `check(obj, counter=None, steps=0, **kwargs)` 返回 false 停止；默认循环前检查 |
| 循环计数 | `counter` 默认从 0 开始，可覆写 `gen_counter`、`update_counter`；另有 `steps` |
| `SkipModule` / `SkipPipeline` | `skip(obj, **kwargs)` 返回 true 时返回输入、不执行主体 |
| `ignore_errors=True` | 激活回调包装并返回解析后的错误；不等于成功空结果 |
| `Sequential.ignore_iter_errors` | 控制逐条处理失败；与整个流程的 `ignore_errors` 分开 |

优先限制重试异常类型，`raise_type` 可排除无需重试的异常。错误字典不会触发重试，已被内层吞掉的异常也不会触发外层重试。生成器返回后的遍历错误可能不在重试包装范围，不能只看到继承关系就认定整次迭代都会重试。

普通回调包装默认不忽略错误，错误解析默认得到异常对象；`components.BaseModelWithoutDb` 的默认策略不同。逐条忽略错误时，失败结果可能进入列表；`skip_exception_return=True` 只跳过异常对象，不会自动识别所有错误字典。

## W4 回调与异常类型

回调继承 [callbacks.Module](callbacks.py)，它与处理数据的 `skeletons.Module` 不同。使用 `success_callbacks=[...]`、`failure_callbacks=[...]` 注册。

```python
from workflows import callbacks


class RecordResult(callbacks.Module):
    def on_process_end(self, obj, events=None, **kwargs):
        events.append(obj['value'])


events = []
step = AddValue(success_callbacks=[RecordResult()])
assert step({'value': 4}, events=events) == {'value': 5}
assert events == [5]
```

| 回调方法 | 触发与输入 |
| --- | --- |
| `on_process_start(obj, **kwargs)` | 处理前，输入数据；通常用成功回调记录开始 |
| 成功 `on_process(obj, **kwargs)` | 主体处理成功后，尚未经过结束阶段 |
| `on_process_end(obj, **kwargs)` | 结束后，结果数据 |
| 失败 `on_process(obj, e=None, parse_obj=None, **kwargs)` | 异常时，失败调用的输入、异常及解析结果；不保证取得最后一个中间结果 |

回调返回值不替换业务结果。包装器也会调用已注册回调的开始/结束钩子，错误处理通常放在失败回调的 `on_process`。`callback_status` 保存当前调用的回调状态；它是框架上下文，不用共享实例字段代替。

常用已有回调：`TimeLoggerCallback`、`StdErrCallback`、`FileCacherCallback(save_dir=...)`。SQL/HTTP 数据回调使用 [components C4](../components/README.md#c4-数据回调)，不要在这里重写。

[exceptions.py](exceptions.py) 的异常携带业务 `code`、`message`：输入缺失可用 `InputMissingException(keys=['value'])`，非法值可用 `InputInvalidException(keys='value')`。服务端、输出、模型处理异常按目标类查找。业务码不会自动变为 HTTP 状态；`EarlyStopException` 也是异常，不是所有流程都能自动识别的循环终止指令。

## W5 异步与并发按需选择

| 类 | 实际执行形态 |
| --- | --- |
| `AsyncModule` | 三个生命周期阶段为 async，调用需 `await` |
| `IterSequential` | 逐项 yield 结果，不是一次返回完整列表 |
| `AsyncIterSequential` | 第一模块提供异步可迭代对象，输出用 `async for`；不补默认输入/输出模块 |
| `MultiThreadPipeline` | 各模块并行接收同一输入，默认 `inplace=True`，最终返回该输入；不收集独立返回值列表 |
| `MultiThreadDataSequential` | 各数据项并行跑步骤；汇总结果，当前实现过滤 `None` |
| `ThreadsLimitModule` | 在线程池执行一步并等待结果，不是立即返回的后台任务接口 |

`AsyncIterSequential` 的中间处理仍沿用同步迭代方法，不能把任意协程步骤塞进去并期待自动 await。普通 `Pipeline` 也不会自动 await `AsyncModule`。

进程版本和按模块并发版本（`MultiProcessPipeline`、`MultiProcessDataSequential`、`MultiThreadModuleSequential` 等）仅在需求明确时读对应实现：进程内对象修改不自动共享，返回结果、序列化与资源生命周期须核对。不要为一个普通顺序流程提前引入并发。

## W6 结构查看与继续定位

`repr(flow)` 查看组合结构，`flow.module_info()` 返回结构信息；`flow.flow_chat(filename, format='png')` 生成图，方法名确为 `flow_chat`，需要 Graphviz 相关依赖。实现位于 [bundled.py](bundled.py)。

只在动态结构导入场景查看 `Module.from_structure_dict` / `from_structure_array`；Dify 转换场景再查 `from_dify_config_file` 及外部转换依赖。普通项目先使用显式类组合，避免把整个框架的可选能力都带入任务上下文。
