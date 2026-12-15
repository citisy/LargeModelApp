# components：Agent 服务组件速查

服务层组件：组装接口、解包请求、组合业务步骤、访问数据库和保存结果。**先查下表，只读目标章节；常规用法不需要通读源码。** 示例均为虚构数据。步骤编排见 [workflows](../workflows/README.md)，底层工具见 [utils](../utils/README.md)。

## C0 按任务定位

| 要做什么 | 先读 | 源码入口 |
| --- | --- | --- |
| 定义请求、响应和业务入口 | C1 | [template.py](template.py)、[base.py](base.py) |
| 用配置注册同步、异步接口 | C2 | [api.py](api.py)：`create_app` |
| 在步骤里读写 MySQL | C3 | [db.py](db.py)：`SqlDbModule` |
| 开始、成功、失败时保存数据或通知 | C4 | [_callbacks.py](_callbacks.py) |
| 调用模型或保存图片 | C5 | [sdks](sdks/)、[poster.py](poster.py) |
| 使用转换后的 Dify 节点变量 | C6 | [dify_helper.py](dify_helper.py) |

需要精确实现时，在对应文件搜索 `^class 类名` 或 `^def 函数名`，只读该定义及直接调用。框架版本变化时核对源码；不把应用项目中的认证、分页或业务模型当成这里自带的组件。

## C1 请求、入口与响应

| 符号 | 输入 / 输出及覆写点 |
| --- | --- |
| `template.BaseRequest` | 自带自动生成的 `task_id`；业务请求自行声明 `kwargs` |
| `template.BaseSuccessResponse` | `task_id`、`code=200`、`message='success'`、`data`；业务覆盖 `data` 类型 |
| `template.BaseErrResponse` | `task_id`、`code`、`message`，没有 `data` |
| `base.BaseModelWithoutDb` | 接收完整请求；把 `kwargs` 传给步骤，其余顶层字段传入执行上下文；结束返回 `{task_id, data}` |
| `base.BaseLogPipeline` | 耗时/错误日志与异常转响应；默认 `ignore_errors=True`，不自动写业务数据库 |
| `base.BaseModelWithMysqlDb` | 入口按 `task_id` 查找或创建记录，解析 JSON，再合并业务 `kwargs`；业务字段覆盖同名旧值 |
| `base.AsyncBaseModel` | 异步迭代输出入口；不是后台线程池任务接口 |

`BaseModelWithMysqlDb.query_data_first=False` 可跳过查询/创建；合并后的业务参数、最终结果和错误不会自动落库。多数业务使用普通入口加数据库步骤即可。

```python
from pydantic import BaseModel, Field
from components import base, template
from workflows import skeletons


class Req(BaseModel):
    text: str = Field(min_length=1, strict=True)


class Request(template.BaseRequest):
    kwargs: Req


class Res(BaseModel):
    text: str


class Response(template.BaseSuccessResponse):
    data: Res


class Normalize(skeletons.Module):
    def on_process(self, obj, **kwargs):
        return {'text': ' '.join(obj['text'].split())}


class Model(base.BaseModelWithoutDb):
    def __init__(self, cfgs=None, **kwargs):
        super().__init__(Normalize(), **kwargs)
        self.ignore_errors = False
```

`Model()(Request(kwargs={'text': ' a  b '}).model_dump())` 返回入口包装；`Response` 由 HTTP 装配器序列化，直接调用模型不会自动补齐 `code`、`message`。选择吞吐异常或返回业务错误时，同时匹配响应模板；严格成功模板不能直接接收缺少 `data` 的错误字典。

## C2 配置装配与执行器

`api.create_app(config)` 返回 FastAPI 应用，读取 `Api`、可选的 `Log`、`App`、`Router`。监听地址、dotenv 和 worker 数由项目启动入口处理；此函数不负责加载环境文件，且会修改传入配置，重复装配应使用独立配置。

将 C1 示例保存到新项目的 `models/example/task.py` 后，可配置：

```yaml
Api:
  /example:
    /docs:
      app_func: components.api.add_docs
      title: 示例服务
    /process:
      model_instance: models.example.task.Model
      request_template: models.example.task.Request
      response_template: models.example.task.Response
      add_sync: true
      method_configs:
        summary: 整理文本
```

| 配置 / 方法 | 关键行为 |
| --- | --- |
| `apply: false` | 跳过端点，省略默认启用 |
| `model_instance`、`model_configs` | 导入入口类，调用其 `from_configs`；嵌套配置遵守类名/实例名索引 |
| `add_sync: true` | 路径追加 `/sync`，由 `SyncServer` 执行业务并返回结果 |
| `add_async: true` | 路径追加 `/async`，由 `AsyncServer` 在线程池提交；`num_async_worker` 默认 5 |
| 两个执行标记均未启用 | 原路径直接调用模型，不加后缀 |
| `async_response_template` | 异步回执专用模型；应匹配 `data: {state, wait_queue}`，不能复用仅接受业务结果的严格模板 |
| `app_func` | 自定义路由装配函数；接收应用、路径、执行器及模板等配置 |
| `add_docs` | 在业务前缀下提供文档页面、`openapi.json` 及静态资源 |
| `stream_post_router` | 返回 `StreamingResponse`，`text/plain; charset=utf-8`；不自动实现 SSE 协议 |

线程池回执不等于最终结果，排队任务不持久化。认证应由目标项目的统一 `app_func` 实现，在执行器调用前鉴权和处理前置业务；`components` 不提供应用的 `models.auth`。

## C3 数据库步骤

继承 `db.SqlDbModule`，声明 `sql_table`，在 `on_process` 调用 `self.cacher`。不要重复编写连接管理或 JSON 解析。方法签名与筛选语义见 [utils U3](../utils/README.md#u3-数据库与缓存)。

`self.cacher = MySqlCacher(table=self.sql_table, **self.cacher_kwargs)`；连接默认值来自导入时读取的 `MYSQL_HOST/PORT/USER/PWD/DB`。覆盖使用 `cacher_kwargs` 中的 `host`、`port`、`user`、`password`、`database`、`conn_kwargs`；表名不要重复放入该字典。旧的 `mysql_host` 等模块属性不参与配置。

仅 `get_one`、`cache_one` 包装 `pymysql.err.OperationalError` 重试，最多 3 次（含首次）、间隔 5 秒。`get_batch`、直接连接和独立 SQL 回调不具有这一层包装。表结构由业务交付，组件不会自动建表。

## C4 数据回调

| 需求 | 组件与挂载点 |
| --- | --- |
| 明确指定成功/失败保存 | `SqlSuccessCallback` / `SqlErrCallback`，传给步骤或 Pipeline 的 `success_callbacks` / `failure_callbacks` |
| 业务步骤自带 SQL 回调 | 继承 `SqlCallbackModule`；由 `add_success_callback`、`add_err_callback` 控制 |
| 子流程自带 SQL 回调 | `SqlCallbackPipeline` |
| HTTP 通知 | `UrlSuccessCallback` / `UrlErrCallback` 或 `UrlCallbackModule`；上下文传 `callback_url` |
| 耗时记录 | `TimeLoggerCallback`；写表时按需查 `TimeDbCacheCallback` |

SQL 配置：`sql_table`、`cacher_kwargs`，以及 `filter_mapping={数据库列: 数据字段}`。`start_cacher_keys` 读开始输入，`end_cacher_keys` 读结束输出，`err_cacher_keys` 读失败回调收到的输入，`global_cacher_keys` 读执行上下文/回调属性。值为 `None` 的字段不会自动写成 NULL。

`status_code_key`、`status_msg_key` 指定状态与错误列；默认状态值为开始 100、成功 200、失败 500。`add_start_cacher`、`add_end_cacher` 控制保存时机，成功回调默认 `allow_duplicates=False`。

```python
from components import _callbacks
from workflows import skeletons


class ResultRecord(_callbacks.SqlSuccessCallback):
    sql_table = 'example_result'
    add_start_cacher = False
    allow_duplicates = True
    end_cacher_keys = ['text']
    global_cacher_keys = ['task_id']
    status_code_key = 'code'


# Process 是业务步骤，须返回 {'text': ...}；本例每次成功新增一条记录。
# flow = skeletons.Pipeline(Process(), success_callbacks=[ResultRecord()])
# result = flow({'text': 'sample'}, task_id='example-001')
```

更新同一任务记录时，要让关联键在开始阶段的 `obj` 中可取得，并配置匹配条件；不能只设置 `global_cacher_keys` 就认为开始阶段会按该字段定位记录。回调放在响应包装前的内层 Pipeline，才能直接取得业务字段。失败输入不一定是最终中间状态；回调与业务动作也不是自动事务。

## C5 SDK 与文件输出

| 能力 | 入口 / 最小调用约定 |
| --- | --- |
| 文本聊天 | [ChatClient](sdks/openai.py)：`request(sys=None, user=None, messages=None, **post_kwargs)` |
| Responses | [ResponseClient](sdks/openai.py)：同上；返回 `content`、`post_result`、`collection` |
| 多模态理解 | [MultimodalClient](sdks/openai.py)：`request(prompt=..., image_url=...)`；也接受图像/视频/音频路径及复数参数 |
| 图片生成、编辑 | [Text2ImageClient / Image2ImageClient](sdks/openai.py)：分别查 `request`；生成结果的 `content` 是 SDK 图片数据列表，不是文本 |
| 其他生成服务 | [bailian.py](sdks/bailian.py)：`ImageGenerateClient`、`VideoGenerateClient`、`AudioGenerateClient`、`DecisionClient` |
| 推理和任务后端 | 按服务选 [triton.py](sdks/triton.py)、[simple_client.py](sdks/simple_client.py)、[comfyui.py](sdks/comfyui.py)、[stable_diffusion_webui.py](sdks/stable_diffusion_webui.py)、[volcengine.py](sdks/volcengine.py)；各自请求签名不同 |
| 对象存储上传 | [CacheToOss](poster.py)：`upload_file(oss_path, local_file_path)`、`upload_bytes(oss_path, buffer)`，返回 `{request_id, file_url}` |

OpenAI 系列通常通过 `model`、`client_kwargs` 配置；业务子类在 `on_process` 中调用 `self.request(...)` 并返回需要的字段。直接 `client(obj)` 不会凭空发起模型请求；直接调用 `request` 也不经过 Module 生命周期的重试包装。部分同步 `request` 使用 `asyncio.run`，不要直接嵌入正在运行的事件循环。流式及特殊协议先读对应方法，不照搬另一客户端的协议。

上传前必须设置目标存储的 `endpoint`、`bucket_name`、凭据和有效期，不继承来源环境的桶配置。当前 `CacheImageToFile` 调用了 `os_lib.FileCacher`，而本版该模块未导出它；普通本地文件缓存使用 [utils.cacher.FileCacher](../utils/cacher.py)。

## C6 Dify 变量辅助

[dify_helper.py](dify_helper.py) 提供 `set_node(obj, node_id, **values)` 原地写入节点结果并返回 `obj`，`sel(obj, node_id, *keys, default='')` 读取；`render_prompt(text, obj)` 展开 `{{#node.field#}}`，`render_template(..., variables=...)` 补充模板变量。条件分支查 `match_case`、`pick_switch_handle`，HTTP 头文本查 `parse_http_headers`。仅转换工作流场景需要这些方法，普通业务不引入节点变量层。
