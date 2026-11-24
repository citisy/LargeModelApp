# Components 组件

`components` 建在 `workflows.skeletons` 之上，提供任务入口、落库回调、HTTP 装配，以及若干外部服务客户端。数据约定与编排框架相同：`obj` 为 `dict`。

典型请求体：

```python
{
    'task_id': 'demo',
    'kwargs': {'text': 'hello'}  # 业务字段放这里
}
```

任务类会先取出 `kwargs`，跑完流水线后再包成 `{task_id, data}`。

```python
from components import base, template, db, api
from components.sdks import openai
```

下面每个类都有独立示例，不绑定任何具体业务场景。

---

## 1. 请求 / 响应模板 `template`

### BaseRequest

HTTP 入参基类。默认生成 8 位 `task_id`。

```python
from components.template import BaseRequest
from pydantic import BaseModel


class ReqData(BaseModel):
    text: str = ''


class Request(BaseRequest):
    kwargs: ReqData


req = Request(kwargs=ReqData(text='hello'))
print(req.task_id, req.dict())
```

可按需自行扩展 `callback_url`、`mask_modules` 等字段（模板里这些项默认注释掉了）。

### BaseSuccessResponse / BaseErrResponse

```python
from components.template import BaseSuccessResponse, BaseErrResponse

ok = BaseSuccessResponse(task_id='demo', data={'n': 1})
err = BaseErrResponse(task_id='demo', code=500, message='boom')
print(ok.dict())
print(err.dict())
```

成功默认 `code=200`。日志流水线把未捕获异常转成 `BaseErrResponse`（见 `BaseLogPipeline`）。

---

## 2. 任务基类 `base`

### BaseTaskPipeline

从完整请求里抽出 `kwargs` 作为流水线输入，结束时再包回。

```python
from components.base import BaseTaskPipeline
from workflows import skeletons


class Echo(skeletons.Module):
    def on_process(self, obj, **kwargs):
        obj = dict(obj)
        obj['echo'] = obj.get('text', '')
        return obj


class App(BaseTaskPipeline):
    pass


pipe = App(Echo())
print(pipe({'task_id': 't1', 'kwargs': {'text': 'hi'}}, task_id='t1'))
# {'task_id': 't1', 'data': {'text': 'hi', 'echo': 'hi'}}
```

`gen_kwargs` 会把请求顶层除 `kwargs` 外的字段（如 `task_id`）传给后续节点。

### BaseLogPipeline

默认追加耗时日志、标准错误回调，并 `ignore_errors=True`。构造时传入的 `success_callbacks` / `failure_callbacks` 会保留。异常会变成错误响应 dict，而不是把进程打崩。

```python
from components.base import BaseLogPipeline
from workflows import skeletons


class Boom(skeletons.Module):
    def on_process(self, obj, **kwargs):
        raise ValueError('oops')


class App(BaseLogPipeline):
    pass


print(App(Boom())({'x': 1}, task_id='t1'))
# {'task_id': 't1', 'code': 500, 'message': 'ValueError: oops', 'data': {}}
```

框架内 `workflows.exceptions._BaseException` 会带上自己的 `code` / `message`。

### BaseModelWithoutDb

`BaseLogPipeline` + `BaseTaskPipeline`，无数据库。大多数无状态接口继承它。

```python
from components.base import BaseModelWithoutDb
from workflows import skeletons


class Upper(skeletons.Module):
    def on_process(self, obj, **kwargs):
        obj = dict(obj)
        obj['text'] = obj['text'].upper()
        return obj


class Model(BaseModelWithoutDb):
    pass


m = Model(Upper())
print(m({'task_id': 't1', 'kwargs': {'text': 'ab'}}, task_id='t1'))
# {'task_id': 't1', 'data': {'text': 'AB'}}
```

### BaseModelWithMysqlDb

在无库版本上混入 `MysqlDbModule`。`query_data_first=True`（默认）时：按 `task_id` 查一行；没有则插入仅含 `task_id` 的记录；再把库字段与本次 `kwargs` 合并后进入流水线。适合「同一 task 可续跑 / 可查询」的任务。

```python
from components.base import BaseModelWithMysqlDb
from workflows import skeletons


class Work(skeletons.Module):
    def on_process(self, obj, **kwargs):
        obj = dict(obj)
        obj['done'] = True
        return obj


class Model(BaseModelWithMysqlDb):
    mysql_table = 'demo_task'


# 需配置环境变量 mysql_host / mysql_port / mysql_user / mysql_pwd / mysql_db
# m = Model(Work())
# m({'task_id': 't1', 'kwargs': {'text': 'x'}}, task_id='t1')
```

基类**不会**自动把失败写入数据库。需要失败落库时，组合 `_callbacks.SqlCallbackModule` / `SqlCallbackPipeline`，或自行 `register_failure_callback`。

### AsyncBaseTaskSequential / AsyncBaseLogSequential / AsyncBaseModel

异步流式入口。`on_process_start` 同样取出 `kwargs`。日志版把异常序列化成 JSON 字符串，方便 `StreamingResponse` 写出。

```python
import asyncio
from components.base import AsyncBaseModel
from workflows import skeletons


class Chunks(skeletons.AsyncModule):
    async def on_process(self, obj, **kwargs):
        text = obj.get('text', '')
        for ch in text:
            yield ch


class Model(AsyncBaseModel):
    pass


async def main():
    m = Model(Chunks())
    async for part in m({'task_id': 't1', 'kwargs': {'text': 'ab'}}, task_id='t1'):
        print(part)


# asyncio.run(main())
```

需自己提供异步输入模块（见 [Workflows](./workflows.md) 的 `AsyncIterSequential`）。

回调相关的模块已迁到 `_callbacks`，见第 4 节。`base` 只保留任务与日志流水线。

---

## 3. 数据库 `db`

连接信息读环境变量：`mysql_host` / `mysql_port` / `mysql_user` / `mysql_pwd` / `mysql_db`。`get_one` / `cache_one` 对 `OperationalError` 默认重试 3 次。

### MysqlDbModule

只提供 `self.cacher`，本身不做读写。

```python
from components.db import MysqlDbModule

mod = MysqlDbModule(mysql_table='demo_task')
# row = mod.cacher.get_one(task_id='t1', convert_to_json=True)
# mod.cacher.cache_one({'task_id': 't1', 'status': 200}, task_id='t1', allow_duplicates=False)
```

### UpdateMysqlDbModule

在 `on_process_end` 把指定字段写回。`filter_mapping` 决定更新哪一行。

```python
from components.db import UpdateMysqlDbModule


class Save(UpdateMysqlDbModule):
    mysql_table = 'demo_task'
    cacher_keys = ['result', 'status']
    filter_mapping = {'task_id': 'task_id'}


# 放在 Pipeline 末尾：上游把 result 写入 obj 即可落库
```

### FakeCacher

空实现，表名为空时回调会用它，避免测试环境连库。

```python
from components.db import FakeCacher

c = FakeCacher()
assert c.get_one() == {}
```

### MysqlDbSuccessCallback / MysqlDbErrCallback

旧式 `CallbackWrapper` 落库回调。成功时按 `cacher_keys` 写字段并清空 `error_key`；失败时写入错误信息和状态码。新代码优先使用 `_callbacks.SqlSuccessCallback` / `SqlErrCallback`。

---

## 4. 回调 `_callbacks`

### TimeLoggerCallback

成功结束打一条带 `task_id` 的耗时日志。`BaseLogPipeline` 默认已挂。

### TimeDbCacheCallback

把耗时写进表的某一列。

```python
from components._callbacks import TimeDbCacheCallback
from workflows import skeletons


class Work(skeletons.Module):
    def on_process(self, obj, **kwargs):
        return obj


m = Work(success_callbacks=[
    TimeDbCacheCallback(
        mysql_table='demo_task',
        cache_key='duration',
        db_filter_mapping={'task_id': 'task_id'},
    )
])
```

### StdErrCallback

失败时打 traceback。`BaseLogPipeline` 默认已挂。

### ProcessCallbackModule

成功和失败回调的公共装配基类。可通过以下类属性控制三个生命周期阶段的数据：

| 属性 | 含义 |
| --- | --- |
| `start_cacher_keys` / `end_cacher_keys` | 开始 / 成功结束时从 `obj` 取出的字段 |
| `err_cacher_keys` | 失败时从 `obj` 取出的字段 |
| `global_cacher_keys` | 从模块属性或调用参数取出的公共字段 |
| `status_code_key` / `status_msg_key` | 状态码、状态信息字段名 |
| `processing_code` / `success_code` / `error_code` | 默认 100 / 200 / 500 |
| `add_start_cacher` / `add_end_cacher` | 是否处理开始 / 结束阶段 |
| `add_success_callback` / `add_err_callback` | 是否注册成功 / 失败回调 |

通常直接使用下面的 URL 或 SQL 子类，不直接继承本类。

### UrlCallbackModule / UrlCallbackPipeline

请求带 `callback_url` 时，在开始、成功结束或失败后 POST JSON；没有 URL 时跳过。成功体使用 `BaseSuccessResponse`，失败体使用 `BaseErrResponse`。

```python
from components._callbacks import UrlCallbackPipeline


class Notify(UrlCallbackPipeline):
    end_cacher_keys = ['result']
    global_cacher_keys = ['task_id']
    add_start_cacher = False


# Notify(Work())({'result': 1}, task_id='t1', callback_url='http://127.0.0.1:8000/hook')
```

### SqlCallbackModule / SqlCallbackPipeline

在开始、成功结束和失败阶段写入缓存后端。默认 `cacher_type='MySqlCacher'`；缓存类由 `utils.os_lib.make_function_fn` 注册，也可切换成 `FakeCacher` 等已注册实现。

```python
from components._callbacks import SqlCallbackPipeline


class Persist(SqlCallbackPipeline):
    sql_table = 'demo_task'
    filter_mapping = {'task_id': 'task_id'}
    start_cacher_keys = ['prompt']
    end_cacher_keys = ['result']
    err_cacher_keys = ['prompt']
    status_code_key = 'status'
    status_msg_key = 'message'
```

`allow_duplicates=False` 时，开始阶段可插入记录并把生成的主键保存在 `callback_status`，供结束或失败阶段更新同一行。`SqlSuccessCallback` / `SqlErrCallback` 是底层实现，一般无需手动注册。

---

## 5. HTTP 装配 `api`

### create_app

读一份 YAML/dict，实例化模型并挂到 FastAPI。

```yaml
Global:
  host: 0.0.0.0
  port: 8000

Log: {}

Api:
  /demo:
    /docs:
      title: Demo
      version: 1.0.0
      app_func: components.api.add_docs

    /echo:
      apply: true
      add_sync: true
      add_async: true
      num_async_worker: 2
      model_instance: mypkg.models.echo.Model
      request_template: mypkg.templates.echo.Request
      response_template: mypkg.templates.echo.Response
      method_configs:
        summary: echo
      model_configs:
        SomeChild:
          timeout: 10
```

```python
from components.api import create_app
from utils import os_lib

config = os_lib.loader.load_yaml('configs/example.yml')
app = create_app(config)
```

路由规则：

| YAML | 实际路径 | 行为 |
| --- | --- | --- |
| `add_sync: true` | `{prefix}{path}/sync` | `SyncServer` 阻塞等到模型返回 |
| `add_async: true` | `{prefix}{path}/async` | `AsyncServer` 丢进线程池，立刻返回队列状态 |
| 都未开 | `{prefix}{path}` | 直接把 `model` 当处理函数 |
| `app_func` | 原路径 | 自定义挂载（文档、GET、流式） |
| `apply: false` | — | 跳过 |

`model_configs` 会传给 `Model.from_configs`。若配置了 `base_model` 且该 key 已在前面初始化，会把那个实例传进去（Triton 热加载用）。

### SyncServer / AsyncServer / BaseServer

```python
from components.api import SyncServer, AsyncServer


def fake_model(data, **kwargs):
    return {'task_id': data['task_id'], 'data': data.get('kwargs')}


sync = SyncServer(fake_model)
print(sync({'task_id': 't1', 'kwargs': {'x': 1}}))

# async 立即返回，不包含最终业务结果
# AsyncServer(fake_model, n_pool=2, logger=some_logger)({'task_id': 't1'})
```

异步返回大致为 `{'task_id', 'data': {'state', 'wait_queue'}}`。最终结果靠落库 + 查询接口拿。

`BaseServer` 在普通模块生命周期外包了 `on_receive_start` / `on_respond_end`，一般不必直接继承。

### add_docs / add_ht / add_info_api / add_middleware / add_process_time_header / add_webui

在 YAML 的 `app_func` 或 `wrap_funcs` 里引用：

```yaml
/docs:
  title: Demo
  app_func: components.api.add_docs
```

- `add_docs`：Swagger UI，静态文件来自 `components/static`
- `add_ht`：`GET {path}/ht` 健康检查
- `add_info_api`：列出各模型 `module_info()`
- `add_middleware`：CORS 全开
- `add_process_time_header`：响应头 `X-Process-Time`
- `add_webui`：把 Gradio 挂到 FastAPI（`webui_app_func` 返回 gradio app）

### simple_get_router

无请求体的 GET。`func_configs.obj` 会传给模型。

```yaml
/ping:
  method: get
  app_func: components.api.simple_get_router
  model_instance: mypkg.models.ping.Model
  func_configs:
    obj:
      task_id: ''
      kwargs: {}
```

### stream_post_router

POST 后把模型的异步/同步生成器包成 `StreamingResponse`。

```yaml
/chat/stream:
  app_func: components.api.stream_post_router
  model_instance: mypkg.models.chat.AsyncModel
  request_template: mypkg.templates.chat.Request
```

模型应 `yield` 字符串（或 JSON 行）。

---

## 6. 客户端 `sdks`

密钥用环境变量或构造参数，不要写进代码和文档。

### openai.BaseClient / ChatClient

`BaseClient` 统一声明模型、客户端配置、重试异常和 `request` / `make_post_kwargs` / `run` / `collect` 接口。具体调用使用子类；`ChatClient` 对接 OpenAI 兼容 Chat Completions。

```python
from components.sdks.openai import ChatClient

client = ChatClient(
    model='demo-model',
    client_kwargs=dict(api_key='***', base_url='http://127.0.0.1:8000/v1'),
)
ret = client.request(messages=[{'role': 'user', 'content': 'ping'}])
print(ret['content'])
```

`request` 也接受单个 `sys` / `user` 或多个 `syses` / `users`。流式调用 `on_stream_request(...)`。超长输入可设 `max_input_length`；`finish_reason == content_filter` 会抛 `LLMBlockException`。

各客户端的 `collection` 现在统一为：

```python
{
    'model': 'demo-model',
    'inputs': ...,
    'outputs': {'content': ...},
    'usages': {...},
    'duration': 0.0,
}
```

### openai.ResponseClient

对接 OpenAI Responses API，支持普通消息和 `function_call_output`；非字符串内容会序列化为 JSON。返回值结构与 `ChatClient` 相同，并记录 reasoning token。

### openai.MultimodalClient

对接多模态 Responses API，支持文本、图片、视频和音频的 URL / 本地路径输入。可一次传入 `prompt` 或 `prompts`。

```python
from components.sdks.openai import MultimodalClient

client = MultimodalClient(
    model='demo-model',
    client_kwargs=dict(api_key='***', base_url='https://api.openai.com/v1'),
)
# ret = client.request(prompt='描述图片', image_url='https://example.com/a.png')
```

`multimodal_protocol` 可设 `openai`、`qwen` 或 `auto`（默认按 `base_url` 判断）。OpenAI 协议不接受 Qwen 的 `input_video`；音频格式也会按协议校验。图片 URL 默认原样传递，服务端因超时或 30000 字节限制拒绝时会下载并转成 data URL 重试。

### openai.Text2ImageClient / Image2ImageClient

分别对接 OpenAI 兼容的图片生成和图片编辑接口。`Image2ImageClient` 接受单个或多个图片 URL / 路径；两者都把图片内容放在 `outputs.content`。

### openai.VolcengineChatClient

预设火山方舟 `base_url` 的 `ChatClient`，API key 默认读取 `VOL_API_KEY`。

```python
from components.sdks.openai import VolcengineChatClient

client = VolcengineChatClient(model='demo-model')
# ret = client.request(sys='You are a helper.', user='Say hi.')
```


### volcengine.Model / DoubaoSeed

火山方舟官方 SDK（`volcengine-python-sdk[ark]`）。`DoubaoSeed.request` 可拼文本、图片、音视频（本地文件会先 `files.create`，用完删除）。

```python
from components.sdks.volcengine import DoubaoSeed

class MM(DoubaoSeed):
    model = 'demo-model'

# MM().request(user='describe this', image_url='https://example.com/a.png')
```

### volcengine.MultiOpenaiAccountWrapper

`SwitchPipeline`：对多个 `api_key` 深拷贝同一客户端，按当前 running/queued 任务数选最空的账号。

```python
from components.sdks.volcengine import DoubaoSeed, MultiOpenaiAccountWrapper

class Pool(MultiOpenaiAccountWrapper):
    account_api_keys = ['key-a', 'key-b']

# wrapped = Pool(DoubaoSeed(model='demo-model'))
```

### bailian.Image2ImageClient

调用 DashScope 图像编辑接口。`request(prompt=..., image_path=...)` 支持单张或多张本地图片，返回值包含原始响应、统一 `collection` 和快捷字段 `content`。

```python
from components.sdks.bailian import Image2ImageClient

client = Image2ImageClient(model='demo-model', client_kwargs={'api_key': '***'})
# ret = client.request(prompt='改成水彩风', image_path='input.png')
```

### bailian.VideoGenerateClient

调用 DashScope 异步视频生成并轮询到终态。支持首尾帧、参考图片 / 视频 / 音频、文件和公开链接；会校验组合约束及 Wan 3.0 的数量上限。最终视频 URL 位于返回值 `content` 和 `collection['outputs']['content']`。

### bailian.AudioGenerateClient

通过百炼语音生成 HTTP 接口合成音频。`text_prompt` 必填且不超过 3000 字，可附最多 3 个参考音频 URL 或本地 `.wav` / `.mp3` / `.ogg` / `.opus` 文件。可用 `endpoint`、`base_url` 或 `workspace_id` 配置地址，密钥读取 `api_key` 或 `DASHSCOPE_API_KEY`。

### bailian.DecisionClient

调用百炼 TypeSafe System One 决策模型。`state` 接受字符串、dict 或 list；`questions` 最多 16 项，题型支持 `choice`、`noul`、`score`。答案同时位于 `content` 和 `collection['outputs']['answers']`。

### simple_client.BaseImageRequestClient

把 numpy 图转 base64，POST 到 `request_url`，校验 `code == 200` 后返回 `data`。子类只需提供 URL。

```python
from components.sdks.simple_client import BaseImageRequestClient


class EmbedClient(BaseImageRequestClient):
    @property
    def request_url(self):
        return 'http://127.0.0.1:8000/embed/sync'


# data = EmbedClient().request(images=['base64...'], task_id='t1')
```

### triton.TritonModule

Triton HTTP 客户端。子类实现 `request(obj, trt_client)`，按 `batch_size` 组 `async_infer`。`load` / `unload` 控制远端模型。

```python
from components.sdks.triton import TritonModule


class Infer(TritonModule):
    trt_url = '127.0.0.1:8000'
    trt_model_name = 'demo'
    batch_size = 4
    config_dir = 'configs'
    config_file = 'triton.yml'

    def request(self, obj, trt_client, **kwargs):
        async_req = trt_client.async_infer(
            obj['tensor'],
            model_name=self.trt_model_name,
        )
        outputs = trt_client.async_get(async_req)
        obj = dict(obj)
        obj['outputs'] = outputs
        return obj
```

`create_app` 里可用 `model_configs.base_model` 指向已创建的主模型，再挂加载/卸载接口：

```python
from components.sdks.triton import LoadTritonModule, UnloadTritonModule

class Load(LoadTritonModule):
    triton_module_name = 'Infer'

class Unload(UnloadTritonModule):
    triton_module_name = 'Infer'
```

YAML 示例：先声明带 `Infer` 子模块的主模型，后声明 `Load`，并设 `base_model` 为前者的路由 key。

### comfyui.Model

连本地 ComfyUI：提交 `prompt` 图，WebSocket 等到执行结束，再拉 history。`request_images` 会把输出图字节填进 `image_data`。

```python
from components.sdks.comfyui import Model

m = Model(host='127.0.0.1', port=8188)
# history = m.request(prompt={...})
# images = m.request_images(prompt={...})
```

### stable_diffusion_webui.Model

读 WebUI 的 `openapi.json`，可列出路径、生成 POST 示例、调用 `txt2img` / `img2img`（返回 numpy 图列表）。

```python
from components.sdks.stable_diffusion_webui import Model

m = Model(host='127.0.0.1', port=7860)
print(m.get_apis('sdapi')[:3])
# images = m.txt2img(prompt='a cat', steps=4)
```

---

## 7. 怎么往上堆

无库同步接口：

```python
from components.base import BaseModelWithoutDb
from components.template import BaseRequest, BaseSuccessResponse
from pydantic import BaseModel
from workflows import skeletons


class ReqData(BaseModel):
    text: str = ''


class Request(BaseRequest):
    kwargs: ReqData


class Response(BaseSuccessResponse):
    pass


class Work(skeletons.Module):
    def on_process(self, obj, **kwargs):
        obj = dict(obj)
        obj['text'] = obj['text'].upper()
        return obj


class Model(BaseModelWithoutDb):
    def __init__(self, cfgs={}, **kwargs):
        super().__init__(Work.from_configs(cfgs), **kwargs)
```

需要进度和失败可见时：任务类用 `BaseModelWithMysqlDb`，关键步骤组合 `SqlCallbackModule` 或直接使用 `SqlCallbackPipeline`，对外再配 `fetch` 查询节点（`MysqlDbModule.cacher.get_one`）。

选择建议：

| 需求 | 用 |
| --- | --- |
| HTTP 入参/出参 | `template.BaseRequest` / `BaseSuccessResponse` |
| 无状态任务 | `BaseModelWithoutDb` |
| 按 task_id 续跑、可查 | `BaseModelWithMysqlDb` + `SqlCallbackModule` / `SqlCallbackPipeline` |
| 结束后通知调用方 | `UrlCallbackModule` |
| YAML 自动出 `/sync` `/async` | `api.create_app` |
| OpenAI 兼容对话 | `sdks.openai.VolcengineChatClient` 或 `ChatClient` |
| 调用明细落库 | 客户端流水线组合 `SqlCallbackModule` |
| 图片 HTTP 推理 | `simple_client.BaseImageRequestClient` |
| Triton | `TritonModule` |
