# 使用 Code Agent 快速搭建项目

本指南介绍如何让 Code Agent 基于本框架，把业务需求落地为可启动、可测试的 API 服务。核心流程是：准备框架源码 → 提供项目需求与开发指南 → 生成项目 → 离线验收 → 启动并调用接口。

## 基础入门

### 发送项目需求

```text
生成一个接口，要求输入x和y，输出求和值。
返回生成后的项目结构、启动命令和curl测试样例
```

### 任务需求输出

已生成接口：`POST /calculator/arithmetic/add/sync`，输入 `x`、`y`，返回 `data.sum`。

项目新增结构：

- `api_app.py`：启动入口
- `run_api.py`：多进程启动
- `configs/calculator.yml`：接口与监听配置
- `models/arithmetic/add.py`：参数校验及求和逻辑
- `scrips/test_service.py`：离线测试
- `docs/api.md`：接口文档
- `requirements-dev.txt`：测试依赖

在项目根目录启动：

```bash
python -m pip install -r requirements-dev.txt
python api_app.py -c calculator.yml
```

测试样例：

```bash
curl -X POST 'http://127.0.0.1:8000/calculator/arithmetic/add/sync' \
  -H 'Content-Type: application/json' \
  -d '{"task_id":"sum-001","kwargs":{"x":1.5,"y":2}}'
```

预期响应：

```json
{
  "task_id": "sum-001",
  "code": 200,
  "message": "success",
  "data": {"sum": 3.5}
}
```

已通过真实 YAML 装配的 4 项离线测试，覆盖求和、非法输入、异步回执和路由；未进行真实 HTTP 端口联调。

建议提交信息：`feat: 添加配置驱动的求和接口及测试`


## 进阶使用

### 发送项目需求

这是一份更加详细的提示词模板

```text
需求描述：使用gpt-image-2，输入一张图片，以及风格类型，输出转换风格后的图片。图片上传到oss，然后记录到数据库中。

相关接口：
- /gen_image/cache/async: 生图入口，输入图片和风格类型，生成图片
- /gen_image/fetch: 输入task_id，返回图片链接

返回生成后的项目结构、启动命令和curl测试样例
```

### 任务需求输出

新增结构：

```text
LargeModelApp/
├── api_app.py
├── run_api.py
├── requirements-image.txt
├── configs/
│   ├── gen_image.yml
│   └── gen_image.env.example
├── models/
│   ├── cache.py
│   ├── fetch.py
│   └── sql_schemas/gen_image_task.sql
├── scrips/test_gen_image.py
└── docs/api.md
```

编辑 `configs/gen_image.env` 填写 OpenAI、OSS 和 MySQL 参数。`MYSQL_PWD` 是数据库密码；指定的桶应允许凭据执行 PutObject/GetObject；凭据须能访问 `gpt-image-2`，服务不会自动替换模型。数据库采用 MySQL，管理员先创建 `image_service` 数据库并给服务用户该库的读写权限，再在目标库执行 [建表 SQL](models/sql_schemas/gen_image_task.sql)：

```bash
mysql -h 127.0.0.1 -u YOUR_DB_USER -p image_service
```

在 MySQL 客户端内执行：

```sql
source models/sql_schemas/gen_image_task.sql;
```

启动服务并执行离线测试：

```bash
python api_app.py -c gen_image.yml -e configs/gen_image.env
# 在另一个终端执行
python -m unittest discover -s scrips -v
```

调用示例：

```bash
curl -X POST "http://127.0.0.1:8000/gen_image/cache/async" -F "image=@input.jpg" -F "style_type=水彩"
curl "http://127.0.0.1:8000/gen_image/fetch?task_id=替换为提交响应中的task_id"
```

完整响应、状态和限制见 [API 文档](docs/api.md#图片风格转换接口)。Swagger：`http://127.0.0.1:8000/gen_image/docs`。

