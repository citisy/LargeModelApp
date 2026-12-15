# 使用 Code Agent 快速搭建项目

本指南介绍如何让 Code Agent 基于本框架，把业务需求落地为可启动、可测试的 API 服务。核心流程是：准备框架源码 → 提供项目需求与开发指南 → 生成项目 → 离线验收 → 启动并调用接口。

## 发送项目需求

```text
生成一个接口，要求输入x和y，输出求和值。
返回生成后的项目结构、启动命令和接口测试样例
```

## 任务需求输出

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





