# 项目部署

```shell
git clone https://github.com/citisy/LargeModelApp.git
cd LargeModelApp
git submodule update --init --recursive
```

`utils` 和 `data_parse` 通过 Git 子模块获取，来源见 [.gitmodules](.gitmodules)。`components`、`workflows` 和 `utils` 必须来自配套框架源码，不要安装 PyPI 上的同名包代替。根目录的 [requirements.txt](requirements.txt) 是更广泛的依赖列表；接入具体模型 SDK、数据库或文件转换能力时，再根据实际使用的模块安装可选依赖。

# 使用文档

| 文档 | 使用场景 |
| --- | --- |
| [components：服务组件](components/README.md) | C1 请求、响应和业务入口；C2 YAML 装配与同步/异步 API；C3–C6 数据库、回调、SDK 和 Dify 辅助 |
| [workflows：任务编排](workflows/README.md) | W0 选择模块；W1 步骤契约；W2–W5 串联、批处理、分支、重试、回调和并发 |
| [utils：工具方法](utils/README.md) | U0 按任务定位；文件读写、转换、缓存、配置、日志及专业工具 |

# Quick Start

- [从dify工作流中初始化](docs/quick_start/create_from_dify.md)
- [从code agent中初始化](docs/quick_start/create_from_agent.md)
