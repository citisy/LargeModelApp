# 框架简述

**LargeModelApp：一个轻量级、可扩展、易维护、可快速验证想法、搭建成熟的项目的工作流框架。**

## 为什么选择 LargeModelApp

对比LangChain等工作流框架，本框架更加轻量化，更易于扩展和维护。

这是一个基于LangChain实现的工作流例子

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
import os

# 1. 初始化模型（以 OpenAI 为例，也可换用通义千问等）
model = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.7
)
parser = StrOutputParser()

# 2. 定义第一步：根据主题生成笑话
joke_prompt = ChatPromptTemplate.from_template(
    "你是一个喜剧演员。请讲一个关于{topic}的简短笑话，不超过30字。"
)
joke_chain = joke_prompt | model | parser

# 3. 定义第二步：润色笑话（加入文字游戏）
polish_prompt = ChatPromptTemplate.from_template(
    "请用文字游戏让这个笑话更有趣：{joke}"
)
polish_chain = polish_prompt | model | parser

# 4. 定义第三步：一句话总结
summary_prompt = ChatPromptTemplate.from_template(
    "用一句话总结以下笑话的核心笑点：{polished_joke}"
)
summary_chain = summary_prompt | model | parser

# 5. 用 LCEL 组装完整工作流
#    RunnablePassthrough 负责把初始的 topic 原样传递下去
full_workflow = (
    {
        "topic": RunnablePassthrough(),
        "joke": joke_chain
    }
    | {
        "polished_joke": polish_chain,
        "topic": lambda x: x["topic"]
    }
    | summary_chain
)

# 6. 执行工作流
result = full_workflow.invoke("程序员")
print("最终总结：", result)
```

这是将上面的例子使用LargeModelApp实现的例子

```python
from components.sdks.openai import ChatClient
from workflows import skeletons


class GenerateJoke(ChatClient):
    """2. 定义第一步：根据主题生成笑话"""
    model = 'gpt-4o-mini'

    def on_process(self, obj, **kwargs):
        topic = obj['topic']
        result = self.request(
            user=f'你是一个喜剧演员。请讲一个关于{topic}的简短笑话，不超过30字。',
            temperature=0.7,
        )
        obj.update(
            joke=result['content'],
        )
        return obj


class PolishJoke(ChatClient):
    """3. 定义第二步：润色笑话（加入文字游戏）"""
    model = 'gpt-4o-mini'

    def on_process(self, obj, **kwargs):
        joke = obj['joke']
        result = self.request(
            user=f'请用文字游戏让这个笑话更有趣：{joke}',
            temperature=0.7,
        )
        obj.update(
            polished_joke=result['content'],
        )
        return obj


class SummarizeJoke(ChatClient):
    """4. 定义第三步：一句话总结"""
    model = 'gpt-4o-mini'

    def on_process(self, obj, **kwargs):
        polished_joke = obj['polished_joke']
        result = self.request(
            user=f'用一句话总结以下笑话的核心笑点：{polished_joke}',
            temperature=0.7,
        )
        obj.update(
            summary=result['content'],
        )
        return obj

# 5. 用 Pipeline 组装完整工作流
model = skeletons.Pipeline(
    GenerateJoke(),
    PolishJoke(),
    SummarizeJoke(),
)

result = model({'topic': '程序员'})['summary']
print("最终总结：", result)
```

对比LangChain，LargeModelApp具有以下优点：

- LangChain的数据流传递需要手动显式的指定。LargeModelApp的流程采用图结构设计，使用`Pipeline(*modules)`和`Sequential(*modules)`串联起各个业务流程，只需显式确定流程的图框架，数据传递隐式传递，在代码实现上更加直观、便捷。
- LangChain在很多方法的实现上过度封装，允许自定义的地方相对较少，一些复杂的流程难以实现。LargeModelApp在统一模块化的外壳下，允许用户自定义实现自有的逻辑，在代码实现上更加**自由与灵活**。
- LargeModelApp使用统一的模块化设计，秉承逻辑与数据分离的编程思想，整个工作流的流程结构非常清晰，代码**可读性**更强，**可维护性**更高。
- LargeModelApp已实现了多种流程控制Pipeline，参考[components服务组件](components/README.md)，可以很便捷的拼接**各种**实际业务流程，更快速验证各种复杂的想法及业务场景。
- LargeModelApp还配备了完备的api接口流程，仓库内提供统一的 Pydantic 契约、FastAPI 装配、启动模板、异常收集、数据库集成和离线验收示例，更快速落地实现真实项目。
- LargeModelApp的流式图结构设计，天然契合工作流设计，可快速从各工作流平台（如dify、coze等低代码平台）迁移至本框架中。
- LargeModelApp配备了[skill开发指南](skills/app-development-guide/SKILL.md)，支持使用agent code基于该框架开发服务。

更多使用案例可参考[快速开始](#quick-start)


# 项目部署

```shell
git clone https://github.com/citisy/LargeModelApp.git
cd LargeModelApp
git submodule update --init --recursive
```

`components`、`workflows` 、 `utils` 和 `data_parse` 通过 Git 子模块获取。根目录的 [requirements.txt](requirements.txt) 是更广泛的依赖列表；接入具体模型 SDK、数据库或文件转换能力时，再根据实际使用的模块安装可选依赖。

# 使用文档

| 文档 | 使用场景 |
| --- | --- |
| [components：服务组件](components/README.md) | C1 请求、响应和业务入口；C2 YAML 装配与同步/异步 API；C3–C6 数据库、回调、SDK 和 Dify 辅助 |
| [workflows：任务编排](workflows/README.md) | W0 选择模块；W1 步骤契约；W2–W5 串联、批处理、分支、重试、回调和并发 |
| [utils：工具方法](utils/README.md) | U0 按任务定位；文件读写、转换、缓存、配置、日志及专业工具 |

# Quick Start

- [从 Dify 工作流中快速迁移项目](docs/quick_start/create_from_dify.md)
- [使用 Code Agent 快速搭建项目](docs/quick_start/create_from_agent.md)
