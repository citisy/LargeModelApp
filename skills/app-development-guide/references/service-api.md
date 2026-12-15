# Services, Workflows, and API Definitions

## Contracts and Entry Points

Use the [complete fictional service](../assets/project/models/process.py) as a reference and preserve these responsibilities:

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Business parameters | `Req(pydantic.BaseModel)` | Field types, ranges, enums, and input constraints |
| Request envelope | `Request(template.BaseRequest)` | Declare `kwargs: Req` and inherit the shared `task_id` |
| Business entry point | `Model(base.BaseModelWithoutDb)` | Assemble processing steps in the constructor |
| Processing step | `skeletons.Module` | Perform one clearly defined processing action in `on_process` |
| Business result | `Res(pydantic.BaseModel)` | Define business output fields |
| Response envelope | `Response(template.BaseSuccessResponse)` | Declare `data: Res` and reuse shared response fields |

By default, each endpoint has its own module containing `Model`, `Request`, and `Response`; internal steps use specific business names. Existing projects may retain contracts with multiple entry points in one file; migration is not mandatory. Do not replace a well-defined parameter model with `kwargs: dict`.

`BaseRequest` includes `task_id` but not `kwargs`; batch input may be declared as `list[Req]`. Choose `Field(strict=True)`, enums, and extra-field rules according to the API contract. Do not repeatedly validate types internally when the entry point already guarantees them.

Validate external input once with Pydantic at the entry point. Trusted internal calls use the established values directly. Follow [Coding Conventions](coding-validation.md#boundary-checks-and-complexity-control) for other boundary checks.

### Task Identifiers and Business Parameters

Organize ordinary processing requests as follows: `Req` declares business parameters, and the current request's task identifier is at the top level:

```json
{"task_id": "demo-001", "kwargs": {"text": "sample text"}}
```

By default, reuse the top-level `task_id` for the current request's logs, asynchronous receipt, response, and task-record association. Do not generate additional tracking identifiers such as `request_id`, `job_id`, or `trace_id` without a requirement for a separate business identity. A database auto-increment `id` may still serve as an internal primary key.

When querying data by task, distinguish the current query from the task being queried:

```json
{
  "task_id": "query-001",
  "kwargs": {
    "task_id": "target-001"
  }
}
```

| Location | Meaning | How the module reads it |
| --- | --- | --- |
| Top-level `task_id` | The current query's task ID, used for logs, receipts, and the response's top level | Explicit context parameter `task_id` or execution context |
| `kwargs.task_id` | The ID of the task whose data is being queried, used for database filtering | `target_task_id = obj['task_id']` after request unpacking |

The business parameter model for a query API must declare the inner `task_id`. Put other parameters, such as filters and pagination, in `kwargs` as well. `target_task_id` is only a local variable that distinguishes the meanings, not an additional request field. Do not overwrite the current request context with the target ID or use the outer query ID to retrieve the target record. The response's top level and asynchronous submission receipt still return `query-001`; the target ID may remain in the business data. See [Databases and Callbacks](data-callbacks.md) for a concrete query example.

## Data Flow

```text
HTTP: {task_id, kwargs, other top-level context}
  → Route validates the request and converts it to a dictionary
  → BaseTaskPipeline.gen_kwargs: top-level fields other than kwargs enter the context
  → on_process_start: extract kwargs from the request
  → StepA(obj, task_id=..., **context)
  → StepB(return value of StepA, task_id=..., **context)
  → on_process_end: {task_id, data: result of the final step}
  → response_template serializes the response, providing code, message, and other fields
```

The business parameter dictionary is `obj`; the execution context is the method's `**kwargs`. Do not confuse them. For dictionary processing, default to `obj.update(...)` followed by `return obj`, preserving other fields and overwriting old values with newly computed values of the same name. Do not rebuild the entire dictionary with `return {'a': value, **obj}` or `return {**obj, 'a': value}`; the first form also lets old values overwrite new ones. Return a new structure only at an explicit output projection, aggregation, or type-conversion boundary.

This updates the object currently received by `on_process`. The framework may copy input according to its `inplace` configuration, so do not promise that the caller's original object is modified. Do not store request-scoped information such as users or tasks on shared `self` instances or class attributes.

Organize variables in every `on_process` in this order:

1. Extract all input fields needed by the step at the beginning, such as `a = obj['a']` and `b = obj['b']`. Receive context through explicit parameters or read it from `kwargs` at the beginning.
2. Use local variables for processing and receiving results in the middle, such as `c, d = self.func(a, b)`. Do not interleave input-dictionary reads, computation, and writes.
3. Write output variables together at the end with `obj.update(c=c, d=d)`, immediately followed by `return obj`, preserving other fields. Use `update` only to write results; complete computation and external calls beforehand.

This is a code organization rule within each Module, not a requirement for a Pipeline to read every later step's fields before execution. A later step still reads data produced by an earlier step at its own start. Do not add meaningless same-name assignments for existing parameters, invent defaults, or repeat validation just to centralize parameter extraction.

`BaseLogPipeline` provides timing and error logs and converts exceptions into responses; it defaults to `ignore_errors=True`. Check the response model when choosing error behavior: business error dictionaries may lack `data` and cannot be forced through a response model that accepts only successful results. When an error envelope is needed, design a matching response contract instead of returning failure as a successful empty dictionary.

## Choosing a Workflow

| Scenario | Usage |
| --- | --- |
| One action | `Module.on_process` |
| Multiple steps in sequence | `Pipeline(A(), B())` |
| Process multiple inputs item by item | `Sequential(Input(), A(), B(), BaseSequentialOutput())` |
| Custom item-by-item input | Inherit `BaseSequentialInput` and `yield` in `on_process` |
| Preserve original input after item-by-item execution | End with `KeepSequentialOutput()` |
| Conditional selection | Return a branch index or name from `SwitchPipeline.switch` |
| Retryable calls | `RetryModule` or `RetryPipeline`, with explicit error types and attempt counts |
| Repeated execution | `LoopModule` / `LoopPipeline`, with an explicit `check` termination condition |

Constructing steps does not execute the workflow; calling the instance does. Usually override only `on_process`. Before overriding `on_process_start` or `on_process_end`, check the parent's data preparation or wrapping responsibilities. A plain `Pipeline` does not unpack HTTP requests for you.

Framework retries depend on raised exceptions; returning an error dictionary does not trigger retries. For functions containing `yield`, check whether errors during later generator iteration fall within the retry scope. Do not hide known business failures by stacking retry layers.

### Inheritance, Reuse, and Workflow Decomposition

Place new reusable business methods in business base classes that inherit the framework's Module. Implementation classes inherit them and call the methods through `self`. Define these base classes inside the business project; modifications to the shared framework still follow [Development Boundaries](project-structure.md#development-boundaries-and-responsibilities). Do not define a module-level `normalize_text` for business classes to import and call. Do not create a shared base class in advance for a simple expression used only once. Continue calling existing framework utility functions directly; do not wrap them again merely to enforce inheritance.

```python
from workflows import skeletons


class TextMethods(skeletons.Module):
    def normalize_text(self, text):
        return ' '.join(text.split())


class NormalizeText(TextMethods):
    def on_process(self, obj, **kwargs):
        text = obj['text']

        text = self.normalize_text(text)

        obj.update(text=text)
        return obj


class MeasureText(TextMethods):
    def on_process(self, obj, **kwargs):
        text = obj['text']

        text = self.normalize_text(text)
        length = len(text)

        obj.update(text=text, length=length)
        return obj
```

These two implementations demonstrate inheritance-based reuse of the same method and may be used in different workflows. Implement each workflow step as a separate Module and compose them through Pipeline or Sequential. Regardless of workflow length, do not manually chain multiple steps inside one `on_process`:

```python
class BuildResult(skeletons.Module):
    def on_process(self, obj, **kwargs):
        text = obj['text']

        length = len(text)

        obj.update(length=length)
        return obj


class TextPipeline(skeletons.Pipeline):
    def __init__(self, **kwargs):
        super().__init__(NormalizeText(), BuildResult(), **kwargs)


assert TextPipeline()({'text': ' sample   text '}) == {
    'text': 'sample text', 'length': 11,
}
```

For item-by-item iteration, reuse the same implementation classes and compose them with Sequential. The default input and output nodes handle iteration and aggregation:

```python
class TextBatch(skeletons.Sequential):
    def __init__(self, **kwargs):
        super().__init__(NormalizeText(), BuildResult(), **kwargs)


assert TextBatch()([{'text': ' a  b '}, {'text': ' c '}]) == [
    {'text': 'a b', 'length': 3}, {'text': 'c', 'length': 1},
]
```

These classes accept already-unpacked business input. The HTTP entry point still assembles steps through the Pipeline-based `BaseModelWithoutDb`, preserving request unpacking and response wrapping. Use Sequential for item-by-item iteration. For branching, retries, and repeated execution, choose existing framework nodes or derived wrappers from the table above. Internal multi-step composition must still follow the Pipeline / Sequential rules instead of manually calling child modules.

### The Required Way to Compose Workflow Steps

Do not store workflow steps as `self.f1 = F1()` and `self.f2 = F2()` in a plain Module's constructor and then manually schedule `op1()` → `self.f1(obj)` → `op2()` → `self.f2(obj)` → `op3()` in `on_process`. This organization is prohibited even if return values and `**kwargs` are passed manually. Never call a child module's `on_process` directly to bypass its lifecycle.

Extract the interleaved operations as `Op1`, `Op2`, and `Op3`, then pass them to Pipeline in order with the existing steps. The following illustrates the assembly structure; each step overrides `on_process` in the actual implementation:

```python
class Op1(skeletons.Module):
    pass


class F1(skeletons.Module):
    pass


class Op2(skeletons.Module):
    pass


class F2(skeletons.Module):
    pass


class Op3(skeletons.Module):
    pass


class Model(skeletons.Pipeline):
    def __init__(self, **kwargs):
        super().__init__(
            Op1(),
            F1(),
            Op2(),
            F2(),
            Op3(),
            **kwargs,
        )
```

If the input is a list to process item by item, use `skeletons.Sequential` with the same ordered steps. Do not manually loop over and schedule these steps in a plain Module. Assembly classes declare the workflow in their constructors; do not also implement `on_process` to execute the nodes again. A plain Module may call inherited helper methods to perform a single step, but must not hide a multi-module workflow inside those helpers.

## YAML Registration

See [example.yml](../assets/project/configs/example.yml) for a complete example.

### Default Path-to-Directory Mapping

For a project named `p1`, the following are business paths before execution suffixes are appended. Use the top-level key `Api` in `config.yml` or the environment-specific configuration file. Always use exactly two levels of path keys; do not increase YAML nesting with URL depth.

| Business path | First-level `Api` path | Second-level path | `model_instance` | Business file |
| --- | --- | --- | --- | --- |
| `/p1/p2` | `/p1` | `/p2` | `models.p2.Model` | `models/p2.py` |
| `/p1/p2/p3` | `/p1/p2` | `/p3` | `models.p2.p3.Model` | `models/p2/p3.py` |
| `/p1/p2/p3/p4` | `/p1/p2` | `/p3/p4` | `models.p2.p3.p4.Model` | `models/p2/p3/p4.py` |
| `/p1/p2/p3/p4/p5` | `/p1/p2` | `/p3/p4/p5` | `models.p2.p3.p4.p5.Model` | `models/p2/p3/p4/p5.py` |

For two-segment URLs, split by segment. For URLs with three or more segments, use the first two segments as the first-level path and the remainder as the second-level path. To derive the module import path, remove the project prefix `/p1`, replace remaining `/` characters with `.`, prepend `models.`, and append `.Model`. Request and response classes use the same module prefix. By default, business path segments use `snake_case` names valid as Python module names.

The logical names of a two-segment path are `p1` and `p2`, but the YAML must contain `/p1` and `/p2`: the current assembler uses FastAPI prefixes and routes directly and does not add `/` automatically. Do not repeat the project name in import paths. For layouts where a module/package also serves as an endpoint, see "Business Files for API Paths" in [File Structure](project-structure.md).

```yaml
Api:
  /p1/p2:
    /p3/p4:
      method: post
      add_sync: true
      add_async: true
      model_instance: models.p2.p3.p4.Model
      request_template: models.p2.p3.p4.Request
      response_template: models.p2.p3.p4.Response
      async_response_template: models.p2.p3.p4.AsyncResponse
```

This snippet requires the target module and contract classes to be implemented. It registers `POST /p1/p2/p3/p4/sync` and `POST /p1/p2/p3/p4/async`, without additionally registering the original business path. Execution suffixes do not map to business directories or class names.

### HTTP Methods and Execution Modes

- Query paths default to `*/fetch/*`, such as `/p1/fetch/task` or `/p1/p2/fetch/task`. The first uses first-level `/p1/fetch`, second-level `/task`, and class path `models.fetch.task.Model`; the second uses first-level `/p1/p2`, second-level `/fetch/task`, and class path `models.p2.fetch.task.Model`. Append `/sync` and `/async` to these business paths.
- Query APIs default to `method: get`; creation, modification, processing, and other APIs default to `method: post`. Do not rely on the framework's POST default to express API intent.
- For both API types, explicitly set `add_sync: true` and `add_async: true` by default. Both framework defaults are false; omitting them does not automatically create both entry points. If the user or an existing API contract explicitly specifies different behavior, configure it accordingly and record it in the API documentation.
- Synchronous execution returns business results; asynchronous execution returns a submission receipt. Define `Response` and `AsyncResponse` separately. Using GET for a query does not change the asynchronous receipt semantics.
- The current generic GET assembler treats the Pydantic `request_template` as a request-body parameter; it does not automatically parse fields from URL query parameters. If query strings are required, first check the target project's existing GET assembly methods. Only if those are insufficient, add a thin adapter in the business project that validates input at the entry point, converts it to the existing workflow request structure (including `task_id` and `kwargs`), and invokes the supplied executor while preserving configuration for both entry points. Do not modify the shared framework or copy business logic for this purpose.

| Field | Meaning |
| --- | --- |
| First-/second-level paths under `Api` | Combine the business prefix and endpoint |
| `apply` | Skip when false; enabled when omitted |
| `method` | Explicit `get` / `post`, chosen using the defaults above |
| `model_instance` | Import path of the entry-point class; the assembler creates it through `from_configs` |
| `request_template`, `response_template` | Request and synchronous response models |
| `async_response_template` | Submission receipt model used only by asynchronous endpoints |
| `model_configs` | Configuration passed to framework `from_configs`, following its current class-name/instance-name lookup convention |
| `add_sync`, `add_async` | Append `/sync` and `/async`, respectively; register the original path when neither is enabled |
| `num_async_worker` | Thread count per asynchronous executor; default 5 |
| `app_func` | Specialized route assembler for authentication, documentation, or similar purposes |
| `method_configs` | FastAPI parameters such as route summaries and tags |

Do not treat YAML routing configuration as a mere checklist: every import path must resolve, and registered requests and responses must be verified through the actual assembler. `Global.num_process` controls service process count, which differs from thread-pool size.

The asynchronous executor immediately returns `task_id`, `data.state`, and `data.wait_queue`, describing the state at submission time. `state` may already be `FINISHED`; do not assert that it must be `PENDING`. Background exceptions do not change an HTTP receipt that has already been sent. To display completion status, design separately persisted results and query/notification mechanisms. Do not treat thread-pool state as the final business result.

## Integrating a Unified Entry Point When Login Is Required

Authentication is an application capability of the new project; the shared framework does not automatically provide `models.auth`. Reuse an existing authentication entry point in the target project. If none exists, implement an authentication service and unified assembly function according to the user's requirements, without copying account structures or permission rules from the source project.

POST APIs that require login must reuse the project-level `add_authenticated_post` in `models/auth/api.py`. Do not create a separate route-authentication implementation for each domain.

The unified interface convention is:

```yaml
app_func: models.auth.api.add_authenticated_post
inject_user_id: true
before_process: models.example.access.PrepareRequest
```

This is an integration snippet, not a complete route ready to copy. Configure `models.example.access.PrepareRequest` only when the target business requires preprocessing and the class has been implemented.

`add_authenticated_post` should accept the framework-supplied `app`, `router_path`, `api_path`, `func`, request/response templates, `func_configs`, and `method_configs`, plus the two optional settings `inject_user_id` and `before_process`. At the FastAPI route layer, perform these actions in order:

1. Parse the request and validate the logged-in identity. The authentication service validates tokens and users; authentication failure returns the agreed HTTP error directly.
2. If a user ID is needed, write it to the request's top level, overriding any client-supplied value with the same name. Ordinary business steps receive it through context parameters.
3. If a preprocessing module is configured, have it receive and return the complete request. Do not invoke the executor if permission checks or preliminary writes fail.
4. Call the framework-supplied `func(request_data, **func_configs)`. The assembled executor determines whether execution is synchronous or submitted asynchronously.

Keep specific permissions and record preparation in `models/<domain>/`, not in the generic authentication entry point. `Depends` works only within FastAPI's dependency resolution chain; ordinary workflow methods cannot use it to obtain users automatically. Test unauthenticated requests, valid identities, client-forged ownership, and prevention of task submission when preprocessing fails.
