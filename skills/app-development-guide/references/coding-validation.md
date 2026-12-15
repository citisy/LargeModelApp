# Coding Conventions and Acceptance

## Style and Organization

- Use `snake_case` for files, functions, and variables; `PascalCase` for classes; and `UPPER_SNAKE_CASE` for constants. Names should describe business actions. Avoid meaningless `Manager` or `Helper` layers.
- Use 4-space indentation, follow nearby code for quoting and multiline arguments, and group imports into standard library, third-party packages, shared framework, and business modules. When an entry point delays framework imports to load the environment first, explain why in a Chinese comment.
- Keep related requests, responses, entry points, steps, and callbacks in one simple business file. Split files only for reuse or clearly independent responsibilities, not to create layers that merely forward calls.
- Use `__init__` for workflow assembly and configuration that genuinely requires runtime values, and `on_process` for business execution. Do not start actual business data collection, create tables, or submit tasks during module import or in constructors.
- When an inherited class variable only needs a fixed replacement value, override it in the subclass body, for example `sql_table = 'xxx'`, `sql_table = 'xxx'`, or `name = 'Processing name'`. Do not forward fixed values to the parent constructor or assign them through `self` after parent initialization. Even when `__init__` already assembles a workflow, move these fixed settings into the class body. Genuine runtime parameters may still be injected through configuration. Do not mutate class-level dictionary or list settings as temporary request state. Use framework properties and state that can only be set after parent initialization according to the actual API; do not shadow properties with same-name class variables.
- Do not use mutable default arguments in ordinary functions. Entry-point configuration may use `cfgs=None`. Use `Field(default_factory=...)` for Pydantic list and dictionary defaults.
- Write concise Chinese comments and docstrings, focusing on business rules, complex logic, reserved fields, and callback boundaries. Do not narrate code line by line or record the editing process.

Consult cross-document rules by responsibility; do not maintain duplicate copies here:

| Topic | Rule location |
| --- | --- |
| Framework reuse and protection, business and script directories, schema ownership | [Structure and Startup](project-structure.md) |
| Inheritance, reuse, and workflow assembly | [Inheritance, Reuse, and Workflow Decomposition](service-api.md#inheritance-reuse-and-workflow-decomposition), [The Required Way to Compose Workflow Steps](service-api.md#the-required-way-to-compose-workflow-steps) |
| Extracting inputs first, processing local variables, updating at the end, request context, and shared instance state | [Data Flow](service-api.md#data-flow) |
| Task IDs for requests and query targets, query naming | [Task Identifiers and Business Parameters](service-api.md#task-identifiers-and-business-parameters), [HTTP Methods and Execution Modes](service-api.md#http-methods-and-execution-modes) |
| Database modules, SQL callbacks, and table schemas | [Databases and Callbacks](data-callbacks.md) |

## Boundary Checks and Complexity Control

- Add necessary safeguards only at external inputs, system boundaries, and points of genuine uncertainty. Trusted internal calls should not repeatedly construct request models, check the same types, or test for null values. Do not pile up meaningless null or missing-field checks, `try/except` blocks, defaults, or fallback branches. Read established fields directly. Handle optional values and external failures according to actual contracts, without speculative fallbacks.
- Do not add complexity for speculative rare races or security boundaries. When it is genuinely needed, explain the failure path, likelihood, and code cost, then obtain the user's agreement before implementing it.
- Do not extract single-use functions in advance when they represent no clear concept, or replace business code with unnecessary generic abstractions.

## Simple Overrides of Inherited Class Variables

This applies whenever an inherited class variable only needs a fixed replacement value, not just to database configuration.

Prefer direct declaration:

```python
from workflows import skeletons


class F(skeletons.Module):
    a = ''


class Model(F):
    a = 'xxx'
```

Avoid forwarding fixed values through constructor arguments:

```python
class Model(F):
    def __init__(self, **kwargs):
        super().__init__(a='xxx', **kwargs)
```

Also avoid overriding instance attributes after parent initialization:

```python
class Model(F):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = 'xxx'
```

Handle values during construction only when they genuinely depend on runtime parameters, computation, or instance state. Do not keep an otherwise unnecessary `__init__` merely to override a class variable.

## Exceptions and Logging

Distinguish request validation errors, business rejections, external-call failures, and programming exceptions. Handle request validation at the entry point and use explicit contracts for business errors. Do not hide all failures with `except Exception: return {}`.

When explicitly raising exceptions in a service, prefer existing framework exceptions. For business-specific meanings, inherit the closest semantic exception class and define `code` and `message`; do not create another exception base hierarchy. Current definitions are in `workflows.exceptions`, not `workflows.callbacks`; the latter handles exception capture and failure callbacks. Choose the category using the exceptions section of `workflows/README.md`, then check the target class's constructor parameters.

| Scenario | Preferred exception |
| --- | --- |
| Missing or invalid business parameters at the entry point | `InputMissingException` / `InputInvalidException` |
| Input or empty data that violates the business contract | `InputDataException` / `NullDataException` |
| Service processing failure or timeout | `ServerException` / `TimeOutException` |
| Output data that violates the contract | `OutputDataException` |

```python
from workflows.exceptions import InputInvalidException, ServerException

# Only validate entry-point business rules; do not revalidate established field types internally.
raise InputInvalidException(keys='mode', reason='Unsupported processing mode')

# Define a subclass only when a distinct business failure is needed; use the target project's error-code contract.
class ProcessingException(ServerException):
    message = 'Processing did not complete'
```

Preserve exception `code` and `message` and let existing error callbacks convert the response. Do not replace raised errors with successful empty results or indiscriminately wrap every programming error as a business exception. Framework exception codes are business response codes; they do not automatically equal HTTP status codes.

Retry only calls confirmed to be retryable, using existing framework mechanisms rather than adding another generic retry layer internally. For operations that write data or produce external effects, determine retryability from the actual business contract; do not claim idempotency without evidence.

Use `self.logger` and existing logging callbacks. Include necessary task and step context in logs, but no passwords, tokens, database credentials, or real data from source services. Define start, success, and failure storage statuses through callback configuration; do not infer business completion from HTTP 200.

## Acceptance and Delivery

During development, first complete one flow that reaches business logic through configuration and returns a standard response, then expand to the remaining requirements. A successful standalone Python script is not a substitute for framework integration validation.

| Change scope | Required validation |
| --- | --- |
| Basic service | Template imports, valid requests, response wrapping, and rejection of missing required fields and incorrect types; the current request's task_id is at the top level, and the query target's task_id is inside kwargs |
| Configuration | Every import path resolves; URLs, two-level `Api` keys, and module directories follow the mapping; queries use GET and other APIs use POST by default, with correct synchronous/asynchronous entry points and response contracts |
| Multiple steps | Assemble only through Pipeline / Sequential and their existing derived wrappers, with interleaved operations represented as nodes; extract parameters at each step's start, compute with locals in the middle, and update together at the end; verify execution order, return values, and context propagation |
| Batch processing | Use Sequential for item-by-item iteration; verify one item, multiple items, empty input, and partial-failure behavior against the contract |
| Database | Base fields, timestamp indexes, engine, and character set match the default template; SQL files reside in the schema directory alongside service files; query paths contain fetch, and distinct outer/inner task_id values verify that target filtering and response tracking are not confused |
| SQL callbacks | Prefer SqlCallbackModule / SqlCallbackPipeline; verify fields, association keys, and write order for start/success/failure paths |
| Asynchronous execution | Submission receipt types are correct; queries/notifications reflect results and failures; do not document unimplemented capabilities as supported |
| Authentication | Unauthenticated requests are rejected, user ownership comes from authenticated identity, and preprocessing failures do not reach the executor |

Start with the [template tests](../assets/project/scrips/test_service.py) and adapt them to the new business logic. Offline tests must load real YAML, register routes through the framework assembler, and verify actual requests and responses rather than only calling ordinary business functions. Instantiate independent configuration in tests and isolate external APIs/databases with substitutes. Do not import `api_app.py`, which may parse CLI arguments and create all services. Track reusable validation scripts in version control; do not ignore the entire `scrips/` directory. Ignore temporary outputs individually as needed.

Database callbacks can use an in-memory cacher to record `cache_one` calls and verify write contents and timing. This demonstrates business integration only; it does not replace real MySQL schema and SQL integration tests. Use a designated test environment for real integration testing, never production credentials from the source project.

Final checks:

1. Business logic is in `models/`, YAML in `configs/`, and ad hoc execution, validation, design helpers, and other scripts outside service conventions in `scrips/`. Startup files contain no business pipelines.
2. The project does not depend on absolute paths on a developer's machine. Framework sources, the Python environment, and installation commands are documented.
3. Only requested capabilities are implemented, without unnecessary databases or queues.
4. All instructions, examples, and configuration use new business information or fictional values, without source-project identifiers or code.
5. The new project's README, API documentation, and AGENTS constraints match the implementation. Coding conventions are written into AGENTS, and configuration and database changes are documented.
6. Report checks performed, unverified areas, and reasons. Distinguish offline tests using substitutes from real external integration tests; do not present syntax checks as successful integration tests. End with a commit message, and do not create a commit unless the user asks.
