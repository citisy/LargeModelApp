# Databases and Data Callbacks

All names, fields, and SQL on this page are fictional teaching examples. Define schemas and association keys for the new requirements; do not carry business data models over from the source service.

## Choose a Database Integration Approach First

| Requirement | Default choice |
| --- | --- |
| Store a single step's result and start/success/failure status | Use or inherit `_callbacks.SqlCallbackModule` |
| Store results and status for an entire multi-step workflow | Use or inherit `_callbacks.SqlCallbackPipeline`, composing implementation classes internally |
| Custom queries, conditional updates, transactions, or other database operations | Inherit `db.SqlDbModule` and reuse `self.cacher` |

Do not create a separate database operation class for ordinary storage; first configure the callback's stored fields and association keys. Configure or inherit `SqlSuccessCallback` / `SqlErrCallback` separately only for special callback requirements that the lifecycle wrappers cannot express. Do not both automatically attach and manually register callbacks for the same persistence boundary, causing duplicate writes.

Database modules use `sql_table`, and SQL callbacks use `sql_table`; do not mix their configurations. Default connections come from `MYSQL_*`; override them through `cacher_kwargs`. See "Custom Database Operations" below for specific parameters. Follow [Schema File Locations](project-structure.md#schema-file-locations) for schema placement, and configure stored fields and start/success/failure timing as described on this page.

## Default Table Schema Template

Use this template for new business tables, replacing the table name and table comment, then adding business fields and necessary association indexes:

```sql
CREATE TABLE `xxx` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `create_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Creation time',
  `update_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Update time',
  `code` int(11) DEFAULT NULL COMMENT 'Status code',
  `error_msg` mediumtext COMMENT 'Error message',
  PRIMARY KEY (`id`),
  KEY `idx_xxx_create_time` (`create_time`) USING BTREE,
  KEY `idx_xxx_update_time` (`update_time`) USING BTREE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='xxx';
```

`xxx` is a placeholder. The two timestamp indexes must have different names. Preserve the auto-increment primary key, database-maintained creation/update timestamps, status code, and error-message columns. The corresponding callback settings are `status_code_key='code'` and `status_msg_key='error_msg'`. Business code does not need to assign timestamp values separately. Choose additional field types, unique constraints, and query indexes according to actual requirements; do not impose the example task fields on every table.

## Custom Database Operations

The following query example maps `/p1/fetch/task` to `models/fetch/task.py`. The outer `task_id` tracks the current query, while the inner `kwargs.task_id` selects the target data:

```python
from pydantic import BaseModel, Field

from components import base, db, template


class Req(BaseModel):
    task_id: str = Field(min_length=1, max_length=100, strict=True)


class Request(template.BaseRequest):
    kwargs: Req


class FetchTaskResult(db.SqlDbModule):
    sql_table = 'example_task_result'

    def on_process(self, obj, **kwargs):
        target_task_id = obj['task_id']

        record = self.cacher.get_one(task_id=target_task_id, convert_to_json=True)

        obj.update(record=record)
        return obj


class Model(base.BaseModelWithoutDb):
    def __init__(self, cfgs=None, **kwargs):
        super().__init__(FetchTaskResult(), **kwargs)
```

`SqlDbModule` creates `MySqlCacher(table=self.sql_table, **self.cacher_kwargs)`. The underlying cacher reads defaults at import time from `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PWD`, and `MYSQL_DB`. The default address is `127.0.0.1:3306`; the username, password, and database name are empty. 

Specify the table name only through `sql_table`; do not also pass `table` in `cacher_kwargs`. Declare fixed settings such as `sql_table`, `sql_table`, and `cacher_kwargs` as subclass class variables. Do not add constructors solely to pass fixed values to `super().__init__`.

The example filters data by the inner target `task_id`. `BaseModelWithoutDb` preserves the outer query `task_id` in the execution context and at the response's top level; it is not used to filter target records. Store the query result in `obj['record']`. For missing records, preserve the cacher's return convention instead of adding fallbacks such as `or {}`. `target_task_id` is only a local variable name, not a new request field. The database auto-increment primary key `id` may remain; it need not become another task-tracking identifier.

The framework does not create tables automatically. Deliver SQL according to [Schema File Locations](project-structure.md#schema-file-locations) and specify who should execute it and in which environment.

Prefer existing methods such as `get_one`, `get_batch`, and `cache_one`, together with `convert_to_json`. Let the cacher handle ordinary filtering. Use `self.cacher.connection` directly only for atomic updates, transactions, or complex queries that these methods cannot express, still reusing the existing connection and passing SQL values as parameters. Construct sorting and expressions in business code from enums; do not pass raw user-provided SQL through.

`cache_one` allows duplicate inserts by default. For update semantics, explicitly set `allow_duplicates=False` and provide matching conditions. Do not assume it is a database-native atomic upsert. `SqlDbModule` wraps only `pymysql.err.OperationalError` from `get_one` and `cache_one` with at most 3 attempts, including the initial attempt, 5 seconds apart. `get_batch`, direct connection operations, and cachers used by standalone callbacks do not automatically receive this retry layer.

## Saving Results Through Lifecycle Callbacks

SQL callbacks come from `components._callbacks`. Configure them through `SqlCallbackModule` / `SqlCallbackPipeline` by default, using `sql_table` and their own `cacher_kwargs`.

| Setting | Source and purpose |
| --- | --- |
| `start_cacher_keys` | Extract from the input `obj` at the start |
| `end_cacher_keys` | Extract from the output `obj` on successful completion |
| `err_cacher_keys` | Extract from the `obj` received by the callback on failure; it is not guaranteed to be the last step's intermediate result |
| `global_cacher_keys` | Extract from callback attributes and execution context, such as `task_id` |
| `filter_mapping` | `{database_column: input_or_context_field}`, used to locate the same record |
| `status_code_key`, `status_msg_key` | Column names for status codes and error messages |
| `processing_code`, `success_code`, `error_code` | Defaults 100, 200, and 500; these are stored business statuses, not HTTP statuses |
| `add_start_cacher`, `add_end_cacher` | Control writes at the success callback's start/end stages |
| `add_success_callback`, `add_err_callback` | Callback attachment switches in the lifecycle wrappers; both are enabled by default in the current version. Check `gen_kwargs` dependencies on callback state before changing them |
| `allow_duplicates` | Defaults to false for SQL success callbacks; the business contract must define the corresponding record-update semantics |

Callbacks usually save only fields that exist and are not `None`; do not rely on them to write missing fields as NULL automatically. Before using `filter_mapping`, confirm that the key is actually available at the relevant stage, especially during the initial write. Do not assume that context automatically becomes the input `obj`.

### Fictional Start, Success, and Failure Records

Place the following classes in the target business file. Import `ProcessText` from the [template business module](../assets/project/models/process.py). Explicitly add the context task ID to the inner input so the start callback can locate the record. The inner workflow inherits `SqlCallbackPipeline`, which automatically attaches success and failure callbacks, ensuring storage occurs before response wrapping.

```python
from components import base, _callbacks
from workflows import skeletons
from models.process import ProcessText


class PrepareTaskRecord(skeletons.Module):
    def on_process(self, obj, *, task_id, **kwargs):
        obj.update(task_id=task_id)
        return obj


class SaveTextPipeline(_callbacks.SqlCallbackPipeline):
    sql_table = 'example_task_result'
    filter_mapping = {'task_id': 'task_id'}
    start_cacher_keys = ['task_id']
    end_cacher_keys = ['text', 'length']
    err_cacher_keys = ['task_id']
    global_cacher_keys = ['task_id']
    status_code_key = 'code'
    status_msg_key = 'error_msg'

    def __init__(self, **kwargs):
        super().__init__(ProcessText(), **kwargs)


class PersistedModel(base.BaseModelWithoutDb):
    def __init__(self, cfgs=None, **kwargs):
        super().__init__(
            PrepareTaskRecord(),
            SaveTextPipeline(),
            **kwargs,
        )
        self.ignore_errors = False
```

`PrepareTaskRecord` adapts internal callback input for ordinary processing tasks: it writes `task_id` from the trusted context into the callback input to satisfy the start callback's filtering requirements, without changing the HTTP request hierarchy. Do not apply this example directly to query workflows containing a target `kwargs.task_id`, because it would overwrite the target ID. Queries normally only read target records; they do not write the current query's status back to the target task. The updated object retains this field, and the response model selects the fields exposed in the final HTTP output.

If this service is in `models/process.py`, its schema file should be `models/sql_schemas/example_task_result.sql`. If the service moves to `models/l1/process.py`, move the SQL to `models/l1/sql_schemas/example_task_result.sql` as well:

```sql
CREATE TABLE `example_task_result` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `create_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Creation time',
  `update_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Update time',
  `code` int(11) DEFAULT NULL COMMENT 'Status code',
  `error_msg` mediumtext COMMENT 'Error message',
  `task_id` varchar(100) NOT NULL COMMENT 'Task association key',
  `text` text COMMENT 'Processed text',
  `length` int(11) DEFAULT NULL COMMENT 'Text length',
  PRIMARY KEY (`id`),
  KEY `idx_example_task_create_time` (`create_time`) USING BTREE,
  KEY `idx_example_task_update_time` (`update_time`) USING BTREE,
  UNIQUE KEY `uk_example_task_id` (`task_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Example task results';
```

This example uses one record per task ID. The public request model should limit `task_id` length to match the schema. Whether tasks may be rerun or results overwritten depends on the user's requirements; do not treat a unique index as a general idempotency mechanism.

Execution proceeds as follows: prepare business input → start callback writes 100 → execute business logic → success callback updates to 200, or failure callback saves the framework exception's business code (500 for ordinary exceptions) and error message. Callback database writes and business actions do not automatically share a transaction. Do not claim data was saved if the write failed; test actual error propagation. If only a new record at completion is needed, prefer setting `add_start_cacher=False`, `add_end_cacher=True`, and `allow_duplicates=True` on these wrappers, then adjust association keys and unique indexes to the result-table contract.

For single-step persistence, inherit `SqlCallbackModule` and implement `on_process` using the same table, field, and status settings. For persistence across multiple implementation classes, inherit `SqlCallbackPipeline` and assemble them with `super().__init__(StepA(), StepB(), **kwargs)`. Both automatically attach callbacks. Do not manually write SQL in `on_process` again to save statuses and results, or switch to `SqlDbModule` for ordinary uploads.

## Database-Backed Entry Points

Use `BaseModelWithSqlDb` only when the entry point genuinely needs to find or create a task record by `task_id`. With the default `query_data_first=True`, it queries data and parses JSON. If no record is found, it first inserts the task ID and retains the new row ID, then sets the task ID and merges business `kwargs`, with business fields overriding existing fields of the same name.

This entry point uses the outer `task_id` from context, so it is not the default choice for queries that read data by an inner target ID. Use the `BaseModelWithoutDb` and `FetchTaskResult` combination above for query APIs to avoid finding or creating target-table records under the current query ID.

`query_data_first=False` skips lookup and creation and merges into an empty dictionary. It does not automatically save merged parameters, final output, or exceptions. For ordinary result storage, use `BaseModelWithoutDb` containing SQL callback modules or pipelines. When only one step needs custom database operations, combine an ordinary entry point with `SqlDbModule`.

## HTTP Callbacks and Other Outputs

When an external HTTP address must be notified, inspect and reuse `_callbacks.UrlSuccessCallback` and `UrlErrCallback`, passing `callback_url` through the execution context. `BaseRequest` does not include this field by default; explicitly define and validate it in the actual request. URL callbacks use different templates and response formats from SQL callbacks. Check current signatures and the destination contract before use; do not copy database callback configuration directly.

Add external notifications only when the user's business requires them, and use controlled test endpoints for integration testing. Do not use actual addresses from the source service. When file records are needed, first check shared callback and caching capabilities. The target project defines result-file paths and task context conventions.
