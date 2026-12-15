# File Structure and Service Startup

## Development Boundaries and Responsibilities

- Place business logic in the corresponding domain or endpoint module under `models/`, and API mappings and environment-specific listener settings under `configs/`. Entry points only load configuration and the environment, assemble the application, and start it; they do not contain business workflows.
- `components`, `workflows`, and `utils` are external shared framework packages. Locate documentation using the [Shared Framework Reading Index](../SKILL.md#shared-framework-reading-index). Prefer calling or inheriting existing methods, classes, and workflows; add business implementations only when existing capabilities are insufficient. Without explicit user authorization to modify the shared framework, only read, call, and inherit from it. Do not edit its source or create empty packages with the same names to hide missing dependencies.
- Implement only explicit requirements. Do not introduce databases, Redis, authentication systems, message queues, or generic abstractions in advance. Synchronous and asynchronous entry points do not require these capabilities. When needed, reuse existing workflows and database wrappers instead of creating a generic scheduler or another database abstraction layer.
- Use real business examples only to understand organization. The final project and its documentation must not carry over product names, platform names, APIs, table names, field sets, business prompts, internal addresses, credentials, or copied business implementations from the source project. Reuse only framework usage patterns and redesign the business logic for the new requirements.

## Target Structure

Create directories as needed; do not add empty layers without implementations. A real service should at least include an entry point, configuration, business modules, dependencies, and usage instructions. Add the corresponding files when databases or automated tests are involved.

```text
new_service/
├── api_app.py                 # Single-worker entry point and importable app
├── run_api.py                 # Multi-worker startup
├── requirements.txt          # Runtime dependencies
├── requirements-dev.txt      # Validation dependencies
├── .gitignore
├── AGENTS.md                 # Project development boundaries and conventions
├── README.md                 # Features, environment, startup, documentation links
├── configs/
│   ├── example.yml           # Local API and model configuration
│   └── release.yml           # Provide and verify when production deployment is needed
├── models/
│   ├── <endpoint>.py         # Two-segment URL: models.<endpoint>.Model
│   ├── sql_schemas/          # SQL for sibling endpoints; create only if a database is needed
│   └── <domain>/             # Create nested packages for deeper URLs
│       ├── <business>.py     # Requests, responses, entry point, steps, related callbacks
│       └── sql_schemas/      # SQL for sibling business files; create only if a database is needed
├── docs/
│   └── api.md
└── scrips/                   # Ad hoc execution, validation, and design helper scripts
    └── test_service.py       # Reusable offline validation, tracked in version control
```

Business capabilities genuinely reused across multiple domains may live in an appropriate module. Query APIs default to `models/fetch/`, and authentication entry points to `models/auth/`. A simple domain usually needs only one business file; do not require separate controller/service/repository layers.

Place scripts that do not follow service coding conventions in the root `scrips/` directory, including ad hoc execution, validation, design helpers, and one-off integration code. Use the directory name `scrips`; do not create `scripts/` as a substitute. When promoting a script to a production service, organize it according to framework conventions and move it into the corresponding business module. Production business logic must not depend on temporary scripts as runtime entry points.

### Business Files for API Paths

Create modules according to the "Default Path-to-Directory Mapping" table in [Services and APIs](service-api.md). Remove the project name from the URL and map the remaining segments directly, without inserting extra layers such as `task.py` or `service.py`. For example, `/example/process` in project `example` maps to `Model` in [models/process.py](../assets/project/models/process.py).

If both `/p1/p2` and `/p1/p2/p3` exist, make `p2` a package and place its endpoint definitions in `models/p2/__init__.py`. Do not create both `p2.py` and `p2/`. Apply the same rule at deeper levels. Continue to reuse or inherit shared business steps instead of copying them for each endpoint.

`components/`, `workflows/`, and `utils/` come from the companion framework and must be importable through `PYTHONPATH` or the installed environment. Do not copy them into the new project or assume that public PyPI packages with matching names provide them. Record the framework location and version in the new project's documentation.

### Schema File Locations

Place `sql_schemas/` inside `models/`, at the same directory level as the service code files that use the tables. Do not place it at the project root or add another directory named after the service file.

| Service file | SQL directory |
| --- | --- |
| `models/model.py` | `models/sql_schemas/` |
| `models/l1/model.py` | `models/l1/sql_schemas/` |
| `models/l1/l2/model.py` | `models/l1/l2/sql_schemas/` |

Name each file after its table, for example `models/sql_schemas/example_task_result.sql`. When multiple services share a table, reuse the schema file in its owning module instead of duplicating definitions.

## Copyable Startup Template

[assets/project](../assets/project/) contains entry points, configuration, purely local business logic, and offline tests. All example names are fictional. The template listens on `127.0.0.1:8000` by default; adjust it to the user's deployment requirements.

Run the following from the new project root, adapting paths and the Python command to the target environment:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
$env:PYTHONPATH = 'C:/path/to/framework'
.venv/Scripts/python.exe -m unittest discover -s scrips -v
.venv/Scripts/python.exe api_app.py -c example.yml
```

Documentation is available at `http://127.0.0.1:8000/example/docs`. Example request:

```json
{"task_id": "demo-001", "kwargs": {"text": "  sample   text  "}}
```

Submitting to `/example/process/sync` produces the business result `{"text": "sample text", "length": 11}` in the standard response's `data` field. `/example/process/async` returns submission status. This template does not store results, so it does not provide result queries. If the user requires asynchronous results to be queryable, implement both persistence and a query API.

For multiple workers, use `python run_api.py -c example.yml`. The template calls `uvicorn.run('api_app:app', ...)` inside the startup script's main guard; it does not start a server on module import. `api_app.py` creates the application when imported. Test business logic by calling the assembler directly rather than importing the full entry point with command-line parsing.

## Loading Configuration and the Environment

The template initializes in this order: read CLI arguments and YAML → write `Global` values to the process environment → load dotenv → import the framework and create the application. This ensures environment configuration is ready before the first framework import. Use PyYAML to read startup configuration, avoiding an early import of the entire shared framework merely to read configuration before setting the environment.

`-c` first uses the specified path if it exists; otherwise it reads a file with that name under `configs/`. The single-worker entry point also supports `-e`, defaulting to `.env` or `configs/.env`. The multi-worker entry point accepts only `-c`; its environment comes from the process or the default dotenv file. dotenv does not overwrite existing environment variables. Do not put credentials in `Global`.

Framework settings such as MySQL configuration may be stored as class attributes at import time. Set them before the first import and restart the process after changes. The template's `requirements.txt` covers only the minimal service and the base framework dependencies it imports. Add `pymysql` when integrating SQL and other SDK dependencies according to actual imports. Verify the target Python environment instead of copying the source project's entire dependency list.

## Project Documentation and Deliverables

The generated `readme.md` describes the target project's actual capabilities, working directory, framework dependencies, environment variables, startup commands, and a minimal request. `docs/api.md` documents each actual endpoint's path, method, authentication, parameters, responses, failure behavior, and asynchronous result contract.

Update `docs/api.md` when APIs change, and the project README when runtime configuration changes. Preserve the target project's filename casing. Document database schema changes and how to apply them.

Write applicable project constraints from this guide's references into the target `AGENTS.md`, merging with existing constraints where present. Use links relative to the target files, not paths on a developer's machine. Add deployment files only when deployment is requested. Referenced Dockerfiles, configuration files, and dependencies must actually exist; do not deliver Compose configuration that references missing files.
