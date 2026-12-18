---
name: app-development-guide
description: Build configuration-driven Python services from scratch or add business modules to projects using this framework. Covers project scaffolding, request and response models, synchronous and asynchronous APIs, databases and data callbacks, authentication integration, and coding conventions. Deliver runnable, layered services rather than standalone business scripts.
---

# Framework Service Development Guide

Create new projects that follow the existing framework structure: YAML declares APIs, Pydantic defines contracts, Model organizes business entry points, Module/Pipeline executes business logic, and cachers and callbacks handle persistence. Do not concentrate business logic in startup scripts or route functions.

## Before You Start

1. Read the target project's development constraints. Identify the project directory, business goals, API prefix, runtime environment, and whether a database or authentication is required. Default to GET for queries and POST for other APIs. Explicitly enable `add_sync: true` and `add_async: true` by default; adjust only when the user or an existing API contract specifies otherwise. Infer routine choices from the user's requirements and existing files; ask only about missing information that blocks implementation.
2. Locate importable source code or installed packages for `components`, `workflows`, and `utils`. These are external shared framework packages. Do not assume they already exist in a new directory or create empty packages with the same names to hide missing dependencies. Use the index below to read the relevant subproject README first, without loading all source code in advance.
3. When creating a project from scratch, read [Structure and Startup](references/project-structure.md) and [Coding Conventions and Acceptance](references/coding-validation.md). Read [Services and APIs](references/service-api.md) when implementing APIs, and [Databases and Callbacks](references/data-callbacks.md) when databases, result storage, or callbacks are needed. When adding business functionality to an existing project, read only the sections relevant to the change.

### Shared Framework Reading Index

| Current task | Preferred document | Target sections |
| --- | --- | --- |
| Requests, responses, business entry points, and API configuration | `components/README.md` | C1, C2 |
| Database steps and success/failure callbacks | `components/README.md` | C3, C4 |
| Model SDKs, file output, and conversion workflow helpers | `components/README.md` | C5, C6 |
| Files, configuration, conversion, caching, and logging | `utils/README.md` | Use U0 to locate and read only the relevant sections |
| Chaining, batching, branching, retries, and lifecycle | `workflows/README.md` | Use W0 to locate and read only the relevant sections |

These relative links apply to the current directory layout. If the skill is copied elsewhere, find each package's `README.md` at the confirmed framework location. Do not copy an API manual into the business project where it can become outdated. Search documentation for `^## ` to locate section boundaries before reading the target sections.

Apply documented contracts directly when they are sufficient and validation passes. Search the corresponding source code for class or method names and read their definitions and necessary parent classes only when documentation is incomplete, execution fails, parameters are unclear, or the framework version changes. Framework source code is the final authority on behavior. Adapt business integration when versions differ; do not invent APIs or read an entire directory just to verify one method.

## Development Constraints Index

Development constraints are organized by responsibility in the following references. Read the rules and examples relevant to the current task before implementation; do not maintain duplicate rules in the main guide.

| Constraint category | Reference | Coverage |
| --- | --- | --- |
| Project structure and development boundaries | [Structure and Startup](references/project-structure.md) | Shared framework protection, business and configuration responsibilities, script and schema locations, isolation from source examples, startup, and documentation updates |
| Service contracts and workflow assembly | [Services and APIs](references/service-api.md) | Requests and responses, outer and inner task IDs, input validation, inheritance and reuse, step data flow, Pipeline / Sequential, two-level routing, query naming, synchronous/asynchronous execution, and authentication |
| Data storage and callbacks | [Databases and Callbacks](references/data-callbacks.md) | Choosing database modules and SQL callbacks, connection and table configuration, default table schemas, and result/status storage |
| Coding conventions and delivery acceptance | [Coding Conventions and Acceptance](references/coding-validation.md) | Naming and comments, class variable overrides, boundary checks, complexity control, framework exceptions and logging, offline tests using real YAML assembly, and delivery requirements |

## From an Empty Directory to a Runnable Service

### 1. Create the Project Scaffold

Start with the [minimal template](assets/project/) and adapt it according to [Structure and Startup](references/project-structure.md). The template is a fictional text normalization service. It connects to neither a database nor an external service and does not represent the user's actual business.

Check destination files before copying the template to avoid overwriting existing user content. Adapt the example domain names, requests, responses, routes, and tests together to the target requirements; renaming the example alone does not make its behavior a valid deliverable. Determine framework imports, dependencies, the Python environment, and startup configuration, then create the target project's development constraints and documentation.

### 2. Complete One End-to-End Business Flow

First implement `Req → Request → Model → Module → Res → Response` in one business file and register it through YAML. Preserve the outer request fields `task_id` and `kwargs` and the standard response envelope. Give API fields, errors, and optional values clear meanings. Validate API paths and responses with the real framework application assembler; calling an ordinary function alone does not establish that the service is complete.

### 3. Add Execution and Data Capabilities as Required

- Multi-step or batch tasks: reuse workflow composition and verify return shapes and exception propagation.
- Asynchronous APIs: distinguish submission receipts from business results and define how results are queried or delivered. The framework thread pool is not a durable task queue.
- Databases and callbacks: declare schemas, association keys, stored fields, and start/success/failure timing; verify actual write semantics.
- Authentication: use a unified entry point for authentication, optional user injection, and preprocessing. Keep business permissions in the corresponding domain module.

Enabling both synchronous and asynchronous entry points by default does not require a database, Redis, an authentication system, or a message queue. Add these capabilities only as required.

### 4. Validate and Deliver

Validate input boundaries, route assembly, results, and failure paths against [Coding Conventions and Acceptance](references/coding-validation.md). Callbacks can be tested with an in-memory replacement for the cacher to verify invocation timing. Report database and external-system integration testing separately. Record precise reasons for anything that cannot be run; do not present syntax checks as successful integration tests.

Deliver the project structure, configuration instructions, API documentation, and validation findings. End with a commit message; do not create a commit unless the user asks. Do not edit [README.md](../../README.md) automatically.
