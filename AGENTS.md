# Project Development Constraints

- Read the [Development Guide](skills/app-development-guide/SKILL.md) first.
- Place business logic in `models/<domain>/` and API mappings and listener settings in `configs/`. Entry points are responsible only for environment setup and application assembly.
- `components`, `workflows`, and `utils` are external shared framework packages. Do not modify them without explicit authorization.
- Validate inputs with Pydantic at the input boundary; do not repeat validation internally.
- Implement only explicit requirements. Do not introduce databases, authentication, queues, or generic abstractions in advance.
- Changes must pass offline tests that assemble routes from real YAML configuration. Replace external calls with test doubles, and report real integration testing separately.
- Update the [API Documentation](docs/api.md) when APIs change, and the [README](README.md) when runtime configuration changes.
