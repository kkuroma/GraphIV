# graphiv-mcp

The stdio proxy a caller runs against a public GraphIV server, answering its prompts with the caller's own claude, opencode or codex. `pyproject.toml` builds it from `src/mcp/local.py`, `src/mcp/relay.py`, `src/core/llm.py` and `src/mcp/skills/` without copying them, so it depends on `mcp` alone. Installing, using and uninstalling it is in [`docs/mcp/public.md`](../../docs/mcp/public.md).

```
pyproject.toml   the package, its graphiv-mcp entry point and the files it takes from src
```

```sh
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp --cli claude
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills claude
```
