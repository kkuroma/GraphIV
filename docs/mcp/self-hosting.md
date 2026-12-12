# Self-Hosting GraphIV

You can run all of GraphIV on your own machine: the database, the tools, the website, and the manager that keeps it current. Everything was built and tested on one PC (Ryzen 7 7700X, RTX 3090, 64GB of RAM), and I deploy it with the NixOS module in this repo.

## What You Need

| Need | For |
| --- | --- |
| The database | Restored from a dump, or built from scratch by the stages below |
| An embedding endpoint | nomic-embed-text-v2-moe served by llama-server, which must answer `/tokenize` |
| A chat endpoint | Any OpenAI-compatible host, for the tools' reader and `recall_paper` |
| A GPU | Only for the manager's two labelers, which update the database |
| Disk | About 90 GB for Postgres, plus 5.6 TB of PDF and 496 GB of HTML for the full text |

The full text is optional. Without it, a paper is fetched from arXiv the first time it is read, one request every three seconds, and kept for the next read. Every path, port, and endpoint is a key of [`config.toml`](../../config.toml).

## On NixOS

Add the flake as an input and enable the module:

```nix
{
  inputs.graphiv.url = "git+https://git.kuroma.dev/kkuroma/graphiv";

  # in your host's configuration
  imports = [ inputs.graphiv.nixosModules.default ];
  services.graphiv = {
    enable = true;
    stateDir = "/srv/graphiv";
    settings.endpoints.LLM_NAME = "Wordslop-Qwen3.6-27B";
    settings.endpoints.PREPROCESS_LLM_NAME = "Gemma-4-26B-Batched";
    settings.serve.ALLOWED_HOSTS = [ "graphiv.example.com" ];
  };
}
```

`settings` is `config.toml`, one typed option per key, so a host only names what differs from the defaults. The module runs the following units:

| Unit | Port | Runs |
| --- | --- | --- |
| `graphiv-pg` | Socket only | Postgres with pgvector |
| `graphiv-api` | 6767 | The six tools |
| `graphiv-public` | 42069 | The six tools with no model, when `public.enable` is set |
| `graphiv-frontend` | 6969 | The website and the research library |
| `graphiv-manager` | 6868 | The snapshot fetch and every preprocessing stage, on the GPU |

The manager writes the database, so keep it on a private address. Set `settings.serve.LIBRARY_URL` to your website's address so a report's link points at it. API keys go in the manager's graphiv-mcp tab rather than in nix, since a value set in nix lands in the world-readable store. Every option is described in [`nix/README.md`](../../nix/README.md).

## Without NixOS

The flake's dev shell brings Python, uv, and Postgres with pgvector:

```sh
nix develop
uv sync
nix run .#pg-init
nix run .#pg-start
```

Then either restore a dump and export the citation graph the tools load:

```sh
pg_restore -h ./.pg -p 5433 -d arxivkg --no-owner --jobs 4 graphiv-<date>.dump
uv run python scripts/citation_preprocess/stage2_export_graph.py
```

Or build the database from scratch, in order:

```sh
P=scripts/papers_preprocess
T=scripts/topic_tree_creation
C=scripts/citation_preprocess

uv run python $P/stage0_fetch_source_json.py
uv run python $P/stage1_download_pdf.py
uv run python $P/stage2_download_html.py
uv run python $P/stage3_embed_papers.py
uv run python $P/stage4_label_survey.py

uv run python $T/stage0_umap.py
uv run python $T/stage1_create_topic_tree.py
uv run python $T/stage2_topic_labeling.py

uv run python $C/stage0_create_citation.py --workers 16
uv run python $C/stage1_label_citation.py
uv run python $C/stage2_export_graph.py
```

Every stage reads its queue off the database, so you can stop and rerun any of them. The topic tree and the citations only need the papers embedded, so those two can run at the same time. After the first build, the same stages only process what a new snapshot adds. The stages are described in [`scripts/`](../../scripts/README.md), and the data they build in [**dataset**](../dataset/sources.md).

Then start the servers:

```sh
uv run python scripts/mcp/serve-private.py --http --role api       # the six tools, at http://127.0.0.1:6767/mcp
uv run python scripts/mcp/serve-private.py --http --role frontend  # the website and the library, at http://127.0.0.1:6969
uv run python scripts/mcp/serve-public.py                          # the six tools with no model, at port 42069
uv run python scripts/graphiv_manager/main.py                      # the manager, at port 6868
```

## Connecting Your Agent

For Claude Code or Codex, add the server by its address. The api only answers the hosts in `ALLOWED_HOSTS`, so add yours there when it sits behind a proxy:

```sh
claude mcp add --scope user --transport http graphiv http://127.0.0.1:6767/mcp
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills claude
```

For opencode, this is the configuration my test runs used, with `<checkout>` as this repo and the model on a local OpenAI-compatible endpoint:

```json
{
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {"baseURL": "http://127.0.0.1:11434/v1"},
      "models": {"Wordslop-Qwen3.6-27B": {"tool_call": true, "limit": {"context": 262144, "output": 32768}}}
    }
  },
  "model": "local/Wordslop-Qwen3.6-27B",
  "mcp": {"servers": {"graphiv": {"type": "remote", "url": "http://127.0.0.1:6767/mcp", "codemode": false}}},
  "tools": {"bash": false, "edit": false, "write": false, "patch": false, "read": false, "glob": false, "grep": false, "list": false, "webfetch": false, "websearch": false, "codesearch": false, "lsp": false, "task": false, "todowrite": false, "todoread": false, "question": false, "skill": true},
  "tool_output": {"max_bytes": 600000, "max_lines": 20000},
  "skills": ["<checkout>/src/mcp/skills"],
  "instructions": ["<checkout>/src/mcp/skills/graphiv-research/SKILL.md"],
  "compaction": {"auto": true, "buffer": 16000}
}
```

| Setting | Why |
| --- | --- |
| `codemode` off | Every tool is a plain call, since code mode let the agent build a call it never awaited |
| Built-in tools off | Every answer comes from GraphIV, and a run has no one to answer a question |
| `skill` on | The agent can load the other three skills |
| Research skill as instructions | An agent rarely loads an optional skill on its own |
| Raised output limits | A long `read_paper` reply reaches the agent whole |

To run your own public server instead, point the proxy at it with `--url`, as in [**public server**](public.md#installing).

## The Manager

The manager is a web page that keeps the database current. It fetches arXiv's weekly snapshot from Kaggle, runs every stage above in order, exports and publishes releases, and lists every run on both servers. Its code and tabs are described in [`scripts/graphiv_manager/`](../../scripts/graphiv_manager/README.md).
