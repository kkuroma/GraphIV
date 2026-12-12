# Using the Public Server

You can use GraphIV with your favorite CLI agent (Claude Code, Codex, or opencode) through the public server at `graphiv-mcp.kuroma.dev`, completely free of charge. The public server holds no model. Whenever a tool needs one, such as reading a paper, a small local proxy hands the prompt to your own CLI and sends the answer back, so the reading runs on your own agent's model.

## Installing

You'll need [uv](https://docs.astral.sh/uv/) installed. The first command adds the MCP server and the second copies the four research skills into your agent:

```sh
# Claude Code
claude mcp add --scope user graphiv -- uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp --cli claude
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills claude

# Codex
codex mcp add graphiv -- uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp --cli codex
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills codex

# opencode, after adding the block below to your opencode.json
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills opencode
```

```json
{ "mcp": { "graphiv": { "type": "local", "command": ["uvx", "--from", "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp", "graphiv-mcp", "--cli", "opencode"] } } }
```

`--scope user` makes GraphIV available in every Claude Code project rather than only the current one. The proxy takes two more flags:

| Flag | Default | Function |
| --- | --- | --- |
| `--model` | Your CLI's default | The model your CLI reads papers with, such as `--model haiku` for a cheaper one |
| `--url` | `https://graphiv-mcp.kuroma.dev/mcp` | The GraphIV server to use, such as your own |

## Usage

Ask your agent a research question and name an effort, such as `/graphiv-research What are the current advancements in foundational medical image VLMs? Deep effort.` The skills tell your agent how to research:

| Skill | Used For |
| --- | --- |
| `graphiv-research` | Every report, with the effort presets |
| `graphiv-methods` | Comparing methods or benchmarks in a table filled from the papers |
| `graphiv-open-areas` | Finding what a field hasn't done or settled, and checking each before calling it open |
| `graphiv-lineages` | How a field developed, and where it argues |

A quick report takes a few minutes and a deep one 20 or more, depending on your model. When the report passes the [mechanical check](tools.md#the-mechanical-check), your agent replies with the answer and a link to the full report on [graphiv.kuroma.dev](https://graphiv.kuroma.dev), where you can read it, see every call, and export it as markdown or PDF.

You can also ask a plain question without the skill, such as "find the paper that introduced LoRA", and your agent calls a tool directly without starting a report.

## Updating

uv caches the proxy after its first run, so your agent keeps using that copy until you clear it. Clear the cache, copy the new skills, then restart your agent so it starts the new proxy:

```sh
uv cache clean graphiv-mcp

# then the skills command for your CLI
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills claude
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills codex
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills opencode
```

The skills command replaces any older copy of the four skills, so you don't need to delete them first.

## Privacy

Your questions and your agent's tool calls go to the public server, and a report that passes is saved there. Anyone with its link can open it, but it is never listed. A saved report is deleted after 3 days, or sooner once 1000 newer ones exist. A run that never passes is only held in memory while it runs, and never written.

## Uninstalling

Remove the server, delete the four skill directories, and clear the cached package:

```sh
# Claude Code
claude mcp remove --scope user graphiv
rm -r ~/.claude/skills/graphiv-*

# Codex
codex mcp remove graphiv
rm -r ~/.codex/skills/graphiv-*

# opencode, after removing the block from your opencode.json
rm -r ~/.config/opencode/skills/graphiv-*

# every CLI
uv cache clean graphiv-mcp
rm -r /tmp/graphiv-relay
```

The proxy answers every prompt from the empty `/tmp/graphiv-relay` directory. Claude Code also keeps an empty `~/.claude/projects/-tmp-graphiv-relay` folder for it, which you can delete too.
