from pathlib import Path

import pytest

from src.mcp import local

NAMES = ["graphiv-lineages", "graphiv-methods", "graphiv-open-areas", "graphiv-research"]


@pytest.mark.parametrize(
    ("client", "env", "under"),
    [
        ("claude", "CLAUDE_CONFIG_DIR", Path("skills")),
        ("opencode", "XDG_CONFIG_HOME", Path("opencode/skills")),
        ("codex", "CODEX_HOME", Path("skills")),
    ],
)
def test_skills_land_where_each_client_reads_them(tmp_path, monkeypatch, client, env, under):
    monkeypatch.setenv(env, str(tmp_path))
    written = local.install_skills(client)
    assert [p.name for p in written] == NAMES
    for name in NAMES:
        assert (tmp_path / under / name / "SKILL.md").is_file()


def test_skills_replace_an_older_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    old = tmp_path / "skills" / "graphiv-research" / "SKILL.md"
    old.parent.mkdir(parents=True)
    old.write_text("stale")
    local.install_skills("codex")
    assert old.read_text() == (local.SKILLS / "graphiv-research" / "SKILL.md").read_text()


def test_codex_answers_with_every_tool_feature_off():
    command = local.COMMANDS["codex"]
    for feature in ("shell_tool", "unified_exec", "view_image"):
        assert f"--disable={feature}" in command
    assert command[command.index("--sandbox") + 1] == "read-only"


def test_codex_turns_off_each_server_the_caller_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        '[mcp_servers.graphiv]\ncommand = "uvx"\n[mcp_servers.other]\nurl = "http://x"\n'
    )
    assert local.codex_servers_off() == [
        "--config=mcp_servers.graphiv.enabled=false",
        "--config=mcp_servers.other.enabled=false",
    ]


def test_codex_without_a_config_needs_no_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert local.codex_servers_off() == []


def test_no_relay_answer_leaves_a_saved_session():
    assert "--no-session-persistence" in local.COMMANDS["claude"]
    assert "--ephemeral" in local.COMMANDS["codex"]


def test_every_relay_answer_runs_in_one_fixed_directory():
    assert local.BLANK.name == "graphiv-relay"
