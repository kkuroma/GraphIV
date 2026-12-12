"""
What the publish stage uploads: only what differs from the hub, mirroring each repo's directory
"""

import hashlib
from pathlib import Path

from stage4_publish_hf import ROOT, Digest, changes, digest, files, group, tag_of


def test_a_file_commits_with_its_top_directory() -> None:
    assert group("papers/papers-00000.parquet") == "papers"
    assert group("surveymatch/train.parquet") == "surveymatch"
    assert group("README.md") == ROOT


def test_an_lfs_file_compares_by_sha256() -> None:
    hub = {"papers/a.parquet": Digest("same", "old blob")}
    assert changes({"papers/a.parquet": Digest("same", "new blob")}, hub) == {}
    moved = changes({"papers/a.parquet": Digest("other", "new blob")}, hub)
    assert moved == {"papers": (["papers/a.parquet"], [])}


def test_a_plain_file_compares_by_blob() -> None:
    hub = {"README.md": Digest(None, "abc")}
    assert changes({"README.md": Digest("x", "abc")}, hub) == {}
    assert changes({"README.md": Digest("x", "abd")}, hub) == {ROOT: (["README.md"], [])}


def test_the_mirror_prunes_all_but_the_hubs_own_files() -> None:
    hub = {
        ".gitattributes": Digest(None, "g"),
        "old-figure.png": Digest("s", "b"),
        "papers/papers-00009.parquet": Digest("s", "b"),
    }
    assert changes({}, hub) == {
        ROOT: ([], ["old-figure.png"]),
        "papers": ([], ["papers/papers-00009.parquet"]),
    }


def test_digest_matches_git_and_sha256(tmp_path: Path) -> None:
    file = tmp_path / "hello.txt"
    file.write_bytes(b"hello\n")
    found = digest(file)
    assert found.blob == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert found.sha256 == hashlib.sha256(b"hello\n").hexdigest()


def test_files_lay_out_a_repo_from_its_mirror(tmp_path: Path) -> None:
    (tmp_path / "papers").mkdir()
    (tmp_path / "README.md").write_text("card")
    (tmp_path / "papers" / "papers-00000.parquet").write_bytes(b"")
    assert set(files(tmp_path)) == {"README.md", "papers/papers-00000.parquet"}


def test_the_benchmarks_carry_their_own_tag() -> None:
    assert tag_of("data", "2026-11-30") == "GraphIV-2026-11-30"
    assert tag_of("survey", "2026-11-30") == "GraphIV-2026-11-30"
    assert tag_of("benchmarks", "2026-11-30") == "GraphIV-benchmarks-2026-11-30"
