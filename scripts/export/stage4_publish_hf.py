"""
Publish the newest finished export, making each Hugging Face repo match its directory under hf/

Only a file whose hash differs from the hub's is uploaded, with one commit per top directory
Each repo is tagged GraphIV-<date>, and the benchmark repo GraphIV-benchmarks-<date>
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any, NamedTuple

import layout
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.hf_api import RepoFile

from src.core.config import load_config

# the commit a repo's root files go in, apart from its directories
ROOT = "card"
# files the hub keeps for itself, which a mirror never deletes
KEPT = (".gitattributes",)


class Digest(NamedTuple):
    """
    What a file hashes to: its sha256, which the hub keeps for LFS files, and its git blob id
    """

    sha256: str | None
    blob: str


def files(mirror: Path) -> dict[str, Path]:
    """
    Every file one repo carries, by its path in the repo

    Args:
        mirror: The repo's directory under hf/.

    Returns:
        Path in the repo to the local file.
    """
    return {p.relative_to(mirror).as_posix(): p for p in sorted(mirror.rglob("*")) if p.is_file()}


def digest(path: Path) -> Digest:
    """
    A local file's sha256 and git blob id, read in one pass

    Args:
        path: The file.

    Returns:
        Both hashes.
    """
    sha = hashlib.sha256()
    blob = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            sha.update(chunk)
            blob.update(chunk)
    return Digest(sha.hexdigest(), blob.hexdigest())


def remote(api: HfApi, repo_id: str, kind: str) -> dict[str, Digest]:
    """
    Every file on the hub, with the hash the hub keeps for it

    Args:
        api: The authenticated client.
        repo_id: The repo.
        kind: dataset or model.

    Returns:
        Path in the repo to its digest, the sha256 only for an LFS file.
    """
    out: dict[str, Digest] = {}
    for entry in api.list_repo_tree(repo_id, repo_type=kind, recursive=True, expand=True):
        if isinstance(entry, RepoFile):
            out[entry.path] = Digest(entry.lfs.sha256 if entry.lfs else None, entry.blob_id)
    return out


def group(path: str) -> str:
    """
    The commit a file goes in: its top directory, or the card for anything at the root

    Args:
        path: The path in the repo.

    Returns:
        The commit's name.
    """
    return path.split("/", 1)[0] if "/" in path else ROOT


def changes(
    local: dict[str, Digest], hub: dict[str, Digest]
) -> dict[str, tuple[list[str], list[str]]]:
    """
    What each commit has to upload and delete for the hub to match the local files

    A file the hub stores in LFS is compared by sha256 and any other file by its git blob id.

    Args:
        local: The local files' digests.
        hub: The hub's digests.

    Returns:
        Commit name to the paths to upload and the paths to delete, for commits with any.
    """
    out: dict[str, tuple[list[str], list[str]]] = {}
    for path, mine in sorted(local.items()):
        there = hub.get(path)
        same = there is not None and (
            there.sha256 == mine.sha256 if there.sha256 else there.blob == mine.blob
        )
        if not same:
            out.setdefault(group(path), ([], []))[0].append(path)
    for path in sorted(set(hub) - set(local) - set(KEPT)):
        out.setdefault(group(path), ([], []))[1].append(path)
    return out


def tag_of(name: str, day: str) -> str:
    """
    The tag one repo's copy of an export is published under

    Args:
        name: The repo's directory under hf/.
        day: The export's date.

    Returns:
        GraphIV-<date>, or GraphIV-benchmarks-<date> for the benchmarks.
    """
    return f"GraphIV-benchmarks-{day}" if name == "benchmarks" else f"GraphIV-{day}"


def token(cfg: dict[str, Any]) -> str:
    """
    The token publishing uses: the file [manager] HF_TOKEN_PATH points at, or HF_TOKEN

    Args:
        cfg: The config.

    Returns:
        The token, after printing why and exiting when there is none.
    """
    path = str(cfg.get("manager", {}).get("HF_TOKEN_PATH", ""))
    if path and Path(path).is_file():
        return Path(path).read_text(encoding="utf-8").strip()
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    sys.exit("[publish] no Hugging Face token, so set [manager] HF_TOKEN_PATH or HF_TOKEN")


def publish(api: HfApi, repo_id: str, kind: str, mirror: Path, tag: str, dry: bool) -> None:
    """
    Brings one repo up to its mirror, commit by commit, then tags it

    Args:
        api: The authenticated client.
        repo_id: Its id on the hub.
        kind: dataset or model.
        mirror: The repo's directory under hf/.
        tag: The tag to give it.
        dry: Whether to only say what would change.
    """
    local = files(mirror)
    digests: dict[str, Digest] = {}
    for i, (path, file) in enumerate(local.items(), 1):
        digests[path] = digest(file)
        print(f"[publish] {i}/{len(local)} files hashed for {repo_id}", flush=True)
    todo = changes(digests, remote(api, repo_id, kind))
    tagged = tag in {t.name for t in api.list_repo_refs(repo_id, repo_type=kind).tags}
    if not todo:
        print(f"[publish] {repo_id}: every file matches the hub", flush=True)
    for name, (uploads, deletes) in todo.items():
        size = sum(local[p].stat().st_size for p in uploads)
        print(
            f"[publish] {repo_id} {name}: {len(uploads)} to upload ({size / 1e6:,.1f} MB),"
            f" {len(deletes)} to delete",
            flush=True,
        )
        for path in uploads:
            print(f"  upload {path}", flush=True)
        for path in deletes:
            print(f"  delete {path}", flush=True)
        if dry:
            continue
        operations: list[CommitOperationAdd | CommitOperationDelete] = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(local[p])) for p in uploads
        ]
        operations += [CommitOperationDelete(path_in_repo=p) for p in deletes]
        api.create_commit(repo_id, operations, commit_message=f"{tag}: {name}", repo_type=kind)
        print(f"[publish] {repo_id} {name}: committed", flush=True)
    if tagged:
        print(f"[publish] {repo_id}: tag {tag} exists and stays where it is", flush=True)
    elif dry:
        print(f"[publish] {repo_id}: would tag {tag}", flush=True)
    else:
        api.create_tag(repo_id, tag=tag, repo_type=kind)
        print(f"[publish] {repo_id}: tagged {tag}", flush=True)


def main() -> None:
    """
    Read the config and the token, then publish every repo [export] gives an id to
    """
    ap = argparse.ArgumentParser()
    _ = ap.add_argument("--config_path", default="config.toml")
    _ = ap.add_argument("--dry-run", action="store_true", help="list changes, upload nothing")
    _ = ap.add_argument("--release", default="", help="a graphiv-<date>/ other than the newest")
    args = ap.parse_args()

    cfg = load_config(str(args.config_path))
    export = cfg["export"]
    root = Path(str(export["EXPORT_PATH"]))
    release = Path(args.release) if args.release else layout.newest(root)
    if not layout.finished(release):
        sys.exit(f"[publish] {release.name} has no manifest yet, so run the card stage first")
    api = HfApi(token=token(cfg))
    day = layout.day(release)
    print(f"[publish] {release.name}, {'dry run' if args.dry_run else 'uploading'}", flush=True)
    for name, key in layout.REPOS.items():
        repo_id = str(export.get(key, ""))
        mirror = layout.repo(release, name)
        if not repo_id:
            print(f"[publish] [export] {key} is empty, so that repo is skipped", flush=True)
            continue
        if not mirror.is_dir():
            print(
                f"[publish] {release.name} has no hf/{name}/, so {repo_id} is skipped", flush=True
            )
            continue
        kind = "model" if name in ("citation_intent", "survey") else "dataset"
        publish(api, repo_id, kind, mirror, tag_of(name, day), bool(args.dry_run))


if __name__ == "__main__":
    main()
