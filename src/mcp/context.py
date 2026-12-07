"""
What every tool needs, opened once per process: database, graph, a pipeline per mode, the model

The config path comes from GRAPHIV_CONFIG when set, which is how a deployment hands it a file
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from src.core.config import load_config
from src.core.embed import EmbeddingEndpoint, embed, embed_documents
from src.core.llm import Gemma
from src.core.parse_graph_export import GraphExport, load_graph_export
from src.mcp.relay import Relay
from src.retrieve.query import PaperQuery
from src.retrieve.recipe import build_pipeline, read_recipe

REPO = Path(__file__).resolve().parents[2]
MODES = ("focused", "survey", "frontier", "consensus")
# a public server holds no model and writes nothing, so the caller's own model answers its prompts
PUBLIC = os.environ.get("GRAPHIV_PUBLIC") == "1"
# the context every new call reads, swapped whole when the graph export is reloaded
HELD: dict[str, Context] = {}
OPENING = threading.Lock()
RELOADING = threading.Lock()


def prompt(name: str) -> str:
    """
    One prompt from its markdown file, which is where every prompt the tools send lives

    Args:
        name: The file name under src/mcp/prompts.

    Returns:
        The prompt text, without the file's closing newline.
    """
    return (Path(__file__).parent / "prompts" / name).read_text(encoding="utf-8").removesuffix("\n")


def config_path() -> Path:
    """
    Which config this process reads

    Returns:
        GRAPHIV_CONFIG when set, the checkout's config.toml otherwise.
    """
    return Path(os.environ.get("GRAPHIV_CONFIG") or REPO / "config.toml")


@dataclass
class Context:
    """
    The handles that outlive every call
    """

    config: dict[str, Any]
    dsn: str
    graph: GraphExport
    model: Gemma | Relay
    pipes: dict[str, PaperQuery]
    weights: dict[str, dict[str, float]]
    seed_limit: int
    html: Path
    pdfs: Path
    runs: Path
    pdftotext: str
    fetch: bool
    embedder: EmbeddingEndpoint
    chunks: dict[str, Any] = field(default_factory=dict)

    def embed(self, text: str) -> list[float]:
        """
        One query vector

        Args:
            text: The question.

        Returns:
            The unit vector.
        """
        return embed(self.embedder, text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Document vectors with the corpus's own prefix

        Args:
            texts: The documents.

        Returns:
            One unit vector each.
        """
        return embed_documents(self.embedder, texts)


def pipelines(config: dict[str, Any], graph: GraphExport) -> dict[str, PaperQuery]:
    """
    One pipeline per mode over a graph export

    Args:
        config: The whole config.
        graph: The export the pipelines score with.

    Returns:
        Pipeline by mode.
    """
    recipes = Path(str(config["serve"]["RECIPE_PATH"]))
    dsn = str(config["database"]["PG_DEST"])
    return {
        mode: build_pipeline(read_recipe(recipes / f"{mode}.toml"), config["retrieve"], graph, dsn)
        for mode in MODES
    }


def open_context() -> Context:
    """
    Opens everything

    Returns:
        The context every tool reads.
    """
    config = load_config(str(config_path()))
    serve, retrieve = config["serve"], config["retrieve"]
    graph = load_graph_export(str(Path(str(config["dataset"]["GRAPH_PATH"]))))
    recipes = Path(str(serve["RECIPE_PATH"]))
    recipe = {mode: read_recipe(recipes / f"{mode}.toml") for mode in MODES}
    weights = {m: {k.lower(): float(v) for k, v in r["weights"].items()} for m, r in recipe.items()}
    ends = config["endpoints"]
    return Context(
        config=config,
        dsn=str(config["database"]["PG_DEST"]),
        graph=graph,
        model=(
            Relay({})
            if PUBLIC
            else Gemma(
                str(ends["LLM_ENDPOINT"]),
                str(ends["LLM_NAME"]),
                Path(str(serve["CACHE_PATH"])),
                str(ends["LLM_API_KEY"]),
            )
        ),
        pipes=pipelines(config, graph),
        weights=weights,
        seed_limit=int(retrieve["COSINE_LIMIT"]),
        html=Path(str(config["dataset"]["HTML_PATH"])),
        pdfs=Path(str(config["dataset"]["PDF_PATH"])),
        runs=Path(str(serve["RUNS_PATH"])),
        pdftotext=str(serve.get("PDFTOTEXT", "pdftotext")),
        fetch=bool(serve.get("FETCH", False)) and not PUBLIC,
        embedder=EmbeddingEndpoint.from_config(config),
    )


def load() -> Context:
    """
    The context, opened on the first call

    Returns:
        The context every tool reads.
    """
    with OPENING:
        if "context" not in HELD:
            HELD["context"] = open_context()
        return HELD["context"]


def reload_graph() -> int:
    """
    Opens the graph export again and swaps it in for every call that starts afterward

    A call that already took the context finishes on the old export.

    Returns:
        How many papers the new export holds.
    """
    with RELOADING:
        held = load()
        graph = load_graph_export(str(Path(str(held.config["dataset"]["GRAPH_PATH"]))))
        fresh = replace(held, graph=graph, pipes=pipelines(held.config, graph))
        with OPENING:
            HELD["context"] = fresh
        return len(graph.ids)
