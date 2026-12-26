"""Native Apple Metal multi-model ``llama-server`` router preset generator.

Scans local GGUF model directories on macOS and generates an INI preset
file compatible with ``llama-server --models-preset <INI> --models-max 8``
(llama.cpp v1.2.0+), configuring Flash Attention (``flash-attn = on``),
KV prompt prefix shifting (``cache-reuse = 256``), Q8_0 KV quantization,
and per-model ``mmproj`` / ``ctx-size`` / ``embeddings`` options for the
100% Western 13-role stack:

  * ``gemma-4-e4b``             (Google Gemma 4 E4B + Vision mmproj)
  * ``gemma-4-e4b-critic``      (Google Gemma 4 E4B text critic slot)
  * ``gemma-4-e2b``             (Google Gemma 4 E2B + Vision mmproj)
  * ``ministral-3-8b-2512``     (Mistral Ministral 3 8B + Vision mmproj)
  * ``ministral-3-3b-2512``     (Mistral Ministral 3 3B + Vision mmproj)
  * ``shieldstral-1.0-3b``      (Mistral Shieldstral 1.0 3B safety guard)
  * ``granite-4.1-3b``          (IBM Granite 4.1 3B ambiguity/verifier/reflection)
  * ``nomic-embed-text-v2-moe`` (Nomic Embed Text v2 MoE episodic memory)

CLI usage:
    python3 -m explorer.local_llm_router --write-preset /tmp/markov-models.ini
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

MIN_GGUF_SIZE_BYTES = 10_000_000


@dataclass(frozen=True)
class WesternRouterModelSpec:
    """Specification for one Western GGUF model slot in ``llama-server`` router mode."""

    preset_id: str
    weight_filenames: tuple[str, ...]
    mmproj_filenames: tuple[str, ...] = ()
    ctx_size: int = 16384
    embeddings: bool = False
    is_alias_slot: bool = False


WESTERN_ROUTER_SPECS: tuple[WesternRouterModelSpec, ...] = (
    WesternRouterModelSpec(
        preset_id="gemma-4-e4b",
        weight_filenames=(
            "gemma-4-E4B-it-Q4_K_M.gguf",
            "gemma-4-E4B_q4_0-it.gguf",
        ),
        mmproj_filenames=(
            "gemma-4-E4B-it-mmproj-F16.gguf",
            "gemma-4-E4B-it-mmproj.gguf",
        ),
        ctx_size=32768,
    ),
    WesternRouterModelSpec(
        preset_id="gemma-4-e4b-critic",
        weight_filenames=(
            "gemma-4-E4B_q4_0-it.gguf",
            "gemma-4-E4B-it-Q4_K_M.gguf",
        ),
        mmproj_filenames=(),
        ctx_size=16384,
        is_alias_slot=True,
    ),
    WesternRouterModelSpec(
        preset_id="gemma-4-e2b",
        weight_filenames=(
            "gemma-4-E2B_q4_0-it.gguf",
            "gemma-4-E2B-it-Q4_K_M.gguf",
        ),
        mmproj_filenames=(
            "gemma-4-E2B-it-mmproj.gguf",
            "gemma-4-E2B-it-mmproj-F16.gguf",
        ),
        ctx_size=16384,
    ),
    WesternRouterModelSpec(
        preset_id="ministral-3-8b-2512",
        weight_filenames=("Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",),
        mmproj_filenames=("Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf",),
        ctx_size=16384,
    ),
    WesternRouterModelSpec(
        preset_id="ministral-3-3b-2512",
        weight_filenames=("Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",),
        mmproj_filenames=("Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf",),
        ctx_size=16384,
    ),
    WesternRouterModelSpec(
        preset_id="shieldstral-1.0-3b",
        weight_filenames=("Shieldstral-1.0-3B-Q4_K_M.gguf",),
        ctx_size=8192,
    ),
    WesternRouterModelSpec(
        preset_id="granite-4.1-3b",
        weight_filenames=("granite-4.1-3b-Q4_K_M.gguf",),
        ctx_size=16384,
    ),
    WesternRouterModelSpec(
        preset_id="nomic-embed-text-v2-moe",
        weight_filenames=("nomic-embed-text-v2-moe.Q8_0.gguf",),
        ctx_size=8192,
        embeddings=True,
    ),
)


@dataclass(frozen=True)
class ResolvedRouterModel:
    """Concrete on-disk paths resolved for one router preset section."""

    preset_id: str
    model_path: Path
    mmproj_path: Path | None
    ctx_size: int
    embeddings: bool = False
    is_alias_slot: bool = False


def default_model_search_dirs(extra_dirs: Sequence[str | Path] | None = None) -> list[Path]:
    """Ordered list of local macOS directories searched for Western GGUF weights."""
    home = Path.home()
    candidates: list[Path] = []
    if extra_dirs:
        for d in extra_dirs:
            if d:
                candidates.append(Path(d).expanduser())
    env_dir = os.environ.get("TA_MODELS_DIR") or os.environ.get("MARKOV_MODELS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend(
        [
            home / "Library/Application Support/MarkovAgent/models",
            home / "Library/Application Support/Markov/models",
            Path("/Users/pavelafonin/Projects/AI/testing-agent-infra/volumes/llm-models"),
            Path("/var/lib/llm-models"),
            home / "Models",
            home / "Library/Application Support/TypeAhead/Models",
            home / ".lmstudio/models/nomic-ai/nomic-embed-text-v2-moe-GGUF",
        ]
    )
    seen: set[str] = set()
    unique: list[Path] = []
    for c in candidates:
        key = str(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def _locate_gguf(
    filenames: Sequence[str],
    search_dirs: Sequence[Path],
    *,
    min_size_bytes: int = MIN_GGUF_SIZE_BYTES,
) -> Path | None:
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for fname in filenames:
            candidate = directory / fname
            try:
                resolved = candidate.resolve(strict=True)
                if resolved.is_file() and resolved.stat().st_size >= min_size_bytes:
                    return resolved
            except OSError:
                continue
    return None


def discover_western_models(
    search_dirs: Sequence[str | Path] | None = None,
    *,
    min_size_bytes: int = MIN_GGUF_SIZE_BYTES,
) -> list[ResolvedRouterModel]:
    """Scan ``search_dirs`` (or default macOS directories) for Western GGUF models."""
    dirs = (
        [Path(d).expanduser() for d in search_dirs]
        if search_dirs is not None
        else default_model_search_dirs()
    )
    discovered: list[ResolvedRouterModel] = []
    for spec in WESTERN_ROUTER_SPECS:
        weight_path = _locate_gguf(spec.weight_filenames, dirs, min_size_bytes=min_size_bytes)
        if weight_path is None:
            continue
        mmproj_path = (
            _locate_gguf(spec.mmproj_filenames, dirs, min_size_bytes=min_size_bytes)
            if spec.mmproj_filenames
            else None
        )
        discovered.append(
            ResolvedRouterModel(
                preset_id=spec.preset_id,
                model_path=weight_path,
                mmproj_path=mmproj_path,
                ctx_size=spec.ctx_size,
                embeddings=spec.embeddings,
                is_alias_slot=spec.is_alias_slot,
            )
        )
    return discovered


def count_primary_models(models: Sequence[ResolvedRouterModel]) -> int:
    """Count distinct primary role families (excluding secondary critic alias)."""
    return sum(1 for m in models if not m.is_alias_slot)


def render_models_preset_ini(
    models: Sequence[ResolvedRouterModel],
    *,
    flash_attn: str = "on",
    cache_reuse: int = 256,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
) -> str:
    """Render a valid ``llama-server --models-preset`` INI configuration."""
    lines: list[str] = [
        "version = 1",
        "",
        "[*]",
        f"flash-attn = {flash_attn}",
        f"cache-reuse = {int(cache_reuse)}",
        f"cache-type-k = {cache_type_k}",
        f"cache-type-v = {cache_type_v}",
        "jinja = true",
        "",
    ]
    for item in models:
        lines.append(f"[{item.preset_id}]")
        lines.append(f"model = {item.model_path}")
        if item.mmproj_path is not None:
            lines.append(f"mmproj = {item.mmproj_path}")
        lines.append(f"ctx-size = {int(item.ctx_size)}")
        if item.embeddings:
            lines.append("embeddings = true")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_models_preset(
    output_path: str | Path,
    *,
    search_dirs: Sequence[str | Path] | None = None,
    min_size_bytes: int = MIN_GGUF_SIZE_BYTES,
) -> tuple[Path, list[ResolvedRouterModel]]:
    """Discover local Western GGUFs and write the ``llama-server`` INI preset."""
    dest = Path(output_path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    models = discover_western_models(search_dirs=search_dirs, min_size_bytes=min_size_bytes)
    ini_text = render_models_preset_ini(models)
    dest.write_text(ini_text, encoding="utf-8")
    return dest, models


def build_router_cli_args(
    preset_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    models_max: int = 8,
    cache_reuse: int = 256,
) -> list[str]:
    """Return ``llama-server`` CLI args for Apple Metal multi-model router mode."""
    return [
        "--models-preset",
        str(preset_path),
        "--models-max",
        str(models_max),
        "--host",
        host,
        "--port",
        str(port),
        "-fa",
        "on",
        "--cache-reuse",
        str(cache_reuse),
    ]


def build_single_model_cli_args(
    model_path: str | Path,
    *,
    mmproj_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 32768,
    alias: str = "gemma-4-e4b",
    cache_reuse: int = 256,
) -> list[str]:
    """Return ``llama-server`` CLI args for Apple Metal single-model compact mode."""
    args = [
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-ngl",
        "99",
        "-fa",
        "on",
        "--cache-reuse",
        str(cache_reuse),
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--alias",
        alias,
        "--jinja",
    ]
    if mmproj_path:
        args.extend(["--mmproj", str(mmproj_path)])
    return args


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m explorer.local_llm_router",
        description="Generate Apple Metal multi-model llama-server --models-preset INI",
    )
    parser.add_argument(
        "--write-preset",
        required=True,
        help="Destination path for the generated llama-server INI preset",
    )
    parser.add_argument(
        "--models-dir",
        action="append",
        default=None,
        help="Optional model search directory (may be passed multiple times)",
    )
    parser.add_argument(
        "--min-size-bytes",
        type=int,
        default=MIN_GGUF_SIZE_BYTES,
        help="Minimum GGUF file size in bytes (default: %(default)s)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON summary of discovered models and written preset path",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    dest, models = write_models_preset(
        args.write_preset,
        search_dirs=args.models_dir,
        min_size_bytes=args.min_size_bytes,
    )
    summary = {
        "preset_path": str(dest),
        "models_count": len(models),
        "primary_models_count": count_primary_models(models),
        "models": [
            {
                "id": m.preset_id,
                "model": str(m.model_path),
                "mmproj": str(m.mmproj_path) if m.mmproj_path else None,
                "ctx_size": m.ctx_size,
                "embeddings": m.embeddings,
            }
            for m in models
        ],
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(
            f"Wrote {dest} with {len(models)} Western model preset(s): "
            + ", ".join(m.preset_id for m in models)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
