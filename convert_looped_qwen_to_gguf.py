#!/usr/bin/env python3
"""Convert a Looped-Qwen3.8-27B safetensors adapter (e.g. v3.1/ckpt_200.safetensors)
into a universal GGUF sidecar consumable by llama.cpp-prism (`--loop-sidecar`).

Stores the raw pass-conditioned adapter tensors (`workspace_entry.*`,
`core_steps.*`, `coda.*`) plus LoopConfig metadata so a single GGUF file works
across any runtime `--loop-passes` (T = 1, 2, 3, ...), with pass/rem folding
done once at model load time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch as st_torch

# Prefer local gguf-py in the repository
_REPO_ROOT = Path(__file__).resolve().parent
_GGUF_PY = _REPO_ROOT / "gguf-py"
if _GGUF_PY.is_dir() and str(_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY))

import gguf  # noqa: E402  # pylint: disable=import-error,wrong-import-position


def _should_use_f16(name: str, arr: np.ndarray, outtype: str) -> bool:
    if outtype == "f32" or arr.ndim != 2:
        return False
    # Keep 2D pass/rem conditioning tables in F32 (tiny, indexed at load time)
    if name.endswith((".pass_delta", ".rem_delta", "_pass", "_rem")):
        return False
    # Keep workspace_entry & cross_pass_mixer matrices in F32 for FP32 residual match;
    # compress large rank-16 LoRA A/B projection matrices to F16 when requested.
    if outtype == "f16":
        return name.endswith((".lora_a", ".lora_b"))
    if outtype == "f16_all":
        return True
    return False


def _add_loop_metadata(writer: gguf.GGUFWriter, meta: dict[str, Any]) -> str:
    """Write looped_qwen.* metadata keys into the GGUF writer and return summary text."""
    lc = dict(meta.get("loop_config", meta))
    core_start = int(lc.get("core_start", 24))
    core_end = int(lc.get("core_end", 40))
    coda_lora_layers = int(lc.get("coda_lora_layers", 12))
    lora_alpha = float(lc.get("lora_alpha", 32.0))
    mixer_rank = int(lc.get("mixer_rank", 128))
    per_pass_cond = bool(lc.get("per_pass_conditioning", True))
    t_max_raw = meta.get("T_max", lc.get("T_max", lc.get("t_max", 4)))
    t_max = int(t_max_raw) if t_max_raw is not None else 4

    writer.add_uint32("looped_qwen.core_start", core_start)
    writer.add_uint32("looped_qwen.core_end", core_end)
    writer.add_uint32("looped_qwen.coda_lora_layers", coda_lora_layers)
    writer.add_float32("looped_qwen.lora_alpha", lora_alpha)
    writer.add_uint32("looped_qwen.t_max", t_max)
    writer.add_bool("looped_qwen.per_pass_conditioning", per_pass_cond)
    writer.add_uint32("looped_qwen.mixer_rank", mixer_rank)
    writer.add_uint32("looped_qwen.entry_rank", int(lc.get("entry_rank", mixer_rank)))
    writer.add_uint32("looped_qwen.lora_rank", int(lc.get("lora_rank", 16)))
    writer.add_uint32("looped_qwen.coda_lora_rank", int(lc.get("coda_lora_rank", 16)))
    return (
        f"core=[{core_start}, {core_end}), coda_layers={coda_lora_layers}, "
        f"alpha={lora_alpha}, T_max={t_max}, per_pass={per_pass_cond}"
    )


def convert_sidecar(
    safetensors_path: Path,
    out_path: Path,
    json_path: Path | None = None,
    outtype: str = "f16",
) -> None:
    """Convert a safetensors loop adapter checkpoint into a GGUF sidecar file."""
    if json_path is None:
        cand = safetensors_path.with_suffix(".json")
        if cand.is_file():
            json_path = cand

    meta: dict[str, Any] = {}
    if json_path is not None and json_path.is_file():
        meta = json.loads(json_path.read_text(encoding="utf-8"))

    tensors = st_torch.load_file(str(safetensors_path), device="cpu")

    writer = gguf.GGUFWriter(str(out_path), arch="qwen35", use_temp_file=True)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "looped_qwen35")
    writer.add_string(gguf.Keys.General.NAME, safetensors_path.stem)

    meta_summary = _add_loop_metadata(writer, meta)

    n_f16 = 0
    n_f32 = 0
    for name in sorted(tensors.keys()):
        arr = tensors[name].float().numpy()
        if _should_use_f16(name, arr, outtype):
            arr = arr.astype(np.float16)
            n_f16 += 1
        else:
            arr = arr.astype(np.float32)
            n_f32 += 1
        writer.add_tensor(name, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.2f} MiB): {n_f32} F32, {n_f16} F16 | {meta_summary}")


def main() -> None:
    """CLI entrypoint for converting Looped-Qwen3.8 safetensors adapters to GGUF."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Path to ckpt_*.safetensors")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--json", type=Path, default=None, help="Optional metadata .json path")
    ap.add_argument(
        "--outtype",
        choices=("f16", "f32", "f16_all"),
        default="f16",
        help="f16 = LoRA A/B in F16, Workspace/Mixer/tables in F32 (default); f32 = all F32",
    )
    args = ap.parse_args()
    convert_sidecar(args.input, args.output, json_path=args.json, outtype=args.outtype)


if __name__ == "__main__":
    main()
