#!/usr/bin/env python3
"""Merge two PEFT LoRA adapters via exact QR-compressed SVD of their effective ΔW updates.

Given two LoRA adapters on the same base model with effective updates:
    ΔW_1 = (alpha_1 / r_1) * B_1 @ A_1
    ΔW_2 = (alpha_2 / r_2) * B_2 @ A_2

Computes the optimal rank-r approximation to:
    ΔW_merged = (1 - alpha) * ΔW_1 + alpha * ΔW_2

using exact thin QR compression + (2r x 2r) SVD (mathematically identical to full
(d_out x d_in) SVD, ~100x faster on CPU) and verifies Frobenius reconstruction error.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import torch


def _extract_adapter_dir(src: Path, tmp_dir: Path) -> Path:
    if src.is_dir():
        return src
    if not src.is_file() or src.suffix.lower() != ".zip":
        raise FileNotFoundError(f"Adapter path must be a directory or .zip: {src}")
    with zipfile.ZipFile(src, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt adapter zip {src}: {bad}")
        zf.extractall(tmp_dir)
    if (tmp_dir / "adapter_config.json").is_file():
        return tmp_dir
    for cand in tmp_dir.rglob("adapter_config.json"):
        return cand.parent
    raise FileNotFoundError(f"adapter_config.json not found inside {src}")


def svd_merge_lora_pair(
    a1: torch.Tensor,
    b1: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    *,
    alpha: float,
    scale1: float,
    scale2: float,
    out_rank: int,
    out_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact rank-`out_rank` SVD merge of `(1-alpha)*scale1*B1@A1 + alpha*scale2*B2@A2`.

    Returns `(A_merged, B_merged, rel_frobenius_err)` where `out_scale * B_merged @ A_merged`
    is the optimal rank-`out_rank` Frobenius approximation to the interpolated effective ΔW.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if out_rank < 1:
        raise ValueError(f"out_rank must be >= 1, got {out_rank}")
    if out_scale <= 0.0:
        raise ValueError(f"out_scale must be > 0, got {out_scale}")

    dtype = a1.dtype
    a1_f = a1.to(torch.float32)
    b1_f = b1.to(torch.float32)
    a2_f = a2.to(torch.float32)
    b2_f = b2.to(torch.float32)

    w1 = (1.0 - alpha) * scale1
    w2 = alpha * scale2

    # M = B_cat @ A_cat where B_cat: (d_out, r1+r2), A_cat: (r1+r2, d_in)
    b_cat = torch.cat([b1_f * w1, b2_f * w2], dim=1)
    a_cat = torch.cat([a1_f, a2_f], dim=0)

    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")

    core = r_b @ r_a.T  # tiny (2r x 2r) matrix
    u, s, vh = torch.linalg.svd(core, full_matrices=False)

    k = min(out_rank, s.numel())
    total_energy = float(torch.sum(s * s).item())
    tail_energy = float(torch.sum(s[k:] * s[k:]).item()) if k < s.numel() else 0.0
    rel_err = (tail_energy ** 0.5) / (total_energy ** 0.5) if total_energy > 0.0 else 0.0

    # Pad if k < out_rank (e.g., if out_rank > 2r)
    sqrt_s = torch.sqrt(torch.clamp(s[:k], min=0.0))
    inv_sqrt_scale = 1.0 / (out_scale ** 0.5)

    b_out = (q_b @ u[:, :k]) * (sqrt_s.unsqueeze(0) * inv_sqrt_scale)
    a_out = (sqrt_s.unsqueeze(1) * inv_sqrt_scale) * (vh[:k, :] @ q_a.T)

    if k < out_rank:
        pad = out_rank - k
        b_out = torch.cat([b_out, torch.zeros((b_out.shape[0], pad), dtype=torch.float32)], dim=1)
        a_out = torch.cat([a_out, torch.zeros((pad, a_out.shape[1]), dtype=torch.float32)], dim=0)

    return a_out.to(dtype), b_out.to(dtype), rel_err


def merge_adapters(
    adapter_a: Path,
    adapter_b: Path,
    output_path: Path,
    *,
    alpha: float,
) -> dict[str, Any]:
    """Merge two LoRA adapters (dir or .zip) at weight `(1 - alpha) * A + alpha * B`."""
    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        dir_a = _extract_adapter_dir(adapter_a, tmp_root / "a")
        dir_b = _extract_adapter_dir(adapter_b, tmp_root / "b")

        cfg_a = json.loads((dir_a / "adapter_config.json").read_text(encoding="utf-8"))
        cfg_b = json.loads((dir_b / "adapter_config.json").read_text(encoding="utf-8"))

        r_a = int(cfg_a["r"])
        r_b = int(cfg_b["r"])
        scale_a = float(cfg_a["lora_alpha"]) / r_a
        scale_b = float(cfg_b["lora_alpha"]) / r_b
        out_rank = max(r_a, r_b)
        out_lora_alpha = float(cfg_b["lora_alpha"]) if out_rank == r_b else float(cfg_a["lora_alpha"])
        out_scale = out_lora_alpha / out_rank

        sd_a = load_file(str(dir_a / "adapter_model.safetensors"))
        sd_b = load_file(str(dir_b / "adapter_model.safetensors"))
        if set(sd_a.keys()) != set(sd_b.keys()):
            only_a = sorted(set(sd_a.keys()) - set(sd_b.keys()))[:5]
            only_b = sorted(set(sd_b.keys()) - set(sd_a.keys()))[:5]
            raise ValueError(f"Adapter tensor key mismatch: only_a={only_a}, only_b={only_b}")

        merged: dict[str, torch.Tensor] = {}
        handled: set[str] = set()
        rel_errors: list[float] = []

        for key in sorted(sd_a.keys()):
            if key in handled:
                continue
            if ".lora_A." in key:
                b_key = key.replace(".lora_A.", ".lora_B.")
                if b_key not in sd_a:
                    raise ValueError(f"Missing paired lora_B tensor for {key}")
                a_m, b_m, rel_err = svd_merge_lora_pair(
                    sd_a[key],
                    sd_a[b_key],
                    sd_b[key],
                    sd_b[b_key],
                    alpha=alpha,
                    scale1=scale_a,
                    scale2=scale_b,
                    out_rank=out_rank,
                    out_scale=out_scale,
                )
                merged[key] = a_m.contiguous()
                merged[b_key] = b_m.contiguous()
                handled.add(key)
                handled.add(b_key)
                rel_errors.append(rel_err)
            elif ".lora_B." in key:
                continue
            else:
                # Non-LoRA auxiliary tensor (if any): linear interpolation in float32
                t = ((1.0 - alpha) * sd_a[key].to(torch.float32) + alpha * sd_b[key].to(torch.float32)).to(
                    sd_a[key].dtype
                )
                merged[key] = t.contiguous()
                handled.add(key)

        out_dir = tmp_root / "merged"
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in dir_b.iterdir():
            if item.is_file() and item.name != "adapter_model.safetensors":
                shutil.copy2(item, out_dir / item.name)
        out_cfg = dict(cfg_b)
        out_cfg["r"] = out_rank
        out_cfg["lora_alpha"] = out_lora_alpha
        (out_dir / "adapter_config.json").write_text(
            json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        save_file(merged, str(out_dir / "adapter_model.safetensors"))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".zip":
            base_zip = output_path.with_suffix("")
            shutil.make_archive(str(base_zip), "zip", root_dir=str(out_dir))
            with zipfile.ZipFile(output_path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"Merged zip failed CRC verification: {bad}")
        else:
            if output_path.exists():
                shutil.rmtree(output_path)
            shutil.copytree(out_dir, output_path)

    return {
        "adapter_a": str(adapter_a),
        "adapter_b": str(adapter_b),
        "output": str(output_path),
        "alpha": alpha,
        "out_rank": out_rank,
        "out_lora_alpha": out_lora_alpha,
        "lora_pairs_merged": len(rel_errors),
        "mean_rel_svd_err": round(sum(rel_errors) / max(1, len(rel_errors)), 6),
        "max_rel_svd_err": round(max(rel_errors, default=0.0), 6),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge two LoRA adapters via exact SVD of ΔW.")
    parser.add_argument("--adapter-a", required=True, help="First adapter directory or .zip (weight 1-alpha)")
    parser.add_argument("--adapter-b", required=True, help="Second adapter directory or .zip (weight alpha)")
    parser.add_argument("--alpha", type=float, default=0.5, help="Blend weight on adapter-b in [0.0, 1.0]")
    parser.add_argument("--output", required=True, help="Output merged adapter directory or .zip")
    args = parser.parse_args(argv)

    summary = merge_adapters(
        Path(args.adapter_a),
        Path(args.adapter_b),
        Path(args.output),
        alpha=args.alpha,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
