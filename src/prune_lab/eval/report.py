"""Markdown report and side-by-side baseline comparison builders for `prune-lab eval`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_ppl_kl_markdown(result: dict[str, Any]) -> str:
    ov = result["overall"]
    has_teacher = "kl_div" in ov
    lines = [
        f"# Tier 1 Eval Report (PPL & KL): `{result['pruned_model']}`",
        "",
        f"- **Eval Data**: `{result['eval_data']}` (masked_only=`{result['masked_only']}`)",
        f"- **Teacher Cache**: `{result.get('teacher_cache')}`",
    ]
    if has_teacher:
        lines.append(
            f"- **Overall**: PPL=`{ov['ppl']:.4f}` (orig `{ov['orig_ppl']:.4f}`, Δ`{ov['delta_ppl']:+.4f}`), "
            f"KL=`{ov['kl_div']:.5f}`, Top-1 Match=`{ov['top1_match'] * 100:.2f}%`"
        )
    else:
        lines.append(f"- **Overall**: PPL=`{ov['ppl']:.4f}` ({ov['tokens']:,} tokens)")

    for title, group_key in (("By Category", "by_category"), ("By Language", "by_language")):
        lines.extend(["", f"## {title}"])
        if has_teacher:
            lines.append("| Group | Tokens | Orig PPL | Pruned PPL | ΔPPL | KL Div | Top-1 Match |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for k, v in result[group_key].items():
                lines.append(
                    f"| `{k}` | {v['tokens']:,} | {v['orig_ppl']:.4f} | {v['ppl']:.4f} | "
                    f"{v['delta_ppl']:+.4f} | {v['kl_div']:.5f} | {v['top1_match'] * 100:.2f}% |"
                )
        else:
            lines.append("| Group | Tokens | PPL | NLL |")
            lines.append("| :--- | ---: | ---: | ---: |")
            for k, v in result[group_key].items():
                lines.append(f"| `{k}` | {v['tokens']:,} | {v['ppl']:.4f} | {v['nll']:.4f} |")

    lines.append("")
    return "\n".join(lines)


def build_api_eval_markdown(
    result: dict[str, Any],
    sample_records: list[dict[str, Any]] | None = None,
) -> str:
    lines = [
        f"# Tier 2 Eval Report (API Benchmark): `{result['model']}`",
        "",
        f"- **API Base**: `{result['api_base']}`",
        f"- **Macro Average**: **{result['macro_average'] * 100:.2f}%**",
        "",
        "## Task Scores",
        "| Task | Count | Score | Empty Final % | Mean Latency | Notes |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for name, s in result["tasks"].items():
        notes: list[str] = []
        if "syntax_ok_rate" in s:
            notes.append(f"syntax_ok={s['syntax_ok_rate'] * 100:.1f}%")
        if "json_valid_rate" in s:
            notes.append(
                f"json={s['json_valid_rate'] * 100:.1f}%, name={s['name_match_rate'] * 100:.1f}%, "
                f"args={s['args_match_rate'] * 100:.1f}%"
            )
        if "no_loop_rate" in s:
            notes.append(
                f"no_loop={s['no_loop_rate'] * 100:.1f}%, script={s['script_ok_rate'] * 100:.1f}%, "
                f"utf8_err={s['replacement_char_count']}"
            )
        lines.append(
            f"| `{name}` | {s['count']} | **{s['score'] * 100:.2f}%** | "
            f"{s['empty_final_rate'] * 100:.1f}% | {s['mean_latency_s']:.2f}s | {'; '.join(notes)} |"
        )

    if sample_records:
        creative_samples = [
            r for r in sample_records if r["task"] == "creative_multilingual_light"
        ][:4]
        if creative_samples:
            lines.extend(["", "## Sample Creative / Multilingual Outputs (for manual inspection)"])
            for rec in creative_samples:
                text = (rec["response"].get("content") or "")[:500]
                lines.extend(
                    [
                        f"### `{rec['item_id']}` (healthy={rec['scoring'].get('healthy')}, rep={rec['scoring'].get('repetition_ratio')})",
                        "```text",
                        text,
                        "```",
                    ]
                )

    lines.append("")
    return "\n".join(lines)


def build_comparison_markdown(base_path: str | Path, target_path: str | Path) -> str:
    """Compare two eval result JSON files (supports both Tier 1 ppl_kl and Tier 2 api modes)."""
    with open(base_path, encoding="utf-8") as f:
        base = json.load(f)
    with open(target_path, encoding="utf-8") as f:
        target = json.load(f)

    if base.get("mode") != target.get("mode"):
        raise ValueError(f"Cannot compare different eval modes: {base.get('mode')} vs {target.get('mode')}")

    mode = base.get("mode")
    if mode == "api":
        lines = [
            "# Benchmark Comparison (Tier 2 API)",
            f"- **Baseline**: `{base.get('model')}` ({base_path})",
            f"- **Candidate**: `{target.get('model')}` ({target_path})",
            "",
            "| Task | Baseline | Candidate | Δ (pp) |",
            "| :--- | ---: | ---: | ---: |",
        ]
        all_tasks = sorted(set(base["tasks"].keys()) | set(target["tasks"].keys()))
        for t in all_tasks:
            b_sc = base["tasks"].get(t, {}).get("score")
            c_sc = target["tasks"].get(t, {}).get("score")
            b_str = f"{b_sc * 100:.2f}%" if b_sc is not None else "-"
            c_str = f"{c_sc * 100:.2f}%" if c_sc is not None else "-"
            d_str = f"{(c_sc - b_sc) * 100:+.2f}" if (b_sc is not None and c_sc is not None) else "-"
            lines.append(f"| `{t}` | {b_str} | {c_str} | {d_str} |")
        d_macro = (target["macro_average"] - base["macro_average"]) * 100
        lines.append(
            f"| **Macro Avg** | **{base['macro_average'] * 100:.2f}%** | "
            f"**{target['macro_average'] * 100:.2f}%** | **{d_macro:+.2f}** |"
        )
        lines.append("")
        return "\n".join(lines)

    if mode == "ppl_kl":
        lines = [
            "# Benchmark Comparison (Tier 1 PPL & KL)",
            f"- **Baseline**: `{base.get('pruned_model')}` ({base_path})",
            f"- **Candidate**: `{target.get('pruned_model')}` ({target_path})",
            "",
            "| Category | Base PPL | Cand PPL | ΔPPL | Cand KL |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        cats = sorted(set(base["by_category"].keys()) | set(target["by_category"].keys()))
        for c in cats:
            bp = base["by_category"].get(c, {}).get("ppl")
            cp = target["by_category"].get(c, {}).get("ppl")
            ckl = target["by_category"].get(c, {}).get("kl_div")
            b_s = f"{bp:.4f}" if bp is not None else "-"
            c_s = f"{cp:.4f}" if cp is not None else "-"
            d_s = f"{cp - bp:+.4f}" if (bp is not None and cp is not None) else "-"
            k_s = f"{ckl:.5f}" if ckl is not None else "-"
            lines.append(f"| `{c}` | {b_s} | {c_s} | {d_s} | {k_s} |")
        lines.append("")
        return "\n".join(lines)

    raise ValueError(f"Unsupported eval JSON mode: {mode}")
