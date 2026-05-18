"""
Regenerate benchmarks/report.html from benchmarks/state.json.

Usage:
  python -m peptide_platform.scripts.render_benchmarks

Edit benchmarks/state.json when metrics change, then re-run this script.
"""

from __future__ import annotations

import html
import json
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _fmt_val(v: object) -> str:
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v).strip()
    return html.escape(s) if s else "—"


def _status_class(status: str) -> str:
    s = (status or "").lower()
    if s in ("evaluated", "done", "complete"):
        return "ok"
    if s in ("watchlist", "partial"):
        return "watch"
    if s in ("blocked_until_structure", "blocked"):
        return "blocked"
    if s in ("in_progress", "running"):
        return "run"
    return "planned"


def _comparability_display(comparability: str | None) -> tuple[str, str]:
    """Return (short label, CSS class suffix)."""
    c = (comparability or "").strip().lower()
    if c == "published_sota":
        return ("Published ref", "sota")
    if c == "related_baselines":
        return ("Related baselines", "baseline")
    if c == "custom_or_proxy":
        return ("Custom / proxy", "proxy")
    return ("—", "unknown")


def _render_external_comparison_block(ext: object) -> str:
    if not isinstance(ext, dict):
        return ""
    summary = html.escape(str(ext.get("summary") or ""))
    ref_m = ext.get("reference_metric")
    ref_v = ext.get("reference_value")
    gap = html.escape(str(ext.get("gap_note") or ""))
    rm = _fmt_val(ref_m) if ref_m not in (None, "") else "—"
    rv = _fmt_val(ref_v) if ref_v not in (None, "") else "—"
    ex_links = ext.get("links") or []
    links_li = "".join(
        f'<li><a href="{html.escape(str(l.get("url", "")), quote=True)}">'
        f'{html.escape(str(l.get("label", l.get("url", ""))))}</a></li>'
        for l in ex_links
        if isinstance(l, dict)
    )
    links_block = f"<ul class='links'>{links_li}</ul>" if links_li else ""
    if not summary and gap == "" and rm == "—" and rv == "—" and not links_block:
        return ""
    return f"""
  <h3>External comparison (evidence tier)</h3>
  <table class="sub compact">
    <tbody>
      <tr><th scope="row">Summary</th><td>{summary or "—"}</td></tr>
      <tr><th scope="row">Reference metric</th><td>{rm}</td></tr>
      <tr><th scope="row">Reference value (literature)</th><td>{rv}</td></tr>
      <tr><th scope="row">Gap / caveat</th><td>{gap or "—"}</td></tr>
    </tbody>
  </table>
  {"<p class='meta'><strong>Links:</strong></p>" + links_block if links_block else ""}
"""


def _render_split_manifest_block(split_policy: object, eval_manifest: object) -> str:
    sp = str(split_policy or "").strip()
    if not sp and eval_manifest in (None, {}, []):
        return ""
    parts: list[str] = ["<h3>Split policy and eval manifest</h3>"]
    if sp:
        parts.append(f"<p class='desc'>{html.escape(sp)}</p>")
    if isinstance(eval_manifest, dict) and eval_manifest:
        parts.append(
            f"<pre class='manifest'>{html.escape(json.dumps(eval_manifest, indent=2, sort_keys=True))}</pre>"
        )
    elif eval_manifest:
        parts.append(f"<p class='desc'>{html.escape(str(eval_manifest))}</p>")
    return "\n  ".join(parts)

def _bench_category(b: dict) -> str:
    bid = str(b.get("id") or "").strip().lower()
    name = str(b.get("name") or "").strip().lower()
    head = str(b.get("head_mapping") or "").strip().lower()
    ds = str(b.get("dataset_summary") or "").strip().lower()

    # Targets / binding first.
    if (
        "binding" in bid
        or bid.startswith("gtopdb_pair_binding")
        or bid.startswith("tdc_peptide_protein_binding")
        or bid.startswith("ppb_ibm_binding")
        or "protein–peptide binding" in name
        or "peptide–target" in name
        or "peptide-target" in name
        or "peptide–protein" in name
        or "protein-peptide" in name
    ):
        return "targets_binding"

    # Developability-ish
    if any(k in bid for k in ("tox", "stability", "immune", "immunogenic", "pepmsnd", "toxipep")) or any(
        k in ds for k in ("tox", "hemol", "stability", "immunogenic")
    ):
        return "developability"

    # Cell entry / CPP
    if any(k in bid for k in ("cpp", "cppsite")) or "cell_entry" in head:
        return "cpp_uptake"

    # Structure / docking proxy
    if "peppcbench" in bid or "structure" in bid:
        return "structure"

    # Mechanism / functional class
    if "mechanism" in bid or "mechanism" in name:
        return "mechanism"

    # General / other
    return "other"


def _category_title(cat: str) -> str:
    return {
        "targets_binding": "Targets & binding",
        "developability": "Developability (safety, stability, immunogenicity)",
        "cpp_uptake": "CPP / uptake",
        "structure": "Structure / complexes",
        "mechanism": "Mechanism / function",
        "other": "Other",
    }.get(cat, cat)


def _render_summary_table(benches: list[dict]) -> str:
    summary_rows: list[str] = []
    for b in benches:
        bid = html.escape(str(b.get("id", "")))
        name = html.escape(str(b.get("name", "")))
        st = str(b.get("status", "planned"))
        st_cls = _status_class(st)
        st_disp = html.escape(st.replace("_", " "))
        comp_raw = b.get("comparability")
        comp_lbl, comp_cls = _comparability_display(str(comp_raw) if comp_raw else None)
        comp_disp = html.escape(comp_lbl)
        ext = b.get("external_comparison")
        gap_one = ""
        if isinstance(ext, dict) and ext.get("gap_note"):
            gap_note = str(ext.get("gap_note", ""))
            gap_one = html.escape(gap_note[:160] + ("…" if len(gap_note) > 160 else ""))
        elif isinstance(ext, dict) and ext.get("summary"):
            summ = str(ext.get("summary", ""))
            gap_one = html.escape(summ[:160] + ("…" if len(summ) > 160 else ""))
        summary_rows.append(
            "<tr>"
            f"<td><a href='#{bid}'>{name}</a></td>"
            f"<td><span class='badge cmp-{comp_cls}'>{comp_disp}</span></td>"
            f"<td class='small'>{gap_one or '—'}</td>"
            f"<td><span class='badge {st_cls}'>{st_disp}</span></td>"
            "</tr>"
        )
    return (
        "<table class='sub summary'>"
        "<thead><tr><th>Benchmark</th><th>Evidence tier</th><th>Gap / summary</th><th>Run status</th></tr></thead>"
        f"<tbody>{''.join(summary_rows)}</tbody></table>"
    )


def _render_benchmark_card(b: dict) -> str:
    bid = html.escape(str(b.get("id", "")))
    name = html.escape(str(b.get("name", "")))
    hm = html.escape(str(b.get("head_mapping", "")))
    ds = html.escape(str(b.get("dataset_summary", "")))
    cave = html.escape(str(b.get("caveats", "")))
    st = str(b.get("status", "planned"))
    st_cls = _status_class(st)
    st_disp = html.escape(st.replace("_", " "))
    comp_raw = b.get("comparability")
    comp_lbl, comp_cls = _comparability_display(str(comp_raw) if comp_raw else None)
    comp_disp = html.escape(comp_lbl)
    ext = b.get("external_comparison")

    links = b.get("links") or []
    links_li = "".join(
        f'<li><a href="{html.escape(str(l.get("url", "")), quote=True)}">'
        f'{html.escape(str(l.get("label", l.get("url", ""))))}</a></li>'
        for l in links
    )
    links_block = f"<ul class='links'>{links_li}</ul>" if links_li else "<p class='muted'>No links yet.</p>"

    mrows = ""
    for m in b.get("metrics") or []:
        mrows += (
            "<tr>"
            f"<td>{html.escape(str(m.get('name', '')))}</td>"
            f"<td class='num'>{_fmt_val(m.get('value'))}</td>"
            f"<td>{_fmt_val(m.get('baseline_or_ref'))}</td>"
            f"<td>{html.escape(str(m.get('comment', '')))}</td>"
            "</tr>"
        )

    ev_block = _render_external_comparison_block(ext)
    sm_block = _render_split_manifest_block(b.get("split_policy"), b.get("eval_manifest"))

    return f"""
<section class="card" id="{bid}">
  <div class="card-head">
    <h2>{name}</h2>
    <div class="badges">
      <span class="badge cmp-{comp_cls}" title="How to interpret vs external literature">{comp_disp}</span>
      <span class="badge {st_cls}">{st_disp}</span>
    </div>
  </div>
  <p class="meta"><strong>Head mapping:</strong> {hm}</p>
  <p class="desc">{ds}</p>
  {sm_block}
  {ev_block}
  <h3>Metrics</h3>
  <table class="sub">
    <thead><tr><th>Metric</th><th>Our result</th><th>Baseline / ref</th><th>Notes</th></tr></thead>
    <tbody>{mrows or "<tr><td colspan='4' class='muted'>No metrics rows yet.</td></tr>"}</tbody>
  </table>
  <h3>Caveats</h3>
  <p class="caveats">{cave}</p>
  <h3>References</h3>
  {links_block}
</section>
"""


def render() -> Path:
    root = _repo_root()
    state_path = root / "benchmarks" / "state.json"
    out_path = root / "benchmarks" / "report.html"

    data = json.loads(state_path.read_text(encoding="utf-8"))
    snap = data.get("model_snapshot", {})
    benches = data.get("benchmarks", [])
    updated = html.escape(str(data.get("updated_at", "")))

    # Categorize and order benches for readability.
    groups: dict[str, list[dict]] = {}
    for b in benches:
        groups.setdefault(_bench_category(b), []).append(b)

    ordered: list[tuple[str, list[dict]]] = []
    if groups.get("targets_binding"):
        ordered.append(("targets_binding", groups["targets_binding"]))
    for cat in ("developability", "cpp_uptake", "mechanism", "structure", "other"):
        if groups.get(cat):
            ordered.append((cat, groups[cat]))

    top_benches = groups.get("targets_binding", [])
    other_groups = [(cat, items) for cat, items in ordered if cat != "targets_binding"]

    summary_targets = _render_summary_table(top_benches) if top_benches else ""
    summary_other = "".join(
        f\"\"\"\n+<details class=\"group\" {'open' if False else ''}>\n+  <summary><span class=\"group-title\">{html.escape(_category_title(cat))}</span><span class=\"group-meta\">({len(items)} benchmarks)</span></summary>\n+  <div class=\"group-body\">{_render_summary_table(items)}</div>\n+</details>\n+\"\"\"\n+        for cat, items in other_groups
    )

    rows_targets = \"\".join(_render_benchmark_card(b) for b in top_benches)
    rows_other = \"\".join(
        f\"\"\"\n+<details class=\"group\">\n+  <summary><span class=\"group-title\">{html.escape(_category_title(cat))}</span><span class=\"group-meta\">({len(items)} benchmarks)</span></summary>\n+  <div class=\"group-body\">{''.join(_render_benchmark_card(b) for b in items)}</div>\n+</details>\n+\"\"\"\n+        for cat, items in other_groups
    )

    snap_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{_fmt_val(v)}</td></tr>"
        for k, v in snap.items()
    )

    schema_v = html.escape(str(data.get("schema_version", "")))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Peptide platform — public benchmark tracker</title>
  <style>
    :root {{
      --bg: #0f1419;
      --card: #1a2332;
      --text: #e7ecf3;
      --muted: #8b9bb4;
      --accent: #5eb8ff;
      --ok: #3ecf8e;
      --planned: #6b778c;
      --watch: #6c9eff;
      --blocked: #e8a54b;
      --run: #c4a5ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.55; padding: 2rem 1.25rem 4rem;
    }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    h1 {{ font-size: 1.75rem; font-weight: 650; letter-spacing: -0.02em; margin: 0 0 0.5rem; }}
    .subtitle {{ color: var(--muted); margin: 0 0 1.75rem; font-size: 0.95rem; }}
    h2.toc-h {{ font-size: 1.05rem; font-weight: 600; margin: 1.5rem 0 0.65rem; }}
    .banner {{
      background: linear-gradient(135deg, #1c2a3d, var(--card));
      border: 1px solid #2a3a52; border-radius: 12px; padding: 1.25rem 1.5rem; margin-bottom: 2rem;
    }}
    .banner h2 {{ margin: 0 0 0.75rem; font-size: 1rem; color: var(--accent); }}
    table.snapshot {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    table.snapshot td {{ padding: 0.35rem 0; border-bottom: 1px solid #2a3a52; }}
    table.snapshot td:first-child {{ color: var(--muted); width: 42%; }}
    .card {{
      background: var(--card); border: 1px solid #2a3a52; border-radius: 12px;
      padding: 1.25rem 1.5rem 1.5rem; margin-bottom: 1.25rem;
    }}
    .card-head {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; margin-bottom: 0.5rem; }}
    .card h2 {{ margin: 0; font-size: 1.15rem; font-weight: 600; }}
    .badge {{
      font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
      padding: 0.25rem 0.55rem; border-radius: 6px; font-weight: 600; white-space: nowrap;
    }}
    .badge.planned {{ background: #2d3544; color: var(--planned); }}
    .badge.watch {{ background: #243352; color: var(--watch); }}
    .badge.blocked {{ background: #3a3020; color: var(--blocked); }}
    .badge.run {{ background: #302a45; color: var(--run); }}
    .badge.ok {{ background: #153529; color: var(--ok); }}
    .badge.cmp-sota {{ background: #1a3028; color: #7dffb3; }}
    .badge.cmp-baseline {{ background: #252a38; color: #9eb0ff; }}
    .badge.cmp-proxy {{ background: #3a2f22; color: #ffcc80; }}
    .badge.cmp-unknown {{ background: #2d3544; color: var(--muted); }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 0.35rem; justify-content: flex-end; align-items: flex-start; }}
    .card-head .badges {{ flex-shrink: 0; }}
    table.sub.compact th {{ width: 11rem; color: var(--muted); font-weight: 600; }}
    table.sub.summary td.small {{ font-size: 0.82rem; color: #b8c5da; }}
    pre.manifest {{
      font-size: 0.78rem; background: #121a26; padding: 0.75rem 1rem; border-radius: 8px;
      border: 1px solid #2a3a52; overflow-x: auto; color: #b8c5da;
    }}
    .legend {{
      font-size: 0.88rem; color: var(--muted); margin: 0 0 1rem;
      padding: 0.75rem 1rem; background: #121a26; border-radius: 8px; border: 1px solid #2a3a52;
    }}
    .meta {{ font-size: 0.9rem; margin: 0.35rem 0 0.75rem; }}
    .desc {{ color: #c5d0e0; margin: 0 0 1rem; font-size: 0.92rem; }}
    .card h3 {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin: 1.25rem 0 0.5rem; }}
    table.sub {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    table.sub th, table.sub td {{ text-align: left; padding: 0.45rem 0.5rem; border-bottom: 1px solid #2a3a52; vertical-align: top; }}
    table.sub th {{ color: var(--muted); font-weight: 600; }}
    td.num {{ font-variant-numeric: tabular-nums; }}
    .caveats {{ font-size: 0.88rem; color: #b8c5da; margin: 0; }}
    ul.links {{ margin: 0.25rem 0 0; padding-left: 1.2rem; }}
    ul.links a {{ color: var(--accent); }}
    .muted {{ color: var(--muted); }}
    footer {{
      margin-top: 2.5rem; padding-top: 1.5rem; border-top: 1px solid #2a3a52;
      font-size: 0.82rem; color: var(--muted);
    }}
    code {{ background: #121a26; padding: 0.12rem 0.35rem; border-radius: 4px; font-size: 0.85em; }}
    details.group {{
      background: #121a26;
      border: 1px solid #2a3a52;
      border-radius: 12px;
      padding: 0.85rem 1rem;
      margin: 0.85rem 0 1.25rem;
    }}
    details.group > summary {{
      cursor: pointer;
      list-style: none;
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 1rem;
      color: var(--text);
      font-weight: 650;
    }}
    details.group > summary::-webkit-details-marker {{ display: none; }}
    .group-title {{ font-size: 0.98rem; }}
    .group-meta {{ color: var(--muted); font-weight: 500; font-size: 0.85rem; }}
    .group-body {{ margin-top: 0.85rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Public benchmark tracker</h1>
    <p class="subtitle">Peptide MoA platform — external evaluation status (edit <code>benchmarks/state.json</code>, then regenerate).</p>
    <p class="subtitle">Registry last updated: <strong>{updated}</strong> · state schema <strong>{schema_v}</strong></p>

    <p class="legend">
      <strong>Evidence tiers:</strong>
      <em>Published ref</em> — cite a concrete literature number for a closely related setup (still read task mismatch).
      <em>Related baselines</em> — external numbers exist but splits, labels, or modality differ.
      <em>Custom / proxy</em> — in-house corpus or deliberate proxy (e.g. pooled splits, non-canonical negatives).
      Edit metadata in <code>peptide_platform/benchmarks/benchmark_evidence.py</code>, then run
      <code>python -m peptide_platform.scripts.sync_benchmark_evidence</code>.
      Public DB digest: <code>benchmarks/data/public/DIGESTS.md</code>.
    </p>

    <h2 class="toc-h">At a glance</h2>
    <div class="card">
      <h2 style="margin:0 0 0.75rem; font-size: 1.1rem;">Targets &amp; binding</h2>
      {summary_targets or "<p class='muted'>No target/binding benchmarks found.</p>"}
    </div>
    <details class="group">
      <summary><span class="group-title">All other benchmarks</span><span class="group-meta">click to expand</span></summary>
      <div class="group-body">
        {summary_other or "<p class='muted'>No other benchmarks found.</p>"}
      </div>
    </details>

    <div class="banner">
      <h2>Model snapshot (for reproducibility)</h2>
      <table class="snapshot">
        <tbody>{snap_rows}</tbody>
      </table>
    </div>

    {rows_targets}
    {rows_other}

    <footer>
      <p><strong>How to update:</strong> run benchmarks with <code>run_public_benchmarks --write-state</code> for metrics; run <code>sync_benchmark_evidence</code> after editing <code>benchmark_evidence.py</code>; then <code>render_benchmarks</code>. Commit JSON + HTML.</p>
      <p>See <code>technical.md</code> section <em>Public benchmarks &amp; evaluation</em> for how each benchmark maps to heads.</p>
    </footer>
  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def main() -> None:
    out = render()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
