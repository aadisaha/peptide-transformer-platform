from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from peptide_platform.core.embedding import EMBEDDING_VERSION, embed_peptide
from peptide_platform.core.head_predictions import predict_heads_proba
from peptide_platform.core.heads import MultiHeadBundle


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_seed() -> list[dict[str, str]]:
    p = _repo_root() / "peptide_platform" / "data" / "seed_peptides.csv"
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _topn(d: dict[str, float], n: int = 10) -> list[tuple[str, float]]:
    items = [(str(k), float(v)) for k, v in (d or {}).items()]
    items.sort(key=lambda t: -t[1])
    return items[:n]


def render(out_path: Path | None = None, *, topn: int = 12) -> Path:
    root = _repo_root()
    out_path = out_path or (root / "benchmarks" / "target_smoke.html")

    heads = MultiHeadBundle.load(root / "peptide_platform" / "models" / "heads.pkl")
    seed = _load_seed()

    has_targets = heads.target_multilabel is not None

    rows_html: list[str] = []
    for r in seed:
        pid = html.escape(r.get("peptide_id", ""))
        name = html.escape(r.get("name", ""))
        seq = (r.get("sequence") or "").strip()
        helm = (r.get("helm") or "").strip() or None
        emb = embed_peptide(seq, dim=256, helm=helm)
        preds = predict_heads_proba(heads, emb.combined.reshape(1, -1))

        tgt = preds.get("targets", {}) if has_targets else {}
        tgt_rows = "".join(
            f"<tr><td>{html.escape(lbl)}</td><td class='num'>{p:.4f}</td></tr>" for lbl, p in _topn(tgt, topn)
        )
        if not tgt_rows:
            tgt_rows = "<tr><td colspan='2' class='muted'>No targets head (or no targets predicted).</td></tr>"

        rows_html.append(
            f\"\"\"\n<section class='card'>\n  <h2>{pid} — {name}</h2>\n  <p class='seq'><strong>Sequence:</strong> <code>{html.escape(seq)}</code></p>\n  <div class='grid'>\n    <div>\n      <h3>Top targets</h3>\n      <table class='sub'>\n        <thead><tr><th>Target</th><th>p</th></tr></thead>\n        <tbody>{tgt_rows}</tbody>\n      </table>\n    </div>\n    <div>\n      <h3>Other heads (top-1)</h3>\n      <pre class='mono'>{html.escape(json.dumps({k: next(iter(v.items())) if isinstance(v, dict) and v else None for k,v in preds.items() if k!='targets'}, indent=2))}</pre>\n    </div>\n  </div>\n</section>\n\"\"\"\n        )

    doc = f\"\"\"<!doctype html>\n<html>\n<head>\n  <meta charset='utf-8'/>\n  <meta name='viewport' content='width=device-width, initial-scale=1'/>\n  <title>Target smoke report</title>\n  <style>\n    :root {{ --bg:#0f1419; --card:#1a2332; --text:#e7ecf3; --muted:#8b9bb4; --border:#2a3a52; --accent:#5eb8ff; }}\n    body {{ margin:0; font-family: ui-sans-serif, system-ui; background:var(--bg); color:var(--text); padding: 1.5rem 1rem 3rem; }}\n    .wrap {{ max-width: 980px; margin: 0 auto; }}\n    h1 {{ margin: 0 0 0.4rem; }}\n    .meta {{ color: var(--muted); margin: 0 0 1.2rem; }}\n    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1rem 1.1rem; margin: 0 0 1rem; }}\n    .seq code {{ background:#121a26; padding:0.15rem 0.35rem; border-radius:6px; }}\n    .grid {{ display:grid; grid-template-columns: 1fr 1fr; gap: 1rem; }}\n    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}\n    table.sub {{ width:100%; border-collapse: collapse; font-size: 0.9rem; }}\n    table.sub th, table.sub td {{ border-bottom: 1px solid var(--border); padding: 0.35rem 0.45rem; text-align:left; }}\n    table.sub th {{ color: var(--muted); font-weight: 600; }}\n    td.num {{ font-variant-numeric: tabular-nums; }}\n    .muted {{ color: var(--muted); }}\n    pre.mono {{ background:#121a26; border: 1px solid var(--border); padding: 0.7rem; border-radius: 10px; overflow-x:auto; font-size: 0.8rem; }}\n  </style>\n</head>\n<body>\n  <div class='wrap'>\n    <h1>Target smoke report</h1>\n    <p class='meta'>Embedding version: <strong>{html.escape(str(EMBEDDING_VERSION))}</strong> · targets head present: <strong>{str(has_targets)}</strong></p>\n    {''.join(rows_html)}\n  </div>\n</body>\n</html>\n\"\"\"\n+    out_path.parent.mkdir(parents=True, exist_ok=True)\n+    out_path.write_text(doc, encoding='utf-8')\n+    return out_path\n+\n+\n+def main() -> None:\n+    out = render()\n+    print(f\"Wrote {out}\")\n+\n+\n+if __name__ == \"__main__\":\n+    main()\n+\n*** End Patch"}*/}
