"""
Download and normalize public benchmark files (no toy data).

- CPP: pLM4CPPs (MIT) — default **full** train-style XLSX tables (~5.4k rows) or optional small **Kelm** CSVs.
  https://github.com/drkumarnandan/pLM4CPPs
- CPPsite3 (IIITD): `Natural_CPP3_download.csv` and `Non_Natural_CPP3_download.csv` positives (20-AA-only rows)
  + pLM4CPPs non-CPP negatives (proxy benchmarks; negatives are not from CPPsite3).
- PepPCBench: `job_list.csv` + RCSB FASTA peptide chains (sequence proxy vs pLM4CPPs negatives).
- PPB / IBM: downstream CSVs on GitHub (c-binding regression + c-cpp / c-antibacterial / c-antiviral classification).
  https://github.com/IBM/PeptideGeneralizationBenchmarks
- Toxicity: ToxiPep train split (0.9 similarity), FASTA-style pos/neg headers.
  https://github.com/GGCL7/ToxiPep
- Stability: PepMSND `Dataset.xlsx` (blood half-life T1/2); binary label = below-dataset-median T1/2.
  https://github.com/hmenghu/PepMSND
"""

from __future__ import annotations

import csv
import io
import random
import statistics
import tempfile
import time
from pathlib import Path

import httpx

from peptide_platform.benchmarks.external_runner import repo_root
from peptide_platform.benchmarks.rcsb_fasta import extract_peptide_sequence_for_chain
from peptide_platform.core.amino_acids import AA_SET

PUBLIC_DIR = repo_root() / "benchmarks" / "data" / "public"

URL_CPP_KELM_POS = (
    "https://raw.githubusercontent.com/drkumarnandan/pLM4CPPs/main/dataset/kelm_dataset_CPP.csv"
)
URL_CPP_KELM_NEG = (
    "https://raw.githubusercontent.com/drkumarnandan/pLM4CPPs/main/dataset/kelm_dataset_Non-CPP.csv"
)
URL_CPP_FULL_POS_XLSX = (
    "https://raw.githubusercontent.com/drkumarnandan/pLM4CPPs/main/dataset/pLM4CPPs_dataset_CPP.xlsx"
)
URL_CPP_FULL_NEG_XLSX = (
    "https://raw.githubusercontent.com/drkumarnandan/pLM4CPPs/main/dataset/pLM4CPPs_dataset_Non-CPP.xlsx"
)
URL_IBM_PPB_C_BINDING = (
    "https://raw.githubusercontent.com/IBM/PeptideGeneralizationBenchmarks/main/downstream_data/c-binding.csv"
)
URL_IBM_PPB_C_CPP = (
    "https://raw.githubusercontent.com/IBM/PeptideGeneralizationBenchmarks/main/downstream_data/c-cpp.csv"
)
URL_IBM_PPB_C_ANTIBACTERIAL = (
    "https://raw.githubusercontent.com/IBM/PeptideGeneralizationBenchmarks/main/downstream_data/c-antibacterial.csv"
)
URL_IBM_PPB_C_ANTIVIRAL = (
    "https://raw.githubusercontent.com/IBM/PeptideGeneralizationBenchmarks/main/downstream_data/c-antiviral.csv"
)
URL_CPPSITE3_NATURAL_CSV = "https://webs.iiitd.edu.in/raghava/cppsite3/Natural_CPP3_download.csv"
URL_CPPSITE3_NON_NATURAL_CSV = "https://webs.iiitd.edu.in/raghava/cppsite3/Non_Natural_CPP3_download.csv"
URL_PEPPCBENCH_JOB_LIST = "https://raw.githubusercontent.com/zhaisilong/PepPCBench/main/job_list.csv"
URL_TOXIPEP_TRAIN_09 = (
    "https://raw.githubusercontent.com/GGCL7/ToxiPep/main/Dataset/0.9/train.txt"
)
URL_PEPMSND_XLSX = (
    "https://raw.githubusercontent.com/hmenghu/PepMSND/main/Dataset/Dataset.xlsx"
)

CPP_COMBINED_CSV = PUBLIC_DIR / "cpp_plm4cpps_kelm_combined.csv"
CPP_FULL_COMBINED_CSV = PUBLIC_DIR / "cpp_plm4cpps_full_combined.csv"
TOXIPEP_TRAIN_CSV = PUBLIC_DIR / "toxipep_0.9_train.csv"
PEPMSND_MEDIAN_T12_CSV = PUBLIC_DIR / "pepmsnd_stability_median_t12.csv"
PPB_IBM_C_BINDING_CSV = PUBLIC_DIR / "ppb_ibm_c_binding.csv"
PPB_IBM_C_CPP_CSV = PUBLIC_DIR / "ppb_ibm_c_cpp.csv"
PPB_IBM_C_ANTIBACTERIAL_CSV = PUBLIC_DIR / "ppb_ibm_c_antibacterial.csv"
PPB_IBM_C_ANTIVIRAL_CSV = PUBLIC_DIR / "ppb_ibm_c_antiviral.csv"
CPPSITE3_VS_PLM4NEG_CSV = PUBLIC_DIR / "cpp_cppsite3_natural_vs_plm4neg.csv"
CPPSITE3_NONNAT_VS_PLM4NEG_CSV = PUBLIC_DIR / "cpp_cppsite3_non_natural_vs_plm4neg.csv"
PEPPCBENCH_PEPTIDES_CSV = PUBLIC_DIR / "peppcbench_peptides_from_pdb.csv"
PEPPCBENCH_VS_PLM4NEG_CSV = PUBLIC_DIR / "peppcbench_peptides_vs_plm4neg.csv"


def _fetch_text(url: str, timeout: float = 120.0) -> str:
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.text


def toxipep_fasta_to_rows(text: str) -> list[dict[str, str]]:
    """Parse ToxiPep train/test FASTA: headers >pos* / >neg*, sequence on following line."""
    rows: list[dict[str, str]] = []
    current_label: int | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            head = line[1:].lower()
            if head.startswith("pos"):
                current_label = 1
            elif head.startswith("neg"):
                current_label = 0
            else:
                current_label = None
            continue
        if current_label is None:
            continue
        seq = "".join(c for c in line.upper() if c.isalpha())
        if seq:
            rows.append({"sequence": seq, "label": str(current_label)})
    return rows


def ensure_cpp_kelm_combined(force: bool = False) -> Path:
    """Merge Kelm CPP + Non-CPP CSVs into one sequence,label file."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if CPP_COMBINED_CSV.exists() and not force:
        return CPP_COMBINED_CSV

    buf_cpp = io.StringIO(_fetch_text(URL_CPP_KELM_POS))
    buf_neg = io.StringIO(_fetch_text(URL_CPP_KELM_NEG))
    out_rows: list[dict[str, str]] = []
    for buf in (buf_cpp, buf_neg):
        reader = csv.DictReader(buf)
        for row in reader:
            seq = (row.get("sequence") or "").strip()
            if not seq:
                continue
            lab = row.get("label", "").strip()
            if lab not in ("0", "1"):
                continue
            out_rows.append({"sequence": seq, "label": lab})

    with CPP_COMBINED_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(out_rows)

    return CPP_COMBINED_CSV


def ensure_cpp_plm4cpps_full_combined(force: bool = False) -> Path:
    """Merge full pLM4CPPs CPP + Non-CPP XLSX into sequence,label CSV (needs openpyxl)."""
    try:
        import openpyxl
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Full CPP corpus needs openpyxl. Install: pip install -r requirements-benchmarks.txt"
        ) from e

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if CPP_FULL_COMBINED_CSV.exists() and not force:
        return CPP_FULL_COMBINED_CSV

    out_rows: list[dict[str, str]] = []
    for url in (URL_CPP_FULL_POS_XLSX, URL_CPP_FULL_NEG_XLSX):
        with httpx.Client(timeout=180.0, follow_redirects=True) as client:
            r = client.get(url)
            r.raise_for_status()
            raw = r.content
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            wb = openpyxl.load_workbook(tmp_path, read_only=True, data_only=True)
            ws = wb.active
            header: tuple | None = None
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i == 0:
                    header = row
                    continue
                if not header:
                    break
                d = dict(zip(header, row or ()))
                seq = (d.get("sequence") or "").strip() if isinstance(d.get("sequence"), str) else ""
                if not seq and d.get("sequence") is not None:
                    seq = str(d.get("sequence")).strip()
                lab = d.get("label")
                if lab is None:
                    continue
                lab_s = str(int(lab)) if isinstance(lab, (int, float)) else str(lab).strip()
                if lab_s not in ("0", "1"):
                    continue
                if not seq:
                    continue
                out_rows.append({"sequence": seq, "label": lab_s})
            wb.close()
        finally:
            tmp_path.unlink(missing_ok=True)

    if len(out_rows) < 100:
        raise RuntimeError("pLM4CPPs XLSX merge produced unexpectedly few rows.")

    with CPP_FULL_COMBINED_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(out_rows)

    return CPP_FULL_COMBINED_CSV


def ensure_cpp_benchmark_csv(*, source: str = "full", force_refresh: bool = False) -> Path:
    """
    CPP binary benchmark file: `full` (~5.4k rows from XLSX) or `kelm` (small independent test CSVs).
    Falls back to Kelm if openpyxl is missing for `full`.
    """
    src = (source or "full").strip().lower()
    if src == "kelm":
        return ensure_cpp_kelm_combined(force=force_refresh)
    try:
        return ensure_cpp_plm4cpps_full_combined(force=force_refresh)
    except ImportError:
        return ensure_cpp_kelm_combined(force=force_refresh)


def ensure_ppb_ibm_c_binding_csv(force: bool = False) -> Path:
    """Download IBM PeptideGeneralizationBenchmarks downstream c-binding.csv (peptide sequence + affinity label)."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if PPB_IBM_C_BINDING_CSV.exists() and not force:
        return PPB_IBM_C_BINDING_CSV

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        r = client.get(URL_IBM_PPB_C_BINDING)
        r.raise_for_status()
        PPB_IBM_C_BINDING_CSV.write_bytes(r.content)
    return PPB_IBM_C_BINDING_CSV


def ensure_toxipep_train_csv(force: bool = False) -> Path:
    """Download ToxiPep 0.9 train FASTA and write sequence,label CSV."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if TOXIPEP_TRAIN_CSV.exists() and not force:
        return TOXIPEP_TRAIN_CSV

    text = _fetch_text(URL_TOXIPEP_TRAIN_09)
    rows = toxipep_fasta_to_rows(text)
    with TOXIPEP_TRAIN_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(rows)

    return TOXIPEP_TRAIN_CSV


def ensure_public_benchmark_csvs(
    *, cpp_source: str = "full", force_refresh: bool = False
) -> tuple[Path, Path]:
    """Return (cpp_combined_csv, toxipep_train_csv)."""
    cpp = ensure_cpp_benchmark_csv(source=cpp_source, force_refresh=force_refresh)
    tox = ensure_toxipep_train_csv(force=force_refresh)
    return cpp, tox


def ensure_pepmsnd_stability_csv(*, force_refresh: bool = False) -> Path:
    """
    Build sequence,label CSV from PepMSND Dataset.xlsx.

    label=1 if T1/2 (hours) is **strictly below** the dataset median (short half-life proxy);
    label=0 otherwise. Requires optional dependency openpyxl (requirements-benchmarks.txt).
    """
    try:
        import openpyxl
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "PepMSND benchmark needs openpyxl. Install: pip install -r requirements-benchmarks.txt"
        ) from e

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if PEPMSND_MEDIAN_T12_CSV.exists() and not force_refresh:
        return PEPMSND_MEDIAN_T12_CSV

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        r = client.get(URL_PEPMSND_XLSX)
        r.raise_for_status()
        raw = r.content

    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        wb = openpyxl.load_workbook(tmp_path, read_only=True, data_only=True)
        ws = wb.active
        header: tuple | None = None
        pairs: list[tuple[str, float]] = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                header = row
                continue
            if not header:
                break
            rowd = dict(zip(header, row or ()))
            seq = rowd.get("Sequence")
            t_raw = rowd.get("T1/2(hour)")
            if not seq or not isinstance(seq, str):
                continue
            seq = seq.strip()
            if not seq:
                continue
            try:
                t12 = float(t_raw)
            except (TypeError, ValueError):
                continue
            pairs.append((seq, t12))
        wb.close()
    finally:
        tmp_path.unlink(missing_ok=True)

    if len(pairs) < 8:
        raise RuntimeError("PepMSND xlsx: too few rows with Sequence and T1/2(hour).")

    med = statistics.median(t for _, t in pairs)
    out_rows: list[dict[str, str]] = []
    for seq, t12 in pairs:
        lab = "1" if t12 < med else "0"
        out_rows.append({"sequence": seq, "label": lab})

    with PEPMSND_MEDIAN_T12_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(out_rows)

    return PEPMSND_MEDIAN_T12_CSV


def _fetch_bytes(url: str, *, timeout: float = 300.0) -> bytes:
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.content


def _sequence_fully_canonical(seq: str) -> str | None:
    s = "".join(c for c in (seq or "").upper() if c.isalpha())
    if len(s) < 3:
        return None
    if any(c not in AA_SET for c in s):
        return None
    return s


def _load_plm4cpps_neg_sequences(plm4_csv: Path, *, seed: int, max_pool: int = 25_000) -> list[str]:
    rows: list[str] = []
    with plm4_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("label") != "0":
                continue
            s = _sequence_fully_canonical(row.get("sequence", ""))
            if s:
                rows.append(s)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_pool]


def ensure_cppsite3_natural_vs_plm4neg_csv(
    *,
    plm4_combined_csv: Path,
    force_refresh: bool = False,
    seed: int = 42,
    max_per_class: int = 4500,
) -> Path:
    """
    CPPsite3 natural CPP CSV (IIITD) vs pLM4CPPs non-CPP negatives — balanced proxy benchmark.
    Positives: 20-AA-only rows from Natural_CPP3_download.csv.
    """
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if CPPSITE3_VS_PLM4NEG_CSV.exists() and not force_refresh:
        return CPPSITE3_VS_PLM4NEG_CSV

    raw = _fetch_bytes(URL_CPPSITE3_NATURAL_CSV)
    text = raw.decode("utf-8", errors="replace")
    pos_seqs: list[str] = []
    for row in csv.DictReader(io.StringIO(text)):
        s = _sequence_fully_canonical(row.get("pepseq") or row.get("sequence") or "")
        if s:
            pos_seqs.append(s)
    rng = random.Random(seed)
    rng.shuffle(pos_seqs)
    pos_seqs = pos_seqs[:max_per_class]

    negs = _load_plm4cpps_neg_sequences(plm4_combined_csv, seed=seed + 1)
    if len(negs) < 50:
        raise RuntimeError("Too few pLM4CPPs negatives for CPPsite3 proxy merge.")
    n = min(len(pos_seqs), len(negs), max_per_class)
    pos_seqs = pos_seqs[:n]
    negs = negs[:n]

    merged: list[dict[str, str]] = [{"sequence": s, "label": "1"} for s in pos_seqs]
    merged.extend({"sequence": s, "label": "0"} for s in negs)
    rng.shuffle(merged)
    with CPPSITE3_VS_PLM4NEG_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(merged)

    return CPPSITE3_VS_PLM4NEG_CSV


def ensure_cppsite3_non_natural_vs_plm4neg_csv(
    *,
    plm4_combined_csv: Path,
    force_refresh: bool = False,
    seed: int = 42,
    max_per_class: int = 4500,
) -> Path:
    """
    CPPsite3 non-natural CPP CSV (IIITD) vs pLM4CPPs non-CPP negatives — balanced proxy.
    Positives: 20-AA-only rows from Non_Natural_CPP3_download.csv (many rows use X/Z/B/U/etc. and are skipped).
    """
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if CPPSITE3_NONNAT_VS_PLM4NEG_CSV.exists() and not force_refresh:
        return CPPSITE3_NONNAT_VS_PLM4NEG_CSV

    raw = _fetch_bytes(URL_CPPSITE3_NON_NATURAL_CSV)
    text = raw.decode("utf-8", errors="replace")
    pos_seqs: list[str] = []
    for row in csv.DictReader(io.StringIO(text)):
        s = _sequence_fully_canonical(row.get("pepseq") or row.get("sequence") or "")
        if s:
            pos_seqs.append(s)
    rng = random.Random(seed)
    rng.shuffle(pos_seqs)
    pos_seqs = pos_seqs[:max_per_class]

    negs = _load_plm4cpps_neg_sequences(plm4_combined_csv, seed=seed + 11)
    if len(negs) < 50:
        raise RuntimeError("Too few pLM4CPPs negatives for CPPsite3 non-natural proxy merge.")
    if len(pos_seqs) < 80:
        raise RuntimeError(
            f"Too few 20-AA CPPsite3 non-natural positives ({len(pos_seqs)}); "
            "most non-natural entries use noncanonical symbols."
        )
    n = min(len(pos_seqs), len(negs), max_per_class)
    pos_seqs = pos_seqs[:n]
    negs = negs[:n]

    merged: list[dict[str, str]] = [{"sequence": s, "label": "1"} for s in pos_seqs]
    merged.extend({"sequence": s, "label": "0"} for s in negs)
    rng.shuffle(merged)
    with CPPSITE3_NONNAT_VS_PLM4NEG_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(merged)

    return CPPSITE3_NONNAT_VS_PLM4NEG_CSV


def ensure_peppcbench_peptides_csv(*, force_refresh: bool = False, rcsb_delay_s: float = 0.06) -> Path:
    """PepPCBench job_list + RCSB FASTA → canonical peptide sequences (one row per job)."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if PEPPCBENCH_PEPTIDES_CSV.exists() and not force_refresh:
        return PEPPCBENCH_PEPTIDES_CSV

    jl = _fetch_text(URL_PEPPCBENCH_JOB_LIST, timeout=90.0)
    rows = list(csv.DictReader(io.StringIO(jl)))
    out: list[dict[str, str]] = []
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for i, row in enumerate(rows):
            pid = (row.get("pdb_id") or "").strip().upper()
            ch = (row.get("peptide_chains") or "").strip()
            job = (row.get("job_name") or "").strip()
            if not pid or not ch:
                continue
            url = f"https://www.rcsb.org/fasta/entry/{pid}"
            r = client.get(url)
            r.raise_for_status()
            seq = extract_peptide_sequence_for_chain(r.text, ch, max_len=55)
            canon = _sequence_fully_canonical(seq or "")
            if canon:
                out.append({"job_name": job, "pdb_id": pid, "peptide_chain": ch, "sequence": canon})
            if rcsb_delay_s > 0:
                time.sleep(rcsb_delay_s)
            if i and i % 60 == 0:
                time.sleep(0.15)

    if len(out) < 80:
        raise RuntimeError(f"PepPCBench: too few canonical peptide rows ({len(out)}).")

    with PEPPCBENCH_PEPTIDES_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["job_name", "pdb_id", "peptide_chain", "sequence"])
        w.writeheader()
        w.writerows(out)

    return PEPPCBENCH_PEPTIDES_CSV


def ensure_peppcbench_vs_plm4neg_csv(
    *,
    plm4_combined_csv: Path,
    force_refresh: bool = False,
    seed: int = 42,
) -> Path:
    """PepPCBench peptides (label=1) vs pLM4CPPs non-CPP negatives — sequence-only proxy."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if PEPPCBENCH_VS_PLM4NEG_CSV.exists() and not force_refresh:
        return PEPPCBENCH_VS_PLM4NEG_CSV

    pep_path = ensure_peppcbench_peptides_csv(force_refresh=force_refresh)
    pos: list[str] = []
    with pep_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = _sequence_fully_canonical(row.get("sequence", ""))
            if s:
                pos.append(s)
    negs = _load_plm4cpps_neg_sequences(plm4_combined_csv, seed=seed + 3)
    n = min(len(pos), len(negs))
    if n < 40:
        raise RuntimeError("PepPCBench proxy: insufficient positive/negative rows.")

    rng = random.Random(seed)
    rng.shuffle(pos)
    pos = pos[:n]
    negs = negs[:n]
    merged = [{"sequence": s, "label": "1"} for s in pos] + [{"sequence": s, "label": "0"} for s in negs]
    rng.shuffle(merged)
    with PEPPCBENCH_VS_PLM4NEG_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "label"])
        w.writeheader()
        w.writerows(merged)
    return PEPPCBENCH_VS_PLM4NEG_CSV


def ensure_ppb_ibm_classification_csvs(*, force_refresh: bool = False) -> dict[str, Path]:
    """IBM cyclic (c-) downstream classification CSVs (Apache-2.0)."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    mapping: list[tuple[str, str, Path]] = [
        ("c_cpp", URL_IBM_PPB_C_CPP, PPB_IBM_C_CPP_CSV),
        ("c_antibacterial", URL_IBM_PPB_C_ANTIBACTERIAL, PPB_IBM_C_ANTIBACTERIAL_CSV),
        ("c_antiviral", URL_IBM_PPB_C_ANTIVIRAL, PPB_IBM_C_ANTIVIRAL_CSV),
    ]
    out: dict[str, Path] = {}
    with httpx.Client(timeout=300.0, follow_redirects=True) as client:
        for key, url, dest in mapping:
            if dest.exists() and not force_refresh:
                out[key] = dest
                continue
            r = client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
            out[key] = dest
    return out
