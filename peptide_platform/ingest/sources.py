from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    description: str
    homepage: str


SOURCES: dict[str, SourceSpec] = {
    "cppsite3": SourceSpec(
        source_id="cppsite3",
        description="CPPsite3 natural + non-natural CPP tables (IIITD)",
        homepage="https://webs.iiitd.edu.in/raghava/cppsite3/",
    ),
    "ibm_pgb": SourceSpec(
        source_id="ibm_pgb",
        description="IBM PeptideGeneralizationBenchmarks downstream CSVs",
        homepage="https://github.com/IBM/PeptideGeneralizationBenchmarks",
    ),
    "tdc": SourceSpec(
        source_id="tdc",
        description="Therapeutics Data Commons (PyTDC datasets)",
        homepage="https://tdcommons.ai/",
    ),
    "satpdb": SourceSpec(
        source_id="satpdb",
        description="SATPdb therapeutic peptides",
        homepage="http://crdd.osdd.net/raghava/satpdb/",
    ),
    "iedb": SourceSpec(
        source_id="iedb",
        description="IEDB epitopes / immune assay records",
        homepage="https://www.iedb.org/",
    ),
    "apd": SourceSpec(
        source_id="apd",
        description="Antimicrobial Peptide Database (APD)",
        homepage="https://aps.unmc.edu/",
    ),
    "dbaasp": SourceSpec(
        source_id="dbaasp",
        description="DBAASP antimicrobial peptides",
        homepage="https://dbaasp.org/",
    ),
}

