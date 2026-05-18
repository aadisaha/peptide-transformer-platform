from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, Float
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


# Row-level supervision for training weighting and reporting (ingest sets these).
# — curated_manual: hand-curated seed or publication-pinned labels
# — database_annotation: exported from a curated DB (e.g. GtoPdb interactions)
# — weak_metadata: inferred from loose metadata only
# — oracle_computational: external predictors (future ingests)
# — synthetic_augmented: in-silico variants of real peptides (future)
# — unknown: legacy / not classified
DEFAULT_SUPERVISION_TIER = "unknown"


class Peptide(Base):
    __tablename__ = "peptides"

    peptide_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    # Canonical one-letter sequence where available (backwards compatibility).
    sequence: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    # Optional HELM / monomer-aware representation (MVP: may be empty).
    helm: Mapped[str] = mapped_column(Text, nullable=False, default="")
    modifications: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    peptide_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_family: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    mechanism_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # Optional specific targets (e.g. ["GLP1R","GIPR","GCGR"]).
    targets: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    serum_stability_risk: Mapped[str] = mapped_column(String(16), nullable=False)
    cell_entry_likelihood: Mapped[str] = mapped_column(String(16), nullable=False)
    immunogenicity_warning: Mapped[str] = mapped_column(String(16), nullable=False)

    reference: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=datetime.utcnow, nullable=False)

    # --- provenance & evaluation hygiene (v6-data-foundation) ---
    # List of dicts, e.g. [{"source": "gtopdb", "ligand_id": "1234", "table": "peptides.csv"}].
    provenance: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    supervision_tier: Mapped[str] = mapped_column(
        String(32), nullable=False, default=DEFAULT_SUPERVISION_TIER, index=True
    )
    # Optional sequence-similarity cluster id for grouped splits (empty until a clustering job runs).
    sequence_cluster_id: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    # Future: down-weight weak rows in training (1.0 = full weight).
    sample_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)


class PeptideTargetPair(Base):
    """
    Peptide–target association with explicit source (binding / activity rows).
    Denormalized from Peptide.targets for richer future fields (assay, affinity).
    """

    __tablename__ = "peptide_target_pairs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    peptide_id: Mapped[str] = mapped_column(String(32), ForeignKey("peptides.peptide_id"), index=True)
    target_symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    relation_type: Mapped[str] = mapped_column(String(32), nullable=False, default="reported_target")
    evidence: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    provenance: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    supervision_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="database_annotation")


class PeptideNumericLabel(Base):
    """
    Continuous or scalar labels attached to a peptide (e.g. binding affinity, toxicity score).
    Stored separately from the coarse categorical heads.
    """

    __tablename__ = "peptide_numeric_labels"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    peptide_id: Mapped[str] = mapped_column(String(32), ForeignKey("peptides.peptide_id"), index=True)
    label_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    provenance: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    supervision_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="database_annotation")


class Target(Base):
    """
    Normalized target entity (minimal fields).

    For now this supports gene-symbol and UniProt-based identity. Protein sequence can be
    added later once ingested/normalized.
    """

    __tablename__ = "targets"

    # Prefer stable external ids (e.g. UniProt accessions). Fall back to gene symbol when needed.
    target_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    gene_symbol: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    uniprot_id: Mapped[str] = mapped_column(String(32), nullable=False, default="", index=True)
    organism: Mapped[str] = mapped_column(String(64), nullable=False, default="human", index=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    provenance: Mapped[list] = mapped_column(JSON, default=list, nullable=False)


class PeptideTargetMeasurement(Base):
    """
    Quantitative peptide–target measurements for regression (affinity/activity).
    """

    __tablename__ = "peptide_target_measurements"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    peptide_id: Mapped[str] = mapped_column(String(32), ForeignKey("peptides.peptide_id"), index=True)
    target_id: Mapped[str] = mapped_column(String(32), ForeignKey("targets.target_id"), index=True)

    # e.g. KD, KI, IC50, EC50 (case-insensitive string)
    measurement_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    # numeric value as provided
    value: Mapped[float] = mapped_column(Float, nullable=False)
    # e.g. nM, uM, M
    unit: Mapped[str] = mapped_column(String(16), nullable=False, default="nM")
    # optional relationship qualifier: =, <, >, ~
    relation: Mapped[str] = mapped_column(String(8), nullable=False, default="=")

    # optional assay metadata
    assay_id: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    evidence: Mapped[str] = mapped_column(Text, nullable=False, default="")
    provenance: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    supervision_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="database_annotation")
