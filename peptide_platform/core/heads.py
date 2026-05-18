from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer


@dataclass
class HeadModel:
    name: str
    label_encoder: LabelEncoder
    clf: LogisticRegression

    def predict_proba(self, X: np.ndarray) -> dict[str, float]:
        probs = self.clf.predict_proba(X)[0]
        labels = self.label_encoder.inverse_transform(np.arange(len(probs)))
        return {str(lbl): float(p) for lbl, p in sorted(zip(labels, probs), key=lambda t: -t[1])}


@dataclass
class ConstantHeadModel:
    name: str
    label: str

    def predict_proba(self, X: np.ndarray) -> dict[str, float]:
        return {self.label: 1.0}


@dataclass
class MultiHeadBundle:
    dim: int
    peptide_class: HeadModel | ConstantHeadModel
    target_family: HeadModel | ConstantHeadModel
    mechanism_class: HeadModel | ConstantHeadModel
    serum_stability_risk: HeadModel | ConstantHeadModel
    cell_entry_likelihood: HeadModel | ConstantHeadModel
    immunogenicity_warning: HeadModel | ConstantHeadModel
    target_multilabel: "MultiLabelTargetModel | None" = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "MultiHeadBundle":
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, MultiHeadBundle):
            raise TypeError(f"Unexpected model object in {path}")
        return obj


def _fit_head(name: str, X: np.ndarray, y: list[str]) -> HeadModel:
    uniq = sorted(set(y))
    if len(uniq) < 2:
        return ConstantHeadModel(name=name, label=uniq[0] if uniq else "unknown")  # type: ignore[return-value]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Small-data friendly baseline. Calibrated-ish probabilities via multinomial logistic regression.
    clf = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
    )
    clf.fit(X, y_enc)
    return HeadModel(name=name, label_encoder=le, clf=clf)


@dataclass
class MultiLabelTargetModel:
    name: str
    mlb: MultiLabelBinarizer
    clf: OneVsRestClassifier

    def predict_proba(self, X: np.ndarray) -> dict[str, float]:
        # OneVsRest predict_proba gives shape (n_samples, n_classes)
        probs = self.clf.predict_proba(X)[0]
        labels = list(self.mlb.classes_)
        return {str(lbl): float(p) for lbl, p in sorted(zip(labels, probs), key=lambda t: -t[1])}


def fit_multilabel_targets(name: str, X: np.ndarray, y_targets: list[list[str]]) -> MultiLabelTargetModel | None:
    # If there are no positive labels anywhere, skip fitting the multilabel head.
    any_labels = False
    cleaned: list[list[str]] = []
    for labs in y_targets:
        xs = [str(t).strip() for t in (labs or []) if str(t).strip()]
        if xs:
            any_labels = True
        cleaned.append(xs)
    if not any_labels:
        return None

    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(cleaned)
    if Y.shape[1] < 1:
        return None
    base = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf = OneVsRestClassifier(base)
    clf.fit(X, Y)
    return MultiLabelTargetModel(name=name, mlb=mlb, clf=clf)


def train_multitask_heads(
    X: np.ndarray,
    peptide_class: list[str],
    target_family: list[str],
    mechanism_class: list[str],
    serum_stability_risk: list[str],
    cell_entry_likelihood: list[str],
    immunogenicity_warning: list[str],
    targets: list[list[str]] | None,
    dim: int,
) -> MultiHeadBundle:
    bundle = MultiHeadBundle(
        dim=dim,
        peptide_class=_fit_head("peptide_class", X, peptide_class),
        target_family=_fit_head("target_family", X, target_family),
        mechanism_class=_fit_head("mechanism_class", X, mechanism_class),
        serum_stability_risk=_fit_head("serum_stability_risk", X, serum_stability_risk),
        cell_entry_likelihood=_fit_head("cell_entry_likelihood", X, cell_entry_likelihood),
        immunogenicity_warning=_fit_head("immunogenicity_warning", X, immunogenicity_warning),
    )
    if targets is not None:
        bundle.target_multilabel = fit_multilabel_targets("targets", X, targets)
    return bundle

