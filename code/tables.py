"""Recalculate the manuscript and supplementary metrics from specimen-level predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "tables"


def metrics(frame, prediction, reference="observed_kN"):
    y = frame[reference].to_numpy(dtype=float)
    p = frame[prediction].to_numpy(dtype=float)
    if not (len(y) and np.all(np.isfinite(y)) and np.all(y > 0) and np.all(np.isfinite(p))):
        raise ValueError("Positive reference values and finite predictions are required")
    error = p - y
    total = np.sum((y - y.mean()) ** 2)
    return dict(n=len(y), r2=1 - np.sum(error ** 2) / total if total else np.nan,
                rmse_kN=np.sqrt(np.mean(error ** 2)), mae_kN=np.mean(np.abs(error)),
                mapd_pct=100 * np.mean(np.abs(error / y)))


def grouped(frame, columns, prediction, reference="observed_kN"):
    rows = []
    for keys, part in frame.groupby(columns, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(columns, keys)), **metrics(part, prediction, reference)})
    return pd.DataFrame(rows)


def save(name, frame):
    frame.to_csv(OUT / (name + ".csv"), index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(DATA / "evaluation_pairs.csv")
    design = pd.read_csv(DATA / "validation_geometry.csv")
    beyond = pairs[pairs.cohort.eq("FE validation") & pairs.id.isin(design.loc[design.beyond_training_size, "id"])].copy()
    beyond["cohort"] = "Beyond training size"

    primary = []
    for model in ("baseline", "full"):
        table = grouped(pairs, ["cohort", "route"], model + "_kN")
        table["model"] = model
        primary.append(table)
    save("Table7_primary", pd.concat(primary, ignore_index=True))
    save("Table7_size", grouped(beyond, ["cohort", "route"], "full_kN"))
    save("TableS4_baseline", primary[0])

    measured = pairs[pairs.cohort.eq("Measured OOF")].copy()
    measured["reference"] = "Study-reported shear"
    face = pd.read_csv(DATA / "column_face_peaks.csv").rename(columns={"record": "id",
        "face_target_kN": "observed_kN", "prediction_kN": "full_kN"})
    face = face.merge(measured[["id","route","study","fold"]], on=["id","route"], validate="one_to_one")
    face["reference"] = "Reconstructed column-face peaks"
    both = pd.concat([measured, face], ignore_index=True)
    studies = grouped(both, ["reference","study","fold","route"], "full_kN")
    save("TableS1_studies", studies)
    save("TableS1_pooled", grouped(both, ["reference","route"], "full_kN"))
    save("TableS1_study_weighted", studies.groupby(["reference","route"], as_index=False).mapd_pct.mean())

    candidates = pd.read_csv(DATA / "candidate_predictions.csv").merge(
        pairs[["id","route","cohort","observed_kN"]], on=["id","route","cohort"], validate="many_to_one")
    if len(candidates) != 2 * len(pairs):
        raise ValueError("Missing candidate predictions")
    save("TableS2", grouped(candidates, ["candidate","cohort","route"], "prediction_kN"))
    scale = pairs[pairs.cohort.str.startswith("Engineering scale")].copy()
    complete_ids = pd.read_csv(DATA / "engineering_scale_histories.csv").query("complete_6pct").case
    complete = scale[scale.id.isin(complete_ids)].copy()
    scale["histories"] = "All eligible histories"
    complete["histories"] = "Complete 6% histories"
    save("TableS3", grouped(pd.concat([scale, complete]), ["cohort","histories","route"], "full_kN"))


if __name__ == "__main__":
    main()
