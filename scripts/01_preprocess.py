#!/usr/bin/env python
"""Quality control: drift correction with pooled QCs, feature filtering and
filling in values below the detection limit.

LC-MS signal is not stable over a long run. The pooled QC sample is the same
mixture every time, so any trend in it over the injection order is the
instrument, not biology. For each feature and each batch I fit a LOWESS curve
through the QC values, take it off every sample in that batch, and put all
batches back on the level of the overall QC median. This is the QC-RLSC idea
of Dunn et al. (2011).

Usage: python scripts/01_preprocess.py <settings.yaml> <data_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from statsmodels.nonparametric.smoothers_lowess import lowess


def qc_cv(log2_values):
    """Relative standard deviation of the QCs, on the linear scale."""
    lin = 2.0 ** log2_values[~np.isnan(log2_values)]
    return np.std(lin, ddof=1) / np.mean(lin) if len(lin) > 2 else np.nan


def correct_feature(values, is_qc, batch, order, frac):
    """Remove the within-batch drift and the between-batch offsets of one feature."""
    corrected = np.full_like(values, np.nan)
    target = np.nanmedian(values[is_qc])
    for b in np.unique(batch):
        in_b = batch == b
        qc = in_b & is_qc & ~np.isnan(values)
        if qc.sum() >= 5:
            fit = lowess(values[qc], order[qc], frac=frac, return_sorted=True)
            trend = np.interp(order[in_b], fit[:, 0], fit[:, 1])
        elif qc.sum() >= 1:
            trend = np.full(in_b.sum(), np.median(values[qc]))
        else:
            continue  # no QC seen in this batch: cannot correct, leave missing
        corrected[in_b] = values[in_b] - trend + target
    return corrected


def main(settings_path, data_dir, out_dir):
    settings = yaml.safe_load(open(settings_path))
    data, out = Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    samples = pd.read_csv(data / "samples.tsv", sep="\t")
    features = pd.read_csv(data / "features.tsv", sep="\t")
    table = pd.read_csv(data / "intensities.tsv.gz", sep="\t", index_col="sample_id")
    table = table.loc[samples["sample_id"], features["feature_id"]]
    log2 = np.log2(table.to_numpy(dtype=float))
    log2[~np.isfinite(log2)] = np.nan

    is_qc = (samples["sample_type"] == "QC").to_numpy()
    batch = samples["batch"].to_numpy()
    order = samples["injection_order"].to_numpy(dtype=float)

    det_study = (~np.isnan(log2[~is_qc])).mean(axis=0)
    det_qc = (~np.isnan(log2[is_qc])).mean(axis=0)

    corrected = np.full_like(log2, np.nan)
    cv_before = np.full(log2.shape[1], np.nan)
    cv_after = np.full(log2.shape[1], np.nan)
    for j in range(log2.shape[1]):
        if det_qc[j] < settings["min_detection_qc"]:
            continue
        cv_before[j] = qc_cv(log2[is_qc, j])
        corrected[:, j] = correct_feature(log2[:, j], is_qc, batch, order, settings["lowess_frac"])
        cv_after[j] = qc_cv(corrected[is_qc, j])

    reason = np.where(det_study < settings["min_detection_study"], "rarely detected",
             np.where(det_qc < settings["min_detection_qc"], "not in QCs",
             np.where(cv_after > settings["max_qc_cv"], "QC CV too high", "")))
    keep = reason == ""

    report = features.copy()
    report["detected_study"] = det_study.round(3)
    report["detected_qc"] = det_qc.round(3)
    report["qc_cv_before"] = cv_before.round(3)
    report["qc_cv_after"] = cv_after.round(3)
    report["kept"] = keep
    report["reason"] = reason
    report.to_csv(out / "feature_qc.tsv", sep="\t", index=False)

    # Study samples only from here on. Values below the detection limit are
    # filled in with half of the lowest value seen for that feature (one
    # log2 unit below it). This is crude; see the README.
    study = corrected[~is_qc][:, keep]
    detected = ~np.isnan(log2[~is_qc][:, keep])
    floor = np.nanmin(study, axis=0) - 1.0
    study = np.where(np.isnan(study), floor[None, :], study)
    ids = samples.loc[~is_qc, "sample_id"].to_numpy()
    cols = features.loc[keep, "feature_id"].to_numpy()
    pd.DataFrame(study.round(4), index=ids, columns=cols).rename_axis("sample_id").to_csv(
        out / "preprocessed.tsv.gz", sep="\t")
    pd.DataFrame(detected.astype(int), index=ids, columns=cols).rename_axis("sample_id").to_csv(
        out / "detected.tsv.gz", sep="\t")

    summary = pd.Series(dtype=object, data={
        "features": len(features),
        "removed: rarely detected": int((reason == "rarely detected").sum()),
        "removed: not in QCs": int((reason == "not in QCs").sum()),
        "removed: QC CV too high": int((reason == "QC CV too high").sum()),
        "kept": int(keep.sum()),
        "median QC CV before": round(float(np.nanmedian(cv_before)), 3),
        "median QC CV after": round(float(np.nanmedian(cv_after)), 3),
    })
    summary.rename_axis("item").rename("value").to_csv(out / "qc_summary.tsv", sep="\t")
    print(summary.to_string())

    # Figure: one feature with clear drift, before and after correction.
    gain = cv_before - cv_after
    j = int(np.nanargmax(np.where(keep, gain, np.nan)))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    for ax, values, title in [(axes[0], log2[:, j], "before"), (axes[1], corrected[:, j], "after drift correction")]:
        ax.scatter(order[~is_qc], values[~is_qc], s=4, c="#9aa5b1", label="study samples")
        ax.scatter(order[is_qc], values[is_qc], s=12, c="#c2410c", label="pooled QC")
        for edge in np.where(np.diff(batch) != 0)[0]:
            ax.axvline(order[edge] + 0.5, color="#444", lw=0.6, ls=":")
        ax.set_ylabel("log2 intensity")
        ax.set_title(f"{features['feature_id'][j]} ({features['platform'][j]}, m/z {features['mz'][j]:.4f}), {title}",
                     fontsize=10, loc="left")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    axes[1].set_xlabel("injection order (dotted lines: batches)")
    fig.tight_layout()
    fig.savefig(out / "drift_correction.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bins = np.linspace(0, 1, 41)
    ax.hist(np.clip(cv_before[~np.isnan(cv_before)], 0, 1), bins=bins, alpha=0.6, label="before", color="#9aa5b1")
    ax.hist(np.clip(cv_after[~np.isnan(cv_after)], 0, 1), bins=bins, alpha=0.7, label="after", color="#c2410c")
    ax.axvline(settings["max_qc_cv"], color="#444", ls="--", lw=0.8)
    ax.set_xlabel("relative SD in pooled QCs")
    ax.set_ylabel("features")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "qc_cv.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:4])
