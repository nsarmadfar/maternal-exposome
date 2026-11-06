#!/usr/bin/env python
"""Exposome-wide association scan: every feature against case status.

Each feature (log2 intensity, scaled to SD 1) goes into a conditional
logistic regression with the matched sets as strata, adjusted for the
covariates in settings.yaml. I also run it without covariates ("crude"),
because the difference between the two shows which signals depend on the
adjustment. Multiple testing is handled with the Benjamini-Hochberg FDR
over all features.

Usage: python scripts/03_association.py <settings.yaml> <data_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import bh_fdr, conditional_logit

PLATFORM_COLOUR = {"LC+": "#2b6cb0", "LC-": "#2f855a", "GC": "#b7791f"}


def covariate_matrix(samples, names):
    cols = []
    for name in names:
        x = samples[name]
        if not pd.api.types.is_numeric_dtype(x):
            levels = sorted(x.unique())[1:]           # first level is the reference
            cols += [(x == level).astype(float).to_numpy() for level in levels]
        else:
            cols.append(((x - x.mean()) / x.std()).to_numpy())
    return np.column_stack(cols)


def main(settings_path, data_dir, out_dir):
    settings = yaml.safe_load(open(settings_path))
    out = Path(out_dir)
    samples = pd.read_csv(Path(data_dir) / "samples.tsv", sep="\t")
    samples = samples[samples["sample_type"] == "study"].set_index("sample_id")
    matrix = pd.read_csv(out / "preprocessed.tsv.gz", sep="\t", index_col="sample_id")
    samples = samples.loc[matrix.index]
    annotation = pd.read_csv(out / "annotation.tsv", sep="\t")

    y = samples["case"].to_numpy(dtype=float)
    groups = samples["set_id"].to_numpy()
    covs = covariate_matrix(samples, settings["covariates"])
    z = ((matrix - matrix.mean()) / matrix.std()).to_numpy()

    rows = []
    for j, fid in enumerate(matrix.columns):
        x = z[:, [j]]
        b_adj, v_adj = conditional_logit(y, np.column_stack([x, covs]), groups)
        b_crude, v_crude = conditional_logit(y, x, groups)
        rows.append((fid, b_adj[0], np.sqrt(v_adj[0, 0]), b_crude[0], np.sqrt(v_crude[0, 0])))
    res = pd.DataFrame(rows, columns=["feature_id", "beta", "se", "beta_crude", "se_crude"])
    for suffix in ["", "_crude"]:
        zstat = res["beta" + suffix] / res["se" + suffix]
        res["p" + suffix] = 2 * norm.sf(np.abs(zstat))
        res["q" + suffix] = bh_fdr(res["p" + suffix])
        res["or" + suffix] = np.exp(res["beta" + suffix])
    res = annotation.merge(res, on="feature_id").sort_values("p")
    res.to_csv(out / "association.tsv", sep="\t", index=False, float_format="%.4g")

    hits = res[res["q"] < settings["fdr"]]
    print(f"{len(res)} features tested, {len(hits)} with q < {settings['fdr']} "
          f"(crude model: {(res['q_crude'] < settings['fdr']).sum()})")
    show = ["feature_id", "platform", "mz", "rt", "annotation", "ion", "or", "q", "or_crude", "q_crude"]
    print(hits[show].head(25).to_string(index=False))

    # Figure: -log10 p over m/z, one panel per platform, with the FDR line.
    threshold = hits["p"].max() if len(hits) else None
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (platform, colour) in zip(axes, PLATFORM_COLOUR.items()):
        d = res[res["platform"] == platform]
        ax.scatter(d["mz"], -np.log10(d["p"]), s=6, c=colour, alpha=0.6)
        if threshold is not None:
            ax.axhline(-np.log10(threshold), color="#444", ls="--", lw=0.8)
        top = d[d["q"] < settings["fdr"]].drop_duplicates("group").head(8)
        for _, r in top.iterrows():
            label = r["annotation"] if isinstance(r["annotation"], str) else f"m/z {r['mz']:.4f}"
            ax.annotate(label.split(" ; ")[0], (r["mz"], -np.log10(r["p"])), fontsize=7,
                        xytext=(3, 2), textcoords="offset points")
        ax.set_title(platform, fontsize=10)
        ax.set_xlabel("m/z")
    axes[0].set_ylabel("-log10 p (adjusted model)")
    fig.tight_layout()
    fig.savefig(out / "association_by_mz.png", dpi=150)
    plt.close(fig)

    # Figure: crude against adjusted effect, to see what the adjustment changes.
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.scatter(res["beta_crude"], res["beta"], s=5, c="#9aa5b1")
    sig = res["q"] < settings["fdr"]
    sig_crude_only = (res["q_crude"] < settings["fdr"]) & ~sig
    ax.scatter(res.loc[sig, "beta_crude"], res.loc[sig, "beta"], s=12, c="#c2410c", label="q < 0.05 adjusted")
    ax.scatter(res.loc[sig_crude_only, "beta_crude"], res.loc[sig_crude_only, "beta"], s=14, c="#2b6cb0",
               label="q < 0.05 crude only")
    for _, r in res[sig_crude_only].iterrows():
        if isinstance(r["annotation"], str):
            ax.annotate(r["annotation"], (r["beta_crude"], r["beta"]), fontsize=7, xytext=(3, -8),
                        textcoords="offset points")
    lim = np.nanmax(np.abs(res[["beta", "beta_crude"]].to_numpy())) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="#444", lw=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("log OR per SD, crude")
    ax.set_ylabel("log OR per SD, adjusted")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "crude_vs_adjusted.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:4])
