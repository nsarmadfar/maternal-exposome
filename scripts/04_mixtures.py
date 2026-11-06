#!/usr/bin/env python
"""Mixture models: quantile g-computation per chemical class.

Chemicals of one class often come from the same source (PFAS from food
packaging and drinking water, PCBs from fatty fish), so they are correlated
and single-chemical tests cannot tell which one matters. Quantile
g-computation puts the whole class in one model and asks what happens to
risk if all of them go up by one quartile together. The weights show which
chemicals carry that effect.

Usage: python scripts/04_mixtures.py <settings.yaml> <data_dir> <out_dir>
"""
import importlib.util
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
from stats import conditional_logit, qgcomp

# reuse the covariate coding of the association step
spec = importlib.util.spec_from_file_location("assoc", Path(__file__).resolve().parent / "03_association.py")
assoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assoc)

NOT_A_MIXTURE = {"endogenous", "drug"}


def main(settings_path, data_dir, out_dir):
    settings = yaml.safe_load(open(settings_path))
    out = Path(out_dir)
    samples = pd.read_csv(Path(data_dir) / "samples.tsv", sep="\t")
    samples = samples[samples["sample_type"] == "study"].set_index("sample_id")
    matrix = pd.read_csv(out / "preprocessed.tsv.gz", sep="\t", index_col="sample_id")
    samples = samples.loc[matrix.index]
    found = pd.read_csv(out / "chemicals_found.tsv", sep="\t")

    y = samples["case"].to_numpy(dtype=float)
    groups = samples["set_id"].to_numpy()
    covs = assoc.covariate_matrix(samples, settings["covariates"])
    fit = lambda X: conditional_logit(y, X, groups)

    mixtures = {cls: block for cls, block in found.groupby("class")
                if cls not in NOT_A_MIXTURE and len(block) >= 2}
    exogenous = found[~found["class"].isin(NOT_A_MIXTURE)]
    mixtures["all exogenous chemicals"] = exogenous

    rows, weights = [], []
    for name, block in mixtures.items():
        x = matrix[block["feature_id"]].to_numpy()
        psi, se, b, w = qgcomp(fit, x, covs, settings["quantiles"])
        p = 2 * norm.sf(abs(psi / se))
        rows.append({"mixture": name, "chemicals": len(block), "psi": psi, "se": se,
                     "or_per_quartile": np.exp(psi), "ci_low": np.exp(psi - 1.96 * se),
                     "ci_high": np.exp(psi + 1.96 * se), "p": p})
        for label, coef, weight in zip(block["label"], b, w):
            weights.append({"mixture": name, "chemical": label, "coefficient": coef, "weight": weight,
                            "direction": "positive" if coef >= 0 else "negative"})
    res = pd.DataFrame(rows).sort_values("p")
    weights = pd.DataFrame(weights)
    res.to_csv(out / "mixtures.tsv", sep="\t", index=False, float_format="%.4g")
    weights.to_csv(out / "mixture_weights.tsv", sep="\t", index=False, float_format="%.4g")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # Forest plot of the mixture effects.
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(res) + 1.2))
    order = res.sort_values("or_per_quartile")
    ypos = np.arange(len(order))
    ax.errorbar(order["or_per_quartile"], ypos,
                xerr=[order["or_per_quartile"] - order["ci_low"], order["ci_high"] - order["or_per_quartile"]],
                fmt="o", color="#c2410c", ecolor="#444", capsize=2, ms=4)
    ax.axvline(1, color="#444", lw=0.6, ls="--")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{m} ({n})" for m, n in zip(order["mixture"], order["chemicals"])])
    ax.set_xscale("log")
    ax.set_xlabel("odds ratio for one quartile more of every chemical in the mixture (95% CI)")
    fig.tight_layout()
    fig.savefig(out / "mixtures.png", dpi=150)
    plt.close(fig)

    # Weights within the strongest class mixture.
    top = res[res["mixture"] != "all exogenous chemicals"].iloc[0]["mixture"]
    w = weights[weights["mixture"] == top].sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(5, 0.3 * len(w) + 1.2))
    colours = np.where(w["coefficient"] >= 0, "#c2410c", "#2b6cb0")
    ax.barh(w["chemical"], w["coefficient"], color=colours)
    ax.axvline(0, color="#444", lw=0.6)
    ax.set_xlabel("log OR per quartile, all chemicals in one model")
    ax.set_title(f"{top}: which chemicals carry the mixture effect", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out / "mixture_weights.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:4])
