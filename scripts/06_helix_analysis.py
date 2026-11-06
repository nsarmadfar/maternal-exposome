#!/usr/bin/env python
"""Chemicals measured in pregnancy and birth weight in the HELIX data.

The same two steps as for the simulated study, on real-world-like data:

1. one chemical at a time (an "ExWAS"): linear regression of birth weight on
   each chemical, adjusted for cohort, sex, gestational age, maternal age,
   BMI, parity, education, country of birth and smoking (cotinine),
   with FDR over all chemicals. I also fit it without covariates, because
   in a study pooled from six countries the cohort itself is the biggest
   confounder.
2. mixtures: quantile g-computation per chemical family.

The chemicals were measured in maternal blood or urine and are log2
transformed in the data, so a coefficient is grams of birth weight per
doubling of the concentration.

Usage: python scripts/06_helix_analysis.py <settings.yaml> <data_dir> <out_dir>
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
from stats import bh_fdr, linear_model, qgcomp

OUTCOME = "e3_bw"
NUMERIC = ["e3_gac_None", "h_age_None", "h_mbmi_None"]
CATEGORICAL = ["h_cohort", "e3_sex_None", "h_parity_None", "h_edumc_None", "h_native_None",
               "hs_cotinine_mcat_None"]
# Sums of other variables, or not on a log scale; left out of the scan.
SKIP = {"hs_sumPCBs5_madj_Log2", "hs_sumDEHP_madj_Log2", "hs_tl_mdich_None",
        "hs_cotinine_mcat_None", "e3_asmokcigd_p_None"}
SHORT = {"Per- and polyfluoroalkyl substances (PFAS)": "PFAS",
         "Polybrominated diphenyl ethers (PBDE)": "PBDE",
         "Organophosphate pesticides": "OP pesticides"}
COLOURS = ["#c2410c", "#2b6cb0", "#2f855a", "#b7791f", "#6b46c1", "#b83280", "#319795"]


def design(covariates, exposome):
    cols = [((covariates[c] - covariates[c].mean()) / covariates[c].std()).to_numpy() for c in NUMERIC]
    for c in CATEGORICAL:
        source = exposome if c in exposome.columns else covariates
        levels = sorted(source[c].astype(str).unique())
        cols += [(source[c].astype(str) == level).astype(float).to_numpy() for level in levels[1:]]
    return np.column_stack(cols)


def main(settings_path, data_dir, out_dir):
    settings = yaml.safe_load(open(settings_path))
    data, out = Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    expo = pd.read_csv(data / "exposome.tsv", sep="\t").set_index("ID")
    covs = pd.read_csv(data / "covariates.tsv", sep="\t").set_index("ID").loc[expo.index]
    pheno = pd.read_csv(data / "phenotype.tsv", sep="\t").set_index("ID").loc[expo.index]
    book = pd.read_csv(data / "codebook.tsv", sep="\t", index_col=0)

    chems = book[(book["period"] == "Pregnancy") & (book["domain"] == "Chemicals")
                 & ~book.index.isin(SKIP)].copy()
    chems["family"] = chems["family"].replace(SHORT)
    y = pheno[OUTCOME].to_numpy(dtype=float)
    Z = design(covs, expo)

    rows = []
    for var, info in chems.iterrows():
        x = expo[var].to_numpy(dtype=float)[:, None]
        b, v = linear_model(y, np.column_stack([x, Z]))
        bc, vc = linear_model(y, x)
        rows.append({"variable": var, "chemical": info["labelsshort"], "family": info["family"],
                     "grams_per_doubling": b[0], "se": np.sqrt(v[0, 0]),
                     "grams_crude": bc[0], "se_crude": np.sqrt(vc[0, 0])})
    res = pd.DataFrame(rows)
    for s in ["", "_crude"]:
        col = "grams_per_doubling" if s == "" else "grams_crude"
        res["p" + s] = 2 * norm.sf(np.abs(res[col] / res["se" + s]))
        res["q" + s] = bh_fdr(res["p" + s])
    res["ci_low"] = res["grams_per_doubling"] - 1.96 * res["se"]
    res["ci_high"] = res["grams_per_doubling"] + 1.96 * res["se"]
    res = res.sort_values("p")
    res.to_csv(out / "exwas_birthweight.tsv", sep="\t", index=False, float_format="%.4g")
    print(f"{len(res)} chemicals, {len(y)} mother-child pairs; "
          f"q < {settings['fdr']}: {(res['q'] < settings['fdr']).sum()} adjusted, "
          f"{(res['q_crude'] < settings['fdr']).sum()} crude")
    print(res[["chemical", "family", "grams_per_doubling", "ci_low", "ci_high", "p", "q", "grams_crude", "q_crude"]]
          .head(12).to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # Mixtures per family.
    fit = lambda X: linear_model(y, X)
    families = {f: block.index.tolist() for f, block in chems.groupby("family") if len(block) >= 2}
    families["all chemicals"] = chems.index.tolist()
    mix, weights = [], []
    for name, cols in families.items():
        psi, se, b, w = qgcomp(fit, expo[cols].to_numpy(dtype=float), Z, settings["quantiles"])
        mix.append({"mixture": name, "chemicals": len(cols), "grams_per_quartile": psi, "se": se,
                    "ci_low": psi - 1.96 * se, "ci_high": psi + 1.96 * se, "p": 2 * norm.sf(abs(psi / se))})
        for var, coef, weight in zip(cols, b, w):
            weights.append({"mixture": name, "chemical": chems.loc[var, "labelsshort"], "coefficient": coef,
                            "weight": weight})
    mix = pd.DataFrame(mix).sort_values("p")
    weights = pd.DataFrame(weights)
    mix.to_csv(out / "mixtures_birthweight.tsv", sep="\t", index=False, float_format="%.4g")
    weights.to_csv(out / "mixture_weights_birthweight.tsv", sep="\t", index=False, float_format="%.4g")
    print(mix.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # Figure: every chemical, adjusted effect with 95% CI, grouped by family.
    fam_order = res.groupby("family")["p"].min().sort_values().index
    colour = dict(zip(fam_order, COLOURS * 2))
    plot = res.assign(family=pd.Categorical(res["family"], fam_order)).sort_values(
        ["family", "grams_per_doubling"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(6.5, 0.2 * len(plot) + 1.2))
    ypos = np.arange(len(plot))
    ax.errorbar(plot["grams_per_doubling"], ypos, xerr=1.96 * plot["se"], fmt="none", ecolor="#999", lw=0.8)
    ax.scatter(plot["grams_per_doubling"], ypos, c=[colour[f] for f in plot["family"]], s=16, zorder=3)
    ax.axvline(0, color="#444", lw=0.6, ls="--")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{c}{' *' if q < settings['fdr'] else ''}" for c, q in zip(plot["chemical"], plot["q"])],
                       fontsize=7)
    for f in fam_order:
        ax.scatter([], [], c=colour[f], label=f, s=16)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_xlabel("change in birth weight (g) per doubling, adjusted (* q < 0.05)")
    fig.tight_layout()
    fig.savefig(out / "exwas_birthweight.png", dpi=150)
    plt.close(fig)

    # Figure: mixture effects.
    order = mix.sort_values("grams_per_quartile")
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(order) + 1.2))
    yy = np.arange(len(order))
    ax.errorbar(order["grams_per_quartile"], yy, xerr=1.96 * order["se"], fmt="o", color="#c2410c",
                ecolor="#444", capsize=2, ms=4)
    ax.axvline(0, color="#444", lw=0.6, ls="--")
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{m} ({n})" for m, n in zip(order["mixture"], order["chemicals"])])
    ax.set_xlabel("change in birth weight (g) for one quartile more of every chemical (95% CI)")
    fig.tight_layout()
    fig.savefig(out / "mixtures_birthweight.png", dpi=150)
    plt.close(fig)

    # Figure: correlation between the chemicals, ordered by family.
    ordered = chems.sort_values(["family", "labelsshort"])
    corr = expo[ordered.index].corr(method="spearman").to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ordered)))
    ax.set_yticks(range(len(ordered)))
    ax.set_xticklabels(ordered["labelsshort"], rotation=90, fontsize=6)
    ax.set_yticklabels(ordered["labelsshort"], fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
    fig.tight_layout()
    fig.savefig(out / "chemical_correlations.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:4])
