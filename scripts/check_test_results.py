#!/usr/bin/env python
"""Compare the pipeline's output on the simulated study with what was planted.

Prints one line per check and exits with a non-zero status if any of them
fails, so the test can be used as a gate before trusting a real run.

Usage: python scripts/check_test_results.py <test_data_dir> <results_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PASS, FAIL = "ok  ", "FAIL"
FDR = 0.05


class Checks:
    def __init__(self):
        self.failed = 0

    def __call__(self, condition, description, detail=""):
        print(f"  [{PASS if condition else FAIL}] {description}"
              + (f" -- {detail}" if detail and not condition else ""))
        if not condition:
            self.failed += 1
        return condition


def main(test_dir, results_dir):
    truth = json.loads((Path(test_dir) / "truth.json").read_text())
    res = Path(results_dir)
    qc = pd.read_csv(res / "feature_qc.tsv", sep="\t").set_index("feature_id")
    found = pd.read_csv(res / "chemicals_found.tsv", sep="\t")
    annotation = pd.read_csv(res / "annotation.tsv", sep="\t").set_index("feature_id")
    assoc = pd.read_csv(res / "association.tsv", sep="\t").set_index("feature_id")
    mixtures = pd.read_csv(res / "mixtures.tsv", sep="\t").set_index("mixture")
    weights = pd.read_csv(res / "mixture_weights.tsv", sep="\t")
    summary = pd.read_csv(res / "qc_summary.tsv", sep="\t").set_index("item")["value"]

    feature_of = {}       # true chemical of every simulated chemical feature
    main_ion = {}
    for chem, ions in truth["chemical_features"].items():
        for fid, ion in ions:
            feature_of[fid] = chem
            if " " not in ion and ion in ("[M+H]+", "[M-H]-", "[M]+."):
                main_ion[chem] = fid
    for fid in truth["unknown_hit_features"]:
        feature_of[fid] = "unknown_hit"
    check = Checks()

    print("Quality control")
    before, after = float(summary["median QC CV before"]), float(summary["median QC CV after"])
    check(after < before / 2, f"drift correction at least halves the median QC CV ({before:.3f} -> {after:.3f})")
    flaky = qc.loc[truth["irreproducible_features"]]
    removed = (~flaky["kept"]).mean()
    check(removed >= 0.9, f"irreproducible features are removed ({removed:.0%} of {len(flaky)})")
    chem_cv = qc.loc[[f for f in feature_of if f in qc.index]]
    lost = (chem_cv["reason"] == "QC CV too high").sum()
    check(lost == 0, "no feature of a real molecule is lost to the QC CV filter", f"{lost} lost")
    for chem in truth["causal"] + list(truth["marker_of_causal"]) + ["MEHP"]:
        check(bool(qc.loc[main_ion[chem], "kept"]), f"{chem}: main ion kept")

    print("Annotation")
    wrong = []
    for chem, fid in main_ion.items():
        if fid in annotation.index:
            hit = found[found["feature_id"] == fid]
            if hit.empty or chem not in hit["label"].iloc[0]:
                wrong.append(chem)
    check(not wrong, "every kept main ion is matched to its own chemical", ", ".join(wrong))
    chlor = [f for f, _ in truth["chemical_features"]["chlorpyrifos"] if f in annotation.index]
    check(annotation.loc[chlor, "group"].nunique() == 1,
          f"the {len(chlor)} kept chlorpyrifos features end up in one group")
    pcb = found[found["label"].str.contains("PCB-153")]
    check(len(pcb) == 2 and pcb["isomers"].all(), "PCB-138 and PCB-153 are reported as isomers, not guessed")
    unk = [f for f in truth["unknown_hit_features"] if f in annotation.index]
    check(bool(unk) and annotation.loc[unk, "annotation"].isna().all(),
          "the unknown molecule is not given a name")

    print("Association scan")
    sig = assoc[assoc["q"] < FDR]
    for chem in ["chlorpyrifos", "TCPy", "PFOS"]:
        fid = main_ion[chem]
        check(fid in sig.index, f"{chem} is found (q < {FDR})",
              f"q = {assoc.loc[fid, 'q']:.3g}" if fid in assoc.index else "not tested")
    check(any(f in sig.index for f in truth["unknown_hit_features"]),
          "the unknown molecule is found as an unannotated feature")
    mehp = main_ion["MEHP"]
    check(assoc.loc[mehp, "q_crude"] < FDR, "MEHP comes up in the crude model (through BMI)",
          f"q_crude = {assoc.loc[mehp, 'q_crude']:.3g}")
    check(assoc.loc[mehp, "q"] >= FDR, "... and disappears once BMI is in the model",
          f"q = {assoc.loc[mehp, 'q']:.3g}")
    expected = {"chlorpyrifos", "TCPy", "unknown_hit", "PFOS", "PFOA", "PFHxS", "PFNA", "PFDA", "PFUnDA"}
    false = [f for f in sig.index if feature_of.get(f) not in expected]
    pfas_only = [f for f in sig.index if feature_of.get(f, "").startswith("PF") and feature_of[f] != "PFOS"]
    # The FDR is controlled on average; in a single study the share of false
    # hits varies, so I only fail the test if it is clearly too high.
    share = len(false) / max(len(sig), 1)
    check(share <= 0.2, f"few false discoveries ({len(false)} of {len(sig)} significant features)",
          ", ".join(false))
    print(f"         ({len(pfas_only)} feature(s) of other PFAS are significant through their "
          f"correlation with PFOS; this is expected and is what the mixture model is for)")

    print("Mixtures")
    pfas = mixtures.loc["PFAS"]
    check(pfas["ci_low"] > 1, f"PFAS mixture raises risk (OR {pfas['or_per_quartile']:.2f}, "
                              f"{pfas['ci_low']:.2f}-{pfas['ci_high']:.2f})")
    w = weights[weights["mixture"] == "PFAS"].set_index("chemical")["coefficient"]
    check(w.idxmax() == "PFOS", "PFOS carries the largest share of the PFAS effect", f"largest: {w.idxmax()}")
    pest = mixtures.loc["pesticide"]
    check(pest["ci_low"] > 1, "pesticide mixture raises risk")
    # Two null mixtures checked with 95% intervals would fail about one run in
    # ten by chance alone, so these use a 99% interval.
    for name in ["organochlorine", "phthalate"]:
        m = mixtures.loc[name]
        low, high = np.exp(m["psi"] - 2.576 * m["se"]), np.exp(m["psi"] + 2.576 * m["se"])
        check(low <= 1 <= high, f"{name} mixture: no effect found "
                                f"(OR {m['or_per_quartile']:.2f}, 99% CI {low:.2f}-{high:.2f})")

    print(f"\n{check.failed} check(s) failed" if check.failed else "\nAll checks passed")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
