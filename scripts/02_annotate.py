#!/usr/bin/env python
"""Match features to the chemical list by accurate mass, and group the
features that come from the same molecule.

One molecule gives several features: the protonated or deprotonated ion,
adducts, the 13C isotope and, with chlorine, the 37Cl isotope. They elute at
the same time and go up and down together across samples, so I group
features that are within a few seconds of each other and correlated. A
match on mass alone is weak evidence (level 5 of Schymanski et al. 2014);
a second ion of the same molecule in the same group supports the formula
(level 4), but it is still not an identification. Isomers have the same
mass and cannot be separated this way, so they are reported together.

Usage: python scripts/02_annotate.py <settings.yaml> <chemicals.tsv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem import MAIN_ION, ion_masses, ppm


def group_features(kept, matrix, rt_window, min_corr):
    """Connected components of features that co-elute and correlate."""
    parent = {f: f for f in kept["feature_id"]}

    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f

    for _, block in kept.groupby("platform"):
        block = block.sort_values("rt")
        ids, rts = block["feature_id"].to_numpy(), block["rt"].to_numpy()
        for i in range(len(ids)):
            j = i + 1
            while j < len(ids) and rts[j] - rts[i] <= rt_window:
                r = np.corrcoef(matrix[ids[i]], matrix[ids[j]])[0, 1]
                if r >= min_corr:
                    parent[find(ids[i])] = find(ids[j])
                j += 1
    roots = {f: find(f) for f in parent}
    numbering = {root: k for k, root in enumerate(sorted(set(roots.values())), start=1)}
    return {f: numbering[root] for f, root in roots.items()}


def main(settings_path, chemicals_path, out_dir):
    settings = yaml.safe_load(open(settings_path))
    out = Path(out_dir)
    qc = pd.read_csv(out / "feature_qc.tsv", sep="\t")
    kept = qc[qc["kept"]].copy()
    matrix = pd.read_csv(out / "preprocessed.tsv.gz", sep="\t", index_col="sample_id")
    chemicals = pd.read_csv(chemicals_path, sep="\t")

    # Every ion we expect, then every feature within the ppm window of one.
    ions = [(c["name"], c["class"], c["platform"], ion, mz)
            for _, c in chemicals.iterrows() for ion, mz in ion_masses(c["formula"], c["platform"])]
    ions = pd.DataFrame(ions, columns=["chemical", "class", "platform", "ion", "ion_mz"])
    hits = []
    for _, f in kept.iterrows():
        cand = ions[ions["platform"] == f["platform"]]
        err = ppm(f["mz"], cand["ion_mz"].to_numpy())
        for k in np.where(np.abs(err) <= settings["ppm_tolerance"])[0]:
            row = cand.iloc[k]
            hits.append({"feature_id": f["feature_id"], "chemical": row["chemical"], "class": row["class"],
                         "ion": row["ion"], "ppm": round(float(err[k]), 2)})
    hits = pd.DataFrame(hits, columns=["feature_id", "chemical", "class", "ion", "ppm"])

    group = group_features(kept, matrix, settings["group_rt_window"], settings["group_min_correlation"])
    kept["group"] = kept["feature_id"].map(group)

    per_feature = (hits.groupby(["feature_id", "ion"])["chemical"]
                   .apply(lambda s: " | ".join(sorted(s))).reset_index())
    per_feature = per_feature.groupby("feature_id").agg(
        annotation=("chemical", lambda s: " ; ".join(sorted(set(s)))),
        ion=("ion", lambda s: " ; ".join(sorted(set(s)))))
    annotation = kept[["feature_id", "platform", "mz", "rt", "detected_study", "group"]].merge(
        per_feature, on="feature_id", how="left")
    annotation.to_csv(out / "annotation.tsv", sep="\t", index=False)

    # One row per molecule: the feature matched to the main ion, with the
    # other ions of the same chemical found in its group as support.
    rows = []
    main = hits[hits.apply(lambda h: h["ion"] == MAIN_ION[chemicals.set_index("name").loc[h["chemical"], "platform"]],
                           axis=1)]
    for fid, block in main.groupby("feature_id"):
        names = sorted(block["chemical"])
        g = group[fid]
        same_group = set(kept.loc[kept["group"] == g, "feature_id"]) - {fid}
        support = hits[hits["feature_id"].isin(same_group) & hits["chemical"].isin(names)]
        rows.append({
            "label": " | ".join(names),
            "class": block["class"].iloc[0],
            "feature_id": fid,
            "rt": kept.set_index("feature_id").loc[fid, "rt"],
            "ppm": block["ppm"].iloc[0],
            "supporting_ions": " ; ".join(sorted(set(support["ion"]))),
            "isomers": len(names) > 1,
            "detected_study": kept.set_index("feature_id").loc[fid, "detected_study"],
        })
    found = pd.DataFrame(rows)
    dup = found["label"].duplicated(keep=False)
    found.loc[dup, "label"] = found.loc[dup].apply(lambda r: f"{r['label']} (RT {r['rt']:.1f})", axis=1)
    found = found.sort_values(["class", "label"])
    found.to_csv(out / "chemicals_found.tsv", sep="\t", index=False)

    n_groups = kept["group"].nunique()
    missing = sorted(set(chemicals["name"]) - set(hits["chemical"]))
    print(f"{len(kept)} features in {n_groups} groups; {annotation['annotation'].notna().sum()} features "
          f"match a listed ion; {len(found)} molecules found by their main ion, "
          f"{(found['supporting_ions'] != '').sum()} with a second ion of the same molecule in the group")
    print("not found:", ", ".join(missing) if missing else "none")


if __name__ == "__main__":
    main(*sys.argv[1:4])
