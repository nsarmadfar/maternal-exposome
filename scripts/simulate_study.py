#!/usr/bin/env python
"""Simulate an untargeted exposome study with a known answer.

The design copies what a nested case-control study in a birth cohort looks
like: a large population of pregnancies, a few hundred children who later
get cancer, two controls per case matched on cohort, sex and birth year, and
maternal blood from pregnancy measured on LC-HRMS (both polarities) and
GC-HRMS.

What is planted (all written to truth.json):

* chlorpyrifos raises risk. Its urinary/blood metabolite TCPy is correlated
  with it, so TCPy should come up too.
* PFOS raises risk, and none of the other PFAS do. Because all PFAS are
  correlated with each other, single-chemical tests will flag several of
  them; the mixture model should still point at PFOS.
* maternal BMI raises risk, and MEHP goes up with BMI. MEHP itself does
  nothing, so it should only be found if BMI is left out of the model.
* one molecule that is not in the chemical library raises risk. It should be
  found as an unannotated feature.

On top of that the measurements have the usual problems: batch effects,
signal drift over the injection order, values below the detection limit,
several features (adducts, isotopes) for the same molecule, and isomers that
cannot be told apart by mass.

Usage: python scripts/simulate_study.py <out_dir> [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem import C13_SHIFT, CL37_SHIFT, MAIN_ION, ion_masses, parse_formula

ROOT = Path(__file__).resolve().parent.parent

N_POPULATION = 80_000
N_CASES_TARGET = 500
CONTROLS_PER_CASE = 2
N_COHORTS = 6
SAMPLES_PER_BATCH = 188
QC_EVERY = 10
N_UNKNOWN = {"LC+": 1100, "LC-": 900, "GC": 400}
INSTRUMENT_LOD = 14.0            # log2 intensity below which nothing is seen
MEASUREMENT_SD = 0.20            # log2, technical noise of one injection

# Where each chemical's variation comes from. A source is a shared exposure
# (e.g. a diet or a product) that several chemicals have in common; the
# loading sets how strongly a chemical follows it.
# name: (source, loading, biological sd in log2 units, detection frequency)
EXPOSURE_MODEL = {
    "PFOS": ("pfas", 0.75, 0.7, 0.99), "PFOA": ("pfas", 0.75, 0.7, 0.99),
    "PFHxS": ("pfas", 0.75, 0.8, 0.98), "PFNA": ("pfas", 0.75, 0.7, 0.97),
    "PFDA": ("pfas", 0.70, 0.7, 0.90), "PFUnDA": ("pfas", 0.70, 0.8, 0.70),
    "HCB": ("pop", 0.75, 0.9, 0.95), "beta-HCH": ("pop", 0.70, 1.0, 0.60),
    "p,p'-DDE": ("pop", 0.75, 1.1, 0.95), "PCB-138": ("pop", 0.90, 0.9, 0.90),
    "PCB-153": ("pop", 0.90, 0.9, 0.95), "PCB-180": ("pop", 0.90, 0.9, 0.90),
    "chlorpyrifos": ("agri", 0.50, 1.3, 0.65), "TCPy": (None, 0.0, 1.2, 0.80),
    "atrazine": ("agri", 0.50, 1.2, 0.30), "2,4-D": ("agri", 0.50, 1.2, 0.40),
    "imidacloprid": ("agri", 0.30, 1.2, 0.25),
    "MEHP": ("plastic", 0.45, 1.1, 0.95), "MnBP": ("plastic", 0.50, 1.1, 0.95),
    "MEP": ("care", 0.30, 1.3, 0.95), "MBzP": ("plastic", 0.50, 1.1, 0.90),
    "BPA": ("plastic", 0.50, 1.2, 0.70), "BPS": ("plastic", 0.40, 1.2, 0.40),
    "triclosan": ("care", 0.40, 1.5, 0.50),
    "methylparaben": ("care", 0.80, 1.5, 0.85),
    "propylparaben": ("care", 0.80, 1.5, 0.70),
    "TPhP": ("fr", 0.50, 1.1, 0.30), "DPhP": ("fr", 0.70, 1.1, 0.60),
    "1-hydroxypyrene": ("pah", 0.60, 1.0, 0.60),
    "cotinine": (None, 0.0, 0.6, None), "3-hydroxycotinine": (None, 0.0, 0.6, None),
    "caffeine": ("coffee", 0.85, 1.2, 0.97),
    "paraxanthine": ("coffee", 0.85, 1.1, 0.97),
    "theobromine": ("coffee", 0.30, 1.0, 0.90),
    "acetaminophen": (None, 0.0, 0.8, None), "ibuprofen": (None, 0.0, 0.8, None),
    "cortisol": ("pregnancy", 0.50, 0.5, 1.0),
    "progesterone": ("pregnancy", 0.70, 0.5, 1.0),
    "estriol": ("pregnancy", 0.70, 0.6, 1.0),
    "tryptophan": ("metabolic", 0.40, 0.3, 1.0),
    "kynurenine": ("metabolic", 0.40, 0.4, 1.0),
    "creatinine": ("metabolic", 0.30, 0.3, 1.0),
    "carnitine": ("metabolic", 0.40, 0.3, 1.0),
    "uric acid": ("metabolic", 0.40, 0.3, 1.0),
    "hippuric acid": ("coffee", 0.30, 1.0, 1.0),
    "palmitic acid": ("metabolic", 0.50, 0.4, 1.0),
}

# The true risk model, on the log-odds scale.
EFFECTS = {"chlorpyrifos": 0.45, "PFOS": 0.45}  # per SD of exposure
BMI_EFFECT = 0.12                                 # per kg/m2
UNKNOWN_EFFECT = 0.50                             # per SD
UNKNOWN_HIT = {"platform": "LC+", "mz": 321.0874, "rt": 9.41}


def simulate_population(rng):
    """Exposures and covariates for every pregnancy in the cohorts."""
    n = N_POPULATION
    people = pd.DataFrame({
        "cohort": rng.integers(1, N_COHORTS + 1, n),
        "sex": rng.choice(["F", "M"], n),
        "birth_year": rng.integers(2000, 2010, n),
        "maternal_age": np.clip(rng.normal(30, 4.5, n), 17, 46).round(1),
        "maternal_bmi": np.clip(np.exp(rng.normal(np.log(24.5), 0.16, n)), 16, 50).round(1),
    })
    smoker = rng.random(n) < 0.12
    people["smoking"] = np.where(smoker & (rng.random(n) < 0.8), "yes", "no")

    # Shared sources, each shifted a bit between cohorts (countries differ
    # in diet, agriculture and pollution).
    sources = {}
    for name in ["pfas", "pop", "agri", "plastic", "care", "fr", "pah",
                 "coffee", "pregnancy", "metabolic"]:
        shift = rng.normal(0, 0.4, N_COHORTS + 1)
        sources[name] = rng.normal(0, 1, n) + shift[people["cohort"]]

    age = (people["maternal_age"] - 30) / 4.5
    bmi = (people["maternal_bmi"] - people["maternal_bmi"].mean()) / people["maternal_bmi"].std()

    z = {}
    for chem, (source, loading, _, _) in EXPOSURE_MODEL.items():
        if source is not None:
            z[chem] = loading * sources[source] + np.sqrt(1 - loading ** 2) * rng.normal(0, 1, n)
    # Persistent chemicals build up with age; lipophilic ones dilute in
    # more body fat. MEHP is made to follow BMI strongly (the confounder).
    for chem in ["HCB", "beta-HCH", "p,p'-DDE", "PCB-138", "PCB-153", "PCB-180"]:
        z[chem] = z[chem] + 0.35 * age - 0.15 * bmi
    z["MEHP"] = 0.70 * bmi + np.sqrt(1 - 0.70 ** 2) * z["MEHP"]
    # TCPy is a breakdown product of chlorpyrifos (and of a second pesticide).
    z["TCPy"] = 0.80 * z["chlorpyrifos"] + 0.6 * rng.normal(0, 1, n)
    # Tobacco: high in smokers, low in passive smokers, absent otherwise.
    passive = rng.random(n) < 0.25
    level = np.where(smoker, 4.0, np.where(passive, 0.0, -6.0))
    z["cotinine"] = level + rng.normal(0, 1, n)
    z["3-hydroxycotinine"] = z["cotinine"] - 0.5 + rng.normal(0, 0.4, n)
    z["1-hydroxypyrene"] = z["1-hydroxypyrene"] + 0.8 * smoker
    # Painkillers: either taken in the days before sampling or not.
    for chem, share in [("acetaminophen", 0.30), ("ibuprofen", 0.08)]:
        z[chem] = np.where(rng.random(n) < share, 3.0, -6.0) + rng.normal(0, 1, n)

    exposures = pd.DataFrame(z)
    unknown = rng.normal(0, 1, n)
    return people, exposures, unknown


def assign_cases(rng, people, exposures, unknown):
    """Draw cancer status from the true risk model, with ~500 cases."""
    sd = exposures.std()
    lin = sum(beta * (exposures[c] - exposures[c].mean()) / sd[c] for c, beta in EFFECTS.items())
    lin = lin + BMI_EFFECT * (people["maternal_bmi"] - 24.5) + UNKNOWN_EFFECT * unknown
    lo, hi = -15.0, 0.0
    for _ in range(60):  # find the intercept that gives the target case count
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + lin)))).sum() > N_CASES_TARGET:
            hi = mid
        else:
            lo = mid
    p = 1 / (1 + np.exp(-(lo + lin)))
    return rng.random(len(p)) < p


def match_controls(rng, people, case):
    """Two controls per case from the same cohort, sex and birth year."""
    key = people["cohort"].astype(str) + "_" + people["sex"] + "_" + people["birth_year"].astype(str)
    pool = {k: list(rng.permutation(idx)) for k, idx in
            people.index[~case].groupby(key[~case]).items()}
    rows = []
    for set_id, i in enumerate(people.index[case], start=1):
        controls = pool.get(key[i], [])
        if len(controls) < CONTROLS_PER_CASE:
            continue
        rows.append((i, set_id, 1))
        for _ in range(CONTROLS_PER_CASE):
            rows.append((controls.pop(), set_id, 0))
    return pd.DataFrame(rows, columns=["person", "set_id", "case"])


def build_features(rng, chemicals):
    """One row per feature: the ions of each chemical plus unknown features."""
    rows = []
    for _, chem in chemicals.iterrows():
        platform = chem["platform"]
        rt = rng.uniform(5, 30) if platform == "GC" else rng.uniform(1, 20)
        n_c = parse_formula(chem["formula"]).get("C", 0)
        n_cl = parse_formula(chem["formula"]).get("Cl", 0)
        for ion, mz in ion_masses(chem["formula"], platform):
            # Relative size of each ion compared with the main ion (log2).
            if ion == MAIN_ION[platform]:
                offset = 0.0
            elif ion.endswith("13C"):
                offset = np.log2(n_c * 0.0107)
            elif ion.endswith("37Cl"):
                offset = np.log2(n_cl * 0.3198)
            else:
                offset = rng.uniform(-3.0, -1.0)
            rows.append({"chemical": chem["name"], "ion": ion, "platform": platform,
                         "mz": mz, "rt": rt, "offset": offset})
    # The unknown molecule with a real effect, with its 13C isotope.
    for ion, mz, offset in [("unknown", UNKNOWN_HIT["mz"], 0.0),
                            ("unknown 13C", UNKNOWN_HIT["mz"] + C13_SHIFT, np.log2(16 * 0.0107))]:
        rows.append({"chemical": "unknown_hit", "ion": ion, "platform": UNKNOWN_HIT["platform"],
                     "mz": mz, "rt": UNKNOWN_HIT["rt"], "offset": offset})
    for platform, n in N_UNKNOWN.items():
        for _ in range(n):
            rows.append({"chemical": "", "ion": "", "platform": platform,
                         "mz": rng.uniform(80, 1000), "rt": rng.uniform(5, 30) if platform == "GC" else rng.uniform(1, 20),
                         "offset": 0.0})
    features = pd.DataFrame(rows)
    # Measured masses and retention times are not exact.
    features["mz"] = features["mz"] * (1 + rng.normal(0, 1.2e-6, len(features)))
    features["rt"] = features["rt"] + rng.normal(0, 0.01, len(features))
    features = features.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    features.insert(0, "feature_id", [f"F{i:05d}" for i in range(1, len(features) + 1)])
    return features


def run_order(rng, study):
    """Matched sets stay together; sets are spread over batches at random,
    with a pooled QC sample at the start of each batch and after every tenth
    injection."""
    sets = rng.permutation(study["set_id"].unique())
    order, batch, position = [], 1, 0
    for s in sets:
        members = rng.permutation(study.index[study["set_id"] == s])
        if position + len(members) > SAMPLES_PER_BATCH:
            batch, position = batch + 1, 0
        for m in members:
            order.append((m, batch))
            position += 1
    rows = []
    for b in sorted({b for _, b in order}):
        in_batch = [m for m, bb in order if bb == b]
        k = 0
        rows.append(("QC", b))
        for m in in_batch:
            rows.append((m, b))
            k += 1
            if k % QC_EVERY == 0:
                rows.append(("QC", b))
        if k % QC_EVERY != 0:
            rows.append(("QC", b))
    return rows


def main(out_dir, seed=2026):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chemicals = pd.read_csv(ROOT / "config/chemicals.tsv", sep="\t")

    people, exposures, unknown = simulate_population(rng)
    case = assign_cases(rng, people, exposures, unknown)
    design = match_controls(rng, people, case)
    study = people.loc[design["person"]].reset_index(drop=True)
    study["set_id"] = design["set_id"].to_numpy()
    study["case"] = design["case"].to_numpy()
    expo = exposures.loc[design["person"]].reset_index(drop=True)
    unk = unknown[design["person"].to_numpy()]

    features = build_features(rng, chemicals)

    # True log2 intensity of each feature in each study sample, before the
    # instrument gets involved. A chemical's baseline is set so that its
    # main ion is detected in the planned share of samples.
    n = len(study)
    true = np.empty((n, len(features)))
    params = {c: EXPOSURE_MODEL[c] for c in EXPOSURE_MODEL}
    level = {}
    for chem, (_, _, bio_sd, det) in params.items():
        z = expo[chem].to_numpy()
        if det is None:
            # On/off exposures (tobacco, painkillers): people who were not
            # exposed sit below the detection limit, the others above it.
            level[chem] = 12.0 + 0.6 * (z + 6.0)
            continue
        x = (z - np.median(z)) / np.std(exposures[chem]) * bio_sd
        if det < 1:
            level[chem] = INSTRUMENT_LOD + 0.3 - np.quantile(x, 1 - det) + x
        else:
            level[chem] = rng.uniform(17, 20) + x
    level["unknown_hit"] = 16.5 + 0.9 * (unk - unk.mean())
    shared = rng.normal(0, 1, (n, 15))
    for j, f in features.iterrows():
        if f["chemical"]:
            true[:, j] = level[f["chemical"]] + f["offset"]
        else:
            loadings = rng.normal(0, 0.25, 15)
            cohort_shift = rng.normal(0, 0.3, N_COHORTS + 1)
            true[:, j] = (rng.normal(17, 2) + shared @ loadings + cohort_shift[study["cohort"]]
                          + rng.normal(0, rng.uniform(0.4, 1.0), n))

    # Injection order and pooled QCs. A pooled QC is a mix of all study
    # samples, so its true level is the log of the mean intensity.
    runs = run_order(rng, study)
    pooled = np.log2(np.mean(2.0 ** true, axis=0))
    n_runs = len(runs)
    batches = np.array([b for _, b in runs])
    order_in_batch = np.zeros(n_runs)
    for b in np.unique(batches):
        idx = np.where(batches == b)[0]
        order_in_batch[idx] = np.linspace(0, 1, len(idx))
    who = np.array([-1 if w == "QC" else w for w, _ in runs])
    is_qc = who < 0
    base = np.where(is_qc[:, None], pooled[None, :], true[np.maximum(who, 0)])
    noise_sd = np.where(is_qc, 0.08, MEASUREMENT_SD)
    measured = base + rng.normal(0, 1, base.shape) * noise_sd[:, None]
    # Some features are simply not reproducible (bad peak shape, a peak
    # that is integrated differently each time). They get extra noise in
    # every injection, QCs included, and should be removed by the QC filter.
    flaky = (features["chemical"] == "").to_numpy() & (rng.random(len(features)) < 0.06)
    measured[:, flaky] += rng.normal(0, 0.7, (n_runs, flaky.sum()))
    for j, f in features.iterrows():
        drift_scale = 0.4 if f["platform"] == "GC" else 1.0
        for b in np.unique(batches):
            idx = batches == b
            t = order_in_batch[idx]
            offset = rng.normal(0, 0.35)
            slope = rng.normal(-0.4, 0.4)
            curve = rng.normal(0, 0.4)
            measured[idx, j] += drift_scale * (offset + slope * t + curve * (t - 0.5) ** 2)
    measured[measured < INSTRUMENT_LOD] = np.nan

    # Write the files a lab would hand over: sample sheet, feature list,
    # and the intensity table (linear scale, empty where nothing was seen).
    sample_rows = []
    qc_n = 0
    for r, (who, b) in enumerate(runs):
        if who == "QC":
            qc_n += 1
            sample_rows.append({"sample_id": f"QC{qc_n:03d}", "sample_type": "QC", "batch": b,
                                "injection_order": r + 1})
        else:
            s = study.loc[who]
            sample_rows.append({"sample_id": f"S{who + 1:04d}", "sample_type": "study", "batch": b,
                                "injection_order": r + 1, "set_id": int(s["set_id"]), "case": int(s["case"]),
                                "cohort": int(s["cohort"]), "sex": s["sex"], "birth_year": int(s["birth_year"]),
                                "maternal_age": s["maternal_age"], "maternal_bmi": s["maternal_bmi"],
                                "smoking": s["smoking"]})
    samples = pd.DataFrame(sample_rows)
    for col in ["set_id", "case", "cohort", "birth_year"]:
        samples[col] = samples[col].astype("Int64")
    samples.to_csv(out / "samples.tsv", sep="\t", index=False)
    features[["feature_id", "platform", "mz", "rt"]].round({"mz": 5, "rt": 3}).to_csv(
        out / "features.tsv", sep="\t", index=False)
    table = pd.DataFrame(np.round(2.0 ** measured), columns=features["feature_id"])
    table.insert(0, "sample_id", samples["sample_id"])
    table.to_csv(out / "intensities.tsv.gz", sep="\t", index=False, float_format="%.0f")

    truth = {
        "seed": seed,
        "n_cases": int(study["case"].sum()),
        "n_controls": int((study["case"] == 0).sum()),
        "effects_per_sd": EFFECTS,
        "bmi_effect_per_unit": BMI_EFFECT,
        "unknown_effect_per_sd": UNKNOWN_EFFECT,
        "causal": ["chlorpyrifos", "PFOS"],
        "marker_of_causal": {"TCPy": "chlorpyrifos"},
        "confounded_by_bmi": ["MEHP"],
        "unknown_hit_features": features.loc[features["chemical"] == "unknown_hit", "feature_id"].tolist(),
        "unknown_hit_mz": UNKNOWN_HIT["mz"],
        "irreproducible_features": features.loc[flaky, "feature_id"].tolist(),
        "chemical_features": {c: g[["feature_id", "ion"]].values.tolist()
                              for c, g in features[features["chemical"].isin(chemicals["name"])].groupby("chemical")},
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"{truth['n_cases']} cases, {truth['n_controls']} controls, "
          f"{(samples['sample_type'] == 'QC').sum()} QC injections, {len(features)} features, "
          f"{np.isnan(measured).mean():.0%} of values below the detection limit")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2026)
