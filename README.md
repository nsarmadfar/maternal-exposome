# maternal-exposome

Looking for chemicals in a mother's blood during pregnancy that are linked to disease in her child: from an untargeted LC/GC-HRMS feature table to a list of candidate chemicals and mixture effects.

## How this project was made

I made this project with the help of Claude, an AI assistant from Anthropic. I chose the question. Claude designed the analysis, wrote the code and the tests, and wrote the first version of this README. I read the results and figures, checked whether they made biological sense, and asked for changes when something looked wrong. When this README says "I", it means this shared work, but the code and most of the analysis choices are Claude's.

## Why

Most childhood cancers have no known cause. One idea is that part of the risk is set before birth, by what the mother was exposed to during pregnancy and what reached the foetus. Birth cohorts that stored maternal blood make it possible to test that years later: when some of the children have developed cancer, their mothers' samples can be measured together with matched controls and compared.

Untargeted high-resolution mass spectrometry (HRMS) is the obvious tool, because nobody knows in advance which chemicals to look for. It measures thousands of features in each sample, and most of the work is in the analysis: separating real signal from instrument drift, working out which features are which chemical, testing thousands of them without drowning in false positives, and dealing with the fact that people are never exposed to one chemical at a time.

This repository is an attempt at that analysis chain, written from scratch so that every step can be followed. I tested it on a simulated study where I know the right answer, and then ran the statistical part on real pregnancy exposure data from the HELIX project.

## Questions

1. Which features in maternal blood differ between mothers of children who became cases and mothers of matched controls?
2. Which of those features can be linked to a known chemical, and how sure can I be?
3. When chemicals come from the same source and are correlated, can a mixture model tell which one carries the effect?
4. On real data: are chemicals measured in pregnancy associated with birth weight, one at a time and as mixtures?

## Approach

```
feature table (LC-HRMS ESI+/ESI-, GC-HRMS)   sample sheet (matched sets, covariates,
            │                                 batch, injection order, pooled QCs)
            └───────────────┬─────────────────┘
                            ▼
      Drift correction: per feature and batch, a LOWESS curve through
      the pooled QC injections is removed (QC-RLSC), batches are put on
      one level, and features with a QC RSD above 30% are dropped
                            ▼
      Values below the detection limit: half the lowest observed value
                            ▼
      Annotation: m/z within 5 ppm of the expected ions of 46 chemicals
      ([M+H]+, [M-H]-, adducts, 13C and 37Cl isotopes); features that
      co-elute and correlate are grouped as one molecule; isomers are
      reported together, not guessed
                            ▼
      Association scan: conditional logistic regression on every feature,
      matched sets as strata, adjusted for maternal age, BMI and smoking,
      plus a crude model; Benjamini-Hochberg FDR
                            ▼
      Mixtures: quantile g-computation per chemical class, with weights
      showing which chemicals carry the effect
```

The matched design does a lot of the work. Each case has two controls from the same cohort, of the same sex and born in the same year, and conditional logistic regression compares mothers only within their own set. Anything that differs between cohorts (countries, sampling years, storage time) cannot create an association this way.

The conditional logistic regression is written out in the code (Newton-Raphson on the conditional likelihood, in `scripts/stats.py`). It gives the same coefficients and standard errors as statsmodels' ConditionalLogit to three decimals, but the full scan with statsmodels had not finished after ten minutes, and this version takes a few seconds. With one case per set the likelihood is short enough to write out.

### Testing on simulated data first

Before trusting the pipeline I run it on a simulated nested case-control study. The simulation builds a population of 80,000 pregnancies in six cohorts, gives every mother a set of exposures that come from shared sources (so chemicals of one class are correlated, as in real life), draws childhood cancer from a known risk model, picks two matched controls per case, and then "measures" the samples: random run order in batches of 188 with a pooled QC after every tenth injection, signal drift, batch offsets, technical noise, a detection limit, adducts and isotopes, and some features that are simply not reproducible. `scripts/check_test_results.py` then compares the output with what was planted:

| Planted | What the pipeline has to do |
| --- | --- |
| drift and batch effects in every feature | at least halve the median QC RSD |
| 6% of unknown features with poor reproducibility | remove them with the QC filter, without losing any feature of a real molecule |
| chlorpyrifos raises risk | find it, with its 37Cl isotope in the same group |
| TCPy, a breakdown product of chlorpyrifos | find it too |
| PFOS raises risk, the other five PFAS do not, and all PFAS are correlated | find PFOS; in the mixture model, give PFOS the largest weight |
| maternal BMI raises risk, and MEHP goes up with BMI | find MEHP in the crude model only, and lose it after adjusting for BMI |
| a molecule that is not in the chemical list raises risk | find it as an unannotated feature, without giving it a name |
| PCB-138 and PCB-153 have the same formula | report them as isomers instead of guessing which is which |
| nothing else | keep false discoveries low; organochlorine and phthalate mixtures show no effect |

## How to run

```bash
conda env create -f environment.yml
conda activate maternal-exposome

./run_pipeline.sh --test   # simulated study, then check the answers (under a minute)
./run_pipeline.sh          # HELIX pregnancy exposures and birth weight
```

`SEED=7 ./run_pipeline.sh --test` runs the test on a different simulated study. Thresholds are in `config/settings.yaml`, the chemical list with formulas in `config/chemicals.tsv`.

## Input

| What | Where it comes from |
| --- | --- |
| simulated feature table, sample sheet, truth | `scripts/simulate_study.py`, written to `data/test/` |
| chemical list | `config/chemicals.tsv`: 46 chemicals (PFAS, organochlorines, pesticides, phthalates, phenols, flame retardants, tobacco and diet markers, endogenous metabolites) with formula, class and platform. Masses are computed from the formula and checked against published m/z values in `scripts/chem.py` |
| HELIX data | ISGlobal Exposome Data Challenge 2021, downloaded by `scripts/05_fetch_helix.py` and checked against a SHA-256 checksum. Not redistributed here |

## Output

| File | Content |
| --- | --- |
| `results/test/feature_qc.tsv` | per feature: detection rate, QC RSD before and after drift correction, kept or why not |
| `results/test/annotation.tsv` | every kept feature with its group and the chemical/ion it matches, if any |
| `results/test/chemicals_found.tsv` | one row per molecule found by its main ion, with supporting ions |
| `results/test/association.tsv` | every feature: OR per SD, p and q, adjusted and crude |
| `results/test/mixtures.tsv`, `mixture_weights.tsv` | quantile g-computation per class |
| `results/helix/exwas_birthweight.tsv` | each pregnancy chemical against birth weight, adjusted and crude |
| `results/helix/mixtures_birthweight.tsv`, `mixture_weights_birthweight.tsv` | mixture effects on birth weight |
| `*.png` | the figures below |

## What this does not do

* **It starts from a feature table, not from raw spectra.** Peak picking, alignment and gap filling (XCMS, MS-DIAL) come before this, and the choices made there matter as much as anything here.
* **Annotation is by accurate mass only**: level 5 in Schymanski et al. (2014), or level 4 when an isotope or adduct of the same molecule supports the formula. Real annotation would add retention time against standards and MS/MS spectra. Features that matter would need to be confirmed with a reference standard.
* **Filling in half the minimum below the detection limit is crude.** It puts all non-detects on one value, which can bias effects for chemicals that are often not detected. Better options are multiple imputation from a left-censored distribution, or modelling detection and level separately.
* **One time point.** A single blood sample in pregnancy is used as the exposure for the whole pregnancy. For short-lived chemicals (phenols, phthalates, pesticides) one sample says little about the average.
* **Quantile g-computation assumes the chemicals act additively and linearly on the quartile scale**, and the version used here has no bootstrap. BKMR or WQS would relax some of this.
* **Association is not causation.** A chemical can be a marker of something else, which is exactly what TCPy and MEHP in the simulation show.

## Results on the simulated study

With the default seed the simulation gives 486 cases and 972 matched controls, 157 QC injections and 2,562 features, with 14% of the values below the detection limit.

**Quality control.** Drift correction brought the median QC RSD down from 26.6% to 5.1%. Of the 2,562 features, 135 were removed for being rarely detected, 69 because they were not seen in enough QCs to fit a drift curve, and 135 because their QC RSD stayed above 30% after correction. All 149 features made irreproducible in the simulation were among them, and no feature of a real molecule was.

![drift correction](results/test/drift_correction.png)

**Annotation.** 87 of the 2,223 kept features match an expected ion of a listed chemical, and 44 of the 46 chemicals were found by their main ion (the features of atrazine and ibuprofen were filtered out as too rarely detected or not seen in the QCs). For 27 of them a second ion of the same molecule, an adduct or isotope, fell in the same group. The two PCB isomers and the paraxanthine/theobromine pair were reported as isomers.

**Association scan.** 9 features passed q < 0.05, from six molecules:

| m/z | annotation | ion | OR per SD (adjusted) | q |
| --- | --- | --- | --- | --- |
| 321.0877 | none | | 1.79 | 5e-15 |
| 351.9301 | chlorpyrifos | [M+H]+ 37Cl | 1.55 | 4e-9 |
| 498.9294 | PFOS | [M-H]- | 1.55 | 1e-7 |
| 349.9342 | chlorpyrifos | [M+H]+ | 1.49 | 2e-7 |
| 195.9133 | TCPy | [M-H]- | 1.40 | 2e-5 |
| 512.9598 | PFDA | [M-H]- | 1.32 | 0.010 |
| 412.9668 | PFOA | [M-H]- | 1.31 | 0.018 |

plus the 13C isotope of the unknown and the 37Cl isotope of TCPy. The strongest signal of the whole scan is the molecule that is not in the chemical list. In a real study that is where the interesting work would start, and it is also why an untargeted approach is worth the effort.

![association by m/z](results/test/association_by_mz.png)

PFDA and PFOA are significant only because they are correlated with PFOS. Looking at them one at a time, there is no way to tell that PFOS is the one doing it. MEHP shows the other trap: in the crude model it is strongly "associated" (OR 1.40 per SD, q = 8e-6), and once maternal BMI is in the model the effect is gone (OR 0.96).

![crude against adjusted](results/test/crude_vs_adjusted.png)

**Mixtures.** The PFAS mixture raises risk by OR 1.51 per quartile (95% CI 1.29-1.76), and PFOS carries most of it. In the pesticide mixture (OR 1.67) chlorpyrifos carries about half of the effect. Organochlorines, phthalates and the other classes show nothing, which is right.

![PFAS weights](results/test/mixture_weights.png)

**Does it hold up with other simulated studies?** I ran the test with ten other seeds. At first three of them failed a check, and when I looked into it, the checks were the problem rather than the pipeline. One study had 3 false hits out of 18; the FDR is controlled on average, so a single study can go over 5%, and the average over the ten seeds was 3%. Two studies had a phthalate mixture interval that just missed 1; with two null mixtures each tested at 95%, that happens about one run in ten. And in one study the unknown molecule's isotope was filtered out, which the check did not allow for. After fixing those three checks (false hits up to 20% in a single study, 99% intervals for the null mixtures, and checking any kept feature of the unknown) all ten seeds pass, and PFOS has the largest PFAS weight in all ten.

## Results on HELIX: pregnancy chemicals and birth weight

HELIX followed 1,301 mother-child pairs in six European birth cohorts (France, Greece, Lithuania, Norway, Spain, UK). The data shared for the 2021 Exposome Data Challenge include chemicals measured in the mothers during pregnancy and the child's birth weight. I used the 45 that are on a log2 scale and are not sums of other chemicals. **These data are partially simulated for privacy**: some values are real and some were imputed, and nobody outside the consortium can tell which. So the results below show how the methods behave on realistic data with realistic correlations and cohort structure. They are not new findings about these chemicals.

The model for each chemical is birth weight on log2 concentration, adjusted for cohort, sex, gestational age, maternal age, BMI, parity, education, country of birth and cotinine (smoking), so the effect is grams per doubling of the concentration.

**One chemical at a time, nothing survives the FDR.** Without covariates, 7 chemicals pass q < 0.05. After adjustment, none do. Most of that change is the cohort: PFOA goes from -52 g per doubling to -20 g with cohort as the only covariate. The cohorts differ in both exposure and birth weight (the cohort with the lowest PFOA has one of the highest mean birth weights), which is the same trap as MEHP in the simulation, here caused by geography instead of BMI.

The direction for PFAS is consistent: PFOS -29 g per doubling (95% CI -53 to -5), PFOA -26 g (-50 to -1), PFNA -19 g (-37 to 0). None of them passes FDR on its own.

![birth weight per chemical](results/helix/exwas_birthweight.png)

**Mixtures.** One quartile more of all five PFAS together goes with 29 g lower birth weight (95% CI -64 to +6), with PFNA and PFOS carrying most of the negative part. No other class shows a clear effect.

![mixtures and birth weight](results/helix/mixtures_birthweight.png)

A lower birth weight with higher PFAS has been reported in many cohorts. It is also known to be partly explained by pregnancy physiology: a higher glomerular filtration rate clears PFAS faster and also goes with larger babies (Steenland et al. 2018). With these data I cannot separate the two.

![correlation between the chemicals](results/helix/chemical_correlations.png)

The correlation plot is the reason mixtures matter. Chemicals within one class (PCBs, PFAS, the DEHP metabolites) are strongly correlated with each other, and single-chemical models cannot tell them apart.

## References

* Breslow NE, Day NE (1980) *Statistical Methods in Cancer Research, Vol. I: The Analysis of Case-Control Studies.* IARC Sci Publ 32. Conditional logistic regression for matched sets.
* Dunn WB et al. (2011) Procedures for large-scale metabolic profiling of serum and plasma using gas chromatography and liquid chromatography coupled to mass spectrometry. *Nat Protoc* 6:1060-1083. QC-based drift correction.
* Schymanski EL et al. (2014) Identifying small molecules via high resolution mass spectrometry: communicating confidence. *Environ Sci Technol* 48:2097-2098.
* Benjamini Y, Hochberg Y (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing. *J R Stat Soc B* 57:289-300.
* Keil AP et al. (2020) A quantile-based g-computation approach to addressing the effects of exposure mixtures. *Environ Health Perspect* 128:047004.
* Vrijheid M et al. (2014) The human early-life exposome (HELIX): project rationale and design. *Environ Health Perspect* 122:535-544.
* Maitre L et al. (2022) State-of-the-art methods for exposure-health studies: results from the exposome data challenge event. *Environ Int* 168:107422. The HELIX data used here.
* Steenland K, Barry V, Savitz D (2018) Serum perfluorooctanoic acid and birthweight: an updated meta-analysis with bias analysis. *Epidemiology* 29:765-776.

The HELIX data were created as part of the ISGlobal Exposome Data Challenge 2021 (Maitre et al. 2022). The HELIX study (Vrijheid et al. 2014) is a collaboration of six European birth cohorts and was funded by the European Community's Seventh Framework Programme (grant 308333) and H2020 (grant 874583, ATHLETE). Data from [github.com/isglobal-exposomeHub/ExposomeDataChallenge2021](https://github.com/isglobal-exposomeHub/ExposomeDataChallenge2021).
