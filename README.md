# speciamp

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24704377.svg)](https://doi.org/10.5281/zenodo.24704377)

**Speciation-aware prediction of pH-dependent interactions between antimicrobial peptides and food-relevant organic acids and their salts.**

A physics-informed modelling framework that couples a thermodynamic speciation
solver to peptide ionization state, then uses machine learning only where the
mechanism runs out.

---

## Why this project exists

Two literatures have grown up side by side without meeting:

- **Predictive food microbiology** models the inhibitory effect of weak acids
  through the undissociated acid concentration, computed from Henderson–Hasselbalch
  with thermodynamic pKa values. Peptides, when present, enter as an independent
  multiplicative term.
- **Antimicrobial peptide science** studies pH-dependent peptide activity in terms
  of histidine protonation and membrane electrostatics, almost always in buffered
  clinical media rather than food matrices.

Neither side models the **interaction**. The core hypothesis here is that peptide
and acid *co-titrate*: at the pH where a weak acid is maximally permeant, a
histidine-containing peptide is also maximally cationic, so the combined effect is
not the product of two independent pH responses.

### What is actually new

| Element | Prior art | This work |
|---|---|---|
| Peptide–acid synergy, measured | Extensive (checkerboard/FICI studies) | Used as validation data |
| pH-dependent peptide activity | Well studied, clinical context | Transferred to food conditions |
| Undissociated acid in growth models | Standard (e.g. Nyhan 2018) | Extended with activity corrections |
| ML prediction of peptide synergy | Olcay 2024, no pH/speciation features | Speciation features added |
| **Speciation-aware, pH-resolved peptide–acid interaction prediction** | **Not found in the literature** | **This work** |

Three mechanistic corrections that existing food models omit:

1. **Ionic-strength corrections to pKa.** Food matrices run at I ≈ 0.05–0.5 M,
   which shifts the conditional pKa of a monoprotic acid by −0.1 to −0.2 units and
   polyprotic steps by more. That is a direct bias in the undissociated-acid term
   those models use as the inhibitory driver.
2. **Counter-ion identity.** The lactate-salt series in the nisin literature found
   that *metal cations*, not the lactate anion, drove synergy. A speciation-only
   model cannot represent this; here cation charge, ionic-strength contribution and
   carboxylate complexation are carried explicitly.
3. **Interfacial electrostatics.** An anionic bacterial surface at ψ ≈ −60 mV lowers
   local pH by about one unit, changing both peptide charge and undissociated
   fraction at the membrane relative to bulk.

---

## ⚠️ Read this before running anything

Two gates must pass before any result from this repo is trustworthy. Both need
outbound network access, so **both must run on the cluster**, not in a sandbox.

### Gate 1 — peptide sequences are unverified

Sequences in `src/speciamp/peptide/library.py` were transcribed from the
literature by hand. One wrong residue silently corrupts every charge, descriptor
and model coefficient downstream, invisibly.

```bash
python scripts/verify_sequences.py --write-status
```

Only set `sequence_verified=True` for entries it reports as `exact` or `substring`.
The feature pipeline raises a `UserWarning` until you do.

### Gate 2 — the data may contain no pH signal at all

This project predicts pH-dependent behaviour. That is only *learnable* if peptides
in the corpus were measured at more than one pH. Most published MIC data sits in
standardised broth buffered at pH 7.2–7.4. If DBAASP turns out to be effectively
single-pH, a supervised model **cannot** learn pH dependence — it will learn
peptide identity instead and report a misleadingly good cross-validation score.

```bash
python scripts/audit_data.py --limit 2000
```

The audit returns one of three verdicts, and each implies a different project:

| Verdict | Meaning | What to do |
|---|---|---|
| **USABLE** | ≥30 peptides at >1 pH, IQR ≥ 0.8 units | Proceed with hybrid speciation + ML, grouped splits |
| **MARGINAL** | Some variation, not enough to fit freely | Constrain pH response to mechanistic terms; ML fits only the residual |
| **INSUFFICIENT** | Essentially all data at one pH | **Pivot.** Speciation model becomes a mechanistic *prediction*, validated against curated pH-resolved literature. ML handles only pH-independent baseline potency |

An INSUFFICIENT verdict is not a failed project. "AMP databases do not record the
experimental conditions needed to model pH dependence" is itself a reportable
finding, and it is the strongest available justification for a mechanistic rather
than purely statistical framing.

---

## Installation

### On the KMUTT CPE cluster

`/home` has a 100 GB quota and is already ~80% full. A GPU environment plus
package caches runs to 15–20 GB, so **everything is redirected to shared storage**,
including caches that tools silently place in `$HOME` (pip, conda, HuggingFace,
torch, matplotlib).

```bash
# Find a shared/scratch location with space (NOT under /home)
echo $SCRATCH; ls -ld /scratch/$USER /shared/$USER /data/$USER 2>/dev/null

git clone <your-repo-url> speciamp && cd speciamp
bash scripts/setup_cluster_env.sh /path/to/shared/folder

# Add to ~/.bashrc so job scripts find it
echo 'export SPECIAMP_ENV=/path/to/shared/folder/speciamp_env' >> ~/.bashrc
source ~/.bashrc
```

The setup script detects the CUDA driver and installs the matching PyTorch build
rather than guessing, verifies every import, and runs the test suite.

### Locally

```bash
pip install -e ".[ml,dev]"
pytest
```

---

## Running the pipeline

```bash
mkdir -p logs

sbatch scripts/slurm/00_smoke.sbatch      # 10 min on poc: environment sanity
sbatch scripts/slurm/01_audit.sbatch      # GATES 1 & 2 — read the verdict first
sbatch scripts/slurm/02_features.sbatch   # build the feature matrix
sbatch scripts/slurm/03_train_cpu.sbatch  # baselines + ablation
sbatch scripts/slurm/04_train_gpu.sbatch  # GPU models, checkpointed
sbatch scripts/slurm/05_figures.sbatch    # manuscript figures
```

GPU partitions cap at 12 h, so `04_train_gpu.sbatch` traps `SIGUSR1` (raised 300 s
before the limit), checkpoints, and resubmits itself. Long runs survive the limit
instead of silently losing everything.

Gradient boosting on a dataset this size does not need a GPU. The baselines and the
ablation — the experiments that decide whether speciation features earn their place
— run on CPU on purpose, to keep the GPU queue free for work that needs it.

---

## Repository layout

```
src/speciamp/
  speciation/      thermodynamic solver
    constants.py     19 food acids, counter-ions, NIST stability constants
    activity.py      Davies / extended Debye-Hückel / Setschenow, van 't Hoff
    solver.py        self-consistent polyprotic speciation, complexation, buffering
  peptide/
    ionization.py    pH-dependent charge, descriptors, Gouy-Chapman interface
    library.py       curated food-relevant AMPs with modification handling
  features/
    build.py         the speciation × peptide join; hypotheses H1–H5
  data/
    dbaasp.py        ingestion with experimental-condition capture + coverage audit
  models/          ML pipeline
  viz/             figures

scripts/
  setup_cluster_env.sh   quota-aware environment setup
  verify_sequences.py    Gate 1
  audit_data.py          Gate 2
  slurm/                 job scripts

tests/             142 tests, all hermetic (no network)
paper/             manuscript sources and figures
```

---

## Scientific validation

The solver is pinned to independently derivable values, not smoke-tested:

- Monoprotic speciation reproduces Henderson–Hasselbalch to 1e-10.
- Free pH matches the **exact** weak-acid quadratic to 1e-6 (the usual textbook
  approximation `0.5(pKa − log C)` drifts ~0.03 units at 1 mM; the solver does not).
- Triprotic citric acid matches explicit cumulative-constant speciation to 1e-9.
- Conditional pKa of acetic acid at I = 0.1 M lands within 0.05 of the measured 4.56.
- Buffer capacity peaks at pH = pKa with maximum 0.5757·C, the analytical value.
- Nisin A carries +3.4 at pH 7 with pI > 8.5, both matching literature.

Two cases standard calculators get wrong, handled explicitly:

- **Nisin's lanthionine-bridged cysteines** are not ionizable. Treating them as free
  thiols adds five spurious negative charges above pH 8.5.
- **ε-poly-L-lysine** is polymerised through the ε-amino and α-carboxyl groups, so
  the free groups are α-amino (pKa ≈ 9.0), not lysine side chains (pKa 10.5), and 29
  of 30 ε-amino groups are consumed. The naive treatment is off by >5 charge units.

### Built-in controls

| Peptide | Role | Why |
|---|---|---|
| nisin A vs nisin Z | Natural single-residue experiment | Differ **only** at position 27 (His→Asn); isolates one histidine's contribution |
| clavanin A | Positive control | 4 His, largest charge swing in the library |
| melittin, indolicidin | Negative control | No His/Asp/Glu; charge nearly flat across food pH |

---

## Modelling strategy

### The ablation is the experiment

| Ablation row | Question it answers | n features |
|---|---|---|
| `peptide_only` | How much is explained by the peptide alone? | 11 |
| `peptide_plus_pH` | Does raw pH add anything? | 12 |
| `peptide_charge_no_acid` | Peptide + charge + environment, **no acid** | 25 |
| `acid_naive` | Base + acid, computed the way the literature does | **28** |
| `acid_corrected` | Base + acid, activity-corrected | **28** |
| `full_speciation` | Richer speciation description | 39 |
| `full_speciation_plus_interaction` | Do cross terms H1–H5 earn their place? | 46 |

`acid_naive` vs `acid_corrected` is **feature-count matched on an identical
base**, differing only in whether undissociated acid was computed with
thermodynamic or conditional pKₐ. Any difference is attributable to the
chemistry and nothing else.

This matters because an earlier design was not matched — it bundled the
peptide-charge and environment blocks into the "speciation" arm — and a null
control (synthetic target with *no* acid dependence) still reported a ~30%
"improvement from speciation". `scripts/experiment_activity_correction.py`
runs that null control as a standing guard.

Comparisons are **paired across identical folds**, not judged by eyeballing two
aggregate RMSEs.

### The main finding, and it is partly negative

Run `python scripts/experiment_activity_correction.py` to reproduce:

| | ML prediction | Mechanistic inference |
|---|---|---|
| Does activity correction help? | **No** | **Yes, substantially** |
| Evidence | corrected vs naive features correlate at r = 0.997; ΔRMSE ≈ 0 under both interpolation and ionic-strength extrapolation | fit quality identical (R² 0.995 vs 0.994), but parameters are biased |
| Why | the correction is a smooth function of pH and ionic strength, which the model already has, so it reconstructs it implicitly | a fixed-form model cannot absorb a scale error into a free coefficient |
| Consequence | — | inhibitory undissociated-acid concentration off by **+25%**; fitted synergy strength understated by **28%** |

So the paper's claim is **not** "our features predict better". It is that the
quantity the food-microbiology literature actually reports — the undissociated
acid concentration at which inhibition occurs — is systematically biased when
computed with thermodynamic pKₐ, and that bias propagates into every derived
mechanistic parameter *invisibly*, because goodness-of-fit gives no warning.

That is a stronger and more defensible claim than a marginal RMSE win, and it
survives the obvious reviewer objection ("couldn't a flexible model just learn
this?") because the answer is yes, it can — and we show it does.

Splits are grouped by peptide sequence cluster and by target organism. Random
splits would leak near-duplicate peptides between train and test and inflate scores,
which is a recurring problem in published AMP ML work.

---

## Status

- [x] Speciation solver, validated
- [x] Peptide ionization, validated
- [x] Feature layer with explicit hypotheses
- [x] Data ingestion + coverage audit
- [x] Cluster environment and Slurm pipeline
- [ ] **Gate 1 & 2 — pending cluster run**
- [ ] ML pipeline (strategy depends on the Gate 2 verdict)
- [ ] Manuscript figures
- [ ] Manuscript

## License

MIT.
