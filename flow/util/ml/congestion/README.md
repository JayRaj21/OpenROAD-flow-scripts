# Thermal, IR-drop and electromigration research on ORFS designs

This folder is both a research result and a demo. The full dated record is
[DESIGN_RUNS.md](DESIGN_RUNS.md), newest first. Later entries correct earlier
ones. Start with "2026-11-30 — Current state" (it has a "Do not quote" list),
then the newer entries above it. The top of that file is out of date.

## What this is

Three research tracks on designs routed with OpenROAD-flow-scripts (ORFS):

- **Thermal prediction.** Can a small model predict the heat map that the
  HotSpot simulator would give for a placed design?
- **IR-drop prediction.** IR drop is the voltage lost in the power grid. Can a
  model predict where it is worst?
- **Electromigration (EM) screening.** EM is the slow wear of metal that carries
  high current density (current per cross-section area, J). Which power-grid
  wires and vias are the most stressed?

There is also earlier congestion (routing crowding) work, and a placement
feedback loop that failed its test and was never built.

**What this is not.** It is not signoff. It gives no lifetimes. Nothing was
compared with a measured chip. Thermal and IR-drop labels come from simulators
(HotSpot, and OpenROAD's PDNSim). The thermal models predict relative patterns,
not temperatures in degrees.

**You cannot run the demo from git alone.** The data, results and trained models
are not published. Rebuilding them needs Docker and many hours, and the saved
raw-input model has no training record to rebuild it from.

## Words used here

| Word | Meaning |
|---|---|
| HotSpot | An external heat simulator. It makes the thermal labels. |
| PDNSim | OpenROAD's power-grid analysis (`analyze_power_grid`). |
| Power estimate | Cell area weighted by cell type, scaled to a fixed 10 W/mm^2. It is not a power analysis. HotSpot gets this same map. (The weighting was missing on seven designs until 2026-12-03; fixed, data and results rerun.) |
| Blur | A Gaussian smoothing of an input map. It needs no training. |
| U-Net, FNO | Two kinds of neural network. |
| Error | Mean squared error against the simulator's map. Lower is better. |
| Rescaled | Each predicted map is stretched to 0..1 before scoring. |
| Family test | All versions of one circuit are removed from training, then scored. |

## Status

| Tools | Status | Main entry points |
|---|---|---|
| EM ranking and reports | Working on nangate45 and sky130hd. Relative ranking only. | `reliability/` |
| sky130hd current-limit comparison | Working, but the answer depends on stated conditions. | `reliability/em_ranking.py` |
| Thermal train, predict, report (default raw inputs) | Runs. The saved model is worse than a plain blur of the power estimate on all 30 designs (rescaled). | `training/train_thermal.py`, `inference/` |
| Thermal power-estimate input (`--inputs power`) | Experimental. Failed the test for becoming the default. | same, plus `data_collection/extract_power_estimate.py` |
| FNO (`--arch fno`) | Experimental. The decision was to stay on U-Net. | `models/fno.py` |
| IR-drop train, predict, report | Experimental. Not shown to beat simple baselines. | `training/train_irdrop.py`, `inference/*irdrop*.py` |
| Placement feedback loop | Failed its test (the gate). The loop was not built. | `loop/` |
| Congestion models and pipeline | Not examined in recent work. Some scripts are broken (see below). | `training/train_unet.py`, `train_gnn.py`, `pipeline/` |
| Experiment scripts | Research harnesses for the findings below. | `training/*_eval.py`, `arch_sweep.py`, `diagnose_thermal.py` |

Known broken, found while writing this file:

- `run_pipeline.sh` calls `train_classical.py`, `train_swin.py` and
  `train_diffusion.py`, which do not exist.
- `inference/evaluate.py` fails on import (`No module named 'swin'`).
  `predict.py --model swin` imports the same missing module.
- `pipeline/run_pipeline.py` stops at once. It takes `flow/util` to be `flow/`.

## One-command demo

`research.py` calls the existing tools; it does not replace them. From `flow/`:

```bash
python3 util/ml/congestion/research.py list                            # what exists for which design
python3 util/ml/congestion/research.py demo --design nangate45/gcd     # one page: thermal, IR drop, EM
python3 util/ml/congestion/research.py em --design sky130hd/gcd        # one section, printed (also thermal, irdrop)
python3 util/ml/congestion/research.py serve --design nangate45/gcd    # if the page's links do not open
```

Each section of the page gives one headline, its pictures and tables, and at
most four points to read with it; the rest is folded under "More detail".

Some browsers cannot read hidden folders (snap Firefox, for a checkout under
`~/.treehouse`): the page then opens from a copy and its links lead nowhere.
`serve` prints an address that works. It serves the experiments folder to this
machine only (127.0.0.1, port 8765 or a free one) until Ctrl+C. It builds
nothing, so run `demo` first.

The page is written to `experiments/demo/<platform>_<design>/index.html`, in a
few seconds, from stored results. It writes nowhere else and refuses a folder it
did not make. EM needs an existing ranking, or `--run-docker` to make one under
the demo folder. IR drop shows no model prediction, because no IR-drop model file
exists here: it shows PDNSim's map, a blur of where the cells are, and stored
scores. Say with it: on `nangate45/gcd` and `sky130hd/gcd` a constant guess
scores closer than either IR-drop network.

## Fix advice (sky130hd only, advice only)

```bash
python3 util/ml/congestion/reliability/em_advise.py --dir util/ml/congestion/experiments/em/sky130hd_aes_base \
    --flow-dir <flow folder of the checkout that built the design>
```

Writes `advice.html` beside the run: the most stressed wires and vias grouped by
cause, fixes and fallbacks, what must not get worse, and what cannot be judged.
It changes no design and **no recommendation has been tried**.

## One standalone PDF

```bash
python3 util/ml/congestion/report_pdf.py                      # experiments/report/research_summary.pdf
python3 util/ml/congestion/report_pdf.py --author "Name"      # no name is printed unless given
```

Tables and pictures come from the stored results; the study-level findings are
typed in the script from the dev log. IR drop: compare like with like. Scored as
produced, each network is closer than a constant guess on 14 of 30 designs; the
"5 and 6 of 30" figure sets stretched network maps against an unstretched
constant.

## Demo path

The longer path, report by report. All commands are run from `flow/`. They read stored results and write only report
pages. They need the `data/`, `experiments/` and `checkpoints/` folders.

```bash
C=util/ml/congestion
```

**1. EM overview (nangate45: gcd, ibex, swerv).**

```bash
python3 $C/reliability/em_overview.py --out $C/experiments/em/overview.html
```

Shows limits first, then checks, current density, worst wires and vias,
temperature scenarios and supply what-ifs.
Say: "This ranks wires within one design. It gives no lifetimes and is not
signoff. Where power enters is an assumption, and it changes the list."

**2. sky130hd current limits.** Open
`$C/experiments/em/sky130hd_gcd_base/report.html`, then
`sky130hd_aes_base/report.html` next to it.

Shows each wire and via against the technology file's DC limits, with the
conditions beside the headline.
Say: "With PDNSim's supply, default activity, limits at 90 C and via limits read
per cut, nothing is over. At an estimated 105 C (in some or all of the assumed
constants), or with via limits per array, gcd, aes and jpeg have units over.
The current-balance check could only be computed for gcd (it passed); for the
other four the circuit solve was refused."

**3. Thermal comparison.**

```bash
python3 $C/inference/compare_thermal_report.py \
    --out $C/experiments/thermal_compare_report.html
```

This one is not just a page of stored results: it loads both checkpoints, runs
them, and needs `torch`. It shows HotSpot beside the saved raw-input model, a power-input model and a plain
blur.
Say: "Do not read the power-input model's numbers on this page as evidence: they
depend heavily on which epoch was kept, chosen on four designs. What holds is
that the blur beats the saved model on all 30 designs. HotSpot was given the same
map that the power-input model and the blur use."

**4. The follow-up that reverses the hope.** Open
`$C/experiments/family_holdout_report.html`.

Say: "On circuits with no relative in training, the network did not beat the
blur or a linear model. It is not the default. Its numbers were reproduced by an
independent reviewer on 2026-12-03."

**5. IR-drop.** Open `$C/experiments/input_norm_eval_report.html` (IR-drop
section). The blur comparison is not on this page; it is in the DESIGN_RUNS.md
entry "2026-11-02 (later)".

Say: "No model clearly beats a simple blur, and none is shown to beat a constant
guess. That is a finding, not a missing step."

Do not run `run_thermal_demo.sh` during a demo. It trains a model and
**overwrites** `checkpoints/thermal_best.pt`, the "saved model" in step 3.
`experiments/bakeoff_report.html` is outdated (its blur comparisons are wrong).

## How to run each tool

### What was checked for this file

| Mark | Meaning |
|---|---|
| ran | Run for this README, with output sent to a scratch folder. |
| help | Only `--help` (or `bash -n`) was run. |
| not run | Not run for this README. |

All 14 `tests/test_*.py` files passed (2 tests skipped). The shell scripts
(`run_*.sh`, `data_collection/`, `loop/`) pass `bash -n`.

```bash
for t in util/ml/congestion/tests/test_*.py; do python3 "$t"; done   # ran
python3 util/ml/congestion/loop/test_gate.py                         # not run
```

### Prerequisites

- Routed designs under `flow/results/<platform>/<design>/base/`.
- Docker image `openroad/orfs-ml:latest` (OpenROAD, HotSpot, ML packages), for
  extraction. HotSpot's version is not pinned in the Dockerfile. Build (not run), from `flow/`:
  `docker build -t openroad/orfs-ml:latest util/ml/`
- Host Python with `numpy`, `scipy`, `matplotlib`; `torch` for the models.
- Trained models under `checkpoints/`. They are not in git.

### Electromigration

Order: extract, rank, compare, overview. Example for one nangate45 design:

```bash
R=$C/reliability; E=$C/experiments/em
python3 $R/extract_em_segments.py --design nangate45/ibex                   # help; needs Docker
python3 $R/extract_em_segments.py --design nangate45/ibex --supply nopin    # help
python3 $R/extract_em_segments.py --design nangate45/ibex --supply quad     # help
for s in "" _nopin _quad; do
  python3 $R/em_ranking.py --dir $E/nangate45_ibex_base$s                   # ran on other folders
done
python3 $R/em_compare.py --dirs $E/nangate45_ibex_base \
    $E/nangate45_ibex_base_nopin $E/nangate45_ibex_base_quad \
    --out $E/compare_ibex_supply                                            # ran on gcd activity folders
python3 $R/em_overview.py --out $E/overview.html                            # ran
```

| Step | Output |
|---|---|
| Extract | A folder `experiments/em/<platform>_<design>_<tag>...` with PDNSim currents, grid geometry and the circuit solve |
| Rank | `report.html` and `ranking.json` in that folder |
| Compare | `compare.html` and `compare.json`; the first `--dirs` folder is the reference |
| Overview | One HTML page. By default it needs gcd, ibex and swerv base rankings and `compare_<design>_supply` folders. |

Ranking also needs the design's thermal label,
`data/<platform>_<design>_<tag>_thermal_labels.npz` (for the temperature
pattern). gcd has no power pin, so `--supply nopin` is refused for it.

Main options:

| Option | Meaning |
|---|---|
| `--net VSS` | Analyse the ground grid. Default is VDD. |
| `--activity-scale S` | Multiply input-port switching activity. Not a real workload. |
| `--supply design\|nopin\|quad\|bumps` | Where power enters. All but `design` are what-ifs. |
| `--bump-pitch P --bump-size S` | Whole micrometres, with `--supply bumps`. |
| `--bump-interval N` | Passed to PDNSim. `1` keeps every bump site on the die. |
| `--tag`, `--out-dir` | Result variant (default `base`) and output folder. |
| `em_ranking.py --t-base`, `--labels` | Base temperature (default 105 C), label file. |

Platforms are **nangate45** and **sky130hd** only. sky130hd differs:

- A generated "stub" library gives zero power to cells with no power data (tap,
  filler). Without it the circuit export fails.
- The circuit solve can be refused (a few negative loads). The balance check A2
  then reads "not computed". It is never counted as a pass.
- PDNSim's report lists no cell-pin rows, so the pin-link check A1b is not
  computed.
- The report adds a comparison with the technology file's current limits.
- No `setRC` file is used.
- Only as-designed VDD runs are recorded in the log for sky130hd. The overview
  page does not include it.

### Thermal

```bash
# extraction (help only; needs Docker; writes into data/)
OR_IMAGE=openroad/orfs-ml:latest bash $C/data_collection/extract_thermal_batch.sh
python3 $C/data_collection/extract_power_estimate.py --backfill          # help

# training (help only)
python3 $C/training/train_thermal.py --epochs 200                        # raw inputs
python3 $C/training/train_thermal.py --inputs power --seed 0 --epochs 200

# inference and reports
python3 $C/inference/predict_thermal.py \
    --features $C/data/nangate45_gcd_base_features.npz \
    --checkpoint $C/checkpoints/power/thermal_best.pt --out predicted.npz   # ran
python3 $C/inference/visualize_thermal.py \
    --checkpoint $C/checkpoints/thermal_best.pt --out thermal_report.html   # ran
python3 $C/inference/compare_thermal_report.py                              # ran
bash $C/run_thermal_demo.sh --help                                          # help
```

- Training writes to `checkpoints/`, or `checkpoints/power/` with
  `--inputs power`. It overwrites a model of the same kind.
- Prediction writes a relative map in 0..1. It is not in degrees.
- A power model needs `<name>_power_estimate.npz`. `run_thermal_demo.sh` and the
  batch extractor do not make it; use `extract_power_estimate.py`.
- `predict_thermal.py --odb <3_place.odb>` takes a container path (not run).
- `visualize_thermal.py` labels gf180, ihp-sg13g2 and sky130hs designs as
  sky130hd in its filter. It shows relative maps only (each stretched to its own
  range); its scores include designs used for training. The temperatures printed
  for the reference are HotSpot label values, which are not realistic.
- Family test: `training/family_holdout_eval.py --stage gate|train|analyze`
  (help). Power-map experiment: `training/power_input_eval.py` (help).

### IR-drop

```bash
bash $C/data_collection/extract_irdrop_batch.sh                  # not run (bash -n); Docker
python3 $C/training/train_irdrop.py                              # help
python3 $C/inference/predict_irdrop.py --help                    # help
python3 $C/inference/visualize_irdrop.py --help                  # help
```

Extraction uses PDNSim and needs `6_final.odb` and `6_final.spef`. No IR-drop
checkpoint exists on this machine, so train before predicting.

### Placement loop and congestion

`loop/run_gate.sh` (`--dry-run` available; `bash -n` only) repeats the failed
gate. It takes hours. The congestion scripts (`extract_existing.sh`,
`batch_run.sh`, `train_unet.py`, `train_gnn.py`, `predict.py`) were not run. The
congestion label files they need are not in `data/` on this machine.

## Findings

Evidence strength:

- **Reviewed**: an independent reviewer checked or recomputed it. Fixes made
  after a review were often checked only by the author.
- **Author only**: tests and the author. No independent review.
- **Single run**: one training run or one layout per setting.

Entry names below are headings in DESIGN_RUNS.md, shortened.

### Thermal

Targets are scaled 0..1 per design. "Score" says how error was measured:
**unscaled** is MSE on the output as produced, **rescaled** stretches each
prediction to 0..1 first, and **x1000** is rescaled MSE times 1000. Medians.

| Question | Answer | Score | Evidence | Entry |
|---|---|---|---|---|
| Does FNO beat the U-Net? | At first yes, with raw inputs. Under equal rescaling the error lead is not shown. | unscaled, then rescaled | Reviewed | 2026-10-01 (later); 2026-11-03 Symmetric result |
| Does normalising inputs matter? | Yes for the U-Net (0.0422 to 0.0146 with added blur channels). FNO's lead goes away. | unscaled | Reviewed | 2026-11-04 Input-normalisation result |
| Should production switch to FNO? | No. One gate failed narrowly. | unscaled | Reviewed | 2026-10-02 (latest) FNO readiness |
| Do the networks beat simple methods without the power map? | No. On unnormalised inputs both were worse than a per-design-normalised linear model (0.0127, before the weighting fix, not rerun). With normalised inputs they were not shown to differ, and the linear model still had the lowest median. | rescaled | Reviewed | 2026-11-03 Symmetric result; 2026-11-04 |
| Was the first blur baseline fair? | No, it was mis-scaled. Claims built on it are withdrawn. | unscaled | Reviewed | 2026-11-02 (later) diagnostics |
| Does the power estimate help? | Yes, for all four setups tested. | unscaled | Reviewed | 2026-11-30 result and review |
| Then do networks beat a blur of it? | Not shown overall. Exploratory split: blur better on 14 full-grid designs, networks better on 16 coarse-grid ones. | rescaled | Reviewed; split is post hoc | 2026-11-30 (review) |
| Where does the gain come from? | Mostly from the map, which is HotSpot's own input (about 20 to about 2 on 5 designs, before the weighting fix). | x1000 | Reviewer's own control runs, not rerun | 2026-11-30 (integration review) |
| Is the power-map model better in a single before-and-after run? | **Cannot be said.** Its score depends on which epoch is kept, chosen on 4 designs: 1.8 before the weighting fix, 4.9 after (blur 4.6), and 1.85 for the same run's last epoch. Do not quote any of these. | x1000 | Reviewed | 2026-12-03 cell-weighting rerun |
| Should the power U-Net be the default? | **No.** Family test: network 4.2, blur 2.7, linear 2.7 (3.9 before the weighting fix; same decision). | x1000 | Reviewed 2026-12-03 | 2026-12-03 cell-weighting rerun |

The blur is suggested as the quick HotSpot estimate. No blur predictor was added
to the production scripts. The choice between the blur and the linear model was
not tested. In the earlier power-map experiment, a network had about half the
blur's error on the 16 coarse-grid designs. In the family test the two were about
level there (7.7 and 6.7 after the weighting fix).

### IR-drop and placement loop

| Question | Answer | Evidence | Entry |
|---|---|---|---|
| Does another architecture beat the U-Net on IR-drop? | Not shown. | Reviewed (per commit d48984659; not recorded in the log) | 2026-10-01 (irdrop later) |
| Do the models beat a simple blur? | **No model clearly does.** The earlier large error win came from a mis-scaled blur. Calibrated, the U-Net wins 17 of 30 (p=0.64), and blur matches or beats the models on rank order. | Reviewer's own recomputation | 2026-11-02 (later) |
| Do they beat a constant? | Not shown. | Reviewed | 2026-11-03 Symmetric; 2026-11-04 |
| Does input normalisation help IR-drop? | No demonstrated effect. | Reviewed | 2026-11-04 |
| Can the thermal model steer placement density? | **FAIL** on all three criteria. On aes and ibex even HotSpot did not respond in a steady order. A blur of cell density ranked variants better than the model. | Pre-set rules; tooling reviewed; single seed, 4 designs | 2026-09-26 Stage B gate |

### Electromigration

| Question | Answer | Evidence | Entry |
|---|---|---|---|
| Can wires and vias be ranked? | Yes, as a relative ranking by J. Via currents match real vias. | Reviewed twice | 2026-12-01 result |
| Are cell-pin links covered? | No. The largest omitted link carried 111% (gcd) and 99.9% (ibex) of the busiest ranked metal1 wire piece's current (as-designed VDD only). | Reviewer's one-off | 2026-12-01 result |
| Does input activity change the order? | Little on gcd and ibex (order agreement at least 0.94). | Reviewed | 2026-12-02 ground network, activity, swerv |
| Does the supply layout change it? | **A lot** on ibex and swerv (table below). | Reviewed | 2026-12-02 supply-layout sensitivity |
| Do via currents balance, with direction? | Yes on all 14 nangate45 runs (0.99995 to 1.00007). It reuses PDNSim's circuit, so it is not independent of PDNSim. Its 5% per-via limit was chosen after seeing the data. | Reviewed | 2026-12-02 signed conservation check |
| What does bump spacing do? (first scan) | **Could not be measured.** PDNSim kept different numbers of bumps in different places. | Reviewed | 2026-12-02 bump-pitch scan |
| Same, every bump site kept | swerv: worst drop rose and top-10 retention fell at wider spacing. ibex: no such pattern. These are observations on 8 runs, not an effect of spacing. | Reviewed; one layout per spacing | 2026-12-02 every site kept |

How many of the 10 worst units (wires / vias) stay in the top 10 under another
supply:

| Design | Pin removed | Points near quarter centres |
|---|---|---|
| gcd | not possible (no pin) | 9 / 10 (the four points collapse to two; gcd's grid offers only 12 supply points) |
| ibex | 4 / 1 | 7 / 2 |
| swerv | 1 / 0 | 0 / 0 |

"Pin removed" is an extreme case: a single bump in one corner on ibex, three
bumps on swerv. Do not read it as typical. Vias tie in stacks of three, which
exaggerates "kept in top 10": under the quarter points on ibex, 6 of the 10 worst
vias moved only to ranks 11-20.

### sky130hd current limits

Entry: "2026-12-02 (result) — sky130hd current-limit comparison". Evidence:
reviewed (usage figures and matching); the 105 C and per-array rows were added
after review and checked only by tests and the author. VDD, as designed, default
activity, `DCCURRENTDENSITY AVERAGE` limits at 90 C, via limits read per cut.

| | gcd | ibex | aes | riscv32i | jpeg |
|---|---|---|---|---|---|
| Largest usage (a met4-met5 via) | 59.4% | 5.1% | 74.9% | 6.6% | 48.7% |
| Units at 50% or more | 3 | 0 | 95 | 0 | 0 |
| Balance check A2 | pass | not computed | not computed | not computed | not computed |
| ESTIMATE at 105 C: combinations of 6 with something over | 5 | 0 | 6 | 0 | 3 |
| Vias over, if the limit were per via array | 1 | 0 | 311 | 0 | 21 |

**Under these conditions nothing is over. That does not survive changing them.**

- The 105 C row scales the limit with Black's equation, the usual EM lifetime
  formula. It is not in the technology file. The 6 combinations are 3 activation
  energies times 2 current exponents. Power comes from a 25 C library.
- At 125 C every design has at least one combination with something over. Values
  above 1000% there are long extrapolations.
- "Per cut" is read from the file's comment. It was not confirmed elsewhere.
- met5 is not compared: every met5 node is a supply point. So met4-met5 via
  currents reflect only the load below each via.
- On gcd, aes, riscv32i and jpeg the worst via was matched by a fallback rule (row
  end offset from the via). The review verified the rule against the netlist.
- li1 has no limit. Some other layers had nothing to compare; reports list them.
- The limit parser cannot read the gf180 or ihp-sg13g2 technology files.
- via3 and via4 resistances look low and are unverified.

## Reproducibility

In git: code, tests, DESIGN_RUNS.md and this file.

Only on this machine (ignored by `.gitignore`):

| Item | What it is | To regenerate (not run) |
|---|---|---|
| `flow/results/` | Routed designs | Run ORFS `make` for each design. The thermal set has 30 designs on 6 platforms. |
| `data/*.npz` | Features, thermal and IR-drop labels, power estimates | The two batch extractors, then `--backfill`. Regenerating the 90 files took about 4.5 hours of running time (mostly HotSpot). Routing the 18 designs added on 2026-09-16 took about 3.2 hours. |
| `checkpoints/` | Trained models | `train_thermal.py`. A reviewer found the seeded power model reproduces exactly. The saved raw model has no training record. |
| `experiments/` | Result JSON, HTML reports, EM folders | Rerun each experiment's stages; EM as above. |

The routing log notes that the built-in copy of `flow/` in the
`openroad/orfs:latest` image can be older than the checkout (see "2026-09-16 (later) — 30-design real routed dataset").

Some report text is **fixed in the code** and goes stale if a design is
re-routed. Examples: the 111% and 99.9% pin-link figures, the reviewer's
0.1% / 1.8% solve comparison, the via-resistance rerun figures (59.4% to 56.9%,
74.9% to 67.5%), the antenna-diode explanation, and the overview's "single bump"
and "three bumps" wording.

## Limits: what not to claim

**Thermal**
- Nothing about real chip heating or temperatures in degrees. Labels are HotSpot
  fed a weighted-area map at a fixed power density.
- Do not say: "the U-Net ties blur", "FNO beats blur", or "FNO beats the U-Net"
  without its conditions.
- Do not use the 5-design result as proof for unfamiliar circuits.
- 30 designs from 9 circuit families. They are not independent.
- Cell-type weighting was missing on 7 of them until 2026-12-03 (3 ihp-sg13g2
  designs badly, 4 ibex builds by one cell). Older numbers in the log use the old data.

**IR-drop**
- Do not say the models beat blur decisively. That claim was withdrawn.
- "Not shown to differ" does not mean "equal". The test has little power.
- Maps are relative within a design.

**Electromigration**
- No lifetimes in years, no signoff. Do not compare lifetimes across designs, or
  wires with vias.
- Supply is PDNSim's model, not a real pad or bump layout.
- Loads are default switching activity, not simulated activity.
- Cell-pin links, cell metal, signal and clock nets are not checked.
- DC average only: no AC/RMS limits, no Blech (short-length) effect, no uneven
  current within a via array.
- "Nothing over the limit" does not mean safe.

## Open items and next steps

Planned, **not done**:

1. A review of the whole branch.

Other ideas from the log, none started:

- EM: include the grid-to-cell-pin links; model the Blech effect.
- IR-drop: the log says the limit is likely the labels or inputs (power and
  power-grid information), not input scaling. The label files already hold an
  area-based `current_density_proxy` that the models do not take as input.
- Thermal: check that OpenROAD can give per-cell power for better labels, then
  retest whether a network is needed at all.
- The family test has no independent review. The XGBoost comparison never ran.
