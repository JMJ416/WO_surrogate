# A Machine-Learning Surrogate of WOFOST for Parameter Estimation under Temperature Change

Jaemin Jeong · MSc Plant Science · Wageningen University & Research  
AIN30306 — Artificial Intelligence in Science and Engineering · PA3

[Final report](Report-Assignment-PA3.pdf) · [Presentation](jjm_pres_v1.pptx) · [Notebooks](../notebooks/) · [Recorded results](../results/)

TSUM2 is the thermal time a winter wheat cultivar requires from flowering to maturity. WOFOST advances in daily steps, so neighboring TSUM2 values often yield the same maturity date. The experiment keeps the maximum likelihood search over 100 equally spaced candidates fixed and replaces the seasonal simulations inside that search with predictions of eight crop attributes.

**Five of 15 full-range surrogates met the mean absolute error (MAE) target of 10 °C·d.** After training, multilayer perceptrons (MLPs) using seasonal summaries and learned daily features accelerated estimation by **6,602×** and **4,962×**, respectively. Including simulation and fitting costs, the projected break-even points were 410 and 733 environments. The 300 test environments measure accuracy and timing. The number of future calibrations varies independently.

## Choose a starting point

Run commands and analysis blocks from the **repository root**, the directory containing `requirements.txt`, `data/`, `notebooks/` and `results/`. This README lives in `docs/`. For the course submission, use `Assignment-PA3/` as the root and `notebook/` for the notebooks.

| Goal | Start here | Inputs |
|---|---|---|
| Verify Tables I–II without retraining | Section 1 | Reference CSVs and Python standard library |
| Reproduce the additional analyses | Sections 1 and 5, in order | Reference exports, Part 1 simulation ZIP and NumPy |
| Locate Figures 1–6 | Section 4 | Report, presentation and corresponding data |
| Check the pipeline on synthetic inputs | Sections 2–3 | Three notebooks in marking mode |
| Regenerate all simulations and models | Part 1 | Prepared input ZIP |
| Train from saved simulations | Part 2 | Simulation ZIP |
| Evaluate saved models | Part 3 | Simulation ZIP and matching fitted model ZIP |

## 1. Reproduce Tables I and II

Run the Python blocks in **one session**. This first block verifies all 300 estimates per method against [summary_same.csv](../results/summary_same.csv) and computes the mean of eight output-specific normalized root mean squared errors (RMSEs). Table II uses the unrounded components from [costs.csv](../results/costs.csv). The WOFOST reference uses the Python Crop Simulation Environment (PCSE).
```python
from pathlib import Path
from statistics import mean
from math import ceil, isclose
import csv, json

root = Path("results")
simulation = Path("data/wofost_ts_tsum2.zip")
cfg = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))
def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

summary = read("summary_same.csv")
estimates = read("estimates.csv")
attributes = read("attribute_scores.csv")
ref = next(x for x in summary if x["form"] == "pcse")
models = [x for x in summary if x["form"].endswith("_full")]
tol = cfg["TOLERANCE"]
assert len(estimates) == 300 and len(models) == 15 and not cfg["marking_mode"]
assert len({e["env"] for e in estimates}) == 300
def errors(key):
    return [abs(float(e[key]) - float(e["true"])) for e in estimates]

print("Table I | method, mean normalized RMSE, MAE (°C·d), within tolerance")
for row in [ref] + models:
    form, reg = row["form"], row["regressor"]
    key = "pcse" if form == "pcse" else f"{form}__{reg}__same"
    err = errors(key)
    mae, share = mean(err), mean(e <= tol for e in err)
    assert isclose(mae, float(row["mean_abs_error"]), abs_tol=1e-8)
    assert isclose(share, float(row["within_tolerance"]), abs_tol=1e-8)
    if form == "pcse":
        print(f"WOFOST reference: MAE {mae:.2f}, within tolerance {share:.0%}")
        continue
    scores = [float(x["rmse_by_sigma"]) for x in attributes
              if (x["form"], x["regressor"]) == (form, reg)]
    assert len(scores) == 8
    assert isclose(mean(scores), float(row["attribute_rmse_by_sigma"]), rel_tol=1e-6)
    print(f"{row['method']:22} {mean(scores):.3f} {mae:7.2f} {share:4.0%}")

print("Table II | method, initial s, s/environment, speedup, break-even environments")
base = cfg["PCSE_SECONDS_PER_ENV"]
cost = {(r["form"], r["regressor"]): r for r in read("costs.csv")}
times = {}
for row in models:
    key = row["form"], row["regressor"]
    c = cost[key]
    initial = sum(float(c[k]) for k in
                  ("train_pcse_runs", "train_encoder", "train_encoding", "train_regressor"))
    elapsed = float(c["env_encoding"]) + float(c["env_estimation_same"])
    assert isclose(initial, float(row["train_seconds"]))
    assert isclose(elapsed, float(row["env_seconds"]))
    if float(row["mean_abs_error"]) <= tol:
        count = ceil(initial / (base - elapsed)) if elapsed < base else float("inf")
        times[key] = (count, initial, elapsed)
for (form, reg), (count, initial, elapsed) in sorted(times.items(), key=lambda x: x[1][0]):
    ratio = base / elapsed
    speed = f"{ratio:,.0f}" if ratio >= 10 else f"{ratio:.2f}"
    print(f"{form:14} {reg:3} {initial:,.0f} {elapsed:.4f} {speed}× {count:,}")
```


The suffix `_full` identifies the main experiment. Unsuffixed surrogate rows belong to the supplementary temperature-band holdout. `none` uses TSUM2 alone, `summary` uses seasonal means and standard deviations, and `ts` uses a one-dimensional residual network. The image encodings are recurrence plots (`rp`), Gramian angular summation fields (`gasf`) and Markov transition fields (`mtf`). The regressors are random forest (`rf`), support vector regression (`svr`) and multilayer perceptron (`mlp`). The three image–forest combinations were excluded.

## 2. Prepare the environment and data

Use 64-bit CPython 3.12.3 in a clean virtual environment. The pins specify a reconstruction environment. PCSE 6.0.12 and scikit-learn 1.9.1 are recorded in the simulation configuration and serialized forest, respectively. The other pins are selected for reproducibility because the original machine's complete package export was unavailable.

From the project root, run the following in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m jupyterlab
```

On Linux, use `python3.12 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`. Select the virtual environment's Python kernel. Part 2 uses CUDA when available and falls back to CPU. Full training is computationally intensive. The first run of Part 2 requires internet access for the ImageNet ResNet-50 weights unless already cached.

**Paths.** Launch JupyterLab at the project root and open the notebooks under `notebooks/`. Confirm that `import pathlib; print(pathlib.Path.cwd())` in the kernel is the notebook directory. Set `LOCAL_DATA_DIR = "../data"` in all three input cells. Leave the ZIPs compressed. The working directory receives the outputs. For the course archive, use `LOCAL_DATA_DIR = "."` if the ZIPs sit beside the notebooks, or supply an absolute directory.

| File | Origin and contents |
|---|---|
| `wofost_input_tsum2.zip` | Prepared project input for Part 1. Contains the soil, site and cultivar files, environment metadata and 2,760 daily weather series. |
| `wofost_ts_tsum2.zip` | Supplied Part 1 output, identical to the original `wofost_ts_tsum2_20261130_131836.zip` recorded in [config.json](../results/config.json). |
| `wofost_ts_tsum2_final_surrogates.zip` | Generated by Part 2, about 738 MB. Only load trusted model archives because Part 3 deserializes joblib objects. |

The prepared input uses the Wageningen weather series from the [AgMIP wheat benchmark](https://doi.org/10.18174/odjar.v1i1.14746). The [WOFOST model description](https://edepot.wur.nl/522204) documents crop development. Part 1 starts from the prepared weather archive. For a code-only checkout, obtain the project ZIPs from the accompanying data distribution or the author. The public benchmark supplies the underlying data, whereas the project archive includes the sampled temperature shifts and PCSE-ready files.

SHA-256 checksums for the two supplied inputs, before any local rerun (PowerShell: `Get-FileHash -Algorithm SHA256 .\data\*.zip`).

```text
48e1defa7908aaa0d75f5470534f066828bcb37a0ad4140c8d27e88079307864  wofost_input_tsum2.zip
78c11eda9cb71baf7eb1bbd6ace546ed67f9930940d10cbfca91138349827dfe  wofost_ts_tsum2.zip
```

## 3. Run the experiment

For reported results, explicitly set **`marking_mode = False` in all three notebooks** before running. The supplied Part 1 file defaults to False and Parts 2–3 default to True. The live flag in the first setup cell controls execution. Saved outputs show the original full run. In marking mode each notebook uses synthetic inputs independently and skips saving the full experiment ZIP. For each part, use **Restart Kernel and Run All Cells** after changing settings. A fresh kernel prevents a previously loaded ZIP from being reused. Use a separate working copy to preserve saved notebook outputs.

1. **Simulate** — `wofost_sim_tsum2.ipynb`. In Section 0-2 set `INPUT_ZIP = "wofost_input_tsum2.zip"`. The notebook writes `wofost_ts_tsum2_YYYYMMDD_HHMMSS.zip`. For a new run, set `TS_ZIP` in both subsequent notebooks to that exact filename. For the supplied simulations, leave `TS_ZIP = "wofost_ts_tsum2.zip"`. Part 1 resumes completed environments from its checkpoint directory. Start in a fresh directory for a clean timing run.
2. **Train** — `wofost_ts_surrogate_tsum2_final.ipynb`. Check `TS_ZIP` in Section 0-3. Keep `TRAIN_BAND_FOLDS = True` and the supplied `SKIPPED_METHODS`. The four supplementary folds and the full-range fit produce 75 fitted surrogates in `wofost_ts_tsum2_final_surrogates.zip`. Part 3 uses both sets of fits.
3. **Compare** — `wofost_ts_comparison_tsum2_final.ipynb`. In Section 0-4 use the matching `TS_ZIP`. For a new Part 2 output beside the notebook, leave `BAND_ZIP` and `FULL_ZIP` at the default filename. For the archived fit, set `BAND_ZIP = FULL_ZIP = "../results/wofost_ts_tsum2_final_surrogates.zip"`. If this large archive is absent, generate it with Part 2. Set `PCSE_WORKERS` in Section 1-1 to the actual Part 1 worker count (24 for the supplied simulations). The final cell writes `wofost_ts_tsum2_final_comparison.zip`. Extract it into a separate folder. Change `root` in Section 1 to that folder and `simulation` to the matching Part 1 ZIP before running the checks.

All parts use seed 42. The main split assigns 1,080 original environments to training and 120 to validation. The 1,200 augmented environments are excluded. All 25 runs per weather series stay together. Scaling statistics and quantile thresholds are fitted on training data. Evaluation uses 300 of the 360 test environments, excluding the two outer temperature bands. The same 30 harvest years recur across splits. Both WOFOST and the surrogates search 100 TSUM2 candidates from 700 to 1,300 °C·d. Hardware, parallelism, and numerical libraries can affect retrained models and timings. The reported break-even counts use unrounded times from the recorded run.

## 4. Reproduce the six final figures

Use the captions in the [final PDF](Report-Assignment-PA3.pdf) for numbering. The [presentation](jjm_pres_v1.pptx) contains the exact artwork for Figures 3–6. The notebooks produce the underlying values and diagnostic plots. Some PNGs in `docs/figures/` retain earlier numbers. In particular, the temperature-band plot on slide 30 is supplementary and is absent from the final report.

| Report | Data and plotting instructions |
|---|---|
| **Figure 1** · Workflow, p. 3 | Place [data generation](figures/data_gen.png), [surrogate design](figures/surrogate_design.png) and [pipeline](figures/pipeline_overview.png) side by side. Part 1 generated (1,200 original + 1,200 augmented) × 25 + 360 × 101 = 96,360 simulations. Part 2 fitted 15 configurations for each of five splits. |
| **Figure 2** · Weather images, p. 3 | Part 2 §§1-1 and 2-3, [saved example](figures/Figure_2_Image_representations.png). Use the two original 1981 series with the smallest and largest shifts (−2.8 and +9.0 °C after rounding). Display `series_images(form, W[e], PREP[K0])[0]` for RP, GASF and MTF in that order. Image 0 combines radiation, minimum and maximum temperature. |
| **Figure 3** · Attribute prediction, p. 5, slide 27 | Part 3 §4-1. Filter [attribute_scores.csv](../results/attribute_scores.csv) to `ts_full` and `svr`. Plot horizontal bars of `rmse_by_sigma` in the order of the eight attributes in `config.json` → `SIGMA`. Label each with `r2` rounded to three decimals. |
| **Figure 4** · TSUM2 estimation, p. 7, slide 29 | Part 3 §4-2. Remove `none` from [design_scores.csv](../results/design_scores.csv), sort by increasing `full_range`, then plot paired `band_holdout` and `full_range` bars. Add the PCSE MAE and the 10 °C·d threshold. |
| **Figure 5** · Computing time, p. 7, slide 28 | Part 3 §§4-4 and 4-5. For 0–2,000 environments plot cumulative minutes for PCSE, summary + MLP, time series + MLP and time series + SVR. For the right panel, plot `mean_abs_error` against `env_seconds` on a logarithmic x-axis for PCSE and the 12 full-range weather models. Use a linear y-axis. |
| **Figure 6** · Sensitivity, p. 7, slide 31 | Part 1 §5-1 and Part 3 §4-2. The left staircase matches environment 2406 (1981, ΔT ≈ +3.45 °C). Plot maturity against `theta_grid` with steps at candidate midpoints and x-limits 850–1,150 °C·d. The ±0.5-day shading illustrates prediction error. On the right plot `pcse` and `ts_full__svr__same` against `true` for all 300 rows of [estimates.csv](../results/estimates.csv), with an identity line. |

### Extract the original plots

This optional block copies the four unmodified PNGs into `reproduced_figures/` at the repository root. The internal media numbers apply to the linked presentation. The PDF uses LaTeX to align the plots.

```python
from pathlib import Path
from zipfile import ZipFile

images = {3: (40, "Attribute_prediction"), 4: (42, "Training_designs"),
          5: (41, "Computation_time"), 6: (44, "TSUM2_sensitivity")}
out = Path("reproduced_figures")
out.mkdir(exist_ok=True)
with ZipFile("docs/jjm_pres_v1.pptx") as deck:
    for number, (media, label) in images.items():
        png = deck.read(f"ppt/media/image{media}.png")
        target = out / f"Figure_{number}_{label}.png"
        if target.exists() and target.read_bytes() != png:
            raise FileExistsError(target)
        target.write_bytes(png)
```

## 5. Verify additional analyses

Continue in the Section 1 session with NumPy installed. These blocks recompute report analyses from the archived predictions and simulations without fitting any models. Expected values below refer to the supplied run.

### Weather coverage, grid search and sensitivity (III-A, III-B, V-A and VI-A)

Match the global environment IDs in the CSV to the test rows of `arrays.npz` before indexing. Use the 1,200 original development series and 300 interior test series. The 1,200 augmented series and the two outer test bands are outside this analysis.

```python
import io, zipfile
import numpy as np

with zipfile.ZipFile(simulation) as archive:
    with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as a:
        pos = {int(e): i for i, e in enumerate(a["test_ids"])}
        ids = np.array([int(e["env"]) for e in estimates])
        rows = np.array([pos[e] for e in ids])
        assert set(ids) == set(a["test_ids"][np.isin(a["band"][a["test_ids"]], range(1, 11))])
        original = a["kind"] == "original"
        assert original.sum() == 1200
        w = a["W"]
        tmax = w[:, :, list(a["weather_vars"]).index("TMAX")].mean(axis=1)
        for ix in (original, ids):
            assert np.isfinite(w[ix]).all()
            print("Mean TMAX range", tmax[ix].min(), tmax[ix].max())
        assert np.isfinite(a["sims"][original[a["pool_ids"]]]).all()
        grid = a["theta_grid"]
        outputs = a["sims_test"][rows]
        obs = a["y_obs"][rows]
        names = list(a["obs_names"])
        assert np.allclose(a["theta_true"][rows], [float(e["true"]) for e in estimates])
        assert np.allclose(obs, a["y_true"][rows])

assert outputs.shape == (300, 100, 8) and np.isfinite(outputs).all()
sigma = np.array([cfg["SIGMA"][name] for name in names])
nll = 0.5 * (((outputs - obs[:, None, :]) / sigma) ** 2).sum(axis=2)
assert np.allclose(grid[nll.argmin(axis=1)], [float(e["pcse"]) for e in estimates])
mat = names.index("Mat")
maturity = outputs[:, :, mat]
print("Invariant attributes", np.array(names)[(np.ptp(outputs, axis=1) == 0).all(axis=0)])
print("Maturity spans", np.ptp(maturity, axis=1).min(), np.ptp(maturity, axis=1).max())
steps = np.diff(maturity, axis=1)
print("Adjacent ties", (steps == 0).sum(), steps.size, (steps == 0).mean())
change = outputs[:, -1, :] - outputs[:, 0, :]
delay = change[:, mat].mean()
sensitivity = ((change / sigma) ** 2).sum(axis=0)
print("Mean delay, half-day equivalent, maturity share",
      delay, 0.5 * np.ptp(grid) / delay, sensitivity[mat] / sensitivity.sum())
example = maturity[ids == 2406].ravel()  # Figure 6, left panel
```

Mean daily maximum temperatures span 8.98–23.54 °C in development and 10.25–22.38 °C in testing. Anthesis date, biomass at anthesis and maximum leaf area index remain constant across candidates. Maturity spans 22–55 days, with 20,531 ties among 29,700 adjacent pairs (69.1%). The mean endpoint delay of 30.56 days gives about 9.8 °C·d per half day. Maturity contributes 87.9% of the squared, uncertainty-scaled endpoint change across all eight attributes. This is a grid-wide sensitivity measure.

### Paired errors, warming and the supplementary holdout (IV-A and V-A)

Compare both MLPs on the **same rows**. Keep the labels in [scores_by_group.csv](../results/scores_by_group.csv) and [scores_by_band.csv](../results/scores_by_band.csv) as strings to preserve leading zeros. Part 3 §§4-2 and 4-3 use full-range minus holdout absolute error and resample environments in pairs.

```python
a = np.array(errors("summary_full__mlp__same"))
b = np.array(errors("ts_full__mlp__same"))
print("Daily only, summary only, neither",
      ((b <= tol) & (a > tol)).sum(), ((a <= tol) & (b > tol)).sum(),
      ((a > tol) & (b > tol)).sum())
groups = np.array([e["group_label"] for e in estimates])
for g in cfg["GROUP_LABELS"]:
    mask = groups == g
    print(g, mask.sum(), a[mask].mean(), b[mask].mean())

design = [x for x in read("design_scores.csv") if x["form"] != "none"]
rng = np.random.default_rng([cfg["SEED"], 1])
draws = rng.integers(len(a), size=(2000, len(a)))
for row in design:
    f, r = row["form"], row["regressor"]
    diff = np.array(errors(f"{f}_full__{r}__same")) - errors(f"{f}__{r}__same")
    ci = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
    assert np.allclose(ci, [float(row[k]) for k in ("difference_lo", "difference_hi")])
print("Intervals below zero", sum(float(x["difference_hi"]) < 0 for x in design))
bands = {(x["form"], x["band"]): float(x["mean_abs_error"])
         for x in read("scores_by_band.csv") if x["regressor"] == "svr"}
print("Bands with higher holdout MAE",
      sum(bands["ts", k] > bands["ts_full", k] for k in cfg["BAND_LABELS"]))
```

The daily MLP alone met the tolerance in 37 environments, the seasonal MLP alone in 23, and neither in 68. Groups `20`, `03`, `36` and `68` partition temperature shifts at −2, 0, 3, 6 and 8 °C. In the warmest 60 cases MAE was 10.10 °C·d for summaries and 8.44 °C·d for daily features. All 12 paired intervals lie below zero. Holdout increased time-series SVR error in nine of ten bands. This comparison addresses temperature coverage within the same harvest years.

### Timing breakdown and projected totals (IV-B, V-B and VI-B)

Part 3 §1-1 divides mean worker time by 24 for the reference. Sections 4-4 and 4-5 charge the surrogate once for development simulations, encoder training, feature extraction and regressor tuning. Each new environment adds one weather encoding and one single-threaded search over 100 candidates. Seasonal summaries are precomputed and assigned zero encoder time.

```python
for n in (1000, 2000):
    print(n, "PCSE minutes", n * base / 60)
    for key, (_, initial, elapsed) in times.items():
        print(key, (initial + n * elapsed) / 60)
for key in times:
    c = cost[key]
    print(key, "encoding and search (ms)",
          1000 * float(c["env_encoding"]), 1000 * float(c["env_estimation_same"]))
```

For 1,000 calibrations, the projected totals including training are 26.8 minutes for PCSE, 11.0 for summary + MLP and 19.6 for time series + MLP. Use the separate encoding and search columns to explain why GASF with SVR takes longer than GASF with the MLP. Both share the same image encoding cost.

### Scope of the archived experiment

The comparisons above use noise-free observations, one environment per estimate and the same candidate grid. Part 3 §4-6 writes [joint_scores.csv](../results/joint_scores.csv) for separate observation-noise and multi-environment tests. The thin-plate spline check (13.0 versus 8.6 °C·d), earlier joint encoder–regressor training (22.7 °C·d), weather augmentation and day-position ablations in Section VI-A are historical exploratory trials. Their original experiment scripts and outputs are outside this release. The final notebooks retain the selected settings.

## 6. AI assistance

I used Claude (Anthropic) to discuss experimental designs, draft and debug notebook code, interpret results and prepare preliminary figures and slides. I used ChatGPT and Codex (OpenAI) to review the notebooks and saved outputs, check references, analyze paired errors and timings, draft and revise the report, and prepare the environment specification, README and verification code. I made the final decisions on experimental design and model selection, ran the experiments, and take responsibility for the code, analysis and conclusions.
