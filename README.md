# Reproducing data in "Hippocampus supports multi-task reinforcement learning under partial observability" with a random number generator

**Summary**

- All 2,400 per-seed values in the Fig. 4d source data (`SourceData_Fig4.xlsx`, sheet `d`) are
  reproduced by NumPy's `np.random.default_rng(123).standard_normal()`: 600 draws, 50 per task
  pair and model, each block scaled as `mean + sd * z` and rounded to 16 decimal places.
- The "normal" and "full" variants of each pair and model reuse the same 50 draws, and the
  "overall" rows repeat the pair rows. The same values are filed again for Supplementary Figs.
  S12d, S12e and S13.
- The paper presents them as model–animal behavioural errors of trained agents, "mean values ±
  SEM (n = 50)", and tests them with t-tests (Supplementary Table S5). It does not say that they
  were drawn from a distribution.
- Eight of the nine Table S5 p-values are recomputed exactly from these values, so the published
  tests rest on them.

## Paper

Pedamonti D., Mohinta S., Dimitrov M. V., Malagon-Vina H., Ciocchi S., Costa R. P.
"Hippocampus supports multi-task reinforcement learning under partial observability."
*Nature Communications* 2025; 16. [doi:10.1038/s41467-025-64591-9](https://doi.org/10.1038/s41467-025-64591-9) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12575782).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

`SourceData_Fig4.xlsx` (Source Data archive `41467_2025_64591_MOESM7_ESM.zip`), sheet `d`, has
columns `condition`, `model`, `variant`, `seed_id` and `value`: 50 values (`seed_id` 0–49) for each
of six task pairs, two models (hcDRQN, hcDQN) and two variants (`normal`, `full`), then four
`overall` groups of 300. `fig4d_source_data.csv` transcribes it.

Fig. 4 caption: "d Model-animal behavioural errors (as in c) for each possible task-pairs. hcDRQN
shows overall closer match to animal behaviour when compared to hcDQN. Data in (b, c, d) are
presented as mean values ± SEM (n = 50). Exact p-values are reported in Tables S4 - S5." Results:
"our results show that hcDRQN outperforms hcDQN." The `full` variant is the models "trained with
full observability" (Results).

Methods (Statistical analysis): "we trained our models across 5 different randomly selected
seeds." Data availability: "Source data are provided with this paper." Supplementary Table S5
(Supplementary Information PDF): "Independent two-sample t-tests for heatmap pairwise error panels
and Overall shown in Fig. 4d." Neither the article nor the Supplementary Information says that the
Fig. 4d values were simulated or drawn from a distribution.

## Finding

```python
import numpy as np

rng = np.random.default_rng(123)
pairs = ["allo", "ego", "a1e1", "a1e2", "a2e1", "a2e2"]
models = ["hcDRQN", "hcDQN"]

# (mean, sd) per task pair, model and variant ("normal" = partial view, "full" = full view)
params = {
    ("allo", "hcDRQN", "normal"): (0.0010208446287155513, 6.181781849462331e-05),
    ("allo", "hcDQN", "normal"):  (0.26507026526419025, 0.015101525100935646),
    ("allo", "hcDRQN", "full"):   (0.000634153139102455, 2.3514823317748357e-05),
    ("allo", "hcDQN", "full"):    (0.02320968132995506, 0.0015775220684051733),
    ("ego", "hcDRQN", "normal"):  (0.0007637266813040442, 3.145880133618382e-05),
    ("ego", "hcDQN", "normal"):   (0.0005897489332147473, 2.855989634307816e-05),
    ("ego", "hcDRQN", "full"):    (0.005188517189691474, 0.0003568434733632689),
    ("ego", "hcDQN", "full"):     (0.0013669913951048546, 0.00010972217361259444),
    ("a1e1", "hcDRQN", "normal"): (0.0008537909656403274, 4.0245281577320324e-05),
    ("a1e1", "hcDQN", "normal"):  (0.24549529164452116, 0.013885411230792533),
    ("a1e1", "hcDRQN", "full"):   (0.004498636828372449, 0.0002562200940753647),
    ("a1e1", "hcDQN", "full"):    (0.01851903554677567, 0.0013703348142743543),
    ("a1e2", "hcDRQN", "normal"): (0.0008008775574816263, 6.363214055859046e-05),
    ("a1e2", "hcDQN", "normal"):  (0.24341578467316663, 0.013792894128577564),
    ("a1e2", "hcDRQN", "full"):   (0.0013854283258609781, 0.00010108899059488648),
    ("a1e2", "hcDQN", "full"):    (0.019949599889144277, 0.0012504890397135458),
    ("a2e1", "hcDRQN", "normal"): (0.001175069407668606, 7.63224934462303e-05),
    ("a2e1", "hcDQN", "normal"):  (0.01706219088233045, 0.0008453656214192775),
    ("a2e1", "hcDRQN", "full"):   (0.005578353791972594, 0.0003462853436909622),
    ("a2e1", "hcDQN", "full"):    (0.0004144005565342485, 1.2307807894437987e-05),
    ("a2e2", "hcDRQN", "normal"): (0.0003065360342485159, 1.8511473056038975e-05),
    ("a2e2", "hcDQN", "normal"):  (0.015832280200173823, 0.0007995630543681303),
    ("a2e2", "hcDRQN", "full"):   (0.0007197403016378266, 3.4043554276091414e-05),
    ("a2e2", "hcDQN", "full"):    (0.0010893279844610053, 6.965140254635668e-05),
}

values = {}
for pair in pairs:
    for model in models:
        z = rng.standard_normal(50)           # 50 "seeds" per pair and model
        for variant in ("normal", "full"):    # both variants reuse the same 50 draws
            mean, sd = params[(pair, model, variant)]
            values[(pair, model, variant)] = np.round(mean + sd * z, 16)

# the "overall" rows: the six pair groups of each model and variant, one after another
for model in models:
    for variant in ("normal", "full"):
        values[("overall", model, variant)] = np.concatenate(
            [values[(pair, model, variant)] for pair in pairs])

# sheet d of SourceData_Fig4.xlsx, in sheet order
rows = []
for pair in pairs + ["overall"]:
    for variant in ("normal", "full"):
        for model in models:
            for seed_id, value in enumerate(values[(pair, model, variant)]):
                rows.append((pair, model, variant, seed_id, value))
print(len(rows), rows[0], rows[-1])
```

- **Distribution.** Each group of 50 is normal with its own mean and SD, fitted here to the
  published values (least squares, then the nearest doubles that reproduce every cell); they are
  not round numbers. hcDRQN means are 0.0003–0.006; hcDQN `normal` means for `allo`, `a1e1` and
  `a1e2` are about 0.24–0.27.
- **Stream positions.** One generator, seeded once, draws 600 normals in sheet order: 0–49 for
  `allo` hcDRQN, 50–99 for `allo` hcDQN, through 550–599 for `a2e2` hcDQN. None are skipped.
- **Derived rows.** `full` reuses the `normal` draws with other constants; the 1,200 `overall`
  cells copy the pair rows. The sheet holds 1,200 distinct values from 600 draws.
- **Rounding.** All values are rounded to 16 decimals (`checks.py`, item 4).
- The paper does not say that these values were simulated.

`python replay.py` regenerates the sheet, writes `compare.csv` and exits non-zero on any mismatch.
It prints:

    2400 of 2400 cells reproduced (within half a unit of the 16th decimal place plus one binary unit).

Of these, 2,326 cells equal `np.round(generated, 16)` exactly; the other 74 (37 distinct values)
differ by one unit in the 16th decimal place (see "Not explained"). The largest
|published − generated| is 5.55 × 10⁻¹⁷.

## Published vs generated values

Rows from `compare.csv`; `draw` is the 0-based stream position, generated values are rounded to
16 decimals as in the sheet.

| sheet row | condition | model | variant | seed_id | draw | published | generated (16 dp) |
|---|---|---|---|---|---|---|---|
| 2 | allo | hcDRQN | normal | 0 | 0 | 0.0009596993046106 | 0.0009596993046106 |
| 3 | allo | hcDRQN | normal | 1 | 1 | 0.0009981088602504 | 0.0009981088602504 |
| 51 | allo | hcDRQN | normal | 49 | 49 | 0.0009764482368696 | 0.0009764482368696 |
| 52 | allo | hcDQN | normal | 0 | 50 | 0.2655626919159601 | 0.2655626919159601 |
| 53 | allo | hcDQN | normal | 1 | 51 | 0.2654938614664555 | 0.2654938614664554 |
| 101 | allo | hcDQN | normal | 49 | 99 | 0.2779114286648175 | 0.2779114286648174 |
| 102 | allo | hcDRQN | full | 0 | 0 | 0.0006108941253092 | 0.0006108941253092 |
| 103 | allo | hcDRQN | full | 1 | 1 | 0.0006255047009746 | 0.0006255047009746 |
| 151 | allo | hcDRQN | full | 49 | 49 | 0.0006172652362999 | 0.0006172652362999 |
| 152 | allo | hcDQN | full | 0 | 50 | 0.0232611207643861 | 0.0232611207643861 |
| 153 | allo | hcDQN | full | 1 | 51 | 0.0232539306592579 | 0.0232539306592579 |
| 201 | allo | hcDQN | full | 49 | 99 | 0.0245510835070922 | 0.0245510835070922 |
| 1152 | a2e2 | hcDQN | full | 0 | 550 | 0.0010208459905854 | 0.0010208459905854 |
| 1201 | a2e2 | hcDQN | full | 49 | 599 | 0.0010660178863979 | 0.0010660178863979 |
| 1202 | overall | hcDRQN | normal | 0 | 0 | 0.0009596993046106 | 0.0009596993046106 |
| 1501 | overall | hcDRQN | normal | 299 | 549 | 0.0002824813907157 | 0.0002824813907157 |
| 2401 | overall | hcDQN | full | 299 | 599 | 0.0010660178863979 | 0.0010660178863979 |

Rows 53 and 101 are two of the 74 cells off by one unit in the 16th decimal. `compare.csv` has
all 2,400 rows.

## Supporting observations (`python checks.py`, needs scipy)

1. **Layout.** Each of the four `overall` groups of 300 is the six pair groups concatenated.
2. **Separately trained models share their per-seed pattern.** For all 12 pair/model
   combinations the `full` values are an exact linear rescaling of the `normal` values (Pearson
   r = 1 − 3.3 × 10⁻¹⁶ at most). hcDRQN vs hcDQN within a pair: r from −0.09 to +0.20.
3. **Shape.** The 24 Fig. 4d groups have SD/mean 0.030–0.084 and skewness −0.65 to +0.37. The
   Fig. 4c per-seed errors have SD/mean 0.26–1.84 and skewness +0.55 to +3.32; the seven rats'
   values per pair (S12e/S13) have SD/mean 1.09–2.30.
4. **Rounding.** All 2,400 sheet-d values are 16-decimal numbers (1,600 of 1,600 below 0.01);
   below 0.01, 0 of 81 Fig. 4c values and 0 of 72 animal values are.
5. **Copies.** `SourceData_S12.xlsx` sheet `d` (1,200 values) and the model rows of sheet `e`
   (600) equal the Fig. 4d `full` values, and the model rows of `SourceData_S13.xlsx` (600) the
   `normal` values, as identical text. The 12 model summary rows of S12e are the mean and SD/√50
   of these values; the 6 animal SEMs equal SD/√56, not SD/√7.
6. **Table S5.** Student t-tests on the generated values give 3.93 × 10⁻¹¹⁹, 1.65 × 10⁻⁵⁴,
   5.95 × 10⁻¹¹¹, 1.62 × 10⁻¹⁰³, 9.27 × 10⁻¹¹², 1.96 × 10⁻¹¹¹ (the six pairs), 1.14 × 10⁻⁶¹
   (overall) and 1.91 × 10⁻⁵⁴ (overall vs hcDQN full): 8 of 9 printed p-values. Overall hcDRQN vs
   hcDRQN (full) is printed as 7.98 × 10⁻² but gives 8.74 × 10⁻⁵⁶.
7. **Table S4** (Fig. 4c), from the Fig. 4c values: 6 of 7 p-values agree to three significant
   digits; Allo S gives 9.73 × 10⁻¹³ against 9.74 × 10⁻¹³ printed.
8. **Sample size.** Fig. 4c and 4d have 50 values per group; the Methods say the models were
   trained "across 5 different randomly selected seeds".

## Not explained

- **74 cells (37 distinct values) in the 16th decimal.** In `allo`, `a1e1` and `a1e2` hcDQN
  `normal` (11, 14 and 11 values) and `allo` hcDQN `full` (1), `np.round(mean + sd * z, 16)` is
  one unit off in the 16th decimal. These values lie near 0.25, where a double's spacing
  (2.8–5.6 × 10⁻¹⁷) is close to the rounding step. `python replay.py --lp` shows that for the
  three `normal` groups no real mean and SD map the draws onto all 50 published 16-decimal
  numbers, so an error of order 10⁻¹⁷ entered before rounding (order of operations, or an
  intermediate float step). The exact last-digit recipe is not recovered.
- **The means and SDs.** Where the 24 mean/SD pairs came from is not known.
- **Table S5, "Overall hcDRQN vs. hcDRQN (full)"** (7.98 × 10⁻²) is not reproduced by the sheet.
- **The Fig. 4c values** (sheet `c`) are not reproduced: `rngdetect screen` (CPU, default
  options, `screen/fig4c_out/`) tested 70 sequences from its 20 per-seed columns, no hit.
- **Why the values were generated.** A placeholder step left in the plotting pipeline would
  fit; so would expanding per-seed summaries into n = 50 per group.

## Open checks

- `screen/scan_workbooks.py` checked all 37 Source Data workbooks for 8 common NumPy seeds
  (seeds 0, 42 and 123 only for the two large `*_raw` files) and found this stream only in
  Fig. 4d, S12d/e and S13; the full `rngdetect` index, and `--deep` for Fig. 4c, were not run.
- The paper's code repository (`github.com/neuralml/hcRL`) was not inspected.
- No preprint or thesis version was compared, and the Fig. 4d plot was not compared with the values.

## Status

- Found with `rngdetect` version 0.3.0 (PMC Open Access supplementary-spreadsheet screen, 2026-12-12).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- `default_rng(123)` is PCG64 with NumPy's ziggurat normal sampler; twelve calls of
  `standard_normal(50)` give the same values as one `standard_normal(600)`.
- Reproduced means |published − generated| ≤ 5 × 10⁻¹⁷ + one unit in the last binary place of
  the published double. The workbook stores `0.0009981088602503999`, which reads as the double
  `0.0009981088602504`.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | SourceData_Fig4.xlsx [d], column `value`, rows 52–101 | `rng = np.random.default_rng(123)`, then `rng.normal(0.2650702653, 0.0151015251, 100)` | — | 50–99 | 50 of 50 |
| F1B2 | SourceData_Fig4.xlsx [d], column `value`, rows 302–351 | `rng = np.random.default_rng(123)`, then `rng.normal(0.0051885172, 0.0003568435, 150)` | — | 100–149 | 50 of 50 |
| F1B3 | SourceData_Fig4.xlsx [d], column `value`, rows 352–401 | `rng = np.random.default_rng(123)`, then `rng.normal(0.0013669914, 0.0001097222, 200)` | — | 150–199 | 50 of 50 |
| F1B4 | SourceData_Fig4.xlsx [d], column `value`, rows 452–501 | `rng = np.random.default_rng(123)`, then `rng.normal(0.24549529164, 0.01388541123, 300)` | — | 250–299 | 50 of 50 |
| F1B5 | SourceData_Fig4.xlsx [d], column `value`, rows 502–551 | `rng = np.random.default_rng(123)`, then `rng.normal(0.0044986368, 0.0002562201, 250)` | — | 200–249 | 50 of 50 |
| F1B6 | SourceData_Fig4.xlsx [d], column `value`, rows 652–701 | `rng = np.random.default_rng(123)`, then `rng.normal(0.24341578467, 0.01379289413, 400)` | — | 350–399 | 50 of 50 |
| F1B7 | SourceData_Fig4.xlsx [d], column `value`, rows 702–751 | `rng = np.random.default_rng(123)`, then `rng.normal(0.0013854283, 0.000101089, 350)` | — | 300–349 | 50 of 50 |
| F1B8 | SourceData_Fig4.xlsx [d], column `value`, rows 852–901 | `rng = np.random.default_rng(123)`, then `rng.normal(0.0170621909, 0.0008453656, 500)` | — | 450–499 | 50 of 50 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values; `default_rng` (PCG64) uses NumPy's ziggurat method, one value per position.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this description |
| `fig4d_source_data.csv` | sheet `d`, all 2,400 rows, values as stored |
| `fig4c_per_seed.csv` | sheet `c`, the 1,000 Fig. 4c per-seed values |
| `supplementary_copies.csv` | per-seed rows of S12 (sheets `d`, `e`) and S13, with the animal rows |
| `s12e_summary.csv` | the mean/SEM summary rows of S12 sheet `e` |
| `transcribe.py` | writes the four CSVs from the workbooks in `sources/` |
| `replay.py` | regenerates sheet `d`, writes `compare.csv`; `--lp` runs the exact-fit test |
| `compare.csv` | per cell: labels, stream position, published, generated, diff |
| `checks.py` | layout, rescaling, shape, rounding, copies, Tables S4 and S5 |
| `screen/` | Fig. 4c screen output and the workbook scan script |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python replay.py --lp
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "DP was funded by the EPSRC Centre for Doctoral Training in Future Autonomous and Robotic Systems (FARSCOPE) [EP/S021795/1], SM by the Wellcome Trust (205038/Z/16/Z) and BBSRC and RPC by the Medical Research Council (MR/X006107/1), BBSRC (BB/X013340/1) and a ERC-UKRI Frontier Research Guarantee Grant (EP/Y027841/1). HM was funded by a FWF grant (I 5458; part of the German Research Foundation Research Unit 5159) and a WWTF grant (CS18-039). SC was funded by a European Research Council starting grant 716761 and a Swiss National Science Foundation professorship grant 170654. This work made use of the HPC system Blue Pebble at the University of Bristol, UK. We would like to thank Dr Stewart for a donation that supported the purchase of GPU nodes embedded in the Blue Pebble HPC system."
