"""Consistency checks on the Fig. 4 source data that need no random-number generator.

Reads the committed CSVs (transcribed from the Source Data workbooks by transcribe.py).
Needs numpy and scipy.
"""

import csv
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PAIRS = ["allo", "ego", "a1e1", "a1e2", "a2e1", "a2e2"]


def load(name):
    return list(csv.DictReader(open(HERE / name, encoding="utf-8")))


def groups(rows, keys):
    g = OrderedDict()
    for r in rows:
        g.setdefault(tuple(r[k] for k in keys), []).append(float(r["value"]))
    return OrderedDict((k, np.array(v)) for k, v in g.items())


def on_grid(x, places=16):
    """True if the double x is the nearest double to a number with `places` decimals."""
    f = Fraction(float(x)) * 10 ** places
    return float(Fraction(round(f), 10 ** places)) == float(x)


d_rows = load("fig4d_source_data.csv")
d = groups(d_rows, ["condition", "model", "variant"])
c = groups(load("fig4c_per_seed.csv"), ["condition", "model", "variant"])
sup = load("supplementary_copies.csv")
n = 0


def item(text):
    global n
    n += 1
    print(f"\n{n}. {text}")


# 1. layout
item("Layout of sheet d")
sizes = {k: len(v) for k, v in d.items()}
print(f"   {len(d_rows)} rows; {sum(1 for k in d if k[0] != 'overall')} pair groups of 50 "
      f"and {sum(1 for k in d if k[0] == 'overall')} 'overall' groups of "
      f"{set(v for k, v in sizes.items() if k[0] == 'overall')}")
for model in ["hcDRQN", "hcDQN"]:
    for variant in ["normal", "full"]:
        cat = np.concatenate([d[(p, model, variant)] for p in PAIRS])
        same = np.array_equal(cat, d[("overall", model, variant)])
        print(f"   overall {model:6s} {variant:6s} = the six pair groups concatenated: {same}")

# 2. normal and full variants share the same draws
item("'normal' and 'full' groups of the same pair and model are exact linear rescalings of each other")
worst = 0.0
for p in PAIRS:
    for m in ["hcDRQN", "hcDQN"]:
        r = np.corrcoef(d[(p, m, "normal")], d[(p, m, "full")])[0, 1]
        worst = max(worst, 1 - r)
cross = [np.corrcoef(d[(p, "hcDRQN", "normal")], d[(p, "hcDQN", "normal")])[0, 1] for p in PAIRS]
print(f"   12 of 12 pairs: Pearson r(normal, full) = 1 - {worst:.1e} at most")
print(f"   for comparison, r(hcDRQN, hcDQN) within a pair: {', '.join(f'{x:+.2f}' for x in cross)}")
print("   The 'full' models were trained separately (full observability), yet each of their 50")
print("   per-seed errors is the 'normal' value shifted and scaled.")

# 3. shape of the groups
item("Spread and shape: Fig. 4d groups vs the Fig. 4c per-seed errors and the animals")
cv_d = [v.std(ddof=1) / v.mean() for k, v in d.items() if k[0] != "overall"]
sk_d = [stats.skew(v) for k, v in d.items() if k[0] != "overall"]
cv_c = [v.std(ddof=1) / v.mean() for k, v in c.items()]
sk_c = [stats.skew(v) for k, v in c.items()]
anim = groups([r for r in sup if r["file"] == "SourceData_S12.xlsx" and r["sheet"] == "e"
               and r["model"] == "Animal"], ["pair"])
cv_a = [v.std(ddof=1) / v.mean() for v in anim.values()]
print(f"   Fig. 4d, 24 groups of 50: SD/mean {min(cv_d):.3f}-{max(cv_d):.3f}, skewness "
      f"{min(sk_d):+.2f} to {max(sk_d):+.2f}, all values > 0: "
      f"{all((v > 0).all() for v in d.values())}")
print(f"   Fig. 4c, 20 groups of 50 (same kind of error, per condition): SD/mean "
      f"{min(cv_c):.2f}-{max(cv_c):.2f}, skewness {min(sk_c):+.2f} to {max(sk_c):+.2f}")
print(f"   Animals (Fig. S12e/S13), 6 pairs of 7 rats: SD/mean {min(cv_a):.2f}-{max(cv_a):.2f}")

# 4. rounding
item("Rounding: sheet d is rounded to 16 decimal places, the other sheets are not")
small = lambda rows: [r for r in rows if float(r["value"]) < 0.01]   # where chance agreement is negligible
cr = load("fig4c_per_seed.csv")
anim_rows = [r for r in sup if r["model"] == "Animal"]
for label, rows in [("sheet d (Fig. 4d)", d_rows), ("Fig. 4c per-seed values", cr),
                    ("animal rows of S12e/S13", anim_rows)]:
    sm = small(rows)
    print(f"   {label}: {sum(on_grid(r['value']) for r in rows)} of {len(rows)} values are a 16-decimal "
          f"number (as the nearest double); below 0.01: {sum(on_grid(r['value']) for r in sm)} of {len(sm)}")

# 5. supplementary copies
item("The same values are filed again for Figs. S12d, S12e and S13")
fig4 = {(r["condition"], r["model"], r["variant"], r["seed_id"]): r["value"] for r in d_rows}
for f, sh, variant, label in [("SourceData_S12.xlsx", "d", "full", "S12 d"),
                               ("SourceData_S12.xlsx", "e", "full", "S12 e, model rows"),
                               ("SourceData_S13.xlsx", "panel_data", "normal", "S13, model rows")]:
    rr = [r for r in sup if r["file"] == f and r["sheet"] == sh and r["model"] != "Animal"]
    same = sum(fig4[(r["pair"], r["model"], variant, r["seed_id"])] == r["value"] for r in rr)
    print(f"   {label}: {same} of {len(rr)} values identical to Fig. 4d '{variant}' (same text)")
summ = load("s12e_summary.csv")
ok_m = ok_a = 0
for r in summ:
    if r["model"] == "Animal":
        v = anim[(r["pair"],)]
        sd = v.std(ddof=1)
        ok_a += abs(v.mean() - float(r["mean"])) < 1e-15 and abs(sd / np.sqrt(56) - float(r["sem"])) < 1e-12 * sd
    else:
        v = d[(r["pair"], r["model"], "full")]
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ok_m += abs(m - float(r["mean"])) < 1e-12 * max(1, m) and abs(se - float(r["sem"])) < 1e-6 * se
print(f"   S12 e summary, model rows: {ok_m} of 12 mean/SEM pairs equal the mean and SD/sqrt(50) "
      f"of the listed 50 values")
print(f"   S12 e summary, animal rows: {ok_a} of 6 means equal the mean of the 7 listed values; their "
      f"SEMs equal SD/sqrt(56), not SD/sqrt(7)")

# 6. Table S5
item("Supplementary Table S5 (Fig. 4d t-tests) recomputed: Student two-sample t-test, n = 50 vs 50")
S5 = [("allo", "3.93e-119"), ("ego", "1.65e-54"), ("a1e1", "5.95e-111"), ("a1e2", "1.62e-103"),
      ("a2e1", "9.27e-112"), ("a2e2", "1.96e-111")]
hit = 0
for p, printed in S5:
    pv = stats.ttest_ind(d[(p, "hcDRQN", "normal")], d[(p, "hcDQN", "normal")]).pvalue
    hit += f"{pv:.2e}" == printed
    print(f"   {p:8s} hcDRQN vs hcDQN          printed {printed:>10s}  recomputed {pv:.2e}")
ov = {k[1:]: v for k, v in d.items() if k[0] == "overall"}
for (a, b), printed in [((("hcDRQN", "normal"), ("hcDQN", "normal")), "1.14e-61"),
                        ((("hcDRQN", "normal"), ("hcDRQN", "full")), "7.98e-02"),
                        ((("hcDRQN", "normal"), ("hcDQN", "full")), "1.91e-54")]:
    pv = stats.ttest_ind(ov[a], ov[b]).pvalue
    hit += f"{pv:.2e}" == printed
    print(f"   overall  {a[0]} vs {b[0]} ({b[1]})".ljust(37) + f"printed {printed:>10s}  recomputed {pv:.2e}")
print(f"   {hit} of 9 p-values equal the printed ones to three significant digits")

# 7. Table S4
item("Supplementary Table S4 (Fig. 4c t-tests) recomputed from the Fig. 4c per-seed values")
S4 = [("Allo N", "4.09e-16"), ("Allo S", "9.74e-13"), ("Ego N", "3.44e-05"), ("Ego S", "1.37e-07"),
      ("Overall", "7.29e-26")]
for cond, printed in S4:
    pv = stats.ttest_ind(c[(cond, "hcDRQN", "normal")], c[(cond, "hcDQN", "normal")]).pvalue
    print(f"   {cond:8s} hcDRQN vs hcDQN          printed {printed:>10s}  recomputed {pv:.2e}")
for b, printed in [(("hcDRQN", "full"), "9.97e-01"), (("hcDQN", "full"), "1.39e-32")]:
    pv = stats.ttest_ind(c[("Overall", "hcDRQN", "normal")], c[("Overall",) + b]).pvalue
    print(f"   Overall  hcDRQN vs {b[0]} ({b[1]})".ljust(37) + f"printed {printed:>10s}  recomputed {pv:.2e}")

# 8. sample sizes
item("Sample sizes")
print(f"   Fig. 4d: {len(d[('allo', 'hcDRQN', 'normal')])} values per pair and model, seed_id 0-49;"
      f" Fig. 4c: {len(c[('Allo N', 'hcDRQN', 'normal')])} per condition and model")
print("   Methods: models were trained 'across 5 different randomly selected seeds'.")
