"""Regenerate the Fig. 4d source data (SourceData_Fig4.xlsx, sheet d) with NumPy.

One generator, np.random.default_rng(123) (PCG64), draws 50 standard normals per task pair and
model, in sheet order. The "normal" and "full" variants of the same pair and model reuse the same
50 draws with their own mean and SD. The "overall" rows repeat the six pair blocks of each
model/variant one after another.

Writes compare.csv (published, generated = the exact mean + sd * z before rounding, diff) and
exits non-zero unless every one of the 2,400 cells is reproduced.

A cell counts as reproduced when |published - generated| <= 5e-17 + ulp(published): half a unit in
the 16th decimal place (the sheet's values are rounded to 16 decimals) plus one unit in the last
binary place of the published double, the resolution at which a 16-decimal number can be stored.
The script also counts how many cells equal np.round(generated, 16) exactly.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PAIRS = ["allo", "ego", "a1e1", "a1e2", "a2e1", "a2e2"]
MODELS = ["hcDRQN", "hcDQN"]
VARIANTS = ["normal", "full"]

# (mean, sd) of each group, fitted to the published values (least squares, then the nearest
# doubles that reproduce every cell). They are not round numbers.
PARAMS = {
    ("allo", "hcDRQN", "normal"): (0.0010208446287155513, 6.181781849462331e-05),  # draws 0-49
    ("allo", "hcDQN", "normal"):  (0.26507026526419025, 0.015101525100935646),  # draws 50-99
    ("allo", "hcDRQN", "full"):   (0.000634153139102455, 2.3514823317748357e-05),  # draws 0-49
    ("allo", "hcDQN", "full"):    (0.02320968132995506, 0.0015775220684051733),  # draws 50-99
    ("ego", "hcDRQN", "normal"):  (0.0007637266813040442, 3.145880133618382e-05),  # draws 100-149
    ("ego", "hcDQN", "normal"):   (0.0005897489332147473, 2.855989634307816e-05),  # draws 150-199
    ("ego", "hcDRQN", "full"):    (0.005188517189691474, 0.0003568434733632689),  # draws 100-149
    ("ego", "hcDQN", "full"):     (0.0013669913951048546, 0.00010972217361259444),  # draws 150-199
    ("a1e1", "hcDRQN", "normal"): (0.0008537909656403274, 4.0245281577320324e-05),  # draws 200-249
    ("a1e1", "hcDQN", "normal"):  (0.24549529164452116, 0.013885411230792533),  # draws 250-299
    ("a1e1", "hcDRQN", "full"):   (0.004498636828372449, 0.0002562200940753647),  # draws 200-249
    ("a1e1", "hcDQN", "full"):    (0.01851903554677567, 0.0013703348142743543),  # draws 250-299
    ("a1e2", "hcDRQN", "normal"): (0.0008008775574816263, 6.363214055859046e-05),  # draws 300-349
    ("a1e2", "hcDQN", "normal"):  (0.24341578467316663, 0.013792894128577564),  # draws 350-399
    ("a1e2", "hcDRQN", "full"):   (0.0013854283258609781, 0.00010108899059488648),  # draws 300-349
    ("a1e2", "hcDQN", "full"):    (0.019949599889144277, 0.0012504890397135458),  # draws 350-399
    ("a2e1", "hcDRQN", "normal"): (0.001175069407668606, 7.63224934462303e-05),  # draws 400-449
    ("a2e1", "hcDQN", "normal"):  (0.01706219088233045, 0.0008453656214192775),  # draws 450-499
    ("a2e1", "hcDRQN", "full"):   (0.005578353791972594, 0.0003462853436909622),  # draws 400-449
    ("a2e1", "hcDQN", "full"):    (0.0004144005565342485, 1.2307807894437987e-05),  # draws 450-499
    ("a2e2", "hcDRQN", "normal"): (0.0003065360342485159, 1.8511473056038975e-05),  # draws 500-549
    ("a2e2", "hcDQN", "normal"):  (0.015832280200173823, 0.0007995630543681303),  # draws 550-599
    ("a2e2", "hcDRQN", "full"):   (0.0007197403016378266, 3.4043554276091414e-05),  # draws 500-549
    ("a2e2", "hcDQN", "full"):    (0.0010893279844610053, 6.965140254635668e-05),  # draws 550-599
}


def generate():
    """Return the sheet's 2,400 generated values in sheet order, with their stream positions."""
    rng = np.random.default_rng(123)
    gen, pos = {}, {}
    for pair in PAIRS:
        for model in MODELS:
            start = 50 * (2 * PAIRS.index(pair) + MODELS.index(model))
            z = rng.standard_normal(50)
            for variant in VARIANTS:
                mean, sd = PARAMS[(pair, model, variant)]
                gen[(pair, model, variant)] = mean + sd * z
                pos[(pair, model, variant)] = np.arange(start, start + 50)
    values, positions = [], []
    for pair in PAIRS:
        for variant in VARIANTS:
            for model in MODELS:
                values.append(gen[(pair, model, variant)])
                positions.append(pos[(pair, model, variant)])
    for variant in VARIANTS:            # "overall": the six pair blocks, one after another
        for model in MODELS:
            for pair in PAIRS:
                values.append(gen[(pair, model, variant)])
                positions.append(pos[(pair, model, variant)])
    return np.concatenate(values), np.concatenate(positions)


def main():
    rows = list(csv.DictReader(open(HERE / "fig4d_source_data.csv", encoding="utf-8")))
    gen, pos = generate()
    assert len(rows) == len(gen) == 2400
    out, n_ok, n_exact16, worst = [], 0, 0, 0.0
    bad = []
    for r, g, p in zip(rows, gen, pos):
        pub = float(r["value"])
        d = pub - float(g)
        ok = abs(d) <= 5e-17 + float(np.spacing(pub))
        n_ok += ok
        n_exact16 += float(np.round(g, 16)) == pub
        worst = max(worst, abs(d))
        if not ok:
            bad.append(r["sheet_row"])
        out.append([r["sheet_row"], r["condition"], r["model"], r["variant"], r["seed_id"], int(p),
                    r["value"], repr(float(g)), "0" if d == 0 else f"{d:.2e}"])
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet_row", "condition", "model", "variant", "seed_id", "stream_position",
                    "published", "generated", "diff"])
        w.writerows(out)

    print("SourceData_Fig4.xlsx, sheet d (Fig. 4d): np.random.default_rng(123).standard_normal,")
    print("600 draws, 50 per task pair and model; value = mean + sd * z per group.")
    print(f"  equal to np.round(generated, 16) exactly:        {n_exact16} of {len(rows)} cells")
    print(f"  largest |published - generated|:                 {worst:.2e}")
    per = {}
    for r, g in zip(rows[:1200], gen[:1200]):
        k = (r["condition"], r["model"], r["variant"])
        per[k] = per.get(k, 0) + (float(np.round(g, 16)) != float(r["value"]))
    for k, nmiss in per.items():
        if nmiss:
            print(f"    {' '.join(k)}: {nmiss} of 50 differ from np.round(generated, 16) in the 16th decimal")
    if bad:
        print("  not reproduced, sheet rows:", ", ".join(bad))
    print(f"{n_ok} of {len(rows)} cells reproduced (within half a unit of the 16th decimal place "
          f"plus one binary unit).")
    return 0 if n_ok == len(rows) else 1


def lp_check():
    """For each group: is there ANY real (a, b) with |published - (a + b z)| <= 5e-17 for all 50?

    `published` is taken as the 16-decimal number each stored double stands for.

    Solved exactly as a linear programme on the residuals (computed with fractions), in units
    of 1e-18. A negative margin means no affine map of these draws, in exact arithmetic,
    rounds to all 50 published values. Needs scipy.
    """
    from fractions import Fraction
    from scipy.optimize import linprog
    rows = list(csv.DictReader(open(HERE / "fig4d_source_data.csv", encoding="utf-8")))[:1200]
    z_all = np.random.default_rng(123).standard_normal(600)
    print("exact-arithmetic margin (1e-18 units) of the best affine fit within 5e-17, per group:")
    for i in range(24):
        grp = rows[50 * i: 50 * i + 50]
        k = (grp[0]["condition"], grp[0]["model"], grp[0]["variant"])
        start = 50 * (2 * PAIRS.index(k[0]) + MODELS.index(k[1]))
        z = z_all[start:start + 50]
        y = np.array([float(r["value"]) for r in grp])
        a0, b0 = np.linalg.lstsq(np.c_[np.ones(50), z], y, rcond=None)[0]
        # the published values as the 16-decimal numbers they stand for
        ydec = [Fraction(round(Fraction(yi) * 10**16), 10**16) for yi in y]
        res = [float((yi - Fraction(float(a0)) - Fraction(float(b0)) * Fraction(float(zi))) * 10**18)
               for yi, zi in zip(ydec, z)]
        A, B = [], []
        for ri, zi in zip(res, z):
            A += [[1, zi, 1], [-1, -zi, 1]]
            B += [50 + ri, 50 - ri]
        t = -linprog([0, 0, -1], A_ub=A, b_ub=B, bounds=[(None, None)] * 3).fun
        print(f"  {' '.join(k):24s} {t:+6.1f}  {'feasible' if t >= 0 else 'INFEASIBLE'}")


if __name__ == "__main__":
    if "--lp" in sys.argv:
        lp_check()
        sys.exit(0)
    sys.exit(main())
