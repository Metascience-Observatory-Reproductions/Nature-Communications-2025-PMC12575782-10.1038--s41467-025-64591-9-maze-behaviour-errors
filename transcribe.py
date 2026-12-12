"""Transcribe the Source Data sheets used here into CSV (needs the workbooks in sources/).

The Source Data archive (41467_2025_64591_MOESM7_ESM.zip, PMC Open Access bucket) unpacks to
sources/source_data/. Numbers are copied as the text stored in the workbook XML, so nothing is
reformatted. The CSVs are committed; this script only documents how they were made.
"""

import csv
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources" / "source_data"


def read_sheet(path, sheet_name):
    """Rows of one sheet as lists of cell text (shared strings resolved)."""
    z = zipfile.ZipFile(path)
    wb = z.read("xl/workbook.xml").decode()
    rels = z.read("xl/_rels/workbook.xml.rels").decode()
    rid = re.search(r'<sheet name="%s" sheetId="\d+" r:id="(rId\d+)"' % re.escape(sheet_name), wb).group(1)
    target = re.search(r'Id="%s"[^>]*Target="([^"]+)"' % rid, rels)
    if target is None:
        target = re.search(r'Target="([^"]+)"[^>]*Id="%s"' % rid, rels)
    target = target.group(1).lstrip("/")
    if not target.startswith("xl/"):
        target = "xl/" + target
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        ss = z.read("xl/sharedStrings.xml").decode()
        shared = [re.sub(r"<[^>]+>", "", si) for si in re.findall(r"<si>(.*?)</si>", ss, re.S)]
    xml = z.read(target).decode()
    rows = {}
    for rnum, body in re.findall(r'<row r="(\d+)"[^>]*>(.*?)</row>', xml, re.S):
        cells = {}
        for ref, attrs, inner in re.findall(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', body, re.S):
            m = re.search(r"<v>(.*?)</v>", inner or "")
            if m is None:
                continue
            v = m.group(1)
            if 't="s"' in attrs:
                v = shared[int(v)]
            cells[ref] = v
        rows[int(rnum)] = cells
    return rows


def col(rows, r, c):
    return rows.get(r, {}).get(c, "")


def write(name, header, data):
    with open(HERE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)
    print(f"{name}: {len(data)} rows")


# Fig. 4d: SourceData_Fig4.xlsx, sheet d (rows 2-2401)
d = read_sheet(SRC / "SourceData_Fig4.xlsx", "d")
write("fig4d_source_data.csv", ["sheet_row", "condition", "model", "variant", "seed_id", "value"],
      [[r] + [col(d, r, c) for c in "ABCDE"] for r in range(2, 2402)])

# Fig. 4c: SourceData_Fig4.xlsx, sheet c, per-seed block (rows 24-1023)
c = read_sheet(SRC / "SourceData_Fig4.xlsx", "c")
write("fig4c_per_seed.csv", ["sheet_row", "condition", "model", "variant", "seed_id", "value"],
      [[r] + [col(c, r, k) for k in "ABCDE"] for r in range(24, 1024)])

# Supplementary Figs. S12d, S12e and S13: the same per-seed values filed again
rows = []
s12d = read_sheet(SRC / "SM" / "SourceData_S12.xlsx", "d")
for r in range(2, 1202):
    rows.append(["SourceData_S12.xlsx", "d", r, col(s12d, r, "A"), "", col(s12d, r, "B"),
                 col(s12d, r, "C"), col(s12d, r, "D"), col(s12d, r, "E")])
s12e = read_sheet(SRC / "SM" / "SourceData_S12.xlsx", "e")
for r in range(22, 664):
    rows.append(["SourceData_S12.xlsx", "e", r, col(s12e, r, "A"), col(s12e, r, "B"), col(s12e, r, "C"),
                 col(s12e, r, "D"), col(s12e, r, "E"), col(s12e, r, "F")])
s13 = read_sheet(SRC / "SM" / "SourceData_S13.xlsx", "panel_data")
for r in range(2, 644):
    rows.append(["SourceData_S13.xlsx", "panel_data", r, col(s13, r, "A"), col(s13, r, "B"),
                 col(s13, r, "C"), "", col(s13, r, "D"), col(s13, r, "E")])
write("supplementary_copies.csv",
      ["file", "sheet", "sheet_row", "pair", "title", "model", "variant", "seed_id", "value"], rows)

write("s12e_summary.csv", ["sheet_row", "pair", "title", "model", "mean", "sem"],
      [[r] + [col(s12e, r, k) for k in "ABCDE"] for r in range(2, 20)])
