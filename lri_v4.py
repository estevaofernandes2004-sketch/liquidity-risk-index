"""
Liquidity Risk Index v4 - everything the baseline needs, in one module.

  1  Rules        components, signs, minimum components, ruler window, input files
  2  Data         reads the original SIR and INE files and builds the regional and municipal panels
  3  Index        mid-ECDF score, v4_all, v4_past, score_on_ruler, national index, flag, breadth, build_v4
  4  Checks       PCA weight check, episodes, v4_all vs v4_past

Only the study window (STUDY_WINDOW, 2015Q1-2026Q2) is used: it is the only period in which all five
regions have data. Earlier quarters are read from the original files (the trailing four-quarter
transactions of 2015 need 2014) but are never scored, tabulated or saved.

Every unit of a level (region or municipality) is measured against one common reference (the "ruler").
  v4_all    ruler = every unit-quarter in the study window; the main, descriptive version.
            Called the "full-window index" in the thesis, the README and the notebook text.
  v4_past   ruler = every unit-quarter from 2015Q1 up to t (no later data); from 2017Q4, never revised.
            Called the "real-time index" in the thesis, the README and the notebook text.
Score = mid-ECDF against the ruler: (#ruler < x + #ruler <= x) / (2 * #ruler), 0 = most liquid, 1 = least.
Blanks are never filled; nothing is tuned.
"""
import glob
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================================================
# 1 · RULES
# =====================================================================================================
SIGNS_REG = {"absorption_time": +1, "pct_repriced": +1, "revision_rate": -1, "discount": -1, "turnover": -1}
SIGNS_MUNI = {k: SIGNS_REG[k] for k in ["absorption_time", "pct_repriced", "revision_rate", "discount"]}
MIN_REG, MIN_MUNI = 4, 3                     # minimum components: 4 of 5 regionally, 3 of 4 municipally
STUDY_WINDOW = ("2015Q1", "2026Q2")          # the only period used, for every region and municipality
REF_WINDOW = STUDY_WINDOW                    # quarters that build the v4_all ruler
BURN_IN = 12                                 # v4_past needs a ruler of 12 quarters (first value 2017Q4)
BURN_IN_CHECK = 20                           # longer burn-in, shown only as a check
FLAG_THRESHOLD = 0.5                         # flag = index above the middle of the ruler
MUNI_SIR_REGIONS = ["AM Lisboa", "AM Porto", "Algarve"]      # the dense set (near-complete SIR coverage)
SIR_REGIONS = ["AM Lisboa", "AM Porto", "Algarve", "Norte", "Centro", "Alentejo"]
EPISODES = {"2016–19 recovery": ("2016Q1", "2019Q4"), "Covid 2020": ("2020Q2", "2020Q4"),
            "Rate shock 2023": ("2023Q1", "2023Q4"), "2025–26": ("2025Q1", "2026Q2")}
U_MUNI = ["sir_region", "municipality"]

# the 18 original files in data/ and their SHA-256 (dwelling stock: see STOCK_FILES)
INPUT_HASHES = {
    "Regiões_oferta.xlsx": "1267f6c244104ec9fe6e8bcb8d54a0eb0969fb02d40a8eb56b7a171430fe8562",
    "Regiões_venda.xlsx": "c631f6aa025e5d9cafe85188d625945798090b24f6fade91ccba0d87a48f438a",
    "completions_long.csv": "dacf1c8826a70b42c8497d24a324e6a4d4ad1b2c088b932cb1af15c5c75b33d3",
    "Alojamentos familiares clássicos 10-01.csv": "2882b30d71f6a807ae9ab10484c1b225354c0309f1f663b10af415d334cfc78d",
    "Alojamentos familiares clássicos 22-11.csv": "c4af0d99aaa9373be70e0e85e32c456b0c148757be1de5132763ff7b856ca8d6",
    "transactions_long.csv": "985cf6426833fedb9dcfe5fde80fe9a03df9e4517d582395e639304a8f9a2405",
    "municipios/oferta/AM Porto - municipios.xlsx": "ce5a54dad55c542bd2c6ce1bfc88584ad6a6ae3a8c33ad950a54c28da4e09a2f",
    "municipios/oferta/AM_Lisboa_municipios_MERGED.xlsx": "ddcc0258fbc2bb15d454a1b5d2c1cbbdbc016a4506a47fbd5e3e9ef32b4c2e4f",
    "municipios/oferta/Alentejo_municipios_MERGED.xlsx": "fae924e8ec88ddd95be62a50da82537654df950d0f4bae4a582fb5ebb1923e94",
    "municipios/oferta/Algarve - municipios.xlsx": "5e9a94fc739956f2a1420f5073c7030eaccb75539f01ee4614264e421de64934",
    "municipios/oferta/Centro_municipios_MERGED.xlsx": "4ec697bf271021c8cb52970dc96784e2509f7cdc021fc2a9886c41a8fd631493",
    "municipios/oferta/Norte_municipios_MERGED.xlsx": "031d24cef6375db8fd5f4f2f9eede3b96515e90042ed7aad367779ece6b5cf8c",
    "municipios/venda/AM Lisboa - municipios.xlsx": "1e15168e8837f5362d3b0c3846e97998a4c0e1e50571f9a7eac09904510fc46d",
    "municipios/venda/AM Porto - municipios.xlsx": "c98b89b9c76aa8a29950774c4cc3e7f398a6b35d249348d0fdc980833e34a3f2",
    "municipios/venda/Alentejo - municipios reunidos.xlsm": "e8285afc7ebe6e86e0d9dbb12aa27458dd15cdb83379cfcf98009fa09a1cdf66",
    "municipios/venda/Algarve - municipios.xlsx": "e03862f3e8ac1fc198a649a3988959b44643006d07b5017f01c2c66063094712",
    "municipios/venda/Centro - municipios reunidos.xlsx": "47ceae477b74ff3c24b232d3426ce90115eb3ec789e9588fa8130f0ed1cfed90",
    "municipios/venda/Norte - municipios.xlsx": "fe65c33ec5f9c533de128a09f4e423b75f3dcae8239b8747035ef175423faefd",
}


def check_inputs(data_dir, hashes=INPUT_HASHES):
    """Stop if an original file is missing or has changed since its hash was recorded."""
    for f, h in hashes.items():
        got = hashlib.sha256((Path(data_dir) / f).read_bytes()).hexdigest()
        assert got == h, f"{f} has changed since its hash was recorded (expected {h[:12]}…, got {got[:12]}…)"
    print(f"All {len(hashes)} original files present and unchanged")


def inputs_fingerprint(hashes=INPUT_HASHES):
    """One hash of the list of input files and their hashes: the panels are rebuilt when it changes."""
    return hashlib.sha256("|".join(f"{f}:{h}" for f, h in sorted(hashes.items())).encode()).hexdigest()


# =====================================================================================================
# 2 · DATA: panels from the original files
# AM Porto merged into Norte for the regional panel, crosswalks, stock
# interpolation and roll-forward, SIR blanks kept blank.
# =====================================================================================================
REGIONS = ["Norte", "Centro", "AM Lisboa", "Alentejo", "Algarve"]


CROSSWALK_FLOWS = {
    "Norte": ["Norte"],                                  # INE Norte already contains AM Porto
    "Centro": ["Centro", "Oeste e Vale do Tejo"],        # SIR Centro contains all of OVT (incl. Lezíria)
    "AM Lisboa": ["Grande Lisboa", "Península de Setúbal"],
    "Alentejo": ["Alentejo"],
    "Algarve": ["Algarve"],
}


# Dwelling stock. INE's annual stock of classical family dwellings by municipality,
# summed to SIR's regions on the same map as the transactions (NUTS 2024): Lezíria do Tejo (NUTS III 185 in the
# NUTS 2013 codes) goes to Centro, as in SIR's Centro and in INE's Oeste e Vale do Tejo. The two files are INE's own exports, unchanged.
STOCK_FILES = ["Alojamentos familiares clássicos 10-01.csv",      # 2001-2010, NUTS 2002 codes
               "Alojamentos familiares clássicos 22-11.csv"]      # 2011-2022, NUTS 2013 codes
NUTS2_TO_SIR = {"11": "Norte", "16": "Centro", "17": "AM Lisboa", "18": "Alentejo", "15": "Algarve"}
LEZIRIA = "185"                                  # NUTS 2013 code of Lezíria do Tejo: counted in Centro
CROSSWALK_STOCK = {"Norte": "municipalities of NUTS II Norte", "Centro": "NUTS II Centro + Lezíria do Tejo",
                   "AM Lisboa": "municipalities of AM Lisboa", "Alentejo": "NUTS II Alentejo − Lezíria do Tejo",
                   "Algarve": "municipalities of Algarve"}


SIR_BORDER_CHANGE = "2020Q1"


SIR_OLD_BORDER_REGIONS = ["Centro", "Alentejo"]


def _q(s):
    """'2012/3 Trimestre' -> Period('2012Q3')"""
    return pd.PeriodIndex(s.str.replace(r"(\d{4})/(\d) Trimestre", r"\1Q\2", regex=True), freq="Q")


def _read_sir_regional(path):
    """Stream the 'Dados Normalizados' sheet of a SIR regional workbook (Regiões_*.xlsx),
    keeping only concelho = Total, tipologia = Total, estado = Total. ~5 s per 35 MB file."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    ws = wb["Dados Normalizados"]
    rows, hdr = [], None
    for r in ws.iter_rows(values_only=True):
        if hdr is None:
            hdr = r
            continue
        if r[3] == "Total" and r[8] == "Total" and r[9] == "Total":
            rows.append(r)
    wb.close()
    d = pd.DataFrame(rows, columns=hdr)
    d["n"] = pd.to_numeric(d["n"], errors="coerce")
    d["media"] = pd.to_numeric(d["media"], errors="coerce")
    return d


def load_sir(path_oferta, path_vendas):
    """Return a wide quarterly panel (period, region) with raw SIR regional variables read
    directly from the two SIR regional workbooks (oferta, vendas), with AM Porto merged
    into Norte (counts summed, averages count-weighted)."""
    frames = []
    for path in (path_oferta, path_vendas):
        d = _read_sir_regional(path)
        d["period"] = _q(d["data"])
        d["value"] = d["media"].where(d["media"].notna(), d["n"])
        frames.append(d[["period", "regiao", "var", "value"]])
    long = pd.concat(frames)
    wide = long.pivot_table(index=["period", "regiao"], columns="var", values="value", aggfunc="first")
    wide = wide.rename(columns={
        "Fogos em Oferta": "listings", "Fogos Vendidos": "sales",
        "Tempo de Absorção (meses)": "absorption_time",
        "% de Fogos com Revisão de Valor": "pct_repriced",
        "Taxa de Revisão de Preços": "revision_rate",
        "Taxa de Desconto": "discount",
    })
    keep = ["listings", "sales", "absorption_time", "pct_repriced", "revision_rate", "discount"]
    wide = wide[keep].reset_index().rename(columns={"regiao": "region"})

    # --- merge AM Porto into Norte -------------------------------------------------
    n = wide[wide.region == "Norte"].set_index("period")
    p = wide[wide.region == "AM Porto"].set_index("period")
    idx = n.index.union(p.index)
    n, p = n.reindex(idx), p.reindex(idx)
    m = pd.DataFrame(index=idx)
    m["region"] = "Norte"
    m["listings"] = n.listings.fillna(0) + p.listings.fillna(0)
    m["sales"] = n.sales.fillna(0) + p.sales.fillna(0)

    def wavg(col, w_n, w_p):
        num = (n[col] * w_n).fillna(0) + (p[col] * w_p).fillna(0)
        den = w_n.where(n[col].notna(), 0).fillna(0) + w_p.where(p[col].notna(), 0).fillna(0)
        return (num / den).where(den > 0)

    m["absorption_time"] = wavg("absorption_time", n.sales, p.sales)
    m["discount"] = wavg("discount", n.sales, p.sales)
    m["pct_repriced"] = wavg("pct_repriced", n.listings, p.listings)
    # revision size: weight by number of repriced listings
    m["revision_rate"] = wavg("revision_rate", n.listings * n.pct_repriced / 100, p.listings * p.pct_repriced / 100)
    m.loc[m.listings == 0, "listings"] = np.nan
    m.loc[m.sales == 0, "sales"] = np.nan

    wide = wide[~wide.region.isin(["Norte", "AM Porto"])]
    wide = pd.concat([wide, m.reset_index()[wide.columns]])
    wide = wide[wide.region.isin(REGIONS)].sort_values(["region", "period"]).reset_index(drop=True)
    return wide


def add_derived(panel):
    """Columns that need both SIR and INE: months of supply (sales count from INE) and the
    SIR old-borders marker (Centro and Alentejo before 2020Q1)."""
    panel = panel.copy()
    panel["months_of_supply"] = panel.listings / (panel.transactions / 3)
    old = panel.region.isin(SIR_OLD_BORDER_REGIONS) & (panel.period < pd.Period(SIR_BORDER_CHANGE, freq="Q"))
    panel["sir_old_borders"] = old.astype(int)
    return panel


def _read_ine_transactions(path):
    """Parse INE's raw quarterly transactions export (semicolon-separated, latin-1,
    period written once per block, regions prefixed with codes)."""
    import re
    rows, period = [], None
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.rstrip("\n").split(";")
            if len(p) < 3:
                continue
            m = re.match(r"(\d)\.º Trimestre de (\d{4})", p[0])
            if m:
                period = f"{m.group(2)}Q{m.group(1)}"
            if period and re.match(r"^[0-9A-Z]+: ", p[1]) and p[2].strip().isdigit():
                rows.append((period, p[1].split(": ", 1)[1], int(p[2])))
    return pd.DataFrame(rows, columns=["period", "ine_region", "transactions"])


def _read_ine_completions(path):
    """Parse INE's raw quarterly completions export (wide: one row per region, quarters in columns)."""
    import re
    with open(path, encoding="latin-1") as f:
        lines = [l.rstrip("\n").split(";") for l in f]
    hdr = next(l for l in lines if len(l) > 2 and any("Trimestre de" in c for c in l[1:]))
    periods = []
    for h in hdr:
        m = re.match(r"(\d)\.º Trimestre de (\d{4})", h)
        periods.append(f"{m.group(2)}Q{m.group(1)}" if m else None)
    rows = []
    for l in lines:
        if re.match(r"^[0-9A-Z]+: ", l[0]):
            for i, v in enumerate(l[1:], 1):
                if i < len(periods) and periods[i] and v.strip().isdigit():
                    rows.append((periods[i], l[0].split(": ", 1)[1], int(v)))
    return pd.DataFrame(rows, columns=["period", "ine_region", "completions"])


def _read_ine(path, col, raw_reader):
    """Accept either the tidy table (period, ine_region, <col>) or INE's raw export."""
    try:
        d = pd.read_csv(path)
        if {"period", "ine_region", col} <= set(d.columns):
            return d[["period", "ine_region", col]]
    except Exception:
        pass
    return raw_reader(path)


def _read_ine_stock(path):
    """Parse an INE export of the annual stock of classical family dwellings by geography (semicolon-separated,
    latin-1, one row per geography, years in columns). Returns year, code, name, stock."""
    import re
    with open(path, encoding="latin-1") as f:
        lines = [l.rstrip("\n").split(";") for l in f]
    hdr = next(l for l in lines if len(l) > 2 and l[1].strip().isdigit() and len(l[1].strip()) == 4)
    years = [int(y) for y in hdr[1:] if y.strip().isdigit()]
    rows = []
    for l in lines:
        m = re.match(r"^([0-9A-Z]+): (.+)$", l[0].strip())
        if m:
            for y, v in zip(years, l[1:1 + len(years)]):
                if v.strip().isdigit():
                    rows.append((y, m.group(1), m.group(2).strip(), int(v)))
    return pd.DataFrame(rows, columns=["year", "code", "name", "stock"])


def load_stock(data_dir, files=STOCK_FILES):
    """Annual dwelling stock (31 Dec) of the five SIR regions, summed from INE's municipal stock, plus INE's
    Continente total for the consistency check. Each mainland municipality is assigned by its NUTS 2013 code in
    the latest file (Lezíria do Tejo to Centro), and the same assignment is used for every year, so the regions
    keep the same territory throughout. Returns year, region, stock."""
    d = pd.concat([_read_ine_stock(os.path.join(str(data_dir), f)) for f in files], ignore_index=True)
    assert not d.duplicated(["year", "code", "name"]).any(), "a year appears in two stock files"
    mun = d[(d.code.str.len() == 7) & d.code.str.startswith("1")].copy()          # mainland municipalities
    latest = mun[mun.year == mun.year.max()]
    to_sir = {n: ("Centro" if c.startswith(LEZIRIA) else NUTS2_TO_SIR[c[:2]]) for c, n in zip(latest.code, latest.name)}
    mun["region"] = mun.name.map(to_sir)
    assert mun.region.notna().all(), f"municipalities without a region: {sorted(mun[mun.region.isna()].name.unique())}"
    assert (mun.groupby("year").name.nunique() == len(to_sir)).all(), "a year does not have every mainland municipality"
    reg = mun.groupby(["year", "region"], as_index=False).stock.sum()
    cont = d[d.code == "1"].assign(region="Continente")[["year", "region", "stock"]]
    return pd.concat([reg, cont], ignore_index=True).sort_values(["region", "year"]).reset_index(drop=True)


def load_ine(path_tr, path_co, stock):
    """Return quarterly (period, region) turnover panel on SIR regions. transactions and
    completions may be the tidy tables (period, ine_region, value) or INE's raw exports;
    stock is the annual regional stock from load_stock (year, region, stock)."""
    tr = _read_ine(path_tr, "transactions", _read_ine_transactions)
    co = _read_ine(path_co, "completions", _read_ine_completions)
    st = stock
    tr["period"] = pd.PeriodIndex(tr.period, freq="Q")
    co["period"] = pd.PeriodIndex(co.period, freq="Q")
    def to_sir(df, col):
        out = []
        for r, parts in CROSSWALK_FLOWS.items():
            s = df[df.ine_region.isin(parts)].groupby("period")[col].sum(min_count=len(parts))
            out.append(s.rename(col).to_frame().assign(region=r))
        return pd.concat(out).reset_index()

    trq = to_sir(tr, "transactions")
    coq = to_sir(co, "completions")
    panel = trq.merge(coq, on=["period", "region"], how="outer").sort_values(["region", "period"])

    # stock: annual (31 Dec) -> Q4 anchors, linear interpolation in between,
    # rolled forward from 2022Q4 with cumulative completions
    rows = []
    for r in CROSSWALK_FLOWS:
        s = st[st.region == r].set_index("year")["stock"]
        pr = panel[panel.region == r].set_index("period")
        stock = pd.Series(np.nan, index=pr.index)
        for y, v in s.items():
            q = pd.Period(f"{y}Q4", freq="Q")
            if q in stock.index:
                stock[q] = v
        stock = stock.interpolate(limit_area="inside")
        last = pd.Period("2022Q4", freq="Q")
        after = stock.index > last
        stock[after] = s.loc[2022] + pr.loc[after, "completions"].cumsum()
        df = stock.rename("stock").to_frame().assign(region=r)
        df["stock_estimated"] = (df.index > last).astype(int)
        rows.append(df.reset_index())
    panel = panel.merge(pd.concat(rows), on=["period", "region"], how="left")
    panel["transactions_4q"] = panel.groupby("region")["transactions"].transform(lambda x: x.rolling(4).sum())
    panel["turnover"] = panel.transactions_4q / panel.stock * 100  # % of stock per year
    return panel

# the four SIR components of the municipal index (lri_muni.COMPONENTS_MUNI, same order)
COMPONENTS_MUNI = ["absorption_time", "pct_repriced", "revision_rate", "discount"]

SIR_TO_V3 = {"AM Lisboa": "AM Lisboa", "AM Porto": "Norte", "Norte": "Norte",
             "Centro": "Centro", "Alentejo": "Alentejo", "Algarve": "Algarve"}


_RENAME = {
    "Fogos em Oferta": "listings", "Fogos Vendidos": "sales",
    "Tempo de Absorção (meses)": "absorption_time",
    "% de Fogos com Revisão de Valor": "pct_repriced",
    "Taxa de Revisão de Preços": "revision_rate",
    "Taxa de Desconto": "discount",
}


_OFERTA_VARS = {"Fogos em Oferta"}


_VENDAS_VARS = {"Fogos Vendidos"}


def _read_sir_municipal(path):
    """Stream 'Dados Normalizados' of one SIR municipal workbook: municipality rows only
    (concelho != Total), freguesia, tipologia and estado = Total."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    ws = wb["Dados Normalizados"]
    rows, hdr = [], None
    for r in ws.iter_rows(values_only=True):
        if hdr is None:
            hdr = r
            continue
        if r and r[3] not in (None, "Total") and r[5] == "Total" and r[8] == "Total" and r[9] == "Total":
            rows.append(r)
    wb.close()
    d = pd.DataFrame(rows, columns=hdr)
    d["n"] = pd.to_numeric(d["n"], errors="coerce")
    d["media"] = pd.to_numeric(d["media"], errors="coerce")
    v = set(d["var"].unique())
    d.attrs["kind"] = "oferta" if v & _OFERTA_VARS else ("vendas" if v & _VENDAS_VARS else "?")
    return d


def load_sir_muni(folder):
    """Read every .xlsx/.xlsm workbook in `folder` and return a quarterly municipal panel:
    period, sir_region, region (v3), municipality, listings, sales and the four SIR components.
    Also returns a table of the files read (region, kind, municipalities, rows)."""
    paths = sorted(glob.glob(os.path.join(folder, "**", "*.xls[xm]"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"no .xlsx/.xlsm workbooks found in {folder} or its subfolders")
    frames, files = [], []
    for p in paths:
        d = _read_sir_municipal(p)
        files.append({"file": os.path.relpath(p, folder), "sir_region": ", ".join(sorted(d.regiao.unique())),
                      "kind": d.attrs["kind"], "municipalities": d.concelho.nunique(), "rows": len(d)})
        frames.append(d)
    long = pd.concat(frames, ignore_index=True)
    long = long[long["var"].isin(_RENAME)]
    long["period"] = _q(long["data"])
    long["value"] = long["media"].where(long["media"].notna(), long["n"])
    key = ["period", "regiao", "concelho", "var"]
    dup = long[long.duplicated(key, keep=False)]
    if len(dup) and dup.groupby(key)["value"].nunique(dropna=False).max() > 1:
        raise ValueError("the same municipality-quarter-variable appears with different values in two files")
    wide = long.pivot_table(index=["period", "regiao", "concelho"], columns="var", values="value", aggfunc="first")
    wide = wide.rename(columns=_RENAME).reset_index().rename(columns={"regiao": "sir_region", "concelho": "municipality"})
    for c in _RENAME.values():
        if c not in wide:
            wide[c] = np.nan
    wide["region"] = wide.sir_region.map(SIR_TO_V3)
    cols = ["period", "region", "sir_region", "municipality", "listings", "sales", *COMPONENTS_MUNI]
    wide = wide[cols].sort_values(["region", "municipality", "period"]).reset_index(drop=True)
    return wide, pd.DataFrame(files)


def build_panels(data_dir):
    """Regional and municipal quarterly panels from the original files in data_dir, plus the list of
    municipal workbooks read. Takes about 2 minutes (streams the SIR workbooks)."""
    data_dir = str(data_dir)
    sir = load_sir(os.path.join(data_dir, "Regiões_oferta.xlsx"), os.path.join(data_dir, "Regiões_venda.xlsx"))
    ine = load_ine(os.path.join(data_dir, "transactions_long.csv"), os.path.join(data_dir, "completions_long.csv"),
                   load_stock(data_dir))
    reg = sir.merge(ine, on=["period", "region"], how="outer").sort_values(["region", "period"]).reset_index(drop=True)
    reg = add_derived(reg)
    muni, files = load_sir_muni(os.path.join(data_dir, "municipios"))
    return reg, muni, files


def study_window(df, window=STUDY_WINDOW):
    """Keep only the quarters of the study window (period becomes a quarterly Period)."""
    d = df.copy()
    d["period"] = pd.PeriodIndex(d.period, freq="Q")
    a, b = (pd.Period(q, "Q") for q in window)
    return d[(d.period >= a) & (d.period <= b)].reset_index(drop=True)


def regional_panel(qp):
    """Regional panel: the five regions, study window only."""
    d = study_window(qp)
    return d[d.region.isin(REGIONS)].sort_values(["region", "period"]).reset_index(drop=True)


def municipal_panel(qm, sir_regions=MUNI_SIR_REGIONS, start=STUDY_WINDOW[0]):
    """Municipal panel from `start` to the end of the study window; sir_regions=None keeps every municipality."""
    d = study_window(qm, (start, STUDY_WINDOW[1]))
    if sir_regions is not None:
        d = d[d.sir_region.isin(sir_regions)]
    return d.reset_index(drop=True)


# =====================================================================================================
# 3 · INDEX
# =====================================================================================================
def mid_ecdf(x, ref):
    """Mid-ECDF of the values x against the ruler ref (NaN in x stays NaN)."""
    ref = np.sort(np.asarray(ref, float)[~np.isnan(ref)])
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    if len(ref) == 0:
        return out
    lo = np.searchsorted(ref, x[ok], side="left")
    hi = np.searchsorted(ref, x[ok], side="right")
    out[ok] = (lo + hi) / (2 * len(ref))
    return out


def _finish(sc, comps, min_c, name):
    """Index = equal-weight mean of the component scores, when at least min_c components exist."""
    n = sc[comps].notna().sum(axis=1)
    sc["n_components"] = n
    sc[name] = sc[comps].mean(axis=1).where(n >= min_c)
    return sc


def build_v4_all(panel, unit_cols, signs, min_c, ref_window=REF_WINDOW, name="lri_v4_all"):
    """v4_all: each component scored against all unit-quarters in ref_window (the full-sample ruler)."""
    p = panel.copy()
    r0, r1 = (pd.Period(q, "Q") for q in ref_window)
    in_ref = (p.period >= r0) & (p.period <= r1)
    sc = p[["period", *unit_cols]].copy()
    for c, s in signs.items():
        v = s * p[c].astype(float)
        sc[c] = mid_ecdf(v.values, v[in_ref].values)
    return _finish(sc, list(signs), min_c, name)


def build_v4_past(panel, unit_cols, signs, min_c, ref_start=REF_WINDOW[0], burn_in=BURN_IN, name="lri_v4_past"):
    """v4_past: at t, each component scored against all unit-quarters with ref_start <= period <= t."""
    p = panel[panel.period >= pd.Period(ref_start, "Q")].copy()
    periods = sorted(p.period.unique())
    rows = []
    for i, t in enumerate(periods):
        if i + 1 < burn_in:                      # the ruler must span burn_in quarters (t included)
            continue
        ref = p[p.period <= t]
        cur = p[p.period == t]
        sc = cur[["period", *unit_cols]].copy()
        for c, s in signs.items():
            sc[c] = mid_ecdf((s * cur[c].astype(float)).values, (s * ref[c].astype(float)).values)
        rows.append(sc)
    sc = pd.concat(rows, ignore_index=True)
    return _finish(sc, list(signs), min_c, name)


def score_on_ruler(panel, ruler_end, unit_cols, signs, min_c, ref_start=REF_WINDOW[0], name="lri"):
    """Scores of EVERY row of `panel` measured with the ruler known at `ruler_end`: all unit-quarters with
    ref_start <= period <= ruler_end. Same rule as v4 (mid-ECDF, equal weights, minimum components).
    Scoring the quarter `ruler_end` itself reproduces v4_past for that quarter; scoring an earlier or a
    later quarter puts it on the same scale, which is what the ML layer needs."""
    p = panel.copy()
    p["period"] = pd.PeriodIndex(p.period, freq="Q")
    t = pd.Period(str(ruler_end), "Q")
    ref = p[(p.period >= pd.Period(ref_start, "Q")) & (p.period <= t)]
    sc = p[["period", *unit_cols]].copy()
    for c, s in signs.items():
        sc[c] = mid_ecdf((s * p[c].astype(float)).values, (s * ref[c].astype(float)).values)
    return _finish(sc, list(signs), min_c, name)


def add_quality(sc, panel, col, unit_cols=("sir_region", "municipality")):
    """Quality columns for municipal scores: SIR sales and listings of the quarter and the number of
    scored quarters of the municipality."""
    unit_cols = list(unit_cols)
    out = sc.merge(panel[["period", *unit_cols, "sales", "listings"]], on=["period", *unit_cols], how="left")
    nq = out[out[col].notna()].groupby(unit_cols).size().rename("scored_quarters")
    out = out.merge(nq, left_on=unit_cols, right_index=True, how="left")
    out["scored_quarters"] = out["scored_quarters"].fillna(0).astype(int)
    return out


def national(scores, reg_panel, col, weight_col="transactions_4q"):
    """Transaction-weighted mean of a regional score, weights renormalised over the regions present."""
    d = scores.merge(reg_panel[["period", "region", weight_col]], on=["period", "region"]).dropna(subset=[col, weight_col])
    num = (d[col] * d[weight_col]).groupby(d.period).sum()
    den = d[weight_col].groupby(d.period).sum()
    return pd.DataFrame({f"{col}_national": num / den, "n_regions": d.groupby("period").size()}).reset_index()


def flag(x, threshold=FLAG_THRESHOLD):
    """1 when the index is above the threshold, 0 when at or below, NaN when there is no index."""
    return (x > threshold).astype(float).where(x.notna())


def breadth(mun, col, by="region"):
    """Share of the scored municipalities of each region whose index is above FLAG_THRESHOLD, per quarter."""
    d = mun.dropna(subset=[col])
    g = d.assign(_f=(d[col] > FLAG_THRESHOLD).astype(float)).groupby([by, "period"])
    return pd.DataFrame({"breadth": g["_f"].mean(), "n_scored": g.size()}).reset_index()


def aggregate_to_region(mun, panel, col, by="region"):
    """SIR-sales-weighted mean of the municipal index per region and quarter."""
    d = mun[["period", *U_MUNI, by, col]].merge(panel[["period", *U_MUNI, "sales"]], on=["period", *U_MUNI], how="left")
    d = d.dropna(subset=[col, "sales"])
    num = (d[col] * d["sales"]).groupby([d[by], d.period]).sum()
    den = d["sales"].groupby([d[by], d.period]).sum()
    return (num / den).rename("lri_muni_agg").reset_index()


def build_v4(qp, qm):
    """Build every v4 table from the two panels (study window only). Returns a dict:
      RP, MA      the regional and the all-municipality panels used
      reg_all     regional v4_all      reg_past   regional v4_past      (component scores, index, flag)
      nat         national v4_all and v4_past, one row per quarter
      mun_all     municipal v4_all     mun_past   municipal v4_past     (all mainland municipalities,
                  national ruler; the dense set's own-ruler index is an extra column, lri_muni_dense_*)
    """
    RP, MA, MD = regional_panel(qp), municipal_panel(qm, sir_regions=None), municipal_panel(qm)
    reg_all = build_v4_all(RP, ["region"], SIGNS_REG, MIN_REG)
    reg_past = build_v4_past(RP, ["region"], SIGNS_REG, MIN_REG)
    for d, c in ((reg_all, "lri_v4_all"), (reg_past, "lri_v4_past")):
        d[f"{c}_flag"] = flag(d[c])
        d["sir_old_borders"] = d.merge(RP[["period", "region", "sir_old_borders"]], on=["period", "region"],
                                       how="left").sir_old_borders.values
    nat = None
    for d, v in ((reg_all, "all"), (reg_past, "past")):
        n = national(d, RP, f"lri_v4_{v}").rename(columns={"n_regions": f"n_regions_{v}"})
        nat = n if nat is None else nat.merge(n, on="period", how="left")
    mun_all = add_quality(build_v4_all(MA, U_MUNI, SIGNS_MUNI, MIN_MUNI, name="lri_muni_v4_all"), MA, "lri_muni_v4_all")
    mun_past = build_v4_past(MA, U_MUNI, SIGNS_MUNI, MIN_MUNI, name="lri_muni_v4_past")
    # dense set (AM Lisboa, AM Porto, Algarve) measured with its own pooled ruler: kept as one extra column
    d_all = build_v4_all(MD, U_MUNI, SIGNS_MUNI, MIN_MUNI, name="lri_muni_dense_v4_all")
    d_past = build_v4_past(MD, U_MUNI, SIGNS_MUNI, MIN_MUNI, name="lri_muni_dense_v4_past")
    mun_all = mun_all.merge(d_all[["period", *U_MUNI, "lri_muni_dense_v4_all"]], on=["period", *U_MUNI], how="left")
    mun_past = mun_past.merge(d_past[["period", *U_MUNI, "lri_muni_dense_v4_past"]], on=["period", *U_MUNI], how="left")
    for d, c in ((mun_all, "lri_muni_v4_all"), (mun_past, "lri_muni_v4_past")):
        d[f"{c}_flag"] = flag(d[c])
        d.insert(1, "region", d.sir_region.map(SIR_TO_V3))      # the five regions of the regional index
    return dict(RP=RP, MA=MA, reg_all=reg_all, reg_past=reg_past, nat=nat, mun_all=mun_all, mun_past=mun_past)


# =====================================================================================================
# 4 · CHECKS
# =====================================================================================================
def _pca(X):
    X = np.asarray(X, float)
    w, Vv = np.linalg.eigh(np.cov(X, rowvar=False))
    o = np.argsort(w)[::-1]
    v = Vv[:, o[0]] * np.sign(Vv[:, o[0]].sum())
    return w[o], v, X @ v


def pca_weight_check(RP, draws=999, block=4, seed=42):
    """Do the data support equal weights? Components sign-adjusted and standardised within each region,
    complete region-quarters only, whole study window. Implied weight = first-component loading / sum of loadings.
    Uncertainty: moving-block bootstrap of quarters within each region.
    Returns (weights table, table by region, dict of summary numbers)."""
    KR = list(SIGNS_REG)
    c5 = RP.dropna(subset=KR).copy()
    for c, s in SIGNS_REG.items():
        c5[c] = s * c5[c]
    Z = c5.groupby("region")[KR].transform(lambda z: (z - z.mean()) / z.std())
    ev, load, score = _pca(Z)
    rng = np.random.default_rng(seed)
    groups = {r: g.reset_index(drop=True) for r, g in Z.assign(region=c5.region.values).groupby("region")}
    boot = []
    for _ in range(draws):
        parts = []
        for g in groups.values():
            n = len(g); st = rng.integers(0, n - (block - 1), int(np.ceil(n / block)))
            parts.append(g.iloc[np.concatenate([np.arange(s, s + block) for s in st])[:n]][KR])
        _, v, _ = _pca(pd.concat(parts)); boot.append(v / v.sum())
    boot = np.array(boot)
    weights = pd.DataFrame({"component": KR, "equal weight": 1 / len(KR), "PCA weight": load / load.sum(),
                            "90% low": np.percentile(boot, 5, axis=0), "90% high": np.percentile(boot, 95, axis=0)})
    c5["pc1"], c5["equal_weight_mean"] = score, Z.mean(axis=1).values
    by_reg = {}
    for r, g in c5.groupby("region"):
        zz = (g[KR] - g[KR].mean()) / g[KR].std(); e, vv, _ = _pca(zz)
        by_reg[r] = {"PC1 share": e[0] / e.sum(), **dict(zip(KR, vv / vv.sum())),
                     "corr data weights vs equal weights": g.pc1.corr(g.equal_weight_mean)}
    stats = {"complete region-quarters": len(c5), "PC1 share": ev[0] / ev.sum(), "PC2 share": ev[1] / ev.sum(),
             "eigenvalues": np.round(ev, 2), "corr data weights vs equal weights": c5.pc1.corr(c5.equal_weight_mean)}
    return weights, pd.DataFrame(by_reg).T, stats


def episodes(d, col, unit, eps=EPISODES):
    """Mean of col by unit in each episode."""
    out = {}
    for k, (a, b) in eps.items():
        s = d[(d.period >= pd.Period(a, "Q")) & (d.period <= pd.Period(b, "Q"))]
        out[k] = s.groupby(unit)[col].mean()
    return pd.DataFrame(out)


def all_vs_past(a_df, p_df, unit, a, p, label):
    """v4_all against v4_past on the quarters where both exist: (summary, mean difference by year)."""
    m = a_df[["period", *unit, a]].merge(p_df[["period", *unit, p]], on=["period", *unit]).dropna()
    m["diff"] = m[p] - m[a]
    within_q = m.groupby("period")[[a, p]].apply(lambda g: g[a].corr(g[p]) if len(g) >= 3 else np.nan).median()
    within_u = m.groupby(unit)[[a, p]].apply(lambda g: g[a].corr(g[p]) if len(g) >= 8 else np.nan).median()
    by_year = m.groupby(m.period.dt.year)["diff"].mean().rename(label)
    summ = pd.Series({"rows": len(m), "units": m[unit[-1]].nunique(), "first quarter": str(m.period.min()),
                      "pooled correlation": m[a].corr(m[p]), "median correlation within a quarter": within_q,
                      "median correlation within a unit over time": within_u,
                      "mean absolute difference": m["diff"].abs().mean(), "mean difference (past - all)": m["diff"].mean()}, name=label)
    return summ, by_year
