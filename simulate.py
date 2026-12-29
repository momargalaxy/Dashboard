"""Replay May-Oct 2026 demand under two reorder rules; check accuracy by group."""
import warnings, numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
warnings.filterwarnings("ignore")
d = pd.read_excel("Inventory_Cleaned_and_Results.xlsx", sheet_name="Clean_Data", parse_dates=["Transaction_Date"])
train = d[d.Transaction_Date < "2026-05-01"]
days = pd.date_range("2026-05-01", "2026-10-31")
z = {"A": 1.645, "B": 1.405, "C": 1.282}
rng = np.random.default_rng(42)
rows = []
for item, g in d.groupby("Item_Code"):
    t = train[train.Item_Code == item]
    m = t.set_index("Transaction_Date").Issued_Qty.resample("MS").sum().iloc[-12:]
    lt = t.Actual_Lead_Time_Days.dropna().to_numpy()
    demand = g.groupby("Transaction_Date").Issued_Qty.sum().reindex(days, fill_value=0).to_numpy()
    L, sL = lt.mean() / 30.4, lt.std() / 30.4
    ss = z[g.ABC.iloc[0]] * np.sqrt(L * m.std() ** 2 + (m.mean() * sL) ** 2)
    cost, q = g.Unit_Cost_EGP.median(), int(np.ceil(m.mean()))
    for policy, s in [("No safety stock", 0), ("With safety stock", ss)]:
        rop = m.mean() * L + s
        short, stock, sims = 0, 0, 300
        r = np.random.default_rng(1)
        for _ in range(sims):
            on, pipe = rop + q / 2, []
            for day, x in enumerate(demand):
                on += sum(n for a, n in pipe if a == day); pipe = [(a, n) for a, n in pipe if a > day]
                served = min(on, x); on -= served; short += x - served
                while on + sum(n for _, n in pipe) <= rop:
                    pipe.append((day + int(r.choice(lt)), q))
                stock += on
        rows.append((item, g.ABC.iloc[0], policy, short / sims, demand.sum(), stock / sims / len(days) * cost, s * cost))
s = pd.DataFrame(rows, columns="item abc policy short demand value ss_value".split())
for keys in (["policy"], ["policy", "abc"]):
    a = s.groupby(keys)[["short", "demand", "value", "ss_value"]].sum()
    a["fill"] = 1 - a.short / a.demand
    print(a.round(3).to_string())
s.to_csv("simulation_results.csv", index=False)

# accuracy by ABC class
m = d[d.Transaction_Date < "2026-11-01"]
w = m.pivot_table(index=m.Transaction_Date.dt.to_period("M"), columns="Item_Code", values="Issued_Qty", aggfunc="sum", fill_value=0)
abc = d.drop_duplicates("Item_Code").set_index("Item_Code").ABC
err = {}
for c in w:
    y = w[c].to_numpy(float)
    p = [SimpleExpSmoothing(y[:i], initialization_method="estimated").fit().forecast(1)[0] for i in range(len(y) - 6, len(y))]
    err[c] = (np.abs(np.array(p) - y[-6:]).sum(), y[-6:].sum())
e = pd.DataFrame(err, index=["e", "a"]).T.groupby(abc).sum(); print((e.e / e.a).round(3))
print(d.groupby("Warehouse").Shortage_Flag.apply(lambda x: (x == "Yes").mean()).round(3))
print(d.groupby("Panel_Type").Shortage_Flag.apply(lambda x: (x == "Yes").mean()).round(3))
