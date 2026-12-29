"""Clean the inventory data, run EDA, ABC-XYZ and forecast comparison."""
import sys, numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor

SRC = sys.argv[1] if len(sys.argv) > 1 else "Manufacturing_Inventory_EDA_Dataset.xlsx"
d = pd.read_excel(SRC, sheet_name="Dataset")

# --- Cleaning: flag every change ---
med = d.groupby("Item_Code").Unit_Cost_EGP.transform("median")
d["Flag_Cost_Outlier"] = (d.Unit_Cost_EGP > 3 * med) | (d.Unit_Cost_EGP < med / 3)
print("cost outliers\n", d.loc[d.Flag_Cost_Outlier, ["Transaction_ID","Item_Code","Unit_Cost_EGP","Currency"]])
d.loc[d.Flag_Cost_Outlier, "Unit_Cost_EGP"] = med[d.Flag_Cost_Outlier]
d["Stock_Value_EGP"] = (d.On_Hand_Qty * d.Unit_Cost_EGP).round(2)
d["Flag_No_Movement_999"] = d.Days_Without_Movement.eq(999)
d["Days_Without_Movement"] = d.Days_Without_Movement.mask(d.Flag_No_Movement_999)
d["Flag_Long_Lead_Time"] = d.Supplier_Lead_Time_Days > 60
d["Supplier"] = d.Supplier.fillna("Unknown")
codes = {n: f"SUP-{i}" for i, n in enumerate(sorted(set(d.Supplier) - {"Unknown"}), 1)}
d["Supplier"] = d.Supplier.replace(codes)  # anonymise supplier names

# --- EDA ---
short = d.Shortage_Flag.eq("Yes")
print("\nshortage by priority", short.groupby(d.Work_Order_Priority).mean().round(3).to_dict())
print("shortage by category", short.groupby(d.Component_Category).mean().round(3).to_dict())
print("shortage planned>avail vs not", short.groupby(d.Planned_Qty > d.Available_Qty).mean().round(3).to_dict())
done = d[d.Actual_Lead_Time_Days.notna()]
s = done.assign(late=done.Actual_Lead_Time_Days > done.Supplier_Lead_Time_Days,
                gap=done.Actual_Lead_Time_Days - done.Supplier_Lead_Time_Days)
print(s.groupby("Supplier").agg(n=("late","size"), late=("late","mean"), gap=("gap","mean"), actual=("Actual_Lead_Time_Days","mean")).round(2))
print("days no movement >180", (d.Days_Without_Movement > 180).mean())
last = d.sort_values("Transaction_Date").groupby(["Item_Code","Warehouse"]).tail(1)
print("latest-record stock value", last.Stock_Value_EGP.sum())

# --- Monthly demand (drop partial final month) ---
d["Month"] = d.Transaction_Date.dt.to_period("M")
w = d[d.Month <= pd.Period("2026-10")].pivot_table(index="Month", columns="Item_Code", values="Issued_Qty", aggfunc="sum", fill_value=0)
print("months", len(w), "zero item-months", int((w == 0).sum().sum()))

# --- ABC (issue value) and XYZ (CV of monthly demand) ---
val = (d.Issued_Qty * d.Unit_Cost_EGP).groupby(d.Item_Code).sum().sort_values(ascending=False)
before = val.cumsum().shift(fill_value=0) / val.sum()
cv = w.std() / w.mean()
seg = pd.DataFrame({"Issue_Value_EGP": val, "Share": val / val.sum(), "CV": cv[val.index]})
seg["ABC"] = np.select([before < .8, before < .95], ["A", "B"], "C")
seg["XYZ"] = np.select([seg.CV <= .5, seg.CV <= 1], ["X", "Y"], "Z")
print(seg.round(3))

# --- Forecasting: one month ahead, rolling over the last 6 months ---
def features(h, t):
    return [h[-1], h[-2], h[-3], np.mean(h[-6:]), np.mean(h), t % 12]
preds = {k: [] for k in ["Naive","Moving average (3)","Moving average (12)","Exponential smoothing","Holt-Winters","Random Forest"]}
actual = []
for i in range(len(w) - 6, len(w)):
    tr = w.iloc[:i]
    X, y = [], []
    for c in w:
        h = tr[c].tolist()
        for t in range(6, len(h)):
            X.append(features(h[:t], t)); y.append(h[t])
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=42).fit(X, y)
    for c in w:
        s_ = tr[c].astype(float).to_numpy()
        actual.append(w[c].iloc[i])
        preds["Naive"].append(s_[-1])
        preds["Moving average (3)"].append(s_[-3:].mean())
        preds["Moving average (12)"].append(s_[-12:].mean())
        preds["Exponential smoothing"].append(SimpleExpSmoothing(s_, initialization_method="estimated").fit().forecast(1)[0])
        preds["Holt-Winters"].append(max(0, ExponentialSmoothing(s_, seasonal="add", seasonal_periods=12, initialization_method="estimated").fit().forecast(1)[0]))
        preds["Random Forest"].append(rf.predict([features(s_.tolist(), i)])[0])
a = np.array(actual, float)
res = pd.DataFrame({k: {"MAE": np.abs(np.array(p) - a).mean(), "WAPE": np.abs(np.array(p) - a).sum() / a.sum(),
                        "Bias": (np.array(p) - a).sum() / a.sum()} for k, p in preds.items()}).T.sort_values("MAE")
print(res.round(3))

# --- Draft stock policy (monthly demand, last 12 months) ---
lt = done.groupby("Item_Code").Actual_Lead_Time_Days.agg(["mean","std"]) / 30.4
z = seg.ABC.map({"A": 1.645, "B": 1.405, "C": 1.282})
m = w.iloc[-12:]
pol = seg[["ABC","XYZ"]].copy()
pol["Avg_Monthly_Demand"] = m.mean()[seg.index]
pol["Std_Monthly_Demand"] = m.std()[seg.index]
pol["Lead_Time_Months"] = lt["mean"][seg.index]
pol["Safety_Stock"] = np.ceil(z * np.sqrt(pol.Lead_Time_Months * pol.Std_Monthly_Demand**2 + (pol.Avg_Monthly_Demand * lt["std"][seg.index])**2))
pol["Reorder_Point"] = np.ceil(pol.Avg_Monthly_Demand * pol.Lead_Time_Months + pol.Safety_Stock)
print(pol.round(1))

d = d.join(seg[["ABC", "XYZ"]], on="Item_Code")
names = d.drop_duplicates("Item_Code").set_index("Item_Code").Item_Description
for t in (seg, pol): t.insert(0, "Item", names[t.index])
with pd.ExcelWriter("Inventory_Cleaned_and_Results.xlsx", engine="openpyxl") as x:
    d.assign(Month=d.Month.astype(str)).to_excel(x, sheet_name="Clean_Data", index=False)
    seg.to_excel(x, sheet_name="ABC_XYZ")
    res.to_excel(x, sheet_name="Model_Comparison")
    pol.to_excel(x, sheet_name="Stock_Policy_Draft")
    for ws in x.book.worksheets:
        ws.freeze_panes = "B2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 20
            for c in col:
                h = str(col[0].value)
                if c.row > 1 and isinstance(c.value, float):
                    c.number_format = "0.0%" if h in ("Share","WAPE","Bias") else "#,##0.00"
                if c.row > 1 and h == "Transaction_Date": c.number_format = "yyyy-mm-dd"
