"""Inventory dashboard. Run: streamlit run app.py"""
import warnings
from pathlib import Path
import pandas as pd
import streamlit as st
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

warnings.filterwarnings("ignore")
FILE = Path(__file__).with_name("Inventory_Cleaned_and_Results.xlsx")
st.set_page_config(page_title="Inventory dashboard", layout="wide")


@st.cache_data
def load():
    data = pd.read_excel(FILE, sheet_name="Clean_Data", parse_dates=["Transaction_Date"])
    policy = pd.read_excel(FILE, sheet_name="Stock_Policy_Draft")
    data["Issued_Value"] = data.Issued_Qty * data.Unit_Cost_EGP
    return data, policy


@st.cache_data
def forecast(series: pd.Series):
    """One-month-ahead exponential smoothing: last 6 months tested, plus next month."""
    out = {}
    for i in range(len(series) - 6, len(series) + 1):
        model = SimpleExpSmoothing(series.iloc[:i].to_numpy(float), initialization_method="estimated").fit()
        month = series.index[i] if i < len(series) else series.index[-1] + 1
        out[month] = model.forecast(1)[0]
    return pd.Series(out)


data, policy = load()
st.title("Inventory dashboard")

st.sidebar.header("Filters")
view = data
for label, column in [("Warehouse", "Warehouse"), ("Category", "Component_Category"),
                      ("ABC class", "ABC"), ("Supplier code", "Supplier")]:
    chosen = st.sidebar.multiselect(label, sorted(data[column].unique()), placeholder="All")
    if chosen:
        view = view[view[column].isin(chosen)]
first, last = data.Transaction_Date.min().date(), data.Transaction_Date.max().date()
dates = st.sidebar.date_input("Date range", (first, last), first, last)
if len(dates) == 2:
    view = view[view.Transaction_Date.dt.date.between(*dates)]

if view.empty:
    st.info("No records match these filters. Remove a filter or widen the date range.")
    st.stop()

done = view.dropna(subset=["Actual_Lead_Time_Days"])
late = (done.Actual_Lead_Time_Days > done.Supplier_Lead_Time_Days).mean()
k = st.columns(4)
k[0].metric("Issued value (EGP)", f"{view.Issued_Value.sum() / 1e6:,.1f} M")
k[1].metric("Lines flagged short", f"{view.Shortage_Flag.eq('Yes').mean():.1%}")
k[2].metric("No movement over 180 days", f"{view.Days_Without_Movement.gt(180).mean():.1%}")
k[3].metric("Orders over quoted lead time", "No completed orders" if done.empty else f"{late:.1%}")

overview, demand, action = st.tabs(["Shortages and value", "Demand forecast", "Stock policy"])

with overview:
    left, right = st.columns(2)
    left.subheader("Issued value by item (EGP)")
    left.bar_chart(view.groupby("Item_Description").Issued_Value.sum(), horizontal=True, sort="-Issued_Value")
    right.subheader("Share of lines flagged short, by item (%)")
    short = view.Shortage_Flag.eq("Yes").groupby(view.Item_Description).mean().mul(100).rename("Short_Percent")
    right.bar_chart(short, horizontal=True, sort="-Short_Percent")

with demand:
    names = data.drop_duplicates("Item_Code").set_index("Item_Code").Item_Description
    item = st.selectbox("Item", names.sort_values().index, format_func=names.get)
    month = data.Transaction_Date.dt.to_period("M")
    full = data[month <= pd.Period("2026-10", "M")]
    series = (full.pivot_table(index=full.Transaction_Date.dt.to_period("M"), columns="Item_Code",
                               values="Issued_Qty", aggfunc="sum", fill_value=0)[item])
    pred = forecast(series)
    chart = pd.concat([series.rename("Actual"), pred.rename("Forecast")], axis=1)
    chart.index = chart.index.to_timestamp()
    st.metric(f"Forecast for {pred.index[-1].strftime('%B %Y')} (units)", f"{pred.iloc[-1]:,.0f}")
    st.line_chart(chart)
    error = (pred.iloc[:-1] - series.iloc[-6:]).abs().sum() / series.iloc[-6:].sum()
    st.caption(f"Error (WAPE) for this item over the last 6 full months: {error:.0%}. "
               "The forecast covers all warehouses; sidebar filters do not change it.")

with action:
    st.subheader("Draft safety stock and reorder points")
    st.dataframe(policy[policy.Item_Code.isin(view.Item_Code)], hide_index=True, width="stretch")
    st.caption("Combined across warehouses. A manager must check current stock before ordering. "
               "These figures are a first version and do not follow the date filter.")
