import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Toronto Crime Forecasting", page_icon="📊", layout="wide")

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


@st.cache_data
def load_data():
    historical = pd.read_csv(DATA / "monthly_neighbourhood_crime.csv", parse_dates=["OCC_DATE"])
    forecasts = pd.read_csv(DATA / "neighbourhood_crime_forecasts.csv", parse_dates=["OCC_DATE"])
    summary = pd.read_csv(DATA / "neighbourhood_crime_forecast_summary.csv")
    path = DATA / "forecast_intervals.csv"
    intervals = pd.read_csv(path) if path.exists() else None
    return historical, forecasts, summary, intervals


historical, forecasts, summary, intervals = load_data()

last_actual = historical["OCC_DATE"].max()
first_fc, last_fc = forecasts["OCC_DATE"].min(), forecasts["OCC_DATE"].max()

st.title("Toronto Neighbourhood Crime Forecasting")
st.caption(
    f"Actual data through {last_actual:%B %Y} · forecast {first_fc:%b %Y} – {last_fc:%b %Y} · "
    "source: Toronto Open Data (Major Crime Indicators)"
)
st.caption("The most recent month is often revised upward as incidents are added to the dataset later.")

selected = st.selectbox("Select a Toronto neighbourhood", sorted(historical["NEIGHBOURHOOD_158"].unique()))

hist = historical[historical["NEIGHBOURHOOD_158"] == selected].sort_values("OCC_DATE")
fc = forecasts[forecasts["NEIGHBOURHOOD_158"] == selected].sort_values("OCC_DATE").reset_index(drop=True)
row = summary[summary["NEIGHBOURHOOD_158"] == selected].iloc[0]

# Forecast range: forecast + q * sqrt(forecast), with q taken from the backtest for each horizon
fc["horizon"] = fc.index + 1
has_range = intervals is not None
if has_range:
    fc = fc.merge(intervals, on="horizon", how="left")
    scale = np.sqrt(np.maximum(fc["Predicted_Crime_Count"], 1))
    fc["low"] = np.maximum(0, fc["Predicted_Crime_Count"] + fc["q10"] * scale).round()
    fc["high"] = (fc["Predicted_Crime_Count"] + fc["q90"] * scale).round()

# Same six calendar months one year earlier, for context
prev_months = hist[(hist["OCC_DATE"] >= first_fc - pd.DateOffset(years=1)) &
                   (hist["OCC_DATE"] <= last_fc - pd.DateOffset(years=1))]
has_prev = len(prev_months) == len(fc)
delta = row["Six_Month_Total"] - prev_months["crime_count"].sum() if has_prev else None

c1, c2, c3 = st.columns(3)
c1.metric("Six-month forecast", f"{row['Six_Month_Total']:.0f}",
          f"{delta:+.0f} vs same months last year" if has_prev else None)
c2.metric("Forecast monthly average", f"{row['Monthly_Average']:.1f}")
c3.metric("Rank (of 158)", int(summary["Six_Month_Total"].rank(ascending=False)[summary["NEIGHBOURHOOD_158"] == selected].iloc[0]))
st.subheader(f"Actual and forecast — {selected}")
years = st.slider("Years of history to show", 1, 12, 5)
shown = hist[hist["OCC_DATE"] >= last_actual - pd.DateOffset(years=years)]

fig = go.Figure()
if has_range:
    fig.add_scatter(x=fc["OCC_DATE"], y=fc["high"], mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fc["OCC_DATE"], y=fc["low"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(99, 149, 255, 0.25)", name="80% range", hoverinfo="skip")
fig.add_scatter(x=shown["OCC_DATE"], y=shown["crime_count"], name="Actual", mode="lines")
# connect the forecast line to the last actual point so the chart reads as one series
bridge = pd.concat([hist.tail(1).rename(columns={"crime_count": "Predicted_Crime_Count"})[["OCC_DATE", "Predicted_Crime_Count"]],
                    fc[["OCC_DATE", "Predicted_Crime_Count"]]])
fig.add_scatter(x=bridge["OCC_DATE"], y=bridge["Predicted_Crime_Count"], name="Forecast",
                mode="lines+markers", line=dict(dash="dash"))
fig.update_layout(yaxis_title="Recorded incidents per month", xaxis_title="Month",
                  legend=dict(orientation="h"), margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig, width="stretch")

if has_range:
    st.caption(
        "Shaded band: in a backtest (Dec 2022 – Mar 2026), about 80% of actual monthly counts fell inside "
        "this range. It is wider for larger neighbourhoods and does not account for incomplete recent data."
    )
    with st.expander("Show forecast table"):
        table = fc[["OCC_DATE", "Predicted_Crime_Count", "low", "high"]].copy()
        table["OCC_DATE"] = table["OCC_DATE"].dt.strftime("%b %Y")
        table.columns = ["Month", "Forecast", "Low (80% range)", "High (80% range)"]
        st.dataframe(table, hide_index=True, width="stretch")

st.subheader("Neighbourhood forecast rankings")
top_n = st.slider("Neighbourhoods to show", 5, 25, 10)
top = summary.sort_values("Six_Month_Total", ascending=False).head(top_n)
bar = go.Figure(go.Bar(x=top["Six_Month_Total"], y=top["NEIGHBOURHOOD_158"], orientation="h"))
bar.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Six-month forecast (incidents)",
                  margin=dict(l=0, r=0, t=10, b=0), height=max(300, 28 * top_n))
st.plotly_chart(bar, width="stretch")

st.download_button("Download forecasts (CSV)", forecasts.to_csv(index=False), "toronto_crime_forecasts.csv", "text/csv")

st.caption(
    "Forecasts are model estimates of police-reported incident counts, not official Toronto Police forecasts "
    "and not a measure of individual or neighbourhood risk. Multi-step forecasts get less reliable further ahead."
)