"""Rooftop Rainwater Harvesting Dashboard - Chandigarh
B.Tech minor project, Shashwat Dhiman (23102042), Dept. of Civil Engineering, PEC Chandigarh.

Run locally:  pip install -r requirements.txt   then   streamlit run app.py
Needs in the same folder: chandigarh_30years_rainfall_30.77_76.79.csv and results_final.json
"""
import json, os
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Rooftop rainwater tank designer, Chandigarh", page_icon="💧", layout="wide", initial_sidebar_state="collapsed")
CSV = "chandigarh_30years_rainfall_30.77_76.79.csv"; RES = "results_final.json"
# One palette for the whole app: teal accent (water), red only for the worst year. Charts follow the light or dark theme.
DARK = False  # charts always use the light style, also in dark mode
if DARK:
    INK, PANEL, GRIDC, TEAL, TEAL_L, RED, AMBER, GREY = "#e4eaec", "#30363a", "#6f7c82", "#4fb3bd", "#2f7f88", "#e0685f", "#e0a04a", "#9aa8ae"
else:
    INK, PANEL, GRIDC, TEAL, TEAL_L, RED, AMBER, GREY = "#1f3038", "#ffffff", "#9aa8ae", "#0d7480", "#7fb9bf", "#b23a32", "#c27a1a", "#7a8a91"
BLUE, GREEN, ORANGE = TEAL, ("#5cbf83" if DARK else "#2f7d4f"), AMBER
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "grid.color": GRIDC,
                     "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GRIDC, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "text.color": INK, "axes.titleweight": "normal", "axes.titlesize": 9.5, "figure.facecolor": PANEL,
                     "axes.facecolor": PANEL, "legend.frameon": False, "lines.color": INK})

st.markdown("""<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
/* second, light accent: a pale teal tint on the input panel and result cards (works on light and dark) */
.st-key-inputs {background: rgba(13,116,128,.07);}
[data-testid="stMetric"] {background: rgba(13,116,128,.09); border: 1px solid rgba(13,116,128,.28); border-left: 4px solid #2a9aa6; border-radius: .5rem; padding: .75rem 1rem;}
[data-testid="stMetricLabel"] p {font-size: .85rem; opacity: .8;}
[data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 600;}
.facts {font-size: .92rem; margin: .1rem 0 1rem; opacity: .85;}
.facts b {font-weight: 600;}
.lede {font-size: 1rem; max-width: 62rem; margin-top: -.4rem; opacity: .8;}
.foot {font-size: .82rem; border-top: 1px solid rgba(128,128,128,.35); padding-top: .8rem; margin-top: 2rem; opacity: .7;}
[data-testid="stButtonGroup"] button {min-height: 44px; padding-left: 1rem; padding-right: 1rem;}
[data-testid="stImage"] img, [data-testid="stImageContainer"] img {border-radius: .4rem;}
.block-container [data-testid="stElementContainer"]:first-of-type img {border-radius: .3rem; background: #fff; padding: 4px;}
@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem;}
  h1 {font-size: 1.45rem !important;}
  .block-container img[src*='pec_logo'], .block-container [data-testid='stImage'] img {max-width: 110px;}
  [data-testid="stMetricValue"] {font-size: 1.3rem;}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {flex-direction: row !important; flex-wrap: wrap !important; gap: .5rem !important;}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {min-width: calc(50% - .25rem) !important; flex: 1 1 calc(50% - .25rem) !important; width: calc(50% - .25rem) !important;}
  [data-testid="stMetric"] {padding: .6rem .75rem;}
}
</style>""", unsafe_allow_html=True)

# Light theme by default: on a first visit, store "Light" as the chosen theme and reload once.
# Visitors can still pick Dark (grey) in the ⋮ menu > Settings, and that choice is remembered.
st.html("""<script>
try { const k = "stActiveTheme-" + window.location.pathname + "-v2";
      if (!window.localStorage.getItem("rwhLightDefault")) {
        window.localStorage.setItem("rwhLightDefault", "1");
        window.localStorage.setItem(k, JSON.stringify("Light")); window.location.reload(); } } catch (e) {}
</script>""", unsafe_allow_javascript=True)

def show(fig):
    fig.tight_layout(); st.pyplot(fig, width="stretch"); plt.close(fig)

# ---------------- data and model ----------------
@st.cache_data
def load():
    df = pd.read_csv(CSV); df.columns = ["date", "rain"]; df["date"] = pd.to_datetime(df.date, format="%m/%d/%Y")
    df["year"] = df.date.dt.year; df["month"] = df.date.dt.month
    res = json.load(open(RES)) if os.path.exists(RES) else None
    return df, res

def net_rain(r, ff):
    """Rain reaching the tank (mm): drop traces < 0.1 mm, remove first flush at the start of each rain spell."""
    r = np.asarray(r, float)
    prev = np.concatenate([np.zeros(r.shape[:-1] + (1,), bool), r[..., :-1] >= .1], axis=-1)
    return np.where(r < .1, 0.0, np.where((r >= .1) & ~prev, np.maximum(r - ff, 0), r))

def simulate(rnet, years, A, D, S, C, eta):
    """Daily water balance, yield-after-spillage. Vectorised over tank sizes S (array).
    Returns yearly reliability (n_years-1, n_tanks; first year = spin-up), overflow share, tank level of the first tank."""
    S = np.atleast_1d(np.asarray(S, float)); V = np.zeros_like(S); first = years[0]; ny = years[-1] - first + 1
    Y = np.zeros((ny, len(S))); Qt = 0.0; Ot = np.zeros_like(S); level = np.zeros(len(rnet))
    for t in range(len(rnet)):
        Q = rnet[t] * A * C * eta; y = np.minimum(D, V); tot = V + Q
        Ot += np.maximum(tot - S, 0); V = np.minimum(tot, S) - y; Qt += Q; Y[years[t] - first] += y; level[t] = V[0]
    days = np.bincount(years - first)
    return (Y / (D * days[:, None]))[1:], Ot / max(Qt, 1e-9), level

@st.cache_data
def run(A, D, S, C, eta, ff):
    x = df.rain.values; yrs = df.year.values; rn = net_rain(x, ff)
    rel, ov, level = simulate(rn, yrs, A, D, [S], C, eta)
    tanks = np.unique(np.r_[np.round(np.geomspace(1, 300, 150), 2), 10, 50, 100]) * 1000
    rel_t, _, _ = simulate(rn, yrs, A, D, tanks, C, eta)
    return rel[:, 0], ov[0], level, tanks, rel_t, rn.sum() / 31 * A * C * eta / 1000

def tank_for(tanks, curve, target):
    ok = np.where(curve >= target)[0]
    return tanks[ok[0]] / 1000 if len(ok) else None

df, res = load()
YRS = np.arange(1996, 2026)

# ---------------- header ----------------
if os.path.exists("pec_logo.png"):
    st.image("pec_logo.png", width=130)
st.title("Rooftop rainwater tank designer")
st.markdown('<p class="lede">Sizes a rooftop rainwater tank for a building in Chandigarh by running a daily water balance through '
            'every real year of rainfall from 1995 to 2025, so you see how the tank does in bad years as well as on average.</p>', unsafe_allow_html=True)

# ---------------- inputs (on the page, so they are easy to reach on a phone) ----------------
with st.container(border=True, key="inputs"):
    st.subheader("Your building")
    PRE = {"Residential house": (150, 5, 45, 10.0), "Office or department block": (500, 50, 20, 50.0), "Hostel block": (1000, 100, 45, 100.0), "Custom": (200, 6, 45, 10.0)}
    r1 = st.columns(3)
    preset = r1[0].selectbox("Building type", list(PRE))
    P = PRE[preset]
    A = r1[1].number_input("Roof area (m²)", 20, 5000, P[0], 10, key=f"A{preset}")
    people = r1[2].number_input("Number of users", 1, 2000, P[1], key=f"n{preset}")
    r2 = st.columns(3)
    lpcd = r2[0].number_input("Non-potable use (L per person per day)", 5, 150, P[2], key=f"l{preset}", help="IS 1172: about 45 L/person/day for flushing in homes, 20 in offices")
    S = r2[1].number_input("Tank capacity (m³)", 0.5, 500.0, P[3], 0.5, key=f"S{preset}")
    target = r2[2].slider("Target reliability (%)", 50, 95, 80, 5)
    e1, e2 = st.columns(2)
    with e1.expander("Engineering assumptions"):
        C = st.slider("Runoff coefficient C", 0.6, 0.95, 0.85, 0.05)
        eta = st.slider("Collection efficiency η", 0.7, 1.0, 0.90, 0.05)
        ff = st.slider("First flush (mm per rain spell)", 0.0, 3.0, 1.0, 0.5)
    with e2.expander("Cost assumptions"):
        unit = st.number_input("Tank cost (₹ per litre)", 2.0, 30.0, 8.0, 0.5, help="Market listings Dec 2026: about ₹5.5–16 per litre for plastic tanks")
        fixed = st.number_input("Fixed cost: filter, first flush, pipes (₹)", 0, 500000, 15000, 1000)
        price = st.number_input("Value of water saved (₹ per kL)", 1, 500, 15, help="Chandigarh domestic tariff incl. 30 % sewerage cess ≈ ₹15/kL; tanker water ≈ ₹100/kL")

D = people * lpcd
rel_y, ov, level, tanks, rel_t, harvest = run(A, D, S * 1000, C, eta, ff)
rho = harvest * 1000 / 365 / D
avg_curve, bad_curve, min_curve = rel_t.mean(0), np.percentile(rel_t, 10, 0), rel_t.min(0)

st.markdown(f'<p class="facts"><b>{D:,.0f} L</b> daily demand · <b>{harvest:,.0f} m³</b> usable harvest a year · '
            f'supply-to-demand ratio ρ <b>{rho:.2f}</b> · <b>{S * 1000 / D:.0f}</b> days of storage · '
            f'<b>{ov * 100:.0f} %</b> of collected water overflows</p>', unsafe_allow_html=True)
if rho < 1:
    st.warning(f"ρ = {rho:.2f} is below 1: in an average year the roof collects less water than this building uses, so no tank can reach 100 %. Serve less demand or add roof area.")

VIEWS = ["Year by year", "Tank size", "Cost", "Rainfall", "Method"]
view = st.segmented_control("Section", VIEWS, default=VIEWS[0], label_visibility="collapsed", key="view") or VIEWS[0]
tab1 = tab2 = tab3 = tab4 = tab5 = st.container()

# ---------------- tab 1: year by year ----------------
if view == "Year by year":
  with tab1:
    c = st.columns(4)
    c[0].metric("Average reliability", f"{rel_y.mean() * 100:.0f} %", help="Share of the demand the tank supplied over 30 years")
    c[1].metric(f"Best year ({YRS[rel_y.argmax()]})", f"{rel_y.max() * 100:.0f} %")
    c[2].metric(f"Worst year ({YRS[rel_y.argmin()]})", f"{rel_y.min() * 100:.0f} %")
    c[3].metric(f"Years below {target} %", f"{(rel_y * 100 < target).sum()} of 30")
    col1, col2 = st.columns([3, 2])
    with col1:
        fig, ax = plt.subplots(figsize=(6.5, 3))
        cols = [RED if v == rel_y.min() else GREEN if v == rel_y.max() else BLUE for v in rel_y]
        ax.bar(YRS, rel_y * 100, color=cols, width=.75)
        ax.axhline(rel_y.mean() * 100, color=INK, ls="--", lw=1, label="30-year average"); ax.axhline(target, color=ORANGE, ls=":", lw=1.2, label=f"Target {target} %")
        ax.set_ylim(0, 110); ax.set_ylabel("Reliability in the year (%)"); ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
        ax.set_title("How the tank performed in each real year (red = worst, green = best)", fontsize=9)
        show(fig)
    with col2:
        ys = st.selectbox("Look inside a year", list(YRS), index=int(rel_y.argmin()))
        m = (df.year == ys).values
        fig, ax = plt.subplots(figsize=(4.6, 3))
        ax.fill_between(df.date[m], level[m] / 1000, color=BLUE, alpha=.5, label="Water in tank")
        ax.axhline(S, color=GREY, ls="--", lw=.8)
        ax2 = ax.twinx(); ax2.bar(df.date[m], df.rain.values[m], color=ORANGE, width=1); ax2.set_ylim(400, 0); ax2.set_ylabel("Rain (mm)")
        ax.set_ylabel("Stored water (m³)"); ax.set_title(f"{ys}: tank level and daily rain — reliability {rel_y[ys - 1996] * 100:.0f} %", fontsize=9)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7); show(fig)
    st.info("**Why do years differ so much?** A tank fills and overflows in the monsoon almost every year, so the monsoon total hardly matters. "
            "What decides the year is the long dry season: was the tank full on 1 January, and did winter or pre-monsoon rain top it up? "
            "In the real record the worst year (2009) for a house had *more* rain than the best year (2015).")

# ---------------- tab 2: size my tank ----------------
if view == "Tank size":
  with tab2:
    t_avg, t_bad, t_all = tank_for(tanks, avg_curve, target / 100), tank_for(tanks, bad_curve, target / 100), tank_for(tanks, min_curve, target / 100)
    fmt = lambda v: f"{v:.1f} m³" if v else "not reachable"
    c = st.columns(3)
    c[0].metric(f"Tank for {target} % on average", fmt(t_avg))
    c[1].metric(f"Tank for {target} % in 9 of 10 years", fmt(t_bad), help="Recommended design value")
    c[2].metric(f"Tank for {target} % in every year", fmt(t_all))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(tanks / 1000, rel_t.min(0) * 100, rel_t.max(0) * 100, color=BLUE, alpha=.18, label="Range of the 30 real years")
    ax.semilogx(tanks / 1000, avg_curve * 100, color=BLUE, lw=2, label="Average year")
    ax.semilogx(tanks / 1000, bad_curve * 100, color=RED, lw=1.6, ls="--", label="Bad year (1 in 10 is worse)")
    ax.axhline(target, color=ORANGE, ls=":", lw=1.2); ax.axvline(S, color=GREY, lw=1, label=f"Your tank ({S:g} m³)")
    ax.set_xlabel("Tank capacity (m³, log scale)"); ax.set_ylabel("Reliability (%)"); ax.legend(frameon=False, fontsize=8); ax.set_ylim(0, 105)
    show(fig)
    st.markdown("**Rule of thumb from the project:** the answer is governed by two ratios — **days of storage** (tank ÷ daily demand) and the **supply-to-demand ratio ρ** (yearly harvest ÷ yearly demand). "
                "A Random Forest model trained on 1996–2015 predicts 2016–2025 reliability with R² ≈ 0.99 using these inputs.")

# ---------------- tab 3: cost ----------------
if view == "Cost":
  with tab3:
    saved = avg_curve * D * 365 / 1000; cost = fixed + unit * tanks
    k = int(np.argmin(np.abs(tanks - S * 1000)))
    c = st.columns(3)
    c[0].metric("Capital cost of your tank", f"₹{fixed + unit * S * 1000:,.0f}")
    c[1].metric("Water saved", f"{rel_y.mean() * D * 365 / 1000:,.0f} kL/yr", f"₹{rel_y.mean() * D * 365 / 1000 * price:,.0f} per year", delta_color="off")
    pb = (fixed + unit * S * 1000) / max(rel_y.mean() * D * 365 / 1000 * price, 1e-9)
    c[2].metric("Simple payback", f"{pb:,.0f} years")
    kmax = int(np.argmax(avg_curve >= .995)) if (avg_curve >= .995).any() else len(tanks) - 1
    cc, rr = cost[:kmax + 1], avg_curve[:kmax + 1]
    knee = int(np.argmax((rr - rr.min()) / max(np.ptp(rr), 1e-9) - (cc - cc.min()) / max(np.ptp(cc), 1e-9)))
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        ax.plot(cc / 1000, rr * 100, "-", color=BLUE, lw=2); ax.plot(cc[knee] / 1000, rr[knee] * 100, "s", color=RED, ms=8, label=f"Good-value size ≈ {tanks[knee] / 1000:.1f} m³")
        ax.set_xlabel("Capital cost (thousand ₹)"); ax.set_ylabel("Average reliability (%)"); ax.legend(frameon=False, fontsize=8)
        ax.set_title("Cost vs reliability (knee = best value)", fontsize=9); show(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        for p_, c_, lab in [(price, BLUE, f"Your price ₹{price}/kL"), (100, GREEN, "Tanker water ₹100/kL")]:
            ax.semilogx(tanks / 1000, cost / np.maximum(saved * p_, 1e-9), color=c_, lw=1.8, label=lab)
        ax.axhline(20, color=RED, ls=":", lw=1); ax.set_ylim(0, 150); ax.set_xlabel("Tank (m³)"); ax.set_ylabel("Payback (years)")
        ax.legend(frameon=False, fontsize=8); ax.set_title("Simple payback (dotted line = 20-year tank life)", fontsize=9); show(fig)
    st.caption("Sources: Chandigarh water tariff notification of 30 March 2022 (₹3/6/10/20 per kL slabs + 30 % sewerage cess), reported by The Tribune; plastic tank prices from online market listings (Dec 2026). Indicative values; payback is undiscounted.")

# ---------------- tab 4: rainfall ----------------
if view == "Rainfall":
  with tab4:
    ann = df.groupby("year").rain.sum()
    c = st.columns(4)
    c[0].metric("Mean annual rainfall", f"{ann.mean():,.0f} mm"); c[1].metric("Driest year", f"{ann.min():,.0f} mm ({ann.idxmin()})")
    c[2].metric("Wettest year", f"{ann.max():,.0f} mm ({ann.idxmax()})")
    c[3].metric("1996–2010 → 2011–2025", f"{ann.loc[2011:2025].mean():,.0f} mm", f"{(ann.loc[2011:2025].mean() / ann.loc[1996:2010].mean() - 1) * 100:.0f} %")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 3)); x_ = np.arange(len(ann)); sl, ic = np.polyfit(x_, ann.values, 1)
        ax.bar(ann.index, ann.values, color=BLUE, width=.75); ax.plot(ann.index, ic + sl * x_, color=ORANGE, lw=2, label=f"Trend {sl:+.1f} mm/yr")
        ax.set_ylabel("Annual rainfall (mm)"); ax.legend(frameon=False, fontsize=8); ax.set_title("Annual rainfall", fontsize=9); show(fig)
    with col2:
        mon = df.groupby(["year", "month"]).rain.sum().groupby(level=1).mean()
        fig, ax = plt.subplots(figsize=(5, 3)); ax.bar(range(1, 13), mon.values, color=[AMBER if 6 <= m <= 9 else TEAL_L for m in range(1, 13)])
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_ylabel("Mean monthly rain (mm)")
        ax.set_title(f"Monsoon months (amber) bring {mon.loc[6:9].sum() / mon.sum() * 100:.0f} % of the year's rain", fontsize=9); show(fig)
    if res and "clusters" in res:
        st.markdown("**K-means year classes** (annual total, monsoon total, wet days) and the reliability of a house with a 10 m³ tank:")
        st.dataframe(pd.DataFrame(res["clusters"]).rename(columns={"cluster": "Class", "total": "Annual (mm)", "monsoon": "Monsoon (mm)", "wet_days": "Wet days",
                     "cdd": "Longest dry spell (days)", "res_reliability": "House reliability (%)", "years": "Years"}), hide_index=True)

# ---------------- tab 5: methods ----------------
if view == "Method":
  with tab5:
    st.markdown(r"""
**Daily water balance (yield after spillage).** For every day *t*:
harvest $Q_t = R_{net,t} \times A \times C \times \eta$ · supply $Y_t = \min(D, V_{t-1})$ · storage $V_t = \min(V_{t-1} + Q_t, S) - Y_t$ · overflow $= \max(V_{t-1} + Q_t - S, 0)$.
Reliability of a year = water supplied by the tank ÷ water demanded in that year. 1995 is used only to fill the tank.

**Data.** IMD 0.25° × 0.25° gauge-based gridded daily rainfall (Pai et al., 2014), grid cell containing 30.77°N 76.79°E, downloaded with *imdlib*. Complete record, no gaps. It is a grid-cell estimate: good for monthly and yearly totals, smoother than a single gauge for extreme days.

**Machine learning.** Random Forest on 12,000 simulated building-years (400 designs × 30 real years), trained on 1996–2015 and tested on 2016–2025.
""")
    if res and "ml" in res:
        st.dataframe(pd.DataFrame(res["ml"]).drop(columns="index", errors="ignore").rename(columns={"MAE_pct_points": "MAE (percentage points)"}), hide_index=True)
    if res and "mc" in res:
        mc = pd.DataFrame(res["mc"])
        st.markdown("**Backup check with synthetic rainfall.** A Markov-chain + gamma generator made 200 artificial 31-year records with Chandigarh's statistics. "
                    "The long-term reliability of the reference systems barely changes, so the results are not an accident of one 30-year sequence:")
        st.dataframe(mc[["system", "ref_tank_m3", "observed", "P10", "P50", "P90"]].rename(columns={"system": "System", "ref_tank_m3": "Tank (m³)", "observed": "Real record (%)",
                     "P10": "Synthetic P10 (%)", "P50": "Synthetic median (%)", "P90": "Synthetic P90 (%)"}).round(1), hide_index=True)

st.markdown('<p class="foot">Data: IMD 0.25° gridded daily rainfall (Pai et al., 2014), grid cell 30.77°N 76.79°E, 1995–2025. '
            'Minor project (Data Science), Shashwat Dhiman, Department of Civil Engineering, Punjab Engineering College, Chandigarh. '
            'Mentor: Prof. Yatindra Kumar. Costs are indicative.</p>', unsafe_allow_html=True)
