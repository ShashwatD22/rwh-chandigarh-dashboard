# Rooftop rainwater tank designer — Chandigarh

Interactive dashboard from my B.Tech minor project (Data Science minor), Department of Civil Engineering, PEC Chandigarh:
**Reliability-Based Sizing of Rooftop Rainwater Harvesting Tanks in Chandigarh Using Daily Rainfall Data (1995–2025)**.

It runs a daily water-balance (yield-after-spillage) model of a rooftop tank on 31 years of IMD 0.25° gridded daily rainfall
for Chandigarh (30.77°N, 76.79°E) and tests the tank in **every real year**, not only on average.

Sections (buttons under the inputs; the layout works on a phone; light and dark themes follow the device setting, or switch in the ⋮ menu > Settings):
- **Year by year**: reliability in each year 1996–2025, best and worst year, tank level and rain inside any year
- **Tank size**: tank needed for a target reliability on average, in 9 years out of 10, and in every year
- **Cost**: capital cost, water saved, payback and the good-value tank size
- **Rainfall**: annual trend, monthly pattern, K-means dry/normal/wet years
- **Method**: equations, data notes, Random Forest accuracy, synthetic-rainfall check

Run locally:

```
pip install -r requirements.txt
streamlit run app.py
```

Data: IMD high-resolution gridded daily rainfall (Pai et al., 2014), via `imdlib`. Prices: Chandigarh water tariff notification of 30 March 2022; online tank price listings (Dec 2026). Indicative only.

Author: Shashwat Dhiman (23102042)
