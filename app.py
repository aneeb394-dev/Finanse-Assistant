"""
CashFlow AI – FMCG Distributor Edition  (hackathon MVP, single file)

Know when your money will arrive, when your payments are due,
and when your business may run short of cash.

HOW THE FILE IS ORGANISED
  1. Constants & settings          (change the Groq model name here)
  2. Data validation               (clean_table, cross_checks)
  3. Calculation functions         (deterministic: Pandas/NumPy only, NO AI)
  4. Scenarios, daily view, shortages (all built on the ONE ML forecast)
  5. Synthetic sample data
  6. AI helpers (Groq)             (the AI only explains numbers calculated above)
  7. Excel report
  8. Streamlit user interface
  9. ML forecast engine (stacked ML ensemble), macro signals, dashboard
 10. Combined-file normaliser
"""
import html as htmllib
import difflib
import io
import unicodedata
import warnings
import zipfile
import math
import re
import xml.etree.ElementTree as ET
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components
try:
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import BayesianRidge, Ridge
except Exception:
    Ridge = BayesianRidge = GradientBoostingRegressor = RandomForestRegressor = ExtraTreesRegressor = None

# =====================================================================
# 1. CONSTANTS & SETTINGS
# =====================================================================
GROQ_MODEL = "openai/gpt-oss-120b"   # <- if Groq renames the model, change it here only

HORIZON_WEEKS = 13          # forecast length
DAILY_DAYS = 28             # day-by-day view covers the first 4 weeks
OPEN_TOL = 1.0              # balances of 1 currency unit or less count as fully paid
MIN_HISTORY = 3             # settled credit invoices needed to trust a retailer's own history
HIGH_DELAY, MED_DELAY = 20, 7          # average delay (days) thresholds for risk
HIGH_LATE, MED_LATE = 0.60, 0.30       # late-payment-rate thresholds for risk
TREND_DAYS = 5              # recent-vs-earlier delay change (days) to call a trend
OVERDUE_CATCHUP_DAYS = {"Low": 7, "Medium": 14, "High": 28}  # overdue invoices: assumed days from today to collection
SUPPLIER_CATCHUP_DAYS = 7   # overdue supplier bills: assumed days from today to payment
RUNRATE_WEEKS = 8           # weeks of history used for the weekly sales / purchases run-rate
OPEX_WEEKS = 13             # weeks of history used for the weekly operating-expense average
BUCKETS = ["Not yet due", "1-30 days", "31-60 days", "61-90 days", "90+ days"]

DISCLAIMER = ("Accuracy is measured by back-testing the model on your own history. "
              "Treat the forecast as a decision-support estimate, not a guarantee.")
DAILY_NOTE = ("Day-by-day view (first 4 weeks only): the ML weekly totals are spread over the days using your own day-of-week pattern and the real dates of "
              "fixed monthly costs; the 80% range and chance of shortage come from the model's back-test errors. It is an estimate, not exact days.")

# Required columns for each of the five datasets
SCHEMAS = {
    "sales": dict(label="Sales invoices", id="invoice_id",
                  cols=["invoice_id", "retailer", "invoice_date", "due_date", "amount"],
                  dates=["invoice_date", "due_date"]),
    "cust_pay": dict(label="Customer payments", id="payment_id",
                     cols=["payment_id", "invoice_id", "retailer", "payment_date", "amount"],
                     dates=["payment_date"]),
    "bills": dict(label="Supplier bills", id="bill_id",
                  cols=["bill_id", "supplier", "bill_date", "due_date", "amount"],
                  dates=["bill_date", "due_date"]),
    "sup_pay": dict(label="Supplier payments", id="payment_id",
                    cols=["payment_id", "bill_id", "supplier", "payment_date", "amount"],
                    dates=["payment_date"]),
    "expenses": dict(label="Operating expenses", id="expense_id",
                     cols=["expense_id", "category", "date", "amount"],
                     dates=["date"]),
}

# What-if scenarios: only the changed settings are listed
SCENARIO_DEFAULT = dict(delay_days=0, mult_existing=1.0, mult_new=1.0, mult_supplier=1.0, mult_opex=1.0)
SCENARIOS = {
    "Base case": {},
    "Retailer payments delayed 7 days": dict(delay_days=7),
    "Collections reduced 20%": dict(mult_existing=0.8),
    "Supplier payments +10%": dict(mult_supplier=1.1),
    "Collections reduced 15%": dict(mult_new=0.85),
    "Operating expenses +10%": dict(mult_opex=1.1),
}


# =====================================================================
# 2. DATA VALIDATION
# =====================================================================
def clean_table(key, raw):
    """Validate one uploaded table. Returns (clean_dataframe_or_None, [(level, message), ...])."""
    sch, msgs = SCHEMAS[key], []
    label = sch["label"]
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # 1) mandatory columns
    missing = [c for c in sch["cols"] if c not in df.columns]
    if missing:
        return None, [("error", f"{label}: missing required column(s): {', '.join(missing)}. "
                                f"Please add them and upload again.")]
    df = df[sch["cols"]].dropna(how="all").copy()

    # tidy text columns
    for c in [c for c in sch["cols"] if c not in sch["dates"] + ["amount"]]:
        df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaT": np.nan})

    def drop(mask, why):
        nonlocal df
        n = int(mask.sum())
        if n:
            msgs.append(("warning", f"{label}: {n} row(s) removed {why}."))
            df = df[~mask].copy()

    # 2) missing values
    drop(df.isna().any(axis=1), "because a mandatory value is missing")
    # 3) invalid dates
    for c in sch["dates"]:
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.normalize()
    drop(df[sch["dates"]].isna().any(axis=1), "because a date is invalid (please use YYYY-MM-DD)")
    # 4) invalid amounts
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    drop(df["amount"].isna() | (df["amount"] <= 0), "because the amount is not a positive number")
    # 5) duplicate IDs
    drop(df.duplicated(subset=[sch["id"]], keep="first"),
         f"because {sch['id']} is duplicated (first occurrence kept)")
    # 6) due date before document date (kept, but flagged)
    if "due_date" in sch["dates"]:
        first_date = sch["dates"][0]
        n = int((df["due_date"] < df[first_date]).sum())
        if n:
            msgs.append(("warning", f"{label}: {n} row(s) have a due date earlier than the document date. "
                                    f"They are kept, but please check them."))
    df = df.reset_index(drop=True)
    msgs.append(("success", f"{label}: {len(df):,} valid rows loaded."))
    return df, msgs


def cross_checks(data):
    """Checks that need more than one table (unmatched payments)."""
    msgs = []
    pairs = [("cust_pay", "sales", "invoice_id", "customer payment(s)", "invoice"),
             ("sup_pay", "bills", "bill_id", "supplier payment(s)", "bill")]
    for pay_key, doc_key, col, name, doc_name in pairs:
        if pay_key in data and doc_key in data:
            un = data[pay_key][~data[pay_key][col].isin(data[doc_key][col])]
            if len(un):
                msgs.append(("warning", f"{len(un)} {name} worth {un['amount'].sum():,.0f} do not match any {doc_name} "
                                        f"({col} not found). They are EXCLUDED from the calculations."))
    return msgs


# =====================================================================
# 3. CALCULATIONS (deterministic, no AI)
# =====================================================================
def doc_status(docs, pays, asof):
    """
    Works for both invoices and supplier bills.
    docs: doc_id, party, doc_date, due_date, amount     pays: doc_id, payment_date, amount
    Adds paid, balance (partial payments handled), settled_date, ageing bucket etc.
    """
    d = docs[docs["doc_date"] <= asof].copy()
    p = pays[(pays["payment_date"] <= asof) & pays["doc_id"].isin(d["doc_id"])].sort_values("payment_date").copy()
    d["paid"] = d["doc_id"].map(p.groupby("doc_id")["amount"].sum()).fillna(0.0)
    raw_bal = d["amount"] - d["paid"]
    d["overpaid"] = (-raw_bal).clip(lower=0).round(2)
    d["balance"] = raw_bal.clip(lower=0).round(2)
    # date on which cumulative payments first covered the full amount
    p["cum"] = p.groupby("doc_id")["amount"].cumsum()
    p = p.merge(d[["doc_id", "amount"]].rename(columns={"amount": "doc_amt"}), on="doc_id")
    done = p[p["cum"] >= p["doc_amt"] - OPEN_TOL].groupby("doc_id")["payment_date"].min()
    d["settled_date"] = pd.to_datetime(d["doc_id"].map(done.to_dict()), errors="coerce")
    d["is_open"] = d["balance"] > OPEN_TOL
    d["is_cash"] = d["due_date"] <= d["doc_date"]          # cash sale: due the same day
    d["days_overdue"] = (asof - d["due_date"]).dt.days.clip(lower=0).where(d["is_open"], 0).astype(int)
    d["bucket"] = pd.cut(d["days_overdue"], bins=[-1, 0, 30, 60, 90, 100000], labels=BUCKETS)
    return d


def port_quantiles(inv):
    """Portfolio payment delay (days vs due date) of settled credit invoices: (P25, median, P75)."""
    c = inv[~inv["is_cash"] & inv["settled_date"].notna()]
    if not len(c):
        return 0.0, 0.0, 7.0
    d = (c["settled_date"] - c["due_date"]).dt.days
    return float(d.quantile(.25)), float(d.median()), float(d.quantile(.75))


def behaviour(inv, asof):
    """Retailer payment behaviour (credit invoices only). Returns (table, portfolio_median_delay, portfolio_median_days)."""
    credit = inv[~inv["is_cash"]]
    done_all = credit[credit["settled_date"].notna()]
    port_delay = float((done_all["settled_date"] - done_all["due_date"]).dt.days.median()) if len(done_all) else 0.0
    port_days = float((done_all["settled_date"] - done_all["doc_date"]).dt.days.median()) if len(done_all) else 30.0
    pq25, _, pq75 = port_quantiles(inv)      # new retailers use the conservative (P75) portfolio delay
    rows = []
    for party, g in credit.groupby("party"):
        done = g[g["settled_date"].notna()].sort_values("settled_date")
        dtp = (done["settled_date"] - done["doc_date"]).dt.days      # days to pay
        dly = (done["settled_date"] - done["due_date"]).dt.days      # delay vs due date (negative = early)
        overdue_open = g[g["is_open"] & (g["days_overdue"] > 0)]
        n_obs = len(done) + len(overdue_open)
        late_rate = (int((dly > 0).sum()) + len(overdue_open)) / n_obs if n_obs else 0.0
        limited = len(done) < MIN_HISTORY
        avg_delay = float(dly.mean()) if len(done) else np.nan
        # recent trend: last 3 settled invoices vs the earlier ones
        if len(done) >= 5:
            diff = dly.iloc[-3:].mean() - dly.iloc[:-3].mean()
            trend = "Worsening" if diff >= TREND_DAYS else ("Improving" if diff <= -TREND_DAYS else "Stable")
        else:
            trend = "Not enough history"
        # documented risk rules
        if limited:
            worst = overdue_open["days_overdue"].max() if len(overdue_open) else 0
            risk = "High" if worst > 30 else "Medium"
        elif avg_delay >= HIGH_DELAY or late_rate >= HIGH_LATE:
            risk = "High"
        elif avg_delay >= MED_DELAY or late_rate >= MED_LATE or trend == "Worsening":
            risk = "Medium"
        else:
            risk = "Low"
        rows.append({"Retailer": party, "Settled credit invoices": len(done),
                     "Avg days to pay": float(dtp.mean()) if len(done) else np.nan,
                     "Median days to pay": float(dtp.median()) if len(done) else np.nan,
                     "Avg delay (days)": avg_delay, "Late-payment rate": late_rate,
                     "Recent trend": trend,
                     "History basis": "New - estimate only" if limited else "Own history",
                     "Risk": risk,
                     "_exp_delay": pq75 if limited else float(dly.median()),
                     "_p25": pq25 if limited else float(dly.quantile(.25)),
                     "_p75": pq75 if limited else float(dly.quantile(.75))})
    cols = ["Retailer", "Settled credit invoices", "Avg days to pay", "Median days to pay", "Avg delay (days)",
            "Late-payment rate", "Recent trend", "History basis", "Risk", "_exp_delay", "_p25", "_p75"]
    return pd.DataFrame(rows, columns=cols), port_delay, port_days


def expected_receipts(inv, beh, port_delay, asof):
    """Expected collection date for every open invoice."""
    o = inv[inv["is_open"]].copy()
    bmap = beh.set_index("Retailer")
    o["risk"] = o["party"].map(bmap["Risk"]).fillna("Medium")
    o["exp_delay"] = o["party"].map(bmap["_exp_delay"]).fillna(port_delay)
    o["exp_delay"] = pd.to_numeric(o["exp_delay"], errors="coerce").fillna(port_delay).astype(float)
    pq25, _, pq75 = port_quantiles(inv)
    o["p25"] = pd.to_numeric(o["party"].map(bmap["_p25"]), errors="coerce").fillna(pq25).astype(float)   # delay window (own history)
    o["p75"] = pd.to_numeric(o["party"].map(bmap["_p75"]), errors="coerce").fillna(pq75).astype(float)
    raw = o["due_date"] + pd.to_timedelta(o["exp_delay"].round().astype(int), unit="D")
    fallback = asof + pd.to_timedelta(o["risk"].map(OVERDUE_CATCHUP_DAYS).fillna(14).astype(int), unit="D")
    o["expected_date"] = pd.to_datetime(raw.mask(raw <= asof, fallback))   # already-passed dates -> catch-up window
    o["week"] = ((o["expected_date"] - asof).dt.days // 7).astype(int)
    return o


def prepare(data, as_of, include_new):
    """Runs all calculations once and returns one dictionary `m` used by every tab."""
    asof = pd.Timestamp(as_of).normalize()
    sales = data["sales"].rename(columns={"invoice_id": "doc_id", "retailer": "party", "invoice_date": "doc_date"})
    cpay = data["cust_pay"].rename(columns={"invoice_id": "doc_id", "retailer": "party"})
    bl = data["bills"].rename(columns={"bill_id": "doc_id", "supplier": "party", "bill_date": "doc_date"})
    spay = data["sup_pay"].rename(columns={"bill_id": "doc_id", "supplier": "party"})

    ignored = int((data["sales"]["invoice_date"] > asof).sum() + (data["cust_pay"]["payment_date"] > asof).sum()
                  + (data["bills"]["bill_date"] > asof).sum() + (data["sup_pay"]["payment_date"] > asof).sum()
                  + (data["expenses"]["date"] > asof).sum())

    inv = doc_status(sales, cpay, asof)
    bills = doc_status(bl, spay, asof)
    beh, port_delay, port_days = behaviour(inv, asof)
    open_inv = expected_receipts(inv, beh, port_delay, asof)

    # --- payables: expected payment date = due date + the business's own median payment delay
    sdone = bills[bills["settled_date"].notna()]
    sup_delay = float((sdone["settled_date"] - sdone["due_date"]).dt.days.median()) if len(sdone) else 0.0
    sup_days = float((sdone["settled_date"] - sdone["doc_date"]).dt.days.median()) if len(sdone) else 30.0
    ob = bills[bills["is_open"]].copy()
    raw = ob["due_date"] + pd.to_timedelta(int(round(sup_delay)), unit="D")
    ob["expected_date"] = pd.to_datetime(raw.mask(raw <= asof, asof + pd.Timedelta(days=SUPPLIER_CATCHUP_DAYS)))
    ob["week"] = ((ob["expected_date"] - asof).dt.days // 7).astype(int)

    # --- run-rate of NEW sales and purchases (from the as-of date onward)
    def weekly_rate(df):
        if not len(df):
            return 0.0, 1.0, df
        n = min(RUNRATE_WEEKS, max(1.0, (asof - df["doc_date"].min()).days / 7))
        win = df[df["doc_date"] > asof - pd.Timedelta(days=7 * n)]
        return float(win["amount"].sum() / n), n, win
    weekly_sales, n_s, win_s = weekly_rate(inv)
    weekly_bills, n_b, _ = weekly_rate(bills)
    cash_share = float(win_s.loc[win_s["is_cash"], "amount"].sum() / win_s["amount"].sum()) if win_s["amount"].sum() > 0 else 0.0

    # --- recurring operating expenses: weekly average per category
    ex = data["expenses"][data["expenses"]["date"] <= asof]
    if len(ex):
        n_e = min(OPEX_WEEKS, max(1.0, (asof - ex["date"].min()).days / 7))
        w_ex = ex[ex["date"] > asof - pd.Timedelta(days=7 * n_e)]
        opex_tbl = (w_ex.groupby("category")["amount"].sum() / n_e).reset_index()
        opex_tbl.columns = ["Category", "Weekly average"]
    else:
        n_e, opex_tbl = 1.0, pd.DataFrame(columns=["Category", "Weekly average"])

    # --- fixed monthly costs (one payment per month: salary, rent, utilities...) go on their usual day of the month;
    #     all other costs stay a weekly average spread over 7 days. opex_days[k] = cost on day asof+k (k = 0..90)
    fixed = {}
    for cat, g in ex.groupby("category"):
        per_m = g.groupby(g["date"].dt.to_period("M")).size()
        if len(per_m) >= 2 and per_m.max() == 1:
            fixed[cat] = (int(g["date"].dt.day.median()), float(g.sort_values("date")["amount"].tail(3).mean()))
    var_week = float(opex_tbl.loc[~opex_tbl["Category"].isin(list(fixed)), "Weekly average"].sum())
    opex_days = np.zeros(HORIZON_WEEKS * 7)
    for k in range(len(opex_days)):
        d = asof + pd.Timedelta(days=k)
        opex_days[k] = var_week / 7
        for dom, amt in fixed.values():
            if k > 0 and d.day == min(dom, d.days_in_month):
                opex_days[k] += amt

    # --- day-of-week pattern of sales / purchases (last 26 weeks)
    def dow_w(df):
        win = df[df["doc_date"] > asof - pd.Timedelta(days=182)]
        s = win.groupby(win["doc_date"].dt.weekday)["amount"].sum().reindex(range(7), fill_value=0.0).to_numpy(float)
        return s / s.sum() if s.sum() > 0 else np.full(7, 1 / 7)
    dow_sales, dow_bills = dow_w(inv), dow_w(bills)

    # --- balances per retailer / supplier
    def balances(df, party_name, doc_name):
        t = df.groupby("party").agg(a=("amount", "sum"), b=("paid", "sum"), c=("balance", "sum"),
                                    d=("is_open", "sum")).reset_index()
        t.columns = [party_name, f"{doc_name} total", "Paid", "Outstanding", f"Open {doc_name.lower()}s"]
        od = df[df["days_overdue"] > 0].groupby("party")["balance"].sum()
        t["Overdue"] = t[party_name].map(od).fillna(0.0)
        return t.sort_values("Outstanding", ascending=False).reset_index(drop=True)
    ret_bal = balances(inv, "Retailer", "Invoiced").rename(columns={"Invoiced total": "Invoiced"})
    ret_bal = ret_bal.merge(beh[["Retailer", "Risk"]], on="Retailer", how="left")
    ret_bal["Risk"] = ret_bal["Risk"].fillna("n/a (cash only)")
    ret_bal["Status"] = ret_bal["Retailer"].map(beh.set_index("Retailer")["History basis"]).fillna("Cash only")
    sup_bal = balances(bills, "Supplier", "Billed").rename(columns={"Billed total": "Billed"})

    def totals(df):
        out = float(df["balance"].sum())
        over = float(df.loc[df["days_overdue"] > 0, "balance"].sum())
        return dict(total=float(df["amount"].sum()), paid=float(df["paid"].sum()), overpaid=float(df["overpaid"].sum()),
                    outstanding=out, overdue=over, current=out - over)

    return dict(asof=asof, inv=inv, bills=bills, beh=beh, open_inv=open_inv, open_bills=ob,
                rec=totals(inv), pay=totals(bills), ret_bal=ret_bal, sup_bal=sup_bal,
                port_delay=port_delay, port_days=port_days, port_p75=port_quantiles(inv)[2],
                sup_delay=sup_delay, sup_days=sup_days,
                weekly_sales=weekly_sales, n_sales_weeks=n_s, cash_share=cash_share,
                weekly_bills=weekly_bills, opex_tbl=opex_tbl, opex_week=float(opex_tbl["Weekly average"].sum()),
                opex_days=opex_days, fixed_cats=list(fixed), dow_sales=dow_sales, dow_bills=dow_bills,
                n_opex_weeks=n_e, include_new=include_new, ignored=ignored)


# =====================================================================
# 4. DAILY VIEW, SHORTAGES, SCENARIOS (all built on the ONE ML forecast)
# =====================================================================
def run_daily(m, opening, threshold, ml, days=DAILY_DAYS):
    """Day-by-day cash for the next `days` days (estimate) with an 80% range and chance of falling below the minimum."""
    asof = m["asof"]
    oi, ob = m["open_inv"], m["open_bills"]
    inn, out = np.zeros(days + 1), np.zeros(days + 1)
    half = ((oi["p75"] - oi["p25"]).clip(lower=0) / 2).round().astype(int)
    for exp, h, bal in zip(oi["expected_date"], half, oi["balance"]):      # spread each invoice over the P25-P75 window
        c = (exp - asof).days
        a, b = max(c - h, 1), max(c + h, 1)
        if a > days:
            continue
        inn[a:min(b, days) + 1] += bal / (b - a + 1)
    for exp, bal in zip(ob["expected_date"], ob["balance"]):               # supplier bills on their expected date
        k = (exp - asof).days
        if 1 <= k <= days:
            out[k] += bal
    if m["include_new"]:                                                    # new sales / purchases by day-of-week pattern
        lag_in, lag_out, cs = int(round(m["port_days"])), int(round(m["sup_days"])), m["cash_share"]
        for k in range(1, days + 1):
            wd = (asof + pd.Timedelta(days=k)).weekday()
            sales = m["weekly_sales"] * m["dow_sales"][wd]
            inn[k] += sales * cs
            if k + lag_in <= days:
                inn[k + lag_in] += sales * (1 - cs)
            if k + lag_out <= days:
                out[k + lag_out] += m["weekly_bills"] * m["dow_bills"][wd]
    out += m["opex_days"][:days + 1]                                        # salary / rent / utilities on real dates
    p = ml["path"]                                                          # rescale each week to the ML totals (shape only comes from patterns)
    for w in range((days + 6) // 7):
        a, b = 1 + 7 * w, min(7 * w + 7, days)
        frac = (b - a + 1) / 7.0
        for arr, tgt in ((inn, float(p["Inflow"].iloc[w]) * frac), (out, float(p["Outflow"].iloc[w]) * frac)):
            tot = arr[a:b + 1].sum()
            arr[a:b + 1] = arr[a:b + 1] * (tgt / tot) if tot > 0 else tgt / (b - a + 1)
    inn[0] = out[0] = 0.0
    net = (inn - out)[1:]
    close = float(opening) + np.cumsum(net)
    sdk = ml["sd"] / math.sqrt(7) * np.sqrt(np.arange(1, days + 1))
    chance = np.array([0.5 * (1 + math.erf(((threshold - mu) / sg) / math.sqrt(2))) if sg > 0 else float(mu < threshold)
                       for mu, sg in zip(close, sdk)]) * 100
    dates = [asof + pd.Timedelta(days=k) for k in range(1, days + 1)]
    return pd.DataFrame({"Date": dates, "Day": [d.strftime("%a") for d in dates], "Opening cash": close - net,
                         "Inflows": inn[1:], "Outflows": out[1:], "Closing cash": close,
                         "P10": close - 1.28 * sdk, "P90": close + 1.28 * sdk, "Chance %": chance,
                         "Shortage?": close < threshold})


def shortage_items(m, fc):
    """For each shortage week: the supplier bills and retailer invoices that fall DUE in that week (overdue items count in week 1)."""
    out, asof = {}, m["asof"]
    wk = lambda d: (d["due_date"] - asof).dt.days.clip(lower=0) // 7
    for i in fc.index[fc["Shortage?"]]:
        b = m["open_bills"][wk(m["open_bills"]) == i].sort_values("balance", ascending=False)
        r = m["open_inv"][wk(m["open_inv"]) == i].sort_values("balance", ascending=False)
        out[int(i)] = (b, r)
    return out


def scenario_table(fc, opening, threshold, opex_share=0.2):
    """What-if cases applied to the ONE ML forecast (collections scaled/delayed, supplier and expense outflows scaled)."""
    rows, curves = [], {}
    pin, pout = fc["Total inflows"].to_numpy(float), fc["Total outflows"].to_numpy(float)
    for name, ov in SCENARIOS.items():
        sc = {**SCENARIO_DEFAULT, **ov}
        d = sc["delay_days"] / 7.0
        i0, fr = int(d), d - int(d)
        g = lambda a, j: a[j] if 0 <= j < len(a) else 0.0
        inn = np.array([(1 - fr) * g(pin, w - i0) + fr * g(pin, w - i0 - 1) for w in range(len(pin))]) * sc["mult_existing"] * sc["mult_new"]
        out = pout * ((1 - opex_share) * sc["mult_supplier"] + opex_share * sc["mult_opex"])
        close = float(opening) + np.cumsum(inn - out)
        f = pd.DataFrame({"Week": fc["Week"].values, "Total inflows": inn, "Total outflows": out, "Closing cash": close, "Shortage?": close < threshold})
        lo = float(close.min())
        rows.append({"Scenario": name, "Lowest closing cash": lo, "Week of lowest": f.loc[f["Closing cash"].idxmin(), "Week"],
                     "Weeks below threshold": int(f["Shortage?"].sum()), "Closing cash W13": float(close[-1]),
                     "Largest shortfall": max(0.0, threshold - lo)})
        curves[name] = f
    return pd.DataFrame(rows), curves


def assumptions_list(m, opening, threshold, cur, ml=None):
    a = [f"Opening cash ({cur} {opening:,.0f}) is the real cash balance on the as-of date ({m['asof']:%d %b %Y}); the forecast covers 13 weeks of 7 days from that date.",
         "Records dated after the as-of date are ignored. Only payments matched to an invoice/bill are used.",
         "ONE forecast engine: machine-learning models (ridge regression, gradient boosting, random forest and a distributed-lag regression) learn from your weekly cash received "
         "and paid out, plus the amounts of invoices and bills falling due each week (known from your open documents).",
         "The forecast is always produced by the stacked ML ensemble (ridge, gradient boosting, random forest, distributed-lag), weighted by back-test error" +
         (f" ({ml['best']}" + ("" if ml["acc"] is None else f", {ml['acc']:.0f}% back-tested accuracy") + ")." if ml else "."),
         "The 80% range and the chance of a shortage come from that model's own past forecast errors" + (" (assumed 15% because history is short)." if ml and ml["assumed"] else "."),
         f"Operating costs are part of the learned cash-out pattern (average {cur} {m['opex_week']:,.0f} per week of variable costs; fixed monthly costs are placed on their usual dates in the day-by-day view).",
         ("New sales and purchases are assumed to continue at their recent weekly pace (run-rate ON)." if m["include_new"] else
          "Run-rate OFF: invoices and bills not yet issued are not added to the schedule of amounts falling due."),
         "Not included: tax, loans, capital purchases, owner drawings or other items that are not in the uploaded data.",
         f"Minimum cash threshold: {cur} {threshold:,.0f}. Weeks whose expected closing cash is below it are flagged.",
         "Scenarios re-shape the same ML forecast: collections scaled or delayed, supplier and expense outflows scaled.",
         DAILY_NOTE, DISCLAIMER]
    return a


# =====================================================================
# 5. SYNTHETIC SAMPLE DATA
# =====================================================================
def make_sample(today):
    """One FICTIONAL distributor: 20 retailers, 5 suppliers, ~6 months. Synthetic - not real."""
    rng = np.random.default_rng(42)
    today = pd.Timestamp(today).normalize()
    start = today - pd.Timedelta(days=182)
    day = lambda n: pd.Timedelta(days=int(n))

    names = ["Al-Noor General Store", "Bismillah Kiryana", "Madina Traders", "Rehman Mart", "Lahore Fresh Mart",
             "Gulshan Super Store", "Khan Brothers", "Punjab Wholesale Hub", "Star Kiryana", "City Mart Demo",
             "Zamzam Traders", "Hafeez Store", "Ali Baba Mart", "Faisal Super Mart", "Pak Grocery Demo",
             "Sunrise Retail", "Malik & Sons", "Taj Kiryana", "Noman Traders (new)", "Saeed Mart (new)"]
    prof = []   # (credit days, mean delay, delay spread, size factor)
    for i in range(20):
        if i < 8:
            prof.append((15 if i % 2 else 30, rng.uniform(0, 3), 2.5, rng.uniform(0.6, 1.6)))     # good payers
        elif i < 15:
            prof.append((30, rng.uniform(8, 14), 5, rng.uniform(0.8, 1.8)))                       # average payers
        else:
            prof.append((30, rng.uniform(25, 38), 9, rng.uniform(1.2, 2.2)))                      # slow payers

    inv, cpay = [], []
    for i, name in enumerate(names):
        terms, mu, sd, size = prof[i]
        for wk in range(22 if i >= 18 else 0, 26):          # last two retailers are new customers
            if rng.random() > 0.5:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d > today:
                continue
            amt = float(round(rng.lognormal(np.log(380000 * size), 0.35), -2))
            iid = f"INV-{len(inv) + 1:04d}"
            if rng.random() < 0.25:                          # cash sale, paid the same day
                inv.append((iid, name, d, d, amt))
                cpay.append((f"RCP-{len(cpay) + 1:04d}", iid, name, d, amt))
                continue
            due = d + day(terms)
            drift = wk * 0.9 if i in (2, 5) else 0           # two retailers getting slower over time
            pay_day = due + day(max(-3, round(rng.normal(mu + drift, sd))))
            inv.append((iid, name, d, due, amt))
            if rng.random() < 0.3:                           # partial payment, balance paid later
                part = float(round(amt * rng.uniform(0.4, 0.7), -2))
                chunks = [(pay_day, part), (pay_day + day(rng.integers(10, 30)), amt - part)]
            else:
                chunks = [(pay_day, amt)]
            for pdate, a in chunks:
                if pdate <= today:
                    cpay.append((f"RCP-{len(cpay) + 1:04d}", iid, name, pdate, a))

    suppliers = [("Karakoram Foods Ltd (demo)", 30), ("Indus Beverages Co (demo)", 30), ("Himalaya Dairy Foods (demo)", 45),
                 ("Sapphire Snacks (demo)", 45), ("Crescent Home Care (demo)", 30)]
    bills, spay = [], []

    def add_bill(name, d, terms, amt):
        bid = f"BILL-{len(bills) + 1:04d}"
        due = d + day(terms)
        bills.append((bid, name, d, due, amt))
        pay_day = due + day(max(-2, round(rng.normal(4, 3))))
        if rng.random() < 0.15:
            part = float(round(amt * 0.7, -3))
            chunks = [(pay_day, part), (pay_day + day(15), amt - part)]
        else:
            chunks = [(pay_day, amt)]
        for pdate, a in chunks:
            if pdate <= today:
                spay.append((f"SPY-{len(spay) + 1:04d}", bid, name, pdate, a))

    for name, terms in suppliers:
        for wk in range(26):
            if rng.random() > 0.9:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d <= today:
                add_bill(name, d, terms, float(round(rng.uniform(750000, 1000000), -3)))
    # two large seasonal stock orders just placed -> big payments fall due in the forecast window
    add_bill("Karakoram Foods Ltd (demo)", today - day(2), 30, 5500000.0)
    add_bill("Indus Beverages Co (demo)", today - day(3), 45, 3800000.0)

    exp = []
    def add_exp(cat, d, base):
        exp.append((f"EXP-{len(exp) + 1:04d}", cat, d, float(round(base * rng.uniform(0.95, 1.05), -2))))
    for k in range(183):
        d = start + day(k)
        if d > today:
            break
        if d.day == 1:
            add_exp("Salaries", d, 700000)
        if d.day == 5:
            add_exp("Warehouse rent", d, 250000)
        if d.day == 10:
            add_exp("Utilities", d, 90000)
        if d.day == 15:
            add_exp("Marketing", d, 60000)
        if d.weekday() == 0:
            add_exp("Transport & fuel", d, 140000)
            add_exp("Miscellaneous", d, 30000)

    mk = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    return {"sales": mk(inv, SCHEMAS["sales"]["cols"]), "cust_pay": mk(cpay, SCHEMAS["cust_pay"]["cols"]),
            "bills": mk(bills, SCHEMAS["bills"]["cols"]), "sup_pay": mk(spay, SCHEMAS["sup_pay"]["cols"]),
            "expenses": mk(exp, SCHEMAS["expenses"]["cols"])}


def load_sample():
    """Button callback: load synthetic data and tune opening cash / threshold so the demo shows a shortage."""
    today = date.today()
    data = make_sample(today)
    m = prepare(data, today, True)
    thr = 1_000_000.0
    lowest = float(ml_engine(data, m, 0.0, thr)["fc"]["Closing cash"].min())   # lowest balance if we started with zero cash (ML forecast)
    opening = 0.4 * thr - lowest                                                # start so the low point ends BELOW the threshold
    if opening < 0:
        opening, thr = 0.0, lowest + 500_000.0
    st.session_state.update(sample=data, synthetic=True, asof=today, include_new=True, chat=[], insights="",
                            opening_cash=float(round(opening, -4)), min_cash=float(round(thr, -4)),
                            biz_name="Demo Distributors (SYNTHETIC)", currency="PKR")


def clear_sample():
    st.session_state.update(synthetic=False, sample=None, chat=[], insights="")


# =====================================================================
# 6. AI HELPERS (Groq) - the AI only explains numbers calculated above
# =====================================================================
SYSTEM_PROMPT = """You are the AI assistant inside CashFlow AI, a cash-flow intelligence tool for an FMCG distributor in Pakistan.
Rules you must follow:
1. Use ONLY the data provided in the CONTEXT below. Never invent numbers and never do new calculations; quote figures exactly as given.
2. If the answer is not in the context, say exactly: "That information is not available in the uploaded data".
3. Use simple business language that a non-technical business owner understands.
4. At the end of every answer, cite which section(s) of the context the answer came from, e.g. (Source: Forecast, Shortage alerts).
5. Never execute transactions or promise outcomes. You only explain the numbers and suggest what the owner may want to review.
6. The forecast is an estimate (its back-tested accuracy is given in the context); remind the user of this when talking about the future. If the data is marked SYNTHETIC, say it is demo data.
Keep answers short (under 200 words)."""


def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = ""
    return key or st.session_state.get("sidebar_key", "")


def ask_groq(system_prompt, messages, api_key, max_tokens=700):
    """Calls the free Groq API (OpenAI-compatible endpoint)."""
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                          json={"model": GROQ_MODEL, "temperature": 0.2, "max_tokens": max_tokens,
                                "messages": [{"role": "system", "content": system_prompt}] + messages},
                          timeout=60)
        if r.status_code != 200:
            return (f"AI service error ({r.status_code}): {r.text[:300]} - check your API key and the model name "
                    f"(GROQ_MODEL at the top of app.py).")
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Could not reach the AI service: {e}"


def csv_text(df, n=None):
    d = df.head(n).copy() if n else df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(1)
    return d.to_csv(index=False)


def build_context(c):
    """Builds the AI prompt context ONLY from calculated results."""
    m, fc = c["m"], c["fc"]
    r, p = m["rec"], m["pay"]
    L = [f"[Workspace] Business: {c['biz']}. Currency: {c['cur']}. As-of date: {m['asof']:%Y-%m-%d}. Opening cash: {c['opening']:,.0f}. "
         f"Minimum cash threshold: {c['threshold']:,.0f}. Data type: {'SYNTHETIC demo data (not real)' if c['synthetic'] else 'user-uploaded data'}. "
         f"Forecast accuracy: {'not back-tested (too little history)' if c['ml']['acc'] is None else format(c['ml']['acc'], '.0f') + '% back-tested'}.",
         f"[Receivables] Invoiced {r['total']:,.0f}; received {r['paid']:,.0f}; outstanding {r['outstanding']:,.0f} "
         f"(current {r['current']:,.0f}, overdue {r['overdue']:,.0f}).",
         "[Ageing of open invoices by days overdue]\n" + csv_text(c["ageing"]),
         "[Retailer balances and risk]\n" + csv_text(m["ret_bal"][["Retailer", "Outstanding", "Overdue", "Risk", "Status"]], 25),
         "[Retailer payment behaviour]\n" + csv_text(m["beh"].assign(**{"Late-payment %": (m["beh"]["Late-payment rate"] * 100).round(0)})
                                                      [["Retailer", "Avg delay (days)", "Late-payment %", "Recent trend", "Risk"]], 25),
         f"[Payables] Billed {p['total']:,.0f}; paid {p['paid']:,.0f}; outstanding {p['outstanding']:,.0f} (overdue {p['overdue']:,.0f}).",
         "[Supplier balances]\n" + csv_text(m["sup_bal"][["Supplier", "Outstanding", "Overdue"]]),
         "[Forecast: 13 weeks]\n" + csv_text(fc[["Week", "Opening cash", "Total inflows", "Total outflows", "Closing cash", "Shortage?"]]),
         "[Scenarios]\n" + csv_text(c["scn"])]
    if c["items"]:
        parts = []
        for w, (b, rr) in list(c["items"].items())[:4]:
            parts.append(f"{fc.loc[w, 'Week']}: closing cash {fc.loc[w, 'Closing cash']:,.0f}. Supplier bills expected: "
                         + "; ".join(f"{x.party} {x.balance:,.0f}" for x in b.head(5).itertuples())
                         + ". Retailer invoices expected: "
                         + "; ".join(f"{x.party} {x.balance:,.0f} ({x.risk} risk)" for x in rr.head(5).itertuples()))
        L.append("[Shortage alerts]\n" + "\n".join(parts))
    else:
        L.append("[Shortage alerts] No week is projected below the minimum threshold.")
    L.append(c.get("extra", ""))
    L.append("[Assumptions]\n" + "\n".join(c["assumptions"]))
    return "\n\n".join(L)


# =====================================================================
# 7. EXCEL REPORT
# =====================================================================
def tidy(df):
    d = df.copy()
    for col in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[col]):
            d[col] = d[col].dt.strftime("%Y-%m-%d")
    return d


def build_report(c):
    m, fc = c["m"], c["fc"]
    r, p = m["rec"], m["pay"]
    lo = fc["Closing cash"].min()
    summary = pd.DataFrame([
        ("Business", c["biz"]), ("Currency", c["cur"]), ("As-of date", f"{m['asof']:%Y-%m-%d}"),
        ("Data type", "SYNTHETIC demo data - not real" if c["synthetic"] else "User-uploaded data"),
        ("Opening cash", c["opening"]), ("Minimum cash threshold", c["threshold"]),
        ("Receivables: invoiced", r["total"]), ("Receivables: received", r["paid"]),
        ("Receivables: outstanding", r["outstanding"]), ("Receivables: overdue", r["overdue"]),
        ("Payables: outstanding", p["outstanding"]), ("Payables: overdue", p["overdue"]),
        ("Lowest projected closing cash", lo), ("Week of lowest cash", fc.loc[fc["Closing cash"].idxmin(), "Week"]),
        ("Weeks below threshold", int(fc["Shortage?"].sum())), ("Note", DISCLAIMER)], columns=["Item", "Value"])
    rows = []
    for w, (b, rr) in c["items"].items():
        for x in b.itertuples():
            rows.append((fc.loc[w, "Week"], fc.loc[w, "Closing cash"], "Supplier bill", x.doc_id, x.party, x.balance, f"{x.expected_date:%Y-%m-%d}"))
        for x in rr.itertuples():
            rows.append((fc.loc[w, "Week"], fc.loc[w, "Closing cash"], "Retailer invoice", x.doc_id, x.party, x.balance, f"{x.expected_date:%Y-%m-%d}"))
    alerts = pd.DataFrame(rows, columns=["Week", "Projected closing cash", "Item type", "Reference", "Party", "Amount", "Expected date"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        sheets = {"Summary": summary, "Forecast": tidy(fc), "Daily 4 weeks": tidy(c["dd"]), "Shortage Alerts": alerts,
                  "Receivables": tidy(inv_view(m["open_inv"])), "Retailer Balances": m["ret_bal"],
                  "Payment Behaviour": m["beh"].drop(columns=["_exp_delay", "_p25", "_p75"]), "Payables": tidy(bill_view(m["open_bills"])),
                  "Supplier Balances": m["sup_bal"], "Scenarios": c["scn"],
                  "Assumptions": pd.DataFrame({"Assumption": c["assumptions"]}), "Backtest": c["ml"]["tbl"],
                  "Cash chance by week": c["ml"]["path"], "Macro news": pd.DataFrame(c["mc"]["news"], columns=["Source", "Headline", "Signal", "Link"])}
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:                       # simple column widths
            for col in ws.columns:
                width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
                ws.column_dimensions[col[0].column_letter].width = min(60, width + 2)
    return buf.getvalue()


# =====================================================================
# 8. STREAMLIT USER INTERFACE
# =====================================================================
def week_label(w):
    return f"W{int(w) + 1}" if w < HORIZON_WEEKS else "After W13"


def inv_view(o):
    d = o[["doc_id", "party", "doc_date", "due_date", "amount", "paid", "balance", "days_overdue", "risk",
           "expected_date", "week"]].copy()
    d["week"] = d["week"].map(week_label)
    d.columns = ["Invoice", "Retailer", "Invoice date", "Due date", "Invoice amount", "Paid so far", "Balance",
                 "Days overdue", "Collection risk", "Expected collection", "Forecast week"]
    return d


def bill_view(o):
    d = o[["doc_id", "party", "doc_date", "due_date", "amount", "paid", "balance", "days_overdue",
           "expected_date", "week"]].copy()
    d["week"] = d["week"].map(week_label)
    d.columns = ["Bill", "Supplier", "Bill date", "Due date", "Bill amount", "Paid so far", "Balance",
                 "Days overdue", "Expected payment", "Forecast week"]
    return d


def show(df, money=(), pct=(), dec1=()):
    """Shows a table with readable number and date formats (large HTML table)."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%d-%b-%Y")
        elif d[c].dtype == object or str(d[c].dtype) == "category":
            d[c] = d[c].astype(str).map(htmllib.escape)
            if "risk" in str(c).lower():
                d[c] = d[c].map(lambda v: f'<span class="bdg b-{v.split()[0].strip("()/")}">{v}</span>')
    fmt = {c: "{:,.0f}" for c in money if c in d.columns}
    fmt.update({c: "{:.0%}" for c in pct if c in d.columns})
    fmt.update({c: "{:.1f}" for c in dec1 if c in d.columns})
    try:
        t = d.style.format(fmt, na_rep="-").hide(axis="index").to_html()
        t = re.sub(r"\s*\n\s*", "", t)
        st.markdown(f'<div class="tbl-wrap">{t}</div>', unsafe_allow_html=True)
    except Exception:
        st.dataframe(d.style.format(fmt), hide_index=True)


def money(x):
    return f"{st.session_state['currency']} {x:,.0f}"


def callout(kind, title, body):
    """Large, high-contrast notice box. kind: warn | info | danger | ok."""
    ico = {"warn": "!", "info": "i", "danger": "!", "ok": "&#10003;"}[kind]
    st.markdown(f'<div class="callout {kind}"><div class="c-ico">{ico}</div><div><div class="c-title">{title}</div>'
                f'<div class="c-body">{body}</div></div></div>', unsafe_allow_html=True)


def forecast_chart(fc, threshold, title="13-week cash forecast", path=None):
    weeks = [str(w) for w in fc["Week"].tolist()]
    inflows = [float(v) for v in pd.to_numeric(fc["Total inflows"], errors="coerce").fillna(0.0).tolist()]
    outflows = [-float(v) for v in pd.to_numeric(fc["Total outflows"], errors="coerce").fillna(0.0).tolist()]
    closing = [float(v) for v in pd.to_numeric(fc["Closing cash"], errors="coerce").fillna(0.0).tolist()]
    thr = float(threshold) if threshold is not None else 0.0

    fig = go.Figure()
    fig.add_bar(x=weeks, y=inflows, name="Inflows", marker_color="#2e8b57")
    fig.add_bar(x=weeks, y=outflows, name="Outflows", marker_color="#d9534f")
    fig.add_trace(go.Scatter(x=weeks, y=closing, name="Closing cash", mode="lines+markers",
                             line=dict(color="#1f3b73", width=3)))
    if path is not None:                                                       # 80% risk band from the ML engine
        fig.add_trace(go.Scatter(x=weeks, y=path["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=weeks, y=path["P10"], line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(31,59,115,.14)", name="80% range",
                                 customdata=path["Chance"], hovertemplate="Low case %{y:,.0f}<br>Chance below minimum %{customdata:.0f}%<extra></extra>"))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=thr, y1=thr,
                  line=dict(color="#b45309", dash="dash"))
    fig.add_annotation(xref="paper", yref="y", x=1, y=thr, text="Minimum cash threshold",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#b45309", size=12))
    fig.update_layout(title=title, barmode="relative", height=380, legend=dict(orientation="h", y=-0.2))
    return fig


def daily_chart(dd, thr):
    """Top: expected daily cash with 80% band and minimum line. Bottom: chance of being below the minimum."""
    x = dd["Date"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
    fig.add_scatter(x=x, y=dd["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=x, y=dd["P10"], line=dict(width=0), fill="tonexty", fillcolor="rgba(91,61,245,.14)", name="80% range", row=1, col=1)
    fig.add_scatter(x=x, y=dd["Closing cash"], mode="lines+markers", name="Expected cash", line=dict(color="#5b3df5", width=3), row=1, col=1)
    fig.add_hline(y=thr, line_dash="dash", line_color="#ff4d6d", annotation_text="Minimum cash", row=1, col=1)
    ch = dd["Chance %"].round(0)
    fig.add_bar(x=x, y=ch, name="Chance below minimum", row=2, col=1,
                marker_color=["#ff4d6d" if v >= 50 else "#d9a400" if v >= 20 else "#12b886" for v in ch])
    fig.update_yaxes(range=[0, 105], ticksuffix="%", row=2, col=1)
    fig.update_layout(height=520, legend=dict(orientation="h", y=-0.1), margin=dict(t=20, l=12, r=12, b=10))
    return fig


# =====================================================================
# 9. ML FORECAST ENGINE, MACRO SIGNALS, ALL-IN-ONE DASHBOARD
# =====================================================================
def _wk(df, col, start, n):
    """Cash per week for n weeks after `start`; week k = (start+7k, start+7k+7]."""
    d = df[(df[col] > start) & (df[col] <= start + pd.Timedelta(days=7 * n))]
    k = ((d[col] - start).dt.days - 1) // 7
    return d.groupby(k)["amount"].sum().reindex(range(n), fill_value=0.0).to_numpy(float)


def realised(data, origin, h):
    return (_wk(data["cust_pay"], "payment_date", origin, h),
            _wk(data["sup_pay"], "payment_date", origin, h) + _wk(data["expenses"], "date", origin, h))


# ML models only (no plain-average baselines). The final forecast is the stacked ensemble of these.
ML_KINDS = [("Ridge regression (ML)", "ridge"), ("Bayesian ridge (ML)", "br"), ("Gradient boosting (ML)", "gbm"),
            ("Random forest (ML)", "rf"), ("Extra trees (ML)", "et"), ("Distributed-lag regression (ML)", "dl")]
MIN_ML_WEEKS = 8            # weeks of cash history needed to use ML (below this a flat recent average is shown)


def _due(docs, issue, start, n, cutoff):
    """Amounts falling DUE in each week, counting only documents issued by `cutoff` (what was known at that time)."""
    return _wk(docs[docs[issue] <= cutoff][["due_date", "amount"]], "due_date", start, n)


def fit_predict(kind, y, due, n0, h):
    """Learn from weeks < n0, then forecast the next h weeks step by step.
    Works with short history: with fewer than 14 weeks it automatically uses fewer lags (smaller feature set)."""
    y = np.asarray(y[:n0], float)
    if kind not in ("dl", "ridge", "br", "gbm", "rf", "et"):            # unknown / retired model name: skip safely
        return None
    sc = max(float(y.mean()), 1.0)
    d = np.asarray(due, float) / sc
    if kind == "dl":                                                    # cash this week = learned share of amounts that fell due in the last weeks
        nl = 6 if n0 >= 14 else 3
        if Ridge is None or n0 < nl + 4:
            return None
        X = lambda t: [d[t - j] for j in range(nl)]
        mdl = Ridge(alpha=0.5, positive=True).fit([X(t) for t in range(nl - 1, n0)], y[nl - 1:n0] / sc)
        return np.array([max(float(mdl.predict([X(n0 + j)])[0]) * sc, 0.0) for j in range(h)])
    makers = {"ridge": lambda: Ridge(alpha=1.0) if Ridge else None,
              "br": lambda: BayesianRidge() if BayesianRidge else None,
              "gbm": lambda: GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.06, subsample=0.8, random_state=0) if GradientBoostingRegressor else None,
              "rf": lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=0) if RandomForestRegressor else None,
              "et": lambda: ExtraTreesRegressor(n_estimators=150, min_samples_leaf=2, random_state=0) if ExtraTreesRegressor else None}
    mdl = makers[kind]()
    s0 = 8 if n0 >= 14 else 3                                           # first week used for training
    nlag = 4 if n0 >= 14 else 2                                         # number of past weeks used as features
    if mdl is None or n0 < s0 + 4:
        return None
    yy = y / sc
    row = lambda buf, t: list(buf[-1:-nlag - 1:-1]) + [np.mean(buf[-4:]), np.mean(buf[-8:]), d[t], d[t - 1], d[t - 2], d[t - 3], t / 50.0]
    mdl.fit([row(list(yy[:t]), t) for t in range(s0, n0)], yy[s0:n0])
    buf, out = list(yy), []
    for j in range(h):
        p = max(float(mdl.predict([row(buf, n0 + j)])[0]), 0.0)
        out.append(p * sc)
        buf.append(p)
    return np.array(out)


@st.cache_data(show_spinner="Training and back-testing the forecasting models on your history...")
def ml_core(data, asof, W, rr_in, rr_out, L_in, L_out, rr_cash=0.0, h=4, origins=8):
    first = min(data["cust_pay"]["payment_date"].min(), data["expenses"]["date"].min())
    n = int((asof - first).days // 7)
    if n < MIN_ML_WEEKS:
        return None
    mt = min(12, max(7, n - h - 2))                                     # minimum training weeks per back-test origin
    start = asof - pd.Timedelta(days=7 * n)
    cin = _wk(data["cust_pay"], "payment_date", start, n)
    cout = _wk(data["sup_pay"], "payment_date", start, n) + _wk(data["expenses"], "date", start, n)
    store = {k: [] for _, k in ML_KINDS}
    for k in [k for k in range(h, h + origins) if n - k >= mt]:         # re-forecast at past dates, compare with what really happened
        cutoff = start + pd.Timedelta(days=7 * (n - k))
        dar, dap = _due(data["sales"], "invoice_date", start, n, cutoff), _due(data["bills"], "bill_date", start, n, cutoff)
        for kind in store:
            pi, po = fit_predict(kind, cin, dar, n - k, h), fit_predict(kind, cout, dap, n - k, h)
            if pi is not None and po is not None:
                store[kind].append((cutoff, pi, cin[n - k:n - k + h], po, cout[n - k:n - k + h]))
    dar, dap = (np.array(_due(data["sales"], "invoice_date", start, n + W, asof), float),
                np.array(_due(data["bills"], "bill_date", start, n + W, asof), float))
    dar[n + L_in:] = np.maximum(dar[n + L_in:], rr_in)                    # beyond today's issued documents, new credit invoices keep arriving
    dar[n:] += rr_cash                                                    # and new cash sales are due the same week
    dap[n + L_out:] = np.maximum(dap[n + L_out:], rr_out)
    F = {}
    for kind in store:
        pi, po = fit_predict(kind, cin, dar, n, W), fit_predict(kind, cout, dap, n, W)
        if pi is not None and po is not None:
            F[kind] = (pi, po)
    return dict(store={k: v for k, v in store.items() if v and k in F}, F=F, n=n)


def score(pi, ai, po, ao):
    pi, ai, po, ao = [np.asarray(a, float) for a in (pi, ai, po, ao)]
    den = ai.sum() + ao.sum()
    acc = 100 * max(0.0, 1 - (np.abs(pi - ai).sum() + np.abs(po - ao).sum()) / den) if den > 0 else np.nan
    return dict(acc=acc, ein=100 * np.abs(pi - ai).sum() / ai.sum() if ai.sum() > 0 else np.nan,
                eout=100 * np.abs(po - ao).sum() / ao.sum() if ao.sum() > 0 else np.nan,
                errs=(pi - po) - (ai - ao), n=len(ai))


def ml_engine(data, m, opening, threshold):
    """THE forecast: a stacked ML ensemble (weights ~ 1/back-test error^2). Returns weekly cash with a risk band."""
    asof, W = m["asof"], HORIZON_WEEKS
    _first = min(data["cust_pay"]["payment_date"].min(), data["expenses"]["date"].min())
    _n = int((asof - _first).days // 7)
    h = 4 if _n >= 16 else (2 if _n >= 10 else 1)                       # back-test horizon adapts to the amount of history
    cr, bl = data["sales"], data["bills"]
    credit = cr[cr["due_date"] > cr["invoice_date"]]
    L_in = max(int(round((credit["due_date"] - credit["invoice_date"]).dt.days.median() / 7)), 1) if len(credit) else 4
    L_out = max(int(round((bl["due_date"] - bl["bill_date"]).dt.days.median() / 7)), 1) if len(bl) else 4
    rr_in = m["weekly_sales"] * (1 - m["cash_share"]) if m["include_new"] else 0.0
    rr_out = m["weekly_bills"] if m["include_new"] else 0.0
    rr_cash = m["weekly_sales"] * m["cash_share"] if m["include_new"] else 0.0
    try:
        core = ml_core(data, asof, W, float(rr_in), float(rr_out), L_in, L_out, float(rr_cash), h=h)
    except Exception:
        core = None
    cand, det, weights = {}, {}, {}
    if core and core["store"]:
        store, F = core["store"], core["F"]
        nm = {k: n_ for n_, k in ML_KINDS}
        store = {k: v for k, v in store.items() if k in nm}
        F = {k: v for k, v in F.items() if k in nm}
        for kind, L in store.items():
            pi, ai, po, ao = (np.concatenate([t[j] for t in L]) for j in (1, 2, 3, 4))
            cand[nm[kind]] = dict(**score(pi, ai, po, ao), pin=F[kind][0], pout=F[kind][1])
            det[nm[kind]] = L
        mlk = [k for k in ("dl", "ridge", "br", "gbm", "rf", "et") if k in store]
        if len(mlk) >= 2:                                               # stacked ensemble: weight ~ 1/error^2, scored leave-one-origin-out
            no = min(len(store[k]) for k in mlk)
            err = lambda k, idx: np.mean([np.abs(store[k][i][1] - store[k][i][2]).sum() + np.abs(store[k][i][3] - store[k][i][4]).sum() for i in idx])
            wts = lambda idx: (lambda e: e / e.sum())(1.0 / (np.array([err(k, idx) for k in mlk]) ** 2 + 1e-9))
            SP = []
            for o in range(no):
                wo = wts([i for i in range(no) if i != o] or [o])
                SP.append((store[mlk[0]][o][0], sum(wo[j] * store[k][o][1] for j, k in enumerate(mlk)), store[mlk[0]][o][2],
                           sum(wo[j] * store[k][o][3] for j, k in enumerate(mlk)), store[mlk[0]][o][4]))
            wf = wts(list(range(no)))
            weights = {nm[k]: float(w) for k, w in zip(mlk, wf)}
            pi, ai, po, ao = (np.concatenate([t[j] for t in SP]) for j in (1, 2, 3, 4))
            cand["Stacked ML ensemble"] = dict(**score(pi, ai, po, ao), pin=sum(w * F[k][0] for w, k in zip(wf, mlk)),
                                               pout=sum(w * F[k][1] for w, k in zip(wf, mlk)))
            det["Stacked ML ensemble"] = SP
    cand = {k: v for k, v in cand.items() if not np.isnan(v["acc"])}
    rows, avg_acc = pd.DataFrame(), None
    if cand:
        # ONE engine: the stacked ML ensemble (if only one model could be trained, that one)
        best = "Stacked ML ensemble" if "Stacked ML ensemble" in cand else max(cand, key=lambda k: cand[k]["acc"])
        c = cand[best]
        ind = [v["acc"] for k_, v in cand.items() if k_ != "Stacked ML ensemble"]
        avg_acc = float(np.mean(ind)) if ind else None                  # average accuracy of the single models
        pin, pout, acc_b = c["pin"], c["pout"], float(c["acc"])
        sd = float(np.std(c["errs"])) if len(c["errs"]) > 2 else 0.0
        rows = pd.DataFrame([dict(Origin=o, Week=w + 1, pred_in=float(pi[w]), act_in=float(ai[w]), pred_out=float(po[w]), act_out=float(ao[w]))
                             for o, pi, ai, po, ao in det[best] for w in range(h)])
    else:                                                               # too little history: flat recent average, clearly labelled
        first = min(data["cust_pay"]["payment_date"].min(), data["expenses"]["date"].min())
        n = max(int((asof - first).days // 7), 1)
        st0 = asof - pd.Timedelta(days=7 * n)
        cin = _wk(data["cust_pay"], "payment_date", st0, n)
        cout = _wk(data["sup_pay"], "payment_date", st0, n) + _wk(data["expenses"], "date", st0, n)
        best, acc_b, sd = f"Recent average (ML needs at least {MIN_ML_WEEKS} weeks of history)", None, 0.0
        pin, pout = np.full(W, cin[-4:].mean()), np.full(W, cout[-4:].mean())
    assumed = not sd > 0
    if assumed:
        sd = 0.15 * float(np.mean(pin + pout))
    net = pin - pout
    close = opening + np.cumsum(net)
    sdw = sd * np.sqrt(np.arange(1, W + 1))
    prob = np.array([0.5 * (1 + math.erf(((threshold - mu) / sg) / math.sqrt(2))) if sg > 0 else float(mu < threshold)
                     for mu, sg in zip(close, sdw)]) * 100
    starts = [asof + pd.Timedelta(days=7 * w) for w in range(W)]
    labels = [f"W{w + 1} ({s0:%d %b})" for w, s0 in enumerate(starts)]
    path = pd.DataFrame(dict(Week=labels, Inflow=pin, Outflow=pout, Net=net, Closing=close, P10=close - 1.28 * sdw, P90=close + 1.28 * sdw, Chance=prob))
    fc = pd.DataFrame({"Week": labels, "Week start": starts, "Week end": [s0 + pd.Timedelta(days=6) for s0 in starts],
                       "Opening cash": close - net, "Total inflows": pin, "Total outflows": pout, "Closing cash": close,
                       "P10": close - 1.28 * sdw, "P90": close + 1.28 * sdw, "Chance below minimum %": prob, "Shortage?": close < threshold})
    tbl = pd.DataFrame([{"Model": k, "Accuracy %": v["acc"], "Inflow error %": v["ein"], "Outflow error %": v["eout"], "Test weeks": v["n"]}
                        for k, v in cand.items()], columns=["Model", "Accuracy %", "Inflow error %", "Outflow error %", "Test weeks"])
    tbl = tbl.sort_values("Accuracy %", ascending=False).reset_index(drop=True)
    return dict(best=best, acc=acc_b, avg_acc=avg_acc, n_weeks=_n, path=path, fc=fc, tbl=tbl, assumed=assumed, detail=rows, sd=sd, weights=weights)


# ---- Pakistan macro + news signals (free public sources; every source can fail safely)
NEG_WORDS = ["inflation", "devalu", "deprecia", "hike", "surge", "shortage", "strike", "flood", "default", "tax", "levy", "duty",
             "imf", "load shedding", "crisis", "deficit", "protest", "closure", "ban", "restriction", "costlier", "increase in price"]
POS_WORDS = ["cut", "decline", "eases", "ease", "drops", "falls", "rally", "surplus", "relief", "growth", "reserves rise",
             "improves", "stabil", "cheaper", "rebound", "gains", "inflows"]
NEWS_FEEDS = [("Dawn Business", "https://www.dawn.com/feeds/business"),
              ("Business Recorder", "https://www.brecorder.com/feeds/latest-news"),
              ("Express Tribune", "https://tribune.com.pk/feed/business")]


@st.cache_data(ttl=3600, show_spinner="Reading latest Pakistan economy and news signals...")
def get_macro():
    o = dict(cpi=None, cpi_yr="", gdp=None, gdp_yr="", dep=None, usd=None, news=[], neg_share=50.0, notes=[])

    def wb(code):
        try:
            j = requests.get(f"https://api.worldbank.org/v2/country/PAK/indicator/{code}?format=json&per_page=6", timeout=8).json()
            return [(x["date"], float(x["value"])) for x in j[1] if x["value"] is not None]
        except Exception:
            o["notes"].append(f"World Bank {code} not reachable")
            return []
    v = wb("FP.CPI.TOTL.ZG")
    if v:
        o["cpi_yr"], o["cpi"] = v[0]
    v = wb("NY.GDP.MKTP.KD.ZG")
    if v:
        o["gdp_yr"], o["gdp"] = v[0]
    v = wb("PA.NUS.FCRF")
    if len(v) >= 2 and v[1][1] > 0:
        o["dep"] = (v[0][1] / v[1][1] - 1) * 100
    try:
        o["usd"] = float(requests.get("https://open.er-api.com/v6/latest/USD", timeout=8).json()["rates"]["PKR"])
    except Exception:
        o["notes"].append("Live USD/PKR not reachable")
    neg = pos = 0
    for src, url in NEWS_FEEDS:
        try:
            root = ET.fromstring(requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"}).content)
            for it in list(root.iter("item"))[:10]:
                t, low = (it.findtext("title") or "").strip(), (it.findtext("title") or "").lower()
                n_, p_ = sum(w in low for w in NEG_WORDS), sum(w in low for w in POS_WORDS)
                tag = "Pressure" if n_ > p_ else ("Relief" if p_ > n_ else "Neutral")
                neg, pos = neg + (tag == "Pressure"), pos + (tag == "Relief")
                o["news"].append(dict(Source=src, Headline=t, Signal=tag, Link=(it.findtext("link") or "").strip()))
        except Exception:
            o["notes"].append(f"{src} feed not reachable")
    if neg + pos:
        o["neg_share"] = 100.0 * neg / (neg + pos)
    return o


def macro_stress(mc, cpi_override=0.0):
    """0-1 stress score: 40% inflation, 30% PKR weakness, 30% share of 'pressure' headlines."""
    cpi = cpi_override if cpi_override > 0 else mc["cpi"]
    c1 = min(max(cpi, 0) / 30, 1) if cpi is not None else 0.0
    c2 = min(max(mc["dep"] or 0, 0) / 25, 1)
    c3 = mc["neg_share"] / 100 if mc["news"] else 0.0
    return 0.4 * c1 + 0.3 * c2 + 0.3 * c3, cpi


# ---- all-in-one HTML dashboard
try:
    from plotly.offline import get_plotlyjs_version
    PLOTLY_VER = get_plotlyjs_version()
except Exception:
    PLOTLY_VER = "2.35.2"

DASH_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:Inter,Segoe UI,system-ui,sans-serif;background:#f6f5ff;color:#14122b;font-size:13px;padding:2px}
.top{display:flex;justify-content:space-between;align-items:center;background:#5b3df5;color:#f6f5ff;padding:12px 18px;border-bottom:4px solid #ffb020}
.top h1{font-size:18px;letter-spacing:-.2px}.top small{color:#cfc8ff;font-size:11.5px}
.pill{display:inline-block;background:#ffb020;color:#14122b;padding:3px 10px;border-radius:12px;font-weight:700;font-size:11px;margin-left:8px}
.kpis{display:grid;grid-template-columns:repeat(8,1fr);gap:10px;margin:12px 0}
.kpi{background:#fff;border:1px solid #e3e0f5;border-top:3px solid #5b3df5;padding:10px 12px}
.kpi .l{font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;color:#5d5b7a;font-weight:700}
.kpi .v{font-size:19px;font-weight:700;margin:4px 0 2px;color:#5b3df5;letter-spacing:-.02em}.kpi .s{font-size:11px;color:#5d5b7a}
.kpi.bad{border-top-color:#ff4d6d}.kpi.bad .v{color:#ff4d6d}.kpi.warn{border-top-color:#ffb020}.kpi.warn .v{color:#8a6a12}
.ins{background:#fff;border:1px solid #e3e0f5;border-left:5px solid #ffb020;padding:9px 14px;margin-bottom:12px;display:flex;gap:22px;flex-wrap:wrap}
.ins b{color:#5b3df5}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:12px}
.card{background:#fff;border:1px solid #e3e0f5;padding:10px 12px;min-width:0}
.card h4{font-size:12.5px;color:#5b3df5;margin-bottom:6px;display:flex;justify-content:space-between;border-bottom:1px solid #ece9fa;padding-bottom:5px}
.card h4 span{font-weight:400;color:#7a7896;font-size:11px}
.s3{grid-column:span 3}.s4{grid-column:span 4}.s8{grid-column:span 8}
.news li{list-style:none;padding:5px 0;border-bottom:1px solid #eee;line-height:1.35}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.kpi,.card,.ins,.top{border-radius:12px;box-shadow:0 1px 2px rgba(91,61,245,.05),0 6px 18px rgba(91,61,245,.06)}
@media(max-width:1000px){.card{grid-column:span 12!important}.kpis{grid-template-columns:repeat(2,1fr)}}

body{background:transparent}
.top{background:linear-gradient(110deg,#14122b,#3b1e7a 55%,#5b3df5);border-bottom:none;border-radius:22px}
.pill{background:#c8f560;color:#14122b}
.kpi{background:rgba(255,255,255,.86);border:1px solid #fff;border-top:1px solid #fff;border-radius:20px;position:relative;overflow:hidden;box-shadow:0 12px 32px rgba(91,61,245,.12)}
.kpi:before{content:"";position:absolute;left:0;top:0;width:100%;height:4px;background:linear-gradient(90deg,#5b3df5,#ff4d6d)}
.kpi.bad:before{background:#ff4d6d}.kpi.warn:before{background:#ffb020}
.card{background:rgba(255,255,255,.88);border:1px solid #fff;border-radius:20px;box-shadow:0 12px 32px rgba(91,61,245,.11)}
.ins{border-left:0;border-radius:20px;background:linear-gradient(95deg,#fff,#efeaff)}
"""


def fm(x, cur):
    a = abs(x)
    t = f"{a / 1e6:,.2f}M" if a >= 1e6 else (f"{a / 1e3:,.0f}K" if a >= 1e3 else f"{a:,.0f}")
    return f"{'-' if x < 0 else ''}{cur} {t}"


def dash_html(c):
    m, fc, ml, mc, cur, thr, op = c["m"], c["fc"], c["ml"], c["mc"], c["cur"], c["threshold"], c["opening"]
    r, p, path, stress = m["rec"], m["pay"], c["ml"]["path"], c["stress"]
    wk = path["Week"].str.split(" ").str[0].tolist()
    G, GOLD, RED, TEAL = "#5b3df5", "#ffb020", "#ff4d6d", "#12b886"

    def fh(fig, h, top=8):
        fig.update_layout(height=h, margin=dict(t=top, l=6, r=6, b=6), title=None)
        return fig.to_html(full_html=False, include_plotlyjs=False, default_width="100%", default_height=f"{h}px",
                           config={"displayModeBar": False, "responsive": True})

    def card(title, body, span, sub=""):
        return f'<section class="card s{span}"><h4>{title}<span>{sub}</span></h4>{body}</section>'

    def kpi(l, v, s, cls=""):
        return f'<div class="kpi {cls}"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'

    # 1 cash path with risk band
    f1 = go.Figure()
    f1.add_scatter(x=wk, y=path["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    f1.add_scatter(x=wk, y=path["P10"], line=dict(width=0), fill="tonexty", fillcolor="rgba(91,61,245,.14)", name="80% range")
    f1.add_scatter(x=wk, y=path["Closing"], mode="lines+markers", name="Expected cash", line=dict(color=G, width=3))
    f1.add_hline(y=thr, line_dash="dash", line_color=RED, annotation_text="Minimum cash", annotation_font=dict(size=11, color=RED))
    f1.update_layout(legend=dict(orientation="h", y=1.14, font=dict(size=11)))
    # 2 chance of shortage
    pr = path["Chance"].round(0)
    f2 = go.Figure(go.Bar(x=wk, y=pr, marker_color=[RED if v >= 50 else "#d9a400" if v >= 20 else TEAL for v in pr],
                          text=[f"{v:.0f}%" for v in pr], textposition="outside", textfont=dict(size=11)))
    f2.update_yaxes(range=[0, 118], ticksuffix="%")
    # 3 ageing, 4 risk donut, 5 retailers, 6 suppliers
    ag = c["ageing"]
    f3 = go.Figure(go.Bar(x=ag["Days overdue"].astype(str), y=ag["Outstanding"], marker_color=GOLD))
    rk = m["ret_bal"].groupby("Risk")["Outstanding"].sum().reset_index()
    rc = {"High": RED, "Medium": "#d9a400", "Low": TEAL, "n/a (cash only)": "#9aa39d"}
    f4 = go.Figure(go.Pie(labels=rk["Risk"], values=rk["Outstanding"], hole=.58, textinfo="percent", textfont=dict(size=11),
                          marker=dict(colors=[rc.get(x, "#9aa39d") for x in rk["Risk"]])))
    f4.update_layout(legend=dict(orientation="h", y=-0.05, font=dict(size=11)))

    def hbar(df, name, col1, c1, c2):
        d = df.head(6).iloc[::-1]
        f = go.Figure()
        f.add_bar(y=d[name], x=d["Outstanding"], orientation="h", name="Outstanding", marker_color=c1)
        f.add_bar(y=d[name], x=d["Overdue"], orientation="h", name="Overdue", marker_color=c2)
        f.update_layout(barmode="group", legend=dict(orientation="h", y=-0.12, font=dict(size=11)))
        return f
    f5, f6 = hbar(m["ret_bal"], "Retailer", "", G, RED), hbar(m["sup_bal"], "Supplier", "", "#3d5a80", GOLD)
    # 7 model accuracy, 8 weekly net flow
    t = ml["tbl"]
    if len(t):
        f7 = go.Figure(go.Bar(y=t["Model"], x=t["Accuracy %"], orientation="h", text=[f"{v:.0f}%" for v in t["Accuracy %"]],
                              textposition="auto", marker_color=[G if v == ml["best"] else "#b9b1f2" for v in t["Model"]]))
        f7.update_layout(yaxis=dict(autorange="reversed"))
        f7.update_xaxes(range=[0, 100], ticksuffix="%")
        acc_body = fh(f7, 230)
    else:
        acc_body = '<p style="padding:30px 0;color:#7a7896">Not enough history to back-test (needs about 8 weeks).</p>'
    f8 = go.Figure(go.Bar(x=wk, y=path["Net"], marker_color=[TEAL if v >= 0 else RED for v in path["Net"]]))

    # numbers in words
    tot = r["outstanding"]
    hi = m["ret_bal"].loc[m["ret_bal"]["Risk"] == "High", "Outstanding"].sum()
    top3 = m["ret_bal"]["Outstanding"].head(3).sum()
    pc = lambda a, b: 100 * a / b if b else 0.0
    worst = int(path["Chance"].values.argmax())
    ins = "".join(f"<span>{x}</span>" for x in [
        f"<b>{pc(r['overdue'], tot):.0f}%</b> of receivables are overdue ({fm(r['overdue'], cur)})",
        f"High-risk retailers owe <b>{pc(hi, tot):.0f}%</b> of receivables",
        f"Top 3 retailers = <b>{pc(top3, tot):.0f}%</b> of receivables",
        f"Supplier bills overdue: <b>{pc(p['overdue'], p['outstanding']):.0f}%</b>",
        f"Highest chance of cash below minimum: <b>{path['Chance'].max():.0f}%</b> (week {worst + 1})"])
    low_i = int(path["Closing"].values.argmin())
    mx = path["Chance"].max()
    acc = ml["acc"]
    kp = "".join([
        kpi("Opening cash", fm(op, cur), f"Minimum cash {fm(thr, cur)}"),
        kpi("Receivables", fm(r["outstanding"], cur), f"{pc(r['overdue'], tot):.0f}% overdue", "warn" if pc(r["overdue"], tot) >= 30 else ""),
        kpi("Payables", fm(p["outstanding"], cur), f"{pc(p['overdue'], p['outstanding']):.0f}% overdue"),
        kpi("Net position", fm(r["outstanding"] - p["outstanding"], cur), "Receivables minus payables", "bad" if r["outstanding"] < p["outstanding"] else ""),
        kpi("Lowest expected cash", fm(path["Closing"].min(), cur), wk[low_i], "bad" if path["Closing"].min() < thr else ""),
        kpi("Shortage chance (peak)", f"{mx:.0f}%", f"week {worst + 1}" + (" (assumed range)" if ml["assumed"] else ""), "bad" if mx >= 50 else ("warn" if mx >= 20 else "")),
        kpi("Back-tested accuracy", "n/a" if acc is None else f"{acc:.0f}%", "of weekly cash flows"),
        kpi("Macro stress", f"{stress * 100:.0f}%", "inflation + PKR + news", "warn" if stress >= .4 else "")])
    cpi_u = c["cpi_u"]
    fmt = lambda v, u="%": "n/a" if v is None else f"{v:.1f}{u}"
    col = {"Pressure": RED, "Relief": TEAL, "Neutral": "#9aa39d"}
    news = "".join(f'<li><span class="dot" style="background:{col[n["Signal"]]}"></span>{htmllib.escape(n["Headline"])[:105]} '
                   f'<i style="color:#7a7896">({htmllib.escape(n["Source"])})</i></li>' for n in mc["news"][:5]) or "<li>News feeds not reachable right now.</li>"
    mac = (f'<div style="display:flex;gap:14px;flex-wrap:wrap;margin-bottom:6px"><span>Inflation <b>{fmt(cpi_u)}</b></span>'
           f'<span>PKR vs last yr <b>{fmt(mc["dep"])}</b></span><span>GDP <b>{fmt(mc["gdp"])}</b></span>'
           f'<span>USD/PKR <b>{fmt(mc["usd"], "")}</b></span><span>News pressure <b>{mc["neg_share"]:.0f}%</b></span></div><ul class="news">{news}</ul>')
    cards = "".join([
        card("13-week cash outlook", fh(f1, 270, 30), 8, "expected cash with 80% range"),
        card("Chance cash falls below minimum", fh(f2, 270), 4, "by week"),
        card("Receivables ageing", fh(f3, 220), 3, "days overdue"),
        card("Who owes you, by risk", fh(f4, 220), 3, "share of receivables"),
        card("Top retailers", fh(f5, 220), 3),
        card("Suppliers", fh(f6, 220), 3),
        *([card("How accurate are the ML models?", acc_body, 4, "back-test"), card("Weekly net cash flow", fh(f8, 230), 4)] if c.get("eng")
          else [card("Weekly net cash flow", fh(f8, 230), 8, "money in minus money out")]),
        card("Pakistan economy and news", mac, 4, "live signals")])
    pill = '<span class="pill">not back-tested</span>' if acc is None else f'<span class="pill">{acc:.0f}% back-tested accuracy</span>'
    head = (f'<div class="top"><div><h1>{htmllib.escape(c["biz"])} &mdash; Cash Command Centre</h1>'
            f'<small>As of {m["asof"]:%d %b %Y} &middot; 13-week outlook &middot; {cur}</small></div>'
            f'<div>{htmllib.escape(ml["best"] if c.get("eng") else "AI cash forecast")}{pill}</div></div>')
    return (f'<html><head><meta charset="utf-8"><script src="https://cdn.plot.ly/plotly-{PLOTLY_VER}.min.js"></script>'
            f'<style>{DASH_CSS}</style></head><body>{head}<div class="kpis">{kp}</div><div class="ins">{ins}</div>'
            f'<div class="grid">{cards}</div></body></html>')


# =====================================================================
# 10. DENORMALISED FILE -> 5 RELATED TABLES  (+ strong data cleaning)
# =====================================================================
FILES = {"sales": "sales_invoices.csv", "cust_pay": "customer_payments.csv", "bills": "supplier_bills.csv",
         "sup_pay": "supplier_payments.csv", "expenses": "expenses.csv"}
_NULLS = {"", "-", "--", "---", "n/a", "na", "n.a", "nan", "none", "null", "nil", "?", "#n/a", "#ref!", "#value!", "undefined", "tbd"}
_TOTAL = re.compile(r"(grand |sub ?)?totals?:?|sum|balance (b/f|c/f)", re.I)
LABELS = {"inv_id": "Invoice ID", "retailer": "Retailer", "inv_date": "Invoice date", "inv_due": "Invoice due date", "inv_amount": "Invoice amount",
          "rcpt_id": "Customer payment ID", "rcpt_date": "Customer payment date", "rcpt_amount": "Customer payment amount",
          "bill_id": "Bill ID", "supplier": "Supplier", "bill_date": "Bill date", "bill_due": "Bill due date", "bill_amount": "Bill amount",
          "spay_id": "Supplier payment ID", "spay_date": "Supplier payment date", "spay_amount": "Supplier payment amount",
          "exp_id": "Expense ID", "exp_cat": "Expense category", "exp_date": "Expense date", "exp_amount": "Expense amount",
          "id": "ID (generic)", "party": "Party (generic)", "date": "Date (generic)", "due": "Due date (generic)", "amount": "Amount (generic)",
          "ref": "Reference to invoice/bill", "cat": "Category (generic)"}
SPEC = {"sales": dict(id=("inv_id", "id"), party=("retailer", "party"), date=("inv_date", "date"), due=("inv_due", "due"), amount=("inv_amount", "amount")),
        "cust_pay": dict(id=("rcpt_id", "id"), ref=("ref", "inv_id"), party=("retailer", "party"), date=("rcpt_date", "date"), amount=("rcpt_amount", "amount")),
        "bills": dict(id=("bill_id", "id"), party=("supplier", "party"), date=("bill_date", "date"), due=("bill_due", "due"), amount=("bill_amount", "amount")),
        "sup_pay": dict(id=("spay_id", "id"), ref=("ref", "bill_id"), party=("supplier", "party"), date=("spay_date", "date"), amount=("spay_amount", "amount")),
        "expenses": dict(id=("exp_id", "id"), cat=("exp_cat", "cat"), date=("exp_date", "date"), amount=("exp_amount", "amount"))}
_GENERIC = {"id", "party", "date", "amount"}
_TYPE_NAMES = {"type", "doc_type", "document_type", "entry_type", "transaction_type", "txn_type", "record_type", "voucher_type", "trans_type", "kind"}
_REF_NAMES = {"ref", "ref_id", "ref_no", "reference", "reference_no", "reference_id", "invoice_ref", "bill_ref"}


def _hnorm(h):
    return re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKC", str(h)).lower()).strip("_")


def _txt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    t = unicodedata.normalize("NFKC", str(v)).replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return np.nan if t.lower() in _NULLS else t


def to_amount(series):
    def f(v):
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return float(v)
        if pd.isna(v):
            return np.nan
        t = str(v).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = re.sub(r"(?i)\b(pkr|rs\.?|rupees?|usd|inr)\b|[₨$€£]", "", t).replace(",", "").replace(" ", "")
        mm = re.search(r"-?\d+(?:\.\d+)?", t)
        if not mm:
            return np.nan
        x = float(mm.group())
        return -abs(x) if neg else x
    return series.map(f).astype(float)


def to_dates(series):
    s = series.copy()
    plain = s.map(lambda v: v if isinstance(v, (int, float, str, np.integer, np.floating)) and not isinstance(v, bool) else np.nan)
    num = pd.to_numeric(plain, errors="coerce")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    ser = num.between(20000, 60000)                                   # Excel serial numbers
    out[ser] = pd.Timestamp("1899-12-30") + pd.to_timedelta(num[ser], unit="D")
    rest = ~ser & s.notna()
    if rest.any():
        txt, best = s[rest].astype(str), None
        for dfirst in (True, False):                                  # pick the day/month order that reads more rows
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = pd.to_datetime(txt, errors="coerce", dayfirst=dfirst)
            if best is None or p.notna().sum() > best.notna().sum():
                best = p
        out[rest] = best
    out = out.dt.normalize()
    out[out.notna() & ((out.dt.year < 2000) | (out.dt.year > date.today().year + 2))] = pd.NaT
    return out


def clean_id(series):
    def f(v):
        if pd.isna(v):
            return np.nan
        t = re.sub(r"\s+", "", re.sub(r"\.0+$", "", str(v).strip().upper()))
        return t or np.nan
    return series.map(f)


def canon_map(series, log=None, label=""):
    """Merges spelling variants (case, spaces, punctuation, tiny typos) into one clean name."""
    s = series.dropna().astype(str)
    if s.empty:
        return {}
    key = lambda t: re.sub(r"\s+", " ", re.sub(r"\b(ltd|limited|pvt|private|co|company|the)\b", "",
                                                re.sub(r"[^a-z0-9]+", " ", t.lower().replace("&", " and ")))).strip() or t.lower()
    keys = s.map(key)
    canon, kmap = [], {}
    for k in keys.value_counts().index:
        hit = next((c for c in canon if difflib.SequenceMatcher(None, k, c).ratio() >= 0.93), None)
        if hit is None:
            canon.append(k)
        kmap[k] = hit or k
    grp = keys.map(kmap)
    disp = s.groupby(grp).agg(lambda x: x.value_counts().index[0]).map(lambda t: t.title() if (t.isupper() or t.islower()) else t)
    mp = {o: disp[g] for o, g in zip(s, grp)}
    changed = sum(1 for o, v in mp.items() if o != v)
    if log is not None and changed:
        log.append(("info", f"{label}: {changed} spelling variant(s) merged into {len(set(mp.values()))} clean names"))
    return mp


def apply_map(series, mp):
    return series.map(lambda v: mp.get(str(v), v) if pd.notna(v) else v)


def deep_clean_frame(raw, log):
    """Generic cleaning: headers, hidden characters, placeholders, empty/repeated-header/total rows, exact duplicates."""
    df = raw.copy()
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        n = _hnorm(c) or f"col_{i}"
        cols.append(n if n not in seen else f"{n}_{seen[n] + 1}")
        seen[n] = seen.get(n, 0) + 1
    df.columns = cols
    n0 = len(df)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(_txt)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    names = set(df.columns)
    hdr = df.apply(lambda r: sum(isinstance(v, str) and _hnorm(v) in names for v in r.values) >= max(2, len(names) // 3), axis=1)
    tot = df.apply(lambda r: any(isinstance(v, str) and _TOTAL.fullmatch(v) for v in r.values), axis=1)
    if int(hdr.sum()):
        log.append(("info", f"{int(hdr.sum())} repeated header row(s) removed"))
    if int(tot.sum()):
        log.append(("info", f"{int(tot.sum())} total/sub-total row(s) removed"))
    df = df[~(hdr | tot)]
    d = int(df.duplicated().sum())
    if d:
        log.append(("info", f"{d} exact duplicate row(s) removed"))
        df = df.drop_duplicates()
    if n0 - len(df):
        log.append(("info", f"Rows kept: {len(df):,} of {n0:,}"))
    return df.reset_index(drop=True)


def deep_clean_table(key, raw):
    """Strong cleaning for the normal five-file upload (before clean_table validates)."""
    sch, log = SCHEMAS[key], []
    df = deep_clean_frame(raw, log)
    for c in sch["dates"]:
        if c in df:
            df[c] = to_dates(df[c])
    if "amount" in df:
        df["amount"] = to_amount(df["amount"])
    for c in sch["cols"]:
        if c in df and c.endswith("_id"):
            df[c] = clean_id(df[c])
    return df, [(lv, f"{sch['label']}: {tx}") for lv, tx in log if lv == "warning"]


def classify_col(name):
    t = set(name.split("_"))
    if name in _TYPE_NAMES:
        return "type"
    if name in _REF_NAMES or t & {"against", "linked", "applied"}:
        return "ref"
    ent = ("AP" if t & {"supplier", "vendor", "purchase", "purchases", "procurement", "payable", "payables"} else
           "EXP" if t & {"expense", "expenses", "exp", "opex", "overhead"} else
           "AR" if t & {"customer", "retailer", "client", "shop", "sale", "sales", "invoice", "inv", "receipt", "receipts", "receivable",
                        "collection", "buyer", "dealer", "outlet"} else
           "AP" if "bill" in t else None)
    kind = "pay" if t & {"payment", "payments", "paid", "receipt", "receipts", "received", "rcpt", "collection", "payout", "pay", "settlement", "settled"} else "doc"
    attr = ("due" if "due" in t else "date" if t & {"date", "dated", "on", "day"} else
            "amount" if t & {"amount", "amt", "total", "value", "price", "cost", "paid", "received", "debit", "credit", "sum", "sales", "sale", "revenue", "purchases", "purchase"} else
            "id" if t & {"id", "no", "number", "num", "code", "voucher", "vch"} else
            "name" if t & {"name", "party", "customer", "retailer", "client", "shop", "buyer", "dealer", "outlet", "supplier", "vendor", "company", "store", "account"} else
            "cat" if t & {"category", "head", "group"} else None)
    if attr is None:
        return None
    if ent is None:
        return {"id": "id", "name": "party", "date": "date", "due": "due", "amount": "amount", "cat": "cat"}[attr] if kind == "doc" else \
               {"id": "rcpt_id", "name": "retailer", "date": "rcpt_date", "amount": "rcpt_amount"}.get(attr)
    if ent == "EXP":
        return {"id": "exp_id", "date": "exp_date", "amount": "exp_amount", "cat": "exp_cat", "name": "exp_cat"}.get(attr)
    pre = {"AR": ("inv", "rcpt", "retailer"), "AP": ("bill", "spay", "supplier")}[ent]
    if attr == "name":
        return pre[2]
    return {"due": f"{pre[0]}_due"}.get(attr) if attr == "due" else f"{pre[1] if kind == 'pay' else pre[0]}_{attr}"


def classify_type(v):
    w = set(_hnorm(v).split("_")) if pd.notna(v) else set()
    if w & {"expense", "expenses", "exp", "opex", "overhead"}:
        return "expense"
    sup = bool(w & {"supplier", "vendor", "purchase", "purchases", "payable", "bill", "bills", "ap"})
    pay = bool(w & {"payment", "payments", "paid", "receipt", "receipts", "received", "collection", "payout", "settlement", "rcpt", "pay"})
    if pay and (sup or w & {"made", "out", "outgoing", "debit", "dr"}):
        return "sup_pay"
    if pay:
        return "cust_pay"
    if sup:
        return "bill"
    if w & {"sale", "sales", "invoice", "invoices", "inv", "revenue", "ar"}:
        return "sale"
    return None


def link_payments(pay, docs, log, label):
    """Every payment must point to a real invoice/bill. Repairs bad references by party + amount, then oldest-first."""
    pay = pay.copy()
    kf = lambda x: re.sub(r"[^A-Z0-9]", "", str(x).upper())
    dmap = {kf(i): i for i in docs["id"]}
    pay["ref"] = [dmap.get(kf(v)) if pd.notna(v) else None for v in pay["ref"]]
    ok = pay["ref"].notna()
    pay.loc[ok, "party"] = pay.loc[ok, "ref"].map(docs.set_index("id")["party"])
    good, bad = pay[ok], pay[~ok]
    if bad.empty:
        return pay
    paid = good.groupby("ref")["amount"].sum()
    bal = {i: a - float(paid.get(i, 0.0)) for i, a in zip(docs["id"], docs["amount"])}
    by = {p: g for p, g in docs.groupby("party")}
    out, fixed, lost = [], 0, 0.0
    for r in bad.sort_values("date").itertuples():
        g = by.get(r.party)
        if g is None:
            lost += r.amount
            continue
        ids = list(g.assign(_f=g["date"] > r.date).sort_values(["_f", "date"])["id"])
        amt, parts = float(r.amount), []
        ex = next((i for i in ids if abs(bal[i] - amt) <= 1.0), None)
        if ex:
            parts, bal[ex], amt = [(ex, amt)], bal[ex] - amt, 0.0
        else:
            for i in ids:
                if amt <= 1.0:
                    break
                if bal[i] > 1.0:
                    t = min(bal[i], amt)
                    parts.append((i, t))
                    bal[i] -= t
                    amt -= t
        lost += max(amt, 0.0) if amt > 1.0 else 0.0
        fixed += bool(parts)
        for k, (i, t) in enumerate(parts):
            out.append(dict(id=r.id if len(parts) == 1 else f"{r.id}-{k + 1}", ref=i, party=r.party, date=r.date, amount=t))
    log.append(("warning", f"{label}: {len(bad)} payment(s) had a missing/wrong reference; {fixed} re-linked by party + amount / oldest-first; "
                           f"{lost:,.0f} could not be matched and was removed"))
    return pd.concat([good, pd.DataFrame(out, columns=pay.columns)], ignore_index=True)


def normalize_flat(raw, default_terms=30, dedupe_noid=True):
    """One denormalised table -> (5 related tables, cleaning log, column mapping, relationship report)."""
    log = []
    L = lambda lv, tx: log.append((lv, tx))
    df = deep_clean_frame(raw, log)
    fmap, tcol, ignored = {}, None, []
    for c in df.columns:
        f = classify_col(c)
        if f == "type":
            tcol = tcol or c
        elif f is None or f in fmap:
            ignored.append(c)
        else:
            fmap[f] = c
    mapping = pd.DataFrame([(LABELS.get(f, f), c) for f, c in fmap.items()] + ([("Record type", tcol)] if tcol else [])
                           + [("(not used)", c) for c in ignored], columns=["Detected as", "Your column"])

    def pick(d, cands, wide):
        for f in cands:
            if (wide and f in _GENERIC) or f not in fmap:
                continue
            return d[fmap[f]]
        return pd.Series(np.nan, index=d.index, dtype=object)
    extract = lambda d, spec, wide: pd.DataFrame({k: pick(d, v, wide) for k, v in spec.items()}, index=d.index)

    typed = tcol is not None
    if typed:
        kind = df[tcol].map(classify_type)
        if int(kind.isna().sum()):
            L("warning", f"{int(kind.isna().sum())} row(s) removed: record type not recognised")
        parts = {"sales": "sale", "cust_pay": "cust_pay", "bills": "bill", "sup_pay": "sup_pay", "expenses": "expense"}
        raws = {k: extract(df[kind == v], SPEC[k], False) for k, v in parts.items()}
        L("info", "Layout detected: one ledger with a record-type column")
    else:
        raws = {k: extract(df, {**SPEC[k], "due": ("bill_due",)} if k == "bills" else SPEC[k], True) for k in SPEC}
        L("info", "Layout detected: wide table (invoice, payment, supplier and expense columns side by side)")

    T, present = {}, {}
    for k, d in raws.items():                                          # type conversion
        d = d.copy()
        present[k] = d["amount"].notna()
        d["amount"], d["date"] = to_amount(d["amount"]), to_dates(d["date"])
        if "due" in d:
            d["due"] = to_dates(d["due"])
        for c in ("id", "ref"):
            if c in d:
                d[c] = clean_id(d[c])
        for c in ("party", "cat"):
            if c in d:
                d[c] = d[c].map(_txt)
        T[k] = d
    for names, label in ((("sales", "cust_pay"), "Retailers"), (("bills", "sup_pay"), "Suppliers")):
        mp = canon_map(pd.concat([T[n]["party"] for n in names]), log, label)
        for n in names:
            T[n]["party"] = apply_map(T[n]["party"], mp)
    T["expenses"]["cat"] = apply_map(T["expenses"]["cat"], canon_map(T["expenses"]["cat"], log, "Expense categories"))

    # surrogate keys for documents that have no ID (same invoice repeated on many rows = same key)
    for k, pre in (("sales", "AUTO-INV-"), ("bills", "AUTO-BILL-")):
        d = T[k]
        ok = d["date"].notna() & (d["amount"] > 0)
        miss = ok & d["id"].isna()
        if miss.any():
            g = d[miss].groupby(["party", "date", "due", "amount"], dropna=False).ngroup()
            d.loc[miss, "id"] = pre + (g + 1).map("{:05d}".format)
            L("warning", f"{k}: {int(miss.sum())} row(s) had no ID; keys generated automatically ({g.nunique()} distinct documents)")
    if not typed:                                                      # payments inherit the key of the document on the same row
        for pk, dk in (("cust_pay", "sales"), ("sup_pay", "bills")):
            T[pk]["ref"] = T[pk]["ref"].fillna(T[dk]["id"])
            T[pk]["party"] = T[pk]["party"].fillna(T[dk]["party"])

    for k in T:                                                        # drop unusable rows, report real losses
        d = T[k]
        bad_amt = present[k] & (d["amount"].isna() | (d["amount"] <= 0))
        bad_dt = d["amount"].notna() & (d["amount"] > 0) & d["date"].isna()
        if int(bad_amt.sum()):
            L("warning", f"{FILES[k]}: {int(bad_amt.sum())} row(s) removed (amount zero, negative or unreadable)")
        if int(bad_dt.sum()):
            L("warning", f"{FILES[k]}: {int(bad_dt.sum())} row(s) removed (date unreadable)")
        T[k] = d[d["amount"].notna() & (d["amount"] > 0) & d["date"].notna()].copy()

    for k in ("sales", "bills"):                                       # documents: collapse join repeats, fix due dates
        d = T[k]
        dup = d.duplicated("id", keep="first")
        if dup.any():
            conflict = int((d.groupby("id")["amount"].nunique() > 1).sum())
            L("info", f"{k}: {int(dup.sum())} repeated document row(s) collapsed")
            if conflict:
                L("warning", f"{k}: {conflict} ID(s) appear with different amounts; first occurrence kept")
        d = d[~dup].copy()
        nd = int(d["due"].isna().sum())
        if nd:
            L("warning", f"{k}: {nd} missing due date(s) set to date + {default_terms} days")
        d["due"] = d["due"].fillna(d["date"] + pd.Timedelta(days=default_terms))
        sw = int((d["due"] < d["date"]).sum())
        if sw:
            L("warning", f"{k}: {sw} due date(s) earlier than the document date set to the document date")
        d["due"] = d["due"].where(d["due"] >= d["date"], d["date"])
        d["party"] = d["party"].fillna("Unknown " + ("retailer" if k == "sales" else "supplier"))
        T[k] = d

    for k, dk, pre in (("cust_pay", "sales", "AUTO-RCP-"), ("sup_pay", "bills", "AUTO-SPY-")):
        d = T[k]
        n = len(d)
        d = d.drop_duplicates(["id", "ref", "date", "amount"]) if d["id"].notna().any() else d
        noid = d["id"].isna()
        if dedupe_noid and noid.any():
            d = pd.concat([d[~noid], d[noid].drop_duplicates(["ref", "party", "date", "amount"])])
        if n - len(d):
            L("info", f"{k}: {n - len(d)} repeated payment row(s) caused by joins collapsed")
        clash = d["id"].notna() & d.duplicated("id", keep=False) & d.duplicated(["id", "ref", "date", "amount"], keep=False).eq(False)
        d.loc[clash, "id"] = d.loc[clash, "id"] + "-" + (d[clash].groupby("id").cumcount() + 1).astype(str)
        d = d.reset_index(drop=True)
        d.loc[d["id"].isna(), "id"] = [f"{pre}{i + 1:05d}" for i in range(int(d["id"].isna().sum()))]
        T[k] = link_payments(d, T[dk], log, k) if len(T[dk]) else d.iloc[0:0]

    d = T["expenses"]
    n = len(d)
    noid = d["id"].isna()
    if dedupe_noid and noid.any():
        d = pd.concat([d[~noid], d[noid].drop_duplicates(["cat", "date", "amount"])])
        if n - len(d):
            L("info", f"expenses: {n - len(d)} repeated expense row(s) collapsed")
    d = d.drop_duplicates("id").reset_index(drop=True) if d["id"].notna().any() else d.reset_index(drop=True)
    d.loc[d["id"].isna(), "id"] = [f"AUTO-EXP-{i + 1:05d}" for i in range(int(d["id"].isna().sum()))]
    d["cat"] = d["cat"].fillna("Miscellaneous")
    T["expenses"] = d

    out = {"sales": T["sales"].rename(columns={"id": "invoice_id", "party": "retailer", "date": "invoice_date", "due": "due_date"})[SCHEMAS["sales"]["cols"]],
           "cust_pay": T["cust_pay"].rename(columns={"id": "payment_id", "ref": "invoice_id", "party": "retailer", "date": "payment_date"})[SCHEMAS["cust_pay"]["cols"]],
           "bills": T["bills"].rename(columns={"id": "bill_id", "party": "supplier", "date": "bill_date", "due": "due_date"})[SCHEMAS["bills"]["cols"]],
           "sup_pay": T["sup_pay"].rename(columns={"id": "payment_id", "ref": "bill_id", "party": "supplier", "date": "payment_date"})[SCHEMAS["sup_pay"]["cols"]],
           "expenses": T["expenses"].rename(columns={"id": "expense_id", "cat": "category"})[SCHEMAS["expenses"]["cols"]]}
    for k in ("sales", "bills"):                                       # outlier watch (flag only, never deleted)
        a = out[k]["amount"]
        if len(a) > 8:
            q1, q3 = a.quantile(.25), a.quantile(.75)
            o = int((a > q3 + 6 * (q3 - q1)).sum())
            if o:
                L("warning", f"{FILES[k]}: {o} unusually large amount(s) flagged for review (kept)")
    for k, d in out.items():
        L("success", f"{FILES[k]}: {len(d):,} clean rows")
    return out, log, mapping, relation_report(out)


def relation_report(t):
    rows = []

    def rel(name, parent, pk, child, fk, extra=None):
        pr, ch = t[parent], t[child]
        ok = ch[fk].isin(pr[pk]) if len(ch) else pd.Series(dtype=bool)
        rows.append({"Relationship (parent key -> child key)": name, "Parent rows": len(pr), "Child rows": len(ch),
                     "Linked %": 100.0 * ok.mean() if len(ok) else 100.0})
    rel("sales_invoices.invoice_id -> customer_payments.invoice_id", "sales", "invoice_id", "cust_pay", "invoice_id")
    rel("supplier_bills.bill_id -> supplier_payments.bill_id", "bills", "bill_id", "sup_pay", "bill_id")
    for ch, pa, key, nm, label in (("cust_pay", "sales", "invoice_id", "retailer", "Retailer name matches invoice"),
                                   ("sup_pay", "bills", "bill_id", "supplier", "Supplier name matches bill")):
        m = t[ch].merge(t[pa][[key, nm]], on=key, how="left", suffixes=("", "_p"))
        rows.append({"Relationship (parent key -> child key)": label, "Parent rows": len(t[pa]), "Child rows": len(m),
                     "Linked %": 100.0 * (m[nm] == m[nm + "_p"]).mean() if len(m) else 100.0})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Cleaning and normalising your combined file...")
def normalize_cached(raw, default_terms, dedupe_noid):
    return normalize_flat(raw, default_terms, dedupe_noid)


def tables_zip(t):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, fn in FILES.items():
            z.writestr(fn, t[k].to_csv(index=False, date_format="%Y-%m-%d"))
    return buf.getvalue()


st.set_page_config(page_title="CashFlow AI - FMCG Distributor Edition", layout="wide")

pio.templates["cf"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#0b1220", size=12),
    title=dict(font=dict(size=15, color="#0b1220")), legend=dict(font=dict(size=12)),
    hoverlabel=dict(font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12)),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    xaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    yaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    colorway=["#5b3df5", "#ffb020", "#12b886", "#ff4d6d", "#3d5a80", "#8a5cff"]))
pio.templates.default = "cf"
_plotly_chart = st.plotly_chart
def _pc(fig, *a, **k):
    k.setdefault("theme", None)          # keep our own chart styling
    return _plotly_chart(fig, *a, **k)
st.plotly_chart = _pc

# ---- UI DESIGN (styling only; no logic changes)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html { font-size: 14px !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input,
.stApp textarea, .stApp summary, .stApp a, .stApp th, .stApp td, [data-testid="stMarkdownContainer"],
[data-testid="stMetricValue"], [data-testid="stCaptionContainer"], button[data-baseweb="tab"] p { font-family: Inter, Segoe UI, system-ui, sans-serif !important; }
.stApp { background: #f6f5ff; }
.block-container { padding: 1.4rem 2rem 2.5rem 2rem !important; max-width: 1500px; }
header[data-testid="stHeader"] { background: transparent; height: 2.4rem; }
div[data-testid="stVerticalBlock"] { gap: 1rem !important; }
div[data-testid="stHorizontalBlock"] { gap: 1.2rem !important; }
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] { color: #14122b; font-size: 1rem; line-height: 1.55; }
.stApp [data-testid="stCaptionContainer"] * { color: #5d5b7a !important; font-size: .92rem !important; }
.stApp h1 { color: #5b3df5 !important; font-size: 1.6rem !important; font-weight: 800 !important; border-bottom: 3px solid #ffb020;
            padding: 0 0 .5rem 0 !important; margin: 0 0 .8rem 0 !important; }
.stApp h2, .stApp h3 { color: #5b3df5 !important; font-size: 1.2rem !important; font-weight: 700 !important; margin: 1rem 0 .4rem 0 !important; }
section[data-testid="stSidebar"] { background: #5b3df5; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *, section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * { color: #f6f5ff !important; }
section[data-testid="stSidebar"] h2 { border: none; }
section[data-testid="stSidebar"] input { color: #14122b !important; background: #ffffff !important; font-weight: 600; }
section[data-testid="stSidebar"] hr { border-color: #3b2f8f; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1.2rem 1.3rem !important; }
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: .8rem !important; }
div[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #e3e0f5; background: transparent; flex-wrap: wrap; }
button[data-baseweb="tab"] { background: transparent; padding: 9px 18px !important; height: auto; border-radius: 0; }
.stApp button[data-baseweb="tab"] p { color: #5d5b7a !important; font-weight: 700; font-size: 1rem !important; }
button[data-baseweb="tab"][aria-selected="true"] { border-bottom: 3px solid #ffb020; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #5b3df5 !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }
div[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1rem !important; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #e3e0f5; border-left: 4px solid #5b3df5; padding: 12px 16px !important; }
.stApp div[data-testid="stMetric"] * { color: #14122b !important; }
.stApp div[data-testid="stMetricLabel"] * { color: #5d5b7a !important; font-weight: 700; text-transform: uppercase; font-size: .75rem !important; white-space: normal !important; }
.stApp div[data-testid="stMetricValue"], .stApp div[data-testid="stMetricValue"] * { font-size: clamp(1.05rem, 1.4vw, 1.4rem) !important; font-weight: 800;
    color: #5b3df5 !important; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
.stApp div[data-testid="stMetricDelta"] * { font-size: .85rem !important; color: #5d5b7a !important; white-space: normal !important; }
.stButton > button, .stDownloadButton > button { background: #5b3df5; border: 1px solid #5b3df5; border-radius: 3px; padding: .5rem 1.4rem !important; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { color: #ffffff !important; font-weight: 700; font-size: 1rem !important; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #ffb020; border-color: #ffb020; }
.stApp .stButton > button:hover p, .stApp .stDownloadButton > button:hover p { color: #14122b !important; }
.stButton > button:disabled { background: #d7d4ea; border-color: #d7d4ea; }
section[data-testid="stSidebar"] .stDownloadButton > button { background: #ffb020; border-color: #ffb020; width: 100%; }
.stApp section[data-testid="stSidebar"] .stDownloadButton > button p { color: #14122b !important; }
div[data-testid="stAlert"] { border: 1px solid #e3e0f5; border-radius: 3px; padding: 12px 16px !important; }
div[data-testid="stExpander"] { background: #fff; border: 1px solid #e3e0f5; border-radius: 3px; }
.stApp div[data-testid="stExpander"] summary * { color: #5b3df5 !important; font-weight: 700; font-size: 1rem !important; }
div[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #e3e0f5; padding: 8px; }
div[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1.5px dashed #5b3df5; border-radius: 3px; padding: 1rem 1.2rem !important; }
.stApp div[data-testid="stFileUploaderDropzone"] * { color: #14122b !important; }
div[data-testid="stChatMessage"] { background: #fff; border: 1px solid #e3e0f5; }
.hero { background: #fff; border: 1px solid #e3e0f5; border-left: 7px solid #ffb020; padding: 14px 20px; margin: 6px 0 14px 0; color: #14122b; }
.callout { display: flex; gap: 14px; padding: 14px 18px; margin: 6px 0 14px 0; border: 1px solid #e3e0f5; border-left-width: 7px; background: #fff; color: #14122b; }
.callout .c-ico { flex: 0 0 34px; height: 34px; border-radius: 50%; background: #14122b; color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 800; }
.callout .c-title { font-size: 1rem; font-weight: 800; text-transform: uppercase; letter-spacing: .6px; margin-bottom: 3px; color: #14122b; }
.callout .c-body { font-size: 1rem; line-height: 1.6; color: #14122b; }
.callout .c-body b { color: #5b3df5; font-weight: 800; }
.callout.warn { background: #fbf3d9; border-left-color: #ffb020; } .callout.info { background: #ece9ff; border-left-color: #12b886; }
.callout.danger { background: #fbe5e3; border-left-color: #ff4d6d; } .callout.ok { background: #e3f3e6; border-left-color: #2e7d32; }
.tbl-wrap { max-height: 380px; overflow: auto; background: #fff; border: 1px solid #e3e0f5; margin: 6px 0 16px 0; }
.tbl-wrap table { border-collapse: collapse; width: 100%; font-family: Inter, Segoe UI, system-ui, sans-serif; font-size: 1rem; color: #14122b; }
.tbl-wrap th { position: sticky; top: 0; background: #5b3df5; color: #fff; text-align: left; padding: 10px 16px; font-weight: 700; white-space: nowrap; z-index: 1; }
.tbl-wrap td { padding: 8px 16px; border-bottom: 1px solid #ece9fa; font-variant-numeric: tabular-nums; }
.tbl-wrap tbody tr:nth-child(even) td { background: #faf9ff; }
.tbl-wrap tbody tr:hover td { background: #efeaff; }
.bdg { display: inline-block; padding: 1px 10px; border-radius: 10px; font-weight: 700; border: 1px solid #14122b; white-space: nowrap; }
.b-High, .b-Pressure { background: #f6c9c5; } .b-Medium { background: #f3e1a0; } .b-Low, .b-Relief { background: #c9e8cf; } .b-n, .b-Neutral { background: #e4e7e4; }
::-webkit-scrollbar { width: 10px; height: 10px; } ::-webkit-scrollbar-thumb { background: #b9b1f2; }

/* ---- modern look: rounded cards, soft shadows, pill tabs, tighter headings ---- */
.stApp { background: linear-gradient(180deg, #f7f6fc 0%, #eee9ff 100%); }
.stApp h1 { letter-spacing: -.02em; }
.stApp h2, .stApp h3 { letter-spacing: -.01em; }
div[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[data-testid="stExpander"], div[data-testid="stChatMessage"],
div[data-testid="stAlert"], .callout, .hero, .tbl-wrap, div[data-testid="stFileUploaderDropzone"] {
    border-radius: 14px !important; box-shadow: 0 1px 2px rgba(91,61,245,.05), 0 8px 24px rgba(91,61,245,.06); }
div[data-testid="stMetric"] { border-left-width: 1px !important; border-top: 3px solid #5b3df5; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; box-shadow: 0 2px 6px rgba(91,61,245,.2); transition: all .15s ease; }
div[data-baseweb="tab-list"] { gap: 6px; border-bottom: none; background: #ece9fa; padding: 5px; border-radius: 999px; width: fit-content; max-width: 100%; }
button[data-baseweb="tab"] { border-radius: 999px !important; padding: 7px 16px !important; }
button[data-baseweb="tab"][aria-selected="true"] { background: #5b3df5; border-bottom: none; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #ffffff !important; }
.tbl-wrap th { font-size: .82rem; text-transform: uppercase; letter-spacing: .04em; }
.tbl-wrap td { font-size: .95rem; }
.bdg { border-width: 0; padding: 2px 12px; }
.callout .c-ico { border-radius: 10px; }
section[data-testid="stSidebar"] input { border-radius: 8px; }

/* ---- GEN-Z SKIN: glass cards, gradients, pills (font sizes unchanged) ---- */
::selection { background: #c8f560; color: #14122b; }
.stApp { background: radial-gradient(900px 480px at 6% -8%, #e4ddff 0, transparent 60%), radial-gradient(800px 460px at 100% 0, #ffe0ec 0, transparent 55%),
         radial-gradient(760px 520px at 55% 112%, #d9f6ea 0, transparent 60%), #f7f6fc !important; }
.stApp h1 { background: linear-gradient(92deg, #14122b 0%, #5b3df5 55%, #ff4d6d 100%); -webkit-background-clip: text; background-clip: text;
            -webkit-text-fill-color: transparent; border-bottom: none !important; padding-bottom: .2rem !important; letter-spacing: -.03em; }
.stApp h2, .stApp h3 { background: linear-gradient(90deg, #14122b, #5b3df5); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
section[data-testid="stSidebar"] { background: linear-gradient(185deg, #14122b 0%, #241b5e 58%, #3b1e7a 100%) !important; border-right: none !important;
                                   box-shadow: 8px 0 40px rgba(20,18,43,.25); }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { -webkit-text-fill-color: #ffffff; background: none; }
section[data-testid="stSidebar"] input { border-radius: 12px !important; border: 1px solid rgba(255,255,255,.25) !important; }
div[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[data-testid="stExpander"], div[data-testid="stChatMessage"],
div[data-testid="stAlert"], .callout, .hero, .tbl-wrap, div[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.76) !important; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.95) !important; border-radius: 22px !important;
    box-shadow: 0 1px 0 rgba(255,255,255,.9) inset, 0 14px 38px rgba(91,61,245,.11) !important; }
.tbl-wrap { overflow: auto; }
div[data-testid="stMetric"] { position: relative; border-top: 1px solid rgba(255,255,255,.95) !important; transition: transform .2s ease, box-shadow .2s ease; }
div[data-testid="stMetric"]::before { content: ""; position: absolute; left: 18px; top: 0; width: 46px; height: 5px; border-radius: 0 0 8px 8px;
                                      background: linear-gradient(90deg, #5b3df5, #ff4d6d); }
div[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 18px 44px rgba(91,61,245,.2) !important; }
.stButton > button, .stDownloadButton > button { background: linear-gradient(95deg, #5b3df5 0%, #8a5cff 55%, #ff4d6d 130%) !important; border: 0 !important;
    border-radius: 999px !important; box-shadow: 0 10px 24px rgba(91,61,245,.35) !important; transition: transform .15s ease, box-shadow .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px) scale(1.02); box-shadow: 0 16px 32px rgba(255,77,109,.35) !important; }
.stApp .stButton > button:hover p, .stApp .stDownloadButton > button:hover p { color: #ffffff !important; }
.stButton > button:disabled { background: #d7d4ea !important; box-shadow: none !important; }
.stApp .stButton > button:disabled p { color: #7a7896 !important; }
section[data-testid="stSidebar"] .stDownloadButton > button { background: #c8f560 !important; box-shadow: 0 10px 24px rgba(200,245,96,.3) !important; }
.stApp section[data-testid="stSidebar"] .stDownloadButton > button p { color: #14122b !important; }
div[data-baseweb="tab-list"] { background: rgba(255,255,255,.72) !important; backdrop-filter: blur(12px); box-shadow: 0 10px 30px rgba(91,61,245,.13); border: 1px solid #fff; }
button[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(95deg, #5b3df5, #8a5cff) !important; box-shadow: 0 8px 18px rgba(91,61,245,.38); }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #ffffff !important; }
.tbl-wrap th { background: linear-gradient(95deg, #14122b, #3b1e7a) !important; }
.tbl-wrap tbody tr:hover td { background: #efeaff !important; }
.bdg { border: 0 !important; padding: 2px 12px; }
.b-High, .b-Pressure { background: #ffd6de !important; color: #9b1030; } .b-Medium { background: #ffe9b8 !important; color: #8a5a00; }
.b-Low, .b-Relief { background: #c9f5e4 !important; color: #0a6b4c; } .b-n, .b-Neutral { background: #e9e7f6 !important; color: #5d5b7a; }
.callout { border-left-width: 1px !important; }
.callout .c-ico { border-radius: 14px; background: linear-gradient(135deg, #5b3df5, #ff4d6d); }
div[data-testid="stFileUploaderDropzone"] { border: 2px dashed #8a5cff !important; background: rgba(237,233,255,.6) !important; }
div[role="radiogroup"] { gap: .5rem; }
div[role="radiogroup"] label { background: rgba(255,255,255,.85); border: 1px solid #e3e0f5; border-radius: 999px; padding: 6px 16px; transition: all .15s ease; }
div[role="radiogroup"] label:has(input:checked) { background: linear-gradient(95deg, #5b3df5, #8a5cff); border-color: transparent; box-shadow: 0 8px 18px rgba(91,61,245,.3); }
.stApp div[role="radiogroup"] label:has(input:checked) * { color: #ffffff !important; }
div[data-testid="stSelectbox"] > div, div[data-testid="stNumberInput"] input { border-radius: 12px !important; }
::-webkit-scrollbar-thumb { background: linear-gradient(#8a5cff, #ff4d6d); border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ---- default values for the sidebar widgets
for k, v in {"biz_name": "My Distributor", "currency": "PKR", "opening_cash": 0.0, "min_cash": 0.0,
             "asof": date.today(), "include_new": True, "synthetic": False, "sample": None,
             "chat": [], "insights": "", "confirmed": False, "new_limit": 0.0, "eng_view": False}.items():
    st.session_state.setdefault(k, v)

# ---- sidebar: workspace
with st.sidebar:
    st.header("Workspace")
    st.text_input("Business name", key="biz_name")
    st.text_input("Currency", key="currency")
    st.number_input("Opening cash balance", key="opening_cash", step=100000.0, format="%.0f")
    st.number_input("Minimum cash threshold", key="min_cash", min_value=0.0, step=100000.0, format="%.0f")
    st.number_input("Credit exposure limit per NEW retailer (0 = auto)", key="new_limit", min_value=0.0, step=100000.0, format="%.0f",
                    help="Retailers with fewer than 3 settled invoices are 'New - estimate only'. An alert is shown when one owes more than this limit. "
                         "0 = use the median outstanding of established retailers.")
    st.date_input("As-of date (opening cash is the balance on this date)", key="asof")
    st.checkbox("Include projected new sales & purchases (run-rate)", key="include_new",
                help="ON: assumes the recent weekly sales and purchases continue. OFF: only existing invoices and bills.")
    st.checkbox("AI engineer view (models & back-test)", key="eng_view",
                help="For the technical person only: shows the ML models, their accuracy and the raw back-test. Normal users can leave this off.")
    st.divider()
    try:
        has_secret = bool(st.secrets["GROQ_API_KEY"])
    except Exception:
        has_secret = False
    if has_secret:
        st.caption("Groq API key loaded from secrets.")
    else:
        st.text_input("Groq API key (fallback)", type="password", key="sidebar_key")
    st.caption("Single-user MVP. " + DISCLAIMER)

st.title("CashFlow AI - FMCG Distributor Edition")
st.caption("Know when your money will arrive, when your payments are due, and when your business may run short of cash.")
if st.session_state["synthetic"]:
    st.warning("SYNTHETIC DATA: everything shown comes from a fictional demo distributor. "
               "It is NOT real and says nothing about real-world performance.")

def confirm_upload():
    st.session_state["confirmed"] = True


if st.session_state["confirmed"]:
    tab_dash, tab_rec, tab_pay, tab_fc, tab_scn, tab_mac, tab_ai, tab_rep, tab_data = st.tabs(
        ["Dashboard", "Receivables", "Payables", "Forecast", "Scenarios", "Macro & News", "AI Assistant", "Report", "Data"])
    holder = tab_data
else:
    holder = st.container()

# ---------------------------------------------------------------- DATA
data, msgs = {}, []
with holder:
    if not st.session_state["confirmed"]:
        st.markdown('<div class="hero"><b>1.</b> Upload the five files &nbsp;&rsaquo;&nbsp; <b>2.</b> Press OK '
                    '&nbsp;&rsaquo;&nbsp; <b>3.</b> Your dashboard opens automatically</div>', unsafe_allow_html=True)
    st.subheader("Upload your data")
    mode = st.radio("Data source", ["Five separate files", "One combined file (auto-normalize)"], horizontal=True,
                    key="load_mode", label_visibility="collapsed")
    if mode == "Five separate files":
        st.write("Upload five CSV or Excel (.xlsx) files. Use column names exactly as shown; dates as YYYY-MM-DD.")
        for key, sch in SCHEMAS.items():
            f = st.file_uploader(f"{sch['label']}: {', '.join(sch['cols'])}", type=["csv", "xlsx"], key=f"up_{key}")
            if f is not None:
                try:
                    raw = pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
                except Exception as e:
                    msgs.append(("error", f"{sch['label']}: the file could not be read ({e})."))
                    continue
                raw, cl = deep_clean_table(key, raw)
                df, mm = clean_table(key, raw)
                msgs += cl + mm
                if df is not None:
                    data[key] = df
    else:
        st.write("Upload ONE table that mixes everything (invoice, payment, supplier and expense columns together, or a ledger with a 'type' column). "
                 "The app detects the columns, cleans them, splits the data into the five related tables and links them with keys.")
        c1, c2 = st.columns(2)
        terms = c1.number_input("Default credit days when a due date is missing", min_value=0, max_value=365, value=30, key="flat_terms")
        dd = c2.checkbox("Collapse repeated rows caused by joins", value=True, key="flat_dedupe")
        f = st.file_uploader("Combined file (CSV or Excel)", type=["csv", "xlsx"], key="up_flat")
        if f is not None:
            try:
                if f.name.lower().endswith(".csv"):
                    raw = pd.read_csv(f, dtype=str, keep_default_na=False)
                else:
                    xl = pd.ExcelFile(f)
                    sheet = st.selectbox("Sheet", xl.sheet_names, key="flat_sheet") if len(xl.sheet_names) > 1 else xl.sheet_names[0]
                    raw = xl.parse(sheet, dtype=object)
            except Exception as e:
                raw = None
                msgs.append(("error", f"The combined file could not be read ({e})."))
            if raw is not None:
                tables, nlog, mapping, rel = normalize_cached(raw, int(terms), bool(dd))
                msgs += [(lv, tx) for lv, tx in nlog if lv == "warning"]
                for key in SCHEMAS:
                    if len(tables[key]):
                        df, mm = clean_table(key, tables[key])
                        msgs += mm
                        if df is not None:
                            data[key] = df
                    else:
                        msgs.append(("error", f"{SCHEMAS[key]['label']}: no usable rows were found in the combined file."))
                with st.expander("Detected columns, cleaning report and table relationships", expanded=False):
                    st.markdown("**Detected columns**")
                    show(mapping)
                    st.markdown("**Cleaning report**")
                    show(pd.DataFrame(nlog, columns=["Level", "What was done"]))
                    st.markdown("**How the five tables are connected**")
                    st.caption("Retailers -> Sales invoices (invoice_id) -> Customer payments  |  Suppliers -> Supplier bills (bill_id) -> Supplier payments  |  Operating expenses (category)")
                    show(rel, dec1=["Linked %"])
                    pv = st.selectbox("Preview a table", [SCHEMAS[k]["label"] for k in SCHEMAS], key="flat_prev")
                    show(tables[[k for k in SCHEMAS if SCHEMAS[k]["label"] == pv][0]].head(100), money=["amount"])
                st.download_button("Download the 5 normalized files (ZIP)", tables_zip(tables), file_name="normalized_tables.zip",
                                   mime="application/zip", key="dl_norm")
    msgs += cross_checks(data)
    for level, text in msgs:
        {"error": st.error, "warning": st.warning, "success": st.success, "info": st.info}[level](text)
    ready = all(k in data for k in SCHEMAS)
    if not st.session_state["confirmed"]:
        st.button("OK - Build my dashboard", on_click=confirm_upload, disabled=not ready)
        if not ready:
            st.caption(f"{len(data)} of 5 files loaded. The OK button turns on when all five are valid.")

if not st.session_state["confirmed"]:
    st.stop()
if not ready:
    for t in (tab_dash, tab_rec, tab_pay, tab_fc, tab_scn, tab_mac, tab_ai, tab_rep):
        with t:
            st.info("Please upload all five valid files in the Data tab to see results.")
    st.stop()

# ---------------------------------------------------------------- CALCULATE EVERYTHING ONCE
try:
    opening, threshold = float(st.session_state["opening_cash"]), float(st.session_state["min_cash"])
    cur, biz = st.session_state["currency"], st.session_state["biz_name"]
    m = prepare(data, st.session_state["asof"], st.session_state["include_new"])
    ml = ml_engine(data, m, opening, threshold)
    fc = ml["fc"]
    mc = get_macro()
    stress, cpi_u = macro_stress(mc, float(st.session_state.get("cpi_override", 0.0)))
    infl = (cpi_u or 0.0) / 100 / 4
    SCENARIOS["Live macro stress (CPI, PKR, news)"] = dict(delay_days=int(round(7 * stress)), mult_existing=round(1 - 0.10 * stress, 3),
                                                         mult_supplier=round(1 + infl, 4), mult_opex=round(1 + infl, 4))
    scn, curves = scenario_table(fc, opening, threshold, min(max(m["opex_week"] / max(float(fc["Total outflows"].mean()), 1.0), 0.0), 1.0))
    dd = run_daily(m, opening, threshold, ml)
    extra = (f"[Back-test and ML] Forecast engine: {ml['best']}; back-tested accuracy: {'n/a' if ml['acc'] is None else format(ml['acc'], '.0f') + '%'}. Models:\n"
             + csv_text(ml["tbl"]) + (f"[Ensemble weights] {ml['weights']}\n" if ml["weights"] else "") + "[Chance cash closes below minimum threshold, by week]\n"
             + csv_text(ml["path"][["Week", "Closing", "P10", "P90", "Chance"]])
             + f"[Macro Pakistan] CPI inflation {cpi_u if cpi_u is not None else 'n/a'}% (World Bank or user override); GDP growth {mc['gdp']}%; "
               f"PKR change vs prior year {mc['dep']}%; USD/PKR {mc['usd']}; news pressure share {mc['neg_share']:.0f}%; macro stress score {stress * 100:.0f}%.\n"
             + "[Recent Pakistan headlines]\n" + "\n".join(f"{x['Source']}: {x['Headline']} ({x['Signal']})" for x in mc["news"][:12]))
    extra += "\n[Daily forecast, next 4 weeks (estimate)]\n" + csv_text(dd[["Date", "Closing cash", "Chance %"]])
    items = shortage_items(m, fc)
    assumptions = assumptions_list(m, opening, threshold, cur, ml)
    ageing = (m["inv"][m["inv"]["is_open"]].groupby("bucket", observed=False)["balance"].agg(["sum", "count"])
              .reset_index().rename(columns={"bucket": "Days overdue", "sum": "Outstanding", "count": "Invoices"}))
    ctx = dict(m=m, fc=fc, scn=scn, items=items, assumptions=assumptions, ageing=ageing, opening=opening,
               threshold=threshold, cur=cur, biz=biz, synthetic=st.session_state["synthetic"],
               ml=ml, mc=mc, stress=stress, cpi_u=cpi_u, extra=extra, dd=dd, eng=bool(st.session_state.get('eng_view', False)))
except Exception as e:
    st.error(f"The data could not be processed: {e}")
    st.stop()

if m["ignored"]:
    st.info(f"{m['ignored']} record(s) dated after the as-of date were ignored.")
n_short = int(fc["Shortage?"].sum())
low_i = int(fc["Closing cash"].idxmin())
report_bytes = build_report(ctx)
with st.sidebar:
    st.divider()
    st.download_button("Generate report", data=report_bytes, file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="side_report")


def shortage_panel(limit=15):
    """Early-warning details for each shortage week."""
    for w, (b, r) in items.items():
        gap = threshold - fc.loc[w, "Closing cash"]
        with st.expander(f"{fc.loc[w, 'Week']}: projected cash {money(fc.loc[w, 'Closing cash'])} "
                         f"({money(gap)} below threshold)", expanded=(w == min(items))):
            c1, c2, c3 = st.columns(3)
            c1.metric("Projected closing cash", money(fc.loc[w, "Closing cash"]))
            c2.metric("Minimum threshold", money(threshold))
            c3.metric("Shortfall", money(gap))
            st.markdown(f"**Supplier bills due this week** ({len(b)}, total {money(b['balance'].sum())})")
            show(bill_view(b).head(limit), money=["Bill amount", "Paid so far", "Balance"])
            st.markdown(f"**Retailer invoices due this week** ({len(r)}, total {money(r['balance'].sum())})")
            show(inv_view(r).head(limit), money=["Invoice amount", "Paid so far", "Balance"])



def plain_summary():
    """Easy-words summary of the forecast (no AI, no tokens): what will happen, how sure we are, what to do."""
    lo_i = int(fc["Closing cash"].idxmin())
    lo, lw = float(fc.loc[lo_i, "Closing cash"]), fc.loc[lo_i, "Week"]
    path = ml["path"]
    pk_i = int(path["Chance"].values.argmax())
    pk = float(path["Chance"].max())
    L = []
    if n_short:
        L.append(f"<b>Cash may run short.</b> In <b>{n_short}</b> of the next 13 weeks your cash is expected to fall below your minimum of "
                 f"<b>{money(threshold)}</b>. The lowest point is <b>{money(lo)}</b> in <b>{lw}</b>.")
    else:
        L.append(f"<b>Cash looks safe.</b> Your cash is expected to stay above your minimum of <b>{money(threshold)}</b> for all 13 weeks. "
                 f"The lowest point is <b>{money(lo)}</b> in <b>{lw}</b>.")
    L.append(f"<b>Chance of a shortage:</b> the highest risk is about <b>{pk:.0f}%</b> in week {pk_i + 1}. "
             f"The shaded band on the chart shows where cash will most likely land (about 8 times out of 10).")
    hit = dd[dd["Shortage?"]]
    if len(hit):
        L.append(f"<b>First tight day:</b> {hit.iloc[0]['Date']:%a %d %b %Y}.")
    if ml["acc"] is None:
        L.append("<b>How sure are we?</b> There is less than 14 weeks of history, so this is only a rough guide.")
    else:
        L.append(f"<b>How sure are we?</b> When we tested the forecast on your own past weeks, it was about <b>{ml['acc']:.0f}%</b> close to what really happened.")
    tips = []
    rb = m["ret_bal"].sort_values("Overdue", ascending=False)
    rb = rb[rb["Overdue"] > 0].head(2)
    if len(rb):
        tips.append("follow up with " + " and ".join(f"{htmllib.escape(x.Retailer)} ({money(x.Overdue)} overdue)" for x in rb.itertuples()))
    ob = m["open_bills"]
    if n_short and len(ob):
        big = ob.sort_values("balance", ascending=False).iloc[0]
        tips.append(f"ask {htmllib.escape(str(big['party']))} if the {money(big['balance'])} bill can be paid later")
    if tips:
        L.append("<b>What you can do:</b> " + "; ".join(tips) + ".")
    return "<br><br>".join(L)


def charts_story():
    """Plain-language walk-through of every chart and number (no AI, no tokens). Returns [(title, paragraph), ...]."""
    r, p, path = m["rec"], m["pay"], ml["path"]
    pc = lambda a, b: 100 * a / b if b else 0.0
    rb, sb, tot = m["ret_bal"], m["sup_bal"], m["rec"]["outstanding"]
    lo_i = int(fc["Closing cash"].idxmin())
    lo, lw = float(fc.loc[lo_i, "Closing cash"]), fc.loc[lo_i, "Week"]
    pk_i, pk = int(path["Chance"].values.argmax()), float(path["Chance"].max())
    net_pos = r["outstanding"] - p["outstanding"]
    wk = path["Week"].str.split(" ").str[0].tolist()
    od_pct = pc(r["overdue"], tot)
    S = []
    outlook = (f"cash is expected to dip below your safety minimum in {n_short} of the 13 weeks, and the lowest point is {money(lo)} in {lw}" if n_short else
               f"cash is expected to stay above your safety minimum in every week, and the lowest point is {money(lo)} in {lw}")
    S.append(("The big picture",
              f"You start with {money(opening)} in cash and want to keep at least {money(threshold)} as a safety cushion. Your customers owe you {money(tot)} "
              f"and you owe your suppliers {money(p['outstanding'])}, so on paper you are {'ahead' if net_pos >= 0 else 'behind'} by {money(abs(net_pos))}. "
              f"Looking 13 weeks ahead, {outlook}. The notes below explain each chart, so you can see how we got to this picture."))
    acc_txt = ("not available yet because there is too little history" if ml["acc"] is None else f"about {ml['acc']:.0f}%")
    S.append(("The small number cards at the top",
              f"These cards are your quick health check. Opening cash is what you have today. Receivables is the money customers still owe you, and {od_pct:.0f}% of it is already late. "
              f"Payables is what you owe suppliers. Net position is receivables minus payables, and a negative number means you owe more than you are owed. "
              f"Lowest expected cash is the tightest point in the next 13 weeks, and Shortage chance tells you how likely it is that cash falls below your minimum "
              f"(its highest value is {pk:.0f}%, in week {pk_i + 1}). Forecast accuracy shows how close the forecast was to reality when we tested it on your past weeks: {acc_txt}. "
              f"Macro stress is a simple score for inflation, rupee weakness and bad news, and it is {stress * 100:.0f}% today."))
    S.append(("13-week cash outlook (the purple line)",
              f"The purple line is where we expect your cash to be at the end of each week. The light purple band around it is the likely range: about 8 times out of 10 your cash should land inside it. "
              f"The red dashed line is your minimum cash. When the purple line goes under the red line, you may not have enough money to pay your bills on time. "
              + (f"In your case that happens in {n_short} week(s), so it is worth acting early." if n_short else "In your case the line stays above the red line, which is a good sign.")))
    red_w, yel_w = int((path["Chance"] >= 50).sum()), int(((path["Chance"] >= 20) & (path["Chance"] < 50)).sum())
    S.append(("Chance cash falls below the minimum (the bars)",
              f"Each bar is one week. Green means the risk is low (under 20%), yellow means keep an eye on it (20% to 50%), and red means a shortage is more likely than not (50% or more). "
              f"You have {red_w} red week(s) and {yel_w} yellow week(s). The riskiest week is week {pk_i + 1} at {pk:.0f}%."))
    ag = ageing
    big = (f"Right now the tallest bar is '{ag.loc[ag['Outstanding'].idxmax(), 'Days overdue']}' with {money(ag['Outstanding'].max())}." if ag["Outstanding"].sum() > 0
           else "Nothing is outstanding right now.")
    S.append(("Receivables ageing (how late are unpaid invoices?)",
              f"This chart sorts unpaid invoices by how many days they are past their due date. The first bar is money that is not due yet, which is healthy. "
              f"The bars to the right are older and harder to collect, so the further right the money sits, the more worrying it is. {big}"))
    rk = rb.groupby("Risk")["Outstanding"].sum()
    S.append(("Who owes you, by risk (the donut)",
              f"The donut splits what customers owe you by how reliably they usually pay. Green (low risk) pay on time, yellow (medium) pay a bit late, and red (high) are often very late. "
              f"High-risk retailers owe {pc(float(rk.get('High', 0.0)), tot):.0f}% of your receivables and medium-risk retailers owe {pc(float(rk.get('Medium', 0.0)), tot):.0f}%. "
              f"Collect from the red and yellow customers first."))
    if len(rb):
        t1 = rb.iloc[0]
        S.append(("Top retailers",
                  f"This chart shows the retailers who owe you the most. The purple bar is the total owed and the red bar is the part that is already late. "
                  f"The biggest is {t1['Retailer']} with {money(t1['Outstanding'])} outstanding, of which {money(t1['Overdue'])} is overdue. "
                  f"Your top 3 retailers together owe {pc(rb['Outstanding'].head(3).sum(), tot):.0f}% of everything, so a delay from just one of them can change your cash plan."))
    if len(sb):
        t2 = sb.iloc[0]
        S.append(("Suppliers",
                  f"This is the same picture for the money you owe. The largest balance is with {t2['Supplier']}: {money(t2['Outstanding'])}, of which {money(t2['Overdue'])} is overdue. "
                  f"{pc(p['overdue'], p['outstanding']):.0f}% of everything you owe is already past due. Paying late can hurt supplier trust, so plan these payments together with your collections."))
    neg_w, worst_i = int((path["Net"] < 0).sum()), int(path["Net"].values.argmin())
    S.append(("Weekly net cash flow",
              f"Each bar is money coming in minus money going out for that week. Green means you gain cash, red means you lose cash. "
              f"Cash goes down in {neg_w} of the 13 weeks, and the heaviest week is {wk[worst_i]} with a net change of {money(path['Net'].iloc[worst_i])}."))
    S.append(("Money in and money out (green and red bars on the forecast chart)",
              f"Green bars are the money we expect to receive and red bars are the money we expect to pay out (suppliers, salaries, rent and other costs). "
              f"Over 13 weeks about {money(fc['Total inflows'].sum())} should come in and {money(fc['Total outflows'].sum())} should go out. "
              f"The blue line is what is left in the bank at the end of each week."))
    hit = dd[dd["Shortage?"]]
    S.append(("Day-by-day view (next 4 weeks)",
              "This zooms into the first four weeks and shows the expected cash for each day. It is an estimate, so use it to spot tight days rather than exact amounts. "
              + (f"The first day we expect cash to fall below the minimum is {hit.iloc[0]['Date']:%a %d %b %Y}."
                 if len(hit) else f"We do not expect cash to fall below the minimum in these 4 weeks (the highest risk is {dd['Chance %'].max():.0f}%).")))
    if items:
        wks = ", ".join(str(fc.loc[w, "Week"]).split(" ")[0] for w in items)
        S.append(("Shortage early warning",
                  f"For each risky week ({wks}) we list the supplier bills and customer invoices that fall due in that week. "
                  f"Use these lists to decide whom to chase for payment and which bills you may ask to postpone."))
    else:
        S.append(("Shortage early warning", "No week is below your minimum cash, so there is nothing to act on right now."))
    wsc = scn.loc[scn["Lowest closing cash"].idxmin()]
    S.append(("What-if scenarios",
              f"The Scenarios tab asks 'what if things go worse?', for example customers paying a week late or collections dropping. "
              f"In the harshest case ('{wsc['Scenario']}') your lowest cash would be {money(wsc['Lowest closing cash'])}."))
    S.append(("Pakistan economy and news",
              f"This box shows inflation, the rupee, growth and recent business headlines. Red dots are bad-news headlines, green are good news. "
              f"Right now inflation is {'n/a' if cpi_u is None else f'{cpi_u:.1f}%'} and {mc['neg_share']:.0f}% of the headlines are about pressure. "
              f"These signals do not change the main forecast; they feed the 'Live macro stress' scenario so you can see how a harsher economy could hurt."))
    S.append(("How much can you trust the forecast?",
              (f"We tested the forecast on your own past weeks, and it was {acc_txt} close to what really happened. " if ml["acc"] is not None else
               f"There are only {ml['n_weeks']} weeks of history, which is too little to test the forecast, so treat it as a rough guide. ")
              + "Real life can still differ, so use the forecast to plan, not as a promise. The more history you upload, the better it gets."))
    return S


def show_story():
    for title, text in charts_story():
        st.markdown(f"**{title}**\n\n{text}")


# ---------------------------------------------------------------- DASHBOARD
RISKCOL = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#16a34a", "n/a (cash only)": "#64748b"}


def style(fig, h=340, title=None):
    fig.update_layout(height=h, margin=dict(t=46 if title else 12, l=12, r=12, b=10),
                      title=dict(text=title, font=dict(size=14, color="#0b1220")) if title else None,
                      legend=dict(orientation="h", y=-0.18))
    return fig


with tab_dash:
    components.html(dash_html(ctx), height=1240, scrolling=True)
    with st.expander("How to read this dashboard (in simple words)", expanded=True):
        show_story()
    with st.expander("AI summary for the owner (Groq)"):
        if st.button("Generate AI insights"):
            key = get_api_key()
            if not key:
                st.warning("Add your Groq API key in the sidebar (or in Streamlit secrets) first.")
            else:
                with st.spinner("Writing summary..."):
                    st.session_state["insights"] = ask_groq(
                        SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx),
                        [{"role": "user", "content": "Write a short summary for the business owner using percentages: (1) cash position, (2) shortage chance and why, "
                                                     "(3) retailers to follow up, (4) supplier payments to watch, (5) macro risks from the news and inflation. Max 180 words."}], key)
        if st.session_state["insights"]:
            st.markdown(st.session_state["insights"])

# ---------------------------------------------------------------- RECEIVABLES
with tab_rec:
    r = m["rec"]
    st.subheader("Receivables")
    c = st.columns(4)
    c[0].metric("Total outstanding", money(r["outstanding"]))
    c[1].metric("Current (not yet due)", money(r["current"]))
    c[2].metric("Overdue", money(r["overdue"]))
    c[3].metric("Invoices with partial payment", int(((m["inv"]["paid"] > 0) & m["inv"]["is_open"]).sum()))
    callout("info", "Reconciliation check",
            f"Invoiced <b>{money(r['total'])}</b> &minus; Received <b>{money(r['paid'])}</b> + Overpayments <b>{money(r['overpaid'])}</b> "
            f"= Outstanding <b>{money(r['total'] - r['paid'] + r['overpaid'])}</b> (system total: <b>{money(r['outstanding'])}</b>). "
            f"Partial payments reduce the invoice balance; unmatched payments are excluded.")
    st.markdown("**Invoice ageing (days past due date)**")
    left, right = st.columns([1, 2])
    with left:
        show(ageing, money=["Outstanding"])
    with right:
        fig = go.Figure(go.Bar(x=ageing["Days overdue"], y=ageing["Outstanding"], marker_color="#1f3b73"))
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, key="rec_ageing_chart")
    st.markdown("**Retailer-wise balances**")
    show(m["ret_bal"], money=["Invoiced", "Paid", "Outstanding", "Overdue"])

    # new retailers (no history): flag + exposure alert
    new_r = m["beh"].loc[m["beh"]["History basis"].str.startswith("New"), "Retailer"].tolist()
    if new_r:
        rb = m["ret_bal"]
        est = rb.loc[~rb["Retailer"].isin(new_r), "Outstanding"]
        lim = float(st.session_state["new_limit"]) or (float(est.median()) if len(est) else 0.0)
        hot = rb[rb["Retailer"].isin(new_r) & (rb["Outstanding"] > lim)]
        if len(hot):
            names = "; ".join(f"{htmllib.escape(x.Retailer)} ({money(x.Outstanding)})" for x in hot.itertuples())
            callout("danger", "New retailer exposure alert",
                    f"{len(hot)} new retailer(s) without payment history owe more than the limit of <b>{money(lim)}</b>: {names}. "
                    f"Their collection date is only an estimate (portfolio 75th-percentile delay). Consider limiting further credit until they have paid {MIN_HISTORY} invoices.")
        else:
            callout("info", "New retailers - estimate only",
                    f"{len(new_r)} retailer(s) have fewer than {MIN_HISTORY} settled invoices and use the conservative portfolio delay: "
                    f"{', '.join(htmllib.escape(x) for x in new_r)}. None is above the exposure limit of <b>{money(lim)}</b>.")

    st.subheader("Retailer payment behaviour")
    with st.expander("How collection risk is decided (rules)", expanded=True):
        st.markdown(
            f"- **High**: average delay >= {HIGH_DELAY} days, OR late-payment rate >= {HIGH_LATE:.0%}.\n"
            f"- **Medium**: average delay >= {MED_DELAY} days, OR late-payment rate >= {MED_LATE:.0%}, OR the recent trend is *Worsening*.\n"
            f"- **Low**: everything else.\n"
            f"- **Limited history** (fewer than {MIN_HISTORY} settled credit invoices): *Medium* by default, *High* if an invoice is more than 30 days overdue. "
            f"The conservative portfolio 75th-percentile delay ({m['port_p75']:.0f} days) is used instead and the retailer is flagged 'New - estimate only'. "
            f"After {MIN_HISTORY} settled invoices the retailer switches to its own history automatically.\n"
            f"- Delay = payment date - due date. Late-payment rate counts settled late invoices plus open overdue invoices. "
            f"Trend compares the last 3 settled invoices with earlier ones (change of {TREND_DAYS}+ days). Cash sales are excluded.")
    show(m["beh"].drop(columns=["_exp_delay", "_p25", "_p75"]), pct=["Late-payment rate"], dec1=["Avg days to pay", "Median days to pay", "Avg delay (days)"])
    st.markdown("**Open invoices with expected collection date**")
    show(inv_view(m["open_inv"].sort_values("expected_date")), money=["Invoice amount", "Paid so far", "Balance"])

# ---------------------------------------------------------------- PAYABLES
with tab_pay:
    p = m["pay"]
    st.subheader("Payables")
    st.caption("This tool only shows what is due. It never makes payments.")
    c = st.columns(3)
    c[0].metric("Total outstanding", money(p["outstanding"]))
    c[1].metric("Overdue bills", money(p["overdue"]))
    c[2].metric("Not yet due", money(p["current"]))
    st.markdown("**Supplier-wise balances**")
    show(m["sup_bal"], money=["Billed", "Paid", "Outstanding", "Overdue"])
    st.markdown("**Overdue bills**")
    od = m["open_bills"][m["open_bills"]["days_overdue"] > 0].sort_values("days_overdue", ascending=False)
    show(bill_view(od), money=["Bill amount", "Paid so far", "Balance"])
    st.markdown("**Upcoming due dates**")
    up = m["open_bills"][m["open_bills"]["days_overdue"] == 0].sort_values("due_date")
    show(bill_view(up), money=["Bill amount", "Paid so far", "Balance"])
    st.markdown("**Weekly expected cash going out (suppliers + expenses, from the ML forecast)**")
    wk = fc[["Week", "Total outflows"]].rename(columns={"Total outflows": "Total"}).copy()
    show(wk, money=["Total"])
    fig = go.Figure(go.Bar(x=wk["Week"], y=wk["Total"], marker_color="#d9534f"))
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, key="pay_weekly_chart")

# ---------------------------------------------------------------- FORECAST
with tab_fc:
    st.subheader("13-week cash-flow forecast")
    st.caption("AI-powered forecast. The shaded band shows where cash will most likely land (about 8 times out of 10).")
    callout("info" if not n_short else "warn", "In simple words", plain_summary())
    if st.button("Explain in even simpler words (AI)", key="fc_explain_btn"):
        _k = get_api_key()
        if not _k:
            st.warning("Add your Groq API key in the sidebar (or in Streamlit secrets) first.")
        else:
            with st.spinner("Writing..."):
                st.session_state["fc_explain"] = ask_groq(
                    SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx),
                    [{"role": "user", "content": "Explain the 13-week cash forecast to a shop owner in very simple words: when cash is lowest, "
                                                 "how likely a shortage is, how reliable the forecast is, and what to do. Max 120 words."}], _k)
    if st.session_state.get("fc_explain"):
        st.markdown(st.session_state["fc_explain"])
    with st.expander("Your dashboard explained, chart by chart (simple words)", expanded=False):
        show_story()
    callout("warn", "Forecast notice", DISCLAIMER)
    money_cols = [c for c in fc.columns if c not in ("Week", "Week start", "Week end", "Shortage?", "Chance below minimum %")]
    show(fc, money=money_cols, dec1=["Chance below minimum %"])
    ok = bool(np.allclose(fc["Opening cash"] + fc["Total inflows"] - fc["Total outflows"], fc["Closing cash"]))
    st.caption("Check: opening cash + inflows - outflows = closing cash for every week: " + ("passed." if ok else "FAILED."))
    st.plotly_chart(forecast_chart(fc, threshold, path=ml["path"]), key="fc_forecast_chart")

    st.subheader(f"Next {DAILY_DAYS // 7} weeks: day by day (estimate)")
    hit = dd[dd["Shortage?"]]
    if len(hit):
        h0 = hit.iloc[0]
        callout("danger", "First projected shortage day",
                f"Cash is expected to fall below the minimum on <b>{h0['Date']:%a %d %b %Y}</b>: projected <b>{money(h0['Closing cash'])}</b> "
                f"({money(threshold - h0['Closing cash'])} below the threshold). Chance of a shortage that day: <b>{h0['Chance %']:.0f}%</b>.")
    else:
        pk = dd.loc[dd["Chance %"].idxmax()]
        callout("ok", "No shortage day expected in the next 4 weeks",
                f"Highest chance of falling below the minimum: <b>{pk['Chance %']:.0f}%</b> on {pk['Date']:%a %d %b %Y}.")
    st.plotly_chart(daily_chart(dd, threshold), key="fc_daily_chart")
    st.caption(DAILY_NOTE)
    show(dd.drop(columns=["Shortage?"]), money=["Opening cash", "Inflows", "Outflows", "Closing cash", "P10", "P90"], dec1=["Chance %"])

    if st.session_state.get("eng_view"):
        st.subheader("AI engineer view: models and back-test")
        st.markdown("Several ML models (ridge, Bayesian ridge, gradient boosting, random forest, extra trees, distributed-lag) are trained on past weeks, "
                    "tested as if standing at earlier dates, and combined into one stacked ensemble (smaller past error = bigger weight). "
                    f"With fewer than 14 weeks of history the models automatically use fewer lags. History used: {ml['n_weeks']} weeks; ML needs at least {MIN_ML_WEEKS}.")
        kk = st.columns(4)
        kk[0].metric("Forecast engine", ml["best"])
        kk[1].metric("Combined accuracy", "n/a" if ml["acc"] is None else f"{ml['acc']:.0f}%")
        kk[2].metric("Average of single models", "n/a" if ml["avg_acc"] is None else f"{ml['avg_acc']:.0f}%")
        kk[3].metric("Risk range basis", "Assumed 15% (too little history)" if ml["assumed"] else "Measured from past errors")
        st.markdown("**Models compared**")
        show(ml["tbl"], dec1=["Accuracy %", "Inflow error %", "Outflow error %"])
        if ml["weights"]:
            st.markdown("**Ensemble weights**")
            show(pd.DataFrame([(k_, 100 * v_) for k_, v_ in ml["weights"].items()], columns=["Model", "Weight %"]), dec1=["Weight %"])
        st.markdown("**Chance of cash closing below the minimum, week by week**")
        show(ml["path"].rename(columns={"Chance": "Chance below minimum %"}), money=["Net", "Closing", "P10", "P90"], dec1=["Chance below minimum %"])
        if len(ml["detail"]):
            st.markdown("**Raw back-test (forecast vs what really happened)**")
            d = ml["detail"].rename(columns={"pred_in": "Forecast inflow", "act_in": "Actual inflow", "pred_out": "Forecast outflow", "act_out": "Actual outflow"})
            show(d, money=["Forecast inflow", "Actual inflow", "Forecast outflow", "Actual outflow"])

    st.subheader("Shortage early warning")
    if items:
        shortage_panel()
    else:
        st.success("No shortage weeks under the base case.")
    with st.expander("Assumptions used in this forecast", expanded=True):
        for a in assumptions:
            st.markdown(f"- {a}")

# ---------------------------------------------------------------- SCENARIOS
with tab_scn:
    st.subheader("What-if scenarios")
    callout("warn", "Forecast notice", "Each scenario changes only the stated item; everything else stays as in the base case. " + DISCLAIMER)
    show(scn, money=["Lowest closing cash", "Closing cash W13", "Largest shortfall"])
    fig = go.Figure()
    for name, f in curves.items():
        fig.add_trace(go.Scatter(x=f["Week"], y=f["Closing cash"], mode="lines+markers", name=name))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=threshold, y1=threshold,
                  line=dict(color="#b45309", dash="dash"))
    fig.update_layout(title="Closing cash by scenario", height=440, legend=dict(orientation="h", y=-0.35))
    st.plotly_chart(fig, key="scn_curves_chart")

# ---------------------------------------------------------------- MACRO & NEWS
with tab_mac:
    st.subheader("Pakistan economy and news signals")
    k = st.columns(5)
    k[0].metric("Inflation (CPI)", "n/a" if cpi_u is None else f"{cpi_u:.1f}%", mc["cpi_yr"] or None, delta_color="off")
    k[1].metric("GDP growth", "n/a" if mc["gdp"] is None else f"{mc['gdp']:.1f}%", mc["gdp_yr"] or None, delta_color="off")
    k[2].metric("PKR vs last year", "n/a" if mc["dep"] is None else f"{mc['dep']:.1f}%")
    k[3].metric("USD / PKR", "n/a" if mc["usd"] is None else f"{mc['usd']:,.1f}")
    k[4].metric("News pressure", f"{mc['neg_share']:.0f}%")
    callout("warn", "Live macro stress scenario", f"Stress score <b>{stress * 100:.0f}%</b> (40% inflation, 30% PKR weakness, 30% news). It is added to the Scenarios tab as: "
            f"retailers pay <b>{int(round(7 * stress))} days</b> later, collections <b>{10 * stress:.0f}%</b> lower, supplier and expense costs <b>{infl * 100:.1f}%</b> higher "
            f"(inflation spread over 13 weeks). This is a transparent rule of thumb, not an official forecast.")
    st.number_input("Override inflation % with the latest PBS monthly CPI (0 = use World Bank)", min_value=0.0, step=0.5, key="cpi_override")
    if mc["news"]:
        show(pd.DataFrame(mc["news"])[["Source", "Headline", "Signal"]].rename(columns={"Signal": "Risk signal"}))
    for note in mc["notes"]:
        st.caption(note)
    st.caption("Sources: World Bank open data (inflation, GDP, exchange rate), open.er-api.com (USD/PKR), RSS headlines from Dawn, Business Recorder and Express Tribune. "
               "PBS weekly price index and SBP policy rate have no free live feed, so check pbs.gov.pk and sbp.org.pk and use the override above.")

# ---------------------------------------------------------------- AI ASSISTANT
with tab_ai:
    st.subheader("Ask about your cash flow")
    st.caption("The assistant only sees the calculated results (never raw transactions) and cannot execute payments. "
               "Try: 'Why is cash low in week 5?', 'Which retailers pay late?', 'Which supplier bills are due soon?', 'What if collections drop 20%?'")
    key = get_api_key()
    if not key:
        st.info("Add your Groq API key in the sidebar (or in Streamlit secrets) to use the assistant.")
    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    q = st.chat_input("Ask a question about your cash position, retailers, suppliers or scenarios")
    if q and key:
        st.session_state["chat"].append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ans = ask_groq(SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx), st.session_state["chat"][-6:], key)
            st.write(ans)
        st.session_state["chat"].append({"role": "assistant", "content": ans})

# ---------------------------------------------------------------- REPORT
with tab_rep:
    st.subheader("Excel report")
    st.write("Sheets: Summary, Forecast, Daily 4 weeks, Shortage Alerts, Receivables, Retailer Balances, Payment Behaviour, "
             "Payables, Supplier Balances, Scenarios, Assumptions, Backtest, Cash chance by week, Macro news.")
    if st.session_state["synthetic"]:
        st.warning("The report will be based on SYNTHETIC data. Do not present it as real performance.")
    st.download_button("Download Excel report", data=report_bytes,
                       file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
