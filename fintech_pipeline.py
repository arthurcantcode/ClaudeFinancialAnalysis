#!/usr/bin/env python3
"""
Fintech Revenue & Sales Pipeline Analysis
==========================================
Senior Financial Analyst | Operational Data Pipeline
Merges Invoices, OrderLeads, and SalesTeam datasets,
performs data quality checks, and runs trend/variance analysis.

Usage:
    python fintech_pipeline.py

Dependencies:
    pip install pandas numpy
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# 1. LOAD RAW DATA
# ─────────────────────────────────────────────

def load_data(invoices_path: str, leads_path: str, sales_path: str):
    """Load and return raw CSVs as DataFrames."""
    invoices    = pd.read_csv(invoices_path)
    order_leads = pd.read_csv(leads_path)
    sales_team  = pd.read_csv(sales_path)
    return invoices, order_leads, sales_team


# ─────────────────────────────────────────────
# 2. DATA QUALITY CHECKS
# ─────────────────────────────────────────────

def quality_report(invoices, order_leads, sales_team):
    """Print a concise data-integrity report for all three tables."""
    tables = {"Invoices": invoices, "OrderLeads": order_leads, "SalesTeam": sales_team}
    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    for name, df in tables.items():
        print(f"\n[{name}]")
        print(f"  Rows:           {len(df):,}")
        print(f"  Missing values: {df.isnull().sum().sum()}")
        # Duplicate ID check on first column (assumed primary key)
        pk = df.columns[0]
        print(f"  Duplicate '{pk}': {df[pk].duplicated().sum()}")
        for col in df.select_dtypes(include="object").columns:
            trailing = (df[col].str.strip() != df[col]).sum()
            if trailing > 0:
                print(f"  Trailing spaces in '{col}': {trailing}")


# ─────────────────────────────────────────────
# 3. CLEAN DATA
# ─────────────────────────────────────────────

def clean_data(invoices, order_leads, sales_team):
    """Strip whitespace and parse date columns."""
    for df in [invoices, order_leads, sales_team]:
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()

    order_leads["Date"] = pd.to_datetime(order_leads["Date"], dayfirst=True, errors="coerce")
    invoices["Date"]    = pd.to_datetime(invoices["Date"],    dayfirst=True, errors="coerce")
    invoices["Date of Meal"] = (
        pd.to_datetime(invoices["Date of Meal"], utc=True, errors="coerce")
        .dt.tz_localize(None)
    )

    return invoices, order_leads, sales_team


# ─────────────────────────────────────────────
# 4. RELATIONAL MERGE  (the three-table join)
# ─────────────────────────────────────────────
#
#   OrderLeads  ──(Order Id)──►  Invoices
#       │
#   (Company Id)
#       │
#       ▼
#   SalesTeam
#
# ─────────────────────────────────────────────

def build_master(invoices, order_leads, sales_team):
    """
    Merge the three tables into a single analytical dataset.

    Join logic
    ----------
    1. OrderLeads LEFT JOIN Invoices  on 'Order Id'
       → Keeps all 100,000 leads; ~50,000 have a matching invoice.
    2. Result LEFT JOIN SalesTeam (deduped) on 'Company Id'
       → Attaches the assigned Sales Rep to every lead.

    Returns
    -------
    pd.DataFrame  – 100,000 rows, fully enriched master dataset.
    """
    # Join 1 – leads → invoices
    master = order_leads.merge(
        invoices,
        on="Order Id",
        how="left",
        suffixes=("_lead", "_invoice")
    )

    # Resolve Company Id after merge
    master["Company Id"] = (
        master["Company Id_lead"].combine_first(master["Company Id_invoice"])
    )
    master.drop(columns=["Company Id_lead", "Company Id_invoice"], inplace=True)

    # Join 2 – master → sales rep (one rep per company)
    sales_dedup = sales_team.drop_duplicates(subset="Company Id")
    master = master.merge(
        sales_dedup[["Company Id", "Sales Rep", "Sales Rep Id"]],
        on="Company Id",
        how="left"
    )

    # Derived time columns
    master["Year"]      = master["Date_lead"].dt.year
    master["YearMonth"] = master["Date_lead"].dt.to_period("M").astype(str)

    return master


# ─────────────────────────────────────────────
# 5. TREND & VARIANCE ANALYSIS
# ─────────────────────────────────────────────

def analyse_revenue_by_year(master):
    """Annual revenue, conversion rate, and YoY growth."""
    agg = master.groupby("Year").agg(
        Total_Order_Value=("Order Value", "sum"),
        Total_Conversions=("Converted", "sum"),
        Total_Orders=("Order Id", "count"),
        Total_Meal_Cost=("Meal Price", "sum")
    ).reset_index()

    agg["Conversion_Rate_%"] = (agg["Total_Conversions"] / agg["Total_Orders"] * 100).round(2)
    agg["YoY_Growth_%"]      = agg["Total_Order_Value"].pct_change().mul(100).round(2)
    agg["Meal_Cost_Ratio_%"] = (agg["Total_Meal_Cost"] / agg["Total_Order_Value"] * 100).round(2)
    return agg


def analyse_sales_rep_performance(master):
    """Conversion rate and revenue contribution per sales rep."""
    def converted_value(group):
        return group.loc[master.loc[group.index, "Converted"] == 1, "Order Value"].sum()

    agg = master.groupby("Sales Rep").agg(
        Orders=("Order Id", "count"),
        Conversions=("Converted", "sum"),
        Total_Value=("Order Value", "sum"),
        Converted_Value=("Order Value", converted_value)
    ).reset_index()

    agg["Conv_Rate_%"] = (agg["Conversions"] / agg["Orders"] * 100).round(2)
    return agg.sort_values("Converted_Value", ascending=False)


def analyse_meal_types(master):
    """Business entertainment spend by meal category."""
    invoiced = master[master["Meal Price"].notna()]
    return invoiced.groupby("Type of Meal").agg(
        Count=("Meal Id", "count"),
        Avg_Meal_Price=("Meal Price", "mean"),
        Total_Meal_Cost=("Meal Price", "sum"),
        Avg_Order_Value=("Order Value", "mean")
    ).reset_index().round(2)


def analyse_top_companies(master, top_n: int = 10):
    """Rank companies by total order value."""
    return (
        master.groupby("Company Name")
        .agg(
            Total_Orders=("Order Id", "count"),
            Total_Value=("Order Value", "sum"),
            Conversions=("Converted", "sum")
        )
        .reset_index()
        .sort_values("Total_Value", ascending=False)
        .head(top_n)
    )


def check_settlement_delays(master):
    """Flag any invoice settlement anomalies."""
    has_inv = master[master["Date_invoice"].notna() & master["Date_lead"].notna()].copy()
    has_inv["Settlement_Days"] = (has_inv["Date_invoice"] - has_inv["Date_lead"]).dt.days
    return {
        "mean_days":    has_inv["Settlement_Days"].mean(),
        "median_days":  has_inv["Settlement_Days"].median(),
        "std_days":     has_inv["Settlement_Days"].std(),
        "negative":     (has_inv["Settlement_Days"] < 0).sum(),
        "over_7_days":  (has_inv["Settlement_Days"] > 7).sum(),
        "over_30_days": (has_inv["Settlement_Days"] > 30).sum(),
    }


# ─────────────────────────────────────────────
# 6. MAIN PIPELINE RUNNER
# ─────────────────────────────────────────────

def main():
    # --- Load ---
    invoices, order_leads, sales_team = load_data(
        invoices_path="Invoices.csv",
        leads_path="OrderLeads.csv",
        sales_path="SalesTeam.csv"
    )

    # --- Quality gate ---
    quality_report(invoices, order_leads, sales_team)

    # --- Clean ---
    invoices, order_leads, sales_team = clean_data(invoices, order_leads, sales_team)

    # --- Build master ---
    master = build_master(invoices, order_leads, sales_team)
    print(f"\nMaster dataset: {master.shape[0]:,} rows × {master.shape[1]} columns")

    # --- Analyse ---
    rev_year   = analyse_revenue_by_year(master)
    rep_perf   = analyse_sales_rep_performance(master)
    meal_stats = analyse_meal_types(master)
    top_cos    = analyse_top_companies(master)
    settlement = check_settlement_delays(master)

    print("\n=== Revenue by Year ===")
    print(rev_year.to_string(index=False))

    print("\n=== Top 10 Sales Reps (by Converted Value) ===")
    print(rep_perf.head(10).to_string(index=False))

    print("\n=== Meal Type Analysis ===")
    print(meal_stats.to_string(index=False))

    print("\n=== Top 10 Companies by Total Order Value ===")
    print(top_cos.to_string(index=False))

    print("\n=== Invoice Settlement Delays ===")
    for k, v in settlement.items():
        print(f"  {k}: {v}")

    # --- Export ---
    master.to_csv("master_dataset.csv", index=False)
    rev_year.to_csv("revenue_by_year.csv", index=False)
    rep_perf.to_csv("sales_rep_performance.csv", index=False)
    meal_stats.to_csv("meal_type_analysis.csv", index=False)
    top_cos.to_csv("top_companies.csv", index=False)
    print("\nExports written to disk.")


if __name__ == "__main__":
    main()
