"""
Expense Data Cleaning & Exploratory Analysis
Run: python expense_analysis.py [--input FILE] [--output DIR] [--top N]
Dependencies: pandas, numpy, matplotlib
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # render charts to files without needing a display
import matplotlib.pyplot as plt

DATA_FILE = Path(__file__).with_name("expenses.csv")
OUTPUT_DIR = Path(__file__).parent


def clean_expenses(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy; original input DataFrame is not modified."""
    required = {"expense_id", "date", "category", "amount", "payment_method", "description"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    cleaned = data.copy()
    cleaned = cleaned.drop_duplicates()  # remove fully repeated records
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    # Invalid negative expenses are excluded; zero is a valid boundary value.
    cleaned = cleaned[cleaned["amount"].isna() | (cleaned["amount"] >= 0)].copy()

    # Keep the first occurrence of each ID to resolve repeated identifiers.
    cleaned = cleaned.drop_duplicates(subset="expense_id", keep="first")

    if cleaned["amount"].notna().any():
        cleaned["amount"] = cleaned["amount"].fillna(cleaned["amount"].median())
    else:
        cleaned["amount"] = cleaned["amount"].fillna(0)

    cleaned["category"] = cleaned["category"].fillna("Unknown").astype(str).str.strip()
    cleaned.loc[cleaned["category"].eq(""), "category"] = "Unknown"
    cleaned["payment_method"] = cleaned["payment_method"].fillna("Unknown")
    cleaned["description"] = cleaned["description"].fillna("No description")

    if cleaned["date"].notna().any():
        most_common_date = cleaned["date"].mode().iloc[0]
        cleaned["date"] = cleaned["date"].fillna(most_common_date)
    else:
        cleaned["date"] = cleaned["date"].fillna(pd.Timestamp("2000-01-01"))

    cleaned["amount"] = cleaned["amount"].astype(float)
    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")
    return cleaned.reset_index(drop=True)


def summary_statistics(cleaned: pd.DataFrame) -> dict:
    """Basic descriptive statistics of the expense amounts."""
    amounts = cleaned["amount"].to_numpy(dtype=float)
    if amounts.size == 0:
        return {"count": 0, "total": 0.0, "mean": 0.0, "median": 0.0,
                "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": int(amounts.size),
        "total": round(float(np.sum(amounts)), 2),
        "mean": round(float(np.mean(amounts)), 2),
        "median": round(float(np.median(amounts)), 2),
        "min": round(float(np.min(amounts)), 2),
        "max": round(float(np.max(amounts)), 2),
        "std": round(float(np.std(amounts, ddof=0)), 2),
    }


def top_expenses(cleaned: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The n largest expenses, biggest first."""
    return (cleaned.sort_values("amount", ascending=False)
            .head(n)[["expense_id", "date", "category", "amount", "description"]]
            .reset_index(drop=True))


def category_totals(cleaned: pd.DataFrame) -> pd.DataFrame:
    totals = (cleaned.groupby("category", as_index=False)["amount"]
              .sum().sort_values("amount", ascending=False))
    total = totals["amount"].sum()
    totals["share_pct"] = (totals["amount"] / total * 100).round(2) if total else 0.0
    return totals.reset_index(drop=True)


def payment_method_totals(cleaned: pd.DataFrame) -> pd.DataFrame:
    return (cleaned.groupby("payment_method", as_index=False)
            .agg(amount=("amount", "sum"), transactions=("expense_id", "count"))
            .sort_values("amount", ascending=False)
            .reset_index(drop=True))


def monthly_totals(cleaned: pd.DataFrame) -> pd.DataFrame:
    months = pd.to_datetime(cleaned["date"]).dt.to_period("M").astype(str)
    return (cleaned.assign(month=months)
            .groupby("month", as_index=False)
            .agg(amount=("amount", "sum"), transactions=("expense_id", "count"))
            .sort_values("month")
            .reset_index(drop=True))


def daily_totals(cleaned: pd.DataFrame) -> pd.DataFrame:
    daily = (cleaned.groupby("date", as_index=False)["amount"].sum()
             .sort_values("date").reset_index(drop=True))
    daily["cumulative"] = daily["amount"].cumsum()
    return daily


def _bar_chart(totals: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(9, 5))
    bars = plt.bar(totals["category"], totals["amount"], color="#4C72B0")
    plt.bar_label(bars, fmt="₹%.0f", fontsize=8)
    plt.title("Total Expenses by Category")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Amount (₹)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _pie_chart(payments: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(6, 6))
    plt.pie(payments["amount"], labels=payments["payment_method"],
            autopct="%1.1f%%", startangle=90)
    plt.title("Share of Spending by Payment Method")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _trend_chart(daily: pd.DataFrame, path: Path) -> None:
    dates = pd.to_datetime(daily["date"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(dates, daily["amount"], color="#4C72B0", alpha=0.6, label="Daily spend")
    ax.plot(dates, daily["cumulative"], color="#DD8452", marker="o", label="Cumulative spend")
    ax.set_title("Spending Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Amount (₹)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def create_analysis(cleaned: pd.DataFrame, output_dir: Path = OUTPUT_DIR, top_n: int = 5) -> dict:
    """Write every report CSV and chart into output_dir; return the tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "category": category_totals(cleaned),
        "payment": payment_method_totals(cleaned),
        "monthly": monthly_totals(cleaned),
        "daily": daily_totals(cleaned),
        "top": top_expenses(cleaned, top_n),
        "stats": summary_statistics(cleaned),
    }

    results["category"].to_csv(output_dir / "category_totals.csv", index=False)
    results["payment"].to_csv(output_dir / "payment_method_totals.csv", index=False)
    results["monthly"].to_csv(output_dir / "monthly_totals.csv", index=False)
    results["top"].to_csv(output_dir / "top_expenses.csv", index=False)
    pd.DataFrame([results["stats"]]).to_csv(output_dir / "summary_statistics.csv", index=False)

    _bar_chart(results["category"], output_dir / "category_expenses.png")
    _pie_chart(results["payment"], output_dir / "payment_methods.png")
    _trend_chart(results["daily"], output_dir / "spending_trend.png")
    return results


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and analyse an expense CSV file.")
    parser.add_argument("--input", type=Path, default=DATA_FILE,
                        help="path to the raw expense CSV (default: expenses.csv)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR,
                        help="folder for the cleaned data, reports and charts (default: project folder)")
    parser.add_argument("--top", type=int, default=5,
                        help="how many of the largest expenses to list (default: 5)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(f"Dataset not found: {args.input}")
    if args.top < 1:
        raise ValueError("--top must be at least 1")

    original = pd.read_csv(args.input)
    cleaned = clean_expenses(original)
    args.output.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output / "clean.csv", index=False)
    results = create_analysis(cleaned, args.output, args.top)

    print("Original records:", len(original))
    print("Cleaned records:", len(cleaned))
    print("\nSummary statistics (₹):")
    for key, value in results["stats"].items():
        print(f"  {key:<7} {value}")
    print("\nCategory-wise totals:")
    print(results["category"].to_string(index=False))
    print("\nPayment-method totals:")
    print(results["payment"].to_string(index=False))
    print("\nMonthly totals:")
    print(results["monthly"].to_string(index=False))
    print(f"\nTop {args.top} expenses:")
    print(results["top"].to_string(index=False))
    print(f"\nOutputs written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
