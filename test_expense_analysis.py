"""Automated normal and boundary-case tests. Run: python -m unittest -v"""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from expense_analysis import (clean_expenses, summary_statistics, top_expenses,
                              category_totals, payment_method_totals, monthly_totals,
                              daily_totals, create_analysis, main)

COLUMNS = ["expense_id", "date", "category", "amount", "payment_method", "description"]

def sample_data():
    return clean_expenses(pd.DataFrame([
        ["A1", "2026-01-01", "Food", 100, "UPI", "one"],
        ["A2", "2026-01-01", "Travel", 300, "Cash", "two"],
        ["A3", "2026-02-10", "Food", 50, "UPI", "three"],
        ["A4", "2026-02-11", "Bills", 550, "Card", "four"],
    ], columns=COLUMNS))

class TestExpenseCleaning(unittest.TestCase):
    def test_normal_cleaning_and_duplicate_id(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", 100, "UPI", "one"],
            ["A1", "2026-01-02", "Food", 200, "Cash", "duplicate ID"],
            ["A2", "2026-01-03", "Travel", 50, "Cash", "two"],
        ], columns=["expense_id","date","category","amount","payment_method","description"])
        result = clean_expenses(data)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.loc[result.expense_id == "A1", "amount"].iloc[0], 100)

    def test_missing_values_are_filled(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", 100, "UPI", "one"],
            ["A2", None, None, None, None, None],
        ], columns=["expense_id","date","category","amount","payment_method","description"])
        result = clean_expenses(data)
        self.assertFalse(result.isna().any().any())
        self.assertEqual(result.loc[1, "category"], "Unknown")

    def test_boundary_zero_amount_is_valid(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", 0, "Cash", "zero is allowed"],
        ], columns=["expense_id","date","category","amount","payment_method","description"])
        result = clean_expenses(data)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "amount"], 0)

    def test_negative_amount_is_removed(self):
        data = pd.DataFrame([
            ["A1", "2026-01-01", "Food", -1, "Cash", "invalid"],
            ["A2", "2026-01-02", "Food", 10, "Cash", "valid"],
        ], columns=["expense_id","date","category","amount","payment_method","description"])
        result = clean_expenses(data)
        self.assertEqual(result["expense_id"].tolist(), ["A2"])

    def test_missing_required_column_raises_error(self):
        with self.assertRaises(ValueError):
            clean_expenses(pd.DataFrame({"expense_id": ["A1"]}))


class TestAnalysis(unittest.TestCase):
    def test_summary_statistics(self):
        stats = summary_statistics(sample_data())
        self.assertEqual(stats["count"], 4)
        self.assertEqual(stats["total"], 1000)
        self.assertEqual(stats["mean"], 250)
        self.assertEqual(stats["median"], 200)
        self.assertEqual(stats["min"], 50)
        self.assertEqual(stats["max"], 550)

    def test_summary_statistics_empty(self):
        empty = pd.DataFrame(columns=COLUMNS)
        self.assertEqual(summary_statistics(empty)["count"], 0)

    def test_top_expenses_order_and_limit(self):
        top = top_expenses(sample_data(), 2)
        self.assertEqual(top["expense_id"].tolist(), ["A4", "A2"])

    def test_category_totals_and_share(self):
        totals = category_totals(sample_data())
        food = totals[totals.category == "Food"].iloc[0]
        self.assertEqual(food["amount"], 150)
        self.assertAlmostEqual(totals["share_pct"].sum(), 100, places=1)

    def test_payment_method_totals(self):
        pay = payment_method_totals(sample_data()).set_index("payment_method")
        self.assertEqual(pay.loc["UPI", "amount"], 150)
        self.assertEqual(pay.loc["UPI", "transactions"], 2)

    def test_monthly_totals(self):
        monthly = monthly_totals(sample_data())
        self.assertEqual(monthly["month"].tolist(), ["2026-01", "2026-02"])
        self.assertEqual(monthly["amount"].tolist(), [400, 600])

    def test_daily_cumulative(self):
        daily = daily_totals(sample_data())
        self.assertEqual(daily["cumulative"].iloc[-1], 1000)

    def test_create_analysis_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            create_analysis(sample_data(), Path(tmp))
            for name in ["category_totals.csv", "payment_method_totals.csv", "monthly_totals.csv",
                         "top_expenses.csv", "summary_statistics.csv", "category_expenses.png",
                         "payment_methods.png", "spending_trend.png"]:
                self.assertTrue((Path(tmp) / name).exists(), name)

    def test_main_with_cli_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.csv"
            pd.DataFrame([["A1", "2026-01-01", "Food", 10, "UPI", "x"]],
                         columns=COLUMNS).to_csv(src, index=False)
            out = Path(tmp) / "out"
            main(["--input", str(src), "--output", str(out), "--top", "1"])
            self.assertTrue((out / "clean.csv").exists())

    def test_main_missing_input_raises(self):
        with self.assertRaises(FileNotFoundError):
            main(["--input", "does_not_exist.csv"])

if __name__ == "__main__":
    unittest.main()
