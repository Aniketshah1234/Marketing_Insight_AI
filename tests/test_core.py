"""Core behavior checks that do not require network access."""
from __future__ import annotations

import unittest

import pandas as pd

from utils.analytics import dataset_context, kpis, promotion_summary
from utils.loader import demo_data, normalize_data
from utils.report_generator import build_executive_report, report_to_pdf
from utils.segmentation import segment_customers


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = demo_data(160, seed=7)

    def test_demo_schema_and_kpis(self) -> None:
        self.assertEqual(len(self.data), 160)
        self.assertTrue({"customer_id", "purchase_amount", "age_group"}.issubset(self.data.columns))
        stats = kpis(self.data)
        self.assertGreater(stats["total_revenue"], 0)
        self.assertEqual(stats["total_customers"], 160)

    def test_common_schema_normalization(self) -> None:
        source = pd.DataFrame({
            "Customer ID": [1], "Age": [30], "Gender": ["Female"],
            "Category": ["Clothing"], "Purchase Amount (USD)": [55],
        })
        result = normalize_data(source)
        self.assertEqual(result.loc[0, "purchase_amount"], 55)
        self.assertEqual(result.loc[0, "season"], "Unknown")

    def test_missing_required_columns_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalize_data(pd.DataFrame({"Age": [30]}))

    def test_segmentation_and_recommendations(self) -> None:
        result = segment_customers(self.data, clusters=5)
        self.assertEqual(result.customers["cluster"].nunique(), 5)
        self.assertEqual(result.customers["segment"].nunique(), 5)
        self.assertFalse(promotion_summary(self.data)["eligible"].empty)

    def test_context_and_pdf(self) -> None:
        context = dataset_context(self.data)
        self.assertIn("total_revenue", context)
        report = build_executive_report(self.data)
        pdf = report_to_pdf(report, "Unit test")
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)


if __name__ == "__main__":
    unittest.main()

