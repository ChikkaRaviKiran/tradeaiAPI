import unittest
from datetime import date

from app.core.instruments import NIFTY, SENSEX


class InstrumentSymbolTests(unittest.TestCase):
    def test_bfo_weekly_symbols_for_last_quarter(self):
        for expiry, expected in (
            (date(2026, 10, 8), "SENSEX26O0883100CE"),
            (date(2026, 11, 5), "SENSEX26N0583100CE"),
            (date(2026, 12, 3), "SENSEX26D0383100CE"),
        ):
            with self.subTest(expiry=expiry):
                raw = expiry.strftime("%d%b%y").upper()
                self.assertEqual(SENSEX.build_option_symbol(raw, 83100, "CE"), expected)
                self.assertEqual(
                    SENSEX.build_option_symbol(SENSEX.format_expiry(expiry), 83100, "CE"),
                    expected,
                )

    def test_bfo_monthly_and_nfo_symbols(self):
        expiry = date(2026, 12, 31)
        self.assertEqual(SENSEX.build_option_symbol("31DEC26", 83100, "PE"), "SENSEX26DEC83100PE")
        self.assertEqual(SENSEX.build_option_symbol(SENSEX.format_expiry(expiry), 83100, "PE"), "SENSEX26DEC83100PE")
        self.assertEqual(NIFTY.build_option_symbol(NIFTY.format_expiry(expiry), 25000, "CE"), "NIFTY31DEC2625000CE")


if __name__ == "__main__":
    unittest.main()
