import unittest
from datetime import date, timedelta

from app.data.angelone_client import _iter_json_array, _keep_master_item
from app.data.dhan_client import DhanClient

TODAY = date(2026, 12, 29)
HORIZON = TODAY + timedelta(days=16)
UNDER = {"NIFTY", "SENSEX"}


def dhan_row(instr, under, expiry, sec="1", lot="65"):
    return {"INSTRUMENT": instr, "UNDERLYING_SYMBOL": under, "SM_EXPIRY_DATE": expiry,
            "SECURITY_ID": sec, "LOT_SIZE": lot}


class DhanScripFilterTest(unittest.TestCase):
    def keep(self, row, lots=None):
        return DhanClient._keep_scrip_row(row, UNDER, TODAY, HORIZON, {} if lots is None else lots)

    def test_keeps_near_index_options_futures_and_indices(self):
        self.assertTrue(self.keep(dhan_row("OPTIDX", "NIFTY", "2026-12-29")))
        self.assertTrue(self.keep(dhan_row("OPTIDX", "SENSEX", "2027-01-07")))
        self.assertTrue(self.keep(dhan_row("FUTIDX", "NIFTY", "2027-02-23")))
        self.assertTrue(self.keep(dhan_row("INDEX", "NIFTY", "")))

    def test_drops_far_expired_and_other_contracts(self):
        self.assertFalse(self.keep(dhan_row("OPTIDX", "NIFTY", "2027-01-27")))
        self.assertFalse(self.keep(dhan_row("OPTIDX", "NIFTY", "2026-12-23")))
        self.assertFalse(self.keep(dhan_row("OPTIDX", "BANKNIFTY", "2026-12-30")))
        self.assertFalse(self.keep(dhan_row("OPTSTK", "RELIANCE", "2026-12-30")))

    def test_records_lot_size_for_dropped_index_derivatives(self):
        lots = {}
        self.keep(dhan_row("OPTIDX", "BANKNIFTY", "2027-03-30", sec="999", lot="30"), lots)
        self.assertEqual(lots, {"999": 30})


class AngelMasterFilterTest(unittest.TestCase):
    def item(self, kind, name, expiry, seg="NFO"):
        return {"instrumenttype": kind, "name": name, "expiry": expiry, "exch_seg": seg}

    def test_filter(self):
        keep = lambda i: _keep_master_item(i, UNDER, TODAY, HORIZON)  # noqa: E731
        self.assertTrue(keep(self.item("OPTIDX", "NIFTY", "05JAN2027")))
        self.assertTrue(keep(self.item("OPTIDX", "SENSEX", "31DEC2026", seg="BFO")))
        self.assertTrue(keep(self.item("FUTIDX", "NIFTY", "23FEB2027")))
        self.assertFalse(keep(self.item("OPTIDX", "NIFTY", "26JAN2027")))
        self.assertFalse(keep(self.item("OPTIDX", "BANKNIFTY", "30DEC2026")))
        self.assertFalse(keep(self.item("", "RELIANCE", "", seg="NSE")))

    def test_iter_json_array(self):
        self.assertEqual(list(_iter_json_array(' [ {"a": 1},\n{"b": "x,]"} ] ')), [{"a": 1}, {"b": "x,]"}])
        self.assertEqual(list(_iter_json_array("[]")), [])


if __name__ == "__main__":
    unittest.main()
