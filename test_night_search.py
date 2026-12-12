import unittest
from night_search import Config, cost, frontier, promotions


class SearchTests(unittest.TestCase):
    def test_gates_and_cost(self):
        self.assertIsNone(cost(Config(width=512),12489))
        result = cost(Config(depth=4, ff=704,bits=4),12489)
        self.assertEqual((result['rom_banks'],result['sram_banks']), (72,6))
        self.assertEqual(result['engines'],2)
        self.assertLessEqual(result['cycles'],400000)

    def test_diverse_promotion(self):
        parent = dict(bpc=.61,rom_banks=70,sram_banks=6,engines=3,cycles=360000)
        rows = [parent,dict(parent,bpc=.62),dict(parent,bpc=.63,cycles=350000),
                dict(parent,bpc=.64,rom_banks=62)]
        self.assertEqual(frontier(rows),[rows[0],rows[2],rows[3]])
        self.assertEqual(promotions(rows,2), [rows[0],rows[3]])
