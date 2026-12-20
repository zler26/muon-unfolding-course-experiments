import unittest
from unittest.mock import patch
import run

class Tests(unittest.TestCase):
    def test_shared_capacity_without_idle_requirement(self):
        cards={2:dict(health='OK',process_listing_known=True,hbm_free_MB=20000,processes=[{'pid':1}],aicore_percent=90),
               3:dict(health='OK',process_listing_known=True,hbm_free_MB=30000,processes=[],aicore_percent=0),
               6:dict(health='OK',process_listing_known=True,hbm_free_MB=10000),
               7:dict(health='Warning',process_listing_known=True,hbm_free_MB=40000)}
        with patch('run.subprocess.run') as q,patch('card_selection.parse',return_value=cards):
            q.return_value.stdout='dummy'
            selected,inventory=run.inventory([2,3,6,7])
        self.assertEqual(selected,[3,2]);self.assertEqual(inventory,cards)
    def test_incomplete_inventory_not_eligible(self):
        with patch('run.subprocess.run') as q,patch('card_selection.parse',return_value={}):
            q.return_value.stdout='dummy';self.assertEqual(run.inventory([0,1])[0],[])

if __name__=='__main__':unittest.main(verbosity=2)
