import unittest,random
import numpy as np
import torch
from torch import nn
from core import LABELS,digest
from engine import optimizers,capture,restore
from probe import diagnostic,plan_batches,winner,correlation,prepare_update

class Loader:
    def __init__(self):self.gen=torch.Generator().manual_seed(71);self.last_indices=None
    def __iter__(self):
        for i in range(20):
            self.last_indices=torch.arange(i*4,(i+1)*4)
            yield torch.randn(4,3,8,8,generator=self.gen),torch.randint(0,3,(4,),generator=self.gen)

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(3,4,3,padding=1,bias=False);self.bn=nn.BatchNorm2d(4);self.head=nn.Linear(4,3)
    def forward(self,x):return self.head(self.bn(self.conv(x)).relu().mean((2,3)))

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_tie_and_rank(self):
        self.assertEqual(winner(dict.fromkeys(LABELS,0.)),'0')
        self.assertAlmostEqual(correlation([1,2,2],[3,2,2]),-1)
        self.assertIsNone(correlation([1,1],[1,2]))
    def test_paired_twenty_step_protocol(self):
        random.seed(8);np.random.seed(8);torch.manual_seed(8)
        m=Tiny();a,b=optimizers(m,42);a.updates=880;l=Loader()
        c=dict(total=17600,warm=1000,main_peak_lr=.0016,aux_peak_lr=.0002)
        before=capture(m,a,b,l);plan=plan_batches(l,20);restore(before,m,a,b,l);l.last_indices=None
        A=(torch.randn(4,3,8,8),torch.tensor([0,1,2,0]));B=(torch.randn(8,3,8,8),torch.tensor([0,1,2,0,1,2,0,1]))
        state=digest(capture(m,a,b,l));locks=[]
        r=diagnostic(m,a,b,l,c,A,B,plan,lock=locks.append)
        self.assertEqual(digest(capture(m,a,b,l)),state)
        self.assertTrue(r['initial_state_restored_exactly']);self.assertEqual(len(locks),1)
        self.assertEqual(r['discarded_branch_updates'],160)
        self.assertEqual(r['formal_training_updates'],0)
        for h in (1,5,20):
            self.assertEqual(r['comparisons'][str(h)]['repeat0_CE_difference'],0.)
            gains=r['comparisons'][str(h)]['gains']
            self.assertAlmostEqual(r['comparisons'][str(h)]['random_expectation'],sum(gains.values())/7)
        self.assertEqual(set(r['branches']),set(LABELS)|{'0_repeat'})
        for row in r['branches'].values():self.assertEqual(len(row['batch_sha256']),20)
        # Independent direct two-step branch verifies shared first-step construction.
        restore(before,m,a,b,l)
        for step in range(1,21):
            x,y,ids,gen=plan[step-1];l.gen.set_state(gen);l.last_indices=ids
            sources,standard,loss=prepare_update(m,a,b,(x,y),880+step,c)
            from policy import lr_at
            a.policy_label='0';a.commit(a.candidate(sources,standard,'0'),lr_at(880+step,.0016,c));m.zero_grad(set_to_none=True)
        self.assertEqual(digest(m.state_dict()),r['branches']['0']['endpoints']['20']['model_sha256'])

if __name__=='__main__':unittest.main(verbosity=2)
