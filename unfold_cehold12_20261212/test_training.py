import copy,random,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import run
from engine import optimizers,capture,restore
from core import digest,LABELS
from trainer import update,train,preflight,fresh_policy
from ce_selector import pick

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(3,4,3,padding=1,bias=False);self.bn=nn.BatchNorm2d(4);self.drop=nn.Dropout(.5);self.fc=nn.Linear(4,3)
    def forward(self,x):return self.fc(self.drop(self.bn(self.conv(x)).relu().mean((2,3))))

class Loader:
    def __init__(self):
        self.device=torch.device('cpu');self.gen=torch.Generator().manual_seed(7);self.train_images=torch.rand(64,3,32,32);self.train_labels=torch.arange(64)%3;self.original_indices=torch.arange(64)
        self.mean=torch.zeros(1,3,1,1);self.std=torch.ones(1,3,1,1);self.last_indices=None
        self.validation_images=torch.rand(4,3,32,32);self.validation_labels=torch.arange(4)%3;self.cache_sha256='cache';self.split_sha256='split'
    def __iter__(self):
        order=torch.randperm(64,generator=self.gen)
        for start in range(0,64,16):
            self.last_indices=order[start:start+16];torch.rand(16,generator=self.gen)
            yield self.train_images[self.last_indices],self.train_labels[self.last_indices]

def setup():
    torch.set_num_threads(2);random.seed(42);np.random.seed(42);torch.manual_seed(42);m=Tiny();a,b=optimizers(m,42);l=Loader()
    c=copy.deepcopy(run.CONFIG);c.update(prefix=4,total=16,unit=4,warm=5,train_examples=64)
    o=copy.deepcopy(run.OPT);o.update(end_update=12,refresh=2,selector_A_batch=2,validation_every_epochs=1,save_epochs=[3],final_test=False)
    it=iter(l)
    for u in range(1,5):it,row=update(m,a,b,l,it,u,'muon_raw',c,o)
    fresh_policy(a);return m,a,b,l,c,o

class Tests(unittest.TestCase):
    def test_raw_matches_original_update(self):
        from engine import update as old
        m,a,b,l,c,o=setup();initial=capture(m,a,b,l)
        update(m,a,b,l,iter(l),5,'muon_raw',c,o);new=capture(m,a,b,l)
        restore(initial,m,a,b,l);old(m,a,b,l,iter(l),5,'muon_raw',c)
        self.assertEqual(digest(new),digest(capture(m,a,b,l)))
    def test_all_negative_still_selects_and_holds_twenty(self):
        m,a,b,l,c,o=setup();o['refresh']=20;record=dict(selected='0,2',multiplier=1.,zero_main=False,all_nonpositive=True,scores={k:-i-1 for i,k in enumerate(LABELS)})
        calls=[]
        def proposal(*args,**kw):calls.append(args[7]);return copy.deepcopy(record)
        with patch('trainer.choose',side_effect=proposal):
            it=iter(l)
            for u in (5,6,7,8):
                it,r=update(m,a,b,l,it,u,'select_ce',c,o)
                self.assertEqual(r['action']['applied_label'],'0,2');self.assertEqual(a.policy_scale,1.);self.assertFalse(r['action']['rejected_current_main']);self.assertGreater(r['action']['eta'],0)
        self.assertEqual(calls,[5])
    def test_fixed_never_calls_selector(self):
        for method,label in [('fixed02','0,2'),('fixed03','0,3')]:
            m,a,b,l,c,o=setup()
            with patch('trainer.choose',side_effect=AssertionError('Selector called')):_,r=update(m,a,b,l,iter(l),5,method,c,o)
            self.assertEqual(r['action']['applied_label'],label);self.assertEqual(a.policy_scale,1.)
    def test_real_selector_references_and_argmax(self):
        m,a,b,l,c,o=setup();_,r=update(m,a,b,l,iter(l),5,'select_ce',c,o);q=r['record']
        self.assertTrue(q['common_state_restored_exactly']);self.assertEqual(q['selected'],pick(q['scores']));self.assertEqual(q['reference_forward_calls'],8)
        self.assertFalse(set(q['excluded_B0'])&set(q['A']['train_positions']))
        for k in LABELS:self.assertAlmostEqual(q['scores'][k],q['A_CE_before']-q['A_CE_after'][k],places=12)
    def test_preflight_restores_source(self):
        m,a,b,l,c,o=setup();before=digest(capture(m,a,b,l));r=preflight(m,a,b,l,c,o)
        self.assertTrue(r['source_restored_exactly']);self.assertEqual(before,digest(capture(m,a,b,l)))
    def test_paired_train_curves_and_no_test(self):
        m,a,b,l,c,o=setup();initial=capture(m,a,b,l);rows=[]
        with tempfile.TemporaryDirectory() as tmp,patch('trainer.final_test',side_effect=AssertionError('TEST forbidden')):
            for method in o['methods']:
                restore(initial,m,a,b,l);fresh_policy(a)
                j=dict(task='resnet18_cifar100',seed=42,method=method,kind='train',name=method)
                r=train(j,m,a,b,l,c,o,Path(tmp)/method,'algo','manifest',dict(original_prefix=dict(sha256='prefix',model_sha256='model')))
                rows.append(r);self.assertEqual(r['test_evaluations'],0);self.assertEqual(r['updates'],12);self.assertEqual(r['formal_training_updates_this_segment'],8);self.assertEqual(r['rejections'],0)
                self.assertEqual(r['selection_events'],4 if method=='select_ce' else 0)
                cp=torch.load(r['snapshots'][-1]['path'],map_location='cpu',weights_only=False)
                self.assertEqual([e['epoch'] for e in cp['history']['curve']],[2,3]);self.assertEqual(cp['updates'],12)
            self.assertEqual(len({r['data_trace_sha256'] for r in rows}),1)
            self.assertEqual(len({r['segment_initial_model_sha256'] for r in rows}),1)
    def test_tie_rule_all_negative(self):
        self.assertEqual(pick(dict.fromkeys(LABELS,-1.)),'0')
        scores=dict.fromkeys(LABELS,-2.);scores['0,2']=-.1;self.assertEqual(pick(scores),'0,2')

if __name__=='__main__':unittest.main(verbosity=2)
