import subprocess,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import run
from util import read,save

class Process:
    serial=10000
    def __init__(self,cmd,**kw):
        type(self).serial+=1;self.pid=type(self).serial;self.returncode=0;j=read(Path(cmd[-1]));save(Path(cmd[-1]).parent/'report.json',dict(job=j,status='complete',source_manifest_sha256='manifest'))
    def poll(self):return self.returncode
    def wait(self,timeout=None):return self.returncode
    def terminate(self):raise AssertionError('Completed worker terminated')

class Tests(unittest.TestCase):
    def test_job_protocol(self):
        j=run.jobs();self.assertEqual(len(j),13);self.assertEqual(sum(v['kind']=='train' for v in j),12)
        self.assertEqual(run.OPT['methods'],['muon_raw','fixed02','fixed03','select_ce']);self.assertEqual(run.OPT['end_update'],2640);self.assertFalse(run.OPT['final_test'])
    def test_busy_card_and_own_card_limit(self):
        rows={2:dict(health='OK',process_listing_known=True,processes=[dict(pid=1,memory_MB=10000)],aicore_percent=90,hbm_free_MB=30000)}
        with patch('card_selection.parse',return_value=rows),patch.object(run.subprocess,'run',return_value=subprocess.CompletedProcess([],0,stdout='mock')):
            self.assertEqual(run.capacity([2],{})[0],2)
            self.assertIsNone(run.capacity([2],{'one':(SimpleNamespace(pid=7),dict(card=2))})[0])
            rows[2]['hbm_free_MB']=10000;self.assertIsNone(run.capacity([2],{})[0])
    def test_preflight_barrier_and_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'results';root.mkdir();kinds=[]
            def launch(cmd,**kw):kinds.append(read(Path(cmd[-1]))['kind']);return Process(cmd,**kw)
            with patch.object(run,'OUT',root),patch.object(run,'prepare',return_value={}),patch.object(run,'capacity',return_value=(2,{})),patch.object(run.subprocess,'Popen',side_effect=launch),patch.object(run.time,'sleep'),patch('summary.summarize',return_value={}):run.controller([2])
            s=read(root/'status.json');self.assertEqual(s['status'],'complete');self.assertEqual(s['completed'],12);self.assertEqual(kinds,['probe']+['train']*12)
    def test_failed_probe_blocks_training(self):
        class Bad(Process):
            def __init__(self,*a,**kw):super().__init__(*a,**kw);self.returncode=1
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'results';root.mkdir()
            with patch.object(run,'OUT',root),patch.object(run,'prepare',return_value={}),patch.object(run,'capacity',return_value=(2,{})),patch.object(run.subprocess,'Popen',Bad),patch.object(run.time,'sleep'),patch('summary.summarize',return_value={}):run.controller([2])
            s=read(root/'status.json');self.assertEqual(s['skipped_count'],12);self.assertEqual(s['completed'],0)

if __name__=='__main__':unittest.main(verbosity=2)
