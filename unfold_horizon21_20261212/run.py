"""Independent diagnostic launch; sharing allowed, one owned worker per selected card."""
import argparse,json,os,sys,time,subprocess,traceback,shutil
from pathlib import Path
sys.dont_write_bytecode=True
if __name__=='__main__':sys.modules['run']=sys.modules[__name__]
from util import HERE,read,save,sha,verify_package,light_pack
CONFIG=read(HERE/'old_protocol.json');PINS=read(HERE/'inputs.json')
OUT=Path('/data_backup/unfold_horizon21_20261212/results');CACHE=Path(CONFIG['cache'])

def prepare():
    verify_package();OUT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(OUT).free<2*2**30:raise RuntimeError('Need2GiB free disk')
    for n,h in PINS['source_files'].items():
        if sha(HERE/n)!=h:raise AssertionError('Pinned source differs: '+n)
    for pin in PINS['prefixes']:
        if sha(Path(pin['path']))!=pin['sha256']:raise AssertionError('Pinned checkpoint differs: '+pin['path'])
    for name in ('cifar100',):
        pin=PINS['input_provenance'][name]
        if sha(CACHE/('resnet18_'+name+'.pt'))!=pin['cache_sha256']:raise AssertionError('Cache differs')
        p=OUT/'splits'/(name+'.json');p.parent.mkdir(exist_ok=True)
        if p.exists() and sha(p)!=pin['split_sha256']:raise AssertionError('Split differs')
        if not p.exists():shutil.copyfile(HERE/'splits'/(name+'.json'),p)
    save(OUT/'source_manifest.json',read(HERE/'manifest.json'))

def configure(seed,card):
    import random,numpy as np,torch,torch_npu,torchvision
    from multi_models import create,expected_names
    from engine import optimizers,capture,restore
    from core import digest
    from resnet_data import Loader
    if torch.__version__.split('+')[0]!='2.5.1' or str(torch_npu.__version__)!='2.5.1' or torchvision.__version__.split('+')[0]!='0.20.1':raise RuntimeError('Requires2.5.1/2.5.1/0.20.1')
    torch.set_num_threads(2);torch.npu.set_device(card);torch.npu.set_per_process_memory_fraction(.125,card)
    torch.npu.conv.allow_hf32=False;torch.npu.matmul.allow_hf32=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.npu.manual_seed(seed)
    task='resnet18_cifar100';m=create(task).to('npu:'+str(card));a,b=optimizers(m,seed);l=Loader(task,seed,next(m.parameters()).device)
    pin=next(p for p in PINS['prefixes'] if p['seed']==seed)
    if sha(Path(pin['path']))!=pin['sha256']:raise AssertionError('Snapshot bytes differ')
    v=torch.load(pin['path'],map_location='cpu',weights_only=False)
    if digest(v)!=pin['state_sha256'] or v['updates']!=880 or v['task']!=task or v['seed']!=seed or v['method']!='muon_raw' or v['source_manifest_sha256']!=PINS['old_manifest_sha256']:raise AssertionError('Snapshot protocol differs')
    identity=dict(cache=l.cache_sha256,split=l.split_sha256)
    if v['data_identity']!=identity or l.cache_sha256!=PINS['input_provenance']['cifar100']['cache_sha256'] or l.split_sha256!=PINS['input_provenance']['cifar100']['split_sha256']:raise AssertionError('Snapshot data differs')
    if tuple(a.named)!=expected_names(task) or digest({n:tuple(p.shape) for n,p in m.named_parameters()})!=read(HERE/'MODEL_MANIFEST.json')[task]['parameter_shapes_sha256']:raise AssertionError('Model route differs')
    restore(v,m,a,b,l)
    if digest(capture(m,a,b,l))!=digest({k:v[k] for k in ('state','python_rng','numpy_rng','policy_state')}):raise AssertionError('Snapshot restore differs')
    return m,a,b,l,pin

def worker(job):
    d=OUT/('preflight' if job['preflight'] else 'runs')/str(job['seed']);d.mkdir(parents=True,exist_ok=True);tick=time.time()
    try:
        verify_package()
        def progress(**v):save(d/'progress.json',dict(pid=os.getpid(),updated_unix=time.time(),**v))
        progress(stage='loading_pinned_snapshot')
        m,a,b,l,pin=configure(job['seed'],job['card'])
        import torch
        from core import digest
        from engine import capture,restore
        from probe import plan_batches,reference_batches,diagnostic
        def health():
            if time.time()-tick>7200:raise TimeoutError('Worker2h deadline')
        start=capture(m,a,b,l);last=l.last_indices
        # All training examples/augmentations fixed once before A sampling.
        plan=plan_batches(l,20);A,B,ref=reference_batches(l,plan,job['seed']);restore(start,m,a,b,l);l.last_indices=last
        if digest(capture(m,a,b,l))!=digest(start):raise AssertionError('Planning altered initial state')
        horizon=1 if job['preflight'] else 20
        torch.npu.reset_peak_memory_stats(job['card'])
        report=diagnostic(m,a,b,l,CONFIG,A,B,plan[:horizon],health,progress,lambda v:save(d/'selection_locked.json',v), (1,) if horizon==1 else (1,5,20))
        report.update(job=job,origin=pin,references=ref,peak_allocated_GiB=torch.npu.max_memory_allocated(job['card'])/2**30,
            peak_reserved_GiB=torch.npu.max_memory_reserved(job['card'])/2**30,torch=torch.__version__,torch_npu=str(__import__('torch_npu').__version__))
        save(d/'report.json',report);progress(stage='complete',step=horizon)
    except Exception:
        save(d/'error.json',dict(error=traceback.format_exc()));raise

def inventory(cards):
    from card_selection import parse
    p=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=15,check=True);v=parse(p.stdout)
    eligible=[k for k in cards if k in v and v[k]['health']=='OK' and v[k]['process_listing_known'] and v[k]['hbm_free_MB']>=12288]
    return sorted(eligible,key=lambda k:-v[k]['hbm_free_MB']),v

def pack():
    from datetime import datetime
    return light_pack(OUT,OUT.parent/('manual_light_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.tar.gz'))

def summarize():
    reports=[read(OUT/'runs'/str(s)/'report.json') for s in (42,43,44)]
    result=dict(seeds=[42,43,44],snapshot_epoch=5,formal_training_updates=0,diagnostic_only=True,per_horizon={})
    for h in ('1','5','20'):
        r=[v['comparisons'][h] for v in reports]
        result['per_horizon'][h]={k:dict(values=[v[k] for v in r],mean=sum(v[k] for v in r)/3) for k in ('finite_minus_muon','finite_minus_random','linear_minus_muon','linear_minus_random','finite_regret','candidate_spread','repeat0_CE_difference')}
        result['per_horizon'][h]['fixed_label_mean_gain']={k:sum(v['gains'][k] for v in r)/3 for k in r[0]['gains']}
    save(OUT/'summary.json',result)

def controller(cards,preflight_only=False):
    handles=[];owned=[];tick=time.time()
    def status(**v):save(OUT/'status.json',dict(elapsed_seconds=time.time()-tick,formal_training_updates=0,total=3,**v))
    def launch(seed,card,preflight):
        j=dict(seed=seed,card=card,preflight=preflight);d=OUT/('preflight' if preflight else 'runs')/str(seed)
        d.mkdir(parents=True,exist_ok=True);p=d/'job.json';save(p,j);f=(d/'worker.log').open('w');handles.append(f)
        proc=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--worker',str(p)],stdout=f,stderr=subprocess.STDOUT);owned.append(proc)
        return proc,j
    try:
        avail,v=inventory(cards);save(OUT/'initial_inventory.json',v)
        if not avail:raise RuntimeError('No requested healthy card with12GiB free. No idle wait; other jobs untouched.')
        status(status='NPU_preflight',completed=0,active=[dict(seed=42,card=avail[0])],waiting=3)
        proc,j=launch(42,avail[0],True)
        while proc.poll() is None:
            if time.time()-tick>7200:raise TimeoutError('Preflight deadline')
            time.sleep(2)
        if proc.returncode:raise RuntimeError('Preflight failed; inspect preflight/42/error.json')
        if preflight_only:status(status='preflight_passed',completed=0,active=[],waiting=3);return
        pending=[42,43,44];active=[];done=[]
        while pending or active:
            if time.time()-tick>14400:raise TimeoutError('Batch4h deadline')
            for p,j in list(active):
                if p.poll() is not None:
                    active.remove((p,j))
                    if p.returncode:raise RuntimeError('Seed failed: '+str(j['seed']))
                    done.append(j['seed'])
            avail,v=inventory(cards);used={j['card'] for p,j in active}
            for card in avail:
                if pending and card not in used and len(active)<3:active.append(launch(pending.pop(0),card,False));used.add(card)
            detail=[]
            for p,j in active:
                f=OUT/'runs'/str(j['seed'])/'progress.json';detail.append(dict(**j,progress=read(f) if f.exists() else {}))
            status(status='running' if active else 'checking_capacity',completed=len(done),completed_seeds=done,active=detail,waiting=len(pending))
            if pending and not active:raise RuntimeError('No current capacity; partial results preserved; no idle wait')
            if active:time.sleep(3)
        summarize();status(status='complete',completed=3,completed_seeds=done,active=[],waiting=0);save(OUT/'archive.json',pack())
    except Exception:
        status(status='failed',error=traceback.format_exc(),active=[],completed=sum((OUT/'runs'/str(s)/'report.json').exists() for s in (42,43,44)))
        raise
    finally:
        for p in owned:
            if p.poll() is None:p.terminate()
        for p in owned:
            if p.poll() is None:
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        for h in handles:h.close()

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ('execute','preflight','status','pack','controller'):g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker');p.add_argument('--cards',default='2,3,6,7');p.add_argument('--brief',action='store_true');p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    if a.worker:worker(read(a.worker));return
    if a.status:
        v=read(OUT/'status.json') if (OUT/'status.json').exists() else dict(status='not_started')
        if a.brief:v={k:v[k] for k in ('status','completed','total','waiting','formal_training_updates','elapsed_seconds','error') if k in v}
        print(json.dumps(v,ensure_ascii=False,indent=2));return
    if a.pack:print(json.dumps(pack(),indent=2));return
    cards=[int(s) for s in a.cards.split(',')]
    if not cards or len(set(cards))!=len(cards) or any(k<0 or k>7 for k in cards):raise ValueError('Cards must be unique IDs0..7')
    if a.controller:controller(cards,a.preflight_only);return
    prepare()
    for n in ('launch.json','preflight_launch.json'):
        f=OUT/n
        if f.exists():
            old=read(f);pid=old.get('controller_pid')
            if pid:
                try:os.kill(pid,0)
                except ProcessLookupError:pass
                else:raise RuntimeError('An existing controller PID still exists; inspect --status before launching')
    # O_EXCL launch marker prevents concurrent duplicate launch, including preflight.
    marker=OUT/('preflight_launch.json' if a.preflight else 'launch.json')
    with marker.open('x') as f:json.dump(dict(starting=True,cards=cards),f)
    avail,_=inventory(cards)
    if not avail:
        save(OUT/'status.json',dict(status='failed',error='No requested healthy card with12GiB free',formal_training_updates=0))
        raise RuntimeError('No requested healthy card with12GiB free; no worker launched')
    log=(OUT/('preflight_controller.log' if a.preflight else 'controller.log')).open('a')
    cmd=[sys.executable,'-u',str(HERE/'run.py'),'--controller','--cards',a.cards]
    if a.preflight:cmd.append('--preflight-only')
    q=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    v=dict(controller_pid=q.pid,results=str(OUT),cards=cards,snapshots=3,candidates=7,discarded_branch_updates=480,formal_training_updates=0,
        sharing_authorized=True,max_parallel_workers=3,one_own_worker_per_card=True,automatic_NPU_preflight=True,launch_is_not_completion=True)
    save(marker,v);print(json.dumps(v,indent=2))

if __name__=='__main__':main()
