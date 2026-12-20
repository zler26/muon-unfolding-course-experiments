"""Independent short/full runs. Shared-memory scheduling, owned jobs only, no idle wait."""
import argparse,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
sys.dont_write_bytecode=True
if __name__=='__main__':sys.modules['run']=sys.modules[__name__]
from util import HERE,read,save,sha,verify_package,light_pack
OPT=read(HERE/'config.json');CONFIG=read(HERE/'old_protocol.json');PINS=read(HERE/'inputs.json');OUT=Path(OPT['results']);CACHE=Path(OPT['cache']);ALGORITHM_ID=sha(HERE/'ALGORITHM.json') if (HERE/'ALGORITHM.json').exists() else 'unfinalized'

def jobs():
    rows=[dict(name='probe__'+t,kind='probe',task=t,seed=42,method='select_ce') for t in OPT['tasks']]
    for seed in OPT['seeds']:
        for task in OPT['tasks']:
            for method in OPT['methods']:rows.append(dict(name=f'{task}__{method}_seed{seed}',kind='train',task=task,seed=seed,method=method))
    return rows

def directory(j):return OUT/('probes' if j['kind']=='probe' else 'runs')/j['name']

def prepare():
    from runtime import reuse_catalog
    verify_package();OUT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(OUT).free<OPT['minimum_disk_GiB']*2**30:raise RuntimeError('Insufficient free disk: need '+str(OPT['minimum_disk_GiB'])+'GiB')
    for n,h in PINS['source_files'].items():
        if sha(HERE/n)!=h:raise AssertionError('Pinned baseline source differs: '+n)
    profile=read(HERE/'ALGORITHM.json')
    for n,h in profile['code_sha256'].items():
        if sha(HERE/n)!=h:raise AssertionError('Algorithm profile code differs: '+n)
    if sha(HERE/'old_manifest.json')!=PINS['old_manifest_sha256']:raise AssertionError('Original package identity differs')
    (OUT/'splits').mkdir(exist_ok=True)
    for dataset in sorted({t.rsplit('_',1)[-1] for t in OPT['tasks']}):
        pin=PINS['input_provenance'][dataset];p=CACHE/('resnet18_'+dataset+'.pt')
        if sha(p)!=pin['cache_sha256']:raise AssertionError('Cached dataset differs: '+dataset)
        split=OUT/'splits'/(dataset+'.json')
        if split.exists() and sha(split)!=pin['split_sha256']:raise AssertionError('Existing split differs')
        if not split.exists():shutil.copyfile(HERE/'splits'/(dataset+'.json'),split)
        if sha(split)!=pin['split_sha256']:raise AssertionError('Pinned split differs')
    checked=[]
    for p in PINS['prefixes']:
        if p['task'] in OPT['tasks']:
            if sha(Path(p['path']))!=p['sha256']:raise AssertionError('Epoch5 prefix differs: '+p['path'])
            checked.append(p)
    reused=reuse_catalog(OPT,ALGORITHM_ID);save(OUT/'reuse_catalog.json',reused);save(OUT/'input_check.json',checked);save(OUT/'jobs.json',jobs());save(OUT/'protocol.json',OPT);save(OUT/'source_manifest.json',read(HERE/'manifest.json'));save(OUT/'algorithm.json',profile)
    return reused

def worker(path):
    j=read(path);d=Path(path).parent;tick=time.time()
    from bnfix_resources import MemorySampler
    sampler=MemorySampler(True,j['card'],OPT['process_budget_MB'])
    try:
        verify_package();sampler.start()
        def health():
            sampler.check(tick+OPT['max_worker_seconds'])
            if sampler.errors:raise RuntimeError('Resource sampler failed')
        def progress(**kw):save(d/'progress.json',dict(pid=os.getpid(),updated_unix=time.time(),**kw))
        progress(stage='loading_checkpoint')
        from runtime import configure
        from trainer import train,preflight
        import torch
        model,main,aux,loader,origin,history=configure(j);torch.npu.reset_peak_memory_stats(j['card'])
        if j['kind']=='probe':r=dict(preflight(model,main,aux,loader,CONFIG,OPT,health),job=j,algorithm_id=ALGORITHM_ID)
        else:
            if j.get('reuse') and j['reuse']['selection_path']:
                src=Path(j['reuse']['selection_path'])
                if sha(src)!=j['reuse']['selection_sha256']:raise AssertionError('Reused selector log changed')
                shutil.copyfile(src,d/'selection.jsonl')
            r=train(j,model,main,aux,loader,CONFIG,OPT,d,ALGORITHM_ID,sha(HERE/'manifest.json'),origin,history,health,progress)
            r['curve_sha256']=sha(d/'curve.json');r['selection_sha256']=sha(d/'selection.jsonl') if (d/'selection.jsonl').exists() else None
        health();resources=sampler.finish()
        if resources['sampling_errors'] or resources['process_budget_exceeded'] or resources['sampled_peak_process_MB'] is None:raise RuntimeError('Resource audit failed')
        r.update(source_manifest_sha256=sha(HERE/'manifest.json'),resources=resources,peak_allocated_GiB=torch.npu.max_memory_allocated(j['card'])/2**30,peak_reserved_GiB=torch.npu.max_memory_reserved(j['card'])/2**30)
        save(d/'report.json',r);progress(stage='complete',updates=main.updates,epoch=main.updates/CONFIG['unit'])
    except BaseException:(d/'errors.log').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:sampler.finish()

def capacity(cards,children):
    from card_selection import parse
    p=subprocess.run(['npu-smi','info'],capture_output=True,text=True,check=True,timeout=20);inventory=parse(p.stdout);options=[]
    for card in cards:
        r=inventory.get(card,{});own=[(p,j) for p,j in children.values() if j['card']==card]
        if r.get('health')!='OK' or not r.get('process_listing_known') or len(own)>=OPT['max_workers_per_card']:continue
        ownpids={p.pid for p,j in own};observed=sum(v['memory_MB'] for v in r['processes'] if v['pid'] in ownpids)
        if (len(own)+1)*OPT['process_budget_MB']+OPT['safety_MB']<=r['hbm_free_MB']+observed:
            options.append((len(own),-(r['hbm_free_MB']-max(0,len(own)*OPT['process_budget_MB']-observed)),r.get('aicore_percent',100),card))
    return (min(options)[-1] if options else None),inventory

def controller(cards,preflight_only=False):
    all_jobs=jobs();waiting=[j for j in all_jobs if not preflight_only or j['kind']=='probe'];children={};done=set();failed={};skipped={};handles=[];started=time.time();err=None;reuse={};lastpack=0
    def status(state):
        n=sum(j['kind']=='train' and j['name'] in done for j in all_jobs)
        save(OUT/'status.json',dict(status=state,phase=OPT['phase'],completed=n,total=len(OPT['tasks'])*len(OPT['methods'])*len(OPT['seeds']),
            probes_completed=sum(j['kind']=='probe' and j['name'] in done for j in all_jobs),probes_total=len(OPT['tasks']),target_epoch=OPT['end_update']/CONFIG['unit'],refresh=OPT['refresh'],sharing_authorized=True,
            reused_short_runs=len(reuse),waiting=len(waiting),elapsed_seconds=time.time()-started,error=err,failed=failed,skipped=skipped,failed_count=len(failed),skipped_count=len(skipped),
            active=[dict(name=j['name'],task=j['task'],kind=j['kind'],card=j['card'],progress=read(directory(j)/'progress.json') if (directory(j)/'progress.json').exists() else None) for p,j in children.values()]))
    try:
        OUT.mkdir(parents=True,exist_ok=True);status('verifying_inputs');reuse=prepare()
        for j in list(waiting):
            f=directory(j)/'report.json'
            if j['kind']=='probe' and f.exists() and read(f).get('source_manifest_sha256')==sha(HERE/'manifest.json'):done.add(j['name']);waiting.remove(j)
            elif directory(j).exists():raise FileExistsError('Prior job retained; no automatic retry: '+j['name'])
        while waiting or children:
            for name,(p,j) in list(children.items()):
                if p.poll() is None:continue
                del children[name]
                if p.returncode:
                    f=directory(j)/'errors.log';failed[name]=dict(kind=j['kind'],task=j['task'],error_tail=f.read_text(errors='replace')[-7000:] if f.exists() else 'Worker exit '+str(p.returncode))
                else:done.add(name)
            for j in list(waiting):
                dep='probe__'+j['task']
                if j['kind']=='train' and dep in failed:skipped[j['name']]=dict(reason='NPU_preflight_failed',dependency=dep);waiting.remove(j)
            probes_left=any(j['kind']=='probe' for j in waiting) or any(j['kind']=='probe' for p,j in children.values())
            ready=[j for j in waiting if j['kind']=='probe' or not probes_left and 'probe__'+j['task'] in done]
            if ready and len(children)<OPT['max_parallel_workers']:
                card,inv=capacity(cards,children)
                if card is not None:
                    j=dict(ready[0],card=card,reuse=reuse.get(ready[0]['name']) if ready[0]['kind']=='train' else None);d=directory(j);d.mkdir(parents=True,exist_ok=False);save(d/'assignment.json',j);save(d/'sharing_inventory.json',inv)
                    h=(d/'worker.log').open('w');handles.append(h);p=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--worker-file',str(d/'assignment.json')],stdout=h,stderr=subprocess.STDOUT,start_new_session=True)
                    children[j['name']]=(p,j);waiting=[v for v in waiting if v['name']!=j['name']]
                elif not children:
                    save(OUT/'insufficient_memory_inventory.json',inv);raise RuntimeError('No requested healthy card has reserved free memory for one8GiB worker plus4GiB headroom. No idle-card waiting; inventory saved.')
            n=sum(j['kind']=='train' and j['name'] in done for j in all_jobs)
            if n>lastpack:
                from summary import summarize
                summarize(OUT,OPT)
                if n//OPT['partial_pack_every']>lastpack//OPT['partial_pack_every']:light_pack(OUT,OUT.parent/'partial_results_light.tar.gz')
                lastpack=n
            status('NPU_preflight' if probes_left else 'training' if children or waiting else 'finishing')
            if time.time()-started>OPT['max_controller_seconds']:raise TimeoutError('Controller deadline; no automatic retries')
            if waiting and not children and not ready:raise RuntimeError('Unresolved prerequisite')
            time.sleep(2)
        from summary import summarize
        summarize(OUT,OPT);status('preflight_passed' if preflight_only and not failed else 'complete' if not failed and not skipped else 'complete_with_failures')
        archive=light_pack(OUT,OUT.parent/(OPT['experiment']+'_results_light.tar.gz'));s=read(OUT/'status.json');s['archive']=archive;save(OUT/'status.json',s)
    except BaseException:err=traceback.format_exc();status('failed');raise
    finally:
        for p,j in children.values():
            if p.poll() is None:p.terminate()
        for p,j in children.values():
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill()
        for h in handles:h.close()

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for name in ('execute','preflight','status','pack','inspect','controller'):g.add_argument('--'+name,action='store_true')
    g.add_argument('--worker-file');p.add_argument('--cards',default=','.join(map(str,OPT['default_cards'])));p.add_argument('--brief',action='store_true');p.add_argument('--only-preflight',action='store_true');args=p.parse_args();cards=[int(v) for v in args.cards.split(',')]
    if not cards or len(set(cards))!=len(cards) or any(v not in range(8) for v in cards):raise ValueError('Unique physical cards0..7 required')
    if args.worker_file:worker(args.worker_file)
    elif args.controller:controller(cards,args.only_preflight)
    elif args.status:
        s=read(OUT/'status.json') if (OUT/'status.json').exists() else dict(status='not_started')
        for v in s.get('active',[]):
            if v.get('progress') and v['progress'].get('updated_unix'):v['progress']['age_seconds']=round(time.time()-v['progress']['updated_unix'],1)
        if args.brief:s['active_count']=len(s.pop('active',[]))
        print(json.dumps(s,ensure_ascii=False,indent=2))
    elif args.inspect:print(json.dumps(dict(protocol=OPT,algorithm_id=ALGORITHM_ID,jobs=jobs()),indent=2))
    elif args.pack:
        from summary import summarize
        summarize(OUT,OPT);print(json.dumps(light_pack(OUT,OUT.parent/('manual_light_'+time.strftime('%Y%m%d_%H%M%S')+'.tar.gz')),indent=2))
    else:
        verify_package();OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'launch.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
        try:
            if (OUT/'launch.json').exists():
                old=read(OUT/'launch.json')
                try:os.kill(old['controller_pid'],0);alive=True
                except ProcessLookupError:alive=False
                if alive:raise RuntimeError('Existing controller PID alive')
            s=read(OUT/'status.json') if (OUT/'status.json').exists() else {}
            if s and s.get('status')!='preflight_passed':raise RuntimeError('Existing results preserved; no automatic rerun')
            # Fail before creating a launch record if the short batch is still
            # running or incompatible. A later explicit full launch can retry.
            from runtime import reuse_catalog
            reuse_catalog(OPT,ALGORITHM_ID)
            h=(OUT/'controller.log').open('a');cmd=[sys.executable,'-u',str(HERE/'run.py'),'--controller','--cards',args.cards]
            if args.preflight:cmd+=['--only-preflight']
            child=subprocess.Popen(cmd,stdout=h,stderr=subprocess.STDOUT,start_new_session=True);h.close();v=dict(controller_pid=child.pid,phase=OPT['phase'],results=str(OUT),training_runs=len(OPT['tasks'])*12,target_epoch=OPT['end_update']/176,refresh=20,
                cards=cards,max_workers_per_card=OPT['max_workers_per_card'],max_parallel_workers=OPT['max_parallel_workers'],sharing_authorized=True,automatic_NPU_preflight=True,automatic_next_phase_launch=False,launch_is_not_completion=True)
            save(OUT/'launch.json',v);print(json.dumps(v,indent=2))
        finally:lock.unlink()
if __name__=='__main__':main()
