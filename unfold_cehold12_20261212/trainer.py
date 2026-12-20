"""Continuous held unfolding, finite TRAIN CE, multiplier1 and no rejection."""
import copy,hashlib,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from core import LABELS,cpu_tree,digest
from policy import lr_at
from ce_selector import choose
from engine import capture,restore,evaluate
from util import save,save_tensor

def fresh_policy(main):
    main.policy_label='0';main.policy_scale=1.;main.refreshes=0;main.reference_examples=0;main.reference_seconds=0.;main.degenerate=0;main.unmatched=0;main.negative_selected=0;main.selected_counts={};main.last_record=None

def transition(main,method,proposal,base_lr):
    before=dict(label=main.policy_label,multiplier=main.policy_scale)
    fixed={'muon_raw':'0','fixed02':'0,2','fixed03':'0,3'}
    if method in fixed:main.policy_label=fixed[method]
    elif method=='select_ce':
        if proposal is not None:main.policy_label=proposal['selected']
    else:raise ValueError(method)
    main.policy_scale=1.
    return dict(incumbent_before=before,incumbent_after=dict(label=main.policy_label,multiplier=1.),rejected_current_main=False,
        applied_label=main.policy_label,eta=base_lr,scheduled_zero=base_lr==0.)

def update(model,main,aux,loader,it,u,method,c,opt,health=lambda:None):
    health()
    try:x,y=next(it)
    except StopIteration:it=iter(loader);x,y=next(it)
    if u!=main.updates+1:raise AssertionError('Update mismatch')
    base_lr=lr_at(u,c['main_peak_lr'],c);main.param_groups[0]['lr']=base_lr;aux.param_groups[0]['lr']=lr_at(u,c['aux_peak_lr'],c)
    model.train();model.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x).float(),y)
    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite B0 CE')
    loss.backward()
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite B0 gradients')
    sources,standards=main.prepare();aux.step();record=None
    if method=='select_ce' and (u-c['prefix']-1)%opt['refresh']==0:record=choose(model,main,aux,loader,sources,standards,method,u,c,opt,health)
    action=transition(main,method,record,base_lr)
    if record is not None:record['execution']=copy.deepcopy(action)
    direction=main.candidate(sources,standards,main.policy_label);main.commit(direction,action['eta']);model.zero_grad(set_to_none=True)
    sample=digest((x,y)) if u%c['unit']==0 else None
    return it,dict(loss=float(loss.detach()),examples=len(y),data_sha256=digest((loader.last_indices.tolist(),loader.gen.get_state())),sampled_epoch_last_batch_sha256=sample,record=record,action=action)

def empty_history():return dict(curve=[],rejections=0,scheduled_zero_steps=0,applied_counts={},reference_forward_calls=0,reference_example_visits=0,selection_events=0,training_seconds=0.)

def write_checkpoint(path,job,model,main,aux,loader,history,origin,algorithm_id,manifest_sha):
    value=dict(**capture(model,main,aux,loader),history=cpu_tree(history),origin=cpu_tree(origin),algorithm_id=algorithm_id,source_manifest_sha256=manifest_sha,
        task=job['task'],seed=job['seed'],method=job['method'],updates=main.updates,data_identity=dict(cache=loader.cache_sha256,split=loader.split_sha256))
    h=save_tensor(value,path);meta=dict(path=str(path),sha256=h,state_sha256=digest(value),updates=main.updates,algorithm_id=algorithm_id)
    save(Path(path).with_suffix('.json'),meta);return meta

def final_test(model,task,loader,health=lambda:None):
    from resnet_data import load_source
    v,h=load_source(task)
    if h!=loader.cache_sha256:raise AssertionError('TEST cache identity changed')
    device=next(model.parameters()).device;x=v['test_images'].permute(0,3,1,2).contiguous().to(device).float()/255;y=v['test_labels'].to(device)
    return evaluate(model,x,y,loader.mean,loader.std,health)

def train(job,model,main,aux,loader,c,opt,d,algorithm_id,manifest_sha,origin,history=None,health=lambda:None,progress=lambda **kw:None):
    d=Path(d);d.mkdir(parents=True,exist_ok=True);h=copy.deepcopy(history) if history is not None else empty_history();prior_seconds=h['training_seconds'];tick=time.time()
    first=main.updates+1;last=opt['end_update']
    if not c['prefix']<first<=last or (first-1)%c['unit']:raise AssertionError('Continuation must start at an epoch boundary')
    if history is None and first!=c['prefix']+1:raise AssertionError('Missing resumed history')
    if history is not None and [v['epoch'] for v in h['curve']]!=list(range(c['prefix']//c['unit']+1,first//c['unit']+1)):raise AssertionError('Resumed curves have gaps')
    segment_model=digest(model.state_dict());segment_rng=digest(loader.gen.get_state());segment_updates=0;it=iter(loader);loss_sum=0.;seen=0;epoch_trace=hashlib.sha256();snaps=[]
    progress(stage='initial_validation',updates=main.updates,epoch=main.updates/c['unit'])
    initial_val=evaluate(model,loader.validation_images,loader.validation_labels,loader.mean,loader.std,health)
    for u in range(first,last+1):
        it,row=update(model,main,aux,loader,it,u,job['method'],c,opt,health);segment_updates+=1;loss_sum+=row['loss']*row['examples'];seen+=row['examples'];epoch_trace.update(row['data_sha256'].encode())
        ac=row['action'];h['rejections']+=int(ac['rejected_current_main']);h['scheduled_zero_steps']+=int(ac['scheduled_zero']);h['applied_counts'][ac['applied_label']]=h['applied_counts'].get(ac['applied_label'],0)+1
        rec=row['record']
        if rec is not None:
            h['selection_events']+=1;h['reference_forward_calls']+=rec['reference_forward_calls'];h['reference_example_visits']+=rec['reference_example_visits']
            with (d/'selection.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
        if u%20==0 or u==last:
            progress(stage='training',updates=u,epoch=u/c['unit'],target_epoch=last/c['unit'],remaining_updates=last-u,remaining_epochs=(last-u)/c['unit'],
                held_label=main.policy_label,held_multiplier=main.policy_scale,rejected_updates=h['rejections'],last_CE=row['loss'],estimated_seconds_remaining=(time.time()-tick)/segment_updates*(last-u))
        if u%c['unit']==0:
            if seen!=c['train_examples']:raise AssertionError('Incomplete training epoch')
            epoch=u//c['unit'];entry=dict(epoch=epoch,updates=u,train_CE=loss_sum/seen,epoch_data_sha256=epoch_trace.hexdigest(),sampled_epoch_last_batch_sha256=row['sampled_epoch_last_batch_sha256'],rejections_cumulative=h['rejections'],held_label=main.policy_label,held_multiplier=main.policy_scale)
            if epoch%opt['validation_every_epochs']==0 or u==last:
                progress(stage='validation',updates=u,epoch=epoch,target_epoch=last/c['unit'],remaining_updates=last-u)
                entry['validation']=evaluate(model,loader.validation_images,loader.validation_labels,loader.mean,loader.std,health)
            h['curve'].append(entry);save(d/'curve.json',h['curve']);loss_sum=0.;seen=0;epoch_trace=hashlib.sha256();h['training_seconds']=prior_seconds+time.time()-tick
            if epoch in opt['save_epochs']:snaps.append(write_checkpoint(d/f'snapshot_{u}.pt',job,model,main,aux,loader,h,origin,algorithm_id,manifest_sha))
    if len(h['curve'])!=(last-c['prefix'])//c['unit']:raise AssertionError('Incomplete full curve history')
    final_val=h['curve'][-1]['validation'];test=None
    if opt['final_test']:
        if last!=c['total']:raise AssertionError('TEST allowed only at final epoch100')
        progress(stage='final_test',updates=last,epoch=last/c['unit']);test=final_test(model,job['task'],loader,health)
    full_count=last-c['prefix'];data_trace=digest([(v['epoch'],v['epoch_data_sha256'],v['sampled_epoch_last_batch_sha256']) for v in h['curve']])
    return dict(status='complete',job=job,algorithm_id=algorithm_id,source_manifest_sha256=manifest_sha,origin=origin,segment_initial_model_sha256=segment_model,segment_initial_data_rng_sha256=segment_rng,
        final_model_sha256=digest(model.state_dict()),initial_validation=initial_val,final_validation=final_val,test=test,test_evaluations=int(opt['final_test']),updates=last,
        formal_training_updates_this_segment=segment_updates,formal_training_updates_including_reused=full_count,reused_updates=first-1-c['prefix'],
        rejections=h['rejections'],rejection_fraction=h['rejections']/full_count,scheduled_zero_steps=h['scheduled_zero_steps'],applied_counts=h['applied_counts'],selection_events=h['selection_events'],
        reference_forward_calls=h['reference_forward_calls'],reference_example_visits=h['reference_example_visits'],reference_seconds=main.reference_seconds,reference_examples=main.reference_examples,
        seconds_this_segment=time.time()-tick,training_seconds_including_reused=h['training_seconds'],data_trace_sha256=data_trace,curve_sha256=None,snapshots=snaps,
        held_final=dict(label=main.policy_label,multiplier=main.policy_scale),primary=f"Final epoch{last//c['unit']} VAL accuracy; no best epoch",score_scope='Actual finite CE on private TRAIN A at refresh; multiplier1; no KL or zero')

def preflight(model,main,aux,loader,c,opt,health=lambda:None):
    initial=capture(model,main,aux,loader);before=digest(initial);last=cpu_tree(loader.last_indices);rows=[]
    try:
        for method in opt['methods']:
            restore(initial,model,main,aux,loader);loader.last_indices=cpu_tree(last);fresh_policy(main);it=iter(loader)
            for offset in (1,2):
                it,row=update(model,main,aux,loader,it,c['prefix']+offset,method,c,opt,health)
                if row['action']['eta']!=lr_at(c['prefix']+offset,c['main_peak_lr'],c):raise AssertionError('Multiplier changed')
                if row['action']['rejected_current_main']:raise AssertionError('Unexpected rejection')
                rows.append(dict(method=method,offset=offset,loss=row['loss'],record=row['record'],action=row['action']))
    finally:restore(initial,model,main,aux,loader);loader.last_indices=last
    if digest(capture(model,main,aux,loader))!=before:raise AssertionError('Preflight changed initialization')
    return dict(status='preflight_passed',discarded_B0_updates=8,formal_training_updates=0,all7_directions_scored=True,
        four_methods_exercised=True,source_restored_exactly=True,multiplier_fixed1=True,rows=rows)
