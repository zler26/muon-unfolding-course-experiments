import math,statistics
from pathlib import Path
from util import read,save

def stats(v):
    n=len(v);m=statistics.mean(v) if v else None;sd=statistics.stdev(v) if n>1 else None
    return dict(n=n,mean=m,SD=sd,positive=sum(x>0 for x in v),negative=sum(x<0 for x in v),CI95_descriptive_n3=[m-4.302652729911275*sd/math.sqrt(n),m+4.302652729911275*sd/math.sqrt(n)] if n==3 else None)

def summarize(root,opt):
    root=Path(root);rr=[read(p) for p in sorted((root/'runs').glob('*/report.json'))];rr=[r for r in rr if r.get('status')=='complete'];tasks={};pair_checks=[]
    for task in opt['tasks']:
        tr=[r for r in rr if r['job']['task']==task];methods={}
        for method in opt['methods']:
            mr=[r for r in tr if r['job']['method']==method]
            methods[method]=dict(completed=len(mr),VAL_accuracy_pct=stats([100*r['final_validation']['accuracy'] for r in mr]),VAL_CE=stats([r['final_validation']['CE'] for r in mr]),
                rejection_fraction=stats([r['rejection_fraction'] for r in mr]),seconds_including_reused=stats([r['training_seconds_including_reused'] for r in mr]),
                TEST_accuracy_pct=stats([100*r['test']['accuracy'] for r in mr if r['test'] is not None]),TEST_CE=stats([r['test']['CE'] for r in mr if r['test'] is not None]))
        for seed in opt['seeds']:
            sr=[r for r in tr if r['job']['seed']==seed]
            if len(sr)>1:
                if len({r['origin']['original_prefix']['sha256'] for r in sr})!=1 or len({r['origin']['original_prefix']['model_sha256'] for r in sr})!=1:raise AssertionError('Initial prefix pairing differs')
                if len({r['data_trace_sha256'] for r in sr})!=1:raise AssertionError('Training data/augmentation pairing differs')
                pair_checks.append(dict(task=task,seed=seed,methods=len(sr),prefix_and_data_paired=True))
        comparisons={}
        for baseline in ('muon_raw','fixed02','fixed03'):
            pairs=[]
            for seed in opt['seeds']:
                one=next((r for r in tr if r['job']['seed']==seed and r['job']['method']=='select_ce'),None);two=next((r for r in tr if r['job']['seed']==seed and r['job']['method']==baseline),None)
                if one and two:
                    p=dict(seed=seed,VAL_accuracy_difference_pp=100*(one['final_validation']['accuracy']-two['final_validation']['accuracy']),VAL_CE_difference=one['final_validation']['CE']-two['final_validation']['CE'])
                    if one['test'] and two['test']:p.update(TEST_accuracy_difference_pp=100*(one['test']['accuracy']-two['test']['accuracy']),TEST_CE_difference=one['test']['CE']-two['test']['CE'])
                    pairs.append(p)
            fields=sorted({k for p in pairs for k in p if k!='seed'});comparisons[baseline]=dict(per_seed=pairs,statistics={k:stats([p[k] for p in pairs if k in p]) for k in fields})
        tasks[task]=dict(methods=methods,select_ce_minus_baseline=comparisons)
    result=dict(status='complete' if len(rr)==len(opt['tasks'])*len(opt['seeds'])*len(opt['methods']) else 'partial',phase=opt['phase'],completed=len(rr),target_epoch=opt['end_update']/176,
        tasks=tasks,pair_checks=pair_checks,limits=['Same fixed LR recipe, no per-method independent LR optimization','Only three seeds; confidence intervals descriptive and no multiple-comparison correction','Shared-card runtimes are not isolated optimizer benchmarks','No KL/step search/zero; A only TRAIN and full VAL only evaluation','No official TEST evaluations in this experiment; this is exploratory epoch15 VAL evidence'])
    save(root/'summary.json',result);return result
