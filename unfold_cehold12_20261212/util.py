import hashlib,json,os,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def save_tensor(v,p):
    import torch
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');torch.save(v,tmp);tmp.replace(p);return sha(p)
def verify_package():
    for n,h in read(HERE/'manifest.json')['files'].items():
        if sha(HERE/n)!=h:raise AssertionError('Package changed: '+n)
def light_pack(root,target):
    root=Path(root);target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.tmp')
    with tarfile.open(tmp,'w:gz',compresslevel=6) as tar:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.txt','.log','.png','.sha256') and 'archives' not in p.relative_to(root).parts:
                tar.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
    tmp.replace(target);h=sha(target);target.with_name(target.name+'.sha256').write_text(h+'  '+target.name+'\n',encoding='ascii')
    return dict(path=str(target),sha256=h,bytes=target.stat().st_size,raw_tensors_included=False)
