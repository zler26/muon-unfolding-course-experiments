"""Shared protocol and read-only resource sampling; importing needs no torch."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parent
FRACTION=1/4
PROCESS_BUDGET_MB=18432


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def verify_sources():
    manifest=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf8'))
    for name,expected in manifest['files'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Source changed: '+name)
    return manifest


class MemorySampler:
    """Sample only our PID and aggregate other process memory, once per 5s."""
    def __init__(self,enabled,device_index=0,budget_MB=PROCESS_BUDGET_MB):
        self.budget_MB=budget_MB
        self.device_index=device_index
        self.enabled=enabled;self.rows=[];self.errors=[]
        self.stop=threading.Event();self.exceeded=threading.Event();self.thread=None
        self.result=None
        self.driver_header=None

    def sample(self):
        result=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=10,check=True)
        if self.driver_header is None:
            self.driver_header=next((line.strip() for line in result.stdout.splitlines() if 'npu-smi ' in line),None)
        pattern=re.compile(r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\d+)\s*$')
        own=[];others=[]
        for line in result.stdout.splitlines():
            m=pattern.match(line.replace('|',' '))
            if m and int(m[1])==self.device_index:
                (own if int(m[3])==os.getpid() else others).append(int(m[5]))
        row=dict(at=now(),own_memory_MB=own[0] if own else None,
                 other_process_count=len(others),other_memory_MB_sum=sum(others))
        self.rows.append(row)
        if own and own[0]>self.budget_MB:self.exceeded.set()

    def start(self):
        if not self.enabled:return
        self.sample()  # If management query fails, stop before training.
        def loop():
            while not self.stop.wait(5):
                try:self.sample()
                except Exception as e:self.errors.append(type(e).__name__+': '+str(e))
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()

    def check(self,deadline):
        if time.time()>=deadline:raise TimeoutError('Fixed experiment deadline exhausted; no retry')
        if self.exceeded.is_set():
            raise MemoryError('Own process sampled above configured '+str(self.budget_MB)+'MB budget; stopping only this experiment')

    def finish(self):
        if self.result is not None:return self.result
        self.stop.set()
        if self.thread:self.thread.join(timeout=12)
        if self.enabled:
            try:self.sample()
            except Exception as e:self.errors.append(type(e).__name__+': '+str(e))
        own=[r['own_memory_MB'] for r in self.rows if r['own_memory_MB'] is not None]
        self.result=dict(sampled_peak_process_MB=max(own) if own else None,
                    process_sampling_is_not_exact_peak=True,samples=self.rows,
                    sampling_errors=self.errors,process_budget_MB=self.budget_MB,
                    driver_header=self.driver_header,
                    process_budget_exceeded=self.exceeded.is_set(),
                    other_job_speed_and_accuracy_not_measured=True)
        return self.result


