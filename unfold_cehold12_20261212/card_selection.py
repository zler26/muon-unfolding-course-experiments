"""Parse the observed npu-smi 24.1 table; choose one idle physical device."""
import re


def parse(info):
    cards={};current=None
    for line in info.splitlines():
        header=re.match(r'^\|\s*(\d+)\s+(910\S*)\s*\|\s*(\S+)\s*\|',line)
        if header:
            current=int(header[1])
            cards[current]=dict(physical_card=current,name=header[2],health=header[3],
                                processes=[],process_listing_known=False)
            continue
        cells=[v.strip() for v in line.strip().strip('|').split('|')]
        if current is not None and len(cells)==3:
            memory=re.fullmatch(r'(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)',cells[2])
            if memory:
                cards[current].update(aicore_percent=int(memory[1]),hbm_used_MB=int(memory[4]),
                                      hbm_total_MB=int(memory[5]),hbm_free_MB=int(memory[5])-int(memory[4]))
                current=None
        empty=re.search(r'No running processes found in NPU\s+(\d+)',line)
        if empty and int(empty[1]) in cards:
            cards[int(empty[1])]['process_listing_known']=True
        process=re.fullmatch(r'\s*(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\d+)\s*',line.replace('|',' '))
        if process and int(process[1]) in cards:
            row=cards[int(process[1])]
            row['process_listing_known']=True
            row['processes'].append(dict(pid=int(process[3]),name=process[4],memory_MB=int(process[5])))
    if not cards or any('hbm_free_MB' not in r for r in cards.values()):
        raise RuntimeError('Cannot parse complete physical-card memory table; no selection')
    return cards


def select(info,requested='auto'):
    cards=parse(info)
    eligible=[r for r in cards.values() if r['health']=='OK' and r['aicore_percent']==0
              and r['process_listing_known'] and not r['processes'] and r['hbm_free_MB']>=10240]
    if requested!='auto':
        try:target=int(requested)
        except (ValueError,TypeError):raise ValueError('--card must be auto or a physical device number')
        eligible=[r for r in eligible if r['physical_card']==target]
    if not eligible:raise RuntimeError('No eligible idle, healthy physical card with at least 10240MB free HBM')
    chosen=min(eligible,key=lambda r:r['physical_card'])
    return dict(selected_physical_card=chosen['physical_card'],requested=str(requested),
                selection_rule='Lowest physical ID among health OK, AICore0, no reported processes, free HBM>=10240MB',
                selected=chosen,inventory=[cards[k] for k in sorted(cards)],
                warning='Point-in-time observation; not exclusive reservation or hidden-process guarantee')
