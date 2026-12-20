from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import math

D=Path(__file__).resolve().parent

def check(ok, message):
    if not ok:
        raise ValueError(message)

def rows(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def verify():
    checked=set()
    for line in (D/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        digest,name=line.split('  ',1)
        check(Path(name).name==name and name not in checked,'校验清单里有重复项，或文件名里带了路径')
        check(hashlib.sha256((D/name).read_bytes()).hexdigest()==digest,'这份文件的 SHA-256 和记录对不上 '+name)
        checked.add(name)
    check({'observations.csv','scores.csv','models.csv'}<=checked,'清单里缺了原始记录、分数表或模型表')
    models=[r['model'] for r in rows('models.csv')]
    check(len(models)==len(set(models))==7,'模型表应该正好有七个不同的模型')
    scores={(r['metric'],r['model']):r for r in rows('scores.csv')}
    check(len(scores)==126,'七个模型各有 18 个分数，没凑齐 126 项或有多余项')
    subsets=defaultdict(lambda:defaultdict(list))
    seen=set()
    for r in rows('observations.csv'):
        key=r['metric'],r['stratum'],r['cluster'],r['index']
        check(key not in seen,'同一个指标下，有一条样本记了两次')
        seen.add(key)
        x=[float(r[k]) for k in ['denominator',*models]]
        check(x[0]>0 and all(math.isfinite(v) and v>=0 for v in x),'分母要大于零，分子不能为负或出现 NaN、无穷大')
        subsets[key[0]][key[1]].append(x)
    check(set(subsets)=={k for k,m in scores},'原始记录和分数表里的指标对不上')
    for k,sub in subsets.items():
        n=sum(map(len,sub.values()))
        # 算四类平均 BPB 时，每批先用总比特数除以总字节数，再给八批相同的权重。
        # 直接把所有文章合在一起算，字节数多的那批权重就更大。
        total=[[math.fsum(col) for col in zip(*items)] for items in sub.values()]
        for i,m in enumerate(models,1):
            r=scores[k,m]
            scale=100 if r['unit']=='pct' else 1
            result=scale*math.fsum(t[i]/t[0] for t in total)/len(total)
            check(n==int(r['n']) and abs(result-float(r['score']))<1e-6,'样本数或重算的分数和表里不同  '+k+' '+m)
    for m in models:
        expected=sum(float(scores[k,m]['score']) for k in ('mini','edu','sky','news'))/4
        check(abs(expected-float(scores['macro',m]['score']))<1e-7,'四类文本的平均值和总表对不上  '+m)
    print(f'用 {len(seen):,} 条记录重算了 {len(models)} 个模型的 {len(subsets)} 项结果，{len(scores)} 个分数都对上了。')

if __name__=='__main__':
    verify()
