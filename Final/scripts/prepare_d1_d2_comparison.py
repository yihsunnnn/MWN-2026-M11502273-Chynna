"""Prepare matched three-feature datasets for A5 E3-E9. Run from project root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('results/dataset_comparison')
F = ['server_temp', 'cpu_usage', 'power']
H = [10,20,30,40]
COL = {'Series':'server_id','Time':'timestamp','CPU1_Temperature':'server_temp','CPU_Load':'cpu_usage','Power':'power'}

def read_public(name, number):
    d = pd.read_csv(f'data/public/dataset{number}_combined.csv', usecols=list(COL), dtype={'Series':'string'}).rename(columns=COL)
    raw = len(d)
    d['timestamp'] = pd.to_datetime(d.timestamp, errors='coerce')
    for c in F:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d.replace([np.inf,-np.inf],np.nan).dropna(subset=['server_id','timestamp']+F)
    complete = len(d)
    # Ambiguous duplicate readings are excluded rather than arbitrarily selected.
    d = d.drop_duplicates(['server_id','timestamp'], keep=False).sort_values(['server_id','timestamp']).reset_index(drop=True)
    d['dataset'] = name
    d['server_id'] = name + ':' + d.server_id.astype(str)
    print(name, 'raw:',raw,'complete:',complete,'unique:',len(d),'servers:',d.server_id.nunique(),flush=True)
    return d, dict(dataset=name,raw_rows=raw,complete_rows=complete,unique_rows=len(d),servers=d.server_id.nunique())

def pairs(d,h,cuts):
    a = d[['server_id','timestamp']+F].rename(columns={'timestamp':'input_time'}).copy()
    a['target_time'] = a.input_time + pd.Timedelta(minutes=h)
    b = d[['server_id','timestamp','server_temp']].rename(columns={'timestamp':'target_time','server_temp':'target_temp'})
    p = a.merge(b,on=['server_id','target_time'],how='inner',validate='one_to_one')
    cut = p.server_id.map(cuts)
    p['partition'] = np.where(p.target_time<cut,'train',np.where(p.input_time>=cut,'test','boundary'))
    assert (p.target_time-p.input_time==pd.Timedelta(minutes=h)).all()
    return p

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'prepared').mkdir(exist_ok=True)
    quality=[]; summary=[]; dist=[]; cuts_records=[]; samples={}
    local = pd.read_csv('results/new_dataset/data_10min.csv',usecols=['timestamp']+F)
    local['timestamp']=pd.to_datetime(local.timestamp,utc=True,errors='raise')
    if local.timestamp.duplicated().any(): raise ValueError('Duplicate L timestamps')
    config=json.loads(Path('results/lavoisier_local/split_config.json').read_text())
    lcut=pd.Timestamp(config['cutoff_utc'])
    local=local.replace([np.inf,-np.inf],np.nan).dropna(subset=F)
    samples['Lavoisier']=local[F]
    for name,num in [('D1',1),('D2',2)]:
        d,q=read_public(name,num); quality.append(q)
        cuts={}
        for sid,g in d.groupby('server_id',sort=False):
            cut=g.timestamp.iloc[int(len(g)*.7)]
            cuts[sid]=cut
            cuts_records.append(dict(dataset=name,server_id=sid,cutoff=str(cut),rows=len(g)))
        for h in H:
            p=pairs(d,h,cuts)
            for part in ['train','test','boundary']:
                summary.append(dict(dataset=name,horizon_min=h,partition=part,samples=int((p.partition==part).sum())))
            p.to_csv(OUT/'prepared'/f'{name}_{h}min.csv.gz',index=False,compression='gzip')
            print(name,h,p.partition.value_counts().to_dict(),flush=True)
        for c in F:
            v=d[c]; dist.append(dict(dataset=name,feature=c,count=len(v),mean=v.mean(),std=v.std(),minimum=v.min(),q25=v.quantile(.25),median=v.median(),q75=v.quantile(.75),maximum=v.max()))
        samples[name]=d[F].sample(min(len(d),100000),random_state=42).copy()
        del d,p
    for c in F:
        v=local[c]; dist.append(dict(dataset='Lavoisier',feature=c,count=len(v),mean=v.mean(),std=v.std(),minimum=v.min(),q25=v.quantile(.25),median=v.median(),q75=v.quantile(.75),maximum=v.max()))
        fig,ax=plt.subplots(figsize=(7,4))
        for n in ['D1','D2','Lavoisier']:
            z=np.sort(samples[n][c].to_numpy()); ax.plot(z,np.arange(1,len(z)+1)/len(z),label=n)
        ax.set(xlabel=c,ylabel='Empirical CDF'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/f'{c}_cdf.png',dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([samples[n][c] for n in ['D1','D2','Lavoisier']],showfliers=False); ax.set_xticks([1,2,3],['D1','D2','Lavoisier']); ax.set_ylabel(c); fig.tight_layout(); fig.savefig(OUT/f'{c}_boxplot.png',dpi=180); plt.close(fig)
    for h in H:
        # Retain exact existing four-feature evaluation rows so E1/E2 can be compared fairly.
        t=pd.read_csv(f'results/lavoisier_local/{h}min_predictions.csv',usecols=['input_time','target_time','actual_temp','scope','same_segment']+F)
        t['input_time']=pd.to_datetime(t.input_time,utc=True,errors='raise'); t['target_time']=pd.to_datetime(t.target_time,utc=True,errors='raise')
        if t.input_time.duplicated().any() or not (t.target_time-t.input_time==pd.Timedelta(minutes=h)).all() or not (t.input_time>=lcut).all(): raise ValueError('Invalid L matched test rows')
        if not np.isfinite(t[F+['actual_temp']].to_numpy(float)).all(): raise ValueError('Invalid L features')
        t=t.rename(columns={'actual_temp':'target_temp'}); t['server_id']='Lavoisier'; t['partition']='test'
        t.to_csv(OUT/'prepared'/f'Lavoisier_{h}min.csv.gz',index=False,compression='gzip')
        summary.append(dict(dataset='Lavoisier',horizon_min=h,partition='test',samples=len(t)))
    pd.DataFrame(quality).to_csv(OUT/'data_quality.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'split_summary.csv',index=False)
    pd.DataFrame(dist).to_csv(OUT/'dataset_statistics.csv',index=False)
    pd.DataFrame(cuts_records).to_csv(OUT/'server_cutoffs.csv',index=False)
    (OUT/'preprocessing_config.json').write_text(json.dumps(dict(features=F,horizons=H,public_split='per server first 70% of complete observations; training target before cutoff; test input at or after cutoff',lavoisier_cutoff=str(lcut),lavoisier_test='exact previous matched E2 test rows',public_timezone='native timestamps, no cross-source timestamp joins',plot_sampling='up to 100000 rows per public dataset, seed 42; statistics use all complete rows'),indent=2))
    print(pd.DataFrame(summary).to_string(index=False)); print('Completed:',OUT)

if __name__=='__main__': main()
