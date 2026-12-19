import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

P = argparse.ArgumentParser()
P.add_argument('--input', default='data/lavoisier/Lavoisier_CPU_4metrics_20261005_1012.csv')
P.add_argument('--output', default='results/new_dataset')
P.add_argument('--analysis-only', action='store_true')
args = P.parse_args()
OUT = Path(args.output)
OUT.mkdir(parents=True, exist_ok=True)
F = ['server_temp','cpu_usage','power','fan_rpm']
LABEL = dict(zip(F,['CPU Temperature (°C)','CPU Usage (%)','Power (W)','Fan Speed (RPM)']))
H = [10,20,30,40]
HIGH = {'2026-10-05','2026-10-06','2026-10-11','2026-10-12'}
LOW = {'2026-10-08','2026-10-09','2026-10-10'}
SCOPES = ['all','higher','lower']
MAP = {('server_temperature','temperature_c'):'server_temp',('server_cpu_usage','cpu_usage_percent'):'cpu_usage',('server_power','power_consumed_watts'):'power',('server_fan','fan_rpm'):'fan_rpm'}
sns.set_theme(style='whitegrid')

def save(name):
    plt.tight_layout(); plt.savefig(OUT / (name+'.png'), dpi=180, bbox_inches='tight'); plt.close()

def regime(index):
    dates = index.strftime('%Y-%m-%d')
    return pd.Series(np.select([dates.isin(HIGH),dates.isin(LOW)],['higher','lower'],default='middle'),index=index)

def mask_scope(labels, scope):
    return pd.Series(True,index=labels.index) if scope=='all' else labels.eq(scope)

def metrics(y,p):
    e=np.asarray(p)-np.asarray(y)
    if not np.isfinite(e).all(): raise ValueError('Nonfinite prediction')
    return dict(MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),Max_Error=np.abs(e).max(),Bias=e.mean())

# Parse annotated CSV with changing table headers.
rows=[]; header=None
with open(args.input,encoding='utf-8-sig',newline='') as f:
    for row in csv.reader(f):
        if not row or not any(row) or row[0].startswith('#'): continue
        if '_time' in row and '_value' in row: header=row; continue
        if header is None or len(row)!=len(header): raise ValueError(f'Unexpected CSV row: {row[:5]}')
        d=dict(zip(header,row)); feature=MAP.get((d.get('_measurement'),d.get('_field')))
        if feature is None: continue
        if d.get('server_name')!='Lavoisier': raise ValueError('Unexpected server')
        if feature=='server_temp' and (d.get('sensor_name'),d.get('physical_context'))!=('CPU Temp','CPU'): raise ValueError('Unexpected temperature sensor')
        sensor=d.get('fan_name') if feature=='fan_rpm' else feature
        if feature=='fan_rpm' and sensor not in ['FAN1','FAN2','FAN3']: raise ValueError('Unexpected fan')
        rows.append((d['_time'],d['_value'],sensor))
raw=pd.DataFrame(rows,columns=['timestamp','value','sensor'])
raw['timestamp']=pd.to_datetime(raw.timestamp,utc=True,format='mixed',errors='coerce').dt.tz_convert('Asia/Taipei').dt.floor('min')
raw['value']=pd.to_numeric(raw.value,errors='coerce').replace([np.inf,-np.inf],np.nan)
print('Raw records:',len(raw),'invalid:',raw[['timestamp','value']].isna().any(axis=1).sum(),flush=True)
wide=raw.pivot_table(index='timestamp',columns='sensor',values='value',aggfunc='mean').sort_index().asfreq('1min')
wide['fan_rpm']=wide[['FAN1','FAN2','FAN3']].mean(axis=1,skipna=False)
a=wide[F].copy()
a.index.name='timestamp'
r=a.resample('10min',closed='left',label='right'); b=r.mean().where(r.count()==10)
a.to_csv(OUT/'data_1min.csv'); b.to_csv(OUT/'data_10min.csv')
quality=pd.DataFrame([dict(interval_min=i,rows=len(d),complete_rows=len(d.dropna()),**{f'missing_{k}':d[k].isna().sum() for k in F}) for i,d in [(1,a),(10,b)]])
quality.to_csv(OUT/'data_quality.csv',index=False); print(quality.to_string(index=False),flush=True)
labels=regime(a.index)
daily=a.groupby(a.index.strftime('%Y-%m-%d')).agg(['count','mean','std','min','max']); daily.to_csv(OUT/'daily_statistics.csv')
stats=[]; lag_rows=[]; best=[]; future=[]
for scope in SCOPES:
    selected=mask_scope(labels,scope); d=a.where(selected,axis=0)
    s=d[F].agg(['count','mean','std','min','median','max']).T; s['scope']=scope; s['feature']=s.index; stats.append(s.reset_index(drop=True))
    for method in ['pearson','spearman']:
        corr=d.corr(method=method); corr.to_csv(OUT/f'{scope}_{method}_correlation.csv')
        plt.figure(figsize=(8,6)); sns.heatmap(corr.rename(index=LABEL,columns=LABEL),annot=True,fmt='.3f',cmap='coolwarm',vmin=-1,vmax=1,center=0,square=True); plt.title(f'{scope} — {method.title()}'); plt.xticks(rotation=25,ha='right'); plt.yticks(rotation=0); save(f'{scope}_{method}_heatmap')
    for mode in ['original','difference']:
        data=d if mode=='original' else d.diff(); records=[]
        for feature in ['cpu_usage','power','fan_rpm']:
            for lag in range(-20,21):
                pair=pd.concat([data[feature],data.server_temp.shift(-lag)],axis=1).dropna(); pair.columns=['x','y']
                corr=pair.x.corr(pair.y) if len(pair)>=30 and pair.x.nunique()>1 and pair.y.nunique()>1 else np.nan
                records.append(dict(scope=scope,mode=mode,feature=feature,lag_min=lag,correlation=corr,valid_pairs=len(pair)))
        z=pd.DataFrame(records); lag_rows.append(z)
        plt.figure(figsize=(10,4))
        for feature,g in z.groupby('feature'):
            plt.plot(g.lag_min,g.correlation,label=LABEL[feature]); v=g.dropna(subset=['correlation'])
            if len(v): best.append(v.loc[v.correlation.abs().idxmax()].to_dict())
        plt.axvline(0,color='gray',ls='--'); plt.axhline(0,color='gray',ls='--'); plt.ylim(-1.05,1.05); plt.legend(); plt.xlabel('Lag (min)'); plt.ylabel('Pearson r'); plt.title(f'{scope} — {mode}'); save(f'{scope}_{mode}_lag')
    for h in H:
        for feature in F:
            pair=pd.concat([d[feature],d.server_temp.shift(-h)],axis=1).dropna(); pair.columns=['x','y']
            future.append(dict(scope=scope,feature=feature,horizon_min=h,correlation=pair.x.corr(pair.y) if len(pair)>=30 and pair.x.nunique()>1 and pair.y.nunique()>1 else np.nan,valid_pairs=len(pair)))
    for feature in F:
        plt.figure(figsize=(13,4)); plt.plot(d.index,d[feature],lw=.8); plt.ylabel(LABEL[feature]); plt.title(f'{scope} — {LABEL[feature]}'); save(f'{scope}_{feature}_timeseries')
pd.concat(stats).to_csv(OUT/'feature_statistics.csv',index=False)
pd.concat(lag_rows).to_csv(OUT/'lag_correlations.csv',index=False); pd.DataFrame(best).to_csv(OUT/'best_lag_summary.csv',index=False)
future=pd.DataFrame(future); future.to_csv(OUT/'future_correlation.csv',index=False)
for scope in SCOPES:
    plt.figure(figsize=(7,4)); sns.heatmap(future[future.scope==scope].pivot(index='feature',columns='horizon_min',values='correlation'),annot=True,fmt='.3f',vmin=-1,vmax=1,cmap='coolwarm',center=0); plt.title(f'{scope} — future CPU temperature correlation'); save(f'{scope}_future_heatmap')
print('Feature analysis completed.',flush=True)
if args.analysis_only: raise SystemExit(0)

from xgboost import XGBRegressor
GROUPS={'Temperature Only':['server_temp'],'Without CPU':['server_temp','power','fan_rpm'],'Without Power':['server_temp','cpu_usage','fan_rpm'],'Without Fan':['server_temp','cpu_usage','power']}
results=[]; ablation=[]
# End-labelled windows: a bin ending at midnight belongs to preceding day.
blabel=regime(b.index-pd.Timedelta(nanoseconds=1)); blabel.index=b.index
# Segment identifiers prevent crossing disjoint workload periods.
segment=blabel.ne(blabel.shift()).cumsum()
for h in H:
    step=h//10
    t=b.copy(); t['target_time']=t.index+pd.Timedelta(minutes=h); t['actual_temp']=b.server_temp.shift(-step)
    t['scope']=blabel; t['same_segment']=segment.eq(segment.shift(-step)); t=t.dropna(subset=F+['actual_temp']).copy()
    if t.empty: raise ValueError(f'No valid test rows for {h}')
    t['Persistence']=t.server_temp
    def predict(path,columns,delta):
        model=XGBRegressor(); model.load_model(str(path)); pred=model.predict(t[columns]); return t.server_temp+pred if delta else pred
    t['Original XGBoost']=predict(Path(f'models/xgboost_{h}min.json'),F,False)
    t['Delta XGBoost']=predict(Path(f'models/delta/delta_xgboost_{h}min.json'),F,True)
    t['All Features']=t['Delta XGBoost']
    for group,cols in GROUPS.items():
        name=group.lower().replace(' ','_'); t[group]=predict(Path(f'models/ablation/{name}_{h}min.json'),cols,True)
    t.index.name='input_time'; t.to_csv(OUT/f'{h}min_predictions.csv')
    for scope in SCOPES:
        d=t if scope=='all' else t[(t.scope==scope)&t.same_segment]
        if d.empty: continue
        for name in ['Persistence','Original XGBoost','Delta XGBoost']:
            results.append(dict(scope=scope,horizon_min=h,model=name,test_samples=len(d),**metrics(d.actual_temp,d[name])))
        for name in ['All Features',*GROUPS]:
            ablation.append(dict(scope=scope,horizon_min=h,group=name,test_samples=len(d),**metrics(d.actual_temp,d[name])))
        for suffix, names in [('all_models',['Persistence','Original XGBoost','Delta XGBoost']),('closeup',['Persistence','Delta XGBoost'])]:
            plt.figure(figsize=(14,4)); plt.plot(d.target_time,d.actual_temp,label='Actual',color='black',lw=1)
            for name in names: plt.plot(d.target_time,d[name],label=name,lw=.8,ls='--')
            # Avoid connecting separate periods in condition plots.
            if scope!='all':
                plt.close(); plt.figure(figsize=(14,4))
                for _,g in d.groupby(d.index.to_series().diff().ne(pd.Timedelta(minutes=10)).cumsum()):
                    first= g.index[0]==d.index[0]
                    plt.plot(g.target_time,g.actual_temp,color='black',lw=1,label='Actual' if first else None)
                    for name,c in zip(names,['C0','C1','C2']): plt.plot(g.target_time,g[name],color=c,lw=.8,ls='--',label=name if first else None)
            plt.legend(); plt.ylabel('CPU Temperature (°C)'); plt.title(f'{scope} — {h} min — {suffix}'); save(f'{scope}_{h}min_{suffix}')
    print(f'{h} min: {len(t)} valid test samples',flush=True)
res=pd.DataFrame(results); abl=pd.DataFrame(ablation)
res.to_csv(OUT/'three_model_metrics.csv',index=False); abl.to_csv(OUT/'ablation_metrics.csv',index=False)
base=abl[abl.group=='All Features'][['scope','horizon_min','MAE']].rename(columns={'MAE':'baseline_MAE'})
impact=abl.merge(base,on=['scope','horizon_min'],validate='many_to_one'); impact['MAE_change']=impact.MAE-impact.baseline_MAE; impact['MAE_change_pct']=100*impact.MAE_change/impact.baseline_MAE.replace(0,np.nan); impact.to_csv(OUT/'feature_impact.csv',index=False)
imp=res.pivot(index=['scope','horizon_min'],columns='model',values='MAE'); imp['vs_original_improvement_pct']=100*(imp['Original XGBoost']-imp['Delta XGBoost'])/imp['Original XGBoost'].replace(0,np.nan); imp['vs_persistence_improvement_pct']=100*(imp['Persistence']-imp['Delta XGBoost'])/imp['Persistence'].replace(0,np.nan); imp.to_csv(OUT/'mae_improvement.csv')
lim=impact[impact.group.str.startswith('Without')].MAE_change.abs().max(); lim=max(float(lim),1e-9)
for scope in SCOPES:
    for data,col,ms,tag in [(res,'model',['MAE','RMSE','Max_Error','Bias'],'models'),(abl,'group',['MAE','RMSE'],'ablation')]:
        for metric in ms:
            plt.figure(figsize=(10,5)); sns.barplot(data=data[data.scope==scope],x='horizon_min',y=metric,hue=col,errorbar=None); plt.ylabel(f'{metric} (°C)'); plt.title(f'{scope} — {metric}'); save(f'{scope}_{metric}_{tag}')
    plt.figure(figsize=(8,4)); sns.heatmap(impact[(impact.scope==scope)&impact.group.str.startswith('Without')].pivot(index='group',columns='horizon_min',values='MAE_change'),annot=True,fmt='.3f',cmap='coolwarm',center=0,vmin=-lim,vmax=lim); plt.title(f'{scope} — drop-one MAE change (°C)'); save(f'{scope}_feature_impact')
print('\nMAE comparison:\n',imp.round(4).to_string(),flush=True)
print('\nAblation MAE:\n',abl.pivot(index=['scope','horizon_min'],columns='group',values='MAE').round(4).to_string(),flush=True)
print('Completed:',OUT,flush=True)
