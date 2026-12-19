"""E2: chronological Lavoisier training/testing and matched D1 comparison.
Run from Temperature_Prediction_A5; requires scripts/run_a4_models.py.
Existing results are read-only. No tuning on test data.
"""
from pathlib import Path
import gc
import json
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
import run_a4_models as a4

F=a4.F
H=a4.H
ORDER=a4.ORDER
SOURCE=Path('results/a4_model_comparison')
OUT=Path('results/lavoisier_local')
OUT.mkdir(parents=True,exist_ok=True)
a4.OUT=OUT
a4.MODELS=OUT/'models'
a4.MODELS.mkdir(exist_ok=True)

def xgb():
    return XGBRegressor(n_estimators=200,max_depth=6,learning_rate=.05,
        subsample=.8,colsample_bytree=1.,objective='reg:squarederror',
        tree_method='hist',random_state=42,n_jobs=2,device='cpu')

def main():
    b=pd.read_csv('results/new_dataset/data_10min.csv')
    stamps=pd.to_datetime(b['timestamp'],utc=True,errors='raise').sort_values().reset_index(drop=True)
    if stamps.duplicated().any(): raise ValueError('Duplicate observation timestamps')
    cut=stamps.iloc[int(len(stamps)*.7)]
    config={'split_rule':'first 70% of time-grid rows; train targets strictly before cutoff; test inputs at or after cutoff',
            'cutoff_utc':str(cut),'cutoff_taipei':str(cut.tz_convert('Asia/Taipei')),
            'features':F,'horizons_min':H,'validation':False,'neural_batch_size':a4.BATCH,
            'neural_epochs':a4.EPOCHS,'hyperparameters':'same as D1 A4 comparison; XGB and Delta as previous',
            'note':'No test tuning. Existing D1 predictions used on identical test rows.'}
    (OUT/'split_config.json').write_text(json.dumps(config,indent=2))
    params=json.loads((SOURCE/'model_parameters.json').read_text())
    for n in ['CNN','RNN-LSTM']:
        params[n]['input_scaler']='StandardScaler fit on Lavoisier training partition only'
        params[n]['target_scaler']='StandardScaler fit on Lavoisier training partition only'
    for n in ['XGB','Delta XGBoost']: params[n]['reused']=False
    (OUT/'model_parameters.json').write_text(json.dumps(params,indent=2))
    print('Cutoff (Taipei):',config['cutoff_taipei'],flush=True)
    scores=[]; times=[]; losses=[]; splits=[]
    for h in H:
        d=pd.read_csv(SOURCE/f'{h}min_predictions.csv')
        required=F+['actual_temp','input_time','target_time','scope','same_segment']+ORDER
        missing=set(required)-set(d.columns)
        if missing: raise ValueError(f'Missing columns: {missing}')
        d['input_time']=pd.to_datetime(d.input_time,utc=True,errors='raise')
        d['target_time']=pd.to_datetime(d.target_time,utc=True,errors='raise')
        d=d.sort_values('input_time').reset_index(drop=True)
        if d.input_time.duplicated().any() or not (d.target_time-d.input_time==pd.Timedelta(minutes=h)).all():
            raise ValueError('Invalid time alignment')
        if not np.isfinite(d[F+['actual_temp']+ORDER].to_numpy(float)).all(): raise ValueError('Non-finite data')
        tr=d[d.target_time<cut].copy()
        te=d[d.input_time>=cut].copy()
        if tr.empty or te.empty: raise ValueError('Empty train/test')
        assert tr.target_time.max()<te.input_time.min()
        splits.append(dict(horizon_min=h,train_samples=len(tr),test_samples=len(te),excluded_cross_boundary=len(d)-len(tr)-len(te),train_last_target=str(tr.target_time.max()),test_first_input=str(te.input_time.min())))
        print(f'Horizon {h}: train={len(tr)}, test={len(te)}, excluded={len(d)-len(tr)-len(te)}',flush=True)
        x=tr[F].to_numpy(np.float32); y=tr.actual_temp.to_numpy(np.float32); xt=te[F].to_numpy(np.float32)
        local={'Persistence':te.server_temp.to_numpy()}
        ests=a4.estimators(); ests.update({'XGB':xgb(),'Delta XGBoost':xgb()})
        for name,est in ests.items():
            print('Training local',name,h,flush=True)
            yy=y-x[:,0] if name=='Delta XGBoost' else y
            start=time.perf_counter(); est.fit(x,yy); elapsed=time.perf_counter()-start
            pred=est.predict(xt)
            if name=='Delta XGBoost': pred=pred+xt[:,0]
            local[name]=pred
            path=a4.MODELS/f'{name}_{h}min.joblib'; joblib.dump(est,path)
            times.append(dict(model=name,horizon_min=h,training_samples=len(tr),training_seconds=elapsed,model_path=str(path)))
        for name in ['CNN','RNN-LSTM']:
            local[name],elapsed,path,logs=a4.neural(name,x,y,xt,h)
            times.append(dict(model=name,horizon_min=h,training_samples=len(tr),training_seconds=elapsed,model_path=str(path)))
            losses.extend(logs)
        flags=te.same_segment.astype(str).str.lower().map({'true':True,'false':False})
        if flags.isna().any(): raise ValueError('Invalid scope flags')
        masks={'all':np.ones(len(te),dtype=bool),'higher':((te.scope=='higher')&flags).to_numpy(),'lower':((te.scope=='lower')&flags).to_numpy()}
        out=te[['input_time','target_time','actual_temp','scope','same_segment']+F].copy()
        for name in ORDER:
            out[f'D1__{name}']=te[name].to_numpy(); out[f'Lavoisier__{name}']=local[name]
        out.to_csv(OUT/f'{h}min_predictions.csv',index=False)
        for scope,mask in masks.items():
            if not mask.any():
                print(f'No test rows for {scope}, {h} min; omitted.',flush=True); continue
            actual=te.actual_temp.to_numpy()[mask]
            for name in ORDER:
                for source,pred in [('D1',te[name].to_numpy()),('Lavoisier',np.asarray(local[name]))]:
                    scores.append(dict(training_source=source,scope=scope,horizon_min=h,model=name,test_samples=int(mask.sum()),**a4.metric(actual,pred[mask])))
        pd.DataFrame(scores).to_csv(OUT/'model_metrics.csv',index=False)
        pd.DataFrame(times).to_csv(OUT/'training_summary.csv',index=False)
        pd.DataFrame(losses).to_csv(OUT/'neural_training_loss.csv',index=False)
        pd.DataFrame(splits).to_csv(OUT/'split_summary.csv',index=False)
        gc.collect()
    r=pd.DataFrame(scores)
    key=['scope','horizon_min','model']
    p=r.pivot(index=key,columns='training_source',values='MAE').reset_index()
    p['MAE_improvement_pct']=100*(p.D1-p.Lavoisier)/p.D1.replace(0,np.nan)
    p.to_csv(OUT/'matched_mae_comparison.csv',index=False)
    avg=r.groupby(['scope','training_source','model'],as_index=False)[['MAE','RMSE','Max_Error','Bias']].mean()
    avg.to_csv(OUT/'average_metrics.csv',index=False)
    for scope in r.scope.unique():
        for m in ['MAE','RMSE','Max_Error','Bias']:
            sub=avg[avg.scope==scope]
            plt.figure(figsize=(12,6)); sns.barplot(data=sub,x='model',y=m,hue='training_source',order=ORDER,errorbar=None)
            plt.xticks(rotation=35,ha='right'); plt.ylabel(f'{m} (°C)'); plt.title(f'Matched holdout — {scope} — mean across horizons'); a4.savefig(f'{scope}_average_{m}.png')
        for h in H:
            sub=r[(r.scope==scope)&(r.horizon_min==h)]
            if sub.empty: continue
            plt.figure(figsize=(12,5)); sns.barplot(data=sub,x='model',y='MAE',hue='training_source',order=ORDER,errorbar=None)
            plt.xticks(rotation=35,ha='right'); plt.ylabel('MAE (°C)'); plt.title(f'Matched holdout — {scope} — {h} min'); a4.savefig(f'{scope}_{h}min_MAE.png')
    print('\nSplit summary:'); print(pd.DataFrame(splits).to_string(index=False))
    print('\nMatched test average MAE:'); print(avg[avg.scope=='all'].pivot(index='model',columns='training_source',values='MAE').sort_values('Lavoisier').round(4).to_string())
    print('Completed:',OUT)

if __name__=='__main__': main()
