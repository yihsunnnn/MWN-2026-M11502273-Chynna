"""A5 extension: A4 model families, matched four-feature CPU-temperature forecasting.
Run from Temperature_Prediction_A5. No Lavoisier fitting or tuning.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import gc, json, time, platform, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

F=['server_temp','cpu_usage','power','fan_rpm']
H=[10,20,30,40]
TRAIN=Path('data/processed/public')
TEST=Path('results/new_dataset')
OUT=Path('results/a4_model_comparison')
MODELS=OUT/'models'
MODELS.mkdir(parents=True,exist_ok=True)
SEED=42
THREADS=2
EPOCHS=5
BATCH=4096
ORDER=['Persistence','LR','PR','LaR','RR','CNN','RNN-LSTM','XGB','LGBM','RF','DT','Delta XGBoost']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(4,32,1),nn.ReLU(),nn.Conv1d(32,16,1),nn.ReLU(),nn.Flatten(),nn.Linear(16,1))
    def forward(self,x):
        return self.net(x.unsqueeze(-1)).squeeze(-1)

class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.LSTM(4,32,batch_first=True)
        self.head=nn.Linear(32,1)
    def forward(self,x):
        z,_=self.rnn(x.unsqueeze(1))
        return self.head(z[:,-1,:]).squeeze(-1)

def neural(name,x,y,xt,h):
    torch.manual_seed(SEED)
    sx=StandardScaler(); sy=StandardScaler()
    xs=sx.fit_transform(x).astype(np.float32)
    ys=sy.fit_transform(y.reshape(-1,1)).ravel().astype(np.float32)
    net=CNN() if name=='CNN' else LSTM()
    opt=torch.optim.Adam(net.parameters(),lr=0.001,betas=(0.9,0.999),eps=1e-8,weight_decay=0)
    loss_fn=nn.MSELoss()
    loader=DataLoader(TensorDataset(torch.from_numpy(xs),torch.from_numpy(ys)),batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED))
    logs=[]; start=time.perf_counter()
    for epoch in range(EPOCHS):
        net.train(); total=0.; count=0
        for a,b in loader:
            opt.zero_grad(); loss=loss_fn(net(a),b); loss.backward(); opt.step()
            total+=loss.item()*len(a); count+=len(a)
        logs.append({'model':name,'horizon_min':h,'epoch':epoch+1,'train_standardized_mse':total/count})
        print(name,h,'epoch',epoch+1,'loss',total/count,flush=True)
    elapsed=time.perf_counter()-start
    net.eval()
    with torch.no_grad():
        p=net(torch.from_numpy(sx.transform(xt).astype(np.float32))).numpy()
    p=sy.inverse_transform(p.reshape(-1,1)).ravel()
    path=MODELS/f'{name}_{h}min.pt'
    torch.save(net.state_dict(),path)
    joblib.dump({'input_scaler':sx,'target_scaler':sy,'features':F},MODELS/f'{name}_{h}min_scalers.joblib')
    return p,elapsed,path,logs

def estimators():
    return {
      'LR':Pipeline([('scale',StandardScaler()),('reg',LinearRegression(fit_intercept=True))]),
      'PR':Pipeline([('scale',StandardScaler()),('poly',PolynomialFeatures(degree=2,include_bias=False)),('reg',LinearRegression(fit_intercept=True))]),
      'LaR':Pipeline([('scale',StandardScaler()),('reg',Lasso(alpha=0.01,max_iter=5000,tol=1e-4,selection='cyclic'))]),
      'RR':Pipeline([('scale',StandardScaler()),('reg',Ridge(alpha=1.0,solver='auto',tol=1e-4))]),
      'LGBM':lgb.LGBMRegressor(objective='regression',n_estimators=200,learning_rate=0.05,num_leaves=31,max_depth=-1,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=1.0,random_state=SEED,n_jobs=THREADS,verbosity=-1,deterministic=True,force_col_wise=True),
      'RF':RandomForestRegressor(n_estimators=50,max_depth=12,min_samples_leaf=5,max_features=1.0,bootstrap=True,max_samples=0.5,criterion='squared_error',random_state=SEED,n_jobs=THREADS),
      'DT':DecisionTreeRegressor(max_depth=12,min_samples_leaf=5,criterion='squared_error',splitter='best',random_state=SEED)
    }

def metric(y,p):
    e=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    if not np.isfinite(e).all(): raise ValueError('Nonfinite predictions')
    return dict(MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),Max_Error=np.abs(e).max(),Bias=e.mean())

def savefig(name):
    plt.tight_layout(); plt.savefig(OUT/name,dpi=200,bbox_inches='tight'); plt.close()

def main():
    configs={name:est.get_params(deep=True) for name,est in estimators().items()}
    for name in ['CNN','RNN-LSTM']:
        net=CNN() if name=='CNN' else LSTM()
        configs[name]={'architecture':str(net),'trainable_parameters':sum(p.numel() for p in net.parameters()),'sequence_length':1,'epochs':EPOCHS,'batch_size':BATCH,'optimizer':'Adam','learning_rate':0.001,'betas':[0.9,0.999],'eps':1e-8,'weight_decay':0,'loss':'MSE','input_scaler':'StandardScaler fit on D1 only','target_scaler':'StandardScaler fit on D1 only','shuffle':True,'seed':SEED,'device':'cpu'}
    for name,path in [('XGB','results/training/model_parameters.json'),('Delta XGBoost','results/delta_training/model_parameters.json')]:
        configs[name]={'reused':True,'parameters':json.loads(Path(path).read_text()),'target':'absolute temperature' if name=='XGB' else 'temperature change'}
    configs['Persistence']={'formula':'T_hat(t+h)=T(t)','training':False}
    with open(OUT/'model_parameters.json','w') as f: json.dump(configs,f,indent=2,default=str)
    with open(OUT/'environment.json','w') as f: json.dump({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'lightgbm':lgb.__version__,'torch':torch.__version__,'seed':SEED,'threads':THREADS},f,indent=2)
    scores=[]; times=[]; history=[]
    sns.set_theme(style='whitegrid')
    for h in H:
        print('\nHorizon',h,flush=True)
        # Exact same source rows as previous A5 model training.
        d=pd.read_csv(TRAIN/f'D1_train_{h}min.csv',usecols=F+['target_temp'],dtype=np.float32).replace([np.inf,-np.inf],np.nan).dropna()
        x=d[F].to_numpy(dtype=np.float32); y=d.target_temp.to_numpy(dtype=np.float32)
        t=pd.read_csv(TEST/f'{h}min_predictions.csv')
        required=F+['actual_temp','Persistence','Original XGBoost','Delta XGBoost']
        if t.empty or not np.isfinite(t[required].to_numpy(dtype=float)).all(): raise ValueError('Invalid existing test data')
        t['same_segment']=t.same_segment.astype(str).str.lower().map({'true':True,'false':False})
        if t.same_segment.isna().any(): raise ValueError('Invalid segment flags')
        t['XGB']=t['Original XGBoost']
        xt=t[F].to_numpy(dtype=np.float32)
        for name,est in estimators().items():
            print('Training',name,'samples',len(x),flush=True)
            start=time.perf_counter(); est.fit(x,y); elapsed=time.perf_counter()-start
            t[name]=est.predict(xt)
            path=MODELS/f'{name}_{h}min.joblib'; joblib.dump(est,path)
            times.append(dict(model=name,horizon_min=h,training_samples=len(x),training_seconds=elapsed,model_path=str(path)))
            del est; gc.collect()
        for name in ['CNN','RNN-LSTM']:
            t[name],elapsed,path,logs=neural(name,x,y,xt,h)
            times.append(dict(model=name,horizon_min=h,training_samples=len(x),training_seconds=elapsed,model_path=str(path)))
            history.extend(logs); gc.collect()
        for scope in ['all','higher','lower']:
            q=t if scope=='all' else t[(t.scope==scope)&t.same_segment]
            if q.empty: raise ValueError('Empty scope')
            for name in ORDER:
                scores.append(dict(scope=scope,horizon_min=h,model=name,test_samples=len(q),**metric(q.actual_temp,q[name])))
        t.to_csv(OUT/f'{h}min_predictions.csv',index=False)
        pd.DataFrame(scores).to_csv(OUT/'model_metrics.csv',index=False)
        pd.DataFrame(times).to_csv(OUT/'training_summary.csv',index=False)
        pd.DataFrame(history).to_csv(OUT/'neural_training_loss.csv',index=False)
        del d,x,y,t,xt; gc.collect()
    result=pd.DataFrame(scores)
    for scope in ['all','higher','lower']:
        sub=result[result.scope==scope]
        for m in ['MAE','RMSE','Max_Error','Bias']:
            plt.figure(figsize=(14,6)); sns.barplot(data=sub,x='horizon_min',y=m,hue='model',hue_order=ORDER,errorbar=None)
            plt.ylabel(f'{m} (°C)'); plt.xlabel('Forecast horizon (min)'); plt.title(f'{scope} — {m}'); plt.legend(ncol=3,fontsize=8); savefig(f'{scope}_{m}.png')
        matrix=sub.pivot(index='model',columns='horizon_min',values='MAE').reindex(ORDER)
        plt.figure(figsize=(8,7)); sns.heatmap(matrix,annot=True,fmt='.3f',cmap='YlOrRd'); plt.title(f'{scope} — MAE (°C)'); savefig(f'{scope}_mae_heatmap.png')
    avg=result.groupby(['scope','model'],as_index=False)[['MAE','RMSE','Max_Error','Bias']].mean()
    avg.to_csv(OUT/'average_metrics.csv',index=False)
    print(result.pivot(index=['scope','horizon_min'],columns='model',values='MAE').reindex(columns=ORDER).round(4).to_string())
    print('Completed:',OUT)

if __name__=='__main__': main()
