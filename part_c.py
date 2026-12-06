import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,r2_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.pipeline import make_pipeline
from common import OUT,table,report
s=pd.read_csv('data/clean/subscribers.csv');cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr'];sc=StandardScaler();x=sc.fit_transform(s[cols]);rows=[];models={}
for k in range(2,9):
    m=KMeans(n_clusters=k,n_init=10,random_state=42).fit(x);models[k]=m;rows.append({'K':k,'inertia':m.inertia_,'silhouette':silhouette_score(x,m.labels_)})
notes=[table(pd.DataFrame(rows)),'K=4 balances diminishing inertia gains, silhouette and business interpretability. More centroids cannot increase the optimal inertia, while K=2 separates broad groups well. Neither metric alone identifies actionable segments.'];m=models[4];s['segment_id']=m.labels_;profile=s.groupby('segment_id').agg(size=('subscriber_id','size'),tenure=('tenure_months','mean'),hours=('hours_watched_per_week','mean'),recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean'));premium=profile.recharge.idxmax();risk=profile.churn_rate.idxmax();names={premium:'Premium',risk:'At-Risk'};remaining=profile.loc[~profile.index.isin(names)].sort_values('recharge');names.update({i:n for i,n in zip(remaining.index,['Budget-Conscious','Loyal Family'])});s['segment_name']=s.segment_id.map(names);profile['name']=profile.index.map(names);profile['action']=profile.name.map({'Premium':'Protect service quality','At-Risk':'Proactive onboarding','Budget-Conscious':'Offer suitable low-cost packs','Loyal Family':'Suggest relevant bundles'});notes.extend([table(profile.reset_index()),'Cluster IDs have no inherent order. Churn labels describe clusters only.']);new=sc.transform(pd.DataFrame([[4,15,520]],columns=cols))[0];dist=np.sqrt(((m.cluster_centers_-new)**2).sum(axis=1));assert dist.argmin()==m.predict([new])[0];notes.extend([f'Scaled new subscriber: {new.tolist()}; nearest: {names[dist.argmin()]} (agrees with predict).',table(pd.DataFrame({'segment':list(range(4)),'distance':dist}))]);s[['subscriber_id','segment_id','segment_name']].to_csv(OUT/'segments.csv',index=False)
v=['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched'];corr=s[v].corr();notes.extend([table(corr.rename_axis('feature').reset_index()),table(pd.DataFrame([{'pair':f'{a} / {b}','correlation':corr.loc[a,b]} for i,a in enumerate(v) for b in v[i+1:] if abs(corr.loc[a,b])>.9]))]);f=['monthly_recharge_inr','tenure_months',*v,'support_calls_90d'];stay=s[s.churned==0];xt,xs,yt,ys=train_test_split(stay[f],stay.next_cycle_recharge_inr,test_size=.2,random_state=42);notes.append(f'Spend split: {len(xt)} / {len(xs)}.');rows=[];fits={}
for name,model in [('linear',LinearRegression()),('ridge',Ridge()),('lasso',Lasso(max_iter=10000))]:
    p=make_pipeline(StandardScaler(),model);alpha=None
    if name=='linear': cv=cross_val_score(p,xt,yt,cv=5,scoring='r2').mean();p.fit(xt,yt)
    else:
        g=GridSearchCV(p,{f'{name}__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},cv=5,scoring='r2').fit(xt,yt);p=g.best_estimator_;cv=g.best_score_;alpha=g.best_params_[f'{name}__alpha']
    fits[name]=p;pred=p.predict(xs);rows.append({'model':name,'alpha':alpha,'CV_R2':cv,'test_R2':r2_score(ys,pred),'MAE':mean_absolute_error(ys,pred),'RMSE':np.sqrt(mean_squared_error(ys,pred))})
notes.extend([table(pd.DataFrame(rows)),f'Lasso zero coefficients: {[a for a,b in zip(f,fits["lasso"][-1].coef_) if b==0]}. L1 penalty can set redundant features to zero. Correlated variables compete to explain the same variation.']);st={}
for name,model in [('linear',LinearRegression()),('ridge',Ridge(alpha=30))]:
    values=[]
    for k in range(5):
        sample=xt.sample(frac=.8,random_state=k);p=make_pipeline(StandardScaler(),model).fit(sample,yt.loc[sample.index]);values.append(p[-1].coef_[f.index('hours_watched_per_week')])
    st[name]=np.std(values,ddof=0)
notes.append(f'Coefficient population standard deviations: {st}. Ridge shrinkage reduces instability; individual correlated coefficients should not be interpreted as causal effects.');p=pd.read_csv(OUT/'test_scores.csv').merge(s[['subscriber_id','segment_name',*f]],on='subscriber_id');p['predicted_next_recharge_inr']=fits['ridge'].predict(p[f]);p['revenue_at_risk_inr']=p.churn_probability*p.predicted_next_recharge_inr;p=p.sort_values('revenue_at_risk_inr',ascending=False).head(15)[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']];p.to_csv(OUT/'retention_priority.csv',index=False);notes.extend([table(p),f'Total revenue at risk INR {p.revenue_at_risk_inr.sum():.2f}; actual churners {p.churned.sum()}/15. This list uses test-set subscribers whose outcomes are already known; it illustrates the method, not a forward-looking evaluation.']);report('C',notes)
