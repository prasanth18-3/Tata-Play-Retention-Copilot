import numpy as np
import pandas as pd
NUM=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CAT=['city','plan_id','payment_mode','auto_renew']

def build_features(s,r):
    """Build observation-window features for training or scoring."""
    r=r.copy();r['recharge_date']=pd.to_datetime(r.recharge_date);r=r[r.recharge_date.between('2025-10-01','2026-03-31')];r['success']=r.status.eq('success');r['failed']=r.status.eq('failed')
    counts=r.groupby('subscriber_id')[['success','failed']].sum().rename(columns={'success':'n_success_6m','failed':'n_failed_6m'});last=r[r.success].groupby('subscriber_id').recharge_date.max();counts['recency_days']=(pd.Timestamp('2026-03-31')-last).dt.days
    x=s.merge(counts,on='subscriber_id',how='left');x[['n_success_6m','n_failed_6m']]=x[['n_success_6m','n_failed_6m']].fillna(0);return x.replace({None:np.nan})
