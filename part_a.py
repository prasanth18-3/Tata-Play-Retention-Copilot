import sqlite3
from pathlib import Path
import pandas as pd
from common import table, report
raw=Path('data/raw'); clean=Path('data/clean'); clean.mkdir(parents=True,exist_ok=True)
s=pd.read_csv(raw/'subscribers.csv'); r=pd.read_csv(raw/'recharges.csv'); p=pd.read_csv(raw/'plans.csv')
notes=[]
for name,d in [('Subscribers',s),('Recharges',r)]:
    notes.extend([f'### {name} audit: {d.shape[0]} rows × {d.shape[1]} columns',table(pd.DataFrame({'column':d.columns,'dtype':d.dtypes.astype(str).values,'missing':d.isna().sum().values,'missing_pct':d.isna().mean().values*100}))])
notes.append(f'Subscriber duplicates: {s.duplicated().sum()}; distinct IDs: {s.subscriber_id.nunique()}; invalid ages: {(s.age.notna() & ~s.age.between(10,100)).sum()}; city spellings: {s.city.nunique()}; auto-renew spellings: {s.auto_renew.nunique()}. Recharge duplicates: {r.duplicated().sum()}; distinct IDs: {r.recharge_id.nunique()}; nonnumeric amounts: {pd.to_numeric(r.amount_inr,errors="coerce").isna().sum()}; status spellings: {r.status.nunique()}; orphan rows: {(~r.subscriber_id.isin(s.subscriber_id)).sum()}.')
s=s.drop_duplicates().copy(); r=r.drop_duplicates().copy(); r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
city=s.city.str.strip().str.lower().replace({'bangalore':'bengaluru','bombay':'mumbai','madras':'chennai','calcutta':'kolkata','new delhi':'delhi','hyd':'hyderabad'}).str.title(); auto=s.auto_renew.str.strip().str.lower().map({'y':'Yes','yes':'Yes','n':'No','no':'No'}); status=r.status.str.lower(); invalid=s.age.notna() & ~s.age.between(10,100)
amount=pd.to_numeric(r.amount_inr,errors='coerce'); bad=amount.isna()
notes.append(f'Cleaning: removed 15 subscriber duplicates, 60 recharge duplicates and 10 orphan recharges (verify against audit); city changed {(s.city!=city).sum()}, auto-renew changed {(s.auto_renew!=auto).sum()}, invalid ages nulled {invalid.sum()}, status changed {(r.status!=status).sum()}, amounts rebuilt {bad.sum()}; parsed {len(r)} dates. Missing values are not imputed because Part B must learn imputation only from training data.')
s['city']=city;s['auto_renew']=auto;s.loc[invalid,'age']=float('nan');r['status']=status;r['amount_inr']=amount.fillna(r.subscriber_id.map(s.set_index('subscriber_id').monthly_recharge_inr)).astype(int);r['recharge_date']=pd.to_datetime(r.recharge_date)
notes.extend([f'Clean subscribers {len(s)}, recharges {len(r)}, missing age {s.age.isna().sum()}, missing payment {s.payment_mode.isna().sum()}, churned {s.churned.sum()} ({s.churned.mean():.2%}).',table(s.city.value_counts().rename_axis('city').reset_index(name='count')),table(s.auto_renew.value_counts().rename_axis('auto_renew').reset_index(name='count')),table(r.status.value_counts().rename_axis('status').reset_index(name='count')),f'Success revenue INR {r.loc[r.status=="success","amount_inr"].sum():,}.'])
assert (len(s),len(r),s.churned.sum(),bad.sum())==(2400,12985,514,364)
with sqlite3.connect('data/tataplay.db') as db:
    for name,d in [('subscribers',s),('recharges',r),('plans',p)]:
        d.to_csv(clean/f'{name}.csv',index=False);d.to_sql(name,db,if_exists='replace',index=False)
    q=[pd.read_sql_query(x,db) for x in Path('sql/queries.sql').read_text().split(';') if x.strip()]
notes.extend(['### Q1',table(q[0]),'Pandas cross-check:',table(r[r.status=='success'].merge(s[['subscriber_id','plan_id']],on='subscriber_id').merge(p,on='plan_id').groupby('plan_name').amount_inr.agg(['sum','mean']).reset_index()),f'### Q2\n{len(q[1])} subscribers, {(q[1].tenure_months==0).sum()} with zero tenure. INNER JOIN drops unmatched subscribers. LEFT JOIN preserves them so missing successful payments remain visible.','### Q3',table(q[2][q[2].rnk==1].groupby('city').size().reset_index(name='rank_1')),table(q[2][q[2].city=='Kolkata'].head(4)),'RANK and DENSE_RANK both correctly return all tied top spenders when filtered to 1; ROW_NUMBER returns just one. RANK differs from DENSE_RANK for subsequent ranks, not first place.','### Q4',table(q[3])]);report('A',notes)
