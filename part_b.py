import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from features import NUM,CAT,build_features
from common import OUT,table,report

def pipeline(model,leak=False):
    """Return unfitted preprocessing and estimator."""
    n=NUM+(['next_cycle_recharge_inr'] if leak else []);c=CAT+(['closure_request_logged'] if leak else [])
    return make_pipeline(ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),n),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),c)]),model)

def metrics(y,p):
    """Classification metrics and business cost."""
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel();return dict(TN=tn,FP=fp,FN=fn,TP=tp,accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),F1=f1_score(y,p,zero_division=0),cost=1200*fn+300*fp)

d=build_features(pd.read_csv('data/clean/subscribers.csv'),pd.read_csv('data/clean/recharges.csv')); y=d.churned;trainval,te=train_test_split(d,test_size=.2,stratify=y,random_state=42);tr,va=train_test_split(trainval,test_size=.25,stratify=trainval.churned,random_state=42)
notes=['Decision: prioritise proactive retention; retention desk contacts likely churners with eligible offers. Target churned is a binary category for April 2026. False negative costs INR 1,200 and false positive INR 300.',f'Churn {y.sum()}/{len(y)} ({y.mean():.2%}); missing recency {d.recency_days.isna().sum()}.',table(pd.DataFrame([{'set':n,'rows':len(z),'churners':z.churned.sum()} for n,z in [('train',tr),('validation',va),('test',te)]])),'Training fits preprocessors and models; validation selects thresholds and model; test is used once after selection. Closure request and next-cycle recharge are future information, excluded except from the deliberate leakage experiment.']
rows=[]
for leak in [True,False]:
    m=pipeline(RandomForestClassifier(n_estimators=100,random_state=42),leak).fit(tr,tr.churned);rows.append({'leakage':leak,**metrics(va.churned,m.predict(va))})
notes.extend([table(pd.DataFrame(rows)),'Leaky features reveal outcomes unavailable on March 31. Their apparent performance cannot be deployed prospectively.'])
models={'logistic':LogisticRegression(max_iter=1000),'tree':DecisionTreeClassifier(random_state=42),'forest':RandomForestClassifier(n_estimators=100,random_state=42)}; rows=[{'model':'majority',**metrics(va.churned,np.zeros(len(va),dtype=int))}]
for name,model in models.items():
    m=pipeline(model).fit(tr,tr.churned); rows.append({'model':name,'train_accuracy':m.score(tr,tr.churned),**metrics(va.churned,m.predict(va))})
    if name=='logistic':
        pre=m[0]; num=pre.named_transformers_['num']; a=pre.transform(tr);a=a.toarray() if hasattr(a,'toarray') else a;assert not np.isnan(a).any();notes.append(f'Preprocessing columns {a.shape[1]}, median age {num[0].statistics_[1]}, training tenure mean {num[1].mean_[0]:.2f}, full tenure mean {d.tenure_months.mean():.2f}. Sampling changes the training mean; test information must not affect it.')
notes.append(table(pd.DataFrame(rows)));depth=[]
for k in range(1,11):
    m=pipeline(DecisionTreeClassifier(max_depth=k,random_state=42)).fit(tr,tr.churned);depth.append({'depth':k,'train_accuracy':m.score(tr,tr.churned),'validation_F1':f1_score(va.churned,m.predict(va))})
notes.extend([table(pd.DataFrame(depth)),'Deeper trees fit training noise and widen the generalisation gap. Greedy local splits can create overly specific leaves.'])
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42);grids={'logistic':{'logisticregression__C':[.01,.1,1,10,100]},'forest':{'randomforestclassifier__n_estimators':[50,100,150],'randomforestclassifier__max_depth':[3,4,5,6,8],'randomforestclassifier__max_features':[3,4,5]}};best={};curves=[];summary=[]
for name,grid in grids.items():
    search=GridSearchCV(pipeline(models[name]),grid,cv=cv,scoring='f1',n_jobs=-1).fit(tr,tr.churned);m=search.best_estimator_;prob=m.predict_proba(va)[:,1];curve=[{'model':name,'threshold':round(t,2),**metrics(va.churned,prob>=t)} for t in np.arange(10,91,5)/100];choice=min(curve,key=lambda x:x['cost']);best[name]=(m,choice);curves+=curve;summary.append({'model':name,'params':str(search.best_params_),'combinations':len(search.cv_results_['params']),'CV_fits':5*len(search.cv_results_['params']),'CV_F1':search.best_score_,'CV_std':search.cv_results_['std_test_score'][search.best_index_]})
selected=min(best,key=lambda n:best[n][1]['cost']);notes.extend(['### Cross validation',table(pd.DataFrame(summary)),f"{min(summary,key=lambda x:x['CV_std'])['model']} has the lower fold standard deviation; consistency reduces dependence on a particular split.",'### Validation threshold curves',table(pd.DataFrame(curves)),f'Selected {selected} by minimum validation cost before examining test outcomes. Logistic regression has directional coefficients and is easier to explain. Forests can capture nonlinear interactions but need feature-importance explanations. The selection prioritises business cost over raw accuracy.'])
rows=[]
for name,(m,c) in best.items():
    prob=m.predict_proba(te)[:,1];rows.append({'model':name,'threshold':c['threshold'],**metrics(te.churned,prob>=c['threshold'])})
notes.extend(['### Test evaluation',table(pd.DataFrame(rows)),f'No action: INR {1200*te.churned.sum()}; offer all: INR {300*(len(te)-te.churned.sum())}.'])
for name,(m,c) in best.items():
    v=m[-1].feature_importances_ if name=='forest' else m[-1].coef_[0]; imp=pd.DataFrame({'feature':m[0].get_feature_names_out(),'value':v});notes.append(table(imp.sort_values('value',ascending=False).head(5) if name=='forest' else imp[imp.feature.str.contains('support_calls_90d|tenure_months|n_failed_6m')]))
notes.append('Support calls indicate friction; long tenure indicates loyalty; failed payments indicate payment friction. Forest importance is association, not a causal effect.')
m,c=best[selected];joblib.dump(m,OUT/'churn_model.joblib');prob=m.predict_proba(te)[:,1];assert np.array_equal(prob,joblib.load(OUT/'churn_model.joblib').predict_proba(te)[:,1]);pd.DataFrame({'subscriber_id':te.subscriber_id,'churn_probability':prob,'churned':te.churned}).to_csv(OUT/'test_scores.csv',index=False);notes.append('Reloaded probabilities match exactly. No imputer, scaler, encoder or threshold search saw test rows. Order: train / cross-validation → validation cost → model selection → test.');report('B',notes)
