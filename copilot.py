import json,sqlite3
from collections import Counter
from typing import Literal
import pandas as pd
import joblib
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from features import build_features
from common import OUT,report,table
from rag_assistant import PolicyIndex,context,POL
from validation import validated
from llm_client import reset
class RetentionBrief(BaseModel):
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str

def build_brief(subscriber_id):
    """Read database facts, independently score, retrieve and validate a brief."""
    with sqlite3.connect('data/tataplay.db') as db:
        s=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?',db,params=[subscriber_id]);r=pd.read_sql_query('SELECT * FROM recharges WHERE subscriber_id=?',db,params=[subscriber_id]);q=db.execute("SELECT s.tenure_months, COALESCE(SUM(CASE WHEN r.status='failed' THEN 1 ELSE 0 END),0) FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND date(r.recharge_date) BETWEEN '2025-10-01' AND '2026-03-31' WHERE s.subscriber_id=? GROUP BY s.subscriber_id",[subscriber_id]).fetchone()
    tenure,failed=map(int,q);x=build_features(s,r);assert int(x.n_failed_6m.iloc[0])==failed;prob=float(priority.loc[subscriber_id,'churn_probability']);score=float(model.predict_proba(x)[:,1][0]);assert round(prob,4)==round(score,4);band='High' if prob>=.4 else 'Medium' if prob>=.2 else 'Low';segment=segments.loc[subscriber_id,'segment_name'];facts=dict(subscriber_id=subscriber_id,risk_band=band,tenure_months=tenure,failed_recharges_6m=failed,segment=segment);hits=index.retrieve(f'retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges');user='FACTS:\n'+'\n'.join(f'{k}: {v}' for k,v in facts.items())+'\n\nPOLICY CONTEXT:\n'+context(hits);expected=('Offer an auto-renew setup call and a 7 day grace extension.' if failed>=3 else 'Offer a loyalty discount of 15 percent on the next three recharges.' if tenure>=12 else 'Offer a free add-on pack for 2 months.') if band=='High' else 'No retention offer applies; keep monitoring the account.'
    def check(rec):
        """Check identity, band, retrieved source and rule."""
        if rec.subscriber_id!=subscriber_id or rec.risk_band!=band or rec.policy_source not in POL or rec.policy_source not in [h['source'] for h in hits] or rec.policy_source!='retention_offers_policy.txt' or rec.recommended_action!=expected:raise ValueError('Brief contradicts input facts or policy rule')
    rec,attempts,_=validated([{'role':'system','content':'RETENTION BRIEF. Reply with one JSON object only and use only the policy context.'},{'role':'user','content':user}],PydanticOutputParser(pydantic_object=RetentionBrief),check);return {'facts':facts,'churn_probability':prob,'rescored_probability':score,'status':'valid' if rec else 'manual_review','attempts':attempts,'brief':rec.model_dump() if rec else None}

def run():
    """Load shared inputs and produce all fifteen briefs."""
    global model,priority,segments,index
    model=joblib.load(OUT/'churn_model.joblib');priority=pd.read_csv(OUT/'retention_priority.csv').set_index('subscriber_id');segments=pd.read_csv(OUT/'segments.csv').set_index('subscriber_id');index=PolicyIndex();reset();rows=[build_brief(s) for s in priority.index];valid=[r for r in rows if r['brief']];(OUT/'retention_briefs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));report('D_briefs',[f'Valid briefs {len(valid)}/{len(rows)}; risk bands {dict(Counter(r["facts"]["risk_band"] for r in rows))}; actions {dict(Counter(r["brief"]["recommended_action"] for r in valid))}.',table(pd.DataFrame([r['facts']|{'action':r['brief']['recommended_action'] if r['brief'] else 'manual_review'} for r in rows])), '| Condition | Rule |\n|---|---|\n| High, failed ≥3 | Setup call and 7 day grace |\n| High, failed <3, tenure ≥12 | 15 percent loyalty discount |\n| Other High | Free add-on for 2 months |\n| Medium or Low | No offer |','Offers require human approval and prior-offer/coupon eligibility checks not available in this dataset.'])
if __name__=='__main__':run()
