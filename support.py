import json
from collections import Counter
from typing import Literal
import pandas as pd
import mock_llm
from pydantic import BaseModel,Field,ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from llm_client import call_llm,prompt_call,reset,stats
from validation import validated
from common import OUT,table,report
class TicketRecord(BaseModel):
    subscriber_id:str|None
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool

def run():
    """Run client demonstrations, classification and extraction."""
    notes=[];msgs=[{'role':'user','content':'What is my name?'}];payload={'model':'openai/gpt-4o-mini','messages':msgs};headers={'Authorization':'Bearer offline'}
    for url,h in [(mock_llm.URL,{}),('invalid',headers)]:
        reset();notes.append(f'HTTP demonstration: {mock_llm.post(url,headers=h,json=payload).status_code}')
    reset();notes.append('Truncation: '+mock_llm.post(mock_llm.URL,headers=headers,json={**payload,'max_tokens':3}).json()['choices'][0]['finish_reason']);reset();notes.append(call_llm(msgs));reset();notes.append(call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Hello Asha.'},*msgs]));reset()
    for _ in range(30):call_llm(msgs)
    notes.append(f'30-call demo: {stats.copy()}. Live mode uses LLM_MODE=live and LLM_API_KEY from environment; offline is default.')
    d=pd.read_csv('data/raw/tickets.csv');read=d[d.text!='...'].copy();examples=pd.read_csv('data/raw/few_shot_examples.csv');strong='TICKET CLASSIFIER. You are a support analyst. Classify the primary intent into billing, signal, plan_change, cancellation. Return only the label; do not create new labels.';few=strong+'\n'+'\n'.join(f'Ticket: {r.text}\nLabel: {r.label}' for r in examples.itertuples());rows=[]
    for name,system in [('weak','TICKET CLASSIFIER. Classify the ticket.'),('zero_shot',strong),('few_shot',few)]:
        reset();chain=ChatPromptTemplate.from_messages([('system',system),('human','{ticket}')])|prompt_call|StrOutputParser();read[name]=[chain.invoke({'ticket':t}) for t in read.text];rows.append({'prompt':name,'valid':read[name].isin(mock_llm.LABELS).sum(),'correct':read[name].eq(read.true_category).sum(),'accuracy':read[name].eq(read.true_category).mean(),'retries':stats['retries']})
    read[['ticket_id','true_category','zero_shot','few_shot']].to_csv(OUT/'ticket_classification.csv',index=False);notes.extend([table(pd.DataFrame(rows)),table(read[read.few_shot!=read.true_category][['ticket_id','text','true_category','few_shot']]),'Mixed intents confuse the classifier. Add contrastive examples and prioritise requested action rather than incidental context. Reasoning prompts may help complex multi-step decisions but cost more tokens. This fixed-label task does not require them.']);base=dict(subscriber_id=None,category='billing',urgency='3',wants_refund=False);notes.append(f'Coercion: {TicketRecord(**base).urgency} (int).')
    for change in [{'urgency':9},{'category':'refund'}]:
        try:TicketRecord(**(base|change))
        except ValidationError as e:notes.append(str([(v['loc'],v['type']) for v in e.errors()]))
    parser=PydanticOutputParser(pydantic_object=TicketRecord);prompt=ChatPromptTemplate.from_messages([('system','TICKET EXTRACTOR. Extract ticket fields. {format}'),('human','{ticket}')]).partial(format=parser.get_format_instructions());reset();counts=Counter();fails=Counter();refund=null=0
    with (OUT/'ticket_extractions.jsonl').open('w') as f:
        for row in d.itertuples():
            messages=[{'role':{'system':'system','human':'user'}[m.type],'content':m.content} for m in prompt.invoke({'ticket':row.text}).to_messages()];rec,n,fail=validated(messages,parser);status='valid' if rec else 'manual_review';counts['first' if rec and n==1 else 'retry' if rec else status]+=1
            if fail:fails[fail]+=1
            if rec:refund+=rec.wants_refund;null+=rec.subscriber_id is None
            f.write(json.dumps(dict(ticket_id=row.ticket_id,status=status,attempts=n,record=rec.model_dump() if rec else None))+'\n')
    notes.append(f'Extraction outcomes: {dict(counts)}; first failures: {dict(fails)}; rate limits: {stats["retries"]}; refund: {refund}; null subscriber ID: {null}. Manual review routes unreadable records to a human queue without inventing fields.');report('D_support',notes)
if __name__=='__main__':run()
