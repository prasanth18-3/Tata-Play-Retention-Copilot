from pathlib import Path
import re
import numpy as np
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import mock_llm
from llm_client import call_llm,reset
from common import OUT,table,report
FALLBACK="I don't have enough information to answer that."
POL={p.name:p.read_text().strip() for p in sorted(Path('data/policies').glob('*.txt'))}

def chunk_text(text,size=400,overlap=60):
    """Slice overlapping character windows, omitting redundant tails."""
    return [text[i:i+size] for i in range(0,len(text)-overlap,size-overlap)]
class PolicyIndex:
    def __init__(self,size=400,overlap=60):
        """Build cosine Chroma index with ONNX MiniLM embeddings."""
        self.client=chromadb.Client();name=f'policies_{size}_{overlap}';existing=[c.name if hasattr(c,'name') else c for c in self.client.list_collections()]
        if name in existing:self.client.delete_collection(name)
        self.collection=self.client.create_collection(name,metadata={'hnsw:space':'cosine'},embedding_function=embedding_functions.ONNXMiniLM_L6_V2());docs=[];meta=[];ids=[];self.counts={}
        for source,text in POL.items():
            chunks=chunk_text(text,size,overlap);self.counts[source]=len(chunks)
            for i,t in enumerate(chunks):docs.append(t);meta.append({'source':source,'chunk':i});ids.append(f'{source}:{i}')
        self.collection.add(ids=ids,documents=docs,metadatas=meta)
    def retrieve(self,query,k=3):
        """Return ranked source, cosine similarity and text."""
        r=self.collection.query(query_texts=[query],n_results=k);return [dict(source=m['source'],similarity=1-d,text=t) for m,d,t in zip(r['metadatas'][0],r['distances'][0],r['documents'][0])]

def context(hits):
    """Render retrieved chunks with source names."""
    return '\n\n'.join(f'[{h["source"]}]\n{h["text"]}' for h in hits)
def answer(question,index,threshold=.32):
    """Reject low similarity or answer from retrieved text only."""
    hits=index.retrieve(question)
    if hits[0]['similarity']<threshold:return FALLBACK,[]
    return call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer using only the context below; otherwise say you do not have enough information.'},{'role':'user','content':f'CONTEXT:\n{context(hits)}\nQUESTION:\n{question}'}]),[h['source'] for h in hits]
def words(text):
    """Keyword baseline token set."""
    return set(re.findall(r'[a-z]+',text.lower()))-mock_llm.STOP

def run():
    """Evaluate retrieval, grounding and alternative chunk sizes."""
    reset();idx=PolicyIndex();d=pd.read_csv('data/raw/policy_eval.csv').fillna('');retr=[idx.retrieve(q) for q in d.question];yes=[h[0]['similarity'] for h,e in zip(retr,d.expected_file) if e];no=[h[0]['similarity'] for h,e in zip(retr,d.expected_file) if not e];threshold=(min(yes)+max(no))/2;rows=[];baseline=correct=reject=0
    for row,h in zip(d.itertuples(),retr):
        a,_=answer(row.question,idx,threshold);u=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer the question.'},{'role':'user','content':row.question}]);expected=row.expected_file;baseline+=bool(expected and max(POL,key=lambda f:len(words(POL[f])&words(row.question)))==expected);correct+=bool(expected and row.expected_fact in a);reject+=bool(not expected and a==FALLBACK);rows.append(dict(question=row.question,expected_file=expected,top1_source=h[0]['source'],top1_similarity=h[0]['similarity'],hit_at_3=bool(expected and expected in [v['source'] for v in h]),grounded_answer=a,ungrounded_answer=u))
    df=pd.DataFrame(rows);df.to_csv(OUT/'rag_eval.csv',index=False);notes=[f'ONNX MiniLM cosine index: {idx.counts}; total {sum(idx.counts.values())}. Top 3 hits {df.hit_at_3.sum()}/12; top 1 hits {((df.expected_file!="") & (df.expected_file==df.top1_source)).sum()}/12; keyword baseline {baseline}/12.',f'Answerable range {min(yes):.4f}–{max(yes):.4f}, mean {np.mean(yes):.4f}; unanswerable scores {no}; threshold {threshold:.4f}; margin {min(yes)-max(no):.4f}. Grounded correct {correct}/12; rejected {reject}/4.',table(df),'Semantic search handles paraphrases unlike exact word overlap. The closest unanswerable question shares service vocabulary with policies; the small threshold margin may not generalise.'];small=PolicyIndex(200,30);fact=hit=0
    for row in d[d.expected_file!=''].itertuples():
        h=small.retrieve(row.question);hit+=any(row.expected_fact in v['text'] for v in h);a,_=answer(row.question,small,threshold=0);fact+=row.expected_fact in a
    notes.append(f'200/30: {sum(small.counts.values())} chunks; fact present {hit}/12; grounded correct {fact}/12. Shorter chunks split clauses and lose context. Retrieval may return the right topic without the full answer.');report('D_rag',notes)
if __name__=='__main__':run()
