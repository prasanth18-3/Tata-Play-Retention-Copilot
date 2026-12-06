import json
from langchain_core.exceptions import OutputParserException
from llm_client import call_llm

def validated(messages,parser,check=None):
    """Parse and validate up to three replies, preserving first failure."""
    messages=list(messages);failure=None
    for attempt in range(1,4):
        reply=call_llm(messages)
        try:
            record=parser.invoke(reply)
            if check:check(record)
            return record,attempt,failure
        except (OutputParserException,ValueError) as e:
            if attempt==1:
                try:
                    obj=json.loads(reply)
                    failure='urgency' if obj.get('urgency')==7 else 'category' if obj.get('category')=='Billing Issue' else 'schema/consistency'
                except (ValueError,AttributeError):failure='unreadable' if messages[-1]['content'].strip()=='...' else 'invalid JSON'
            messages.extend([{'role':'assistant','content':reply},{'role':'user','content':'VALIDATION ERROR: '+str(e)}])
    return None,3,failure
