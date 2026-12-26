"""Replay captured brief replies through production and candidate lane modules."""
import copy, hashlib, importlib.util, json, os, sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
import sg_lane_slim as candidate
import sg_lane_policy as policy
spec=importlib.util.spec_from_file_location('production_lane',root/'sg_lane_slim.original.py')
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
assert baseline.guard_status(force=True)['verified'], 'Production guard is unavailable'
assert candidate.guard_status(force=True)['verified'], 'Candidate legacy guard is unavailable'
assert policy.status(force=True)['verified'], 'New checked policy guard is unavailable'
encode=lambda value:json.dumps(value,ensure_ascii=False,separators=(',',':'))
try:
    import tiktoken
    tokenizer=tiktoken.get_encoding('cl100k_base')
except Exception:
    tokenizer=None
rows=[]
for tool,file in [('chat_roster','roster_live.private.json'),('chat_coord_topics','topics_live.private.json')]:
    original=json.loads((root/file).read_text())
    for scenario in ('first','repeat','changed','urgent','second_agent','anonymous'):
        obj=copy.deepcopy(original)
        if scenario=='changed':
            if tool=='chat_roster':obj['agent_lifecycle_policy']['instruction']+=' Updated owner rule.'
            else:obj['policy']+=' Updated owner rule.'
        if scenario=='urgent':obj['summary']='URGENT: pause this mutation and read the current directive.'
        scope='' if scenario=='anonymous' else 'named-agent-b' if scenario=='second_agent' else 'named-agent-a'
        texts=[]
        for module in (baseline,candidate):
            module.HOLDS=module.Holds(900,clock=lambda:1000.0)
            if scenario!='first':
                for _ in range(2):module.slim_block(tool,encode(original),scope='named-agent-a')
            raw=encode(obj)
            texts.append(module.slim_block(tool,raw,scope=scope) or raw)
        before,after=(len(text.encode()) for text in texts)
        row={'tool':tool,'scenario':scenario,'raw_bytes':len(encode(obj).encode()),'production_bytes':before,
             'candidate_bytes':after,'saved_bytes':before-after,'saved_percent':round((before-after)*100/before,2),
             'input_sha256':hashlib.sha256(encode(obj).encode()).hexdigest()}
        if tokenizer:
            row.update(production_cl100k_tokens=len(tokenizer.encode(texts[0])),candidate_cl100k_tokens=len(tokenizer.encode(texts[1])))
        rows.append(row)
report={'scope':'Claude/compact lane JSON bodies only; standard lane and all laptop/header text unchanged',
        'tokenizer':'cl100k_base' if tokenizer else None,'baseline_sha256':hashlib.sha256((root/'sg_lane_slim.original.py').read_bytes()).hexdigest(),
        'candidate_sha256':hashlib.sha256((root/'sg_lane_slim.py').read_bytes()).hexdigest(),'policy_guard':policy.status(),
        'rows':rows,'join_sync':{'baseline_client_calls':2,'candidate_client_calls':1,'internal_handlers':2,
        'scope':'agent_coord_mode(sync=true) folds a public, non-consuming chat_catchup into its reply; not a reduction in backend handler work'}}
(root/'payload_measurements.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
