"""Real initialized SG HTTP canary; only sanitized results leave memory.

Two temporary registrations and reads of an empty public topic. No fake urgent
events or private inbox reads. Registration tokens are never printed or saved.
"""
import argparse, datetime, json, urllib.request
from pathlib import Path

def object_from(text, key):
    decoder = json.JSONDecoder()
    for pos, char in enumerate(text):
        if char != '{': continue
        try: obj, _ = decoder.raw_decode(text[pos:])
        except ValueError: continue
        if isinstance(obj, dict) and key in obj: return obj
    raise ValueError('Expected result object missing')

class Session:
    def __init__(self, url):
        self.url, self.seq = url, 0
        self.headers = {'Content-Type':'application/json', 'Accept':'application/json, text/event-stream',
                        'X-SG-Lane':'claude'}
        r, _ = self.post('initialize', {'protocolVersion':'2024-11-05', 'capabilities':{},
                                      'clientInfo':{'name':'sg-claude-isolation-canary','version':'2'}})
        sid = r.headers.get('Mcp-Session-Id')
        if not sid: raise RuntimeError('MCP initialize returned no session')
        self.headers['Mcp-Session-Id'] = sid
    def post(self, method, params):
        self.seq += 1
        payload = {'jsonrpc':'2.0','id':self.seq,'method':method,'params':params}
        r = urllib.request.urlopen(urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                                         headers=self.headers), timeout=15)
        raw = r.read().decode()
        try: root = json.loads(raw)
        except ValueError: root = json.loads(next(x[5:].strip() for x in raw.splitlines() if x.startswith('data:')))
        return r, root
    def tool(self, tool, args, direct=False):
        params = {'name':tool,'arguments':args} if direct else {
            'name':'overlord','arguments':{'mode':'call','tool':tool,'args':args}}
        r, root = self.post('tools/call', params)
        if root.get('error') or root.get('result',{}).get('isError'): raise RuntimeError('MCP operation failed')
        return r.status, '\n'.join(x.get('text','') for x in root.get('result',{}).get('content',[]) if x.get('type')=='text')
    def register(self, agent, enabled=True):
        _, text = self.tool('agent_coord_mode', {'agent_id':agent,'coord_agent_id':agent,'enabled':enabled,
            'history':0,'coord_history':0,'sync':False,'ttl_sec':600,'auto_update':False,'auto_topic':False,
            'note':'Temporary display-cache isolation canary; public reads only.','status':'testing' if enabled else 'done'})
        obj = object_from(text,'ok'); mode = obj.get('mode') or {}
        return {'ok':obj.get('ok') is True,'agent_id':mode.get('agent_id',obj.get('agent_id')),
                'enabled':mode.get('enabled',obj.get('enabled'))}
    def topics(self, agent=None, detail='brief', direct=False):
        args = {'topic':'sg-coord-empty-canary-20261226','detail':detail,'limit':1,'coord_history':0}
        if agent is not None: args['coord_agent_id'] = agent
        http, text = self.tool('chat_coord_topics',args,direct)
        obj = object_from(text,'topics')
        return {'http_status':http,'detail':obj.get('detail'),'topic_count':len(obj.get('topics',[])),
            'body_bytes':len(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()),
            'response_bytes':len(text.encode()),'body_keys':sorted(obj),
            'policy_visible':'policy' in obj or 'coordination_policy' in obj,'held':obj.get('_held',[]),
            'pure_json_prefix':text.lstrip().startswith('{'),
            'full_laptop_header':all(s in text for s in ('PowerShell/CMD/other commands hidden','NEVER run wsl','NO popup or focus-steal'))}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8095/mcp?lane=claude')
    p.add_argument('--node',required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    now=datetime.datetime.now(datetime.timezone.utc); suffix=now.strftime('%Y%m%d-%H%M%S')
    a,b='gpt6-sg-visibility-'+suffix+'-a','gpt6-sg-visibility-'+suffix+'-b'
    named,anonymous=Session(args.url),Session(args.url)
    receipt={'node':args.node,'utc':now.isoformat(),'transport':'initialized MCP HTTP; actual overlord/direct tools',
             'agents':[a,b],'samples':{},'registrations':[],'cleanup':[],
             'urgent_changed_error_validation':'actual gateway-function tests with isolated fixtures; no fake production events'}
    rows=receipt['samples']
    try:
        receipt['registrations'].append(named.register(a))
        rows['a_first']=named.topics(a); rows['a_repeat']=named.topics(a)
        rows['anonymous_after_only_a_first']=named.topics(); rows['anonymous_after_only_a_repeat']=named.topics()
        receipt['registrations'].append(named.register(b))
        rows['b_first']=named.topics(b); rows['b_repeat']=named.topics(b); rows['a_repeat_after_b']=named.topics(a)
        rows['multiplexed_anonymous_first']=named.topics(); rows['multiplexed_anonymous_repeat']=named.topics()
        rows['fresh_anonymous_first']=anonymous.topics(); rows['fresh_anonymous_repeat']=anonymous.topics()
        rows['named_full']=named.topics(b,'full')
        rows['direct_named_repeat']=named.topics(b,direct=True)
        rows['direct_anonymous_first']=anonymous.topics(direct=True); rows['direct_anonymous_repeat']=anonymous.topics(direct=True)
        named.headers['X-SG-Lane']='standard'; rows['standard_opt_out']=named.topics(b)
        named.headers['X-SG-Lane']='claude'
        full=('a_first','b_first','anonymous_after_only_a_first','anonymous_after_only_a_repeat',
              'multiplexed_anonymous_first','multiplexed_anonymous_repeat','fresh_anonymous_first',
              'fresh_anonymous_repeat','direct_anonymous_first','direct_anonymous_repeat','named_full','standard_opt_out')
        held=('a_repeat','b_repeat','a_repeat_after_b','direct_named_repeat')
        receipt['checks']={**{k+'_visible':rows[k]['policy_visible'] for k in full},
                           **{k+'_held':not rows[k]['policy_visible'] and 'policy' in rows[k]['held'] for k in held},
                           'all_public_empty_topic':all(r['topic_count']==0 for r in rows.values()),
                           'registration_identities':all(r['ok'] and r['agent_id']==n for r,n in zip(receipt['registrations'],(a,b)))}
        receipt['ok']=all(receipt['checks'].values())
    except Exception as exc:
        receipt['ok']=False; receipt['error']=type(exc).__name__+': '+str(exc)
    finally:
        for agent in (a,b):
            try: receipt['cleanup'].append(named.register(agent,False))
            except Exception as exc: receipt['cleanup'].append({'agent_id':agent,'error':type(exc).__name__})
        args.output.write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps(receipt,sort_keys=True))
    raise SystemExit(0 if receipt['ok'] else 1)

if __name__=='__main__':main()
