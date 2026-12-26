"""Execute the actual staged gateway functions with isolated queue/transport doubles."""
import ast, asyncio, hashlib, json, os, sys, tempfile, types, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import sg_lane_slim as lane
import sg_lane_note_delivery as delivery
import sg_coord_join_sync as sync
from test_lane_note_delivery import fixture_bundle, NOTE
from test_join_sync import response, registered, body

def function(name,scope):
    tree=ast.parse((ROOT/'unified_mcp_v5.py').read_text())
    node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'staged_gateway','exec'),scope)
    return scope[name]

class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.saved=(lane.DM_SENT,lane.GUARD_DIR,lane._now,delivery.GATE,dict(lane._lane_agents))
        lane.DM_SENT=lane.Holds(900,clock=lambda:1000.)
        lane._now=lambda:1000.
        lane._lane_agents.clear();lane.note_lane_agent('peer')
        lane.GUARD_DIR=Path(os.environ.get('SG_REAL_GUARD_BUNDLE') or self.tmp.name)
        if not os.environ.get('SG_REAL_GUARD_BUNDLE'):fixture_bundle(lane.GUARD_DIR)
        self.assertTrue(lane.guard_status(force=True)['verified'])
        delivery.GATE=delivery.NoteDeliveryGate(wait_seconds=.5)
        self.calls=[];self.tasks=[]
        async def submit(sender,notices):
            self.calls.append((sender,notices));return {'accepted':len(notices),'coalesced':0}
        self.transport=types.SimpleNamespace(submit=submit)
        def schedule(coro):
            task=asyncio.create_task(coro);self.tasks.append(task);return task
        self.scope={'asyncio':asyncio,'_lane_slim':lane,'_lane_note_delivery':delivery,
                    '_rn_delivery':self.transport,'_coord_auto_schedule':schedule}
        self.notify=function('_rn_notify_intent',self.scope)
    def tearDown(self):
        lane.DM_SENT,lane.GUARD_DIR,lane._now,delivery.GATE,agents=self.saved
        lane._lane_agents.clear();lane._lane_agents.update(agents)
        lane.guard_status(force=True);self.tmp.cleanup()
    def guard(self):return {'notify':[{'to':'peer','msg':NOTE}]}
    async def test_scheduler_capacity_shed_does_not_hide_first_note(self):
        def reject(coro):coro.close();return None
        schedule=self.scope['_coord_auto_schedule'];self.scope['_coord_auto_schedule']=reject
        first=self.guard();await self.notify(first,'sender')
        self.assertEqual(first['notification_delivery']['state'],'capacity_shed')
        self.assertEqual(lane.DM_SENT.size(),0)
        self.scope['_coord_auto_schedule']=schedule
        second=self.guard();await self.notify(second,'sender')
        self.assertEqual(second['notification_delivery']['state'],'queued')
        self.assertEqual(len(self.calls),1)
    async def test_durable_error_is_not_cached_next_attempt_queues(self):
        success=self.transport.submit
        async def failed(sender,notices):return {'error':'queue unavailable','execution_blocked':False}
        self.transport.submit=failed
        first=self.guard();await self.notify(first,'sender')
        self.assertEqual(first['notification_delivery']['receipt']['error'],'queue unavailable')
        self.assertEqual(lane.DM_SENT.size(),0)
        self.transport.submit=success
        second=self.guard();await self.notify(second,'sender')
        self.assertEqual(second['notification_delivery']['state'],'queued')
        self.assertEqual(len(self.calls),1)
    async def test_healthy_repeat_state_is_coalesced(self):
        first=self.guard();second=self.guard()
        await self.notify(first,'sender');await self.notify(second,'sender')
        self.assertEqual(first['notification_delivery']['state'],'queued')
        self.assertEqual(second['notification_delivery']['state'],'coalesced')
        self.assertEqual(len(self.calls),1)
    async def test_unavailable_optional_helper_keeps_original_outbox(self):
        self.scope['_lane_note_delivery']=None
        await self.notify(self.guard(),'sender');await self.notify(self.guard(),'sender')
        self.assertEqual(len(self.calls),2)
    async def test_shared_anonymous_scope_cannot_borrow_cache(self):
        shared={'value':True};multiplexed={'value':False}
        scope={'_notice_scope':lambda:'','_current_session_id':types.SimpleNamespace(get=lambda:'shared-session'),
               '_coord_session_is_stateless':lambda sid:False,'_session_is_multiplexed':lambda sid:multiplexed['value'],
               '_coord_session_is_shared':lambda sid:shared['value'],'hashlib':hashlib}
        fn=function('_claude_lane_scope',scope)
        self.assertEqual(fn(),'')
        shared['value']=False;multiplexed['value']=True
        self.assertEqual(fn(),'')
        self.assertEqual(fn({'key':'verified-agent-a'}),'k:verified-agent-a')
        self.assertEqual(fn({'key':'verified-agent-b'}),'k:verified-agent-b')
        multiplexed['value']=False
        self.assertTrue(fn().startswith('s:'))
    async def test_actual_router_hook_combines_two_existing_handlers_in_one_reply(self):
        tree=ast.parse((ROOT/'unified_mcp_v5.py').read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and '_coord_join_sync.attach' in ast.unparse(n)
                  and ast.unparse(n.test)=='tool_name == \'agent_coord_mode\' and _coord_join_sync is not None')
        shell=ast.parse('async def hook(_response,tool_name,tool_args,msg_id):\n    return _response\n')
        shell.body[0].body.insert(0,node);ast.fix_missing_locations(shell)
        calls=[]
        async def inner(name,args,msg_id):
            calls.append((name,args));return response({'ok':True,'agent_id':args['agent_id'],'cursor_advanced':False,'channels':{}})
        context={'_coord_join_sync':sync,'_route_tool_call_inner':inner}
        exec(compile(shell,'staged_hook','exec'),context)
        result=await context['hook'](registered(),'agent_coord_mode',{'sync':True},'request')
        self.assertEqual(len(calls),1)
        self.assertIn('coord_sync',body(result))
        self.assertEqual(body(result)['coord_sync']['agent_id'],'actual-agent')
        calls.clear()
        original=registered()
        self.assertIs(await context['hook'](original,'agent_coord_mode',{},'request'),original)
        self.assertEqual(calls,[])
        # The real overlord(mode=call) recursively invokes route_tool_call.
        # Execute that wrapper as well, so its outer name cannot skip the hook.
        async def routed(name,args,msg_id):
            return await context['hook'](registered(),name,args,msg_id)
        wrapper_scope={'TOOL_REFRESH_MAX_WAIT_MS':30000,'route_tool_call':routed,
                       '_resolve_mcp_tool_route':lambda name:{'known':True,'backend':'local'},
                       '_sg_mcp_annotate_delegated':lambda result,*args,**kwargs:result}
        wrapper=function('_overlord_local',wrapper_scope)
        via=await wrapper({'mode':'call','tool':'agent_coord_mode','args':{'sync':True}},'wrapped')
        self.assertIn('coord_sync',body(via))
        self.assertEqual(len(calls),1)

if __name__=='__main__':unittest.main()
