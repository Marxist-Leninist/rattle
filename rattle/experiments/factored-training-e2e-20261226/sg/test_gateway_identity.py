"""Regression for live initialized-wrapper cache identity discovered by SG2 canary.

Execute actual gateway functions, actual notice scope normalizer, and the checked
body policy module. Only network dispatch and header bookkeeping are isolated.
"""
import ast, asyncio, contextvars, copy, hashlib, json, os, re, sys, types, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), '/opt/goddess']
import sg_lane_slim as lane
import sg_lane_policy as policy
import sg_notice_cadence as cadence

TREE = ast.parse((ROOT / 'unified_mcp_v5.py').read_text())
ALLOW = json.loads((ROOT / 'static_policy_allowlist.json').read_text())

def install(name, scope):
    node = next(n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'actual_gateway_identity', 'exec'), scope)
    return scope[name]

def quiet_topics():
    return {'ok': True, 'schema_version': 'sg-coord-v5-20260902', 'detail': 'brief', 'topics': [],
            'recovery_topics': [], 'counts': {}, 'truncated': False,
            'policy': copy.deepcopy(ALLOW['chat_coord_topics:policy']['value']),
            'termination_handoffs': copy.deepcopy(ALLOW['chat_coord_topics:termination_handoffs']['value'])}

class GatewayIdentityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.old = (lane.HOLDS, lane.GUARD_DIR, policy.BUNDLE)
        lane.HOLDS = lane.Holds(900, clock=lambda: 1000.)
        lane.GUARD_DIR = Path(os.environ.get('SG_REAL_GUARD_BUNDLE', '/opt/goddess/rattle_token_guard_v23'))
        policy.BUNDLE = ROOT / 'policy_bundle'
        self.assertTrue(lane.guard_status(force=True)['verified'])
        self.assertTrue(policy.status(force=True)['verified'])
        self.memo = contextvars.ContextVar('identity_test_memo', default=None)
        self.coord = contextvars.ContextVar('identity_test_coord', default={})
        self.sid = contextvars.ContextVar('identity_test_session', default='same-initialized-session')
        self.explicit = contextvars.ContextVar('identity_test_explicit_caller', default='')
        self.shared = False
        self.barrier = None
        self.barrier_count = 0
        self.payload = quiet_topics()
        self.error = False
        self.scope = {
            're': re, 'hashlib': hashlib, '_notice_cadence': cadence,
            '_current_notice_memo': self.memo, '_current_coord_context': self.coord,
            '_current_session_id': self.sid,
            '_current_status_explicit_agent': self.explicit,
            '_current_delivery_scope': types.SimpleNamespace(get=lambda: ''),
            '_current_delivery_scope_kind': types.SimpleNamespace(get=lambda: ''),
            '_session_is_multiplexed': lambda sid: self.shared,
            '_coord_session_is_shared': lambda sid: self.shared,
            '_vast_call_hint': lambda *args: False,
            '_claude_lane_note_call': lambda *args: None,
            '_claude_lane_actor': lambda *args: '',
            '_claude_lane': types.SimpleNamespace(VERBATIM_TOOLS=()),
            '_VERBATIM_PASS_THROUGH': frozenset({'sg_mcp', 'overlord', 'backend_call', 'sg_device_call'}),
            '_lane_slim': lane, 'TOOL_REFRESH_MAX_WAIT_MS': 30000,
            '_resolve_mcp_tool_route': lambda name: {'known': True, 'backend': 'local'},
            '_sg_mcp_annotate_delegated': lambda result, *args, **kw: result,
        }
        # Use the gateway's actual declared-name placeholder constants.
        for node in TREE.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                    {'_COORD_UNREGISTERED_PREFIX', '_COORD_PLACEHOLDER_IDS'} for t in node.targets):
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'actual_gateway_constants', 'exec'), self.scope)
        for name in ('_coord_named_agent', '_notice_scope', '_effective_backend_tool',
                     '_claude_lane_body_scope', '_notice_request_begin', '_claude_lane_slim_bodies',
                     '_claude_lane_fastpath_caller'):
            install(name, self.scope)
        self.wrapper = install('_overlord_local', self.scope)

        async def routed(tool, args, msg_id):
            identity = args.get('coord_agent_id', '')
            self.scope['_notice_request_begin'](
                {'agent_id': identity, 'identity': 'declared' if identity else 'unregistered', 'session': self.sid.get()},
                tool, args)
            if self.barrier is not None:
                self.barrier_count += 1
                if self.barrier_count == 2:
                    self.barrier.set()
                await self.barrier.wait()
            return {'result': {'content': [{'type': 'text', 'text': json.dumps(self.payload)}], 'isError': self.error}}
        self.scope['route_tool_call'] = routed

    def tearDown(self):
        lane.HOLDS, lane.GUARD_DIR, policy.BUNDLE = self.old
        lane.guard_status(force=True); policy.status(force=True)

    async def call(self, agent=None):
        inner = {'detail': 'brief'}
        if agent is not None:
            inner['coord_agent_id'] = agent
        args = {'mode': 'call', 'tool': 'chat_coord_topics', 'args': inner}
        outer = {'agent_id': 'unregistered:mcp-session', 'identity': 'unregistered', 'session': self.sid.get()}
        token = self.scope['_notice_request_begin'](outer, 'overlord', args)
        try:
            result = await self.wrapper(args, 'canary-wrapper')
            memo = self.memo.get()
            self.scope['_claude_lane_slim_bodies'](result['result']['content'], 'k:s:old-shared-fallback',
                                                  'overlord', result['result'], memo)
            return json.loads(result['result']['content'][0]['text']), memo['claude_lane_body_scope']
        finally:
            self.memo.reset(token)

    async def test_same_initialized_session_a_and_b_each_get_first_view(self):
        a1, ak = await self.call('agent-a'); a2, _ = await self.call('agent-a')
        b1, bk = await self.call('agent-b'); b2, _ = await self.call('agent-b')
        self.assertNotEqual(ak, bk)
        self.assertIn('policy', a1); self.assertNotIn('policy', a2)
        self.assertIn('policy', b1); self.assertNotIn('policy', b2)

    async def test_fresh_and_multiplexed_anonymous_never_hold(self):
        for _ in range(2):
            obj, key = await self.call()
            self.assertEqual(key, ''); self.assertIn('policy', obj)
        await self.call('agent-a'); await self.call('agent-b'); self.shared = True
        for _ in range(2):
            obj, key = await self.call()
            self.assertEqual(key, ''); self.assertIn('policy', obj)

    async def test_concurrent_wrapped_agents_keep_independent_contexts(self):
        self.barrier = asyncio.Event()
        first = await asyncio.gather(self.call('agent-a'), self.call('agent-b'))
        self.barrier = None
        self.assertNotEqual(first[0][1], first[1][1])
        self.assertTrue(all('policy' in obj for obj, _ in first))
        repeat = await asyncio.gather(self.call('agent-a'), self.call('agent-b'))
        self.assertTrue(all('policy' not in obj for obj, _ in repeat))

    async def test_full_urgent_changed_and_error_keep_current_policy(self):
        await self.call('agent-a'); await self.call('agent-a')
        for event in ({'detail': 'full'}, {'description': 'Deployment is BLOCKED pending owner review'},
                      {'warning': 'This is URGENT: pause writes'}):
            self.payload = quiet_topics(); self.payload.update(event)
            obj, _ = await self.call('agent-a'); self.assertIn('policy', obj)
        self.payload = quiet_topics(); self.payload['policy'] = {'instruction': 'Changed owner policy'}
        obj, _ = await self.call('agent-a'); self.assertEqual(obj['policy'], self.payload['policy'])
        self.payload = quiet_topics(); self.error = True
        obj, _ = await self.call('agent-a'); self.assertIn('policy', obj)

    async def test_placeholder_malformed_and_excess_depth_are_conservative(self):
        for placeholder in ('', 'anonymous', 'unknown', 'post-1234', 'unregistered:test', 'visibility-test'):
            obj, key = await self.call(placeholder)
            self.assertEqual(key, ''); self.assertIn('policy', obj)
        scope = self.scope['_claude_lane_body_scope']
        self.assertEqual(scope({}, 'sg_mcp', {'action': 'call', 'tool': 'chat_coord_topics',
                                            'arguments': '{"coord_agent_id":"agent-a"}'}), '')
        nested = {'coord_agent_id': 'agent-a'}
        for _ in range(7): nested = {'mode': 'call', 'tool': 'overlord', 'args': nested}
        self.assertEqual(scope({}, 'overlord', nested), '')

    async def test_nested_calls_cannot_change_outer_frozen_body_identity(self):
        outer = {'mode': 'call', 'tool': 'chat_coord_topics', 'args': {'coord_agent_id': 'agent-a'}}
        token = self.scope['_notice_request_begin']({'identity': 'unregistered'}, 'overlord', outer)
        try:
            key = self.memo.get()['claude_lane_body_scope']
            self.scope['_notice_request_begin']({'agent_id': 'agent-b', 'identity': 'declared'},
                                                 'chat_coord_topics', {'coord_agent_id': 'agent-b'})
            self.assertEqual(self.memo.get()['claude_lane_body_scope'], key)
        finally: self.memo.reset(token)

    async def test_session_registered_identity_without_explicit_caller_never_holds(self):
        scope = self.scope['_claude_lane_body_scope']
        registered = {'agent_id': 'agent-a', 'identity': 'registered', 'session': self.sid.get()}
        for tool, args in (('chat_coord_topics', {}),
                           ('overlord', {'mode': 'call', 'tool': 'chat_coord_topics', 'args': {}})):
            self.assertEqual(scope(registered, tool, args), '')
        token = self.explicit.set('agent-a')
        try:
            direct = scope(registered, 'chat_coord_topics', {})
            self.assertTrue(direct.startswith('k:n:'))
        finally: self.explicit.reset(token)
        token = self.explicit.set('anonymous')
        try: self.assertEqual(scope(registered, 'chat_coord_topics', {}), '')
        finally: self.explicit.reset(token)
        self.assertEqual(scope(registered, 'chat_coord_topics', {}), '')

    async def test_direct_fastpath_uses_same_named_key_and_anonymous_stays_empty(self):
        token = self.memo.set({})
        try:
            self.scope['_claude_lane_fastpath_caller']({'coord_agent_id': 'agent-a'})
            direct = self.memo.get()['claude_lane_body_scope']
        finally: self.memo.reset(token)
        _, wrapped = await self.call('agent-a')
        self.assertEqual(direct, wrapped)
        token = self.memo.set({})
        try:
            self.scope['_claude_lane_fastpath_caller']({})
            self.assertFalse(self.memo.get().get('claude_lane_body_scope'))
        finally: self.memo.reset(token)

if __name__ == '__main__': unittest.main()
