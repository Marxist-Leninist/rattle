import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import sg_lane_slim as lane
import sg_lane_policy as policy
from test_lane_note_delivery import fixture_bundle

ALLOW=json.loads((ROOT/'static_policy_allowlist.json').read_text())
POLICY=ALLOW['chat_roster:agent_lifecycle_policy']['value']
def roster():
    return {'ok':True,'detail':'brief','live':[], 'peer_liveness':{},
            'agent_lifecycle_policy':copy.deepcopy(POLICY),'padding':'x'*400}
def body(text): return json.loads(text)

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.saved=(lane.HOLDS,lane.GUARD_DIR,policy.BUNDLE)
        self.now=1000.0
        lane.HOLDS=lane.Holds(900,clock=lambda:self.now)
        lane.GUARD_DIR=Path(os.environ.get('SG_REAL_GUARD_BUNDLE') or self.tmp.name)
        if not os.environ.get('SG_REAL_GUARD_BUNDLE'): fixture_bundle(lane.GUARD_DIR)
        lane.guard_status(force=True)
        policy.BUNDLE=Path(os.environ.get('SG_LANE_POLICY_GUARD_DIR') or ROOT/'policy_bundle')
        self.assertTrue(policy.status(force=True)['verified'])
    def tearDown(self):
        lane.HOLDS,lane.GUARD_DIR,policy.BUNDLE=self.saved
        lane.guard_status(force=True);policy.status(force=True)
        os.environ.pop('SG_MCP_VERBOSE_OUTPUT',None)
        self.tmp.cleanup()
    def reply(self,obj=None,scope='named-agent-a',tool='chat_roster'):
        text=json.dumps(obj if obj is not None else roster(),ensure_ascii=False,separators=(',',':'))
        return body(lane.slim_block(tool,text,scope=scope) or text)
    def test_first_and_other_agents_keep_exact_policy_repeat_holds(self):
        self.assertEqual(self.reply()['agent_lifecycle_policy'],POLICY)
        self.assertNotIn('agent_lifecycle_policy',self.reply())
        self.assertEqual(self.reply(scope='named-agent-b')['agent_lifecycle_policy'],POLICY)
    def test_unnamed_full_and_verbose_are_not_held(self):
        for _ in range(2): self.assertEqual(self.reply(scope='')['agent_lifecycle_policy'],POLICY)
        full=roster();full['detail']='full'
        for _ in range(2): self.assertEqual(self.reply(full),full)
        self.reply();os.environ['SG_MCP_VERBOSE_OUTPUT']='1'
        self.assertEqual(self.reply()['agent_lifecycle_policy'],POLICY)
    def test_expiry_clock_rollback_and_changed_value_keep_full(self):
        self.reply();self.now+=900
        self.assertEqual(self.reply()['agent_lifecycle_policy'],POLICY)
        self.now-=1
        self.assertEqual(self.reply()['agent_lifecycle_policy'],POLICY)
        obj=roster();obj['agent_lifecycle_policy']['instruction']+=' Changed owner rule.'
        self.assertEqual(self.reply(obj)['agent_lifecycle_policy'],obj['agent_lifecycle_policy'])
    def test_current_urgent_keys_and_strings_force_full_policy(self):
        for event in ({'urgent':True},{'alerts':['critical']},{'summary':'URGENT: pause this mutation'},
                      {'note':'stop this action now'},{'message':'DO NOT continue'}, {'error':'failed'},
                      {'description':'Deployment is BLOCKED pending owner review'},
                      {'warning':'This is URGENT: pause writes'}):
            self.reply()
            obj={**roster(),**event}
            reply=self.reply(obj)
            self.assertEqual(reply['agent_lifecycle_policy'],POLICY)
            for key,value in event.items(): self.assertEqual(reply[key],value)
    def test_missing_guard_retains_policy(self):
        self.reply();policy.BUNDLE=Path(self.tmp.name)/'missing';policy.status(force=True)
        self.assertEqual(self.reply()['agent_lifecycle_policy'],POLICY)
    def test_unknown_blocking_policy_has_no_exception(self):
        obj=roster();obj['agent_lifecycle_policy']['instruction']='URGENT: do not mutate this resource'
        for _ in range(2): self.assertIn('agent_lifecycle_policy',self.reply(obj))
    def test_actual_brief_topics_shape_is_recognized_and_full_untouched(self):
        obj={'ok':True,'schema_version':'v1','detail':'brief','topics':[],'counts':{},
             'policy':ALLOW['chat_coord_topics:policy']['value'],
             'termination_handoffs':ALLOW['chat_coord_topics:termination_handoffs']['value']}
        first=self.reply(obj,tool='chat_coord_topics')
        self.assertEqual(first['policy'],obj['policy'])
        repeat=self.reply(obj,tool='chat_coord_topics')
        self.assertNotIn('policy',repeat)
        self.assertNotIn('termination_handoffs',repeat)
        obj['detail']='full'
        self.assertEqual(self.reply(obj,tool='chat_coord_topics'),obj)

if __name__=='__main__': unittest.main()
