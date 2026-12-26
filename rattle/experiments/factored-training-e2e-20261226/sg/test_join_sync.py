import asyncio, copy, json, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sg_coord_join_sync as sync

def response(data):
    return {'jsonrpc':'2.0','id':'mode','result':{'content':[{'type':'text','text':'full laptop rule\n'+json.dumps(data)+'\nresource suffix'}]}}
def body(result): return sync._body(result['result']['content'][0])[3]
def registered(agent='actual-agent'):
    return response({'ok':True,'mode':{'agent_id':agent,'enabled':True},'inbox_token':'test-only-placeholder'})

class JoinTests(unittest.IsolatedAsyncioTestCase):
    async def test_opt_in_uses_committed_identity_and_preserves_cursor_data(self):
        calls=[]
        delta={'ok':True,'agent_id':'actual-agent','channels':{'general':{'messages':[{'msg':'URGENT: stop'}],'has_more':True}},
               'cursor_advanced':False,'cursor':{'general':12},'notification_count':0,'live_agents':[{'agent_id':'peer'}]}
        async def fetch(tool,args):
            calls.append((tool,args));return response(delta)
        before=registered();saved=copy.deepcopy(before)
        after=await sync.attach(before,{'sync':True,'agent_id':'forged-agent'},fetch)
        self.assertEqual(before,saved)
        self.assertEqual(len(calls),1)
        tool,args=calls[0]
        self.assertEqual(tool,'chat_catchup');self.assertEqual(args['agent_id'],'actual-agent')
        self.assertEqual(args['channels'],['general','ops'])
        self.assertTrue(args['peek']);self.assertFalse(args['reset'])
        self.assertFalse(args['include_dms']);self.assertFalse(args['include_notifications'])
        result=body(after)
        self.assertEqual(result['inbox_token'],'test-only-placeholder')
        for key,value in delta.items():self.assertEqual(result['coord_sync'][key],value)
        self.assertEqual(result['coord_sync']['continuation']['agent_id'],'actual-agent')
        self.assertTrue(after['result']['content'][0]['text'].startswith('full laptop rule\n'))
        self.assertTrue(after['result']['content'][0]['text'].endswith('\nresource suffix'))
    async def test_standard_no_opt_in_and_registration_error_are_unchanged(self):
        async def forbidden(*args):raise AssertionError('unexpected backend call')
        for args in ({},{'sync':False},{'sync':'true'}):
            before=registered();self.assertIs(await sync.attach(before,args,forbidden),before)
        for before in (response({'ok':False,'error':'identity_mismatch'}),response({'ok':True,'enabled':False}),{'error':{'message':'denied'}}):
            self.assertIs(await sync.attach(before,{'sync':True},forbidden),before)
    async def test_fetch_failure_preserves_successful_registration_without_retry(self):
        for failure in (OSError('unavailable'),asyncio.TimeoutError()):
            calls=[]
            async def fail(*args):calls.append(args);raise failure
            after=await sync.attach(registered(),{'sync':True},fail)
            data=body(after)
            self.assertTrue(data['ok']);self.assertFalse(data['coord_sync']['ok'])
            self.assertEqual(len(calls),1)
            self.assertEqual(data['mode']['agent_id'],'actual-agent')
    async def test_missing_and_error_results_are_visible(self):
        for result in ({'error':{'code':-1,'message':'denied'}},None):
            async def fetch(*args):return result
            data=body(await sync.attach(registered(),{'sync':True},fetch))
            self.assertFalse(data['coord_sync']['ok'])
            self.assertIn('error',data['coord_sync'])
    async def test_mcp_error_flag_cannot_be_lost_by_json_body(self):
        failed=response({'message':'public catchup unavailable'})
        failed['result']['isError']=True
        async def fetch(*args):return failed
        data=body(await sync.attach(registered(),{'sync':True},fetch))
        self.assertFalse(data['coord_sync']['ok'])
        self.assertTrue(data['coord_sync']['isError'])
        self.assertEqual(data['coord_sync']['message'],'public catchup unavailable')
        self.assertEqual(data['coord_sync']['error'],'chat_catchup_tool_error')
    async def test_limits_are_bounded(self):
        for supplied,expected in ((0,1),(100,20),(7,7),('all',5),(True,5)):
            calls=[]
            async def fetch(name,args):calls.append(args);return response({'ok':True})
            await sync.attach(registered(),{'sync':True,'sync_limit':supplied},fetch)
            self.assertEqual(calls[0]['per_channel_limit'],expected)
    async def test_concurrent_agents_keep_identity_and_data_separate(self):
        async def fetch(name,args):
            await asyncio.sleep(.001)
            return response({'ok':True,'agent_id':args['agent_id'],'channels':{'general':[args['agent_id']]},'cursor_advanced':False})
        results=await asyncio.gather(*(sync.attach(registered('agent-'+str(i)),{'sync':True},fetch) for i in range(16)))
        for i,result in enumerate(results):self.assertEqual(body(result)['coord_sync']['agent_id'],'agent-'+str(i))

if __name__=='__main__':unittest.main()
