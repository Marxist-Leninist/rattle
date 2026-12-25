import json,numpy as np
from boundary_validator import *
x=np.array([[0,1,2]],dtype=np.float32)
assert prepare_scaled_logsoftmax(x,2)==.5
assert prepare_mix(np.zeros((4,2,3),dtype=np.float32))==np.float32(np.log(4))
assert launch_plan(1,0,3)==(1,128,True)
assert launch_plan(131072,3,3)==(1024,128,False)
bad=[
 lambda:ptx_identity(b'.version 7.5\n'+b' '*(14427-13)),
 lambda:launch_plan(0,0,1),lambda:launch_plan(131073,0,1),lambda:launch_plan(True,0,1),
 lambda:launch_plan(1,2,1),lambda:launch_plan(1,-1,1),lambda:launch_plan(1,0,0),
 lambda:prepare_scaled_logsoftmax(np.zeros((1,0),np.float32),1),
 lambda:prepare_scaled_logsoftmax(np.zeros((1,513),np.float32),1),
 lambda:prepare_scaled_logsoftmax(x.astype(np.float64),1),
 lambda:prepare_scaled_logsoftmax(x[:,::2],1),
 lambda:prepare_scaled_logsoftmax(x,0),lambda:prepare_scaled_logsoftmax(x,-1),
 lambda:prepare_scaled_logsoftmax(x,float('inf')),lambda:prepare_scaled_logsoftmax(x,1e-100),
 lambda:prepare_scaled_logsoftmax(x,1e100),
 lambda:prepare_scaled_logsoftmax(np.array([[np.finfo(np.float32).max]],np.float32),.5),
 lambda:prepare_scaled_logsoftmax(np.array([[np.finfo(np.float32).max,-np.finfo(np.float32).max]],np.float32),1.),
 lambda:prepare_scaled_logsoftmax(np.array([[float('nan')]],np.float32),1.),
 lambda:prepare_mix(np.zeros((0,1),np.float32)),lambda:prepare_mix(np.zeros((65,1),np.float32)),
 lambda:prepare_mix(np.zeros((1,131073),np.float32)),
 lambda:prepare_mix(np.array([[-np.inf],[-np.inf]],np.float32)),
 lambda:prepare_mix(np.array([[np.finfo(np.float32).max],[-np.finfo(np.float32).max]],np.float32))
]
for i,f in enumerate(bad):
 try:f()
 except ValueError:pass
 else:raise AssertionError(f'accepted invalid case {i}')
print(json.dumps({'positive_cases':4,'negative_cases_rejected':len(bad),'deployed':False,'gpu_used':False},sort_keys=True,indent=2))
