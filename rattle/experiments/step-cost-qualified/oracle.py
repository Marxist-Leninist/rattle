"""Independent exact integer threshold oracle, not a runtime speed estimator."""
import json
checked=0; wrong_relaxed=0; wrong_strict=0
for step in range(1,1025):
    q,r=divmod(step,11)
    threshold=q+(r!=0)
    for saved in range(step+1):
        expected=saved>=threshold
        assert (11*(step-saved)<=10*step)==expected
        assert (11*saved>=step)==expected
        wrong_relaxed+=((12*saved>=step)!=expected)
        wrong_strict+=((11*saved>step)!=expected)
        checked+=1
for step in (10**10-1,10**10,4554746003):
    q,r=divmod(step,11); t=q+(r!=0)
    for saved in (0,t-1,t,t+1,step):
        assert (11*(step-saved)<=10*step)==(saved>=t)==(11*saved>=step)
        checked+=1
assert wrong_relaxed and wrong_strict
print(json.dumps(dict(checked=checked,relaxed_mismatches=wrong_relaxed,strict_mismatches=wrong_strict),sort_keys=True))
