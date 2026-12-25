"""Independent exact symbolic reductions; assumptions explicitly substituted."""
import json
import sympy as s
S,c,A,H,D,n,v,e,b1,b2,g2,cap,oldv=s.symbols("S c A H D n v e b1 b2 g2 cap oldv")
# S=sum(p), A=sum(p*g), c=A. For S=1, centering exactly cancels.
terms={}
terms["softmax_vjp_row_sum"]=s.simplify((A-c*S).subs({S:1,c:A}))
# LayerNorm numerator: sum(h)-mean(h)*n -mean(h*c)/(v+eps)*sum(c).
# D=sum(centered), H=sum(h), A=sum(h*centered); replace D=0.
terms["layernorm_backward_numerator_sum"]=s.simplify((H-H/n*n-A/n/(v+e)*D).subs(D,0))
# dot(c,r) from exact population variance, sum(c^2)=n*v.
terms["layernorm_backward_projection"]=s.simplify((A-H/n*D-A/n/(v+e)*n*v-e/(v+e)*A).subs(D,0))
# Convex AdamW v scaled numerator: 1000 cap-(999 v+g2)=999(cap-v)+(cap-g2)
terms["adamw_v_cap_difference"]=s.expand(1000*cap-(999*oldv+g2)-(999*(cap-oldv)+(cap-g2)))
assert all(x==0 for x in terms.values())
mutants={"softmax_no_center":s.simplify(A),"layernorm_no_mean":s.simplify(H-A/n/(v+e)*0),"adamw_missing_gradient_square":s.expand(999*oldv-(999*oldv+g2))}
assert all(x!=0 for x in mutants.values())
# Exact residuals, not a proof of premises, sqrt/exp, machine rounding or CUDA.
print(json.dumps({"sympy_version":s.__version__,"exact_zero_residuals":{k:str(v) for k,v in terms.items()},"nonzero_symbolic_mutant_residuals":{k:str(v) for k,v in mutants.items()}},sort_keys=True,indent=2))
