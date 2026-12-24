import json
rows=[]
for nr,nc in [(64,64),(256,256),(1024,1024),(512,2048),(4096,4096)]:
 n=nr*nc;old={'g_read':2*n,'m_read':n,'m_write':n,'p_read':n,'p_write':n}
 new={'g_read':n,'m_read':2*n,'m_write':n,'p_read':n,'p_write':n}
 assert sum(old.values())==sum(new.values())==6*n
 assert nr<=n
 rows.append(dict(rows=nr,cols=nc,old_primary_bytes=4*sum(old.values()),new_primary_bytes=4*sum(new.values()),full_array_footprint=12*n+4*nr+8*nc,baseline_row_divisions=n,hoist_row_divisions=nr,scope='logical array access counts before compiler and cache, not measured traffic'))
print(json.dumps(rows,indent=2))
