import json,hashlib,os
own=json.load(open('own/own_emit.json'))
rec=json.load(open('pub/gpu/out/build_receipt.json'))
man=json.load(open('base_pub/cubin_manifest.json'))
def h(p):
    try: return hashlib.sha256(open(p,'rb').read()).hexdigest()
    except Exception as e: return 'ERR:'+type(e).__name__
A='<authors-work>'; B='<base-emitter-work>'; T='<retained-toolchain>/baseline'; P='<retained-package>'
def manhash(m):
    # try to find mode hash in the base manifest whatever its shape
    s=json.dumps(man)
    return own['mode%d'%m]['sha256'] in s
allok=True
for m in range(13):
    o=own['mode%d'%m]['sha256']
    checks={'receipt':rec['baseline_13_modes_unchanged_sha256'][str(m)]==o,
            'base_published_manifest':manhash(m),
            'base_local':h(f'{B}/out/cubins/mode{m}.cubin')==o,
            'authors_out':h(f'{A}/out/mode{m}.cubin')==o,
            'toolchain_baseline':h(f'{T}/out/cubins/mode{m}.cubin')==o,
            'perm_pkg':h(f'{P}/out/mode{m}.cubin')==o}
    allok&=all(checks.values())
    print('mode',m,o[:16],' '.join(k+'='+('Y' if v else 'N') for k,v in checks.items()))
o=own['swiglu']['sha256']
checks={'receipt':rec['swiglu_cubin_sha256']==o,'encoding_receipt':json.load(open('pub/gpu/out/encoding_receipt.json'))['sha256']==o,
 'gpu_results':json.load(open('pub/gpu/out/gpu_results.json'))['cubin_sha256']['swiglu']==o,
 'retention':json.load(open('pub/gpu/retention_receipt.json'))['qualified_cubin_sha256']==o,
 'authors_out':h(f'{A}/out/swiglu_sm75.cubin')==o,'authors_physical':h(f'{A}/physical/out/swiglu.cubin')==o,
 'perm_pkg':h(f'{P}/out/swiglu_sm75.cubin')==o,'perm_physical':h(f'{P}/evidence/physical/swiglu.cubin')==o}
allok&=all(checks.values())
print('swiglu',o[:16],' '.join(k+'='+('Y' if v else 'N') for k,v in checks.items()))
g=json.load(open('pub/gpu/out/gpu_results.json'))['cubin_sha256']
print('gpu-loaded exp2==mode4',g['exp2']==own['mode4']['sha256'],'rcp==mode7',g['rcp']==own['mode7']['sha256'],'mul==mode1',g['mul']==own['mode1']['sha256'])
print('ALL OK',allok)
