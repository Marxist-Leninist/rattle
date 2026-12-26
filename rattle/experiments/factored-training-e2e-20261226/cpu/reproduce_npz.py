#!/usr/bin/env python3
"""Reproduce the scored trainer with its private frozen corpus.

This adapter leaves base.py and benchmark.py unchanged. It executes the pinned
base.py header and model/trainer suffix, replacing only installed-document corpus
construction with verified NPZ arrays. Normal arguments are passed to benchmark.py.
Use --verify-only for data/function-loader checks without a training benchmark.
"""
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
BASE_SHA="e48df66be0b60cc960bb45904f1fcb435142006178d1ed4ea6adf9673f2f8615"
DATA_SHA="967bef58d5c9133980a157de7462c144d157a5072a2a8fad8b4f7a6b139770f6"
META_SHA="13f79e25c1fe2fb4cc1422237e464624b89afb354e2be4d2421c2a1cfb036521"
CORPUS_SHA="220459bf31109020505140a1609226c91ef5d4c725ed01664d90fa1ff9cd17f8"
DOMAINS=("source","license","documentation")
SPLITS=("train","dev","test")
sha=lambda data:hashlib.sha256(data).hexdigest()

class FrozenBaseLoader(importlib.abc.Loader):
    def create_module(self,spec): return None
    def exec_module(self,module):
        source_bytes=(ROOT/"base.py").read_bytes()
        assert sha(source_bytes)==BASE_SHA,"Scored base.py differs from its pinned version"
        source=source_bytes.decode()
        prefix_marker="domains={'source'"
        suffix_marker="names=list(corpus)\n"
        assert source.count(prefix_marker)==1 and source.count(suffix_marker)==1
        prefix=source[:source.index(prefix_marker)]
        start=source.index(suffix_marker)
        suffix="\n"*source[:start].count("\n")+source[start:]
        module.__file__=str(ROOT/"base.py")
        ns=module.__dict__
        exec(compile(prefix,module.__file__,"exec"),ns)
        np=ns["np"]
        data_path=ROOT/"corpus_data.npz"
        metadata_bytes=(ROOT/"corpus_data.manifest.json").read_bytes()
        assert sha(metadata_bytes)==META_SHA,"Private dataset index changed"
        metadata=json.loads(metadata_bytes)
        assert sha(data_path.read_bytes())==DATA_SHA==metadata["npz_sha256"]
        assert metadata["corpus_sha256"]==CORPUS_SHA
        corpus={}; checked=0
        with np.load(data_path,allow_pickle=False) as saved:
            expected={"manifest_bytes"}
            for keys in metadata["index"].values(): expected.update(keys)
            assert set(saved.files)==expected==set(metadata["arrays"])
            for key in saved.files:
                array=saved[key]
                spec=metadata["arrays"][key]
                assert list(array.shape)==spec["shape"] and str(array.dtype)==spec["dtype"]
                assert sha(array.tobytes())==spec["sha256"],key
                checked+=1
            manifest_bytes=saved["manifest_bytes"].tobytes()
            assert sha(manifest_bytes)==CORPUS_SHA
            manifest=json.loads(manifest_bytes)
            for domain in DOMAINS:
                corpus[domain]={}
                for split in SPLITS:
                    keys=metadata["index"][domain+"__"+split]
                    assert len(keys)==len(manifest[domain][split])
                    documents=[]
                    for i,key in enumerate(keys):
                        array=np.array(saved[key],dtype=np.int32,copy=True)
                        assert array.ndim==1 and (array>=0).all() and (array<=255).all()
                        document=manifest[domain][split][i]
                        assert array.size==document["size"]
                        assert sha(array.astype(np.uint8).tobytes())==document["sha"]
                        documents.append(array)
                    corpus[domain][split]=documents
        ns.update(corpus=corpus,manifest=manifest,manifest_bytes=manifest_bytes)
        destination=Path.cwd()/"corpus.json"
        if destination.exists(): assert destination.read_bytes()==manifest_bytes
        else:
            with destination.open("xb") as out: out.write(manifest_bytes)
        exec(compile(suffix,module.__file__,"exec"),ns)
        receipt={
            "adapter":"frozen NPZ corpus; scored source files unchanged",
            "base_source_sha256":BASE_SHA,"dataset_npz_sha256":DATA_SHA,
            "dataset_index_sha256":META_SHA,"corpus_sha256":CORPUS_SHA,
            "arrays_verified":checked,
            "domain_order":list(DOMAINS),"split_order":list(SPLITS),
            "model_and_trainer_source":"Exact original base.py suffix, compiled without edits",
            "adapter_source_sha256":sha(Path(__file__).read_bytes()),
        }
        ns["frozen_corpus_receipt"]=receipt
        with (Path.cwd()/"reproduction_adapter.json").open("x") as out:
            json.dump(receipt,out,indent=2);out.write("\n")

class FrozenBaseFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname=="base":
            return importlib.util.spec_from_loader(fullname,FrozenBaseLoader())
        return None

def verify_only():
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
                "BLIS_NUM_THREADS","GOTO_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[key]="1"
    before=Path.cwd()
    with tempfile.TemporaryDirectory(prefix="rattle-corpus-check-") as tmp:
        os.chdir(tmp)
        try:
            module=types.ModuleType("base")
            FrozenBaseLoader().exec_module(module)
            batch=module.batch(module.np.random.default_rng(26321+414))
            receipt={**module.frozen_corpus_receipt,
                "status":"pass","test":"Data and loader validation only; no training or timing",
                "first_batch_seed":26321,
                "first_batch_sha256":sha(batch.tobytes()),
                "first_batch_shape":list(batch.shape),
                "first_batch_dtype":str(batch.dtype)}
        finally: os.chdir(before)
    print(json.dumps(receipt,indent=2,sort_keys=True))

if __name__=="__main__":
    if sys.argv[1:]==["--verify-only"]:
        verify_only()
    else:
        sys.meta_path.insert(0,FrozenBaseFinder())
        runpy.run_path(str(ROOT/"benchmark.py"),run_name="__main__")

