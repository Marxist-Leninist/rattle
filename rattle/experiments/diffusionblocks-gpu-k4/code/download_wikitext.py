"""Fetch only the 3 exact public WikiText parquet shards. No credentials."""
import argparse,hashlib,pathlib,urllib.request,subprocess,sys
REVISION='b08601e04326c79dfdd32d625aee71d232d685c3'
BASE='https://huggingface.co/datasets/Salesforce/wikitext/resolve/'+REVISION+'/wikitext-2-raw-v1/'
PINS={'train':(6357543,'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'),
'validation':(657209,'204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'),
'test':(732610,'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91')}
EXPECTED={'manifest.json':'ff5a2d349212361581b7024ad7fa5c0ad7765285c5654617e586af96d991a57d','train.bin':'893b2a7c2b9f9f64d505154744e7582c9b3206b8fc75b30890708602fc681962','validation.bin':'8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f','test.bin':'051133c722932681a9ff46675c9279c5a54c5a724a9ea7713814551521e78c6b'}
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=pathlib.Path(a.out).resolve();root.mkdir()
 for n,(sz,h) in PINS.items():
  with urllib.request.urlopen(BASE+n+'-00000-of-00001.parquet',timeout=30) as r:b=r.read(sz+1)
  if len(b)!=sz or sha(b)!=h:raise RuntimeError('source digest mismatch '+n)
  (root/(n+'.parquet')).write_bytes(b)
 subprocess.run([sys.executable,'-B',str(pathlib.Path(__file__).resolve().parent/'prepare.py'),'--train',str(root/'train.parquet'),'--validation',str(root/'validation.parquet'),'--test',str(root/'test.parquet'),'--out',str(root/'data')],check=True,timeout=90)
 for n,h in EXPECTED.items():
  if sha((root/'data'/n).read_bytes())!=h:raise RuntimeError('reconstructed corpus digest mismatch '+n)
 (root/'data'/'DATA.sha256').write_text(''.join(f'{h}  {n}\n' for n,h in EXPECTED.items()))
 print('verified exact public dataset')
if __name__=='__main__':main()
