"""Rebuild the first 20k OWT batches using the upstream split and packing rules."""
import numpy as np, pyarrow as pa, math,json,hashlib,os
from tokenizers import Tokenizer
from pathlib import Path
root=Path('/usr/commondata/public/hf_hub')
directory=next((root/'openwebtext').glob('*/*/*/dataset_info.json')).parent
info=json.loads((directory/'dataset_info.json').read_text())['splits']['train']
files=sorted(directory.glob('openwebtext-train*.arrow'))
assert len(files)==len(info['shard_lengths'])==80
tok=Tokenizer.from_file(str(next((root/'cc/awesome-exploration-rl/hf_hub/hub/models--gpt2-xl/snapshots').glob('*/tokenizer.json'))))
tok.no_truncation()
assert tok.get_vocab_size()==50257 and tok.encode("Hello world").ids==[15496,995]
print('Reading',directory,info['num_examples'])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=10) as pool:
    tables=list(pool.map(lambda f:pa.ipc.open_stream(pa.memory_map(str(f),'r')).read_all(),files))
assert list(map(len,tables))==info['shard_lengths']
ends=np.cumsum(info['shard_lengths'])
perm=np.random.default_rng(42).permutation(ends[-1])
cut=math.ceil(.1*ends[-1])
for split,indices,count in [('valid',perm[:cut],25),('train',perm[cut:],20000)]:
    path=Path('/usr/data/fresco-owt-v1')/(split+'.bin')
    path.parent.mkdir(exist_ok=True)
    size=count*4096+1
    if path.exists() and path.stat().st_size==size*2:
        print('exists',path)
        continue
    existing=np.fromfile(path,dtype='<u2') if path.exists() else np.empty(0,dtype='<u2')
    cursor=0
    with path.open('ab') as f:
        for start in range(0,len(indices),256):
            texts=[]
            for idx in indices[start:start+256]:
                j=np.searchsorted(ends,idx,side='right')
                texts.append(tables[j]['text'][int(idx-(ends[j-1] if j else 0))].as_py())
            data=np.array([i for seq in tok.encode_batch(texts,add_special_tokens=False) for i in seq.ids],dtype='<u2')
            overlap=min(len(data),max(0,len(existing)-cursor))
            if overlap:
                assert np.array_equal(existing[cursor:cursor+overlap],data[:overlap])
            cursor+=len(data)
            f.write(data[overlap:overlap+size-f.tell()//2].tobytes())
            f.flush()
            if start%4096==0: print(split,start, f.tell()//2, flush=True)
            if f.tell()==size*2:break
    assert path.stat().st_size==size*2
    print(split,hashlib.sha256(path.read_bytes()).hexdigest())
