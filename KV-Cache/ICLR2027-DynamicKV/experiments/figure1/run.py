"""Generate one BF16 trace, then replay it to measure regional attention shares."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.generation.streamers import BaseStreamer
from transformers.models.qwen3 import modeling_qwen3 as qwen

ROOT = Path('/usr/data/kv-cache-resources')


class Progress(BaseStreamer):
    def __init__(self, folder):
        self.folder, self.ids, self.first = folder, [], True
        self.start = time.time()

    def put(self, value):
        if self.first:
            self.first = False
            return
        self.ids.extend(value.reshape(-1).tolist())
        if len(self.ids) % 128 == 0:
            np.save(self.folder / 'generated.partial.npy', self.ids)
            print(f'GENERATE {len(self.ids)} tokens, {time.time()-self.start:.1f}s', flush=True)

    def end(self):
        np.save(self.folder / 'generated.partial.npy', self.ids)


class RegionalAttention:
    """Reduce each layer's attention immediately; never retain full attention maps."""
    def __init__(self, region_ids, layers):
        self.region_ids = region_ids
        self.layers = layers
        self.active = False
        self.total = None
        self.calls = 0
        self.original = qwen.eager_attention_forward

    def __call__(self, module, *args, **kwargs):
        output, weights = self.original(module, *args, **kwargs)
        if self.active:
            # Average queries and heads; sum tokens belonging to each region.
            mass = weights.float().mean(dim=(0, 1, 2))
            self.total.scatter_add_(0, self.region_ids[:mass.numel()], mass)
            self.calls += 1
        return output, weights

    def begin(self):
        self.total = torch.zeros(int(self.region_ids.max()) + 1, device='cuda')
        self.calls, self.active = 0, True

    def finish(self):
        self.active = False
        assert self.calls == self.layers
        share = self.total / self.layers * 100
        assert abs(share.sum().item() - 100) < 0.05
        return share.cpu().numpy()


def plot(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    d = np.load(folder / 'attention.npz')
    share, ends, available = d['share'], d['ends'], d['available']
    # Gray denotes regions that do not yet exist, not zero attention.
    mask = np.arange(share.shape[1])[None, :] >= available[:, None]
    displayed = np.ma.array(np.maximum(share, 1e-3), mask=mask).T
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#d9dee3')
    fig, (ax, line) = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[3, 1], layout='constrained')
    edges = np.r_[0, ends] / 1000
    im = ax.pcolormesh(edges, np.arange(share.shape[1]+1), displayed,
                       cmap=cmap, norm=LogNorm(vmin=0.01, vmax=100), rasterized=True)
    ax.set(ylabel='Region index (up to 128 tokens)', title=f'Qwen3-8B · {folder.name} · BF16 reference trace')
    fig.colorbar(im, ax=ax, label='Attention share (%)', ticks=[.01,.1,1,10,100])
    # Fixed region IDs, chosen before inspecting traces; no peak-based selection.
    for region in [0, 4, 16, 32]:
        if region < share.shape[1]:
            values = np.where(available > region, share[:,region], np.nan)
            line.plot(ends / 1000, values, label=f'Region {region}', linewidth=1)
    line.set(xlabel='Decoded tokens (thousands)', ylabel='Share (%)')
    line.legend(ncol=4, fontsize=8)
    fig.savefig(folder / 'attention.png', dpi=180)
    fig.savefig(folder / 'attention.pdf')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--problem', default='aime_2024_I/15')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-new-tokens', type=int, default=32768)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--replay-only', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    model_path = ROOT / 'models/Qwen3-8B'
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
    if not a.replay_only:
        subset, number = a.problem.split('/')
        problem = (ROOT/'datasets/AIME'/subset/'problems'/f'{number}.tex').read_text()
        prompt = problem + '\nPlease reason step by step, and put your final answer within \\boxed{}.'
        chat = tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        inputs = tokenizer(chat, return_tensors='pt', add_special_tokens=False).to('cuda')
        prompt_len = inputs.input_ids.shape[1]
        assert prompt_len + a.max_new_tokens <= model.config.max_position_embeddings
        (a.output/'prompt.txt').write_text(chat)
        (a.output/'settings.md').write_text(
            f'# Trace settings\n\nProblem: {a.problem}; seed: {a.seed}; prompt tokens: {prompt_len}.\n\n'
            f'Maximum new tokens: {a.max_new_tokens}; temperature 0.6, top-p 0.95, top-k 20; thinking enabled.\n\n'
            'Model: Qwen3-8B, BF16, no KV compression; natural EOS stopping.\n')
        with torch.inference_mode():
            ids = model.generate(**inputs, do_sample=True, temperature=.6, top_p=.95, top_k=20,
                max_new_tokens=a.max_new_tokens, streamer=Progress(a.output),
                pad_token_id=tokenizer.eos_token_id)
        ids = ids[0].cpu().numpy()
        np.savez(a.output/'tokens.npz', ids=ids, prompt_len=prompt_len)
        (a.output/'response.txt').write_text(tokenizer.decode(ids[prompt_len:], skip_special_tokens=False))
        del inputs
    data = np.load(a.output/'tokens.npz')
    ids, prompt_len = data['ids'], int(data['prompt_len'])
    generated = len(ids)-prompt_len
    prompt_regions = (prompt_len+127)//128
    # Close the prompt event; the response starts a fresh region.
    region_ids = np.r_[np.arange(prompt_len)//128, prompt_regions+np.arange(generated)//128]
    recorder = RegionalAttention(torch.tensor(region_ids, device='cuda'), model.config.num_hidden_layers)
    tokens = torch.tensor(ids, device='cuda').unsqueeze(0)
    cache = DynamicCache()
    with torch.inference_mode():
        model(tokens[:,:prompt_len], past_key_values=cache, use_cache=True, logits_to_keep=1)
        model.config._attn_implementation = 'eager'
        qwen.eager_attention_forward = recorder
        shares, ends, available = [], [], []
        try:
            for start in range(prompt_len, len(ids), 128):
                end = min(start+128, len(ids))
                recorder.begin()
                model(tokens[:,start:end], past_key_values=cache, use_cache=True, logits_to_keep=1)
                shares.append(recorder.finish())
                ends.append(end-prompt_len)
                available.append(int(region_ids[end-1])+1)
                if len(shares)%16 == 0 or end == len(ids):
                    np.savez_compressed(a.output/'attention.npz', share=np.stack(shares), ends=ends, available=available)
                    print(f'REPLAY {end-prompt_len}/{generated}, share sum={shares[-1].sum():.4f}%', flush=True)
        finally:
            qwen.eager_attention_forward = recorder.original
    plot(a.output)
    with (a.output/'settings.md').open('a') as f:
        f.write(f'\nGenerated tokens: {generated}; last token ID: {ids[-1]}; '
                f'peak allocated memory: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB.\n')
    print(f'DONE: {a.output}, generated {generated}', flush=True)


if __name__ == '__main__':
    main()
