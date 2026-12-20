"""Minimal KIVI Figure 2 reproduction: one prompt, pre-RoPE projections and actual post-RoPE KV cache."""
import argparse
import csv
import hashlib
import importlib.metadata
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def plot(arrays, out, stage, limits):
    plt.rcParams.update({'font.size': 10, 'savefig.dpi': 180})
    fig = plt.figure(figsize=(13, 10))
    heat, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for j, (name, values) in enumerate(arrays.items()):
        magnitude = np.abs(values)
        layer, kind = name.split('_')
        title = f'{stage.replace("_", "-")} | Llama-2-13B | {layer.replace("layer", "layer ")} | head 0 | {kind}'
        ax = fig.add_subplot(2, 2, j + 1, projection='3d')
        token, channel = np.meshgrid(np.arange(values.shape[0]), np.arange(values.shape[1]))
        ax.plot_surface(token, channel, magnitude.T, cmap='coolwarm', vmin=0, vmax=limits[name],
                        rcount=values.shape[1], ccount=values.shape[0], linewidth=0,
                        antialiased=False, rasterized=True)
        ax.set(xlabel='Token position', ylabel='Channel', zlabel='', title=title)
        ax.set_zlim(0, limits[name] * 1.05)
        ax.text2D(0.02, 0.91, 'Height: absolute value', transform=ax.transAxes)
        ax.view_init(elev=25, azim=-62)
        im = axes.flat[j].imshow(magnitude.T, origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=limits[name])
        axes.flat[j].set(title=title, xlabel='Token position', ylabel='Channel')
        heat.colorbar(im, ax=axes.flat[j], label='Absolute value')
    fig.suptitle('KIVI Figure 2: minimal reproduction (one CoQA prompt, 256 tokens)\n'
                 f'{stage.replace("_", "-")} | FP16; matching pre/post scales per tensor; V is not rotated', y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'figure2_minimal_{stage}.{ext}', bbox_inches='tight')
        heat.savefig(out / f'figure2_heatmap_{stage}.{ext}', bbox_inches='tight')
    plt.close('all')


def plot_both(pre, post, out):
    limits = {name: float(max(np.abs(pre[name]).max(), np.abs(post[name]).max())) for name in post}
    plot(pre, out, 'pre_rope', limits)
    plot(post, out, 'post_rope', limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='/usr/data/KIVI/reproduction/models/meta-llama--Llama-2-13b-hf')
    parser.add_argument('--data', default='/usr/data/KIVI/reproduction/data/stanfordnlp--coqa/data/validation-00000-of-00001.parquet')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        with np.load(out / 'kv_head0.npz') as stored, np.load(out / 'kv_head0_pre_rope.npz') as before:
            plot_both(dict(before), dict(stored), out)
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    row = pq.read_table(args.data).slice(0, 1).to_pylist()[0]
    prompt = row['story']
    encoded = tokenizer(prompt, return_tensors='pt', max_length=256, truncation=True)
    assert encoded.input_ids.shape[1] == 256, 'First story must contain at least 256 tokens'
    (out / 'input.txt').write_text(tokenizer.decode(encoded.input_ids[0]), encoding='utf-8')
    np.save(out / 'input_ids.npy', encoded.input_ids.numpy())
    print('Loading Llama-2-13B from local snapshot...', flush=True)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
    pre = {}
    handles = []
    def capture(name):
        def hook(module, inputs, output):
            # Llama-2 MHA flattens heads in the projection output; head 0 is [:128].
            pre[name] = output[0, :, :128].detach().float().cpu().numpy().copy()
        return hook
    for layer in (16, 31):
        attention = model.model.layers[layer].self_attn
        handles.append(attention.k_proj.register_forward_hook(capture(f'layer{layer}_K')))
        handles.append(attention.v_proj.register_forward_hook(capture(f'layer{layer}_V')))
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result = model(**encoded.to('cuda:0'), use_cache=True, output_attentions=False)
    torch.cuda.synchronize()
    arrays = {}
    for layer in (16, 31):
        key, value = result.past_key_values[layer]
        for kind, tensor in [('K', key), ('V', value)]:
            a = tensor[0, 0].float().cpu().numpy()
            assert a.shape == (256, 128) and np.isfinite(a).all(), (layer, kind, a.shape)
            arrays[f'layer{layer}_{kind}'] = a
    for handle in handles:
        handle.remove()
    checks = []
    for layer in (16, 31):
        k, v = f'layer{layer}_K', f'layer{layer}_V'
        assert pre[k].shape == arrays[k].shape and np.isfinite(pre[k]).all()
        assert np.array_equal(pre[v], arrays[v]), 'RoPE must not change V'
        norm_error = np.max(np.abs(np.linalg.norm(pre[k], axis=-1) -
                                   np.linalg.norm(arrays[k], axis=-1)) /
                            np.linalg.norm(pre[k], axis=-1))
        assert norm_error < 0.002, norm_error
        checks.append(f'- Layer {layer}: V unchanged exactly; max relative K norm error {norm_error:.6g}.')
    np.savez_compressed(out / 'kv_head0_pre_rope.npz', **pre)
    np.savez_compressed(out / 'kv_head0.npz', **arrays)
    (out / 'rope_checks.md').write_text('# Pre/Post RoPE checks\n\n' + '\n'.join(checks) + '\n')
    elapsed = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated() / 2**30
    del result, model
    torch.cuda.empty_cache()
    fields = ['tensor', 'max_abs', 'max_channel_mean_abs', 'median_channel_mean_abs', 'channel_mean_max_over_median']
    with (out / 'statistics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, a in arrays.items():
            means = np.abs(a).mean(axis=0)
            writer.writerow(dict(zip(fields, [name, float(np.abs(a).max()), float(means.max()),
                                             float(np.median(means)), float(means.max()/np.median(means))])))
    versions = '\n'.join(f'- {p}: {importlib.metadata.version(p)}' for p in ['torch','transformers','numpy','matplotlib'])
    (out / 'run.md').write_text(
        '# Run record\n\n'
        f'- Model: `{args.model}`\n- Input: `{args.data}`, validation row 0, story only.\n'
        '- Seed: 0; one forward pass; no generation; no quantization.\n'
        '- FP16; SDPA; pre-RoPE from k_proj/v_proj hooks; post-RoPE from actual `past_key_values`.\n'
        '- Layers 16 and 31, head 0, zero-based; 256 tokens including BOS; 128 channels.\n'
        f'- Device: {torch.cuda.get_device_name()}\n- Peak torch allocated memory: {peak:.3f} GiB.\n'
        f'- Load + forward elapsed: {elapsed:.2f} s (shared GPU; not a speed benchmark).\n'
        f'- Token IDs SHA256: {hashlib.sha256(encoded.input_ids.cpu().numpy().tobytes()).hexdigest()}\n\n'
        + versions + '\n', encoding='utf-8')
    plot_both(pre, arrays, out)
    print((out / 'statistics.csv').read_text(), flush=True)
    print(f'Done: {out}', flush=True)


if __name__ == '__main__':
    main()
