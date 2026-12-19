"""Check grouped shares against full attention tensors on a tiny Qwen3."""
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as qwen
from run import RegionalAttention

torch.manual_seed(42)
cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=96,
                  head_dim=16, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2)
cfg._attn_implementation = 'eager'
model = Qwen3ForCausalLM(cfg).cuda().eval()
tokens = torch.randint(0,128,(1,11),device='cuda')
groups = torch.tensor([0,0,0,1,1,2,2,2,3,3,3],device='cuda')

def forward(attentions=False):
    cache=DynamicCache()
    model(tokens[:,:5],past_key_values=cache,use_cache=True)
    return model(tokens[:,5:],past_key_values=cache,use_cache=True,
                 output_attentions=attentions)

with torch.inference_mode():
    reference=forward(True)
    expected=torch.zeros(4,device='cuda')
    for weights in reference.attentions:
        expected.scatter_add_(0,groups,weights.mean(dim=(0,1,2)))
    expected*=100/cfg.num_hidden_layers
    recorder=RegionalAttention(groups,cfg.num_hidden_layers)
    cache=DynamicCache()
    model(tokens[:,:5],past_key_values=cache,use_cache=True)
    qwen.eager_attention_forward=recorder
    try:
        recorder.begin()
        measured=model(tokens[:,5:],past_key_values=cache,use_cache=True)
        actual=torch.tensor(recorder.finish(),device='cuda')
    finally:
        qwen.eager_attention_forward=recorder.original
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(measured.logits,reference.logits)
    model.config._attn_implementation='sdpa'
    fast=forward()
    torch.testing.assert_close(fast.logits,reference.logits,atol=1e-5,rtol=1e-4)
print('PASS exact regional aggregation, unchanged eager logits, and SDPA/eager replay agreement')
