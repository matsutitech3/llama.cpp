#!/usr/bin/env python3
# Small synthetic GGUF with qwen4exp-like tensor names, for testing opbench/ssdprobe off-target.
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/a64fx/', 1)[0] + '/gguf-py')
import gguf
from gguf.quants import quantize

out = sys.argv[1] if len(sys.argv) > 1 else 'test.gguf'
E, F, X, V = 512, 256, 8, 2000            # n_embd, expert ff, n_expert, vocab
w = gguf.GGUFWriter(out, 'qwen4exp')
w.add_block_count(2); w.add_expert_count(X); w.add_expert_used_count(2)
rng = np.random.default_rng(0)
def q(name, shape, t):
    a = (rng.standard_normal(shape) * 0.02).astype(np.float32)
    w.add_tensor(name, quantize(a, t), raw_dtype=t)
Q4, Q6 = gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0
q('token_embd.weight', (V, E), Q4)
q('per_layer_token_embd.weight', (4096, 256), Q4)
for il in range(2):
    q(f'blk.{il}.attn_qkv.weight', (3 * E, E), Q4)
    q(f'blk.{il}.ffn_up_exps.weight', (X, F, E), Q4)
    q(f'blk.{il}.ffn_down_exps.weight', (X, E, F), Q4)
    w.add_tensor(f'blk.{il}.attn_norm.weight', np.ones(E, np.float32))
q('output.weight', (V, E), Q6)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote', out)
