# Run record

- Model: `/usr/data/KIVI/reproduction/models/meta-llama--Llama-2-13b-hf`
- Input: `/usr/data/KIVI/reproduction/data/stanfordnlp--coqa/data/validation-00000-of-00001.parquet`, validation row 0, story only.
- Seed: 0; one forward pass; no generation; no quantization.
- FP16; SDPA; pre-RoPE from k_proj/v_proj hooks; post-RoPE from actual `past_key_values`.
- Layers 16 and 31, head 0, zero-based; 256 tokens including BOS; 128 channels.
- Device: NVIDIA A100-SXM4-80GB
- Peak torch allocated memory: 24.613 GiB.
- Load + forward elapsed: 6.71 s (shared GPU; not a speed benchmark).
- Token IDs SHA256: 78d01771fd3813ef3c71b1a8c3819175fe7cf1188c1be80657352b477d46e6ee

- torch: 2.4.1
- transformers: 4.43.1
- numpy: 1.26.4
- matplotlib: 3.9.2
