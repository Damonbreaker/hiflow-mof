# Vendored MOFormer (Cao et al., JACS 2023)

Source: https://github.com/zcao0420/MOFormer

Included for **offline Pragya**:

- `model/transformer.py` — Transformer encoder
- `tokenizer/vocab_full.txt`, `RCSR_topologies.npy`
- `ckpt/pretraining/model_transformer_14.pth` — SSL pretrained weights (~48 MB)

Ablation 29 uses a HF-free tokenizer wrapper (`mof_tokenizer_lite.py`) because
official `MOFTokenizer` breaks on newer `transformers` (`vocab` attribute).
