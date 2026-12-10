# Scripts

Only scripts supporting the executable joint pipeline and fair baseline checks
are kept here.

| Path | Purpose |
|---|---|
| `joint/generate.py` | Generate structures from a joint checkpoint. |
| `validation/verify_baseline_splits.py` | Assert Perov-5/MP-20 split IDs and order match the vendored canonical baselines. |

The prior UMA feature-cache utilities were removed from this directory. The
joint dataset now accepts the already-created cache artifacts directly; it
falls back to live frozen UMA only when no cache path is configured. Store
cached files outside the source tree under:

```text
outputs/uma_embeddings/{perov_5,mp_20}/{train,val,test}_uma_l012.pt
```

The Pragya joint PBS scripts pass these paths to all train/validation/test
datasets. Each cache is validated against its material ID and its `[N,384]`
shape before training begins.
