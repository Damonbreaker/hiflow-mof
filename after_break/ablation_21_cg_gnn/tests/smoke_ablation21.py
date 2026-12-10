"""Smoke test: SBU decomposition on real MOFs, equivariance/invariance of the encoder."""
import io, sys, math
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ase.io import read
from after_break.ablation_21_cg_gnn.sbu import decompose, summarize
from after_break.ablation_21_cg_gnn.cg_model import CGEncoder, collate

csv = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("baselines/crystalflow/data/odac_nle150/test.csv")
df = pd.read_csv(csv, usecols=["mof_name", "cif"]).drop_duplicates("mof_name").head(6)
recs = []
for cif in df.cif:
    a = read(io.StringIO(cif), format="cif")
    recs.append(decompose(a.get_atomic_numbers(), a.get_scaled_positions(), a.cell.array))
    s = summarize(recs[-1])
    assert s["n_atoms"] == len(a) and recs[-1]["sbu"].max() + 1 == s["n_sbu"]
print("decompose ok", [summarize(r)["n_sbu"] for r in recs])

def rotate(r, R):
    r = dict(r)
    for k in ("rel", "cent", "cell", "b_vec"):
        r[k] = (r[k] @ R.T).astype(np.float32)
    return r

def rand_rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))

rng = np.random.default_rng(0)
R = rand_rot(rng)
for backbone in ("painn", "scalar"):
    torch.manual_seed(0)
    net = CGEncoder(hidden=32, layers=2, backbone=backbone, n_prop=3).eval()
    with torch.no_grad():
        e0 = net(collate(recs))["emb"]
        e1 = net(collate([rotate(r, R) for r in recs]))["emb"]
    err = (e0 - e1).abs().max().item()
    print(backbone, "rotation max|dEmb| =", f"{err:.2e}", "emb std", f"{e0.std().item():.3f}")
    assert err < 2e-3, err
    # translation of the whole cell (shift centroids) does not change the graph geometry
    # permutation of super-nodes
    perm = {}
    r = recs[0]; m = len(r["kind"]); p = rng.permutation(m); inv = np.argsort(p)
    r2 = dict(r); r2["sbu"] = inv[r["sbu"]].astype(np.int32); r2["kind"] = r["kind"][p]; r2["cent"] = r["cent"][p]
    r2["b_src"] = inv[r["b_src"]].astype(np.int32); r2["b_dst"] = inv[r["b_dst"]].astype(np.int32)
    with torch.no_grad():
        a = net(collate([r]))["emb"]; c = net(collate([r2]))["emb"]
    perr = (a - c).abs().max().item()
    print(backbone, "permutation max|dEmb| =", f"{perr:.2e}")
    assert perr < 2e-3, perr
# backward pass
net = CGEncoder(hidden=32, layers=2, backbone="painn", n_prop=3, axis_init=True)
out = net(collate(recs)); (out["proj"].square().mean() + out["emb"].square().mean() + out["prop"].square().mean()).backward()
n_nograd = sum(p.grad is None for p in net.parameters()); print([n for n, p in net.named_parameters() if p.grad is None])
print("params without grad:", n_nograd)
assert n_nograd == 0
print("SMOKE OK")
