"""Soft-sphere clash relief for generated/refined CIFs (lattice fixed, no UMA/DFT).

Only atoms in pairs closer than ``target`` move; each overlapping pair is pushed apart along its
minimum-image vector, split by inverse mass so framework metals stay put and H/C move. Applied only
when the structure's min interatomic distance is below ``trigger``.

  from clash_relief import relieve
  atoms2, info = relieve(atoms, trigger=0.75, target=0.85, steps=50)
"""
from __future__ import annotations

import numpy as np


def min_dist(atoms, cutoff: float = 3.0) -> float:
    from ase.neighborlist import neighbor_list

    if len(atoms) < 2:
        return float("inf")
    d = neighbor_list("d", atoms, cutoff)
    return float(d.min()) if len(d) else float(cutoff)


def relieve(
    atoms,
    *,
    trigger: float = 0.75,
    target: float = 0.85,
    steps: int = 50,
    step_frac: float = 0.6,
    max_step: float = 0.4,
    seed: int = 0,
):
    """Return (new_atoms, info). ``atoms`` is not modified."""
    from ase.neighborlist import neighbor_list

    a = atoms.copy()
    md0 = min_dist(a)
    info = {"relief_applied": False, "min_dist_raw": md0, "min_dist_after": md0, "relief_steps": 0, "relief_n_moved": 0}
    if not np.isfinite(md0) or md0 >= trigger:
        return a, info
    rng = np.random.default_rng(seed)
    m = np.asarray(a.get_masses(), dtype=np.float64)
    moved = np.zeros(len(a), dtype=bool)
    total = np.zeros((len(a), 3))
    k = 0
    for k in range(1, int(steps) + 1):
        i, j, d, D = neighbor_list("ijdD", a, target)
        sel = (i < j) & (d < target - 1e-3)
        if not sel.any():
            k -= 1
            break
        i, j, d, D = i[sel], j[sel], d[sel], D[sel]
        u = np.zeros_like(D)
        ok = d > 1e-6
        u[ok] = D[ok] / d[ok, None]
        if (~ok).any():
            r = rng.normal(size=((~ok).sum(), 3))
            u[~ok] = r / np.linalg.norm(r, axis=1, keepdims=True)
        over = (target - d) * step_frac
        wi = m[j] / (m[i] + m[j])
        wj = m[i] / (m[i] + m[j])
        disp = np.zeros((len(a), 3))
        np.add.at(disp, i, -u * (over * wi)[:, None])
        np.add.at(disp, j, u * (over * wj)[:, None])
        n = np.linalg.norm(disp, axis=1)
        big = n > max_step
        disp[big] *= (max_step / n[big])[:, None]
        a.positions += disp
        total += disp
        moved[i] = True
        moved[j] = True
    a.wrap()
    info.update(
        relief_applied=True,
        min_dist_after=min_dist(a),
        relief_steps=int(k),
        relief_n_moved=int(moved.sum()),
        relief_max_disp=float(np.linalg.norm(total, axis=1).max()),
    )
    return a, info


def relieve_cif_text(cif: str, **kw) -> tuple[str, dict]:
    import io

    from ase.io import read, write

    atoms = read(io.StringIO(cif), format="cif")
    new, info = relieve(atoms, **kw)
    if not info["relief_applied"]:
        return cif, info
    buf = io.BytesIO()
    write(buf, new, format="cif")
    return buf.getvalue().decode("utf-8"), info


def _relieve_file(job: tuple) -> dict:
    """(refined_path, kw) -> info. Source is *_refined_raw.cif when present (idempotent reruns)."""
    from pathlib import Path

    path, kw = job
    p = Path(path)
    raw = p.with_name(p.name.replace("_refined.cif", "_refined_raw.cif"))
    src = raw if raw.is_file() else p
    try:
        text = src.read_text()
        new, info = relieve_cif_text(text, **kw)
        if info["relief_applied"]:
            if not raw.is_file():
                raw.write_text(text)
            p.write_text(new)
        elif raw.is_file():
            p.write_text(text)
        info["refined_cif"] = p.name
        return info
    except Exception as e:
        return {"refined_cif": p.name, "relief_error": f"{type(e).__name__}:{str(e)[:80]}"}


def main() -> None:
    """Post-hoc relief over an Ab31 refine dir (no GPU): rewrites *_refined.cif, keeps *_refined_raw.cif."""
    import argparse
    import json
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--refine-dir", type=Path, required=True)
    ap.add_argument("--trigger", type=float, default=0.75)
    ap.add_argument("--target", type=float, default=0.85)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    res_path = args.refine_dir / "results.json"
    blob = json.loads(res_path.read_text())
    rows = blob.get("rows", [])
    kw = {"trigger": args.trigger, "target": args.target, "steps": args.steps}
    jobs = [(str(args.refine_dir / r["refined_cif"]), kw) for r in rows if r.get("refined_cif")]
    with ProcessPoolExecutor(args.workers) as ex:
        infos = list(ex.map(_relieve_file, jobs, chunksize=16))
    by_name = {i["refined_cif"]: i for i in infos}
    for r in rows:
        i = by_name.get(r.get("refined_cif"))
        if i:
            r.update({k: v for k, v in i.items() if k != "refined_cif"})
            r["refined_raw_cif"] = r["refined_cif"].replace("_refined.cif", "_refined_raw.cif") if i.get("relief_applied") else ""
    md_raw = [i["min_dist_raw"] for i in infos if "min_dist_raw" in i and np.isfinite(i["min_dist_raw"])]
    md_aft = [i["min_dist_after"] for i in infos if "min_dist_after" in i and np.isfinite(i["min_dist_after"])]
    s = blob.setdefault("summary", {})
    s.update(
        clash_relief=True,
        clash_relief_mode="posthoc",
        clash_trigger=args.trigger,
        clash_target=args.target,
        clash_steps=args.steps,
        n_relief_applied=int(sum(1 for i in infos if i.get("relief_applied"))),
        n_relief_error=int(sum(1 for i in infos if "relief_error" in i)),
        mean_min_dist_raw=float(np.mean(md_raw)) if md_raw else None,
        mean_min_dist_after=float(np.mean(md_aft)) if md_aft else None,
        frac_min_dist_lt_0p6_raw=float(np.mean([m < 0.6 for m in md_raw])) if md_raw else None,
        frac_min_dist_lt_0p6_after=float(np.mean([m < 0.6 for m in md_aft])) if md_aft else None,
    )
    res_path.write_text(json.dumps(blob, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k.startswith(("clash", "n_relief", "mean_min", "frac_min"))}, indent=2))


if __name__ == "__main__":
    main()
