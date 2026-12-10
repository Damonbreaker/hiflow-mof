#!/usr/bin/env python3
"""Generate MOFid via Goal1 → (optional bridge) → Goal2 AR.

Supports:
  - Goal1LatentCFM ckpt (frozen goal2.enc space CFM, NO LN / NO bridge)
  - Goal1LatentTranslator ckpt (frozen goal2.enc space, NO LN / NO bridge)
  - CombinedInverseAR ckpt (legacy bridge path, or translator_mode)

Default k=1 (no latent averaging). If k>1, each neighbour is decoded
independently into a candidate; the closest-y neighbour's decode is reported
(no mean of z vectors).

  python generate_combined_ar.py --ckpt goal1_translator.pt \\
    --queries .../test.csv --pool-mofid .../train.csv --mode ar --out pred.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A29))

from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from staged_models import CombinedInverseAR, Goal1LatentCFM, Goal1LatentTranslator, load_goal1  # noqa: E402
from recipe_prop_head import load_head  # noqa: E402


def _recipe_ok(p: dict) -> bool:
    m, l, t = p.get("metal_key", ""), p.get("linker_set", ""), p.get("topology", "")
    return bool(m) and bool(l) and bool(t) and "<UNK>" not in m and "<UNK>" not in l


def _recipe_key(p: dict) -> tuple[str, str, str]:
    return (str(p.get("metal_key", "")), str(p.get("linker_set", "")), str(p.get("topology", "")))


def _syntactic_ok(p: dict, known: dict | None) -> bool:
    """metal;;linker;;topo with non-empty parts and no <UNK>; optionally every part seen in the train pool.

    ``known`` (from the train pool) rejects parts PORMake could never build (it only has building blocks
    decomposed from ARC train CIFs), so --prefer-novel does not waste attempts on hallucinated codes.
    """
    if not _recipe_ok(p):
        return False
    m, l, t = _recipe_key(p)
    if "<UNK>" in t or ";;" in (m + l + t):
        return False
    if known is None:
        return True
    return m in known["metal"] and t in known["topo"] and all(c in known["linker"] for c in l.split("|") if c)


@torch.no_grad()
def _decode(goal2, z: torch.Tensor, temperature: float) -> list[dict]:
    """Goal2AR decode; temperature<=0 is exactly goal2.predict_from_z (greedy)."""
    if not temperature or float(temperature) <= 1e-6:
        return goal2.predict_from_z(z)
    gen = goal2.generate_from_z(z, temperature=float(temperature))
    out = []
    for i in range(gen.size(0)):
        mofid = goal2.recipe_tok.decode_ids(gen[i].tolist())
        metal, linker, topo = goal2.recipe_tok.parse_decoded(mofid)
        out.append({"mofid": mofid, "metal_key": metal, "linker_set": linker, "topology": topo})
    return out


def _canon_key(k: tuple[str, str, str]) -> tuple[str, str, str]:
    """Linker-order-insensitive recipe key (train linker strings are NOT canonically ordered, so a decoded
    ``o28|o2`` can be a pure re-ordering of a train ``o2|o28``)."""
    return (k[0], "|".join(sorted(p for p in k[1].split("|") if p)), k[2])


def _rank_candidates(
    preds: list[dict],
    train_recipes: set,
    known: dict | None,
    prefer_novel: bool,
    *,
    canon_train: set | None = None,
    scorer=None,
    y_star: float | None = None,
    max_novel: int = 0,
    max_other: int = 2,
) -> tuple[list[dict], dict]:
    """Unique recipes among N samples (deduplicated), annotated and ordered. Returns (cands, info).

    Group order: (prefer_novel) valid+novel, then valid+seen, then invalid; without prefer_novel valid first.
    Inside a valid group, with a ``scorer`` (recipe-property head): ascending |y_hat - y*| (best first);
    ties and the no-scorer case: more votes first (mode of the samples), then first-seen.
    ``max_novel`` > 0 keeps only that many novel candidates (best first) plus ``max_other`` non-novel fallbacks;
    ``info`` always carries the untrimmed counts.
    """
    uniq: dict[tuple, dict] = {}
    for i, p in enumerate(preds):
        k = _recipe_key(p)
        if k not in uniq:
            uniq[k] = {**p, "votes": 0, "first_idx": i, "sample_idx": i}
        uniq[k]["votes"] += 1
    cands = []
    for k, c in uniq.items():
        c["is_valid"] = int(_syntactic_ok(c, known))
        c["is_novel"] = int(c["is_valid"] and k not in train_recipes)
        c["is_novel_strict"] = int(
            c["is_novel"] and (canon_train is None or _canon_key(k) not in canon_train)
        )
        c["head_y_hat"] = float("nan")
        cands.append(c)

    if scorer is not None:
        valid = [c for c in cands if c["is_valid"]]
        if valid:
            yh = scorer(valid)
            for c, v in zip(valid, yh):
                c["head_y_hat"] = float(v)
    for c in cands:
        yh = c["head_y_hat"]
        c["head_abs_err"] = abs(yh - y_star) if (yh == yh and y_star is not None and y_star == y_star) else float("nan")

    def grp(c):
        if prefer_novel:
            return 0 if c["is_novel"] else (1 if c["is_valid"] else 2)
        return 0 if c["is_valid"] else 1

    def hk(c):  # head error key; unscored candidates last inside their group
        return c["head_abs_err"] if c["head_abs_err"] == c["head_abs_err"] else 1e9

    cands.sort(key=lambda c: (grp(c), hk(c), -c["votes"], c["first_idx"]))
    info = {
        "n_unique_all": len(cands),
        "n_valid_all": sum(c["is_valid"] for c in cands),
        "n_novel_all": sum(c["is_novel"] for c in cands),
        "n_novel_strict_all": sum(c["is_novel_strict"] for c in cands),
    }
    if max_novel and max_novel > 0:
        nov = [c for c in cands if c["is_novel"]][:max_novel]
        oth = [c for c in cands if not c["is_novel"]][: max(int(max_other), 1)]
        cands = nov + oth
    for r, c in enumerate(cands):
        c["cand_rank"] = r
    return cands, info


# keys of the multi-sample stats JSON that describe the *configuration* (identical in every shard);
# merge_gen_shards.py copies these from shard 0 and recomputes everything else from the merged rows
STATIC_KEYS = (
    "n_samples",
    "temperature",
    "prefer_novel",
    "max_novel_cands",
    "cfg_scale",
    "n_steps",
    "z_norm_ref_noise_prior",
    "recipe_prop_head",
    "head_unseen_recipe_val",
    "seed",
)

_CAND_KEYS = (
    "mofid",
    "metal_key",
    "linker_set",
    "topology",
    "votes",
    "first_idx",
    "sample_idx",
    "is_valid",
    "is_novel",
    "is_novel_strict",
    "head_y_hat",
    "head_abs_err",
    "cand_rank",
)


def compute_gen_stats(out: pd.DataFrame, static: dict, candidates_csv: str | None, has_head: bool) -> dict:
    """Aggregate multi-sample statistics from the per-query rows (used by main() and merge_gen_shards.py)."""
    stats = {
        "n_queries": int(len(out)),
        "n_samples": static["n_samples"],
        "temperature": static["temperature"],
        "prefer_novel": static["prefer_novel"],
        "frac_queries_ge1_valid_recipe": float((out["n_valid_cands"] > 0).mean()),
        "frac_queries_ge1_novel_recipe": float((out["n_novel_cands"] > 0).mean()),
        "frac_selected_novel": float(out["pred_novel"].mean()),
        "mean_unique_cands": float(out["n_unique_cands"].mean()),
        "mean_novel_cands": float(out["n_novel_cands"].mean()),
        "mean_novel_cands_given_ge1": float(out.loc[out["n_novel_cands"] > 0, "n_novel_cands"].mean())
        if (out["n_novel_cands"] > 0).any()
        else 0.0,
        "frac_queries_ge1_novel_strict": float((out["n_novel_strict_cands"] > 0).mean()),
        "mean_novel_strict_cands": float(out["n_novel_strict_cands"].mean()),
        "novel_note": "strict = novel even after sorting the linker parts (train linker order is not canonical)",
        "mean_kept_cands": float(out["n_kept_cands"].mean()),
        "max_novel_cands": static["max_novel_cands"],
        "cfg_scale": static["cfg_scale"],
        "n_steps": static["n_steps"],
        "mean_valid_sample_frac": float(pd.to_numeric(out["valid_sample_frac"], errors="coerce").mean()),
        "mean_z_norm": float(pd.to_numeric(out["z_norm"], errors="coerce").mean()) if "z_norm" in out else None,
        "z_norm_ref_noise_prior": static["z_norm_ref_noise_prior"],
        "recipe_prop_head": static["recipe_prop_head"],
        "seed": static.get("seed"),
        "candidates_csv": candidates_csv,
    }
    if has_head:
        tn = pd.to_numeric(out["head_top1_novel_abs_err"], errors="coerce")
        mn = pd.to_numeric(out["head_mean_novel_abs_err"], errors="coerce")
        stats.update(
            head_top1_novel_abs_err=float(tn.mean()) if tn.notna().any() else None,
            head_mean_novel_abs_err=float(mn.mean()) if mn.notna().any() else None,
            head_unseen_recipe_val=static.get("head_unseen_recipe_val"),
            head_note="head errors are in head units (optimistic for the top-1 pick, which the head chose); "
            "top1 vs mean shows the pre-filter's ordering effect, not the 3D accuracy",
        )
    return stats


def _load_journal(path: Path, config: dict) -> dict[str, dict]:
    """Resume support. First line is {"_config": ...}; every other line is one finished query.
    A torn last line (job killed mid-write) is dropped and the file is rewritten cleanly."""
    done: dict[str, dict] = {}
    if not path.is_file():
        return done
    good: list[str] = []
    bad = 0
    head = None
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        try:
            o = json.loads(ln)
        except json.JSONDecodeError:
            bad += 1
            continue
        if "_config" in o:
            head = o["_config"]
            good.append(ln)
        else:
            done[str(o["qid"])] = o
            good.append(ln)
    if head is None:
        done.clear()
        return done
    diff = {k: (head.get(k), config.get(k)) for k in config if head.get(k) != config.get(k)}
    if diff:
        raise SystemExit(
            f"FATAL: journal {path} was written with a different configuration {diff}; "
            f"delete it (or pass --no-resume) to start over"
        )
    if bad:
        path.write_text("\n".join(good) + "\n")
        print(f"[journal] dropped {bad} torn line(s) from {path}", flush=True)
    return done


def _load_any(ckpt: Path, device: str):
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    stage = str(blob.get("stage", ""))
    kind = str(blob.get("encoder_kind", ""))
    variant = str(blob.get("variant", ""))
    if (
        stage == "goal1_cfm"
        or kind == "goal2_cfm"
        or variant == "latent_cfm_frozen_goal2"
    ):
        model = Goal1LatentCFM.load(ckpt, map_location="cpu").to(device)
        model.eval()
        return model, "cfm"
    if (
        stage == "goal1_translator"
        or kind == "goal2_frozen"
        or variant == "latent_translator_frozen_goal2"
    ):
        model = Goal1LatentTranslator.load(ckpt, map_location="cpu").to(device)
        model.eval()
        return model, "translator"
    if stage in ("combined_ar", "combined"):
        model = CombinedInverseAR.load(ckpt, map_location="cpu").to(device)
        model.eval()
        return model, "combined"
    # bare Goal1 recipe / other
    g1 = load_goal1(ckpt, map_location="cpu").to(device)
    g1.eval()
    return g1, "goal1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool-mofid", type=Path, required=True)
    ap.add_argument("--k", type=int, default=1, help="neighbours; no latent averaging (default 1)")
    ap.add_argument("--mode", choices=("ar", "retrieve", "hybrid"), default="ar")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=0, help="CFM ODE steps (0 = ckpt default)")
    ap.add_argument("--cfg-scale", type=float, default=0.0, help="CFM CFG scale (0 = ckpt default)")
    ap.add_argument(
        "--start-mode",
        choices=("neighbour", "noise"),
        default=None,
        help="CFM ODE start override (default: use start_mode baked into ckpt)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="CFM start_mode=noise: draw N independent z_0~N(z_mean,z_std) per query, decode N recipes "
        "(default 1 = previous single-sample behaviour)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Goal2AR sampling temperature for cfm decode (0 = greedy, previous behaviour)",
    )
    ap.add_argument(
        "--prefer-novel",
        action="store_true",
        help="select the best valid recipe NOT in the --pool-mofid train recipe set (falls back to best valid, "
        "then to the first sample); candidates are ranked novel-first",
    )
    ap.add_argument(
        "--allow-unknown-parts",
        action="store_true",
        help="do not require metal/linker-code/topology to occur in the train pool when judging validity",
    )
    ap.add_argument(
        "--candidates-out",
        type=Path,
        default=None,
        help="multi-candidate CSV (one row per unique candidate recipe per query); default <out>_candidates.csv "
        "when --n-samples > 1",
    )
    ap.add_argument("--seed", type=int, default=-1, help="torch RNG seed for sampling (-1 = unseeded)")
    ap.add_argument(
        "--recipe-prop-head",
        type=Path,
        default=None,
        help="recipe_prop_head.pt (train_recipe_prop_head.py): score every unique valid candidate by "
        "|y_hat(goal2.enc(recipe)) - y*| and sort each group best-first (PORMake then builds the most "
        "property-plausible novel recipes first). Separate from the 3D OOF evaluation surrogate.",
    )
    ap.add_argument(
        "--max-novel-cands",
        type=int,
        default=0,
        help="keep only the best K novel candidates per query in the candidates CSV (0 = keep all)",
    )
    ap.add_argument(
        "--max-other-cands",
        type=int,
        default=2,
        help="with --max-novel-cands: how many non-novel (seen / invalid) fallback candidates to keep",
    )
    ap.add_argument(
        "--query-batch",
        type=int,
        default=0,
        help="multi-sample: queries per batch (batch rows = query_batch * n_samples go through ONE "
        "Goal1LatentCFM.sample_z and ONE Goal2AR decode). 0 = auto (~256 rows on CPU, ~2048 on CUDA). "
        "Results do not depend on this value (noise is seeded per query).",
    )
    ap.add_argument("--shard-index", type=int, default=0, help="multi-sample: this process handles queries with qidx %% num_shards == shard_index")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument(
        "--journal",
        type=Path,
        default=None,
        help="multi-sample resume journal (default <out>.journal.jsonl): one JSON line per finished query, "
        "fsynced after every batch, so a killed/walltime-limited job loses at most one batch",
    )
    ap.add_argument("--no-resume", action="store_true", help="ignore/delete an existing journal and start over")
    args = ap.parse_args()
    if args.seed >= 0:
        torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "FATAL generate_combined_ar.py: --device cuda but CUDA is unavailable (run on a PBS GPU node, not login02)"
        )
    if not (0 <= args.shard_index < max(args.num_shards, 1)):
        raise SystemExit(f"FATAL: --shard-index {args.shard_index} outside [0,{args.num_shards})")
    if args.num_shards > 1 and args.n_samples <= 1:
        raise SystemExit("FATAL: --num-shards > 1 is only supported with --n-samples > 1 (multi-sample mode)")

    model, kind = _load_any(args.ckpt, args.device)
    raw_latent = kind in ("translator", "cfm") or bool(getattr(model, "translator_mode", False))
    if kind in ("translator", "cfm"):
        goal1 = model
        goal2 = model.goal2
        recipe_tok = model.recipe_tok
        recipe_aligned = True
    elif kind == "combined":
        goal1 = model.goal1
        goal2 = model.goal2
        recipe_tok = model.recipe_tok
        recipe_aligned = bool(getattr(model, "recipe_aligned", False))
    else:
        goal1 = model
        goal2 = getattr(model, "goal2", None)
        recipe_tok = getattr(model, "recipe_tok", None)
        recipe_aligned = str(getattr(model, "encoder_kind", "")) in (
            "recipe",
            "goal2_frozen",
            "goal2_cfm",
        )
        if goal2 is None:
            raise SystemExit("ckpt has no goal2 — use translator/cfm or combined_ar ckpt")

    rtok = recipe_tok
    tok = L = None
    if not recipe_aligned:
        tok = goal1.ctx.tokenizer
        L = goal1.ctx.max_length

    pool = pd.read_csv(args.pool_mofid)
    pool = pool[pool.get("ok", 1) == 1].drop_duplicates("material_id").reset_index(drop=True)
    if "parent" not in pool.columns:
        pool["parent"] = pool["material_id"].astype(str)

    # train-pool recipe set (novelty reference) and known building-block vocabulary
    _pm = pd.read_csv(args.pool_mofid).dropna(subset=["metal_key", "linker_set", "topology"])
    train_recipes = set(zip(_pm.metal_key.astype(str), _pm.linker_set.astype(str), _pm.topology.astype(str)))
    known = None
    if not args.allow_unknown_parts:
        known = {
            "metal": set(_pm.metal_key.astype(str)),
            "topo": set(_pm.topology.astype(str)),
            "linker": {c for s in _pm.linker_set.astype(str) for c in s.split("|") if c},
        }
    n_samples = max(int(args.n_samples), 1)
    multi = n_samples > 1
    if multi and kind != "cfm":
        raise SystemExit("FATAL: --n-samples > 1 is only defined for Goal1 CFM ckpts (kind=cfm, start_mode=noise)")
    if multi and args.mode != "ar":
        raise SystemExit("FATAL: --n-samples > 1 requires --mode ar")
    if multi and not args.candidates_out:
        args.candidates_out = args.out.with_name(args.out.stem + "_candidates.csv")
    cand_rows: list[dict] = []
    canon_train = {_canon_key(k) for k in train_recipes}

    head = None
    head_cache: dict[tuple, float] = {}
    if args.recipe_prop_head:
        if not multi:
            raise SystemExit("FATAL: --recipe-prop-head only applies with --n-samples > 1 (multi-candidate mode)")
        head = load_head(args.recipe_prop_head, goal2, device=args.device, strict=True)
        print(
            f"recipe-prop head {args.recipe_prop_head}: unseen-recipe holdout "
            f"{json.dumps(head.metrics.get('internal_holdout_unseen_recipes', {}))}",
            flush=True,
        )

    def head_scorer(cs: list[dict]):
        """y_hat per candidate; recipes repeat a lot across queries, so cache by recipe key."""
        import numpy as np

        keys = [_recipe_key(c) for c in cs]
        todo = [k for k in dict.fromkeys(keys) if k not in head_cache]
        if todo:
            for k, v in zip(todo, head.predict_recipes(goal2, todo)):
                head_cache[k] = float(v)
        return np.array([head_cache[k] for k in keys], dtype=float)

    need_retr = args.mode in ("retrieve", "hybrid")
    pool_emb = pool_meta = None
    if need_retr:
        print(f"building pool emb n={len(pool)} recipe_aligned={recipe_aligned} ...", flush=True)
        ids = []
        metas = []
        for _, r in pool.iterrows():
            m, l, t = str(r["metal_key"]), str(r["linker_set"]), str(r["topology"])
            if recipe_aligned:
                ids.append(rtok.encode_recipe(m, l, t))
            else:
                s = recipe_to_moformer_mofid(m, l, t)
                ids.append(tok.encode(s, max_length=L, truncation=True, padding="max_length"))
            metas.append({"mofid": f"{m};;{l};;{t}", "metal_key": m, "linker_set": l, "topology": t})
        emb = []
        if raw_latent:
            enc = goal2.enc
        else:
            enc = goal1.teacher if hasattr(goal1, "teacher") else goal1.ctx
        enc.eval()
        bs = 64
        for i in range(0, len(ids), bs):
            batch = torch.tensor(ids[i : i + bs], dtype=torch.long, device=args.device)
            with torch.no_grad():
                z = enc(batch) if recipe_aligned else enc.forward_tokens(batch)
                if not raw_latent:
                    z = F.layer_norm(z, (z.size(-1),))
            emb.append(F.normalize(z.float(), dim=-1).cpu())
        pool_emb = torch.cat(emb, dim=0)
        pool_meta = metas
        print(f"  pool_emb {tuple(pool_emb.shape)}", flush=True)

    q = pd.read_csv(args.queries).dropna(subset=["y"]).reset_index(drop=True)
    if args.limit:
        q = q.head(args.limit)

    def enc_row(m, l, t, device):
        if recipe_aligned:
            ids = rtok.encode_recipe(str(m), str(l), str(t))
        else:
            s = recipe_to_moformer_mofid(str(m), str(l), str(t))
            ids = tok.encode(s, max_length=L, truncation=True, padding="max_length")
        return torch.tensor([ids], dtype=torch.long, device=device)

    cfm_kw = {}
    cfm_start = None
    if kind == "cfm":
        if args.n_steps > 0:
            cfm_kw["n_steps"] = args.n_steps
        if args.cfg_scale > 0:
            cfm_kw["cfg_scale"] = args.cfg_scale
        cfm_start = (
            str(args.start_mode)
            if args.start_mode
            else str(getattr(goal1, "start_mode", "neighbour"))
        )
        cfm_kw["start_mode"] = cfm_start
        if multi and cfm_start != "noise":
            raise SystemExit("FATAL: --n-samples > 1 requires CFM start_mode=noise (pass --start-mode noise)")
        print(
            f"CFM sample start_mode={cfm_start} (ckpt default={getattr(goal1, 'start_mode', '?')}) "
            f"cfg_scale={cfm_kw.get('cfg_scale', getattr(goal1, 'cfg_scale', '?'))} "
            f"n_steps={cfm_kw.get('n_steps', getattr(goal1, 'n_steps', '?'))} "
            f"decode_temperature={args.temperature}",
            flush=True,
        )
    eff_cfg = float(cfm_kw.get("cfg_scale", getattr(goal1, "cfg_scale", 0.0))) if kind == "cfm" else None
    eff_steps = int(cfm_kw.get("n_steps", getattr(goal1, "n_steps", 0))) if kind == "cfm" else None
    z_norms: list[float] = []
    valid_sample_fracs: list[float] = []
    z_norm_ref = None
    if kind == "cfm":
        z_norm_ref = float(((goal1.z_mean.float() ** 2 + goal1.z_std.float() ** 2).sum()).sqrt())

    # ---------------- multi-sample: batched, sharded, resumable generation ----------------
    results: dict[str, dict] = {}
    base_seed = max(int(args.seed), 0)
    if multi:
        import time

        q["_qidx"] = range(len(q))
        q = q[q["_qidx"] % max(args.num_shards, 1) == args.shard_index].reset_index(drop=True)
        dev = str(args.device)
        qb = int(args.query_batch) if args.query_batch > 0 else max(1, (2048 if dev.startswith("cuda") else 256) // n_samples)
        jpath = args.journal or args.out.with_name(args.out.stem + ".journal.jsonl")
        jconfig = {
            "n_samples": n_samples,
            "temperature": float(args.temperature),
            "cfg_scale": eff_cfg,
            "n_steps": eff_steps,
            "seed": base_seed,
            "prefer_novel": bool(args.prefer_novel),
            "max_novel_cands": int(args.max_novel_cands),
            "max_other_cands": int(args.max_other_cands),
            "allow_unknown_parts": bool(args.allow_unknown_parts),
            "recipe_prop_head": str(args.recipe_prop_head) if args.recipe_prop_head else None,
            "ckpt": str(args.ckpt),
            "queries": str(args.queries),
            "limit": int(args.limit),
            "num_shards": int(args.num_shards),
            "shard_index": int(args.shard_index),
        }
        if args.no_resume and jpath.is_file():
            jpath.unlink()
        results = _load_journal(jpath, jconfig)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        if not jpath.is_file():
            jpath.write_text(json.dumps({"_config": jconfig}) + "\n")
        qids_all = [str(r.get("material_id", r.get("stem", ""))) for _, r in q.iterrows()]
        todo_idx = [i for i, qid in enumerate(qids_all) if qid not in results]
        print(
            f"[gen] shard {args.shard_index}/{args.num_shards}: {len(q)} queries, {len(results)} resumed from "
            f"{jpath.name}, {len(todo_idx)} to do; query_batch={qb} rows/batch={qb * n_samples} device={dev} "
            f"threads={torch.get_num_threads()} seed={base_seed}",
            flush=True,
        )
        t_gen0 = time.time()
        n_done0 = 0
        d_model = int(goal1.d_model)
        z_mean_c = goal1.z_mean.detach().float().cpu()
        z_std_c = goal1.z_std.detach().float().cpu()
        with open(jpath, "a") as jf:
            for b0 in range(0, len(todo_idx), qb):
                bi = todo_idx[b0 : b0 + qb]
                sub = q.iloc[bi]
                # per-query noise: z_0 = N(z_mean, z_std) drawn from a generator seeded by (seed, global qidx),
                # so the result for a query is identical for any batch size / shard layout
                z0s, ys = [], []
                for _, r in sub.iterrows():
                    g = torch.Generator(device="cpu")
                    g.manual_seed((base_seed * 1_000_003 + int(r["_qidx"])) % (2**62))
                    z0s.append(torch.randn(n_samples, d_model, generator=g) * z_std_c + z_mean_c)
                    ys.append(float(r["y"]))
                with torch.no_grad():
                    z0 = torch.cat(z0s, 0).to(dev)
                    y_b = torch.tensor(ys, dtype=torch.float32).repeat_interleave(n_samples).to(dev)
                    if float(args.temperature) > 1e-6:
                        torch.manual_seed((base_seed * 1_000_003 + int(sub["_qidx"].iloc[0]) + 7) % (2**62))
                    z_b = goal1.sample_z(None, y_b, y_neigh=None, z0=z0, **cfm_kw)
                    preds_b = _decode(goal2, z_b, args.temperature)
                    zn = z_b.float().norm(dim=-1).view(len(bi), n_samples).mean(dim=1).cpu().tolist()
                lines = []
                for k, (_, r) in enumerate(sub.iterrows()):
                    preds_q = preds_b[k * n_samples : (k + 1) * n_samples]
                    ranked_q, info_q = _rank_candidates(
                        preds_q,
                        train_recipes,
                        known,
                        args.prefer_novel,
                        canon_train=canon_train,
                        scorer=head_scorer if head is not None else None,
                        y_star=ys[k],
                        max_novel=args.max_novel_cands,
                        max_other=args.max_other_cands,
                    )
                    qid = qids_all[bi[k]]
                    rec = {
                        "qid": qid,
                        "qidx": int(r["_qidx"]),
                        "vf": sum(_syntactic_ok(p, known) for p in preds_q) / len(preds_q),
                        "zn": float(zn[k]),
                        "info": info_q,
                        "ranked": [{kk: c[kk] for kk in _CAND_KEYS} for c in ranked_q],
                    }
                    results[qid] = rec
                    lines.append(json.dumps(rec))
                jf.write("\n".join(lines) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
                n_done0 += len(bi)
                el = time.time() - t_gen0
                print(
                    f"[gen] shard {args.shard_index}: {n_done0}/{len(todo_idx)} queries "
                    f"({el:.0f}s, {el / max(n_done0, 1):.2f}s/query, ETA {el / max(n_done0, 1) * (len(todo_idx) - n_done0):.0f}s)",
                    flush=True,
                )

    rows = []
    z_dump = []
    for _, qr in q.iterrows():
        yi = float(qr["y"])
        q_id = str(qr.get("material_id", qr.get("stem", "")))
        q_parent = str(qr.get("parent", q_id))
        cand = pool[pool["parent"].astype(str) != q_parent]
        if cand.empty:
            continue
        d = (cand["y"].astype(float) - yi).abs()
        # noise CFM: still pick a dummy neighbour row for token shape / logging only
        neighs = cand.loc[d.nsmallest(min(args.k, len(cand))).index]

        with torch.no_grad():
            y_t = torch.tensor([yi], device=args.device)
            # Decode EACH neighbour independently — never mean z in latent space
            cand_preds = []
            z_hat_list = []
            ranked: list[dict] = []
            rinfo: dict = {}
            if multi:
                # decoded in the batched pass above (results[q_id]); restored from the journal on resume
                rec = results[q_id]
                for c in rec["ranked"]:
                    for kk in ("head_y_hat", "head_abs_err"):
                        c[kk] = float("nan") if c[kk] is None else float(c[kk])
                ranked, rinfo = rec["ranked"], rec["info"]
                z_norms.append(rec["zn"])
                valid_sample_fracs.append(rec["vf"])
                best = ranked[0]
                cand_preds = [best]
                z_hat_list = [None]
            for _, n in ([] if multi else neighs.iterrows()):
                nt = enc_row(n["metal_key"], n["linker_set"], n["topology"], args.device)
                y_n = float(n["y"]) if "y" in n.index and pd.notna(n["y"]) else yi
                y_nt = torch.tensor([y_n], device=args.device, dtype=y_t.dtype)
                if kind == "cfm":
                    # start_mode=noise: z_0 ~ N(z_mean,z_std); neigh tokens only provide batch shape
                    zh = goal1.sample_z(
                        nt,
                        y_t,
                        y_neigh=None if cfm_start == "noise" else y_nt,
                        **cfm_kw,
                    )
                    z_dec = zh  # raw — NO LayerNorm, NO bridge
                elif kind == "translator" or raw_latent:
                    zh = goal1.predict_z(nt, y_t, y_neigh=y_nt)
                    z_dec = zh
                elif kind == "combined":
                    zh = goal1.predict_z(nt, y_t)
                    z_dec = model.predict_z_bridged(nt, y_t)
                else:
                    zh = goal1.predict_z(nt, y_t)
                    z_dec = zh
                z_hat_list.append(zh)
                cand_preds.append(_decode(goal2, z_dec, args.temperature if kind == "cfm" else 0.0)[0])

            # report closest-y neighbour decode (first in sorted list)
            ar_pred = cand_preds[0]
            z_mof = z_hat_list[0]
            if z_mof is not None:
                z_dump.append(F.normalize(z_mof.float().cpu(), dim=-1))

            retr_pred = None
            if need_retr:
                zq = F.normalize(z_mof.float().cpu(), dim=-1)
                sims = pool_emb @ zq.squeeze(0)
                parent_mask = pool["parent"].astype(str) == q_parent
                sims = sims.clone()
                sims[parent_mask.to_numpy()] = -1e9
                j = int(sims.argmax().item())
                retr_pred = dict(pool_meta[j])
                retr_pred["retr_sim"] = float(sims[j])

            if args.mode == "ar":
                blended, src = ar_pred, "ar"
            elif args.mode == "retrieve":
                blended, src = retr_pred, "retrieve"
            else:
                if _recipe_ok(ar_pred):
                    blended, src = ar_pred, "ar"
                else:
                    blended, src = retr_pred, "retrieve_fallback"

        true_m = str(qr.get("metal_key", ""))
        true_l = str(qr.get("linker_set", ""))
        true_t = str(qr.get("topology", ""))
        exact = int(
            blended["metal_key"] == true_m
            and blended["linker_set"] == true_l
            and blended["topology"] == true_t
        )
        rows.append(
            {
                "query_id": q_id,
                "y": yi,
                "true_mofid": qr.get("mofid", ""),
                "true_metal_key": true_m,
                "true_linker_set": true_l,
                "true_topology": true_t,
                "pred_mofid": blended["mofid"],
                "pred_metal_key": blended["metal_key"],
                "pred_linker_set": blended["linker_set"],
                "pred_topology": blended["topology"],
                "exact_recipe": exact,
                "metal_ok": int(blended["metal_key"] == true_m),
                "linker_ok": int(blended["linker_set"] == true_l),
                "topo_ok": int(blended["topology"] == true_t),
                "n_neighbours": int(len(neighs)),
                "n_ar_cands": int(len(cand_preds)),
                "pred_src": src,
                "ar_mofid": ar_pred.get("mofid", ""),
                "neigh_mofid": f"{neighs.iloc[0]['metal_key']};;{neighs.iloc[0]['linker_set']};;{neighs.iloc[0]['topology']}",
                "retr_sim": (retr_pred or {}).get("retr_sim", ""),
                "pred_novel": int(_syntactic_ok(blended, known) and _recipe_key(blended) not in train_recipes),
                "n_samples": n_samples,
                "n_unique_cands": rinfo.get("n_unique_all", len(ranked) if ranked else 1),
                "n_valid_cands": rinfo.get("n_valid_all", int(_syntactic_ok(blended, known))),
                "n_novel_cands": rinfo.get("n_novel_all", 0),
                "n_novel_strict_cands": rinfo.get("n_novel_strict_all", 0),
                "n_kept_cands": len(ranked) if ranked else 1,
                "valid_sample_frac": valid_sample_fracs[-1] if (multi and valid_sample_fracs) else "",
                "head_y_hat": ranked[0].get("head_y_hat", "") if ranked else "",
                "head_abs_err": ranked[0].get("head_abs_err", "") if ranked else "",
            }
        )
        if multi:
            rows[-1]["qidx"] = int(qr["_qidx"])
            rows[-1]["z_norm"] = z_norms[-1]
        if ranked:
            nov_err = [c["head_abs_err"] for c in ranked if c["is_novel"] and c["head_abs_err"] == c["head_abs_err"]]
            rows[-1]["head_top1_novel_abs_err"] = nov_err[0] if nov_err else ""
            rows[-1]["head_mean_novel_abs_err"] = float(sum(nov_err) / len(nov_err)) if nov_err else ""
        for c in ranked:
            cand_rows.append(
                {
                    "query_id": q_id,
                    "y": yi,
                    "true_mofid": qr.get("mofid", ""),
                    "true_metal_key": true_m,
                    "true_linker_set": true_l,
                    "true_topology": true_t,
                    "cand_rank": c["cand_rank"],
                    "pred_mofid": c["mofid"],
                    "pred_metal_key": c["metal_key"],
                    "pred_linker_set": c["linker_set"],
                    "pred_topology": c["topology"],
                    "votes": c["votes"],
                    "n_samples": n_samples,
                    "is_valid": c["is_valid"],
                    "is_novel": c["is_novel"],
                    "is_novel_strict": c["is_novel_strict"],
                    "head_y_hat": c["head_y_hat"],
                    "head_abs_err": c["head_abs_err"],
                    "selected": int(c["cand_rank"] == 0),
                    "exact_recipe": int(
                        c["metal_key"] == true_m and c["linker_set"] == true_l and c["topology"] == true_t
                    ),
                    "metal_ok": int(c["metal_key"] == true_m),
                    "linker_ok": int(c["linker_set"] == true_l),
                    "topo_ok": int(c["topology"] == true_t),
                    "neigh_mofid": f"{neighs.iloc[0]['metal_key']};;{neighs.iloc[0]['linker_set']};;{neighs.iloc[0]['topology']}",
                }
            )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    if z_dump:
        Z = torch.cat(z_dump, 0)
        s = Z @ Z.T
        n = s.size(0)
        off = float((s.sum() - s.diag().sum()) / max(n * (n - 1), 1))
        print(
            f"zhat_offdiag_cos={off:.4f} unique_pred={out.pred_mofid.nunique()}/{len(out)} "
            f"kind={kind} k={args.k}",
            flush=True,
        )
    print(
        f"wrote {args.out} mode={args.mode} n={len(out)} exact={out.exact_recipe.mean():.4f} "
        f"metal={out.metal_ok.mean():.4f} linker={out.linker_ok.mean():.4f} "
        f"topo={out.topo_ok.mean():.4f}",
        flush=True,
    )
    if "pred_src" in out.columns:
        print(out["pred_src"].value_counts().to_string())
    if multi:
        cdf = pd.DataFrame(cand_rows)
        args.candidates_out.parent.mkdir(parents=True, exist_ok=True)
        cdf.to_csv(args.candidates_out, index=False)
        static = {
            "n_samples": n_samples,
            "temperature": float(args.temperature),
            "prefer_novel": bool(args.prefer_novel),
            "max_novel_cands": int(args.max_novel_cands),
            "cfg_scale": eff_cfg,
            "n_steps": eff_steps,
            "z_norm_ref_noise_prior": z_norm_ref,
            "recipe_prop_head": str(args.recipe_prop_head) if head is not None else None,
            "head_unseen_recipe_val": head.metrics.get("arc_val_unseen_in_fit") if head is not None else None,
            "seed": base_seed,
        }
        stats = compute_gen_stats(out, static, str(args.candidates_out), head is not None)
        stats.update(
            shard_index=int(args.shard_index),
            num_shards=int(args.num_shards),
            device=str(args.device),
            query_batch=int(qb),
        )
        args.out.with_name(args.out.stem + "_gen_stats.json").write_text(json.dumps(stats, indent=2))
        print("MULTI-SAMPLE " + json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
