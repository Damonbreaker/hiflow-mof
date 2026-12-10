"""Score a generation directory with the property surrogate (Ablation-20 critic).

    python after_break/ablation_20_property_flow/score_generated.py \\
        --critic-run-dir  $HYDRA_JOBS/singlerun/ablation_20_co2_up_20k/critic_escn \\
        [--eval-run-dir   .../critic_mace] \\
        --gen-dir   .../stage3_flow/gen_g2.0 \\
        --cloud     after_break/ablation_20_property_flow/clouds/property_cloud_co2_up_20k.pt \\
        --query-csv data/odac_nle150_prop_co2_up_20k/queries_test.csv \\
        --out       .../stage3_flow/gen_g2.0/scores.json

For each query y_q (``energy_total`` in the query CSV) and each of its k
candidates the surrogate gives y_hat. Reported, per stratum (all / parent seen
in train / parent unseen):

``retrieval_label_gap``      |y_neighbour (true label) - y_q|  (what retrieval alone promises)
``retrieval_sur_err``        |y_hat(neighbour structure) - y_q|  (surrogate view of retrieval-only)
``flow_sur_err_mean``        mean over candidates |y_hat(generated) - y_q|
``flow_sur_err_selected``    best of k by the selector surrogate, scored by the evaluator
``retrieval_sur_err_selected`` best of k neighbours by the same rule (selection-only baseline)
``flow_shift_frac``          mean minimum-image fractional displacement flow moved atoms
``length_change_frac``       mean relative change of cell lengths
``flow_beats_retrieval_sur`` 1 if best-of-k flow |y_hat - y_q| < best-of-k neighbour |y_hat - y_q|
``flow_beats_retrieval_label`` 1 if best-of-k flow |y_hat - y_q| < |y_neighbour_true_label - y_q|
                             (strict: generated structure closer to target than the retrieved label gap)
``delta_sur_selected``       retrieval_sur_err_selected - flow_sur_err_selected (>0 means flow wins)

Selecting and scoring with one surrogate is optimistic; pass ``--eval-run-dir``
(another backbone) to score the selected candidates independently. If
``flow_beats_retrieval_*`` is not clearly > 0.5 on unseen parents, the run is
still retrieval.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from after_break.checkpoints import _load_run_from_hparams
from after_break.property_cloud import PropertyCloud


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _data(frac, types, lengths, angles) -> Data:
    n = int(np.asarray(types).reshape(-1).shape[0])
    return Data(
        frac_coords=torch.as_tensor(frac, dtype=torch.float32).view(n, 3),
        atom_types=torch.as_tensor(types, dtype=torch.long).view(n),
        lengths=torch.as_tensor(lengths, dtype=torch.float32).view(1, 3),
        angles=torch.as_tensor(angles, dtype=torch.float32).view(1, 3),
        num_atoms=torch.tensor([n], dtype=torch.long),
        num_nodes=n,  # PyG Batch leaves num_nodes=None unless set; critic encode needs it
    )


@torch.no_grad()
def predict_many(model, structures: list[Data], device, batch_size: int) -> np.ndarray:
    out = []
    for i in range(0, len(structures), batch_size):
        batch = Batch.from_data_list(structures[i : i + batch_size]).to(device)
        out.append(model.predict_property(batch).view(-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--critic-run-dir", required=True)
    ap.add_argument("--eval-run-dir", default="")
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--query-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--labels",
        default="",
        help="mof_labels.csv: if set, retrieval_label_gap uses the neighbour's true property "
        "label (needed when the retrieval cloud is DFT-energy keyed).",
    )
    ap.add_argument("--property", default="", help="column in --labels (required with --labels)")
    ap.add_argument("--train-csv", default="", help="maps neighbor material_id -> mof_name")
    args = ap.parse_args()
    device = torch.device(args.device)

    gen = Path(args.gen_dir)
    payload = torch.load(gen / "eval_gen.pt", map_location="cpu", weights_only=False)
    jobs = json.loads((gen / "queries.json").read_text())

    y_by_mof = None
    mid_to_mof = {}
    if args.labels:
        if not args.property or not args.train_csv:
            raise SystemExit("--labels needs --property and --train-csv")
        lab = pd.read_csv(args.labels).set_index("mof_name")[args.property]
        if "_up_" in args.property or "_wc_" in args.property:
            lab = np.log1p(lab.clip(lower=0.0).astype(float))
        y_by_mof = lab
        tr = pd.read_csv(args.train_csv, usecols=["material_id", "mof_name"])
        mid_to_mof = {str(a): str(b) for a, b in zip(tr["material_id"], tr["mof_name"])}
    counts = _np(payload["num_atoms"]).astype(int).reshape(-1)
    if len(jobs) != len(counts):
        raise SystemExit(f"{len(jobs)} jobs vs {len(counts)} generated crystals")
    frac = _np(payload["frac_coords"])
    types = _np(payload["atom_types"]).reshape(-1)
    lengths, angles = _np(payload["lengths"]), _np(payload["angles"])
    offs = np.concatenate([[0], np.cumsum(counts)])
    cloud = PropertyCloud.load(args.cloud)
    queries = pd.read_csv(args.query_csv, dtype={"material_id": str})
    meta = queries.set_index("material_id")

    flow = [
        _data(frac[offs[i] : offs[i + 1]], types[offs[i] : offs[i + 1]], lengths[i], angles[i])
        for i in range(len(jobs))
    ]
    nb_geo = [cloud.geometry(int(j["neighbor_index"])) for j in jobs]
    nb = [_data(g["frac_coords"], g["atom_types"], g["lengths"], g["angles"]) for g in nb_geo]

    selector, _, ck = _load_run_from_hparams(args.critic_run_dir, device)
    selector.eval()
    print("selector", ck)
    evaluator = selector
    if args.eval_run_dir:
        evaluator, _, ck2 = _load_run_from_hparams(args.eval_run_dir, device)
        evaluator.eval()
        print("evaluator", ck2)
    yf_sel = predict_many(selector, flow, device, args.batch_size)
    yn_sel = predict_many(selector, nb, device, args.batch_size)
    if evaluator is selector:
        yf_ev, yn_ev = yf_sel, yn_sel
    else:
        yf_ev = predict_many(evaluator, flow, device, args.batch_size)
        yn_ev = predict_many(evaluator, nb, device, args.batch_size)

    by_query: dict[str, list[int]] = defaultdict(list)
    for i, job in enumerate(jobs):
        by_query[str(job["query_id"])].append(i)

    rows = []
    for qid, idx in by_query.items():
        yq = float(jobs[idx[0]]["query_energy"])
        e_f_sel = np.abs(yf_sel[idx] - yq)
        e_n_sel = np.abs(yn_sel[idx] - yq)
        pick_f, pick_n = idx[int(np.argmin(e_f_sel))], idx[int(np.argmin(e_n_sel))]
        shifts, dl = [], []
        for i in idx:
            if int(counts[i]) == int(nb_geo[i]["num_atoms"]):
                d = frac[offs[i] : offs[i + 1]] - _np(nb_geo[i]["frac_coords"])
                d -= np.round(d)
                shifts.append(float(np.linalg.norm(d, axis=1).mean()))
            dl.append(float(np.mean(np.abs(lengths[i] / _np(nb_geo[i]["lengths"]) - 1.0))))
        stratum = None
        if qid in meta.index and "parent_in_train" in meta.columns:
            stratum = int(meta.loc[qid, "parent_in_train"])
        label_gaps = []
        for i in idx:
            if y_by_mof is not None:
                mof = mid_to_mof.get(str(jobs[i]["neighbor_id"]))
                if mof is None or mof not in y_by_mof.index or pd.isna(y_by_mof.loc[mof]):
                    label_gaps.append(abs(float(jobs[i]["neighbor_energy"]) - yq))
                else:
                    label_gaps.append(abs(float(y_by_mof.loc[mof]) - yq))
            else:
                label_gaps.append(abs(float(jobs[i]["neighbor_energy"]) - yq))
        best_label_gap = float(min(label_gaps))
        flow_sel_err = float(abs(yf_ev[pick_f] - yq))
        retr_sel_err = float(abs(yn_ev[pick_n] - yq))
        rows.append(
            {
                "query_id": qid,
                "y_query": yq,
                "parent_in_train": stratum,
                "retrieval_label_gap": float(np.mean(label_gaps)),
                "retrieval_label_gap_best": best_label_gap,
                "retrieval_sur_err": float(np.mean(np.abs(yn_ev[idx] - yq))),
                "flow_sur_err_mean": float(np.mean(np.abs(yf_ev[idx] - yq))),
                "flow_sur_err_selected": flow_sel_err,
                "retrieval_sur_err_selected": retr_sel_err,
                "delta_sur_selected": float(retr_sel_err - flow_sel_err),
                "flow_beats_retrieval_sur": float(flow_sel_err < retr_sel_err - 1e-12),
                "flow_beats_retrieval_label": float(flow_sel_err < best_label_gap - 1e-12),
                "flow_shift_frac": float(np.mean(shifts)) if shifts else float("nan"),
                "length_change_frac": float(np.mean(dl)),
                "selected_job": int(pick_f),
            }
        )

    keys = [k for k in rows[0] if k not in ("query_id", "y_query", "parent_in_train", "selected_job")]
    summary = {"gen_dir": str(gen), "eval_setting": payload.get("eval_setting"),
               "selector": str(args.critic_run_dir), "evaluator": args.eval_run_dir or "same",
               "success_rule": "flow beats neighbour if flow_beats_retrieval_sur (and ideally _label) mean > 0.5 on parent_unseen"}
    for name, sel in (
        ("all", lambda r: True),
        ("parent_seen", lambda r: r["parent_in_train"] == 1),
        ("parent_unseen", lambda r: r["parent_in_train"] == 0),
    ):
        sub = [r for r in rows if sel(r)]
        summary[name] = {"n_queries": len(sub), **{k: _stats([r[k] for r in sub]) for k in keys}}
        if sub:
            summary[name]["frac_flow_beats_retrieval_sur"] = float(np.mean([r["flow_beats_retrieval_sur"] for r in sub]))
            summary[name]["frac_flow_beats_retrieval_label"] = float(np.mean([r["flow_beats_retrieval_label"] for r in sub]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "per_query": rows}, indent=2))
    print(json.dumps({k: summary["all"].get(k) for k in (
        "n_queries", "flow_sur_err_selected", "retrieval_sur_err_selected", "delta_sur_selected",
        "frac_flow_beats_retrieval_sur", "frac_flow_beats_retrieval_label", "retrieval_label_gap",
    )}, indent=2))


if __name__ == "__main__":
    main()
