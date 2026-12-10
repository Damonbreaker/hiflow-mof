"""Registry of every ablation: what it tests, where its runs live, how it is compared with Ablation 7.

Only Ablation 7 (RetFlow) is the reference. Ablations fall into four groups by the
*kind of comparison that is honest*:

``flow``      produces crystals through the same property-cloud generator as Ablation 7, so it
              is scored on the same query set with the same metrics (UMA single-point error
              against the query energy, GenEval, seen/unseen parent, paired difference to
              Ablation 7 with a bootstrap CI). Evaluated by ``pragya/eval_vs_ab7.pbs``.
``prior``     trains a Stage-1/2 prior only (atom count, composition, lattice). Not a generator,
              so it cannot be compared with Ablation 7 on structures. It is compared on its own
              validation metrics (from ``run.metrics.log``), next to the Ablation 7 Stage 2 run,
              and is only upgraded to ``flow`` if it is chained into a Stage 3 flow.
``dataset``   the Ablation 7 method on another dataset (MP-20, N > 150). Reported as its own
              rows with its own retrieval baseline, never mixed into the ODAC table.
``tool``      critic / diagnostic / probe; evaluated by what it ranks or measures.

``tag`` is the directory under ``$HYDRA_JOBS/singlerun/``; ``runs`` are sub-directories of it.
``resume`` is the command that resubmits the run from its ``last.ckpt``.
"""
from __future__ import annotations

REF = "ab7"

A = "bash after_break"

ENTRIES: list[dict] = [
    dict(id="ab7", name="Ablation 7 (RetFlow, reference)", kind="flow", tag="ablation_7_energy_cond",
         runs=["stage2_energy", "stage3_flow"], eval_dir="stage3_flow",
         question="Energy-conditioned retrieval-anchored flow.",
         resume=[f"{A}/ablation_7_energy_cond/pragya/submit.sh stage3"]),
    dict(id="ab6", name="Ablation 6: retrieval + flow, prior not energy-conditioned", kind="flow",
         tag="ablation_6_property_cloud", runs=["stage3_flow"], eval_dir="stage3_flow",
         question="What does conditioning the prior on energy add over retrieval alone?",
         resume=[f"{A}/ablation_6_property_cloud/pragya/submit.sh stage3"]),
    dict(id="ab7_joint", name="Ablation 7 joint: Stage 2 + Stage 3 trained with one loss", kind="flow",
         tag="ablation_7_joint", runs=["joint_flow"], eval_dir="joint_flow",
         question="Does joint training of prior and flow beat the staged recipe?",
         resume=[f"{A}/ablation_7_joint/pragya/submit.sh"]),
    dict(id="ab7_pool_s3", name="Ablation 7 pool: random same-N energy-pool starts (staged)", kind="flow",
         tag="ablation_7_pool", runs=["stage3_flow"], eval_dir="stage3_flow",
         question="Does a diverse start pool beat the single nearest neighbour?",
         resume=[f"{A}/ablation_7_pool/pragya/submit.sh stage3"]),
    dict(id="ab7_pool_joint", name="Ablation 7 pool: random energy-pool starts (joint)", kind="flow",
         tag="ablation_7_pool", runs=["joint_flow"], eval_dir="joint_flow",
         question="Same, with joint prior+flow training.",
         resume=[f"{A}/ablation_7_pool/pragya/submit.sh joint"]),
    dict(id="ab15_joint", jobs=["ab15j_escn"], name="Ablation 15 joint: trainable eSCN prior + flow", kind="flow",
         tag="ablation_15_joint", runs=["escn_joint"], eval_dir="escn_joint",
         question="Does a trainable equivariant encoder in the prior beat frozen UMA pooling?",
         resume=[f"{A}/ablation_15_joint/pragya/submit.sh"]),
    dict(id="ab16_joint", jobs=["ab16j_lora"], name="Ablation 16 joint: LoRA-UMA prior + flow", kind="flow",
         tag="ablation_16_joint", runs=["lora_joint"], eval_dir="lora_joint",
         question="Do low-rank adapters on UMA help the prior?",
         resume=[f"{A}/ablation_16_joint/pragya/submit.sh"]),
    dict(id="ab17_joint", jobs=["ab17j_neq"], name="Ablation 17 joint: radial (NequIP-style) prior + flow", kind="flow",
         tag="ablation_17_joint", runs=["nequip_joint"], eval_dir="nequip_joint",
         question="Does a radial MPNN prior help?",
         resume=[f"{A}/ablation_17_joint/pragya/submit.sh"]),
    dict(id="ab1", name="Ablation 1: staged p(N|z) -> composition/lattice -> flow", kind="prior",
         tag="ablation_1_study", runs=["stage1_n", "stage1_n_hier", "stage2_props", "stage2_props_hier",
                                       "stage3_flow_uma-ft-l1", "stage3_flow_hier_uma-ft-l1"],
         question="Staged training of the sequential prior (no retrieval, no energy).",
         resume=[f"{A}/ablation_1_study/pragya/submit.sh 123"]),
    dict(id="ab2", name="Ablation 2: attention pool in Stage 1", kind="prior", tag="ablation_2_attn_pool",
         runs=["stage1_n_attn", "stage1_n_hier_attn"], question="Attention vs mean pooling for N.",
         resume=[f"{A}/ablation_2_attn_pool/pragya/submit.sh both"]),
    dict(id="ab3", name="Ablation 3: atom count from [z, energy]", kind="prior", tag="ablation_3_energy_total",
         runs=["stage1_n_mean_etot", "stage1_n_attn_etot", "stage1_n_hier_mean_etot", "stage1_n_hier_attn_etot"],
         question="Energy leaks N (corr -0.98).", resume=[f"{A}/ablation_3_energy_total/pragya/submit.sh all"]),
    dict(id="ab4", name="Ablation 4: paper bitwise head", kind="prior", tag="ablation_4_paper_bitwise",
         runs=["stage1_n_paper_mean", "stage1_n_paper_attn", "stage1_n_paper_hier_mean", "stage1_n_paper_hier_attn"],
         question="Maat & Bloem bitwise head for N.", resume=[f"{A}/ablation_4_paper_bitwise/pragya/submit.sh all"]),
    dict(id="ab5", name="Ablation 5: pooled UMA to bitwise head, no KL", kind="prior", tag="ablation_5_no_kl",
         runs=["stage1_n_mean", "stage1_n_attn", "stage1_n_hier_mean", "stage1_n_hier_attn"],
         question="Is the VAE bottleneck needed for N?", resume=[f"{A}/ablation_5_no_kl/pragya/submit.sh all"]),
    dict(id="ab9", name="Ablation 9: neighbour code -> true code (JEPA delta)", kind="prior",
         tag="ablation_9_jepa_delta",
         runs=["stage2_cdvae_categorical", "stage2_cdvae_bitwise", "stage2_prev_categorical", "stage2_prev_bitwise"],
         question="Predict the true code from the neighbour code.",
         resume=[f"{A}/ablation_9_jepa_delta/pragya/submit.sh stage2 all"]),
    dict(id="ab10", name="Ablation 10: JEPA with count objective", kind="prior", tag="ablation_10_jepa_count",
         runs=["stage2_categorical", "stage2_bitwise"], question="Absolute count on the true code.",
         resume=[f"{A}/ablation_10_jepa_count/pragya/submit.sh stage2 all"]),
    dict(id="ab11", name="Ablation 11: cross-MOF neighbours", kind="prior", tag="ablation_11_cross_mof",
         runs=["stage2_categorical", "stage2_bitwise"], question="Neighbours from other MOFs only.",
         resume=[]),
    dict(id="ab12", name="Ablation 12: sum-pool codes", kind="prior", tag="ablation_12_sum_pool",
         runs=["stage2_categorical", "stage2_bitwise"], question="Sum instead of mean pooling.", resume=[]),
    dict(id="ab13", name="Ablation 13: attention JEPA", kind="prior", tag="ablation_13_attention_jepa",
         runs=["stage1_delta"], question="Attention-pooled delta predictor.", resume=[]),
    dict(id="ab14", name="Ablation 14: objectives (ascent, delta, lattice, composition distance)", kind="prior",
         tag="ablation_14_objectives",
         runs=["ascent", "dn_sum_cat", "dn_sum_bit", "dn_attn_cat", "dn_attn_bit", "lattice", "comp_cos", "comp_jac"],
         question="Which neighbour-to-target objective is learnable?",
         resume=[f"{A}/ablation_14_objectives/pragya/submit.sh"]),
    dict(id="ab15_s2", name="Ablation 15: trainable MPNN prior (backbone x objective, 20 runs)", kind="prior",
         tag="ablation_15_trainable_mpnn",
         runs=[f"{b}_{t}" for b in ("escn", "mace", "equiformer_v2", "uma")
               for t in ("stage2", "ascent", "composition", "delta_n", "lattice")],
         question="Stage 2 validation of trainable encoders (escn_stage2 feeds ab15_joint).",
         resume=[f"{A}/ablation_15_trainable_mpnn/pragya/submit.sh escn stage2"]),
    dict(id="ab16_s2", name="Ablation 16: LoRA-UMA Stage 2", kind="prior", tag="ablation_16_lora_uma",
         runs=["stage2"], question="Feeds ab16_joint.", resume=[f"{A}/ablation_16_lora_uma/pragya/submit.sh"]),
    dict(id="ab17_s2", name="Ablation 17: radial MPNN Stage 2", kind="prior", tag="ablation_17_nequip",
         runs=["stage2"], question="Feeds ab17_joint.", resume=[f"{A}/ablation_17_nequip/pragya/submit.sh"]),
    dict(id="ab7_mp20", name="Ablation 7 on MP-20", kind="dataset", tag="ablation_7_mp20",
         runs=["stage2_energy", "stage3_flow"], question="Does the method transfer to small inorganic cells?",
         resume=[f"{A}/ablation_7_mp20/pragya/submit.sh stage3"]),
    dict(id="ab8", name="Ablation 8: N > 150", kind="dataset", tag="ablation_8_gt150",
         runs=["stage2_energy", "stage3_flow"], question="Does the method scale to larger cells?",
         resume=[f"{A}/ablation_8_gt150/pragya/submit.sh stage3"]),
    dict(id="ab18", name="Ablation 18: structure critic", kind="tool", tag="ablation_18_structure_critic",
         runs=["escn_critic", "mace_critic"], question="Learned energy critic for ranking.",
         resume=[f"{A}/ablation_18_structure_critic/pragya/submit.sh"]),
]

BY_ID = {e["id"]: e for e in ENTRIES}

# Prerequisite runs (a joint run warm-starts from a finished Stage 2 prior).
NEEDS = {
    "ab7_joint": ["ab7"],
    "ab7_pool_s3": ["ab7"],
    "ab7_pool_joint": ["ab7"],
    "ab15_joint": ["ab15_s2"],
    "ab16_joint": ["ab16_s2"],
    "ab17_joint": ["ab17_s2"],
}
