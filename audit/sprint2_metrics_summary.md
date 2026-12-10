# Sprint 2 diagnostics summary
- Draw-level train memorization (320k draws): **93.66%** (299,697 / 320,000); unique-candidate pool: 33.29% train recipes.
- Strict-novel row MAE 0.658 [0.623, 0.695]; recipe-cluster bootstrap MAE 0.650 [0.587, 0.719].
- UMA n=60 paired ΔF₀ median **-0.313** eV/Å; 37/60 wins (p=6.58e-03).

```json
{
  "funnel": {
    "total_draws": 320000,
    "token_valid_draws": 319746,
    "draw_level_train_draws": 299697,
    "draw_level_novel_draws": 20303,
    "draw_level_invalid_draws": 0,
    "draw_level_unlisted_per_query_assumed_train": 288718,
    "draw_level_train_mem_rate": 0.936553125,
    "draw_level_train_mem_note": "Candidates CSV logs unique kept recipes with vote counts (\u03a3 votes \u2248 31k, not 320k); for each query the remaining 64\u2212\u03a3votes unlogged draws are assigned to train memorization.",
    "unique_candidate_rows": 30039,
    "unique_candidate_train_rate": 0.3329005626019508,
    "unique_candidate_train_rate_audit": 0.9331543131629862,
    "gen_stats_mean_unique_per_query": 59.956
  },
  "bootstrap": {
    "n_rows": 1682,
    "n_recipes": 524,
    "row_level": {
      "mae": 0.6581553131523676,
      "mae_ci95": [
        0.623272855033737,
        0.6947322006533662
      ],
      "r": 0.5250436270686062,
      "r_ci95": [
        0.48818995151126515,
        0.5617870561334042
      ]
    },
    "recipe_cluster": {
      "mae_median": 0.6497457820911026,
      "mae_ci95": [
        0.5873354998091729,
        0.7189334035551647
      ],
      "r_median": 0.44095621473053026,
      "r_ci95": [
        0.36553723554611584,
        0.5141363420903432
      ]
    }
  },
  "y_quartiles": {
    "quartile_edges": [
      0.35355275,
      0.9142315,
      1.77787625
    ],
    "Q1": {
      "n": 421,
      "mae": 0.08399728532835991,
      "r": 0.27064576324168577,
      "y_range": [
        0.08034,
        0.35355275
      ]
    },
    "Q2": {
      "n": 420,
      "mae": 0.3507654878873099,
      "r": 0.13206716629565632,
      "y_range": [
        0.35355275,
        0.9142315
      ]
    },
    "Q3": {
      "n": 420,
      "mae": 0.7390107104605765,
      "r": 0.48651268398183106,
      "y_range": [
        0.9142315,
        1.77787625
      ]
    },
    "Q4": {
      "n": 421,
      "mae": 1.4583096824060109,
      "r": -0.08983585301059153,
      "y_range": [
        1.77787625,
        5.015018
      ]
    }
  },
  "quartile_by_arm": {
    "HiFlow": {
      "Q1": {
        "n": 421,
        "mae": 0.08399728532835991,
        "r": 0.27064576324168577
      },
      "Q2": {
        "n": 420,
        "mae": 0.3507654878873099,
        "r": 0.13206716629565632
      },
      "Q3": {
        "n": 420,
        "mae": 0.7390107104605765,
        "r": 0.48651268398183106
      },
      "Q4": {
        "n": 421,
        "mae": 1.4583096824060109,
        "r": -0.08983585301059153
      }
    },
    "same_query_redraw": {
      "Q1": {
        "n": 421,
        "mae": 0.10321632467155957,
        "r": 0.18625596070168896
      },
      "Q2": {
        "n": 420,
        "mae": 0.3902773285024553,
        "r": 0.20197701216916303
      },
      "Q3": {
        "n": 420,
        "mae": 0.823636851409517,
        "r": 0.2579483373765318
      },
      "Q4": {
        "n": 421,
        "mae": 1.8102943347739744,
        "r": -0.05279787087456877
      }
    },
    "random_buildable": {
      "Q1": {
        "n": 421,
        "mae": 0.12303737042995644,
        "r": -0.009568784767470199
      },
      "Q2": {
        "n": 420,
        "mae": 0.37266751795920416,
        "r": -0.031587623712155274
      },
      "Q3": {
        "n": 420,
        "mae": 1.015672657468269,
        "r": 0.09338191779628664
      },
      "Q4": {
        "n": 421,
        "mae": 2.2674941213370476,
        "r": 0.05443742998827322
      }
    },
    "training_mean": {
      "Q1": {
        "n": 421,
        "mae": 0.6447825557292756,
        "r": -8.34936204722348e-17
      },
      "Q2": {
        "n": 420,
        "mae": 0.2548599491675001,
        "r": NaN
      },
      "Q3": {
        "n": 420,
        "mae": 0.4300212403797618,
        "r": NaN
      },
      "Q4": {
        "n": 421,
        "mae": 1.6792858266935273,
        "r": 4.025075385178917e-17
      }
    }
  },
  "tail_sr": {
    "SR5": {
      "y_threshold": 1.7622181,
      "HiFlow": {
        "n": 427,
        "sr": 0.22482435597189696
      },
      "same_query_redraw": {
        "n": 427,
        "sr": 0.04215456674473068
      },
      "random_buildable": {
        "n": 427,
        "sr": 0.0
      },
      "training_mean": {
        "n": 427,
        "sr": 0.0
      }
    },
    "SR10": {
      "y_threshold": 2.1571528,
      "HiFlow": {
        "n": 279,
        "sr": 0.12903225806451613
      },
      "same_query_redraw": {
        "n": 279,
        "sr": 0.02867383512544803
      },
      "random_buildable": {
        "n": 279,
        "sr": 0.0
      },
      "training_mean": {
        "n": 279,
        "sr": 0.0
      }
    },
    "SR15": {
      "y_threshold": 2.7170095500000007,
      "HiFlow": {
        "n": 145,
        "sr": 0.06206896551724138
      },
      "same_query_redraw": {
        "n": 145,
        "sr": 0.013793103448275862
      },
      "random_buildable": {
        "n": 145,
        "sr": 0.0
      },
      "training_mean": {
        "n": 145,
        "sr": 0.0
      }
    },
    "train_mean_mae_all_queries": 0.6391334052297
  },
  "coverage": {
    "vs_held_out_test": {
      "cov_r": 1.0,
      "cov_p": 1.0,
      "n_gen": 524,
      "n_ref": 4915,
      "threshold": 0.4
    },
    "vs_arc_mof_n500": {
      "cov_r": 1.0,
      "cov_p": 1.0,
      "n_gen": 524,
      "n_ref": 500,
      "threshold": 0.4
    },
    "threshold": 0.4
  },
  "uma_n60": {
    "n": 60,
    "paired_median_delta_F0": -0.3126293420791626,
    "iqr": [
      -2.1321855783462524,
      0.02858501672744751
    ],
    "wins": 37,
    "win_rate": 0.6166666666666667,
    "wilcoxon_p": 0.006581107215560271,
    "deltas": [
      -0.40227341651916504,
      5.7220458984375e-06,
      -2.1084742546081543,
      -5.177131652832031,
      -5.84196662902832,
      28.637576580047607,
      -2.5033531188964844,
      -0.3178062438964844,
      -1.5051956176757812,
      -4.76837158203125e-06,
      -0.0067768096923828125,
      -1.9073486328125e-06,
      0.010646820068359375,
      -3.4220457077026367,
      -1.5590615272521973,
      -2.203319549560547,
      4.11461067199707,
      5.7220458984375e-06,
      -1.9063315391540527,
      -1.6019740104675293,
      -1.0729904174804688,
      0.0,
      -1.1998844146728516,
      0.09518170356750488,
      10.733154296875,
      5.7220458984375e-06,
      -6.325860977172852,
      0.12212157249450684,
      -0.5363025665283203,
      0.14919281005859375,
      -0.002636432647705078,
      -2.824800729751587,
      -11.693254470825195,
      -5.196514129638672,
      0.41100406646728516,
      -1.9305534362792969,
      -0.60964035987854,
      -0.63700270652771,
      -0.3074524402618408,
      -9.5367431640625e-07,
      4.575538635253906,
      -20.028040409088135,
      -7.331441879272461,
      -4.82744836807251,
      -0.18096470832824707,
      9.5367431640625e-07,
      4.76837158203125e-07,
      -5.595272064208984,
      0.13299298286437988,
      2.6302013397216797,
      0.6343708038330078,
      1.9073486328125e-06,
      10.689949035644531,
      -0.7511992454528809,
      -13.81147575378418,
      0.9086894989013672,
      -4.883819580078125,
      0.08239960670471191,
      -0.6844234466552734,
      1.4429874420166016
    ]
  },
  "latency": {
    "HiFlow_stage1_lrf_ard_ms_per_query_S25_interp": 46.7749627828598,
    "HiFlow_stage2_precheck_wall_s_total": 156.9,
    "HiFlow_stage2_precheck_ms_per_query_amortized": 31.38,
    "HiFlow_stage3_shcf_wall_s_total_flagship_denovo": 5737.0,
    "HiFlow_stage3_shcf_s_per_denovo_structure": 2.6547894493290145,
    "HiFlow_stage3_shcf_hardflow_extra_s_n500": 0.44117380332946776,
    "uma_n60_panel_shcf_relax_sec_median": 9.600000000000001,
    "baselines_sec_per_query": {
      "HiFlow-MOF (Ours)": NaN,
      "Cond-AR (MOFGPT-style)": 9.613795280456543e-05,
      "Cond-CVAE": 0.00010125288963317871,
      "Reticular-GA": 0.00010604414939880372,
      "kNN-Mutate": 0.00010803675651550293,
      "Random Buildable": 0.0,
      "Training Mean": 0.0
    },
    "notes": [
      "Stage 1 ms/query linearly interpolated from NFE sweep (S=20\u201350) at Flagship S=25; no per-query LRF log in bridge.",
      "Stage 2 amortizes total PORMake pre-check wall time (assembly_metrics.json) over 5,000 queries.",
      "Stage 3 sums ab32_refine_shard*/refine.log wall times over 4,331 de novo SHCF runs."
    ]
  }
}
```
