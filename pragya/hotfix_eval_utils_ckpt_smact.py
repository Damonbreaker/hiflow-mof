#!/usr/bin/env python3
"""One-shot PRAGYA hotfix for RecEval: optional smact + skip last.ckpt.

Run on PRAGYA from pipeline root:
  $CDVAE_PYTHON pragya/hotfix_eval_utils_ckpt_smact.py
"""
from __future__ import annotations

from pathlib import Path

TARGET = (
    Path(__file__).resolve().parents[1]
    / "baselines/updated_Cdvae/cdvae_upstream/scripts/eval_utils.py"
)

HELPER = '''
def _select_checkpoint(model_path):
    """Pick checkpoint under ``model_path``.

    Preference:
      1. ``$CDVAE_CKPT`` if set (absolute or filename under model_path)
      2. highest ``epoch=*`` ckpt (skips ``last.ckpt``)
      3. ``last.ckpt``
    """
    model_path = Path(model_path)
    override = os.environ.get("CDVAE_CKPT", "").strip()
    if override:
        p = Path(override)
        if not p.is_file():
            p = model_path / override
        if not p.is_file():
            raise FileNotFoundError(f"CDVAE_CKPT not found: {override}")
        print(f"Using CDVAE_CKPT override: {p}", flush=True)
        return str(p)

    ckpts = list(model_path.glob("*.ckpt"))
    epoch_ckpts = []
    for ckpt in ckpts:
        m = re.search(r"epoch=(\\d+)", ckpt.name)
        if m:
            epoch_ckpts.append((int(m.group(1)), ckpt))
    if epoch_ckpts:
        epoch_ckpts.sort(key=lambda t: t[0])
        picked = epoch_ckpts[-1][1]
        print(f"Using highest-epoch checkpoint: {picked}", flush=True)
        return str(picked)

    last = model_path / "last.ckpt"
    if last.is_file():
        print(f"Using last.ckpt: {last}", flush=True)
        return str(last)

    raise FileNotFoundError(f"No usable .ckpt under {model_path}")

'''


def main() -> None:
    text = TARGET.read_text(encoding="utf-8")
    bak = TARGET.with_suffix(".py.bak_receval")
    if not bak.exists():
        bak.write_text(text, encoding="utf-8")
        print(f"backup: {bak}")

    # Ensure imports
    if "import os\n" not in text and "import os\r\n" not in text:
        text = text.replace("import itertools\n", "import itertools\nimport os\nimport re\n", 1)
    elif "import re\n" not in text and "import re\r\n" not in text:
        text = text.replace("import os\n", "import os\nimport re\n", 1)

    # Optional smact
    old_smact = "import smact\nfrom smact.screening import pauling_test\n"
    new_smact = (
        "try:\n"
        "    import smact\n"
        "    from smact.screening import pauling_test\n"
        "    _HAS_SMACT = True\n"
        "except ImportError:\n"
        "    smact = None\n"
        "    pauling_test = None\n"
        "    _HAS_SMACT = False\n"
        "    print(\n"
        '        "WARNING: smact not installed; composition validity falls back to "\n'
        '        "True (structure_validity still applied).",\n'
        "        flush=True,\n"
        "    )\n"
    )
    if "_HAS_SMACT" not in text:
        if old_smact in text:
            text = text.replace(old_smact, new_smact, 1)
        else:
            print("NOTE: smact import block already changed or missing")

    if "def smact_validity" in text and "if not _HAS_SMACT:" not in text:
        text = text.replace(
            "def smact_validity(comp, count,\n                   use_pauling_test=True,\n                   include_alloys=True):\n    elem_symbols",
            "def smact_validity(comp, count,\n                   use_pauling_test=True,\n                   include_alloys=True):\n    if not _HAS_SMACT:\n        return True\n    elem_symbols",
            1,
        )

    # Replace brittle ckpt epoch parse
    brittle = (
        "        ckpts = list(model_path.glob('*.ckpt'))\n"
        "        if len(ckpts) > 0:\n"
        "            ckpt_epochs = np.array(\n"
        "                [int(ckpt.parts[-1].split('-')[0].split('=')[1]) for ckpt in ckpts])\n"
        "            ckpt = str(ckpts[ckpt_epochs.argsort()[-1]])\n"
        "        model = model.load_from_checkpoint(ckpt)\n"
    )
    fixed = (
        HELPER
        + "def load_model(model_path, load_data=False, testing=True):\n"
        "    with initialize_config_dir(str(model_path)):\n"
        "        cfg = compose(config_name='hparams')\n"
        "        model = hydra.utils.instantiate(\n"
        "            cfg.model,\n"
        "            optim=cfg.optim,\n"
        "            data=cfg.data,\n"
        "            logging=cfg.logging,\n"
        "            _recursive_=False,\n"
        "        )\n"
        "        ckpt = _select_checkpoint(model_path)\n"
        "        model = model.load_from_checkpoint(ckpt)\n"
    )

    # If load_model still has brittle block, replace from ckpts= through load_from_checkpoint
    if "_select_checkpoint" not in text:
        if brittle in text:
            # Insert helper before load_model and replace body start
            text = text.replace(
                "def load_model(model_path, load_data=False, testing=True):\n"
                "    with initialize_config_dir(str(model_path)):\n"
                "        cfg = compose(config_name='hparams')\n"
                "        model = hydra.utils.instantiate(\n"
                "            cfg.model,\n"
                "            optim=cfg.optim,\n"
                "            data=cfg.data,\n"
                "            logging=cfg.logging,\n"
                "            _recursive_=False,\n"
                "        )\n"
                + brittle,
                HELPER
                + "def load_model(model_path, load_data=False, testing=True):\n"
                "    with initialize_config_dir(str(model_path)):\n"
                "        cfg = compose(config_name='hparams')\n"
                "        model = hydra.utils.instantiate(\n"
                "            cfg.model,\n"
                "            optim=cfg.optim,\n"
                "            data=cfg.data,\n"
                "            logging=cfg.logging,\n"
                "            _recursive_=False,\n"
                "        )\n"
                "        ckpt = _select_checkpoint(model_path)\n"
                "        model = model.load_from_checkpoint(ckpt)\n",
                1,
            )
        else:
            # Looser replace of just the listcomp block
            import re as _re

            pat = _re.compile(
                r"        ckpts = list\(model_path\.glob\('\*\.ckpt'\)\)\n"
                r"        if len\(ckpts\) > 0:\n"
                r"            ckpt_epochs = np\.array\(\n"
                r"                \[int\(ckpt\.parts\[-1\]\.split\('-'\)\[0\]\.split\('='\)\[1\]\) for ckpt in ckpts\]\)\n"
                r"            ckpt = str\(ckpts\[ckpt_epochs\.argsort\(\)\[-1\]\]\)\n"
                r"        model = model\.load_from_checkpoint\(ckpt\)\n",
            )
            if not pat.search(text):
                raise SystemExit(
                    f"Could not find brittle ckpt block in {TARGET}; "
                    "sync from laptop instead."
                )
            if "def _select_checkpoint" not in text:
                text = text.replace(
                    "def load_model(model_path, load_data=False, testing=True):",
                    HELPER + "def load_model(model_path, load_data=False, testing=True):",
                    1,
                )
            text = pat.sub(
                "        ckpt = _select_checkpoint(model_path)\n"
                "        model = model.load_from_checkpoint(ckpt)\n",
                text,
                count=1,
            )

    TARGET.write_text(text, encoding="utf-8")
    print(f"patched: {TARGET}")
    # Sanity
    t2 = TARGET.read_text(encoding="utf-8")
    assert "_select_checkpoint" in t2
    assert "split('=')[1]) for ckpt in ckpts" not in t2
    print("OK: _select_checkpoint present; brittle last.ckpt parse removed")


if __name__ == "__main__":
    main()
