"""MOF family ("parent") ids for ODAC names.

ODAC25 builds defective and functionalised MOFs from a parent crystal and
appends the recipe to the name, for example::

    CAXVOO                  pristine parent
    CAXVOO_0.08_0           defective variant (defect fraction 0.08, sample 0)
    CAXVOO_0.16_0_mden_20   functionalised variant (linker group + loading)
    WAYMEQ_SL_0.12_0        parent WAYMEQ_SL, defect fraction 0.12

Our train / val / test split is by ``mof_name``, so variants of one parent can
sit in different splits. Following the prototype-dependence benchmark (Hu et al.
2025: models that look good on a random split collapse on prototype-disjoint
data), every result in Ablation 20 is also reported by whether the query's
parent was seen in training.
"""

from __future__ import annotations

import re

# "_<defect fraction>_<sample>" optionally followed by "_<group>_<loading>"
_VARIANT = re.compile(r"_\d+\.\d+_\d+(?:_[A-Za-z0-9]+_[\d.]+)?$")


def parent_id(mof_name: str) -> str:
    """Parent (pristine) name of an ODAC MOF name."""
    return _VARIANT.sub("", str(mof_name))


def variant_kind(mof_name: str) -> str:
    """pristine / defective / functionalized, from the name alone."""
    name = str(mof_name)
    m = _VARIANT.search(name)
    if m is None:
        return "pristine"
    tail = m.group(0)
    return "functionalized" if tail.count("_") >= 4 else "defective"
