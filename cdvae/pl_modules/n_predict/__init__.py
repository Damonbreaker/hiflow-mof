"""Integer-N prediction heads (bitwise / Dalap / …) for CDVAE atom-count."""

from cdvae.pl_modules.n_predict.integer_n_heads import (
    BitwiseNHead,
    IntegerNHead,
    build_n_head,
)
from cdvae.pl_modules.n_predict.integer_n_distributions import (
    compute_n_loss,
    bitwise_predict,
    _num_bits_for_range,
)

__all__ = [
    "BitwiseNHead",
    "IntegerNHead",
    "build_n_head",
    "compute_n_loss",
    "bitwise_predict",
    "_num_bits_for_range",
]
