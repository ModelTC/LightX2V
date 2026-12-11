from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

from .nag import apply_normalized_attention_guidance
from .nag_state import NAGRuntimeState


def run_cross_attn_with_nag(
    q: Tensor,
    pos_context: Tensor,
    nag_state: NAGRuntimeState | None,
    project_kv: Callable[[Tensor], tuple[Tensor, Tensor]],
    attend: Callable[[Tensor, Tensor, Tensor], Tensor],
    *,
    tp_group: ProcessGroup | None = None,
) -> Tensor:
    """Run text cross-attention on shared queries with optional NAG.

    The attention callback returns flattened [tokens, channels] output. With
    in-place NAG its negative output must be writable, disposable, and
    disjoint from the positive output.
    """
    positive = attend(q, *project_kv(pos_context))
    if nag_state is None:
        return positive

    config = nag_state.config
    negative = attend(q, *project_kv(nag_state.context))
    if nag_state.stats is not None:
        # 原地 NAG 会覆盖 negative，统计必须在融合之前完成。
        nag_state.stats.record(positive, negative, config, tp_group)
    return apply_normalized_attention_guidance(
        positive,
        negative,
        nag_scale=config.scale,
        nag_tau=config.tau,
        nag_alpha=config.alpha,
        tp_group=tp_group,
        inplace=config.inplace,
    )
