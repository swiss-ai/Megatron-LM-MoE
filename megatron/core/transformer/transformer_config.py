# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.enums import AttnBackend, CudaGraphScope
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

from .._rank_utils import log_single_rank
from ..fusions.fused_bias_geglu import quick_gelu
from ..fusions.fused_bias_ssglu import sslu
from ..model_parallel_config import ModelParallelConfig
from ..utils import (
    get_te_version,
    init_method_normal,
    is_te_min_version,
    is_torch_min_version,
    mup_scaled_init_method_normal,
    scaled_init_method_normal,
)

logger = logging.getLogger(__name__)

# Valid entries for `moe_offload_activations` (which FP8 expert activations to offload to pinned
# host during the combine window). Kept here so the config validation and the offloader agree on the
# spelling.
MOE_OFFLOAD_INPUT = "moe_input"  # fp8_x, the permuted expert input (saved on all paths)
MOE_OFFLOAD_FC1_OUTPUT = "moe_fc1_output"  # fp8_fc1_output, the gated pre-activation (non-recompute)
MOE_OFFLOAD_ACTIVATION_CHOICES = (MOE_OFFLOAD_INPUT, MOE_OFFLOAD_FC1_OUTPUT)

try:
    from packaging.version import Version as PkgVersion

    HAVE_PACKAGING = True
except ImportError:
    HAVE_PACKAGING = False


@dataclass
class TransformerConfig(ModelParallelConfig):
    """Configuration object for megatron-core transformers.

    The initialization function has an argument for each parameter,
    including those in ModelParallelConfig.
    """

    ####################
    # model architecture
    ####################

    num_layers: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer layers in a transformer block."""

    mtp_num_layers: Optional[int] = None
    """Number of Multi-Token Prediction (MTP) Layers.
    MTP extends the prediction scope to multiple future tokens at each position.
    This MTP implementation sequentially predict additional tokens
    by using D sequential modules to predict D additional tokens.
    """

    mtp_loss_scaling_factor: Optional[float] = 0.1
    """Weighting factor of Multi-Token Prediction (MTP) loss.
    We compute the average of the MTP losses across all depths,
    and multiply it the scaling factor to obtain the overall MTP loss,
    which serves as an additional training objective.
    """

    mtp_use_repeated_layer: bool = False
    """Use a single MTP layer repeatedly instead of multiple separate layers."""

    mtp_hybrid_override_pattern: Optional[str] = None
    """DEPRECATED: Use unified hybrid_layer_pattern instead.
    Legacy argument for loading old checkpoints.
    Force a specific hybrid layer pattern for MTP layers.
    """

    num_layers_in_first_pipeline_stage: Optional[int] = None
    """Number of transformer layers on first pipeline stage.
    None implies equal layer division across PP ranks."""

    num_layers_in_last_pipeline_stage: Optional[int] = None
    """Number of transformer layers on last pipeline stage.
    None implies equal layer division across PP ranks."""

    pipeline_model_parallel_layout: Optional[Union[str, list, PipelineParallelLayerLayout]] = None
    """Custom definition of the pipeline parallel partitioning.
    Support type:
    - str: e.g., 'Et*3|(tt|)*29,m|L'. Stages are split by '|', replicated stages or layers
    can be described with multiplication. Commas can be used cosmetically.
    - list: e.g., [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']].
    - PipelineParallelLayerLayout: a PipelineParallelLayerLayout object.
    If given either a string or a list, it will be transferred into a PipelineParallelLayerLayout
    in post init. Let i = a * pp_size + b, then layout[i] gives a list of the layers
    in the a-th vpp stage and the b-th pp stage, i.e., vpp(0)pp(0), vpp(0)pp(1), ...,
    vpp(i)pp(j), vpp(i)pp(j+1), ..., vpp(-1)pp(-2), vpp(-1)pp(-1).
    In the inner lists of layers, 'embedding' or 'E' denotes the embedding layer, 'loss' or 'L'
    denotes the loss function, and 'decoder' or 't' denotes the transformer decoder layer.
    Examples:
        [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']]:
        pp = 2, vpp = None
        pp rank 0 holds: embedding, decoder
        pp rank 1 holds: decoder*3, loss
        'E|(tt|)*2,(t|)*4,mL':
        pp = 2, vpp = 4
        vpp rank 0 pp rank 0 holds: embedding
        vpp rank 0 pp rank 1~2 holds: decoder*2
        vpp rank 0 pp rank 3 holds: decoder
        vpp rank 1 pp rank 0~2 holds: decoder
        vpp rank 1 pp rank 3 holds: mtp, loss"""

    account_for_embedding_in_pipeline_split: bool = False
    """If set, the embedding layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    account_for_loss_in_pipeline_split: bool = False
    """If set, the loss layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    hidden_size: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Transformer hidden size."""

    num_attention_heads: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer attention heads."""

    attention_backend: AttnBackend = AttnBackend.auto
    """Attention backend to run. By default we let transformer engine
    decide the best backend to run (except in the case of local).
    If attention backend is local we use the local pytorch implementation in mcore.
    Users can specify exact backend by changing this config. """

    softmax_scale: Optional[float] = None
    """Softmax scale for attention scaling."""

    softmax_type: Literal['vanilla', 'off-by-one', 'learnable'] = 'vanilla'
    """Applies modified softmax from https://www.evanmiller.org/attention-is-off-by-one.html.
       Supports both TE FusedAttention and local unfused attention. Supports both a fixed offset and
       and learnable offset."""

    num_query_groups: Optional[int] = field(
        default=None, metadata={"argparse_meta": {"default": 1}}
    )
    """Number of query groups for group query attention. If None, normal attention is used."""

    ffn_hidden_size: Optional[int] = None
    """Transformer Feed-Forward Network hidden size. This is set to 4*hidden_size
    if not provided."""

    kv_channels: Optional[int] = None
    """Projection weights dimension in multi-head attention. This is set to hidden_size //
    num_attention_heads if not provided."""

    hidden_dropout: float = 0.1
    """Dropout probability for transformer hidden state."""

    embedding_norm: bool = False
    """Apply a norm (config.normalization, with a learnable per-channel gain) to the embedding
    output, after the sqrt(hidden) scale and before it enters the residual stream."""

    residual_gate: bool = False
    """Gated residual stream: every sublayer updates x <- sqrt(1 - beta^2) x + beta h with a
    per-channel beta = sigmoid(gate / residual_gate_temperature) and h the sandwich post-norm output
    (its gain frozen), and a per-channel pre-affine scales the stream before every norm that reads
    it. Needs sandwich norms. See megatron/core/transformer/residual_gate.py."""

    fast_residual_gate: bool = False
    """Use compiled analytic gate gradients and retain normalized writes instead of replay."""

    residual_gate_temperature: float = 0.3
    """Temperature of the residual gates (beta = sigmoid(gate / temperature))."""

    nested_residual_gate: bool = False
    """Add a normalized outer gate around groups of gated sublayers."""

    nested_residual_span: int = 2
    """Sublayers per outer gate: 1 (separate), 2 (one layer), 4 (two layers), or 8
    (four layers). A span of twice the depth wraps all layers, including layer 1.
    Other multi-layer spans reserve layer 1 at odd depth and shorten the
    last group as needed. Seven layers with span 8 give groups of 1, 4, and 2."""

    nested_residual_stack: bool = False
    """Keep each layer's normalized outer gate inside the two-layer gate."""

    moe_read_before_attention: bool = False
    """Read the pre-attention state in MoE branches while retaining both serial residual merges."""

    nor_additive_inner: bool = False
    """Use sums for attention and FFN while retaining the learned outer gate."""

    nor_additive_outer: bool = False
    """Use a sum for the outer skip while retaining both learned inner gates."""

    nor_additive_merges: bool = False
    """Keep the per-layer NOR pre-affines and frozen post-norms but use three plain sums."""

    nor_depth_weighted_average: bool = False
    """Mix the decoder input and all raw additive NOR block outputs after each layer."""

    nor_local_weighted_average: bool = False
    """Mix three states within each block. Skipping the exit norm selects raw (0, 0, 1) mixing."""

    nor_global_skip: bool = False
    """Wrap the entire stack of local NORs in one additional normalized residual gate."""

    nor_dense_history: bool = False
    """Gate every layer with a learned mixture of layer inputs in the current NOR group."""

    nor_sigmoid_history: bool = False
    """Combine dense NOR skip states with successive per-channel residual gates."""

    nor_equal_split: bool = False
    """Initialize multi-input NOR merges with equal coefficients on each skip and the write."""

    nor_fuse_pairs: bool = False
    """Compute both sigmoid gates together at the end of each two-layer NOR group."""

    nor_skip_attn_norm: bool = False
    """Omit the QKV input RMSNorm while keeping the attention pre-affine."""

    nor_fixed_outer_gate: bool = False
    """Freeze the per-layer NOR gate at initialization while both inner gates learn."""

    nor_equal_init: bool = False
    """Initialize each outer gate so the input and all layer writes have equal direct coefficients."""

    nor_alignment: str = "none"
    """Per-layer NOR write projection (half, learned, full) or skip correction (corrected)."""

    nor_skip_entry_norm: bool = False
    """Omit the outer entry RMSNorm, retaining the learned input scale by default."""

    nor_skip_entry_scale: bool = False
    """Remove the learned outer input scale from no-entry NOR."""

    nor_zero_start: bool = False
    """Learn a zero-initialized signed outer skip with no outer norms or input scale."""

    nor_zero_start_per_channel: bool = False
    """Use independent zero-start skip coefficients for each hidden channel."""

    nor_skip_exit_norm: bool = False
    """Write the full inner state through the outer gate without exit RMSNorm."""

    nor_post_gate_norm: bool = False
    """Move the frozen outer RMSNorm from the write to the gated layer output."""

    attention_dropout: float = 0.1
    """Post attention dropout probability."""

    fp32_residual_connection: bool = False
    """If true, move residual connections to fp32."""

    # @jcasper should we keep this option?
    apply_residual_connection_post_layernorm: bool = False
    """If True, uses the original BERT residule connection ordering."""

    layernorm_epsilon: float = field(
        default=1e-5, metadata={"argparse_meta": {"arg_names": ["--norm-epsilon"]}}
    )
    """Epsilon value for any LayerNorm/RMSNorm operations."""

    layernorm_zero_centered_gamma: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--apply-layernorm-1p"]}}
    )
    """If set to True, the LayerNorm is adjusted to center the gamma values around 0. This improves
    numerical stability."""

    add_bias_linear: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-bias-linear"]}}
    )
    """Include/exclude a bias term in all linear layers (QKV projections, after core attention,
    and two in MLP layer)."""

    add_qkv_bias: bool = False
    """Add a bias term only for QKV projections."""

    gated_linear_unit: bool = False
    """Use a gated linear unit for the first linear layer in the MLP."""

    activation_func: Callable[[torch.Tensor], torch.Tensor] = F.gelu
    """Activation function to use for the non-linearity in the MLP."""

    activation_func_fp8_input_store: bool = False
    """Store the input of MLP activation function in FP8 for backprop to save memory.
    The stored input is casted back to the original precision before backprop compuatation."""

    glu_linear_offset: float = 0.0
    """Offset term in the GLU activation function: activation_func(x[0]) * (x[1] + offset). Only
    used when gated_linear_unit is True"""

    activation_func_clamp_value: Optional[float] = None
    """Clamp the output of the linear_fc1 in the activation function. Only used when activation_func
    is quick_gelu."""

    pnglu: bool = False
    """If True, replace the gate of the gated linear unit (e.g. SiLU in SwiGLU) with a learnable
    2nd-order PolyNorm GLU: ``PolyNorm(x_glu) * x_linear`` where
    ``PolyNorm(x) = |a1|*RMSNorm(x) + |a2|*RMSNorm(x**2)``. Requires
    ``gated_linear_unit=True``. Each (local) expert in an MoE layer gets its own ``(a1, a2)``
    coefficients. The RMSNorm reduces over the ffn feature dimension and is made TP/ETP-invariant
    by all-reducing the feature statistics and the alpha gradients across the relevant
    tensor-parallel group, so any TP/ETP degree is supported. Not compatible with
    ``bias_activation_fusion``, ``use_te_activation_func``, fp8/fp4, the offloading-experts path,
    or ``transformer_impl='inference_optimized'`` (these assume the built-in fused SwiGLU/SiLU
    kernels)."""

    pnglu_fusion: bool = True
    """If True (default), use the fused Triton kernel for PolyNorm GLU (``pnglu=True``) — it fuses
    the gate, the ``* x_linear`` and the optional ``* score`` (MoE probs / per-token scale) multiplies
    into one pass, running close to SwiGLU speed and shape-agnostic over the MoE token count. The
    fused path is used only on CUDA when the local ffn feature dim is whole on the rank
    (``tp_size == 1``, e.g. ETP=1 experts); TP/ETP-sharded layers, CPU, or missing Triton fall back
    to the torch implementation automatically regardless of this flag. Set False to force the torch
    path (e.g. for debugging or bitwise comparison)."""

    xpr: bool = False
    """If True, replace the MLP activation with the learnable elementwise XPR activation:
    ``|ap2|*x**3 + |ap1|*x**2 + |b|*x`` for ``x>0``, ``(|b|+|an|)*x*softsign(x) + |b|*x`` for
    ``x<=0``. Not a gated unit. Each (local) expert in an MoE layer gets its own coefficients.
    No fused kernel yet (always runs eager/torch.compile). Not compatible with
    ``bias_activation_fusion``, ``use_te_activation_func``, or the offloading-experts path."""

    gxpr: bool = False
    """If True, replace the gate of a gated linear unit with the learnable GXPR gate (the GLU
    counterpart of ``xpr``): ``GXPR(x_glu) * x_linear`` where
    ``gate(x) = |ap2|*x**2 + |ap1|*x + |b|`` for ``x>0`` and
    ``gate(x) = (|b|+|an|)*softsign(x) + |b|`` for ``x<=0``. Requires ``gated_linear_unit=True``.
    Each (local) expert in an MoE layer gets its own coefficients. Has a fused kernel (see
    ``gxpr_fusion``), built the same way as SwiGLU's own fusion in this codebase (``@jit_fuser``
    torch.compile, not a hand Triton kernel), since -- unlike PolyNorm -- this gate has no
    cross-feature reduction. Not compatible with ``bias_activation_fusion``,
    ``use_te_activation_func``, or the offloading-experts path."""

    gxpr_fusion: bool = True
    """If True (default), use the fused kernel for GXPR (``gxpr=True``) -- it fuses the gate, the
    ``* x_linear`` and the optional ``* score`` (MoE probs / per-token scale) multiplies into one
    ``@jit_fuser``-compiled pass with a hand-derived analytic backward, the same fusion mechanism
    used by SwiGLU's own fusion (``fused_bias_swiglu.py``) elsewhere in this codebase. Unlike
    PolyNorm GLU's fused kernel, GXPR's gate has no cross-feature reduction, so this needs no
    TP/ETP restriction (correct, with zero collectives, at any TP/ETP degree) and no
    feature-dimension cap. The fused path is used only on CUDA; set False to force the plain torch
    path (e.g. for debugging or bitwise comparison)."""

    gxpry: bool = False
    """If True, replace the gate of a gated linear unit with the learnable GXPRY gate: like
    ``gxpr`` (``GXPRY(x_glu) * x_linear`` with
    ``gate(x) = |ap2|*x**2 + |ap1|*x + |b|`` or ``gate(x) = (|b|+|an|)*softsign(x) + |b|``) but
    the piecewise branch is selected by the sign of ``x_linear`` instead of ``x_glu``. Requires
    ``gated_linear_unit=True``. Each (local) expert in an MoE layer gets its own coefficients.
    No fused kernel yet (always runs eager/torch.compile). Not compatible with
    ``bias_activation_fusion``, ``use_te_activation_func``, or the offloading-experts path."""

    gxprv2: bool = False
    """If True, replace the gate of a gated linear unit with the GXPRV2 gate: ``gxpr`` with
    ``beta`` removed entirely (not just initialized near zero) -- no additive floor term, and
    the negative-branch coefficient ``an`` is no longer coupled to ``beta``:
    ``GXPRV2(x_glu) * x_linear`` where ``gate(x) = |ap2|*x**2 + |ap1|*x`` for ``x>0`` and
    ``gate(x) = |an|*softsign(x)`` for ``x<=0``. Unlike ``gxpr`` (``gate(0) == |beta|``), here
    ``gate(0) == 0``, matching standard gated activations. Requires
    ``gated_linear_unit=True``. Each (local) expert in an MoE layer gets its own coefficients.
    No fused kernel yet (always runs eager/torch.compile). Not compatible with
    ``bias_activation_fusion``, ``use_te_activation_func``, or the offloading-experts path."""

    xr2: bool = False
    """If True, replace the MLP activation with XR2 -- ``xpr`` without the ``x**3`` term:
    ``|ap1|*x**2 + |b|*x`` for ``x>0``, ``(|b|+|an|)*x*softsign(x) + |b|*x`` for ``x<=0``. Not a
    gated unit. Each (local) expert gets its own coefficients. No fused kernel yet. Not
    compatible with ``bias_activation_fusion``, ``use_te_activation_func``, or the
    offloading-experts path."""

    gxr2: bool = False
    """If True, replace the gate of a gated linear unit with the GXR2 gate (the GLU counterpart
    of ``xr2``): ``GXR2(x_glu) * x_linear`` where ``gate(x) = |ap1|*x + |b|`` for ``x>0`` and
    ``gate(x) = (|b|+|an|)*softsign(x) + |b|`` for ``x<=0``. Requires ``gated_linear_unit=True``.
    Each (local) expert gets its own coefficients. No fused kernel yet. Not compatible with
    ``bias_activation_fusion``, ``use_te_activation_func``, or the offloading-experts path."""

    xr2glu: bool = False
    """If True, replace the gate of a gated linear unit with XR2 itself (not divided by ``x``,
    unlike ``gxr2``): ``XR2GLU(x_glu) * x_linear`` where
    ``XR2(x) = |ap1|*x**2 + |b|*x`` for ``x>0`` and
    ``XR2(x) = (|b|+|an|)*x*softsign(x) + |b|*x`` for ``x<=0``. Requires
    ``gated_linear_unit=True``. Each (local) expert gets its own coefficients. No fused kernel
    yet. Not compatible with ``bias_activation_fusion``, ``use_te_activation_func``, or the
    offloading-experts path."""

    xssglu: bool = False
    """If True, replace the gate of a gated linear unit with the learnable XSSGLU gate:
    ``XSSGLU(x_glu, x_linear) = (|alpha|*softsign(x_glu) + 0.5) * x_glu * x_linear``. Unlike
    the XPR/XR2 family, this has no piecewise branch (softsign already interpolates smoothly
    across x==0) and no separate positive/negative coefficients -- a single learnable scalar
    ``alpha`` scales how far the softsign term pushes the gate away from a flat 0.5. Requires
    ``gated_linear_unit=True``. Each (local) expert gets its own coefficient. No fused kernel
    yet. Not compatible with ``bias_activation_fusion``, ``use_te_activation_func``, or the
    offloading-experts path."""

    pn3glu: bool = False
    """If True, replace the gate of a gated linear unit with a learnable 3rd-order PolyNorm GLU
    (``pnglu`` with an added ``x**3`` term): ``PolyNorm(x_glu) * x_linear`` where
    ``PolyNorm(x) = |a1|*RMSNorm(x) + |a2|*RMSNorm(x**2) + |a3|*RMSNorm(x**3)``. Requires
    ``gated_linear_unit=True``. Each (local) expert gets its own ``(a1, a2, a3)`` coefficients.
    Unlike ``pnglu`` this has no fused Triton kernel yet and always runs the torch/TP-aware
    fallback. Not compatible with ``bias_activation_fusion``, ``use_te_activation_func``, or the
    offloading-experts path."""

    polynorm: bool = False
    """If True, replace the MLP activation with the non-gated 3rd-order PolyNorm activation
    (``pn3glu`` without the GLU multiply): ``|a1|*RMSNorm(x) + |a2|*RMSNorm(x**2) +
    |a3|*RMSNorm(x**3)``, applied directly to the activation input. Not a gated unit. Each
    (local) expert gets its own coefficients. No fused kernel yet. Not compatible with
    ``bias_activation_fusion``, ``use_te_activation_func``, or the offloading-experts path."""

    num_moe_experts: Optional[int] = None
    """Number of experts to use for MoE layer. When set, it replaces MLP with MoE layer. Set to None
    for no MoE."""

    rotary_interleaved: bool = False
    """True is rotate pairs of even and odd dimensions (RoFormer style), False is rotate pairs of
    first half and second half (LLaMa style). Default to False."""

    window_size: Optional[Tuple[int, int]] = None
    """If not None, then will use sliding window attention. The size of the window is specified by
    the numbers inside the tuple; -1 is special value meaning "infinite window size"."""

    window_attn_skip_freq: Optional[Union[int, List[int]]] = None
    """Frequency of full attention layers among sliding window attention layers. Accepts either:
    - An integer N: Represents a (N-1):1 ratio, one full attention layer after (N-1) SWA layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,1,0,0,0,0], where 1 represents SWA. """

    normalization: Literal['LayerNorm', 'RMSNorm'] = "LayerNorm"
    """Which norm to use for normalization layers, valid options are `LayerNorm` and `RMSNorm`."""

    sandwich_norm: bool = False
    """If True, apply an extra `normalization`-type norm to each sublayer's output before it is
    added back to the residual stream (a.k.a. sandwich norm / post-norm), so that each layer
    computes `x = x + Norm(Sublayer(Norm(x)))`. This normalizes the residual-branch contribution
    while leaving the residual stream itself untouched, which bounds activation growth in deep
    networks. Applies to the self-attention and MLP sublayers."""

    post_attn_norm_zero_init: bool = False
    """If True (requires `sandwich_norm`), zero-initialize the gain of the post-attention sandwich
    norm (`post_self_attn_layernorm`) so the attention sublayer contributes nothing to the residual
    stream at init (`x = x + 0 * Norm(Attn(Norm(x))) = x`). The network therefore starts as a pure
    stack of MLP/MoE blocks, which can help the MoE router settle before attention starts
    contributing. Only the post-attention norm is zeroed; the post-MLP sandwich norm keeps its
    default (unit) gain, and the gains train normally afterwards. When
    `layernorm_zero_centered_gamma` is set (effective gain = `1 + weight`), the gain is zeroed via
    `weight = -1` so the effective gain is still 0."""

    scale_embeddings_by_sqrt_hidden: bool = False
    """If True, multiply the output of the embedding by ``sqrt(hidden_size)``. Combined with an
    embedding init std of ``1/sqrt(hidden_size)``, this makes the RMS of the vectors entering the
    network ~1. This is a fixed (non-learnable) multiplier applied in both forward and backward."""

    residual_output_scaling: bool = False
    """If True, scale every sublayer output by a fixed ``alpha = 1/sqrt(2 * num_layers)`` before it
    is added to the residual stream, i.e. each sublayer computes ``x = x + alpha * f(x)`` (2
    sublayers per layer -> 2*num_layers residual branches). The scale is fixed (non-learnable) and
    applied in both forward and backward. When ``sandwich_norm`` is also enabled, ``alpha`` is
    applied to the sandwich-norm output (``x = x + alpha * Norm(f(x))``). Because ``alpha`` already
    provides the depth scaling, when this is enabled ``output_layer_init_method`` defaults to the
    (unscaled) ``init_method`` instead of the usual ``1/sqrt(2*num_layers)``-scaled init, to avoid
    double-counting."""

    keel: bool = False
    """If True, use the KEEL architecture (arXiv:2601.19895): a Highway-style Post-LN Transformer
    that stabilizes extreme-depth training. Each sub-layer computes
    `x = LN_post(alpha * x + Sublayer(LN_pre(x)))`, i.e. the residual ("highway") branch is scaled
    by `alpha` (see `keel_alpha`) and the *summed* output is normalized (Post-LN), while the
    sub-layer input is still pre-normalized (`LN_pre`, reusing the existing input/pre-mlp norms).
    For decoder layer 1, `alpha` is dropped on both sub-layers, and the Post-LN is dropped on the
    first *attention* sub-layer only: the first attention degrades to plain Pre-LN while the first
    MLP keeps its Post-LN (a standard Post-LN block), keeping signal from the embedding
    well-conditioned. Requires RMSNorm and is mutually exclusive with `sandwich_norm`."""

    keel_alpha: Optional[float] = None
    """Highway residual-scaling factor for KEEL. When None (default), `alpha` is set to the total
    number of residual sub-layers `L = 2 * num_layers` (one attention + one MLP per layer), as
    prescribed by the paper's gradient analysis for stable deep training. May be overridden with a
    constant `> 1` (useful for shallower models). Only used when `keel=True`."""

    qk_layernorm: bool = False
    """Whether to apply `normalization` type of normalization to the query and key embeddings."""

    qk_l2_norm: bool = False
    """Whether to apply llama 4-style qk L2 norm."""

    qk_clip: bool = False
    """Whether to clip the query and key weights. Needed for Muon MLA Model training."""

    qk_clip_alpha: float = 0.5
    """The balancing alpha for qk-clip. Q = Q * (eta ** alpha)"""

    qk_clip_threshold: float = 100
    """The balancing threshold for qk-clip. eta = min(threshold / max_attention_logits, 1.0)"""

    log_max_attention_logit: bool = False
    """Whether to log the max attention logit across whole model. Decoupled from qk_clip,
    defualts to False. Setting qk_clip will automatically log the max logit"""

    attention_output_gate: bool = False
    """Whether to apply output gate to the attention layers."""

    test_mode: bool = False
    """Whether to run real-time tests."""

    calculate_per_token_loss: bool = False
    """Whether cross entropy loss is calculated over the actual number of non-padded tokens in the
    global batch, versus the default behavior of assuming all tokens are non-padded."""

    multi_latent_attention: bool = False
    """Whether to use multi-latent attention."""

    no_rope_freq: Optional[Union[int, List[int]]] = None
    """Controls which layers perform Rotary Position Embedding (RoPE). Accepts either:
    An integer N: Creates a pattern where RoPE is skipped every N-1 layers. For example,
    no_rope=4 means RoPE is applied for 3 layers, then skipped for 1 layer, repeating this pattern.
    A list of integers: Defines a custom pattern where 1 means skip RoPE and 0 means apply RoPE.
    For example, [0,1,1,0] means: apply RoPE, skip RoPE, skip RoPE, apply RoPE."""

    ####################
    # attention variant
    ####################
    experimental_attention_variant: Optional[Literal['gated_delta_net', 'dsa', 'kda']] = None
    """Type of attention variant to use. Supports gated_delta_net (Yang et al. 2025),
    dsa (DeepSeek sparse attention), delta_net (Schlag et al. 2021 with chunkwise FLA op),
    and kda (Kimi Delta Attention, MoonshotAI 2025)."""

    ####################
    # DSA
    ####################
    dsa_indexer_n_heads: Optional[int] = None
    """Number of DSA indexer heads."""

    dsa_indexer_head_dim: Optional[int] = None
    """Dimension per DSA indexer head."""

    dsa_indexer_topk: Optional[int] = None
    """Number of top-k tokens to select in DSA indexer."""

    dsa_indexer_loss_coeff: Optional[float] = None
    """Coefficient for the DSA indexer KL divergence loss. Set to 0 to disable indexer loss."""

    dsa_indexer_use_sparse_loss: bool = False
    """Whether to use sparse DSA indexer loss. If True, the indexer loss will be computed using the
    top-k indices."""

    ####################
    # linear attention
    ####################
    linear_attention_freq: Optional[Union[int, List[int]]] = None
    """Frequency between LA (linear attention) layers
    and SDPA (scaled dot-product attention) layers.
    Accepts either:
    - An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    linear_conv_kernel_dim: Optional[int] = 4
    """Conv kernel dimension for the gated delta net."""

    linear_key_head_dim: Optional[int] = 128
    """Query and key head dimension for the gated delta net."""

    linear_value_head_dim: Optional[int] = 128
    """Value and gate head dimension for the gated delta net."""

    linear_num_key_heads: Optional[int] = 16
    """Number of query and key heads for the gated delta net."""

    linear_num_value_heads: Optional[int] = 32
    """Number of value and gate heads for the gated delta net."""

    linear_attention_allow_neg_eigval: bool = False
    """If True, parameterize the delta-rule write strength as `beta = 2 * sigmoid(...)` so
    `(I - beta k k^T)` admits eigenvalues in (-1, 1), unlocking state tracking
    (Grazzi et al. 2025; OLMo Hybrid). Applies to gated_delta_net and kda variants."""

    linear_attention_use_decay: bool = True
    """If True (default), the delta-rule layer computes a per-head scalar decay g (gated_delta_net).
    If False, decay is disabled (g forced to zero so exp(g)=1) for vanilla DeltaNet (Schlag et al.
    2021). The corresponding alpha/dt_bias/A_log slots in the in-projection are still produced
    but ignored to keep the projection layout uniform across variants."""

    linear_attention_qk_norm: Literal['l2norm', 'rmsnorm'] = 'l2norm'
    """Normalization applied to Q, K after the SiLU/conv1d in the delta-rule layer. 'l2norm' is the
    FLA default for GDN/DeltaNet. 'rmsnorm' applies a learnable per-channel RMSNorm (used for
    the Schlag-style DeltaNet variant in this repo)."""

    linear_attention_v_norm: Literal['none', 'l2norm'] = 'none'
    """If 'l2norm', also project V to unit norm along the last dim before passing to the FLA
    chunkwise op. Default 'none' (V is the raw SiLU/conv1d output, unbounded). Bounding ||v||
    bounds the per-token write magnitude beta v k^T."""

    linear_attention_carried_state_max_frob: float = 0.0
    """Hard cap on ||S||_F of the carried state buffer (linear_attention_carry_state). If the
    new last-recurrent-state has Frobenius norm above this value, scale it down before storing
    in the buffer for the next forward. Zero (default) disables the cap. Applied per-rank,
    per-batch-element on the buffer only; intra-forward state is not capped."""

    linear_attention_n_householder: int = 1
    """Number of Householder-style updates per token (DeltaProduct). 1 (default) recovers
    standard DeltaNet/GDN. n>1 routes the FLA op to chunk_gated_delta_product, which chains
    n rank-1 reflections per token. Each token must produce n sets of (q, k, v, beta, alpha);
    in_proj output dim grows by ~n* for those slots while the output gate stays per-token.
    Recurrence and projection compute scale ~n*."""

    linear_attention_n_erase: int = 0
    """Number of pure-erase Householders per token (subset of n_householder). The last
    n_erase positions of each token's n_householder updates have v forced to zero, so they
    contribute only the (I - beta k k^T) erasure factor to the chained transform — no v k^T
    addition. Useful for explicitly removing past info along key directions without writing
    new info. n_householder must be > n_erase. The erase positions still consume v projection
    slots in in_proj (those values are wasted)."""

    linear_attention_use_output_gate: bool = True
    """If True (default), apply a sigmoid output gate after the output RMSNorm (FLA convention,
    matches GDN). Set False for a true Schlag-2021 vanilla DeltaNet without output gating."""

    linear_attention_qk_norm_init_scale: float = 1.0
    """Multiplier applied to the QK-RMSNorm weight init for the Schlag DeltaNet variant. The
    base init is 1/sqrt(head_dim) (unit-norm output); values < 1 produce sub-unit-norm Q,K which
    leaves a stability margin for delta-rule eigenvalues, useful for the neg-eigval variant."""

    linear_attention_beta_scale: float = 1.0
    """Post-sigmoid multiplier on the delta-rule write strength beta. With allow_neg_eigval the
    base beta is 2*sigmoid(...); a scale of 0.95 caps beta at 1.9. Without allow_neg_eigval the
    base is sigmoid(...); a scale of 0.9 caps beta at 0.9."""

    linear_attention_beta_bias_init: float = 0.0
    """Additive bias on the beta projection logit (pre-sigmoid). A negative value (e.g. -2) makes
    beta start near 0.12 instead of 0.5, slowing initial writes so the recurrent state forms
    before strong updates land. Adds a small per-head learnable parameter."""

    linear_attention_learnable_initial_state: bool = False
    """If True, learn a per-head initial state S0 of shape [num_v_heads_local_tp, key_head_dim,
    value_head_dim] and pass it as `initial_state` to the FLA chunkwise op. Useful for cold-start:
    the first few tokens of each sequence read from a learned baseline rather than zero."""

    linear_attention_output_gate_form: Literal['per_channel', 'scalar'] = 'per_channel'
    """Form of the output gate when use_output_gate=True. 'per_channel' (default, GDN/FLA
    behavior) applies SiLU(z) per value-channel; gate has shape [b, s, h, d_v]. 'scalar' mean-
    pools the gate projection over d_v to a single scalar per head per token, then broadcasts
    SiLU(scalar) over the output channels. The scalar form provides a softer, single-knob
    gate that commutes with the linear read (per-head) and uses fewer effective dofs."""

    linear_attention_cp_impl: Literal['a2a', 'kcp'] = 'a2a'
    """Context-parallel scheme of the linear-attention layers. 'a2a' turns the sequence shard
    into a head shard with an all-to-all around the kernel, so the per-TP-rank head counts must
    divide the CP size. 'kcp' (KDA only) keeps tokens sharded and merges the per-rank recurrent
    states through fla.ops.cp, with no head-count constraint."""

    linear_attention_cp_block_layout: bool = False
    """With linear_attention_cp_impl='kcp', keep the transformer block's residual stream in the
    contiguous KCP layout across consecutive KDA layers (and the token-wise MLP/MoE between
    them), relayouting only before softmax-attention layers and at the end of the block, instead
    of twice inside every KDA layer. Packed (THD) inputs only."""

    linear_attention_full_rank_output_gate: bool = False
    """If True, the KDA output gate is a full-rank projection (hidden -> v_dim) fused into in_proj
    and sharded on value heads, instead of the reference low-rank bottleneck (hidden ->
    value_head_dim -> v_dim). The decay gate keeps its low-rank bottleneck. This is the Kimi-K3
    output-gate change: reported at ~parity in quality, and it removes the TP/CP all-gather that the
    low-rank output-gate bottleneck otherwise requires (only the decay bottleneck still needs it).
    Changes the in_proj layout, so checkpoints are not interchangeable with the low-rank variant.
    Only affects Kimi Delta Attention (KDA)."""

    kda_legacy_gate_out_proj_bias: bool = False
    """Restore the low-rank gate bias for legacy KDA checkpoints trained with a
    hardcoded gate_out_proj bias, independent of add_bias_linear."""

    linear_attention_safe_output_gate: bool = False
    """If True, use the Kimi-K3 / FlashKDA 'safe' bounded reparameterization of the log-decay
    (forget) gate: g = g_min * sigmoid(exp(A_log) * (z + dt_bias)) in (g_min, 0), instead of the
    default g = -exp(A_log) * softplus(z + dt_bias) in (-inf, 0). This is NOT a clamp of the
    softplus form -- it is a different, smooth activation (dt_bias is added first, then scaled by
    exp(A_log) inside the sigmoid). g_min = linear_attention_safe_output_gate_lower_bound (default
    -5). Bounding g below keeps exp(cumsum(g)) representable in bf16, so FlashKDA's non-rescaling
    inference kernel is usable; a model must be TRAINED with this on for the bound to hold at
    inference. Applies to both GDN and KDA. For KDA it is computed natively by FLA (chunk_kda
    safe_gate/lower_bound, or fused_kda_gate lower_bound) with no loss of fusion; older FLA builds
    fall back to a torch implementation of the same formula. Matches fla.ops.kda
    naive_kda_lowerbound_gate."""

    linear_attention_safe_output_gate_lower_bound: float = -5.0
    """g_min for linear_attention_safe_output_gate: the (negative) scale multiplying sigmoid, which
    lower-bounds the log-decay g (so per-step retention alpha = exp(g) > exp(g_min)). -5 matches
    Kimi-K3 / FlashKDA (retention floor exp(-5) ~= 6.7e-3), chosen so the cumulative chunk decay
    stays representable in bf16 without rescaling."""

    linear_attention_carry_state: bool = False
    """If True, carry the recurrent state across forward passes. Each forward pulls the
    previous step's last_recurrent_state (detached, mean-reduced over batch, broadcast back
    over the new batch) as initial_state, then writes the new last state into a non-persistent
    buffer. Per-rank carry (no DP all-reduce). Mutually exclusive with linear_attention_learnable_initial_state."""

    ####################
    # initialization
    ####################
    init_method: Optional[Callable] = None
    """Method to initialize weights. Note that bias is always set to zero. Should be a function that
    takes a single Tensor and initializes it. If None, will be set to
    megatron.core.utils.init_method_normal(init_method_std) which is torch nn init normal with
    mean=0.0 and std=init_method_std."""

    output_layer_init_method: Optional[Callable] = None
    """Method to initialize weights of the output layer of both attention and MLP blocks. If None,
    will be set to megatron.core.utils.scaled_init_method_normal(init_method_std) which is torch nn
    init normal with mean=0.0 and std=init_method_std / math.sqrt(2.0 * num_layers).
    Note: this does not control vocab readout/unembedding initialization."""

    init_method_std: float = 0.02
    """Standard deviation of the zero mean normal for the default initialization method, not used if
    init_method and output_layer_init_method are provided."""

    embedding_init_method: Optional[Callable] = None
    """
    Method to initialize weights of the embedding layer. If None, will be set as described
    in init_method above.
    """

    embedding_init_method_std: Optional[float] = None
    """
    Standard deviation of the zero mean normal for the default initialization method for the
    embedding layer. If None, will be set to init_method_std. Setting this to a value around
    1.0 may avoid loss spikes in training. Setting this to any value will also skip applying
    weight decay on embedding weights to avoid shrinkage towards zero.
    See https://arxiv.org/abs/2312.16903 for more details.
    """

    init_model_with_meta_device: bool = False
    """
    If True, initializes the model with the meta device. This is helpful for
    training of very large models. This feature is only works when megatron fsdp is turned on.
    """

    ####################
    # MuP (Maximal Update Parameterization)
    ####################
    use_mup: bool = False
    """
    Enable Maximal Update Parameterization (MuP) for hyperparameter transfer across
    model widths. When enabled, learning rates and initialization are scaled according
    to the width multiplier to ensure consistent training dynamics.
    """

    mup_width_mult: float = 1.0
    """
    Width multiplier for MuP scaling, computed as hidden_size / mup_base_hidden_size.
    This value is automatically computed in __post_init__ when use_mup is enabled.
    """

    mup_base_hidden_size: Optional[int] = None
    """
    Base hidden size for MuP width scaling. This is the reference width from which
    scaling factors are computed. Defaults to hidden_size if not specified (base model
    case where width_mult=1.0). Set this to your base/proxy model's hidden size when
    scaling up.
    """

    mup_embedding_mult: float = 1.0
    """
    Multiplier for embedding layer output. Applied after the embedding lookup.
    Default: 1.0 (no scaling).
    """

    mup_output_mult: float = 1.0
    """
    Multiplier for output logits before softmax. When MuP is enabled and this is left
    at 1.0, it is auto-set to 1/mup_width_mult to keep output variance stable across
    widths. Override to customize output scaling.
    Default: 1.0.
    """

    mup_base_head_dim: Optional[float] = None
    """
    Base head dimension for MuP attention scaling. When set,
    softmax_scale = sqrt(mup_base_head_dim) / (kv_channels ** mup_attn_scale_power).
    Set to base model's d_head (e.g., 64) to match standard 1/sqrt(d_head) scaling
    at the base width, ensuring non-MuP compatibility for that specific value.
    """

    mup_attn_scale_power: float = 1.0
    """
    Power for attention scaling: softmax_scale = 1 / (kv_channels ** mup_attn_scale_power).
    0.5 = standard attention (1/sqrt(d_head)), 1.0 = MuP attention (1/d_head).
    Default: 1.0 (MuP scaling when use_mup is True). Set to 0.5 for standard scaling.
    """

    ####################
    # mixed-precision
    ####################
    apply_query_key_layer_scaling: bool = False
    """If true, scale Q * K^T by 1 / layer-number. This improve numeric stability when training with
    fp16. Also sets `attention_softmax_in_fp32` to True."""

    attention_softmax_in_fp32: bool = True
    """If True, run attention masking and softmax in fp32. This should be True if
    apply_query_key_layer_scaling is True."""

    disable_bf16_reduced_precision_matmul: bool = False
    """If True, sets torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False to
    prevent matmul from using reduced precision accumulation when using BF16."""

    ####################
    # fusion
    ####################
    bias_activation_fusion: bool = False
    """If True, fuses bias addition and the activation function when possible."""

    masked_softmax_fusion: bool = False
    """If True, uses softmax fusion."""

    persist_layer_norm: bool = False
    """If True, uses the persistent fused layer norm kernel. This kernel only supports a fixed set
    of hidden sizes."""

    memory_efficient_layer_norm: bool = False
    """If True, and using local layers (not from TransformerEngine), tells Apex to use the memory
    efficient fused LayerNorm kernel. Ignored if not using LayerNorm."""

    bias_dropout_fusion: bool = False  # TODO: this should be bias_dropout_add_fusion?
    """If True, uses bias dropout fusion."""

    apply_rope_fusion: bool = False
    """If True, use fused RoPE kernel."""

    use_fused_weighted_squared_relu: bool = False
    """If True, uses fused weighted squared relu kernel when using MoE."""

    fused_single_qkv_rope: bool = False
    """If set, avoid splitting QKV before ROPE forward and avoid concatenating ROPE dgrads."""

    fused_residual_rmsnorm: bool = False
    """If True, fuses residual connection and RMSNorm backward pass when TE is used."""

    ####################
    # activation recomputation
    ####################
    recompute_granularity: Optional[Literal['full', 'selective']] = None
    """Determines which type of activation recompute to use.  Megatron-core supports 'selective'
    activation checkpointing where the submodules set in --recompute-modules is checkpointed.
    The default is "core_attn" which is the memory intensive part of attention.
    These memory intensive activations are also less compute intensive which makes activation
    checkpointing more efficient for LLMs (20B+).  See Reducing Activation Recomputation in Large
    Transformer Models (https://arxiv.org/abs/2205.05198) for more details.  'full' will checkpoint
    the entire transformer layer.  If None, no recompute is performed and all activations are saved.
    If set, must be 'selective' or 'full'. 'selective' always uses all layers.
    """

    recompute_method: Optional[Literal['uniform', 'block']] = None
    """Determines which transformer layers will be recomputed. uniform will uniformly divide the
    total number of transformer layers in a transformer block and recompute the input activation of
    each divided chunk at the specified granularity.  block will recompute the input activations for
    only a set number of transformer layers per pipeline stage.  The rest of the layers in the
    pipeline stage will not have any activations recomputed.  If None, and recompute is enabled, all
    layers will do recomputation. If set, must be 'uniform' or 'block'."""

    recompute_num_layers: Optional[int] = None
    """When recompute_method is uniform, recompute_num_layers is the number of transformer layers in
    each uniformly divided recompute unit.  When recompute_method is block, recompute_num_layers is
    the number of transformer layers to recompute within each pipeline stage.  Must be None for
    'selective' activation checkpointing."""

    distribute_saved_activations: Optional[bool] = False
    """If True, distribute recomputed activations across the model parallel group."""

    recompute_modules: Optional[List[str]] = None
    """The submodules to recompute.
    choices: "core_attn", "moe_act", "layernorm", "mla_up_proj", "qkv", "qkv_fine",
    "linear_attn", "mlp", "moe", "shared_experts".
    default: ["core_attn"].
    "core_attn": recompute the core attention part of the transformer layer.
    "moe_act": recompute the MoE MLP activation function.
    "layernorm": recompute the input_layernorm and pre_mlp_layernorm.
    "mla_up_proj": recompute the MLA up projection and RoPE applying parts.
    "qkv": recompute the producer of the tensors handed to the attention kernel. For standard
    (non-MLA) self-attention that is the QKV projection, QK layernorm and RoPE applying parts,
    the dense-attention counterpart of "mla_up_proj"; it discards the query/key/value tensors
    and regenerates them from the attention input during the backward pass. Training-only: the
    checkpoint is bypassed whenever an inference context is active. For
    experimental_attention_variant="kda" it is instead the linear-attention input projection,
    i.e. everything from in_proj through the q/k/v/gate/beta/alpha handed to the chunkwise
    kernel.
    "qkv_fine": the same region as "qkv" but with the input projection left OUTSIDE the
    checkpoint, so only the cheap tail (split, low-rank projections, conv1d, prepare) is
    recomputed. This is KDA only.
    "linear_attn": recompute the linear-attention (KDA/GDN) core -- the chunkwise kernel
    and its gated output norm. Composes with "qkv"/"qkv_fine", which cover the producer of
    the tensors it consumes.
    "mlp": recompute the dense MLP submodule.
    "moe": recompute the MoE layer.
    "shared_experts": recompute the shared experts in the MoE layer.
    "moe_act", "layernorm", "mla_up_proj", "qkv", and "qkv_fine" use output-discarding
    checkpointing, "core_attn", "linear_attn", "mlp", "moe", and "shared_experts" use
    normal checkpointing.
    """

    ####################
    # fp8 related
    ####################
    fp8: Optional[Literal['e4m3', 'hybrid']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp8-format"]}}
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 2 predefined
    choices (1) 'e4m3' uniformly uses e4m3 for all FP8 tensors, (2) 'hybrid' uses e4m3 for all FP8
    activation and weight tensors and e5m2 for all FP8 output activation gradient tensors."""

    fp8_recipe: Optional[Literal['tensorwise', 'delayed', 'mxfp8', 'blockwise', 'custom']] = (
        "delayed"
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 5 predefined
    choices (1) 'tensorwise' uses per tensor current scaling recipe, (2) 'delayed'
    uses delayed scaling recipe, 3) 'mxfp8' for Blackwell architecture only,
    4) 'blockwise' for blockwise scaling recipe, 5) 'custom' for custom quantization recipe."""

    fp8_param: bool = False
    """If set, keep the parameters in fp8 precision to save memory. This option must be used
    together with fp8 mode (i.e., TransformerConfig.fp8 is not None). Note that not all parameters
    will be converted to fp8; for example, biases will remain unchanged. The parameters affected are
    primarily the weights of GEMMs. The specific parameters that will be converted to fp8 are
    determined by TE."""

    fp8_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp8_recipe is custom."""

    fp8_margin: int = 0
    """Margin for the scaling factor computation."""

    fp8_interval: int = 1
    """DEPRECATED from TransformerEngine v1.8.0. This flag is ignored.
    Controls how often the scaling factor is recomputed.
    """

    fp8_amax_history_len: int = 1
    """The length of the amax history window used for scaling factor computation."""

    fp8_amax_compute_algo: Literal['most_recent', 'max'] = "most_recent"
    """Algorithm used for choosing the `amax` value for the scaling factor computation. There are 2
    predefined choices: `max` chooses the largest `amax` in the history window, while `most_recent`
    always chooses the most recently seen value.

    """

    fp8_wgrad: bool = True
    """When set to False, override FP8 config options and do the wgrad computation
    in higher precision."""

    fp8_dot_product_attention: bool = False
    """When set to True, use the FP8 implementation of Dot Product Attention."""

    fp8_multi_head_attention: bool = False
    """When set to True, use the FP8 implementation of Multi Head Attention."""

    tp_only_amax_red: bool = False
    """When set to True, reduce the FP8 AMAX only in the TP or TP-CP domain"""

    first_last_layers_bf16: bool = False
    """If True, retains first and last N TransformerBlocks in BF16 as opposed to FP8."""

    num_layers_at_start_in_bf16: int = 1
    """Number of layers at the start of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    num_layers_at_end_in_bf16: int = 1
    """Number of layers at the end of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    use_kitchen: bool = False
    """Use the kitchen extension for transformer quantization."""

    use_kitchen_attention: bool = False
    """Use the kitchen extension for attention (instead of TE's attention)."""

    kitchen_attention_backend: Literal["sdpa", "fa"] = "sdpa"
    """Which kitchen attention backend to use when use_kitchen_attention=True.
    "sdpa" for KitchenDotProductAttention, "fa" for KitchenFlashAttention."""

    ####################
    # fp4 related
    ####################
    fp4: Optional[Literal['e2m1']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp4-format"]}}
    )
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only
    supports 'nvfp4' which uses NVFP4BlockScaling recipe (requires TE >= 2.7.0.dev0)."""

    fp4_recipe: Optional[Literal['nvfp4', 'custom']] = "nvfp4"
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only
    'nvfp4' is supported which uses NVFP4BlockScaling recipe for Blackwell+ architecture."""

    fp4_param: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--fp4-param-gather"]}}
    )
    """If set, keep the parameters in fp4 precision to save memory. This option must be used
    together with fp4 mode (i.e., TransformerConfig.fp4 is not None). Note that not all parameters
    will be converted to fp4; for example, biases will remain unchanged."""

    fp4_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp4_recipe is custom."""

    ####################
    # MoE related
    ####################
    moe_shared_expert_intermediate_size: Optional[int] = None
    """Shared expert total ffn hidden size.
    It should be equal to 'num_shared_experts * ffn_size_of_each_shared_expert' if
    there are multiple shared experts.
    None means no shared expert.
    By default, the shared experts execute before the router. However, when
    moe_shared_expert_overlap or overlap_moe_expert_parallel_comm is set,
    the shared experts execute after the router, before the routed experts.
    This makes the gradients from the router and the shared experts added in
    different orders to the hidden_states, causing minor numerical differences
    in the hidden_states gradient."""

    moe_shared_expert_gate: bool = False
    """Enable gate for shared expert. Only effective when
    moe-shared-expert-intermediate-size is set."""

    moe_shared_expert_overlap: bool = False
    """Enable overlapping between shared expert computations and dispatcher communications.
    Without this, the shared experts execute before the router.
    Only effective when moe-shared-expert-intermediate-size is set.
    """

    moe_layer_freq: Union[int, List[int]] = 1
    """Frequency between MoE layers and Dense layers. Accepts either:
    - An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    moe_ffn_hidden_size: Optional[int] = None
    """MoE Feed-Forward Network hidden size. If not specified, defaults to the ffn_hidden_size."""

    moe_router_load_balancing_type: Union[str, List[str]] = "aux_loss"
    """The load balancing strategy for the router.
    Options:
    - "aux_loss": Load balancing loss used in GShard and SwitchTransformer, calculated at
    micro-batch level.
    - "seq_aux_loss": Load balancing loss used in DeepSeekV2 and DeepSeekV3, computes loss
    for each individual sample.
    - "global_aux_loss": Load balancing loss calculated at global batch level.
    - "sinkhorn": Balancing algorithm used in S-BASE.
    - "quantile_balancing": Dual coordinate-descent quantile balancing (QB). Load balance is
    handled by an internal per-expert bias update. It can be combined with "seq_aux_loss" by
    passing a list of load balancing types.
    - "none": No load balancing.
    A list of strings can be provided to combine multiple load-balancing terms.
    The default is "aux_loss".
    """

    moe_router_topk: int = 2
    """Number of experts to route to for each token."""

    moe_enable_routing_replay: bool = False
    """If True, enable the routing replay feature for MoE layers."""

    moe_router_topk_limited_devices: Optional[int] = None
    """Number of EP ranks to consider for each token in group-limited routing,
    DEPRECATED and replaced by moe_router_num_groups and moe_router_group_topk.
    """

    moe_router_padding_for_quantization: Optional[bool] = False
    """Whether to pad the routing_map to make sure the number of tokens each expert receives
    is a multiple of 16/32 for quantized precision (e.g., FP8, FP4). This can remove the explicit
    padding in the GroupedMLP layer."""

    moe_router_padding_for_fp8: Optional[bool] = False
    """[Compatibility alias for moe_router_padding_for_quantization]
    Enabling this will also enable moe_router_padding_for_quantization."""

    moe_router_num_groups: Optional[int] = None
    """Number of groups to divide experts into for group-limited routing.
    When using group-limited routing:
    1. Experts are divided into 'moe_router_num_groups' equal-sized groups
    2. For each token, 'moe_router_group_topk' groups are selected based on sum of
    top-('moe_router_topk'/'moe_router_group_topk') routing scores within each group
    3. From these selected groups, 'moe_router_topk' individual experts are chosen
    Two common use cases:
    - Device-limited routing: Set 'moe_router_num_groups' equal to expert parallel size (EP)
    to limit each token to experts on a subset of devices
    (See DeepSeek-V2: https://arxiv.org/pdf/2405.04434)
    - Node-limited routing: Set 'moe_router_num_groups' equal to number of nodes in EP group
    to limit each token to experts on a subset of nodes
    (See DeepSeek-V3: https://arxiv.org/pdf/2412.19437)
    """

    moe_router_group_topk: Optional[int] = None
    """Number of selected groups for group-limited routing."""

    moe_router_pre_softmax: bool = False
    """Enable pre-softmax(pre-sigmoid) routing for MoE, which means softmax is before the
    top-k selection.
    By default, softmax is done after top-k."""

    moe_router_topk_scaling_factor: Optional[float] = None
    """Scaling factor for routing score in top-k selection, only works when moe_router_pre_softmax
    enabled. Defaults to None, which means no scaling."""

    moe_router_score_function: Literal['softmax', 'sigmoid'] = "softmax"
    """Score function for MoE routing. Can be "softmax" or "sigmoid"."""

    moe_router_dtype: Optional[Literal['fp32', 'fp64']] = None
    """Data type for routing and expert output weighted averaging. Using fp32 or fp64 can
    improve stability especially when the number of experts is large (e.g. finegrained-moe).
    None means no changes for dtype."""

    moe_router_enable_expert_bias: bool = False
    """TopK routing with dynamic per-expert bias in the aux-loss-free load balancing strategy.
    The routing decision is based on the sum of the routing scores and the expert bias.
    See https://arxiv.org/abs/2408.15664 for details."""

    moe_router_bias_update_rate: float = 1e-3
    """The expert bias is updated based on the number of assigned tokens to each expert
    in a global batch, where the bias is increased for the experts with less assigned tokens
    and decreased for the experts with more assigned tokens.
    The default value 1e-3 is same as that used in DeepSeekV3."""

    moe_router_quantile_balancing_ema: float = 0.0
    """EMA coefficient for the quantile-balancing per-expert bias (`qb_beta`), used only when
    `moe_router_load_balancing_type` is "quantile_balancing". At each global batch the bias is
    updated as `qb_beta = ema * qb_beta + (1 - ema) * quantile_estimate`. The default 0.0 means
    no memory: the bias is replaced by the latest global-batch estimate each step."""

    moe_router_quantile_balancing_method: Literal[
        'average', 'legacy_average', 'histogram', 'marin_histogram', 'marin_exact'
    ] = 'histogram'
    """Quantile estimator used by quantile balancing. "average" averages independently computed
    microbatch/rank quantiles in sigmoid/softmax score space. "legacy_average" preserves the
    raw-logit routing and update scale used by older average-QB checkpoints. "histogram"
    accumulates fixed-size per-expert histograms over all microbatches and approximates the true
    pooled global-batch quantile."""

    moe_router_quantile_balancing_num_bins: int = 1000
    """Number of uniform bins per expert used by histogram quantile balancing."""

    moe_router_quantile_balancing_marin_num_bins: int = 10000
    """Bins for marin_histogram: raw-logit margins with a live global min/max grid.
    Each forward pools a histogram over TP+DP+CP. With gradient accumulation,
    token-weighted microbatch quantiles are averaged at the optimizer-step boundary;
    this is not the quantile of the entire accumulated batch. Expert combination
    weights still use moe_router_score_function. Adds three forward collectives.
    Also the bin count for marin_exact.
    """

    moe_router_quantile_balancing_marin_exact_store: Literal['cpu', 'cuda'] = 'cpu'
    """Where marin_exact keeps the step's routing margins until the optimizer-step boundary.
    marin_exact reproduces Marin's single global-batch estimator exactly: every microbatch's
    raw-logit margins [tokens, experts] (fp32) are retained, the exact global min/max is found,
    and one histogram quantile is read. This costs tokens_per_gpu_per_step * num_experts * 4
    bytes per MoE layer (about 0.4 GB per layer for 393k tokens and 256 experts). 'cpu' copies
    each microbatch's margins to pinned host memory asynchronously (no GPU memory, one D2H copy
    per layer per microbatch); 'cuda' keeps them on the GPU. Ignored by other methods."""

    moe_router_force_load_balancing: bool = False
    """[Experimental] Force load balancing with random logits for MoE router, supports naive topk
    and group-limited topk. This is an experimental feature and only for benchmark."""

    moe_router_force_biased: Optional[float] = None
    """Apply random expert bias in normal distribution with specified std
    to router logits. Shared seed across all ranks ensures identical bias.
    If positive, generates new random bias each forward pass.
    If negative, generates bias once per layer and reuses it (abs value is std).
    This is an experimental feature for benchmarking purposes."""

    moe_grouped_gemm: bool = False
    """When there are multiple experts per rank, compress multiple local (potentially small) gemms
    in a single kernel launch to improve the utilization and performance by leveraging the Grouped
    GEMM feature introduced since CUTLASS 2.8 (https://github.com/fanshiqing/grouped_gemm).
    """

    moe_use_fp8_dispatch: bool = False
    """Whether to use FP8 for MoE dispatch. Specifically, the token tensors will be
    quantized into FP8 before dispatch and dequantized back to original precision after dispatch.
    The dispatch forward wire is FP8 while the backward wire stays BF16 (asymmetric FP8), which
    is implemented via dedicated ScheduleNodes and therefore requires
    overlap_moe_expert_parallel_comm=True."""

    moe_use_fp8_activation: bool = False
    """Whether to use FP8 activation for MoE layer. Specifically, the activations of MoE layer will
    be quantized into FP8 for storage."""

    moe_use_inplace_fp8_param: bool = False
    """Whether to use FP8 parameter for MoE layer. Specifically, MoE layer will use BF16 storage,
    but the weights will be quantized into FP8 for computation. Both transposed and non-transposed
    weights will be saved."""

    moe_use_extra_fp8_param_storage: bool = False
    """Whether to use extra storage for FP8 parameters in MoE layer. This flag works with
    moe_use_inplace_fp8_param. If True, MoE layer will use separate FP8 parameter storage in addition to the original BF16 parameter storage."""

    moe_use_offloading_experts: bool = False
    """Whether to use offloading experts for MoE."""

    moe_offloading_mode: Literal['fine-grained', 'coarse-grained'] = "fine-grained"
    """Expert-weight reload granularity; coarse mode overlaps whole-weight H2D with MoE
    communication."""

    moe_offloading_num_chunks: int = 8
    """Number of chunks to split the expert weights into for offloading. """

    moe_offloading_num_stages: int = 2
    """Number of pipeline stages to for loading and computation"""

    moe_offloading_chunk_size: int = -1
    """Chunk size for offloading. If set to a positive value, it will override the chunk size calculated"""

    moe_offload_activations: Optional[List[str]] = None
    """Which saved MoE expert activations to offload to pinned host memory when the expert forward
    finishes (overlapping the D2H with the combine phase) and reload just before the expert backward
    (overlapping the H2D with the combine-backward phase). Reduces peak activation memory for the
    offloading-experts path. A list of:

      - "moe_input": the permuted expert input (saved on all paths).
      - "moe_fc1_output": the gated first-linear output. Only takes effect on the
        non-recompute path (when moe_act recompute is on, fc1_output is dropped and recomputed
        instead).
    None or [] disables offload. Only supported with the inplace-FP8 offloading-experts path
    (moe_use_offloading_experts + moe_use_inplace_fp8_param) and incompatible with moe_layer_recompute
    (the activation is not held across the pipeline gap under full-layer recompute)."""

    moe_offload_main_grad: bool = False
    """Whether to keep the routed experts' fp32 main grads in pinned host memory instead of on the
    device, staging them back onto the GPU only for the duration of the wgrad GEMMs that accumulate
    into them (the H2D overlaps the combine-backward phase, the D2H follows the wgrad). Trades
    2x main-grad bytes of PCIe traffic per layer per microbatch for the whole main-grad buffer of
    device memory. Only supported with the inplace-FP8 offloading-experts path
    (moe_use_offloading_experts + moe_use_inplace_fp8_param)."""

    moe_offloading_experts_skip_post_backward_hook: bool = False
    """Whether the offloading experts MLP should skip the post backward hook."""

    moe_offloading_experts_debug_mode: bool = False
    """Whether to run offloading experts through a GPU-resident debug path.

    The inplace-FP8 variant uses ExpertsFP8GroupedSwiMLP; the BF16 variant uses
    the pure-PyTorch grouped SwiGLU reference.
    """

    moe_offloading_experts_te_style_init: bool = True
    """Whether OffloadingExpertsMLP should initialize expert weights to match the TEGroupedMLP
    path (GPU init under the expert-parallel CUDA RNG tracker) instead of the default CPU
    master-weight init. When False (default), the original CPU-based initialization is used."""

    moe_aux_loss_coeff: Union[float, List[float]] = 0.0
    """Scaling coefficient for the aux loss. A starting value of 1e-2 is recommended.
    If a list of load balancing types is provided for `moe_router_load_balancing_type`,
    a corresponding list of coefficients should be provided here."""

    moe_router_log_z_loss: bool = False
    """Log unweighted router z-loss without requiring a z-loss penalty.

    When moe_z_loss_coeff is None or zero, this does not alter router gradients.
    """

    moe_z_loss_coeff: Optional[float] = None  # 1e-3 would be a good start value for z-loss
    """Scaling coefficient for the z-loss. A starting value of 1e-3 is recommended."""

    moe_input_jitter_eps: Optional[float] = None
    """Add noise to the input tensor by applying jitter with a specified epsilon value."""

    moe_token_dropping: bool = False
    """This feature involves selectively dropping and padding tokens for each expert to achieve a
    specified capacity, similar to GShard, Switch-Transformer, and DeepSpeed-MoE. Note that this is
    currently unsupported so should remain False."""

    moe_token_dispatcher_type: Literal['allgather', 'alltoall', 'flex'] = "allgather"
    """The type of token dispatcher to use. The default is 'allgather'.
    Options are 'allgather','alltoall' and 'flex'."""

    moe_enable_deepep: bool = False
    """[Experimental] Enable DeepEP for efficient token dispatching and combine in MoE models."""

    moe_flex_dispatcher_backend: Literal['deepep', 'hybridep'] = "deepep"
    """[Experimental] The backend to use for flex token dispatcher. The default is "deepep".
    Options are "deepep" and "hybridep". Currently only "hybridep" backend supports
    the MNNVL case."""

    moe_per_layer_logging: bool = False
    """Enable per-layer logging for MoE auxiliary loss, z loss, and inference router violation
    metrics."""

    moe_router_bias_metrics: bool = False
    """Log mean, standard deviation, minimum, and maximum values of quantile-balancing and
    aux-loss-free (DeepSeek-style) router biases."""

    moe_router_violation_metrics: List[Literal['mbs', 'seq', 'ep', 'none']] = field(
        default_factory=lambda: ['mbs']
    )
    """Optional expert-load violation scopes to log. Global-batch violation is always logged.
    Defaults to "mbs", which pools each microbatch across TP/CP. "seq" measures each sequence
    across TP/CP, "ep" additionally pools each microbatch across EP, and "none" disables all
    optional scopes."""

    moe_router_inference_violation_metrics: List[Literal['mbs', 'seq']] = field(
        default_factory=list
    )
    """Expert-load violation scopes to collect during eager inference. Disabled by default.
    Every model-parallel rank must call ``consume_inference_router_violation_metrics`` at the same
    synchronization point after a forward or collection window; that call also clears the samples.
    Python-side collection is not compatible with CUDA graph replay."""

    moe_expert_capacity_factor: Optional[float] = None
    """moe_expert_capacity_factor (float): The capacity factor for each expert, None means no token
    will be dropped. The default is None. When set, the fraction of valid token-expert
    assignments dropped per layer is logged as ``dropped_token_fraction``."""

    moe_pad_expert_input_to_capacity: bool = False
    """moe_pad_expert_input_to_capacity (bool): If True, pads the input for each expert to match
    the expert capacity length, effective only after the moe_expert_capacity_factor is set. The
    default setting is False."""

    moe_pad_experts_for_cuda_graph_inference: bool = False
    """moe_pad_experts_for_cuda_graph_inference (bool): If True, the router will switch to dropping
    and padding during decode time which does not have a D2H sync. The capacity factor is set to the
    max that an expert could see during inference so no tokens are actually dropped. The default
    setting is False."""

    moe_token_drop_policy: Literal['probs', 'position'] = "probs"
    """The policy to drop tokens. Can be either "probs" or "position". If "probs", the tokens with
    the lowest probabilities will be dropped; under quantile balancing, the tokens with the lowest
    QB selection margin (biased score minus the token's Top-(k+1) biased score). If "position",
    tokens at the end of each batch will be dropped. Padding tokens are always dropped first.
    """

    moe_layer_recompute: bool = False
    """Memory optimization: checkpointing moe_layer to save actiavtion memory."""

    moe_permute_fusion: bool = False
    """Fuse token rearrangement ops during token dispatching."""

    moe_router_fusion: bool = False
    """Enable fusion for MoE TopK routing and aux-loss computation. This is only
    supported in TransformerEngine 2.7.0 and above.
    """

    moe_apply_probs_on_input: bool = False
    """Apply probs on input of experts instead of applying after activation and glu."""

    moe_latent_size: Optional[int] = None
    """Latent projection dimension for MoE. If None, MoE latent projections are not used."""

    moe_deepep_num_sms: int = 20
    """Number of SMs to use for DeepEP."""

    moe_hybridep_num_sms: int = 16
    """Number of SMs to use for HybridEP. In pure NVL scenarios,
    16 SMs can generally achieve good bandwidth."""

    ##################
    # Context Parallel
    ##################
    cp_comm_type: Optional[Union[str, List[str]]] = None
    """Inter-gpu communication type for context parallelism.
    str: all layers share same communication type.
    List[str]: each layer has its separate communication type.
    cp_comm_type of each layer can be "p2p" or "all_gather" or "a2a" or "a2a+p2p".
    "p2p": Exchange KV chunks with P2P communications in ring topology. P2P is async and can be
    overlapped with attention compute.
    "all_gather": All-gather to get full sequence of KV before attention. The all-gather is not
    async, and cannot be overlapped.
    "a2a": Like DeepSpeed Ulysses, scatter attention heads across the CP group, and gather to get
    full sequence of QKV.
    "a2a+p2p": A hierarchical implementation of context parallelism to attention.
    It uses A2A communications in low-level CP groups (e.g., via NVLink),
    and P2P communications in high-level CP groups (e.g., via IBLink).
    """

    ##################
    # Cuda Graphs
    ##################
    enable_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, either partial CUDA graph (1/many CUDA graph per layer) or full iteration
    CUDA graph (1 CUDA graph for whole iteration excluding optimizer) is enabled. --cuda-graph-scope
    determines the scope of graph capture."""

    cuda_graph_use_single_mempool: bool = False
    """[For `local` implementation only] When set to true, cudagraphs will be captured inside a
    single mempool, in which all cudagraphs may only be used once per step. If false, cudagraphs may
    be reused across microbatches. Enabling may reduce cudagraph memory overheads due to memory
    fragmentation, however may greatly increase the number of cudagraphs created when the number of
    microbatches is high."""

    cuda_graph_retain_backward_graph: bool = False
    """When set to true, cudagraph backward passes will be graph captured with 'retain_grad=True'
    This may enable cudagraphs for certain modules that are not completely cudagraph safe. For
    more details, see: https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html."""

    cuda_graph_warmup_steps: int = 3
    """Number of warmup steps for CUDA graphs"""

    external_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, TransformerLayer layers are swapped with user provided CUDA graphs."""

    cuda_graph_impl: Literal['none', 'local', 'transformer_engine'] = "none"
    """Determines the CUDA graph capture implementation.
    "none": no CUDA graph.
    "local": capture the CUDA graph using MCore local implementation. Either partial CUDA graph
    (1/many CUDA graph per layer) or full iteration CUDA graph (1 CUDA graph for whole iteration
    excluding optimizer) is enabled.
    "transformer_engine": capture the CUDA graph using TE make_graphed_callables()."""

    cuda_graph_scope: Union[str, CudaGraphScope, List[str], List[CudaGraphScope]] = "full"
    """Determines the CUDA graphs capturing scope.
    When cuda_graph_impl is set to "transformer_engine", valid values are "attn", "mlp", "moe",
    "moe_router", "moe_preprocess", "mamba". "full" or an empty list means the full layer. "full"
    is actually deprecated, but for backward compatibility, we still use "full" as the default
    value. It will be transformed to an empty list in __post_init__.
    When cuda_graph_impl is set to "local", "full_iteration" can be specified as cuda_graph_scope
    to enable whole iteration CUDA graph. All other values enable layerwise CUDA graph."""

    ####################
    # miscellaneous
    ####################
    clone_scatter_output_in_embedding: bool = True
    """When set to True, clone the output of scatter_to_sequence_parallel_region in embedding layer
    to facilitate garbage collection of input."""

    disable_parameter_transpose_cache: bool = False
    """When set to true, the parameter transposes are not cached for subsequent iterations."""

    config_logger_dir: str = ""
    """When non-empty, dumps entry-point configs to config_logger_dir"""

    flash_decode: bool = False
    """ Use the optimized flash decoding kernel during inference. """

    batch_invariant_mode: bool = False
    """If true, uses batch-invariant kernels that provide deterministic forward execution regardless
       of batch size. This ensures bitwise identical results when the same inputs are processed
       in different batch configurations. This will significantly affect speed of
       training and inference as the kernels are not full optimized.
       Defaults to False."""

    use_te_activation_func: bool = False
    """Whether to use ffn activation functions implemented by TransformerEngine"""

    use_te_rng_tracker: bool = False
    """ Whether to use the TE or MCore version of the RNG tracker. """

    inference_rng_tracker: bool = False
    """ Whether we should instantiate a separate RNG tracker for inference. """

    inference_sampling_seed: int = 42
    """ Random seed to use for sampling during inference. """

    symmetric_ar_type: Optional[Literal['two_shot', "one_shot", "multimem_all_reduce"]] = None
    """What type of symmetric all reduce to use. The default is None
    which is no use of symmetric memory.
    """

    nccl_all_reduce_for_prefill: bool = False
    """If True, use NCCL all-reduce kernels when symmetric all-reduce is enabled."""

    use_inference_optimized_layers: bool = False
    """If True, use inference optimized transformer layers during inference."""

    inference_fuse_tp_communication: bool = False
    """ If true, uses a fused reduce-scatter-residual-norm-allgather kernel during inference. """

    inference_disable_triton_nvls_kernels: bool = False
    """ If true, disables the use of Triton NVLS kernels during inference. """

    inference_grouped_gemm_backend: Literal['auto', 'torch', 'te'] = "auto"
    """Specifies the backend to use for grouped GEMM operations during inference.
    Options:
    - 'auto': Uses FlashInfer for CUDA-graphed iterations (requires flashinfer-python),
      and torch.nn.functional.grouped_mm for non-CUDA-graphed iterations (falls back to TE
      if unavailable). Note: the heuristic for choosing backends in 'auto' mode may change
      in future releases.
    - 'torch': Uses torch.nn.functional.grouped_mm. For CUDA-graphed iterations, uses
      mcore_fused_moe (permute/unpermute + grouped_mm with Triton kernels).
    - 'te': Uses TE GroupedGEMM only. Not supported with CUDA graphs.
    """

    inference_moe_disable_fused_quant_kernels: bool = False
    """When False (default), use fused kernels that combine permute/activation with
    MXFP8 quantization + swizzle into a single kernel launch. Only applies when
    fp8_recipe='mxfp8'. Set to True to disable fusion and use separate kernel
    launches (useful for debugging)."""

    mrope_section: Optional[List[int]] = None
    """ Multimodal rope section is for channel dimension of temporal, height and width
    in rope calculation. """

    is_hybrid_model: bool = False
    """ Indicates whether this is a hybrid model. """

    mamba_state_dim: int = 128
    """The dimensionality of the state representation in Mamba layers."""

    mamba_head_dim: int = 64
    """The dimensionality of the heads in the Mamba layers."""

    mamba_num_groups: int = 8
    """The number of groups used in Mamba layers."""

    mamba_num_heads: Optional[int] = None
    """The number of heads used in Mamba layers.
    If None, the number of heads will be hidden_size * expand // mamba_head_dim."""

    use_mamba_mem_eff_path: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-mamba-mem-eff-path"]}}
    )
    """Controls usage of the memory efficient path for Mamba layers."""

    mlp_chunks_for_prefill: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during prefill."""

    heterogeneous_block_specs: bool = False
    """Whether to use heterogeneous block specs (nemotron-nas architecture)."""

    hetereogenous_dist_checkpoint: bool = False
    """Whether to use heterogenous layers in distributed checkpoint."""

    ####################
    # Quantization
    ####################
    quant_recipe: Optional[RecipeConfig] = None
    """Configuration of any per-module quantization settings to be applied to the model"""

    transformer_impl: Literal['local', 'transformer_engine', 'inference_optimized'] = (
        "transformer_engine"
    )
    """Transformer implementation to use.
    Options are 'transformer_engine' for Transformer Engine and 'local' for MCore."""

    #####################################
    # Fine-grained Activation Offloading
    #####################################
    fine_grained_activation_offloading: bool = False
    """If True, offload the input of the specified modules to the CPU.
    Fine-grained activation offloading is a module-level offloading method
    instead of a layer-level offloading method like cpu_offloading."""

    offload_modules: Optional[list[str]] = field(default_factory=list)
    """The submodules to offload its input.
    choices: "attn_norm", "qkv_linear", "core_attn", "attn_proj",
             "mlp_norm", "expert_fc1", "moe_act".
    "attn_norm": offload the input of the normalization in the attention part.
    "qkv_linear": offload the input of the qkv linear part.
    "core_attn": offload the input of the core attention part.
    "attn_proj": offload the input of the attn linear projection part.
    "mlp_norm": offload the input of the normalization in the mlp part.
    "expert_fc1": offload the input of the expert fc1 part.
    "moe_act": offload the input of the moe act part.
    """
    min_offloaded_tensor_size: int = 1024 * 1024
    """The minimum size of the tensor to be offloaded."""

    def __post_init__(self):
        """Python dataclass method that is used to modify attributes after initialization.
        See https://docs.python.org/3/library/dataclasses.html#post-init-processing for more
        details.
        """
        super().__post_init__()
        if self.nor_local_weighted_average and self.nor_depth_weighted_average:
            raise ValueError("Choose either within-layer or full-depth NOR averaging")
        if (self.nor_depth_weighted_average or self.nor_local_weighted_average) and (
            not self.nor_additive_merges or not self.nor_skip_entry_norm
        ):
            raise ValueError("NOR averaging requires additive no-entry NOR")
        if self.nor_depth_weighted_average and self.nor_skip_exit_norm:
            raise ValueError("Full-depth NOR averaging requires exit norm")
        if sum((self.nor_additive_inner, self.nor_additive_outer, self.nor_additive_merges)) > 1:
            raise ValueError("Select one additive NOR layout. For all three sums use --nor-additive-merges.")
        if (self.nor_additive_inner or self.nor_additive_outer) and self.nor_zero_start:
            raise ValueError("Zero-start NOR requires learned inner and outer gates")
        if (self.nor_additive_inner or self.nor_additive_outer or self.nor_additive_merges) and (
            not self.nested_residual_gate or self.nested_residual_span != 2
            or self.nor_global_skip
        ):
            raise ValueError("Additive NOR requires per-layer nested residuals without a global skip")
        if self.moe_read_before_attention and (
            not self.residual_gate or self.nested_residual_span != 2
            or self.overlap_moe_expert_parallel_comm or self.is_hybrid_model
        ):
            raise ValueError("Pre-attention MoE reads require gated Transformer layers without EP overlap or grouped NOR")
        if self.nested_residual_span not in (1, 2, 4, 8, 2 * self.num_layers):
            raise ValueError("nested_residual_span must be 1, 2, 4, 8 or twice num_layers")
        if self.nested_residual_span != 2 and not self.nested_residual_gate:
            raise ValueError("--nested-residual-span requires --nested-residual-gate")
        if self.nested_residual_stack and self.nested_residual_span != 4:
            raise ValueError("nested_residual_stack requires nested_residual_span=4")
        if self.nor_fuse_pairs and (not self.nor_sigmoid_history or self.nested_residual_span != 4):
            raise ValueError("--nor-fuse-pairs requires sigmoid history and span 4")
        if self.nor_equal_split and not self.nor_sigmoid_history:
            raise ValueError("--nor-equal-split requires --nor-sigmoid-history")
        if self.nor_sigmoid_history and not self.nor_dense_history:
            raise ValueError("--nor-sigmoid-history requires --nor-dense-history")
        if self.nor_dense_history and (
            not self.nested_residual_gate or self.nested_residual_span not in (4, 8)
            or self.nested_residual_stack
        ):
            raise ValueError("Dense NOR requires non-stacked NOR groups of two or four layers")
        if self.nor_alignment not in ("none", "half", "learned", "full", "corrected"):
            raise ValueError("Invalid --nor-alignment mode")
        if self.nor_alignment != "none" and (
            not self.nested_residual_gate or self.nested_residual_span != 2
            or self.nor_global_skip or self.nor_zero_start or self.nor_skip_exit_norm
            or self.nor_additive_merges or self.nor_additive_outer
        ):
            raise ValueError("--nor-alignment requires one gated, output-normalized NOR per layer")
        if self.nor_fixed_outer_gate and (
            not self.nested_residual_gate or self.nested_residual_span != 2
            or self.nor_global_skip or self.nor_zero_start or self.nor_equal_init
            or self.nor_additive_merges or self.nor_additive_outer or self.nor_additive_inner
            or self.nor_local_weighted_average or self.nor_depth_weighted_average
            or self.nor_alignment != "none"
        ):
            raise ValueError("--nor-fixed-outer-gate requires standard per-layer NOR gates")
        if self.nor_equal_init and (
            not self.nested_residual_gate or self.nested_residual_span != 2
            or self.nor_global_skip or self.nor_zero_start
            or self.nor_additive_merges or self.nor_additive_outer
        ):
            raise ValueError("--nor-equal-init requires one standard outer gate per layer")
        if self.nor_skip_entry_norm and not self.nested_residual_gate:
            raise ValueError("--nor-skip-entry-norm requires --nested-residual-gate")
        if self.nor_skip_entry_scale and not self.nor_skip_entry_norm:
            raise ValueError("--nor-skip-entry-scale requires --nor-skip-entry-norm")
        if self.nor_zero_start_per_channel and not self.nor_zero_start:
            raise ValueError("--nor-zero-start-per-channel requires --nor-zero-start")
        if self.nor_zero_start and (
            not self.nor_skip_entry_scale or not self.nor_skip_exit_norm
            or self.nor_additive_merges
            or self.pipeline_model_parallel_size != 1
        ):
            raise ValueError("Zero-start NOR requires raw outer inputs/outputs and standard gated merges")
        if self.nor_post_gate_norm and (
            not self.nested_residual_gate or self.nested_residual_span != 2
            or not self.nor_skip_entry_norm or self.nor_skip_exit_norm
            or self.nor_alignment != "none" or self.nor_zero_start or self.nor_global_skip
            or self.nor_additive_merges or self.nor_additive_outer or self.nor_dense_history
        ):
            raise ValueError("--nor-post-gate-norm requires per-layer gated NOR with no entry norm and an enabled exit norm")
        if self.nor_skip_exit_norm and (
            not self.nested_residual_gate or self.nested_residual_span != 2
        ):
            raise ValueError("NOR exit norm ablation requires per-layer nested residual gates")
        if self.nor_skip_attn_norm and (
            not self.nested_residual_gate or self.nested_residual_span != 2
            or self.multi_latent_attention or self.transformer_impl != "transformer_engine"
        ):
            raise ValueError("--nor-skip-attn-norm requires per-layer NOR and TE self-attention without MLA")
        if self.nor_global_skip and (
            not self.nested_residual_gate or self.nor_skip_exit_norm
            or self.nested_residual_span >= 2 * self.num_layers
        ):
            raise ValueError("--nor-global-skip requires local NORs with exit normalization")
        if (self.nested_residual_span >= 4 or self.nor_global_skip or self.nor_depth_weighted_average) and (
            self.pipeline_model_parallel_size != 1 or self.recompute_granularity == "full"
            or self.mtp_num_layers or self.cpu_offloading
        ):
            raise ValueError("Multi-layer NOR needs PP=1 without full recomputation, MTP or CPU offload")
        if self.nested_residual_gate and (
            not self.residual_gate or not self.sandwich_norm or self.is_hybrid_model
        ):
            raise ValueError(
                "Nested residual gates require --residual-gate and --sandwich-norm "
                "on standard Transformer layers."
            )

        # When fp32 residual connections are enabled, pipeline parallel communication must
        # use fp32 to match the dtype of the residual stream between pipeline stages.
        if self.fp32_residual_connection and self.pipeline_dtype is not None:
            if self.pipeline_dtype != torch.float:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"fp32_residual_connection is enabled, overriding pipeline_dtype "
                    f"from {self.pipeline_dtype} to torch.float to match the "
                    f"residual stream dtype between pipeline stages.",
                )
            self.pipeline_dtype = torch.float

        if self.fp16 and self.bf16:
            raise ValueError(
                f"Only one of self.fp16: {self.fp16} and self.bf16 {self.bf16} should be True."
            )

        # Apply BF16 matmul precision setting if needed
        if self.bf16 and self.disable_bf16_reduced_precision_matmul:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        if self.sandwich_norm and self.inference_fuse_tp_communication:
            raise ValueError(
                "sandwich_norm is not compatible with inference_fuse_tp_communication: the "
                "fused TP inference kernel folds the residual add into the attention/MLP output "
                "projection, leaving no point at which to normalize the sublayer output before "
                "the residual add."
            )

        if self.post_attn_norm_zero_init and not self.sandwich_norm:
            raise ValueError(
                "post_attn_norm_zero_init requires sandwich_norm: it zero-inits the gain of the "
                "post-attention sandwich norm (post_self_attn_layernorm), which is an IdentityOp "
                "(no gain) unless sandwich_norm is enabled."
            )

        if self.keel:
            if self.normalization != "RMSNorm":
                raise ValueError(
                    f"keel requires --normalization RMSNorm (the KEEL paper defines all of its "
                    f"normalization layers as RMSNorm with no bias), got {self.normalization}."
                )
            if self.sandwich_norm:
                raise ValueError(
                    "keel and sandwich_norm both control the post-attention/post-mlp norm slots "
                    "and place the norm differently (KEEL normalizes the summed residual output, "
                    "sandwich norm normalizes the sublayer output before the add); enable only one."
                )
            if self.inference_fuse_tp_communication:
                raise ValueError(
                    "keel is not compatible with inference_fuse_tp_communication: the fused TP "
                    "inference kernel folds the residual add into the output projection, leaving "
                    "no point at which to scale the residual and apply the KEEL Post-LN."
                )
            if self.residual_output_scaling:
                raise ValueError(
                    "keel and residual_output_scaling both rescale the residual branch and are "
                    "mutually exclusive: KEEL scales the residual (highway) path by keel_alpha, "
                    "while residual_output_scaling scales the sublayer output by 1/sqrt(2*L). "
                    "Enable only one."
                )

        if self.residual_output_scaling and self.inference_fuse_tp_communication:
            raise ValueError(
                "residual_output_scaling is not compatible with inference_fuse_tp_communication: "
                "the fused TP inference kernel folds the residual add into the output projection, "
                "leaving no point at which to scale the sublayer output."
            )

        if self.num_attention_heads % self.tensor_model_parallel_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size

        if self.kv_channels is None:
            self.kv_channels = self.hidden_size // self.num_attention_heads

        if self.num_query_groups is None:
            self.num_query_groups = self.num_attention_heads

        if (
            self.num_query_groups % self.tensor_model_parallel_size != 0
            and self.tensor_model_parallel_size % self.num_query_groups != 0
        ):
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be a multiple or divisor of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.experimental_attention_variant in ("gated_delta_net", "kda"):
            assert (
                self.linear_attention_freq is not None
            ), f"linear_attention_freq must be set for linear gated_delta_net."

            # Check required parameters
            assert (
                self.linear_conv_kernel_dim is not None
            ), "linear_conv_kernel_dim must be set for gated delta net."
            assert (
                self.linear_key_head_dim is not None
            ), "linear_key_head_dim must be set for gated delta net."
            assert (
                self.linear_value_head_dim is not None
            ), "linear_value_head_dim must be set for gated delta net."
            assert (
                self.linear_num_key_heads is not None
            ), "linear_num_key_heads must be set for gated delta net."
            assert (
                self.linear_num_value_heads is not None
            ), "linear_num_value_heads must be set for gated delta net."
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, (
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.linear_num_key_heads})."
            )

            # Check tensor parallelism compatibility
            assert (
                self.linear_num_key_heads % self.tensor_model_parallel_size == 0
            ), "linear_num_key_heads must be a multiple of tensor_model_parallel_size."
            assert (
                self.linear_num_value_heads % self.tensor_model_parallel_size == 0
            ), "linear_num_value_heads must be a multiple of tensor_model_parallel_size."

            # Check context parallelism compatibility. The a2a scheme
            # (megatron/core/ssm/gated_delta_net.py) shards Q/K/V/gate/beta/alpha
            # along the head dimension across CP ranks, so the per-TP-rank head
            # counts must themselves divide evenly across CP ranks.
            if self.linear_attention_cp_impl == 'kcp':
                assert (
                    self.experimental_attention_variant == 'kda'
                ), "linear_attention_cp_impl='kcp' is only implemented for KDA."
            else:
                assert (
                    self.linear_num_key_heads // self.tensor_model_parallel_size
                ) % self.context_parallel_size == 0, (
                    "linear_num_key_heads // tensor_model_parallel_size "
                    f"({self.linear_num_key_heads // self.tensor_model_parallel_size}) must be a "
                    f"multiple of context_parallel_size ({self.context_parallel_size})."
                )
                assert (
                    self.linear_num_value_heads // self.tensor_model_parallel_size
                ) % self.context_parallel_size == 0, (
                    "linear_num_value_heads // tensor_model_parallel_size "
                    f"({self.linear_num_value_heads // self.tensor_model_parallel_size}) must be "
                    f"a multiple of context_parallel_size ({self.context_parallel_size})."
                )

        if self.fp8:
            # cannot support first last layer bf16 with delayed scaling
            if self.first_last_layers_bf16 and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("Delayed scaling does not support first / last layer in BF16.")

            # max bf16 layers per pipeline stage
            max_bf16_layers_per_pipeline_stage = (
                self.num_layers // self.pipeline_model_parallel_size
            )

            # check start/end bf16 layer counts are valid
            if self.first_last_layers_bf16:
                if (
                    self.num_layers_at_start_in_bf16 < 0
                    or self.num_layers_at_start_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_start_in_bf16 ({self.num_layers_at_start_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )
                if (
                    self.num_layers_at_end_in_bf16 < 0
                    or self.num_layers_at_end_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_end_in_bf16 ({self.num_layers_at_end_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )

            if self.fp8_recipe == Fp8Recipe.custom:
                if not self.fp8_quantizer_factory:
                    raise ValueError(
                        "fp8_quantizer_factory must be provided when fp8_recipe is 'custom'. "
                        "Specify a Python import path (e.g., package.module.quantizer_factory) "
                        "via --fp8-quantizer-factory."
                    )

        if self.fp8_param and not self.fp8:
            raise ValueError("fp8_param must be used together with fp8 mode.")

        # FP4 validation
        if self.fp4_param and not self.fp4:
            raise ValueError("fp4_param must be used together with fp4 mode.")

        if self.fp4 and self.fp8:
            raise ValueError("fp4 and fp8 cannot be used simultaneously. Please choose one.")

        if self.fp4 and self.fp4_recipe == Fp4Recipe.custom:
            if not self.fp4_quantizer_factory:
                raise ValueError(
                    "fp4_quantizer_factory must be provided when fp4_recipe is 'custom'. "
                    "Specify a Python import path (e.g., package.module.quantizer_factory) "
                    "via --fp4-quantizer-factory."
                )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        # PolyNorm GLU (pnglu): the GLU gate becomes a small learnable module, so kernels that
        # hardcode SiLU/GELU (TE's fused bias-activation, FlashInfer/mcore inference kernels)
        # cannot be used. TEGroupedMLP's own fp8/fp4 quantized path is exempt -- its bias_act_func
        # has a dedicated pnglu branch (see the NOTE below on Fp8Padding for the one correctness
        # wrinkle that required a fix).
        if self.pnglu:
            if not self.gated_linear_unit:
                raise ValueError(
                    "pnglu=True requires gated_linear_unit=True (it replaces the GLU gate)."
                )
            if self.bias_activation_fusion:
                raise ValueError(
                    "pnglu=True is incompatible with bias_activation_fusion: the fused SwiGLU/GeGLU "
                    "kernel hardcodes the activation. Disable bias-activation fusion "
                    "(e.g. --no-bias-swiglu-fusion)."
                )
            if self.use_te_activation_func:
                raise ValueError("pnglu=True is incompatible with use_te_activation_func.")
            if (self.fp8 is not None or self.fp4 is not None) and self.moe_use_offloading_experts:
                raise ValueError(
                    "pnglu=True with fp8/fp4 and moe_use_offloading_experts=True is not supported: "
                    "OffloadingExpertsMLP's fp8 compute is controlled by moe_use_inplace_fp8_param, "
                    "not fp8/fp4. Use --moe-use-inplace-fp8-param (without --fp8/--fp4) instead."
                )
            if self.use_fused_weighted_squared_relu:
                raise ValueError("pnglu=True is incompatible with use_fused_weighted_squared_relu.")
            if self.moe_use_offloading_experts:
                assert self.moe_use_inplace_fp8_param, "pnglu=True with offloading experts currently only supports fp8 path"
            if self.transformer_impl == "inference_optimized":
                raise ValueError(
                    "pnglu=True is not supported with transformer_impl='inference_optimized' "
                    "(the FlashInfer / mcore fused MoE kernels hardcode the activation type)."
                )
            # NOTE: TEGroupedMLP's quantized (fp8/fp4) grouped-expert path pads each expert's
            # token block to a GEMM alignment boundary via TE's Fp8Padding, which allocates its
            # output with torch.empty (uninitialized) and never writes the padding rows -- see
            # transformer_engine.pytorch.module.fp8_padding._Fp8Padding.forward. That's harmless
            # for the discarded padded output rows themselves (Fp8Unpadding slices them away
            # before they reach the loss, so their incoming gradient is exactly zero), but
            # PolyNorm's alpha_1/alpha_2 are per-expert parameters whose gradient sums over every
            # row mapped to that expert -- real and padding alike -- via repeat_interleave. A
            # stray NaN/Inf in an uninitialized padding row can poison that whole-expert gradient
            # even though the row's own output is never used (0 * NaN = NaN). TEGroupedMLP.forward
            # zeros the padding rows of both the hidden states and permuted_probs in place right
            # after Fp8Padding (see _zero_fp8_padding_rows) specifically to close this gap for
            # pnglu; the plain SwiGLU/GeGLU path has no equivalent shared-parameter reduction and
            # is left as-is.
            # NOTE: PolyNorm reduces over the (TP/ETP-sharded) ffn feature dimension, but it
            # all-reduces the feature statistics and the alpha gradients across the relevant
            # tensor-parallel group, so it is correct (and consistent) at any TP/ETP degree. No
            # parallelism restriction is needed.

        # These are all recently-added, not-yet-fused learnable activations sharing the same
        # (narrow) compatibility envelope; they are mutually exclusive with each other.
        _new_activation_flags = {
            'xpr': self.xpr,
            'gxpr': self.gxpr,
            'gxpry': self.gxpry,
            'gxprv2': self.gxprv2,
            'xr2': self.xr2,
            'gxr2': self.gxr2,
            'xr2glu': self.xr2glu,
            'xssglu': self.xssglu,
            'pn3glu': self.pn3glu,
            'polynorm': self.polynorm,
        }
        _active_new_activations = [name for name, is_set in _new_activation_flags.items() if is_set]
        if len(_active_new_activations) > 1:
            raise ValueError(
                f"{_active_new_activations} are mutually exclusive; set only one of "
                f"{list(_new_activation_flags)}."
            )
        if _active_new_activations:
            _active_name = _active_new_activations[0]
            _is_gated = _active_name in (
                'gxpr', 'gxpry', 'gxprv2', 'gxr2', 'xr2glu', 'xssglu', 'pn3glu',
            )
            if _is_gated and not self.gated_linear_unit:
                raise ValueError(
                    f"{_active_name}=True requires gated_linear_unit=True (it replaces the GLU "
                    "gate)."
                )
            if self.bias_activation_fusion:
                raise ValueError(
                    f"{_active_name}=True is incompatible with bias_activation_fusion: there is "
                    "no fused kernel for it yet. Disable bias-activation fusion "
                    "(e.g. --no-bias-swiglu-fusion)."
                )
            if self.use_te_activation_func:
                raise ValueError(
                    f"{_active_name}=True is incompatible with use_te_activation_func (no TE "
                    "builder exists for it)."
                )
            if self.moe_use_offloading_experts:
                raise ValueError(
                    f"{_active_name}=True is not wired into the offloading-experts path yet."
                )

        # SSGLU (activation_func == sslu) is wired into the offloading experts' fp8 lane
        # (moe_use_inplace_fp8_param, via ssglu_jit) but not the bf16 lane, which hardcodes
        # SiLU. Guard so selecting SSGLU + bf16 offloading fails loudly instead of silently
        # running SwiGLU. Mirrors the pnglu offloading assert above.
        if self.activation_func == sslu and self.moe_use_offloading_experts:
            assert self.moe_use_inplace_fp8_param, (
                "SSGLU (--ssglu) with offloading experts is only supported on the fp8 path; "
                "enable --moe-use-inplace-fp8-param."
            )

        # ReGLU (gated relu) has no fused kernel and is not wired into the offloading-experts
        # path (which hardcodes SiLU/SwiGLU); guard so it fails loudly instead of silently
        # running SwiGLU. Same treatment as the learnable-activation offloading guard above.
        if self.gated_linear_unit and self.activation_func == F.relu and self.moe_use_offloading_experts:
            raise ValueError(
                "ReGLU (--reglu) is not wired into the offloading-experts path "
                "(moe_use_offloading_experts=True)."
            )

        # RLGLU (gate max(x,0)-0.5*ln(1+|x|)) and SSSGLU (gate softsign(x-1)+0.5) each have their
        # own Triton kernels (rlglu_jit.py / sssglu_jit.py) wired into the offloading experts' fp8
        # lane (moe_use_inplace_fp8_param), exactly like SSGLU; the bf16 lane hardcodes SiLU, so
        # guard against them and fail loudly instead of silently running SwiGLU. LGLU/SiTU have no
        # fused kernel and are not wired into the offloading path at all, so they fail loudly like
        # ReGLU. Lazy import avoids a transformer_config <- activations <- module cycle.
        if self.gated_linear_unit and self.moe_use_offloading_experts:
            from megatron.core.activations import rlglu_act as _rlglu_act
            from megatron.core.activations import sssglu_act as _sssglu_act
            from megatron.core.activations import lglu_act as _lglu_act
            from megatron.core.activations import situ_act as _situ_act
            if self.activation_func == _rlglu_act:
                assert self.moe_use_inplace_fp8_param, (
                    "RLGLU (--rlglu) with offloading experts is only supported on the fp8 path; "
                    "enable --moe-use-inplace-fp8-param."
                )
            if self.activation_func == _sssglu_act:
                assert self.moe_use_inplace_fp8_param, (
                    "SSSGLU (--sssglu) with offloading experts is only supported on the fp8 path; "
                    "enable --moe-use-inplace-fp8-param."
                )
            if self.activation_func in (_lglu_act, _situ_act):
                raise ValueError(
                    "LGLU (--lglu) / SiTU (--situ) are not wired into the offloading-experts path "
                    "(moe_use_offloading_experts=True)."
                )

        if self.expert_model_parallel_size > 1 and self.num_moe_experts is None:
            raise ValueError("num_moe_experts must be non None to use expert-parallel.")

        if self.transformer_impl == "inference_optimized" and self.num_moe_experts is not None:
            if self.expert_tensor_parallel_size > 1:
                raise ValueError(
                    "Inference-optimized MoE layers does not support expert tensor parallelism."
                )
            if self.moe_expert_capacity_factor is not None:
                raise ValueError("Inference-optimized MoE layers only support dropless MoE ")
            if self.moe_router_padding_for_quantization:
                raise ValueError(
                    "Inference-optimized MoE layers do not support padded "
                    "routing map for quantization."
                )
            if self.moe_router_dtype != "fp32":
                raise ValueError(
                    "--transformer-impl='inference_optimized' requires --moe-router-dtype=fp32 "
                    "to avoid costly dtype conversions during decode."
                )

            if self.gated_linear_unit and self.cuda_graph_impl == "local":
                raise ValueError(
                    "--transformer-impl='inference_optimized' does not yet support CUDA graphs "
                    "with gated linear units (SwiGLU/GeGLU) due to differences in weight "
                    "layouts between the FlashInfer kernel and mcore. Either disable CUDA "
                    "graphs (--cuda-graph-impl=none) or use a non-gated activation "
                    "(e.g. squared_relu)."
                )

            if self.fp8 == "mxfp8":
                if not self.fp8_param:
                    raise ValueError(
                        "fp8_param must be enabled when using "
                        "--transformer-impl='inference_optimized' with --fp8-recipe='mxfp8'. "
                        "Please set --fp8-param-gather."
                    )

            assert self.inference_grouped_gemm_backend in ('auto', 'torch', 'te'), (
                f"inference_grouped_gemm_backend must be 'auto', 'torch', or 'te', "
                f"got '{self.inference_grouped_gemm_backend}'"
            )

            if self.cuda_graph_impl == "local":
                if self.inference_grouped_gemm_backend == "te":
                    raise ValueError(
                        "TE GroupedGEMM is not supported with CUDA graphs. Please set "
                        "inference_grouped_gemm_backend to 'auto' or 'torch', or disable "
                        "CUDA graphs (--cuda-graph-impl=none)."
                    )

        if self.num_moe_experts is not None and self.num_moe_experts <= 0:
            raise ValueError("num_moe_experts must be non-negative.")

        if 'none' in self.moe_router_violation_metrics:
            if len(self.moe_router_violation_metrics) > 1:
                raise ValueError(
                    "'none' cannot be combined with other moe_router_violation_metrics scopes; "
                    f"got {self.moe_router_violation_metrics}"
                )
            self.moe_router_violation_metrics = []

        valid_violation_metrics = {'mbs', 'seq', 'ep'}
        invalid_violation_metrics = set(self.moe_router_violation_metrics) - valid_violation_metrics
        if invalid_violation_metrics:
            raise ValueError(
                "moe_router_violation_metrics entries must be 'mbs', 'seq', 'ep', or 'none'; "
                f"got {sorted(invalid_violation_metrics)}"
            )

        invalid_inference_violation_metrics = set(
            self.moe_router_inference_violation_metrics
        ) - {'mbs', 'seq'}
        if invalid_inference_violation_metrics:
            raise ValueError(
                "moe_router_inference_violation_metrics entries must be 'mbs' or 'seq'; "
                f"got {sorted(invalid_inference_violation_metrics)}"
            )

        if self.num_moe_experts is not None and self.moe_ffn_hidden_size is None:
            self.moe_ffn_hidden_size = self.ffn_hidden_size
            warnings.warn("moe_ffn_hidden_size is not set, using ffn_hidden_size instead.")

        if self.num_moe_experts is None:
            assert (
                self.moe_ffn_hidden_size is None
            ), "moe_ffn_hidden_size must be None when num_experts is not set."

        if self.moe_enable_deepep:
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError("DeepEP backend is only supported with flex token dispatcher.")
            if self.moe_flex_dispatcher_backend == "hybridep":
                raise ValueError("Only one backend is supported for flex token dispatcher.")
            self.moe_flex_dispatcher_backend = "deepep"
            warnings.warn(
                "moe_enable_deepep is deprecated."
                "Please use --moe-flex-dispatcher-backend=deepep instead."
            )

        if self.moe_token_dispatcher_type == "flex":
            if self.moe_pad_expert_input_to_capacity and (
                self.moe_enable_deepep or self.moe_flex_dispatcher_backend == "deepep"
            ):
                raise ValueError(
                    "Flex token dispatcher with deepep backend does not support "
                    "moe_pad_expert_input_to_capacity"
                )

        if self.moe_use_fp8_dispatch:
            # FP8 dispatch is implemented only via the asymmetric-FP8 ScheduleNodes
            # (FP8 forward wire / BF16 backward wire), which require EP comm overlap.
            # The symmetric inline fp8_cast/fp8_decast path has been removed.
            if not self.overlap_moe_expert_parallel_comm:
                raise ValueError(
                    "moe_use_fp8_dispatch requires overlap_moe_expert_parallel_comm=True."
                )
            if (
                self.moe_token_dispatcher_type == "flex"
                and self.moe_flex_dispatcher_backend == "hybridep"
            ):
                raise ValueError("moe_use_fp8_dispatch does not support the HybridEP backend.")

        if self.moe_shared_expert_intermediate_size is not None:
            if self.moe_shared_expert_intermediate_size <= 0:
                raise ValueError(
                    f"moe_shared_expert_intermediate_size must be "
                    f"num_shared_experts * ffn_size_of_each_shared_expert, "
                    f"but got {self.moe_shared_expert_intermediate_size}"
                )
            if self.moe_shared_expert_overlap and self.moe_token_dispatcher_type not in [
                "alltoall"
            ]:
                raise ValueError(
                    f"moe_shared_expert_overlap only works with alltoall token dispatcher."
                )

        if isinstance(self.moe_router_load_balancing_type, list):
            assert isinstance(self.moe_aux_loss_coeff, list) and len(
                self.moe_aux_loss_coeff
            ) == len(self.moe_router_load_balancing_type), (
                "moe_aux_loss_coeff must be a list of the same length as "
                "moe_router_load_balancing_type"
            )
            if "quantile_balancing" in self.moe_router_load_balancing_type:
                if any(
                    load_balancing_type not in ["quantile_balancing", "seq_aux_loss"]
                    for load_balancing_type in self.moe_router_load_balancing_type
                ):
                    raise ValueError(
                        "quantile_balancing can only be combined with seq_aux_loss"
                    )

        if "quantile_balancing" in self.moe_router_load_balancing_type:
            valid_qb_methods = {
                'average', 'legacy_average', 'histogram', 'marin_histogram', 'marin_exact'
            }
            if self.moe_router_quantile_balancing_method not in valid_qb_methods:
                raise ValueError(
                    "moe_router_quantile_balancing_method must be 'average', "
                    "'legacy_average', 'histogram', 'marin_histogram', or 'marin_exact'"
                )
            if self.moe_router_quantile_balancing_marin_exact_store not in ('cpu', 'cuda'):
                raise ValueError(
                    "moe_router_quantile_balancing_marin_exact_store must be 'cpu' or 'cuda'"
                )
            if (
                self.moe_router_quantile_balancing_method == 'marin_exact'
                and self.cuda_graph_impl != 'none'
            ):
                raise ValueError(
                    "marin_exact retains per-microbatch margins in a buffer with a Python-side "
                    "write cursor and cannot be CUDA-graph captured; set cuda_graph_impl to 'none'"
                )
            if self.moe_router_quantile_balancing_num_bins <= 0:
                raise ValueError("moe_router_quantile_balancing_num_bins must be positive")
            if self.moe_router_quantile_balancing_marin_num_bins <= 0:
                raise ValueError("moe_router_quantile_balancing_marin_num_bins must be positive")
            if (
                self.num_moe_experts is not None
                and self.moe_router_topk >= self.num_moe_experts
            ):
                raise ValueError(
                    "quantile_balancing requires moe_router_topk < num_moe_experts"
                )

            if self.moe_router_enable_expert_bias:
                raise ValueError(
                    "quantile_balancing does not support moe_router_enable_expert_bias"
                )

        if self.moe_expert_capacity_factor is not None:
            if self.moe_expert_capacity_factor < 0:
                self.moe_expert_capacity_factor = None
            if isinstance(self.moe_router_load_balancing_type, list):
                for load_balancing_type in self.moe_router_load_balancing_type:
                    if load_balancing_type not in [
                        "aux_loss",
                        "seq_aux_loss",
                        "global_aux_loss",
                        "quantile_balancing",
                        "none",
                    ]:
                        raise ValueError(
                            "moe_expert_capacity_factor only works with aux_loss, seq_aux_loss, "
                            "global_aux_loss, quantile_balancing or none load balancing"
                        )
            elif self.moe_router_load_balancing_type not in [
                "aux_loss",
                "seq_aux_loss",
                "global_aux_loss",
                "quantile_balancing",
                "none",
            ]:
                raise ValueError(
                    "moe_expert_capacity_factor only works with aux_loss, seq_aux_loss, "
                    "global_aux_loss, quantile_balancing or none load balancing"
                )

        if self.moe_pad_expert_input_to_capacity:
            if self.moe_expert_capacity_factor is None:
                raise ValueError(
                    "moe_expert_capacity_factor must be set to use moe_pad_expert_input_to_capacity"
                )

        if self.cpu_offloading and (
            self.cpu_offloading_num_layers < 0 or self.cpu_offloading_num_layers >= self.num_layers
        ):
            raise ValueError(
                f"CPU offloading can be done only for layers less than {self.num_layers}"
            )

        if self.cpu_offloading and self.pipeline_model_parallel_size > 1:
            raise ValueError(
                "Currently there is no support for Pipeline parallelism with CPU offloading"
            )

        if self.cpu_offloading and self.recompute_granularity is not None:
            raise ValueError(
                "CPU offloading does not work when activation recomputation is enabled"
            )

        if self.recompute_granularity is not None:
            if self.recompute_granularity not in ["full", "selective"]:
                raise ValueError(
                    f'When using recompute_granuarlity: {self.recompute_granularity} must be "full"'
                    'or "selective".'
                )

            if self.recompute_method is not None:
                if self.recompute_method not in ["block", "uniform"]:
                    raise ValueError(
                        f'recompute_method: {self.recompute_method} must be "block" or "uniform".'
                    )
            elif self.recompute_granularity != "selective":
                raise ValueError(
                    f"Using recompute_granularity: {self.recompute_granularity} so "
                    'recompute_method must be "block" or "uniform"'
                )

            if self.recompute_granularity != "selective" and self.recompute_num_layers is None:
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be between "
                    "1 and num_layers_per_pipeline_rank: "
                    f"{self.num_layers // self.pipeline_model_parallel_size}"
                )
            elif (
                self.recompute_granularity == "selective" and self.recompute_num_layers is not None
            ):
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be None."
                )

            if self.distribute_saved_activations and self.sequence_parallel:
                raise ValueError(
                    f"distribute_saved_activations: {self.distribute_saved_activations} must be "
                    f"false when sequence parallel is enabled: {self.sequence_parallel}"
                )

        if self.recompute_modules is None:
            self.recompute_modules = ["core_attn"]

        if self.recompute_granularity == "selective":
            if len(self.recompute_modules) > 0:
                allowed_modules = {
                    "core_attn",
                    "moe_act",
                    "layernorm",
                    # Linear-attention (KDA/GDN) core: conv1d -> chunk kernel ->
                    # gated norm. The FLA chunk kernels hold q/k/v, the fp32
                    # decay and beta for their own backward, so this region is
                    # the only place those can be freed. See
                    # KimiDeltaAttention._kda_core.
                    "linear_attn",
                    "mla_up_proj",
                    "qkv",
                    # "qkv" without the in_proj GEMM; KDA only, excludes "qkv".
                    "qkv_fine",
                    "mlp",
                    "moe",
                    "shared_experts",
                }
                invalid_modules = set(self.recompute_modules) - allowed_modules
                assert not invalid_modules, (
                    f"Invalid choices for recompute_modules: {invalid_modules}. "
                    f"Allowed modules are: {allowed_modules}"
                )

            if "moe_act" in self.recompute_modules and not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_act in recompute_modules is only supported with moe_grouped_gemm."
                )

            if "mla_up_proj" in self.recompute_modules and not self.multi_latent_attention:
                raise ValueError(
                    "mla_up_proj in recompute_modules is only supported with "
                    "multi_latent_attention."
                )

            if "qkv_fine" in self.recompute_modules:
                if "qkv" in self.recompute_modules:
                    raise ValueError(
                        "qkv and qkv_fine in recompute_modules are mutually exclusive: "
                        "qkv_fine is the same region as qkv with the in_proj GEMM left "
                        "outside the checkpoint, so enabling both would nest two "
                        "checkpoints over the same operations. Pick one -- qkv frees "
                        "more, qkv_fine costs much less."
                    )
                if self.experimental_attention_variant != "kda":
                    raise ValueError(
                        "qkv_fine in recompute_modules is only implemented for "
                        "experimental_attention_variant='kda'; use qkv instead."
                    )

            if "qkv" in self.recompute_modules:
                if self.multi_latent_attention:
                    raise ValueError(
                        "qkv in recompute_modules is not supported with multi_latent_attention; "
                        "use mla_up_proj instead."
                    )
                if self.fine_grained_activation_offloading and self.offload_modules is not None:
                    conflicts = {"qkv_linear", "core_attn"} & set(self.offload_modules)
                    if conflicts:
                        raise ValueError(
                            f"qkv in recompute_modules conflicts with offload_modules "
                            f"{sorted(conflicts)}: the qkv recompute region already discards "
                            "those activations, so offloading them is redundant and the "
                            "offload interface is bypassed on the recompute path."
                        )

            if "core_attn" in self.recompute_modules:
                warnings.warn(
                    "If you are using transformer_engine as the transformer implementation, "
                    "the core_attn is from transformer_engine and may be the fused version. "
                    "For fused attention, you have no need to set 'core_attn' to recompute. "
                    "Please check that the core_attn recompute is really needed."
                )

            if "shared_experts" in self.recompute_modules:
                if (
                    self.moe_shared_expert_intermediate_size is not None
                    and self.moe_shared_expert_overlap
                ):
                    raise ValueError(
                        "shared_experts recompute cannot work with --moe-shared-expert-overlap."
                    )

            if self.fp8:
                if "moe_act" in self.recompute_modules or "layernorm" in self.recompute_modules:
                    if self.fp8_recipe == 'delayed':
                        raise ValueError(
                            "Delayed scaling does not support moe_act and layernorm recompute "
                            "for fp8."
                        )
                    if not is_te_min_version("2.6.0dev0"):
                        raise ValueError(
                            "moe_act and layernorm recompute for fp8 needs "
                            "transformer-engine>=2.6.0dev0, "
                            f"but your version is {get_te_version()}."
                        )

        if self.moe_offload_activations:
            invalid = set(self.moe_offload_activations) - set(MOE_OFFLOAD_ACTIVATION_CHOICES)
            if invalid:
                raise ValueError(
                    f"Invalid choices for moe_offload_activations: {sorted(invalid)}. "
                    f"Valid entries: {list(MOE_OFFLOAD_ACTIVATION_CHOICES)}."
                )
            if not (self.moe_use_offloading_experts and self.moe_use_inplace_fp8_param):
                raise ValueError(
                    "moe_offload_activations requires moe_use_offloading_experts and "
                    "moe_use_inplace_fp8_param (the inplace-FP8 offloading-experts path)."
                )
            if self.moe_layer_recompute or (
                self.recompute_granularity == "selective"
                and self.recompute_modules is not None
                and "moe_layer" in self.recompute_modules
            ):
                raise ValueError(
                    "moe_offload_activations is incompatible with full-layer MoE recompute "
                    "(moe_layer_recompute / recompute_modules=['moe_layer']): the input activation "
                    "is recomputed in backward rather than held across the pipeline gap."
                )
            if (
                MOE_OFFLOAD_FC1_OUTPUT in self.moe_offload_activations
                and MOE_OFFLOAD_INPUT not in self.moe_offload_activations
            ):
                raise ValueError(
                    f"moe_offload_activations={self.moe_offload_activations!r}: "
                    f"'{MOE_OFFLOAD_FC1_OUTPUT}' requires '{MOE_OFFLOAD_INPUT}' -- the fc1 reload "
                    "rides the same MoEOffloadHandle / MoEReloadTrigger as fp8_x."
                )

        if self.moe_offloading_mode not in ("fine-grained", "coarse-grained"):
            raise ValueError(
                "moe_offloading_mode must be either 'fine-grained' or 'coarse-grained', "
                f"got {self.moe_offloading_mode!r}."
            )
        if self.moe_use_offloading_experts and self.moe_offloading_mode == "coarse-grained":
            if not self.moe_use_inplace_fp8_param:
                raise ValueError(
                    "coarse-grained expert weight offload requires moe_use_inplace_fp8_param."
                )
            if self.moe_offloading_experts_debug_mode:
                raise ValueError(
                    "coarse-grained expert weight offload is incompatible with "
                    "moe_offloading_experts_debug_mode, which keeps weights GPU-resident."
                )

        if self.moe_layer_recompute:
            warnings.warn(
                "--moe-layer-recompute is deprecated. "
                "Use --recompute-granularity selective --recompute-modules moe_layer instead."
            )
            if self.recompute_granularity == "full":
                raise ValueError(
                    "Do not set --moe-layer-recompute with full recompute granularity. "
                )
            self.recompute_granularity = "selective"
            if "moe" not in self.recompute_modules:
                self.recompute_modules.append("moe")

        if self.fine_grained_activation_offloading:
            assert (
                not self.cpu_offloading
            ), "fine_grained_activation_offloading cannot be enabled with cpu_offloading."
            assert self.offload_modules is not None and len(self.offload_modules) > 0
            allowed_modules = {
                "core_attn",
                "attn_proj",
                "expert_fc1",
                "moe_act",
                "attn_norm",
                "mlp_norm",
                "qkv_linear",
            }
            invalid_modules = set(self.offload_modules) - allowed_modules
            assert not invalid_modules, (
                f'Invalid choices for offload_modules: {invalid_modules}. '
                f'Allowed modules are: {allowed_modules}'
            )
            if "attn_proj" in self.offload_modules and "core_attn" not in self.offload_modules:
                raise ValueError(
                    "attn_proj cannot be set to offload_modules alone without core_attn "
                    "because the input of attn_proj is the output of core_attn, "
                    "which is needed in core_attn.backward()."
                )

        if (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ) and (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            raise ValueError(
                "num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage cannot be"
                "set at the same time with account_for_embedding_in_pipeline_split"
                "and account_for_loss_in_pipeline_split"
            )

        # PP layout
        if self.pipeline_model_parallel_layout is not None:
            # If pipeline layout is set, we will check the conflicts
            # with other pipeline layout arguments.
            any_conflict = (
                self.num_layers_in_first_pipeline_stage is not None
                or self.num_layers_in_last_pipeline_stage is not None
                or self.account_for_embedding_in_pipeline_split
                or self.account_for_loss_in_pipeline_split
            )
            if any_conflict:
                raise ValueError(
                    "pipeline_model_parallel_layout cannot be set"
                    " with other pipeline layout arguments."
                    f" {self.num_layers_in_first_pipeline_stage=},"
                    f" {self.num_layers_in_last_pipeline_stage=},"
                    f" {self.account_for_embedding_in_pipeline_split=},"
                    f" {self.account_for_loss_in_pipeline_split=}."
                )

            # Transfer pipeline_model_parallel_layout from str or list to
            # PipelineParallelLayerLayout
            if isinstance(self.pipeline_model_parallel_layout, str):
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout.from_str(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )
            elif isinstance(self.pipeline_model_parallel_layout, list):
                # Since list is not hashable, the initialization will not be cached.
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )

            # Check whether the input VPP size conflicts with the PP layout
            detected_vpp_size = (
                self.pipeline_model_parallel_layout.virtual_pipeline_model_parallel_size
            )
            if self.virtual_pipeline_model_parallel_size is not None:
                assert self.virtual_pipeline_model_parallel_size == detected_vpp_size, (
                    f"virtual_pipeline_model_parallel_size conflicts with"
                    f" pipeline_model_parallel_layout,"
                    f" ({self.virtual_pipeline_model_parallel_size=}, "
                    f" {detected_vpp_size=})"
                )
            elif detected_vpp_size > 1:
                self.virtual_pipeline_model_parallel_size = detected_vpp_size

            # Check whether the layout is valid.
            self.mtp_standalone = self.pipeline_model_parallel_layout.validate_layer_layout(
                num_layers=self.num_layers, mtp_num_layers=self.mtp_num_layers
            )

        # Uneven PP
        elif (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ):
            pipeline_parallel_size = self.pipeline_model_parallel_size
            num_layers = self.num_layers

            if self.num_layers_in_first_pipeline_stage is not None:
                if self.num_layers_in_first_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_first_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_first_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at first stage: "
                            f"{self.num_layers_in_first_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_first_pipeline_stage
                pipeline_parallel_size -= 1

            if self.num_layers_in_last_pipeline_stage is not None:
                if self.num_layers_in_last_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_last_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_last_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at last stage: "
                            f"{self.num_layers_in_last_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_last_pipeline_stage
                pipeline_parallel_size -= 1

            # Ensure you either have middle pp stages and layers or none of them.
            if bool(num_layers) != bool(pipeline_parallel_size):
                raise ValueError(
                    f"Mismatch: {num_layers} middle layers remaining but {pipeline_parallel_size} "
                    f"middle PP stages available."
                )

            # Here pipeline_parallel_size is the number of middle PP stages. If there are middle
            # PP stages, check number of layers at middle stage is divisible by middle PP size.
            if pipeline_parallel_size and not num_layers % pipeline_parallel_size == 0:
                raise ValueError(
                    f"number of layers at middle stage: {num_layers} must be divisible by"
                    f"the middle pipeline model parallel size {pipeline_parallel_size}"
                )

            # If there are middle PP stages, check number of layers
            # on each middle PP rank is divisible by VPP size.
            if pipeline_parallel_size and self.virtual_pipeline_model_parallel_size is not None:
                num_layers_per_middle_pipeline_rank = num_layers // pipeline_parallel_size
                if (
                    not num_layers_per_middle_pipeline_rank
                    % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each middle pipeline rank:"
                        f"{num_layers_per_middle_pipeline_rank} must be divisible by virtual"
                        f"pipeline parallel degree {self.virtual_pipeline_model_parallel_size}"
                    )

        elif (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            if self.virtual_pipeline_model_parallel_size is None:
                num_layers = self.num_layers

                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"number of middle layers: {num_layers} must be divisible by "
                        f"middle pipeline_model_parallel_size {self.pipeline_model_parallel_size}"
                    )
            else:
                num_layers = self.num_layers
                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"num_layers: {num_layers} after enable"
                        f"account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split must be divisible"
                        f"by pipeline_model_parallel_size "
                        f"{self.pipeline_model_parallel_size}"
                    )

                num_layers_per_pipeline_rank = num_layers // self.pipeline_model_parallel_size
                if (
                    not num_layers_per_pipeline_rank % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each pipeline rank: {num_layers_per_pipeline_rank}"
                        f"(after enable account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split) must be divisible by"
                        f"virtual_pipeline_model_parallel_size"
                        f"{self.virtual_pipeline_model_parallel_size}"
                    )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.bias_activation_fusion:
            # Lazy import: activations imports (transformer) module which imports transformer_config,
            # so a top-level import here would create a cycle. Mirrors the rlglu offloading guard.
            from megatron.core.activations import rlglu_act as _rlglu_act
            from megatron.core.activations import sssglu_act as _sssglu_act

            if self.activation_func not in [F.gelu, F.silu, quick_gelu, sslu, _rlglu_act, _sssglu_act]:
                raise ValueError(
                    "When bias_activation_fusion is True, activation function should be either "
                    "gelu, swiglu, quick_geglu, ssglu, rlglu, or sssglu"
                )
            if (
                self.activation_func == F.gelu
                and not self.gated_linear_unit
                and not self.add_bias_linear
            ):
                raise ValueError(
                    "When bias_activation_fusion is True, gated_linear_unit is False "
                    "and activation function is gelu, add_bias_linear must also be True."
                )
            if self.activation_func == quick_gelu and not self.gated_linear_unit:
                raise ValueError(
                    "When bias_activation_fusion is True and activation function is quick_gelu, "
                    "gated_linear_unit must be True."
                )
            if self.glu_linear_offset != 0.0 and self.activation_func != quick_gelu:
                raise ValueError(
                    "When bias_activation_fusion is True and glu_linear_offset is non-zero, "
                    "activation function must be quick_gelu."
                )

            if self.use_te_activation_func:
                raise ValueError(
                    "bias_activation_fusion and use_te_activation_func cannot be both true. "
                    "If you use bias in MLP FC1, we recommend setting bias_activation_fusion "
                    "to True and use_te_activation_func to False."
                )

        if self.fused_residual_rmsnorm:
            if self.normalization != "RMSNorm":
                raise ValueError(
                    "fused_residual_rmsnorm is only supported when normalization is RMSNorm."
                )

        if self.use_te_activation_func:
            if self.activation_func not in (F.gelu, F.silu, F.relu):
                raise ValueError(
                    "TransformerEngine only support gelu, geglu, silu, swiglu, relu, reglu. "
                    "If you don't want to use TransformerEngine activation function, set "
                    "use_te_activation_func to False"
                )

        if self.activation_func_fp8_input_store:
            from megatron.core.activations import rlglu_act as _rlglu_act
            from megatron.core.activations import sssglu_act as _sssglu_act

            if (
                self.activation_func not in (F.silu, sslu, _rlglu_act, _sssglu_act)
                or not self.gated_linear_unit
            ):
                raise ValueError(
                    "Storing activation input in FP8 is supported only for SwiGLU, SSGLU, "
                    "RLGLU and SSSGLU."
                )

        if self.apply_rope_fusion:
            if self.multi_latent_attention:
                warnings.warn(
                    "apply_rope_fusion for multi-latent attention only supports training. "
                    "It is experimental and may change in future versions."
                )
            else:
                if self.rotary_interleaved:
                    if not is_te_min_version("2.3.0"):
                        raise ValueError(
                            "rotary_interleaved does not work with apply_rope_fusion for "
                            "TE < 2.3.0. Please install TE >= 2.3.0"
                        )

                from megatron.core.models.common.embeddings.rope_utils import (
                    fused_apply_rotary_pos_emb,
                    fused_apply_rotary_pos_emb_thd,
                )

                if fused_apply_rotary_pos_emb is None and fused_apply_rotary_pos_emb_thd is None:
                    raise ValueError(
                        "apply_rope_fusion is not available. Please install TE >= 1.4."
                    )

        if self.fused_single_qkv_rope:
            if self.attention_output_gate:
                raise ValueError("fused_single_qkv_rope does not support gated attention for now.")

        if self.multi_latent_attention and self.rotary_interleaved:
            raise ValueError("rotary_interleaved does not work with multi_latent_attention.")

        # MuP (Maximal Update Parameterization) configuration
        if self.use_mup:
            # Default base_hidden_size to hidden_size (base model case, width_mult=1.0)
            if self.mup_base_hidden_size is None:
                self.mup_base_hidden_size = self.hidden_size
            assert self.mup_base_hidden_size > 0, "--mup-base-hidden-size must be positive."
            # Compute width multiplier
            self.mup_width_mult = self.hidden_size / self.mup_base_hidden_size

            # MuP attention scaling: 1/d_head instead of 1/sqrt(d_head).
            if self.softmax_scale is None:
                base_head_scale = (
                    1.0 if self.mup_base_head_dim is None else self.mup_base_head_dim**0.5
                )
                self.softmax_scale = base_head_scale / (self.kv_channels**self.mup_attn_scale_power)

            # MuP output scaling: scale logits by 1/width_mult to keep outputs O(1).
            # Only auto-set if user hasn't explicitly configured it.
            if self.mup_output_mult == 1.0 and self.mup_width_mult != 1.0:
                self.mup_output_mult = 1.0 / self.mup_width_mult

            overridden_init_methods = []
            if self.init_method is not None:
                overridden_init_methods.append("init_method")
            if self.output_layer_init_method is not None:
                overridden_init_methods.append("output_layer_init_method")
            if overridden_init_methods:
                overridden_init_methods_text = " and ".join(overridden_init_methods)
                verb = "is" if len(overridden_init_methods) == 1 else "are"
                warnings.warn(
                    "use_mup is enabled, but custom "
                    + overridden_init_methods_text
                    + f" {verb} set. This may break MuP initialization assumptions.",
                    UserWarning,
                )

        # Set the embedding init method.
        # NOTE: This block must run AFTER the MuP block above but BEFORE the init_method
        # block below. When MuP is enabled and init_method is None (the common case),
        # embedding_init_method is set here using the unscaled init_method_std, while
        # init_method (set below) gets MuP width-scaling. This ordering ensures embeddings
        # use the base (unscaled) initialization as required by MuP.
        if self.embedding_init_method_std is None:
            # By default, use the same init std as you use for every other non-output layer.
            self.embedding_init_method_std = self.init_method_std

        if self.embedding_init_method is None:
            if self.init_method is None or (self.embedding_init_method_std != self.init_method_std):
                # In this case, we set both the init method and the embedding init method to
                #  whatever std value requested (or defaulted) for the embedding_init_layer
                self.embedding_init_method = init_method_normal(self.embedding_init_method_std)
            else:
                # Replicate the current behavior where if you are not changing the std of the
                #  embedding init differently and the init method is set, we fallback to the
                #  init method for this layer. Since we are here after an OR we know that
                #  init_method is not None
                self.embedding_init_method = self.init_method

        if self.init_method is None:
            if self.use_mup:
                # MuP: scale std by 1/sqrt(width_mult).
                self.init_method = init_method_normal(
                    self.init_method_std / math.sqrt(self.mup_width_mult)
                )
            else:
                self.init_method = init_method_normal(self.init_method_std)

        if self.output_layer_init_method is None:
            if self.residual_output_scaling:
                # The fixed residual multiplier alpha = 1/sqrt(2*num_layers) already applies the
                # depth scaling to every sublayer output (in fwd and bwd, for all of training), so
                # the classic 1/sqrt(2*num_layers) *init* scaling of the output projections would
                # double-count. Use the unscaled init (which still carries any MuP width scaling
                # via self.init_method) and let the forward multiplier provide the depth scaling.
                self.output_layer_init_method = self.init_method
            elif self.use_mup:
                # MuP: depth and width scaling for output layers.
                self.output_layer_init_method = mup_scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    self.mup_width_mult,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )
            else:
                self.output_layer_init_method = scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )

        if self.num_moe_experts is not None and self.add_bias_linear:
            assert (
                self.expert_tensor_parallel_size == 1
            ), "Bias in Moe is only supported when ETP==1"

        if self.moe_router_enable_expert_bias and self.moe_router_score_function != "sigmoid":
            raise ValueError(
                "Expert bias for aux-loss-free routing only supports sigmoid score function."
                "Please set --moe-router-score-function sigmoid for sigmoid score function."
            )

        if self.num_moe_experts and self.fp8:
            # TE version below 1.7.0 will raise Error when handle zeros tokens for expert
            if not is_te_min_version("1.7.0.dev0"):
                raise ValueError(
                    "Only transformer-engine>=1.7.0 supports MoE FP8 training, "
                    f"but your version is {get_te_version()}."
                )

            if self.moe_grouped_gemm and not is_te_min_version("1.11.0"):
                raise ValueError(
                    "Only transformer-engine>=1.11.0 supports FP8 grouped gemm, "
                    f"but your version is {get_te_version()}."
                )

        if self.moe_router_padding_for_fp8:
            # enable moe_router_padding_for_quantization
            warnings.warn(
                "--moe-router-padding-for-fp8 is going to be deprecated. "
                "Use --moe-router-padding-for-quantization instead."
            )
            self.moe_router_padding_for_quantization = True

        if self.moe_router_padding_for_quantization:
            if self.fp8 is None and self.fp4 is None:
                raise ValueError(
                    "fp8/fp4 must be specified when moe_router_padding_for_quantization is True."
                )

            if self.moe_token_dispatcher_type in ["allgather", "alltoall_seq"]:
                raise ValueError(
                    "allgather and alltoall_seq dispatcher does not support "
                    "moe_router_padding_for_quantization."
                )

        if (
            self.moe_router_topk == 1
            and self.moe_router_score_function == "softmax"
            and not self.moe_router_pre_softmax
            and self.moe_router_load_balancing_type != "sinkhorn"
        ):
            # Requires applying softmax before selecting the top-k when k is 1,
            # since softmax on a [num_tokens, 1] would yield a zero gradient.
            raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")

        if self.moe_router_group_topk:
            if self.moe_router_topk_limited_devices:
                raise ValueError(
                    "moe_router_topk_limited_devices is deprecated and replaced by "
                    "moe_router_group_topk and moe_router_num_groups."
                )
            if not self.moe_router_num_groups:
                raise ValueError(
                    "When using group limited routing, moe_router_num_groups must be specified."
                )
            else:
                assert self.num_moe_experts % self.moe_router_num_groups == 0, (
                    f"num_moe_experts ({self.num_moe_experts}) should be divisible by "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
                assert self.moe_router_group_topk <= self.moe_router_num_groups, (
                    f"moe_router_group_topk ({self.moe_router_group_topk}) should be smaller than "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
        elif self.moe_router_topk_limited_devices:
            warnings.warn(
                "moe_router_topk_limited_devices is deprecated. Use moe_router_group_topk and "
                "moe_router_num_groups instead."
            )
            self.moe_router_group_topk = self.moe_router_topk_limited_devices
            self.moe_router_num_groups = self.expert_model_parallel_size

        if self.enable_cuda_graph or self.external_cuda_graph:
            assert (
                self.cuda_graph_impl == "none"
            ), "Do not use enable_cuda_graph or external_cuda_graph with cuda_graph_impl."
            assert (
                not self.enable_cuda_graph or not self.external_cuda_graph
            ), "enable_cuda_graph and external_cuda_graph cannot be enabled at the same time."

            if self.enable_cuda_graph:
                warnings.warn('enable_cuda_graph is deprecated, use cuda_graph_impl=local instead.')
                self.cuda_graph_impl = "local"
            if self.external_cuda_graph:
                warnings.warn(
                    'external_cuda_graph is deprecated, '
                    'use cuda_graph_impl=transformer_engine instead.'
                )
                self.cuda_graph_impl = "transformer_engine"

        if self.cuda_graph_scope is None:
            self.cuda_graph_scope = []
        elif not isinstance(self.cuda_graph_scope, list):
            if isinstance(self.cuda_graph_scope, CudaGraphScope):
                self.cuda_graph_scope = [self.cuda_graph_scope]
            else:
                assert isinstance(self.cuda_graph_scope, str), (
                    "cuda_graph_scope must be a string that can be converted to a list of "
                    f"CudaGraphScope, got {self.cuda_graph_scope}."
                )
                self.cuda_graph_scope = self.cuda_graph_scope.split(',')
        if all(isinstance(scope, str) for scope in self.cuda_graph_scope):
            # Backward compatibility for "full" scope. Now we use an empty list instead.
            if "full" in self.cuda_graph_scope:
                assert self.cuda_graph_scope == [
                    "full"
                ], "full scope cannot be used with other scopes."
                warnings.warn(
                    "full scope is deprecated. "
                    "Use empty cuda_graph_scope to capture the whole layer."
                )
                self.cuda_graph_scope = []
            else:
                self.cuda_graph_scope = [CudaGraphScope[scope] for scope in self.cuda_graph_scope]
        assert all(
            isinstance(scope, CudaGraphScope) for scope in self.cuda_graph_scope
        ), f"cuda_graph_scope must be a list of CudaGraphScope, got {self.cuda_graph_scope}."

        if self.cuda_graph_impl != "none":
            assert self.cuda_graph_impl in [
                "transformer_engine",
                "local",
            ], f"Invalid cuda graph implementation: {self.cuda_graph_impl}"

            if self.cpu_offloading:
                raise ValueError("CUDA graphs not supported with CPU offloading.")

            if self.cuda_graph_impl == "local":
                # local impl doesn't currently distinguish between moe_preproocess or moe_router
                # so just set both if either is specified.
                if (
                    CudaGraphScope.moe_router in self.cuda_graph_scope
                    or CudaGraphScope.moe_preprocess in self.cuda_graph_scope
                ):
                    if CudaGraphScope.moe_router not in self.cuda_graph_scope:
                        self.cuda_graph_scope.append(CudaGraphScope.moe_router)
                    if CudaGraphScope.moe_preprocess not in self.cuda_graph_scope:
                        self.cuda_graph_scope.append(CudaGraphScope.moe_preprocess)

            # Check cuda graph scopes
            if self.cuda_graph_impl == "transformer_engine":
                assert CudaGraphScope.full_iteration not in self.cuda_graph_scope, (
                    "To use full iteration cuda graph, please use "
                    "cuda_graph_impl=local instead of cuda_graph_impl=transformer_engine."
                )
            assert (
                CudaGraphScope.moe not in self.cuda_graph_scope
                or CudaGraphScope.moe_router not in self.cuda_graph_scope
            ), 'cuda_graph_scope must not contain both moe and moe_router.'
            if CudaGraphScope.moe_preprocess in self.cuda_graph_scope:
                assert (
                    CudaGraphScope.moe_router in self.cuda_graph_scope
                ), 'moe_preprocess cuda graph is only supported with moe_router cuda graph.'
            if self.num_moe_experts is None or self.num_moe_experts <= 1:
                assert (
                    CudaGraphScope.moe not in self.cuda_graph_scope
                    and CudaGraphScope.moe_router not in self.cuda_graph_scope
                ), 'moe cuda graph is only supported for MoE.'
            else:
                if self.moe_layer_freq == 1 or (
                    isinstance(self.moe_layer_freq, list) and 0 not in self.moe_layer_freq
                ):
                    assert CudaGraphScope.mlp not in self.cuda_graph_scope, (
                        'mlp cuda graph is only supported for dense layers, '
                        'but not found in the model.'
                    )
                if (
                    self.moe_expert_capacity_factor is None
                    or not self.moe_pad_expert_input_to_capacity
                ):
                    assert (
                        CudaGraphScope.moe not in self.cuda_graph_scope
                    ), 'moe cuda graph is only supported with drop-padding MoE.'
                    if self.moe_token_dispatcher_type == 'alltoall' and (
                        self.moe_expert_capacity_factor is not None
                        or self.moe_router_padding_for_fp8
                    ):
                        assert CudaGraphScope.moe_preprocess not in self.cuda_graph_scope, (
                            'moe_preprocess cuda graph is not supported when there are '
                            'DtoH copies and synchronizations in the preprocess step.'
                        )

            if self.recompute_granularity:
                if self.recompute_granularity != "selective":
                    assert self.cuda_graph_scope == [
                        CudaGraphScope.full_iteration
                    ], "full recompute is only supported with full iteration CUDA graph."
                else:
                    # The recompute module should be inside or outside of the graph scope.
                    # Recompute module coverring graph scope is not allowed.
                    if (
                        self.cuda_graph_impl == "transformer_engine"
                        and "moe" in self.recompute_modules
                    ):
                        assert (
                            CudaGraphScope.moe_router not in self.cuda_graph_scope
                        ), "moe recompute is not supported with moe_router CUDA graph with: "
                        "--cuda-graph-impl transformer_engine."

                    # Graphed recompute module doesn't accept random number.
                    if (
                        not self.cuda_graph_scope
                        or CudaGraphScope.full_iteration in self.cuda_graph_scope
                    ):
                        full_cudagraph = True
                    else:
                        full_cudagraph = False
                    if self.attention_dropout != 0.0:
                        assert (
                            not full_cudagraph and CudaGraphScope.attn not in self.cuda_graph_scope
                        ) or "core_attn" not in self.recompute_modules, (
                            "attention dropout is not supported with graphed attention "
                            "recomputation."
                        )
                    if self.hidden_dropout != 0.0:
                        assert (
                            (not full_cudagraph and CudaGraphScope.mlp not in self.cuda_graph_scope)
                            or "mlp" not in self.recompute_modules
                        ) and (
                            (not full_cudagraph and CudaGraphScope.moe not in self.cuda_graph_scope)
                            or "moe" not in self.recompute_modules
                        ), "hidden dropout is not supported with graphed MLP/MoE recomputation."
                    if self.moe_input_jitter_eps is not None:
                        assert (
                            not full_cudagraph and CudaGraphScope.moe not in self.cuda_graph_scope
                        ) or "moe" not in self.recompute_modules, (
                            "moe_input_jitter_eps is not supported with graphed moe recomputation."
                        )

        if self.moe_token_dispatcher_type in ["allgather"] and self.num_moe_experts is not None:
            if self.variable_seq_lengths is True:
                raise ValueError(
                    f"Token dispatcher type: {self.moe_token_dispatcher_type} does not support "
                    f"variable sequence length, please use alltoall dispatcher instead."
                )

        if self.moe_permute_fusion:
            from megatron.core.transformer.moe.moe_utils import (
                fused_permute,
                fused_permute_with_probs,
                fused_sort_chunks_by_index,
                fused_sort_chunks_by_index_with_probs,
                fused_unpermute,
            )

            if (
                fused_permute is None
                or fused_permute_with_probs is None
                or fused_sort_chunks_by_index is None
                or fused_sort_chunks_by_index_with_probs is None
                or fused_unpermute is None
            ):
                raise ValueError("fused permutation is not available. Please install TE >= 2.1.0.")

        if self.overlap_moe_expert_parallel_comm:
            # TODO: remove this after we fix the hang issue with torch version < 2.6.0
            assert is_torch_min_version(
                "2.6.0"
            ), "A2A Overlap encounters hang issue with torch version < 2.6.0"
            if self.pipeline_model_parallel_size > 1:
                assert self.virtual_pipeline_model_parallel_size is not None, (
                    "If enabling EP A2A overlap, virtual_pipeline_model_parallel_size "
                    "must be specified when pipeline_model_parallel_size > 1"
                )
            # Expert model parallelism requirements
            assert (
                self.expert_model_parallel_size > 1
            ), 'overlap_moe_expert_parallel_comm is only supported with expert model parallelism'
            assert self.moe_token_dispatcher_type in [
                'alltoall',
                'flex',
            ], 'overlap_moe_expert_parallel_comm is supported with alltoall/flex token dispatcher'

            assert (
                self.recompute_granularity != 'full'
            ), 'disable full recomputation when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_method is None
            ), 'disable recomputation method when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_num_layers is None
            ), 'recompute_num_layers must be None when enabling overlap_moe_expert_parallel_comm'
            assert (
                "moe" not in self.recompute_modules
            ), 'disable moe in recompute_modules when enabling overlap_moe_expert_parallel_comm'

            # Check if bf16 or fp16 is used
            assert (
                self.bf16 or self.fp16
            ), 'overlap_moe_expert_parallel_comm is only supported with bf16 or fp16 model'

            assert (
                not self.moe_shared_expert_overlap
            ), 'disable moe_shared_expert_overlap when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.mtp_num_layers is None or self.mtp_num_layers == 1
            ), 'MTP layernum only supports 1 when enabling overlap_moe_expert_parallel_comm.'
            if self.mtp_num_layers == 1:
                assert self.pipeline_model_parallel_size > 1, (
                    'Pipeline model parallel size must be larger than 1 '
                    'when enabling overlap_moe_expert_parallel_comm with MTP layer.'
                )

            if self.cuda_graph_impl != "none":
                assert (
                    self.cuda_graph_impl == "transformer_engine"
                    and CudaGraphScope.moe not in self.cuda_graph_scope
                    and CudaGraphScope.mlp not in self.cuda_graph_scope
                ), (
                    'CUDA graph scope on moe and mlp is not '
                    'supported with overlap_moe_expert_parallel_comm'
                )

        # Check delay_wgrad_compute compatibility
        if self.delay_wgrad_compute:
            assert (
                self.overlap_moe_expert_parallel_comm
            ), 'overlap_moe_expert_parallel_comm must be enabled when enabling delay_wgrad_compute'
            if self.cuda_graph_impl == "transformer_engine":
                assert is_te_min_version("2.10.0"), (
                    'TE version >= 2.10.0 is required for delay_wgrad_compute with '
                    'partial cuda graph'
                )

        if self.ep_overlap_early_attn_memory_release:
            assert self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be enabled when enabling '
                'ep_overlap_early_attn_memory_release'
            )

        if self.context_parallel_size > 1 and self.cp_comm_type is not None:
            if isinstance(self.cp_comm_type, list):
                assert len(self.cp_comm_type) == self.num_layers, (
                    f"Length of cp_comm_type ({len(self.cp_comm_type)}) should equal to "
                    f"the total number of transformer layers ({self.num_layers})!"
                )
            else:
                assert isinstance(
                    self.cp_comm_type, str
                ), "Unsupported communication type for context parallelism!"

        assert (
            self.pipeline_model_parallel_size > 0
        ), f"Pipeline model parallel size must be larger than 0 \
            when enable --standalone-embedding-stage and --standalone-loss-stage"

        if (
            self.num_moe_experts is not None
            and self.num_moe_experts >= 32
            and not self.moe_router_dtype
        ):
            warnings.warn(
                "Using a large number of experts (e.g. >=32) without fp32 routing. "
                "Consider enabling moe_router_dtype for better numerical stability."
            )
        if self.symmetric_ar_type is not None:
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"

        if self.no_rope_freq:
            assert not self.flash_decode, "flash_decode cannot be used with no_rope."
            if isinstance(self.no_rope_freq, int):
                assert self.num_layers % self.no_rope_freq == 0, (
                    f"no_rope_freq={self.no_rope_freq} should be "
                    f"divisible by num_layers={self.num_layers}."
                )
                # Convert integer pattern to list pattern
                # e.g. no_rope=4 with num_layers=8 becomes [0,0,0,1,0,0,0,1]
                pattern = [0] * (self.no_rope_freq - 1) + [1]
                self.no_rope_freq = pattern * (self.num_layers // self.no_rope_freq)
            else:
                assert len(self.no_rope_freq) == self.num_layers, (
                    f"Length of no_rope list ({len(self.no_rope_freq)}) must match "
                    f"the number of layers ({self.num_layers})"
                )

        if self.transformer_impl == "inference_optimized":
            assert self.normalization == "RMSNorm"
            assert not self.layernorm_zero_centered_gamma
            assert not self.add_bias_linear
            assert not self.add_qkv_bias
            assert not self.use_kitchen

        if self.experimental_attention_variant == "dsa":
            assert (
                self.context_parallel_size == 1
            ), "Currently context parallelism is not supported by DSAttention!"
            assert not self.apply_rope_fusion, "RoPE fusion is not supported for DSAttention"

        if self.inference_fuse_tp_communication:
            assert self.transformer_impl == "inference_optimized", (
                "inference_fuse_tp_communication is only supported "
                "for inference_optimized transformer implementation."
            )
            assert (
                self.num_moe_experts is None
            ), "--inference-fuse-tp-communication is not supported for MoE models."

        if self.inference_disable_triton_nvls_kernels:
            assert self.transformer_impl == "inference_optimized", (
                "inference_disable_triton_nvls_kernels is only supported "
                "for inference_optimized transformer implementation."
            )

        if self.batch_invariant_mode:
            assert (
                self.attention_backend == AttnBackend.flash
            ), "Batch invariant mode only supports FlashAttention"


@dataclass
class MLATransformerConfig(TransformerConfig):
    """Configuration object for megatron-core Multi-Latent Attention (MLA) transformers.

    The initialization function has an argument for each parameter, including those in
    ModelParallelConfig. Included YaRN RoPE parameters that is fused in MLA.
    """

    multi_latent_attention: bool = True
    """Whether to use Multi-Latent Attention."""

    q_lora_rank: int = 512
    """Rank of Query tensor's low rank representation."""

    kv_lora_rank: int = 512
    """Rank of Key and Value tensors' low rank representation."""

    qk_head_dim: int = 128
    """Dimension of the head in the QK projection. q_head_dim = qk_head_dim + qk_pos_emb_head_dim"""

    qk_pos_emb_head_dim: int = 64
    """Dimension of the position embedding in the QK projection."""

    v_head_dim: int = 128
    """Dimension of the head in the V projection."""

    normalization: str = "RMSNorm"
    """Default normalization layer for MLA models is RMSNorm."""

    rope_type: str = "yarn"
    """Type of RoPE to use. Default to yarn, options are rope and yarn."""

    rotary_base: float = 10000
    """Rotary base for the rotary embeddings, used by rope and yarn."""

    rotary_percent: float = 1.0
    """Rotary percent for the rotary embeddings, used by rope."""

    rotary_scaling_factor: float = 40
    """Rotary scaling factor for the rotary embeddings, used by yarn."""

    original_max_position_embeddings: int = 4096
    """Original maximum position embeddings for the original model, used by yarn."""

    beta_fast: float = 32
    """Beta fast for YaRN RoPE, used by yarn."""

    beta_slow: float = 1
    """Beta slow for YaRN RoPE, used by yarn."""

    mscale: float = 1.0
    """Mscale for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    mscale_all_dim: float = 0.0
    """Mscale all dimensions for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    cache_mla_latents: bool = False
    """Cache the low dimensional tensors for MLA rather than full KV cache.
       This is only for the dynamic inference backend and requires that
       Flash MLA is installed."""

    mla_down_proj_fusion: bool = False
    """Enable fused q/kv down-projection and fused input layernorm when backend supports.
       Otherwise fall back to the unfused MLA.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.multi_latent_attention and self.apply_rope_fusion and self.rope_type != "yarn":
            raise ValueError("apply_rope_fusion for MLA only works with YARN RoPE.")

        if self.attention_output_gate:
            raise NotImplementedError("Output gate is not supported for MLA yet.")

        if self.cache_mla_latents:
            assert (
                self.apply_rope_fusion is False
            ), "Rope Fusion is not compatible with caching latents"
