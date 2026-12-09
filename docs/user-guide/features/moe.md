<!---
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
-->

# Mixture of Experts

```{toctree}
:maxdepth: 1
:caption: MoE Features

multi_token_prediction
multi_latent_attention
../../api-guide/router_replay
```

```{include} ../../../megatron/core/transformer/moe/README.md
```

### Fixed-order local combine

With the unfused `allgather` dispatcher, set `moe_allgather_fixed_order_combine=True`
(`--moe-allgather-fixed-order-combine` with Megatron's CLI) to add each GPU's local
expert contributions in expert-ID order. This is disabled by default. It trades
extra local work for repeatability of this sum. It does not change the cross-GPU
reduce-scatter, guarantee determinism for the rest of the model, or support fused
permutation or the inference-optimized dispatcher.
