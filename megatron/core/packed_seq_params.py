# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor


@dataclass
class PackedSeqParams:
    """Packed sequence boundaries and MCore's per-microbatch parallel topology.

    Attention and fused RoPE kernels consume the sequence metadata. ``cp_group``,
    ``local_cp_size`` and ``tp_cp_group`` are MCore-only fields and must be filtered
    before forwarding arguments to Transformer Engine. Runtime CP includes a real
    singleton group; ``local_cp_size`` requires a matching ``cp_group``.
    """

    qkv_format: str = None
    cu_seqlens_q: Tensor = None
    cu_seqlens_kv: Tensor = None
    cu_seqlens_q_padded: Tensor = None
    cu_seqlens_kv_padded: Tensor = None
    max_seqlen_q: int = None
    max_seqlen_kv: int = None
    # Runtime dynamic context parallelism, set per microbatch by the packing scheduler.
    # When local_cp_size is set, cp_group is the matching runtime group,
    # including a singleton group when CP is disabled for this microbatch.
    local_cp_size: int | None = None
    cp_group: dist.ProcessGroup | None = None
    # TP x CP group matching cp_group; None unless sequence_parallel and TP > 1.
    tp_cp_group: dist.ProcessGroup | None = None
    total_tokens: int | None = None
    seq_idx: Tensor = None
    tokens_per_sample: int = None
    pad_between_seqs: bool = None
    cp_scatter_cache: object = None
    # Optional CPU mirrors of physical cu_seqlens for zero-D2H GDN/FLA validation & CUDA graphs.
    cu_seqlens_q_cpu: Tensor | None = None
    cu_seqlens_kv_cpu: Tensor | None = None
    # Pre-validated GDN boundary signature set by validate_and_prepare_gdn_packed_params().
    gdn_validated_cp_size: int | None = None
    gdn_validated_total_seq_len: int | None = None

    def __post_init__(self):
        """Pre-compute seq_idx for Mamba mixer CUDA graph compatibility.

        If total_tokens is 16 (for example), this method takes packed_seq_params.cu_seqlens_q_padded
        (or cu_seqlens_q) which is of the form [0, 5, 7, 11] and returns a tensor of the form
        [0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3],
        which is [0]*(5-0) + [1]*(7-5) + [2]*(11-7) + [3]*(16-11)
        In the above example, there are three sequences in the pack.
        In general, the output has an additional sequence index (e.g. 0, 1, 2, 3) so that any tokens
        beyond the last padded input sequence are accounted for as an extra sequence. However, If
        cu_seqlens_q_padded[-1] == max_seqlen then this additional sequence index will not be
        included.
        """
        if self.local_cp_size is not None:
            resolve_cp_group(None, self)
        cu_seqlens = (
            self.cu_seqlens_q_padded if self.cu_seqlens_q_padded is not None else self.cu_seqlens_q
        )
        if isinstance(cu_seqlens, Tensor) and self.total_tokens is not None:
            total_tokens_tensor = torch.tensor(
                [self.total_tokens], dtype=cu_seqlens.dtype, device=cu_seqlens.device
            )
            # Example: [0, 5, 7, 11] -> [0, 5, 7, 11, 16]
            cu_seqlens_with_max = torch.cat([cu_seqlens, total_tokens_tensor])
            # Example: [0, 5, 7, 11, 16] -> [5, 2, 4, 5]
            seq_lengths = cu_seqlens_with_max[1:] - cu_seqlens_with_max[:-1]
            # Clamp to non-negative: cu_seqlens_q_padded may not be strictly
            # monotonic when context parallelism slices sequences across ranks,
            # or when padded cumulative lengths exceed total_tokens (e.g. the
            # appended total_tokens sentinel is smaller than cu_seqlens[-1]
            # due to padding). In either case the diff can go negative, which
            # causes torch.repeat_interleave to fail.
            seq_lengths = seq_lengths.clamp(min=0)
            # Example: [5, 2, 4, 5] -> [0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]
            self.seq_idx = (
                torch.repeat_interleave(
                    torch.arange(seq_lengths.numel(), device=cu_seqlens.device), seq_lengths
                )
                .to(torch.int32)
                .unsqueeze(0)  # Add a batch dimension
            )


def resolve_cp_group(
    static_cp_group: dist.ProcessGroup | None, packed_seq_params: PackedSeqParams | None = None
) -> dist.ProcessGroup | None:
    """Resolve and validate the context-parallel group for this microbatch."""
    if packed_seq_params is not None and packed_seq_params.local_cp_size is not None:
        assert (
            packed_seq_params.cp_group is not None
        ), "packed_seq_params.cp_group must be set when local_cp_size is provided"
        assert packed_seq_params.cp_group.size() == packed_seq_params.local_cp_size, (
            "packed_seq_params.cp_group size must match local_cp_size: "
            f"{packed_seq_params.cp_group.size()} != {packed_seq_params.local_cp_size}"
        )
        return packed_seq_params.cp_group
    return static_cp_group


def resolve_tp_cp_group(
    static_tp_cp_group: dist.ProcessGroup | None,
    packed_seq_params: PackedSeqParams | None = None,
    *,
    sequence_parallel: bool,
    tp_group: dist.ProcessGroup,
) -> dist.ProcessGroup | None:
    """Resolve the TP x CP group matching this microbatch's context-parallel group."""
    if not sequence_parallel or tp_group.size() == 1:
        return static_tp_cp_group
    if packed_seq_params is not None and packed_seq_params.local_cp_size is not None:
        assert packed_seq_params.tp_cp_group is not None, (
            "packed_seq_params.tp_cp_group must be set for runtime CP layout conversion "
            "under sequence parallelism"
        )
        return packed_seq_params.tp_cp_group
    return static_tp_cp_group


def validate_and_prepare_gdn_packed_params(
    packed_seq_params: PackedSeqParams,
    total_seq_len: int,
    cp_size: int = 1,
) -> PackedSeqParams:
    """Validate packed THD cu_seqlens once on CPU outside CUDA graph capture.

    Populates ``cu_seqlens_q_cpu``, ``cu_seqlens_kv_cpu``, ``gdn_validated_cp_size``, and
    ``gdn_validated_total_seq_len`` so downstream GDN layers and FLA kernels avoid repeated
    per-layer synchronous D2H transfers (121/step on 24-layer Qwen3.5 GDN).
    """
    if packed_seq_params.qkv_format != "thd":
        return packed_seq_params

    cu_q = (
        packed_seq_params.cu_seqlens_q_padded
        if packed_seq_params.cu_seqlens_q_padded is not None
        else packed_seq_params.cu_seqlens_q
    )
    cu_kv = (
        packed_seq_params.cu_seqlens_kv_padded
        if packed_seq_params.cu_seqlens_kv_padded is not None
        else packed_seq_params.cu_seqlens_kv
    )
    if cu_q is None or cu_kv is None:
        raise ValueError("GDN packed sequence validation requires non-None cu_seqlens_q and cu_seqlens_kv.")

    cu_q_cpu = packed_seq_params.cu_seqlens_q_cpu
    if cu_q_cpu is None or cu_q_cpu.device.type != "cpu":
        cu_q_cpu = cu_q.detach().cpu().contiguous()
    else:
        cu_q_cpu = cu_q_cpu.detach().contiguous()

    cu_kv_cpu = packed_seq_params.cu_seqlens_kv_cpu
    if cu_kv_cpu is None or cu_kv_cpu.device.type != "cpu":
        cu_kv_cpu = cu_q_cpu if cu_kv is cu_q else cu_kv.detach().cpu().contiguous()
    else:
        cu_kv_cpu = cu_kv_cpu.detach().contiguous()

    for name, cu_cpu in (("cu_seqlens_q", cu_q_cpu), ("cu_seqlens_kv", cu_kv_cpu)):
        total_cu = int(cu_cpu[-1].item())
        if total_cu != total_seq_len:
            raise ValueError(
                f"GDN: {name}[-1]={total_cu} does not match total_sequence_length={total_seq_len}."
            )
        seq_lengths = cu_cpu[1:] - cu_cpu[:-1]
        if bool((seq_lengths % cp_size != 0).any()):
            raise ValueError(
                f"All per-sequence lengths in cu_seqlens must be divisible by cp_size={cp_size}, "
                f"but got lengths: {seq_lengths.tolist()}"
            )

    assert torch.equal(cu_q_cpu, cu_kv_cpu), (
        "Currently only support cu_seqlens_q equals to cu_seqlens_kv, "
        f"but got {cu_q_cpu=} and {cu_kv_cpu=}"
    )
    assert cu_q_cpu.shape[0] - 1 > 0, (
        f"Number of packed sequences must be greater than 0, but got {cu_q_cpu=}"
    )

    packed_seq_params.cu_seqlens_q_cpu = cu_q_cpu
    packed_seq_params.cu_seqlens_kv_cpu = cu_kv_cpu
    packed_seq_params.gdn_validated_cp_size = int(cp_size)
    packed_seq_params.gdn_validated_total_seq_len = int(total_seq_len)
    return packed_seq_params
