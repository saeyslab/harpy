"""The function that VirTues imports from `flash-attn`, with the attention of PyTorch, so that nothing is compiled."""

import torch
import torch.nn.functional as F


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, **kwargs):
    """Self-attention within each packed sequence: `qkv` has shape (tokens, 3, heads, dim). For inference only."""
    if dropout_p:
        raise NotImplementedError("Dropout is not supported.")
    lengths = torch.diff(cu_seqlens).long()
    n_sequences, longest = lengths.numel(), int(max_seqlen)
    present = torch.arange(longest, device=qkv.device)[None] < lengths[:, None]

    def pad(packed):
        padded = packed.new_zeros(n_sequences, longest, *packed.shape[1:])
        padded[present] = packed
        return padded.transpose(1, 2)

    mask = None if bool(present.all()) else present[:, None, None, :]
    query, key, value = (pad(packed) for packed in qkv.unbind(1))
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask).transpose(1, 2)[present]
