"""Paper E model arms that need code of their own (Longformer/BERT come straight from HF).

MambaCls      : pretrained Mamba body + masked mean-pool + linear head (E1)
ChunkBert     : BERT over 510-token chunks of a long document, CLS mean-pooled (E1).
                Runs BERT only on chunks that hold text, each trimmed to the longest real
                chunk in the batch, so short documents do not pay for empty chunks.
extend_positions, SlicedLinear : long-input Linformer/Performer retrofits of BERT (E1)
EarlyExitBert : BERT with a classifier ramp after every layer (DeeBERT-style), trained
                jointly; adaptive inference exits each example at the first layer whose
                ramp entropy is below a threshold and drops exited rows from the batch (E2).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def extend_positions(bert, n):
    """Give a BERT encoder n > 512 positions by tiling the pretrained 512 (Longformer's
    initialisation, Beltagy et al. 2020). Also extends the position/token-type id buffers."""
    emb = bert.embeddings
    old = emb.position_embeddings.weight.data
    if n <= old.shape[0]:
        return bert
    new = nn.Embedding(n, old.shape[1]).to(old.device, old.dtype)
    new.weight.data.copy_(old.repeat(math.ceil(n / old.shape[0]), 1)[:n])
    emb.position_embeddings = new
    emb.register_buffer("position_ids", torch.arange(n, device=old.device).expand((1, -1)), persistent=False)
    emb.register_buffer("token_type_ids", torch.zeros((1, n), dtype=torch.long, device=old.device), persistent=False)
    bert.config.max_position_embeddings = n
    return bert


class SlicedLinear(nn.Linear):
    """Linformer's E/F take the sequence axis as input features (in_features = max length).
    Pad positions of K/V are zeroed before E/F, so their weight columns contribute nothing:
    using only the first S columns equals padding to the maximum length, which lets each
    batch keep its own length (dynamic padding) like every other arm."""

    def forward(self, x):
        return F.linear(x, self.weight[:, :x.shape[-1]], self.bias)


def _ce(logits, labels):
    return F.cross_entropy(logits, labels) if labels is not None else None


def fill_mamba_ops():
    """transformers takes selective_scan_fn / mamba_inner_fn from the top of the mamba_ssm package
    and selective_state_update from a fixed path; mamba-ssm 2.3 keeps the first two only in
    ops.selective_scan_interface, so they resolved to None and the forward's all-ops check failed
    (smoke v5, 2026-12-08). Point the module globals at the real CUDA functions. No-op without mamba_ssm."""
    from transformers.models.mamba import modeling_mamba as mm
    try:
        from mamba_ssm.ops.selective_scan_interface import mamba_inner_fn, selective_scan_fn
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    except ImportError:
        return
    for n, f in (("selective_scan_fn", selective_scan_fn), ("mamba_inner_fn", mamba_inner_fn),
                 ("selective_state_update", selective_state_update)):
        if getattr(mm, n, None) is None:
            setattr(mm, n, f)


class MambaCls(nn.Module):
    def __init__(self, name="state-spaces/mamba-130m-hf"):
        super().__init__()
        from transformers import MambaModel
        self.body = MambaModel.from_pretrained(name)  # MambaMixer.__init__ resolves the ops here
        fill_mamba_ops()
        self.head = nn.Linear(self.body.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.body(input_ids=input_ids).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        logits = self.head((h * m).sum(1) / m.sum(1).clamp(min=1))
        return _ce(logits, labels), logits


class ChunkBert(nn.Module):
    """Input: content tokens WITHOUT special tokens, shape (B, L); L any length.
    If L is not a multiple of CH, a budget-filling input ends in a short stub chunk (2/4/8 tokens at
    L 512/1024/2048) that costs a full padded pass and gets equal pooling weight. Kept for Paper E."""
    CH = 510

    def __init__(self, name="bert-base-uncased", cls_id=101, sep_id=102, pad_id=0):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(name, attn_implementation="sdpa")
        self.head = nn.Linear(self.bert.config.hidden_size, 2)
        self.drop = nn.Dropout(0.1)
        self.cls_id, self.sep_id, self.pad_id = cls_id, sep_id, pad_id

    def forward(self, input_ids, attention_mask, labels=None):
        B, L = input_ids.shape
        n = math.ceil(L / self.CH)
        pad = n * self.CH - L
        if pad:
            input_ids = F.pad(input_ids, (0, pad), value=self.pad_id)
            attention_mask = F.pad(attention_mask, (0, pad), value=0)
        ids, m = input_ids.view(B, n, self.CH), attention_mask.view(B, n, self.CH)
        valid = m.any(-1)                                   # B n
        ids_v, lens = ids[valid], m[valid].sum(-1)          # K CH, K
        K, Lmax = ids_v.shape[0], int(lens.max()) + 2
        seq = torch.full((K, Lmax), self.pad_id, dtype=ids.dtype, device=ids.device)
        seq[:, 0] = self.cls_id
        seq[:, 1:Lmax - 1] = ids_v[:, :Lmax - 2]
        seq[torch.arange(K, device=ids.device), lens + 1] = self.sep_id
        am = (torch.arange(Lmax, device=ids.device) < (lens + 2).unsqueeze(1)).long()
        cls = self.bert(input_ids=seq, attention_mask=am).last_hidden_state[:, 0]   # K D
        pooled = cls.new_zeros(B, n, cls.shape[-1])
        pooled[valid] = cls
        pooled = pooled.sum(1) / valid.sum(1, keepdim=True).clamp(min=1).to(cls.dtype)
        logits = self.head(self.drop(pooled))
        return _ce(logits, labels), logits


class EarlyExitBert(nn.Module):
    def __init__(self, name="bert-base-uncased"):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(name, attn_implementation="sdpa")
        D, self.nl = self.bert.config.hidden_size, self.bert.config.num_hidden_layers
        self.ramps = nn.ModuleList(nn.Sequential(nn.Dropout(0.1), nn.Linear(D, 2)) for _ in range(self.nl))

    def _start(self, input_ids, attention_mask):
        h = self.bert.embeddings(input_ids=input_ids)
        # additive (B,1,1,L) mask; transformers 5.x dropped get_extended_attention_mask.
        # Built in the dtype attention will run in (fp16 under autocast): an fp32 mask next to
        # fp16 q/k can push SDPA off its fused kernels onto the slow math path.
        # -65504 = fp16 min, safe in fp32 and fp16 (CLS is never masked).
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h.dtype
        ext = (1.0 - attention_mask[:, None, None, :].to(dt)) * -65504.0
        return h, ext

    @staticmethod
    def _layer(layer, h, ext):
        out = layer(h, attention_mask=ext)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, input_ids, attention_mask, labels=None):
        """Training: every ramp sees every example; loss weighted toward deeper ramps."""
        h, ext = self._start(input_ids, attention_mask)
        all_logits = []
        for layer, ramp in zip(self.bert.encoder.layer, self.ramps):
            h = self._layer(layer, h, ext)
            all_logits.append(ramp(h[:, 0]))
        loss = None
        if labels is not None:
            w = torch.arange(1, self.nl + 1, dtype=torch.float32, device=h.device)
            loss = sum(wi * F.cross_entropy(lg, labels) for wi, lg in zip(w, all_logits)) / w.sum()
        return loss, all_logits[-1]

    def final_hidden(self, input_ids, attention_mask):
        """Full-depth hidden state through the manual loop (equivalence check vs self.bert)."""
        h, ext = self._start(input_ids, attention_mask)
        for layer in self.bert.encoder.layer:
            h = self._layer(layer, h, ext)
        return h

    @torch.no_grad()
    def adaptive(self, input_ids, attention_mask, threshold, exit_every=3):
        """Entropy early exit with batch compaction. threshold < 0: no checks at all (plain
        full-depth cost). Exits are checked only after every `exit_every`-th layer: each check
        costs a host sync (the any() test and the boolean compaction), so fewer checks trade
        exit granularity for less overhead. Ramps run only at check layers and the last layer.
        Returns logits (B, 2) and the 1-based number of layers each example used."""
        h, ext = self._start(input_ids, attention_mask)
        B = input_ids.shape[0]
        idx = torch.arange(B, device=h.device)
        out = h.new_zeros(B, 2)
        used = torch.full((B,), self.nl, device=h.device)
        for i, (layer, ramp) in enumerate(zip(self.bert.encoder.layer, self.ramps)):
            h = self._layer(layer, h, ext)
            if i == self.nl - 1:
                out[idx] = ramp(h[:, 0]).to(out.dtype)
                break
            if threshold < 0 or (i + 1) % exit_every:
                continue
            lg = ramp(h[:, 0])
            p = lg.float().softmax(-1)
            done = -(p * p.clamp_min(1e-12).log()).sum(-1) < threshold
            if done.any():
                out[idx[done]] = lg[done].to(out.dtype)
                used[idx[done]] = i + 1
                keep = ~done
                if not keep.any():
                    break
                h, ext, idx = h[keep], ext[keep], idx[keep]
        return out, used
