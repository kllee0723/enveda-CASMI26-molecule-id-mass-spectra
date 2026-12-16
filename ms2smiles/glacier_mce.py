"""Merged collision energies for GLACIER (user 11-11). Shared by training (glacier_ft_mce.py) and evaluation.
Mode A: the model only ever sees one energy; a merged spectrum = sum over its energies of w_E * (pred_E / max pred_E)^2 (linear intensities), sqrt again
        (outputs are sqrt intensities); training loss on that sum against the real merged spectrum.
Mode B: one forward with a set encoding: weighted mean of the sinusoidal embeddings of the energies + [merged] * mce_bias (learnable, zero init,
        so single energies and the e6 start are unchanged). NaN energies (Orbitrap) keep collision_embed_merged.
Mode C: see CESet (set Transformer over one token per energy, user 11-11 23:00; the 5-slot design of 22:15 was dropped before running).
  patch_b(model)  install the set encoding (adds parameter mce_bias); set model._mce = (E [B,K] NaN-padded, W [B,K] 0-padded) before a forward, None = scalar CE"""
import inspect, re, textwrap, types, sys
import torch
from torch import nn


def _ce_embed(self, collision_engs):
    den = self.collision_embedder_denominators; ctx = getattr(self, '_mce', None)
    if ctx is None:
        e = torch.cat((torch.sin(collision_engs.unsqueeze(1) / den.unsqueeze(0)), torch.cos(collision_engs.unsqueeze(1) / den.unsqueeze(0))), dim=1)
        return torch.where(torch.isnan(e), self.collision_embed_merged.unsqueeze(0), e)
    E, W = ctx
    emb = torch.cat((torch.sin(E.unsqueeze(-1) / den), torch.cos(E.unsqueeze(-1) / den)), dim=-1).nan_to_num(0.0)   # [B, K, D]
    e = (emb * W.unsqueeze(-1)).sum(1) / W.sum(1, keepdim=True).clamp_min(1e-12)
    e = torch.where(torch.isnan(E[:, :1]), self.collision_embed_merged.unsqueeze(0), e)
    return e + ((W > 0).sum(1, keepdim=True) > 1).to(e.dtype) * self.mce_bias.unsqueeze(0)


class CESet(nn.Module):
    """Mode C (user 11-11 23:00, replaces the 5-slot design): one token per collision energy (its 64-d sinusoid), one pre-norm Transformer
    encoder layer (d 64, 4 heads, FFN 256, no positional encoding), output = masked mean of the input tokens + out(masked mean of the
    layer outputs); out is zero-initialised -> singles and the e6 start are exactly unchanged, merged start = equal-weight mean of the embeddings."""
    def __init__(self, D=64, heads=4, ff=256):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(D, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Linear(D, D); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, emb, pres):
        m = pres.unsqueeze(-1).to(emb.dtype); h = self.layer(emb, src_key_padding_mask=~pres)
        n = m.sum(1).clamp_min(1.0)
        return (emb * m).sum(1) / n + self.out((h * m).sum(1) / n)


def _ce_embed_c(self, collision_engs):
    den = self.collision_embedder_denominators; ctx = getattr(self, '_mce', None)
    if ctx is None:
        E = collision_engs.unsqueeze(1); W = torch.ones_like(E)
    else:
        E, W = ctx
    pres = W > 0
    emb = torch.cat((torch.sin(E.unsqueeze(-1) / den), torch.cos(E.unsqueeze(-1) / den)), dim=-1).nan_to_num(0.0) * pres.unsqueeze(-1).to(den.dtype)
    e = self.mce_set(emb, pres)
    return torch.where(torch.isnan(E[:, :1]), self.collision_embed_merged.unsqueeze(0), e)


def patch_c(model):
    if hasattr(model, 'mce_set'):
        return model
    _patch_method(model)
    model._ce_embed = types.MethodType(_ce_embed_c, model)
    model.mce_set = CESet(model.collision_embed_merged.data.numel()).to(model.collision_embed_merged.device); model._mce = None
    return model


def _patch_method(model):
    src = textwrap.dedent(inspect.getsource(type(model).molecular_embedding))
    new, n = re.subn(r'embed_collision = torch\.cat\(.*?collision_embed_merged\.unsqueeze\(0\), embed_collision\s*\)', 'embed_collision = self._ce_embed(collision_engs)', src, flags=re.S)
    assert n == 1, 'molecular_embedding patch did not apply'
    g = dict(sys.modules[type(model).__module__].__dict__); exec(new, g)
    model.molecular_embedding = types.MethodType(g['molecular_embedding'], model)


def patch_b(model):
    if hasattr(model, 'mce_bias'):
        return model
    src = textwrap.dedent(inspect.getsource(type(model).molecular_embedding))
    new, n = re.subn(r'embed_collision = torch\.cat\(.*?collision_embed_merged\.unsqueeze\(0\), embed_collision\s*\)', 'embed_collision = self._ce_embed(collision_engs)', src, flags=re.S)
    assert n == 1, 'molecular_embedding patch did not apply'
    g = dict(sys.modules[type(model).__module__].__dict__); exec(new, g)
    model.molecular_embedding = types.MethodType(g['molecular_embedding'], model); model._ce_embed = types.MethodType(_ce_embed, model)
    model.mce_bias = nn.Parameter(torch.zeros_like(model.collision_embed_merged.data)); model._mce = None
    return model


_A = (20.0, 40.0, 60.0); _L = (0.0, -0.33129, -1.22078)   # log of 1, 0.718, 0.295 (enveda medians, as mce_make_data.wfix)


def wfix(ces, equal=False):
    """fixed weights of a merged spectrum (normalised); equal for npex '20;50' in-instrument stepping"""
    import math
    if equal: return [1.0 / len(ces)] * len(ces)
    def one(e):
        if e < 20: return math.exp(_L[0] + (_L[1] - _L[0]) / 20 * (e - 20))
        if e > 60: return math.exp(_L[2] + (_L[2] - _L[1]) / 20 * (e - 60))
        i = 0 if e <= 40 else 1; t = (e - _A[i]) / 20; return math.exp(_L[i] + t * (_L[i + 1] - _L[i]))
    w = [one(e) for e in ces]; s = sum(w); return [x / s for x in w]


def set_ctx(model, ces_list, w_list, device):
    """ces_list: per item list of energies (NaN allowed), w_list: per item weights"""
    K = max(len(c) for c in ces_list)
    E = torch.full((len(ces_list), K), float('nan')); W = torch.zeros((len(ces_list), K))
    for i, (c, w) in enumerate(zip(ces_list, w_list)):
        E[i, :len(c)] = torch.tensor(c, dtype=torch.float32); W[i, :len(c)] = torch.tensor(w, dtype=torch.float32)
    model._mce = (E.to(device), W.to(device))


def combine_pred(p, g, w, n_groups, first):
    """mode A on GLACIER output p [Bx, N, 2] (mass, sqrt intensity): rows of one group share fragments (same tree), so positions align.
    g [Bx] group index, w [Bx] weight, first [G] index of each group's first row -> [G, N, 2]"""
    it = p[..., 1]; lin = (it / it.amax(1, keepdim=True).clamp_min(1e-12)) ** 2 * w.unsqueeze(1)
    s = torch.zeros((n_groups, it.shape[1]), dtype=lin.dtype, device=lin.device).index_add_(0, g, lin)
    return torch.stack((p[first, :, 0], torch.where(s > 0, torch.sqrt(s.clamp_min(1e-16)), torch.zeros_like(s))), dim=-1)
