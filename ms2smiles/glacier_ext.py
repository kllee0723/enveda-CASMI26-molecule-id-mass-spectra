"""Extra intensity-encoder layers for GLACIER that start as an exact identity: h = h + alpha_i * (layer_i(h) - h), alpha_i = 0
at creation (learnable). The post-norm TransformerEncoderLayer cannot be zero-initialised into an identity, the gate can.
  add(model, n)       wrap model.inten_encoder with n gated copies of its last layer
  load(model, path)   load a state dict, adding the layers first when the checkpoint has them (and depth 4 when its card head has 5 classes)
  depth4(model)       fragments with up to 4 breakpoints (11-10): frag_card head 4 -> 5 classes (+513 params; class 4 = copy of class 3,
                      bias - 4, so the model starts as before), node_ranking gets the k = 4 LinSAT channel, MAGMA max_tree_depth 4
"""
import copy, sys, types
import torch
from torch import nn


class GatedExtra(nn.Module):
    def __init__(self, base, n, init=0.0):
        super().__init__()
        self.base = base
        self.extra = nn.ModuleList([copy.deepcopy(base.layers[-1]) for _ in range(n)])
        self.alpha = nn.Parameter(torch.full((n,), float(init)))  # 0 = exact identity, but then the layers get no gradient

    def forward(self, src, src_key_padding_mask=None, **kw):
        h = self.base(src, src_key_padding_mask=src_key_padding_mask, **kw)
        for a, layer in zip(self.alpha, self.extra):
            h = h + a * (layer(h, src_key_padding_mask=src_key_padding_mask) - h)
        return h


class PlainExtra(nn.Module):
    """n more layers appended without a gate (copies of the last layer): the output changes at once and training must recover"""
    def __init__(self, base, n):
        super().__init__()
        self.base = base
        self.extra = nn.ModuleList([copy.deepcopy(base.layers[-1]) for _ in range(n)])

    def forward(self, src, src_key_padding_mask=None, **kw):
        h = self.base(src, src_key_padding_mask=src_key_padding_mask, **kw)
        for layer in self.extra:
            h = layer(h, src_key_padding_mask=src_key_padding_mask)
        return h


def add(model, n, init=0.0, plain=False):
    assert getattr(model, 'inten_encoder_layers', 0) > 0, 'model has no intensity encoder'
    model.inten_encoder = PlainExtra(model.inten_encoder, n) if plain else GatedExtra(model.inten_encoder, n, init)
    return model


def depth4(model, bias_shift=-4.0):
    mod = sys.modules[type(model).__module__]
    mod.fragmentation.FRAGMENT_ENGINE_PARAMS['max_tree_depth'] = 4   # frag_loss one-hot classes
    old = model.frag_card_mapper
    if old.out_features == 5:
        return model
    assert old.out_features == 4, old
    new = nn.Linear(old.in_features, 5).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        new.weight[:4] = old.weight; new.bias[:4] = old.bias
        new.weight[4] = old.weight[3]; new.bias[4] = old.bias[3] + bias_shift
    model.frag_card_mapper = new
    lin = mod.linsat_layer

    def node_ranking(self, breakpoint_logit, num_atoms):
        B, N, N_atom = breakpoint_logit.shape
        n_atom_mask = torch.arange(N_atom, device=breakpoint_logit.device).unsqueeze(0) >= num_atoms.unsqueeze(1)
        x = breakpoint_logit.masked_fill(n_atom_mask.unsqueeze(1), -1e9).reshape(B * N, N_atom)
        E = torch.ones((1, N_atom), device=x.device)
        outs = [lin(x, E=E, f=torch.full((1,), float(k), device=x.device), no_warning=True, max_iter=1, tau=self.linsat_tau).reshape(B, N, N_atom) for k in (1, 2, 3, 4)]
        return torch.stack([torch.zeros_like(outs[0])] + outs, dim=-1)
    model.node_ranking = types.MethodType(node_ranking, model)
    return model


def load(model, path):
    sd = torch.load(path, map_location='cpu')
    if sd.get('frag_card_mapper.weight') is not None and sd['frag_card_mapper.weight'].shape[0] == 5:
        depth4(model)
    n = len({k.split('.')[2] for k in sd if k.startswith('inten_encoder.extra.')})
    if n and not isinstance(model.inten_encoder, (GatedExtra, PlainExtra)):
        add(model, n, plain='inten_encoder.alpha' not in sd)
    return model.load_state_dict(sd)
