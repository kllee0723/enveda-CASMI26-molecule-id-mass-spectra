"""Multi-task training: SMILES loss + BCE of a fingerprint head on the hidden state before the answer (h_pre).
Off unless CASMI_FP_LAMBDA is set (> 0); model_spec.py calls attach() when it loads the model.

The answer's fingerprint comes from the labels themselves (decoded SMILES -> FPNet's 10,226 bits), so the data pipeline does
not change. Sequences are found by the '</think>' token, which also works for padding-free batches (one row holding all
sequences). h_pre = hidden state of the '\\n\\n' token after '</think>': the last prompt token, as fp_head_extract.py. The model is
causal, so h_pre cannot see the answer. Head input: h_pre + mean over the sequence's peak tokens.
The head is saved in the checkpoint's model.safetensors as fp_head.* and restored on load.
"""
import glob, logging, os, sys
from collections import OrderedDict
import numpy as np, torch
from torch import nn

logger = logging.getLogger(__name__)
AS = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'


class FpHead(nn.Module):
    def __init__(self, d_in, n_bits, width=2048, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, n_bits))

    def forward(self, x):
        return self.net(x)


class Fingerprints:
    """SMILES -> float32 bits, with a small cache."""
    def __init__(self, size=20000):
        sys.path.insert(0, f'{AS}/casmi26-v3-models/code')
        from casmi import chem
        self.chem, self.bits = chem, np.load(f'{AS}/casmi26-v2-pool/fp_bits.npy')
        self.cache, self.size = OrderedDict(), size

    def __call__(self, smi):
        v = self.cache.get(smi)
        if v is None:
            f = self.chem.raw_fingerprint(smi)
            v = False if f is None else f[self.bits].astype(np.float32)
            self.cache[smi] = v
            if len(self.cache) > self.size:
                self.cache.popitem(last=False)
        return None if v is False else v


def _segments(ids, labels, think_id, img_id, tok):
    """One row -> [(index of h_pre, peak token mask range start, SMILES)]; a sequence without labels is skipped."""
    out, start = [], 0
    for p in (ids == think_id).nonzero(as_tuple=True)[0].tolist():
        pre = p + 1
        if pre + 1 >= len(ids):
            start = pre + 1
            continue
        tail = labels[pre + 1:]
        keep = tail != -100
        if not keep.any():
            start = pre + 1
            continue
        # the answer runs up to the first ignored label after it or to <|im_end|>
        first = int(keep.nonzero()[0])
        rest = tail[first:]
        stop = (rest == -100).nonzero()
        rest = rest[:int(stop[0])] if len(stop) else rest
        text = tok.decode(rest.tolist(), skip_special_tokens=True).strip()
        if text:
            out.append((pre, start, text.split('\n')[-1].strip()))
        start = pre + 1
    return out


def attach(model, tokenizer, model_dir, lam, inner):
    """Adds model.fp_head and wraps model.forward; returns the model."""
    fps = Fingerprints()
    hidden = int(getattr(model.config, 'text_config', model.config).hidden_size)
    p0 = next(inner.parameters())
    model.fp_head = FpHead(2 * hidden, len(fps.bits)).to(device=p0.device, dtype=p0.dtype)
    n = _restore(model.fp_head, model_dir)
    logger.warning(f'[CASMI] fp head: lambda {lam}, {len(fps.bits)} bits, restored {n} tensors')
    think, img = tokenizer.convert_tokens_to_ids('</think>'), tokenizer.convert_tokens_to_ids('<|image_pad|>')
    state = {}
    inner.register_forward_hook(lambda m, a, o: state.__setitem__('h', o.last_hidden_state if hasattr(o, 'last_hidden_state') else o[0]))
    origin = model.forward
    debug = {'n': int(os.environ.get('CASMI_FP_DEBUG', '0'))}
    running = {'train': [], 'eval': []}

    def forward(*args, **kw):
        out = origin(*args, **kw)
        ids, labels = kw.get('input_ids'), kw.get('labels')
        h = state.pop('h', None)
        if labels is None or ids is None or h is None or getattr(out, 'loss', None) is None:
            return out
        x, y, shown = [], [], []
        for row in range(ids.shape[0]):
            for pre, st, smi in _segments(ids[row], labels[row], think, img, tokenizer):
                f = fps(smi)
                if f is None:
                    continue
                mask = ids[row, st:pre] == img
                peaks = h[row, st:pre][mask].mean(0) if mask.any() else h[row, pre] * 0
                x.append(torch.cat([h[row, pre], peaks]).float()); y.append(torch.from_numpy(f))
                if debug['n'] > 0:
                    shown.append((pre, st, int(mask.sum()), smi[:50]))
        if not x:
            return out
        z = model.fp_head(torch.stack(x).to(p0.dtype))
        t = torch.stack(y).to(z.device, z.dtype)
        aux = nn.functional.binary_cross_entropy_with_logits(z.float(), t.float())
        if debug['n'] > 0:
            debug['n'] -= 1
            logger.warning(f'[CASMI] fp debug ids {tuple(ids.shape)} sequences {len(x)} mean on-bits {t.sum(1).mean():.0f} aux {float(aux):.4f} ce {float(out.loss):.4f} first {shown[:3]}')
        mode = 'train' if model.training else 'eval'
        running[mode].append(float(aux.detach()))
        if len(running[mode]) >= (200 if mode == "train" else 40):
            logger.warning(f'[CASMI] fp aux {mode} mean of {len(running[mode])}: {np.mean(running[mode]):.5f} (lambda {lam})')
            running[mode].clear()
        out.loss = out.loss + lam * aux.to(out.loss.device)
        return out

    model.forward = forward
    return model


def _restore(head, model_dir):
    from safetensors import safe_open
    sd = {}
    for p in sorted(glob.glob(os.path.join(model_dir, '*.safetensors'))):
        with safe_open(p, framework='pt') as f:
            for k in f.keys():
                if k.startswith('fp_head.'):
                    sd[k[len('fp_head.'):]] = f.get_tensor(k)
    if sd:
        head.load_state_dict(sd)
    return len(sd)


def register_optimizer():
    """--optimizer casmi_fp: as the default optimizer, with CASMI_FP_LR (default 1e-3) for model.fp_head; the LR schedule scales both."""
    from swift.optimizers import OptimizerCallback, optimizers_map
    from transformers.trainer import Trainer as HfTrainer

    class CasmiFpOptimizer(OptimizerCallback):
        def create_optimizer(self, model=None):
            args = self.args
            model = model if model is not None else self.trainer.model
            decay = set(HfTrainer.get_decay_parameter_names(None, model))
            head_lr = float(os.environ.get('CASMI_FP_LR', '1e-3'))
            groups = {(h, d): [] for h in (False, True) for d in (False, True)}
            for n, p in model.named_parameters():
                if p.requires_grad:
                    groups[('fp_head.' in n, n in decay)].append(p)
            param_groups = [dict(params=v, weight_decay=args.weight_decay if d else 0.0, lr=head_lr if h else args.learning_rate)
                            for (h, d), v in groups.items() if v]
            logger.warning(f'[CASMI] optimizer groups: head lr {head_lr} ({sum(p.numel() for (h, _), v in groups.items() if h for p in v) / 1e6:.1f}M params), '
                           f'backbone lr {args.learning_rate} ({sum(p.numel() for (h, _), v in groups.items() if not h for p in v) / 1e6:.1f}M params)')
            cls, kw = HfTrainer.get_optimizer_cls_and_kwargs(args, model)
            kw.pop('lr', None)
            return cls(param_groups, **kw)

    optimizers_map['casmi_fp'] = CasmiFpOptimizer
