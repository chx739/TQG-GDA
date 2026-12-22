"""V20 task operator training (SS/TT/M + free_lora ablation), source replay, and unlabeled diagnostics."""
from copy import deepcopy
import hashlib
import json
import math
import time

import numpy as np

from v20_config import (
    BASE_CE_STEPS,
    CLIP,
    CORE_CURVE_TAGS,
    FOLDS,
    encode,
    methods,
    need,
)
from v20_operators import embed_health, ops20, stats20, v19fit


def source_path(ep, cuts):
    """Replay V19 update(source_ce) for 16 steps + equal-extra-step controls keeping Adam moments."""
    import torch
    from torch import nn
    import config as vcfg
    import v19

    net = deepcopy(ep.teacher).requires_grad_(True).train()
    w = nn.Parameter(ep.w0.clone())
    pars = list(net.parameters())
    optimizer = torch.optim.AdamW(
        [dict(params=pars, lr=vcfg.PLAN['lr']), dict(params=[w], lr=vcfg.PLAN['head_lr'])],
        weight_decay=0.0,
    )
    out = {}
    for j in range(1, BASE_CE_STEPS + 1 + max(cuts)):
        optimizer.zero_grad(set_to_none=True)
        src = ep.coord(v19.encode(net, ep.hold), w, slice(0, ep.n))
        ce = nn.functional.binary_cross_entropy_with_logits(src[:, 0], ep.y, weight=ep.wt)
        keep = ((src - ep.coords0[:ep.n]) / ep.scale_e[1]).square().mean()
        (ce + 0.5 * keep).backward()
        nn.utils.clip_grad_norm_([*pars, w], CLIP, error_if_nonfinite=True)
        optimizer.step()
        if j == BASE_CE_STEPS or j - BASE_CE_STEPS in cuts:
            out[j - BASE_CE_STEPS] = (
                {key: a.detach().cpu().numpy().copy() for key, a in net.state_dict().items()},
                w.detach().cpu().numpy().copy(),
            )
    return out


def load_state20(teacher, params):
    import torch
    net = deepcopy(teacher).eval().requires_grad_(False)
    net.load_state_dict({a: torch.from_numpy(params[a]) for a in net.state_dict()})
    return net


def score20(ep, net, w):
    import torch
    import v19
    with torch.no_grad():
        z = ep.coord(v19.encode(net, ep.query), w, slice(ep.n, None))[:, 0]
    return z.cpu().numpy().astype(np.float64)


def _pool20(h, b):
    return h.new_zeros((len(b.root_size), h.shape[1])).index_add(0, b.owner, h) / b.root_size


def _recv20(h, bond, b):
    import torch.nn.functional as F
    src, dst = b.edge_index
    message = F.relu(h.index_select(0, src) + bond)
    return h.index_add(0, dst, message), h.new_zeros(h.shape).index_add(0, dst, message)


def _inputs20(h, m):
    import torch
    import torch.nn.functional as F
    return torch.cat((F.layer_norm(h, (h.shape[-1],)), F.layer_norm(m, (m.shape[-1],))), -1)


def _prefix20(net, bs):
    import torch
    import torch.nn.functional as F
    out = []
    with torch.no_grad():
        for b in bs:
            src, dst = b.edge_index
            bond = net.edge(b.types)
            h = net.node(b.nodes) + net.attr(b.attrs)
            h1 = net.layers[0](h.index_add(0, dst, F.relu(h.index_select(0, src) + bond)))
            base, raw = _recv20(h1, bond, b)
            root_deg = h.new_zeros((len(h), 1)).index_add(0, dst, h.new_ones((len(dst), 1))).sqrt()
            out.append((b, bond, root_deg, _pool20(h1, b), base, _inputs20(h1, raw)))
    return out


def _pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa = float(a.std())
    sb = float(b.std())
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def fit20(net, w, ep, layers, cfg, seed, mode, steps, z0, target_log_sizes=None, record_curve=False):
    """Train V20 operator (or pure-source free_lora ablation) using source labels ep.y only."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    mode = str(mode)
    variant = str(cfg.get('variant', 'normal'))
    is_lora = variant == 'free_lora'
    cuts = sorted(set(map(int, steps)))
    need(mode in ('SS', 'TT', 'M') and len(cuts) > 0 and all(t >= 1 and t % 4 == 0 for t in cuts),
         'V20 needs SS, TT or M and positive multiples of four steps')
    need(len(layers) == 2 and str(cfg['layers']) in ('2', '3', '23'), 'V20 layer selection')
    if is_lora:
        need(mode == 'SS', 'free_lora ablation is pure-source SS only')

    z0 = np.asarray(z0, dtype=np.float64).reshape(-1)
    deploy = ('SS',) if is_lora else (('TT',) if mode == 'TT' else ('TT', 'SS'))
    net.eval().requires_grad_(False)
    w = w.detach()
    n = len(ep.y)
    dev = w.device

    def head(H, ix):
        return ((H - ep.mu) / ep.scale) @ w + ep.logit_base[ix]

    if not hasattr(ep, '_v20cache'):
        with torch.no_grad():
            hold0 = head(torch.cat([net(b) for b in ep.hold]), slice(0, n))
            ep._v20cache = (_prefix20(net, ep.hold), _prefix20(net, ep.query), hold0)
    hold, query, hold0 = ep._v20cache

    params, mods = [], []
    width = int(cfg['width'])
    for j, data in enumerate(layers):
        if str(j + 2) not in str(cfg['layers']) or data is None:
            mods.append(None)
            continue
        P = np.asarray(data['P'])
        dim, rank = P.shape
        if not is_lora and not rank:
            mods.append(None)
            continue
        rng = torch.Generator(device='cpu').manual_seed(int(seed) + 7919 * (j + 1))
        lim = math.sqrt(6.0 / (2 * dim + width))
        init = torch.empty(width, 2 * dim, device='cpu', dtype=w.dtype)
        V = nn.Parameter(init.uniform_(-lim, lim, generator=rng).to(dev))
        if is_lora:
            U = nn.Parameter(w.new_zeros((dim, width)))
            scale = torch.as_tensor(data['s_full'], device=dev, dtype=w.dtype).reshape(dim)
            need(bool(np.isfinite(data['s_full']).all()), 'non-finite free_lora scale')
            params.extend((V, U))
            mods.append((V, U, scale, 1, None))
        else:
            cs, ct = np.asarray(data['CS']), np.asarray(data['CT'])
            g = len(cs)
            need(g > 0 and cs.shape == (g, dim, rank) and ct.shape == cs.shape,
                 'invalid execution matrix shape')
            need(all(np.isfinite(x).all() for x in (P, cs, ct, data['s'])), 'non-finite execution map')
            U = nn.Parameter(w.new_zeros((rank, width)))
            params.extend((V, U))
            scale = torch.as_tensor(data['s'], device=dev, dtype=w.dtype).reshape(rank)

            def matrix(c):
                a = np.ascontiguousarray((P[None, :, :] + c).transpose(0, 2, 1))
                return torch.as_tensor(a, device=dev, dtype=w.dtype).reshape(g * rank, dim)

            bank = dict(SS=matrix(cs), TT=matrix(ct))
            if mode == 'M':
                bank['M'] = torch.cat((bank['SS'], bank['TT']))
            mods.append((V, U, scale, g, bank))

    if not params:
        out_empty = {(k, route): z0.copy() for k in cuts for route in deploy}
        return (out_empty, {}) if record_curve else out_empty

    phase = np.random.default_rng(int(seed)).permutation(n) % 4

    def routes(prefix, domain, route):
        turns = 4 if route == 'M' else 1
        masks = [[] for _ in range(turns)]
        counts = [len(row[0].nodes) for row in prefix]
        ids = []
        for j, mod in enumerate(mods):
            if mod is None or is_lora:
                ids.append(None)
                continue
            raw = np.asarray(layers[j][domain], dtype=np.int64).reshape(-1)
            need(len(raw) == sum(counts) and not np.any(raw < 0) and not np.any(raw >= mod[3]),
                 f'mismatched V20 node groups in {domain}')
            ids.append(torch.as_tensor(raw, dtype=torch.long, device=dev))
        ng = vn = 0
        for row, num in zip(prefix, counts):
            b = row[0]
            count = len(b.root_size)
            if route == 'M':
                offset = torch.as_tensor(phase[ng:ng + count], dtype=torch.long, device=dev)
                offset = offset.index_select(0, b.owner)
            for t in range(turns):
                layer_masks = []
                for j, mod in enumerate(mods):
                    if mod is None:
                        layer_masks.append(None)
                        continue
                    if is_lora:
                        layer_masks.append((None, None))
                        continue
                    g = mod[3]
                    ix = ids[j][vn:vn + num]
                    if route == 'M':
                        ix = ix + g * (((offset + t) >> (1 - j)) & 1)
                    dim_m = 2 * g if route == 'M' else g
                    mask = torch.eye(dim_m, dtype=w.dtype, device=dev).index_select(0, ix)
                    layer_masks.append((mask, mod[4][route]))
                masks[t].append((row, layer_masks, slice(ng, ng + count)))
            ng += count
            vn += num
        need(ng == (n if domain == 'hold' else len(z0)), 'V20 graph count mismatch')
        return masks

    src = routes(hold, 'hold', mode)
    dst = {d: routes(query, 'query', d)[0] for d in deploy}

    def inject(j, residual, inputs, deg, selection, track_delta=None):
        V, U, scale, _, _ = mods[j]
        a = torch.tanh(F.linear(F.gelu(F.linear(inputs, V)), U)) * scale
        if is_lora:
            delta = deg * a
        else:
            mask, bank = selection
            rows = (mask.unsqueeze(-1) * a.unsqueeze(1)).flatten(1)
            delta = deg * (rows @ bank)
        if track_delta is not None:
            # Accumulate exact per-node squared L2 norms and node count for true RMS
            track_delta[0] += float(delta.detach().square().sum().item())
            track_delta[1] += int(delta.shape[0])
        return residual + delta

    def encode_batch(row, selected, track_delta=None):
        b, bond, deg, h1_pool, x2, q2 = row
        if mods[0] is not None:
            x2 = inject(0, x2, q2, deg, selected[0], track_delta)
        h2 = net.layers[1](x2)
        x3, m3 = _recv20(h2, bond, b)
        if mods[1] is not None:
            x3 = inject(1, x3, _inputs20(h2, m3), deg, selected[1], track_delta)
        h3 = net.layers[2](x3)
        return torch.cat((h1_pool, _pool20(h2, b), _pool20(h3, b)), dim=1)

    def score_and_health(route, with_health=False):
        with torch.no_grad():
            deltas = [0.0, 0] if with_health else None
            H = torch.cat([encode_batch(row, m, deltas) for row, m, _ in dst[route]])
            z = head(H, slice(n, None)).cpu().numpy().astype(np.float64)
            H_np = H.cpu().numpy().astype(np.float64) if with_health else None
        need(bool(np.isfinite(z).all()), 'non-finite V20 logits')
        if not with_health:
            return z
        er, _, cos = embed_health(H_np)
        corr_sz = _pearson(z, target_log_sizes) if target_log_sizes is not None else 0.0
        p10, p50, p90 = np.percentile(z, [10, 50, 90])
        inj_rms = math.sqrt(deltas[0] / max(deltas[1], 1)) if deltas[1] > 0 else 0.0
        health = dict(
            tgt_inj_rms=float(inj_rms),
            tgt_logit_p10=float(p10),
            tgt_logit_p50=float(p50),
            tgt_logit_p90=float(p90),
            tgt_logit_std=float(z.std()),
            pred_pos_rate=float((z >= 0.0).mean() * 100.0),
            corr_z_log_size=float(corr_sz),
            tgt_eff_rank=float(er),
            tgt_avg_cos=float(cos),
        )
        return z, health

    zero_route = 'SS' if is_lora else 'TT'
    np.testing.assert_allclose(
        score_and_health(zero_route, False), z0, atol=2e-5, rtol=2e-5,
        err_msg='V20 zero-init does not reproduce V19 source_ce',
    )

    keep = float(cfg['keep'])
    outputs = {}
    curve_rows = {}
    init_params = [p.detach().clone() for p in params] if (record_curve or (is_lora and getattr(ep, 'share_ss_meta', None) is not None)) else None
    init_norm = (
        float(torch.stack([p.square().sum() for p in init_params]).sum().sqrt().item())
        if init_params is not None else 1.0
    )

    # Pure-source parameter (and optional pure-source curve) cache: zero target data stored
    ss_cache = getattr(ep, 'share_ss', None) if mode == 'SS' else None
    ss_meta = getattr(ep, 'share_ss_meta', None) if mode == 'SS' else None
    ss_key = None
    curve_steps = {1, *cuts}
    primary_deploy = 'SS' if is_lora else 'TT'
    if ss_cache is not None:
        h = hashlib.sha256()
        h.update(variant.encode())
        for j, mod in enumerate(mods):
            if mod is not None:
                fields = ('s_full',) if is_lora else ('P', 's', 'CS', 'hold')
                for field in fields:
                    a = np.ascontiguousarray(layers[j][field])
                    h.update(str((j, field, a.dtype.str, a.shape)).encode())
                    h.update(a.tobytes())
        ss_key = (int(seed), width, str(cfg['layers']), float(cfg['lr']), float(cfg['wd']),
                  keep, h.digest())
        has_all_params = all((ss_key, step) in ss_cache for step in cuts)
        has_all_meta = (
            (not record_curve)
            or (ss_meta is not None and all((ss_key, st) in ss_meta and (ss_key, st) in ss_cache for st in curve_steps))
        )
        if has_all_params and has_all_meta:
            with torch.no_grad():
                if record_curve:
                    for st in sorted(curve_steps):
                        for param, value in zip(params, ss_cache[ss_key, st]):
                            param.copy_(value)
                        if st in cuts:
                            for d in deploy:
                                if d == primary_deploy:
                                    z_d, health = score_and_health(d, True)
                                    outputs[st, d] = z_d
                                    curve_rows[st] = dict(**ss_meta[ss_key, st], **health)
                                else:
                                    outputs[st, d] = score_and_health(d, False)
                        else:
                            _, health = score_and_health(primary_deploy, True)
                            curve_rows[st] = dict(**ss_meta[ss_key, st], **health)
                    return outputs, curve_rows
                for step in cuts:
                    for param, value in zip(params, ss_cache[ss_key, step]):
                        param.copy_(value)
                    for d in deploy:
                        outputs[step, d] = score_and_health(d, False)
            return outputs

    opt = torch.optim.AdamW(params, lr=float(cfg['lr']), weight_decay=float(cfg['wd']))

    for t in range(cuts[-1]):
        opt.zero_grad(set_to_none=True)
        ce_sum = 0.0
        keep_sum = 0.0
        for row, selected, ix in src[t % len(src)]:
            z = head(encode_batch(row, selected), ix)
            ce_part = F.binary_cross_entropy_with_logits(z, ep.y[ix], weight=ep.wt[ix], reduction='sum')
            loss = ce_part
            ce_sum += float(ce_part.detach().item())
            if keep:
                kp_part = (z - hold0[ix]).square().sum()
                loss = loss + keep * kp_part
                keep_sum += float(kp_part.detach().item())
            (loss / n).backward()
        grad_norm = float(nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True).item())
        opt.step()

        step = t + 1
        save_meta_step = (ss_meta is not None and is_lora and step in curve_steps)
        src_metrics = None
        if record_curve or save_meta_step:
            if step in curve_steps:
                move = float(torch.stack([
                    (p.detach() - p0).square().sum() for p, p0 in zip(params, init_params)
                ]).sum().sqrt().item()) / max(init_norm, 1e-8)
                src_metrics = dict(
                    src_ce_loss=ce_sum / n,
                    keep_loss=keep_sum / n,
                    total_loss=(ce_sum + keep * keep_sum) / n,
                    param_grad_norm=grad_norm,
                    rel_param_move=move,
                )
        if step in cuts:
            for d in deploy:
                if record_curve and d == primary_deploy:
                    z_d, health = score_and_health(d, True)
                    outputs[step, d] = z_d
                    curve_rows[step] = dict(**src_metrics, **health)
                else:
                    outputs[step, d] = score_and_health(d, False)
            if ss_cache is not None and (ss_key, step) not in ss_cache:
                ss_cache[ss_key, step] = tuple(p.detach().to(device='cpu', copy=True) for p in params)
            if save_meta_step:
                ss_meta[ss_key, step] = src_metrics
        elif step in curve_steps:
            if record_curve:
                _, health = score_and_health(primary_deploy, True)
                curve_rows[step] = dict(**src_metrics, **health)
            if save_meta_step:
                if ss_cache is not None and (ss_key, step) not in ss_cache:
                    ss_cache[ss_key, step] = tuple(p.detach().to(device='cpu', copy=True) for p in params)
                ss_meta[ss_key, step] = src_metrics

    return (outputs, curve_rows) if record_curve else outputs


def fit_source20(source, y, seed, dev, grid, cuts, record_curves=True):
    """Source-only job: V19 trajectory, source curves, source stats, and cached SS operators."""
    import torch
    import v19
    from features import SourceEncoder

    groups = sorted({a['cfg']['groups'] for a in grid.values()})
    fr, traces, src_curves, src_profile = v19fit(source, y, seed, dev, record_curves=record_curves)
    bundle = dict(
        oof=fr.oof,
        beta=fr.beta,
        source_curves=np.frombuffer(encode(src_curves), np.uint8),
        source_profile=np.frombuffer(encode(src_profile), np.uint8),
    )

    for k, (params, tr) in enumerate(zip(fr.folds, traces)):
        init = seed + 100 * k
        ii = np.setdiff1d(np.arange(len(source)), params['train'])
        ep, _, ix = v19.make_episode(source, [source[h] for h in ii], y, k, fr, seed, dev)
        np.testing.assert_array_equal(ii, ix)
        path = source_path(ep, cuts)
        B = load_state20(ep.teacher, path[0][0])
        w = torch.as_tensor(path[0][1], device=dev)
        z0 = score20(ep, B, w)
        nets = [load_state20(ep.teacher, t) for t in tr] + [ep.teacher, B]
        train = [source[i] for i in params['train']]
        encoder = SourceEncoder.fit(train)
        batches = ep.hold + v19.chunks([encoder.transform(g) for g in train], dev)
        src = stats20(nets, batches, init, groups)
        nh = sum(len(b.nodes) for b in ep.hold)

        ep.share_ss = {}
        ep.share_ss_meta = {}
        for tag, row in grid.items():
            cfg = row['cfg']
            ops = ops20(src, src, cfg, nh, seed=init)
            for layer in ops:
                layer['query'] = layer['hold']
            fit20(B, w, ep, ops, cfg, init, 'SS', cuts, z0, record_curve=False)

        def save_map(prefix, obj):
            for key, a in obj.items():
                bundle[f'{k}/{prefix}/{key}'] = a

        save_map('base', params)
        for j, t in enumerate(tr):
            save_map(f'ck{j}', t)
        for step, (state, coef) in path.items():
            save_map(f'path{step}', dict(state, coef20=coef))
        for ell, item in enumerate(src):
            pre = f'stats{ell}'
            save_map(pre, {a: item[a] for a in ('gamma', 'rms', 'pick')})
            for g, m in item['groups'].items():
                save_map(f'{pre}g{g}', m)

        keys = []
        meta_rows = []
        for i, ((key, cut), values) in enumerate(ep.share_ss.items()):
            keys.append([*key[:-1], key[-1].hex(), cut, len(values)])
            for j, t in enumerate(values):
                bundle[f'{k}/ss/{i}.{j}'] = t.numpy()
            if (key, cut) in ep.share_ss_meta:
                meta_rows.append(dict(idx=i, metrics=ep.share_ss_meta[key, cut]))
        bundle[f'{k}/ss/index'] = np.frombuffer(encode(keys), np.uint8)
        bundle[f'{k}/ss/meta'] = np.frombuffer(encode(meta_rows), np.uint8)
        if hasattr(ep, '_v20cache'):
            del ep._v20cache

    return bundle


def unpack20(bundle, k, prefix):
    s = f'{k}/{prefix}/'
    return {a[len(s):]: v for a, v in bundle.items() if a.startswith(s)}


def adapt20(bundle, source, target, y, seed, dev, grid, cuts, audit=False):
    """Blind target adaptation (zero target labels) + unlabeled adapt_curves diagnostics."""
    import torch
    import config as vcfg
    import models
    import v19

    models.deterministic(seed)
    fr = models.Frozen([unpack20(bundle, k, 'base') for k in range(FOLDS)], bundle['oof'], bundle['beta'])
    groups = sorted({a['cfg']['groups'] for a in grid.values()})
    result = {a: [] for a in methods(grid, cuts)}
    target_log_sizes = np.log(np.asarray([max(1, len(g.graph.nodes)) for g in target], dtype=np.float64))
    details = []
    fold_adapt_curves = {}  # method_label -> list[dict[step -> metrics]]

    for k in range(FOLDS):
        init = seed + 100 * k
        ep, raw, _ = v19.make_episode(source, target, y, k, fr, seed, dev)
        result['anchor'].append(raw[:, 2])
        for c in [0] + cuts:
            p = unpack20(bundle, k, f'path{c}')
            net = load_state20(ep.teacher, p)
            h = torch.as_tensor(p['coef20'], device=dev)
            z = score20(ep, net, h)
            if c == 0:
                B, w, z0 = net, h, z
                result['source_ce'].append(z0)
                if audit:
                    ref = v19.update(ep, vcfg.Method('source_ce'))[0]
                    np.testing.assert_allclose(ref, z0, rtol=2e-5, atol=2e-5,
                                               err_msg='V19 source_ce mismatch')
            else:
                result[f'ce_plus_{c}'].append(z)

        src = []
        for ell in range(2):
            pre = f'stats{ell}'
            item = unpack20(bundle, k, pre)
            item['groups'] = {g: unpack20(bundle, k, f'{pre}g{g}') for g in groups}
            src.append(item)

        nets = [load_state20(ep.teacher, unpack20(bundle, k, f'ck{i}')) for i in range(2)] + [ep.teacher, B]
        t_rep0 = time.monotonic()
        target_stats = stats20(nets, ep.query, init, groups, source=src)
        replay_sec = float(time.monotonic() - t_rep0)
        nh = sum(len(b.nodes) for b in ep.hold)

        cache = unpack20(bundle, k, 'ss')
        ep.share_ss = {}
        ep.share_ss_meta = {}
        idx_list = json.loads(cache['index'].tobytes())
        meta_by_i = (
            {m['idx']: m['metrics'] for m in json.loads(cache['meta'].tobytes())}
            if 'meta' in cache else {}
        )
        for i, key in enumerate(idx_list):
            key0 = (*key[:-3], bytes.fromhex(key[-3]))
            ep.share_ss[key0, key[-2]] = tuple(
                torch.from_numpy(cache[f'{i}.{j}']) for j in range(key[-1])
            )
            if i in meta_by_i:
                ep.share_ss_meta[key0, key[-2]] = meta_by_i[i]
        size0 = len(ep.share_ss)

        foldinfo = {'_replay_seconds': replay_sec}
        for tag, row in grid.items():
            cfg = row['cfg']
            is_lora = cfg['variant'] == 'free_lora'
            ops = ops20(src, target_stats, cfg, nh, seed=init)
            if not is_lora:
                for o in ops:
                    np.testing.assert_allclose(o['P'].T @ o['CT'], 0.0, atol=1e-10)
            foldinfo[tag] = []
            for ell, o in enumerate(ops):
                active = str(ell + 2) in str(cfg['layers'])
                r_eff = int(o['P'].shape[1])
                dim_m = len(o['s_full'])
                if not active or (not is_lora and r_eff == 0):
                    p_layer = 0
                elif is_lora:
                    p_layer = int(cfg['width']) * (2 * dim_m + dim_m)
                else:
                    p_layer = int(cfg['width']) * (2 * dim_m + r_eff)
                foldinfo[tag].append(dict(
                    active=active,
                    r=0 if is_lora else r_eff,
                    groups=1 if is_lora else int(len(o['CT'])),
                    params_layer=p_layer,
                    share=[int(len(o['query']))] if is_lora else np.bincount(o['query'], minlength=len(o['CT'])).tolist(),
                    map_gap=0.0 if is_lora else float(np.linalg.norm(o['CT'] - o['CS'])),
                ))
            for mode in row['modes']:
                want_curve = (
                    (tag in CORE_CURVE_TAGS)
                    and ((is_lora and mode == 'SS') or (not is_lora and mode in ('M', 'TT')))
                )
                if want_curve:
                    preds, c_rows = fit20(
                        B, w, ep, ops, cfg, init, mode, cuts, z0,
                        target_log_sizes=target_log_sizes, record_curve=True,
                    )
                    m_label = f'{tag}_SS_SS' if is_lora else f'{tag}_{mode}_TT'
                    fold_adapt_curves.setdefault(m_label, []).append(c_rows)
                else:
                    preds = fit20(B, w, ep, ops, cfg, init, mode, cuts, z0, record_curve=False)
                need(len(ep.share_ss) == size0, 'pure source cache miss')
                for (step, d), a in preds.items():
                    result[f'{tag}_{mode}_{d}_{step}'].append(a)

        details.append(foldinfo)
        del ep

    need(all(len(v) == FOLDS for v in result.values()), 'missing fold')
    z = np.stack([np.mean(v, axis=0) for v in result.values()])
    need(z.shape == (len(result), len(target)) and bool(np.isfinite(z).all()), 'score shape')

    agg_adapt_curves = {}
    for m_label, flist in fold_adapt_curves.items():
        if not flist or not flist[0]:
            continue
        agg_adapt_curves[m_label] = {}
        for st in sorted(flist[0].keys()):
            ks = flist[0][st].keys()
            agg_adapt_curves[m_label][str(st)] = {
                m: float(np.mean([fc[st][m] for fc in flist]))
                for m in ks
            }
    return z, details, agg_adapt_curves
