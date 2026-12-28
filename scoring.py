# -*- coding: utf-8 -*-
"""Scoring identical to diag_boxadjust_l1.py (no box adjustment row): BEV rotated IoU, Waymo LEVEL_1 ignore,
greedy matching in score order, VOC-style all-point AP."""
import numpy as np

CLASSES = ['Vehicle', 'Large_Vehicle', 'Cyclist']
EPS = 1e-12


def corners_batch(B):
    cx, cy, dx, dy, hd = B[:, 0], B[:, 1], B[:, 2], B[:, 3], B[:, 4]
    c, s = np.cos(hd), np.sin(hd)
    lx = np.stack([dx/2, -dx/2, -dx/2, dx/2], 1)
    ly = np.stack([dy/2,  dy/2, -dy/2, -dy/2], 1)
    return np.stack([cx[:, None] + lx*c[:, None] - ly*s[:, None],
                     cy[:, None] + lx*s[:, None] + ly*c[:, None]], -1)


def poly_area(p):
    x, y = p[..., 0], p[..., 1]
    return 0.5*np.abs(np.sum(x*np.roll(y, -1, -1) - y*np.roll(x, -1, -1), -1))


def iou_batch(g, P):
    """BEV IoU between one box g (cx,cy,dx,dy,heading) and N boxes P."""
    N = len(P)
    A_ = corners_batch(P); Bc = corners_batch(g[None])[0]
    ba = Bc; e = np.roll(Bc, -1, 0) - Bc
    d = A_[:, :, None, :] - ba[None, None, :, :]
    inA = np.all(e[None, None, :, 0]*d[..., 1] - e[None, None, :, 1]*d[..., 0] >= -1e-10, 2)
    aa = A_; ea = np.roll(A_, -1, 1) - A_
    d2 = Bc[None, :, None, :] - aa[:, None, :, :]
    inB = np.all(ea[:, None, :, 0]*d2[..., 1] - ea[:, None, :, 1]*d2[..., 0] >= -1e-10, 2)
    den = ea[:, :, None, 0]*e[None, None, :, 1] - ea[:, :, None, 1]*e[None, None, :, 0]
    w = ba[None, None, :, :] - aa[:, :, None, :]
    sd = np.where(np.abs(den) < EPS, 1.0, den)
    t = (w[..., 0]*e[None, None, :, 1] - w[..., 1]*e[None, None, :, 0])/sd
    u = (w[..., 0]*ea[:, :, None, 1] - w[..., 1]*ea[:, :, None, 0])/sd
    okX = (np.abs(den) >= EPS) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    XP = aa[:, :, None, :] + t[..., None]*ea[:, :, None, :]
    pts = np.concatenate([A_, np.broadcast_to(Bc[None], (N, 4, 2)), XP.reshape(N, 16, 2)], 1)
    val = np.concatenate([inA, inB, okX.reshape(N, 16)], 1)
    cnt = val.sum(1)
    cen = np.where(val[..., None], pts, 0.0).sum(1)/np.maximum(cnt, 1)[:, None]
    ang = np.where(val, np.arctan2(pts[..., 1]-cen[:, None, 1], pts[..., 0]-cen[:, None, 0]), 1e9)
    sp = np.take_along_axis(pts, np.argsort(ang, 1)[..., None], 1)
    idx = np.minimum(np.arange(pts.shape[1])[None, :], np.maximum(cnt-1, 0)[:, None])
    sp = np.take_along_axis(sp, idx[..., None], 1)
    inter = np.where(cnt >= 3, poly_area(sp), 0.0)
    ar = P[:, 2]*P[:, 3] + g[2]*g[3] - inter
    return np.where(ar > EPS, inter/np.maximum(ar, EPS), 0.0)


def ap_area(tp, keep, sc, ng):
    tp = np.asarray(tp)[np.asarray(keep, bool)]; sc = np.asarray(sc, float)[np.asarray(keep, bool)]
    if ng == 0 or len(tp) == 0: return 0.0
    o = np.argsort(-sc); tp = tp[o]
    tpc = np.cumsum(tp); fpc = np.cumsum(1-tp)
    rec = tpc/ng; prec = tpc/np.maximum(tpc+fpc, 1e-9)
    mrec = np.concatenate(([0.], rec, [rec[-1]])); mpre = np.concatenate(([0.], prec, [0.]))
    for i in range(len(mpre)-2, -1, -1): mpre[i] = max(mpre[i], mpre[i+1])
    k = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[k+1]-mrec[k])*mpre[k+1]))*100


b5 = lambda B: np.asarray(B, np.float64).reshape(-1, 7)[:, [0, 1, 3, 4, 6]]


def match_frame(gt_boxes, gt_cls, gt_l1, pred_boxes, pred_names, pred_scores, max_range, thr=0.7):
    """Per-frame matching for all classes.
    Returns dict with, per prediction: status ('TP','FP','IGN','OUT'), matched GT index, IoU;
    per GT: status ('TP','FN','IGN','OUT')."""
    G = np.asarray(gt_boxes, np.float64).reshape(-1, 7); gc = np.asarray(gt_cls).reshape(-1)
    gl = np.asarray(gt_l1).reshape(-1)
    P = np.asarray(pred_boxes, np.float64).reshape(-1, 7); pn = np.asarray(pred_names); ps = np.asarray(pred_scores, float)
    p_stat = np.array(['OUT'] * len(P), object); p_iou = np.zeros(len(P)); p_gt = np.full(len(P), -1)
    g_stat = np.array(['OUT'] * len(G), object)
    g_in = np.hypot(G[:, 0], G[:, 1]) <= max_range if len(G) else np.zeros(0, bool)
    p_in = np.hypot(P[:, 0], P[:, 1]) <= max_range if len(P) else np.zeros(0, bool)
    for ci, cname in enumerate(CLASSES):
        gs = np.where((gc == ci) & g_in & (gl == 1))[0]; gi = np.where((gc == ci) & g_in & (gl == 0))[0]
        g_stat[gs] = 'FN'; g_stat[gi] = 'IGN'
        pi_all = np.where((pn == cname) & p_in)[0]
        if not len(pi_all): continue
        P5 = b5(P[pi_all]); order = np.argsort(-ps[pi_all])
        AS = np.stack([iou_batch(b5(G[j:j+1])[0], P5) for j in gs], 1) if len(gs) else np.zeros((len(pi_all), 0))
        AI = np.stack([iou_batch(b5(G[j:j+1])[0], P5) for j in gi], 1) if len(gi) else np.zeros((len(pi_all), 0))
        used = np.zeros(len(gs), bool); usedI = np.zeros(len(gi), bool)
        best = AS.max(1) if AS.shape[1] else np.zeros(len(pi_all))
        for k in order:
            p = pi_all[k]; p_stat[p] = 'FP'
            p_iou[p] = max(best[k], AI[k].max() if AI.shape[1] else 0.0)
            if AS.shape[1]:
                col = AS[k].copy(); col[used] = -1
                if col.max() >= thr:
                    j = int(col.argmax()); used[j] = True; p_stat[p] = 'TP'; p_gt[p] = gs[j]; g_stat[gs[j]] = 'TP'
                    p_iou[p] = AS[k, j]; continue
                if best[k] >= thr:      # matched only to an already-used GT -> FP (scorer: not ignored)
                    continue
            if AI.shape[1]:
                col = AI[k].copy(); col[usedI] = -1
                if col.max() >= thr:
                    usedI[int(col.argmax())] = True; p_stat[p] = 'IGN'
    return dict(p_stat=p_stat, p_iou=p_iou, p_gt=p_gt, g_stat=g_stat)


def segment_ap(frames, max_range, thr=0.7, matches=None):
    """frames: list of (gt_boxes, gt_cls, gt_l1, pred_boxes, pred_names, pred_scores). Returns {cls: (AP, nGT)}.
    matches: optional list of precomputed match_frame() results, one per frame (skips re-matching)."""
    out = {}
    acc = {c: dict(tp=[], keep=[], sc=[], ng=0) for c in CLASSES}
    for k, (G, gc, gl, P, pn, ps) in enumerate(frames):
        m = matches[k] if matches is not None else match_frame(G, gc, gl, P, pn, ps, max_range, thr)
        gc = np.asarray(gc).reshape(-1); pn = np.asarray(pn)
        for ci, c in enumerate(CLASSES):
            acc[c]['ng'] += int(((gc == ci) & (m['g_stat'] != 'OUT') & (m['g_stat'] != 'IGN')).sum())
            idx = np.where((pn == c) & (m['p_stat'] != 'OUT'))[0]
            acc[c]['tp'] += [int(m['p_stat'][i] == 'TP') for i in idx]
            acc[c]['keep'] += [m['p_stat'][i] != 'IGN' for i in idx]
            acc[c]['sc'] += [float(ps[i]) for i in idx]
    for c in CLASSES:
        a = acc[c]
        out[c] = (ap_area(a['tp'], a['keep'], a['sc'], a['ng']) if a['ng'] else None, a['ng'])
    return out
