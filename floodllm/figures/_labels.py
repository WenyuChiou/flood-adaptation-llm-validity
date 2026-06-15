"""Deterministic dodge + collision-aware label placement for the beta-vs-beta
scatters (structure / equity figures).

Two coupled problems on these concordance scatters:

1. Near-coincident markers occlude each other -- e.g. SC->TP (P1) and SC->CP
   (P3) land ~0.02 apart, so the back disc is hidden and effectively "lost".
2. A static offset table cannot avoid label collisions: the FE-augmented model
   adds three FE-path points and renumbers the paths, so labels that were clear
   in the no-FE layout collide (several near-zero paths crowd around the origin).

`annotate_scatter` solves both in one post-layout pass:

* DODGE -- markers whose centres would occlude each other are fanned around
  their shared centroid until they are just past tangent (no overlap, so both
  discs are fully visible). The cluster CENTROID is preserved (location on the
  plot is unchanged) and markers are only ever pushed apart, never together, so
  the displacement is at most ~one marker radius. Exact coefficients live in the
  companion table; the scatter is a qualitative concordance map.
* PLACE -- each label is greedily given the offset (direction + radius) that
  minimises overlap with markers, other labels, supplied obstacles (legend,
  diagonal text), and leader-lines grazing other markers, while staying inside
  the axes. Every crowded point (a dodged neighbour, or another marker within a
  label-width) gets its label pulled clear and a thin leader line of its own, so
  a reader can always trace which label owns which disc.

Deterministic (fixed candidate set, fixed processing order, no RNG) so the saved
PDF/PNG is reproducible.
"""
from __future__ import annotations

import warnings

import numpy as np
import matplotlib.patheffects as pe


def marker_halo(lw=1.5):
    """White underlay stroke so overlapping markers read as outlined discs
    rather than one blob. Apply as path_effects on the marker artist."""
    return [pe.withStroke(linewidth=lw, foreground="white")]


def _circle_box_dist2(cx, cy, box):
    nx = min(max(cx, box[0]), box[2])
    ny = min(max(cy, box[1]), box[3])
    return (nx - cx) ** 2 + (ny - cy) ** 2


def _box_overlap(a, b, pad=0.0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0]
                or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _seg_pt_dist2(ax, ay, bx, by, px, py):
    """Squared distance from point (px,py) to segment (ax,ay)-(bx,by)."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    qx, qy = ax + t * dx, ay + t * dy
    return (px - qx) ** 2 + (py - qy) ** 2


def _dodge(P, diam, sep_factor, to_data):
    """Fan occluding markers apart around their centroid (display px), updating
    each entry's cx/cy/x/y and moving its artist. Expand-only at the cluster level
    (no two markers end up closer; centroid preserved) -- though for m>=3 a member's
    azimuth around the centroid may rotate as it is mapped onto the regular circle.
    Returns the set of indices that belonged to a multi-member cluster."""
    n = len(P)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(P[i]["cx"] - P[j]["cx"], P[i]["cy"] - P[j]["cy"]) < diam:   # overlapping
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    clustered = set()
    target = diam * sep_factor
    for g in groups.values():
        if len(g) < 2:
            continue
        clustered.update(g)
        g = sorted(g, key=lambda i: P[i]["text"])           # deterministic order
        ccx = float(np.mean([P[i]["cx"] for i in g]))
        ccy = float(np.mean([P[i]["cy"] for i in g]))
        m = len(g)
        if m == 2:
            a, b = g
            dx, dy = P[b]["cx"] - P[a]["cx"], P[b]["cy"] - P[a]["cy"]
            d = float(np.hypot(dx, dy))
            ux, uy = (dx / d, dy / d) if d > 1e-6 else (0.0, 1.0)   # keep orientation; else vertical
            R = max(d, target) / 2.0                                # expand-only
            for sgn, i in ((-1.0, a), (1.0, b)):
                P[i]["cx"], P[i]["cy"] = ccx + sgn * R * ux, ccy + sgn * R * uy
        else:
            maxr = max(float(np.hypot(P[i]["cx"] - ccx, P[i]["cy"] - ccy)) for i in g)
            R = max(maxr, target / (2.0 * float(np.sin(np.pi / m))))
            for k, i in enumerate(g):
                ang = np.pi / 2 + 2 * np.pi * k / m
                P[i]["cx"], P[i]["cy"] = ccx + R * float(np.cos(ang)), ccy + R * float(np.sin(ang))
        for i in g:
            nx, ny = to_data((P[i]["cx"], P[i]["cy"]))
            P[i]["x"], P[i]["y"] = float(nx), float(ny)
            if P[i]["artist"] is not None:
                P[i]["artist"].set_data([P[i]["x"]], [P[i]["y"]])
    return clustered


def annotate_scatter(ax, items, *, marker_ms=7.5, fontsize=7, leader_lw=0.5,
                     leader_color="#8a8a8a", text_color="#222", obstacles=(),
                     dodge=True, sep_factor=1.08, zorder=6):
    """Dodge occluding markers then place collision-free leader-lined labels.

    items : iterable of dict(x=, y=, text=, artist=). `artist` is the Line2D the
            marker was drawn with (so a dodge can move it); may be None. Non-finite
            coords are skipped (e.g. non-identified betas in the think arm).
    obstacles : matplotlib artists whose window extents block label boxes.
    """
    fig = ax.figure
    fig.canvas.draw()                       # finalise transforms before measuring
    rend = fig.canvas.get_renderer()
    dpi = fig.dpi
    to_disp = ax.transData.transform
    to_data = ax.transData.inverted().transform

    P = []
    for it in items:
        x, y = it["x"], it["y"]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        cx, cy = to_disp((x, y))
        P.append({"text": str(it["text"]), "artist": it.get("artist"),
                  "x": float(x), "y": float(y), "cx": float(cx), "cy": float(cy)})
    if not P:
        return

    r_mark = marker_ms / 72.0 * dpi / 2.0          # marker radius, display px
    clustered = _dodge(P, 2 * r_mark, sep_factor, to_data) if dodge else set()

    pad = r_mark * 0.35
    lbl_pad = max(pad, fontsize * 0.55 / 72.0 * dpi)   # keep a clear gap between adjacent labels

    def lbl_box(cx, cy, text):
        w = max(len(text), 2) * fontsize * 0.60 / 72.0 * dpi
        h = fontsize * 1.20 / 72.0 * dpi
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    hw = 2.6 * fontsize * 0.60 / 72.0 * dpi / 2
    hh = fontsize * 1.20 / 72.0 * dpi / 2
    R0 = r_mark + float(np.hypot(hw, hh)) + pad

    ab = ax.get_window_extent(rend)
    ax_bb = (ab.x0, ab.y0, ab.x1, ab.y1)
    obs_boxes = []
    for art in obstacles:
        try:
            e = art.get_window_extent(rend)
            obs_boxes.append((e.x0, e.y0, e.x1, e.y1))
        except Exception as exc:   # don't fail silently: a dropped obstacle can let a label land on the legend
            warnings.warn(f"annotate_scatter: could not measure obstacle {art!r}: {exc}")

    markers = [(p["cx"], p["cy"]) for p in P]
    cx0 = float(np.mean([p["cx"] for p in P]))
    cy0 = float(np.mean([p["cy"] for p in P]))

    # nearest OTHER marker (post-dodge) -> drives the "crowded" / leader decision
    for i, p in enumerate(P):
        p["nearest"] = min((np.hypot(p["cx"] - q["cx"], p["cy"] - q["cy"])
                            for j, q in enumerate(P) if j != i), default=1e9)
        p["crowded"] = (i in clustered) or (p["nearest"] < R0 * 2.4)   # near pairs both get own leaders

    # crowded + central placed first (hardest to satisfy)
    order = sorted(range(len(P)),
                   key=lambda i: (not P[i]["crowded"],
                                  np.hypot(P[i]["cx"] - cx0, P[i]["cy"] - cy0)))

    angles = np.deg2rad(np.arange(0, 360, 18))
    placed_boxes = []

    for i in order:
        p = P[i]
        rads = ([R0 * 1.4, R0 * 1.9, R0 * 2.5, R0 * 3.1] if p["crowded"]
                else [R0, R0 * 1.45, R0 * 2.05, R0 * 2.75])
        ox, oy = p["cx"] - cx0, p["cy"] - cy0
        on = float(np.hypot(ox, oy)) or 1.0
        out = (ox / on, oy / on)                    # outward, away from data mass
        best, best_cost = None, 1e18
        for R in rads:
            for a in angles:
                dx, dy = float(np.cos(a)) * R, float(np.sin(a)) * R
                lcx, lcy = p["cx"] + dx, p["cy"] + dy
                box = lbl_box(lcx, lcy, p["text"])
                cost = 0.06 * R
                cost += 6.0 * (max(ax_bb[0] - box[0], 0) + max(box[2] - ax_bb[2], 0)
                               + max(ax_bb[1] - box[1], 0) + max(box[3] - ax_bb[3], 0))
                for mi, (mx, my) in enumerate(markers):
                    if _circle_box_dist2(mx, my, box) < (r_mark + pad) ** 2:
                        cost += 140.0
                    # leader (marker_i -> label centre) should not graze another marker
                    if mi != i and _seg_pt_dist2(p["cx"], p["cy"], lcx, lcy, mx, my) < (r_mark * 1.15) ** 2:
                        cost += 45.0
                for b in placed_boxes:
                    if _box_overlap(box, b, lbl_pad):
                        cost += 200.0
                for b in obs_boxes:
                    if _box_overlap(box, b):
                        cost += 110.0
                cost -= 22.0 * (float(np.cos(a)) * out[0] + float(np.sin(a)) * out[1])
                if cost < best_cost:
                    best_cost, best = cost, (dx, dy, box, R)
        dx, dy, box, R = best
        placed_boxes.append(box)
        lead = p["crowded"] or (R > R0 * 1.3)
        arrow = dict(arrowstyle="-", lw=leader_lw, color=leader_color,
                     shrinkA=1.5, shrinkB=marker_ms * 0.6) if lead else None
        ax.annotate(p["text"], (p["x"], p["y"]), textcoords="offset points",
                    xytext=(dx * 72.0 / dpi, dy * 72.0 / dpi),
                    fontsize=fontsize, fontweight="bold", ha="center", va="center",
                    color=text_color, zorder=zorder, arrowprops=arrow)
