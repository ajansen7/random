"""Build hardware/assembly/placement.html: a bench placement map of the back of the board.

Reads the KiCad board directly (no KiCad needed) and draws the back side as you see it
when you look at it, so it is mirrored left-to-right compared with KiCad's normal view.
Run: python3 make_placement.py
"""
import json, math, os
from sexp import parse, find, find1

HERE = os.path.dirname(os.path.abspath(__file__))
PCB = os.path.join(HERE, '..', 'kicad', 'tattle_lite.kicad_pcb')
OUT = os.path.join(HERE, '..', 'assembly', 'placement.html')
TEMPLATE = os.path.join(HERE, '..', 'assembly', 'placement_template.html')
MX = 200.0  # mirror about x = 100 (board centre) for the back view


def xf(fx, fy, fa, px, py):
    a = math.radians(fa)
    return fx + px * math.cos(a) + py * math.sin(a), fy - px * math.sin(a) + py * math.cos(a)


def P(x, y):
    return round(MX - x, 3), round(y, 3)


def num(n, i=1):
    return float(n[i])


def fab_path(fp, fx, fy, fa):
    out = []
    T = lambda x, y: P(*xf(fx, fy, fa, x, y))
    for g in find(fp, 'fp_line') + find(fp, 'fp_rect') + find(fp, 'fp_poly') + find(fp, 'fp_circle'):
        if str(find1(g, 'layer')[1]) != 'B.Fab':
            continue
        k = str(g[0])
        if k == 'fp_line':
            s, e = find1(g, 'start'), find1(g, 'end')
            a, b = T(num(s), num(s, 2)), T(num(e), num(e, 2))
            out.append(f'M{a[0]} {a[1]}L{b[0]} {b[1]}')
        elif k == 'fp_rect':
            s, e = find1(g, 'start'), find1(g, 'end')
            x0, y0, x1, y1 = num(s), num(s, 2), num(e), num(e, 2)
            pts = [T(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            out.append('M' + 'L'.join(f'{x} {y}' for x, y in pts) + 'Z')
        elif k == 'fp_poly':
            pts = [T(num(q), num(q, 2)) for q in find(find1(g, 'pts'), 'xy')]
            out.append('M' + 'L'.join(f'{x} {y}' for x, y in pts) + 'Z')
        else:
            c, e = find1(g, 'center'), find1(g, 'end')
            cx, cy = T(num(c), num(c, 2))
            r = round(math.hypot(num(e) - num(c), num(e, 2) - num(c, 2)), 3)
            out.append(f'M{cx - r} {cy}a{r} {r} 0 1 0 {2 * r} 0a{r} {r} 0 1 0 {-2 * r} 0')
    return ' '.join(out)


def main():
    root = parse(open(PCB).read())
    parts = []
    for fp in find(root, 'footprint'):
        at = find1(fp, 'at')
        fx, fy = num(at), num(at, 2)
        fa = num(at, 3) if len(at) > 3 else 0.0
        props = {p[1]: p[2] for p in find(fp, 'property')}
        pads = []
        for p in find(fp, 'pad'):
            pat = find1(p, 'at')
            px, py = num(pat), num(pat, 2)
            rot = num(pat, 3) if len(pat) > 3 else 0.0  # absolute angle in the file
            sz = find1(p, 'size')
            layers = [str(l) for l in find1(p, 'layers')[1:]]
            kind, shape = str(p[2]), str(p[3])
            w, h = num(sz), num(sz, 2)
            if shape == 'custom':  # the mic's ground ring: a circle primitive
                prim = find1(find1(p, 'primitives'), 'gr_circle')
                c, e = find1(prim, 'center'), find1(prim, 'end')
                # primitive offsets are in the pad frame; pad frame = footprint frame turned by (rot - fa)
                lx, ly = xf(px, py, rot - fa, num(c), num(c, 2))
                px, py = lx, ly
                w = h = 2 * math.hypot(num(e) - num(c), num(e, 2) - num(c, 2))
                shape = 'ring'
            x, y = P(*xf(fx, fy, fa, px, py))
            cu = any(l in ('B.Cu', '*.Cu') for l in layers)
            if kind == 'np_thru_hole':
                k = 'hole'
            elif kind == 'thru_hole':
                k = 'tht'
            elif 'B.Paste' in layers:
                k = 'paste' if cu else 'pasteonly'
            else:
                k = 'cu'
            pads.append(dict(n=str(p[1]), x=x, y=y, w=round(w, 3), h=round(h, 3), r=rot, s=shape, k=k))
        x, y = P(fx, fy)
        parts.append(dict(ref=props.get('Reference', '?'), val=props.get('Value', ''), x=x, y=y,
                          side=str(find1(fp, 'layer')[1]), fab=fab_path(fp, fx, fy, fa), pads=pads))
    edge = []
    for g in find(root, 'gr_line') + find(root, 'gr_arc'):
        if str(find1(g, 'layer')[1]) != 'Edge.Cuts':
            continue
        s, e = find1(g, 'start'), find1(g, 'end')
        seg = [P(num(s), num(s, 2))]
        if str(g[0]) == 'gr_arc':
            m = find1(g, 'mid')
            seg.append(P(num(m), num(m, 2)))
        seg.append(P(num(e), num(e, 2)))
        edge.append(seg)
    data = json.dumps(dict(parts=parts, edge=edge), separators=(',', ':'))
    html = open(TEMPLATE).read().replace('/*BOARD_DATA*/null', data)
    open(OUT, 'w').write(html)
    print('wrote', os.path.relpath(OUT), f'({len(parts)} footprints)')


if __name__ == '__main__':
    main()
