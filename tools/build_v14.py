"""Build v14 from the v7 GLB: writes the v14 GLB and swaps MODEL_PAYLOAD in index.html.

  python tools/build_v14.py <v7.glb> <v14.glb> index.html
Units are metres, x east, y up, z south. Needs numpy only.
"""
import base64, json, os, re, struct, subprocess, sys, zlib
import numpy as np

SRC, DST, HTML = sys.argv[1:4]
SCALE = 200  # payload quantisation, 5 mm
MZ = 4.80

# ---------- load v7 ----------
blob = open(SRC, 'rb').read()
n = struct.unpack('<I', blob[12:16])[0]
J = json.loads(blob[20:20 + n]); BIN = blob[28 + n:]
DT = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
def acc(i):
    a = J['accessors'][i]; b = J['bufferViews'][a['bufferView']]
    k = {'SCALAR': 1, 'VEC3': 3}[a['type']]
    return np.frombuffer(BIN, DT[a['componentType']], a['count'] * k,
                         b.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)

html = open(HTML, encoding='utf8', newline='').read()
m0 = re.search(r'^const MODEL_PAYLOAD = (\{.*?\});\r?$', html, re.M)
# mesh flags and materials come from the last v7 commit, so reruns are repeatable
v7 = subprocess.run(['git', 'show', '8779fba:index.html'], cwd=os.path.dirname(os.path.abspath(HTML)), capture_output=True, check=True).stdout.decode('utf8')
OLD = json.loads(re.search(r'^const MODEL_PAYLOAD = (\{.*?\});\r?$', v7, re.M).group(1)); META = {m['name']: m for m in OLD['meshes']}

M = {}  # name -> dict(v, i, mat, meta)
def srgb(c): return [round(float(x) ** 2.2, 4) for x in c]
for nd in J['nodes']:
    if 'mesh' not in nd: continue
    assert not {'matrix', 'translation', 'rotation', 'scale'} & nd.keys(), nd
    p = J['meshes'][nd['mesh']]['primitives']; assert len(p) == 1
    name = nd['name']
    mt = json.loads(json.dumps(OLD['materials'][META[name]['mat']]))
    M[name] = dict(v=acc(p[0]['attributes']['POSITION']).astype(float), i=acc(p[0]['indices']).reshape(-1, 3).astype(int),
                   mat=mt, meta={k: v for k, v in META[name].items() if k not in ('vc', 'ic', 'mat')})
assert len(M) == 134
# v7 mixed two colour conventions. Names ending .NNN hold linear values; the rest
# hold sRGB values typed into a linear slot, which is what washed the model out.
for name, d in M.items():
    if not re.search(r'\.\d{3}$', name): d['mat']['c'][:3] = srgb(d['mat']['c'][:3])

# ---------- geometry helpers ----------
class G:
    def __init__(s): s.v, s.i = [], []
    def quad(s, a, b, c, d):
        k = len(s.v); s.v += [a, b, c, d]; s.i += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    def box(s, x0, x1, y0, y1, z0, z1):
        p = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)): s.quad(*[p[k] for k in f])
    def flat(s, x0, x1, z0, z1, y): s.quad((x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0))
    def ring(s, r, w, y0, y1):
        x0, x1, z0, z1 = r
        s.box(x0, x1, y0, y1, z0, z0 + w); s.box(x0, x1, y0, y1, z1 - w, z1)
        s.box(x0, x0 + w, y0, y1, z0 + w, z1 - w); s.box(x1 - w, x1, y0, y1, z0 + w, z1 - w)
    def holed(s, r, holes, y):
        xs = sorted({r[0], r[1], *[h[k] for h in holes for k in (0, 1)]}); zs = sorted({r[2], r[3], *[h[k] for h in holes for k in (2, 3)]})
        for a, b in zip(xs, xs[1:]):
            for c, d in zip(zs, zs[1:]):
                mx, mz = (a + b) / 2, (c + d) / 2
                if not any(h[0] < mx < h[1] and h[2] < mz < h[3] for h in holes): s.flat(a, b, c, d, y)
    def add(s, v, i): k = len(s.v); s.v += [tuple(p) for p in v]; s.i += [[a + k, b + k, c + k] for a, b, c in i]

def put(name, g, like=None, c=None, e=None, m=0.0, r=0.7, **meta):
    if like: mat = json.loads(json.dumps(M[like]['mat'] if like in M else GONE[like]['mat'])); base = dict((M.get(like) or GONE[like])['meta'])
    else: mat = dict(c=srgb(c) + [1], m=m, r=r, e=e or [0, 0, 0]); base = dict(isBOH=False, isGlass=False, isCeiling=False, isMirror=False, texType=0)
    base.update(meta); base['name'] = name; base['floor'] = name[:2]
    M[name] = dict(v=np.array(g.v, float), i=np.array(g.i, int), mat=mat, meta=base)
GONE = {}
def drop(name): GONE[name] = M.pop(name)
def swap(old, new): M[new] = M.pop(old); M[new]['meta']['name'] = new

def tray(gf, gc, r, lo, hi, cove=True):
    """Recessed tray: stepped crown, vertical sides, raised panel, cove glow."""
    x0, x1, z0, z1 = r
    gf.ring((x0 - .09, x1 + .09, z0 - .09, z1 + .09), .09, lo - .05, lo + .01)
    gf.ring(r, .02, lo, hi); gf.flat(x0, x1, z0, z1, hi)
    if cove: gc.ring((x0 + .03, x1 - .03, z0 + .03, z1 - .03), .16, hi - .09, hi - .05)
    gf.ring((x0 + .55, x1 - .55, z0 + .55, z1 - .55), .05, hi - .03, hi)

# ---------- walls, doors and elevators from the general arrangement plans ----------
# plan_geometry.json holds footprints traced from GA-200-01 (mezzanine) and the v7 walls
# checked against GA-100-01 (first floor). v7 lost every wall that formed a closed loop.
def load(f): return json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)))
up = lambda fl, x, z: 1.6 if fl == '1F' and x < -13 and z > -9 else 0.0   # the west elevator hall is at the stair landing level
PLAN = load('plan_geometry.json'); TOP = {'MZ': 8.80, '1F': 4.50}; BASE = {'MZ': MZ, '1F': 0.0}
def prism(g, polys, y0, y1):
    for p in polys:
        q = np.array(p['v']).reshape(-1, 2); n_ = len(q); t = np.array(p['t']).reshape(-1, 3)
        a, b, c = q[t[:, 0]], q[t[:, 1]], q[t[:, 2]]; flip = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) > 0
        t[flip] = t[flip][:, ::-1]                                   # caps face up
        g.add([(x, y1, z) for x, z in q], t)
        if y0 is None: continue
        g.add([(x, y0, z) for x, z in q], t[:, ::-1]); k = 0
        for m, cnt in enumerate(p['r']):
            o = q[k:k + cnt]; k += cnt; e = np.roll(o, -1, 0); ccw = (o[:, 0] * e[:, 1] - e[:, 0] * o[:, 1]).sum() > 0
            for (x, z), (u, w) in zip(o, e):
                if ccw != (m == 0): (x, z), (u, w) = (u, w), (x, z)
                g.quad((x, y0, z), (x, y1, z), (u, y1, w), (u, y0, w))
for fl, pl in PLAN.items():
    y0, y1 = BASE[fl], TOP[fl]
    hd, leaf, trim, lift, frame, cars = G(), G(), G(), G(), G(), G()
    for tag, key in (('Public', 'public'), ('BOH', 'boh')):
        g = G(); prism(g, pl[key], y0, y1); n_ = f'{fl}_Walls_Interior_{tag}'
        if tag == 'Public':                                          # wall over each elevator opening
            for x0, x1, z0, z1, _ in pl['lifts']: g.box(x0, x1, y0 + 2.34 + up(fl, x0, z0), y1, z0, z1)
        put(n_, g, n_)
    for x0, x1, z0, z1, s in pl['lifts']:
        ye = y0 + up(fl, x0, z0)
        zm = (z0 + z1) / 2; m_ = (x0 + x1) / 2
        lift.box(x0, m_ - .006, ye + .01, ye + 2.30, zm - .02, zm + .02); lift.box(m_ + .006, x1, ye + .01, ye + 2.30, zm - .02, zm + .02)
        a, b_ = z0 - .015, z1 + .015
        frame.box(x0, x0 + .05, ye, ye + 2.34, a, b_); frame.box(x1 - .05, x1, ye, ye + 2.34, a, b_); frame.box(x0 + .05, x1 - .05, ye + 2.29, ye + 2.34, a, b_)
        c0, c1 = (z0 - 1.55, z0 - .12) if s > 0 else (z1 + .12, z1 + 1.55); cars.box(m_ - .84, m_ + .84, ye + .02, ye + 2.45, c0, c1)
    for d in pl['doors']:
        ax, a = d['ax'], d['a']; lo, hi = sorted((d['h'][ax], d['k'][ax]))
        def b(g, u0, u1, v0, v1, p, q): g.box(u0, u1, p, q, v0, v1) if ax == 0 else g.box(v0, v1, p, q, u0, u1)
        b(hd, lo, hi, *a, 7.40, 8.80); b(trim, lo, hi, a[0] - .015, a[1] + .015, 7.34, 7.40)
        b(trim, lo, lo + .04, a[0] - .015, a[1] + .015, MZ, 7.34); b(trim, hi - .04, hi, a[0] - .015, a[1] + .015, MZ, 7.34)
        L_ = (hi - lo) / (2 if d['dbl'] else 1) - .05; face = a[1] if d['s'] > 0 else a[0]
        for hinge, sg in ((d['h'][ax], np.sign(d['k'][ax] - d['h'][ax])),) + (((d['k'][ax], np.sign(d['h'][ax] - d['k'][ax])),) if d['dbl'] else ()):
            u0, u1 = sorted((hinge + sg * .04, hinge + sg * .085)); v0, v1 = sorted((face, face + d['s'] * L_)); b(leaf, u0, u1, v0, v1, 4.815, 7.33)
    if pl['doors']: put('MZ_Door_Headers', hd, 'MZ_Door_Headers'); put('MZ_Doors__Wood_Door', leaf, 'MZ_Doors__Wood_Door'); put('MZ_Doors__Bronze', trim, 'MZ_Doors__Bronze')
    if fl == '1F':                                                   # single car beside the Concierge
        v = M['1F_Elevators']['v']; x = v[(v[:, 0] > 18.8) & (v[:, 2] > -3)]; cars.box(x[:, 0].min(), x[:, 0].max(), .02, 2.45, x[:, 2].min(), x[:, 2].max())
    put(f'{fl}_Elevators', cars, f'{fl}_Elevators'); g = G(); prism(g, pl['shaft'], None, y0 + .012); put(f'{fl}_Elevators__Pit', g, c=(.16, .16, .17))
    put(f'{fl}_Elevators__Doors', lift, c=(.50, .44, .34) if fl == '1F' else (.27, .21, .17), m=.5, r=.4); put(f'{fl}_Elevators__Frames', frame, c=(.36, .40, .40), r=.25)
drop('MZ_Arch_Grand_Ballroom_SE_Wall')                               # was a solid 1 m block; now a wall face with storage behind

# ---------- v7 "furniture" that was really door leaves, door swings, window frames or stair treads ----------
def parts(v, i):
    q, inv = np.unique(np.round(v, 3), axis=0, return_inverse=True); t = inv.reshape(-1)[i]; l = np.arange(len(q))
    while True:                                                      # label = lowest vertex id in each connected piece
        m = l.copy(); lo = l[t].min(1)
        for k in range(3): np.minimum.at(m, t[:, k], lo)
        if (m == l).all(): return q, t, l
        l = m
REAL = [(-13.0, -27.2, 12.7, -14.5), (-13.0, 2.3, 8.8, 23.8), (23.9, -30.3, 30.6, -17.4), (18.8, 6.3, 25.4, 18.4), (25.4, 2.5, 30.6, 18.5), (18.9, 21.6, 30.6, 30.3)]  # rooms with loose furniture, mezzanine
SWING = [(-4.3, -15.8, -2.4, -14.8), (-2.2, -15.8, -.8, -14.6), (-18.5, -4.4, -17.4, -3.4), (22.3, -6.2, 23.95, -3.0), (-6.25, 21.9, -4.1, 23.0), (4.1, 21.9, 6.25, 23.0), (-6.0, 25.8, -4.4, 27.2), (4.4, 25.8, 6.0, 27.2)]
BOH1 = [(18.7, -31, 32, -7.6), (18.8, -2.6, 32, 31)]
cut = 0
for n_ in [k for k in M if '_Furniture_' in k or '_Restroom_' in k]:
    q, t, l = parts(M[n_]['v'], M[n_]['i']); keep = np.ones(len(t), bool)
    for c in np.unique(l):
        p = q[l == c]; lo, hi = p.min(0), p.max(0); (x, _, z), (dx, dy, dz) = (lo + hi) / 2, hi - lo
        s, L_ = sorted((dx, dz)); inside = lambda rs: any(a < x < c_ and b < z < d for a, b, c_, d in rs)
        bad = x > 30.65 or x < -30.25 or abs(z) > 29.4 and n_[:2] == '1F'
        if '_Furniture_' in n_: bad |= (s < .13 and L_ > .7 and .4 < dy < .9) or s > 3 or (not inside(REAL) if n_[:2] == 'MZ' else inside(SWING + BOH1))
        if bad: keep[l[t[:, 0]] == c] = False; cut += 1
    M[n_]['v'], M[n_]['i'] = q, t[keep]
    if not keep.any(): drop(n_)
print('misread furniture removed', cut)
# doors with no public room on either side go with the back-of-house walls, so Hide BOH hides them too
def on_public(fl, x, z):
    for n_, polys in PLAN[fl]['floors'].items():
        if 'BackOf' in n_: continue
        for p in polys:
            t = np.array(p['v']).reshape(-1, 2)[np.array(p['t']).reshape(-1, 3)]; e = np.roll(t, -1, 1) - t; d = np.array([x, z]) - t
            c = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]
            if ((c >= 0).all(1) | (c <= 0).all(1)).any(): return True
    return False
for n_ in ('MZ_Door_Headers', 'MZ_Doors__Wood_Door', 'MZ_Doors__Bronze', '1F_Door_Headers', '1F_Doors__Wood_Door', '1F_Doors__Bronze'):
    q, t, l = parts(M[n_]['v'], M[n_]['i']); hid = np.zeros(len(t), bool)
    for c in np.unique(l):
        p = q[l == c]; x, _, z = (p.min(0) + p.max(0)) / 2; r_ = .45 if 'Headers' in n_ else .75
        if not any(on_public(n_[:2], x + a, z + b) for a, b in ((0, 0), (r_, 0), (-r_, 0), (0, r_), (0, -r_))): hid[l[t[:, 0]] == c] = True
    g = G(); g.add(q, t[hid]); put(n_ + '_BOH', g, n_, isBOH=True); M[n_]['v'], M[n_]['i'] = q, t[~hid]

# ---------- ceilings: bay count from GA-210-02, GA-220-01, GA-230-04 ----------
CREAM, COVE = 'MZ_Ceiling_Empire_Ballroom__Frame', 'MZ_Ceiling_Empire_Ballroom__Cove'
EMP, GRD = (-13.06, 12.78, -26.97, -14.40), (-13.09, 8.90, 2.30, 23.80)
AIR_E, AIR_X, AIR_Z = 0.53, -2.47, 13.30
ET = [(-11.8, -0.75, -25.7, -15.7), (1.8, 11.5, -25.7, -15.7)]
GT = [(a, b, c, d) for a, b in ((-11.9, -3.65), (-1.3, 7.7)) for c, d in ((3.5, 12.1), (14.5, 22.6))]
def black(rs, y):
    g = G()
    for x0, x1, z0, z1 in rs:
        g.box(x0 + .7, x1 - .7, y - .02, y, z0 + .34, z0 + .42); g.box(x0 + .7, x1 - .7, y - .02, y, z1 - .42, z1 - .34)
        g.box(x0 + .34, x0 + .42, y - .02, y, z0 + .7, z1 - .7); g.box(x1 - .42, x1 - .34, y - .02, y, z0 + .7, z1 - .7)
    return g
for tag, room, trays in (('Empire', EMP, ET), ('Grand', GRD, GT)):
    f, c = G(), G(); f.holed(room, trays, 8.40)
    for t in trays: tray(f, c, t, 8.40, 8.78)
    put(f'MZ_Ceiling_{tag}_Ballroom__Frame', f, CREAM); put(f'MZ_Ceiling_{tag}_Ballroom__Cove', c, COVE)
    put(f'MZ_Ceiling_{tag}_Ballroom__Diffuser', black(trays, 8.77), 'MZ_Ceiling_Empire_Ballroom__Diffuser')
g = G(); g.box(AIR_E - .06, AIR_E + .06, 8.36, 8.41, EMP[2], EMP[3]); put('MZ_Ceiling_Empire_Ballroom__Tracks', g, 'MZ_Ceiling_Grand_Ballroom__Tracks')
g = G(); g.box(AIR_X - .06, AIR_X + .06, 8.36, 8.41, GRD[2], GRD[3]); g.box(GRD[0], GRD[1], 8.36, 8.41, AIR_Z - .06, AIR_Z + .06)
put('MZ_Ceiling_Grand_Ballroom__Tracks', g, 'MZ_Ceiling_Grand_Ballroom__Tracks')

# suites: PROPOSED light positions scaled off GA-230-04, standing in for the existing ones (3/16" = 1'-0", 33.22 px/m at 54 dpi)
K = 33.22
sx = lambda p: 18.84 + (p - 297) / K
sz = lambda p: 6.20 + (p - 300) / K
rx = lambda p: 30.60 + (p - 1262) / K
rz = lambda p: -30.12 + (p - 215) / K
box_s = lambda a, b, c, d: (sx(a), sx(b), sz(c), sz(d))
box_r = lambda a, b, c, d: (rx(a), rx(b), rz(c), rz(d))
SUITE = {
    'M': ((17.4, 25.3, 6.1, 18.4), [box_s(330, 470, *y) for y in ((333, 430), (448, 563), (581, 684))]),
    'V': ((24.0, 31.1, 2.1, 19.2), [box_s(542, 667, *y) for y in ((205, 287), (324, 421), (457, 523))]),
    'R': ((23.8, 30.4, -30.1, -17.2), [box_r(1112, 1256, *y) for y in ((224, 318), (355, 452), (488, 585))]),
    'A': ((16.6, 30.4, 21.8, 30.5), [box_s(*x, *y) for x in ((319, 455), (536, 672)) for y in ((878, 946), (959, 990), (1003, 1071))]),
}
f, dummy = G(), G()
for room, trays in SUITE.values():
    f.holed(room, trays, 8.50)
    for t in trays:
        if t[3] - t[2] < 1.2: f.ring(t, .03, 8.5, 8.7); f.flat(*t, 8.7)
        else: tray(f, dummy, t, 8.50, 8.78, cove=False)
put('MZ_Ceiling_Suites', f, 'MZ_Ceiling_Suites')
HANG_S = [(sx(400), sz(y)) for y in (381, 505, 632)] + \
         [(rx(1184), rz(y)) for y in (271, 403, 537)] + [(sx(x), sz(y)) for x in (387, 603) for y in (912, 1037)]

# Barclay Salon: 2 x 3 trays, one rectangular crystal ring each (photos B2, B13, B14)
SR = (-3.9, 9.2, -29.8, -13.2)
ST = [(a, b, c, d) for a, b in ((-1.55, 3.10), (4.00, 8.65)) for c, d in ((-29.5, -25.2), (-24.1, -20.1), (-19.0, -15.0))]
f = G(); f.holed(SR, ST, 4.20)
for t in ST: tray(f, dummy, t, 4.20, 4.47, cove=False)
put('1F_Ceiling_Barclay_Salon', f, '1F_Ceiling_Barclay_Salon')
fr, cr, bu = G(), G(), G()
for x0, x1, z0, z1 in ST:
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; r = (cx - 1.6, cx + 1.6, cz - .7, cz + .7)
    cr.ring(r, .17, 3.52, 3.72); fr.ring((r[0] - .01, r[1] + .01, r[2] - .01, r[3] + .01), .19, 3.72, 3.75)
    bu.ring((r[0] + .05, r[1] - .05, r[2] + .05, r[3] - .05), .06, 3.50, 3.52)
    for dx in (-1.5, 0, 1.5):
        for dz in (-.61, .61): fr.box(cx + dx - .012, cx + dx + .012, 3.75, 4.47, cz + dz - .012, cz + dz + .012)
P = '1F_Arch_Barclay_Salon_Chandeliers__'
put(P + 'Bronze_Polished.003', fr, P + 'Bronze_Polished.003'); put(P + 'Crystal_Glow.003', cr, P + 'Crystal_Glow.003'); put(P + 'Warm_Bulb.003', bu, P + 'Warm_Bulb.003')

# Concierge: painted tray ceiling (photos 01-03); v7 had none
f = G(); t = (14.3, 17.4, -1.3, 7.9); f.holed((13.15, 18.5, -2.5, 9.4), [t], 3.95); tray(f, dummy, t, 3.95, 4.38, cove=False)
for z in (0.2, 6.4): f.box(14.9, 16.8, 4.36, 4.375, z - .03, z + .03)
put('1F_Ceiling_Concierge_Tray', f, '1F_Ceiling_Barclay_Salon')

# ---------- re-hang chandeliers by cloning one v7 fixture ----------
def rehang(names, centre, radius, at, scale=1.0, top=None):
    for name in names:
        d = M[name]; t = d['v'][d['i']]; cc = t.mean(1)
        sel = t[(np.hypot(cc[:, 0] - centre[0], cc[:, 2] - centre[1]) < radius)]
        assert len(sel), name
        g = G()
        for x, z in at:
            q = sel.copy(); q[..., 0] = (q[..., 0] - centre[0]) * scale + x; q[..., 2] = (q[..., 2] - centre[1]) * scale + z
            q[..., 1] = top - (top - q[..., 1]) * scale
            g.v += [tuple(p) for p in q.reshape(-1, 3)]
        g.i = np.arange(len(g.v)).reshape(-1, 3).tolist()
        put(name, g, name)
HANG_G = [(x0 + (x1 - x0) * a, z0 + (z1 - z0) * b) for x0, x1, z0, z1 in GT for a in (.27, .73) for b in (.27, .73)]
rehang([k for k in M if 'Grand_Ballroom_Chandeliers' in k], (-2.15, 7.60), 1.3, HANG_G, .78, 8.78)
rehang([k for k in M if 'Suites_Chandeliers' in k], (21.30, 9.20), 1.2, HANG_S, 1.0, 8.78)

# ---------- ballroom mirror bays and crystal sconces on every flat wall run ----------
walls = [k for k in M if re.search(r'MZ_(Walls|Door|Arch_Ballroom_Doors|Arch_Grand_Ballroom_SE)', k)]
T = np.concatenate([M[k]['v'][M[k]['i']] for k in walls])
def cast(o, d, y):
    a = T[:, 0]; e1 = T[:, 1] - a; e2 = T[:, 2] - a; d = np.array(d, float); o = np.array([o[0], y, o[1]])
    h = np.cross(d, e2); det = (e1 * h).sum(1); ok = abs(det) > 1e-9; det = np.where(ok, det, 1)
    s = o - a; u = (s * h).sum(1) / det; q = np.cross(s, e1); w = (q @ d) / det; t = (e2 * q).sum(1) / det
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > .05)
    return t[hit].min() if hit.any() else 99.
glass, brass, crys, bulb = {}, G(), G(), G(); COUNT = {}
for tag, (x0, x1, z0, z1) in (('Empire', EMP), ('Grand', GRD)):
    gg = glass[tag] = G(); cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    for side, ax, sgn, half in (('N', 2, -1, (z1 - z0) / 2), ('S', 2, 1, (z1 - z0) / 2), ('W', 0, -1, (x1 - x0) / 2), ('E', 0, 1, (x1 - x0) / 2)):
        lo, hi = (x0, x1) if ax == 2 else (z0, z1)
        for k in range(int(np.ceil((lo + .8) / 2.2)), int(np.floor((hi - .8) / 2.2)) + 1):
            u = k * 2.2; d = (0, 0, sgn) if ax == 2 else (sgn, 0, 0)
            hits = [cast(((u + o, cz) if ax == 2 else (cx, u + o)), d, y) for o in (-.42, 0, .42) for y in (5.2, 6.4, 8.0)]
            if max(hits) - min(hits) > .03 or abs(hits[0] - half) > .75: continue   # door, recess or missing wall
            if tag == 'Grand' and side == 'W': continue                              # stage drapery wall
            face = (cz if ax == 2 else cx) + sgn * hits[0]
            def b(g, a0, a1, yy0, yy1, d0, d1):
                p, q = sorted((face - sgn * d0, face - sgn * d1))
                g.box(u + a0, u + a1, yy0, yy1, p, q) if ax == 2 else g.box(p, q, yy0, yy1, u + a0, u + a1)
            b(gg, -.30, .30, 5.80, 8.15, .012, .03)
            b(brass, -.05, .05, 6.42, 6.62, .03, .06)
            for a in (-.17, 0, .17):
                b(brass, a - .012, a + .012, 6.52, 6.55, .06, .20); b(crys, a - .035, a + .035, 6.44, 6.50, .15, .23)
                b(crys, a - .012, a + .012, 6.55, 6.68, .175, .20); b(bulb, a - .014, a + .014, 6.68, 6.75, .173, .202)
            COUNT[tag + side] = COUNT.get(tag + side, 0) + 1
for tag in glass: put(f'MZ_Arch_{tag}_Ballroom_Details__Mirrors', glass[tag], f'MZ_Arch_{tag}_Ballroom_Details__Mirrors')
Q = 'MZ_Arch_Grand_Ballroom_Chandeliers__'
print('mirror bays', COUNT)

# suite wall sconces at the GA-230-04 wall-light points
for x, z, s in [(sx(300), sz(439), 1), (sx(496), sz(439), -1), (sx(300), sz(573), 1), (sx(502), sz(573), -1), (sx(531), sz(306), 1), (sx(676), sz(306), -1),
                (sx(531), sz(439), 1), (sx(676), sz(439), -1), (rx(1108), rz(336), 1), (rx(1258), rz(336), -1), (rx(1108), rz(470), 1), (rx(1258), rz(470), -1)]:
    # snap to the modelled wall or pier face; piers sit up to ~0.8 m off the plan position
    gap, _, z = min((abs(cast((x + s, z + o), (-s, 0, 0), 6.6) - 1) + abs(o) * .05, abs(o), z + o) for o in np.arange(-.9, .91, .15))
    gap = cast((x + s, z), (-s, 0, 0), 6.6) - 1; assert abs(gap) < .5, (x, z, gap); x -= s * gap
    brass.box(x, x + s * .03, 6.45, 6.75, z - .04, z + .04)
    for o in (-.09, .09): brass.box(x, x + s * .12, 6.55, 6.57, z + o - .01, z + o + .01); crys.box(x + s * .09, x + s * .13, 6.57, 6.68, z + o - .02, z + o + .02); bulb.box(x + s * .10, x + s * .12, 6.68, 6.74, z + o - .01, z + o + .01)
put('MZ_Arch_Wall_Sconces__Bronze', brass, Q + 'Bronze_Polished.002'); put('MZ_Arch_Wall_Sconces__Crystal', crys, Q + 'Crystal_Glow.002'); put('MZ_Arch_Wall_Sconces__Bulb', bulb, Q + 'Warm_Bulb.002')

# ---------- lobby piano is an upright (Lobby photos 08 and 09) ----------
p, k, w = G(), G(), G(); x, z = 3.55, 3.45
p.box(x, x + 1.50, .08, 1.24, z, z + .36); p.box(x - .02, x + 1.52, 1.24, 1.28, z - .02, z + .40)
p.box(x, x + 1.50, .60, .72, z + .36, z + .66); p.box(x, x + .08, 0, .60, z + .56, z + .66); p.box(x + 1.42, x + 1.50, 0, .60, z + .56, z + .66); p.box(x, x + 1.50, 0, .10, z, z + .40)
p.box(x + .35, x + 1.15, .44, .52, z + .95, z + 1.30)
for a in (.38, 1.08):
    for b_ in (.97, 1.24): p.box(x + a, x + a + .04, 0, .44, z + b_, z + b_ + .04)
w.box(x + .10, x + 1.40, .72, .735, z + .44, z + .62)
for a in (.68, .76, .84): k.box(x + a - .02, x + a + .02, .06, .08, z + .40, z + .50)
R = '1F_Arch_Lobby_Piano__'
put(R + 'Piano_Black.001', p, R + 'Piano_Black.001'); put(R + 'Brass_Handrail.002', k, R + 'Brass_Handrail.002'); put(R + 'Plaster_Cream.003', w, R + 'Plaster_Cream.003')

# ---------- first-floor furniture: plan GA-100-01 plus the Dec 14, 2026 lobby and Concierge photos ----------
def take(n_, pred):
    """Remove the connected pieces of a mesh that match pred(cx, cz, short, long); return their points."""
    q, t, l = parts(np.round(M[n_]['v'] * 200) / 200, M[n_]['i']); keep = np.ones(len(t), bool); out = []   # same 5 mm grid as the viewer
    for c in np.unique(l):
        p = q[l == c]; lo, hi = p.min(0), p.max(0); s, L_ = sorted((hi[0] - lo[0], hi[2] - lo[2]))
        if pred((lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2, s, L_): keep[l[t[:, 0]] == c] = False; out.append(p)
    M[n_]['v'], M[n_]['i'] = q, t[keep]
    if not keep.any(): drop(n_)
    return out
def outline(p):                                                      # convex outline of a piece in plan
    p = sorted({(round(a, 3), round(b, 3)) for a, _, b in p}); h = []
    for seq in (p, p[::-1]):
        k = []
        for w in seq:
            while len(k) > 1 and (k[-1][0] - k[-2][0]) * (w[1] - k[-2][1]) - (k[-1][1] - k[-2][1]) * (w[0] - k[-2][0]) <= 0: k.pop()
            k.append(w)
        h += k[:-1]
    return h
def solid(g, h, y0, y1):                                             # convex outline -> closed prism
    n_ = len(h)
    for (a, b), (c, d) in zip(h, h[1:] + h[:1]): g.quad((a, y0, b), (a, y1, b), (c, y1, d), (c, y0, d))
    g.add([(a, y1, b) for a, b in h], [[0, k + 1, k] for k in range(1, n_ - 1)]); g.add([(a, y0, b) for a, b in h], [[0, k, k + 1] for k in range(1, n_ - 1)])
def table(g, h, top):
    x, z = np.mean(h, 0); solid(g, h, top - .04, top); g.box(x - .04, x + .04, .03, top - .04, z - .04, z + .04); g.box(x - .2, x + .2, 0, .03, z - .2, z + .2)
def chair(seat, leg, x, z, face, sh=.47, w=.56, bh=1.02):           # face = direction the sitter looks: n, s, e, w
    def b(g, a0, a1, y0, y1, d0, d1):                                # a = across, d = depth (front positive)
        k = -1 if face in 'nw' else 1; d0, d1 = sorted((k * d0, k * d1))
        g.box(x + a0, x + a1, y0, y1, z + d0, z + d1) if face in 'ns' else g.box(x + d0, x + d1, y0, y1, z + a0, z + a1)
    h = w / 2; b(seat, -h, h, sh - .12, sh, -.26, .28); b(seat, -h, h, sh, bh, -.33, -.22)
    for a in (-h, h - .06): b(seat, a, a + .06, sh, sh + .2, -.24, .06)
    for a in (-h + .02, h - .07):
        for d in (-.27, .2): b(leg, a, a + .05, 0, sh - .12, d, d + .05)
FAB, BAK, LEA, TAB = ('1F_Furniture_Seating__Upholstery_Fabric', '1F_Furniture_Seating__Upholstery_Back', '1F_Furniture_Seating__Leather', '1F_Furniture_Tables')
def within(*rs): return lambda x, z, s, L_: any(a < x < b and c < z < d for a, b, c, d in rs)
wood, uph, stone, cog, blk, legs = (G() for _ in range(6))
# two ramps had been read as benches
assert len(take(FAB, lambda x, z, s, L_: L_ > 4 and x > -20)) == 2
# tables that had been read as seat cushions, and wall banquettes that had been read as tables
SQ = [(-29.4, z) for z in (7.3, 8.6, 11.3, 12.6, 15.2, 16.5)] + [(-27.1, z) for z in (9.7, 10.8, 12.0, 13.1, 14.2)] + [(-27.0, 6.9), (-24.3, 6.9), (-24.6, 10.3), (-24.6, 13.7)]
SQ += [(-17.8, z) for z in (7.3, 8.2, 9.0, 11.0, 11.6, 12.5, 13.1, 15.3, 16.2, 17.0)] + [(-15.4, 18.0), (-15.0, 10.0), (-15.0, 14.0), (-5.4, 9.5), (-5.2, 12.0), (-5.4, 14.5)]
near = lambda pts: lambda x, z, s, L_: s >= .54 and L_ < 1 and any(abs(x - a) < .16 and abs(z - b) < .16 for a, b in pts)
got = take(FAB, near(SQ)); print('tables recovered', len(got), 'of', len(SQ)); assert len(got) == len(SQ)
for p in got: table(wood, outline(p), .74)
got = take(LEA, near([(a, b) for a in (-1.5, 1.4) for b in (7.8, 16.1)])); assert len(got) == 4
for p in got: table(wood, outline(p), .45)
take(TAB, within((-18.8, -17.93, 6.6, 17.8)))
for a, b in ((6.72, 9.63), (10.33, 13.65), (14.65, 17.67)): uph.box(-18.72, -18.1, 0, .45, a, b); uph.box(-18.72, -18.58, .45, 1.0, a, b)
for n_ in (TAB, LEA): take(n_, lambda x, z, s, L_: s < .15 and L_ > 1.1 and -4.7 < x < -4.4 and z < -14)   # plan lines behind the Salon
# consoles and credenzas that had been read as strips of upholstery
for r_, top in (((5.4, 6.05, 7.1, 9.7), .80), ((5.4, 6.05, 14.4, 16.9), .80), ((-.9, 1.3, -12.9, -12.0), .85), ((6.4, 8.8, -12.9, -11.9), .85), ((-26.2, -25.5, 18.5, 21.0), .85), ((18.2, 18.75, 18.9, 21.1), .85)):
    p = np.vstack([w_ for n_ in (FAB, BAK, LEA) if n_ in M for w_ in take(n_, within(r_))]); (x0, _, z0), (x1, _, z1) = p.min(0), p.max(0)
    wood.box(x0 + .02, x1 - .02, 0, top - .04, z0 + .02, z1 - .02); wood.box(x0, x1, top - .04, top, z0, z1)
# lobby east wall: console between two leather wing chairs (lobby photos 02, 03)
for n_ in (FAB, BAK): take(n_, within((11.9, 13.1, -2.8, 1.75)))
wood.box(12.44, 12.92, 0, .88, -1.34, .60); wood.box(12.40, 12.94, .88, .92, -1.38, .64)
for z in (-1.95, 1.2): chair(cog, legs, 12.45, z, 'w', w=.68, bh=1.12)
# lobby banquette: back-to-back oval centred on its rug (lobby photos 02, 12)
BX, BZ, BW, BL = 7.59, -6.25, .92, .93
def oval(w, l_): return [(BX + w * np.cos(t), BZ + (l_ if np.sin(t) >= 0 else -l_) + w * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 41)[:-1]]
for n_ in ('Leather_Black.001', 'Wood_Walnut_Dark.002'): GONE['b' + n_] = M['1F_Arch_Lobby_Banquette__' + n_]
le, wd = G(), G(); solid(wd, oval(BW - .1, BL)[::-1], 0, .16); solid(le, oval(BW, BL)[::-1], .16, .46)
le.box(BX - .13, BX + .13, .46, 1.06, BZ - BL, BZ + BL)
for s in (-1, 1): c = BZ + s * BL; le.box(BX - .62, BX + .62, .46, 1.06, c - .09, c + .09); le.box(BX - BW, BX + BW, .46, .68, c - .07, c + .07); wd.box(BX - BW - .01, BX + BW + .01, .68, .71, c - .08, c + .08)
wd.box(BX - .15, BX + .15, 1.06, 1.09, BZ - BL - .1, BZ + BL + .1)
for n_, g in (('Leather_Black.001', le), ('Wood_Walnut_Dark.002', wd)): put('1F_Arch_Lobby_Banquette__' + n_, g, '1F_Arch_Lobby_Banquette__' + n_)

# ---------- Concierge (GA-100-01; Concierge photos 01-03; lobby photo 03 for the lit bookcase) ----------
for n_ in (FAB, BAK, LEA, TAB):
    if n_ in M: take(n_, within((13.1, 18.75, -2.66, 9.42)))
N_, S_, E1, E2, W1, W2 = -2.56, 9.43, 18.27, 18.76, 13.12, 13.39      # wall faces
DW, DP, BR = G(), G(), G()                                            # dark wood, damask, brass
def face(g, ax, at, s, a0, a1, y0, y1, d0, d1):                      # box standing d0..d1 proud of a wall face
    p, q = sorted((at + s * d0, at + s * d1)); g.box(p, q, y0, y1, a0, a1) if ax == 'x' else g.box(a0, a1, y0, y1, p, q)
def wains(ax, at, s, a0, a1):
    face(DW, ax, at, s, a0, a1, 0, .90, .002, .03); face(DW, ax, at, s, a0, a1, 0, .14, .03, .045); face(DW, ax, at, s, a0, a1, .90, .95, .002, .055)
    n_ = max(1, round((a1 - a0) / .62)); w = (a1 - a0) / n_
    for k in range(n_):
        u0, u1 = a0 + k * w + .07, a0 + (k + 1) * w - .07
        for r_ in ((u0, u1, .24, .27), (u0, u1, .79, .82), (u0, u0 + .03, .27, .79), (u1 - .03, u1, .27, .79)): face(DW, ax, at, s, *r_, .03, .045)
def damask(ax, at, s, a0, a1, y1, n_):
    wains(ax, at, s, a0, a1); face(DP, ax, at, s, a0, a1, .95, y1, .002, .03)
    for k in range(n_ + 1): u = a0 + (a1 - a0) * k / n_; u = min(max(u, a0 + .008), a1 - .008); face(BR, ax, at, s, u - .008, u + .008, .95, y1, .03, .037)
    face(BR, ax, at, s, a0, a1, .95, .965, .03, .037); face(BR, ax, at, s, a0, a1, y1 - .015, y1, .03, .037)
damask('x', W1, 1, -1.86, 1.55, 3.92, 3); damask('x', E1, -1, -2.02, 2.28, 3.92, 4); damask('z', N_, 1, 13.68, 18.02, 2.95, 5); damask('x', W2, 1, 6.42, S_, 3.92, 3)
wains('x', E2, -1, 6.42, S_); wains('z', S_, -1, W2, 14.96); wains('z', S_, -1, 16.02, E2)
for x0, x1, z0, z1 in ((13.12, 13.68, N_, -1.86), (18.02, 18.27, N_, -2.02), (13.12, 13.78, 1.55, 2.33), (13.39, 13.78, 5.60, 6.42), (18.23, 18.76, 5.60, 6.42)):
    DW.box(x0, x1, 0, 3.92, z0, z1); DW.box(x0 - .015, x1 + .015, 0, .16, z0 - .015, z1 + .015)
put('1F_Concierge_Wainscot', DW, '1F_Concierge_Wainscot'); put('1F_Arch_Concierge_Blue_Panels', DP, '1F_Arch_Concierge_Blue_Panels'); put('1F_Arch_Concierge_Panel_Trim__Brass', BR, c=(.66, .50, .26), m=.7, r=.35)
v_ = M['1F_Arch_Concierge_Portal']['v']; v_[v_[:, 1] > 4.45, 1] = 4.48   # was coplanar with the wall tops
dh = G(); dh.box(14.96, 16.02, 2.71, 4.49, 9.405, 9.43); put('1F_Walls_Interior_Public_Concierge_Header', dh, c=(.57, .56, .68))
# lit bookcase in the east recess
bw, bg = G(), G(); a, b = 2.33, 5.60; bw.box(18.34, 18.75, 0, .86, a, b); bw.box(18.30, 18.75, .86, .90, a, b); bw.box(18.72, 18.75, .90, 3.62, a, b); bw.box(18.36, 18.75, 3.62, 3.92, a, b)
for k in range(5): z = a + (b - a - .06) * k / 4; bw.box(18.38, 18.72, .90, 3.62, z, z + .06)
for k in range(1, 5): bw.box(18.39, 18.72, .90 + .544 * k - .02, .90 + .544 * k + .02, a, b)
for k in range(5): bg.box(18.705, 18.715, .93 + .544 * k, 1.41 + .544 * k, a + .06, b - .06)
put('1F_Arch_Concierge_Bookcase__Wood', bw, '1F_Arch_Concierge_Bookcase__Wood'); put('1F_Arch_Concierge_Bookcase__Glow', bg, '1F_Arch_Concierge_Bookcase__Glow')
# one arched screen line in two halves with an opening between them (photo 02)
sw, sg = G(), G(); SZ, WI = 6.01, 1.62
def hexa(g, x0, x1, y0, ya, yb, z0, z1, t=None):                     # sloped top ya -> yb; t = thickness of a sloped rail
    la, lb = (y0, y0) if t is None else (ya - t, yb - t); A, B, C, D = (x0, la), (x0, ya), (x1, yb), (x1, lb)
    for z, q in ((z0, (A, B, C, D)), (z1, (D, C, B, A))): g.quad(*[(x, y, z) for x, y in q])
    for p, q in ((A, B), (B, C), (C, D), (D, A)): g.quad((*p, z0), (*p, z1), (*q, z1), (*q, z0))
for e, s in ((13.78, 1), (18.23, -1)):                               # e = end at the pilaster, s = towards the opening
    X = lambda d: e + s * d
    def sb(g, d0, d1, y0, y1, w): x0, x1 = sorted((X(d0), X(d1))); g.box(x0, x1, y0, y1, SZ - w, SZ + w)
    sb(sw, 0, WI, 0, .90, .04); sb(sw, 0, WI, 0, .14, .055); sb(sw, 0, WI, .90, .96, .055); sb(sw, 0, .08, .96, 1.95, .05); sb(sw, WI - .10, WI, 0, 1.52, .055); sb(sw, WI - .12, WI + .02, 1.52, 1.56, .07); sb(sw, .80, .84, .96, 1.93, .035); sb(sw, 0, .84, 1.93, 1.99, .05)
    for p0, p1 in ((.12, .74), (.86, 1.46)):
        for r_ in ((p0, p1, .24, .27), (p0, p1, .75, .78), (p0, p0 + .03, .27, .75), (p1 - .03, p1, .27, .75)): sb(sw, *r_, .055)
    sb(sg, .08, .80, .96, 1.93, .008); U = np.linspace(.84, WI - .06, 11); H = 1.50 + .46 * np.sqrt(np.clip(1 - ((U - .84) / (WI - .90)) ** 2, 0, 1))
    for u0, u1, h0, h1 in zip(U, U[1:], H, H[1:]):
        x0, x1, ya, yb = (X(u0), X(u1), h0, h1) if s > 0 else (X(u1), X(u0), h1, h0)
        hexa(sw, x0, x1, 0, ya + .03, yb + .03, SZ - .05, SZ + .05, .06)
        if u1 < WI - .1: hexa(sg, x0, x1, .96, ya - .03, yb - .03, SZ - .008, SZ + .008)
put('1F_Arch_Concierge_Screens__Wood_Walnut_Dark.001', sw, '1F_Arch_Concierge_Screens__Wood_Walnut_Dark.001'); put('1F_Arch_Concierge_Screens__Frosted_Glass.001', sg, '1F_Arch_Concierge_Screens__Frosted_Glass.001')
# desks: counter-height desk with two returns, stone-top credenza, writing desk, table behind the screen
wood.box(14.08, 17.36, 0, .88, -.72, .02); wood.box(14.02, 17.42, .88, .93, -.78, .10)
for x in (14.16, 15.25, 16.34): wood.box(x, x + .94, .20, .76, .02, .035)
for a, b in ((15.07, 15.65), (15.80, 16.35)): wood.box(a, b, .70, .74, -1.95, -.78); wood.box(a, b, 0, .70, -1.95, -1.90)
wood.box(13.72, 18.0, 0, .84, -2.50, -2.0); stone.box(13.70, 18.0, .84, .88, -2.50, -1.96)
for x0, x1, z0, z1 in ((15.60, 16.45, 3.0, 4.95), (14.95, 16.97, 7.03, 8.05)):
    wood.box(x0, x1, .72, .76, z0, z1)
    if x1 - x0 < 1: wood.box(x0 + .08, x1 - .08, 0, .72, z0 + .06, z0 + .55); wood.box(x0 + .08, x1 - .08, 0, .72, z1 - .55, z1 - .06)
    else: [wood.box(x - .04, x + .04, 0, .72, z - .04, z + .04) for x in (x0 + .1, x1 - .1) for z in (z0 + .1, z1 - .1)]
for x in (14.55, 16.85): chair(cog, legs, x, .52, 'n', sh=.64, bh=1.16); chair(blk, legs, x, -1.32, 's')
for x, z, f_ in ((15.12, 3.45, 'e'), (15.12, 4.45, 'e'), (16.95, 3.95, 'w')): chair(cog, legs, x, z, f_)
chair(blk, legs, 17.45, 7.55, 'w')
# framed pieces seen in the photos: map (north), botanical (west), owls (south)
af, ac = G(), G()
for ax, at, s, a0, a1, y0, y1 in (('z', N_ + .03, 1, 14.95, 16.85, 1.45, 2.65), ('x', W1 + .03, 1, -.62, .18, 1.45, 2.65), ('z', S_, -1, 16.75, 17.65, 1.10, 2.55)):
    for r_ in ((a0, a1, y0, y0 + .07), (a0, a1, y1 - .07, y1), (a0, a0 + .07, y0 + .07, y1 - .07), (a1 - .07, a1, y0 + .07, y1 - .07)): face(af, ax, at, s, *r_, 0, .05)
    face(ac, ax, at, s, a0 + .07, a1 - .07, y0 + .07, y1 - .07, 0, .02)
put('1F_Arch_Concierge_Artwork__Frame', af, c=(.16, .12, .08)); put('1F_Arch_Concierge_Artwork__Canvas', ac, c=(.66, .58, .44))
put('1F_Furniture_Seating__Cognac_Leather', cog, c=(.52, .27, .14), r=.5); put('1F_Furniture_Seating__Task_Black', blk, c=(.10, .10, .11)); put('1F_Furniture_Seating__Chair_Legs', legs, c=(.20, .11, .07))
for n_, g in ((TAB, wood), (BAK, uph), ('1F_Millwork_Desks__Stone_Countertop', stone)): g.add(M[n_]['v'], M[n_]['i']); put(n_, g, n_)

# ---------- first-floor levels ----------
# Lobby = 0. Three risers and a 15 ft ramp lead up to the Parlour; at 1:12 the ramp gives 15 in. The Club Lounge sits
# at Parlour level; a second 15 ft ramp and a two-riser step put the corridor behind it 15 in. higher. The west
# elevator hall is level with the grand stair landing (photos 08-10). Heights are derived, not surveyed.
P1 = PLAN['1F']
def in_polys(polys, x, z):
    for p in polys:
        t = np.array(p['v']).reshape(-1, 2)[np.array(p['t']).reshape(-1, 3)]; e = np.roll(t, -1, 1) - t; d = np.array([x, z]) - t
        c = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]
        if ((c >= 0).all(1) | (c <= 0).all(1)).any(): return True
    return False
def level(x, z): return next((r_['y'] for r_ in P1['zones'] if in_polys(r_['polys'], x, z)), 0.0)
def around(x, z, r_=.5): return max(level(x + a, z + b) for a, b in ((0, 0), (r_, 0), (-r_, 0), (0, r_), (0, -r_)))
def ride(n_, lev, low=False):                                        # move each connected piece to its floor level
    q, t, l = parts(np.round(M[n_]['v'] * 200) / 200, M[n_]['i'])
    for c in np.unique(l[t[:, 0]]):
        k = l == c; lo, hi = q[k].min(0), q[k].max(0); y = lev((lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2)
        if y: q[k & (q[:, 1] < 4.4), 1] += y                         # door headers keep their top at the slab
    M[n_]['v'], M[n_]['i'] = q, t
# steps that had been read as curved sofas, and the striped sofa between them that had been read as a table
CURVE = lambda x, z, s, L_: -5.6 < x < -4.0 and (5.0 < z < 8.25 or 15.75 < z < 19.0) and L_ > 1.0
assert len(take(FAB, CURVE)) >= 6
SOFA = lambda x, z, s, L_: (-5.12 < x < -4.0 and 8.25 < z < 15.75 and (s < .36 or L_ > 1.5))
for n_ in (TAB, BAK, FAB): take(n_, SOFA)
take(BAK, within((-4.75, -3.2, 7.9, 16.1)))
drinks = [p for p in take(FAB, within((-4.35, -3.2, 8.2, 15.8))) if np.ptp(p[:, 0]) > .35 and np.ptp(p[:, 2]) > .35]; print('drink tables', len(drinks))
if drinks: g = G(); g.add(M[TAB]['v'], M[TAB]['i']); [table(g, outline(p), .55) for p in drinks]; put(TAB, g, TAB)
heads = []
for n_ in ('1F_Door_Headers', '1F_Door_Headers_BOH'):
    q, t, l = parts(M[n_]['v'], M[n_]['i'])
    for c in np.unique(l[t[:, 0]]): p = q[l == c]; m_ = (p.min(0) + p.max(0)) / 2; heads.append((m_[0], m_[2], around(m_[0], m_[2])))
def by_header(x, z): h = min(heads, key=lambda h: (h[0] - x) ** 2 + (h[1] - z) ** 2); return h[2] if (h[0] - x) ** 2 + (h[1] - z) ** 2 < 2.2 else around(x, z)
for n_ in [k for k in M if k.startswith('1F_') and ('_Furniture_' in k or '_Millwork_' in k)]: ride(n_, level)
for n_ in [k for k in M if k.startswith(('1F_Door_Headers', '1F_Doors__'))]: ride(n_, by_header)
def along(c, n_):                                                    # resample a polyline to n_ points
    c = np.array(c, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]; u = np.linspace(0, s[-1], n_); return np.c_[np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1])]
def band(g, A, B, y0, y1):                                           # solid strip between two curves
    for a, b, c, d in zip(A, A[1:], B[1:], B):
        g.quad((a[0], y1, a[1]), (b[0], y1, b[1]), (c[0], y1, c[1]), (d[0], y1, d[1]))
        g.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])); g.quad((d[0], y0, d[1]), (d[0], y1, d[1]), (c[0], y1, c[1]), (c[0], y0, c[1]))
    for a, d in ((A[0], B[0]), (A[-1], B[-1])): g.quad((a[0], y0, a[1]), (a[0], y1, a[1]), (d[0], y1, d[1]), (d[0], y0, d[1]))
RISE = .381; st = G(); C3 = [along(P1['steps'][k], 22) for k in ('outer', 'middle', 'inner')]
for f_ in (lambda c: c, lambda c: np.c_[c[:, 0], 24 - c[:, 1]]):
    o, m_, i_ = (f_(c) for c in C3)
    band(st, o, m_, 0, RISE / 3); band(st, m_, i_, 0, 2 * RISE / 3); band(st, i_ + [.012, 0], i_ - [.16, 0], .26, RISE + .012)
put('1F_Arch_Parlour_Steps__Marble_Dark', st, c=(.24, .27, .28), r=.3)
# iron rails with a brass cap, as in lobby photos 05-07
ir, bc = G(), G()
def beam(g, p, q, w, h):
    p, q = np.array(p, float), np.array(q, float); u = q - p; s = np.array([-u[2], 0, u[0]]) / max(np.hypot(u[0], u[2]), 1e-6) * w / 2; k = np.array([0, h / 2, 0])
    a = [p - s - k, p + s - k, p + s + k, p - s + k]; b = [v + u for v in a]
    for i in range(4): j = (i + 1) % 4; g.quad(*(tuple(v) for v in (a[i], a[j], b[j], b[i])))
    g.quad(*map(tuple, a[::-1])); g.quad(*map(tuple, b))
def rail(pts, h=.95):                                                # pts: (x, floor y, z)
    pts = np.array(pts, float)
    for p, q in zip(pts, pts[1:]):
        L_ = np.hypot(q[0] - p[0], q[2] - p[2]); n_ = max(1, round(L_ / .13)); up = np.array([0, h, 0])
        beam(bc, p + up, q + up, .055, .035); beam(ir, p + up - [0, .10, 0], q + up - [0, .10, 0], .02, .02); beam(ir, p + [0, .09, 0], q + [0, .09, 0], .02, .02)
        for k in range(n_): x, y, z = p + (q - p) * k / n_; w = .022 if k == 0 else .008; ir.box(x - w, x + w, y, y + h - .02, z - w, z + w)
    x, y, z = pts[-1]; ir.box(x - .022, x + .022, y, y + h - .02, z - .022, z + .022)
back = lambda z: -4.72 - .23 * ((z - 12) / 3.65) ** 2
for m_ in (lambda z: z, lambda z: 24 - z): rail([(-5.44, RISE, m_(6.30)), (-4.43, 0, m_(5.94))]); rail([(-5.02, RISE, m_(8.33)), (-3.95, 0, m_(8.05))])
rail([(back(z) - .06, RISE, z) for z in np.linspace(8.4, 15.6, 9)]); rail([(-5.78, RISE, 2.55), (-5.78, RISE, 5.55)]); rail([(-5.78, RISE, 18.5), (-5.78, RISE, 19.84), (-11.8, RISE, 19.84)])
put('1F_Arch_Parlour_Rail__Iron', ir, '1F_Arch_Grand_Stair_Filigree__Wrought_Iron.002'); put('1F_Arch_Parlour_Rail__Brass', bc, '1F_Arch_Grand_Stair_Filigree__Brass_Handrail.001')
so = G(); Z = np.linspace(8.55, 15.45, 17); B0, B1, B2 = (np.c_[back(Z) + k, Z] for k in (.03, .22, .92)); band(so, B1, B0, 0, 1.18); band(so, B2, B1, 0, .45)
for a, b in ((0, 1), (-2, -1)): band(so, np.array([B2[a], B2[b]]) + [.02, 0], np.array([B0[a], B0[b]]), .45, .68)
put('1F_Furniture_Seating__Striped_Sofa', so, c=(.74, .52, .33))
# two ramps
RAMP = G()
for r_ in P1['ramps']:
    g = G(); prism(g, r_['polys'], 0, 1)
    v_ = np.array(g.v); y = r_['y0'] + (r_['y1'] - r_['y0']) * (v_[:, 0] - r_['x0']) / (r_['x1'] - r_['x0']); v_[:, 1] *= np.maximum(y, .012); RAMP.add(v_, g.i)

# ---------- Vanderbilt Suite, west elevator halls and Club Lounge (Dec 22, 2026 photos) ----------
def lathe(g, x, z, pr, n_=20):                                       # profile [(radius, y), ...] turned about a vertical axis
    a = np.linspace(0, 2 * np.pi, n_ + 1)
    for (r0, y0), (r1, y1) in zip(pr, pr[1:]):
        for t0, t1 in zip(a, a[1:]):
            g.quad(*[(x + q * np.cos(t), y, z + q * np.sin(t)) for q, y, t in ((r0, y0, t0), (r1, y1, t0), (r1, y1, t1), (r0, y0, t1))])
def lift_(g, dy): g.v = [(a, b + dy, c) for a, b, c in g.v]
VR = within((25.4, 30.6, 1.9, 13.7))
for n_ in ('MZ_Furniture_Seating__Upholstery_Fabric', 'MZ_Furniture_Seating__Upholstery_Back', 'MZ_Furniture_Tables'): take(n_, VR)
navy, brn, leg, dark, mah, gilt, art, tv, drape, sheer, brass, crys, glow = (G() for _ in range(13))
F = MZ + .01
seats = [(27.05, z, 'e') for z in np.linspace(5.25, 11.02, 8)] + [(29.17, z, 'w') for z in np.linspace(5.25, 11.02, 8)] + [(28.11, 4.40, 's'), (28.11, 11.88, 'n')]
for k, (x, z, d) in enumerate(seats): chair(navy if (k + (k > 7)) % 2 else brn, leg, x, z, d, w=.58, bh=1.0)
for g in (navy, brn, leg): lift_(g, F)
dark.box(27.5, 28.72, F + .70, F + .75, 4.68, 11.6)
for z in (5.6, 8.14, 10.7): dark.box(27.85, 28.37, F, F + .70, z - .3, z + .3)
for z0, z1 in ((7.23, 9.08), (11.05, 12.55)):                        # credenzas with gilt-framed landscapes over
    mah.box(25.52, 26.0, F + .12, F + .90, z0, z1); mah.box(25.51, 26.03, F + .90, F + .93, z0 - .02, z1 + .02)
    for z in (z0 + .03, z1 - .09): mah.box(25.55, 25.61, F, F + .12, z, z + .06); mah.box(25.91, 25.97, F, F + .12, z, z + .06)
    m_ = (z0 + z1) / 2; gilt.box(25.47, 25.54, F + 1.30, F + 2.15, m_ - .58, m_ + .58); art.box(25.53, 25.55, F + 1.41, F + 2.04, m_ - .47, m_ + .47)
    brass.box(25.5, 25.68, F + 2.26, F + 2.31, m_ - .28, m_ + .28)
tv.box(26.95, 29.15, F + 1.15, F + 2.40, 2.02, 2.09)
for z0, z1 in ((3.36, 4.94), (6.98, 9.38), (11.34, 12.97)):          # tied-back charcoal drapes, sheers behind
    for k in range(4):
        w_ = .085
        for q in (z0 - .12 + k * w_, z1 + .12 - (k + 1) * w_): drape.box(30.20 + .03 * (k % 2), 30.29 + .03 * (k % 2), F, F + 3.05, q, q + w_ - .01)
    n_ = int((z1 - z0 - .4) / .08)
    for k in range(n_): sheer.box(30.30 + .015 * (k % 2), 30.315 + .015 * (k % 2), F, F + 3.05, z0 + .2 + k * .08, z0 + .2 + (k + 1) * .08)
for z in (sz(246), sz(373)):                                         # crystal bowl fixtures, one per tray
    x = sx(604); lathe(brass, x, z, [(.10, 8.78), (.10, 8.74), (.02, 8.74), (.02, 8.50), (.33, 8.50), (.33, 8.44), (.30, 8.44)])
    lathe(crys, x, z, [(.31, 8.45), (.30, 8.34), (.24, 8.23), (.13, 8.16), (.03, 8.13)]); lathe(glow, x, z, [(0.0, 8.46), (.24, 8.46), (.20, 8.30), (0.0, 8.22)], 10)
pan = G(); pan.box(30.345, 30.359, MZ, 8.79, 2.0, 13.62); put('MZ_Arch_Vanderbilt_Window_Wall', pan, 'MZ_Walls_Interior_Public')   # panelled face over the plain exterior wall
wing = G(); wl = G(); chair(wing, wl, 29.55, 12.95, 'w', sh=.45, w=.74, bh=1.12); lift_(wing, F); lift_(wl, F); brn.add(wing.v, wing.i); leg.add(wl.v, wl.i)
for x in (26.55, 27.0):                                              # brass coat rack
    for z in (13.2, 13.5): brass.box(x - .015, x + .015, F, F + 1.75, z - .015, z + .015)
for y in (.12, 1.72):
    for z in (13.2, 13.5): brass.box(26.55, 27.0, F + y, F + y + .03, z - .012, z + .012)
    for x in (26.55, 27.0): brass.box(x - .012, x + .012, F + y, F + y + .03, 13.2, 13.5)
V_ = 'MZ_Furniture_Vanderbilt__'
for n_, g, c_, m_, r_ in (('Navy_Leather', navy, (.13, .20, .30), 0, .45), ('Brown_Leather', brn, (.27, .18, .13), 0, .45), ('Chair_Legs', leg, (.12, .11, .11), .3, .5), ('Table', dark, (.24, .16, .12), 0, .3),
                          ('Credenza', mah, (.42, .20, .11), 0, .3), ('Art_Frame', gilt, (.66, .47, .20), .5, .4), ('Art_Canvas', art, (.55, .47, .33), 0, .6), ('TV', tv, (.05, .05, .06), 0, .15),
                          ('Drapery', drape, (.25, .24, .27), 0, .8), ('Sheers', sheer, (.86, .83, .78), 0, .9), ('Brass', brass, (.62, .47, .24), .7, .35)): put(V_ + n_, g, c=c_, m=m_, r=r_)
put('MZ_Arch_Suites_Crystal_Bowls__Crystal', crys, 'MZ_Arch_Grand_Ballroom_Chandeliers__Crystal_Glow.002'); put('MZ_Arch_Suites_Crystal_Bowls__Glow', glow, 'MZ_Arch_Suites_Chandeliers__Warm_Bulb.005')

lea, leg2, con, fr2, cv2 = (G() for _ in range(5))                    # west elevator halls: tufted benches, console, framed pieces
def bench(x0, x1, z0, z1, y):
    lea.box(x0, x1, y + .30, y + .47, z0, z1)
    for x in (x0 + .04, x1 - .10):
        for z in (z0 + .04, z1 - .10): leg2.box(x, x + .06, y, y + .30, z, z + .06)
bench(-20.7, -19.2, -4.86, -4.36, F); bench(-19.0, -17.5, -4.86, -4.36, F); bench(-20.9, -20.4, -6.45, -5.15, F)
fr2.box(-20.91, -20.86, F + 1.25, F + 2.45, -6.25, -5.35); cv2.box(-20.87, -20.84, F + 1.37, F + 2.33, -6.13, -5.47)
W1 = 1.63
con.box(-20.47, -20.05, W1 + .80, W1 + .86, -5.75, -4.35)
for z in (-5.72, -4.44): con.box(-20.45, -20.09, W1, W1 + .80, z, z + .06)
bench(-12.2, -10.6, -3.42, -2.92, W1)
fr2.box(-20.48, -20.43, W1 + 1.1, W1 + 2.0, -5.5, -4.6); cv2.box(-20.44, -20.41, W1 + 1.2, W1 + 1.9, -5.4, -4.7)
for n_, g, c_ in (('Bench_Leather', lea, (.30, .20, .14)), ('Bench_Legs', leg2, (.16, .11, .08)), ('Console', con, (.24, .15, .10)), ('Art_Frame', fr2, (.62, .45, .20)), ('Art_Canvas', cv2, (.30, .24, .18))):
    for fl, k in (('1F', 0), ('MZ', 1)):
        v, i = np.array(g.v), np.array(g.i); keep = (v[i[:, 0], 1] > MZ) == bool(k)
        if keep.any(): h_ = G(); u_, q_ = np.unique(i[keep], return_inverse=True); h_.add(v[u_], q_.reshape(-1, 3)); put(f'{fl}_Furniture_Elevator_Hall__{n_}', h_, c=c_, r=.5)

C1 = .391; stem, shade, dr, bar = G(), G(), G(), G()                   # Club Lounge: shaded brass chandeliers, green vestibule doors
for x, z in ((-21.9, 24.0), (-21.9, 27.4), (-22.2, 16.6)):
    stem.box(x - .012, x + .012, 3.0, 4.48, z - .012, z + .012); lathe(stem, x, z, [(0, 3.02), (.07, 2.98), (.05, 2.86), (0, 2.80)], 10)
    for t in np.arange(6) * np.pi / 3:
        a, b_ = x + .42 * np.cos(t), z + .42 * np.sin(t); w_ = .012; nx, nz = -np.sin(t) * w_, np.cos(t) * w_
        stem.quad((x + nx, 2.90, z + nz), (x - nx, 2.90, z - nz), (a - nx, 2.96, b_ - nz), (a + nx, 2.96, b_ + nz))
        stem.box(a - .01, a + .01, 2.94, 3.10, b_ - .01, b_ + .01); lathe(shade, a, b_, [(.10, 3.06), (.06, 3.19)], 10)
for z in (19.12, 20.98):
    s_ = 1 if z < 20 else -1
    dr.box(-17.98, -17.08, C1, C1 + 2.35, z, z + .045); bar.box(-17.9, -17.16, C1 + 1.0, C1 + 1.05, z + (.045 if s_ > 0 else -.05), z + (.095 if s_ > 0 else 0))
for n_, g, c_, m_, e_ in (('Chandelier_Brass', stem, (.60, .46, .25), .7, None), ('Chandelier_Shades', shade, (.93, .84, .66), 0, [.55, .42, .24]), ('Vestibule_Doors', dr, (.12, .20, .16), 0, None), ('Panic_Bars', bar, (.62, .48, .26), .7, None)):
    put('1F_Arch_Club_' + n_, g, c=c_, m=m_, e=e_, r=.4)

# ---------- floors: one existing finish per room; "parquet" was woven carpet ----------
drop('MZ_Arch_Empire_Ballroom_Details__Parquet'); drop('MZ_Arch_Grand_Ballroom_Details__Parquet')
for a in ('210_Empire', '220_Grand'):
    lo, hi = f'MZ_Floor_{a}_Ballroom__Carpet_CA-200-01_Lighter', f'MZ_Floor_{a}_Ballroom__Carpet_CA-210-01_Darker'
    g = G(); g.add(M[lo]['v'], M[lo]['i']); g.add(M[hi]['v'], M[hi]['i']); put(f'MZ_Floor_{a}_Ballroom__Carpet', g, lo, texType=4); drop(lo); drop(hi)
for fl, pl in PLAN.items():
    for n_, polys in pl['floors'].items():                          # straight edges at wall and door lines
        g = G(); prism(g, polys, None, BASE[fl] + .01)
        for r_ in pl.get('raised', []):
            if r_['name'] == n_ and r_['y'] < 1.5: prism(g, r_['polys'], 0, r_['y'])
        if n_ == '1F_Floor_Public_General': g.add(RAMP.v, RAMP.i)
        if n_ == '1F_Floor_BackOfHouse':                            # service stair down from the west elevator hall (cut at lobby level)
            g.box(-18.42, -16.68, 0, 1.60, -3.21, -2.0)
            for k in range(7): g.box(-18.42, -16.68, 0, 1.60 - .178 * (k + 1), -2.0 + .24 * k, -2.0 + .24 * (k + 1))
        put(n_, g, n_)
FLOORS = {'MZ_Floor_210_Empire_Ballroom__Carpet': (.66, .58, .48), 'MZ_Floor_220_Grand_Ballroom__Carpet': (.66, .58, .48),
          '1F_Floor_160_Barclay_Salon': (.66, .58, .48), '1F_Floor_130_Concierge': (.72, .62, .47), 'MZ_Floor_230_Morgan_Suite': (.55, .46, .38),
          'MZ_Floor_230_Rockefeller_Suite': (.62, .62, .62), 'MZ_Floor_230_Vanderbilt_Suite': (.68, .55, .45), 'MZ_Floor_230_Astor_Suite': (.62, .62, .62),
          'MZ_Floor_Public_General': (.54, .50, .45), '1F_Arch_Grand_Stair_Runner__Carpet': (.50, .40, .28)}
TEX = {'1F_Floor_160_Barclay_Salon': 4, '1F_Arch_Grand_Stair_Runner__Carpet': 9, 'MZ_Floor_230_Rockefeller_Suite': 10, 'MZ_Floor_230_Vanderbilt_Suite': 10, 'MZ_Floor_230_Astor_Suite': 10}
for k_, c_ in FLOORS.items(): M[k_]['mat']['c'][:3] = srgb(c_)
for k_, t_ in TEX.items(): M[k_]['meta']['texType'] = t_
M['1F_Arch_Concierge_Blue_Panels']['meta']['texType'] = 11
for k_ in ('1F_Floor_150_Club_Lounge__Carpet_Existing_ClubLounge', '1F_Floor_150_Club_Lounge__Stone_Travertine_Floor'): M[k_]['meta']['texType'] = 12; M[k_]['mat']['c'][:3] = srgb((.70, .64, .55))
M['1F_Arch_Concierge_Blue_Panels']['mat']['c'][:3] = srgb((.27, .28, .45))

# ---------- new-carpet layer (hidden until the toggle is on) ----------
SEAMS = load('carpet_seams.json')
g = G()
for a, b_, c, d in SEAMS:
    if b_ - a < d - c: m_ = (a + b_) / 2; g.box(m_ - .02, m_ + .02, MZ + .008, MZ + .02, c, d)
    else: m_ = (c + d) / 2; g.box(a, b_, MZ + .008, MZ + .02, m_ - .02, m_ + .02)
put('MZ_New_Carpet__Seams', g, c=(.86, .12, .10), layer='new')
# 2" stair strip, front edge 1" back from each nose; tread edges read off the v7 runner
v, i = M['1F_Arch_Grand_Stair_Runner__Carpet']['v'], M['1F_Arch_Grand_Stair_Runner__Carpet']['i']
t = v[i]; nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ar = np.linalg.norm(nn, axis=1); t = t[(ar > .002) & (abs(nn[:, 1]) / np.maximum(ar, 1e-9) > .95)]
lv = {}
for q in t: lv.setdefault(round(float(q[:, 1].mean()), 2), []).append(q)
g = G(); steps = 0
for y in sorted(lv):
    q = np.concatenate(lv[y]); a, b_, c, d = q[:, 0].min(), q[:, 0].max(), q[:, 2].min(), q[:, 2].max()
    if b_ - a < .1 or d - c < .1: continue                        # nosing slivers
    if any(.015 < k_ - y < .05 for k_ in lv): continue               # underside of the 25 mm runner
    if y < 1.0: e = b_ if b_ < -1 and y < .9 else -2.89; g.box(e - .076, e - .025, y + .004, y + .012, -1.98, -.57)
    elif y < 1.7: e = d if y < 1.6 else -3.29; g.box(-4.93, -3.37, y + .004, y + .012, e - .076, e - .025)
    elif y < 4.835: g.box(a + .025, a + .076, y + .004, y + .012, -8.74, -7.08)
    else: continue
    steps += 1
put('1F_New_Carpet__Stair_Nose_Strips', g, c=(.36, .35, .34), layer='new'); print('stair strips', steps)
# west elevator hall, corridor, landing and first riser: one level run of carpet, no seams or gaps
got = take('1F_Arch_Grand_Stair_Runner__Carpet', within((-9.6, -9.4, -4.9, -4.6), (-5.36, -5.30, -3.45, -3.30), (-4.4, -4.2, -6.5, -6.2))); assert len(got) == 3, len(got)
g = G(); g.add(M['1F_Arch_Grand_Stair_Runner__Carpet']['v'], M['1F_Arch_Grand_Stair_Runner__Carpet']['i'])
for r_ in P1['raised']:
    if r_['y'] > 1.5: prism(g, r_['polys'], 0, 1.63)
g.box(-13.62, -5.42, 1.6, 1.63, -3.01, -2.87); g.box(-5.43, -3.18, 1.6, 1.63, -9.10, -3.60); g.box(-3.19, -3.0, 1.6, 1.63, -8.74, -7.08)
put('1F_Arch_Grand_Stair_Runner__Carpet', g, '1F_Arch_Grand_Stair_Runner__Carpet')

# ---------- grand stair ceiling: oval dome rebuilt from the Dec 22 photos ----------
# 16 ribs and two rows of silver-papered panels around a plain centre oval. Angles are oval angles from due south,
# + to the east, measured on photos 61-68. Outer size is v7's; ring proportions and heights are read off the photos.
DX, DZ, DA, DB, PY = -.12, -6.06, 5.15, 3.28, 9.10
R3, R2, R1 = (DA - .70, DB - .70), (2.90, 1.58), (1.36, .66)
RIBS = [0, 12.5, 34, 56, 90]; RIBS = sorted({s * a if k == 0 else s * (180 - a) for a in RIBS for s in (1, -1) for k in (0, 1)} - {-0.0, -180})
def el(ab, t, y): t = np.radians(t); return (DX + ab[0] * np.sin(t), y, DZ + ab[1] * np.cos(t))
def mixr(a, b, f): return tuple(p + (q - p) * f for p, q in zip(a, b))
def inset(d): return DA - d, DB - d
TT = np.linspace(-180, 180, 73)
def sweep(g, prof, ts=TT):                                           # prof: [((a, b), y), ...] swept round the oval
    for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
        for t0, t1 in zip(ts, ts[1:]): g.quad(el(r0, t0, y0), el(r1, t0, y1), el(r1, t1, y1), el(r0, t1, y0))
FR = 'MZ_Ceiling_Atrium_Rotunda__Frame'; v, i = M[FR]['v'], M[FR]['i']
i = i[(v[i][:, :, 1] < 8.81).all(1) & ((abs(v[i][:, :, 1] - 8.44) < .02) | (abs(v[i][:, :, 1] - 8.80) < .02)).all(1)]
u_, q_ = np.unique(i, return_inverse=True); g = G(); g.add(v[u_], q_.reshape(-1, 3))      # keep the square beam surround
X0, X1, Z0, Z1 = -5.58, 5.34, -9.38, -2.74
g.ring((X0, X1, Z0, Z1), .10, 8.50, 8.62)
def edge(t):                                                         # where the ray from the centre meets the square opening
    x, _, z = el((DA, DB), t, 0); dx, dz = x - DX, z - DZ
    k = min(((X1 if dx > 0 else X0) - DX) / dx if abs(dx) > 1e-6 else 9e9, ((Z1 if dz > 0 else Z0) - DZ) / dz if abs(dz) > 1e-6 else 9e9); return DX + dx * k, 8.62, DZ + dz * k
cor = [np.degrees(np.arctan2((x - DX) / DA, (z - DZ) / DB)) for x in (X0, X1) for z in (Z0, Z1)]; ts = sorted([*TT, *cor])
for t0, t1 in zip(ts, ts[1:]): g.quad(el((DA, DB), t0, 8.62), edge(t0), edge(t1), el((DA, DB), t1, 8.62))
o = inset
sweep(g, [(o(-.05), 8.62), (o(-.05), 8.585), (o(.03), 8.585), (o(.03), 8.78), (o(.34), 8.78), (o(.34), 8.75), (o(.40), 8.75), (o(.40), 8.94), (o(.66), 8.94), (o(.66), 8.91), (o(.72), 8.91), (o(.72), PY), (o(.78), PY - .03), (o(.78), PY)])
for r_, w_ in ((R2, .045), (R1, .05)): sweep(g, [((r_[0] + w_, r_[1] + w_), PY), ((r_[0] + w_ * .6, r_[1] + w_ * .6), PY - .045), ((r_[0] - w_ * .6, r_[1] - w_ * .6), PY - .045), ((r_[0] - w_, r_[1] - w_), PY)])
for t in RIBS: a, b = el(R1, t, PY - .02), el(o(.74), t, PY - .02); beam(g, a, b, .075, .04)
sweep(g, [((DA + .05, DB + .05), 8.62), ((DA + .05, DB + .05), 9.17), ((0, 0), 9.17)])
put(FR, g, FR); drop('MZ_Ceiling_Atrium_Rotunda__Cove')
g = G(); sweep(g, [(o(.72), PY), ((0, 0), PY)]); put('MZ_Ceiling_Atrium_Rotunda__Wallcovering', g, c=(.69, .645, .585), m=.25, r=.42, isCeiling=True)
# damage marks, drawn at roughly true length and a little wide so they can be found
def dome(row, f, t, y=PY): return el(mixr(R2, o(.72), f) if row == 'outer' else mixr(R1, R2, f), t, y)
mk, pale = G(), G()
def stroke(g, pts, w=.012):
    for a, b in zip(pts, pts[1:]): beam(g, (a[0], a[1] - .005, a[2]), (b[0], b[1] - .005, b[2]), w, .012)
stroke(mk, [dome('outer', .38, t) for t in np.linspace(-11.3, -1.0, 8)]); stroke(mk, [dome('outer', .38, t) for t in np.linspace(1.0, 8.0, 6)])
stroke(mk, [dome('outer', .90, 3.7), dome('outer', .80, 3.1)], .016)
for d in ((-.05, -.05), (.05, -.04), (0, .06)): p = dome('outer', .85, 5.7); stroke(mk, [p, (p[0] + d[0], p[1], p[2] + d[1])], .014)
for p in (dome('outer', .58, -2.1), dome('inner', .85, 1.7), dome('inner', .74, 1.7)): mk.box(p[0] - .018, p[0] + .018, PY - .012, PY, p[2] - .018, p[2] + .018)
stroke(pale, [dome('outer', .98, -10.3), dome('outer', .83, -10.7)], .014)
ringA = lambda t: [el(o(d), t, 8.78) for d in (.04, .33)]
stroke(mk, ringA(.3), .014); stroke(mk, ringA(37), .008); stroke(mk, ringA(-94), .008)
cr = [(1.05, 0), (1.35, .005), (1.42, -.01), (1.75, .01), (2.10, -.005), (2.45, .01)]
stroke(mk, [(x, 8.445, -2.70 + d) for x, d in cr], .014); stroke(mk, [(x, 8.445, -6.95 + .01 * k) for k, x in enumerate((-6.75, -6.45))]); stroke(mk, [(x, 8.445, -6.93 + .01 * k) for k, x in enumerate((-6.20, -5.66))])
put('MZ_Ceiling_Atrium_Rotunda__Damage', mk, c=(.16, .10, .07), r=.9, isCeiling=True); put('MZ_Ceiling_Atrium_Rotunda__Scratch', pale, c=(.97, .95, .90), r=.9, isCeiling=True)
for k_, p in dict(seamW=dome('outer', .38, -6), seamE=dome('outer', .38, 6), slash=dome('outer', .85, 3.4), scuff=dome('outer', .85, 5.7), spotW=dome('outer', .58, -2.1), spotIn=dome('inner', .80, 1.7), scratch=dome('outer', .9, -10.5), ring=ringA(.3)[0], ring2=ringA(37)[0], tone=dome('outer', .5, -73), centre=el(mixr((0, 0), R1, .6), 50, PY)).items(): print('  dome', k_, [round(float(q), 2) for q in p])

# ---------- front entrance: bronze storefront and revolving door (GA-100-01 for plan, lobby photos 48-49 for the rest) ----------
bz, gl, wl, mat_, mb, dk, ex = (G() for _ in range(7)); HD, TR, HH, ZE = 2.30, 2.42, 3.02, 22.11
def ob(g, p, q, y0, y1, t):                                          # upright slab between two plan points, t thick
    beam(g, (p[0], (y0 + y1) / 2, p[1]), (q[0], (y0 + y1) / 2, q[1]), t, y1 - y0)
def lerp(p, q, f): return p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f
def glazed(p, q, y0, y1, cols=2, rows=5, st=.07, bot=.24, top=.09, t=.05, bars=True):
    L = np.hypot(q[0] - p[0], q[1] - p[1]); s = st / L
    ob(bz, p, lerp(p, q, s), y0, y1, t); ob(bz, lerp(p, q, 1 - s), q, y0, y1, t); a, b = lerp(p, q, s), lerp(p, q, 1 - s)
    ob(bz, a, b, y0, y0 + bot, t); ob(bz, a, b, y1 - top, y1, t); ob(gl, a, b, y0 + bot, y1 - top, .01)
    if bars:
        for k in range(1, cols): m_ = lerp(a, b, k / cols); h_ = .011 / L; ob(bz, lerp(a, b, k / cols - h_), lerp(a, b, k / cols + h_), y0 + bot, y1 - top, .03)
        for k in range(1, rows): y = y0 + bot + (y1 - top - y0 - bot) * k / rows; ob(bz, a, b, y - .011, y + .011, .03)
def post(x, z, w=.09, y1=HH): bz.box(x - w / 2, x + w / 2, 0, y1, z - w / 2, z + w / 2)
for s in (-1, 1):                                                    # pair of doors between fixed lights on each side of the revolving door
    P_ = lambda x: (s * x, ZE)
    for x in (3.12, 4.20, 6.16, 7.24): post(s * x, ZE, .11)
    glazed(P_(3.17), P_(4.15), 0, HD, 3); glazed(P_(6.21), P_(7.19), 0, HD, 3); glazed(P_(4.255), P_(5.17), .01, HD - .01, 2, st=.10); glazed(P_(5.19), P_(6.105), .01, HD - .01, 2, st=.10)
    ob(bz, P_(3.12), P_(7.24), HD, TR, .12); ob(bz, P_(3.12), P_(7.24), HH - .09, HH, .12)
    for a, b in ((3.17, 4.15), (4.25, 6.11), (6.21, 7.19)): glazed(P_(a), P_(b), TR, HH - .09, st=.04, bot=.04, top=.04, bars=False)
    for x in (5.10, 5.26): bz.box(s * x - .012, s * x + .012, .85, 1.25, ZE - .07, ZE - .045)
    a, b = sorted((s * 3.06, s * 7.31)); wl.box(a, b, HH, 4.5, ZE - .16, ZE + .16)
    ex.box(s * 4.9 - .16, s * 4.9 + .16, 2.62, 2.82, ZE - .10, ZE - .07)
    a, b = sorted((s * 3.35, s * 7.05)); mat_.box(a + .06, b - .06, .012, .022, 20.46, 21.94); mb.box(a, b, .012, .017, 20.40, 22.0)
    glazed((s * 1.38, ZE), (s * 2.0, ZE), 0, HD, 2); post(s * 2.0, ZE, .07); post(s * 1.34, ZE, .11)
    ob(bz, (s * 1.34, ZE), (s * 2.03, ZE), HD, TR, .12); glazed((s * 1.38, ZE), (s * 2.0, ZE), TR, HH, st=.04, bot=.02, top=.09, bars=False)
    p, q = (s * 1.30, ZE + .05), (s * .74, 22.86)                    # angled bronze panel into the revolving door
    ob(bz, p, q, 0, HD, .10); ob(bz, lerp(p, q, .10), lerp(p, q, .90), .24, HD - .14, .13); ob(bz, p, q, HD, TR, .14); glazed(p, q, TR, HH, st=.07, bot=.02, top=.08, bars=False); post(s * .70, 22.88, .13)
    post(s * .70, 25.10, .13); ob(bz, (s * 1.03, 25.15), (s * 1.03, 25.82), 0, HH, .10); ob(bz, (s * .70, 25.12), (s * 1.03, 25.18), 0, HH, .10)
    for k in range(10):                                              # curved drum wall
        a, b = [(s * 1.20 * np.sin(np.radians(t)), 23.98 - 1.20 * np.cos(np.radians(t))) for t in (30 + 12 * k, 42 + 12 * k)]
        for y0, y1 in ((0, .24), (HD - .14, 2.62)): ob(bz, a, b, y0, y1, .06)
        ob(gl, a, b, .24, HD - .14, .012); ob(bz, a, b, .98, 1.02, .04)
        if k % 5 == 0: post(*a, .07, HD)
    x = s * 2.55; dk.box(x - .02, x + .02, 1.62, 1.86, 21.55, 21.60)
    for d in (-.10, .10): bz.box(x + d - .012, x + d + .012, 1.74, 1.86, 21.50, 21.525); bz.box(min(x, x + d), max(x, x + d), 1.73, 1.75, 21.50, 21.56); lathe(dk, x + d, 21.512, [(.065, 1.86), (.045, 1.98)], 10)
for t in (30, 150, 270):                                             # three wings
    a = np.radians(t); glazed((.03 * np.sin(a), 23.98 - .03 * np.cos(a)), (1.15 * np.sin(a), 23.98 - 1.15 * np.cos(a)), .02, HD - .05, st=.06, bot=.22, bars=False); ob(bz, (.05 * np.sin(a), 23.98 - .05 * np.cos(a)), (1.1 * np.sin(a), 23.98 - 1.1 * np.cos(a)), .98, 1.02, .05)
lathe(bz, 0, 23.98, [(.035, 0), (.035, HD)], 10); lathe(bz, 0, 23.98, [(1.2, HD - .02), (0, HD - .02)], 30); lathe(bz, 0, 23.98, [(1.23, 2.62), (0, 2.62)], 30)
ob(bz, (-.70, 22.86), (.70, 22.86), HD, HH, .10); ob(bz, (-.70, 25.12), (.70, 25.12), HD, HH, .10)
wl.box(-2.06, 2.06, HH, 4.5, ZE - .16, ZE + .16); wl.box(-.84, .84, HH, 4.5, 25.82, 26.14)
sf = G(); sf.quad((-1.34, HH, 22.2), (1.34, HH, 22.2), (.70, HH, 22.9), (-.70, HH, 22.9)); wl.add(sf.v, sf.i)
mat_.box(-1.94, 1.94, .012, .022, 20.06, 21.94); mb.box(-2.0, 2.0, .012, .017, 20.0, 22.0)
put('1F_Arch_Entry_Doors__Bronze', bz, c=(.56, .40, .20), m=.55, r=.38); put('1F_Arch_Entry_Doors__Glass', gl, '1F_Windows_Glass'); put('1F_Arch_Entry_Wall_Over_Doors', wl, c=(.89, .86, .80))
put('1F_Arch_Entry_Mats__Field', mat_, c=(.36, .33, .30), r=.95); put('1F_Arch_Entry_Mats__Border', mb, c=(.13, .12, .12), r=.95)
put('1F_Arch_Entry_Sconces', dk, c=(.10, .09, .08)); put('1F_Arch_Entry_Exit_Signs', ex, c=(.80, .08, .06), e=[.9, .10, .06])

# ---------- 1st floor halls: Salon front, 49th-side corridor, restroom vestibule, east elevator hall (GA-100-01; Lobby photos 13-15, 30-42) ----------
# Plan positions come from GA-100-01; heights and trim are read off the photos.
wh, br2, dk2, mir, lea2, grn, tl, shd, bk, wall_, lit, red2 = (G() for _ in range(12)); hb, hg = G(), G()
def B(g, ax, at, s, a0, a1, y0, y1, d0, d1):                         # box d0..d1 in front of a face at x (ax 0) or z (ax 1) = at, facing s
    p, q = sorted((at + s * d0, at + s * d1)); a0, a1 = sorted((a0, a1)); g.box(p, q, y0, y1, a0, a1) if ax == 0 else g.box(a0, a1, y0, y1, p, q)
def frame4(g, ax, at, s, a0, a1, y0, y1, w, d0, d1):
    a0, a1 = sorted((a0, a1)); B(g, ax, at, s, a0, a1, y0, y0 + w, d0, d1); B(g, ax, at, s, a0, a1, y1 - w, y1, d0, d1); B(g, ax, at, s, a0, a0 + w, y0 + w, y1 - w, d0, d1); B(g, ax, at, s, a1 - w, a1, y0 + w, y1 - w, d0, d1)
def leaf2(ax, at, s, a0, a1, H, kick=False, knob=1):                 # white panelled leaf: tall panel, three grooves, lower panel
    a0, a1 = sorted((a0, a1)); m_ = .13 * (a1 - a0); B(wh, ax, at, s, a0, a1, .01, H, -.05, 0)
    frame4(wh, ax, at, s, a0 + m_, a1 - m_, .47 * H, H - .14, .03, 0, .015); frame4(wh, ax, at, s, a0 + m_, a1 - m_, .16, .29 * H, .03, 0, .015)
    for k in range(3): B(wh, ax, at, s, a0 + m_, a1 - m_, (.33 + .04 * k) * H, (.33 + .04 * k) * H + .02, 0, .012)
    if kick: B(br2, ax, at, s, a0 + .02, a1 - .02, .02, .22, 0, .008)
    u = a1 - .07 if knob > 0 else a0 + .07; B(br2, ax, at, s, u - .02, u + .02, .92, 1.12, 0, .03); B(br2, ax, at, s, u - .02 - knob * .07, u + .02, 1.0, 1.025, .03, .05)
def door2(ax, at, s, a0, a1, H=2.4, pair=False, kick=False, case=.10, knob=1):
    a0, a1 = sorted((a0, a1)); m_ = (a0 + a1) / 2
    if pair: leaf2(ax, at, s, a0, m_ - .025, H, kick, 1); leaf2(ax, at, s, m_ + .025, a1, H, kick, -1); B(dk2, ax, at, s, m_ - .025, m_ + .025, .01, H, -.04, .02)
    else: leaf2(ax, at, s, a0, a1, H, kick, knob)
    for a, b in ((a0 - case, a0), (a1, a1 + case)): B(wh, ax, at, s, a, b, 0, H + case, -.05, .045)
    B(wh, ax, at, s, a0, a1, H, H + case, -.05, .045)
def sconce2(ax, at, s, u, y=1.75, two=True):
    B(br2, ax, at, s, u - .025, u + .025, y - .16, y + .10, 0, .03)
    for d in ((-.11, .11) if two else (0,)):
        B(br2, ax, at, s, min(u, u + d) - .01, max(u, u + d) + .01, y - .02, y, .03, .10); c_ = at + s * .10
        x, z = (c_, u + d) if ax == 0 else (u + d, c_); lathe(shd, x, z, [(.075, y + .04), (.05, y + .18)], 10); lathe(lit, x, z, [(.045, y + .17), (0, y + .17)], 10)
def plaque(ax, at, s, u, y, w=.16, h=.22): B(dk2, ax, at, s, u - w / 2, u + w / 2, y - h / 2, y + h / 2, 0, .015)
def cabinet(ax, at, s, u, y=1.02): frame4(br2, ax, at, s, u - .19, u + .19, y, y + .70, .06, 0, .02); B(red2, ax, at, s, u - .06, u + .06, y + .08, y + .50, 0, .012)   # extinguisher cabinet
def wing(x, z, f):                                                   # tufted wing chair, f = (dx, dz) it faces
    fx, fz = f
    def q(g, a0, a1, y0, y1, d0, d1):
        xs = sorted((x + fx * d0 + fz * a0, x + fx * d1 + fz * a1)); zs = sorted((z + fz * d0 + fx * a0, z + fz * d1 + fx * a1)); g.box(xs[0], xs[1], y0, y1, zs[0], zs[1])
    q(lea2, -.36, .36, .20, .47, -.34, .36); q(lea2, -.36, .36, .47, 1.22, -.40, -.24)
    for a in (-.38, .28): q(lea2, a, a + .10, .20, .66, -.34, .34); q(lea2, a, a + .10, .66, 1.18, -.36, -.10)
    for a in (-.34, .28):
        for d in (-.34, .28): q(dk2, a, a + .06, 0, .20, d, d + .06)
def plant(x, z, y):
    lathe(dk2, x, z, [(.07, y), (.13, y + .12), (.10, y + .30), (.11, y + .32)], 12)
    for k in range(11):
        t = k * 2.4; r_ = .16 + .03 * (k % 3); h_ = .22 + .05 * (k % 4); a = (x + .02 * np.cos(t), y + .30, z + .02 * np.sin(t)); m_ = (x + r_ * .6 * np.cos(t), y + .30 + h_, z + r_ * .6 * np.sin(t)); e_ = (x + r_ * 1.3 * np.cos(t), y + .30 + h_ * .8, z + r_ * 1.3 * np.sin(t))
        beam(grn, a, m_, .012, .012); beam(grn, m_, e_, .06, .008)
GLY = dict(T=[[(0, 1), (.62, 1)], [(.31, 1), (.31, 0)]], B=[[(0, 0), (0, 1), (.5, 1), (.6, .78), (.5, .54), (0, .54)], [(.5, .54), (.65, .28), (.5, 0), (0, 0)]], A=[[(0, 0), (.35, 1), (.7, 0)], [(.13, .36), (.57, .36)]], R=[[(0, 0), (0, 1), (.5, 1), (.62, .76), (.5, .5), (0, .5)], [(.3, .5), (.65, 0)]],
           C=[[(.65, .85), (.4, 1), (.12, .85), (0, .5), (.12, .15), (.4, 0), (.65, .15)]], L=[[(0, 1), (0, 0), (.55, 0)]], Y=[[(0, 1), (.33, .5), (.66, 1)], [(.33, .5), (.33, 0)]], S=[[(.55, .87), (.3, 1), (.05, .8), (.3, .52), (.58, .24), (.3, 0), (.02, .14)]],
           O=[[(.35, 1), (.06, .8), (0, .5), (.06, .2), (.35, 0), (.64, .2), (.7, .5), (.64, .8), (.35, 1)]], N=[[(0, 0), (0, 1), (.62, 0), (.62, 1)]], H=[[(0, 0), (0, 1)], [(.6, 0), (.6, 1)], [(0, .5), (.6, .5)]], E=[[(.55, 1), (0, 1), (0, 0), (.55, 0)], [(0, .52), (.45, .52)]], K=[[(0, 0), (0, 1)], [(.6, 1), (0, .45)], [(.18, .6), (.6, 0)]])
def letter(txt, ax, at, s, mid, y, h):                               # simple stroke lettering on a wall
    w_ = .92 * h; u = -w_ * len(txt) / 2; r_ = s if ax == 1 else -s
    for ch in txt:
        for pl_ in GLY.get(ch, []):
            for (a, b), (c, d) in zip(pl_, pl_[1:]):
                L_ = max(np.hypot(c - a, d - b), .01); n_ = max(1, int(L_ * h / .02))
                for k in range(n_ + 1): p, q = a + (c - a) * k / n_, b + (d - b) * k / n_; v_ = mid + r_ * (u + p * h); B(br2, ax, at, s, v_ - .008, v_ + .008, y + q * h - .008, y + q * h + .008, 0, .012)
        u += w_
# clear what the photos contradict: plan-only consoles, open door leaves, the cabinet block sticking out behind the Concierge
for n_ in (TAB, BAK, FAB):
    if n_ in M: take(n_, within((-1.2, 9.2, -12.75, -11.75)))
for n_ in ('1F_Millwork_Desks__Wood_Walnut', '1F_Millwork_Desks__Stone_Countertop'):
    if n_ in M: take(n_, within((13.5, 16.2, -3.3, -2.6)))
for n_ in ('1F_Doors__Wood_Door', '1F_Doors__Wood_Door_BOH', '1F_Doors__Bronze', '1F_Doors__Bronze_BOH'):
    if n_ in M: take(n_, within((12.0, 13.2, -19.8, -18.5), (13.2, 14.5, -12.6, -11.4), (13.4, 22.0, -4.4, -2.4)))
for n_ in [k for k in M if k.startswith('1F_Furniture') or k.startswith('1F_Millwork')]: take(n_, within((13.4, 18.4, -4.4, -2.98)))   # open cabinet leaves read as furniture
# Salon front: door niche, lettering, plant stands, mirrors, console
ZS = -14.06; door2(1, ZS, 1, 3.0, 4.8, 2.40, pair=True); wall_.box(2.0, 5.8, 2.50, 4.5, -14.19, ZS); letter('BARCLAY SALON', 1, ZS, 1, 3.9, 2.74, .105)
sof = G(); sof.box(1.9, 5.92, 3.25, 3.29, -14.05, -12.95); wall_.box(1.86, 5.94, 3.25, 4.5, -12.93, -12.66)
for x in (2.38, 5.42):
    sconce2(1, ZS, 1, x, 1.85)
    for a in (-.15, .13):
        for b in (-.15, .13): dk2.box(x + a, x + a + .02, 0, .88, -13.72 + b, -13.70 + b)
    dk2.box(x - .16, x + .16, .88, .91, -13.88, -13.56); dk2.box(x - .15, x + .15, .12, .135, -13.87, -13.57); plant(x, -13.72, .91)
ZM = -12.64
for a0, a1 in ((-1.05, 1.45), (6.25, 9.35)):
    frame4(dk2, 1, ZM, 1, a0, a1, .42, 3.15, .05, 0, .05); B(mir, 1, ZM, 1, a0 + .05, a1 - .05, .47, 3.10, 0, .02)
    for k in (1, 2, 3): u = a0 + (a1 - a0) * k / 4; B(dk2, 1, ZM, 1, u - .004, u + .004, .47, 3.10, .02, .026)
    for k in (1, 2): y = .47 + 2.63 * k / 3; B(dk2, 1, ZM, 1, a0 + .05, a1 - .05, y - .004, y + .004, .02, .026)
wood2 = G(); wood2.box(6.65, 8.65, .12, .88, -12.52, -11.98); tl.box(6.62, 8.68, .88, .92, -12.54, -11.95)
for x in (6.68, 7.62, 8.56): wood2.box(x, x + .06, 0, .12, -12.02, -11.96); wood2.box(x, x + .06, 0, .12, -12.52, -12.46)
for x in (6.74, 7.70): frame4(wood2, 1, -11.98, 1, x, x + .86, .18, .82, .04, 0, .012)
for x in (6.95, 7.45, 7.95): lathe(dk2, x, -12.22, [(.07, .92), (.05, 1.0), (.03, 1.10), (.05, 1.18), (.012, 1.30)], 12); lathe(shd, x, -12.22, [(.15, 1.24), (.11, 1.44)], 14)
dk2.box(8.12, 8.66, .93, 1.90, -12.50, -12.44)
# corridor to the north street door: bronze doors, two more Salon doors, closed service doors, coat check, sconces, chairs
def pane(p, q, y0, y1, **k):                                         # reuse the storefront builder on this area's meshes
    global bz, gl; b0, g0 = bz, gl; bz, gl = hb, hg; glazed(p, q, y0, y1, **k); bz, gl = b0, g0
def bronze(ax, at, a0, a1, H=2.35, T=3.05, side=0.0, rows=5):        # pair of glazed bronze doors in a frame with a transom
    P_ = (lambda u: (at, u)) if ax == 0 else (lambda u: (u, at)); m_ = (a0 + a1) / 2; l0, l1 = a0 + side, a1 - side
    for u in sorted({a0, l0, l1, a1}): c = P_(u); hb.box(c[0] - .05, c[0] + .05, 0, T, c[1] - .05, c[1] + .05)
    pane(P_(l0 + .05), P_(m_ - .01), .01, H, cols=2, rows=rows, st=.10); pane(P_(m_ + .01), P_(l1 - .05), .01, H, cols=2, rows=rows, st=.10)
    ob(hb, P_(a0), P_(a1), H, H + .14, .12); ob(hb, P_(a0), P_(a1), T, T + .08, .14); pane(P_(l0 + .05), P_(l1 - .05), H + .14, T, cols=5, rows=1, st=.05, bot=.05, top=.05)
    if side:
        for u, w in ((a0, l0), (l1, a1)): pane(P_(u + .05), P_(w - .05), 0, H, cols=1, rows=rows, st=.03); pane(P_(u + .05), P_(w - .05), H + .14, T, bars=False, st=.03, bot=.03, top=.03)
    for u in (m_ - .06, m_ + .06):
        for s_ in (-1, 1): B(hb, ax, at, s_, u - .012, u + .012, .9, 1.25, .045, .07)
bronze(1, -26.42, 9.98, 11.76); wall_.box(9.80, 11.92, 3.13, 4.5, -26.52, -26.32); bronze(1, -30.15, 10.05, 11.88); wall_.box(10.0, 11.92, 3.13, 4.5, -30.25, -30.05)
for a0, a1 in ((-25.30, -23.45), (-21.28, -19.45)): door2(0, 9.26, 1, a0, a1, 2.40, pair=True, case=.07); wall_.box(9.13, 9.84, 2.72, 4.5, a0 - .06, a1 + .06)
door2(0, 12.96, -1, -19.58, -18.75, 2.40); door2(0, 13.36, -1, -12.44, -11.56, 2.40)
wall_.box(12.865, 13.115, 2.40, 4.5, -19.62, -18.71); wall_.box(13.325, 13.575, 2.40, 4.5, -12.46, -11.54)
wall_.box(13.37, 13.50, 0, 1.02, -17.22, -15.38); wall_.box(13.37, 13.50, 2.12, 4.5, -17.22, -15.38); B(wh, 0, 13.37, -1, -17.24, -15.36, 1.02, 1.07, -.1, .10)
for k in range(24): wood2.box(13.41, 13.44, 1.07 + k * .044, 1.10 + k * .044, -17.20, -15.40)
for u in (-17.2, -16.75, -16.3, -15.85, -15.42): wood2.box(13.39, 13.45, 1.07, 2.12, u - .02, u + .02)
wall_.box(13.28, 13.33, 0, 4.5, -17.96, -17.20); wall_.box(13.28, 13.33, 0, 4.5, -15.40, -14.58)
rf = G(); rf.flat(12.95, 13.40, -17.95, -14.58, .014); put('1F_Arch_Halls_Floor_Coat_Check', rf, '1F_Floor_Public_General')
letter('COAT CHECK', 0, 13.37, -1, -16.3, 2.28, .08); B(wh, 0, 13.0, -1, -17.94, -14.62, 2.62, 2.66, -.36, .03)
for u in (-25.83, -22.30, -18.55): sconce2(0, 9.86, 1, u, 1.85, two=False)
cabinet(0, 12.97, -1, -13.35); plaque(0, 12.97, -1, -14.1, 1.5); plaque(0, 12.97, -1, -18.3, 1.5)
wing(10.35, -13.65, (1, 0)); wing(10.35, -15.20, (1, 0)); wing(12.42, -8.60, (-1, 0))
# restroom vestibule at the west end, and the fountain niche beside it
VST = within((-3.6, -3.1, -11.3, -10.1), (-3.1, -1.9, -12.9, -12.4))   # old door heads sat a foot above the new doors
for n_ in ('1F_Doors__Bronze', '1F_Doors__Bronze_BOH', '1F_Door_Headers', '1F_Door_Headers_BOH'): print('vestibule', n_, len(take(n_, VST)))
door2(0, -3.24, 1, -11.14, -10.34, 2.35, kick=True, knob=-1); door2(1, -12.50, 1, -2.95, -2.08, 2.35, kick=True)
wall_.box(-3.36, -3.23, 2.35, 4.5, -11.17, -10.255); wall_.box(-2.955, -2.045, 2.35, 4.5, -12.65, -12.49); wall_.box(-1.528, -1.398, 2.45, 4.5, -12.11, -10.65)
for a in (-12.19, -10.67): B(wh, 0, -1.395, 1, a, a + .10, 0, 2.45, -.155, .03)       # cased opening, tight to the wall ends
B(wh, 0, -1.395, 1, -12.19, -10.57, 2.45, 2.55, -.155, .03); plaque(0, -3.23, 1, -11.55, 1.6, .15, .18); plaque(0, -3.23, 1, -11.55, 1.38, .26, .14); cabinet(0, -1.395, 1, -10.17, .72)
steel, ss, bl = G(), G(), G(); ZF = -9.425                            # wall-mounted stainless bottle filler, vent and mat (Lobby photo 32; sizes scaled from it)
B(ss, 1, ZF, -1, -1.06, -.64, .60, 1.52, 0, .012); PR = [(.010, .72), (.11, .82), (.11, 1.32), (.010, 1.42)]
for (d0, y0), (d1, y1) in zip(PR, PR[1:]): ss.quad((-1.02, y0, ZF - d0), (-.68, y0, ZF - d0), (-.68, y1, ZF - d1), (-1.02, y1, ZF - d1))
for x in (-1.02, -.68): ss.quad(*[(x, y, ZF - d) for d, y in PR])
frame4(ss, 1, ZF, -1, -.98, -.72, .90, 1.26, .02, .11, .122); B(bl, 1, ZF, -1, -.96, -.74, .92, 1.24, .11, .114); B(ss, 1, ZF, -1, -.88, -.82, 1.18, 1.22, .114, .14)
B(ss, 1, ZF, -1, -.96, -.74, .40, .50, 0, .008)
for k in range(4): B(dk2, 1, ZF, -1, -.945, -.755, .412 + .022 * k, .422 + .022 * k, .008, .010)
dk2.box(-1.38, -.40, .012, .02, -10.43, -9.44); put('1F_Arch_Halls_Bottle_Filler__Steel', ss, c=(.62, .63, .63), m=.5, r=.35); put('1F_Arch_Halls_Bottle_Filler__Light', bl, c=(.10, .22, .75), e=[.05, .16, .75])
# east elevator hall
ZL = -7.225
for a, b in ((14.375, 15.545), (16.765, 17.935), (19.205, 20.375)):
    for u, w in ((a - .17, a + .02), (b - .02, b + .17)): B(steel, 1, ZL, 1, u, w, 0, 2.49, -.03, .03)
    B(steel, 1, ZL, 1, a - .17, b + .17, 2.32, 2.49, -.03, .03); m_ = (a + b) / 2
    for y, r_ in ((2.98, .10),):
        for k in range(16): t0, t1 = k * np.pi / 8, (k + 1) * np.pi / 8; (br2 if b < 20 else lit).add([(m_, y, ZL + .03), (m_ + r_ * np.cos(t0), y + r_ * np.sin(t0), ZL + .03), (m_ + r_ * np.cos(t1), y + r_ * np.sin(t1), ZL + .03)], [[0, 1, 2]])
plaque(1, ZL, 1, 16.15, 1.62, .22, .32); plaque(1, ZL, 1, 18.45, 1.70, .19, .26); plaque(1, ZL, 1, 18.68, 1.70, .19, .26); B(br2, 1, ZL, 1, 18.52, 18.61, 1.16, 1.44, 0, .02); plaque(0, 12.85, -1, -9.05, 1.5, .28, .60)
d_ = M['1F_Elevators__Doors']; q_ = d_['v'][d_['i']]; ea = q_[:, :, 0].min(1) > 0
g = G(); g.add(q_[ea].reshape(-1, 3), np.arange(ea.sum() * 3).reshape(-1, 3)); put('1F_Elevators_East__Doors', g, c=(.42, .27, .13), m=.6, r=.36)
g = G(); g.add(q_[~ea].reshape(-1, 3), np.arange((~ea).sum() * 3).reshape(-1, 3)); put('1F_Elevators__Doors', g, '1F_Elevators__Doors')
hm, hmb = G(), G(); hmb.box(13.9, 21.2, .012, .017, -6.80, -5.62); hm.box(13.96, 21.14, .012, .022, -6.74, -5.68)
bronze(0, 22.25, -6.62, -4.02, H=2.35, T=3.05, side=.42); XE = 22.25
for k in range(8):                                                   # crossed lattice band over the doors
    u = -6.55 + k * .31; beam(hb, (XE - .03, 3.14, u), (XE - .03, 3.50, u + .31), .02, .02); beam(hb, (XE - .03, 3.50, u), (XE - .03, 3.14, u + .31), .02, .02)
ob(hb, (XE, -6.66), (XE, -3.98), 3.50, 3.60, .14); ob(hg, (XE, -6.62), (XE, -4.02), 3.13, 3.50, .01); wall_.box(22.13, 22.37, 3.60, 4.5, -7.45, -3.05)
bmb = G(); bmb.box(22.02, 22.30, 0, 3.60, -7.42, -6.68); bmb.box(22.02, 22.30, 0, 3.60, -3.96, -3.04)
ZC = -3.09; wall_.box(13.80, 18.35, 2.42, 4.5, ZC, -2.96); wall_.box(19.0, 20.6, 2.42, 4.5, ZC, -2.96); wh.box(13.80, 18.35, 0, 2.42, ZC + .02, -2.98); wh.box(19.0, 20.6, 0, 2.42, ZC + .02, -2.98)
for a in (13.95, 14.97, 15.99): frame4(wh, 1, ZC + .02, -1, a, a + .94, .16, 2.34, .03, 0, .02)
door2(1, ZC, -1, 17.08, 18.22, 2.30, pair=True, case=.07); door2(1, ZC, -1, 19.25, 20.35, 2.30, case=.07)
xs2 = G()
for x0_, x1_, z0_, z1_, y in ((22.0, 22.04, -5.5, -5.14, 3.70), (10.72, 11.06, -26.28, -26.24, 3.25)): xs2.box(x0_, x1_, y, y + .18, z0_, z1_)
for n_, g, k in (('Doors__White', wh, dict(c=(.90, .87, .80), r=.45)), ('Walls', wall_, dict(c=(.89, .86, .80))), ('Brass', br2, dict(c=(.62, .47, .22), m=.6, r=.35)), ('Black_Metal', dk2, dict(c=(.10, .09, .08), r=.5)), ('Mirror', mir, 'MZ_Arch_Grand_Ballroom_Details__Mirrors'),
                 ('Wing_Chairs__Leather', lea2, dict(c=(.17, .11, .09), r=.45)), ('Plants', grn, dict(c=(.20, .33, .14))), ('Console__Top', tl, dict(c=(.30, .42, .40), r=.2)), ('Lamp_Shades', shd, dict(c=(.09, .08, .08))), ('Console__Wood', wood2, dict(c=(.27, .13, .08), r=.4)),
                 ('Lights', lit, dict(c=(1, .85, .6), e=[.9, .65, .35])), ('Extinguishers', red2, dict(c=(.62, .10, .08))), ('Stone_Trim', steel, dict(c=(.36, .40, .40), r=.25)), ('Black_Marble', bmb, dict(c=(.09, .10, .10), r=.15)), ('Bronze_Doors', hb, dict(c=(.56, .40, .20), m=.55, r=.38)),
                 ('Mat__Field', hm, dict(c=(.36, .33, .30), r=.95)), ('Mat__Border', hmb, dict(c=(.13, .12, .12), r=.95)), ('Exit_Signs', xs2, dict(c=(.80, .08, .06), e=[.9, .10, .06]))):
    put(f'1F_Arch_Halls_{n_}', g, k) if isinstance(k, str) else put(f'1F_Arch_Halls_{n_}', g, **k)
put('1F_Arch_Halls_Glass', hg, '1F_Windows_Glass'); put('1F_Arch_Halls_Ceiling_Salon_Niche', sof, c=(.93, .91, .86), isCeiling=True)

# ---------- mezzanine outside wall: piers missing between windows (GA-200-01 shows solid wall there) ----------
W_ = 'MZ_Walls_Exterior'; g = G(); g.add(M[W_]['v'], M[W_]['i'])
T_ = np.concatenate([M[k]['v'][M[k]['i']] for k in (W_, 'MZ_Windows__Wall_Exterior')]); nfill = 0
for ax, lo, hi, d0, d1, spans in ((2, -31.2, -30.2, -30.72, -30.30, [(-30.6, 30.6)]), (2, 30.2, 30.9, 30.30, 30.62, [(-31.0, -13.4), (13.0, 31.0)]), (0, -31.6, -30.9, -31.30, -30.96, [(-30.5, 30.5)]), (0, 30.8, 31.5, 30.86, 31.16, [(-30.5, 30.5)])):
    t = T_[(T_[:, :, ax].min(1) < hi) & (T_[:, :, ax].max(1) > lo)][:, :, 2 - ax]; iv = sorted(zip(t.min(1), t.max(1)))
    for s0, s1 in spans:
        c = s0
        for a, b in [*iv, (s1, s1)]:
            if a > c + .06 and c < s1: e_ = min(a, s1) + .02; (g.box(c - .02, e_, MZ, 8.8, d0, d1) if ax == 2 else g.box(d0, d1, MZ, 8.8, c - .02, e_)); nfill += 1
            c = max(c, b)
put(W_, g, W_); print('exterior piers filled', nfill)

# ---------- Grand Ballroom door surrounds (ballroom photos 30, 31, 37): taupe pilasters, carved frieze, two cornices, sign on the ceiling ----------
ds, orn, sg2 = G(), G(), G()
def portal(ax, at, s, l0, l1):                                       # l0..l1 = door leaves; at = wall face
    F = lambda *a: B(ds, ax, at, s, *a); m_ = (l0 + l1) / 2
    F(l0 - .33, l1 + .33, 7.36, 8.80, -.12, .02)
    for a0, a1 in ((l0 - .33, l0 - .08), (l1 + .08, l1 + .33)):
        F(a0, a1, 4.80, 8.80, -.06, .045); F(a0 - .02, a1 + .02, 4.80, 5.12, .045, .09); F(a0 - .01, a1 + .01, 5.12, 5.17, .045, .075)
        for k in range(5): u = a0 + .03 + k * .0425; F(u, u + .02, 5.20, 7.86, .045, .062); F(u, u + .02, 8.14, 8.66, .045, .062)
        F(a0 - .015, a1 + .015, 7.86, 7.92, .045, .085); F(a0 - .03, a1 + .03, 7.92, 7.98, .045, .11)
    for a0, a1 in ((l0 - .08, l0), (l1, l1 + .08)): F(a0, a1, 4.80, 7.42, -.10, .035)
    F(l0, l1, 7.34, 7.42, -.10, .035); frame4(ds, ax, at, s, l0 - .06, l1 + .06, 7.46, 7.92, .03, .02, .045)
    F(l0 - .38, l1 + .38, 7.98, 8.04, .02, .13); F(l0 - .42, l1 + .42, 8.04, 8.10, .02, .19); F(l0 - .36, l1 + .36, 8.66, 8.72, .02, .11); F(l0 - .40, l1 + .40, 8.72, 8.80, .02, .16)
    us = [l0 + .06 + (l1 - l0 - .12) * k / 4 for k in range(5)]; O = lambda *a: B(orn, ax, at, s, *a)
    for u in us:
        O(u - .03, u + .03, 7.66, 7.72, .02, .04); O(u - .008, u + .008, 7.55, 7.83, .02, .032); O(u - .085, u + .085, 7.682, 7.698, .02, .032)
    for a, b in zip(us, us[1:]):
        for k in range(1, 14):
            t = k / 14; u = a + (b - a) * t; h_ = .105 * np.sin(np.pi * t)
            for y in (7.69 + h_, 7.69 - h_): O(u - .011, u + .011, y - .009, y + .009, .02, .034)
    c_ = at + s * .60; (sg2.box(c_ - .01, c_ + .01, 8.58, 8.76, m_ - .18, m_ + .18) if ax == 0 else sg2.box(m_ - .18, m_ + .18, 8.58, 8.76, c_ - .01, c_ + .01))
portal(0, 8.75, -1, 10.735, 12.565); portal(0, 8.75, -1, 15.025, 16.575); portal(1, 2.45, 1, -8.49, -6.94); portal(1, 2.45, 1, 3.03, 4.58)
take('MZ_Arch_Exit_Signs', within((8.8, 9.0, 10, 17), (-9, 5, 2.2, 2.35)))
put('MZ_Arch_Grand_Ballroom_Door_Surrounds', ds, c=(.61, .57, .54), r=.6); put('MZ_Arch_Grand_Ballroom_Door_Surrounds__Ornament', orn, c=(.68, .64, .60), r=.6);
# Empire Ballroom, south wall (Empire photos 1, 14, 15, 27, 33): same surround, plus brass closers, bolt rods and marble thresholds
ds, orn, hw, th = G(), G(), G(), G()
for l0, l1 in ((-4.83, -3.28), (3.03, 4.58)):
    portal(1, -14.40, -1, l0, l1); m_ = (l0 + l1) / 2
    B(th, 1, -14.40, -1, l0, l1, 4.80, 4.822, -.30, .06)
    for q in (-1, 1):
        e_ = m_ + q * (l1 - l0) / 2
        for a, b, y0, y1, d in ((e_ - q * .05, e_ - q * .33, 7.22, 7.29, .06), (m_ + q * .045, m_ + q * .065, 5.86, 7.30, .025), (m_ + q * .035, m_ + q * .075, 7.20, 7.31, .04)): B(hw, 1, -14.40, -1, min(a, b), max(a, b), y0, y1, -.285, -.28 + d)
take('MZ_Arch_Exit_Signs', within((-5, 5, -14.4, -14.2)))
put('MZ_Arch_Empire_Ballroom_Door_Surrounds', ds, c=(.72, .67, .61), r=.6); put('MZ_Arch_Empire_Ballroom_Door_Surrounds__Ornament', orn, c=(.78, .73, .67), r=.6)
put('MZ_Arch_Empire_Ballroom_Door_Surrounds__Brass', hw, 'MZ_Arch_Ballroom_Doors__Brass'); put('MZ_Arch_Empire_Ballroom_Door_Surrounds__Threshold', th, c=(.08, .08, .075), r=.3)
put('MZ_Arch_Exit_Signs__Ceiling_Hung', sg2, c=(.80, .08, .06), e=[.9, .10, .06], isCeiling=True)

# Hallway side of the same doors (Pre-Function photos 23-25, 28, 37-40): white surrounds; Empire doors in a shallow recess, Grand doors at the end of a short passage
DT, DB = 'MZ_Arch_Ballroom_Doors__Trim', 'MZ_Arch_Ballroom_Doors__Brass'
take(DT, within((-5.2, 5, -14.4, -14.2), (-5.2, 5, -14.10, -14.05), (-5.2, 5, -14.04, -13.8), (-9, 5, .3, 1.0), (-9, 5, 1.98, 2.02))); take(DB, within((-5.2, 5, -14.06, -13.9), (-9, 5, 1.9, 2.02)))
take('MZ_Arch_Exit_Signs', within((-5, 5, -13.95, -13.8), (-9, 5, .4, .55)))
ds, orn, keep_, sg2, wh, br2, dk2, pc = G(), G(), sg2, G(), G(), G(), G(), G()
for l0, l1 in ((-4.83, -3.28), (3.03, 4.58)):
    portal(1, -13.96, 1, l0, l1); door2(1, -14.0, 1, l0, l1, 2.54, pair=True)
    ds.box(l0 - .33, l1 + .33, 7.36, 8.80, -14.30, -14.06)
    for a, b in ((l0 - .33, l0), (l1, l1 + .33)): ds.box(a, b, 4.80, 7.36, -14.36, -14.0)
for l0, l1, x0, x1 in ((-8.55, -6.88, -9.2, -6.2), (2.97, 4.64, 2.2, 5.3)):
    portal(1, .49, -1, l0, l1); pc.box(x0, x1, 7.42, 7.46, .60, 1.95)
for l0, l1 in ((-8.49, -6.94), (3.03, 4.58)): door2(1, 1.97, -1, l0, l1, 2.54, pair=True)
sg2 = keep_
for n_, g_, kw in (('', ds, dict(c=(.84, .81, .75), r=.6)), ('__Ornament', orn, dict(c=(.76, .73, .67), r=.6)), ('__Leaves', wh, dict(c=(.86, .83, .77), r=.6)), ('__Brass', br2, dict(like=DB)), ('__Astragal', dk2, dict(c=(.06, .06, .06), r=.6)), ('__Passage_Ceiling', pc, dict(c=(.84, .81, .75), r=.8, isCeiling=True))):
    put('MZ_Arch_Prefunction_Door_Surrounds' + n_, g_, **kw)
    if n_ in ('__Leaves', '__Brass', '__Astragal'): v_ = M['MZ_Arch_Prefunction_Door_Surrounds' + n_]['v']; v_[:, 1] += 4.80

# ---------- grand stair rails and first step (staircase photos 1-7, 12, 14, 15, 26, 31) ----------
GS = '1F_Arch_Grand_Stair_'; IRN, BRS = GS + 'Filigree__Wrought_Iron.002', GS + 'Filigree__Brass_Handrail.001'
# the first riser is carpeted; the black strip in front of it shared a plane with the marble tread and flickered
assert len(take(GS + 'Spandrel__Base', within((-1.70, -1.66, -1.4, -1.1)))) == 1
assert len(take(GS + 'Spandrel__Base', within((-10, -9, -6.5, -6.2), (-10, -9, -3.3, -3.0)))) == 2   # hall strips stood 10 in. off the walls, which carry the base already
# the plaster core under each step was level with the top of the marble tread: sink it 20 mm so only the marble shows
tm = M[GS + 'Marble']['v'][M[GS + 'Marble']['i']]; tops = np.unique(np.round(tm[(np.ptp(tm[:, :, 1], axis=1) < .001)][:, 0, 1], 3))
v_ = M[GS + 'Spandrel__Cream']['v'] = M[GS + 'Spandrel__Cream']['v'].copy(); lv_ = v_[:, 1] > .1
sink = lv_ & (np.abs(v_[:, 1:2] - tops[None]).min(1) < .004); v_[sink, 1] -= .02; print('core corners lowered', int(sink.sum()))
v_ = M[GS + 'Spandrel__Base']['v'] = M[GS + 'Spandrel__Base']['v'].copy()   # side plinths also met the first tread at the same height
v_[(np.abs(v_[:, 1] - .18) < .004) & (v_[:, 0] > -3.3) & (v_[:, 0] < -1.6) & (v_[:, 2] > -2.3), 1] = .17
def flight(ax, at, a0, a1, y0, y1, steps, posts):                    # rail a0,y0 -> a1,y1 (brass centre); steps = (from, to, tread height)
    P3 = lambda a, y: (at, y, a) if ax == 0 else (a, y, at)
    top = lambda a: y0 + (y1 - y0) * (a - a0) / (a1 - a0) - .03
    beam(iron, P3(a0, top(a0) - .008), P3(a1, top(a1) - .008), .03, .018)
    bx = lambda g, a, y, w, h, d: g.box(at - d, at + d, y - h, y + h, a - w, a + w) if ax == 0 else g.box(a - w, a + w, y - h, y + h, at - d, at + d)
    for a in posts:
        h = next(t for lo, hi, t in steps if min(lo, hi) <= a <= max(lo, hi)); bx(iron, a, (h + top(a)) / 2, .02, (top(a) - h) / 2, .02)
    cs = []
    for lo, hi, h in steps:
        lo, hi = sorted((lo, hi)); q = (hi - lo) / 4; cs += [(c, h, q) for c in (lo + q, hi - q) if min(a0, a1) + .05 < c < max(a0, a1) - .05]
    cs.sort()
    for c, h, q in cs:
        yt = top(c) - .012
        for sg in (-1, 1):
            pts = [P3(c + sg * (q + .006) * np.sin(np.pi * t), h + (yt - h) * t) for t in np.linspace(0, 1, 9)]
            for p, r in zip(pts, pts[1:]):                           # square bar, offset level so upright bars keep their thickness
                o = [P3(da, 0) for da in (-.008, .008)]; k_ = [(u[0] - at + d if ax == 0 else u[0], 0, u[2] if ax == 0 else u[2] - at + d) for u, d in ((o[0], -.007), (o[1], -.007), (o[1], .007), (o[0], .007))]
                A, C = [tuple(np.add(p, v)) for v in k_], [tuple(np.add(r, v)) for v in k_]
                for j in range(4): iron.quad(A[j], A[(j + 1) % 4], C[(j + 1) % 4], C[j])
        bx(iron, c, h + .008, .02, .008, .014)
    for (c, h, q), (c2, h2, q2) in zip(cs, cs[1:]):
        if c2 - c < q + q2 + .03 and not any(c < a < c2 for a in posts): bx(brass, (c + c2) / 2, ((h + top(c)) + (h2 + top(c2))) / 4, .02, .025, .016)
iron, brass = G(), G()
d_ = M[IRN]; c_ = d_['v'][d_['i']].mean(1); X, Z = c_[:, 0], c_[:, 2]
cut = ((Z > -2.3) & (X > -3.235)) | ((X < -2.95) & (Z > -3.585) & (Z < -2.3)) | ((Z < -6.655) & (X > -3.03) & ((X < -.455) | (X > 1.215)))
d_['i'] = d_['i'][~cut]
take(BRS, lambda x, z, s, L_: L_ < .1 and ((z > -2.3 and x > -3.2) or (x < -2.95 and -3.585 < z < -2.3) or (z < -6.655 and x > -2.95 and not -.455 < x < 1.215)))
F1 = [(-3.21, -2.87, .89), (-2.87, -2.56, .71), (-2.56, -2.27, .535), (-2.27, -1.97, .36), (-1.97, -1.665, .18)]
for z_ in (-.365, -2.19): flight(1, z_, -3.19, -1.71, 1.89, .975, F1, (-3.19, -1.71))
flight(0, -3.05, -2.41, -3.59, 1.87, 2.60, [(-2.37, -2.67, 1.07), (-2.67, -2.96, 1.25), (-2.96, -3.27, 1.425), (-3.27, -3.61, 1.60)], (-2.41, -3.59))
nx = [-3.04, -2.67, -2.31, -1.96, -1.59, -1.24, -.88, -.47]; F3 = [(a, b, 1.78 + .1783 * k) for k, (a, b) in enumerate(zip(nx, nx[1:]))]
flight(1, -6.69, -3.0, -.48, 2.59, 3.845, F3, (-2.99, -1.74, -.49))
nx = [1.21, 1.56, 1.93, 2.29, 2.65, 3.00, 3.37, 3.73, 4.08, 4.45, 4.80, 5.22]; F4 = [(a, b, 3.025 + .1777 * k) for k, (a, b) in enumerate(zip(nx, nx[1:]))]
flight(1, -6.69, 1.24, 5.19, 3.84, 5.80, F4, (1.24, 2.56, 3.88, 5.19))
# short rail on the wall side of the four steps: brass on two iron posts
n_ = len(take(GS + 'Runner__BrassRods', within((-5.3, -5.1, -3.7, -2.2)))); print('wall rail pieces', n_); assert 0 < n_ < 5
hr = [(-5.16, 1.79, -2.24), (-5.16, 1.79, -2.42), (-5.16, 2.50, -3.60), (-5.16, 2.50, -3.78)]
for p, q in zip(hr, hr[1:]): beam(brass, p, q, .045, .03)
for y, h, z in ((.89, 1.79, -2.30), (1.60, 2.50, -3.72)):
    iron.box(-5.174, -5.146, y, h - .01, z - .014, z + .014); iron.box(-5.182, -5.138, y, y + .02, z - .022, z + .022)
iron.add(d_['v'], d_['i']); put(IRN, iron, IRN); brass.add(M[BRS]['v'], M[BRS]['i']); put(BRS, brass, BRS)

# ---------- Parlour and bar seating (plan positions from GA-100-01; styles from Club photos 01, 14) ----------
# The chairs were plan symbols pulled straight up, so seats, arms and backs ran through each other.
PF = .381                                                            # Parlour floor
def hexa(g, C, f, lo, hi, fl):                                       # lo, hi = 4 local corners (across, y, depth) in the same order; f = way the sitter faces
    P8 = np.array([(C[0] - f[1] * a + f[0] * d, fl + y, C[1] + f[0] * a + f[1] * d) for a, y, d in (*lo, *hi)]); m = P8.mean(0); T = []
    for q in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            a, b, c = P8[list(t)]; T.append(t if np.dot(np.cross(b - a, c - a), (a + b + c) / 3 - m) > 0 else (t[0], t[2], t[1]))
    g.add([p for t in T for p in P8[list(t)]], np.arange(36).reshape(-1, 3))
def bar_(g, C, f, fl, a0, a1, y0, y1, d0, d1, lean=0, tap=0):         # box; top shifted back by lean, narrowed by tap
    r = lambda y, s_, k: [(a0 + k, y, d0 - s_), (a1 - k, y, d0 - s_), (a1 - k, y, d1 - s_), (a0 + k, y, d1 - s_)]
    hexa(g, C, f, r(y0, 0, 0), r(y1, lean, tap), fl)
def arc_(g, C, f, fl, r0, r1, t0, t1, y0, top, n_, out=0):           # curved shell round the back; t = 0 is straight behind the sitter
    ts = np.radians(np.linspace(t0, t1, n_ + 1)); q = lambda t, r_, y: (r_ * np.sin(t), y, -r_ * np.cos(t))
    for t, u in zip(ts, ts[1:]):
        hexa(g, C, f, [q(t, r0, y0), q(t, r1, y0), q(u, r1, y0), q(u, r0, y0)], [q(t, r0 + out, top(t)), q(t, r1 + out, top(t)), q(u, r1 + out, top(u)), q(u, r0 + out, top(u))], fl)
def disc_(g, C, fl, r_, y0, y1, n_=16):
    solid(g, [(C[0] + r_ * np.cos(t), C[1] + r_ * np.sin(t)) for t in np.linspace(0, 2 * np.pi, n_ + 1)[:-1]][::-1], fl + y0, fl + y1)
def legs4(g, C, f, fl, w, d0, d1, h):
    for a in (-w, w - .04):
        for d, k in ((d0, .05), (d1 - .04, 0)): hexa(g, C, f, [(a, 0, d - k), (a + .04, 0, d - k), (a + .04, 0, d + .04 - k), (a, 0, d + .04 - k)], [(a, h, d), (a + .04, h, d), (a + .04, h, d + .04), (a, h, d + .04)], fl)
ST, SB, SD, SW, HC, BC = (G() for _ in range(6))                      # stool leather, stool bronze, taupe seats, dark frames, cream host chairs, cognac barrel chairs
def stool(C, f):
    disc_(SB, C, PF, .23, 0, .03); disc_(SB, C, PF, .03, .03, .64, 8); arc_(SB, C, f, PF, .17, .19, -180, 180, .27, lambda t: .29, 16)
    for a in (0, 90): t = np.radians(a); u = (f[0] * np.cos(t) - f[1] * np.sin(t), f[1] * np.cos(t) + f[0] * np.sin(t)); bar_(SB, C, u, PF, -.01, .01, .272, .288, -.18, .18)
    disc_(ST, C, PF, .225, .64, .75); arc_(ST, C, f, PF, .20, .245, -112, 112, .66, lambda t: .84 + .24 * max(0, np.cos(t * .8)) ** 1.5, 12, .025)
def side(C, f, fl=PF, w=.24):
    legs4(SW, C, f, fl, w, -.23, .23, .36); bar_(SW, C, f, fl, -w, w, .36, .41, -.23, .23); bar_(SD, C, f, fl, -w + .01, w - .01, .41, .48, -.19, .225)
    bar_(SW, C, f, fl, -w, w, .41, .93, -.235, -.21, .07); bar_(SD, C, f, fl, -w + .02, w - .02, .47, .91, -.21, -.165, .06)
def host(C, f, fl=PF, w=.28):                                         # winged, button-back chair with a ring on the back
    legs4(SW, C, f, fl, w - .03, -.22, .25, .33); bar_(HC, C, f, fl, -w, w, .33, .49, -.24, .28); bar_(HC, C, f, fl, -w + .01, w - .01, .49, 1.03, -.30, -.20, .06)
    for a0, a1 in ((-w, -w + .05), (w - .05, w)): hexa(HC, C, f, [(a0, .49, -.20), (a1, .49, -.20), (a1, .49, .04), (a0, .49, .04)], [(a0, 1.01, -.26), (a1, 1.01, -.26), (a1, 1.01, -.16), (a0, 1.01, -.16)], fl)
def barrel(C, f, fl=PF, k=1.0):
    legs4(SW, C, f, fl, .22 * k, -.2 * k, .24 * k, .26); P_ = [(.25 * np.cos(t), -.25 * np.sin(t)) for t in np.linspace(0, np.pi, 11)] + [(-.25, .27), (.25, .27)]   # one-piece D seat
    solid(BC, [(C[0] - f[1] * a * k + f[0] * d * k, C[1] + f[0] * a * k + f[1] * d * k) for a, d in P_][::-1], fl + .26, fl + .46)
    arc_(BC, C, f, fl, .25 * k, .31 * k, -105, 105, .26, lambda t: .64 + .24 * max(0, np.cos(t * .85)) ** 1.5, 14, .02)
    for a0, a1 in ((-.31 * k, -.25 * k), (.25 * k, .31 * k)): bar_(BC, C, f, fl, a0, a1, .26, .645, .07 * k, .22 * k)
unit = lambda a, b: tuple(np.array([b[0] - a[0], b[1] - a[1]]) / np.hypot(b[0] - a[0], b[1] - a[1]))
SEATS = [(-19, -13.3, 6.5, 18.7), (-12.9, -6.5, 7.4, 17.2), (-10.6, -7.1, 17.5, 20.0), (-11.0, -8.2, 2.5, 6.6), (-6.5, -4.95, 7.9, 16.0), (-6.9, -4.2, 2.5, 5.4)]
print('old seat pieces', sum(len(take(n_, within(*SEATS))) for n_ in (FAB, BAK, LEA) if n_ in M))
# bar stools, turned to the counter and stood just clear of it
for a, b in ((612, 300), (566, 391), (547, 452), (540, 508), (538, 609), (550, 675), (566, 736), (614, 819), (668, 869), (838, 303), (887, 391), (905, 452), (909, 508), (911, 614), (899, 677), (885, 740), (832, 822), (781, 871)):
    t = np.arctan2((b / 70 + 4 - 12.0) / 4.69, (a / 70 - 20 + 9.63) / 2.61); p = np.array([-9.63 + 2.61 * np.cos(t), 12.0 + 4.69 * np.sin(t)])
    n_ = np.array([np.cos(t) / 2.61, np.sin(t) / 4.69]); n_ /= np.hypot(*n_); stool(tuple(p + .26 * n_), tuple(-n_))
for tz in (8.19, 11.99, 15.78):                                       # dining side: round tables, pairs, banquette
    for a in (-1, 1):
        for b in (-1, 1): side((-14.71 + a * .56, tz + b * .56), (-a * .7071, -b * .7071))
for x, z in ((-14.99, 10.0), (-14.99, 14.0), (-15.40, 18.0)):
    for a in (-1, 1): side((x + a * .64, z), (-a, 0))
for z in (7.34, 8.19, 9.01, 11.01, 11.63, 12.54, 13.14, 15.33, 16.16, 17.0): side((-17.10, z), (-1, 0))
for x in (-9.20, -8.44): side((x, 18.06), (0, 1)); side((x, 19.50), (0, -1))          # long table by the ramp
host((-10.03, 18.77), (1, 0)); host((-7.69, 18.77), (-1, 0))
for z, d in ((8.72, 1), (10.24, -1), (11.22, 1), (12.76, -1), (13.74, 1), (15.26, -1)): barrel((-5.42 if 9 < z < 15 else -5.55, z), (0, d))   # along the rail
barrel((-6.16, 3.12), (0, 1)); barrel((-6.16, 4.80), (0, -1))
for p in ((-10.21, 3.96), (-8.87, 3.96), (-10.21, 5.62), (-8.87, 5.62)): barrel(p, unit(p, (-9.54, 4.79)), k=1.2)
for p in ((-4.76, 3.12), (-4.76, 4.78)): barrel(p, unit(p, (-5.0, 3.95)), 0)
# Entry Lobby armchairs and side chairs had the same fault (chair style from lobby photo 22)
LC = G(); px = lambda a, b: (a / 70 - 20, b / 70 + 4); old = 0; BC, keep_ = LC, BC
for (a, b), t in (((1270, 318), (1296, 269)), ((1338, 302), (1296, 269)), ((1453, 302), (1497, 269)), ((1522, 318), (1497, 269)), ((1270, 800), (1296, 850)), ((1338, 816), (1296, 850)), ((1453, 816), (1497, 850)), ((1525, 798), (1497, 850)),
                  ((1733, 247), (1748, 306)), ((1733, 366), (1748, 306)), ((1733, 752), (1748, 812)), ((1733, 870), (1748, 812))):
    c = px(a, b); old += sum(len(take(n_, within((c[0] - .36, c[0] + .36, c[1] - .36, c[1] + .36)))) for n_ in (FAB, BAK, LEA) if n_ in M); u = unit(c, px(*t)); barrel((c[0] - .06 * u[0], c[1] - .06 * u[1]), u, 0, 1.12)
BC = keep_
for (a, b), u in (((1326, 431), (0, 1)), ((1466, 431), (0, 1)), ((1268, 489), (1, 0)), ((1525, 489), (-1, 0)), ((1268, 629), (1, 0)), ((1525, 629), (-1, 0)), ((1326, 688), (0, -1)), ((1466, 688), (0, -1))):
    c = px(a, b); old += sum(len(take(n_, within((c[0] - .36, c[0] + .36, c[1] - .36, c[1] + .36)))) for n_ in (FAB, BAK) if n_ in M); side(c, u, 0)
print('old lobby seat pieces', old); put('1F_Furniture_Lobby__Armchair_Fabric', LC, c=(.66, .54, .42), r=.7)
for a, b in ((6.72, 9.63), (10.33, 13.65), (14.65, 17.67)):            # wall banquettes
    SW.box(-18.70, -18.16, PF, PF + .12, a + .02, b - .02); SD.box(-18.72, -18.10, PF + .12, PF + .47, a, b)
    n_ = round((b - a) / .6)
    for k in range(n_): u, w = a + (b - a) * k / n_, a + (b - a) * (k + 1) / n_; hexa(SD, (-18.72, (u + w) / 2), (1, 0), [((u - w) / 2 + .006, .47, 0), ((w - u) / 2 - .006, .47, 0), ((w - u) / 2 - .006, .47, .17), ((u - w) / 2 + .006, .47, .17)], [((u - w) / 2 + .006, 1.02, 0), ((w - u) / 2 - .006, 1.02, 0), ((w - u) / 2 - .006, 1.02, .10), ((u - w) / 2 + .006, 1.02, .10)], PF)
got = take(TAB, within((-9.8, -7.9, 18.2, 19.4))); print('long table pieces', len(got)); assert got
SW.box(-9.71, -8.02, PF + .70, PF + .74, 18.36, 19.18)                # long table on two pedestals
for x in (-9.32, -8.41): SW.box(x - .06, x + .06, PF + .04, PF + .70, 18.70, 18.84); SW.box(x - .07, x + .07, PF, PF + .05, 18.50, 19.04)
for n_, g, c_, m_, r_ in (('Bar_Stool_Leather', ST, (.34, .15, .09), 0, .42), ('Bar_Stool_Bronze', SB, (.34, .24, .14), .6, .4), ('Dining_Taupe', SD, (.50, .45, .39), 0, .7), ('Dining_Frames', SW, (.13, .08, .06), 0, .4),
                          ('Dining_Cream', HC, (.80, .73, .61), 0, .6), ('Barrel_Cognac', BC, (.50, .25, .13), 0, .45)): put('1F_Furniture_Parlour__' + n_, g, c=c_, m=m_, r=r_)

# ---------- display case behind the Concierge (site description; bays from GA-100-01) ----------
got = take('1F_Arch_Halls_Doors__White', within((13.9, 16.96, -3.2, -2.9))); assert len(got) == 4, len(got)
v_ = M['1F_Walls_Interior_Public']['v'] = M['1F_Walls_Interior_Public']['v'].copy()   # solid block that filled the third bay
q_ = (v_[:, 0] > 15.6) & (v_[:, 0] < 17) & (v_[:, 2] > -3.1) & (v_[:, 2] < -2.9); assert q_.any(); v_[q_, 2] = -2.638
cw, cb, cg, cs, cl = (G() for _ in range(5)); FZ, BZ_ = -3.07, -2.64; BAYS = ((13.94, 14.78), (14.92, 15.76), (15.90, 16.74)); Y0, Y1 = .42, 2.26
cw.box(16.93, 18.35, 0, 2.42, FZ, -2.98)                              # wall either side of the closet doors
ed = [13.80] + [u for b in BAYS for u in b] + [16.93]
for a, b in zip(ed[::2], ed[1::2]): cw.box(a, b, 0, 2.42, FZ, BZ_)
for a, b in BAYS:
    cw.box(a, b, 0, Y0, FZ, BZ_); cw.box(a, b, Y1, 2.42, FZ, BZ_); cs.box(a, b, Y0, Y1, BZ_ - .02, BZ_)
    for w_, o in ((.045, .03), (.018, .045)): frame4(cb, 1, FZ, -1, a - .045 if o == .03 else a, b + .045 if o == .03 else b, Y0 - (.045 if o == .03 else 0), Y1 + (.045 if o == .03 else 0), w_, 0, o)
    for k in range(1, 5): y = Y0 + (Y1 - Y0) * k / 5; cg.box(a + .01, b - .01, y - .006, y + .006, -3.01, BZ_ - .025); cb.box(a + .005, b - .005, y - .010, y + .010, -3.022, -3.01)
    cg.quad((a + .02, Y0 + .02, FZ - .02), (a + .02, Y1 - .02, FZ - .02), (b - .02, Y1 - .02, FZ - .02), (b - .02, Y0 + .02, FZ - .02)); cl.box(a + .03, b - .03, Y1 - .02, Y1 - .005, -2.98, -2.94)
    cb.box(b - .075, b - .055, 1.22, 1.38, FZ - .06, FZ - .045)
put('1F_Arch_Display_Case__White', cw, '1F_Arch_Halls_Doors__White'); put('1F_Arch_Display_Case__Brass', cb, c=(.74, .56, .26), m=.7, r=.3); put('1F_Arch_Display_Case__Glass', cg, '1F_Windows_Glass')
put('1F_Arch_Display_Case__Back', cs, c=(.86, .80, .68), r=.6); put('1F_Arch_Display_Case__Light', cl, c=(1, .88, .66), e=[.95, .75, .48])

# ---------- Club Lounge (Club photos 01-14, positions from GA-100-01) ----------
CF = .391; CP = lambda a, b: (a / 55 - 32, b / 55 + 3)
KN = 'white brass dark wood glass mirror cream lead cogn navy taupe tan steel print canvas lampw green blackg book screen carp'.split()
K_ = {k: G() for k in KN}; wall_c = G()
CR = (-31, -18.95, 6.45, 29.6)
print('old club seats', sum(len(take(n_, within(CR))) for n_ in (FAB, BAK, LEA) if n_ in M))
print('old club tables', len(take(TAB, within((-24.7, -21.7, 25.6, 26.9), (-19.8, -19.05, 13.5, 15.6), (-19.8, -19.05, 26.0, 27.7), (-22.0, -20.9, 14.0, 15.2), (-24.7, -23.9, 17.5, 18.4)))))
# end wall: exterior doors sit behind a papered wall; the storefront drawn east of them is solid wall on the plan
for n_ in ('1F_Windows_Glass', '1F_Windows__Wall_Exterior', '1F_Windows__Window_Frame'): print(n_, len(take(n_, within((-21.4, -6.7, 30.2, 30.75)))))
ew = G(); ew.add(M['1F_Walls_Exterior']['v'], M['1F_Walls_Exterior']['i'])
for a, b, d in ((-21.17, -16.60, 30.48), (-15.30, -12.90, 30.48), (-12.90, -6.83, 30.30)): ew.box(a, b, 0, 4.5, 30.0, d)
ew.box(-16.60, -15.30, 0, 1.15, 30.0, 30.48); ew.box(-16.60, -15.30, 3.60, 4.5, 30.0, 30.48); ew.box(-23.07, -21.15, 2.95, 4.5, 30.0, 30.48); ew.box(-23.07, -21.15, 0, .39, 29.68, 30.48)
put('1F_Walls_Exterior', ew, '1F_Walls_Exterior')
frame4(K_['dark'], 1, 30.42, 1, -16.60, -15.30, 1.15, 3.60, .06, -.08, 0); K_['dark'].box(-15.97, -15.93, 1.2, 3.55, 30.34, 30.42); K_['glass'].quad((-16.55, 1.2, 30.38), (-15.35, 1.2, 30.38), (-15.35, 3.55, 30.38), (-16.55, 3.55, 30.38))
for a, b in ((-23.05, -22.12), (-22.10, -21.17)): K_['steel'].box(a, b, .40, 2.93, 30.28, 30.34); frame4(K_['steel'], 1, 30.34, 1, a + .12, b - .12, .55, 2.75, .05, 0, .015)
wall_c.box(-24.60, -18.93, CF - .02, 4.5, 29.50, 29.67)
# doors: closed white panelled leaves in place of the brown slabs
take('1F_Doors__Wood_Door_BOH', within((-19.96, -19.03, 29.3, 29.6), (-29.9, -29.7, 22.1, 23.3))); take('1F_Doors__Bronze_BOH', within((-19.96, -19.03, 29.3, 29.6), (-29.9, -29.7, 22.1, 23.3)))
keepW, keepB, keepD = wh, br2, dk2; wh, br2, dk2 = G(), G(), G()
door2(0, -19.02, -1, 28.55, 29.42, 2.35, case=.08); door2(0, -24.57, 1, 28.48, 29.40, 2.35, case=.08); door2(0, -24.57, 1, 17.80, 18.56, 2.35, case=.08); door2(1, 22.09, -1, -29.76, -28.92, 2.35, case=.08)
plaque(0, -24.55, 1, 28.22, 1.5, .16, .2); plaque(0, -30.4, 1, 17.32, 1.5)
for g, k in ((wh, 'white'), (br2, 'brass'), (dk2, 'dark')): lift_(g, CF); K_[k].add(g.v, g.i)
wh, br2, dk2 = keepW, keepB, keepD
for a, b, c, d in ((-19.03, -18.92, 28.50, 29.52), (-24.72, -24.58, 28.38, 29.52), (-24.72, -24.58, 17.68, 18.70)): wall_c.box(a, b, CF + 2.43, 4.5, c, d)
wall_c.box(-29.82, -28.88, CF + 2.43, 3.09, 22.10, 22.28)
for a, b in ((17.55, 17.80), (18.56, 18.72)): wall_c.box(-24.72, -24.58, 0, 4.5, a, b)
wall_c.box(-25.52, -24.60, 0, 4.5, 18.60, 18.72); wall_c.box(-25.32, -24.60, 0, 4.5, 17.40, 17.56)
# French doors to the private dining room
for a, b in ((-28.91, -28.06), (-28.05, -27.20)):
    frame4(K_['white'], 1, 17.46, -1, a, b, CF + .01, CF + 2.42, .10, 0, .045); K_['white'].box(a + .1, b - .1, CF + .11, CF + .30, 17.42, 17.46)
    w = (b - a - .2) / 3
    for k in (1, 2): K_['white'].box(a + .1 + k * w - .01, a + .1 + k * w + .01, CF + .3, CF + 2.32, 17.425, 17.455)
    for k in range(1, 6): y = CF + .3 + k * 2.02 / 6; K_['white'].box(a + .1, b - .1, y - .01, y + .01, 17.425, 17.455)
    K_['glass'].quad((a + .1, CF + .3, 17.44), (b - .1, CF + .3, 17.44), (b - .1, CF + 2.32, 17.44), (a + .1, CF + 2.32, 17.44))
for u in (-28.10, -28.01): K_['brass'].box(u - .015, u + .015, CF + .98, CF + 1.16, 17.40, 17.42)
wall_c.box(-28.92, -27.19, CF + 2.42, 4.5, 17.42, 17.60)
# three lit banquette niches on the street side: mirror, dark leather bench, white panelled base
for z0, z1 in ((6.69, 9.41), (10.57, 13.43), (14.59, 17.19)):
    wall_c.box(-30.62, -30.46, 0, 4.5, z0 - .05, z1 + .05); wall_c.box(-30.46, -29.93, CF + 2.42, 4.5, z0 - .05, z1 + .05); K_['white'].box(-30.46, -29.96, CF, CF + .38, z0, z1); frame4(K_['white'], 0, -29.96, 1, z0 + .1, (z0 + z1) / 2 - .05, CF + .08, CF + .32, .025, 0, .012); frame4(K_['white'], 0, -29.96, 1, (z0 + z1) / 2 + .05, z1 - .1, CF + .08, CF + .32, .025, 0, .012)
    K_['lead'].box(-30.38, -29.92, CF + .38, CF + .48, z0 + .01, z1 - .01); n_ = 3
    for k in range(n_):
        u, w = z0 + .01 + (z1 - z0 - .02) * k / n_, z0 + .01 + (z1 - z0 - .02) * (k + 1) / n_; h_ = (w - u) / 2 - .006
        hexa(K_['lead'], (-30.40, (u + w) / 2), (1, 0), [(-h_, .48, 0), (h_, .48, 0), (h_, .48, .13), (-h_, .48, .13)], [(-h_, .96, 0), (h_, .96, 0), (h_, .96, .07), (-h_, .96, .07)], CF)
    K_['white'].box(-30.46, -30.36, CF + .97, CF + 1.0, z0, z1); K_['lampw'].box(-30.45, -30.42, CF + 1.0, CF + 1.03, z0 + .05, z1 - .05); K_['lampw'].box(-30.45, -30.42, CF + 2.38, CF + 2.41, z0 + .05, z1 - .05)
    m_ = (z0 + z1) / 2; frame4(K_['dark'], 0, -30.46, 1, m_ - 1.08, m_ + 1.08, CF + 1.22, CF + 2.18, .09, 0, .05); K_['mirror'].box(-30.46, -30.445, CF + 1.31, CF + 2.09, m_ - .99, m_ + .99)
# seats
def dine(C, f, col='tan', w=.25):                                     # curved leather dining chair on dark legs (photo 12)
    legs4(K_['dark'], C, f, CF, w - .02, -.2, .22, .30); bar_(K_['dark'], C, f, CF, -w, w, .30, .35, -.23, .25); bar_(K_[col], C, f, CF, -w, w, .35, .48, -.23, .25)
    arc_(K_[col], (C[0] + .10 * f[0], C[1] + .10 * f[1]), f, CF, .31, .37, -44, 44, .40, lambda t: .90 - .05 * abs(t), 6, .05)
def wingc(C, f, col, seat=None, k=1.0):                                # wing chair: tall back, wings running into the arms, nailhead edge
    w = .37 * k; q = K_[col]; legs4(K_['dark'], C, f, CF, w - .03, -.30, .33, .20); bar_(q, C, f, CF, -w, w, .20, .34, -.34, .38); bar_(K_[seat or col], C, f, CF, -w + .09, w - .09, .34, .47, -.26, .38)
    bar_(q, C, f, CF, -w + .012, w - .012, .34, 1.16, -.38, -.26, .08, .01)
    for a0, a1 in ((-w, -w + .08), (w - .08, w)):
        hexa(q, C, f, [(a0, .34, -.30), (a1, .34, -.30), (a1, .34, .36), (a0, .34, .36)], [(a0, .64, -.32), (a1, .64, -.32), (a1, .62, .30), (a0, .62, .30)], CF)
        a0, a1 = a0 + .006 * (a0 < 0), a1 - .006 * (a1 > 0)
        hexa(q, C, f, [(a0, .60, -.33), (a1, .60, -.33), (a1, .60, .12), (a0, .60, .12)], [(a0, 1.14, -.42), (a1, 1.14, -.42), (a1, 1.12, -.18), (a0, 1.12, -.18)], CF)
def armc(C, f, col='lead'):                                            # low club chair with sloping arms (photo 11)
    w = .36; q = K_[col]; legs4(K_['dark'], C, f, CF, w - .02, -.28, .32, .16); bar_(q, C, f, CF, -w, w, .16, .30, -.32, .36); bar_(q, C, f, CF, -w + .07, w - .07, .30, .45, -.24, .35); bar_(q, C, f, CF, -w + .012, w - .012, .30, .85, -.36, -.26, .05)
    for a0, a1 in ((-w, -w + .06), (w - .06, w)): hexa(q, C, f, [(a0, .30, -.30), (a1, .30, -.30), (a1, .30, .35), (a0, .30, .35)], [(a0, .84, -.38), (a1, .84, -.38), (a1, .58, .33), (a0, .58, .33)], CF)
def high(C, f):                                                        # counter-height leather chair (photo 11)
    for a in (-.20, .16):
        for d in (-.18, .16): bar_(K_['dark'], C, f, CF, a, a + .04, 0, .62, d, d + .04)
    bar_(K_['dark'], C, f, CF, -.18, .18, .22, .25, .165, .19); bar_(K_['dark'], C, f, CF, -.18, .18, .30, .33, -.17, -.15); bar_(K_['lead'], C, f, CF, -.23, .23, .62, .74, -.21, .21)
    arc_(K_['lead'], (C[0] + .06 * f[0], C[1] + .06 * f[1]), f, CF, .26, .31, -52, 52, .70, lambda t: 1.10 - .04 * abs(t), 6, .04)
E_, W__, N__, S__ = (1, 0), (-1, 0), (0, -1), (0, 1)
for b in (238, 308, 458, 528, 673, 744): dine((-28.80, b / 55 + 3), W__)
for b in (371, 432, 494, 555, 617): dine((-27.74, b / 55 + 3), E_)
K_['white'].box(-26.60, -26.02, CF, CF + .38, 9.12, 14.88); K_['lead'].box(-26.62, -26.02, CF + .38, CF + .48, 9.12, 14.88)      # banquette along the partition
for k in range(6): u = 9.12 + .96 * k; K_['lead'].box(-26.16, -26.02, CF + .48, CF + .98, u + .006, u + .954)
for a, z in ((235, 6.93), (381, 6.93), (297, 17.0)): dine((a / 55 - 32 - .03, z), E_); dine((a / 55 - 32 + 1.52, z), W__)
for z, d in ((9.50, S__), (11.08, N__), (12.93, S__), (14.52, N__)): wingc((-24.62, z), d, 'lead')
for b, a in ((0, 1), (60, 1), (120, 1), (180, 1), (240, 1), (300, 1)):   # private dining room, not photographed
    t = np.radians(b + 30); dine((-27.83 + 1.22 * np.cos(t), 19.93 + 1.22 * np.sin(t)), (-np.cos(t), -np.sin(t)), 'taupe')
# communal high table and the corner around it
HX, HZ = -21.25, 15.45; K_['wood'].box(HX - .85, HX + .85, CF + .99, CF + 1.05, HZ - .52, HZ + .52); K_['wood'].box(HX - .72, HX + .72, CF + .90, CF + .99, HZ - .42, HZ + .42)
for x in (HX - .74, HX + .66):
    for z in (HZ - .44, HZ + .36): K_['wood'].box(x, x + .08, CF, CF + .9, z, z + .08)
for x in (HX - .38, HX + .38): high((x, HZ - .70), S__); high((x, HZ + .70), N__)
for z in (HZ - .26, HZ + .26): high((HX - 1.02, z), E_); high((HX + 1.02, z), W__)
wingc((-22.22, 13.86), S__, 'navy'); wingc((-19.55, 13.90), (-.5, .866), 'navy')
for p in ((-19.62, 16.10), (-19.62, 17.68)): armc(p, unit(p, (-20.45, 16.89)))
# reception desk, mahogany back panel and credenza
for n_ in ('1F_Millwork_Desks__Wood_Walnut', '1F_Millwork_Desks__Stone_Countertop'): got = take(n_, within((-23.9, -22.8, 18.5, 21.8), (-19.1, -17.8, 18.4, 19.2), (-19.1, -17.8, 20.9, 21.7))); print(n_, len(got)); assert len(got) == 3
W_g = K_['wood']; W_g.box(-23.68, -23.04, CF, CF + .72, 18.76, 21.56); W_g.box(-23.76, -22.96, CF + .72, CF + .77, 18.69, 21.60); W_g.box(-23.10, -22.98, CF + .77, CF + .98, 18.75, 20.6); W_g.box(-23.16, -22.94, CF + .98, CF + 1.01, 18.72, 20.63)
for k in range(5): u = 18.80 + k * .55; frame4(W_g, 0, -23.04, 1, u + .03, u + .52, CF + .10, CF + .66, .04, 0, .018)
W_g.box(-25.32, -25.26, CF, CF + 2.75, 18.72, 21.60)
for k in range(4): u = 18.74 + k * .715; frame4(W_g, 0, -25.26, 1, u + .03, u + .69, CF + .95, CF + 2.65, .04, 0, .018)
W_g.box(-25.26, -24.72, CF, CF + .82, 18.74, 21.58); W_g.box(-25.26, -24.70, CF + .82, CF + .86, 18.73, 21.59)
def lamp(x, z, y): lathe(K_['brass'], x, z, [(0, y + .03), (.08, y + .03), (.08, y), (.02, y + .05), (.02, y + .34), (0, y + .34)], 10); lathe(K_['cream'], x, z, [(.17, y + .30), (.14, y + .55)], 14)
lamp(-23.35, 21.25, CF + .77); K_['blackg'].box(-23.30, -23.27, CF + .80, CF + 1.08, 19.3, 19.8); armc((-24.15, 20.2), E_)
# bookcases with brass task lamps either side of the green doors
for z0, z1, s in ((18.50, 18.98, 1), (21.14, 21.62, -1)):
    bk, fr = (z0, z1) if s > 0 else (z1, z0); W_g.box(-18.96, -18.02, CF, CF + .10, z0, z1); W_g.box(-18.98, -18.0, CF + 1.22, CF + 1.26, z0 - .0, z1); W_g.box(-18.96, -18.02, CF + .1, CF + 1.22, *sorted((bk, bk + s * .03)))
    for a in (-18.96, -18.06): W_g.box(a, a + .04, CF + .1, CF + 1.22, z0, z1)
    for y in (.12, .68):
        q = lambda x0, x1, y0, y1, a, b, t: hexa(K_['book'] if t else W_g, (0, 0), (0, 1), [(-x0, y0, a), (-x1, y0, a), (-x1, y0, a - s * .03), (-x0, y0, a - s * .03)], [(-x0, y1, b), (-x1, y1, b), (-x1, y1, b - s * .03), (-x0, y1, b - s * .03)], CF)
        q(-18.92, -18.06, y, y + .46, fr - s * .04, bk + s * .10, 0); K_['brass'].box(-18.92, -18.06, CF + y + .05, CF + y + .07, *sorted((fr - s * .02, fr)))
        for k in range(3): x = -18.88 + k * .28; q(x, x + .23, y + .04, y + .36, fr - s * .02, bk + s * .16, 1)
    x = -18.49; m_ = (z0 + z1) / 2 - s * .10; lathe(K_['brass'], x, m_, [(0, CF + 1.29), (.08, CF + 1.28), (.08, CF + 1.26)], 10); K_['brass'].box(x - .01, x + .01, CF + 1.26, CF + 1.72, m_ - .01, m_ + .01); K_['brass'].box(x - .01, x + .01, CF + 1.70, CF + 1.72, *sorted((m_, m_ + s * .20))); lathe(K_['brass'], x, m_ + s * .20, [(.02, CF + 1.72), (.10, CF + 1.61)], 12); lathe(K_['lampw'], x, m_ + s * .20, [(.0, CF + 1.63), (.07, CF + 1.63)], 10)
# south room: leather wing chairs, computer desks, joined tables, television
for z, d in ((22.66, S__), (24.24, N__)): wingc((-19.72, z), d, 'lead'); wingc((-24.02, z), d, 'cogn'); wingc((-21.85, z - .05), d, 'lead', 'taupe')
solid(K_['wood'], [(-21.85 + .3 * np.cos(t), 23.40 + .3 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 17)[:-1]][::-1], CF + .52, CF + .55); K_['dark'].box(-21.88, -21.82, CF + .02, CF + .52, 23.37, 23.43); K_['dark'].box(-22.03, -21.67, CF, CF + .02, 23.22, 23.58)
for z0, z1 in ((24.92, 25.92), (26.72, 27.72)):
    K_['dark'].box(-24.54, -23.96, CF + .70, CF + .75, z0, z1); m_ = (z0 + z1) / 2
    for x in (-24.52, -24.02):
        for z in (z0 + .02, z1 - .07): K_['dark'].box(x, x + .05, CF, CF + .7, z, z + .05)
    K_['steel'].box(-24.36, -24.33, CF + .92, CF + 1.28, m_ - .28, m_ + .28); K_['screen'].box(-24.33, -24.325, CF + .96, CF + 1.26, m_ - .26, m_ + .26); K_['steel'].box(-24.40, -24.28, CF + .75, CF + .92, m_ - .05, m_ + .05); K_['white'].box(-24.20, -24.08, CF + .75, CF + .765, m_ - .2, m_ + .2)
    c = (-23.66, m_ + .12); legs4(K_['dark'], c, W__, CF, .22, -.2, .22, .42); bar_(K_['cream'], c, W__, CF, -.22, .22, .42, .49, -.2, .23); bar_(K_['dark'], c, W__, CF, -.22, .22, .49, 1.02, -.235, -.21, .06); bar_(K_['taupe'], c, W__, CF, -.18, .18, .60, .98, -.225, -.185, .05)
K_['dark'].box(-24.50, -24.02, CF + .46, CF + .50, 26.09, 26.55); K_['blackg'].box(-24.46, -24.08, CF + .50, CF + .80, 26.13, 26.51)
for x in (-24.48, -24.08):
    for z in (26.11, 26.49): K_['dark'].box(x, x + .04, CF, CF + .46, z, z + .04)
for z in (25.95, 26.86):
    K_['wood'].box(-22.02, -21.18, CF + .70, CF + .75, z - .45, z + .45); K_['dark'].box(-21.65, -21.55, CF + .05, CF + .7, z - .05, z + .05); K_['dark'].box(-21.86, -21.34, CF, CF + .05, z - .26, z + .26)
def hostc(C, f):
    global SW, HC
    a, b = SW, HC; SW, HC = K_['dark'], K_['taupe']; host(C, f, CF); SW, HC = a, b
for z in (25.93, 26.88): hostc((-22.32, z), E_); hostc((-20.88, z), W__)
for p in ((-22.62, 28.72), (-20.84, 28.72)): wingc(p, unit(p, (-21.73, 27.9)), 'navy')
K_['blackg'].box(-19.13, -19.06, CF + 1.35, CF + 2.12, 24.72, 26.08)
K_['dark'].box(-19.46, -19.08, CF + .72, CF + .75, 25.12, 25.72); frame4(K_['dark'], 0, -19.08, -1, 25.12, 25.72, CF + .72, CF + .84, .015, 0, .015)
for z in (25.16, 25.66): beam(K_['dark'], (-19.44, CF, z), (-19.10, CF + .72, z), .03, .03); beam(K_['dark'], (-19.10, CF, z), (-19.44, CF + .72, z), .03, .03)
# pictures, picture lights, sconces
def pic(ax, at, s, u, y, w, h, fr='dark', im='print', lit_=True, mat_=.07, ft=.04):
    frame4(K_[fr], ax, at, s, u - w / 2, u + w / 2, CF + y - h / 2, CF + y + h / 2, ft, 0, .04); B(K_['cream' if im == 'print' else im], ax, at, s, u - w / 2 + ft, u + w / 2 - ft, CF + y - h / 2 + ft, CF + y + h / 2 - ft, 0, .015)
    if im == 'print': k = ft + mat_; B(K_['print'], ax, at, s, u - w / 2 + k, u + w / 2 - k, CF + y - h / 2 + k, CF + y + h / 2 - k, .015, .018)
    if lit_: B(K_['brass'], ax, at, s, u - .2, u + .2, CF + y + h / 2 + .10, CF + y + h / 2 + .14, .10, .16); B(K_['brass'], ax, at, s, u - .01, u + .01, CF + y + h / 2 + .10, CF + y + h / 2 + .12, 0, .10); B(K_['lampw'], ax, at, s, u - .18, u + .18, CF + y + h / 2 + .092, CF + y + h / 2 + .099, .11, .15)
for z in (10.29, 13.72): pic(0, -25.21, 1, z, 1.75, 1.35, 1.0, 'brass', 'canvas', ft=.09)
keepB, keepS, keepL = br2, shd, lit; br2, shd, lit = K_['brass'], K_['blackg'], K_['lampw']
for z in (9.32, 12.0, 14.70): sconce2(0, -25.21, 1, z, CF + 1.75, two=False)
br2, shd, lit = keepB, keepS, keepL
for x, y, w, h, l in ((-24.95, 1.85, .85, .62, True), (-24.62, 1.18, .52, .36, True), (-23.95, 1.70, .36, .48, False), (-23.10, 1.75, .40, .36, False), (-22.35, 2.05, .78, .60, True), (-22.45, 1.22, .55, .42, True), (-21.65, 1.50, .24, .28, False), (-21.25, 1.80, .30, .34, False)): pic(1, 6.42, 1, x, y, w, h, lit_=l)
lathe_c = [(-23.35 + .55 * np.cos(t), 6.44 + .38 * np.sin(t)) for t in np.linspace(0, np.pi, 11)]; solid(K_['wood'], lathe_c[::-1], CF + .12, CF + .84)
for x in (-23.85, -22.9): K_['wood'].box(x, x + .05, CF, CF + .12, 6.46, 6.51)
pic(0, -22.82, -1, 13.22, 1.65, .95, 1.75, lit_=False, mat_=.12, ft=.06)
for x in (-21.95, -20.20): pic(1, 13.37, 1, x, 1.85, .82, .70, lit_=False, mat_=.10)
pic(0, -19.04, -1, 15.35, 1.85, 1.05, 1.45, 'brass', lit_=False, mat_=.12, ft=.05)
pic(1, 17.35, -1, -25.75, 1.62, .72, .92, 'brass', 'canvas', ft=.08)
# vestibule: lantern, chest and mirror
LX, LZ = -15.75, 20.05; K_['brass'].box(LX - .008, LX + .008, 3.10, 4.48, LZ - .008, LZ + .008); lathe(K_['brass'], LX, LZ, [(.02, 3.14), (.10, 3.06), (.19, 3.02), (.19, 2.98), (0, 2.98)], 16); lathe(K_['brass'], LX, LZ, [(.19, 2.60), (.19, 2.56), (.10, 2.54), (0, 2.50)], 16); lathe(K_['glass'], LX, LZ, [(.18, 2.60), (.18, 2.98)], 16)
for t in np.arange(6) * np.pi / 3: x, z = LX + .185 * np.cos(t), LZ + .185 * np.sin(t); K_['brass'].box(x - .008, x + .008, 2.58, 3.0, z - .008, z + .008)
for t in np.arange(4) * np.pi / 2: x, z = LX + .07 * np.cos(t), LZ + .07 * np.sin(t); K_['cream'].box(x - .012, x + .012, 2.62, 2.76, z - .012, z + .012); lathe(K_['lampw'], x, z, [(.0, 2.76), (.018, 2.79), (0, 2.84)], 8)
CH = [(-15.45 + .72 * np.cos(t), 18.47 + .52 * np.sin(t)) for t in np.linspace(0, np.pi, 13)]; solid(K_['wood'], CH[::-1], CF + .12, CF + .88); solid(K_['wood'], [(-15.45 + 1.04 * (a + 15.45), 18.47 + 1.04 * (b - 18.47)) for a, b in CH][::-1], CF + .88, CF + .91)
for a, b in ((-16.05, 18.50), (-14.91, 18.50), (-15.75, 18.86), (-15.21, 18.86)): K_['wood'].box(a, a + .06, CF, CF + .12, b, b + .06)
frame4(K_['wood'], 1, 18.45, 1, -15.95, -14.95, CF + 1.15, CF + 2.25, .09, 0, .05); K_['mirror'].box(-15.86, -15.04, CF + 1.24, CF + 2.16, 18.455, 18.475)
# chandeliers have near-black shades
sh_ = M['1F_Arch_Club_Chandelier_Shades']; sh_['mat']['c'][:3] = srgb((.10, .10, .13)); sh_['mat']['e'] = [0, 0, 0]
for x, z in ((-21.9, 24.0), (-21.9, 27.4), (-22.2, 16.6)):
    for t in np.arange(6) * np.pi / 3: lathe(K_['lampw'], x + .42 * np.cos(t), z + .42 * np.sin(t), [(0, 3.075), (.085, 3.075)], 10)
put('1F_Walls_Club_Lounge', wall_c, '1F_Walls_Interior_Public')
CM = dict(white=dict(c=(.90, .87, .80), r=.45), brass=dict(c=(.66, .50, .25), m=.65, r=.35), dark=dict(c=(.12, .08, .06), r=.4), wood=dict(c=(.24, .125, .08), r=.35), cream=dict(c=(.88, .83, .72), r=.8), lead=dict(c=(.15, .09, .07), r=.42),
          cogn=dict(c=(.62, .36, .15), r=.45), navy=dict(c=(.12, .135, .165), r=.5), taupe=dict(c=(.60, .51, .44), r=.75), tan=dict(c=(.60, .37, .19), r=.5), steel=dict(c=(.55, .56, .57), m=.4, r=.4), print=dict(c=(.42, .40, .36), r=.7), canvas=dict(c=(.32, .30, .20), r=.6),
          lampw=dict(c=(1, .90, .72), e=[.95, .78, .50]), blackg=dict(c=(.04, .04, .05), r=.2), book=dict(c=(.62, .50, .38), r=.6), screen=dict(c=(.30, .62, .80), e=[.12, .30, .42]))
CN = dict(white='Trim__White', brass='Fixtures__Brass', dark='Furniture__Dark_Wood', wood='Millwork__Mahogany', cream='Textile__Cream', lead='Seating__Dark_Leather', cogn='Seating__Cognac_Leather', navy='Seating__Navy_Tufted', taupe='Seating__Taupe', tan='Seating__Tan_Leather', steel='Doors_and_Metal__Steel',
          print='Art__Prints', canvas='Art__Oil_Paintings', lampw='Lights', blackg='Screens__Black', book='Bookcases__Books', screen='Computers__Screen')
for k, g in K_.items():
    if k in CM and len(g.i): put('1F_Arch_Club_' + CN[k], g, **CM[k])
put('1F_Arch_Club_Glass', K_['glass'], '1F_Windows_Glass'); put('1F_Arch_Club_Mirrors', K_['mirror'], 'MZ_Arch_Grand_Ballroom_Details__Mirrors')

# ---------- space between the Grand Ballroom entrances: no connecting doors on site (GA-200-01 draws one at each end) ----------
CD = within((-7.15, -6.0, .8, 1.8), (2.1, 3.2, .8, 1.8))
for n_ in ('MZ_Doors__Wood_Door', 'MZ_Doors__Bronze', 'MZ_Door_Headers'): got = take(n_, CD); assert len(got) == 2, (n_, len(got))
g = G(); g.add(M['MZ_Walls_Interior_Public']['v'], M['MZ_Walls_Interior_Public']['i'])
g.box(-6.24, -6.11, MZ, 8.8, .84, 1.74); g.box(2.15, 2.28, MZ, 8.8, .84, 1.71); put('MZ_Walls_Interior_Public', g, 'MZ_Walls_Interior_Public')

g = G(); g.add(M[GS + 'Marble']['v'], M[GS + 'Marble']['i'])          # four short steps: marble runs to the wall pier
for y, a, b in ((1.07, -2.705, -2.365), (1.245, -3.005, -2.665), (1.425, -3.305, -2.965), (1.605, -3.605, -3.265)): g.box(-5.41, -5.28, .89, y, a, b)
g.box(-5.43, -5.405, 1.40, 1.635, -3.28, -2.95); put(GS + 'Marble', g, GS + 'Marble')

# ---------- write ----------
def weld(v, i):
    q = np.round(v * SCALE).astype('<i2'); u, inv = np.unique(q, axis=0, return_inverse=True); i = inv.reshape(-1)[i]
    ok = (i[:, 0] != i[:, 1]) & (i[:, 1] != i[:, 2]) & (i[:, 0] != i[:, 2]); return u, i[ok]
raw, meshes, mats, seen = bytearray(), [], [], {}
nodes, gm, acs, bvs, gb = [], [], [], [], bytearray()
def view(b): bvs.append(dict(buffer=0, byteOffset=len(gb), byteLength=len(b))); gb.extend(b); gb.extend(b'\0' * (-len(gb) % 4)); return len(bvs) - 1
for name in sorted(M):
    d = M[name]; u, i = weld(d['v'], d['i']); assert len(u) < 65536 and len(i), name
    key = json.dumps(d['mat'], sort_keys=True)
    if key not in seen: seen[key] = len(mats); mats.append(d['mat'])
    raw += u.tobytes() + i.astype('<u2').tobytes()
    meshes.append({**d['meta'], 'mat': seen[key], 'vc': len(u), 'ic': int(i.size)})
    f = (u / SCALE).astype('<f4')
    acs.append(dict(bufferView=view(f.tobytes()), componentType=5126, count=len(f), type='VEC3', min=f.min(0).tolist(), max=f.max(0).tolist()))
    acs.append(dict(bufferView=view(i.astype('<u2').tobytes()), componentType=5123, count=int(i.size), type='SCALAR'))
    gm.append(dict(name=name, primitives=[dict(attributes=dict(POSITION=len(acs) - 2), indices=len(acs) - 1, material=seen[key])]))
    nodes.append(dict(name=name, mesh=len(gm) - 1))
def gmat(k, m):
    e = m.get('e') or [0, 0, 0]; top = max(max(e), 1)
    o = dict(name=f'mat_{k:02d}', doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=m['c'], metallicFactor=m['m'], roughnessFactor=m['r']))
    if max(e) > 0: o['emissiveFactor'] = [x / top for x in e]
    if m['c'][3] < .99: o['alphaMode'] = 'BLEND'
    return o
# the new-carpet layer sits under its own parent so it can be hidden in Blender
new = [k for k, x in enumerate(nodes) if M[x['name']]['meta'].get('layer')]; nodes.append(dict(name='NEW_CARPET_CUK14811', children=new))
js = json.dumps(dict(asset=dict(version='2.0', generator='build_v14.py'), scene=0, scenes=[dict(nodes=[k for k in range(len(nodes)) if k not in new])], nodes=nodes,
     meshes=gm, materials=[gmat(k, m) for k, m in enumerate(mats)], accessors=acs, bufferViews=bvs, buffers=[dict(byteLength=len(gb))]), separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
open(DST, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(gb)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(gb), 0x004E4942) + gb)
co = zlib.compressobj(9, zlib.DEFLATED, -15); z_ = co.compress(bytes(raw)) + co.flush()
pay = json.dumps(dict(scale=SCALE, totalRawBytes=len(raw), materials=mats, meshes=meshes, b64=base64.b64encode(z_).decode()), separators=(',', ':'))
html = html[:m0.start(1)] + pay + html[m0.end(1):]
open(HTML, 'w', encoding='utf8', newline='').write(html)
print(len(meshes), 'meshes', sum(m['ic'] for m in meshes) // 3, 'tris; html', len(html), 'glb', len(js) + len(gb))
