"""Build v12 from the v7 GLB: writes the v12 GLB and swaps MODEL_PAYLOAD in index.html.

  python tools/build_v12.py <v7.glb> <v12.glb> index.html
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
W1 = 1.61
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
# west elevator hall: same carpet as the stair landing it runs into
g = G(); g.add(M['1F_Arch_Grand_Stair_Runner__Carpet']['v'], M['1F_Arch_Grand_Stair_Runner__Carpet']['i'])
for r_ in P1['raised']:
    if r_['y'] > 1.5: prism(g, r_['polys'], 0, 1.612)
put('1F_Arch_Grand_Stair_Runner__Carpet', g, '1F_Arch_Grand_Stair_Runner__Carpet')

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
js = json.dumps(dict(asset=dict(version='2.0', generator='build_v12.py'), scene=0, scenes=[dict(nodes=[k for k in range(len(nodes)) if k not in new])], nodes=nodes,
     meshes=gm, materials=[gmat(k, m) for k, m in enumerate(mats)], accessors=acs, bufferViews=bvs, buffers=[dict(byteLength=len(gb))]), separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
open(DST, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(gb)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(gb), 0x004E4942) + gb)
co = zlib.compressobj(9, zlib.DEFLATED, -15); z_ = co.compress(bytes(raw)) + co.flush()
pay = json.dumps(dict(scale=SCALE, totalRawBytes=len(raw), materials=mats, meshes=meshes, b64=base64.b64encode(z_).decode()), separators=(',', ':'))
html = html[:m0.start(1)] + pay + html[m0.end(1):]
open(HTML, 'w', encoding='utf8', newline='').write(html)
print(len(meshes), 'meshes', sum(m['ic'] for m in meshes) // 3, 'tris; html', len(html), 'glb', len(js) + len(gb))
