"""Build v9 from the v7 GLB: writes the v9 GLB and swaps MODEL_PAYLOAD in index.html.

  python tools/build_v9.py <v7.glb> <v9.glb> index.html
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
            for x0, x1, z0, z1, _ in pl['lifts']: g.box(x0, x1, y0 + 2.34, y1, z0, z1)
        put(n_, g, n_)
    for x0, x1, z0, z1, s in pl['lifts']:
        zm = (z0 + z1) / 2; m_ = (x0 + x1) / 2
        lift.box(x0, m_ - .006, y0 + .01, y0 + 2.30, zm - .02, zm + .02); lift.box(m_ + .006, x1, y0 + .01, y0 + 2.30, zm - .02, zm + .02)
        a, b_ = z0 - .015, z1 + .015
        frame.box(x0, x0 + .05, y0, y0 + 2.34, a, b_); frame.box(x1 - .05, x1, y0, y0 + 2.34, a, b_); frame.box(x0 + .05, x1 - .05, y0 + 2.29, y0 + 2.34, a, b_)
        c0, c1 = (z0 - 1.55, z0 - .12) if s > 0 else (z1 + .12, z1 + 1.55); cars.box(m_ - .84, m_ + .84, y0 + .02, y0 + 2.45, c0, c1)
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
    put(f'{fl}_Elevators__Doors', lift, c=(.50, .47, .42), m=.6, r=.4); put(f'{fl}_Elevators__Frames', frame, 'MZ_Doors__Bronze')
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
HANG_S = [(sx(400), sz(y)) for y in (381, 505, 632)] + [(sx(604), sz(y)) for y in (246, 373)] + \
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

# ---------- floors: one existing finish per room; "parquet" was woven carpet ----------
drop('MZ_Arch_Empire_Ballroom_Details__Parquet'); drop('MZ_Arch_Grand_Ballroom_Details__Parquet')
for a in ('210_Empire', '220_Grand'):
    lo, hi = f'MZ_Floor_{a}_Ballroom__Carpet_CA-200-01_Lighter', f'MZ_Floor_{a}_Ballroom__Carpet_CA-210-01_Darker'
    g = G(); g.add(M[lo]['v'], M[lo]['i']); g.add(M[hi]['v'], M[hi]['i']); put(f'MZ_Floor_{a}_Ballroom__Carpet', g, lo, texType=4); drop(lo); drop(hi)
for fl, pl in PLAN.items():
    for n_, polys in pl['floors'].items(): g = G(); prism(g, polys, None, BASE[fl] + .01); put(n_, g, n_)   # straight edges at wall and door lines
FLOORS = {'MZ_Floor_210_Empire_Ballroom__Carpet': (.66, .58, .48), 'MZ_Floor_220_Grand_Ballroom__Carpet': (.66, .58, .48),
          '1F_Floor_160_Barclay_Salon': (.66, .58, .48), '1F_Floor_130_Concierge': (.72, .62, .47), 'MZ_Floor_230_Morgan_Suite': (.55, .46, .38),
          'MZ_Floor_230_Rockefeller_Suite': (.62, .62, .62), 'MZ_Floor_230_Vanderbilt_Suite': (.62, .62, .62), 'MZ_Floor_230_Astor_Suite': (.62, .62, .62),
          'MZ_Floor_Public_General': (.54, .50, .45), '1F_Arch_Grand_Stair_Runner__Carpet': (.50, .40, .28)}
TEX = {'1F_Floor_160_Barclay_Salon': 4, '1F_Arch_Grand_Stair_Runner__Carpet': 9, 'MZ_Floor_230_Rockefeller_Suite': 10, 'MZ_Floor_230_Vanderbilt_Suite': 10, 'MZ_Floor_230_Astor_Suite': 10}
for k_, c_ in FLOORS.items(): M[k_]['mat']['c'][:3] = srgb(c_)
for k_, t_ in TEX.items(): M[k_]['meta']['texType'] = t_
M['1F_Arch_Concierge_Blue_Panels']['meta']['texType'] = 11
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
js = json.dumps(dict(asset=dict(version='2.0', generator='build_v9.py'), scene=0, scenes=[dict(nodes=[k for k in range(len(nodes)) if k not in new])], nodes=nodes,
     meshes=gm, materials=[gmat(k, m) for k, m in enumerate(mats)], accessors=acs, bufferViews=bvs, buffers=[dict(byteLength=len(gb))]), separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
open(DST, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(gb)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(gb), 0x004E4942) + gb)
co = zlib.compressobj(9, zlib.DEFLATED, -15); z_ = co.compress(bytes(raw)) + co.flush()
pay = json.dumps(dict(scale=SCALE, totalRawBytes=len(raw), materials=mats, meshes=meshes, b64=base64.b64encode(z_).decode()), separators=(',', ':'))
html = html[:m0.start(1)] + pay + html[m0.end(1):]
open(HTML, 'w', encoding='utf8', newline='').write(html)
print(len(meshes), 'meshes', sum(m['ic'] for m in meshes) // 3, 'tris; html', len(html), 'glb', len(js) + len(gb))
