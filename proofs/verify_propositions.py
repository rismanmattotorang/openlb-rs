#!/usr/bin/env python3
"""Machine checks for the propositions that carry the openlb-rs design.

Every check is either exact (rational arithmetic, exhaustive enumeration) or a
bitwise floating-point comparison.  Lattice tables are parsed from the vendored
OpenLB source, so the checks validate the constants that will actually be ported.

Usage:  python3 -I proofs/verify_propositions.py [path/to/vendors/openlb]
Exit status is non-zero if any check fails.
"""
import itertools, math, random, re, struct, sys
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "vendors" / "openlb"
SRC = (ROOT / "src" / "descriptor" / "definition" / "common.h").read_text()
random.seed(20261220)
RESULTS = []


def record(pid, name, ok, detail=""):
    RESULTS.append((pid, name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {pid:4s} {name}" + (f"  -- {detail}" if detail else ""))


# --------------------------------------------------------------------------- parsing
def parse_descriptor(d, q):
    def block(kind, name):
        m = re.search(rf"{kind}\s+{name}<{d},{q}>(?:\[[^\]]*\])*\s*=\s*\{{(.*?)\}};", SRC, re.S)
        if not m:
            raise KeyError((name, d, q))
        return m.group(1)
    c_raw = re.findall(r"\{([^{}]*)\}", block("int", "c"))
    c = [tuple(int(x) for x in row.split(",")) for row in c_raw]
    opp = [int(x) for x in re.findall(r"-?\d+", block("int", "opposite"))]
    t = [Fr(int(a), int(b)) for a, b in re.findall(r"\{\s*(-?\d+)\s*,\s*(\d+)\s*\}", block("Fraction", "t"))]
    m = re.search(rf"Fraction\s+cs2<{d},{q}>\s*=\s*\{{\s*(\d+)\s*,\s*(\d+)\s*\}};", SRC)
    cs2 = Fr(int(m.group(1)), int(m.group(2)))
    assert len(c) == q and len(t) == q and len(opp) == q, (d, q, len(c), len(t), len(opp))
    return c, t, opp, cs2


DESCRIPTORS = {}
for (d, q) in [(2, 5), (2, 9), (3, 7), (3, 13), (3, 15), (3, 19), (3, 27)]:
    try:
        DESCRIPTORS[f"D{d}Q{q}"] = (d,) + parse_descriptor(d, q)
    except Exception as e:  # report, do not hide
        print(f"[WARN] could not parse D{d}Q{q}: {e!r}")


# --------------------------------------------------------------------------- P1 isotropy
def gaussian_moment(idx, cs2):
    """Moment of the continuous Maxwellian weight: Isserlis / Wick formula."""
    n = len(idx)
    if n == 0:
        return Fr(1)
    if n % 2:
        return Fr(0)
    first, rest = idx[0], idx[1:]
    total = Fr(0)
    for k, other in enumerate(rest):
        if other == first:
            total += cs2 * gaussian_moment(rest[:k] + rest[k + 1:], cs2)
    return total


def isotropy_order(d, c, t, cs2, max_order=6):
    for n in range(max_order + 1):
        for idx in itertools.combinations_with_replacement(range(d), n):
            lat = sum(t[i] * math.prod(c[i][a] for a in idx) for i in range(len(c)))
            if lat != gaussian_moment(tuple(idx), cs2):
                return n - 1
    return max_order


iso = {}
for name, (d, c, t, opp, cs2) in DESCRIPTORS.items():
    iso[name] = isotropy_order(d, c, t, cs2)
need = {"D2Q9": 5, "D3Q15": 5, "D3Q19": 5, "D3Q27": 5, "D2Q5": 3, "D3Q7": 3}
ok = all(iso.get(k, -1) >= v for k, v in need.items() if k in iso)
record("P1", "lattice moments equal Maxwellian moments (exact)", ok,
       ", ".join(f"{k}:order {v}" for k, v in iso.items()))

# --------------------------------------------------------------------------- P2 opposite
ok = True
for name, (d, c, t, opp, cs2) in DESCRIPTORS.items():
    for i in range(len(c)):
        ok &= tuple(-x for x in c[i]) == c[opp[i]] and t[i] == t[opp[i]] and opp[opp[i]] == i
record("P2", "opposite table is a weight-preserving involution with c[opp i] = -c[i]", ok)


# --------------------------------------------------------------------------- P3 collision invariants
def feq_dev(i, rho, u, d, c, t, cs2):
    """OpenLB stores f_i - t_i; this is equilibrium<D>::secondOrder of src/dynamics/lbm.h."""
    cu = sum(Fr(c[i][a]) * u[a] for a in range(d))
    usq = sum(x * x for x in u)
    inv = 1 / cs2
    return rho * t[i] * (1 + inv * cu + inv * inv * Fr(1, 2) * cu * cu - inv * Fr(1, 2) * usq) - t[i]


def moments(f, d, c, t):
    rho = sum(f) + 1  # sum of t_i is 1
    j = [sum(f[i] * c[i][a] for i in range(len(c))) for a in range(d)]
    return rho, j


ok = True
for name in ("D2Q9", "D3Q19", "D3Q27"):
    d, c, t, opp, cs2 = DESCRIPTORS[name]
    for _ in range(25):
        f = [Fr(random.randint(-200, 200), 10007) for _ in c]
        omega = Fr(random.randint(1, 1999), 1000)
        rho, j = moments(f, d, c, t)
        u = [x / rho for x in j]
        post = [f[i] + omega * (feq_dev(i, rho, u, d, c, t, cs2) - f[i]) for i in range(len(c))]
        rho2, j2 = moments(post, d, c, t)
        ok &= (rho2 == rho) and (j2 == j)
record("P3", "BGK conserves mass and momentum exactly for every omega", ok, "75 random rational states")

# --------------------------------------------------------------------------- P4 equilibrium positivity
detail = []
ok = True
for name in ("D2Q9", "D3Q19", "D3Q27"):
    d, c, t, opp, cs2 = DESCRIPTORS[name]
    worst = None
    steps = 40 if d == 2 else 10
    grid = [Fr(k, steps) for k in range(-steps, steps + 1)]
    for u in itertools.product(grid, repeat=d):
        usq = sum(x * x for x in u)
        mn = min(feq_dev(i, Fr(1), u, d, c, t, cs2) + t[i] for i in range(len(c)))
        if mn < 0 and (worst is None or usq < worst):
            worst = usq
        if usq <= Fr(1, 3):
            ok &= mn >= 0
    detail.append(f"{name}: first negative at |u|^2={float(worst):.4f}")
record("P4", "second-order equilibrium is non-negative for |u|^2 <= cs^2 = 1/3", ok, "; ".join(detail))


# --------------------------------------------------------------------------- P5 periodic shift
def ps_check(d, c, shape, pad):
    ext = [n + 2 * pad for n in shape]
    proj = [math.prod(ext[a + 1:]) for a in range(d)]
    N = math.prod(ext)
    q = len(c)
    base = [[random.random() for _ in range(N)] for _ in range(q)]
    delta = [sum(c[i][a] * proj[a] for a in range(d)) for i in range(q)]

    def lin(x):
        return sum((x[a] + pad) * proj[a] for a in range(d))
    ok = True
    steps = 5
    shift = [0] * q  # rotation state: logical cell n lives at physical (n + shift) mod N
    ref = [col[:] for col in base]
    for _ in range(steps):
        # explicit reference streaming on the padded block
        new = [col[:] for col in ref]
        for i in range(q):
            for x in itertools.product(*[range(-pad + 1, n + pad - 1) for n in shape]):
                src = tuple(x[a] - c[i][a] for a in range(d))
                new[i][lin(x)] = ref[i][lin(src)]
        ref = new
        for i in range(q):
            shift[i] -= delta[i]  # the whole propagation step: one integer update per population
    # compare only cells whose whole upstream cone stays inside the block
    for i in range(q):
        for x in itertools.product(*[range(-pad + steps, n + pad - steps) for n in shape]):
            if base[i][(lin(x) + shift[i]) % N] != ref[i][lin(x)]:
                return False
    return ok


d, c, *_ = DESCRIPTORS["D2Q9"]
ok = ps_check(d, c, (9, 7), 6)
d, c, *_ = DESCRIPTORS["D3Q19"]
ok &= ps_check(d, c, (5, 4, 6), 6)
record("P5", "periodic shift (pointer rotation by c_i . projection) equals explicit streaming", ok,
       "D2Q9 and D3Q19, 5 steps, padded blocks")


# --------------------------------------------------------------------------- 2D solver for P6, P7
D2 = DESCRIPTORS["D2Q9"]


def collide_cell(f, omega):
    d, c, t, opp, cs2 = D2
    rho = 1.0
    for v in f:
        rho += v
    jx = sum(f[i] * c[i][0] for i in range(9))
    jy = sum(f[i] * c[i][1] for i in range(9))
    ux, uy = jx / rho, jy / rho
    usq = ux * ux + uy * uy
    out = []
    for i in range(9):
        cu = c[i][0] * ux + c[i][1] * uy
        w = float(t[i])
        feq = rho * w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq) - w
        out.append(f[i] + omega * (feq - f[i]))
    return out


def init_field(nx, ny):
    rnd = random.Random(7)
    return {(x, y): [1e-3 * (rnd.random() - 0.5) for _ in range(9)] for x in range(nx) for y in range(ny)}


def step_single(F, nx, ny, omega, order=None):
    cells = list(F.keys())
    if order:
        order.shuffle(cells)
    post = {}
    for xy in cells:
        post[xy] = collide_cell(F[xy], omega)
    c = D2[1]
    return {(x, y): [post[((x - c[i][0]) % nx, (y - c[i][1]) % ny)][i] for i in range(9)]
            for x in range(nx) for y in range(ny)}


def step_blocks(F, nx, ny, omega, cuts):
    """Blocks are x-slabs with a one-cell halo, synchronised after collision."""
    c = D2[1]
    bounds = list(zip([0] + cuts, cuts + [nx]))
    out = {}
    posts = []
    for (a, b) in bounds:
        posts.append({(x, y): collide_cell(F[(x, y)], omega) for x in range(a, b) for y in range(ny)})
    for k, (a, b) in enumerate(bounds):
        local = dict(posts[k])
        for hx in (a - 1, b):  # halo exchange: copy post-collision data from the owning block
            gx = hx % nx
            owner = next(i for i, (p, r) in enumerate(bounds) if p <= gx < r)
            for y in range(ny):
                local[(hx, y)] = posts[owner][(gx, y)]
        for x in range(a, b):
            for y in range(ny):
                out[(x, y)] = [local[(x - c[i][0], (y - c[i][1]) % ny)][i] for i in range(9)]
    return out


nx, ny, omega = 24, 10, 1.7
A = init_field(nx, ny)
B = init_field(nx, ny)
C = init_field(nx, ny)
rnd = random.Random(3)
for _ in range(30):
    A = step_single(A, nx, ny, omega)
    B = step_blocks(B, nx, ny, omega, [5, 11, 12, 19])
    C = step_single(C, nx, ny, omega, order=rnd)
bits = lambda F: b"".join(struct.pack("<9d", *F[k]) for k in sorted(F))
record("P6", "block decomposition with overlap 1 is bitwise identical to the single block", bits(A) == bits(B),
       "D2Q9 BGK, 5 blocks, 30 steps, IEEE binary64")
record("P7", "collision result is independent of cell visiting order (bitwise)", bits(A) == bits(C),
       "random permutation each step")

# --------------------------------------------------------------------------- P8 CSE
rnd = random.Random(11)
same = diff = 0
for _ in range(20000):
    a, b, c_, d_ = (rnd.uniform(-2, 2) * 10.0 ** rnd.randint(-3, 3) for _ in range(4))
    tree = (a * b + c_) * (a * b + c_) + (a * b + c_) * d_
    s = a * b + c_            # value numbering: reuse of an identical subexpression
    dag = s * s + s * d_
    assert tree == dag
    re1 = (a + b) + c_
    re2 = a + (b + c_)        # reassociation: not an identity in IEEE arithmetic
    same += re1 == re2
    diff += re1 != re2
record("P8", "CSE by value numbering is bitwise exact; reassociation is not", diff > 0,
       f"reassociation changed {diff} of {same + diff} sums")


# --------------------------------------------------------------------------- P9 deviation storage in binary32
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


rnd = random.Random(5)
err_full = err_dev = 0.0
for _ in range(20000):
    w = float(D2[2][rnd.randrange(9)])
    eps = rnd.uniform(-1e-4, 1e-4) * w           # weakly compressible perturbation
    err_full += abs((f32(w + eps) - f32(w)) - eps)   # store f, recover f - w
    err_dev += abs(f32(eps) - eps)                   # store f - w directly
ratio = err_full / err_dev
record("P9", "storing f_i - t_i reduces binary32 representation error of the perturbation", ratio > 1e3,
       f"mean absolute error ratio = {ratio:.3g}")


# --------------------------------------------------------------------------- P10 LPT bound
def lpt(jobs, m):
    loads = [0] * m
    for j in sorted(jobs, reverse=True):
        loads[loads.index(min(loads))] += j
    return max(loads)


def opt(jobs, m):
    best = [sum(jobs)]
    jobs = sorted(jobs, reverse=True)

    def rec(k, loads):
        if max(loads) >= best[0]:
            return
        if k == len(jobs):
            best[0] = max(loads)
            return
        seen = set()
        for i in range(m):
            if loads[i] in seen:
                continue
            seen.add(loads[i])
            loads[i] += jobs[k]
            rec(k + 1, loads)
            loads[i] -= jobs[k]
    rec(0, [0] * m)
    return best[0]


rnd = random.Random(2)
worst = Fr(0)
ok = True
for _ in range(600):
    m = rnd.randint(2, 4)
    jobs = [rnd.randint(1, 40) for _ in range(rnd.randint(m, 9))]
    r = Fr(lpt(jobs, m), opt(jobs, m))
    worst = max(worst, r)
    ok &= r <= Fr(4, 3) - Fr(1, 3 * m)
tight = Fr(lpt([5, 5, 4, 4, 3, 3, 3], 3), opt([5, 5, 4, 4, 3, 3, 3], 3))
record("P10", "LPT block assignment obeys Graham's bound 4/3 - 1/(3m)", ok and tight == Fr(11, 9),
       f"worst random ratio {float(worst):.4f}; tight instance m=3 gives 11/9")


# --------------------------------------------------------------------------- P11 reproducible reduction
def tree_sum(vals):
    vals = list(vals)
    n = 1
    while n < len(vals):
        n *= 2
    vals += [0.0] * (n - len(vals))
    while len(vals) > 1:
        vals = [vals[i] + vals[i + 1] for i in range(0, len(vals), 2)]
    return vals[0]


def tree_sum_partitioned(vals, cuts):
    """Ranks reduce aligned sub-trees, then combine: the global tree shape is unchanged."""
    n = 1
    while n < len(vals):
        n *= 2
    padded = list(vals) + [0.0] * (n - len(vals))
    leaves = n // cuts
    parts = [tree_sum(padded[k * leaves:(k + 1) * leaves]) for k in range(cuts)]
    return tree_sum(parts)


rnd = random.Random(9)
vals = [rnd.uniform(-1, 1) * 10 ** rnd.randint(-8, 8) for _ in range(4096)]
ref = tree_sum(vals)
ok = all(tree_sum_partitioned(vals, k) == ref for k in (1, 2, 4, 8, 16, 64))
def plain_sum(vals):
    """Left to right. The built-in sum() compensates rounding errors since Python 3.12."""
    s = 0.0
    for v in vals:
        s += v
    return s


naive = {plain_sum(plain_sum(vals[a:a + 4096 // k]) for a in range(0, 4096, 4096 // k)) for k in (1, 2, 4, 8, 16, 64)}
record("P11", "fixed-shape reduction tree is independent of the rank count; naive rank sums are not",
       ok and len(naive) > 1, f"naive summation produced {len(naive)} distinct results")

# --------------------------------------------------------------------------- P12 forward-mode AD
class Dual:
    __slots__ = ("v", "d")

    def __init__(self, v, d=Fr(0)):
        self.v, self.d = Fr(v), Fr(d)

    def _c(o):
        return o if isinstance(o, Dual) else Dual(o)

    def __add__(s, o): o = Dual._c(o); return Dual(s.v + o.v, s.d + o.d)
    __radd__ = __add__
    def __sub__(s, o): o = Dual._c(o); return Dual(s.v - o.v, s.d - o.d)
    def __rsub__(s, o): return Dual._c(o) - s
    def __mul__(s, o): o = Dual._c(o); return Dual(s.v * o.v, s.d * o.v + s.v * o.d)
    __rmul__ = __mul__
    def __truediv__(s, o): o = Dual._c(o); return Dual(s.v / o.v, (s.d * o.v - s.v * o.d) / (o.v * o.v))
    def __rtruediv__(s, o): return Dual._c(o) / s


d, c, t, opp, cs2 = DESCRIPTORS["D3Q19"]
ok = True
for _ in range(10):
    f = [Fr(random.randint(-200, 200), 10007) for _ in c]
    om = Fr(random.randint(1, 1999), 1000)
    rho, j = moments(f, d, c, t)
    u = [x / rho for x in j]
    omd = Dual(om, 1)
    for i in range(len(c)):
        feq = feq_dev(i, rho, u, d, c, t, cs2)
        post = Dual(f[i]) + omd * (Dual(feq) - Dual(f[i]))
        ok &= post.d == feq - f[i]
    # derivative with respect to one population, through rho and u, against a symmetric difference
    k = random.randrange(len(c))
    fd = [Dual(v, 1 if n == k else 0) for n, v in enumerate(f)]
    rho_d = sum(fd, Dual(0)) + 1
    u_d = [sum((fd[i] * c[i][a] for i in range(len(c))), Dual(0)) / rho_d for a in range(d)]
    cu = sum((u_d[a] * c[5][a] for a in range(d)), Dual(0))
    usq = sum((x * x for x in u_d), Dual(0))
    inv = 1 / cs2
    feq5 = rho_d * t[5] * (1 + inv * cu + inv * inv * Fr(1, 2) * cu * cu - inv * Fr(1, 2) * usq) - t[5]

    def feq5_at(h):
        g = list(f); g[k] += h
        r, jj = moments(g, d, c, t)
        return feq_dev(5, r, [x / r for x in jj], d, c, t, cs2)
    h = Fr(1, 10 ** 9)
    fdiff = (feq5_at(h) - feq5_at(-h)) / (2 * h)
    ok &= abs(feq5.d - fdiff) < Fr(1, 10 ** 12)
record("P12", "dual-number evaluation of the collision yields the exact derivative", ok,
       "d/d omega exact; d f_eq/d f_k agrees with central difference to 1e-12")

# --------------------------------------------------------------------------- P13 roofline arithmetic
def transfers(accesses, ways=64, line=64):
    """Bytes moved by a write-back, write-allocate LRU cache for (address, is_write) pairs."""
    cache, moved = {}, 0
    for address, write in accesses:
        tag = address // line
        dirty = cache.pop(tag, None)
        if dirty is None:
            moved += line                       # load, also for a write (write-allocate)
            if len(cache) >= ways:
                moved += line * cache.pop(next(iter(cache)))
        cache[tag] = bool(dirty) or write
    return moved + line * sum(cache.values())


rows, exact = [], True
CELLS = 1024                                    # whole cache lines, far larger than the cache
for q, s in ((19, 4), (19, 8), (27, 4), (27, 8)):
    column = CELLS * s
    src = [[(i * column + k * s, False) for i in range(q)] for k in range(CELLS)]
    own = [[(a, True) for a, _ in cell] for cell in src]
    other = [[(a + q * column, True) for a, _ in cell] for cell in src]
    ps = transfers(x for k in range(CELLS) for x in src[k] + own[k]) / CELLS
    ab = transfers(x for k in range(CELLS) for x in src[k] + other[k]) / CELLS
    exact &= ps == 2 * q * s and ab == 3 * q * s
    rows.append(f"D3Q{q}/{'f32' if s == 4 else 'f64'}: {ps:.0f} vs {ab:.0f} B")
record("P13", "bytes per cell update: in-place 2qs against two-lattice 3qs", exact, "; ".join(rows))

# --------------------------------------------------------------------------- summary
failed = [r for r in RESULTS if not r[2]]
print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} propositions verified.")
sys.exit(1 if failed else 0)
