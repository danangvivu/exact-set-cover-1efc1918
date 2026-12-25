import os

# Deterministic per-set noise (byte fields) for randomized greedy trials.
NOISE = (
    0x1030100010300030301020001030100020002020303000102030002000303030200030202000103030003010202010102000102010302010001000303030301,
    0x1020200000202010002010200000301030100030101010001010200010201000002020001010102000302020301000102020002030103000102010301030001,
    0x3000203000103020203020001030201020202010303020003000300010000000001000002020203010103000200000100010003010201020102000300020103,
    0x1020102010203010303010302010100020103000102020002010200010101030203000301030100010100020202000200000001020001030003010201030203,
    0x1020102000202030101020002000102020300010002030102010000020003020301010002010201000303010003000000000303000002020003010101020001,
    0x20302020000000103000001000003010302000000000201000302030002000001000201030201000303000301000101020300020102020303030200000002,
)


def solve(u, masks):
    full = (1 << u) - 1
    union = 0
    for s in masks:
        union |= s
    if union != full:
        return -1
    ms = sorted({s for s in masks if s}, key=int.bit_count, reverse=True)
    keep = []
    by_elem = [[] for _ in range(u)]
    for s in ms:
        e = (s & -s).bit_length() - 1
        if any(s | k == k for k in by_elem[e]):
            continue
        keep.append(s)
        x = s
        while x:
            b = x & -x
            by_elem[b.bit_length() - 1].append(s)
            x ^= b
    ms = keep
    n = len(ms)
    if ms[0] == full:
        return 1
    maxsz = ms[0].bit_count()
    if maxsz == 1:
        return u
    conflict = [0] * u
    elems = []
    elem_idx = [[] for _ in range(u)]
    ind = [0] * u
    ind16 = [0] * u
    for i, s in enumerate(ms):
        es = []
        x = s
        while x:
            b = x & -x
            e = b.bit_length() - 1
            es.append(e)
            elem_idx[e].append(i)
            conflict[e] |= s
            ind[e] |= 1 << (8 * i)
            ind16[e] |= 1 << (16 * i)
            x ^= b
        elems.append(es)
    deg = [len(x) for x in elem_idx]
    # Dual weights by iterative scaling: wi[e] with every subset's
    # weight sum at most SCALE, so ceil(total / SCALE) bounds the answer
    # and the same weights prune the search below.
    w = [1.0 / deg[e] for e in range(u)]
    for _ in range(8):
        get = w.__getitem__
        sums = [sum(map(get, es)) for es in elems]
        mx = max(sums)
        inv = 1.0 / mx
        w = [x * inv for x in w]
        sums = [x * inv for x in sums]
        sget = sums.__getitem__
        w = [w[e] * (2.5 - 1.5 * max(map(sget, elem_idx[e]))) for e in range(u)]
    get = w.__getitem__
    sums = [sum(map(get, es)) for es in elems]
    mx = max(sums)
    scale = 1 << 14
    wi = [int(x / mx * scale) for x in w]
    root_w = sum(wi)
    root_gains = 0
    root_wg = 0
    for e in range(u):
        root_gains += ind[e]
        root_wg += wi[e] * ind16[e]

    def greedy():
        unc = full
        c = 0
        gains = root_gains
        while unc:
            b = gains.to_bytes(n, 'little')
            j = b.index(max(b))
            s = ms[j]
            g = s & unc
            unc &= ~s
            c += 1
            x = g
            while x:
                bb = x & -x
                gains -= ind[bb.bit_length() - 1]
                x ^= bb
        return c

    ub = greedy()
    if ub <= 20:
        mask_n = (1 << (8 * n)) - 1
        for noise in NOISE:
            if ub <= (root_w + scale - 1) // scale:
                break
            noise &= mask_n
            unc = full
            c = 0
            gains = root_gains
            while unc:
                score = gains * 4 + noise
                b = score.to_bytes(n, 'little')
                j = b.index(max(b))
                s = ms[j]
                g = s & unc
                if not g:
                    break
                unc &= ~s
                c += 1
                if c >= ub:
                    break
                x = g
                while x:
                    bb = x & -x
                    gains -= ind[bb.bit_length() - 1]
                    x ^= bb
            else:
                if c < ub:
                    ub = c
    avail = full
    pack = 0
    for e in sorted(range(u), key=lambda e: deg[e]):
        if avail >> e & 1:
            pack += 1
            avail &= ~conflict[e]
    lb = max(-(-u // maxsz), pack, (root_w + scale - 1) // scale)
    if lb >= ub:
        return ub
    sw = [(root_wg >> (16 * i)) & 65535 for i in range(n)]
    for e in range(u):
        elem_idx[e].sort(key=sw.__getitem__, reverse=True)
    deg_order = sorted(range(u), key=lambda e: deg[e])
    bits = [1 << e for e in range(u)]
    failed = {}

    def can(unc, r, wunc, gains, wg):
        if not unc:
            return True
        pc = unc.bit_count()
        if r >= pc:
            return True
        if r == 1:
            for e in deg_order:
                if unc & bits[e]:
                    opts = elem_idx[e]
                    break
            for i in opts:
                if ms[i] & unc == unc:
                    return True
            return False
        if wunc > r * scale:
            return False
        if pc > r * maxsz:
            return False
        if failed.get(unc, -1) >= r:
            return False
        # Top-r gains bound: the r largest gains must reach pc.
        slack = r * maxsz - pc
        b = gains.to_bytes(n, 'little')
        need = r
        deficit = 0
        v = maxsz
        while need > 0 and v >= 0:
            c = b.count(v)
            if c >= need:
                deficit += need * (maxsz - v)
                need = 0
            else:
                deficit += c * (maxsz - v)
                need -= c
            if deficit > slack:
                failed[unc] = r
                return False
            v -= 1
        # Packing bound: pairwise incompatible uncovered elements.
        avail = unc
        p = 0
        while avail:
            bb = avail & -avail
            e = bb.bit_length() - 1
            p += 1
            if p > r:
                failed[unc] = r
                return False
            avail &= ~conflict[e]
        min_gain = pc - (r - 1) * maxsz
        min_w = wunc - (r - 1) * scale
        for e in deg_order:
            if unc & bits[e]:
                opts = elem_idx[e]
                break
        seen = []
        for i in opts:
            s = ms[i]
            g = s & unc
            gc = g.bit_count()
            if gc < min_gain:
                continue
            gw = (wg >> (16 * i)) & 65535
            if gw < min_w:
                continue
            if any(g | g2 == g2 for g2 in seen):
                continue
            seen.append(g)
            ng = gains
            nwg = wg
            x = g
            while x:
                bb = x & -x
                e = bb.bit_length() - 1
                ng -= ind[e]
                nwg -= wi[e] * ind16[e]
                x ^= bb
            if r == 2:
                if gc == pc or max(ng.to_bytes(n, 'little')) == pc - gc:
                    return True
                continue
            if can(unc & ~s, r - 1, wunc - gw, ng, nwg):
                return True
        failed[unc] = r
        return False

    for k in range(lb, ub):
        if can(full, k, root_w, root_gains, root_wg):
            return k
    return ub


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = os.listdir(in_dir)[0]
    fd = os.open(os.path.join(in_dir, name), os.O_RDONLY)
    chunks = []
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(fd)
    nums = list(map(int, b''.join(chunks).split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        out.append(str(solve(u, masks)))
    data = ('\n'.join(out) + '\n').encode()
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    fd = os.open(os.path.join(out_dir, out_name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, data)
    os.close(fd)
    os._exit(0)


main()
