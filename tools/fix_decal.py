#!/usr/bin/env python3
"""把"同一平面上、互为重复"的贴片抬到墙面前面，消除 z-fighting 闪烁（只动跨材质、且几乎完全被覆盖的面）。"""
import json, struct, sys
import numpy as np
from collections import defaultdict


def load_glb(path):
    d = open(path, 'rb').read()
    p, J, BIN = 12, None, None
    while p < len(d):
        ln, ty = struct.unpack('<II', d[p:p + 8])
        chunk = d[p + 8:p + 8 + ln]
        if ty == 0x4E4F534A:
            J = json.loads(chunk)
        elif ty == 0x004E4942:
            BIN = chunk
        p += 8 + ln
    return J, BIN


COMP = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def read_acc(J, BIN, i):
    a = J['accessors'][i]
    bv = J['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    n = NC[a['type']]
    arr = np.frombuffer(BIN, dtype=np.dtype(COMP[a['componentType']]), count=a['count'] * n, offset=off).copy()
    return arr.reshape(-1, n) if n > 1 else arr


def basis(nv):
    t = np.array([1.0, 0, 0]) if abs(nv[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nv, t); u /= np.linalg.norm(u)
    return u, np.cross(nv, u)


def clip_area(P, Q):
    s = 0.0
    for i in range(len(Q)):
        x1, y1 = Q[i]; x2, y2 = Q[(i + 1) % len(Q)]
        s += x1 * y2 - x2 * y1
    if s < 0:
        Q = list(reversed(Q))
    out = list(P)
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        if not out:
            return 0.0
        inp, out = out, []
        ex, ey = b[0] - a[0], b[1] - a[1]
        side = lambda p: ex * (p[1] - a[1]) - ey * (p[0] - a[0])
        S, sS = inp[-1], side(inp[-1])
        for E in inp:
            sE = side(E)
            if sE >= 0:
                if sS < 0:
                    t = sS / (sS - sE) if sS != sE else 0.0
                    out.append((S[0] + t * (E[0] - S[0]), S[1] + t * (E[1] - S[1])))
                out.append(E)
            elif sS >= 0:
                t = sS / (sS - sE) if sS != sE else 0.0
                out.append((S[0] + t * (E[0] - S[0]), S[1] + t * (E[1] - S[1])))
            S, sS = E, sE
    if len(out) < 3:
        return 0.0
    a2 = 0.0
    for i in range(len(out)):
        x1, y1 = out[i]; x2, y2 = out[(i + 1) % len(out)]
        a2 += x1 * y2 - x2 * y1
    return abs(a2) / 2


def main():
    src, out = sys.argv[1], sys.argv[2]
    EPS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    J, BIN = load_glb(src)
    prims = []
    for m in J['meshes']:
        for pr in m['primitives']:
            P = read_acc(J, BIN, pr['attributes']['POSITION']).astype(np.float64)
            I = read_acc(J, BIN, pr['indices']).astype(np.int64).reshape(-1, 3)
            prims.append({'P': P, 'I': I, 'pr': pr})

    A = np.vstack([o['P'][o['I'][:, 0]] for o in prims])
    B = np.vstack([o['P'][o['I'][:, 1]] for o in prims])
    C = np.vstack([o['P'][o['I'][:, 2]] for o in prims])
    PK = np.concatenate([np.full(len(o['I']), k) for k, o in enumerate(prims)])
    TK = np.concatenate([np.arange(len(o['I'])) for o in prims])
    N = np.cross(B - A, C - A); L = np.linalg.norm(N, axis=1)
    good = L > 1e-7
    nrm = np.zeros_like(N); nrm[good] = N[good] / L[good][:, None]
    ar = L / 2
    cen = (A + B + C) / 3
    dd = (nrm * cen).sum(1)

    # 法线量化 0.08、平面距离量化 0.02 分组
    buck = defaultdict(list)
    for i in range(len(A)):
        if not good[i]:
            continue
        k = (round(float(nrm[i, 0]) / 0.08), round(float(nrm[i, 1]) / 0.08),
             round(float(nrm[i, 2]) / 0.08), int(round(float(dd[i]) / 0.02)))
        buck[k].append(i)

    raised = {}
    stat = []
    for ids in buck.values():
        if len(ids) < 2:
            continue
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                if PK[i] == PK[j]:
                    continue                     # 同材质不动
                if abs(dd[i] - dd[j]) > 0.01:
                    continue
                if float(np.dot(nrm[i], nrm[j])) < 0.995:
                    continue
                mn = min(ar[i], ar[j])
                if mn < 1e-5:
                    continue
                u, v = basis(nrm[i])
                Pi = [(float(np.dot(p - A[i], u)), float(np.dot(p - A[i], v))) for p in (A[i], B[i], C[i])]
                Pj = [(float(np.dot(p - A[j], u)), float(np.dot(p - A[j], v))) for p in (A[j], B[j], C[j])]
                ia = clip_area(Pi, Pj) if ar[i] <= ar[j] else clip_area(Pj, Pi)
                if ia < 0.9 * mn:
                    continue
                vic = i if ar[i] <= ar[j] else j
                t = (int(PK[vic]), int(TK[vic]))
                if t not in raised:
                    raised[t] = vic
                    stat.append(float(cen[vic][1]))

    stat = np.array(stat) if stat else np.zeros(1)
    import collections
    print('抬升面', len(raised), 'y 分布', sorted(collections.Counter((stat // 5 * 5).astype(int)).items())[:10])

    buf = bytearray(); bviews = []; accs = []

    def add_view(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf); buf.extend(data)
        bv = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
        if target:
            bv['target'] = target
        bviews.append(bv)
        return len(bviews) - 1

    def add_acc(arr, ctype, atype, normalized=False, minmax=False, target=None):
        arr = np.ascontiguousarray(arr)
        vi = add_view(arr.tobytes(), target)
        a = {'bufferView': vi, 'componentType': ctype, 'count': int(arr.shape[0]), 'type': atype}
        if normalized:
            a['normalized'] = True
        if minmax:
            a['min'] = np.asarray(arr.min(0)).tolist()
            a['max'] = np.asarray(arr.max(0)).tolist()
        accs.append(a)
        return len(accs) - 1

    for k, o in enumerate(prims):
        pr, P, I = o['pr'], o['P'], o['I']
        n0 = len(P)
        vmap = list(range(n0))
        offs = np.zeros((n0, 3))
        extra_off = []
        extra_src = []
        idx_new = []
        for ti in range(len(I)):
            if (k, ti) in raised:
                g = raised[(k, ti)]
                base = len(vmap)
                for c in range(3):
                    vmap.append(int(I[ti, c]))
                    extra_off.append(nrm[g] * EPS)
                    extra_src.append(int(I[ti, c]))
                idx_new.extend([base, base + 1, base + 2])
            else:
                idx_new.extend([int(I[ti, 0]), int(I[ti, 1]), int(I[ti, 2])])
        vmap_a = np.array(vmap, dtype=np.int64)
        offs_a = np.vstack([offs, np.array(extra_off).reshape(-1, 3)]) if extra_off else offs
        for name, ai in list(pr['attributes'].items()):
            a = J['accessors'][ai]
            arr = read_acc(J, BIN, ai)[vmap_a]
            if name == 'POSITION':
                arr = (arr.astype(np.float64) + offs_a).astype(np.float32)
            pr['attributes'][name] = add_acc(arr, a['componentType'], a['type'],
                                             a.get('normalized', False), name == 'POSITION', 34962)
        pr['indices'] = add_acc(np.array(idx_new, dtype=np.uint32).reshape(-1), 5125, 'SCALAR',
                                False, False, 34963)

    J['buffers'] = [{'byteLength': len(buf)}]
    J['bufferViews'] = bviews
    J['accessors'] = accs
    header = json.dumps(J, separators=(',', ':')).encode()
    while len(header) % 4:
        header += b' '
    body = bytes(buf)
    while len(body) % 4:
        body += b'\0'
    blob = bytearray()
    blob += struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(header) + 8 + len(body))
    blob += struct.pack('<II', len(header), 0x4E4F534A) + header
    blob += struct.pack('<II', len(body), 0x004E4942) + body
    open(out, 'wb').write(blob)
    print('写出', out, round(len(blob) / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
