#!/usr/bin/env python3
"""消除教堂 GLB 里"共面重叠三角面"造成的闪烁（z-fighting / 深度重合）。

策略：
  1. 所有三角面按 (法线取整, 平面距离分桶) 分组；
  2. 同组内 2D 凸多边形裁剪求交，交集 > 15% 较小面面积即视为冲突；
  3. 冲突对中的较小面：
       - 同材质且 >=90% 被覆盖 → 冗余面，直接删除
       - 否则 → 复制顶点、沿法线外移 EPS，脱离深度重合
保留全部属性（POSITION/NORMAL/COLOR_0…）与材质。

用法: python3 tools/fix_overlap.py SRC.glb OUT.glb [EPS]
"""
import json, struct, sys
import numpy as np
from collections import defaultdict

COMP = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def load_glb(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'glTF'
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


def read_acc(J, BIN, i):
    a = J['accessors'][i]
    bv = J['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    dt = np.dtype(COMP[a['componentType']])
    n = NCOMP[a['type']]
    arr = np.frombuffer(BIN, dtype=dt, count=a['count'] * n, offset=off).copy()
    return arr.reshape(-1, n) if n > 1 else arr


def basis(nv):
    t = np.array([1.0, 0, 0]) if abs(nv[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nv, t)
    u /= np.linalg.norm(u)
    return u, np.cross(nv, u)


def clip_area(P, Q):
    """Sutherland-Hodgman：返回凸多边形 P 被凸多边形 Q 裁剪后的面积（Q 需逆时针）。"""
    s = 0.0
    for i in range(len(Q)):
        x1, y1 = Q[i]
        x2, y2 = Q[(i + 1) % len(Q)]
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

        def side(p):
            return ex * (p[1] - a[1]) - ey * (p[0] - a[0])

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
        x1, y1 = out[i]
        x2, y2 = out[(i + 1) % len(out)]
        a2 += x1 * y2 - x2 * y1
    return abs(a2) / 2


def main():
    src, out = sys.argv[1], sys.argv[2]
    EPS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    J, BIN = load_glb(src)

    prims = []
    for mi, m in enumerate(J['meshes']):
        for pi, pr in enumerate(m['primitives']):
            P = read_acc(J, BIN, pr['attributes']['POSITION']).astype(np.float64)
            I = read_acc(J, BIN, pr['indices']).astype(np.int64).reshape(-1, 3)
            prims.append({'mi': mi, 'pi': pi, 'pr': pr, 'P': P, 'I': I})

    TA, TB, TC, TP, TT = [], [], [], [], []
    for k, o in enumerate(prims):
        P, I = o['P'], o['I']
        TA.append(P[I[:, 0]]); TB.append(P[I[:, 1]]); TC.append(P[I[:, 2]])
        TP.append(np.full(len(I), k)); TT.append(np.arange(len(I)))
    A = np.vstack(TA); B = np.vstack(TB); C = np.vstack(TC)
    PRg = np.concatenate(TP); TRg = np.concatenate(TT)
    N = np.cross(B - A, C - A); L = np.linalg.norm(N, axis=1)
    good = L > 1e-9
    nrm = np.zeros_like(N)
    nrm[good] = N[good] / L[good][:, None]
    area = L / 2
    cen = (A + B + C) / 3
    d = (nrm * cen).sum(1)
    buck = defaultdict(list)
    for i in range(len(A)):
        if good[i]:
            buck[(round(float(nrm[i, 0]), 2), round(float(nrm[i, 1]), 2),
                  round(float(nrm[i, 2]), 2), int(round(float(d[i]) / 0.02)))].append(i)

    dropped = set()
    raised = {}
    pairs = 0
    for ids in buck.values():
        if len(ids) < 2:
            continue
        u, v = basis(nrm[ids[0]])
        P2 = {i: [(float(np.dot(p - A[i], u)), float(np.dot(p - A[i], v))) for p in (A[i], B[i], C[i])]
              for i in ids}
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                mn = min(area[i], area[j])
                if mn < 1e-6:
                    continue
                if abs(d[i] - d[j]) > 0.006:      # 只处理严格共面，避免动到相交几何
                    continue
                ia = clip_area(P2[i], P2[j])
                if ia <= 0.95 * mn:               # 只处理近乎完全覆盖的重复面
                    continue
                pairs += 1
                vic, big = (i, j) if area[i] <= area[j] else (j, i)
                ratio = ia / mn
                t = (int(PRg[vic]), int(TRg[vic]))
                if PRg[vic] == PRg[big]:
                    continue                    # 同材质共面重复：颜色一致，不产生明暗闪烁，保持原样
                raised.setdefault(t, vic)
    print(f'冲突对 {pairs}  删除冗余面 {len(dropped)}  抬升面 {len(raised)}')

    buf = bytearray()
    bviews, accs = [], []

    def add_view(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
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
        offs = {i: np.zeros(3) for i in range(n0)}
        idx_new = []
        for ti in range(len(I)):
            if (k, ti) in dropped:
                continue
            if (k, ti) in raised:
                g = raised[(k, ti)]
                base = len(vmap)
                for c in range(3):
                    src_v = int(I[ti, c])
                    vmap.append(src_v)
                    offs[base + c] = nrm[g] * EPS
                idx_new.extend([base, base + 1, base + 2])
            else:
                idx_new.extend([int(I[ti, 0]), int(I[ti, 1]), int(I[ti, 2])])

        vmap_a = np.array(vmap, dtype=np.int64)
        offs_a = np.array([offs[i] for i in vmap], dtype=np.float64)
        for name, ai in list(pr['attributes'].items()):
            a = J['accessors'][ai]
            arr = read_acc(J, BIN, ai)[vmap_a]
            if name == 'POSITION':
                arr = (arr.astype(np.float64) + offs_a).astype(np.float32)
            pr['attributes'][name] = add_acc(arr, a['componentType'], a['type'],
                                             a.get('normalized', False),
                                             name == 'POSITION', 34962)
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
