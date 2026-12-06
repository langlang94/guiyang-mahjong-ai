"""精确可分离 DP 单花色查表向听引擎 (支持 108 张贵阳麻将全牌型).

核心原理:
  对于单个花色 (9种牌, 每种0..4张, 共 5^9 = 1,953,125 种状态):
  枚举该花色所有合法的完整牌型 req[0..8] (满足 req[r] <= 4, 包含 k 个面子 + p 个将牌,
  k in 0..4, p in 0..1), 通过 9 轴可分离动态规划在 ~0.15s 内一次性精确计算:
    D[k, p][c0..c8] = min_{req in S(k,p)} sum_{r=0}^8 max(0, req[r] - c[r])
  将 10 个距离值 (d0..d4, p0..p4, 每个 4 bit) 打包为 uint64 存入缓存表.
  查询任意手牌的精确标准向听数仅需 3 次数组查表 + 极小卷积 (~2 微秒).
"""

from __future__ import annotations

import array
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tiles import NUM_TILE_TYPES

# 5的幂次, 用于将单花色 9 维计数映射为 0..1,953,124 的整数索引
_POW5 = (1, 5, 25, 125, 625, 3125, 15625, 78125, 390625)
_TABLE_SIZE = 5 ** 9  # 1,953,125
_INF = 15  # 4-bit 最大值 (任意有效距离 <= 14)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_CACHE_PATH = _DATA_DIR / "suit_table_v1.npy"

_SUIT_TABLE: Optional[np.ndarray] = None
_SUIT_TABLE_FAST: Optional[array.array] = None


def _enumerate_completed_suit_patterns() -> List[List[Tuple[int, ...]]]:
    """枚举单花色下所有合法完整目标计数向量 req (len=9, max(req)<=4).

    返回 10 个列表: index = k (无将, k=0..4) 或 5 + k (有将, k=0..4).
    """
    # 16种基础面子: 9个刻子 + 7个顺子
    melds: List[Tuple[int, int, int]] = []
    for r in range(9):
        melds.append((r, r, r))
    for r in range(7):
        melds.append((r, r + 1, r + 2))

    patterns: List[set] = [set() for _ in range(10)]
    cur = [0] * 9

    def dfs_melds(start_idx: int, k: int) -> None:
        patterns[k].add(tuple(cur))
        # 枚举加入一个将牌
        for r in range(9):
            if cur[r] <= 2:
                cur[r] += 2
                patterns[5 + k].add(tuple(cur))
                cur[r] -= 2
        if k == 4:
            return
        for idx in range(start_idx, len(melds)):
            a, b, c = melds[idx]
            cur[a] += 1
            cur[b] += 1
            cur[c] += 1
            if cur[a] <= 4 and cur[b] <= 4 and cur[c] <= 4:
                dfs_melds(idx, k + 1)
            cur[a] -= 1
            cur[b] -= 1
            cur[c] -= 1

    dfs_melds(0, 0)
    return [list(s) for s in patterns]


def _build_suit_table() -> np.ndarray:
    """用 9 轴可分离 DP 在 ~0.15s 内精确生成 1,953,125 项 uint64 单花色距离表."""
    patterns = _enumerate_completed_suit_patterns()
    packed = np.zeros(_TABLE_SIZE, dtype=np.uint64)

    for slot in range(10):
        grid = np.full((5,) * 9, _INF, dtype=np.uint8)
        pts = patterns[slot]
        if pts:
            arr = np.array(pts, dtype=np.intp)
            grid[tuple(arr.T)] = 0

        # 9 轴可分离 DP:
        # 方向 1 (v = 3 -> 0): 少持有一张所需牌, 距离 +1
        # 方向 2 (v = 1 -> 4): 多持有一张多余牌, 距离 +0 (可免费打出)
        for axis in range(9):
            # 将当前轴移到第 0 维, 向量化切片极快
            g = np.moveaxis(grid, axis, 0)
            for v in (3, 2, 1, 0):
                np.minimum(g[v], np.minimum(g[v + 1] + 1, _INF), out=g[v])
            for v in (1, 2, 3, 4):
                np.minimum(g[v], g[v - 1], out=g[v])

        flat = grid.reshape(_TABLE_SIZE).astype(np.uint64)
        packed |= flat << np.uint64(slot * 4)

    return packed


def get_suit_table() -> np.ndarray:
    """加载或自动构建精确单花色查表."""
    global _SUIT_TABLE, _SUIT_TABLE_FAST
    if _SUIT_TABLE is not None:
        return _SUIT_TABLE

    if _CACHE_PATH.exists():
        try:
            tbl = np.load(_CACHE_PATH)
            if tbl.shape == (_TABLE_SIZE,) and tbl.dtype == np.uint64:
                _SUIT_TABLE = tbl
                arr = array.array("Q")
                arr.frombytes(tbl.tobytes())
                _SUIT_TABLE_FAST = arr
                return _SUIT_TABLE
        except Exception:
            pass

    tbl = _build_suit_table()
    try:
        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = _DATA_DIR / f"suit_table_v1.{os.getpid()}.tmp.npy"
        np.save(tmp_path, tbl)
        os.replace(tmp_path, _CACHE_PATH)
    except Exception:
        pass

    _SUIT_TABLE = tbl
    arr = array.array("Q")
    arr.frombytes(tbl.tobytes())
    _SUIT_TABLE_FAST = arr
    return _SUIT_TABLE


def get_suit_table_fast() -> array.array:
    """返回 CPython 原生 uint64 array, 规避 NumPy 标量装箱开销 (~5x 提速)."""
    if _SUIT_TABLE_FAST is None:
        get_suit_table()
    assert _SUIT_TABLE_FAST is not None
    return _SUIT_TABLE_FAST


def _suit_index(counts: Sequence[int], offset: int) -> int:
    return (
        counts[offset]
        + 5 * counts[offset + 1]
        + 25 * counts[offset + 2]
        + 125 * counts[offset + 3]
        + 625 * counts[offset + 4]
        + 3125 * counts[offset + 5]
        + 15625 * counts[offset + 6]
        + 78125 * counts[offset + 7]
        + 390625 * counts[offset + 8]
    )


def _merge_two_suits(va: int, vb: int, m: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """将两门花色的打包距离合并为 (d_ab[0..m], p_ab[0..m]), 零列表分配."""
    a0 = va & 0xF
    b0 = vb & 0xF
    A0 = (va >> 20) & 0xF
    B0 = (vb >> 20) & 0xF
    ab0 = a0 + b0
    AB0 = A0 + b0
    t = a0 + B0
    if t < AB0:
        AB0 = t
    if m == 0:
        return (ab0,), (AB0,)

    a1 = (va >> 4) & 0xF
    b1 = (vb >> 4) & 0xF
    A1 = (va >> 24) & 0xF
    B1 = (vb >> 24) & 0xF
    ab1 = min(a0 + b1, a1 + b0)
    AB1 = min(A0 + b1, A1 + b0, a0 + B1, a1 + B0)
    if m == 1:
        return (ab0, ab1), (AB0, AB1)

    a2 = (va >> 8) & 0xF
    b2 = (vb >> 8) & 0xF
    A2 = (va >> 28) & 0xF
    B2 = (vb >> 28) & 0xF
    ab2 = min(a0 + b2, a1 + b1, a2 + b0)
    AB2 = min(A0 + b2, A1 + b1, A2 + b0, a0 + B2, a1 + B1, a2 + B0)
    if m == 2:
        return (ab0, ab1, ab2), (AB0, AB1, AB2)

    a3 = (va >> 12) & 0xF
    b3 = (vb >> 12) & 0xF
    A3 = (va >> 32) & 0xF
    B3 = (vb >> 32) & 0xF
    ab3 = min(a0 + b3, a1 + b2, a2 + b1, a3 + b0)
    AB3 = min(A0 + b3, A1 + b2, A2 + b1, A3 + b0, a0 + B3, a1 + B2, a2 + B1, a3 + B0)
    if m == 3:
        return (ab0, ab1, ab2, ab3), (AB0, AB1, AB2, AB3)

    a4 = (va >> 16) & 0xF
    b4 = (vb >> 16) & 0xF
    A4 = (va >> 36) & 0xF
    B4 = (vb >> 36) & 0xF
    ab4 = min(a0 + b4, a1 + b3, a2 + b2, a3 + b1, a4 + b0)
    AB4 = min(A0 + b4, A1 + b3, A2 + b2, A3 + b1, A4 + b0, a0 + B4, a1 + B3, a2 + B2, a3 + B1, a4 + B0)
    return (ab0, ab1, ab2, ab3, ab4), (AB0, AB1, AB2, AB3, AB4)


def _dot_merged_with_suit(d_ab: Tuple[int, ...], p_ab: Tuple[int, ...], vc: int, m: int) -> int:
    """将已合并的两门距离 (d_ab, p_ab) 与第三门 vc 求最小补牌数 T."""
    if m == 4:
        return min(
            d_ab[4] + ((vc >> 20) & 0xF),
            d_ab[3] + ((vc >> 24) & 0xF),
            d_ab[2] + ((vc >> 28) & 0xF),
            d_ab[1] + ((vc >> 32) & 0xF),
            d_ab[0] + ((vc >> 36) & 0xF),
            p_ab[4] + (vc & 0xF),
            p_ab[3] + ((vc >> 4) & 0xF),
            p_ab[2] + ((vc >> 8) & 0xF),
            p_ab[1] + ((vc >> 12) & 0xF),
            p_ab[0] + ((vc >> 16) & 0xF),
        )
    if m == 3:
        return min(
            d_ab[3] + ((vc >> 20) & 0xF),
            d_ab[2] + ((vc >> 24) & 0xF),
            d_ab[1] + ((vc >> 28) & 0xF),
            d_ab[0] + ((vc >> 32) & 0xF),
            p_ab[3] + (vc & 0xF),
            p_ab[2] + ((vc >> 4) & 0xF),
            p_ab[1] + ((vc >> 8) & 0xF),
            p_ab[0] + ((vc >> 12) & 0xF),
        )
    if m == 2:
        return min(
            d_ab[2] + ((vc >> 20) & 0xF),
            d_ab[1] + ((vc >> 24) & 0xF),
            d_ab[0] + ((vc >> 28) & 0xF),
            p_ab[2] + (vc & 0xF),
            p_ab[1] + ((vc >> 4) & 0xF),
            p_ab[0] + ((vc >> 8) & 0xF),
        )
    if m == 1:
        return min(
            d_ab[1] + ((vc >> 20) & 0xF),
            d_ab[0] + ((vc >> 24) & 0xF),
            p_ab[1] + (vc & 0xF),
            p_ab[0] + ((vc >> 4) & 0xF),
        )
    return min(d_ab[0] + ((vc >> 20) & 0xF), p_ab[0] + (vc & 0xF))


def _convolve_3_suits(v0: int, v1: int, v2: int, need_melds: int) -> int:
    """将 3 个花色的打包距离向量做 min-plus 卷积, 返回所需最少补牌数 T (向听 = T - 1)."""
    d01, p01 = _merge_two_suits(v0, v1, need_melds)
    return _dot_merged_with_suit(d01, p01, v2, need_melds)


def shanten_standard(counts: Sequence[int], num_open_melds: int = 0) -> int:
    """标准 4面子+1将 牌型的精确向听数 (-1 表示已和牌, 0 表示听牌)."""
    tbl = _SUIT_TABLE_FAST or get_suit_table_fast()
    need_melds = 4 - num_open_melds
    v0 = tbl[_suit_index(counts, 0)]
    v1 = tbl[_suit_index(counts, 9)]
    v2 = tbl[_suit_index(counts, 18)]
    return _convolve_3_suits(v0, v1, v2, need_melds) - 1


def shanten_qidui(counts: Sequence[int], num_open_melds: int = 0) -> int:
    """贵阳麻将七对/龙七对精确向听数 (4张相同算2对!). 有副露时不可七对返回 99."""
    if num_open_melds > 0:
        return 99
    pairs = 0
    for c in counts:
        pairs += c >> 1
    return 6 - pairs


def shanten_daduizi(
    counts: Sequence[int],
    num_open_melds: int = 0,
    open_used: Optional[Sequence[int]] = None,
) -> int:
    """大对子 (对对胡) 精确向听数. 贵阳麻将无吃, 所有副露均为刻/杠, 随时可转大对子."""
    need_trips = 4 - num_open_melds
    # 筛选可用牌种 (已被自己碰/杠的牌不能再作刻子或将牌)
    avail = []
    if open_used is None:
        for c in counts:
            if c > 0:
                avail.append(c)
    else:
        for t in range(NUM_TILE_TYPES):
            if open_used[t] == 0:
                c = counts[t]
                if c > 0:
                    avail.append(c)
    avail.sort(reverse=True)
    # 若非零牌种不足 need_trips + 1, 补 0
    need_slots = need_trips + 1
    if len(avail) < need_slots:
        avail.extend([0] * (need_slots - len(avail)))

    needed = 0
    for i in range(need_trips):
        c = avail[i]
        if c < 3:
            needed += 3 - c
    pair_c = avail[need_trips]
    if pair_c < 2:
        needed += 2 - pair_c
    return needed - 1


def shanten_qingyise(
    counts: Sequence[int],
    suit: int,
    num_open_melds: int = 0,
    open_suits_mask: int = 0,
) -> int:
    """指定花色清一色的精确向听数 (取该花色标准清一色与清七对的最小值)."""
    # 如果已有其他花色的副露, 不可能清一色
    if open_suits_mask and (open_suits_mask & ~(1 << suit)):
        return 99

    tbl = _SUIT_TABLE_FAST or get_suit_table_fast()
    need_melds = 4 - num_open_melds
    v = tbl[_suit_index(counts, suit * 9)]
    std_need = (v >> (20 + 4 * need_melds)) & 0xF
    best = std_need - 1

    if num_open_melds == 0:
        # 清七对 / 清龙背
        pairs = 0
        offset = suit * 9
        for r in range(9):
            pairs += counts[offset + r] >> 1
        qd = 6 - pairs
        if qd < best:
            best = qd
    return best


def shanten(
    counts: Sequence[int],
    num_open_melds: int = 0,
    open_used: Optional[Sequence[int]] = None,
) -> int:
    """贵阳麻将综合精确向听数: min(标准牌型, 七对/龙七对)."""
    s_std = shanten_standard(counts, num_open_melds)
    if num_open_melds == 0:
        s_qd = shanten_qidui(counts, 0)
        if s_qd < s_std:
            return s_qd
    return s_std


def is_standard_hu(counts_14: Sequence[int], num_open_melds: int = 0) -> bool:
    """精确判定 14-3*M 张闭合手牌是否构成标准 4面子+1将 和牌."""
    return shanten_standard(counts_14, num_open_melds) == -1


def is_qidui_hu(counts_14: Sequence[int], num_open_melds: int = 0) -> bool:
    """精确判定是否构成七对/龙七对和牌."""
    return num_open_melds == 0 and shanten_qidui(counts_14, 0) == -1


def is_daduizi_hu(counts_14: Sequence[int], num_open_melds: int = 0) -> bool:
    """精确判定是否构成大对子 (4刻/杠 + 1将)."""
    if sum(counts_14) != 14 - 3 * num_open_melds:
        return False
    pairs = 0
    for c in counts_14:
        if c == 0:
            continue
        if c == 2:
            pairs += 1
        elif c == 3:
            continue
        else:
            return False
    return pairs == 1


def is_hu(counts_14: Sequence[int], num_open_melds: int = 0) -> bool:
    """精确判定是否合法和牌 (标准牌型 或 七对/龙七对)."""
    if is_standard_hu(counts_14, num_open_melds):
        return True
    if num_open_melds == 0 and is_qidui_hu(counts_14, 0):
        return True
    return False


def waiting_tiles(
    counts_13: Sequence[int],
    num_open_melds: int = 0,
    open_used: Optional[Sequence[int]] = None,
) -> List[int]:
    """返回 13-3*M 张闭合手牌的全部合法听牌集合 (自动剔除超过4张的虚听), 采用两花色预合并加速."""
    tbl = _SUIT_TABLE_FAST or get_suit_table_fast()
    m = 4 - num_open_melds
    idx0 = _suit_index(counts_13, 0)
    idx1 = _suit_index(counts_13, 9)
    idx2 = _suit_index(counts_13, 18)
    v0 = tbl[idx0]
    v1 = tbl[idx1]
    v2 = tbl[idx2]

    d01, p01 = _merge_two_suits(v0, v1, m)
    s_std = _dot_merged_with_suit(d01, p01, v2, m) - 1

    if num_open_melds == 0:
        pairs = 0
        for c in counts_13:
            pairs += c >> 1
        s_qd = 6 - pairs
    else:
        s_qd = 99

    if s_std > 0 and s_qd > 0:
        return []

    waits: List[int] = []
    # 只在标准听牌时才需要预合并 (1,2) 和 (0,2)
    need_std = (s_std <= 0)
    if need_std:
        d12, p12 = _merge_two_suits(v1, v2, m)
        d02, p02 = _merge_two_suits(v0, v2, m)
        suit_ctx = ((idx0, d12, p12), (idx1, d02, p02), (idx2, d01, p01))
    else:
        suit_ctx = None

    for s in range(3):
        base = s * 9
        if need_std:
            s_idx, d_ab, p_ab = suit_ctx[s]
        for r in range(9):
            t = base + r
            c = counts_13[t]
            used = c + (open_used[t] if open_used is not None else 0)
            if used >= 4:
                continue
            if s_qd == 0 and (c & 1):
                waits.append(t)
                continue
            if need_std:
                nv = tbl[s_idx + _POW5[r]]
                if _dot_merged_with_suit(d_ab, p_ab, nv, m) == 0:
                    waits.append(t)
    return waits


def is_tenpai(
    counts_13: Sequence[int],
    num_open_melds: int = 0,
    open_used: Optional[Sequence[int]] = None,
) -> bool:
    """精确判定 13-3*M 张手牌是否真正听牌 (至少有一张物理上未达4张上限的听牌)."""
    return len(waiting_tiles(counts_13, num_open_melds, open_used)) > 0


def effective_tiles(
    counts_13: Sequence[int],
    num_open_melds: int = 0,
    remaining: Optional[Sequence[int]] = None,
    open_used: Optional[Sequence[int]] = None,
) -> Tuple[int, List[int], int]:
    """计算 13-3*M 手牌的精确向听数、进张列表及剩余有效枚数 (Ukeire, 两花色预合并极速版).

    返回: (cur_shanten, improving_tiles, live_count)
    """
    tbl = _SUIT_TABLE_FAST or get_suit_table_fast()
    m = 4 - num_open_melds
    idx0 = _suit_index(counts_13, 0)
    idx1 = _suit_index(counts_13, 9)
    idx2 = _suit_index(counts_13, 18)
    v0 = tbl[idx0]
    v1 = tbl[idx1]
    v2 = tbl[idx2]

    d01, p01 = _merge_two_suits(v0, v1, m)
    s_std = _dot_merged_with_suit(d01, p01, v2, m) - 1

    if num_open_melds == 0:
        pairs = 0
        for c in counts_13:
            pairs += c >> 1
        s_qd = 6 - pairs
    else:
        s_qd = 99

    cur_s = s_qd if s_qd < s_std else s_std
    target_t = cur_s  # 需要满足 ns_std < cur_s <=> dot - 1 < cur_s <=> dot <= cur_s
    can_std_improve = (s_std <= cur_s + 1)
    can_qd_improve = (num_open_melds == 0 and s_qd == cur_s)

    if can_std_improve:
        d12, p12 = _merge_two_suits(v1, v2, m)
        d02, p02 = _merge_two_suits(v0, v2, m)
        suit_ctx = ((idx0, d12, p12), (idx1, d02, p02), (idx2, d01, p01))
    else:
        suit_ctx = None

    improving: List[int] = []
    live_count = 0

    for s in range(3):
        base = s * 9
        if can_std_improve:
            s_idx, d_ab, p_ab = suit_ctx[s]
        for r in range(9):
            t = base + r
            c = counts_13[t]
            used_self = c + (open_used[t] if open_used is not None else 0)
            if used_self >= 4:
                continue
            rem = remaining[t] if remaining is not None else (4 - used_self)
            if rem <= 0:
                continue
            if can_qd_improve and (c & 1):
                improving.append(t)
                live_count += rem
                continue
            if can_std_improve:
                nv = tbl[s_idx + _POW5[r]]
                if _dot_merged_with_suit(d_ab, p_ab, nv, m) <= target_t:
                    improving.append(t)
                    live_count += rem

    return cur_s, improving, live_count


def fast_live_ukeire(
    counts_13: Sequence[int],
    num_open_melds: int,
    remaining: Sequence[int],
    open_used: Sequence[int],
) -> Tuple[int, int]:
    """专为 PIMC 推演内层打造的零列表极速向听 + 有效进张枚数查询."""
    tbl = _SUIT_TABLE_FAST or get_suit_table_fast()
    m = 4 - num_open_melds
    idx0 = _suit_index(counts_13, 0)
    idx1 = _suit_index(counts_13, 9)
    idx2 = _suit_index(counts_13, 18)
    v0 = tbl[idx0]
    v1 = tbl[idx1]
    v2 = tbl[idx2]

    d01, p01 = _merge_two_suits(v0, v1, m)
    s_std = _dot_merged_with_suit(d01, p01, v2, m) - 1

    if num_open_melds == 0:
        pairs = 0
        for c in counts_13:
            pairs += c >> 1
        s_qd = 6 - pairs
    else:
        s_qd = 99

    cur_s = s_qd if s_qd < s_std else s_std
    can_std_improve = (s_std <= cur_s + 1)
    can_qd_improve = (num_open_melds == 0 and s_qd == cur_s)

    if can_std_improve:
        d12, p12 = _merge_two_suits(v1, v2, m)
        d02, p02 = _merge_two_suits(v0, v2, m)
        suit_ctx = ((idx0, d12, p12), (idx1, d02, p02), (idx2, d01, p01))
    else:
        suit_ctx = None

    live_count = 0
    for s in range(3):
        base = s * 9
        if can_std_improve:
            s_idx, d_ab, p_ab = suit_ctx[s]
        for r in range(9):
            t = base + r
            rem = remaining[t]
            if rem <= 0:
                continue
            c = counts_13[t]
            if c + open_used[t] >= 4:
                continue
            if can_qd_improve and (c & 1):
                live_count += rem
                continue
            if can_std_improve:
                # 邻域剪枝 (1向听以上孤立无邻牌不可能降标准向听)
                if cur_s >= 1 and c == 0:
                    if (
                        (r == 0 or counts_13[t - 1] == 0)
                        and (r == 8 or counts_13[t + 1] == 0)
                        and (r <= 1 or counts_13[t - 2] == 0)
                        and (r >= 7 or counts_13[t + 2] == 0)
                    ):
                        continue
                nv = tbl[s_idx + _POW5[r]]
                if _dot_merged_with_suit(d_ab, p_ab, nv, m) <= cur_s:
                    live_count += rem

    return cur_s, live_count


def best_discards_by_ukeire(
    counts_14: Sequence[int],
    num_open_melds: int = 0,
    remaining: Optional[Sequence[int]] = None,
    open_used: Optional[Sequence[int]] = None,
) -> List[Tuple[int, int, int, List[int]]]:
    """对 14-3*M 手牌评估每种出牌的 (tile, shanten_after, live_ukeire, improving_tiles)."""
    work = list(counts_14)
    results: List[Tuple[int, int, int, List[int]]] = []
    for t in range(NUM_TILE_TYPES):
        if work[t] == 0:
            continue
        work[t] -= 1
        s, imp, live = effective_tiles(work, num_open_melds, remaining, open_used)
        work[t] += 1
        results.append((t, s, live, imp))
    results.sort(key=lambda x: (x[1], -x[2]))
    return results
