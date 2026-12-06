"""贵阳捉鸡麻将 108张牌核心编码与工具函数.

牌索引定义 (0..26, 共27种牌, 每种4张, 共108张):
  0..8   : 1筒..9筒 (DOTS / 筒子)   其中 7 = 8筒 (乌骨鸡)
  9..17  : 1条..9条 (BAMBOO / 条子) 其中 9 = 1条 (幺鸡/固定鸡)
  18..26 : 1万..9万 (CHAR / 万子)
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

NUM_TILE_TYPES = 27
COPIES_PER_TILE = 4
TOTAL_TILES = NUM_TILE_TYPES * COPIES_PER_TILE  # 108

SUIT_DOTS = 0    # 筒
SUIT_BAMBOO = 1  # 条
SUIT_CHAR = 2    # 万

SUIT_NAMES_CN = ("筒", "条", "万")
SUIT_CODES = ("p", "s", "m")
RANK_NAMES_CN = ("一", "二", "三", "四", "五", "六", "七", "八", "九")

# 关键贵阳麻将特殊牌索引
TILE_YAOJI = 9       # 1条 (幺鸡 - 固定鸡)
TILE_NINE_BAMBOO = 17  # 9条 (翻出9条 -> 幺鸡升级为金鸡)
TILE_WUGU = 7        # 8筒 (乌骨鸡)
TILE_SEVEN_DOTS = 6  # 7筒 (翻出7筒 -> 乌骨鸡升级为金乌骨鸡)

TILE_NAMES_CN: Tuple[str, ...] = tuple(
    f"{RANK_NAMES_CN[r]}{SUIT_NAMES_CN[s]}"
    for s in range(3)
    for r in range(9)
)

TILE_CODES: Tuple[str, ...] = tuple(
    f"{r + 1}{SUIT_CODES[s]}"
    for s in range(3)
    for r in range(9)
)

_CODE_TO_TILE = {code: idx for idx, code in enumerate(TILE_CODES)}
_CN_TO_TILE = {name: idx for idx, name in enumerate(TILE_NAMES_CN)}
# 允许数字简称如 "1条", "8筒", "5万"
for _s in range(3):
    for _r in range(9):
        _idx = _s * 9 + _r
        _CN_TO_TILE[f"{_r + 1}{SUIT_NAMES_CN[_s]}"] = _idx
_CN_TO_TILE["幺鸡"] = TILE_YAOJI
_CN_TO_TILE["么鸡"] = TILE_YAOJI
_CN_TO_TILE["乌骨鸡"] = TILE_WUGU


def tile_suit(tile: int) -> int:
    return tile // 9


def tile_rank(tile: int) -> int:
    return tile % 9


def make_tile(suit: int, rank: int) -> int:
    return suit * 9 + rank


def tile_to_cn(tile: int) -> str:
    return TILE_NAMES_CN[tile]


def tile_to_code(tile: int) -> str:
    return TILE_CODES[tile]


def parse_tile(text: str) -> int:
    """解析牌字符串, 支持 '1s', '5m', '8p', '1条', '一条', '幺鸡' 等格式."""
    t = text.strip().lower()
    if t in _CODE_TO_TILE:
        return _CODE_TO_TILE[t]
    raw = text.strip()
    if raw in _CN_TO_TILE:
        return _CN_TO_TILE[raw]
    raise ValueError(f"无法识别的麻将牌: {text!r}")


def parse_tiles(text: str) -> List[int]:
    """解析牌串, 兼容紧凑格式 '123m456p789s', 空格分隔 '1条 2条 幺鸡', 以及混合格式 '123m 4p 5s'."""
    s = text.strip()
    if not s:
        return []
    # 如果包含空格或逗号, 对每个 token 分别解析 (单个牌或紧凑段皆可!)
    if " " in s or "," in s or "，" in s:
        tokens = s.replace(",", " ").replace("，", " ").split()
        out_all: List[int] = []
        for tok in tokens:
            t_low = tok.strip().lower()
            if t_low in _CODE_TO_TILE:
                out_all.append(_CODE_TO_TILE[t_low])
            elif tok.strip() in _CN_TO_TILE:
                out_all.append(_CN_TO_TILE[tok.strip()])
            else:
                out_all.extend(parse_tiles(tok))
        return out_all
    # 单个完整中文/简写牌名 (如 '幺鸡', '一条', '5m')
    if s.lower() in _CODE_TO_TILE:
        return [_CODE_TO_TILE[s.lower()]]
    if s in _CN_TO_TILE:
        return [_CN_TO_TILE[s]]
    # 紧凑格式如 123m456s789p
    out: List[int] = []
    digits: List[int] = []
    suit_map = {"p": SUIT_DOTS, "筒": SUIT_DOTS, "饼": SUIT_DOTS,
                "s": SUIT_BAMBOO, "条": SUIT_BAMBOO, "索": SUIT_BAMBOO,
                "m": SUIT_CHAR, "万": SUIT_CHAR, "w": SUIT_CHAR}
    for ch in s:
        if "1" <= ch <= "9":
            digits.append(int(ch) - 1)
        elif ch.lower() in suit_map:
            suit = suit_map[ch.lower()]
            if not digits:
                raise ValueError(f"缺少点数前缀: {text!r}")
            for r in digits:
                out.append(suit * 9 + r)
            digits.clear()
        else:
            raise ValueError(f"无法解析字符 {ch!r} in {text!r}")
    if digits:
        raise ValueError(f"末尾缺少花色: {text!r}")
    return out


def next_chicken_tile(flipped_tile: int) -> int:
    """翻牌顺位 +1 得到翻牌鸡 (9 -> 1 循环, 同花色)."""
    s = flipped_tile // 9
    r = (flipped_tile % 9 + 1) % 9
    return s * 9 + r


def prev_chicken_tile(flipped_tile: int) -> int:
    """翻牌顺位 -1 (摇摆鸡/上下鸡模式使用, 1 -> 9 循环, 同花色)."""
    s = flipped_tile // 9
    r = (flipped_tile % 9 - 1) % 9
    return s * 9 + r


def counts_from_tiles(tiles: Iterable[int]) -> List[int]:
    counts = [0] * NUM_TILE_TYPES
    for t in tiles:
        counts[t] += 1
    return counts


def tiles_from_counts(counts: Sequence[int]) -> List[int]:
    out: List[int] = []
    for t, c in enumerate(counts):
        if c:
            out.extend([t] * c)
    return out


def format_counts(counts: Sequence[int]) -> str:
    """将27维计数格式化为紧凑可读的中文牌面."""
    parts = []
    for s in range(3):
        digits = []
        for r in range(9):
            c = counts[s * 9 + r]
            if c:
                digits.append(str(r + 1) * c)
        if digits:
            parts.append("".join(digits) + SUIT_NAMES_CN[s])
    return " ".join(parts)


def suji_partners(tile: int) -> Tuple[int, ...]:
    """返回某张牌的筋牌 (rank +/- 3, 同花色)."""
    s = tile // 9
    r = tile % 9
    res = []
    if r >= 3:
        res.append(s * 9 + r - 3)
    if r <= 5:
        res.append(s * 9 + r + 3)
    return tuple(res)


def is_terminal(tile: int) -> bool:
    r = tile % 9
    return r == 0 or r == 8


def is_middle(tile: int) -> bool:
    r = tile % 9
    return 2 <= r <= 6
