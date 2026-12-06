"""贵州捉鸡麻将（独山/贵阳标准口径）完整和牌牌型鉴定与零和结算模块.

支持两种规则口径:
  1. `rules.dushan_mode == True` (默认, 100% 逐项对齐独山/贵州捉鸡标准 `DushanConfig`):
     - 叠加制牌型 (平胡0 / 大对子5 / 清一色10 / 小七对10 / 单吊10 / 龙七对20 / 报叫10)
     - 3/5 鸡胡法底分 (自摸3三家付 / 点炮3 / 杠开5三家付 / 热炮5全烧 / 抢杠3全烧)
     - 冲锋鸡(3) / 横鸡轮(2) / 普通打鸡(1) / 手中副露鸡(1) / 捉炮鸡 / 双向责任鸡溢价
     - 上下翻鸡(默认非满堂) / 金鸡×2 / 四倍金鸡×4
     - 未听牌包鸡倒赔(仅限已亮明的打出鸡+副露鸡) / 第一巡同轮跟打 / 黄庄包大牌面
  2. `rules.dushan_mode == False` (传统旧贵阳捉鸡兼容档)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .rules import GuiyangRules
from .shanten import (
    is_daduizi_hu,
    is_qidui_hu,
    is_standard_hu,
    waiting_tiles,
)
from .tiles import (
    NUM_TILE_TYPES,
    TILE_NINE_BAMBOO,
    TILE_WUGU,
    TILE_YAOJI,
    next_chicken_tile,
    prev_chicken_tile,
    tile_suit,
    tile_to_cn,
)

# 副露类型常量
MELD_PONG = "pong"          # 碰
MELD_DIANDOU = "diandou"    # 点豆 (明杠)
MELD_MENDOU = "mendou"      # 闷豆 (暗杠)
MELD_PAPODOU = "papodou"    # 爬坡豆 / 转弯豆 (补杠)

BEAN_TYPES = (MELD_DIANDOU, MELD_MENDOU, MELD_PAPODOU)


@dataclass
class Meld:
    meld_type: str
    tile: int
    from_player: int = -1      # 碰/点豆的放牌者 (-1 表示自己)
    burned: bool = False       # 传统旧档热炮烧豆标记
    turn_created: int = 0

    @property
    def is_bean(self) -> bool:
        return self.meld_type in BEAN_TYPES

    @property
    def tile_count(self) -> int:
        return 4 if self.is_bean else 3

    def to_dict(self) -> Dict:
        return {
            "type": self.meld_type,
            "tile": self.tile,
            "tile_cn": tile_to_cn(self.tile),
            "from_player": self.from_player,
            "burned": self.burned,
        }


@dataclass(frozen=True)
class HandPattern:
    name: str
    base_fan: int
    is_big_hand: bool      # 是否自带通行证 (非平胡牌型无豆也可点炮胡)
    is_qingyise: bool = False
    is_qidui: bool = False
    is_daduizi: bool = False
    is_dandiao: bool = False
    dragons: int = 0


def fanji_tiles_from(flip: int, mode: str) -> Set[int]:
    """按模式给出指示牌 `flip` 对应的翻鸡牌集合 (不含指示牌自身)."""
    if mode == "off":
        return set()
    out: Set[int] = set()
    if mode in ("up", "both"):
        out.add(next_chicken_tile(flip))
    if mode in ("down", "both"):
        out.add(prev_chicken_tile(flip))
    out.discard(flip)
    return out


def evaluate_hand_pattern(
    counts_14: Sequence[int],
    melds: Sequence[Meld],
    rules: GuiyangRules,
    win_tile: int = -1,
) -> Optional[HandPattern]:
    """精确鉴定 14-3*M 闭合手牌 + 副露的合法牌型.

    注意 (`dushan_mode=True`):
      - 龙七对判定: `win_tile >= 0` (点炮/抢杠/热炮/逐听张评估) 时必须由 `win_tile` 补成第 4 张;
        `win_tile < 0` (自摸或无指定胡牌张) 时手牌含 4 张同牌即算龙七对 (与 `zhuoji/dushan.py` 100% 同口径).
      - 牌型采用叠加制: 清一色 (+10) 与 大对子(+5) / 小七对(+10) / 单吊(+10) / 龙七对(+20) 叠加.
    """
    num_melds = len(melds)
    if sum(counts_14) != 14 - 3 * num_melds:
        return None

    # 判定清一色
    suits = set()
    for t, c in enumerate(counts_14):
        if c > 0:
            suits.add(tile_suit(t))
            if len(suits) > 1:
                break
    if len(suits) <= 1:
        for m in melds:
            suits.add(tile_suit(m.tile))
            if len(suits) > 1:
                break
    qing = len(suits) == 1

    if rules.dushan_mode:
        seven = num_melds == 0 and is_qidui_hu(counts_14, 0)
        normal = is_standard_hu(counts_14, num_melds)
        if not (seven or normal):
            return None

        fan = 0
        is_qidui = False
        is_daduizi = False
        is_dandiao = False
        dragons = 0
        names: List[str] = []

        if seven:
            is_qidui = True
            if rules.strict_longqidui_win_tile and 0 <= win_tile < NUM_TILE_TYPES:
                dragon = counts_14[win_tile] == 4
            else:
                dragon = any(c == 4 for c in counts_14)
            if dragon:
                dragons = sum(1 for c in counts_14 if c == 4)
                fan += rules.fan_longqidui
                names.append("龙七对")
            else:
                fan += rules.fan_qidui
                names.append("七对")
        else:
            if num_melds == 4 and sum(counts_14) == 2:
                is_dandiao = True
                fan += rules.fan_dandiao
                names.append("单吊")
            elif is_daduizi_hu(counts_14, num_melds):
                is_daduizi = True
                fan += rules.fan_daduizi
                names.append("大对子")

        if qing:
            fan += rules.fan_qingyise
            names.append("清一色")

        if not names:
            return HandPattern(
                name="平胡",
                base_fan=rules.fan_pinghu,
                is_big_hand=False,
            )

        # 美观中文牌型名
        if qing and is_qidui and dragons >= 1:
            disp = "清龙背"
        elif qing and is_qidui:
            disp = "清七对"
        elif qing and is_dandiao:
            disp = "清单吊"
        elif qing and is_daduizi:
            disp = "清大对"
        elif is_dandiao:
            disp = "单吊"
        else:
            disp = "+".join(names)

        return HandPattern(
            name=disp,
            base_fan=fan,
            is_big_hand=True,
            is_qingyise=qing,
            is_qidui=is_qidui,
            is_daduizi=is_daduizi,
            is_dandiao=is_dandiao,
            dragons=dragons,
        )

    # ---- 传统旧贵阳档口径 (`dushan_mode == False`) ----
    candidates: List[HandPattern] = []

    if num_melds == 0 and is_qidui_hu(counts_14, 0):
        dragons = sum(1 for c in counts_14 if c == 4)
        extra = max(0, dragons - 1) * rules.fan_extra_dragon
        if qing and dragons >= 1:
            name = "清龙背" if dragons == 1 else f"清{dragons}龙背"
            fan = rules.fan_qinglongbei + extra
        elif qing:
            name = "清七对"
            fan = rules.fan_qingqidui
        elif dragons >= 1:
            name = "龙七对" if dragons == 1 else f"{dragons}龙七对"
            fan = rules.fan_longqidui + extra
        else:
            name = "七对"
            fan = rules.fan_qidui
        candidates.append(
            HandPattern(
                name=name,
                base_fan=fan,
                is_big_hand=True,
                is_qingyise=qing,
                is_qidui=True,
                dragons=dragons,
            )
        )

    if is_standard_hu(counts_14, num_melds):
        if num_melds == 4:
            if qing:
                candidates.append(
                    HandPattern(
                        name="清单吊",
                        base_fan=rules.fan_qingdandiao,
                        is_big_hand=True,
                        is_qingyise=True,
                        is_daduizi=True,
                        is_dandiao=True,
                    )
                )
            else:
                candidates.append(
                    HandPattern(
                        name="大单吊",
                        base_fan=rules.fan_dandiao,
                        is_big_hand=True,
                        is_daduizi=True,
                        is_dandiao=True,
                    )
                )
        elif is_daduizi_hu(counts_14, num_melds):
            if qing:
                candidates.append(
                    HandPattern(
                        name="清大对",
                        base_fan=rules.fan_qingdadui,
                        is_big_hand=True,
                        is_qingyise=True,
                        is_daduizi=True,
                    )
                )
            else:
                candidates.append(
                    HandPattern(
                        name="大对子",
                        base_fan=rules.fan_daduizi,
                        is_big_hand=True,
                        is_daduizi=True,
                    )
                )
        elif qing:
            candidates.append(
                HandPattern(
                    name="清一色",
                    base_fan=rules.fan_qingyise,
                    is_big_hand=True,
                    is_qingyise=True,
                )
            )
        else:
            candidates.append(
                HandPattern(
                    name="平胡",
                    base_fan=rules.fan_pinghu,
                    is_big_hand=False,
                )
            )

    if not candidates:
        return None
    candidates.sort(key=lambda p: p.base_fan, reverse=True)
    return candidates[0]


def count_valid_beans(melds: Sequence[Meld]) -> int:
    return sum(1 for m in melds if m.is_bean and not m.burned)


def can_ron_with_hand(
    counts_13: Sequence[int],
    win_tile: int,
    melds: Sequence[Meld],
    rules: GuiyangRules,
    is_baoting: bool = False,
    discarder_baoting: bool = False,
    is_qianggang: bool = False,
    is_repao: bool = False,
    is_dihu: bool = False,
    follow_dealer_passport: bool = False,
) -> Optional[HandPattern]:
    """检查玩家能否在他人打出/补杠 `win_tile` 时点炮胡 (完整执行通行证规则)."""
    work = list(counts_13)
    work[win_tile] += 1
    pattern = evaluate_hand_pattern(work, melds, rules, win_tile=win_tile)
    if pattern is None:
        return None

    if not rules.pinghu_ron_needs_bean:
        return pattern

    # 以下任意条件满足即可获得点炮通行证:
    # 1. 该胡牌张构成非平胡牌型 (大对子/七对/清一色/单吊/龙七对等)
    # 2. 身上至少有一个有效杠(豆)
    # 3. 报叫 / 报叫家弃牌 / 抢杠 / 热炮 / 同轮跟打庄家通行证 / (传统档)地胡
    if (
        pattern.is_big_hand
        or count_valid_beans(melds) > 0
        or is_baoting
        or discarder_baoting
        or is_qianggang
        or is_repao
        or follow_dealer_passport
        or (not rules.dushan_mode and is_dihu)
    ):
        return pattern

    return None


def _dushan_tenpai_base_and_waits(
    counts: Sequence[int],
    melds: Sequence[Meld],
) -> Tuple[Optional[List[int]], List[int]]:
    """独山口径听牌判定 (与 `zhuoji/dushan.py._tenpai_flag` / `_max_hu_type` 100% 同口径).

    标准暗手 (13 - 3*M) 直接求 waiting_tiles (不剔除 open_used);
    非标准暗手 (如终局持 14 张) 尝试打出一张后若可听牌即返回首张可行基准与听张.
    """
    n_melds = len(melds)
    expect = (4 - n_melds) * 3 + 1
    base = list(counts)
    waits = waiting_tiles(base, n_melds, None)
    if waits:
        return base, waits
    if sum(base) == expect:
        return None, []
    for d in range(NUM_TILE_TYPES):
        if base[d] <= 0:
            continue
        base[d] -= 1
        wt = waiting_tiles(base, n_melds, None)
        if wt:
            return base, wt
        base[d] += 1
    return None, []


def max_jiaozui_pattern(
    counts_13: Sequence[int],
    melds: Sequence[Meld],
    rules: GuiyangRules,
    open_used: Optional[Sequence[int]] = None,
) -> Optional[Tuple[HandPattern, List[int]]]:
    """计算听牌玩家的最大叫嘴牌型及听牌列表 (用于黄庄查叫/包大牌面及 AI 价值评估)."""
    if rules.dushan_mode:
        base, waits = _dushan_tenpai_base_and_waits(counts_13, melds)
        if base is None or not waits:
            return None
        work = list(base)
    else:
        waits = waiting_tiles(counts_13, len(melds), open_used)
        if not waits:
            return None
        work = list(counts_13)

    best: Optional[HandPattern] = None
    for t in waits:
        work[t] += 1
        pat = evaluate_hand_pattern(work, melds, rules, win_tile=t)
        work[t] -= 1
        if pat is not None and (best is None or pat.base_fan > best.base_fan):
            best = pat
    if best is None:
        return None
    return best, waits


@dataclass
class Transfer:
    category: str       # "hu" | "bean" | "chicken" | "chajiao" | "follow"
    label: str
    from_player: int
    to_player: int
    points: int

    def to_dict(self) -> Dict:
        return {
            "category": self.category,
            "label": self.label,
            "from": self.from_player,
            "to": self.to_player,
            "points": self.points,
        }


@dataclass
class WinEvent:
    winner: int
    win_tile: int
    is_zimo: bool
    from_player: int              # 自摸时为 -1, 点炮/抢杠时为放牌者
    pattern: HandPattern
    is_gangshanghua: bool = False
    is_qianggang: bool = False
    is_repao: bool = False
    is_tianhu: bool = False
    is_dihu: bool = False
    winner_baoting: bool = False
    loser_baoting: bool = False


@dataclass
class RoundSettlement:
    is_draw: bool
    winners: List[int]
    flipped_tile: Optional[int]
    chicken_tiles: List[int]
    gold_yaoji: bool
    gold_wugu: bool
    tenpai_players: List[int]
    burned_players: List[int]
    deltas: List[int]
    transfers: List[Transfer] = field(default_factory=list)
    summary_lines: List[str] = field(default_factory=list)
    void_player: Optional[int] = None
    gold_tiles: List[int] = field(default_factory=list)
    quad_gold_tiles: List[int] = field(default_factory=list)
    follow_dealer: bool = False
    follow_tile: Optional[int] = None
    chicken_totals: List[int] = field(default_factory=lambda: [0, 0, 0, 0])

    def to_dict(self) -> Dict:
        return {
            "is_draw": self.is_draw,
            "winners": self.winners,
            "flipped_tile": self.flipped_tile,
            "flipped_tile_cn": tile_to_cn(self.flipped_tile) if self.flipped_tile is not None else None,
            "chicken_tiles": self.chicken_tiles,
            "chicken_tiles_cn": [tile_to_cn(t) for t in self.chicken_tiles],
            "gold_yaoji": self.gold_yaoji,
            "gold_wugu": self.gold_wugu,
            "gold_tiles": self.gold_tiles,
            "gold_tiles_cn": [tile_to_cn(t) for t in self.gold_tiles],
            "quad_gold_tiles": self.quad_gold_tiles,
            "tenpai_players": self.tenpai_players,
            "burned_players": self.burned_players,
            "void_player": self.void_player,
            "follow_dealer": self.follow_dealer,
            "follow_tile": self.follow_tile,
            "follow_tile_cn": tile_to_cn(self.follow_tile) if self.follow_tile is not None else None,
            "chicken_totals": self.chicken_totals,
            "deltas": self.deltas,
            "transfers": [tr.to_dict() for tr in self.transfers],
            "summary_lines": self.summary_lines,
        }


def _apply_cap(fan: int, rules: GuiyangRules) -> int:
    if rules.max_fan_cap > 0 and fan > rules.max_fan_cap:
        return rules.max_fan_cap
    return fan


def _melded_count(melds: Sequence[Meld], tile: int) -> int:
    cnt = 0
    for m in melds:
        if m.tile == tile:
            cnt += m.tile_count
    return cnt


def _own_ji_after_claims(
    ji_events: Sequence[Tuple[int, int, str, int]],
    claimed_ji: Sequence[Tuple[int, int, str, bool, int]],
    gold_tiles: Set[int],
    quad_tiles: Set[int],
    jin_mult: int,
) -> Tuple[List[List[int]], List[List[str]], List[List[int]]]:
    """还原各家打出且未被碰/杠走的鸡牌明细 (与 `zhuoji/dushan.py._own_ji_after_claims` 逐行同口径)."""
    alive = [True] * len(ji_events)
    for ev in claimed_ji:
        discarder, tag = int(ev[0]), str(ev[2])
        for i in range(len(ji_events) - 1, -1, -1):
            if not alive[i] or int(ji_events[i][0]) != discarder or str(ji_events[i][2]) != tag:
                continue
            alive[i] = False
            break

    vals: List[List[int]] = [[] for _ in range(4)]
    tags: List[List[str]] = [[] for _ in range(4)]
    tiles: List[List[int]] = [[] for _ in range(4)]
    jin = jin_mult if gold_tiles else 1
    for i, (pp, val, tag, t) in enumerate(ji_events):
        if not alive[i]:
            continue
        mult = (jin * 2) if t in quad_tiles else (jin if t in gold_tiles else 1)
        vals[int(pp)].append(int(val) * mult)
        tags[int(pp)].append(str(tag))
        tiles[int(pp)].append(int(t))
    return vals, tags, tiles


def _settle_round_dushan(
    rules: GuiyangRules,
    hands: Sequence[Sequence[int]],
    melds_list: Sequence[Sequence[Meld]],
    discards_kept: Sequence[Sequence[int]],
    baoting_flags: Sequence[bool],
    win_events: Sequence[WinEvent],
    flipped_tile: Optional[int],
    dealer: int,
    ji_tiles: Set[int],
    kaiju_flip: Optional[int],
    ji_events: Sequence[Tuple[int, int, str, int]],
    claimed_ji: Sequence[Tuple[int, int, str, bool, int]],
    captured_ji: Sequence[Tuple[int, int, str, int]],
    follow_dealer: bool,
    follow_tile: Optional[int],
    void_player: Optional[int],
) -> RoundSettlement:
    """100% 逐项对齐 `zhuoji/dushan.py` 的零和单局结算."""
    deltas = [0, 0, 0, 0]
    transfers: List[Transfer] = []
    summary: List[str] = []

    def pay(category: str, label: str, frm: int, to: int, val: int) -> None:
        if frm == to or val <= 0:
            return
        pts = val * rules.base_score
        deltas[frm] -= pts
        deltas[to] += pts
        transfers.append(Transfer(category, label, frm, to, pts))

    winners = [ev.winner for ev in win_events]
    winner_set = set(winners)
    is_draw = len(win_events) == 0

    # 1. 第一巡同轮跟打: 庄家向其余三家各赔 follow_pay (胡牌与黄庄均照赔)
    if follow_dealer and rules.first_round_follow and rules.follow_pay > 0:
        ft_cn = tile_to_cn(follow_tile) if follow_tile is not None else ""
        for q in range(4):
            if q != dealer:
                pay("follow", f"第一巡同轮跟打({ft_cn}×4)", dealer, q, rules.follow_pay)
        summary.append(f"第一巡同轮跟打({ft_cn}×4): 庄家{dealer}赔其余三家各{rules.follow_pay}鸡")

    # 2. 计算四家听牌状态与可达最大牌型
    tenpai: List[bool] = [False] * 4
    max_patterns: Dict[int, HandPattern] = {}
    for p in range(4):
        if p in winner_set:
            tenpai[p] = True
            continue
        res = max_jiaozui_pattern(hands[p], melds_list[p], rules, None)
        if res is not None:
            tenpai[p] = True
            max_patterns[p] = res[0]

    tenpai_players = [p for p in range(4) if tenpai[p]]
    burned_players = [p for p in range(4) if not tenpai[p]]

    # ======================== A. 黄庄 (流局) 结算 ========================
    if is_draw:
        if rules.huang_baodapai and 0 < len(tenpai_players) < 4:
            for tp in tenpai_players:
                pat = max_patterns[tp]
                amt = rules.zi_mo_base + pat.base_fan
                amt = _apply_cap(amt, rules)
                lbl = f"包大牌面·{pat.name}" if pat.base_fan > 0 else "包大牌面·平胡"
                for up in burned_players:
                    pay("chajiao", lbl, up, tp, amt)
                summary.append(f"黄庄{lbl}: 玩家{tp} 收未听牌者{burned_players} 各{amt}鸡")
        elif len(tenpai_players) in (0, 4):
            summary.append("黄庄: 全体听牌状态一致, 互不包牌面")

        # 可选: 流局包鸡 / 包杠 (默认均关)
        if rules.huang_baoji or rules.huang_baogang:
            own_vals, own_tags, _ = _own_ji_after_claims(
                ji_events, claimed_ji, set(), set(), 1
            )
            for p in burned_players:
                if rules.huang_baoji:
                    for tg, v in zip(own_tags[p], own_vals[p]):
                        if v > 0:
                            for q in range(4):
                                if q != p:
                                    pay("chicken", f"流局包鸡·{tg}", p, q, v)
                    v_m = sum(_melded_count(melds_list[p], t) for t in ji_tiles) * rules.ji_hold
                    if v_m > 0:
                        for q in range(4):
                            if q != p:
                                pay("chicken", "流局包鸡·副露鸡", p, q, v_m)
                if rules.huang_baogang:
                    kongs = sum(1 for m in melds_list[p] if m.is_bean)
                    if kongs > 0:
                        for q in range(4):
                            if q != p:
                                pay("bean", f"流局包杠×{kongs}", p, q, kongs * rules.bean_mendou)

        assert sum(deltas) == 0, f"独山黄庄结算不守恒: {deltas}"
        return RoundSettlement(
            is_draw=True,
            winners=[],
            flipped_tile=None,
            chicken_tiles=sorted(ji_tiles),
            gold_yaoji=False,
            gold_wugu=False,
            tenpai_players=tenpai_players,
            burned_players=burned_players,
            deltas=deltas,
            transfers=transfers,
            summary_lines=summary,
            void_player=None,
            gold_tiles=[],
            quad_gold_tiles=[],
            follow_dealer=follow_dealer,
            follow_tile=follow_tile,
            chicken_totals=[0, 0, 0, 0],
        )

    # ======================== B. 有人胡牌结算 ========================
    # 翻鸡 / 金鸡 / 四倍金鸡判定
    js_mode = rules.effective_jiesuan_fanji()
    kj_mode = rules.effective_kaiju_fanji()
    fanji: Set[int] = set()
    used_flipped: Optional[int] = None
    if js_mode != "off" and flipped_tile is not None:
        fanji = fanji_tiles_from(flipped_tile, js_mode)
        used_flipped = flipped_tile

    kaiju_gold: Set[int] = set()
    if kaiju_flip is not None and kj_mode != "off":
        if TILE_YAOJI in fanji_tiles_from(kaiju_flip, kj_mode):
            kaiju_gold.add(TILE_YAOJI)

    gold_tiles: Set[int] = ({t for t in fanji if t in ji_tiles}) | kaiju_gold
    quad_tiles: Set[int] = ({TILE_YAOJI} if (kaiju_gold and TILE_YAOJI in fanji) else set())
    fanji_only: Set[int] = {t for t in fanji if t not in ji_tiles}
    jin = rules.chicken_gold_mult if gold_tiles else 1

    def tile_mult(t: int) -> int:
        if t in quad_tiles:
            return jin * 2
        if t in gold_tiles:
            return jin
        return 1

    chicken_tiles_display = sorted(ji_tiles | fanji_only)
    gold_yaoji = TILE_YAOJI in gold_tiles
    gold_wugu = TILE_WUGU in gold_tiles

    # 3. 统计四家鸡总数 c[p] (仅听牌且非全烧者计鸡)
    own_vals, own_tags, _ = _own_ji_after_claims(
        ji_events, claimed_ji, gold_tiles, quad_tiles, rules.chicken_gold_mult
    )
    cap_by: List[Dict[int, int]] = [{} for _ in range(4)]
    for w, _val, _tag, tile in captured_ji:
        cap_by[w][tile] = cap_by[w].get(tile, 0) + 1

    c = [0, 0, 0, 0]
    for p in range(4):
        if not tenpai[p]:
            continue
        # 3a. 自己打出的鸡 (冲锋/横/普通, 已被碰杠或被捉炮的已扣除)
        c[p] += sum(own_vals[p])
        # 3b. 手中/副露固定鸡 (扣除捉炮鸡避免重复)
        for t in sorted(ji_tiles):
            n_t = max(0, hands[p][t] + _melded_count(melds_list[p], t) - cap_by[p].get(t, 0))
            if n_t > 0:
                c[p] += n_t * rules.ji_hold * tile_mult(t)
        # 3c. 翻鸡 (仅非金鸡种, 满堂鸡开关控制是否含弃牌区)
        for ft in sorted(fanji_only):
            n_ft = hands[p][ft] + _melded_count(melds_list[p], ft)
            if rules.enable_mantang_chicken:
                n_ft += discards_kept[p].count(ft)
            if n_ft > 0:
                c[p] += n_ft * rules.ji_fanji

    # 3d. 捉炮鸡 (点炮/热炮鸡牌全额转归胡牌者)
    for w, val, _tag, tile in captured_ji:
        c[w] += val * tile_mult(tile)

    # 3e. 第一巡同轮跟打: 庄家听牌时额外计 4 只手中鸡 (受金鸡倍率与全烧影响)
    if follow_dealer and follow_tile is not None and tenpai[dealer]:
        c[dealer] += max(0, rules.follow_hold_chickens) * rules.ji_hold * tile_mult(follow_tile)

    # 3f. 全烧: 热炮放炮者/被抢杠者自身鸡分全部作废 (但仍照付他人)
    if void_player is not None and 0 <= void_player < 4:
        c[void_player] = 0
        summary.append(f"全烧: 玩家{void_player} 自身鸡分与杠分全部作废")

    # 4. 胡牌方式 + 牌型奖励 + 报叫奖励
    for ev in win_events:
        if ev.is_zimo:
            how_lbl = "杠上开花" if ev.is_gangshanghua else "自摸"
            how_val = rules.gang_kai_base if ev.is_gangshanghua else rules.zi_mo_base
        elif ev.is_qianggang:
            how_lbl = "抢杠"
            how_val = rules.rob_kong_base
        elif ev.is_repao:
            how_lbl = "热炮"
            how_val = rules.gang_pao_base
        else:
            how_lbl = "点炮"
            how_val = rules.dian_pao_base

        pat_val = ev.pattern.base_fan
        bj_val = rules.baoting_bonus if ev.winner_baoting else 0
        total_hu = _apply_cap(how_val + pat_val + bj_val, rules)

        tags = [how_lbl]
        if pat_val > 0:
            tags.append(f"{ev.pattern.name}+{pat_val}")
        elif ev.winner_baoting:
            tags.append("报叫")
        else:
            tags.append("平胡")
        if bj_val > 0 and pat_val > 0:
            tags.append(f"报叫+{bj_val}")
        label = "·".join(tags)

        if ev.is_zimo:
            for opp in range(4):
                if opp != ev.winner:
                    pay("hu", label, opp, ev.winner, total_hu)
            summary.append(f"玩家{ev.winner} {label} ({total_hu}鸡×3家)")
        else:
            pay("hu", label, ev.from_player, ev.winner, total_hu)
            summary.append(f"玩家{ev.winner} 荣和玩家{ev.from_player} {label} ({total_hu}鸡)")

    # 5. 杠分结算 (仅听牌且非全烧者有效; 明杠点杠者付, 暗杠/补杠三家付)
    for p in range(4):
        if not tenpai[p]:
            continue
        if void_player is not None and p == void_player:
            continue
        for m in melds_list[p]:
            if not m.is_bean or m.burned:
                continue
            if m.meld_type == MELD_MENDOU:
                for opp in range(4):
                    if opp != p:
                        pay("bean", f"暗杠({tile_to_cn(m.tile)})", opp, p, rules.bean_mendou)
            elif m.meld_type == MELD_PAPODOU:
                for opp in range(4):
                    if opp != p:
                        pay("bean", f"补杠({tile_to_cn(m.tile)})", opp, p, rules.bean_papodou)
            elif m.meld_type == MELD_DIANDOU:
                if 0 <= m.from_player < 4:
                    pay("bean", f"明杠({tile_to_cn(m.tile)})", m.from_player, p, rules.bean_diandou)

    # 6. 双向责任鸡溢价: 碰/杠者听牌 -> 打出者赔碰/杠者; 碰/杠者未听牌 -> 碰/杠者倒赔打出者!
    if rules.enable_zeren_chicken:
        for discarder, claimer, tag, _is_mg, tile in claimed_ji:
            prem = (rules.ji_value_for_tag(tag) - rules.ji_hold) * tile_mult(tile)
            if prem <= 0:
                continue
            payer, payee = (discarder, claimer) if tenpai[claimer] else (claimer, discarder)
            if void_player is not None and payee == void_player:
                continue
            g_str = "金" if tile in gold_tiles else ""
            dir_str = "责任鸡" if tenpai[claimer] else "反向责任鸡"
            pay("chicken", f"{g_str}{dir_str}({tag})", payer, payee, prem)

    # 7. 未听牌包鸡 / 包杠倒赔 (全烧者自身鸡杠作废, 不触发包鸡)
    for p in range(4):
        if tenpai[p]:
            continue
        if void_player is not None and p == void_player:
            continue
        if rules.end_baoji:
            for tg, val in zip(own_tags[p], own_vals[p]):
                if val > 0:
                    for q in range(4):
                        if q != p:
                            pay("chicken", f"包鸡·{tg}", p, q, val)
            v_m = 0
            for t in sorted(ji_tiles):
                k = _melded_count(melds_list[p], t)
                if k > 0:
                    v_m += k * rules.ji_hold * tile_mult(t)
            if v_m > 0:
                for q in range(4):
                    if q != p:
                        pay("chicken", "包鸡·副露鸡", p, q, v_m)
        if rules.end_baogang:
            kongs = sum(1 for m in melds_list[p] if m.is_bean)
            if kongs > 0:
                for q in range(4):
                    if q != p:
                        pay("bean", f"包杠×{kongs}", p, q, kongs * rules.bean_mendou)

    # 8. 两两鸡数互减: pair[a][b] = c[a] - c[b]
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            diff = c[a] - c[b]
            if diff > 0:
                pay("chicken", f"鸡分净胜({c[a]}-{c[b]})", b, a, diff)

    assert sum(deltas) == 0, f"独山结算不满足零和守恒: {deltas}"

    return RoundSettlement(
        is_draw=False,
        winners=winners,
        flipped_tile=used_flipped,
        chicken_tiles=chicken_tiles_display,
        gold_yaoji=gold_yaoji,
        gold_wugu=gold_wugu,
        tenpai_players=tenpai_players,
        burned_players=burned_players,
        deltas=deltas,
        transfers=transfers,
        summary_lines=summary,
        void_player=void_player,
        gold_tiles=sorted(gold_tiles),
        quad_gold_tiles=sorted(quad_tiles),
        follow_dealer=follow_dealer,
        follow_tile=follow_tile,
        chicken_totals=c,
    )


def settle_round(
    rules: GuiyangRules,
    hands: Sequence[Sequence[int]],
    melds_list: Sequence[Sequence[Meld]],
    discards_kept: Sequence[Sequence[int]],
    baoting_flags: Sequence[bool],
    win_events: Sequence[WinEvent],
    flipped_tile: Optional[int],
    chongfeng_yaoji_owner: int = -1,
    zeren_yaoji_pair: Optional[Tuple[int, int]] = None,
    chongfeng_wugu_owner: int = -1,
    zeren_wugu_pair: Optional[Tuple[int, int]] = None,
    *,
    dealer: int = 0,
    ji_tiles: Optional[Sequence[int]] = None,
    kaiju_flip: Optional[int] = None,
    ji_events: Optional[Sequence[Tuple[int, int, str, int]]] = None,
    claimed_ji: Optional[Sequence[Tuple[int, int, str, bool, int]]] = None,
    captured_ji: Optional[Sequence[Tuple[int, int, str, int]]] = None,
    follow_dealer: bool = False,
    follow_tile: Optional[int] = None,
    void_player: Optional[int] = None,
) -> RoundSettlement:
    """执行完整的零和单局结算 (自动按 `rules.dushan_mode` 分发, 严格保证 `sum(deltas) == 0`)."""
    if rules.dushan_mode:
        jt: Set[int] = set(ji_tiles) if ji_tiles is not None else {TILE_YAOJI}
        if ji_tiles is None:
            if rules.enable_wugu_chicken:
                jt.add(TILE_WUGU)
            for t in rules.extra_ji:
                if 0 <= t < NUM_TILE_TYPES:
                    jt.add(t)
        return _settle_round_dushan(
            rules=rules,
            hands=hands,
            melds_list=melds_list,
            discards_kept=discards_kept,
            baoting_flags=baoting_flags,
            win_events=win_events,
            flipped_tile=flipped_tile,
            dealer=dealer,
            ji_tiles=jt,
            kaiju_flip=kaiju_flip,
            ji_events=ji_events or (),
            claimed_ji=claimed_ji or (),
            captured_ji=captured_ji or (),
            follow_dealer=follow_dealer,
            follow_tile=follow_tile,
            void_player=void_player,
        )

    # ======================== 传统旧贵阳捉鸡结算 ========================
    deltas = [0, 0, 0, 0]
    transfers: List[Transfer] = []
    summary: List[str] = []

    def pay(category: str, label: str, frm: int, to: int, fan: int) -> None:
        if frm == to or fan <= 0:
            return
        pts = fan * rules.base_score
        deltas[frm] -= pts
        deltas[to] += pts
        transfers.append(Transfer(category, label, frm, to, pts))

    winners = [ev.winner for ev in win_events]
    winner_set = set(winners)
    is_draw = len(win_events) == 0

    tenpai_players: List[int] = []
    max_patterns: Dict[int, HandPattern] = {}
    for p in range(4):
        if p in winner_set:
            tenpai_players.append(p)
            continue
        open_used = [0] * NUM_TILE_TYPES
        for m in melds_list[p]:
            open_used[m.tile] += m.tile_count
        res = max_jiaozui_pattern(hands[p], melds_list[p], rules, open_used)
        if res is not None:
            tenpai_players.append(p)
            max_patterns[p] = res[0]

    tenpai_set = set(tenpai_players)
    burned_players = [p for p in range(4) if p not in tenpai_set]

    gold_yaoji = False
    gold_wugu = False
    extra_flipped_chickens: List[int] = []
    if not is_draw and flipped_tile is not None and rules.enable_flipped_chicken:
        c_next = next_chicken_tile(flipped_tile)
        candidates_c = [c_next]
        if rules.enable_yaobai_chicken:
            c_prev = prev_chicken_tile(flipped_tile)
            if c_prev != c_next:
                candidates_c.append(c_prev)
        for ct in candidates_c:
            if ct == TILE_YAOJI and flipped_tile == TILE_NINE_BAMBOO:
                gold_yaoji = True
            elif ct == TILE_YAOJI:
                gold_yaoji = True
            elif rules.enable_wugu_chicken and ct == TILE_WUGU:
                gold_wugu = True
            else:
                extra_flipped_chickens.append(ct)

    chicken_tiles_display = [TILE_YAOJI]
    if rules.enable_wugu_chicken:
        chicken_tiles_display.append(TILE_WUGU)
    for ct in extra_flipped_chickens:
        if ct not in chicken_tiles_display:
            chicken_tiles_display.append(ct)

    # 1. 胡牌分结算
    if not is_draw:
        for ev in win_events:
            tags = [ev.pattern.name]
            fan = ev.pattern.base_fan
            if ev.is_zimo:
                fan += rules.zimo_bonus
                tags.append(f"自摸+{rules.zimo_bonus}")
            if ev.is_gangshanghua:
                fan += rules.gangshanghua_bonus
                tags.append(f"杠上花+{rules.gangshanghua_bonus}")
            if ev.is_qianggang:
                fan += rules.qianggang_bonus
                tags.append(f"抢杠+{rules.qianggang_bonus}")
            if ev.is_repao:
                fan += rules.repao_bonus
                tags.append(f"热炮+{rules.repao_bonus}")
            if ev.is_tianhu:
                fan += rules.tianhu_bonus
                tags.append(f"天胡+{rules.tianhu_bonus}")
            if ev.is_dihu:
                fan += rules.dihu_bonus
                tags.append(f"地胡+{rules.dihu_bonus}")
            if ev.winner_baoting:
                fan += rules.baoting_bonus
                tags.append(f"报听+{rules.baoting_bonus}")
            if not ev.is_zimo and ev.loser_baoting:
                fan += rules.shabao_penalty
                tags.append(f"杀报+{rules.shabao_penalty}")

            fan = _apply_cap(fan, rules)
            label = "·".join(tags)
            if ev.is_zimo:
                for opp in range(4):
                    if opp != ev.winner:
                        pay("hu", label, opp, ev.winner, fan)
                summary.append(f"玩家{ev.winner} {label} ({fan}番×3家)")
            else:
                pay("hu", label, ev.from_player, ev.winner, fan)
                summary.append(f"玩家{ev.winner} 荣和玩家{ev.from_player} {label} ({fan}番)")
    else:
        if 0 < len(tenpai_players) < 4:
            for tp in tenpai_players:
                pat = max_patterns[tp]
                fan = pat.base_fan + (rules.baoting_bonus if baoting_flags[tp] else 0)
                fan = _apply_cap(fan, rules)
                lbl = f"查叫·{pat.name}" + ("·报听" if baoting_flags[tp] else "")
                for up in burned_players:
                    pay("chajiao", lbl, up, tp, fan)
                summary.append(
                    f"黄庄查叫: 玩家{tp} ({lbl} {fan}番) 收未听牌者 {burned_players}"
                )
        else:
            summary.append("黄庄: 全体状态一致, 互不查叫")

    # 2. 豆 (杠) 分结算
    for p in range(4):
        is_qualified = p in tenpai_set
        if not is_draw:
            if rules.burn_untenpai_on_hu and not is_qualified:
                continue
        else:
            if rules.burn_untenpai_on_draw and not is_qualified:
                continue

        for m in melds_list[p]:
            if not m.is_bean or m.burned:
                continue
            if is_draw and not rules.draw_settle_chickens_beans:
                if not (rules.draw_keep_mendou_for_tenpai and m.meld_type == MELD_MENDOU):
                    continue
            if m.meld_type == MELD_MENDOU:
                for opp in range(4):
                    if opp != p:
                        pay("bean", f"闷豆({tile_to_cn(m.tile)})", opp, p, rules.bean_mendou)
            elif m.meld_type == MELD_PAPODOU:
                for opp in range(4):
                    if opp != p:
                        pay("bean", f"爬坡豆({tile_to_cn(m.tile)})", opp, p, rules.bean_papodou)
            elif m.meld_type == MELD_DIANDOU:
                if 0 <= m.from_player < 4:
                    pay("bean", f"点豆({tile_to_cn(m.tile)})", m.from_player, p, rules.bean_diandou)

    # 3. 鸡 (捉鸡) 分结算
    settle_chickens = (not is_draw) or rules.draw_settle_chickens_beans
    if settle_chickens:
        def count_player_tile(p: int, tile: int, include_discards: bool) -> int:
            cnt = hands[p][tile]
            for m in melds_list[p]:
                if m.tile == tile:
                    cnt += m.tile_count
            if include_discards:
                cnt += sum(1 for d in discards_kept[p] if d == tile)
            return cnt

        yaoji_unit = rules.chicken_normal_val * (rules.chicken_gold_mult if gold_yaoji else 1)
        yaoji_prefix = "金" if gold_yaoji else ""

        for p in range(4):
            is_qualified = p in tenpai_set
            if (not is_draw and rules.burn_untenpai_on_hu and not is_qualified) or (
                is_draw and rules.burn_untenpai_on_draw and not is_qualified
            ):
                continue

            cnt_yaoji = count_player_tile(p, TILE_YAOJI, include_discards=True)
            if cnt_yaoji > 0:
                has_chongfeng = rules.enable_chongfeng_chicken and (chongfeng_yaoji_owner == p)
                normal_cnt = cnt_yaoji - (1 if has_chongfeng else 0)
                if has_chongfeng:
                    cf_fan = yaoji_unit * 2
                    for opp in range(4):
                        if opp != p:
                            pay("chicken", f"{yaoji_prefix}冲锋鸡", opp, p, cf_fan)
                if normal_cnt > 0:
                    for opp in range(4):
                        if opp != p:
                            pay("chicken", f"{yaoji_prefix}幺鸡×{normal_cnt}", opp, p, normal_cnt * yaoji_unit)

            if rules.enable_zeren_chicken and zeren_yaoji_pair is not None:
                disc_p, claim_p = zeren_yaoji_pair
                if claim_p == p and disc_p != p:
                    pay("chicken", f"{yaoji_prefix}责任鸡", disc_p, p, yaoji_unit * 2)

            if rules.enable_wugu_chicken:
                wugu_unit = rules.chicken_wugu_val * (rules.chicken_gold_mult if gold_wugu else 1)
                wg_prefix = "金" if gold_wugu else ""
                cnt_wugu = count_player_tile(p, TILE_WUGU, include_discards=True)
                if cnt_wugu > 0:
                    has_cf_wg = rules.enable_chongfeng_chicken and (chongfeng_wugu_owner == p)
                    norm_wg = cnt_wugu - (1 if has_cf_wg else 0)
                    if has_cf_wg:
                        for opp in range(4):
                            if opp != p:
                                pay("chicken", f"{wg_prefix}冲锋乌骨鸡", opp, p, wugu_unit * 2)
                    if norm_wg > 0:
                        for opp in range(4):
                            if opp != p:
                                pay("chicken", f"{wg_prefix}乌骨鸡×{norm_wg}", opp, p, norm_wg * wugu_unit)
                if rules.enable_zeren_chicken and zeren_wugu_pair is not None:
                    disc_p, claim_p = zeren_wugu_pair
                    if claim_p == p and disc_p != p:
                        pay("chicken", f"{wg_prefix}责任乌骨鸡", disc_p, p, wugu_unit * 2)

            for ct in extra_flipped_chickens:
                cnt_ct = count_player_tile(p, ct, include_discards=rules.enable_mantang_chicken)
                if cnt_ct > 0:
                    for opp in range(4):
                        if opp != p:
                            pay("chicken", f"翻牌鸡({tile_to_cn(ct)})×{cnt_ct}", opp, p, cnt_ct * rules.chicken_normal_val)

    assert sum(deltas) == 0, f"结算不满足零和守恒: {deltas}"

    return RoundSettlement(
        is_draw=is_draw,
        winners=winners,
        flipped_tile=flipped_tile,
        chicken_tiles=chicken_tiles_display,
        gold_yaoji=gold_yaoji,
        gold_wugu=gold_wugu,
        tenpai_players=tenpai_players,
        burned_players=burned_players,
        deltas=deltas,
        transfers=transfers,
        summary_lines=summary,
    )
