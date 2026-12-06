"""精确向听 DP 查表与贵阳麻将完整算分/鸡豆/查叫单元测试."""

import random
import time

from guiyang_mahjong.rules import GuiyangRules
from guiyang_mahjong.scoring import (
    MELD_DIANDOU,
    MELD_MENDOU,
    MELD_PAPODOU,
    MELD_PONG,
    Meld,
    WinEvent,
    can_ron_with_hand,
    evaluate_hand_pattern,
    settle_round,
)
from guiyang_mahjong.shanten import (
    effective_tiles,
    get_suit_table,
    is_hu,
    shanten,
    shanten_daduizi,
    shanten_qidui,
    shanten_qingyise,
    shanten_standard,
    waiting_tiles,
)
from guiyang_mahjong.tiles import (
    TILE_NINE_BAMBOO,
    TILE_WUGU,
    TILE_YAOJI,
    counts_from_tiles,
    parse_tile,
    parse_tiles,
)


def _c(s: str):
    return counts_from_tiles(parse_tiles(s))


def test_suit_table_build_and_speed():
    t0 = time.perf_counter()
    tbl = get_suit_table()
    t1 = time.perf_counter()
    assert len(tbl) == 5 ** 9
    # 再次查表应该极快: 10000次 shanten 应在 0.15s 内
    h = _c("123m456p789s234m5p")
    t2 = time.perf_counter()
    for _ in range(10000):
        s = shanten(h, 0)
    dt = time.perf_counter() - t2
    assert s == 0
    assert dt < 0.3, f"10000次向听查询太慢: {dt:.3f}s (建表耗时 {t1 - t0:.2f}s)"


def test_exact_shanten_tricky_hands():
    # 标准和牌
    assert shanten_standard(_c("123m456p789s234m55p")) == -1
    assert is_hu(_c("123m456p789s234m55p"))
    # 九莲宝灯型 (9面听!)
    waits = waiting_tiles(_c("1112345678999m"), 0)
    assert waits == [parse_tile(f"{r}m") for r in range(1, 10)]
    # 4张相同不能产生虚听 (1111m 222p 333p 444s -> 13张, 不能听第5张1m!)
    h_quad = _c("1111m222p333p444s")
    assert waiting_tiles(h_quad, 0) == []
    assert shanten_standard(h_quad, 0) == 1
    # 4张相同作为 111+123 的合法听牌: 111123m 456p 789s 5p -> 听 5p
    h_valid_quad = _c("111123m456p789s5p")
    assert waiting_tiles(h_valid_quad, 0) == [parse_tile("5p")]
    # 贵阳龙七对: 4张相同算2对!
    h_lqd = _c("1111m22m33p44p55s66s")
    assert shanten_qidui(h_lqd, 0) == -1
    assert is_hu(h_lqd, 0)
    # 龙七对听牌: 1111m 22m 33p 44p 55s 6s -> 听 6s
    h_lqd_tenpai = _c("1111m22m33p44p55s6s")
    assert shanten_qidui(h_lqd_tenpai, 0) == 0
    assert waiting_tiles(h_lqd_tenpai, 0) == [parse_tile("6s")]
    # 复杂重叠顺子 233445m 678p 222s 9p -> 6789p 诺贝坦双吊听 6p 和 9p!
    assert waiting_tiles(_c("233445m678p222s9p"), 0) == [parse_tile("6p"), parse_tile("9p")]
    # 大对子向听
    assert shanten_daduizi(_c("111m222p333s44m55p"), 0) == 0
    assert shanten_daduizi(_c("111m222p333s444m55p"), 0) == -1
    # 清一色向听
    assert shanten_qingyise(_c("1112345678999m"), 2, 0) == 0


def test_hand_patterns_and_guiyang_pass_rule():
    rules = GuiyangRules.preset_standard()
    legacy = GuiyangRules.preset_guiyang_legacy()

    # 1. 独山标准平胡 (牌型基础分 0, 非大牌)
    pat = evaluate_hand_pattern(_c("123m456p789s234m55p"), [], rules)
    assert pat is not None and pat.name == "平胡" and pat.base_fan == 0 and not pat.is_big_hand

    # 无杠平胡不可点炮胡!
    h13 = _c("123m456p789s234m5p")
    assert can_ron_with_hand(h13, parse_tile("5p"), [], rules) is None
    # 但有暗杠/补杠/明杠即可点炮胡!
    h10 = _c("123m456p789s5p")
    m_bean = [Meld(MELD_MENDOU, parse_tile("2m"))]
    pat_ok = can_ron_with_hand(h10, parse_tile("5p"), m_bean, rules)
    assert pat_ok is not None and pat_ok.name == "平胡"
    # 只有普通碰(非杠)仍不可点炮平胡!
    m_pong = [Meld(MELD_PONG, parse_tile("2m"), from_player=1)]
    assert can_ron_with_hand(h10, parse_tile("5p"), m_pong, rules) is None
    # 抢杠胡/热炮/报叫/报叫家弃牌/同轮跟打庄家均绕过无杠限制
    assert can_ron_with_hand(h13, parse_tile("5p"), [], rules, is_qianggang=True) is not None
    assert can_ron_with_hand(h13, parse_tile("5p"), [], rules, is_repao=True) is not None
    assert can_ron_with_hand(h13, parse_tile("5p"), [], rules, is_baoting=True) is not None
    assert can_ron_with_hand(h13, parse_tile("5p"), [], rules, discarder_baoting=True) is not None
    assert can_ron_with_hand(h13, parse_tile("5p"), [], rules, follow_dealer_passport=True) is not None

    # 2. 独山叠加牌型: 大对子(5) / 清大对(15) / 七对(10) / 龙七对(20) / 清七对(20) / 清龙背(30) / 单吊(10) / 清单吊(20)
    assert evaluate_hand_pattern(_c("111m222p333s444m55p"), [], rules).base_fan == 5
    assert evaluate_hand_pattern(_c("11122233344455m"), [], rules).base_fan == 15
    assert evaluate_hand_pattern(_c("112233m4455p6677s"), [], rules).base_fan == 10
    # 严格龙七对点炮: 必须由胡牌张补成第四张才算龙七对(20), 胡别的对子只算小七对(10)!
    lqd_hand = _c("111122m4455p6677s")
    assert evaluate_hand_pattern(lqd_hand, [], rules, win_tile=parse_tile("1m")).base_fan == 20
    assert evaluate_hand_pattern(lqd_hand, [], rules, win_tile=parse_tile("7s")).base_fan == 10
    # 自摸不传 win_tile(-1) 含四张即算龙七对(20)
    assert evaluate_hand_pattern(lqd_hand, [], rules, win_tile=-1).base_fan == 20
    assert evaluate_hand_pattern(_c("11223344556677m"), [], rules).base_fan == 20
    assert evaluate_hand_pattern(_c("11112233445566m"), [], rules).base_fan == 30
    assert evaluate_hand_pattern(_c("11112222334455m"), [], rules).base_fan == 30  # 独山不多龙叠加
    assert evaluate_hand_pattern(_c("11112222334455m"), [], legacy).base_fan == 40  # 传统旧档双龙背 40
    # 单吊 / 清单吊
    four_melds = [
        Meld(MELD_PONG, parse_tile("1m"), 1),
        Meld(MELD_PONG, parse_tile("2m"), 2),
        Meld(MELD_PONG, parse_tile("3m"), 3),
        Meld(MELD_MENDOU, parse_tile("4m")),
    ]
    assert evaluate_hand_pattern(_c("55m"), four_melds, rules).base_fan == 20
    assert evaluate_hand_pattern(_c("55p"), four_melds, rules).base_fan == 10
    # 大牌型无杠可直接点炮胡
    assert can_ron_with_hand(_c("112233m4455p667s"), parse_tile("7s"), [], rules) is not None


def test_settlement_dushan_full_rules_and_baoji():
    """精确检验独山标准结算: 自摸3 + 暗杠3 + 金冲锋鸡(3×2=6) + 听牌手中金鸡(1×2=2) + 未听牌包鸡倒赔!"""
    rules = GuiyangRules.preset_standard()
    # 玩家0 自摸平胡(3×3=9) + 暗杠(3×3=9) + 冲锋幺鸡(金鸡 3×2=6 -> c[0]=6)
    # 玩家1 未听牌, 暗手有2张幺鸡(暗牌不包鸡!) + 打出1张横鸡(金鸡 2×2=4 -> 包鸡倒赔其余三家各4!) + 补杠(未听无效)
    # 玩家2 已听牌, 手有1张幺鸡(金鸡 1×2=2 -> c[2]=2)
    # 玩家3 未听牌, 无鸡
    h0 = _c("123m456p789s55p")
    m0 = [Meld(MELD_MENDOU, parse_tile("3m"))]
    h1 = _c("11s258m369p14p")
    m1 = [Meld(MELD_PAPODOU, parse_tile("9m"), from_player=0)]
    h2 = _c("123m456p789s1s")
    m2 = [Meld(MELD_PONG, parse_tile("2m"), from_player=3)]
    h3 = _c("147m258p369s1247m")

    pat0 = evaluate_hand_pattern(h0, m0, rules)
    ev = WinEvent(winner=0, win_tile=parse_tile("5p"), is_zimo=True, from_player=-1, pattern=pat0)

    res = settle_round(
        rules=rules,
        hands=[h0, h1, h2, h3],
        melds_list=[m0, m1, m2, []],
        discards_kept=[[TILE_YAOJI], [TILE_YAOJI], [], []],
        baoting_flags=[False] * 4,
        win_events=[ev],
        flipped_tile=TILE_NINE_BAMBOO,  # 上下鸡翻9条 -> 1条金鸡(×2) & 8条翻鸡(非金)
        ji_tiles=[TILE_YAOJI],
        ji_events=[(0, 3, "冲锋鸡", TILE_YAOJI), (1, 2, "横鸡", TILE_YAOJI)],
    )
    assert sum(res.deltas) == 0
    assert res.gold_yaoji is True
    assert 0 in res.tenpai_players and 2 in res.tenpai_players
    assert 1 in res.burned_players and 3 in res.burned_players
    # 翻9条 -> 8条也成为翻鸡: 玩家0和玩家2各持1张8条 -> c[0]=6+1=7, c[2]=2+1=3, c[1]=0, c[3]=0
    # 玩家0收: 自摸(3×3=9) + 暗杠(3×3=9) + 鸡净胜((7-0)+(7-3)+(7-0)=18) + 玩家1包鸡(+4) = +40!
    assert res.deltas[0] == 40
    # 玩家1付: 自摸(-3) + 暗杠(-3) + 给0鸡(-7) + 给2鸡(-3) + 包鸡横金鸡(-4×3=-12) = -28!
    assert res.deltas[1] == -28


def test_settlement_bidirectional_zeren_and_huangzhuang_baodapai():
    """精确检验: 1) 双向责任鸡溢价(碰家听牌收溢价 vs 未听牌倒赔溢价); 2) 黄庄包大牌面(自摸3+大对子5=8)."""
    rules = GuiyangRules.preset_standard()
    # 1. 黄庄包大牌面: 玩家0听大对子(+5), 其余3家未听 -> 每家赔 3+5 = 8 -> +24
    h0 = _c("111m222p333s44m55p")
    h1 = _c("147m258p369s1247m")
    h2 = _c("147m258p369s1247m")
    h3 = _c("147m258p369s1247m")
    res = settle_round(
        rules=rules,
        hands=[h0, h1, h2, h3],
        melds_list=[[], [], [], []],
        discards_kept=[[], [], [], []],
        baoting_flags=[False] * 4,
        win_events=[],
        flipped_tile=None,
    )
    assert res.is_draw is True
    assert sum(res.deltas) == 0
    assert res.deltas == [24, -8, -8, -8]

    # 2. 双向责任鸡: 玩家1打出冲锋幺鸡(3)被玩家2碰走 -> 若玩家2未听牌, 溢价(3-1=2)反向由2赔给1!
    h_win = _c("123m456p789s234m55p")
    pat = evaluate_hand_pattern(h_win, [], rules)
    ev = WinEvent(winner=0, win_tile=parse_tile("5p"), is_zimo=True, from_player=-1, pattern=pat)
    res_rev = settle_round(
        rules=rules,
        hands=[h_win, _c("147m258p369s1247m"), _c("147m258p369s2m"), _c("147m258p369s1247m")],
        melds_list=[[], [], [Meld(MELD_PONG, TILE_YAOJI, from_player=1)], []],
        discards_kept=[[], [], [], []],
        baoting_flags=[False] * 4,
        win_events=[ev],
        flipped_tile=None,
        ji_tiles=[TILE_YAOJI],
        ji_events=[(1, 3, "冲锋鸡", TILE_YAOJI)],
        claimed_ji=[(1, 2, "冲锋鸡", False, TILE_YAOJI)],
    )
    assert sum(res_rev.deltas) == 0
    assert any(tr.from_player == 2 and tr.to_player == 1 and tr.points == 2 for tr in res_rev.transfers)


def test_legacy_guiyang_settlement_still_works():
    """验证传统旧贵阳规则档 (`preset_guiyang_legacy`) 依然完整可用."""
    rules = GuiyangRules.preset_guiyang_legacy()
    h0 = _c("111m222p333s44m55p")
    h1 = _c("147m258p369s1247m")
    res = settle_round(
        rules=rules,
        hands=[h0, h1, h1, h1],
        melds_list=[[], [], [], []],
        discards_kept=[[], [], [], []],
        baoting_flags=[False] * 4,
        win_events=[],
        flipped_tile=None,
    )
    assert res.deltas == [15, -5, -5, -5]
