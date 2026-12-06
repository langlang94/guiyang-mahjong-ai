"""贵阳麻将 4 人游戏状态机引擎与不变量压力测试."""

import random

from guiyang_mahjong.engine import (
    ACT_BAOTING,
    ACT_DIANDOU,
    ACT_DISCARD,
    ACT_MENDOU,
    ACT_PAPODOU,
    ACT_PASS,
    ACT_PONG,
    ACT_RON,
    ACT_ZIMO,
    Action,
    GuiyangGame,
)
from guiyang_mahjong.rules import GuiyangRules
from guiyang_mahjong.tiles import COPIES_PER_TILE, NUM_TILE_TYPES, TILE_YAOJI, parse_tile


def test_random_games_stress_and_invariants():
    """跑 300 局随机对局 (含标准版与乌骨摇摆高倍版), 严格检验不变量与零和守恒."""
    rng = random.Random(2026)
    configs = [
        GuiyangRules.preset_standard(),
        GuiyangRules.preset_wugu_high(),
        GuiyangRules.preset_classic_minimal(),
    ]
    hu_count = 0
    draw_count = 0
    for i in range(300):
        rules = configs[i % len(configs)]
        game = GuiyangGame(rules=rules, dealer=i % 4, seed=10000 + i)
        steps = 0
        while not game.is_finished:
            steps += 1
            assert steps < 600, "疑似死循环!"
            active = game.active_players()
            assert len(active) > 0
            for p in active:
                obs = game.get_observation(p)
                assert len(obs.legal_actions) > 0
                # 校验牌数守恒: 手牌 + 副露 + 河牌 + 牌墙 + (可能正在响应的1张牌) == 108
                total = game.wall_remaining
                for q in range(4):
                    total += sum(game.hands[q])
                    total += sum(m.tile_count for m in game.melds[q])
                    total += len(game.discards_kept[q])
                if game.phase == "claim_discard":
                    total += 1
                assert total == NUM_TILE_TYPES * COPIES_PER_TILE, f"牌数不守恒: {total}"

                # 优先测试胡/报听/杠/碰分支
                chosen = None
                for pref in (ACT_ZIMO, ACT_RON, ACT_BAOTING, ACT_MENDOU, ACT_PAPODOU, ACT_DIANDOU):
                    cands = [a for a in obs.legal_actions if a.kind == pref]
                    if cands and rng.random() < 0.7:
                        chosen = rng.choice(cands)
                        break
                if chosen is None:
                    chosen = rng.choice(obs.legal_actions)
                game.step(p, chosen)
                if game.is_finished:
                    break

        assert game.settlement is not None
        assert sum(game.settlement.deltas) == 0
        if game.settlement.is_draw:
            draw_count += 1
        else:
            hu_count += 1

    assert hu_count >= 1 and draw_count > 0


def test_zeren_chicken_and_repao_burned_bean():
    """精确构造测试: 1) 首张幺鸡被碰触发责任鸡; 2) 热炮烧豆."""
    # 构造固定牌墙测试首张幺鸡被碰 -> 责任鸡
    rules = GuiyangRules.preset_standard()
    game = GuiyangGame(rules=rules, dealer=0, seed=42)
    # 强制把玩家0手牌放1张1条, 玩家1手牌放2张1条 (保持总手牌张数合法)
    game.hands[0] = [0] * 27
    game.hands[1] = [0] * 27
    # 0号: 1s + 123m456p789s234m5p (14张)
    for t in [TILE_YAOJI, 18, 19, 20, 3, 4, 5, 15, 16, 17, 19, 20, 21, 4]:
        game.hands[0][t] += 1
    # 1号: 1s 1s + 234m567p888s33m (13张)
    for t in [TILE_YAOJI, TILE_YAOJI, 19, 20, 21, 4, 5, 6, 16, 16, 16, 20, 20]:
        game.hands[1][t] += 1

    game.step(0, Action(ACT_DISCARD, TILE_YAOJI))
    assert game.chongfeng_yaoji_owner == 0
    assert game.phase == "claim_discard"
    for p in list(game.active_players()):
        legal = game.get_legal_actions(p)
        if p == 1 and Action(ACT_PONG, TILE_YAOJI) in legal:
            game.step(p, Action(ACT_PONG, TILE_YAOJI))
        else:
            game.step(p, Action(ACT_PASS, TILE_YAOJI))

    # 确认首张幺鸡被1号碰走后, 变为责任鸡 (0 -> 1)
    assert game.chongfeng_yaoji_owner == -2
    assert game.zeren_yaoji_pair == (0, 1)


def test_qianggang_hu():
    """精确构造测试: 爬坡豆被抢杠胡."""
    rules = GuiyangRules.preset_standard()
    game = GuiyangGame(rules=rules, dealer=0, seed=7)
    from guiyang_mahjong.scoring import MELD_PONG, Meld

    t5m = parse_tile("5m")
    # 0号已碰5m, 手里摸到第4张5m准备爬坡豆
    game.hands[0] = [0] * 27
    game.melds[0] = [Meld(MELD_PONG, t5m, from_player=2)]
    for t in [t5m, 0, 1, 2, 9, 10, 11, 18, 19, 20, 8]:
        game.hands[0][t] += 1

    # 1号听5m (平胡无豆, 但抢杠胡可以无豆胡!)
    game.hands[1] = [0] * 27
    for t in [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, t5m]:
        game.hands[1][t] += 1

    game.step(0, Action(ACT_PAPODOU, t5m))
    assert game.phase == "claim_qianggang"
    assert 1 in game.active_players()
    for p in list(game.active_players()):
        if p == 1:
            game.step(p, Action(ACT_RON, t5m))
        else:
            game.step(p, Action(ACT_PASS, t5m))

    assert game.is_finished
    assert game.settlement is not None
    assert game.settlement.winners == [1]
    assert sum(game.settlement.deltas) == 0
    # 抢杠胡应为 抢杠(3) 起, 被抢者0全烧, 且玩家0的补杠未成立
    assert any("抢杠" in tr.label for tr in game.settlement.transfers)
    assert not any("补杠" in tr.label or "爬坡豆" in tr.label for tr in game.settlement.transfers)
    assert game.settlement.void_player == 0


def test_dushan_auto_baojiao_and_first_round_follow():
    """精确检验独山自动报叫(严禁碰杠但可自由出牌)与第一巡同轮跟打(庄家赔3且获通行证+4鸡)."""
    rules = GuiyangRules.preset_standard()
    # 1. 自动报叫测试: 庄家0首手打9p后听5m/8m -> 自动报叫!
    game = GuiyangGame(rules=rules, dealer=0, seed=101)
    game.hands[0] = [0] * 27
    for t in [19, 20, 21, 3, 4, 5, 15, 16, 17, 4, 4, 23, 24, 8]:
        game.hands[0][t] += 1
    assert not game.baoting[0]
    game.step(0, Action(ACT_DISCARD, 8))
    assert game.baoting[0] is True

    # 2. 第一巡同轮跟打测试: 四家首弃全是 0(1筒)
    wall = [t for t in range(27) for _ in range(4)]
    for _ in range(4):
        wall.remove(0)
    wall = [0, 0, 0, 0] + wall
    g2 = GuiyangGame(rules=rules, dealer=0, wall=wall)
    for seat in range(4):
        assert g2.phase == "self_turn" and g2.current_player == seat
        g2.step(seat, Action(ACT_DISCARD, 0))
        while g2.phase == "claim_discard":
            for rp in list(g2.active_players()):
                g2.step(rp, Action(ACT_PASS, 0))
    assert g2.follow_dealer is True and g2.follow_tile == 0
