"""贵阳麻将 AI 专项博弈智力情景测试 (验证冲锋鸡/龙七对/闷豆/报听/防炮/PIMC+神经融合)."""

from guiyang_mahjong.ai.ev_engine import GuiyangExpertEVAI
from guiyang_mahjong.ai.master_ai import GuiyangMasterAI
from guiyang_mahjong.ai.opponent_model import OpponentModel
from guiyang_mahjong.engine import (
    ACT_BAOTING,
    ACT_DISCARD,
    ACT_MENDOU,
    ACT_PONG,
    ACT_RON,
    ACT_ZIMO,
    Action,
    Observation,
)
from guiyang_mahjong.rules import GuiyangRules
from guiyang_mahjong.scoring import MELD_MENDOU, MELD_PONG, Meld
from guiyang_mahjong.shanten import is_tenpai
from guiyang_mahjong.tiles import (
    COPIES_PER_TILE,
    NUM_TILE_TYPES,
    TILE_YAOJI,
    counts_from_tiles,
    parse_tile,
    parse_tiles,
)


def _make_obs(
    hand_str: str,
    melds_me=None,
    melds_opps=None,
    discards_all=None,
    wall_remaining=44,
    baoting=None,
    chongfeng_yaoji_owner=-1,
    can_baoting=False,
    rules=None,
) -> Observation:
    rules = rules or GuiyangRules.preset_standard()
    hand = counts_from_tiles(parse_tiles(hand_str))
    melds = [melds_me or []] + (melds_opps or [[], [], []])
    discards = discards_all or [[], [], [], []]
    baoting = baoting or [False, False, False, False]

    unseen = [COPIES_PER_TILE] * NUM_TILE_TYPES
    for t, c in enumerate(hand):
        unseen[t] -= c
    for p in range(4):
        for m in melds[p]:
            unseen[m.tile] -= m.tile_count
        for d in discards[p]:
            unseen[d] -= 1
    unseen = [max(0, x) for x in unseen]

    open_used = [0] * NUM_TILE_TYPES
    for m in melds[0]:
        open_used[m.tile] += m.tile_count

    legal = []
    for t in range(NUM_TILE_TYPES):
        if hand[t] == 4 and wall_remaining > 0:
            legal.append(Action(ACT_MENDOU, t))
        if hand[t] > 0:
            legal.append(Action(ACT_DISCARD, t))
            if can_baoting:
                hand[t] -= 1
                if is_tenpai(hand, len(melds[0]), open_used):
                    legal.append(Action(ACT_BAOTING, t))
                hand[t] += 1

    hist = []
    for p in range(4):
        for d in discards[p]:
            hist.append((p, d, False))

    return Observation(
        player=0,
        dealer=0,
        rules=rules,
        phase="self_turn",
        hand=hand,
        melds=melds,
        discards=discards,
        discard_history=hist,
        wall_remaining=wall_remaining,
        turn_number=len(hist),
        baoting=baoting,
        current_player=0,
        last_discard_player=-1,
        last_discard_tile=-1,
        is_after_kong=False,
        is_qianggang_claim=False,
        chongfeng_yaoji_owner=chongfeng_yaoji_owner,
        zeren_yaoji_pair=None,
        chongfeng_wugu_owner=-1,
        zeren_wugu_pair=None,
        legal_actions=legal,
        unseen_counts=unseen,
        passed_tiles=[[], [], [], []],
    )


def test_turn1_seize_chongfeng_yaoji():
    """首巡孤张幺鸡 + 好搭子 -> AI 必须果断打出幺鸡抢冲锋鸡!"""
    # 1s (孤张) + 456s + 234p + 789m + 55p + 88m (14张, 1向听/好形, 丢1s直接听牌且抢冲锋鸡!)
    obs = _make_obs("1s456s234p789m55p88m", wall_remaining=54, chongfeng_yaoji_owner=-1)
    ai = GuiyangExpertEVAI()
    best = ai.choose_action(obs)
    assert best == Action(ACT_DISCARD, TILE_YAOJI), f"首巡应果断抢冲锋幺鸡, 实际选了 {best}"


def test_do_not_break_sequence_for_chongfeng_yaoji():
    """幺鸡在完整 123条 顺子中, 另有真正孤张 9筒 (打9筒立刻听牌, 拆1条倒退到2向听!) -> 绝不拆顺子!"""
    obs = _make_obs(
        "123s456p789m55p22m9p",
        wall_remaining=24,
        chongfeng_yaoji_owner=-1,
    )
    ai = GuiyangExpertEVAI()
    best = ai.choose_action(obs)
    assert best == Action(ACT_DISCARD, parse_tile("9p")), f"应打孤张9筒立刻听牌, 实际选了 {best}"


def test_do_not_mendou_destroy_longqidui():
    """手握龙七对听牌(20番!)时, 绝不能为了6分闷豆暗杠拆毁龙七对!"""
    obs = _make_obs("1111m22m33p44p55s6s9p", wall_remaining=36)
    ai = GuiyangExpertEVAI()
    best = ai.choose_action(obs)
    assert best.kind == ACT_DISCARD and best.tile in (parse_tile("6s"), parse_tile("9p")), (
        f"不应暗杠拆毁龙七对听牌, 实际选了 {best}"
    )


def test_mendou_on_normal_zero_bean_hand():
    """普通无豆手牌凑齐四张相同 -> 必须果断闷豆(+6分 + 解锁平胡通行证 + 补摸)!"""
    obs = _make_obs("1111m234p567s89m5p2s", wall_remaining=42)
    ai = GuiyangExpertEVAI()
    best = ai.choose_action(obs)
    assert best == Action(ACT_MENDOU, parse_tile("1m")), f"无豆普通牌应果断闷豆1万, 实际选了 {best}"


def test_baoting_good_wait_vs_dead_wait():
    """传统旧档起手好两面听牌果断报听(+10番); 绝张空听坚决不报听; 独山首张听牌自动报叫!"""
    ai = GuiyangExpertEVAI()
    legacy = GuiyangRules.preset_guiyang_legacy()
    # 1. 传统旧档好听牌: 234m 456p 789s 55p 67m 9p -> 打 9p 报听 5m/8m (共8张活牌!)
    obs_good = _make_obs("234m456p789s55p67m9p", wall_remaining=55, can_baoting=True, rules=legacy)
    best_good = ai.choose_action(obs_good)
    assert best_good == Action(ACT_BAOTING, parse_tile("9p")), f"8活张好听牌应报听, 实际选了 {best_good}"

    # 2. 传统旧档死听: 0活张不应报听送杀报
    t2m = parse_tile("2m")
    obs_dead = _make_obs(
        "123m456p789s55p13m9p",
        discards_all=[[], [t2m, t2m], [t2m], [t2m]],
        wall_remaining=50,
        can_baoting=True,
        rules=legacy,
    )
    best_dead = ai.choose_action(obs_dead)
    assert best_dead.kind != ACT_BAOTING, f"0活张空听不应报听送杀报, 实际选了 {best_dead}"

    # 3. 独山标准首张打出 9p 立即听牌 -> 自动报叫 (+10鸡)
    obs_dushan_bj = _make_obs("234m456p789s55p67m9p", wall_remaining=55, can_baoting=False)
    best_dj = ai.choose_action(obs_dushan_bj)
    assert best_dj == Action(ACT_DISCARD, parse_tile("9p")), f"独山首巡应打9筒触发自动报叫, 实际选了 {best_dj}"


def test_bayesian_zero_bean_vs_qingyise_danger():
    """贝叶斯读牌: 疑似清一色/报听对手的危险度应远高于早期无豆普通对手."""
    t5m = parse_tile("5m")
    # 对手1: 大量弃筒/条, 零弃万子 + 碰万子 -> 强烈清一色万子信号!
    # 对手2: 仅出2张牌, 无豆无副露
    obs = _make_obs(
        "123s456p789p5m5m2s3s4s",
        melds_opps=[[Meld(MELD_PONG, parse_tile("2m"), 0), Meld(MELD_MENDOU, parse_tile("8m"))], [], []],
        discards_all=[
            [],
            parse_tiles("1p9p2s8s3p7s4p6s"),
            parse_tiles("1s9p"),
            parse_tiles("2p8s"),
        ],
        wall_remaining=24,
    )
    profs = OpponentModel().analyze_all(obs)
    assert profs[1].p_qingyise[2] >= 0.60, f"应识别对手1清一色万子: {profs[1].p_qingyise}"
    assert profs[1].tile_danger_ev[t5m] > profs[2].tile_danger_ev[t5m] * 5.0
    # 5万(对手1清一色花色) 远比 5筒(安全花色) 危险!
    assert profs[1].tile_danger_ev[t5m] > profs[1].tile_danger_ev[parse_tile("5p")] * 3.0


def test_master_ai_full_analysis_pimc():
    """验证 Lv4/Lv5 贵阳棋圣完整五层融合分析 (含双神经网与截断 PIMC 配对推演) 稳定运行."""
    obs = _make_obs("1s456s234p789m55p88m", wall_remaining=40, chongfeng_yaoji_owner=-1)
    ai = GuiyangMasterAI(rollout_budget=10, top_k=3, use_neural=True, use_neural_opp=True, load_tuned=True, max_plies=20)
    an = ai.full_analysis(obs, force_pimc=True)
    assert len(an.evals) > 0
    assert an.pimc_triggered is True
    assert len(an.tile_danger) == 27
    assert len(an.opponents) == 3
    d = an.to_dict()
    assert "actions" in d and "opponents" in d


def test_tsumogiri_and_heterogeneous_bots():
    """验证摸切/手切精确记录以及三大异构风格强敌机器人稳定对局."""
    from guiyang_mahjong.ai.style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot
    from guiyang_mahjong.engine import GuiyangGame

    bots = [RushMeldBot(), BigHandSniperBot(), IronDefenseBot(), GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)]
    game = GuiyangGame(seed=2026)
    while not game.is_finished:
        for p in list(game.active_players()):
            obs = game.get_observation(p)
            game.step(p, bots[p].choose_action(obs))
            if game.is_finished:
                break
    assert game.settlement is not None
    assert sum(game.settlement.deltas) == 0
    assert len(game.tsumogiri_history) == len(game.discard_history)
    # 至少既有摸切又有手切记录
    flags = [wt for (_, _, _, wt) in game.tsumogiri_history]
    assert any(not f for f in flags)


def test_disciplined_high_prob_big_hand_greed():
    """验证有纪律的高概率大牌贪牌: 清一色保花色、龙七对不误暗杠、听牌免费转大对, 且残局绝不乱拆听."""
    ai = GuiyangExpertEVAI(use_neural_opp=False, load_tuned=True)

    # 1. 早巡 11 张万子清一色 (1向听): 应果断弃客花 8条, 不拆万子!
    obs_qys = _make_obs("11234568899m45p8s", wall_remaining=42)
    best_qys = ai.choose_action(obs_qys)
    assert best_qys == Action(ACT_DISCARD, parse_tile("8s")), f"11张万子清一色应弃8条, 实际选了 {best_qys}"

    # 2. 5对带龙七对 (1向听, 4张1万): 不应暗杠毁牌, 应保留龙七对!
    obs_lqd = _make_obs("1111m33m55p77s2s6p89m", wall_remaining=38)
    best_lqd = ai.choose_action(obs_lqd)
    assert best_lqd.kind == ACT_DISCARD and best_lqd.tile in (
        parse_tile("2s"),
        parse_tile("6p"),
        parse_tile("8m"),
        parse_tile("9m"),
    ), f"5对带龙七对不应暗杠1万, 实际选了 {best_lqd}"

    # 3. 2副露听牌零风险免费升级: 33445567万 应打7万留3活对(可碰转大对子), 而非拆3万成纯平胡!
    obs_fr = _make_obs(
        "33445567m",
        melds_me=[Meld(MELD_PONG, parse_tile("3p"), 2), Meld(MELD_PONG, parse_tile("9p"), 3)],
        wall_remaining=24,
    )
    obs_fr.first_discard_done = [True, True, True, True]
    best_fr = ai.choose_action(obs_fr)
    assert best_fr == Action(ACT_DISCARD, parse_tile("7m")), f"2副露应打7万保留可碰转大对听牌, 实际选了 {best_fr}"

    # 4. 铁律: 残局已可听牌绝不乱退向听!
    obs_end = _make_obs("11234567889m456p", wall_remaining=10)
    best_end = ai.choose_action(obs_end)
    assert best_end.kind == ACT_DISCARD and best_end.tile in (
        parse_tile("8m"),
        parse_tile("9m"),
        parse_tile("2m"),
        parse_tile("5m"),
    ), f"残局应立即保听牌, 实际选了 {best_end}"
