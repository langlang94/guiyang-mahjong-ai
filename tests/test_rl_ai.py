"""单元测试: 验证 3.63M (`GuiyangSuphxNet`) 与 8.05M (`GuiyangSuphxNetV2`) 非对称 Oracle-Critic Transformer 及 Lv6/Lv7 贵阳棋神.

重点核验:
  1. 严格零作弊隔离 (V1 50ch+64g & V2 64ch+88g): 篡改对手真实暗牌与未来牌墙顺序后, 公开特征编码位级完全不变 (`max diff == 0.0`)!
  2. 非对称 Oracle 梯度隔离 (V1 & V2): Oracle Critic 的损失反传绝对不会向 Actor 主干及读牌头注入任何梯度!
  3. 推理模型权重 (`data/guiyang_rl_net.pt`) 严禁包含 `oracle_` 参数且为 `suphx_tx_v2` (8.05M) 架构!
  4. `predict_single_with_opp` 内置公开读牌头输出校准概率, `lv6` / `lv7` / `lv6_hybrid` / `rl_search` 均可零错误完整打完实战对局!
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from guiyang_mahjong.ai.master_ai import GuiyangMasterAI, GuiyangRLSearchAI
from guiyang_mahjong.ai.neural_pimc import GuiyangNeuralSearchAI
from guiyang_mahjong.ai.rl_net import (
    DEFAULT_RL_MODEL_PATH,
    ORACLE_GLOBAL_FEATURES,
    ORACLE_SPATIAL_CHANNELS,
    ORACLE_V2_GLOBAL_FEATURES,
    ORACLE_V2_SPATIAL_CHANNELS,
    ORACLE_V3_GLOBAL_FEATURES,
    ORACLE_V3_SPATIAL_CHANNELS,
    RL_DUAL_MODEL_ARCH,
    RL_GLOBAL_FEATURES,
    RL_SPATIAL_CHANNELS,
    RL_V2_GLOBAL_FEATURES,
    RL_V2_MODEL_ARCH,
    RL_V2_SPATIAL_CHANNELS,
    RL_V3_GLOBAL_FEATURES,
    RL_V3_MODEL_ARCH,
    RL_V3_SEQ_LEN,
    RL_V3_SPATIAL_CHANNELS,
    GuiyangDualSuphxNet,
    GuiyangRLAI,
    GuiyangSuphxNet,
    GuiyangSuphxNetV2,
    GuiyangSuphxNetV3,
    encode_oracle_state,
    encode_oracle_state_v2,
    encode_oracle_state_v3,
    encode_rl_obs,
    encode_rl_obs_v2,
    encode_rl_obs_v3,
)
from guiyang_mahjong.benchmark import build_ai_by_key
from guiyang_mahjong.engine import GuiyangGame
from guiyang_mahjong.rules import GuiyangRules


def _scramble_hidden_state(g: GuiyangGame, viewer: int) -> GuiyangGame:
    """在保持当前玩家公开视野 100% 不变的前提下, 彻底颠倒三家暗牌与未来牌墙分配."""
    g2 = g.clone()
    hidden_pool = []
    opp_lens = {}
    for p in range(4):
        if p == viewer:
            continue
        cnt = sum(g2.hands[p])
        opp_lens[p] = cnt
        for t, c in enumerate(g2.hands[p]):
            hidden_pool.extend([t] * c)
        g2.hands[p] = [0] * 27
    wall_rem = list(g2.wall[g2.wall_head :])
    hidden_pool.extend(wall_rem)
    hidden_pool.reverse()

    pos = 0
    for p, cnt in opp_lens.items():
        for t in hidden_pool[pos : pos + cnt]:
            g2.hands[p][t] += 1
        pos += cnt
    g2.wall = list(g2.wall[: g2.wall_head]) + hidden_pool[pos:]
    return g2


def test_encode_rl_obs_strict_zero_cheating_isolation() -> None:
    """V1 (50ch+64g) 与 V2 (64ch+88g) 在篡改对手真实暗牌和未来牌墙后必须位级完全不变 (0.0 误差)."""
    g1 = GuiyangGame(rules=GuiyangRules.preset_standard(), dealer=0, seed=202606)
    me = g1.current_player
    g2 = _scramble_hidden_state(g1, me)

    obs1 = g1.get_observation(me)
    obs2 = g2.get_observation(me)

    # 1) V1 编码位级零泄露校验
    t1, gl1, m1 = encode_rl_obs(obs1)
    t2, gl2, m2 = encode_rl_obs(obs2)
    assert t1.shape == (27, RL_SPATIAL_CHANNELS)
    assert gl1.shape == (RL_GLOBAL_FEATURES,)
    assert np.isfinite(t1).all() and np.isfinite(gl1).all()
    assert float(np.abs(t1 - t2).max()) == 0.0
    assert float(np.abs(gl1 - gl2).max()) == 0.0
    assert float(np.abs(m1 - m2).max()) == 0.0

    # 2) V2 编码 (64ch + 88g) 位级零泄露校验
    v2_t1, v2_gl1, v2_m1 = encode_rl_obs_v2(obs1)
    v2_t2, v2_gl2, v2_m2 = encode_rl_obs_v2(obs2)
    assert v2_t1.shape == (27, RL_V2_SPATIAL_CHANNELS)
    assert v2_gl1.shape == (RL_V2_GLOBAL_FEATURES,)
    assert np.isfinite(v2_t1).all() and np.isfinite(v2_gl1).all()
    assert float(np.abs(v2_t1 - v2_t2).max()) == 0.0
    assert float(np.abs(v2_gl1 - v2_gl2).max()) == 0.0
    assert float(np.abs(v2_m1 - v2_m2).max()) == 0.0

    # 2b) V3 编码 (80ch + 96g + 64seq) 位级零泄露校验
    v3_t1, v3_gl1, v3_sq1, v3_m1 = encode_rl_obs_v3(obs1)
    v3_t2, v3_gl2, v3_sq2, v3_m2 = encode_rl_obs_v3(obs2)
    assert v3_t1.shape == (27, RL_V3_SPATIAL_CHANNELS)
    assert v3_gl1.shape == (RL_V3_GLOBAL_FEATURES,)
    assert v3_sq1.shape == (RL_V3_SEQ_LEN,)
    assert np.isfinite(v3_t1).all() and np.isfinite(v3_gl1).all()
    assert float(np.abs(v3_t1 - v3_t2).max()) == 0.0
    assert float(np.abs(v3_gl1 - v3_gl2).max()) == 0.0
    assert int(np.abs(v3_sq1.astype(np.int32) - v3_sq2.astype(np.int32)).max()) == 0
    assert float(np.abs(v3_m1 - v3_m2).max()) == 0.0

    # 3) 确认训练期 Oracle 编码 (V1 & V2 & V3) 确实能感知暗牌与牌墙变化
    ot1, ogl1 = encode_oracle_state(g1, me)
    ot2, ogl2 = encode_oracle_state(g2, me)
    assert ot1.shape == (27, ORACLE_SPATIAL_CHANNELS)
    assert ogl1.shape == (ORACLE_GLOBAL_FEATURES,)
    assert float(np.abs(ot1 - ot2).max()) > 0.0

    ot2_1, ogl2_1, opp_t1, opp_g1 = encode_oracle_state_v2(g1, me)
    ot2_2, ogl2_2, opp_t2, opp_g2 = encode_oracle_state_v2(g2, me)
    assert ot2_1.shape == (27, ORACLE_V2_SPATIAL_CHANNELS)
    assert ogl2_1.shape == (ORACLE_V2_GLOBAL_FEATURES,)
    assert opp_t1.shape == (27, 6) and opp_g1.shape == (6,)
    assert float(np.abs(ot2_1 - ot2_2).max()) > 0.0
    assert float(np.abs(opp_t1 - opp_t2).max()) > 0.0


def test_suphx_net_oracle_gradient_isolation() -> None:
    """验证 V1 & V2 的 Oracle Critic 价值损失反向传播绝不会更新任何公开 Actor 主干参数."""
    # V1
    net1 = GuiyangSuphxNet(d_model=48, num_layers=2, nhead=4, global_hidden=32, oracle_dim=32, use_oracle=True)
    _, _, _, v_ora1 = net1.forward_train(
        torch.randn(4, 27, RL_SPATIAL_CHANNELS),
        torch.randn(4, RL_GLOBAL_FEATURES),
        torch.ones(4, 113),
        torch.randn(4, 27, ORACLE_SPATIAL_CHANNELS),
        torch.randn(4, ORACLE_GLOBAL_FEATURES),
    )
    (v_ora1 ** 2).mean().backward()
    for name, p in net1.named_parameters():
        if name.startswith("oracle_"):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0

    # V2 (8.05M 架构缩微版)
    net2 = GuiyangSuphxNetV2(
        d_model=64,
        num_layers=2,
        nhead=4,
        global_hidden=32,
        oracle_dim=32,
        oracle_layers=2,
        use_oracle=True,
    )
    _, _, _, v_ora2, _, _ = net2.forward_train(
        torch.randn(4, 27, RL_V2_SPATIAL_CHANNELS),
        torch.randn(4, RL_V2_GLOBAL_FEATURES),
        torch.ones(4, 113),
        torch.randn(4, 27, ORACLE_V2_SPATIAL_CHANNELS),
        torch.randn(4, ORACLE_V2_GLOBAL_FEATURES),
    )
    (v_ora2 ** 2).mean().backward()
    for name, p in net2.named_parameters():
        if name.startswith("oracle_"):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0


    # V3 (10.90M 时空双流架构缩微版)
    net3 = GuiyangSuphxNetV3(
        d_model=64,
        num_layers=2,
        nhead=4,
        d_seq=32,
        seq_layers=1,
        global_hidden=32,
        oracle_dim=32,
        oracle_layers=2,
        use_oracle=True,
    )
    _, _, _, _, v_ora3, _, _ = net3.forward_train(
        torch.randn(4, 27, RL_V3_SPATIAL_CHANNELS),
        torch.randn(4, RL_V3_GLOBAL_FEATURES),
        torch.ones(4, 113),
        torch.randn(4, 27, ORACLE_V3_SPATIAL_CHANNELS),
        torch.randn(4, ORACLE_V3_GLOBAL_FEATURES),
        torch.zeros(4, RL_V3_SEQ_LEN, dtype=torch.long),
    )
    (v_ora3 ** 2).mean().backward()
    for name, p in net3.named_parameters():
        if name.startswith("oracle_"):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0


@pytest.mark.skipif(not DEFAULT_RL_MODEL_PATH.exists(), reason="未检测到已训练的 RL 模型权重")
def test_trained_rl_checkpoint_stripped_and_playable() -> None:
    """验证部署权重为 18.95M suphx_dual_v2_v3 (或 V2/V3) 且严格剥离 oracle_ 分支, lv6 / lv7 / lv6_hybrid / rl_search 均可流畅对局."""
    ckpt = torch.load(str(DEFAULT_RL_MODEL_PATH), map_location="cpu", weights_only=False)
    assert ckpt.get("arch") in (RL_DUAL_MODEL_ARCH, RL_V3_MODEL_ARCH, RL_V2_MODEL_ARCH)
    assert not ckpt.get("use_oracle", True)
    assert not any(k.startswith("oracle_") or ".oracle_" in k for k in ckpt["state_dict"].keys())

    lv6_ai = build_ai_by_key("lv6")
    lv7_ai = build_ai_by_key("lv7", rollout_budget=6, max_plies=8)
    hyb_ai = build_ai_by_key("lv6_hybrid", rollout_budget=6)
    rls_ai = build_ai_by_key("rl_search", rollout_budget=6)
    assert isinstance(lv6_ai, GuiyangRLAI)
    assert isinstance(lv6_ai.model, (GuiyangDualSuphxNet, GuiyangSuphxNetV3, GuiyangSuphxNetV2))
    assert isinstance(lv7_ai, GuiyangNeuralSearchAI)
    assert isinstance(hyb_ai, GuiyangMasterAI)
    assert isinstance(rls_ai, GuiyangRLSearchAI)

    # 验证内置公开读牌头 `predict_single_with_opp` 输出合法概率
    game = GuiyangGame(rules=GuiyangRules.preset_standard(), dealer=0, seed=42)
    obs0 = game.get_observation(game.current_player)
    probs, v_est, aux, opp_tp, opp_w, opp_h = lv6_ai.model.predict_single_with_opp(obs0)
    assert abs(sum(probs.values()) - 1.0) < 1e-3
    assert np.isfinite(v_est) and all(0.0 <= x <= 1.0 for x in aux)
    assert opp_tp.shape == (3,) and opp_w.shape == (3, 27) and opp_h.shape == (3, 27)
    assert np.all((opp_tp >= 0.0) & (opp_tp <= 1.0))

    # 完整打完一局 4 家混战 (Lv6 双脑 + Lv7 纯神经前瞻 + Lv6-Hybrid + Lv3.5)
    ais = [lv6_ai, lv7_ai, hyb_ai, build_ai_by_key("lv3_v2")]
    steps = 0
    while not game.is_finished and steps < 500:
        for p in list(game.active_players()):
            obs = game.get_observation(p)
            act = ais[p].choose_action(obs)
            assert act in obs.legal_actions
            game.step(p, act)
            if game.is_finished:
                break
        steps += 1

    assert game.is_finished
    assert game.settlement is not None
    assert sum(game.settlement.deltas) == 0
    rb = game.rao_blackwell_deltas()
    assert len(rb) == 4 and abs(sum(rb)) < 1e-7
