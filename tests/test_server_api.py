"""Web 服务端全接口端到端冒烟测试 (实战对战 / 参谋求解 / 复盘 / 评测 / 静态页面)."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from guiyang_mahjong.server import GuiyangHTTPHandler


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _req(base: str, path: str, body=None):
    url = base + path
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    else:
        r = urllib.request.Request(url, method="GET")
    with _OPENER.open(r, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        ctype = resp.headers.get("Content-Type", "")
        return resp.status, ctype, json.loads(raw) if "application/json" in ctype else raw


def test_full_web_api_flow():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), GuiyangHTTPHandler)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. 静态页面与全套 27 张港式麻将 PNG 牌面
        code, ct, html = _req(base, "/")
        assert code == 200 and "贵阳捉鸡神算 AI" in html and "chkRevealAI" in html
        code, _, css = _req(base, "/styles.css")
        assert code == 200 and ".tile-img" in css
        code, _, js = _req(base, "/app.js")
        assert code == 200 and "toggleRevealAI" in js
        for suit_prefix in (10, 20, 30):
            for r in range(1, 10):
                url = f"{base}/assets/tiles/{suit_prefix + r}.png"
                with _OPENER.open(url, timeout=10) as resp:
                    raw = resp.read()
                    assert resp.status == 200
                    assert "image/png" in resp.headers.get("Content-Type", "")
                    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        # 1b. 语音包清单与女声/男声 MP3 静态托管校验
        code, ct_m, manifest = _req(base, "/assets/audio/manifest.json")
        assert code == 200 and "female" in manifest["voices"] and "male" in manifest["voices"]
        assert len(manifest["clips"]) == 60
        for pack in ("female", "male"):
            for key in ("tile_1s", "act_pong", "ji_chongfeng", "pat_qingyise"):
                url = f"{base}/assets/audio/{pack}/{key}.mp3"
                with _OPENER.open(url, timeout=10) as resp:
                    raw = resp.read()
                    assert resp.status == 200
                    assert "audio/mpeg" in resp.headers.get("Content-Type", "")
                    assert len(raw) >= 700

        # 2. 系统信息 (含 Lv5 与双神经网络状态)
        code, _, info = _req(base, "/api/info")
        assert code == 200 and len(info["ai_tiers"]) >= 7
        assert any(t["key"] == "lv5" for t in info["ai_tiers"])

        # 3c. 人机同墙复式对比接口测试 (跑完一局后用同一副牌墙对比 Lv3/Lv5!)
        code, _, g_dup = _req(
            base,
            "/api/game/new",
            {"opp_ai": "lv1", "preset": "standard", "dealer": 0, "show_advisor": False, "seed": 123},
        )
        sid_dup = g_dup["session_id"]
        guard = 0
        while g_dup["state"]["phase"] != "finished" and guard < 80:
            guard += 1
            code, _, g_dup = _req(base, "/api/game/autoplay_step", {"session_id": sid_dup, "show_advisor": False})
            assert code == 200
        assert g_dup["state"]["phase"] == "finished"
        code, _, dup_res = _req(base, "/api/game/duplicate_replay", {"session_id": sid_dup, "ai_key": "lv3_v2"})
        assert code == 200 and dup_res["cumulative"]["rounds"] == 1
        assert "human_delta" in dup_res["current"] and "ai_delta" in dup_res["current"]

        # 3. 开新局 + 透视AI明牌开关即时切换 + AI弃牌决策审计 + AI代打 + 复盘分析
        code, _, g = _req(base, "/api/game/new", {"opp_ai": "lv3", "preset": "standard", "show_advisor": True, "reveal_ai": False, "seed": 42})
        assert code == 200 and g["session_id"]
        sid = g["session_id"]
        # 未开启透视时, 对手暗牌与审计记录应隐藏
        assert g["state"]["players"][1]["hand"] is None
        assert g["ai_audit_history"] is None

        for _ in range(3):
            if g["state"]["phase"] == "finished":
                break
            code, _, g = _req(base, "/api/game/autoplay_step", {"session_id": sid, "show_advisor": True})
            assert code == 200

        # 实时打开透视AI明牌开关 -> 立即暴露三家完整手牌、向听数与弃牌决策 Top4 审计!
        code, _, g_rev = _req(base, "/api/game/reveal", {"session_id": sid, "reveal_ai": True})
        assert code == 200 and g_rev["reveal_ai"] is True
        for opp in (1, 2, 3):
            assert isinstance(g_rev["state"]["players"][opp]["hand"], list)
            assert len(g_rev["state"]["players"][opp]["hand"]) == 27
            assert isinstance(g_rev["state"]["players"][opp]["shanten"], int)
        assert isinstance(g_rev["ai_audit_history"], list) and len(g_rev["ai_audit_history"]) >= 1
        first_audit = g_rev["ai_audit_history"][0]
        assert len(first_audit["hand_before"]) == 27 and len(first_audit["top4"]) >= 1

        # 关闭透视开关 -> 若未终局则重新隐藏暗牌
        if g_rev["state"]["phase"] != "finished":
            code, _, g_hide = _req(base, "/api/game/reveal", {"session_id": sid, "reveal_ai": False})
            assert code == 200 and g_hide["reveal_ai"] is False
            assert g_hide["state"]["players"][1]["hand"] is None
            assert g_hide["ai_audit_history"] is None

        code, _, rep = _req(base, f"/api/game/replay?session_id={sid}")
        assert code == 200 and "accuracy_score" in rep

        # 3b. 顺序单步出牌模式测试 (advance_ai: false -> 玩家立即响应 -> 逐家 /api/game/ai_step 推进!)
        code, _, g_seq = _req(
            base,
            "/api/game/new",
            {"opp_ai": "lv2", "preset": "standard", "dealer": 0, "advance_ai": False, "show_advisor": False, "seed": 77},
        )
        assert code == 200 and g_seq["next_ai_player"] is None and 0 in g_seq["state"]["active_players"]
        sid_seq = g_seq["session_id"]
        first_disc = next(a for a in g_seq["state"]["legal_actions"] if a["kind"] == "discard")
        # 玩家出牌后立即返回 (不等待3家AI), next_ai_player 指向下一个 AI
        code, _, g_after_h = _req(
            base,
            "/api/game/action",
            {"session_id": sid_seq, "kind": "discard", "tile": first_disc["tile"], "advance_ai": False, "show_advisor": False},
        )
        assert code == 200 and g_after_h["new_events"] and len(g_after_h["new_events"][0]["voice_tags"]) >= 1
        assert code == 200
        assert g_after_h["next_ai_player"] in (1, 2, 3)
        # 逐家按顺序推进 AI 直到回到玩家回合或结束
        seen_ai_actors = []
        cur = g_after_h
        for _ in range(12):
            if cur["state"]["phase"] == "finished" or cur["next_ai_player"] is None:
                break
            seen_ai_actors.append(cur["next_ai_player"])
            code, _, cur = _req(base, "/api/game/ai_step", {"session_id": sid_seq})
            assert code == 200
        assert len(seen_ai_actors) >= 1
        assert cur["state"]["phase"] == "finished" or 0 in cur["state"]["active_players"]

        # 4. 手动牌局参谋求解器 (测试混合格式牌串及4个预设场景)
        scenarios = [
            {"hand": "1s456s234p789m55p88m", "wall_remaining": 54, "chongfeng_yaoji_owner": -1, "rollout_worlds": 8},
            {"hand": "223344m 55p 66p 77s 8s 9s", "seen_tiles": "1m9m1p9p", "wall_remaining": 38, "rollout_worlds": 0},
            {"hand": "5m123p456p789s2s", "my_melds": [{"type": "pong", "tile": "5m"}], "wall_remaining": 18, "rollout_worlds": 0},
            {"hand": "123m456p78s222s6p9m9p", "seen_tiles": "1s19m19p28m37p46s258m369p", "wall_remaining": 10, "rollout_worlds": 0},
        ]
        for idx_s, sc in enumerate(scenarios):
            code, _, sol = _req(base, "/api/advisor/solve", sc)
            assert code == 200 and len(sol["analysis"]["actions"]) > 0
            if idx_s == 0:
                # 首巡孤张幺鸡 -> 应推荐打冲锋幺鸡 (tile=9)
                assert sol["analysis"]["actions"][0]["action"]["tile"] == 9

        # 5. 天梯评测接口
        code, _, bench = _req(
            base,
            "/api/arena/benchmark",
            {"subject": "lv3", "opponent": "lv1", "num_walls": 4, "preset": "standard"},
        )
        assert code == 200 and bench["stats"]["total_games"] == 16
    finally:
        srv.shutdown()
        srv.server_close()
