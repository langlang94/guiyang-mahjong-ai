"""贵州捉鸡麻将（独山/贵阳标准口径）完整可配置规则集.

默认 `preset_standard()` 与独山/贵州捉鸡标准规则 (`DushanConfig`) 100% 逐项对齐:
  - 计分单位 = 鸡: 自摸 +3 (三家付), 点炮 +3, 杠上开花 +5 (三家付), 热炮 +5 (放炮者全烧), 抢杠 +3 (被抢者全烧)
  - 牌型叠加: 平胡 0 / 大对子 +5 / 清一色 +10 / 小七对 +10 / 单吊 +10 / 龙七对 +20 / 报叫 +10
  - 首张打出后听牌自动报叫 (严禁碰杠, 可自由换牌打, 他家吃胡报叫家弃牌免通行证)
  - 杠分统一 3 鸡 (明杠点杠者付, 暗杠/补杠三家付, 听牌且未全烧有效)
  - 冲锋鸡(首张打鸡 3) / 横鸡轮(同种首张非冲锋鸡开轮 2, 轮内跟打 2, 再次出牌收口后普通打鸡 1) / 手中副露鸡 1
  - 捉炮鸡 (点炮/热炮鸡牌转归胡牌者全额计分)
  - 双向责任鸡溢价 (碰/杠冲锋或横鸡: 碰杠者终局听牌则打出者赔溢价; 未听牌则碰杠者倒赔打出者!)
  - 上下翻鸡 (默认 both, 非满堂), 金鸡翻倍(×2), 四倍金鸡(开局+结算双重翻幺鸡 ×4)
  - 包鸡倒赔 (有人胡牌结束时, 未听牌且未全烧者对已亮明的打出鸡+副露鸡向其余三家各赔一份)
  - 第一巡同轮跟打 (全场前4手四家首张同牌: 庄家各赔3鸡, 同时获通行证+4只手中鸡)
  - 黄庄包大牌面 (流局不结鸡杠, 未听牌者向听牌者赔 自摸3 + 最大牌型分)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


def normalize_fanji_mode(value: Any, allow_off: bool = True) -> str:
    """将翻鸡模式归一为 'up' | 'down' | 'both' | 'off'."""
    if isinstance(value, bool):
        code = "both" if value else "off"
    elif value is None:
        code = "off"
    else:
        s = str(value).strip()
        cn_map = {"上鸡": "up", "下鸡": "down", "上下鸡": "both", "关闭": "off"}
        code = cn_map.get(s, s.lower())
    if code not in ("up", "down", "both", "off"):
        code = "off"
    if code == "off" and not allow_off:
        code = "both"
    return code


@dataclass(frozen=True)
class GuiyangRules:
    """贵州捉鸡麻将完整规则配置 (默认 100% 对齐独山标准规则, 同时兼容传统贵阳变体)."""

    # 主规则模式: True = 独山/贵州标准捉鸡口径 (默认); False = 传统贵阳旧档口径
    dushan_mode: bool = True

    # 基础分与封顶
    base_score: int = 1
    max_fan_cap: int = 0  # 0 表示不封顶

    # 通行证 / 过水 / 一炮多响
    pinghu_ron_needs_bean: bool = True
    guoshou_hu: bool = True       # Dushan 模式下按单张过水 (pass_lock), 热炮无视过水
    allow_multi_ron: bool = True

    # 牌型分值 (独山为叠加制: 清一色+大对子=15, 清一色+七对=20, 清一色+单吊=20, 清一色+龙七对=30)
    fan_pinghu: int = 0
    fan_daduizi: int = 5          # 大对子 (对对胡)
    fan_qingyise: int = 10        # 清一色
    fan_qidui: int = 10           # 小七对
    fan_dandiao: int = 10         # 独钓 / 单吊 (4副露单吊将, 与大对子互斥)
    fan_qingdadui: int = 15       # 清大对 (传统旧档查表用)
    fan_qingdandiao: int = 20     # 清单吊 (传统旧档查表用)
    fan_longqidui: int = 20       # 龙七对
    fan_qingqidui: int = 20       # 清七对 (传统旧档查表用)
    fan_qinglongbei: int = 30     # 清龙背 (传统旧档查表用)
    fan_extra_dragon: int = 0     # 传统旧档每多一条龙额外加番 (独山口径为 0)
    strict_longqidui_win_tile: bool = True  # 点炮龙七对须胡牌张补成第四张

    # 独山胡牌方式底分 (单位: 鸡)
    zi_mo_base: int = 3           # 自摸 (三家各付 3)
    dian_pao_base: int = 3        # 点炮 (放炮者独付 3)
    gang_kai_base: int = 5        # 杠上开花 (三家各付 5)
    gang_pao_base: int = 5        # 热炮 / 杠上炮 (放炮者独付 5 且鸡杠全烧)
    rob_kong_base: int = 3        # 抢杠胡 (被抢者独付 3 且鸡杠全烧)

    # 传统旧档胡法加番 (仅 dushan_mode=False 生效)
    zimo_bonus: int = 1
    gangshanghua_bonus: int = 3
    qianggang_bonus: int = 3
    repao_bonus: int = 3
    tianhu_bonus: int = 0
    dihu_bonus: int = 0

    # 报叫 (独山默认首张打出后听牌自动报叫; 严禁碰杠但可自由出牌; 无杀报罚分)
    enable_baoting: bool = True
    baojiao_auto: bool = True
    baoting_bonus: int = 10       # 报叫胡牌额外 +10
    shabao_penalty: int = 0       # 独山口径为 0 (传统旧档为 10)

    # 杠分 (独山统一为 3 鸡)
    bean_mendou: int = 3          # 暗杠 (闷豆): 其余三家各付 3
    bean_papodou: int = 3         # 补杠 (爬坡豆): 其余三家各付 3
    bean_diandou: int = 3         # 明杠 (点豆): 点杠者独付 3

    # 翻鸡与固定鸡配置
    enable_flipped_chicken: bool = True
    jiesuan_fanji: str = "both"   # 结算翻鸡: "both"(上下鸡) | "up"(上鸡) | "down"(下鸡) | "off"
    kaiju_fanji: str = "off"      # 开局翻鸡: "off"(关闭) | "up" | "down" | "both"
    enable_yaobai_chicken: bool = True    # 兼容字段: 与 jiesuan_fanji="both" 联动
    enable_wugu_chicken: bool = False     # 追加八筒(乌骨鸡)为本局固定鸡种
    extra_ji: Tuple[int, ...] = ()        # 手动追加固定鸡牌种 (0..26)
    enable_mantang_chicken: bool = False  # 满堂鸡 (翻鸡牌打在牌河也计入持有, 独山默认关)
    enable_chongfeng_chicken: bool = True
    enable_zeren_chicken: bool = True

    # 鸡分值表 (独山单位: 鸡)
    ji_hold: int = 1              # 手中/副露鸡每张
    ji_discard_plain: int = 1     # 打出的普通鸡每张
    ji_chongfeng: int = 3         # 冲锋鸡 (自己第一张打出的鸡牌)
    ji_heng: int = 2              # 横鸡 (同种首张非冲锋鸡及同轮跟打)
    ji_fanji: int = 1             # 翻鸡牌每张
    chicken_normal_val: int = 1
    chicken_gold_mult: int = 2    # 金鸡倍率 (四倍金鸡再 ×2)
    chicken_wugu_val: int = 2     # 传统旧档乌骨鸡基础分

    # 包鸡 / 包杠 / 全烧 / 第一巡同轮跟打 / 黄庄包大牌面
    end_baoji: bool = True        # 胡牌局: 未听牌者对已亮明鸡(打出+副露)向其余三家倒赔
    end_baogang: bool = False     # 胡牌局: 未听牌者包杠
    huang_baoji: bool = False     # 黄庄: 未听牌者包鸡
    huang_baogang: bool = False   # 黄庄: 未听牌者包杠
    huang_baodapai: bool = True   # 黄庄: 未听牌者向听牌者赔 自摸分 + 最大牌型分
    first_round_follow: bool = True  # 第一巡同轮跟打
    follow_pay: int = 3           # 同轮跟打庄家赔其余每家
    follow_hold_chickens: int = 4 # 同轮跟打庄家获得 4 只手中鸡 (+通行证)
    full_burn_on_repao_robkong: bool = True  # 热炮放炮者/被抢杠者鸡杠全烧

    # 传统旧档烧鸡查叫兼容字段
    burn_untenpai_on_hu: bool = True
    burn_untenpai_on_draw: bool = True
    draw_settle_chickens_beans: bool = False
    draw_keep_mendou_for_tenpai: bool = False

    def effective_jiesuan_fanji(self) -> str:
        """返回生效的结算翻鸡模式 ('both' | 'up' | 'down' | 'off')."""
        if not self.enable_flipped_chicken:
            return "off"
        mode = normalize_fanji_mode(self.jiesuan_fanji, allow_off=True)
        if mode == "both" and not self.enable_yaobai_chicken:
            return "up"
        return mode

    def effective_kaiju_fanji(self) -> str:
        """返回生效的开局翻鸡模式 ('off' | 'up' | 'down' | 'both')."""
        return normalize_fanji_mode(self.kaiju_fanji, allow_off=True)

    def ji_value_for_tag(self, tag: str) -> int:
        if tag == "冲锋鸡":
            return self.ji_chongfeng
        if tag == "横鸡":
            return self.ji_heng
        return self.ji_discard_plain

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["extra_ji"] = list(self.extra_ji)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuiyangRules":
        valid: Dict[str, Any] = {}
        for k, v in data.items():
            if k not in cls.__dataclass_fields__:
                continue
            if k == "extra_ji":
                valid[k] = tuple(int(x) for x in v) if v is not None else ()
            elif k in ("jiesuan_fanji", "kaiju_fanji"):
                valid[k] = normalize_fanji_mode(v, allow_off=True)
            else:
                valid[k] = v
        # 若调用方显式传了 jiesuan_fanji 但未传 enable_yaobai_chicken, 自动同步
        if "jiesuan_fanji" in valid and "enable_yaobai_chicken" not in valid:
            valid["enable_yaobai_chicken"] = valid["jiesuan_fanji"] == "both"
        if "jiesuan_fanji" in valid and "enable_flipped_chicken" not in valid:
            valid["enable_flipped_chicken"] = valid["jiesuan_fanji"] != "off"
        return cls(**valid)

    @classmethod
    def preset_standard(cls) -> "GuiyangRules":
        """贵州捉鸡标准版 (100% 对齐独山规则 DushanConfig 默认档)."""
        return cls()

    @classmethod
    def preset_wugu_high(cls) -> "GuiyangRules":
        """高倍乌骨满堂爽局版 (独山规则 + 8筒追加鸡 + 满堂鸡)."""
        return cls(
            enable_wugu_chicken=True,
            enable_mantang_chicken=True,
        )

    @classmethod
    def preset_classic_minimal(cls) -> "GuiyangRules":
        """极简上鸡版 (独山规则, 仅翻上鸡, 关闭满堂鸡)."""
        return cls(
            jiesuan_fanji="up",
            enable_yaobai_chicken=False,
            enable_mantang_chicken=False,
        )

    @classmethod
    def preset_guiyang_legacy(cls) -> "GuiyangRules":
        """传统旧贵阳捉鸡规则档 (供历史对比/兼容)."""
        return cls(
            dushan_mode=False,
            fan_pinghu=1,
            fan_extra_dragon=10,
            strict_longqidui_win_tile=False,
            baojiao_auto=False,
            shabao_penalty=10,
            tianhu_bonus=10,
            dihu_bonus=10,
            bean_mendou=2,
            bean_papodou=3,
            bean_diandou=1,
            jiesuan_fanji="up",
            enable_yaobai_chicken=False,
            enable_mantang_chicken=True,
            end_baoji=False,
            first_round_follow=False,
            full_burn_on_repao_robkong=False,
            draw_keep_mendou_for_tenpai=True,
        )
