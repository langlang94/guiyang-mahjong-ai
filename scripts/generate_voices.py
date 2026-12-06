"""批量合成贵阳捉鸡麻将神经网络语音包 (Edge-TTS + FFmpeg 静音裁剪).

用法:
  1) 仅合成原始音频 (需联网):
       python scripts/generate_voices.py --step synthesize
  2) 仅本地 FFmpeg 裁剪静音并压缩为 24kHz 单声道 MP3 (纯离线):
       python scripts/generate_voices.py --step trim
  3) 一步完成:
       python scripts/generate_voices.py --step all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "web" / "assets" / "audio"
RAW_DIR = AUDIO_DIR / "_raw"

VOICES: Dict[str, str] = {
    "female": "zh-CN-XiaoxiaoNeural",
    "male": "zh-CN-YunjianNeural",
}

# (key, text, rate)
CLIPS: List[Tuple[str, str, str]] = [
    # 1. 27 张牌 + 乌骨鸡
    ("tile_1p", "一筒", "+18%"),
    ("tile_2p", "二筒", "+18%"),
    ("tile_3p", "三筒", "+18%"),
    ("tile_4p", "四筒", "+18%"),
    ("tile_5p", "五筒", "+18%"),
    ("tile_6p", "六筒", "+18%"),
    ("tile_7p", "七筒", "+18%"),
    ("tile_8p", "八筒", "+18%"),
    ("tile_9p", "九筒", "+18%"),
    ("tile_1s", "幺鸡", "+18%"),
    ("tile_2s", "二条", "+18%"),
    ("tile_3s", "三条", "+18%"),
    ("tile_4s", "四条", "+18%"),
    ("tile_5s", "五条", "+18%"),
    ("tile_6s", "六条", "+18%"),
    ("tile_7s", "七条", "+18%"),
    ("tile_8s", "八条", "+18%"),
    ("tile_9s", "九条", "+18%"),
    ("tile_1m", "一万", "+18%"),
    ("tile_2m", "二万", "+18%"),
    ("tile_3m", "三万", "+18%"),
    ("tile_4m", "四万", "+18%"),
    ("tile_5m", "五万", "+18%"),
    ("tile_6m", "六万", "+18%"),
    ("tile_7m", "七万", "+18%"),
    ("tile_8m", "八万", "+18%"),
    ("tile_9m", "九万", "+18%"),
    ("tile_8p_wugu", "乌骨鸡", "+14%"),
    # 2. 基础动作与胡牌方式
    ("act_pong", "碰！", "+10%"),
    ("act_minggang", "杠！", "+10%"),
    ("act_angang", "暗杠！", "+12%"),
    ("act_bugang", "补杠！", "+12%"),
    ("act_baojiao", "报叫！", "+12%"),
    ("act_baoting", "报听！", "+12%"),
    ("act_hu", "胡了！", "+10%"),
    ("act_zimo", "自摸！", "+10%"),
    ("act_gangkai", "杠上开花！", "+10%"),
    ("act_qianggang", "抢杠胡！", "+10%"),
    ("act_repao", "热炮！", "+10%"),
    # 3. 贵阳捉鸡专属事件
    ("ji_chongfeng", "冲锋鸡！", "+10%"),
    ("ji_chongfeng_wugu", "冲锋乌骨鸡！", "+10%"),
    ("ji_hengji", "横鸡！", "+10%"),
    ("ji_zeren", "责任鸡！", "+10%"),
    ("ji_follow_dealer", "同轮跟打！", "+10%"),
    ("ji_fanji", "翻鸡咯！", "+8%"),
    ("ji_jinji", "金鸡！", "+10%"),
    ("ji_jinji4", "四倍金鸡！", "+10%"),
    ("ev_baoji", "包鸡咯！", "+8%"),
    ("ev_quanshao", "全烧！", "+10%"),
    ("ev_huangzhuang", "黄庄查叫！", "+8%"),
    # 4. 牌型报幕
    ("pat_pinghu", "平胡", "+10%"),
    ("pat_daduizi", "大对子！", "+8%"),
    ("pat_dandiao", "大单吊！", "+8%"),
    ("pat_qidui", "小七对！", "+8%"),
    ("pat_qingyise", "清一色！", "+8%"),
    ("pat_longqidui", "龙七对！", "+8%"),
    ("pat_qingdadui", "清大对！", "+8%"),
    ("pat_qingdandiao", "清单吊！", "+8%"),
    ("pat_qingqidui", "清七对！", "+8%"),
    ("pat_qinglongbei", "清龙背！", "+8%"),
]


async def _synth_one(sem: asyncio.Semaphore, voice_name: str, text: str, rate: str, dst: Path) -> None:
    import edge_tts

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 800:
        return
    async with sem:
        last_err = None
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice_name, rate=rate)
                await comm.save(str(dst))
                if dst.exists() and dst.stat().st_size > 800:
                    return
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Failed to synthesize {dst.name} ({voice_name}, {text}): {last_err}")


async def run_synthesize(packs: List[str]) -> None:
    sem = asyncio.Semaphore(5)
    tasks = []
    for pack in packs:
        voice_name = VOICES[pack]
        for key, text, rate in CLIPS:
            dst = RAW_DIR / pack / f"{key}.mp3"
            tasks.append(_synth_one(sem, voice_name, text, rate, dst))
    done = 0
    total = len(tasks)
    for coro in asyncio.as_completed(tasks):
        await coro
        done += 1
        if done % 20 == 0 or done == total:
            print(f"[synthesize] {done}/{total} done", flush=True)


def run_trim(packs: List[str], clean_raw: bool = True) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")

    total_bytes = 0
    total_files = 0
    manifest: Dict[str, Dict[str, str]] = {"voices": {}, "clips": {}}
    for key, text, _ in CLIPS:
        manifest["clips"][key] = text

    # 裁剪首尾静音 (保留约 20ms 自然呼吸边缘) + 统一 24kHz 单声道 48kbps
    af = (
        "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-42dB:detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-42dB:detection=peak,"
        "areverse,"
        "apad=pad_dur=0.02"
    )

    for pack in packs:
        manifest["voices"][pack] = VOICES[pack]
        out_dir = AUDIO_DIR / pack
        out_dir.mkdir(parents=True, exist_ok=True)
        for key, _, _ in CLIPS:
            src = RAW_DIR / pack / f"{key}.mp3"
            dst = out_dir / f"{key}.mp3"
            if not src.exists():
                raise FileNotFoundError(f"Missing raw file: {src}")
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-af",
                af,
                "-ac",
                "1",
                "-ar",
                "24000",
                "-b:a",
                "48k",
                str(dst),
            ]
            subprocess.run(cmd, check=True)
            # 若极端短促导致被裁得过小 (<700B), 退回直接转码不裁静音
            if dst.stat().st_size < 700:
                subprocess.run(
                    [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "24000", "-b:a", "48k", str(dst)],
                    check=True,
                )
            total_bytes += dst.stat().st_size
            total_files += 1

    (AUDIO_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if clean_raw and RAW_DIR.exists():
        shutil.rmtree(RAW_DIR, ignore_errors=True)
    print(f"[trim] Done: {total_files} MP3 files, total {total_bytes / 1024:.1f} KB -> {AUDIO_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成贵阳捉鸡麻将语音包")
    parser.add_argument("--step", choices=["synthesize", "trim", "all"], default="all")
    parser.add_argument("--packs", nargs="+", default=list(VOICES.keys()), choices=list(VOICES.keys()))
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    if args.step in ("synthesize", "all"):
        asyncio.run(run_synthesize(args.packs))
    if args.step in ("trim", "all"):
        run_trim(args.packs, clean_raw=not args.keep_raw)


if __name__ == "__main__":
    main()
