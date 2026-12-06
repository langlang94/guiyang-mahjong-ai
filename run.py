"""贵阳捉鸡麻将超强混合 AI —— 一键启动与命令行入口.

用法:
  python run.py serve --port 8765             # 启动桌面级 Web 应用 (实战对战/实时参谋/复盘/天梯)
  python run.py benchmark --walls 100         # 运行多核复式发牌天梯评测
  python run.py train --games 1200 --epochs 20 # 启动多核自博弈训练 PyTorch 策略/价值神经网络
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="贵阳捉鸡麻将超强混合 AI")
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="启动 Web 交互界面与 API 服务")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="服务就绪后自动打开默认浏览器")

    p_bench = sub.add_parser("benchmark", help="运行多核复式发牌天梯评测")
    p_bench.add_argument("--subject", default="lv4_fast", help="测试 AI: lv1/lv2/lv3/lv4_fast/lv4/lv4_ultra")
    p_bench.add_argument("--opponent", default="lv2", help="对手 AI: lv1/lv2/lv3")
    p_bench.add_argument("--walls", type=int, default=60, help="复式牌墙副数 (总对局数 = walls × 4)")
    p_bench.add_argument("--preset", default="standard", choices=["standard", "wugu_high", "classic"])

    p_train = sub.add_parser("train", help="24核并行自博弈训练 PyTorch GuiyangResNet-V2")
    p_train.add_argument("--games", type=int, default=1600)
    p_train.add_argument("--epochs", type=int, default=18)
    p_train.add_argument("--pimc-prob", type=float, default=0.10)
    p_train.add_argument("--pimc-worlds", type=int, default=10)

    p_opp = sub.add_parser("train-opp", help="16核真实暗牌上帝标签训练 OpponentReadNet")
    p_opp.add_argument("--games", type=int, default=2400)
    p_opp.add_argument("--epochs", type=int, default=16)

    p_tune = sub.add_parser("tune", help="24核 SPSA 复式发牌进化调优贵阳博弈参数")
    p_tune.add_argument("--iters", type=int, default=14)
    p_tune.add_argument("--walls", type=int, default=28)
    p_tune.add_argument("--val-walls", type=int, default=80)

    args = parser.parse_args()
    cmd = args.cmd or "serve"

    if cmd == "serve":
        from guiyang_mahjong.server import run_server
        run_server(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8765),
            open_browser=getattr(args, "open", False),
        )
    elif cmd == "benchmark":
        from guiyang_mahjong.benchmark import run_duplicate_benchmark
        from guiyang_mahjong.rules import GuiyangRules
        rules = (
            GuiyangRules.preset_wugu_high()
            if args.preset == "wugu_high"
            else (GuiyangRules.preset_classic_minimal() if args.preset == "classic" else GuiyangRules.preset_standard())
        )
        stats = run_duplicate_benchmark(args.subject, args.opponent, num_walls=args.walls, rules=rules)
        print(stats.format_report())
    elif cmd == "train":
        from guiyang_mahjong.ai.trainer import train_guiyang_net
        train_guiyang_net(
            num_games=args.games,
            epochs=args.epochs,
            use_pimc_prob=args.pimc_prob,
            pimc_worlds=args.pimc_worlds,
            verbose=True,
        )
    elif cmd == "train-opp":
        from guiyang_mahjong.ai.opponent_read_net import train_opponent_read_net
        train_opponent_read_net(num_games=args.games, epochs=args.epochs, verbose=True)
    elif cmd == "tune":
        from guiyang_mahjong.ai.spsa_tuner import run_spsa_tuning
        run_spsa_tuning(iterations=args.iters, walls_per_iter=args.walls, val_walls=args.val_walls, verbose=True)


if __name__ == "__main__":
    main()
