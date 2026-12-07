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
    p_bench.add_argument("--subject", default="lv6", help="测试 AI: lv6/lv7/lv6_hybrid/lv5_fast/lv4/lv3_v2/lv3/lv2/lv1")
    p_bench.add_argument("--opponent", default="lv3_v2", help="对手 AI: lv1/lv2/lv3/lv3_v2/lv5_fast/lv6/rush/sniper/iron")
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

    p_rl = sub.add_parser("train-rl", help="GPU (ROCm/CUDA) 两阶段 Suphx 非对称 Oracle-Critic / Rao-Blackwell CRN-LOO-GRPO 深度强化学习训练")
    p_rl.add_argument("--arch", choices=["v3_grpo", "v3", "v2", "v1"], default="v3_grpo", help="v3_grpo=10.90M V7 RB-GRPO (默认), v3=10.90M V6, v2=8.05M Suphx-V2, v1=3.63M Suphx-V1")
    p_rl.add_argument("--stage", choices=["distill", "ppo", "all"], default="all")
    p_rl.add_argument("--distill-games", type=int, default=12000)
    p_rl.add_argument("--distill-epochs", type=int, default=9)
    p_rl.add_argument("--ppo-iters", type=int, default=64)
    p_rl.add_argument("--ppo-games-per-iter", type=int, default=1800)
    p_rl.add_argument("--eval-walls", type=int, default=200)
    p_rl.add_argument("--workers", type=int, default=6)
    p_rl.add_argument("--init-ckpt", type=str, default="")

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
    elif cmd == "train-rl":
        from pathlib import Path
        if args.arch == "v3_grpo":
            from guiyang_mahjong.ai.rl_trainer_v7 import CKPT_DIR, train_stage1_v7_rb, train_stage2_v7_rb_grpo
            if args.stage in ("distill", "all"):
                train_stage1_v7_rb(
                    num_games=args.distill_games,
                    epochs=args.distill_epochs,
                    workers=min(args.workers, 6),
                )
            if args.stage in ("ppo", "all"):
                init_p = Path(args.init_ckpt) if args.init_ckpt else (CKPT_DIR / "v7_11m_stage1.pt")
                train_stage2_v7_rb_grpo(
                    init_ckpt=init_p,
                    num_iters=args.ppo_iters,
                    groups_per_iter=max(64, args.ppo_games_per_iter // 4),
                    workers=min(args.workers, 6),
                    eval_walls=args.eval_walls,
                )
        elif args.arch == "v3":
            from guiyang_mahjong.ai.rl_trainer_v3 import CKPT_DIR, train_stage1_v3, train_stage2_ppo_v3
            if args.stage in ("distill", "all"):
                train_stage1_v3(
                    num_games=args.distill_games,
                    epochs=args.distill_epochs,
                    workers=min(args.workers, 6),
                )
            if args.stage in ("ppo", "all"):
                init_p = Path(args.init_ckpt) if args.init_ckpt else (CKPT_DIR / "v6_11m_stage1.pt")
                train_stage2_ppo_v3(
                    init_ckpt=init_p,
                    num_iters=args.ppo_iters,
                    games_per_iter=args.ppo_games_per_iter,
                    workers=min(args.workers, 6),
                    eval_walls=args.eval_walls,
                )
        elif args.arch == "v2":
            from guiyang_mahjong.ai.rl_trainer_v2 import CKPT_DIR, train_stage1_v2, train_stage2_ppo_v2
            if args.stage in ("distill", "all"):
                train_stage1_v2(
                    num_games=args.distill_games,
                    epochs=args.distill_epochs,
                    workers=min(args.workers, 6),
                )
            if args.stage in ("ppo", "all"):
                init_p = Path(args.init_ckpt) if args.init_ckpt else (CKPT_DIR / "v3_8m_stage1.pt")
                train_stage2_ppo_v2(
                    init_ckpt=init_p,
                    num_iters=args.ppo_iters,
                    games_per_iter=args.ppo_games_per_iter,
                    workers=min(args.workers, 6),
                    eval_walls=args.eval_walls,
                )
        else:
            from guiyang_mahjong.ai.rl_trainer import CKPT_DIR, train_stage1_distill, train_stage2_ppo
            if args.stage in ("distill", "all"):
                train_stage1_distill(
                    num_games=args.distill_games,
                    epochs=args.distill_epochs,
                    workers=args.workers,
                )
            if args.stage in ("ppo", "all"):
                init_p = Path(args.init_ckpt) if args.init_ckpt else (CKPT_DIR / "stage1_warmstart.pt")
                train_stage2_ppo(
                    init_ckpt=init_p,
                    num_iters=args.ppo_iters,
                    games_per_iter=args.ppo_games_per_iter,
                    workers=min(args.workers, 6),
                    eval_walls=args.eval_walls,
                )


if __name__ == "__main__":
    main()
