"""Qwen 1.8B 的固定 72 份消融清单、训练入口与原始曲线汇总。"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from .execution import ROOT, ensure_new_output


METHODS = (("A", "online"), ("A", "operator"), ("B", "online"), ("B", "operator"),
           ("C", "segment"), ("D", "segment"))
STEPS = 1_002_240
ROLLOUT = 2304


def matrix_rows():
    rows = []
    for n_envs in (1, 64):
        for entropy in (0.0, 0.2):
            for variant, assignment in METHODS:
                method = f"{variant}-{assignment}" if variant in "AB" else variant
                for seed in (0, 1, 2):
                    entropy_dir = "ent0" if entropy == 0 else "ent0p2"
                    rows.append(dict(index=len(rows), n_envs=n_envs, ent_coef=entropy,
                                     variant=variant, reward_assignment=assignment, method=method, seed=seed,
                                     out=f"{entropy_dir}/env{n_envs}/{method}/seed{seed}"))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_matrix(root):
    with (root / "matrix.csv").open() as stream:
        return list(csv.DictReader(stream))


def prepare(root):
    root = ensure_new_output(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "matrix.csv").exists():
        raise FileExistsError(root / "matrix.csv")
    write_csv(root / "matrix.csv", matrix_rows())
    (root / "workloads.json").write_bytes((ROOT / "configs/qwen18b144_factorial.json").read_bytes())
    (root / "logs").mkdir()
    print(f"Prepared 72 runs in {root}")


def training_args(root, row, margin_seconds=21600):
    return SimpleNamespace(out=root / row["out"], variant=row["variant"], seed=int(row["seed"]),
                           n_envs=int(row["n_envs"]), ent_coef=float(row["ent_coef"]),
                           reward_assignment=row["reward_assignment"], reward_baseline="pd",
                           workloads=root / "workloads.json", fixed_baselines=root / "baselines.json",
                           total_timesteps=None, smoke=False, slurm_resume=True, final_only=True,
                           requeue_margin_seconds=margin_seconds, continue_from=None, recover_checkpoint=None)


def run(root, index, margin_seconds):
    from .train import train
    from .verify_run import verify_run
    args = training_args(root, read_matrix(root)[index], margin_seconds)
    train(args)
    verify_run(args.out, workers=args.n_envs)


def preflight(root):
    from .train import train, write_json
    from .verify_run import verify_run
    from .fixed_baselines import prepare as prepare_baselines
    directory = root / "preflight"
    directory.mkdir(exist_ok=True)
    spec = {"train": [{"prefill_len": 64, "batch": 1, "decode_len": 4},
                      {"prefill_len": 128, "batch": 4, "decode_len": 8}],
            "heldout": [], "max_refresh_interval": 256,
            "training_timesteps": {v: 4608 for v in "ABCD"}, "periodic_evaluations": 2}
    write_json(directory / "workloads.json", spec)
    prepare_baselines(directory / "workloads.json", directory / "baselines.json", workers=2)
    results = []
    for row in matrix_rows():
        if row["seed"] != 0 or row["ent_coef"] != 0.2:
            continue
        args = training_args(directory, row)
        args.smoke = True
        train(args)
        verify_run(args.out, workers=args.n_envs)
        summary = json.loads((args.out / "summary.json").read_text())
        results.append({"out": row["out"], "steps": summary["actual_timesteps"],
                        "training_wall_s": summary["training_wall_s"], "verified": True})
    write_json(directory / "complete.json", {"passed": True, "runs": results})


def benchmark(root, index):
    import multiprocessing as mp
    import time
    from functools import partial
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from .env import PlacementEnv
    from .train import evaluate_workloads, LatencyCallback, write_json

    variant = ("C", "D")[index]
    out = root / "benchmarks" / f"{variant}_env1"
    out.mkdir(parents=True)
    spec = json.loads((root / "workloads.json").read_text())
    baselines = json.loads((root / "baselines.json").read_text())["baselines"]
    normalization = {k: v["all_npu"]["latency_s"] for k, v in baselines.items()}
    reward_normalization = {k: v["prefill_npu_decode_pim"]["latency_s"] for k, v in baselines.items()}
    factory = partial(PlacementEnv, variant=variant, workloads=spec["train"], normalizations=normalization,
                      reward_normalizations=reward_normalization, max_refresh_interval=spec["max_refresh_interval"],
                      checkpoint_episodes=True)
    torch.set_num_threads(1)
    mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.env"])
    env = VecMonitor(SubprocVecEnv([factory], start_method="forkserver"))
    config = json.loads((ROOT / "configs/ppo.json").read_text())
    for key in ("total_timesteps", "eval_freq", "checkpoint_freq"):
        config.pop(key)
    formal_rollout = config["n_steps"]
    config["n_steps"] = min(formal_rollout, 128)
    model = PPO("MlpPolicy", env, **config)
    model.set_logger(configure(str(out), ["csv"]))
    started = time.perf_counter()
    model.learn(config["n_steps"], callback=LatencyCallback("segment"))
    rollout_seconds = time.perf_counter() - started
    model.logger.dump(model.num_timesteps)
    assert model.num_timesteps == config["n_steps"] and model._n_updates == config["n_epochs"]
    eval_env = factory(record_token_times=True)
    started = time.perf_counter()
    # 每种输出长度取配置中最后一项，即最大输入和 batch，给出保守的评估耗时样本。
    evaluation_workloads = list({w["decode_len"]: w for w in spec["train"]}.values())
    evaluation = evaluate_workloads(model, eval_env, evaluation_workloads)
    evaluation_seconds = time.perf_counter() - started
    write_json(out / "benchmark.json", {"passed": True, "variant": variant, "n_envs": 1,
               "actual_timesteps": model.num_timesteps, "training_epochs": model._n_updates,
               "rollout_and_update_s": rollout_seconds, "evaluation_s": evaluation_seconds,
               "formal_rollout_steps": formal_rollout,
               "estimated_formal_rollout_s": rollout_seconds * formal_rollout / config["n_steps"],
               "estimated_full_evaluation_s": evaluation_seconds * len(spec["train"]) / len(evaluation_workloads),
               "training_workloads": len(spec["train"]), "workloads": len(evaluation_workloads),
               "time_over_pd": evaluation["normalized_latency"]})
    model.save(out / "one_update_model")
    eval_env.close()
    env.close()


def loss_rows(out):
    """按训练 epoch 对齐，排除仅记录采样或评估的 dump；保留最后一次更新。"""
    config = json.loads((out / "ppo_config.json").read_text())
    fields = {"loss_native": "train/loss", "policy_loss": "train/policy_gradient_loss",
              "value_loss": "train/value_loss", "entropy_loss": "train/entropy_loss",
              "approx_kl": "train/approx_kl", "clip_fraction": "train/clip_fraction",
              "explained_variance": "train/explained_variance"}
    found = {}
    with (out / "progress.csv").open() as stream:
        for raw in csv.DictReader(stream):
            if not raw.get("train/loss"):
                continue
            epoch = int(float(raw["train/n_updates"]))
            point = {name: float(raw[key]) for name, key in fields.items()}
            point.update(training_epochs=epoch, update=epoch // config["n_epochs"],
                         steps=(epoch // config["n_epochs"]) * config["n_steps"] * config["n_envs"])
            point["loss_update_mean"] = (point["policy_loss"] + config["ent_coef"] * point["entropy_loss"]
                                          + config["vf_coef"] * point["value_loss"])
            if epoch in found and any(found[epoch][k] != v and not (str(found[epoch][k]) == str(v) == "nan")
                                      for k, v in point.items()):
                raise ValueError(f"Conflicting loss records for epoch {epoch}: {out}")
            found[epoch] = point
    return [found[epoch] for epoch in sorted(found)]


def report(root):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = root / "comparison"
    destination.mkdir(exist_ok=True)
    curves, statistics, performance, finals, evaluations = [], [], [], [], []
    series = {}
    for row in read_matrix(root):
        out = root / row["out"]
        summary = json.loads((out / "summary.json").read_text())
        verification = json.loads((out / "verification.json").read_text())
        assert verification["verified"] and summary["actual_timesteps"] == STEPS
        assert summary["reward_baseline"] == "pd" and summary["reward_assignment"] == row["reward_assignment"]
        points = loss_rows(out)
        assert [p["update"] for p in points] == list(range(1, 436)), out
        metadata = {k: row[k] for k in ("index", "method", "variant", "reward_assignment", "ent_coef", "n_envs", "seed")}
        for point in points:
            point["entropy_per_dimension"] = -point["entropy_loss"] / (9 if row["variant"] in "CD" else 1)
            curves.append({**metadata, **point})
        series[row["method"], float(row["ent_coef"]), int(row["n_envs"]), int(row["seed"])] = points
        for metric in ("loss_native", "loss_update_mean", "policy_loss", "value_loss"):
            tail = np.asarray([p[metric] for p in points[-87:]])
            statistics.append({**metadata, "metric": metric, "tail_median": float(np.median(tail)),
                               "tail_std": float(np.std(tail, ddof=1)),
                               "tail_iqr": float(np.percentile(tail, 75) - np.percentile(tail, 25)),
                               "median_update_jump": float(np.median(np.abs(np.diff(tail))))})
        baselines = json.loads((out / "baselines.json").read_text())
        final_rows = []
        for key, value in summary["final"]["workloads"].items():
            baseline = baselines[key]["prefill_npu_decode_pim"]
            item = {**metadata, "workload": key, "prefill_len": value["prefill_len"],
                    "decode_len": value["decode_len"], "batch": value["batch"]}
            for metric in ("latency_s", "prefill_completion_s", "ttft_s", "e2e_s", "tpot_s", "output_tokens_per_s"):
                item[metric] = value[metric]
                item[f"{metric}_over_pd"] = value[metric] / baseline[metric]
            final_rows.append(item)
        assert len(final_rows) == 144
        performance.extend(final_rows)
        finals.append({**metadata, "time_over_pd": float(np.mean([p["latency_s_over_pd"] for p in final_rows])),
                       "ttft_over_pd": float(np.mean([p["ttft_s_over_pd"] for p in final_rows])),
                       "tpot_over_pd": float(np.mean([p["tpot_s_over_pd"] for p in final_rows])),
                       "throughput_over_pd": float(np.mean([p["output_tokens_per_s_over_pd"] for p in final_rows])),
                       "training_wall_s": summary["training_wall_s"],
                       "complete_episodes": summary["complete_episodes"],
                       "complete_requests": summary["complete_requests"]})
        history = json.loads((out / "eval/workloads.json").read_text())
        for stage, steps, epochs, value in [
                ("initial", 0, 0, summary["initial"]),
                *[("periodic", p["timesteps"], p["training_epochs"], p) for p in history],
                ("final", STEPS, summary["training_epochs"], summary["final"])]:
            evaluations.append({**metadata, "stage": stage, "steps": steps, "training_epochs": epochs,
                                "time_over_pd": value["normalized_latency"]})
    for name, rows in (("curve_data", curves), ("loss_statistics", statistics), ("performance", performance),
                       ("final_by_seed", finals), ("evaluation_curve", evaluations)):
        write_csv(destination / f"{name}.csv", rows)

    def figure(name, title, metrics, groups):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for ax, metric in zip(axes.flat, metrics):
            for label, method, entropy, n_envs in groups:
                data = np.asarray([[p[metric] for p in series[method, entropy, n_envs, seed]] for seed in range(3)])
                x = [p["steps"] for p in series[method, entropy, n_envs, 0]]
                line, = ax.plot(x, data.mean(axis=0), label=label, linewidth=1.3)
                for values in data:
                    ax.plot(x, values, color=line.get_color(), alpha=0.15, linewidth=0.5)
                deviation = data.std(axis=0, ddof=1)
                ax.fill_between(x, data.mean(axis=0) - deviation, data.mean(axis=0) + deviation,
                                color=line.get_color(), alpha=0.10)
            ax.set(title=metric, xlabel="Environment steps")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
        fig.suptitle(title)
        fig.tight_layout()
        for extension in ("png", "svg", "pdf"):
            fig.savefig(destination / f"{name}.{extension}", dpi=140)
        plt.close(fig)

    metrics = ("loss_native", "loss_update_mean", "policy_loss", "value_loss")
    diagnostics = ("entropy_per_dimension", "approx_kl", "clip_fraction", "explained_variance")
    methods = list(dict.fromkeys(row["method"] for row in read_matrix(root)))
    for method in methods:
        groups = [(f"entropy={e}, envs={n}", method, e, n) for e in (0.0, 0.2) for n in (1, 64)]
        figure(f"loss_{method}", method, metrics, groups)
        figure(f"diagnostics_{method}", method, diagnostics, groups)
    for entropy in (0.0, 0.2):
        for n_envs in (1, 64):
            for assignment in ("online", "operator"):
                groups = [(v, f"{v}-{assignment}" if v in "AB" else v, entropy, n_envs) for v in "ABCD"]
                figure(f"ABCD_ent{entropy}_env{n_envs}_{assignment}",
                       f"ABCD / {assignment} / entropy={entropy} / envs={n_envs}", metrics, groups)
            for variant in "AB":
                groups = [(a, f"{variant}-{a}", entropy, n_envs) for a in ("online", "operator")]
                figure(f"assignment_{variant}_ent{entropy}_env{n_envs}",
                       f"{variant} reward assignment / entropy={entropy} / envs={n_envs}", metrics, groups)
    lines = ["# Qwen 1.8B：72 份参数实验", "", "全部 72 份达到相同预算并通过原生重载。",
             "", "原始曲线保留全部 435 更新点；细线为各 seed，粗线为均值，阴影为样本标准差。",
             "total loss 为最后 minibatch，loss_update_mean 为分项加权的更新均值。",
             "", "| 策略 | entropy | 环境数 | Final T/PD（均值 ± 标准差） |", "| --- | ---: | ---: | ---: |"]
    for method in methods:
        for entropy in (0.0, 0.2):
            for n_envs in (1, 64):
                values = [r["time_over_pd"] for r in finals if r["method"] == method and
                          float(r["ent_coef"]) == entropy and int(r["n_envs"]) == n_envs]
                lines.append(f"| {method} | {entropy} | {n_envs} | {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f} |")
    lines.extend(["", "末段波动见 loss_statistics.csv，完整性能见 performance.csv。",
                  "指标为训练内、冷启动固定 batch 解析模拟；TTFT 沿用第一轮 decode 完成口径。",
                  "相同步数下 C/D 经历约九倍批次；跨 reward/entropy 的绝对 loss 不作为策略排名。",
                  "训练墙钟包含周期评估和存盘；实际 Slurm 资源用量见作业记录。"])
    (destination / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Completed report: {destination}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "preflight", "benchmark", "run", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--requeue-margin-seconds", type=int, default=21600)
    args = parser.parse_args()
    root = ensure_new_output(args.root)
    if args.stage == "prepare":
        prepare(root)
    elif args.stage == "preflight":
        preflight(root)
    elif args.stage == "benchmark":
        benchmark(root, args.index)
    elif args.stage == "run":
        run(root, args.index, args.requeue_margin_seconds)
    else:
        report(root)


if __name__ == "__main__":
    main()
