import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import time
import single as sim


# -------------------------
# Configurable experiment grid
# -------------------------
OUTDIR = "results"
VISDIR = "visuals"
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(VISDIR, exist_ok=True)

GRID = {
    "link_rate_mbps": [50.0, 20.0, 10.0],   # baseline and lower capacities
    "base_RTT_ms": [10.0, 50.0, 200.0],     # low, medium, high RTT
    "queue_capacity_packets": [10, 100, 1000]  # small, medium, large buffers
}
VARIANTS = ["default", "slow_start", "adaptive"]
REPEATS = 8  # independent runs per grid point
SIM_TIME_S = 30.0  # per-phase simulation time (seconds)
STEP_MS = 1.0

# Perturbations: list of dicts describing step-change experiments
# Each entry: (name, pre_params, post_params, t_pre_s)
PERTURBATIONS = [
    {
        "name": "capacity_step_down_50_to_10",
        "pre": {"link_rate_mbps": 50.0},
        "post": {"link_rate_mbps": 10.0},
        "t_pre_s": 10.0,
        "t_post_s": 20.0
    },
    {
        "name": "loss_burst_emulation",
        "pre": {"queue_capacity_packets": 100},
        "post": {"queue_capacity_packets": 1},  # emulate bursty drops by tiny buffer
        "t_pre_s": 10.0,
        "t_post_s": 20.0
    }
]


# -------------------------
# Utility metric functions
# -------------------------
def compute_metrics(result, sim_time_s):
    """Compute per-run metrics from a single run result (no stitching)."""
    summary = result["summary"]
    params = result["params"]
    bytes_delivered = summary["bytes_delivered"]
    avg_throughput_mbps = summary["avg_throughput_mbps"]
    loss_count = summary["loss_count"]
    jain = summary["jain"]
    queue_trace = result["traces"]["queue_trace"]

    # RTT global stats
    lat_global = summary["latency"]["global"]
    metrics = {
        "avg_throughput_mbps_mean": np.mean(avg_throughput_mbps),
        "avg_throughput_per_flow": avg_throughput_mbps.tolist(),
        "bytes_delivered_per_flow": bytes_delivered.tolist(),
        "loss_count_per_flow": loss_count.tolist(),
        "jain": float(jain),
        "queue_p50": float(np.percentile(queue_trace, 50)),
        "queue_p95": float(np.percentile(queue_trace, 95)),
        "queue_p99": float(np.percentile(queue_trace, 99)),
        "lat_mean_ms": lat_global["mean_ms"],
        "lat_p95_ms": lat_global["p95_ms"],
        "lat_p99_ms": lat_global["p99_ms"],
        "lat_samples": lat_global["samples"]
    }
    return metrics

def robustness_score_from_metrics(metrics):
    """Normalize and combine metrics into a single robustness score (0..1)."""
    # Simple normalization heuristics (tunable)
    # Throughput stability: use inverse of coefficient of variation across flows
    thr = np.array(metrics["avg_throughput_per_flow"])
    mean_thr = np.mean(thr) if thr.size>0 else 0.0
    std_thr = np.std(thr) if thr.size>0 else 0.0
    thr_cv = std_thr / mean_thr if mean_thr>0 else 1.0
    thr_stability = max(0.0, 1.0 - thr_cv)  # higher is better

    # Loss resilience: inverse normalized loss count
    loss = np.sum(metrics["loss_count_per_flow"])
    loss_resilience = 1.0 / (1.0 + loss)  # simple decreasing function

    # Latency: use p99 queue as proxy (lower is better)
    p99 = metrics["queue_p99"]
    # normalize assuming p99 in [0, 1000] ms
    lat_score = 1.0 - min(1.0, p99 / 1000.0)

    # Fairness: jain already in [0,1]
    fairness = metrics["jain"]

    # Combine with weights
    score = (0.30 * thr_stability +
             0.25 * loss_resilience +
             0.25 * lat_score +
             0.20 * fairness)
    return float(score)


# -------------------------
# Runner helpers
# -------------------------
def run_single(params, variant, sim_time_s=SIM_TIME_S, collect_raw_rtt=False, rep=None):
    p = params.copy()
    p["sim_time_s"] = sim_time_s
    p["step_ms"] = STEP_MS
    p["collect_raw_rtt"] = collect_raw_rtt
    res = sim.run_simulation(p, cc_variant=variant,
                                     ssthresh_init=300,
                                     adaptive_cfg={"alpha_min":1e-3,"alpha_max":1.0,"alpha_step":1e-4,"loss_window":10},
                                     seed=rep)
    return res

def stitch_two_runs(res_pre, res_post):
    """Concatenate traces and sum bytes_delivered/loss_count. Note: internal CC state is not preserved."""
    traces_pre = res_pre["traces"]
    traces_post = res_post["traces"]
    stitched = {}
    # time arrays
    t_pre = traces_pre["time_s"]
    t_post = traces_post["time_s"] + (t_pre[-1] + (t_pre[1]-t_pre[0]) if len(t_pre)>1 else 0.0)
    stitched_time = np.concatenate([t_pre, t_post])
    stitched["time_s"] = stitched_time
    stitched["cwnd_trace"] = np.concatenate([traces_pre["cwnd_trace"], traces_post["cwnd_trace"]], axis=1)
    stitched["queue_trace"] = np.concatenate([traces_pre["queue_trace"], traces_post["queue_trace"]])
    stitched["throughput_trace_mbps"] = np.concatenate([traces_pre["throughput_trace_mbps"], traces_post["throughput_trace_mbps"]])
    # summary aggregation
    summary = {}
    summary["bytes_delivered"] = res_pre["summary"]["bytes_delivered"] + res_post["summary"]["bytes_delivered"]
    summary["loss_count"] = res_pre["summary"]["loss_count"] + res_post["summary"]["loss_count"]
    # recompute avg throughput over total time
    total_time = (t_pre[-1] - t_pre[0] + (t_pre[1]-t_pre[0]) if len(t_pre)>1 else len(t_pre)) + \
                 (t_post[-1] - t_post[0] + (t_post[1]-t_post[0]) if len(t_post)>1 else len(t_post))
    total_time = float(len(stitched_time) * (STEP_MS/1000.0))
    summary["avg_throughput_mbps"] = (summary["bytes_delivered"] * 8.0 / 1e6) / total_time
    # latency: concatenate raw samples if present
    raw_pre = res_pre.get("raw_rtt_samples", [])
    raw_post = res_post.get("raw_rtt_samples", [])
    raw_all = []
    if raw_pre: raw_all.extend(raw_pre)
    if raw_post: raw_all.extend(raw_post)
    # build stitched result
    stitched_result = {
        "params": res_pre["params"],
        "traces": stitched,
        "summary": {
            "bytes_delivered": summary["bytes_delivered"],
            "loss_count": summary["loss_count"],
            "avg_throughput_mbps": summary["avg_throughput_mbps"],
            "jain": res_pre["summary"]["jain"],  # approximate
            "latency": res_pre["summary"]["latency"]
        },
        "raw_rtt_samples": raw_all
    }
    return stitched_result


# -------------------------
# Main experiment loops
# -------------------------
def run_grid_experiments():
    rows = []
    idx = 0
    for lr in GRID["link_rate_mbps"]:
        for rtt in GRID["base_RTT_ms"]:
            for q in GRID["queue_capacity_packets"]:
                for variant in VARIANTS:
                    for rep in range(REPEATS):
                        params = sim.DEFAULT_PARAMS.copy()
                        params["link_rate_mbps"] = lr
                        params["base_RTT_ms"] = rtt
                        params["queue_capacity_packets"] = q
                        params["N"] = 3
                        params["sim_time_s"] = SIM_TIME_S
                        params["collect_raw_rtt"] = True
                        params["random_loss_prob"] = 1e-3
                        # run
                        res = run_single(params, variant, sim_time_s=SIM_TIME_S, collect_raw_rtt=True, rep=rep+1)
                        metrics = compute_metrics(res, SIM_TIME_S)
                        score = robustness_score_from_metrics(metrics)
                        row = {
                            "grid_id": idx,
                            "variant": variant,
                            "link_rate_mbps": lr,
                            "base_RTT_ms": rtt,
                            "queue_capacity_packets": q,
                            "repeat": rep,
                            "robustness_score": score,
                            **metrics
                        }
                        rows.append(row)
                        # save per-run traces
                        np.savez_compressed(os.path.join(OUTDIR, f"trace_grid_{idx}_{variant}_rep{rep}.npz"),
                                            cwnd=res["traces"]["cwnd_trace"],
                                            queue=res["traces"]["queue_trace"],
                                            throughput=res["traces"]["throughput_trace_mbps"],
                                            time=res["traces"]["time_s"])
                        idx += 1
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(VISDIR, "grid_experiment_summary.csv"), index=False)
    print("Grid experiments complete. Summary saved.")
    return df

def run_perturbation_experiments():
    rows = []
    for p in PERTURBATIONS:
        name = p["name"]
        for variant in VARIANTS:
            for rep in range(REPEATS):
                # pre-phase
                params_pre = sim.DEFAULT_PARAMS.copy()
                params_pre.update(p["pre"])
                params_pre["sim_time_s"] = p["t_pre_s"]
                params_pre["collect_raw_rtt"] = True
                res_pre = run_single(params_pre, variant, sim_time_s=p["t_pre_s"], collect_raw_rtt=True)
                # post-phase
                params_post = sim.DEFAULT_PARAMS.copy()
                params_post.update(p["post"])
                params_post["sim_time_s"] = p["t_post_s"]
                params_post["collect_raw_rtt"] = True
                res_post = run_single(params_post, variant, sim_time_s=p["t_post_s"], collect_raw_rtt=True)
                stitched = stitch_two_runs(res_pre, res_post)
                metrics = compute_metrics(stitched, p["t_pre_s"] + p["t_post_s"])
                score = robustness_score_from_metrics(metrics)
                row = {
                    "perturbation": name,
                    "variant": variant,
                    "repeat": rep,
                    "robustness_score": score,
                    **metrics
                }
                rows.append(row)
                np.savez_compressed(os.path.join(OUTDIR, f"pert_{name}_{variant}_rep{rep}.npz"),
                                    cwnd=stitched["traces"]["cwnd_trace"],
                                    queue=stitched["traces"]["queue_trace"],
                                    throughput=stitched["traces"]["throughput_trace_mbps"],
                                    time=stitched["traces"]["time_s"])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(VISDIR, "perturbation_experiment_summary.csv"), index=False)
    print("Perturbation experiments complete. Summary saved.")
    return df


# -------------------------
# Quick plotting helpers
# -------------------------
def plot_robustness_summary(df, outpath):
    plt.figure(figsize=(8,5))
    for v in df['variant'].unique():
        sub = df[df['variant']==v]
        plt.plot(sorted(sub['robustness_score']), label=v)
    plt.xlabel("Sorted runs")
    plt.ylabel("Robustness score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


# -------------------------
# Entry point
# -------------------------
if __name__ == "__main__":
    t0 = time.time()
    print("Starting grid experiments...")
    df_grid = run_grid_experiments()
    print("Starting perturbation experiments...")
    df_pert = run_perturbation_experiments()
    plot_robustness_summary(df_grid, os.path.join(VISDIR, "robustness_grid_summary.png"))
    plot_robustness_summary(df_pert, os.path.join(VISDIR, "robustness_pert_summary.png"))
    print("All experiments finished in {:.1f}s".format(time.time()-t0))