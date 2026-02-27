import copy
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import deque, defaultdict
import csv
from typing import Dict, Any, List


# -------------------------
# Default simulation parameters
# -------------------------
DEFAULT_PARAMS = {
    "N": 3,
    "link_rate_mbps": 50.0,
    "MSS": 1500,
    "queue_capacity_packets": 100,
    "base_RTT_ms": 50,
    "sim_time_s": 60,
    "step_ms": 1,
    "alpha": 1.0,
    "beta": 0.5,
    "collect_raw_rtt": True, # False by default to save memory
    "init_cwnd": 10,
    "random_loss_prob": 0.0 # 0.0 = disabled
}


# -------------------------
# Core variant runner
# -------------------------
def run_simulation(base_params: Dict[str, Any],
                   cc_variant: str = "default",
                   ssthresh_init: int = 1000,
                   adaptive_cfg: Dict[str, float] = None,
                   seed: int = 0) -> Dict[str, Any]:
    """
    Run the simulator with a congestion-control variant.
    Slow-start uses timestamp-based RTT detection: each packet carries its enqueue_time_ms;
    ACKs include that timestamp so the receiver can determine which slow-start window
    the ACK belongs to and detect RTT completion precisely.
    Adaptive variant adjusts alpha based on recent loss rate measured over a sliding window.
    """
    params = copy.deepcopy(base_params)
    rng = np.random.default_rng(seed)
    N = int(params["N"])
    link_rate_mbps = float(params["link_rate_mbps"])
    MSS = int(params["MSS"])
    queue_capacity = int(params["queue_capacity_packets"])
    base_RTT_ms = float(params["base_RTT_ms"])
    sim_time_s = float(params["sim_time_s"])
    step_ms = float(params["step_ms"])
    alpha_default = float(params.get("alpha", 1.0))
    beta = float(params.get("beta", 0.5))
    collect_raw_rtt = bool(params.get("collect_raw_rtt", False))
    init_cwnd = int(params.get("init_cwnd", 10))
    random_loss_prob = float(params.get("random_loss_prob", 0.0))

    if alpha_default < 0:
        raise ValueError("alpha must be non-negative")
    if not (0.0 < beta < 1.0):
        raise ValueError("beta must be in (0, 1)")

    if adaptive_cfg is None:
        adaptive_cfg = {"alpha_min": 0.1, "alpha_max": 3.0, "alpha_step": 0.1, "loss_window": 100}

    # Derived values
    link_rate_pps = (link_rate_mbps * 1e6) / (8.0 * MSS)
    link_rate_pps_per_ms = link_rate_pps / 1000.0
    steps = int(sim_time_s * 1000 / step_ms)

    # State
    # base initial cwnd (packets) with small random jitter per run
    jitter = rng.integers(0, 3, size=N)  # 0..2 packets jitter
    cwnd = np.ones(N, dtype=int) * init_cwnd + jitter
    in_flight = np.zeros(N, dtype=int)
    cwnd_acc = np.zeros(N, dtype=float)
    loss_count = np.zeros(N, dtype=int)
    bytes_delivered = np.zeros(N, dtype=float)

    # queue stores (flow_id, packet_id, enqueue_time_ms)
    queue = deque()
    # acks: map time_ms -> list of (flow_id, packet_id, delivered_bool, send_time_ms)
    acks = defaultdict(list)

    cwnd_trace = np.zeros((N, steps))
    queue_trace = np.zeros(steps)
    throughput_trace_mbps = np.zeros(steps)

    rtt_samples: List[float] = []
    rtt_samples_per_flow: List[List[float]] = [[] for _ in range(N)]

    # Slow-start state (timestamp-based)
    ssthresh = np.ones(N, dtype=int) * ssthresh_init
    in_slow_start = np.ones(N, dtype=bool) if cc_variant == "slow_start" else np.zeros(N, dtype=bool)
    # For each flow we track the send-time that marks the start of the current slow-start window
    ss_window_start_send_time = np.full(N, -1.0, dtype=float)
    # Number of packets that were sent in the window when it started (used to detect when all their ACKs returned)
    ss_window_packet_target = np.zeros(N, dtype=int)
    # Count of ACKs received that belong to the current slow-start window
    ss_window_ack_count = np.zeros(N, dtype=int)

    # Adaptive state
    recent_losses = deque(maxlen=int(adaptive_cfg.get("loss_window", 100)))
    for _ in range(recent_losses.maxlen):
        recent_losses.append(0)
    alpha_per_flow = np.ones(N, dtype=float) * alpha_default

    packet_id_counter = 0
    tx_acc = 0.0

    # Helper to schedule ACK carrying original send timestamp
    def schedule_ack_with_send_time(acks_map, delivery_time_ms, flow_id, packet_id, send_time_ms, steps_local):
        t_del = int(round(delivery_time_ms))
        if 0 <= t_del < steps_local:
            acks_map[t_del].append((flow_id, packet_id, True, send_time_ms))

    # Simulation loop
    for t in range(steps):
        # mark a zero in recent_losses for this step (adaptive)
        if cc_variant == "adaptive":
            if len(recent_losses) < recent_losses.maxlen:
                recent_losses.append(0)
            else:
                recent_losses.append(0)

        # 1) Senders attempt to send up to (cwnd - in_flight) packets
        for f in range(N):
            can_send = cwnd[f] - in_flight[f]
            if can_send <= 0:
                continue
            # If entering a new slow-start window and none started yet, set window start on first send
            for _ in range(can_send):
                packet_id_counter += 1
                send_time_ms = float(t)  # use current simulation ms as send timestamp

                # simulate random packet loss (link errors) before enqueue when enabled
                if random_loss_prob > 0.0 and rng.random() < random_loss_prob:
                    # treat as a loss event (multiplicative decrease)
                    loss_count[f] += 1
                    cwnd[f] = max(1, int(math.floor(cwnd[f] * beta)))
                    if cc_variant == "adaptive" and len(recent_losses) > 0:
                        recent_losses[-1] = 1
                    # do not enqueue this packet
                    continue

                if len(queue) < queue_capacity:
                    queue.append((f, packet_id_counter, send_time_ms))
                    in_flight[f] += 1
                    # If slow-start and no active window, initialize window start and target
                    if cc_variant == "slow_start" and in_slow_start[f]:
                        if ss_window_start_send_time[f] < 0:
                            ss_window_start_send_time[f] = send_time_ms
                            # target is number of packets outstanding at window start (approx cwnd at start)
                            ss_window_packet_target[f] = max(1, cwnd[f])
                            ss_window_ack_count[f] = 0
                else:
                    # tail drop: loss and multiplicative decrease using beta
                    loss_count[f] += 1
                    if cc_variant == "slow_start":
                        ssthresh[f] = max(2, int(math.floor(cwnd[f] * beta)))
                        in_slow_start[f] = False
                        # reset any slow-start window bookkeeping
                        ss_window_start_send_time[f] = -1.0
                        ss_window_packet_target[f] = 0
                        ss_window_ack_count[f] = 0
                    cwnd[f] = max(1, int(math.floor(cwnd[f] * beta)))
                    if cc_variant == "adaptive":
                        if len(recent_losses) > 0:
                            recent_losses[-1] = 1

        # 2) Link transmits up to capacity this ms
        tx_acc += link_rate_pps_per_ms
        tx_allowed = int(math.floor(tx_acc))
        tx_acc -= tx_allowed
        transmitted = 0

        for _ in range(tx_allowed):
            if not queue:
                break
            f, pid, send_time_ms = queue.popleft()
            transmitted += 1
            # approximate queueing delay using remaining queue length
            queueing_ms = (len(queue) / link_rate_pps) * 1000.0 if link_rate_pps > 0 else 0.0
            # schedule ACK arrival at t + rtt_ms but carry original send_time_ms for RTT calc
            rtt_ms_est = base_RTT_ms + queueing_ms
            schedule_ack_with_send_time(acks, t + rtt_ms_est, f, pid, send_time_ms, steps)
            bytes_delivered[f] += MSS

        # 3) Process ACKs scheduled for this ms
        if t in acks:
            for (f, pid, delivered, send_time_ms) in acks[t]:
                if delivered:
                    # compute RTT sample using timestamps: current_time - send_time
                    rtt_ms_sample = float(t) - float(send_time_ms)
                    # optionally record raw RTTs
                    if collect_raw_rtt:
                        rtt_samples.append(rtt_ms_sample)
                        rtt_samples_per_flow[f].append(rtt_ms_sample)
                    # decrement in_flight
                    if in_flight[f] > 0:
                        in_flight[f] -= 1

                    # Slow-start timestamp-based detection
                    if cc_variant == "slow_start" and in_slow_start[f]:
                        # If this ACK's send_time belongs to the current window (>= window start), count it
                        if ss_window_start_send_time[f] >= 0 and send_time_ms >= ss_window_start_send_time[f]:
                            ss_window_ack_count[f] += 1
                        # If we've seen as many ACKs as the target for the window, treat as one RTT completion
                        if ss_window_packet_target[f] > 0 and ss_window_ack_count[f] >= ss_window_packet_target[f]:
                            # double cwnd but cap at ssthresh
                            new_cwnd = min(int(ssthresh[f]), cwnd[f] * 2)
                            cwnd[f] = max(1, new_cwnd)
                            # start a new slow-start window: set start time to current simulation time
                            ss_window_start_send_time[f] = float(t)
                            # set new target to current cwnd (packets to wait for)
                            ss_window_packet_target[f] = max(1, cwnd[f])
                            ss_window_ack_count[f] = 0
                            # if cwnd reached ssthresh, exit slow-start
                            if cwnd[f] >= ssthresh[f]:
                                in_slow_start[f] = False
                                ss_window_start_send_time[f] = -1.0
                                ss_window_packet_target[f] = 0
                                ss_window_ack_count[f] = 0
                                cwnd_acc[f] = 0.0
                    else:
                        # AIMD additive increase using alpha (possibly adaptive)
                        alpha_val = alpha_per_flow[f] if cc_variant == "adaptive" else alpha_default
                        rtt_for_alpha = rtt_ms_sample if (rtt_ms_sample is not None and rtt_ms_sample > 0) else base_RTT_ms
                        alpha_per_ack = alpha_val / max(1.0, rtt_for_alpha)
                        cwnd_acc[f] += alpha_per_ack
                        if cwnd_acc[f] >= 1.0:
                            inc = int(math.floor(cwnd_acc[f]))
                            cwnd[f] += inc
                            cwnd_acc[f] -= inc
                else:
                    pass

        # 4) Adaptive adjustments (periodic)
        if cc_variant == "adaptive":
            loss_window = int(adaptive_cfg.get("loss_window", 100))
            if loss_window <= 0:
                loss_window = 100
            if (t % loss_window) == 0:
                if len(recent_losses) > 0:
                    loss_rate = sum(recent_losses) / len(recent_losses)
                else:
                    loss_rate = 0.0
                threshold = 0.01
                for f in range(N):
                    if loss_rate > threshold:
                        alpha_per_flow[f] = max(adaptive_cfg["alpha_min"], alpha_per_flow[f] * 0.5)
                    else:
                        alpha_per_flow[f] = min(adaptive_cfg["alpha_max"], alpha_per_flow[f] + adaptive_cfg["alpha_step"])
                recent_losses.clear()
                for _ in range(loss_window):
                    recent_losses.append(0)

        # 5) Record traces for this ms
        cwnd_trace[:, t] = cwnd
        queue_trace[t] = len(queue)
        throughput_trace_mbps[t] = (transmitted * MSS * 8) / 1e6

    # Post-simulation summaries
    sim_time = sim_time_s
    avg_throughput_mbps = (bytes_delivered * 8.0 / 1e6) / sim_time
    x = bytes_delivered
    jain = (np.sum(x) ** 2) / (N * np.sum(x ** 2)) if np.sum(x ** 2) > 0 else 1.0
    fraction_queue_nonempty = float(np.mean(queue_trace > 0))
    q99 = float(np.percentile(queue_trace, 99))

    def percentile_safe(arr: List[float], p: float) -> float:
        return float(np.percentile(arr, p)) if len(arr) > 0 else float("nan")

    latency_mean_ms = float(np.mean(rtt_samples)) if rtt_samples else float("nan")
    latency_median_ms = percentile_safe(rtt_samples, 50)
    latency_p95_ms = percentile_safe(rtt_samples, 95)
    latency_p99_ms = percentile_safe(rtt_samples, 99)

    latency_stats_per_flow = []
    for f in range(N):
        samples = rtt_samples_per_flow[f]
        latency_stats_per_flow.append({
            "mean": float(np.mean(samples)) if samples else float("nan"),
            "median": percentile_safe(samples, 50),
            "p95": percentile_safe(samples, 95),
            "p99": percentile_safe(samples, 99),
            "count": len(samples)
        })

    # include seed and random_loss_prob in params for reproducibility
    params["seed"] = seed
    params["random_loss_prob"] = random_loss_prob
    params["init_cwnd"] = init_cwnd

    results = {
        "params": params,
        "traces": {
            "cwnd_trace": cwnd_trace,
            "queue_trace": queue_trace,
            "throughput_trace_mbps": throughput_trace_mbps,
            "time_s": np.arange(steps) * (step_ms / 1000.0)
        },
        "summary": {
            "avg_throughput_mbps": avg_throughput_mbps,
            "bytes_delivered": bytes_delivered,
            "loss_count": loss_count,
            "jain": jain,
            "fraction_queue_nonempty": fraction_queue_nonempty,
            "q99_queue_packets": q99,
            "latency": {
                "global": {
                    "mean_ms": latency_mean_ms,
                    "median_ms": latency_median_ms,
                    "p95_ms": latency_p95_ms,
                    "p99_ms": latency_p99_ms,
                    "samples": len(rtt_samples)
                },
                "per_flow": latency_stats_per_flow
            }
        }
    }

    if collect_raw_rtt:
        results["raw_rtt_samples"] = rtt_samples
        results["raw_rtt_samples_per_flow"] = rtt_samples_per_flow

    return results


# -------------------------
# I/O and plotting helpers
# -------------------------
def save_summary_csv(results: Dict[str, Any], filename: str = "summary_metrics.csv") -> None:
    params = results["params"]
    summary = results["summary"]
    N = int(params["N"])
    avg_throughput_mbps = summary["avg_throughput_mbps"]
    loss_count = summary["loss_count"]
    latency_per_flow = summary["latency"]["per_flow"]

    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "flow", "avg_throughput_mbps", "loss_count",
            "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "latency_p99_ms", "latency_samples"
        ])
        for f in range(N):
            s = latency_per_flow[f]
            writer.writerow([
                f,
                round(avg_throughput_mbps[f], 6),
                int(loss_count[f]),
                round(s["mean"], 6) if not math.isnan(s["mean"]) else "",
                round(s["median"], 6) if not math.isnan(s["median"]) else "",
                round(s["p95"], 6) if not math.isnan(s["p95"]) else "",
                round(s["p99"], 6) if not math.isnan(s["p99"]) else "",
                int(s["count"])
            ])
        writer.writerow(["jain", round(summary["jain"], 6)])
        writer.writerow(["fraction_queue_nonempty", round(summary["fraction_queue_nonempty"], 6)])
        writer.writerow(["q99_queue_packets", summary["q99_queue_packets"]])
        writer.writerow(["alpha", params.get("alpha", "")])
        writer.writerow(["beta", params.get("beta", "")])
        writer.writerow(["seed", params.get("seed", "")])
        writer.writerow(["random_loss_prob", params.get("random_loss_prob", "")])
        lat_global = summary["latency"]["global"]
        writer.writerow(["latency_mean_ms", round(lat_global["mean_ms"], 6) if not math.isnan(lat_global["mean_ms"]) else ""])
        writer.writerow(["latency_median_ms", round(lat_global["median_ms"], 6) if not math.isnan(lat_global["median_ms"]) else ""])
        writer.writerow(["latency_p95_ms", round(lat_global["p95_ms"], 6) if not math.isnan(lat_global["p95_ms"]) else ""])
        writer.writerow(["latency_p99_ms", round(lat_global["p99_ms"], 6) if not math.isnan(lat_global["p99_ms"]) else ""])
        writer.writerow(["latency_samples_global", lat_global["samples"]])


def plot_results(results: Dict[str, Any],
                 cwnd_file: str = "cwnd_trace.png",
                 queue_file: str = "queue_trace.png",
                 throughput_file: str = "throughput_trace.png",
                 queueing_delay_file: str = "queueing_delay_trace.png",
                 latency_cdf_file: str = "latency_cdf.png") -> None:
    traces = results["traces"]
    params = results["params"]
    N = int(params["N"])
    link_rate_mbps = float(params["link_rate_mbps"])
    MSS = int(params["MSS"])
    link_rate_pps = (link_rate_mbps * 1e6) / (8.0 * MSS)

    time_s = traces["time_s"]
    cwnd_trace = traces["cwnd_trace"]
    queue_trace = traces["queue_trace"]
    throughput_trace_mbps = traces["throughput_trace_mbps"]

    # cwnd plot
    plt.figure(figsize=(12, 6))
    for f in range(N):
        plt.plot(time_s, cwnd_trace[f, :], label=f"flow {f} cwnd")
    plt.xlabel("Time (s)")
    plt.ylabel("cwnd (packets)")
    plt.title("Per-flow cwnd over time (AIMD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(cwnd_file)
    plt.close()

    # queue length plot
    plt.figure(figsize=(12, 4))
    plt.plot(time_s, queue_trace, color="tab:orange")
    plt.xlabel("Time (s)")
    plt.ylabel("Queue length (packets)")
    plt.title("Bottleneck queue occupancy over time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(queue_file)
    plt.close()

    # throughput plot (smoothed)
    plt.figure(figsize=(12, 4))
    window = 50
    throughput_smooth = np.convolve(throughput_trace_mbps, np.ones(window) / window, mode="same")
    plt.plot(time_s, throughput_smooth, color="tab:green")
    plt.xlabel("Time (s)")
    plt.ylabel("Throughput (Mbps)")
    plt.title("Instantaneous transmitted throughput (smoothed)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(throughput_file)
    plt.close()

    # queueing delay time series (convert queue_trace to ms)
    queueing_delay_ms = (queue_trace / link_rate_pps) * 1000.0 if link_rate_pps > 0 else np.zeros_like(queue_trace)
    plt.figure(figsize=(12, 4))
    plt.plot(time_s, queueing_delay_ms, color="tab:purple")
    plt.xlabel("Time (s)")
    plt.ylabel("Queueing delay (ms)")
    plt.title("Estimated queueing delay over time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(queueing_delay_file)
    plt.close()

    # latency CDF from collected RTT samples (only if raw samples were returned)
    raw_rtt_samples = results.get("raw_rtt_samples", None)
    if raw_rtt_samples:
        sorted_rtts = np.sort(np.array(raw_rtt_samples))
        percentiles = np.linspace(0, 100, len(sorted_rtts))
        plt.figure(figsize=(8, 6))
        plt.plot(sorted_rtts, percentiles, color="tab:blue")
        plt.xlabel("RTT (ms)")
        plt.ylabel("Percentile (%)")
        plt.title("Latency CDF (RTT samples)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(latency_cdf_file)
        plt.close()


# -------------------------
# Experiment driver
# -------------------------
def run_experiments_and_save(base_params: Dict[str, Any]) -> None:
    variants = [
        ("default", {}),
        ("slow_start", {"ssthresh_init": 300}),
        ("adaptive", {"adaptive_cfg": {"alpha_min": 1e-3, "alpha_max": 1.0, "alpha_step": 1e-4, "loss_window": 10}})
    ]
    for name, cfg in variants:
        params = copy.deepcopy(base_params)
        print(f"Running variant: {name}")
        res = run_simulation(params, cc_variant=name,
                                     ssthresh_init=cfg.get("ssthresh_init", 1000),
                                     adaptive_cfg=cfg.get("adaptive_cfg", None))
        save_summary_csv(res, filename=f"summary_metrics_{name}.csv")
        plot_results(res,
                     cwnd_file=f"cwnd_trace_{name}.png",
                     queue_file=f"queue_trace_{name}.png",
                     throughput_file=f"throughput_trace_{name}.png",
                     queueing_delay_file=f"queueing_delay_trace_{name}.png",
                     latency_cdf_file=f"latency_cdf_{name}.png")
        print(f"Saved outputs for variant: {name}")


# -------------------------
# Convenience main
# -------------------------
def main(params: Dict[str, Any] = None) -> None:
    if params is None:
        params = DEFAULT_PARAMS.copy()
    # Run all three variants and save outputs
    run_experiments_and_save(params)


if __name__ == "__main__":
    main()