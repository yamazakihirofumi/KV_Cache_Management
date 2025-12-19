#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""
Memory bandwidth simulator for CPU↔GPU data movement driven by trace replay.
"""

# Standard
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List
import argparse
import json

# Third Party
from tqdm import tqdm
from transformers import AutoTokenizer
import matplotlib.pyplot as plt

# Constants -------------------------------------------------------------------
DEFAULT_TOKENIZER = "meta-llama/Llama-3.1-8B"
DEFAULT_TOKENS_PER_GB = 8200

# Hard-coded study knobs requested by the user
GPU_MEMORY_SIZES_GB = [24, 48, 80, 96]
CONCURRENCY_MULTIPLIERS = [10, 100, 1000]
MEMORY_SPEED_CONFIGS = {
    "ddr4-2400-c2": {"transfer_rate_mt": 2400, "channels": 2},
    "ddr4-2400-c8": {"transfer_rate_mt": 2400, "channels": 8},
    "ddr5-4800-c2": {"transfer_rate_mt": 4800, "channels": 2},
    "ddr5-4800-c12": {"transfer_rate_mt": 4800, "channels": 12},
}
BUS_WIDTH_BITS = 64  # DDR channels are 64-bit wide


# Data Loading -----------------------------------------------------------------
def load_and_tokenize_inputs(
    jsonl_path: str, tokenizer_name: str = DEFAULT_TOKENIZER
) -> List[List[int]]:
    """Load the RepoAgent trace and tokenize every request input field."""
    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    print(f"Reading and tokenizing inputs from: {jsonl_path}")
    tokenized_sequences: List[List[int]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="Tokenizing"):
        try:
            data = json.loads(line.strip())
            input_text = data.get("input", "")
            tokens = tokenizer.encode(input_text)
            tokenized_sequences.append(tokens)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: Failed to process line: {exc}")
            tokenized_sequences.append([])

    return tokenized_sequences


# Helper utilities -------------------------------------------------------------
def calculate_memory_bandwidth(mt_s: int, channels: int) -> float:
    """
    Convert DDR specification to peak GB/s. Formula:
    bandwidth = transfer_rate(MT/s) * bus_width(bits) / 8 * channels
    """
    bytes_per_transfer = BUS_WIDTH_BITS / 8
    bandwidth_gbps = mt_s * 1e6 * bytes_per_transfer * channels / 1e9
    return bandwidth_gbps


def build_memory_speed_table() -> Dict[str, float]:
    """Return name -> GB/s map for all requested memory configs."""
    table: Dict[str, float] = {}
    for name, spec in MEMORY_SPEED_CONFIGS.items():
        bandwidth = calculate_memory_bandwidth(
            mt_s=spec["transfer_rate_mt"], channels=spec["channels"]
        )
        table[name] = bandwidth
    return table


def longest_prefix_length(a: List[int], b: List[int]) -> int:
    """Return the common prefix length between two token lists."""
    common = 0
    for tok_a, tok_b in zip(a, b):
        if tok_a != tok_b:
            break
        common += 1
    return common


# Simulation -------------------------------------------------------------------
def simulate_memory_movements(
    token_sequences: List[List[int]],
    *,
    gpu_size_gb: int,
    concurrency_multiplier: int,
    tokens_per_gb: int,
) -> Dict[str, float]:
    """
    Replay the trace through an LRU GPU cache and measure data transfers.

    Each request is treated as concurrency_multiplier copies of itself.
    That directly scales both its footprint on the GPU and the amount of
    data that must traverse the CPU↔GPU link when it misses.
    """
    capacity_tokens = gpu_size_gb * tokens_per_gb
    gpu_pool: OrderedDict[int, Dict[str, object]] = OrderedDict()
    gpu_usage_tokens = 0

    total_in_tokens = 0.0
    total_out_tokens = 0.0
    reused_tokens = 0.0
    total_processed_tokens = 0.0
    unable_to_cache = 0

    for req_id, tokens in enumerate(token_sequences):
        base_length = len(tokens)
        scaled_length = base_length * concurrency_multiplier
        total_processed_tokens += scaled_length

        # Find the best prefix match among cached requests
        best_prefix = 0
        for cached in gpu_pool.values():
            cached_tokens = cached["tokens"]
            prefix_len = longest_prefix_length(tokens, cached_tokens)  # type: ignore[arg-type]
            if prefix_len > best_prefix:
                best_prefix = prefix_len

        reused_tokens += best_prefix * concurrency_multiplier
        miss_tokens = max(0, base_length - best_prefix)
        total_in_tokens += miss_tokens * concurrency_multiplier

        if capacity_tokens <= 0 or scaled_length > capacity_tokens:
            unable_to_cache += 1
            continue

        while gpu_usage_tokens + scaled_length > capacity_tokens and gpu_pool:
            old_id, old_entry = gpu_pool.popitem(last=False)
            gpu_usage_tokens -= old_entry["weight"]  # type: ignore[index]
            total_out_tokens += old_entry["weight"]  # type: ignore[index]

        gpu_pool[req_id] = {"tokens": tokens, "weight": scaled_length}
        gpu_pool.move_to_end(req_id)
        gpu_usage_tokens += scaled_length

    data_in_gb = total_in_tokens / tokens_per_gb
    data_out_gb = total_out_tokens / tokens_per_gb

    return {
        "data_in_gb": data_in_gb,
        "data_out_gb": data_out_gb,
        "total_data_gb": data_in_gb + data_out_gb,
        "reused_gb": reused_tokens / tokens_per_gb,
        "processed_gb": total_processed_tokens / tokens_per_gb,
        "unable_to_cache": unable_to_cache,
    }


def run_simulation_matrix(
    token_sequences: List[List[int]], tokens_per_gb: int
) -> Dict[int, Dict[int, Dict[str, float]]]:
    """Evaluate every GPU size × concurrency combination."""
    matrix: Dict[int, Dict[int, Dict[str, float]]] = {}
    for concurrency in CONCURRENCY_MULTIPLIERS:
        gpu_table: Dict[int, Dict[str, float]] = {}
        for gpu_size in GPU_MEMORY_SIZES_GB:
            gpu_table[gpu_size] = simulate_memory_movements(
                token_sequences,
                gpu_size_gb=gpu_size,
                concurrency_multiplier=concurrency,
                tokens_per_gb=tokens_per_gb,
            )
        matrix[concurrency] = gpu_table
    return matrix


# Plotting ---------------------------------------------------------------------
def plot_average_latency(
    simulation_matrix: Dict[int, Dict[int, Dict[str, float]]],
    memory_speeds: Dict[str, float],
    *,
    output_path: str,
    num_requests: int,
    avg_token_length: float,
    tokens_per_gb: int,
) -> None:
    """
    Plot average per-request latency (data / bandwidth) vs GPU size.

    For each concurrency multiplier, a subplot is produced; each memory speed
    is plotted as a separate line. Average latency is defined as:
        latency = (total_data_transferred / num_requests) / bandwidth.
    """
    num_cols = len(CONCURRENCY_MULTIPLIERS)
    fig, axes = plt.subplots(1, num_cols, figsize=(6 * num_cols, 6), sharey=False)

    if num_cols == 1:
        axes = [axes]
    elif num_cols >= 2:
        axes[1].sharey(axes[0])

    for ax, concurrency in zip(axes, CONCURRENCY_MULTIPLIERS):
        for mem_name, bandwidth in memory_speeds.items():
            latencies = []
            for gpu_size in GPU_MEMORY_SIZES_GB:
                stats = simulation_matrix[concurrency][gpu_size]
                avg_transfer = (
                    stats["total_data_gb"] / num_requests if num_requests else 0
                )
                avg_latency = avg_transfer / bandwidth if bandwidth > 0 else 0
                latencies.append(avg_latency)
            ax.plot(
                GPU_MEMORY_SIZES_GB,
                latencies,
                marker="o",
                linewidth=2,
                label=f"{mem_name} ({bandwidth:.1f} GB/s)",
            )

        ax.set_title(f"Concurrency ×{concurrency}", fontsize=12, fontweight="bold")
        ax.set_xlabel("GPU Memory (GB)")
        ax.grid(True, alpha=0.4, linestyle="--")

    axes[0].set_ylabel("Avg Transfer Latency per Request (s)")
    fig.suptitle(
        "Average CPU↔GPU Transfer Latency vs GPU Capacity",
        fontsize=16,
        fontweight="bold",
    )

    summary_text = (
        f"Requests: {num_requests}\n"
        f"Avg tokens/request: {avg_token_length:.1f}\n"
        f"Token density: {tokens_per_gb} tokens/GB"
    )
    axes[0].text(
        0.02,
        -0.2,
        summary_text,
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        frameon=True,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Average latency plot saved to: {output_path}")


def plot_reuse_ratio(
    simulation_matrix: Dict[int, Dict[int, Dict[str, float]]],
    *,
    output_path: str,
    num_requests: int,
    avg_token_length: float,
    tokens_per_gb: int,
) -> None:
    """Plot the fraction of reused data (LRU hits) vs GPU memory size."""
    plt.figure(figsize=(10, 6))
    for concurrency in CONCURRENCY_MULTIPLIERS:
        reuse_values = []
        for gpu_size in GPU_MEMORY_SIZES_GB:
            stats = simulation_matrix[concurrency][gpu_size]
            processed = stats["processed_gb"]
            reuse_ratio = stats["reused_gb"] / processed if processed > 0 else 0
            reuse_values.append(reuse_ratio)
        plt.plot(
            GPU_MEMORY_SIZES_GB,
            reuse_values,
            marker="s",
            linewidth=2,
            label=f"Concurrency ×{concurrency}",
        )

    plt.xlabel("GPU Memory (GB)", fontsize=12, fontweight="bold")
    plt.ylabel("Reuse Ratio (reused/processed)", fontsize=12, fontweight="bold")
    plt.title("LRU Reuse Efficiency vs GPU Capacity", fontsize=14, fontweight="bold")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.4, linestyle="--")
    plt.legend(loc="best")

    summary_text = (
        f"Requests: {num_requests}\n"
        f"Avg tokens/request: {avg_token_length:.1f}\n"
        f"Token density: {tokens_per_gb} tokens/GB"
    )
    plt.gca().text(
        0.98,
        0.02,
        summary_text,
        transform=plt.gca().transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Reuse ratio plot saved to: {output_path}")


def plot_transfer_times(
    simulation_matrix: Dict[int, Dict[int, Dict[str, float]]],
    memory_speeds: Dict[str, float],
    *,
    output_path: str,
    num_requests: int,
    avg_token_length: float,
    tokens_per_gb: int,
) -> None:
    """Plot CPU↔GPU transfer time versus GPU size for every concurrency slice."""
    num_cols = len(CONCURRENCY_MULTIPLIERS)
    fig, axes = plt.subplots(1, num_cols, figsize=(6 * num_cols, 6), sharey=False)

    if num_cols == 1:
        axes = [axes]
    elif num_cols >= 2:
        axes[1].sharey(axes[0])

    for ax, concurrency in zip(axes, CONCURRENCY_MULTIPLIERS):
        for mem_name, bandwidth in memory_speeds.items():
            times = []
            for gpu_size in GPU_MEMORY_SIZES_GB:
                stats = simulation_matrix[concurrency][gpu_size]
                total_time = stats["total_data_gb"] / bandwidth
                times.append(total_time)
            ax.plot(
                GPU_MEMORY_SIZES_GB,
                times,
                marker="o",
                linewidth=2,
                label=f"{mem_name} ({bandwidth:.1f} GB/s)",
            )

        ax.set_title(f"Concurrency ×{concurrency}", fontsize=12, fontweight="bold")
        ax.set_xlabel("GPU Memory (GB)")
        ax.grid(True, alpha=0.4, linestyle="--")

    axes[0].set_ylabel("Transfer Time (s)")
    fig.suptitle(
        "CPU↔GPU Data Transfer Time vs GPU Capacity",
        fontsize=16,
        fontweight="bold",
    )

    # Add workload context in a text box
    summary_text = (
        f"Requests: {num_requests}\n"
        f"Avg tokens/request: {avg_token_length:.1f}\n"
        f"Token density: {tokens_per_gb} tokens/GB"
    )
    axes[0].text(
        0.02,
        -0.2,
        summary_text,
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        frameon=True,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")


# CLI --------------------------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate CPU↔GPU memory transfers for RepoAgent traces",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Path to input JSONL trace file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="memory_transfer_sim.png",
        help="Path to output plot file (PNG)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help="HuggingFace tokenizer model name",
    )
    parser.add_argument(
        "--tokens-per-gb",
        type=int,
        default=DEFAULT_TOKENS_PER_GB,
        help="Conversion factor from tokens to GB",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    print("Configuration:")
    print(f"  Input trace: {args.input}")
    print(f"  Output image: {args.output}")
    print(f"  Tokenizer: {args.tokenizer}")
    print(f"  Tokens per GB: {args.tokens_per_gb}")
    print(f"  GPU sizes (GB): {GPU_MEMORY_SIZES_GB}")
    print(f"  Concurrency multipliers: {CONCURRENCY_MULTIPLIERS}")

    output_path = Path(args.output)
    transfer_time_path = str(output_path)
    avg_latency_path = str(
        output_path.with_name(f"{output_path.stem}_avg_latency{output_path.suffix}")
    )
    reuse_path = str(output_path.with_name(f"{output_path.stem}_reuse{output_path.suffix}"))

    mem_speeds = build_memory_speed_table()
    print("  Memory channels & peak GB/s:")
    for name, bandwidth in mem_speeds.items():
        print(f"    {name}: {bandwidth:.1f} GB/s")

    token_sequences = load_and_tokenize_inputs(args.input, args.tokenizer)
    num_requests = len(token_sequences)
    avg_token_length = (
        sum(len(seq) for seq in token_sequences) / num_requests if num_requests else 0
    )
    print(f"Loaded {num_requests} requests (avg tokens: {avg_token_length:.1f})")

    simulation_matrix = run_simulation_matrix(token_sequences, args.tokens_per_gb)

    for concurrency, gpu_table in simulation_matrix.items():
        print(f"\n=== Concurrency ×{concurrency} ===")
        for gpu_size, stats in gpu_table.items():
            print(
                f"GPU {gpu_size:>3} GB -> "
                f"in: {stats['data_in_gb']:.2f} GB | "
                f"out: {stats['data_out_gb']:.2f} GB | "
                f"reused: {stats['reused_gb']:.2f} GB | "
                f"uncacheable reqs: {int(stats['unable_to_cache'])}"
            )
            for mem_name, bandwidth in mem_speeds.items():
                total_time = stats["total_data_gb"] / bandwidth
                print(
                    f"    {mem_name:<15} "
                    f"bandwidth={bandwidth:5.1f} GB/s -> "
                    f"transfer_time={total_time:7.3f} s"
                )

    plot_transfer_times(
        simulation_matrix,
        mem_speeds,
        output_path=transfer_time_path,
        num_requests=num_requests,
        avg_token_length=avg_token_length,
        tokens_per_gb=args.tokens_per_gb,
    )
    plot_average_latency(
        simulation_matrix,
        mem_speeds,
        output_path=avg_latency_path,
        num_requests=num_requests,
        avg_token_length=avg_token_length,
        tokens_per_gb=args.tokens_per_gb,
    )
    plot_reuse_ratio(
        simulation_matrix,
        output_path=reuse_path,
        num_requests=num_requests,
        avg_token_length=avg_token_length,
        tokens_per_gb=args.tokens_per_gb,
    )
    print("\nSimulation complete!")


if __name__ == "__main__":
    main()
