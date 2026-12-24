"""Local T4 phase timings. The private judge controls its own phase boundaries."""
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace


def measure(label, limit, operation, synchronize):
    start = perf_counter()
    result = operation()
    synchronize()
    seconds = perf_counter() - start
    print(f"{label} {seconds:.3f} s / {limit} s", flush=True)
    if seconds > limit:
        raise TimeoutError(f"{label} exceeded {limit} s")
    return result


def worker(mode):
    def setup():
        import torch
        import transformers as hf
        from benchmark.check_oracle import load_fixture
        from benchmark.prepare_inputs import TARGET, TARGET_REVISION

        fixture = load_fixture()
        if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != fixture["gpu"]
                or torch.__version__ != fixture["torch"] or hf.__version__ != fixture["transformers"]):
            raise RuntimeError("Use the pinned single-T4 runtime")
        model = hf.Qwen2ForCausalLM.from_pretrained(
            TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
        ).to("cuda").eval()
        return SimpleNamespace(target=model, device="cuda", eos_id=model.config.eos_token_id, max_active=8)

    def synchronize():
        import torch
        torch.cuda.synchronize()

    print(mode, flush=True)
    ctx = measure("Imports and model setup", 300, setup, synchronize)
    import torch
    from submission import make_engine
    from benchmark.practice import replay
    engine = measure("Engine initialization", 120, lambda: make_engine(ctx, mode), synchronize)
    warm = [dict(request_id=str(i), arrival_ms=0, prompt_ids=[token] * size, output_tokens=3)
            for i, (token, size) in enumerate([(17, 32), (21, 160)])]
    measure("Lab warmup", 90, lambda: replay(engine, warm), synchronize)
    print(f"Peak allocated through warmup {torch.cuda.max_memory_allocated() / 2**20:.2f} MiB")


if __name__ == "__main__":
    import argparse
    modes = ("optimized", "ablation", "baseline")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=modes)
    mode = parser.parse_args().mode
    if mode:
        worker(mode)
    else:
        for variant in modes:
            subprocess.run([sys.executable, "-B", "-m", "benchmark.check_phases",
                            "--mode", variant], check=True)
