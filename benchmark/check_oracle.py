"""Run the official PS1 Qwen canary outside timed practice."""
import json
from pathlib import Path
from types import SimpleNamespace

from benchmark.practice import replay
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from submission import make_engine


def load_fixture():
    path = Path(__file__).with_name("fixtures") / "public-oracle.json"
    fixture = json.loads(path.read_bytes())
    if (fixture["target"], fixture["revision"], fixture["dtype"]) != (
            TARGET, TARGET_REVISION, "float16"):
        raise ValueError("Canary model, revision or precision differs from practice")
    expected = fixture["expected_token_ids"]
    if (len(expected) != 4 or fixture["request"]["output_tokens"] != len(expected)
            or any(type(token) is not int for token in expected)):
        raise ValueError("Expected four integer token IDs and a matching output budget")
    return fixture


def check(ctx, fixture):
    request = fixture["request"]
    expected = fixture["expected_token_ids"]
    outputs = {}
    for mode in ("baseline", "ablation", "optimized"):
        run = replay(make_engine(ctx, mode), [request])
        actual = run["token_ids"][request["request_id"]]
        for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
            if got != want:
                raise ValueError(f"{mode} {request['request_id']} at zero-based index {i}: "
                                 f"got {got}, expected {want}")
        outputs[mode] = actual
    return outputs


def main():
    import torch

    fixture = load_fixture()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != fixture["gpu"]:
        raise RuntimeError("Use a Colab runtime with one Tesla T4")
    import transformers as hf

    if torch.__version__ != fixture["torch"] or hf.__version__ != fixture["transformers"]:
        raise RuntimeError("Run python benchmark/setup_t4.py in the Colab T4 runtime")
    model = hf.Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=model.config.eos_token_id,
                          max_active=8)
    for mode, tokens in check(ctx, fixture).items():
        print("PS1 Qwen canary passed", mode, tokens)


if __name__ == "__main__":
    main()
