"""Manual merge of the Stage 5 ROUND-3 checkpoint-180 mixed LoRA into the base Nemotron model.

Adapted from the round-2 merge script (hidden_files/stage5-round2/merge_manual_r2.py,
box SHA 26be50e31d6bcd20e9bb53715d0b347893495952b49bca4709b0634544b1b55b).
Exactly two paths differ from round 2: ADAPTER -> checkpoints-round3/checkpoint-180,
OUT -> nemotron-3.5-lightning-tuned-r3. All merge logic identical.

Why manual (read firsthand, round 2):
- vLLM 0.32.0 cannot load the adapter: its LORA_WITH_EP_EXPERT_LORA
  expert projections are "unsupported LoRA weight".
- Stock PEFT 0.22.0 cannot load it either: LORA_WITH_EP_EXPERT_LORA is
  not in its config mapping (halo deliberately re-types the adapter so
  stock PEFT raises rather than half-loading it and silently dropping
  the expert deltas -- halo/checkpoint/adapters.py).
- Halo's streaming merge (merge_peft_adapters.py --streaming) refuses
  it: it computes the expert hub keys as model.layers.N... but the Hub
  base stores them as backbone.layers.N... (5888 per-expert tensors
  "absent"). The adapter's live module paths ARE model.layers.N...
  (verified by a meta-device load of the base), so the stored-vs-live
  spelling is the only blocker -- and an in-memory merge sidesteps it
  entirely, because transformers maps stored keys to live modules on
  load.

The merge applies the exact trained deltas, both halves:
- Attention (stock PEFT LoRA): delta = scaling * (B @ A), scaling =
  alpha/r = 64/32 = 2.0 (use_rslora false, adapter_config.json).
  A is [r, in], B is [out, r]; delta [out, in] adds to the Linear weight.
- Expert (halo native grouped LoRA): delta = scaling * bmm(A, B),
  scaling = alpha/r = 2.0 (halo ExpertLoraSpec.scaling, use_rslora
  false). A is [E, K, r], B is [E, r, N]; delta [E, K, N] adds to the
  grouped expert weight in its matmul convention (halo
  expert_lora_delta). Both halves computed in fp32, added to the bf16
  base weight cast to fp32, cast back to bf16.

This is the exact tuned model (base + checkpoint-180), materialized
as a full model so vLLM can serve it. It is NOT a shared-projection-
only subset: every adapter tensor (232 total: 140 attention + 92
expert) is folded in.

Run on the box (GPU 7 only):
  CUDA_VISIBLE_DEVICES=7 USE_HUB_KERNELS=0 \
    /home/ubuntu/bidwhist-prep/venv312-torch211/bin/python merge_manual_r3.py

Outputs /home/ubuntu/stage5-weights/nemotron-3.5-lightning-tuned-r3/
(base weights + merged LoRA + tokenizer + chat template).
"""
import os

BASE = "/home/ubuntu/stage5-weights/nemotron-3.5-lightning"
ADAPTER = "/home/ubuntu/stage5-train/checkpoints-round3/checkpoint-180"
OUT = "/home/ubuntu/stage5-weights/nemotron-3.5-lightning-tuned-r3"
PEFT_PREFIX = "base_model.model."
SCALING = 2.0  # alpha/r = 64/32, use_rslora false, both halves


def main():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("loading base model on GPU 7 ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True,
    )
    params = dict(model.named_parameters())
    print(f"base loaded: {len(params)} parameters", flush=True)

    print("loading adapter tensors ...", flush=True)
    adapter = load_file(os.path.join(ADAPTER, "adapter_model.safetensors"))
    print(f"adapter tensors: {len(adapter)}", flush=True)

    # Pair lora_A / lora_B by their common stem.
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in adapter.items():
        stem = key.removeprefix(PEFT_PREFIX)
        if stem.endswith(".lora_A.weight"):
            pairs.setdefault(stem[: -len(".lora_A.weight")], {})["A"] = tensor
        elif stem.endswith(".lora_B.weight"):
            pairs.setdefault(stem[: -len(".lora_B.weight")], {})["B"] = tensor
        elif stem.endswith(".lora_A"):
            pairs.setdefault(stem[: -len(".lora_A")], {})["A"] = tensor
        elif stem.endswith(".lora_B"):
            pairs.setdefault(stem[: -len(".lora_B")], {})["B"] = tensor
        else:
            raise ValueError(f"unrecognized adapter key: {key}")
    print(f"LoRA pairs: {len(pairs)}", flush=True)

    applied = 0
    for stem, ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"unpaired LoRA stem: {stem} (has {sorted(ab)})")
        a, b = ab["A"], ab["B"]
        # The base parameter name: attention stems are Linear modules
        # (need ".weight"); expert stems are grouped Parameters (no suffix).
        if a.dim() == 2:
            base_name = stem + ".weight"
            delta = SCALING * (b.float() @ a.float())
        elif a.dim() == 3:
            base_name = stem
            # Halo stores the expert delta in matmul convention [E, K, N]
            # (A [E, K, r] @ B [E, r, N]); transformers stores the expert
            # weight in Linear convention [E, N, K]. Transpose the delta
            # so it adds to the stored weight. (Halo's own gather-merge
            # adds the untransposed delta because its live weight IS
            # [E, K, N]; the Hub/transformers spelling is the transpose.)
            delta = SCALING * torch.bmm(a.float(), b.float()).transpose(-1, -2)
        else:
            raise ValueError(f"unexpected LoRA rank for {stem}: A dim {a.dim()}")
        if base_name not in params:
            raise ValueError(f"base parameter missing for {stem}: {base_name}")
        base_param = params[base_name]
        if tuple(base_param.shape) != tuple(delta.shape):
            raise ValueError(
                f"shape mismatch for {base_name}: base {tuple(base_param.shape)}, "
                f"delta {tuple(delta.shape)}"
            )
        with torch.no_grad():
            merged = base_param.float() + delta.to(base_param.device)
            base_param.copy_(merged.to(base_param.dtype))
        applied += 1
        if applied % 20 == 0:
            print(f"  applied {applied}/{len(pairs)}", flush=True)
    print(f"applied all {applied} LoRA deltas", flush=True)

    print("saving merged model ...", flush=True)
    model.save_pretrained(OUT, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tokenizer.save_pretrained(OUT)
    print(f"saved merged model to {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
