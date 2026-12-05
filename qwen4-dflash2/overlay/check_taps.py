"""Build-time checks for qwen4-dflash-taps (CPU only, no weights, no GPU).

Run inside the patched image:  python3 -I check_taps.py
Exits non-zero on the first failed check. What this does NOT prove: that the
tap matches SGLang numerically, or that a real drafter accepts tokens. The
acceptance-length run in README.md is the functional test.
"""

import inspect
import sys
import types

import torch

from vllm.model_executor.models.interfaces import supports_eagle3
from vllm.models.qwen4_exp.nvidia import model as m


def check(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        sys.exit(1)


# 1. Interface: both classes report EAGLE3 support and resolve to our overrides.
outer = m.Qwen4ExpForConditionalGeneration
causal = m.Qwen4ExpForCausalLM
check(supports_eagle3(outer), "outer class supports_eagle3")
check(supports_eagle3(causal), "CausalLM class supports_eagle3")
for cls in (outer, causal):
    for name in ("set_aux_hidden_state_layers", "get_eagle3_default_aux_hidden_state_layers"):
        owner = getattr(cls, name).__qualname__.split(".")[0]
        check(owner == cls.__name__, f"{cls.__name__}.{name} is the patched override (got {owner})")
check(
    "aux_out" in inspect.signature(m.Qwen4ExpDecoderLayer.forward).parameters,
    "decoder layer forward takes aux_out",
)

# 2. Decoder layer: the tap is the HC read-out fed to attention, and a copy.
H, T = 8, 3
block_input = torch.randn(T, H)


class FakeHC:
    def mix(self, hs):
        return hs, block_input, None

    def combine_and_mix(self, hs, out, inj):
        return hs, torch.zeros(T, H), None


attn_seen = {}


def fake_attn(hidden_states):
    attn_seen["x"] = hidden_states
    return torch.zeros_like(hidden_states)


layer = m.Qwen4ExpDecoderLayer.__new__(m.Qwen4ExpDecoderLayer)
torch.nn.Module.__init__(layer)
layer.__dict__.update(
    ple=None,
    attn_hyper_connection=FakeHC(),
    mlp_hyper_connection=FakeHC(),
    use_hc_sequence_parallel=False,
    use_sequence_parallel=False,
    layer_type="linear_attention",
)
layer.__dict__["linear_attn"] = fake_attn
layer.__dict__["mlp"] = lambda x: x

aux: list[torch.Tensor] = []
layer.forward(torch.randn(T, 4 * H), None, None, torch.arange(T),
              input_ids=None, query_start_loc=None, ngram_context=None, aux_out=aux)
check(len(aux) == 1, "flagged layer appends exactly one tap")
check(torch.equal(aux[0], block_input), "tap equals the attention input (HC read-out)")
check(attn_seen["x"] is block_input, "attention still receives the un-copied tensor")
check(aux[0].data_ptr() != block_input.data_ptr(), "tap is a clone, not an alias")

layer.forward(torch.randn(T, 4 * H), None, None, torch.arange(T),
              input_ids=None, query_start_loc=None, ngram_context=None)
check(len(aux) == 1, "unflagged call (aux_out omitted) runs and captures nothing")

# 3. Model setter: sorts, de-dups, validates range, refuses PP.
fake_model = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=40))
pp = types.SimpleNamespace(world_size=1)
m.get_pp_group = lambda: pp
setter = m.Qwen4ExpModel.set_aux_hidden_state_layers
setter(fake_model, (36, 20, 24, 28, 32, 20))
check(fake_model.aux_hidden_state_layers == (20, 24, 28, 32, 36),
      "DFlash target ids [19,23,27,31,35] +1 -> sorted unique (20,24,28,32,36)")
for bad in ((40,), (-1,)):
    try:
        setter(fake_model, bad)
        check(False, f"out-of-range {bad} rejected")
    except ValueError:
        check(True, f"out-of-range {bad} rejected")
pp.world_size = 2
try:
    setter(fake_model, (20,))
    check(False, "PP > 1 rejected")
except NotImplementedError:
    check(True, "PP > 1 rejected")

print("QWEN4_DFLASH_TAPS_CHECKS_PASSED")
