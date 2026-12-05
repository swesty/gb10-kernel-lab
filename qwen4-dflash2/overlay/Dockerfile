# vllm/vllm-openai:qwen4 (day-0 Qwen4 build, vLLM commit f247de72ba79, torch 2.14.0+cu132,
# flashinfer 0.7.6) + qwen4-dflash-taps.
#
# Gives Qwen4ExpModel the aux hidden-state taps a DFlash/EAGLE3 drafter reads (the HC read-out
# entering each target layer's attention, as SGLang #55182 captures it), so
# RadixArk/Qwen4-35B-A3B-Dflash2 can run in vLLM.
#
# Pinned by digest because the :qwen4 tag floats. Both digests are the same build (same vLLM commit):
#   amd64 (tested, RTX PRO 6000): sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
#   arm64 (DGX Spark, untested):  sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
# On a DGX Spark:
#   docker build --build-arg BASE=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 \
#     -t vllm-openai:qwen4-dflash-taps .
# Any other vLLM image whose vllm/ tree carries the same two files works too: the build fails loudly
# (patch -F0, marker counts, check_taps.py) if they have moved. See ../PORTING-DGX-SPARK.md.
ARG BASE=vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
FROM ${BASE}
ARG BASE

COPY qwen4-dflash-taps.patch /tmp/qwen4-dflash-taps.patch
COPY check_taps.py /opt/qwen4-dflash2/check_taps.py

# -F0: a fuzzy misapply onto a moved upstream file must fail the build.
RUN set -eux; \
    cd "$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"; \
    patch --dry-run -p1 -F0 < /tmp/qwen4-dflash-taps.patch; \
    patch          -p1 -F0 < /tmp/qwen4-dflash-taps.patch; \
    f=vllm/models/qwen4_exp/nvidia/model.py; \
    python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f"; \
    test "$(grep -c 'homelab qwen4-dflash-taps' "$f")" = "4"; \
    c=vllm/model_executor/models/config.py; \
    python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$c"; \
    test "$(grep -c 'homelab qwen4-dflash-taps' "$c")" = "1"; \
    rm -rf vllm/models/qwen4_exp/nvidia/__pycache__ vllm/model_executor/models/__pycache__/config.*; \
    cd /tmp && python3 -I /opt/qwen4-dflash2/check_taps.py

LABEL qwen4-dflash2.patch="qwen4-dflash-taps: Qwen4Exp aux hidden-state taps for DFlash2 (HC attention read-out, SGLang #55182 semantics)" \
      qwen4-dflash2.base="${BASE}"
