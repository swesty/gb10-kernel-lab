#!/usr/bin/env bash
# Fetch the GSM8K test set (1,319 questions, MIT licence) next to the test scripts and check its hash.
set -euo pipefail
cd "$(dirname "$0")"
URL=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
SHA=3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14
curl -fsSL "$URL" -o gsm8k_test.jsonl.tmp
got=$( (sha256sum 2>/dev/null || shasum -a 256) < gsm8k_test.jsonl.tmp | cut -c1-64)
[ "$got" = "$SHA" ] || { echo "sha256 mismatch: $got" >&2; rm -f gsm8k_test.jsonl.tmp; exit 1; }
mv gsm8k_test.jsonl.tmp gsm8k_test.jsonl
echo "gsm8k_test.jsonl: $(wc -l < gsm8k_test.jsonl) questions"
