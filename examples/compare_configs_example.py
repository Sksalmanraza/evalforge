"""Compare two RAG configs with a paired bootstrap significance test.

This simulates the everyday question: "config B changed some scores -- is that a
real improvement or just noise?" We fabricate two sets of per-case scores here
so the example is self-contained and offline, but the same paired_bootstrap
powers `evalforge compare` against real stored runs.

    python examples/compare_configs_example.py
"""

from evalforge.comparison.stats import paired_bootstrap

# per-case faithfulness scores on the SAME 12 test cases, two configs
baseline = [0.71, 0.65, 0.80, 0.58, 0.74, 0.69, 0.62, 0.77, 0.70, 0.66, 0.72, 0.61]
reranker = [0.82, 0.79, 0.85, 0.71, 0.83, 0.80, 0.75, 0.88, 0.81, 0.78, 0.84, 0.73]

result = paired_bootstrap(baseline, reranker)

print("Faithfulness: baseline vs. reranker\n")
print(f"  mean baseline : {result['mean_a']:.3f}")
print(f"  mean reranker : {result['mean_b']:.3f}")
print(f"  delta         : {result['delta']:+.3f}")
print(f"  95% CI        : [{result['ci_95'][0]:+.3f}, {result['ci_95'][1]:+.3f}]")
print(f"  p-value       : {result['p_value']:.4f}")
print(f"  significant?  : {'YES' if result['significant'] else 'no'}")

verdict = (
    "The reranker is a real improvement." if result["significant"]
    else "Can't distinguish this from noise -- collect more data."
)
print(f"\n  Verdict: {verdict}")
