"""Per-run test metrics, computed directly from the stored test predictions of each run.

Each run's test predictions are stored as
results/exp{E}/exp{E}-{S}/{MODEL}/results/sim_{k}/test_simulation_{k}.jsonl, one batch per line,
with "predictions" a list of [prediction, label] pairs. Metrics follow the definitions in the
methodology chapter of the dissertation: exact accuracy is round(pred) == label with Python's
round (ties to even); Weber compliance is |pred - label| <= w * label over labels > 0; mean bias
is the mean signed error. Predictions are stored to two decimals, and rounding ties to even keeps
accuracy within about 0.05 points of the value on unrounded outputs.

Usage (from the repository root):
    uv run python analysis/results_from_runs.py EXP SUB [WEBER_TOLERANCE]

Results are read from ./results, or from the folder named in the BMD_RESULTS environment variable.
"""
import glob, json, math, os, re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.expanduser(os.environ.get("BMD_RESULTS", os.path.join(REPO_ROOT, "results")))
MODELS = [("FFNN", "MLP"), ("CW_CNN", "ConvCAPool"), ("SW_CNN", "ConvSAPool"),
          ("CNN_LSTM", "ConvLSTM"), ("CNN_tsaLSTM", "ConvLSTM-LA"), ("MiniViT", "ConvViT")]

def runs(exp, sub, model_dir):
    base = os.path.join(RESULTS, f"exp{exp}", f"exp{exp}-{sub}", model_dir, "results")
    out = []
    for d in sorted(glob.glob(os.path.join(base, "sim_*")), key=lambda p: int(p.rsplit("_", 1)[1])):
        k = d.rsplit("_", 1)[1]
        pairs = []
        for line in open(os.path.join(d, f"test_simulation_{k}.jsonl")):
            pairs += json.loads(line)["predictions"]
        out.append(pairs)
    return out

def metrics(pairs, w=0.15):
    n = len(pairs)
    acc = sum(round(p) == round(y) for p, y in pairs) / n
    nz = [(p, y) for p, y in pairs if y > 0]
    weber = sum(abs(p - y) <= w * y for p, y in nz) / len(nz)
    bias = sum(p - y for p, y in pairs) / n
    return dict(acc=100 * acc, weber=100 * weber, bias=bias, n=n)

def mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd

def summary(exp, sub, w=0.15):
    rows = []
    for d, name in MODELS:
        per = [metrics(p, w) for p in runs(exp, sub, d)]
        rows.append(dict(model=name, runs=len(per),
                         acc=mean_sd([r["acc"] for r in per]), weber=mean_sd([r["weber"] for r in per]),
                         bias=mean_sd([r["bias"] for r in per]),
                         pooled_weber=100 * sum(r["weber"] / 100 * r["n"] for r in per) / sum(r["n"] for r in per)))
    return rows

if __name__ == "__main__":
    import sys
    e, s, w = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
    for r in summary(e, s, w):
        print(f"{r['model']:12s} runs={r['runs']} acc={r['acc'][0]:.4f}±{r['acc'][1]:.4f} weber@{w}={r['weber'][0]:.3f}±{r['weber'][1]:.3f} (pooled {r['pooled_weber']:.3f}) bias={r['bias'][0]:+.4f}")
