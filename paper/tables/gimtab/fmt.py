"""Number formatting shared by every table (one place to change decimals or dash style)."""
import math

DASH = "\u2013"      # en dash for ranges
MISSING = "n.a."     # value not produced by the experiments (see footnotes); never estimated


def isnan(x):
    try:
        return x is None or math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def f(x, d=3):
    return MISSING if isnan(x) else f"{float(x):.{d}f}"


def pct(x, d=1):
    return MISSING if isnan(x) else f"{100 * float(x):.{d}f}"


def ci(x, lo, hi, d=3):
    """'0.887 (0.880-0.894)': point estimate with its own 95% CI."""
    if isnan(x):
        return MISSING
    if isnan(lo) or isnan(hi):
        return f(x, d)
    return f"{f(x, d)} ({f(lo, d)}{DASH}{f(hi, d)})"


def sd(x, d=4):
    if isnan(x):
        return MISSING
    s = f"{float(x):.{d}f}"
    return f"<{10 ** -d:.{d}f}" if float(s) == 0 else s


def mean_sd_range(m, s, lo, hi, d=4):
    """P1 convention: mean \u00b1 SD over CV repeats (range). Not a confidence interval."""
    if isnan(m):
        return MISSING
    out = f"{float(m):.{d}f} \u00b1 {sd(s, d)}"
    if not (isnan(lo) or isnan(hi)):
        out += f" ({float(lo):.{d}f}{DASH}{float(hi):.{d}f})"
    return out


def mean_sd(m, s, d=3, scale=1.0):
    if isnan(m):
        return MISSING
    return f"{scale * float(m):.{d}f} \u00b1 {sd(scale * float(s), d) if not isnan(s) else MISSING}"


def p(x):
    if isnan(x):
        return MISSING
    x = float(x)
    return "<0.001" if x < 0.001 else f"{x:.3f}" if x < 0.01 else f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"
