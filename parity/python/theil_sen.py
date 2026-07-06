#!/usr/bin/env python3
"""Standalone Python port of the Theil-Sen routine for cross-language parity.

Reads a CSV with columns ``x,y`` (with header) from a path given as the first
CLI argument, or from stdin if no argument is given, and prints::

    <slope> <intercept>

to stdout, each formatted with 12 significant digits. This exact I/O contract
is shared by the R, Julia and Octave ports so the parity harness can diff them.
"""

import sys


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        raise ValueError("median of empty sequence")
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def theil_sen(x, y):
    n = len(x)
    if n != len(y):
        raise ValueError("x and y must have the same length")
    if n < 2:
        raise ValueError("need at least two points")
    slopes = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if dx != 0.0:
                slopes.append((y[j] - y[i]) / dx)
    if not slopes:
        raise ValueError("need at least two distinct x values")
    slope = median(slopes)
    intercept = median([y[k] - slope * x[k] for k in range(n)])
    return slope, intercept


def read_xy(stream):
    x, y = [], []
    first = True
    for line in stream:
        line = line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if first:
            first = False
            # Skip a non-numeric header row.
            try:
                float(parts[0])
                float(parts[1])
            except ValueError:
                continue
        x.append(float(parts[0]))
        y.append(float(parts[1]))
    return x, y


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as fh:
            x, y = read_xy(fh)
    else:
        x, y = read_xy(sys.stdin)
    slope, intercept = theil_sen(x, y)
    print(f"{slope:.12g} {intercept:.12g}")


if __name__ == "__main__":
    main()
