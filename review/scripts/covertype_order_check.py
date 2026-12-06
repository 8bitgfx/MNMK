"""Reviewer's check: the 'covertype' stream is the first 40,000 rows of the UCI file in file order.
Shows the class mix before and after row 15,120 (the file's train+validation / test boundary)
and how often consecutive rows share the benchmark's binary label (class 2 vs rest)."""
import numpy as np
from sklearn.datasets import fetch_covtype

X, y = fetch_covtype(return_X_y=True)
for a, b in [(0, 8000), (8000, 11340), (11340, 15120), (15120, 20000), (20000, 30000), (30000, 40000)]:
    seg = y[a:b]
    print(a, b, "share class 2 = %.3f" % np.mean(seg == 2), "class counts", np.bincount(seg, minlength=8)[1:])
yy = (y[:40000] == 2).astype(int)
for a, b in [(8000, 15120), (15120, 40000)]:
    s = yy[a:b]
    print(a, b, "same label as previous row = %.3f" % np.mean(s[1:] == s[:-1]),
          "| same label as 125 rows earlier = %.3f" % np.mean(s[125:] == s[:-125]),
          "| majority share = %.3f" % max(s.mean(), 1 - s.mean()))
