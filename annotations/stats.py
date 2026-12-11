"""Small statistics shared by the annotation scripts."""
import math


def wilson(k, n, z=1.96):
    # 95% Wilson score interval of a proportion k / n
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
