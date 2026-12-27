"""Mergeable statistics. No sample or tensor-sized buffers."""
import math

import numpy as np


class Errors:
    """Exact small percentiles, then a fixed histogram of IEEE exponents and mantissas."""
    LIMIT = 65536
    BITS = 6

    def __init__(self):
        self.values = []
        self.count = 0
        self.bins = None

    def _bin(self, values):
        # Nonnegative float64 bit patterns sort as unsigned integers. Bucket zero
        # separately so a single changed value cannot move the exact zeros.
        codes = (values.view(np.uint64) >> (52 - self.BITS)).astype(np.intp) + 1
        codes[values == 0] = 0
        self.bins += np.bincount(codes, minlength=len(self.bins))

    def _promote(self):
        if self.bins is None:
            self.bins = np.zeros((2048 << self.BITS) + 1, dtype=np.int64)
            if self.values:
                self._bin(np.concatenate(self.values))
                self.values = []

    def add(self, values):
        self.count += values.size
        if self.count <= self.LIMIT:
            self.values.append(values.copy())
        else:
            self._promote()
            self._bin(values)

    def merge(self, other):
        if other.bins is None:
            for values in other.values:
                self.add(values)
        else:
            self._promote()
            self.bins += other.bins
            self.count += other.count

    def percentile(self):
        if self.bins is None:
            return float(np.percentile(np.concatenate(self.values), 99.9))
        position = (self.count - 1) * .999
        cumulative = np.cumsum(self.bins)

        def at(rank):
            bucket = int(np.searchsorted(cumulative, rank, side='right'))
            if bucket == 0:
                return 0.
            bits = (bucket - 1) << (52 - self.BITS)
            return float(np.uint64(bits).view(np.float64))

        frac = position % 1
        return (1 - frac) * at(math.floor(position)) + frac * at(math.ceil(position))


class Stats:
    def __init__(self):
        self.n = self.equal = 0
        self.xx = self.yy = self.xy = self.sse = self.absolute = self.maximum = 0.
        self.lo = [math.inf, math.inf]
        self.hi = [-math.inf, -math.inf]
        self.invalid = set()
        self.errors = Errors()

    def add(self, x, y):
        for a in (x, y):
            if a.dtype.kind in 'iu' and a.dtype.itemsize == 8 and (np.any(a > 2**53) or np.any(a < -2**53)):
                raise ValueError('integer outside exact float64 comparison range')
        x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
        valid = np.isfinite(x) & np.isfinite(y)
        if not valid.all():
            for side, a in zip(('reference', 'candidate'), (x, y)):
                if np.isnan(a).any():
                    self.invalid.add(side + '_nan')
                if np.isinf(a).any():
                    self.invalid.add(side + '_inf')
            x, y = x[valid], y[valid]
        if not x.size:
            return
        self.n += x.size
        self.equal += int(np.count_nonzero(x == y))
        for i, values in enumerate((x, y)):
            self.lo[i] = min(self.lo[i], float(values.min()))
            self.hi[i] = max(self.hi[i], float(values.max()))
        error = np.abs(x - y)
        self.maximum = max(self.maximum, float(error.max()))
        self.xx += float(np.sum(x * x))
        self.yy += float(np.sum(y * y))
        self.xy += float(np.sum(x * y))
        self.sse += float(np.sum(error * error))
        self.absolute += float(np.sum(error))
        self.errors.add(error)

    def merge(self, other):
        for field in ('n', 'equal', 'xx', 'yy', 'xy', 'sse', 'absolute'):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.maximum = max(self.maximum, other.maximum)
        self.errors.merge(other.errors)

    def anomalies(self):
        issues = sorted(self.invalid)
        if self.n and self.yy == 0:
            issues.append('all_zero')
        elif self.n and self.equal < self.n:
            spread = [high - low for low, high in zip(self.lo, self.hi)]
            if spread[0] and spread[1] <= 1e-6 * max(spread[0], abs(self.hi[1]), abs(self.lo[1])):
                issues.append('collapsed')
        return issues

    def metrics(self):
        if not self.n:
            return {'finite_pairs': 0}
        if not all(math.isfinite(v) for v in (self.xx, self.yy, self.xy, self.sse, self.absolute)):
            raise ValueError('metric accumulator overflow')
        if self.sse == 0:
            sqnr, rel, cosine = 'inf', 0., 1.
        else:
            sqnr = 10 * (math.log10(self.xx) - math.log10(self.sse)) if self.xx else '-inf'
            rel = math.sqrt(self.sse) / math.sqrt(self.xx) if self.xx else 'inf'
            denom = math.sqrt(self.xx) * math.sqrt(self.yy)
            cosine = max(-1., min(1., self.xy / denom)) if denom else 0.
        return dict(finite_pairs=self.n, max_abs_err=self.maximum, p99_9_abs_err=self.errors.percentile(),
                    p99_9_approx=self.errors.bins is not None, rmse=math.sqrt(self.sse / self.n),
                    mae=self.absolute / self.n, rel_l2_err=rel, sqnr_db=sqnr, cosine_sim=cosine,
                    exact_match_frac=self.equal / self.n)
