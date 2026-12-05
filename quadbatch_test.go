// Copyright (c) 2026, the go-numerics/integrate authors
// All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

package integrate

import (
	"errors"
	"math"
	"runtime/debug"
	"strings"
	"testing"
)

type batchCase struct {
	name string
	f    func(float64) float64
	a, b float64
	opts *QuadOptions
}

func batchCases() []batchCase {
	inf, ninf := math.Inf(1), math.Inf(-1)
	return []batchCase{
		{"smooth", math.Exp, 0, 1, nil},
		{"reversed", math.Sin, math.Pi, 0, nil},
		{"sqrt-singular", func(x float64) float64 { return 1 / math.Sqrt(x) }, 0, 1, nil},
		{"log-singular", math.Log, 0, 1, nil},
		{"oscillatory", func(x float64) float64 { return math.Sin(200 * x) }, 0, 10, &QuadOptions{Limit: 200}},
		{"kink", func(x float64) float64 { return math.Abs(x - 0.3) }, 0, 1, nil},
		{"divergent", func(x float64) float64 { return 1 / x }, 0, 1, nil},
		{"limit-hit", func(x float64) float64 { return math.Sin(1 / x) }, 0, 1, &QuadOptions{Limit: 3}},
		{"extrapolation", func(x float64) float64 { return math.Pow(x, -0.9) }, 0, 1, &QuadOptions{EpsAbs: -1, EpsRel: 1e-12, Limit: 100}},
		{"points", func(x float64) float64 { return math.Abs(x - 1.0/3) }, 0, 1, &QuadOptions{Points: []float64{1.0 / 3, 2}}},
		{"points-singular", func(x float64) float64 { return 1 / math.Sqrt(math.Abs(x-0.5)) }, 0, 1, &QuadOptions{Points: []float64{0.5}}},
		{"half-inf", func(x float64) float64 { return math.Exp(-x) }, 0, inf, nil},
		{"half-inf-algebraic", func(x float64) float64 { return 1 / (1 + x*x) }, 1, inf, nil},
		{"neg-half-inf", func(x float64) float64 { return math.Exp(x) }, ninf, 2, nil},
		{"neg-half-inf-reversed", func(x float64) float64 { return math.Exp(x) }, 2, ninf, nil},
		{"full-inf", func(x float64) float64 { return math.Exp(-x * x) }, ninf, inf, nil},
		{"full-inf-odd", func(x float64) float64 { return x * math.Exp(-x*x) }, ninf, inf, nil},
		{"full-inf-slow", func(x float64) float64 { return 1 / (1 + x*x) }, ninf, inf, &QuadOptions{EpsAbs: -1, EpsRel: 1e-13}},
		{"inf-oscillatory", func(x float64) float64 { return math.Sin(x) / (1 + x*x) }, 0, inf, &QuadOptions{Limit: 100}},
		{"inf-divergent", func(x float64) float64 { return 1 / (1 + math.Abs(x)) }, 0, inf, nil},
		{"inf-limit", func(x float64) float64 { return math.Cos(x*x) * math.Exp(-math.Abs(x)/50) }, ninf, inf, &QuadOptions{Limit: 4}},
		{"inf-peak", func(x float64) float64 { return math.Exp(-(x - 5) * (x - 5) * 40) }, ninf, inf, nil},
		{"zero-width", math.Exp, 1, 1, nil},
	}
}

func asBatch(f func(float64) float64, calls *int, sizes *[]int) func(xs, ys []float64) {
	return func(xs, ys []float64) {
		*calls++
		if sizes != nil {
			*sizes = append(*sizes, len(xs))
		}
		for i, x := range xs {
			ys[i] = f(x)
		}
	}
}

func sameQuad(t *testing.T, name string, got, want QuadResult, gerr, werr error) {
	t.Helper()
	if math.Float64bits(got.Value) != math.Float64bits(want.Value) ||
		math.Float64bits(got.AbsErr) != math.Float64bits(want.AbsErr) ||
		got.NEval != want.NEval || got.NIntervals != want.NIntervals {
		t.Errorf("%s: batch %+v, pointwise %+v", name, got, want)
	}
	var ge, we *QuadError
	if errors.As(gerr, &ge) != errors.As(werr, &we) || (ge != nil && ge.Ier != we.Ier) {
		t.Errorf("%s: batch error %v, pointwise error %v", name, gerr, werr)
	}
}

func TestQuadBatchEqualsQuad(t *testing.T) {
	for _, c := range batchCases() {
		want, werr := Quad(c.f, c.a, c.b, c.opts)
		var calls int
		got, gerr := QuadBatch(asBatch(c.f, &calls, nil), c.a, c.b, c.opts)
		sameQuad(t, c.name, got, want, gerr, werr)
		t.Logf("%-22s neval %5d intervals %3d calls %4d err %v", c.name, got.NEval, got.NIntervals, calls, gerr)
	}
}

// Calls = rules applied, and each call carries 21 nodes (finite), 15 (half
// range) or 30 (both ends infinite).
func TestQuadBatchCallCount(t *testing.T) {
	for _, c := range batchCases() {
		if c.a == c.b {
			continue
		}
		var calls int
		var sizes []int
		got, _ := QuadBatch(asBatch(c.f, &calls, &sizes), c.a, c.b, c.opts)
		per := 21
		if math.IsInf(c.a, 0) || math.IsInf(c.b, 0) {
			per = 15
		}
		if calls*per != got.NEval {
			t.Errorf("%s: %d calls of %d nodes, NEval %d", c.name, calls, per, got.NEval)
		}
		for _, s := range sizes {
			if s != per {
				t.Errorf("%s: call with %d nodes, want %d", c.name, s, per)
				break
			}
		}
	}
	// A finite smooth integrand needs exactly one rule application.
	var calls int
	if _, err := QuadBatch(asBatch(math.Exp, &calls, nil), 0, 1, nil); err != nil || calls != 1 {
		t.Errorf("exp on [0,1]: %d calls, err %v", calls, err)
	}
}

// On (-Inf, Inf) each rule application makes two calls of 15 nodes: the
// half-range nodes, then exactly their negations; calls = 2 x rules.
func TestQuadBatchDoublyInfiniteTwoCalls(t *testing.T) {
	inf := math.Inf(1)
	var batches [][]float64
	f := func(xs, ys []float64) {
		batches = append(batches, append([]float64(nil), xs...))
		for i, x := range xs {
			ys[i] = math.Exp(-x * x / 2)
		}
	}
	res, err := QuadBatch(f, -inf, inf, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(batches) == 0 || len(batches)%2 != 0 || len(batches)*15 != res.NEval {
		t.Fatalf("%d calls, NEval %d", len(batches), res.NEval)
	}
	for i := 0; i < len(batches); i += 2 {
		p, n := batches[i], batches[i+1]
		if len(p) != 15 || len(n) != 15 {
			t.Fatalf("sizes %d, %d", len(p), len(n))
		}
		for k := range p {
			if n[k] != -p[k] {
				t.Fatalf("rule %d node %d: %v is not the negation of %v", i/2, k, n[k], p[k])
			}
		}
	}
}

func TestQuadBatchInvalid(t *testing.T) {
	f := func(xs, ys []float64) {}
	cases := []struct {
		name   string
		a, b   float64
		o      *QuadOptions
		detail string
	}{
		{"weight", 0, 1, &QuadOptions{Weight: WeightCos, Omega: 1}, "weights"},
		{"limit", 0, 1, &QuadOptions{Limit: -1}, "Limit must be"},
		{"points", 0, 1, &QuadOptions{Points: []float64{0.5, 0.25}, Limit: 2}, "number of break points"},
		{"points on infinite range", 0, math.Inf(1), &QuadOptions{Points: []float64{1}}, "infinite range"},
		{"both tolerances off", 0, 1, &QuadOptions{EpsAbs: -1, EpsRel: -1}, "tolerances"},
		{"both tolerances off, infinite", 0, math.Inf(1), &QuadOptions{EpsAbs: -1, EpsRel: -1}, "tolerances"},
	}
	for _, c := range cases {
		r, err := QuadBatch(f, c.a, c.b, c.o)
		var qe *QuadError
		if !errors.Is(err, ErrInvalidInput) || !errors.As(err, &qe) || !strings.Contains(qe.Detail, c.detail) {
			t.Errorf("%s: err %v, want ErrInvalidInput mentioning %q", c.name, err, c.detail)
		}
		if r.Value != 0 || r.AbsErr != 0 || r.NEval != 0 || r.NIntervals != 0 {
			t.Errorf("%s: result %+v, want zero", c.name, r)
		}
	}
	// Limit 1 is the smallest valid value: it runs, and reports ErrLimit.
	if _, err := QuadBatch(asBatch(math.Sin, new(int), nil), 0, 1, &QuadOptions{Limit: 1, EpsRel: -1, EpsAbs: 1e-300}); errors.Is(err, ErrInvalidInput) {
		t.Errorf("Limit 1 refused: %v", err)
	}
	// Points exactly at the limit is refused, one fewer is accepted.
	if _, err := QuadBatch(func(xs, ys []float64) { clear(ys) }, 0, 1, &QuadOptions{Points: []float64{0.5, 0.25}, Limit: 3}); errors.Is(err, ErrInvalidInput) {
		t.Errorf("two points, limit 3: %v", err)
	}
}

// The hot loop allocates nothing per rule application: allocations do not
// grow with the number of subdivisions.
func TestQuadBatchNoAllocPerCall(t *testing.T) {
	easy := func(xs, ys []float64) {
		for i, x := range xs {
			ys[i] = math.Sin(1 / x)
		}
	}
	hard := func(xs, ys []float64) {
		for i, x := range xs {
			s := math.Sin(2000 * x)
			ys[i] = s * s
		}
	}
	// Same Limit (the workspace is sized by it), very different rule counts.
	o := &QuadOptions{Limit: 1000}
	assertQuadBatchAllocBound(t, easy, hard, 0.9, 1, 0, 1, 1, 350, o)
}

// poolMissAllocs is the slack under -race ONLY (without -race the bound is
// exact, 0, with the GC off and the pool warm). It is what ONE workspace that
// misses wsPool costs, measured (not assumed) with a runtime.GC pair inside
// AllocsPerRun: 9 = the 7 of newWorkspace (struct and six lists) + 2 that
// sync.Pool makes to rebuild its per-P table. Under the race detector sync.Pool
// drops one Put in four on purpose (sync/pool.go), so a call can miss the pool
// with no collection at all. AllocsPerRun excludes its warm-up call and divides by
// the run count, so a miss on every measured run adds at most poolMissAllocs to
// the hard case. Every call takes one workspace; nothing else differs between
// the easy and the hard case.
const poolMissAllocs = 9

// assertQuadBatchAllocBound checks that a hard QuadBatch call (many rule
// applications) allocates no more than an easy one with the same options (so
// the same workspace size): exactly 0 more without -race, at most
// poolMissAllocs more under -race. Both must converge without error:
// an error value is an allocation of its own, which would shift the baseline.
// The hard case must make at least minIntervals intervals (350 finite, 400
// infinite, 300 break points), about two rule applications each, so that an
// allocation every 16 rules exceeds the bound.
func assertQuadBatchAllocBound(t *testing.T, easy, hard func(xs, ys []float64), ea, eb, ha, hb float64, easyIntervals, minIntervals int, o *QuadOptions) {
	t.Helper()
	re, err := QuadBatch(easy, ea, eb, o)
	if err != nil {
		t.Fatalf("the easy case failed: %v", err)
	}
	// The easy case is the baseline: it must stay minimal (one interval per
	// segment), or a leak that grows by append hides in its own allocations.
	if re.NIntervals != easyIntervals {
		t.Fatalf("the easy case used %d intervals, want %d", re.NIntervals, easyIntervals)
	}
	r, err := QuadBatch(hard, ha, hb, o)
	if err != nil {
		t.Fatalf("the hard case failed: %v", err)
	}
	if r.NIntervals < minIntervals {
		t.Fatalf("the hard case used only %d intervals (want >= %d)", r.NIntervals, minIntervals)
	}
	slack := float64(poolMissAllocs)
	if !raceOn {
		// No collection, so sync.Pool is never cleared, and the calls above
		// have put the workspace back: no call can miss. The bound is exact.
		defer debug.SetGCPercent(debug.SetGCPercent(-1))
		// An external GOMEMLIMIT forces a collection even with the GC off.
		defer debug.SetMemoryLimit(debug.SetMemoryLimit(math.MaxInt64))
		slack = 0
	}
	small := testing.AllocsPerRun(5, func() { _, _ = QuadBatch(easy, ea, eb, o) })
	large := testing.AllocsPerRun(5, func() { _, _ = QuadBatch(hard, ha, hb, o) })
	if large-small > slack {
		t.Errorf("allocations grow with the rule count: %v (%d intervals) vs %v (%d intervals)", small, re.NIntervals, large, r.NIntervals)
	}
}

// The infinite-range paths (QAGI) allocate nothing per rule application either.
// A call takes ONE workspace (qagsCore), exactly as on a finite range; the
// buffers of the transformed rule are fixed arrays of QuadBatch's frame, the
// same for any rule count. So the bound is exact 0 without -race, and one
// workspace miss (poolMissAllocs) under -race.
// (-Inf, Inf) makes two 15-node calls per rule, so its allocations per rule
// would double a leak, not hide it. The hard integrands converge (QuadBatch
// returns a nil error), with at least 400 intervals (the floor).
func TestQuadBatchNoAllocInfinite(t *testing.T) {
	// 1/(1+|x|)^2 becomes the constant 1 (the constant 2 once folded) under the
	// QAGI substitution x = (1-t)/t, so the rule is exact and one interval does.
	easy := func(xs, ys []float64) {
		for i, x := range xs {
			u := 1 + math.Abs(x)
			ys[i] = 1 / (u * u)
		}
	}
	// Oscillating and even, so that the fold f(x)+f(-x) of (-Inf, Inf) does not
	// cancel it away.
	hardBoth := func(xs, ys []float64) {
		for i, x := range xs {
			s := math.Sin(40 * x)
			ys[i] = math.Exp(-x*x/100) * (1 + s*s)
		}
	}
	// Singular oscillation at 0, kept out of the range.
	hardHalf := func(xs, ys []float64) {
		for i, x := range xs {
			ys[i] = math.Exp(-math.Abs(x)) * (1 + math.Sin(1/x))
		}
	}
	inf := math.Inf(1)
	for _, c := range []struct {
		name   string
		ea, eb float64
		ha, hb float64
		hard   func(xs, ys []float64)
	}{
		{"both", -inf, inf, -inf, inf, hardBoth},
		{"lower bound", 0, inf, 3e-4, inf, hardHalf},
		{"upper bound", -inf, 0, -inf, -3e-4, hardHalf},
	} {
		t.Run(c.name, func(t *testing.T) {
			assertQuadBatchAllocBound(t, easy, c.hard, c.ea, c.eb, c.ha, c.hb, 1, 400, &QuadOptions{Limit: 1000})
		})
	}
}

// The break-point path (QAGP) allocates nothing per rule application. Per call
// it takes one workspace (qagpeRule), plus pts and ndin and the filtered points
// of uniqueInside, whose sizes depend on the NUMBER of break points, not on the
// rule count: they are the same in the easy and the hard case (same Points) and
// cancel in the difference. The bound is therefore exact 0 without -race and
// one workspace miss (poolMissAllocs) under -race, as on the finite path; the
// hard case must make at least 300 intervals.
func TestQuadBatchNoAllocBreakPoints(t *testing.T) {
	easy := func(xs, ys []float64) {
		for i, x := range xs {
			ys[i] = math.Exp(-x)
		}
	}
	hard := func(xs, ys []float64) {
		for i, x := range xs {
			s := math.Sin(2000 * x)
			ys[i] = s * s
		}
	}
	// The easy case is one interval per segment: 3 break points, 4 segments.
	o := &QuadOptions{Limit: 1000, Points: []float64{0.95, 0.99, 0.995}}
	assertQuadBatchAllocBound(t, easy, hard, 0.9, 1, 0, 1, 4, 300, o)
}

func BenchmarkQuadBatchVsPointwise(b *testing.B) {
	g := func(x float64) float64 { return math.Sin(1/x) * math.Sqrt(x) }
	b.Run("pointwise", func(b *testing.B) {
		for range b.N {
			_, _ = Quad(g, 0.001, 1, &QuadOptions{Limit: 200})
		}
	})
	b.Run("batch", func(b *testing.B) {
		f := func(xs, ys []float64) {
			for i, x := range xs {
				ys[i] = g(x)
			}
		}
		for range b.N {
			_, _ = QuadBatch(f, 0.001, 1, &QuadOptions{Limit: 200})
		}
	})
}
