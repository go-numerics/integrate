// Copyright (c) 2026, the go-numerics/integrate authors
// All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

package integrate

import (
	"container/heap"
	"errors"
	"fmt"
	"math"
)

// ErrQuadVecLimit reports that QuadVec reached Limit subintervals before the
// tolerance was met; the result returned with it is the best estimate.
var ErrQuadVecLimit = errors.New("integrate: QuadVec subdivision limit reached before the tolerance was met")

// QuadVecOptions configures QuadVec. Zero values select the defaults of
// scipy.integrate.quad_vec: EpsAbs 1e-200, EpsRel 1e-8, Limit 10000.
type QuadVecOptions struct {
	EpsAbs, EpsRel float64
	// Limit bounds the number of subintervals.
	Limit int
}

// QuadVecResult is the outcome of QuadVec.
type QuadVecResult struct {
	// Value is the integral, one entry per component.
	Value []float64
	// Err is the estimated error in the Euclidean norm of Value.
	Err float64
	// Neval counts evaluations of the integrand (21 per subinterval).
	Neval int
	// Subintervals is the number of subintervals at the end.
	Subintervals int
}

type qvInterval struct {
	a, b float64
	val  []float64
	err  float64
}

type qvHeap []*qvInterval

func (h qvHeap) Len() int           { return len(h) }
func (h qvHeap) Less(i, j int) bool { return h[i].err > h[j].err }
func (h qvHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *qvHeap) Push(x any)        { *h = append(*h, x.(*qvInterval)) }
func (h *qvHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

// QuadVec integrates the vector-valued function f over the finite interval
// [a, b]: f(x, out) must fill out (length n) with the n components at x.
// The scheme is the one of scipy.integrate.quad_vec for a finite interval:
// the 21-point Gauss–Kronrod rule on each subinterval, the error of an
// interval the Euclidean norm of the difference between the Kronrod and
// the embedded Gauss estimates, and global adaptivity (the subinterval of
// largest error is bisected) until the summed error is at most
// max(EpsAbs, EpsRel·‖Value‖₂).
//
// One call evaluates all components at each node, so the cost of an
// n-component integral is that of one adaptive run, not n. f is called
// from the calling goroutine only; out is reused between calls and must not
// be retained. Unlike Quad, the QUADPACK error rescaling is not applied
// (SciPy's quad_vec does not either), and infinite ranges are not
// supported. A reversed interval gives the negated integral.
func QuadVec(f func(x float64, out []float64), n int, a, b float64, opts *QuadVecOptions) (QuadVecResult, error) {
	if n <= 0 {
		return QuadVecResult{}, invalid("QuadVec: n = %d must be positive", n)
	}
	if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return QuadVecResult{}, invalid("QuadVec: the interval [%g, %g] must be finite", a, b)
	}
	var o QuadVecOptions
	if opts != nil {
		o = *opts
	}
	if o.EpsAbs < 0 || o.EpsRel < 0 || o.Limit < 0 {
		return QuadVecResult{}, invalid("QuadVec: negative tolerance or limit")
	}
	epsabs := orDefault(o.EpsAbs, 1e-200)
	epsrel := orDefault(o.EpsRel, 1e-8)
	limit := intOr(o.Limit, 10000)

	res := QuadVecResult{Value: make([]float64, n)}
	if a == b {
		return res, nil
	}
	sign := 1.0
	lo, hi := a, b
	if lo > hi {
		lo, hi = hi, lo
		sign = -1
	}
	sc := newQVScratch(n)
	h := &qvHeap{}
	first := sc.rule(f, lo, hi)
	*h = append(*h, first)
	neval := 21
	total := make([]float64, n)
	for {
		// Sum the intervals afresh each time: no drift from add/subtract.
		for i := range total {
			total[i] = 0
		}
		var errSum float64
		for _, iv := range *h {
			for i, v := range iv.val {
				total[i] += v
			}
			errSum += iv.err
		}
		tol := math.Max(epsabs, epsrel*norm2(total))
		if errSum <= tol || h.Len() >= limit {
			for i := range total {
				res.Value[i] = sign * total[i]
			}
			res.Err = errSum
			res.Neval = neval
			res.Subintervals = h.Len()
			if errSum > tol {
				return res, fmt.Errorf("%w (error %g > tolerance %g)", ErrQuadVecLimit, errSum, tol)
			}
			return res, nil
		}
		worst := heap.Pop(h).(*qvInterval)
		mid := 0.5 * (worst.a + worst.b)
		if mid <= worst.a || mid >= worst.b {
			// Not splittable in floating point: keep it, stop refining.
			heap.Push(h, worst)
			limit = h.Len()
			continue
		}
		heap.Push(h, sc.rule(f, worst.a, mid))
		heap.Push(h, sc.rule(f, mid, worst.b))
		neval += 42
	}
}

func norm2(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x * x
	}
	return math.Sqrt(s)
}

type qvScratch struct {
	n                   int
	fc                  []float64
	fv1, fv2, g, k, tmp []float64
}

func newQVScratch(n int) *qvScratch {
	return &qvScratch{n: n, fc: make([]float64, n), fv1: make([]float64, n), fv2: make([]float64, n),
		g: make([]float64, n), k: make([]float64, n), tmp: make([]float64, n)}
}

// rule applies the 21-point Gauss–Kronrod rule to every component on [a, b].
func (s *qvScratch) rule(f func(float64, []float64), a, b float64) *qvInterval {
	n := s.n
	centr := 0.5 * (a + b)
	hlgth := 0.5 * (b - a)
	for i := range s.g {
		s.g[i], s.k[i] = 0, 0
	}
	f(centr, s.fc)
	for i := 0; i < n; i++ {
		s.k[i] = wgk21[10] * s.fc[i]
	}
	// Gauss nodes are the odd (zero-based 1,3,..) Kronrod nodes.
	for j := 0; j < 10; j++ {
		absc := hlgth * xgk21[j]
		f(centr-absc, s.fv1)
		f(centr+absc, s.fv2)
		for i := 0; i < n; i++ {
			sum := s.fv1[i] + s.fv2[i]
			s.k[i] += wgk21[j] * sum
			if j%2 == 1 {
				s.g[i] += wg10[j/2] * sum
			}
		}
	}
	iv := &qvInterval{a: a, b: b, val: make([]float64, n)}
	var e2 float64
	for i := 0; i < n; i++ {
		iv.val[i] = s.k[i] * hlgth
		d := (s.k[i] - s.g[i]) * hlgth
		e2 += d * d
	}
	iv.err = math.Sqrt(e2)
	return iv
}
