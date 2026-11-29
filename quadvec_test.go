// Copyright (c) 2026, the go-numerics/integrate authors
// All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

package integrate

import (
	"errors"
	"math"
	"testing"
)

func TestQuadVecClosedForms(t *testing.T) {
	// ∫₀^π (sin x, cos x, x²) dx = (2, 0, π³/3).
	f := func(x float64, out []float64) {
		out[0], out[1], out[2] = math.Sin(x), math.Cos(x), x*x
	}
	r, err := QuadVec(f, 3, 0, math.Pi, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{2, 0, math.Pi * math.Pi * math.Pi / 3}
	for i, w := range want {
		if math.Abs(r.Value[i]-w) > 1e-8*math.Max(1, math.Abs(w)) {
			t.Errorf("component %d: %v want %v", i, r.Value[i], w)
		}
	}
	if r.Neval != 21*(2*r.Subintervals-1) {
		t.Errorf("neval %d for %d subintervals", r.Neval, r.Subintervals)
	}
	// Reversed bounds negate.
	rr, err := QuadVec(f, 3, math.Pi, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if rr.Value[i] != -r.Value[i] {
			t.Errorf("reversed %d: %v vs %v", i, rr.Value[i], r.Value[i])
		}
	}
	// A degenerate interval is zero without evaluating f.
	z, err := QuadVec(func(float64, []float64) { t.Fatal("called") }, 2, 1, 1, nil)
	if err != nil || z.Value[0] != 0 || len(z.Value) != 2 {
		t.Errorf("degenerate: %+v %v", z, err)
	}
}

func TestQuadVecMatchesQuadPerComponent(t *testing.T) {
	comps := []func(float64) float64{
		func(x float64) float64 { return math.Exp(-x * x) },
		func(x float64) float64 { return math.Sqrt(x) }, // endpoint singularity in the derivative
		func(x float64) float64 { return math.Log(x) },  // log singularity
		func(x float64) float64 { return 1 / (1 + 25*x*x) },
	}
	f := func(x float64, out []float64) {
		for i, c := range comps {
			out[i] = c(x)
		}
	}
	o := &QuadVecOptions{EpsRel: 1e-10}
	r, err := QuadVec(f, len(comps), 0, 1, o)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range comps {
		q, err := Quad(c, 0, 1, &QuadOptions{EpsAbs: 1e-13, EpsRel: 1e-13})
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(r.Value[i]-q.Value) > 1e-9*math.Max(1, math.Abs(q.Value)) {
			t.Errorf("component %d: QuadVec %v, Quad %v", i, r.Value[i], q.Value)
		}
	}
}

func TestQuadVecLimitAndErrors(t *testing.T) {
	// 1/√x needs many subdivisions; a limit of 3 must report it, with the
	// best estimate still returned.
	f := func(x float64, out []float64) { out[0] = 1 / math.Sqrt(x) }
	r, err := QuadVec(f, 1, 0, 1, &QuadVecOptions{Limit: 3})
	if !errors.Is(err, ErrQuadVecLimit) {
		t.Fatalf("err %v", err)
	}
	if r.Subintervals != 3 || len(r.Value) != 1 || r.Value[0] <= 0 || r.Err <= 0 {
		t.Errorf("result %+v", r)
	}
	for _, bad := range []struct {
		n    int
		a, b float64
		o    *QuadVecOptions
	}{
		{0, 0, 1, nil},
		{1, math.NaN(), 1, nil},
		{1, 0, math.Inf(1), nil},
		{1, 0, 1, &QuadVecOptions{EpsAbs: -1}},
		{1, 0, 1, &QuadVecOptions{EpsRel: -1}},
		{1, 0, 1, &QuadVecOptions{Limit: -1}},
	} {
		if _, err := QuadVec(f, bad.n, bad.a, bad.b, bad.o); err == nil {
			t.Errorf("%+v accepted", bad)
		}
	}
	// An interval too narrow to split in floating point stops with the limit
	// error instead of looping: a jump function at a representable midpoint
	// pair.
	a := 1.0
	b := math.Nextafter(a, 2)
	jump := func(x float64, out []float64) {
		if x > a {
			out[0] = 1e6
		} else {
			out[0] = 0
		}
	}
	if _, err := QuadVec(jump, 1, a, b, &QuadVecOptions{EpsAbs: 1e-30, EpsRel: 1e-30}); err != nil && !errors.Is(err, ErrQuadVecLimit) {
		t.Errorf("narrow interval: %v", err)
	}
}

func TestQuadVecExactPolynomial(t *testing.T) {
	// GK21 integrates degree <= 31 exactly: one subinterval suffices.
	f := func(x float64, out []float64) { out[0], out[1] = math.Pow(x, 20), x }
	r, err := QuadVec(f, 2, 0, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Subintervals != 1 || r.Neval != 21 {
		t.Errorf("subintervals %d neval %d", r.Subintervals, r.Neval)
	}
	if math.Abs(r.Value[0]-math.Pow(2, 21)/21) > 1e-9*math.Pow(2, 21)/21 || math.Abs(r.Value[1]-2) > 1e-14 {
		t.Errorf("values %v", r.Value)
	}
}

func TestQuadVecUnsplittable(t *testing.T) {
	// An interval of one ulp cannot be bisected in floating point: the
	// bit-noise integrand keeps the error above the tolerance, so QuadVec
	// stops refining and reports the limit with its best estimate.
	a := 1.0
	b := math.Nextafter(a, 2)
	f := func(x float64, out []float64) { out[0] = float64(math.Float64bits(x) % 7) }
	r, err := QuadVec(f, 1, a, b, nil)
	if !errors.Is(err, ErrQuadVecLimit) {
		t.Fatalf("err = %v, want ErrQuadVecLimit", err)
	}
	if r.Subintervals != 1 {
		t.Errorf("subintervals = %d, want 1", r.Subintervals)
	}
}
