// Copyright (c) 2026, the go-numerics/integrate authors
// All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

package integrate

import "math"

// QuadBatch is Quad for an integrand that evaluates many points at once.
//
// f receives the nodes xs of ONE rule application and must store f(xs[i]) in
// ys[i]; len(xs) == len(ys), and both slices are reused between calls, so f
// must not keep them. The number of nodes is 21 per Gauss–Kronrod 21-point
// rule on a finite range (QAGS and, with Points, QAGP) and 15 per transformed
// 15-point rule on a half-infinite range (QAGI). On (-Inf, +Inf) the rule
// folds f(x)+f(-x), so each application makes two calls of 15 nodes: first the
// 15 of the half range, then their 15 mirror images (as R's integrate does).
// The nodes are the values of
// the original variable x, exactly the arguments Quad would hand to a
// pointwise f.
//
// Value, AbsErr, NEval, NIntervals and the error are bit-identical to
// Quad(g, a, b, opts) with g(x) = the pointwise form of f. The calling
// convention is that of R's integrate (a vector of nodes in, a vector of the
// same length out). Weights are not supported: opts.Weight must be
// WeightNone, otherwise the error is an ErrInvalidInput *QuadError.
func QuadBatch(f func(xs, ys []float64), a, b float64, opts *QuadOptions) (QuadResult, error) {
	var o QuadOptions
	if opts != nil {
		o = *opts
	}
	epsabs := orDefault(o.EpsAbs, DefaultEpsAbs)
	epsrel := orDefault(o.EpsRel, DefaultEpsRel)
	limit := intOr(o.Limit, DefaultLimit)
	if limit < 1 {
		return QuadResult{}, invalid("Limit must be at least 1")
	}
	if o.Weight != WeightNone {
		return QuadResult{}, invalid("QuadBatch does not support weights")
	}
	if a == b {
		return QuadResult{}, nil
	}
	flip := b < a
	if flip {
		a, b = b, a
	}
	ainf, binf := math.IsInf(a, -1), math.IsInf(b, 1)
	var r qout
	var buf [30]float64
	var out [30]float64
	switch {
	case o.Points != nil:
		if ainf || binf {
			return QuadResult{}, invalid("break points cannot be used on an infinite range")
		}
		pts := uniqueInside(o.Points, a, b)
		if len(pts) >= limit {
			return QuadResult{}, invalid("number of break points (%d) must be less than Limit (%d)", len(pts), limit)
		}
		r = qagpeRule(batchRule21(f, buf[:21], out[:21]), a, b, pts, epsabs, epsrel, limit)
	case ainf && binf:
		r = qagieRule(batchRule15i(f, buf[:30], out[:30], 0, 2), 2, epsabs, epsrel, limit)
	case binf:
		r = qagieRule(batchRule15i(f, buf[:15], out[:15], a, 1), 1, epsabs, epsrel, limit)
	case ainf:
		r = qagieRule(batchRule15i(f, buf[:15], out[:15], b, -1), -1, epsabs, epsrel, limit)
	default:
		r = qagseRule(batchRule21(f, buf[:21], out[:21]), a, b, epsabs, epsrel, limit)
	}
	if r.ier == 6 {
		return QuadResult{}, invalid("tolerances: with EpsAbs off, EpsRel must exceed max(50·eps, 5e-29)")
	}
	if flip {
		r.result = -r.result
	}
	res := QuadResult{Value: r.result, AbsErr: r.abserr, NEval: r.neval, NIntervals: r.last}
	if r.ier != 0 {
		return res, &QuadError{Ier: r.ier}
	}
	return res, nil
}

// batchRule21 returns the 21-point rule of QUADPACK's dqk21 with one call of
// f per application. The node order is the pointwise one: centre, then the
// pairs (c-h·x, c+h·x) of the Gauss–Kronrod abscissae 1, 3, 5, 7, 9, then
// 0, 2, 4, 6, 8. The arithmetic below is qk21's, statement for statement.
func batchRule21(f func(xs, ys []float64), xs, ys []float64) ruleFunc {
	return func(a, b float64) (result, abserr, resabs, resasc float64) {
		var fv1, fv2 [10]float64
		centr := 0.5 * (a + b)
		hlgth := 0.5 * (b - a)
		dhlgth := math.Abs(hlgth)
		xs[0] = centr
		for j := 1; j <= 5; j++ {
			absc := hlgth * xgk21[2*j-1]
			xs[2*j-1] = centr - absc
			xs[2*j] = centr + absc
		}
		for j := 1; j <= 5; j++ {
			absc := hlgth * xgk21[2*j-2]
			xs[10+2*j-1] = centr - absc
			xs[10+2*j] = centr + absc
		}
		f(xs, ys)
		resg := 0.0
		fc := ys[0]
		resk := wgk21[10] * fc
		resabs = math.Abs(resk)
		for j := 1; j <= 5; j++ {
			jtw := 2*j - 1
			fval1 := ys[2*j-1]
			fval2 := ys[2*j]
			fv1[jtw] = fval1
			fv2[jtw] = fval2
			fsum := fval1 + fval2
			resg += wg10[j-1] * fsum
			resk += wgk21[jtw] * fsum
			resabs += wgk21[jtw] * (math.Abs(fval1) + math.Abs(fval2))
		}
		for j := 1; j <= 5; j++ {
			jtwm1 := 2*j - 2
			fval1 := ys[10+2*j-1]
			fval2 := ys[10+2*j]
			fv1[jtwm1] = fval1
			fv2[jtwm1] = fval2
			fsum := fval1 + fval2
			resk += wgk21[jtwm1] * fsum
			resabs += wgk21[jtwm1] * (math.Abs(fval1) + math.Abs(fval2))
		}
		reskh := resk * 0.5
		resasc = wgk21[10] * math.Abs(fc-reskh)
		for j := 0; j < 10; j++ {
			resasc += wgk21[j] * (math.Abs(fv1[j]-reskh) + math.Abs(fv2[j]-reskh))
		}
		result = resk * hlgth
		resabs *= dhlgth
		resasc *= dhlgth
		abserr = scaleErr(math.Abs((resk-resg)*hlgth), resabs, resasc)
		return result, abserr, resabs, resasc
	}
}

// batchRule15i returns the transformed 15-point rule of dqk15i with one call
// of f per application. xs holds 15 nodes (inf = ±1) or 30 (inf = 2, the
// second 15 being the negated first 15, passed in a second call). The node order is the pointwise one:
// the centre, then t1, t2 for each of the 7 abscissae.
func batchRule15i(f func(xs, ys []float64), xs, ys []float64, boun float64, inf int) ruleFunc {
	dinf := float64(min(1, inf))
	return func(a, b float64) (result, abserr, resabs, resasc float64) {
		var fv1, fv2 [7]float64
		var absc1s, absc2s [7]float64
		centr := 0.5 * (a + b)
		hlgth := 0.5 * (b - a)
		xs[0] = boun + dinf*(1-centr)/centr
		for j := 0; j < 7; j++ {
			absc := hlgth * xgk15[j]
			absc1 := centr - absc
			absc2 := centr + absc
			absc1s[j], absc2s[j] = absc1, absc2
			xs[1+2*j] = boun + dinf*(1-absc1)/absc1
			xs[2+2*j] = boun + dinf*(1-absc2)/absc2
		}
		f(xs[:15], ys[:15])
		if inf == 2 {
			for k := 0; k < 15; k++ {
				xs[15+k] = -xs[k]
			}
			f(xs[15:30], ys[15:30])
		}
		fval1 := ys[0]
		if inf == 2 {
			fval1 += ys[15]
		}
		fc := (fval1 / centr) / centr
		resg := wg7i[7] * fc
		resk := wgk15[7] * fc
		resabs = math.Abs(resk)
		for j := 0; j < 7; j++ {
			v1 := ys[1+2*j]
			v2 := ys[2+2*j]
			if inf == 2 {
				v1 += ys[16+2*j]
				v2 += ys[17+2*j]
			}
			v1 = (v1 / absc1s[j]) / absc1s[j]
			v2 = (v2 / absc2s[j]) / absc2s[j]
			fv1[j] = v1
			fv2[j] = v2
			fsum := v1 + v2
			resg += wg7i[j] * fsum
			resk += wgk15[j] * fsum
			resabs += wgk15[j] * (math.Abs(v1) + math.Abs(v2))
		}
		reskh := resk * 0.5
		resasc = wgk15[7] * math.Abs(fc-reskh)
		for j := 0; j < 7; j++ {
			resasc += wgk15[j] * (math.Abs(fv1[j]-reskh) + math.Abs(fv2[j]-reskh))
		}
		result = resk * hlgth
		resasc *= hlgth
		resabs *= hlgth
		abserr = scaleErr(math.Abs((resk-resg)*hlgth), resabs, resasc)
		return result, abserr, resabs, resasc
	}
}
