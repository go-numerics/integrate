<p align="center"><img src="https://raw.githubusercontent.com/go-numerics/brand/main/social/go-numerics.png" alt="go-numerics/integrate" width="720"></p>

# integrate

[![Docs](https://img.shields.io/badge/docs-hugo%20%2B%20hextra-7445AD)](https://go-numerics.github.io/docs/latest/integrate/)
[![pkg.go.dev](https://img.shields.io/badge/pkg.go.dev-integrate-007d9c?logo=go&logoColor=white)](https://pkg.go.dev/github.com/go-numerics/integrate)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-7445AD)](LICENSE)

Numerical integration and ODE solvers in pure Go (`CGO_ENABLED=0`): adaptive
quadrature (QUADPACK), fixed and sample rules, multiple integrals, and initial
value problems with RK45, RK23, DOP853, Radau, BDF and ODEPACK's LSODA
(automatic Adams/BDF switching) — the functionality of `scipy.integrate` for the Go scientific
stack ([go-ndarray](https://github.com/go-ndarray/ndarray), go-plot,
go-notebook), with the same algorithms, defaults and diagnostics.

🌐 **[Website](https://go-numerics.github.io)** · 📚 **[Documentation](https://go-numerics.github.io/docs/latest/integrate/)**

```
go get github.com/go-numerics/integrate
```

## Headline numbers

* **Same algorithms, same paths.** QUADPACK is ported from the netlib Fortran;
  the ODE methods follow SciPy's implementations step for step. Against SciPy
  1.18.1, 116 of 124 fixture integrals take exactly SciPy's subdivision path
  (same evaluation count, value to 1e-12), and 110 of 120 `solve_ivp` runs of
  the ported methods take exactly SciPy's steps (same nfev, steps, njev, nlu).
  The remaining differences are explained in
  [docs/verification.md](docs/verification.md): roundoff-limited paths that
  depend on the last bit, and three integrals where SciPy's C translation of
  QUADPACK departs from the Fortran and this port agrees with the Fortran.
* **Measured against SciPy** under [refbench](https://github.com/go-scikit/refbench)
  ([docs/perf.md](docs/perf.md)): one case per public function, the same data
  and the same number of integrand calls on both sides, `quad` also with
  compiled (libm) callbacks so that no Python runs in SciPy's integrator. The
  arm64 table ([docs/perf-table-arm64.md](docs/perf-table-arm64.md), one core,
  host load under 8, 2026-11-13) has every row faster than SciPy: `quad` takes
  0.08–0.29 of SciPy's time, `solve_ivp` 0.01–0.06, `odeint` 0.08–0.13, the
  array rules 0.19–0.69. The amd64 table holds allocation counts only, its
  timings deferred until an amd64 host is idle. The October 2026 timings, taken
  at a host load above 8, are kept in
  [docs/perf-legacy.md](docs/perf-legacy.md) and carry no verdict.
* **LSODA, faithful or faster.** `Method: LSODA` in `SolveIVP` and `Odeint` is
  ODEPACK's lsoda as SciPy 1.18.1 ships it (automatic Adams/BDF switching).
  With `Exact: true` it equals SciPy's `lsoda.c` exactly: the same steps and the
  same number of right-hand-side calls. Without it, the default path may differ
  from `lsoda.c` within a stated accuracy contract (checked against 300-bit
  `math/big` references, see [docs/design.md](docs/design.md)), and from 32
  equations up the dense linear algebra, the rescaling, the Pascal update and
  the weighted max-norm run on the [go-simd/floats](https://github.com/go-simd/floats)
  kernels, bit-identical to the loops they replace. The row `SolveIVP
  Diffusion200 LSODA` (a 200-equation diffusion problem, where those kernels
  apply) is in [docs/perf-table-arm64.md](docs/perf-table-arm64.md), measured
  against SciPy's LSODA on the same problem.
* **Verified.** Fixtures from SciPy and mpmath, the netlib Fortran as a second
  oracle, a negative control on the coefficients, 100 % statement coverage
  with `-race`, CI lanes on amd64, arm64, riscv64, loong64, ppc64le, s390x,
  386 and arm.

## From SciPy to Go

| SciPy | Go |
|---|---|
| `quad(f, a, b)` | `integrate.Quad(f, a, b, nil)` |
| `quad(f, 0, np.inf)` | `integrate.Quad(f, 0, math.Inf(1), nil)` |
| `quad(f, a, b, epsabs=0, epsrel=1e-12, limit=200)` | `Quad(f, a, b, &integrate.QuadOptions{EpsAbs: -1, EpsRel: 1e-12, Limit: 200})` |
| `quad(f, a, b, points=[c])` | `Quad(f, a, b, &integrate.QuadOptions{Points: []float64{c}})` |
| `quad(f, a, b, weight="cos", wvar=w)` (also `"sin"`, infinite b) | `Quad(f, a, b, &integrate.QuadOptions{Weight: integrate.WeightCos, Omega: w})` |
| `quad(f, a, b, weight="alg", wvar=(al, be))` (`"alg-loga"`, `"alg-logb"`, `"alg-log"`) | `Quad(f, a, b, &integrate.QuadOptions{Weight: integrate.WeightAlg, Alpha: al, Beta: be})` |
| `quad(f, a, b, weight="cauchy", wvar=c)` | `Quad(f, a, b, &integrate.QuadOptions{Weight: integrate.WeightCauchy, C: c})` |
| `IntegrationWarning` (ier 1–5, 7) | `*integrate.QuadError` returned with the result; `errors.Is(err, integrate.ErrRoundoff)` … |
| `dblquad(f, a, b, gfun, hfun)` | `integrate.DblQuad(f, a, b, gfun, hfun, nil)`, constants as `integrate.Const(v)` |
| `tplquad(f, a, b, g, h, q, r)` | `integrate.TplQuad(f, a, b, g, h, q, r, nil)` |
| `quad_vec(f, a, b, epsabs, epsrel, limit)` (finite `a`, `b`) | `QuadVec(f, n, a, b, &integrate.QuadVecOptions{...})`, `f(x, out []float64)` fills `out` |
| an integrand that takes a vector of nodes and returns a vector (R's `integrate(f, a, b)` convention) | `QuadBatch(f, a, b, opts)`, `f(xs, ys []float64)` fills `ys`; one call per rule application (21 nodes, 15 on a half-infinite range; on both ends infinite, two calls of 15: the nodes, then their negations, as R does), same value, `AbsErr`, `NEval` and error as `Quad` bit for bit |
| `nquad(f, ranges, opts=...)` | `integrate.NQuad(f, ranges, &integrate.NQuadOptions{...})` |
| `fixed_quad(f, a, b, n=5)` | `integrate.FixedQuad(f, a, b, 5)` |
| `romberg(f, a, b)` (SciPy < 1.15) | `integrate.Romberg(f, a, b, nil)` |
| `trapezoid(y, x)`, `simpson(y, x=x)`, `cumulative_trapezoid(y, x, initial=0)`, `romb(y, dx)` | `Trapezoid(y, x, 0)`, `Simpson(y, x, 0)`, `CumulativeTrapezoid(y, x, 0, true)`, `Romb(y, dx)`; `TrapezoidND`, `SimpsonND`, `CumulativeTrapezoidND` take an `*ndarray.Array` and an axis |
| `solve_ivp(fun, (t0, tf), y0)` | `integrate.SolveIVP(f, [2]float64{t0, tf}, y0, nil)` |
| `method="Radau"`, `rtol=1e-6`, `atol=[...]`, `max_step`, `first_step`, `jac` | `&integrate.IVPOptions{Method: integrate.Radau, RTol: 1e-6, ATolVec: []float64{...}, MaxStep: …, FirstStep: …, Jac: …}` |
| `t_eval=ts`, `dense_output=True`, `sol.sol(t)` | `TEval: ts`, `DenseOutput: true`, `sol.Sol.Eval(t)` |
| `events=[g]` with `g.terminal = True`, `g.direction = -1` | `Events: []integrate.Event{{F: g, Terminal: 1, Direction: -1}}` |
| `sol.t`, `sol.y`, `sol.t_events`, `sol.nfev` | `sol.T`, `sol.Y` (`sol.YArray()` for SciPy's n × len(t) ndarray), `sol.TEvents`, `sol.NFev` |
| `odeint(func, y0, t, tfirst=True)` | `integrate.Odeint(f, y0, t, nil)` → len(t) × n `*ndarray.Array` and an info record |

A right-hand side writes its derivative instead of returning it:

```go
// SciPy: def lotka(t, y): return [1.5*y[0] - y[0]*y[1], -3*y[1] + y[0]*y[1]]
lotka := func(t float64, y, dydt []float64) {
	dydt[0] = 1.5*y[0] - y[0]*y[1]
	dydt[1] = -3*y[1] + y[0]*y[1]
}
sol, err := integrate.SolveIVP(lotka, [2]float64{0, 15}, []float64{10, 5}, nil)
// sol.NFev == 470, len(sol.T) == 57 — the same as SciPy's solve_ivp.
```

A stiff problem with an event:

```go
const mu = 1000
vdp := func(t float64, y, dydt []float64) {
	dydt[0] = y[1]
	dydt[1] = mu*(1-y[0]*y[0])*y[1] - y[0]
}
cross := integrate.Event{F: func(t float64, y []float64) float64 { return y[0] }}
sol, err := integrate.SolveIVP(vdp, [2]float64{0, 3000}, []float64{2, 0},
	&integrate.IVPOptions{Method: integrate.Radau, Events: []integrate.Event{cross}, DenseOutput: true})
```

Quadrature with diagnostics:

```go
r, err := integrate.Quad(func(x float64) float64 { return math.Log(x) / math.Sqrt(x) }, 0, 1, nil)
// r.Value = -4 (to 1.7e-14), r.AbsErr = 2.3e-13, r.NEval = 315, err == nil
_, err = integrate.Quad(func(x float64) float64 { return 1 / x }, 0, 1, nil)
// errors.Is(err, integrate.ErrLimit)
```

More in [example_test.go](example_test.go).

## Documentation

* [docs/design.md](docs/design.md) — algorithms, sources, where and why the
  code departs from them, what is not provided.
* [docs/verification.md](docs/verification.md) — how the results were checked
  against SciPy, mpmath and the netlib Fortran; the full tables are
  [docs/quad-table.md](docs/quad-table.md) and
  [docs/ode-table.md](docs/ode-table.md).
* [docs/perf.md](docs/perf.md) — timings against SciPy and how they were
  taken.

## Not provided

Complex-valued integrands and states, vectorized right-hand sides, sparse or
banded Jacobians (other than LSODA's), `cubature`, `tanhsinh`, `solve_bvp` and the
legacy `ode` class (`quad_vec` is `QuadVec`, since v0.4.0). `LSODA` and `Odeint` are ODEPACK's Adams/BDF lsoda as SciPy
ships it, with its options (`hmin`, `mxordn`, `mxords`, `tcrit`, banded
Jacobians `ml`/`mu`, `min_step`, `lband`/`uband`): the
same evaluation counts as SciPy's on its cases, an accuracy contract stated
against a 300-bit reference (see docs/design.md).

[docs/roadmap.md](docs/roadmap.md) lists what Julia's QuadGK, HCubature and
OrdinaryDiffEq, R's deSolve and GSL do better, ranked by gain for cost, with an
implementation source and an oracle for each item.

## License

BSD 3-Clause; see [LICENSE](LICENSE).
