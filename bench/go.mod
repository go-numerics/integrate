module github.com/go-numerics/integrate/bench

go 1.27.3

require (
	github.com/go-ndarray/ndarray v0.47.0
	github.com/go-numerics/integrate v0.5.1
	github.com/go-scikit/refbench v0.4.1
)

require (
	github.com/go-blas/blas v0.2.1 // indirect
	github.com/go-fleettools/fleettools v0.81.0 // indirect
	github.com/go-simd/floats v0.42.0 // indirect
	golang.org/x/sys v0.49.0 // indirect
)

replace github.com/go-numerics/integrate => ../
