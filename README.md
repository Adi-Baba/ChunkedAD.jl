# ChunkedAD.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://Adi-Baba.github.io/ChunkedAD.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://Adi-Baba.github.io/ChunkedAD.jl/dev)
[![Build Status](https://github.com/Adi-Baba/ChunkedAD.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Adi-Baba/ChunkedAD.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/Adi-Baba/ChunkedAD.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/Adi-Baba/ChunkedAD.jl)

`ChunkedAD.jl` is a Julia package for forward-mode automatic differentiation using chunking to improve performance when differentiating functions with many inputs.

## Overview

Forward-mode AD is efficient for functions `f: R^N -> R^M` where `N` is small. When `N` is large, standard forward-mode AD can be inefficient as it requires `N` passes. Chunked forward-mode AD improves this by processing multiple directional derivatives simultaneously in "chunks". This package provides an implementation of this technique.

## Installation

The package can be installed with the Julia package manager. From the Julia REPL, type `]` to enter the Pkg REPL mode and run:

```
pkg> add https://github.com/YourGitHubName/ChunkedAD.jl
```

Once the package is registered in the General registry, you will be able to install it via:
```
pkg> add ChunkedAD
```

## Usage

Here is a basic example of how to compute the Jacobian of a function using `ChunkedAD.jl`.

```julia
using ChunkedAD
using LinearAlgebra

f(x) = [x[1]^2 * x[2], sin(x[1] + x[2])]
x = [2.0, 3.0]

# Compute the Jacobian
J = ChunkedAD.jacobian(f, x)

# Expected Jacobian:
# [2*x[1]*x[2]   x[1]^2]
# [cos(x[1]+x[2]) cos(x[1]+x[2])]

println("Computed Jacobian:")
display(J)
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.