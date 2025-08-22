using ChunkedAD
using Test
using BenchmarkTools
using LinearAlgebra

# The ScalarAD module is now included inside the ChunkedAD package.
# We can access it for comparison using ChunkedAD.ScalarAD
const ScalarAD = ChunkedAD.ScalarAD

@testset "ChunkedAD.jl" begin
    @testset "MultiDual AD Engine" begin
        @testset "Gradient Correctness" begin
            rosenbrock(x) = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
            X1 = [1.5, 2.5]
            @test gradient(rosenbrock, X1) ≈ ScalarAD.gradient(rosenbrock, X1)
            
            comprehensive_f(x) = log(x[1]) + sqrt(x[2]) * tan(x[3]) - x[4]^2.5
            X2 = [2.0, 4.0, 1.0, 3.0]
            @test gradient(comprehensive_f, X2) ≈ ScalarAD.gradient(comprehensive_f, X2)
            
            X3 = rand(7)
            @test gradient(sum, X3; chunk_size=4) ≈ ScalarAD.gradient(sum, X3)
        end
        
        @testset "Jacobian Correctness" begin
            h(x) = [x[1]^2 * x[2], sin(x[1] + x[2]), exp(x[1] - x[2])]
            X1 = [2.0, 1.0]
            @test jacobian(h, X1; chunk_size=2) ≈ ScalarAD.jacobian(h, X1)
            
            X2 = rand(5)
            f_vec(x) = [sum(x), prod(x)]
            @test jacobian(f_vec, X2; chunk_size=3) ≈ ScalarAD.jacobian(f_vec, X2)
        end
        
        println("\n--- Performance Benchmarks ---")
        
        @testset "Gradient Benchmark" begin
            println("\n[Gradient: 50 dimensions]")
            g(x) = sum(sin(x[i]) * exp(x[i+1]) for i in 1:length(x)-1)
            X_large = rand(50)
            
            print("Scalar AD (baseline):        ")
            @btime ScalarAD.gradient($g, $X_large)
            
            print("Chunked AD (allocating):     ")
            @btime gradient($g, $X_large; chunk_size=8)

            print("Chunked AD (reusing config): ")
            cfg = GradientConfig(X_large; chunk_size=8)
            grad_out = similar(X_large)
            @btime gradient!($grad_out, $g, $X_large, $cfg)
        end
        
        @testset "Jacobian Benchmark" begin
            println("\n[Jacobian: 20 -> 10 dimensions]")
            f_jac(x) = [sum(x[i:i+9]) for i in 1:10]
            X_large_jac = rand(20)
            
            print("Scalar AD (baseline):        ")
            @btime ScalarAD.jacobian($f_jac, $X_large_jac)
            
            print("Chunked AD (allocating):     ")
            @btime jacobian($f_jac, $X_large_jac; chunk_size=8)

            print("Chunked AD (reusing config): ")
            cfg = JacobianConfig(f_jac, X_large_jac; chunk_size=8)
            J_out = similar(cfg.result)
            @btime jacobian!($J_out, $f_jac, $X_large_jac, $cfg)
        end
    end
end