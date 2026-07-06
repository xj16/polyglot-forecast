#!/usr/bin/env julia
# Julia port of the Theil-Sen routine for cross-language parity.
#
# Reads a CSV with columns x,y (with header) from the path given as the first
# command-line argument, or from stdin, and prints "<slope> <intercept>" with
# 12 significant digits, matching the Python/R/Octave ports byte-for-byte.
#
# Uses only the Julia standard library (Printf) so no package install is needed.

using Printf

function median_exact(v::AbstractVector{<:Real})
    s = sort(collect(float.(v)))
    n = length(s)
    n == 0 && error("median of empty sequence")
    mid = div(n, 2)
    if isodd(n)
        return s[mid + 1]      # Julia is 1-indexed
    else
        return 0.5 * (s[mid] + s[mid + 1])
    end
end

function theil_sen(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(x)
    n == length(y) || error("x and y must have the same length")
    n < 2 && error("need at least two points")
    slopes = Float64[]
    @inbounds for i in 1:(n - 1)
        for j in (i + 1):n
            dx = x[j] - x[i]
            if dx != 0.0
                push!(slopes, (y[j] - y[i]) / dx)
            end
        end
    end
    isempty(slopes) && error("need at least two distinct x values")
    slope = median_exact(slopes)
    intercept = median_exact(y .- slope .* x)
    return slope, intercept
end

function read_xy(io::IO)
    x = Float64[]
    y = Float64[]
    first = true
    for raw in eachline(io)
        line = strip(raw)
        isempty(line) && continue
        parts = split(replace(line, ',' => ' '))
        length(parts) < 2 && continue
        if first
            first = false
            if tryparse(Float64, parts[1]) === nothing ||
               tryparse(Float64, parts[2]) === nothing
                continue  # skip header
            end
        end
        push!(x, parse(Float64, parts[1]))
        push!(y, parse(Float64, parts[2]))
    end
    return x, y
end

function main()
    if length(ARGS) >= 1
        x, y = open(read_xy, ARGS[1])
    else
        x, y = read_xy(stdin)
    end
    slope, intercept = theil_sen(x, y)
    @printf("%.12g %.12g\n", slope, intercept)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
