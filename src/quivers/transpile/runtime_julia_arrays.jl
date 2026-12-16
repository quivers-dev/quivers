# Dense arrays of nested vectors, for the Turing and Gen renderers.
#
# A table a program builds by a comprehension over several axes, or
# writes as a list of lists, is a vector of vectors in the generated
# Julia, one level per axis. A family that takes a matrix (a covariance,
# a scale factor) reads it as a dense array, the first axis outermost.

qvr_dense(x::AbstractArray) = x

function qvr_dense(x::AbstractVector{<:AbstractVector})
    rows = qvr_dense.(x)
    stacked = stack(rows)
    rank = ndims(stacked)
    return permutedims(stacked, (rank, 1:(rank - 1)...))
end
