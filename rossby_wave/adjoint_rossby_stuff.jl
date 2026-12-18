function data_locations(start, step, final)
    half_range = collect(start:step:final)
    x_vals = vcat(half_range, half_range)
    y_vals = vcat(1/3 .* ones(length(half_range)), 2/3 .* ones(length(half_range)))
    return x_vals, y_vals
end

# These build functions were all previously inside one giant function, I'm
# pulling them out to make them inline, and the structure will call them to build
# these operators
function build_E(x_vals, y_vals, vec_n, vec_m, vec_sigma_nm, beta, C1, C2, Ra)
    NM = length(vec_n)
    E = zeros(ComplexF64, length(x_vals), NM + 1)
    for j = 1:length(x_vals)
        for k = 1:NM
            E[j, k] = exp(-1im * beta * x_vals[j] / vec_sigma_nm[k]) *
                sin(vec_n[k] * pi * x_vals[j]) * sin(vec_m[k] * pi * y_vals[j])
        end
        E[j, end] = stommel_soln(C1, C2, Ra, beta, x_vals[j], y_vals[j])
    end
    return E
end

function build_F(vec_n, vec_m, vec_sigma_nm, beta, C1, C2, Ra)
    NM = length(vec_n)
    F = zeros(ComplexF64, NM + 1)
    for j = 1:NM
        F[j] = exp(-1im * beta * 0 / vec_sigma_nm[j]) *
                    sin(vec_m[j] * pi * 0.5) * sin(vec_n[j] * pi * 0) -
               exp(-1im * beta * 0.2 / vec_sigma_nm[j]) *
                    sin(vec_m[j] * pi * 0.5) * sin(vec_n[j] * pi * 0.2)
    end
    F[end] = stommel_soln(C1, C2, Ra, beta, 0.0, 0.5) - stommel_soln(C1, C2, Ra, beta, 0.2, 0.5)
    return F
end

function build_Gamma(n_states)
    Gamma = Matrix{ComplexF64}(I, n_states, n_states)
    Gamma[end, end] = 0.0   # no forcing applied to Stommel state
    return Gamma
end

function build_Q(q)
    n_states = size(q, 1)
    Q = var(vec(q)) .* Matrix{ComplexF64}(I, n_states, n_states)
    Q[end, end] = 0.0    # no forcing applied to Stommel state
    return Q
end

function build_Qinv(q, Q)
    n_states = size(q, 1)
    Q = var(vec(q)) .* Matrix{ComplexF64}(I, n_states, n_states)
    Q_inv = inv(Q)
    Q_inv[end, end] = 0.0
    return Q_inv
end

# model structure, I needed this for the adjoint run so I'm just going to go ahead and use it
# everywhere. It's non-exhaustive (I'm bailing on getting everything perfect), but it has
# 99% of the variables and storage needed for the Rossby wave model. It also is a little inefficient,
# e.g. I allocate storage for the RTS parameters everywhere when I really need them only once. Oh well
@with_kw mutable struct rossby_params

    T::Int = 2000               # Total steps
    dt::Int = 29                # Discrete timestep
    t::UnitRange{Int64} = 0:T

    data_steps::Vector{Int64} = [0]

    Length::Int64 = 1               # Length of the basin, 1 b/c non-dimensionalized
    dx::Float64 = .01
    dy::Float64 = dx
    x::Vector{Float64} = collect(0:dx:Length)
    y::Vector{Float64} = collect(0:dy:Length)
    X::Matrix{Float64}
    Y::Matrix{Float64}

    start::Float64 = 1/8
    step::Float64 = 1/8
    final::Float64 = 7/8
    x_vals::Vector{Float64} = data_locations(start,step,final)[1]
    y_vals::Vector{Float64} = data_locations(start,step,final)[2]

    b::Float64 = 1.8e-3
    a::Float64 = 6.3e6          # Earth's radius
    theta::Float64 = 30         # Latitude for Coriolis computation
    Ra::Float64 = 0.2           # Stommel parameter
    Omega::Float64 = 7.2921e-5  # Earth's rotation rate

    # Coriolis forcing parameters
    beta_dim::Float64 = 2 * Omega * cosd(theta) / a
    coriolis::Float64 = 2 * Omega * sind(theta)
    beta::Float64 = beta_dim * a / coriolis

    # which modes to keep in the models
    n::UnitRange{Int64}
    m::UnitRange{Int64}
    Nn::Matrix{Int64}
    Mm::Matrix{Int64}
    vec_n::Vector{Int64} = vec(Nn)
    vec_m::Vector{Int64} = vec(Mm)

    length_n::Int = length(n)
    length_m::Int = length(m)

    # dispersion relation, given as an N by M matrix, with increases in m
    # happening across rows and increases in n happening across columns
    sigma_nm::Matrix{Float64} = beta * Length ./ ( 2 * pi * sqrt.(Nn.^2 .+ Mm.^2) )
    vec_sigma_nm::Vector{Float64} = vec(sigma_nm)

    # Stommel solution function constants
    C1::Float64 = exp(1/2 * ( -sqrt(4 * pi^2 * Ra^2 + beta^2)/Ra - beta / Ra ) )
    C2::Float64 = exp(1/2 * ( sqrt(4 * pi^2 * Ra^2 + beta^2)/Ra - beta / Ra) )

    # initial condition
    x0::Vector{Float64} = vcat(1 ./ (vec_n.^2 .+ vec_m.^2), 1.0)
    data::Array{ComplexF64} = zeros(ComplexF64, length(x0), T+1)

    # model operators
    A::Matrix{ComplexF64} = zeros(length_n*length_m + 1, length_n*length_m + 1)
    q::Matrix{Float64}
    q_fixed::Matrix{Float64}

    # Observation matrix (maps mode coefficients to observed wave values)
    E::Matrix{ComplexF64} = build_E(x_vals, y_vals, vec_n, vec_m, vec_sigma_nm, beta, C1, C2, Ra)

    # extracts the western boundary current uncertainty from a covariance matrix, F' * P * F
    F::Vector{ComplexF64} = build_F(vec_n, vec_m, vec_sigma_nm, beta, C1, C2, Ra)

    # Random forcing distribution matrix
    Gamma::Matrix{ComplexF64} = build_Gamma(length(x0))

    # forcing (noise) covariance matrix
    Q::Matrix{ComplexF64} = build_Q(q)
    Q_inv::Matrix{ComplexF64} = build_Qinv(q,Q)

    # Kalman gain matrix placeholder
    K::Matrix{ComplexF64} = zeros(ComplexF64, length_n*length_m+1, length(x_vals))

    std_noise::Float64 = .001
    noise::Matrix{Float64} = std_noise .* randn(size(q))
    # covariance operator for the noise
    R::Matrix{ComplexF64} = var(vec(noise)) .* Matrix{ComplexF64}(I, length(x_vals), length(x_vals))
    R_inv::Matrix{ComplexF64} = inv(R)

    # storage
    single_state::Vector{Float64} = x0      # I use a placeholder for the current state in a few places
    states::Array{ComplexF64} = zeros(ComplexF64, length_m*length_n + 1, T+1)
    energy::Vector{Float64} = zeros(T+1)
    psi::Array{ComplexF64} = zeros(ComplexF64, length(x), length(y), T+1)    # storing the wave psi
    P::Array{ComplexF64} = zeros(ComplexF64, length_n * length_m + 1, length_n * length_m + 1, T+1)

    # These are needed for the RTS smoother operations
    states_before_data::Array{ComplexF64} = zeros(ComplexF64, length_m*length_n + 1, T+1)
    P_before_data::Array{ComplexF64} = zeros(ComplexF64, length_n*length_m + 1, length_n*length_m + 1, T+1)

    # RTS smoother operators and storage
    states_RTS::Array{ComplexF64} = zeros(ComplexF64, length_m*length_n + 1, T+1)
    energy_RTS::Vector{Float64} = zeros(T+1)
    psi_RTS::Array{ComplexF64} = zeros(ComplexF64, length(x), length(y), T+1)    # storing the wave psi
    P_RTS::Array{ComplexF64} = zeros(ComplexF64, length_n*length_m + 1, length_n*length_m + 1, T+1)
    Q_RTS::Array{ComplexF64} = zeros(ComplexF64, length_n*length_m + 1, length_n*length_m + 1, T+1)
    forcing_RTS::Array{ComplexF64} = zeros(ComplexF64, length_m*length_n + 1, T+1)
    L_operators::Array{ComplexF64} = zeros(ComplexF64, length_n*length_m + 1, length_n*length_m + 1, T)
    M_operators::Array{ComplexF64} = zeros(ComplexF64, length_n*length_m + 1, length_n*length_m + 1, T)

    # for adjoint computation, accumulates a loss function
    J::Float64 = 0.0
    x0_fixed::Vector{Float64} = vcat(1 ./ (vec_n.^2 .+ vec_m.^2), 1.0) 

end

"""
Everything below is for the adjoint/optimization with MadNLP
"""

# for integrating, will only really get used in the adjoint computation
function integrate_adj(params::rossby_params)
 
    T = params.T
    A = params.A
    E = params.E
    R_inv = params.R_inv
    Q_inv = params.Q_inv
    data_steps = params.data_steps
    q = params.q
    q_fixed = params.q_fixed
    data = params.data
    params.J = 0

    params.states[:, 1] .= params.x0
    state = (complex.(params.x0))
    for j = 2:T+1

        state = A * state + vcat(params.q[1:end-1, j], 0)
        params.states[:, j] .= copy(state)

        params.J += real((q[:, j] - q_fixed[:, j])' * Q_inv * (q[:, j] - q_fixed[:, j]))    # Forcing

        if j in data_steps
            params.J += real((E * state - data[:, j])' * R_inv * (E * state - data[:, j]))  # Model-data misfit
        end

        params.energy[j] = sum(abs.(params.states[1:end-1, j]).^2)

    end

    # Initial condition, I store the inverse of P0 in the struct
    params.J += real((params.x0_fixed - params.x0)' * params.P[:,:,1] * (params.x0_fixed - params.x0))

    return nothing

end

# MadNLP structure
mutable struct rossby_nlp{T, S} <: AbstractNLPModel{T, S}
    meta::NLPModelMeta{T, S}
    counters::Counters
    params::rossby_params
end

# Builds the MadNLP structure
function rossby_nlp(params::rossby_params, x0_guess::Vector{Float64})
 
    nvar = length(x0_guess)
    meta = NLPModelMeta(nvar;
        ncon=0,
        nnzh=0,
        x0=x0_guess
    )
 
    return rossby_nlp{Float64, Vector{Float64}}(meta, Counters(), params)
 
end

# Computes the loss function, aka runs the forward integration
function NLPModels.obj(nlp::rossby_nlp, param_guess)

    T = nlp.params.T
    length_n = nlp.params.length_n
    length_m = nlp.params.length_m

    # zeroing stuff out, I'm not entirely sure that this is necessary
    nlp.params.states .= zeros(ComplexF64, size(nlp.params.states))
    nlp.params.energy = zeros(ComplexF64, size(nlp.params.energy))

    nlp.params.J = 0.0

    if size(nlp.params.x0) === size(param_guess)
        nlp.params.x0 .= param_guess
    elseif size(vec(nlp.params.q[1:end-1, :])) === size(param_guess)
        nlp.params.q[1:end-1, :] .= reshape(param_guess, length_n*length_m, T+1)
        nlp.params.q[end, :] .= 0.0
    elseif (length(nlp.params.x0)+length(vec(nlp.params.q[1:end-1, :]))) === length(param_guess)
        nlp.params.x0 .= param_guess[1:length_n*length_m+1]
        nlp.params.q[1:end-1, :] .= reshape(param_guess[length_n*length_m+2:end], length_n*length_m, T+1)
        nlp.params.q[end, :] .= 0.0
    else
        error("Something is wrong with how you're checking the parameter size")
    end

    integrate_adj(nlp.params)
 
    return nlp.params.J
 
end

# Computes the gradient with respect to the initial condition using Enzyme
function NLPModels.grad!(nlp::rossby_nlp, param_guess, G)

    T = nlp.params.T
    length_n = nlp.params.length_n
    length_m = nlp.params.length_m

    # if norm(nlp.params.data) === 0.
    #     error("the data is getting zeroed out")
    # end

    # zeroing stuff out, I'm not entirely sure that this is necessary
    nlp.params.states .= zeros(ComplexF64, size(nlp.params.states))
    nlp.params.energy = zeros(ComplexF64, size(nlp.params.energy))

    nlp.params.J = 0.0

    if size(nlp.params.x0) === size(param_guess)
        nlp.params.x0 .= param_guess
        dparams = Enzyme.make_zero(nlp.params)
        dparams.J = 1.0
        autodiff(Enzyme.Reverse, integrate_adj, Duplicated(nlp.params, dparams))
        G .= vec(dparams.x0)
    elseif size(vec(nlp.params.q[1:end-1, :])) === size(param_guess)
        nlp.params.q[1:end-1, :] .= reshape(param_guess, length_n*length_m, T+1)
        nlp.params.q[end, :] .= 0.0
        params = deepcopy(nlp.params)
        dparams = Enzyme.make_zero(nlp.params)
        dparams.J = 1.0
        autodiff(Enzyme.Reverse, integrate_adj, Duplicated(params, dparams))
        G .= vec(dparams.q[1:end-1, :])
    elseif (length(nlp.params.x0)+length(vec(nlp.params.q[1:end-1, :]))) === length(param_guess)
        nlp.params.x0 .= param_guess[1:length_n*length_m+1]
        nlp.params.q[1:end-1, :] .= reshape(param_guess[length_n*length_m+2:end], length_n*length_m, T+1)
        nlp.params.q[end, :] .= 0.0
        dparams = Enzyme.make_zero(nlp.params)
        dparams.J = 1.0
        autodiff(Enzyme.Reverse, integrate_adj, Duplicated(nlp.params, dparams))
        G .= vcat(dparams.x0, vec(dparams.q[1:end-1, :]))
    else
        error("Something went wrong in how you're computing the derivative")
    end

    return nothing
 
end

function finite_diffs()

    T = 2000
    Length = 1  # length of square basin, 1 b/c non-dimensionalized
    dx = .01; dy = .01
    x = collect(0:dx:Length); y = collect(0:dy:Length)
    X, Y = meshgrid(x, y)

    # timesteps where we'll incorporate data
    data_steps = vcat(collect(400:50:900), collect(925:25:1300))

    # the choice of n, m determines which of the modes we keep
    n = 3:5
    m = 4:9
    length_n = length(n); length_m = length(m)
    NM = length_n * length_m
    Nn, Mm = meshgrid(collect(n), collect(m))

    # random forcing
    random_forcing = randn(NM+1, T+1)
    true_q = 0.002 .* random_forcing
    # q = 0.007 .* forcing
    true_q[end, :] .= 0

    params_true = rossby_params(T=T, X=X, Y=Y, n=n, m=m, Nn=Nn, Mm=Mm, q=true_q)
    params_true.A[1:NM, 1:NM] .= exp(-params_true.b) .* 
        Diagonal(exp.(-1im .* params_true.vec_sigma_nm .* params_true.dt))
    params_true.A[end, end] = 1.0 + 0im

    params_true.states[:, 1] = params_true.x0
    params_true.energy[1] = sum(abs.(params_true.states[1:end-1, 1]).^2)
    state = params_true.single_state
    for j = 2:T+1
        state = params_true.A * state + params_true.q[:, j]
        params_true.states[:, j] .= state
        params_true.energy[j] = sum(abs.(state[1:end-1]).^2)
    end

    # adding noise here to make the data a little fuzzy
    data = params_true.E * params_true.states .+ params_true.noise[length(params_true.x_vals), 1:T+1]'

    params_adj_fixed = rossby_params(T=T, data_steps=data_steps, X=X, Y=Y, n=n, m=m, Nn=Nn, Mm=Mm, 
        A=params_true.A, q=0.5.*params_true.q, x0 = 1.5 .* params_true.x0, x0_fixed = 1.5 .* params_true.x0)
    params_adj_fixed.data = data
    params_adj_fixed.J = 0.0
    integrate_adj(params_adj_fixed)

    params_adj_enzyme = deepcopy(params_adj_fixed)
    params_adj_enzyme.J = 0.0
    params_adj_enzyme.data = data

    params_adj_perturbed = deepcopy(params_adj_fixed)
    params_adj_perturbed.J = 0.0
    params_adj_perturbed.data = data

    dparams = Enzyme.make_zero(params_adj_enzyme)
    dparams.J = 1.0
    autodiff(Enzyme.Reverse, integrate_adj, Duplicated(params_adj_enzyme, dparams))

    steps = [1e-8, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
    Js = zeros(size(steps))
    for j = 1:length(steps)

        params_adj = deepcopy(params_adj_perturbed)
        params_adj.J = 0.0 
        params_adj.x0 = params_adj.x0 .+ steps[j]

        integrate_adj(params_adj)

        Js[j] = (params_adj.J - params_adj_fixed.J) / steps[j]

    end

    return Js, dparams

end