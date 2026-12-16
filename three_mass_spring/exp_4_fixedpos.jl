function mso_nlp(params_adjoint::mso_params_ops, x0_u_guess::Vector{Float64})

    nvar = length(x0_u_guess)
    meta = NLPModelMeta(nvar;
        ncon=0,
        nnzh=0,
        x0=x0_u_guess
    )

    return mso_nlp{Float64, Vector{Float64}}(meta, Counters(), params_adjoint)

end

function NLPModels.obj(nlp::mso_nlp, x0_u_guess)

    T = nlp.params.T

    x0 = reshape(x0_u_guess[1:6], 6, 1)
    u = reshape(x0_u_guess[7:end], 6, T+1)

    nlp.params.x .= x0
    nlp.params.states .= zeros(6, T+1)
    nlp.params.J = 0.0
    nlp.params.energy .= zeros(3, T+1)

    nlp.params.u .= u

    integrate(nlp.params)

    return nlp.params.J

end

function NLPModels.grad!(nlp::mso_nlp, x0_u_guess, G)

    T = nlp.params.T

    x0 = reshape(x0_u_guess[1:6], 6, 1)
    u = reshape(x0_u_guess[7:end], 6, T+1)

    nlp.params.x .= x0
    nlp.params.states .= zeros(6, T+1)
    nlp.params.J = 0.0
    nlp.params.energy .= zeros(3, T+1)

    nlp.params.u .= u

    dparams = Enzyme.make_zero(nlp.params)
    dparams.J = 1.0
    autodiff(Enzyme.Reverse, integrate, Duplicated(nlp.params, dparams))

    G .= vec(cat(dparams.x, dparams.u, dims=2))

    return nothing

end

function create_data1(params, ops)

    @unpack T, x, u, n, q, dt, states, energy = params
    @unpack A, B, Gamma, Kc = ops

    states[:,1] .= x

    states_noisy = zeros(6,T+1)
    states_noisy[:,1] .= x + n[:,1]
    kin, ptl, total = compute_energy(states[:,1], Kc)
    energy[:, 1] = [kin;ptl;total]
    temp = 0.0
    for j = 2:T+1 

        x[:] = A * x + B * [q(temp); 0.; 0.; 0.; 0.; 0.] + Gamma * u[:, j]

        x[3] = 2.0
        x[6] = 0.0

        states[:, j] .= copy(x)

        kin, ptl, total = compute_energy(x, Kc)
        energy[:,j] = [kin;ptl;total]

        states_noisy[:, j] = copy(x) + n[:, j]
        temp += dt

    end 

    return states_noisy

end

function exp_4_fixedpos(;optm_steps = 100)

    # Parameter choices 
    T = 10000          # Total number of steps to integrate
    r = 0.5               # spring coefficient
    q_true(t) = 0.1 * cos(2 * pi * t / (2.5 / r))      # known forcing function 
    q_kf(t) = 0.5 * q_true(t)                          # forcing seen by KF (and adjoint)

    t = 1:35;
    data_steps = [3000 + 100*t for t in 1:35];

    sigmaf = 0.1            # standard deviation of random forcing
    sigmad = 0.05           # standard deviation of noise added to data

    rand_forcing = sigmaf .* randn(T+1)
    u = zeros(6, T+1)
    u[1, :] .= rand_forcing

    params_true = mso_params(T = T,
    x = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0],
    u = u,
    n = sigmad .* randn(6, T+1),
    q = q_true,
    data_steps = data_steps,
    data = zeros(1,1),
    states = zeros(6, T+1),
    energy = zeros(3, T+1)
    )

    params_pred = mso_params(T = T,
    x = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0],
    q = q_kf,
    data_steps = data_steps,
    data = zeros(1,1),
    states = zeros(6, T+1), 
    energy = zeros(3, T+1)
    )

    ops = build_ops(params_true)

    # assuming data of all positions and velocities -> E is the identity operator 
    ops.E .= Diagonal(ones(6))

    ops.Q[1,1] = cov(params_true.u[1,:], corrected=false)
    ops.R .= cov(params_true.n[:], corrected=false) .* Diagonal(ones(6))

    # assuming random forcing on position of mass one 
    ops.Gamma[1, 1] = 1.0

    # pure prediction model 
    _ = create_data(params_pred, ops)

    states_noisy = create_data1(params_true, ops)

    params_kf = mso_params(T=T, 
    x = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0],
    u = 0.0 .* u,
    n = zeros(1,1), 
    q = q_kf,
    data_steps = data_steps,
    data = states_noisy,
    states = zeros(6, T+1),
    energy = zeros(3, T+1)
    )

    uncertainty = run_kalman_filter(
        params_kf,
        ops
    )

    diag = 1 / ops.Q[1,1]
    Q_inv = diag
    R_inv = ops.R^(-1)
    params_adjoint = mso_params_ops(T=T,
        t = 0,
        x = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        u = 0.0 .* u,
        n = 0.001 .* randn(6, T+1),
        q = q_kf,
        # J = 0.0,
        data_steps = data_steps,
        data = states_noisy,
        states = zeros(6, T+1),
        energy = zeros(3, T+1),
        A = ops.A,
        B = ops.B,
        Gamma = ops.Gamma,
        E = ops.E,
        Q = ops.Q,
        Q_inv = Q_inv,
        R = ops.R,
        R_inv = R_inv,
        K = ops.K,
        Kc = ops.Kc
    )

    x0_u_guess = cat(params_adjoint.x, params_adjoint.u, dims=2)
    nlp = mso_nlp(params_adjoint, vec(x0_u_guess))

    result = madnlp(
        nlp;
        hessian_approximation=MadNLP.CompactLBFGS,
        max_iter=15
    )

    T = params_adjoint.T

    params_adjoint.states .= zeros(6, T+1)
    params_adjoint.J = 0.0
    params_adjoint.energy .= zeros(3, T+1)

    params_adjoint.x .= [1.0, 0.0, 2.0, 0.0, 0.0, 0.0]
    params_adjoint.u .= reshape(result.solution[7:end], 6, T+1)
    integrate(params_adjoint)

    # plot of fixed displacement
    fig = Figure(size=(1300, 800));
    colors = Makie.wong_colors()
    x = 1:length(params_kf.states[4,:]) 

    ax1 = Axis(fig[1,1], ylabel="Displacement");
    vlines!(ax1, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax1, params_true.states[3,:], label=L"x_3(t)");
    lines!(ax1, params_kf.states[3,:], label = L"\tilde{x}_3(t)",linestyle=:dash, color=colors[3]);
    band!(ax1, x, params_kf.states[3,:] .- sqrt.(uncertainty[3,3,:]), params_kf.states[3,:] .+ sqrt.(uncertainty[3,3,:]); color=(:salmon,0.5))
    lines!(ax1, params_adjoint.states[3,:], label = L"\tilde{x}_3^{\text{adj}}(t,+)",linestyle=:dashdot,color=colors[4]);
    axislegend(ax1)

    ax2 = Axis(fig[2,1], ylabel="Velocity");
    vlines!(ax2, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax2, params_true.states[6,:], label=L"x_6(t)");
    lines!(ax2, params_kf.states[6,:], label = L"\tilde{x}_6(t)",linestyle=:dash, color=colors[3]);
    band!(ax2, x, params_kf.states[6,:] .- sqrt.(uncertainty[6,6,:]), params_kf.states[6,:] .+ sqrt.(uncertainty[6,6,:]); color=(:salmon,0.5))
    lines!(ax2, params_adjoint.states[6,:], label = L"\tilde{x}_6^{\text{adj}}(t,+)",linestyle=:dashdot,color=colors[4]);
    axislegend(ax2)

    ax3 = Axis(fig[3,1], ylabel="Energy");
    vlines!(ax3, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax3, params_true.energy[3,:], label=L"\varepsilon(t)", color=colors[1]);
    lines!(ax3, params_pred.energy[3,:], label = L"\tilde{\varepsilon}(t, -)", linestyle=:dash, color=colors[2]);
    lines!(ax3, params_kf.energy[3,:], label = L"\tilde{\varepsilon}(t)",linestyle=:dashdot,color=colors[3]);
    lines!(ax3, params_adjoint.energy[3,:], label = L"\tilde{\varepsilon}^{\text{adj}}(t, +)",linestyle=:dashdotdot, color=colors[4]);
    axislegend(ax3)

    # plot of the energy 
    ax4 = Axis(fig[4,1], ylabel="Energy", xlabel="Timestep");
    vlines!(ax4, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax4, abs.(params_true.energy[3,:] - params_pred.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}(t, -)|",color=colors[2]);
    lines!(ax4, abs.(params_true.energy[3,:] - params_kf.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}(t)|",linestyle=:dash,color=colors[3]);
    lines!(ax4, abs.(params_true.energy[3,:] - params_adjoint.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}^{\text{adj}}(t, +)|",linestyle=:dashdot,color=colors[4]);
    axislegend(ax4)

    fig[1,2] = Legend(fig, ax1)
    fig[2,2] = Legend(fig, ax2)
    fig[3,2] = Legend(fig, ax3)
    fig[4,2] = Legend(fig, ax4)

    return params_true, params_pred, params_kf, params_adjoint, fig

end

#### checking the derivative returned by Enzyme 

# for_checking = 0.0
# for j in data_steps 

#     for_checking = for_checking + (params_adjoint.states[:,j] - states_noisy[:,j])' * ops.R^(-1) *
#                     (params_adjoint.states[:,j] - states_noisy[:,j]
#     )

# end

# steps = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
# diffs = []
# params_fc = mso_params(T=T, 
# x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
# u = 0.0 .* u,
# n = 0.001 .* randn(6, T+1), 
# q = q_KF,
# data_steps = data_steps,
# data = states_noisy,
# states = zeros(6, T+1)
# )
# for s in steps 

#     params_fc.x .= [1.0; 0.0; 0.0; 0.0; 0.0; 0.0] + [s; 0.; 0.; 0.; 0.; 0.]

#     total_cost = 0.0 
#     temp = 0.0 
#     for j = 2:params_fc.T

#         params_fc.x .= ops.A * params_fc.x + ops.B * [params_fc.q(temp); 0.; 0.; 0.; 0.; 0.] 

#         if j in data_steps 
#             total_cost += (params_fc.x - states_noisy[:,j])' * ops.R^(-1) * (params_fc.x - states_noisy[:,j])
#         end

#         temp += params_fc.dt
        
#     end  

#     push!(diffs, (total_cost - for_checking)/s)

# end
