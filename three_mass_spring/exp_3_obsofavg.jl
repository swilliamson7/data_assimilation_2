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

function exp_3_obsofavg()

    # Parameter choices 
    T = 10000          # Total number of steps to integrate
    r = 0.5               # spring coefficient 
    q_true(t) = 0.1 * cos(2 * pi * t / (2.5 / r))                       # known forcing function 
    q_kf(t) = 0.5 * q_true(t)                                           # forcing seen by KF (and adjoint)
    data_steps1 = [3000 + 300*t for t in 1:13]
    data_steps2 = [7000 + 125*t for t in 1:24]
    data_steps = [data_steps1; data_steps2]        # steps where data will be assimilated

    sigmaf = 0.1            # standard deviation of random forcing
    sigmad = 0.05           # standard deviation of noise added to data

    rand_forcing = sigmaf .* randn(T+1)
    u = zeros(6, T+1)
    u[1, :] .= rand_forcing

    params_true = mso_params(T = T,
    x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    u = u,
    n = sigmad .* randn(6, T+1),  
    q = q_true,
    data_steps = data_steps,
    data = zeros(1,1),
    states = zeros(6, T+1),
    energy = zeros(3, T+1)
    )

    params_pred = mso_params(T = T,
    x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    q = q_kf,
    data_steps = data_steps,
    data = zeros(1,1),
    states = zeros(6, T+1),
    energy = zeros(3, T+1)
    )

    ops = build_ops(
        params_true,
        E = zeros(2,6),
        R = zeros(2,2),
        K = zeros(6,2)
    )

    # assuming data is an average of positions 1 and 2 and velocities 2 and 3
    ops.E[1,2] = 0.5
    ops.E[1,3] = 0.5
    ops.E[2,4] = 0.5
    ops.E[2,5] = 0.5

    ops.Q[1,1] = cov(params_true.u[1,:], corrected=true)
    ops.R .= cov(params_true.n[:], corrected=false) .* Diagonal(ones(2))

    # assuming random forcing on position of mass one 
    ops.Gamma[1, 1] = 1.0 

    # pure prediction model 
    _ = create_data(params_pred, ops)

    states_noisy = create_data(params_true, ops)

    params_kf = mso_params(T=T, 
    x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    u = 0.0 .* u,
    n = 0.0 .* randn(6, T+1), 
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
        x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        u = 0.0 .* u,
        n = 0.001 .* randn(6, T+1),
        q = q_kf,
        J = 0.0,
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

    params_adjoint.x .= vec(result.solution[1:6])
    params_adjoint.u .= reshape(result.solution[7:end], 6, T+1)
    integrate(params_adjoint)

    # creating plots for second experiment
    # plot of the position of mass one
    fig = Figure(size=(1300, 800));
    colors = Makie.wong_colors()
    ax1 = Axis(fig[1,1], ylabel="Energy");
    vlines!(ax1, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax1, params_true.energy[3,:], label=L"\varepsilon(t)", color=colors[1]);
    lines!(ax1, params_pred.energy[3,:], label = L"\tilde{\varepsilon}(t, -)", linestyle=:dash, color=colors[2]);
    lines!(ax1, params_kf.energy[3,:], label = L"\tilde{\varepsilon}(t)",linestyle=:dashdot,color=colors[3]);
    lines!(ax1, params_adjoint.energy[3,:], label = L"\tilde{\varepsilon}^{\text{adj}}(t, +)",linestyle=:dashdotdot, color=colors[4]);
    axislegend(ax1)

    # plot of the energy 
    ax2 = Axis(fig[2,1], ylabel="Energy", xlabel="Timestep");
    vlines!(ax2, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax2,abs.(params_true.energy[3,:] - params_pred.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}(t, -)|",color=colors[2]);
    lines!(ax2,abs.(params_true.energy[3,:] - params_kf.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}(t)|",linestyle=:dash,color=colors[3]);
    lines!(ax2, abs.(params_true.energy[3,:] - params_adjoint.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}^{\text{adj}}(t, +)|",linestyle=:dashdot,color=colors[4]);
    axislegend(ax2)

    # plot of differences in estimates vs. truth
    ax3 = Axis(fig[3,1], ylabel="Displacement");
    vlines!(ax3, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax3, params_true.states[2,:], label=L"x_2(t)");
    lines!(ax3, params_kf.states[2,:], label = L"\tilde{x}_2(t)",linestyle=:dash, color=colors[3]);
    band!(ax3, x, params_kf.states[2,:] .- sqrt.(uncertainty[2,2,:]), params_kf.states[2,:] .+ sqrt.(uncertainty[2,2,:]); color=(:salmon,0.5))
    lines!(ax3, params_adjoint.states[2,:], label = L"\tilde{x}_2^{\text{adj}}(t,+)",linestyle=:dashdot,color=colors[4]);
    axislegend(ax3)

    ax4 = Axis(fig[4,1], ylabel="Displacement");
    vlines!(ax4, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax4, params_true.states[2,:] - params_pred.states[2,:], label = L"x_2(t) - \tilde{x}_2(t,-)", color=colors[2]);
    lines!(ax4, params_true.states[2,:] - params_kf.states[2,:], label = L"x_2(t) - \tilde{x}_2(t)",linestyle=:dash, color=colors[3]);
    lines!(ax4, params_true.states[2,:] - params_adjoint.states[2,:], label = L"x_2(t) - \tilde{x}_2^{\text{adj}}(t,+)",linestyle=:dashdot, color=colors[4]);
    axislegend(ax4,position=:rb)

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
