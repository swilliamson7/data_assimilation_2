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

function exp_1_fivedata()

    # Parameter choices 
    T = 10000          # Total number of steps to integrate
    r = 0.5
    q_true(t) = 0.1 * cos(2 * pi * t / (2.5 / r))                       # known forcing function 
    q_kf(t) = 0.5 * q_true(t)                                           # forcing seen by KF (and adjoint)
    data_steps = [5000, 7300]      # steps where data will be assimilated

    sigmaf = 0.1            # standard deviation of random forcing
    sigmad = 0.01           # standard deviation of noise added to data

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

    ops = build_ops(params_true)

    # assuming data of all positions and velocities -> E is the identity operator 
    ops.E .= Diagonal(ones(6))

    ops.Q[1,1] = cov(params_true.u[1,:], corrected=true)
    ops.R .= cov(params_true.n[:], corrected=true) .* Diagonal(ones(6))

    # assuming random forcing on position of mass one 
    ops.Gamma[1, 1] = 1.0 

    # create data from the true setup
    states_noisy = create_data(params_true, ops)

    # pure prediction model 
    _ = create_data(params_pred, ops)

    params_kf = mso_params(T=T, 
        x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        u = 0.0 .* u,
        n = 0.01 .* randn(6, T+1), 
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

    # with Enzyme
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

    ## plots for exp 1

    # plot of the position of mass one
    fig = Figure(size=(1300, 660));
    colors = Makie.wong_colors()
    # plot of the energy 
    ax1 = Axis(fig[1,1], ylabel="Energy");
    vlines!(ax1, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax1, params_true.energy[3,:], label=L"\varepsilon(t)", color=colors[1]);
    lines!(ax1, params_pred.energy[3,:], label = L"\tilde{\varepsilon}(t, -)", linestyle=:dash, color=colors[2]);
    lines!(ax1, params_kf.energy[3,:], label = L"\tilde{\varepsilon}(t)",linestyle=:dashdot,color=colors[3]);
    lines!(ax1, params_adjoint.energy[3,:], label = L"\tilde{\varepsilon}^{\text{adj}}(t, +)",linestyle=:dashdotdot, color=colors[4]);
    axislegend(ax1)

    # plot of differences in estimates vs. truth
    ax2 = Axis(fig[2,1], ylabel="Energy", xlabel="Timestep");
    vlines!(ax2, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax2,abs.(params_true.energy[3,:] - params_pred.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}(t, -)|",color=colors[2]);
    lines!(ax2,abs.(params_true.energy[3,:] - params_kf.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}(t)|",linestyle=:dash,color=colors[3]);
    lines!(ax2, abs.(params_true.energy[3,:] - params_adjoint.energy[3,:]),label = L"|\varepsilon(t) - \tilde{\varepsilon}^{\text{adj}}(t, +)|",linestyle=:dashdot,color=colors[4]);
    axislegend(ax2)

    ax3 = Axis(fig[3,1], ylabel="Displacement")
    x = 1:length(params_kf.states[4,:]) 
    vlines!(ax3, data_steps, color=:gray75, linestyle=:dot);
    lines!(ax3, x, params_kf.states[4,:], label = L"\tilde{x}_4(t)", color=colors[3]);
    band!(ax3, x, params_kf.states[4,:] .- sqrt.(uncertainty[4,4,:]), params_kf.states[4,:] .+ sqrt.(uncertainty[4,4,:]); color=(:salmon,0.5))
    lines!(ax3, x, params_adjoint.states[4,:], label = L"\tilde{x}^{\text{adj}}_4(t, +)", linestyle=:dash,color=colors[4]);
    axislegend(ax3)

    return params_true, params_pred, params_kf, params_adjoint, fig
end

#### checking the derivative returned by Enzyme 

# for_checking = 0.0
# for j in data_steps 

#     for_checking = for_checking + (params_adjoint.states[:,j] - states_noisy[:,j])' * R_inv *
#                     (params_adjoint.states[:,j] - states_noisy[:,j]) + params_adjoint.u[:,j]' * Q_inv * params_adjoint.u[:,j]
                   

# end

# steps = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
# diffs = []
# params_fc = mso_params(T=T, 
# x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
# u = 0.0 .* u,
# n = 0.001 .* randn(6, T+1), 
# q = q_kf,
# data_steps = data_steps,
# data = states_noisy,
# states = zeros(6, T+1),
# energy = zeros(3, T+1)
# )
# for s in steps

#     params_fc.x .= [1.0;0.0;0.0;0.0;0.0;0.0]
#     params_fc.u[:,2499] .= zeros(6,1)
#     params_fc.u[:,2499] = params_fc.u[:,2499] + [s; 0.; 0.; 0.; 0.; 0.]

#     total_cost = 0.0
#     temp = 0.0
#     for j = 2:T+1

#         params_fc.x .= ops.A * params_fc.x + ops.B * [params_fc.q(temp); 0.; 0.; 0.; 0.; 0.] + ops.Gamma * params_fc.u[:, j-1]


#         if j in data_steps 
#             total_cost = total_cost + (params_fc.x - states_noisy[:,j])' * ops.R^(-1) * (params_fc.x - states_noisy[:,j]) 
#             + params_fc.u[:,j]' * (1/ops.Q[1,1]) * params_fc.u[:,j]
#         end

#         temp += params_fc.dt

#     end

#     @show total_cost

#     push!(diffs, (total_cost - for_checking)/s)

# end
