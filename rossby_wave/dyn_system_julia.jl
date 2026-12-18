# This script computes the coefficients of the modes in our simplified
# dynamical system, not a true solution to the Rossby wave equation. To do
# this we use the Kalman filter for data assimilation and an RTS smoother
# for smoothing. Here we actually build an operator E capable of moving
# between wave observations and coefficients of our modes, allowing us to
# examine properties of this matrix later.
#
# We define
#
#      psi(t, x, y) = sum_n sum_m exp(-i sigma_nm t - i beta
#           x/sigma_nm) c_nm sin(n pi x) sin(m pi y)
#
# where
#
#      sigma_nm = ( beta/2 ) (1/( pi sqrt(n^2 + m^2) ) )
#
# is our non-dimensional dispersion relation and c_nm are coefficients
# dependent on psi(0, x, y).

# Helper replicating MATLAB's meshgrid (note: output size is
# (length(y), length(x)), matching MATLAB's convention)
function meshgrid(x, y)
    X = [xi for yi in y, xi in x]
    Y = [yi for yi in y, xi in x]
    return X, Y
end

# inline Stommel solution function
function stommel_soln(C1, C2, Ra, beta, xv, yv)
    exp_neg = exp(xv/2 * (-sqrt(4 * pi^2 * Ra^2 + beta^2)/Ra - beta / Ra))
    exp_pos = exp(xv/2 * ( sqrt(4 * pi^2 * Ra^2 + beta^2)/Ra - beta / Ra))
    return 1/(pi^2 * Ra) * ( ((C2 - 1) / (C2 - C1)) * exp_neg +
                ((1 - C1) / (C2 - C1)) * exp_pos - 1 ) * sin(pi * yv)
end

# creating a function that computes a specific sigma_nm value
sigma_func(nn, mm) = -beta * L / (2 * pi * sqrt(nn^2 + mm^2))

function run_rossby_wave_kf_rts_adj(;initcond=false, forcing=false, initcondforcing=false, forcinginitcond=false, simultaneous=false, initcondsim=false)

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

    params_true = rossby_params(T=T, X=X, Y=Y, n=n, m=m, Nn=Nn, Mm=Mm, q=true_q, q_fixed=true_q)
    params_true.A[1:NM, 1:NM] .= exp(-params_true.b) .* 
        Diagonal(exp.(-1im .* params_true.vec_sigma_nm .* params_true.dt))
    params_true.A[end, end] = 1.0 + 0im

    params_pred = rossby_params(T=T, data_steps=data_steps, X=X, Y=Y, n=n, m=m, Nn=Nn, Mm=Mm,
        A=params_true.A, q = 0.5 .* params_true.q, q_fixed = 0.5 .* params_true.q, x0 = 1.5 .* params_true.x0)
    params_kf = rossby_params(T=T, data_steps=data_steps, X=X, Y=Y, n=n, m=m, Nn=Nn, Mm=Mm,
        A=params_true.A, q = 0.5 .* params_true.q, q_fixed = 0.5 .* params_true.q, x0 = 1.5 .* params_true.x0)
    params_adj = rossby_params(T=T, data_steps=data_steps, X=X, Y=Y, n=n, m=m, Nn=Nn, Mm=Mm,
        A=params_true.A, q = 0.5 .* params_true.q, q_fixed = 0.5 .* params_true.q, x0 = 1.5 .* params_true.x0, x0_fixed = 1.5 .* params_true.x0)

    # Running the true model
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

    # running the prediction model with no data assimilation
    params_pred.states[:, 1] = params_kf.x0
    params_pred.energy[1] = sum(abs.(params_pred.states[1:end-1, 1]).^2)
    state_pred = params_pred.single_state
    for j = 2:T+1
        state_pred = params_pred.A * state_pred + params_pred.q[:, j]
        params_pred.states[:, j] .= state_pred
        params_pred.energy[j] = sum(abs.(state_pred[1:end-1]).^2)
    end

    # running the Kalman filter
    params_kf.states[:, 1] = params_kf.x0
    params_kf.energy[1] = sum(abs.(params_kf.states[1:end-1, 1]).^2)
    params_kf.states_before_data[:, 1] .= params_kf.x0
    params_kf.data = data
 
    P0 = Diagonal(ComplexF64.((0.5 .* params_kf.x0).^2))

    # I'm adding a portion to my loss function about the initial condition using the above
    # uncertainty
    params_adj.P[:,:,1] = inv(P0)

    params_kf.P[:, :, 1] = P0
    params_kf.P_before_data[:, :, 1] = P0

    state_kf = params_kf.single_state
    for j = 2:T+1
 
        state_kf = params_kf.A * params_kf.states[:, j-1] + params_kf.q[:, j]
        temp_P = params_kf.A * params_kf.P[:, :, j-1] * params_kf.A' +
                    params_kf.Gamma * params_kf.Q * params_kf.Gamma'
 
        params_kf.states_before_data[:, j] .= state_kf
        params_kf.P_before_data[:, :, j] = temp_P
 
        if j in params_kf.data_steps
 
            # calculate Kalman gain matrix
            params_kf.K = temp_P * params_kf.E' * inv(params_kf.E * temp_P * params_kf.E' + params_kf.R)
 
            # incorporate data
            params_kf.states[:, j] = state_kf + params_kf.K * (params_kf.data[:, j] - params_kf.E * state_kf)
            params_kf.P[:, :, j] = temp_P - params_kf.K * params_kf.E * temp_P
 
        else
 
            params_kf.states[:, j] = state_kf
            params_kf.P[:, :, j] = temp_P
 
        end
 
        params_kf.energy[j] = sum(abs.(params_kf.states[1:end-1, j]).^2)
 
    end

    # Now that the Kalman filter has been used to the final time and all
    # available data has been incorporated, we want to run the RTS smoother
    # backwards to improve the prediction

    # storage for the smoothed states and energy
    params_kf.Q_RTS[:, :, end] = params_kf.Q

    # the initial value for the smoother is just what was computed with the KF
    params_kf.P_RTS[:, :, end] = params_kf.P[:, :, end]
    params_kf.states_RTS[:, end] .= params_kf.states[:, end]
    params_kf.energy_RTS[end] = sum(abs.(params_kf.states_RTS[1:end-1, end]).^2)
    params_kf.forcing_RTS[:, end] .= params_kf.q[:, end]

    for j = T:-1:1
 
        L = params_kf.P[:, :, j] * params_kf.A' * inv(params_kf.P_before_data[:, :, j+1])
        M = params_kf.Q * params_kf.Gamma' * inv(params_kf.P_before_data[:, :, j+1])
 
        params_kf.states_RTS[:, j] .= params_kf.states[:, j] .+
                    L * (params_kf.states_RTS[:, j+1] .- params_kf.states_before_data[:, j+1])
 
        params_kf.P_RTS[:, :, j] = params_kf.P[:, :, j] .+ L * (params_kf.P_RTS[:, :, j+1] .-
                    params_kf.P_before_data[:, :, j+1]) * L'
 
        params_kf.forcing_RTS[:, j] .= params_kf.q[:, j] .+ M * (params_kf.states_RTS[:, j+1] .-
                                                params_kf.states_before_data[:, j+1])
        params_kf.Q_RTS[:, :, j] = params_kf.Q .+ M * (params_kf.P_RTS[:, :, j+1] .-
                    params_kf.P_before_data[:, :, j+1]) * M'
 
        params_kf.M_operators[:, :, j] = M
        params_kf.L_operators[:, :, j] = L

        params_kf.energy_RTS[j] = sum(abs.(params_kf.states_RTS[1:end-1, j]).^2)
 
    end

    params_adj.data = data
    if params_adj.x0 != params_pred.x0
        error("your initial condition is wrong")
    end
    if params_adj.q != params_pred.q
        error("your initial forcing is wrong")
    end
    if norm(params_adj.x0_fixed) === 0.0
        error("something zeroed out the fixed initial condition")
    end
    if params_adj.data != params_kf.data
        error("something made the data incorrect")
    end

    if initcond
        params_adj.states[:, 1] = params_kf.x0
        params_adj.data = data
        param_guess = params_adj.x0
        params_adj.q .= copy(params_true.q)
        nlpx0 = rossby_nlp(params_adj, param_guess)
        resultx0 = madnlp(
            nlpx0;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=20
        )

        params_adj.data = data
        params_adj.x0 .= resultx0.solution

        params_adj.states[:, 1] = params_adj.x0
        params_adj.energy[1] = sum(abs.(params_adj.states[1:end-1, 1]).^2)

        integrate_adj(params_adj)

        result = resultx0

    elseif forcing
        params_adj.data .= data
        param_guess = vec(params_adj.q[1:end-1, :])
        nlpq = rossby_nlp(params_adj, param_guess)
        qn_options = MadNLP.QuasiNewtonOptions(;max_history=200)
        resultq = madnlp(
            nlpq;
            hessian_approximation=MadNLP.CompactLBFGS,
            quasi_newton_options=qn_options,
            max_iter=30
        )

        # if params_adj.x0 != params_adj.x0_fixed
        #     error("the initial condition changed after the optimization")
        # end

        params_adj.data = data
        params_adj.q[1:end-1, :] .= reshape(resultq.solution, NM, T+1)
        params_adj.q[end, :] .= 0.0
    
        params_adj.states[:, 1] = params_adj.x0
        params_adj.energy[1] = sum(abs.(params_adj.states[1:end-1, 1]).^2)

        integrate_adj(params_adj)

        result = resultq

    elseif initcondforcing

        params_adj.states = zeros(ComplexF64, size(params_adj.states))
        params_adj.states[:, 1] = params_kf.x0
        param_guess = params_adj.x0
        nlpx0 = rossby_nlp(params_adj, param_guess)
        resultx0 = madnlp(
            nlpx0;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=20
        )

        params_adj.states = zeros(ComplexF64, size(params_adj.states))
        params_adj.energy = zeros(ComplexF64, size(params_adj.energy))

        params_adj.x0 .= resultx0.solution
        params_adj.states[:, 1] = resultx0.solution
        param_guess = vec(params_adj.q)

        nlpq = rossby_nlp(params_adj, param_guess)
        resultq = madnlp(
            nlpq;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=50
        )

        params_adj.x0 .= resultx0.solution
        params_adj.q .= reshape(resultq.solution, NM+1, T+1)

        params_adj.states[:, 1] = params_adj.x0
        params_adj.energy[1] = sum(abs.(params_adj.states[1:end-1, 1]).^2)

        integrate_adj(params_adj)

        result = [resultx0, resultq]

    elseif forcinginitcond

        param_guess = vec(params_adj.q)

        nlpq = rossby_nlp(params_adj, param_guess)
        resultq = madnlp(
            nlpq;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=50
        )

        params_adj.x0 .= params_adj.x0_fixed
        params_adj.q .= reshape(resultq.solution, NM+1, T+1)

        params_adj.states[:, 1] = params_kf.x0
        param_guess = params_adj.x0
        nlpx0 = rossby_nlp(params_adj,param_guess)
        resultx0 = madnlp(
            nlpx0;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=20
        )

        params_adj.x0 .= resultx0.solution
        params_adj.q .= reshape(resultq.solution, NM+1, T+1)

        params_adj.states[:, 1] = params_adj.x0
        params_adj.energy[1] = sum(abs.(params_adj.states[1:end-1, 1]).^2)

        integrate_adj(params_adj)

        result = [resultx0, resultq]

    elseif simultaneous
        # running the adjoint but minimizing with respect to initial condition and forcing
        # simultaneously

        param_guess = vcat(params_adj.x0, vec(params_adj.q[1:end-1, :]))
        nlpx0andq = rossby_nlp(params_adj, param_guess)
        resultx0andq = madnlp(
            nlpx0andq;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=50
        )

        params_adj.data = data
        params_adj.x0 .= resultx0andq.solution[1:NM+1]
        params_adj.q[1:end-1, :] .= reshape(resultx0andq.solution[NM+2:end], NM, T+1)
        params_adj.q[end, :] .= 0.0
    
        params_adj.states[:, 1] = params_adj.x0
        params_adj.energy[1] = sum(abs.(params_adj.states[1:end-1, 1]).^2)
        integrate_adj(params_adj)

        result = resultx0andq

    elseif initcondsim
        params_adj.states[:, 1] = params_adj.x0
        params_adj.data = data
        param_guess = params_adj.x0
        nlpx0 = rossby_nlp(params_adj, param_guess)
        resultx0 = madnlp(
            nlpx0;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=20
        )

        params_adj.states[:, 1] = resultx0.solution
        params_adj.x0 = resultx0.solution
        param_guess = vcat(params_adj.x0, vec(params_adj.q))
        nlpx0andq = rossby_nlp(params_adj, param_guess)
        resultx0andq = madnlp(
            nlpx0andq;
            hessian_approximation=MadNLP.CompactLBFGS,
            max_iter=50
        )
        params_adj.x0 .= resultx0andq.solution[1:NM+1]
        params_adj.q .= reshape(resultx0andq.solution[NM+2:end], NM+1, T+1)

        params_adj.states[:, 1] = params_adj.x0
        params_adj.energy[1] = sum(abs.(params_adj.states[1:end-1, 1]).^2)
        integrate_adj(params_adj)

        result = resultx0andq

    else
        println("No adjoint run was done")
    end

    if params_adj.data != params_kf.data
        error("something made the data incorrect after the optimization")
    end

    # creating the psi values for all of the different tools (KF, pred, RTS).
    for k = 1:T+1
 
        for j = 1:length(n)*length(m)
 
            params_kf.psi[:,:,k] = params_kf.psi[:,:,k] .+ params_kf.states[j, k] .* 
                exp.(-1im .* params_kf.beta .* X ./ params_kf.vec_sigma_nm[j]) .*
                sin.(params_kf.vec_m[j] .* pi .* Y) .* sin.(params_kf.vec_n[j] .* pi .* X)
 
            params_kf.psi_RTS[:,:,k] = params_kf.psi_RTS[:,:,k] .+ params_kf.states_RTS[j, k] .* 
                exp.(-1im .* params_kf.beta .* X ./ params_kf.vec_sigma_nm[j]) .*
                sin.(params_kf.vec_m[j] .* pi .* Y) .* sin.(params_kf.vec_n[j] .* pi .* X)
 
            params_true.psi[:,:,k] = params_true.psi[:,:,k] .+ params_true.states[j, k] .* 
                exp.(-1im .* params_true.beta .* X ./ params_true.vec_sigma_nm[j]) .*
                sin.(params_true.vec_m[j] .* pi .* Y) .* sin.(params_true.vec_n[j] .* pi .* X)
 
            params_pred.psi[:,:,k] = params_pred.psi[:,:,k] .+ params_pred.states[j, k] .*
                exp.(-1im .* params_pred.beta .* X ./ params_pred.vec_sigma_nm[j]) .*
                sin.(params_pred.vec_m[j] .* pi .* Y) .* sin.(params_pred.vec_n[j] .* pi .* X)

 
            params_adj.psi[:,:,k] = params_adj.psi[:,:,k] .+ params_adj.states[j, k] .*
                exp.(-1im .* params_adj.beta .* X ./ params_adj.vec_sigma_nm[j]) .*
                sin.(params_adj.vec_m[j] .* pi .* Y) .* sin.(params_adj.vec_n[j] .* pi .* X)
 
        end

        # adding stommel solution
        params_kf.psi[:,:,k] = params_kf.psi[:,:,k] .+ params_kf.states[end, k] .* stommel_soln.(params_kf.C1, params_kf.C2, params_kf.Ra, params_kf.beta, X, Y)
        params_true.psi[:,:,k] = params_true.psi[:,:,k] .+ params_true.states[end, k] .* stommel_soln.(params_true.C1, params_true.C2, params_true.Ra, params_true.beta, X, Y)
        params_kf.psi_RTS[:,:,k] = params_kf.psi_RTS[:,:,k] .+ params_kf.states_RTS[end, k] .* stommel_soln.(params_kf.C1, params_kf.C2, params_kf.Ra, params_kf.beta, X, Y)
        params_pred.psi[:,:,k] = params_pred.psi[:,:,k] .+ params_pred.states[end, k] .* stommel_soln.(params_pred.C1, params_pred.C2, params_pred.Ra, params_pred.beta, X, Y)
        params_adj.psi[:,:,k] = params_adj.psi[:,:,k] .+ params_adj.states[end, k] .* stommel_soln.(params_adj.C1, params_adj.C2, params_adj.Ra, params_adj.beta, X, Y)

    end

    return params_true, params_pred, params_kf, params_adj, result

end

# I could create more allocations in the model structure for all of this, I just really don't feel like 
# it right now, maybe at a later date
function extra_computations()

    T = 2000
    Length = 1  # length of square basin, 1 b/c non-dimensionalized
    dx = .01; dy = .01
    x = collect(0:dx:Length); y = collect(0:dy:Length)
    X, Y = meshgrid(x, y)

    psi_stommel = stommel_soln.(params_true.C1, params_true.C2, params_true.Ra, params_true.beta, X, Y)

    # here we compute the western boundary current from the computed psi values
    wbc_true = zeros(T+1)
    wbc_pred = zeros(T+1)
    wbc_KF = zeros(T+1)
    wbc_RTS = zeros(T+1)
    wbc_adj = zeros(T+1)

    wbc_stommel = zeros(T+1)

    for j = 1:T+1

        wbc_true[j] = real(params_true.psi[1, 50, j]) - real(params_true.psi[20, 50, j])
        wbc_pred[j] = real(params_pred.psi[1, 50, j]) - real(params_pred.psi[20, 50, j])
        wbc_KF[j] = real(params_kf.psi[1, 50, j]) - real(params_kf.psi[20, 50, j])
        wbc_RTS[j] = real(params_kf.psi_RTS[1, 50, j]) - real(params_kf.psi_RTS[20, 50, j])
        wbc_adj[j] = real(params_adj.psi[1, 50, j]) - real(params_adj.psi[20, 50, j])

        wbc_stommel[j] = real(psi_stommel[1, 50]) - real(psi_stommel[20, 50])

    end

    wbc_uncertainty_KF = zeros(T+1)
    wbc_uncertainty_RTS = zeros(T+1)
 
    for j = 1:T+1
        wbc_uncertainty_KF[j] = sqrt(real(params_kf.F' * params_kf.P[:, :, j] * params_kf.F))
        wbc_uncertainty_RTS[j] = sqrt(real(params_kf.F' * params_kf.P_RTS[:, :, j] * params_kf.F))
    end

    # computing and storing the uncertainties wanted for plots

    steady_uncertainty_KF = zeros(T+1)
    steady_uncertainty_RTS = zeros(T+1)

    L_matrix_diag_real = zeros(T)
    L_matrix_diag_imag = zeros(T)
    L_norms = zeros(T)

    M_norms = zeros(T)
    M_multiplied_norms = zeros(T)

    forcing_RTS_uncertainty = zeros(T+1)

    for j = 1:T+1
        steady_uncertainty_KF[j] = sqrt(real(params_kf.P[end, end, j]))
        steady_uncertainty_RTS[j] = sqrt(real(params_kf.P_RTS[end, end, j]))
        forcing_RTS_uncertainty[j] = sqrt(real(params_kf.Q_RTS[2, 2, j]))
    end
 
    for j = 1:T
        L_matrix_diag_real[j] = real(params_kf.L_operators[2, 2, j])
        L_matrix_diag_imag[j] = imag(params_kf.L_operators[2, 2, j])
        L_norms[j] = norm(params_kf.L_operators[:, :, j])
        M_norms[j] = norm(params_kf.M_operators[:, :, j])
    end

    M_multiplied_norms[T] = norm(params_kf.M_operators[:, :, T])
    temp_mat = params_kf.M_operators[:, :, T]
    for j = T-1:-1:1
        temp_mat = params_kf.M_operators[:, :, j] * temp_mat
        M_multiplied_norms[j] = norm(temp_mat)
    end

    # using F to find the uncertainty values in the WBC estimates

    wbc_uncertainty_KF = zeros(T+1)
    wbc_uncertainty_RTS = zeros(T+1)

    for j = 1:T+1

        wbc_uncertainty_KF[j] = sqrt(real(F' * uncertainty[j] * F))
        wbc_uncertainty_RTS[j] = sqrt(real(F' * uncertainty_RTS[j] * F))

    end

end

# all of the plots from the Matlab script, removing the ones that were commented out
function plot_rossby_wave_results()

    data_steps = params_adj.data_steps
    # wbc figure
    fig1 = Figure(size=(1000, 900));

    ax1 = Axis(fig1[1,1])
    lines!(ax1, wbc_KF, label="KF")
    lines!(ax1, wbc_stommel, linestyle=:dash, label="Steady solution")
    vlines!(ax1, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax1)

    ax2 = Axis(fig1[2,1])
    lines!(ax2, wbc_RTS, label="RTS")
    lines!(ax2, wbc_stommel, linestyle=:dash, label="Steady solution")
    vlines!(ax2, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax2)

    ax3 = Axis(fig1[3,1], xlabel="Time step")
    lines!(ax3, wbc_adj, label="Adjoint")
    lines!(ax3, wbc_stommel, linestyle=:dash, label="Steady solution")
    vlines!(ax3, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax3)

    # modes figure
    fig2 = Figure(size=(800, 700));

    ax4 = Axis(fig2[1,1], ylabel="Non-dim Periods")
    scatter!(ax4, 2*pi ./ abs.(vec_sigma_nm), marker=:star5, label=L"2\pi / |\sigma_{nm}|")
    axislegend(ax4)

    ax5 = Axis(fig2[2,1], ylabel="Radian freq.", xlabel="1, 2, ..., N * M")
    scatter!(ax5, abs.(vec_sigma_nm), marker=:star5, label=L"|\sigma_{nm}|")
    axislegend(ax5)

    # sample streamfunction plot
    fig3 = Figure(size=(700, 600));
    ax6 = Axis(fig3[1,1], xlabel="x", ylabel="y", title=L"\psi(167 \Delta t, x, y)")
    hm = contourf!(ax6, x, y, real(params_true.psi[:,:,167])')
    Colorbar(fig3[1,2], hm)

    half_range = collect(1/8:1/8:7/8)
    x_vals = vcat(half_range, half_range)
    y_vals = vcat(1/3 .* ones(length(half_range)), 2/3 .* ones(length(half_range)))
    scatter!(ax6, x_vals, y_vals, color=:red, markersize=14)
    lines!(ax6, 0:.01:0.2, 0.5 .* ones(length(0:.01:0.2)), linewidth=3, color=:red)

    # streamfunction comparison
    fig4 = Figure(size=(1400, 500));

    ax7 = Axis(fig4[1,1], xlabel="x", ylabel="y", title="True Wave")
    hm7 = contourf!(ax7, x, y, real(psi[167]))
    Colorbar(fig4[1,2], hm7)

    ax8 = Axis(fig4[1,3], xlabel="x", ylabel="y", title="KF Wave")
    hm8 = contourf!(ax8, x, y, real(params_kf.psi[167]))
    Colorbar(fig4[1,4], hm8)

    ax9 = Axis(fig4[1,5], xlabel="x", ylabel="y", title="RTS Wave")
    hm9 = contourf!(ax9, x, y, real(params_kf.psi_RTS[167]))
    Colorbar(fig4[1,6], hm9)

    # energy
    fig5 = Figure(size=(1200, 800));
    colors = Makie.wong_colors()

    ax10 = Axis(fig5[1,1], ylabel="Energy")
    lines!(ax10, params_true.energy, label="True", color=colors[1])
    lines!(ax10, params_pred.energy, linestyle=:dash, label="Pred", color=colors[2])
    lines!(ax10, params_kf.energy, label="KF", color=colors[3])
    lines!(ax10, params_kf.energy_RTS, linestyle=:dashdot, label="RTS", color=colors[4])
    lines!(ax10, params_adj.energy, linestyle=:dashdotdot, label="Adjoint", color=colors[5])
    vlines!(ax10, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax10)

    ax11 = Axis(fig5[2,1], ylabel="Energy", limits=(400, 1350, nothing, nothing))
    lines!(ax11, params_true.energy, label="True")
    lines!(ax11, params_pred.energy, linestyle=:dash, label="Pred")
    lines!(ax11, params_kf.energy, label="KF")
    lines!(ax11, params_kf.energy_RTS, linestyle=:dashdot, label="RTS")
    lines!(ax11, params_adj.energy, linestyle=:dashdotdot, label="Adjoint")
    vlines!(ax11, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax11)

    ax12 = Axis(fig5[3,1], ylabel="Energy", xlabel="Time step")
    lines!(ax12, params_true.energy .- params_kf.energy, label="True - KF", color=colors[3])
    lines!(ax12, params_true.energy .- params_kf.energy_RTS, label="True - RTS", linestyle=:dash, color=colors[4])
    lines!(ax12, params_true.energy .- params_adj.energy, label="True - Adjoint", linestyle=:dashdot, color=colors[5])
    vlines!(ax12, data_steps, color=:gray75, linestyle=:dot)
    hlines!(ax12, [0.0], color=:black)
    axislegend(ax12)

    # SVD of E
    Fsvd = svd(E)
    U, S, V = Fsvd.U, Fsvd.S, Fsvd.V

    fig6 = Figure(size=(800, 700));

    ax13 = Axis(fig6[1,1], xlabel="Singular value number")
    scatter!(ax13, S, marker=:star5, label=L"\lambda_j")
    axislegend(ax13)

    ax14 = Axis(fig6[2,1], xlabel="State vector element", limits=(nothing, nothing, 0, 1.5))
    scatter!(ax14, diag(V[:, 1:end-6] * V[:, 1:end-6]'), marker=:star5, label=L"\text{diag}(VV^T)_j")
    axislegend(ax14)

    # L norms 
    fig7 = Figure(size=(800, 700));

    ax15 = Axis(fig7[1,1], xlabel="Time step")
    lines!(ax15, t[2:end], L_norms, label=L"||\mathbf{L}(t)||")
    vlines!(ax15, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax15)

    ax16 = Axis(fig7[2,1], xlabel="Time step")
    lines!(ax16, t[2:end], L_matrix_diag_real, label=L"\text{Re}(L_{22}(t))")
    lines!(ax16, t[1:end-1], L_matrix_diag_imag, linestyle=:dash, label=L"\text{Im}(L_{22}(t))")
    vlines!(ax16, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax16)

    # ---- M norms ----
    fig8 = Figure(size=(800, 400))
    ax17 = Axis(fig8[1,1], xlabel="Time step")
    lines!(ax17, t[1:end-1], M_norms, label=L"||\mathbf{M}(t)||")
    vlines!(ax17, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax17)

    # ---- Forcing RTS + uncertainty ----
    fig9 = Figure(size=(800, 700));

    ax18 = Axis(fig9[1,1])
    lines!(ax18, real.(params_kf.forcing_RTS[2, :]), label=L"u_2(t)")
    axislegend(ax18)

    ax19 = Axis(fig9[2,1], xlabel="Timestep")
    lines!(ax19, real.(sqrt.(params_kf.Q_RTS[2,2, :])), label=L"(\mathbf{Q}_{2,2}(t,+))^{1/2}")
    vlines!(ax19, data_steps, color=:gray75, linestyle=:dot)
    axislegend(ax19)

    return fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9

end