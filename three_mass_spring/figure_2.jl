T = 10000          # Total number of steps to integrate
r = 0.5
q_true(t) = 0.1 * cos(2 * pi * t / (2.5 / r))                       # known forcing function 
q_kf(t) = 0.5 * q_true(t)                                           # forcing seen by KF (and adjoint)
data_steps = [1500 + k*1000 for k in 1:5]      # steps where data will be assimilated

sigmaf = 0.1           # standard deviation of random forcing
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
ops = build_ops(params_true)
ops.Gamma[1,1] = 1.0

x = create_data(params_true, ops)

fig = Figure(size=(1300, 660));
ax = Axis(fig[1,1], ylabel=L"q_1(t)")
lines!(ax, params_true.q.(y) .+ params_true.u[1,:], label=L"q_1(t)")
# lines!(ax, params_true.states[1, :] - params_true.states[3, :], label=L"x_1(t) - x_3(t)", linestyle=:dash)
axislegend(ax)

ax2 = Axis(fig[2,1], ylabel="Displacement")
lines!(ax2, params_true.states[1,:], label=L"x_1(t)")
lines!(ax2, params_true.states[1,:] - params_true.states[3,:], linestyle=:dash, label=L"x_1(t) - x_3(t)")
axislegend(ax2)

ax3 = Axis(fig[3,1], xlabel="Timestep", ylabel="Energy")
lines!(ax3, params_true.energy[3,:], label="Total energy")
lines!(ax3, params_true.energy[1,:], label="Kinetic energy", linestyle=:dash)
lines!(ax3, params_true.energy[2,:], label="Potential energy", linestyle=:dash)
axislegend(ax3)
