function mso_nlp(params_adjoint::mso_params_ops, u_guess::Vector{Float64})

    nvar = length(u_guess)
    meta = NLPModelMeta(nvar;
        ncon=0,
        nnzh=0,
        x0=u_guess
    )

    return mso_nlp{Float64, Vector{Float64}}(meta, Counters(), params_adjoint)

end

function NLPModels.obj(nlp::mso_nlp, u_guess)

    T = nlp.params.T

    u = reshape(u_guess, 6, T+1)

    nlp.params.x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    nlp.params.states .= zeros(6, T+1)
    nlp.params.J = 0.0
    nlp.params.energy .= zeros(3, T+1)

    nlp.params.u .= u

    integrate(nlp.params)

    return nlp.params.J

end

function NLPModels.grad!(nlp::mso_nlp, u_guess, G)

    T = nlp.params.T

    u = reshape(u_guess, 6, T+1)

    nlp.params.x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    nlp.params.states .= zeros(6, T+1)
    nlp.params.J = 0.0
    nlp.params.energy .= zeros(3, T+1)

    nlp.params.u .= u

    dparams = Enzyme.make_zero(nlp.params)
    dparams.J = 1.0
    autodiff(Enzyme.Reverse, integrate, Duplicated(nlp.params, dparams))

    G .= vec(dparams.u)

    return nothing

end