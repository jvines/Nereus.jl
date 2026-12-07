# Shared synthetic RV evidence fixture; likelihood integrated independently.
function _balance_fixture()
    rng = MersenneTwister(73344)
    n = 40
    t = sort!(160 .* rand(rng,n))
    base = 12 .* cos.(2π .* t ./ 3.1)
    signal = cos.(2π .* t ./ 37.3 .+ 0.7)
    X = hcat(ones(n), signal, sin.(2π .* t ./ 37.3))
    noise = randn(rng,n); noise -= X * (X \ noise)
    noise *= sqrt(n / sum(abs2,noise))
    # Tune once using the independent integration below, not sampler occupancy.
    rv = base .+ 1.6 .* signal .+ noise
    data = Data(t_rv=t,rv=rv,rv_err=ones(n))
    priors = Dict{String,PriorSpec}("P_k1"=>FixedPrior(3.1),
        "K_k1"=>FixedPrior(12.), "Tp_k1"=>FixedPrior(0.),
        "P_k2"=>LogUniformPrior(20.,80.), "K_k2"=>UniformPrior(0.,6.),
        "Tp_k2"=>UniformPrior(-80.,80.), "gamma_A"=>UniformPrior(-50.,50.),
        "sigma_A"=>FixedPrior(0.))
    for k in 1:2, nm in ("sesinw","secosw")
        priors["$(nm)_k$k"] = FixedPrior(0.)
    end
    params = Params(max_kplanet=2,planet_modes=fill(RV_ONLY,2),data=data,
        instruments=InstrumentConfig(rv=["A"]),priors=priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    th = Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=2))
    Nereus.activate_planet!(th.td,1)
    return th,data,rv-base
end

function _balance_grid(data,y; np=600,nk=64,nm=256, precision=nothing)
    Ps = exp.(range(log(20.),log(80.);length=np+1)[1:end-1] .+ log(4.)/(2np))
    Ks = ((1:nk) .- 0.5) .* (6/nk)
    Ms = -80. .+ ((1:nm) .- 0.5) .* (160/nm)
    yc = y .- mean(y)
    weights = Array{Float64}(undef,np,nk,nm)
    for (i,P) in enumerate(Ps), (l,M) in enumerate(Ms)
        z = cos.(2π .* (data.t_rv .- M) ./ P)
        z .-= mean(z)
        a = precision === nothing ? dot(yc,z) : dot(y, precision*z)
        b = precision === nothing ? dot(z,z)/2 : dot(z,precision*z)/2
        for (j,K) in enumerate(Ks)
            weights[i,j,l] = K*a-K*K*b
        end
    end
    mx=maximum(weights); weights .= exp.(weights .- mx)
    lnB = mx+log(mean(weights))
    return lnB,Ps,Ks,Ms
end

