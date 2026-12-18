# Input-driven, raw-Hipparcos minus DR4 PM prior. No catalogue calibration.
using LinearAlgebra: dot, diag, eigvals

_frame_get(s, k, default=nothing) = s isa NamedTuple ?
    (hasproperty(s,k) ? getproperty(s,k) : default) :
    get(s,k,get(s,String(k),default))
_frame_object(s) = s isa Union{NamedTuple,AbstractDict}
_frame_matrix(c) = c isa AbstractMatrix ? Matrix{Float64}(c) :
    reduce(vcat, (permutedims(Float64.(row)) for row in c))

function _hip_spin_projection(ra_deg, dec_deg)
    a,d = deg2rad.((Float64(ra_deg),Float64(dec_deg)))
    all(isfinite,(a,d)) && abs(dec_deg) <= 90 ||
        throw(ArgumentError("frame model needs finite ICRS coordinates and -90 ≤ dec_deg ≤ 90"))
    sa,ca=sincos(a); sd,cd=sincos(d)
    return [-sd*ca -sd*sa cd; sa -ca 0.0]
end

# Mignard & Klioner (2012), Eqs. 7–10: Condon–Shortley phase in P.
# Propagate P, dP/dδ and P/cosδ together, avoiding division at the poles.
function _hip_vsh(kind, l, m, ra_deg, dec_deg)
    a,d=deg2rad.((ra_deg,dec_deg)); s,c=sincos(d)
    f=prod(Float64(1-2k) for k in 1:m; init=1.0)
    p=f*c^m
    dp=m==0 ? 0.0 : -m*f*s*c^(m-1)
    q=m==0 ? 0.0 : f*c^(m-1)
    prev=(0.0,0.0,0.0)
    for j in m+1:l
        next=((2j-1)*s*p-(j+m-1)*prev[1])/(j-m)
        nd=((2j-1)*(c*p+s*dp)-(j+m-1)*prev[2])/(j-m)
        nq=((2j-1)*s*q-(j+m-1)*prev[3])/(j-m)
        prev=(p,dp,q); p,dp,q=next,nd,nq
    end
    norm=sqrt((2l+1)/(4π)*prod(inv(Float64(k)) for k in l-m+1:l+m;init=1.0))
    phase=norm*cis(m*a)/sqrt(l*(l+1))
    return kind=="t" ? phase.*[dp,-im*m*q] : phase.*[im*m*q,dp]
end

function _hip_model_design(model, ra_deg, dec_deg)
    _frame_object(model) || throw(ArgumentError("hip_frame_offset.model must be an object"))
    omega=Float64.(_frame_get(model,:omega,zeros(3)))
    eps0=Float64.(_frame_get(model,:epsilon0,zeros(3)))
    length(omega)==length(eps0)==3 && all(isfinite,omega) && all(isfinite,eps0) ||
        throw(ArgumentError("omega and epsilon0 must each have three finite components"))
    # epsilon0 is constant orientation: independent position origins absorb it.
    J=_hip_spin_projection(ra_deg,dec_deg); coeff=collect(omega)
    vsh=_frame_get(model,:vsh,NamedTuple())
    _frame_object(vsh) || throw(ArgumentError("vsh must contain a terms list"))
    seen=Set{Tuple{String,Int,Int}}()
    for term in _frame_get(vsh,:terms,[])
        _frame_object(term) || throw(ArgumentError("VSH terms must be objects"))
        kind=String(_frame_get(term,:kind,"")); l=_frame_get(term,:l,0); m=_frame_get(term,:m,-1)
        kind in ("s","t") && l isa Integer && m isa Integer && 1<=l<=10 && 0<=m<=l ||
            throw(ArgumentError("VSH needs kind=s/t, integer 1≤l≤10 and 0≤m≤l"))
        key=(kind,Int(l),Int(m))
        key in seen && throw(ArgumentError("duplicate VSH term $key"))
        push!(seen,key)
        re=Float64(_frame_get(term,:re,0.0)); imc=Float64(_frame_get(term,:im,0.0))
        all(isfinite,(re,imc)) && (m>0 || imc==0) ||
            throw(ArgumentError("VSH coefficients must be finite; m=0 is real"))
        V=_hip_vsh(kind,l,m,ra_deg,dec_deg)
        J=hcat(J,(m==0 ? 1 : 2).*real.(V)); push!(coeff,re)
        if m>0
            J=hcat(J,-2 .*imag.(V)); push!(coeff,imc)
        end
    end
    return J,coeff
end

function _hip_model_cov(model, n)
    c=_frame_get(model,:cov); sigma=_frame_get(model,:sigma)
    (c===nothing) != (sigma===nothing) || throw(ArgumentError(
        "frame model needs exactly one of coefficient cov or local per-axis sigma"))
    if c!==nothing
        C=_frame_matrix(c)
        size(C)==(n,n) && all(isfinite,C) && issymmetric(C) ||
            throw(ArgumentError("model.cov must be a finite symmetric $n×$n coefficient covariance"))
        minimum(eigvals(Symmetric(C))) >= -1e-12*max(1.0,maximum(abs,C)) ||
            throw(ArgumentError("model coefficient covariance must be positive semidefinite"))
        return C,nothing
    end
    s=sigma isa Real ? fill(Float64(sigma),2) : Float64.(sigma)
    length(s)==2 && all(x->isfinite(x)&&x>0,s) ||
        throw(ArgumentError("model.sigma must be positive scalar or two local PM sigmas"))
    return nothing,Matrix(Diagonal(s.^2))
end

"""
    hip_frame_prior(spec; ra_deg=nothing, dec_deg=nothing)

Resolve an opt-in raw-Hipparcos minus DR4 PM Gaussian in mas/yr. `false`
(default) disables it; `true` uses zero mean and 0.25 mas/yr per local axis.
Objects accept `mean_pmra`, `mean_pmdec`, `cov`, or a global `model` with
`omega`, optional `epsilon0`/`vsh`, and coefficient `cov` or local `sigma`.
The active spin field is `omega × r`. See the data guide for VSH conventions.
"""
function hip_frame_prior(spec; ra_deg=nothing, dec_deg=nothing)
    (spec===false || spec===nothing) && return nothing
    spec isa HipFrameOffset && return spec
    (spec===true || (_frame_object(spec) && isempty(spec))) &&
        return HipFrameOffset(zeros(2),[0.25^2 0;0 0.25^2])
    _frame_object(spec) || throw(ArgumentError(
        "hip_frame_offset must be true, false, {mean_pmra,mean_pmdec,cov}, or {model}"))
    model=_frame_get(spec,:model)
    if model!==nothing
        length(spec)==1 || throw(ArgumentError("model cannot be combined with per-star prior keys"))
        ra_deg!==nothing && dec_deg!==nothing || throw(ArgumentError(
            "global hip_frame_offset model requires target ra_deg and dec_deg (ICRS degrees)"))
        J,c=_hip_model_design(model,ra_deg,dec_deg)
        C,local_cov=_hip_model_cov(model,length(c))
        projected=C===nothing ? local_cov : Matrix(Symmetric(J*C*J'))
        return HipFrameOffset(J*c,projected)
    end
    all(k->_frame_get(spec,k)!==nothing,(:mean_pmra,:mean_pmdec,:cov)) ||
        throw(ArgumentError("per-star hip_frame_offset needs mean_pmra, mean_pmdec and cov"))
    return HipFrameOffset([_frame_get(spec,:mean_pmra),_frame_get(spec,:mean_pmdec)],_frame_get(spec,:cov))
end
export hip_frame_prior

function _validate_hip_frame_spec(spec)
    if _frame_object(spec) && _frame_get(spec,:model)!==nothing
        length(spec)==1 || throw(ArgumentError("model cannot be combined with per-star prior keys"))
        model=_frame_get(spec,:model)
        _,c=_hip_model_design(model,0.0,0.0)
        _hip_model_cov(model,length(c))
    else
        hip_frame_prior(spec)
    end
    return nothing
end

function _resolve_hip_frame_offset(iad, spec; ra_deg=nothing, dec_deg=nothing)
    _validate_hip_frame_spec(spec)
    (spec===false || spec===nothing || iad===nothing) && return nothing
    any(iad.dr4) && any(>(0),iad.hip_id) || return nothing
    length(unique(filter(>(0),iad.hip_id)))==1 || throw(ArgumentError(
        "a joint Hipparcos/DR4 IAD fit must contain one Hipparcos target"))
    return hip_frame_prior(spec;ra_deg,dec_deg)
end

_iad_extended(data) = data.iad !== nothing &&
    (data.hip_frame_offset !== nothing || any(!=(1.0), data.iad.likelihood_weight))

# Finite Gaussian prior, with its normalization retained. Flat nuisance
# columns and their numerical order stay identical to the legacy design.
# Composite powers multiply the WHOLE per-reduction log likelihood, including
# its normalizing constants, before integrating the shared parameters.
function _iad_frame_fit(theta::Theta{T}, data; residual=nothing) where {T<:Real}
    iad = data.iad; n = n_iad(iad); ni = n_iad_inst(iad)
    nf = _iad_n_q(ni); prior = data.hip_frame_offset
    ng = prior === nothing ? 0 : 2
    if residual === nothing
        _, orbs, masses = _iad_active_orbits(theta,astrom_M_pri(theta),astrom_plx(theta),data.t_ref)
        residual = Vector{T}(undef,n)
        _iad_residuals!(residual,iad,orbs,masses,astrom_plx(theta))
    end
    X = zeros(T,n,nf); H = zeros(T,n,2)
    pos = _iad_pos_cols(ni)
    for j in 1:n
        m=iad.inst[j]; s=iad.sinpsi[j]; c=iad.cospsi[j]; τ=iad.pm_factor[j]
        X[j,pos[m]]=s; X[j,pos[m]+1]=c; X[j,3]=s*τ; X[j,4]=c*τ
        if iad.hip_id[m] > 0
            H[j,1]=s*τ; H[j,2]=c*τ
        end
    end
    Z = ng == 0 ? X : hcat(X,H)
    r = prior === nothing ? residual : residual - H*prior.mu
    A=zeros(T,nf+ng,nf+ng); v=zeros(T,nf+ng); rWr=zero(T)
    ld=zero(T); neff=0.0
    s2=_iad_jitter2(theta,ni); t2=_dr4_transit_jitter2(theta,ni)
    # Sum block precision products via Sherman–Morrison. A DR4 transit's
    # covariance is diag(σ²+s²)+τ²11'; Hipparcos τ² is always zero.
    for g in _iad_fov_transits(iad)
        m=iad.inst[first(g)]; power=iad.likelihood_weight[m]
        w = T[inv(iad.abscissa_err[j]^2 + (s2 === nothing ? zero(T) : s2[m])) for j in g]
        τ2=t2 === nothing ? zero(T) : t2[m]
        B=Z[g,:]; y=r[g]; wb=B' * w; wr=dot(w,y)
        k=τ2/(1+τ2*sum(w))
        A .+= power .* (B'*(w.*B) - k.*(wb*wb'))
        v .+= power .* (B'*(w.*y) - k.*wb.*wr)
        rWr += power*(dot(y,w.*y)-k*wr^2)
        ld += power*(-sum(log,w)/2 + log1p(τ2*sum(w))/2)
        neff += power*length(g)
    end
    if prior !== nothing
        A[nf+1:nf+2,nf+1:nf+2] .+= prior.precision
    end
    F=cholesky(Symmetric(A))
    q=F\v
    chi2=rWr-dot(v,q)
    ll=-chi2/2-ld-sum(log,diag(F.L))-
        (prior === nothing ? zero(T) : prior.logdet_cov/2)-
        (neff-nf)*oftype(chi2,log(2π))/2
    offset=prior === nothing ? zeros(T,2) : prior.mu+q[nf+1:nf+2]
    oc=r-Z*q
    prior_chi2=prior === nothing ? zero(T) : dot(q[nf+1:nf+2],prior.precision*q[nf+1:nf+2])
    return (; ll,chi2,q,oc,offset,X,H,raw_residual=residual,n_flat=nf,prior_chi2,neff)
end

function _iad_frame_diagnostics!(sink,theta,data,fit)
    iad=data.iad; ni=n_iad_inst(iad)
    # Independent within-mission slopes diagnose the remaining Δμ, rather
    # than asserting zero because the physical model shares a single μ.
    slopes=Vector{Vector{Float64}}()
    for m in 1:ni
        g=findall(==(m),iad.inst)
        B=hcat(iad.sinpsi[g],iad.cospsi[g],iad.sinpsi[g].*iad.pm_factor[g],
               iad.cospsi[g].*iad.pm_factor[g])
        w=inv.(iad_sigma_eff(theta,iad)[g])
        q=(w.*B) \ (w.*fit.raw_residual[g])
        push!(slopes,Float64.(q[3:4]))
    end
    hips=findall(>(0),iad.hip_id); gaia=findall(iad.dr4)
    if !isempty(hips) && !isempty(gaia)
        pw=iad.likelihood_weight[hips]; pw ./= sum(pw)
        hp=sum(pw[k]*slopes[m] for (k,m) in enumerate(hips))
        sink["hip_gaia_delta_pm"]=hp-sum(slopes[gaia])/length(gaia)-fit.offset
        sink["hip_frame_offset"]=Float64.(fit.offset)
    end
    common=_iad_ref_common(iad)
    sink["shared_pm"]=Float64.(fit.q[3:4])+[common[4],common[5]]
    return sink
end
