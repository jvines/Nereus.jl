# Geometry of the conditional wrapped Gaussian, in increasing marginal width.
# This ordering is used only to find images; densities keep the original full
# Gaussian arithmetic and the original Cartesian image/reduction order.
struct _PosteriorLatticeGeometry
    positions::Vector{Int}
    slots::Vector{Int}
    periods::Vector{Float64}
    L::Matrix{Float64}
end

function _posterior_lattice_geometry(pt,W,C)
    length(W)>1 || return nothing
    periods=pt.uppers[W]-pt.lowers[W]
    order=sortperm(diag(C)./periods.^2)
    F=cholesky(Symmetric(C[order,order]);check=false)
    issuccess(F) || return nothing
    return _PosteriorLatticeGeometry(order,W[order],periods[order],Matrix(F.L))
end

# Same subtraction, triangular solve, reduction and normalizer as MvNormal's
# scalar logpdf. Scratch is local to one density evaluation, never shared.
function _posterior_gaussian_logpdf!(scratch,z,c,normalizer,L)
    scratch .= z .- mean(c)
    ldiv!(L,scratch)
    return normalizer-sum(abs2,scratch)/2
end

function _posterior_lattice_center(g,mu,white,d)
    center=mu[g.slots[d]]
    for h in 1:d-1
        center+=g.L[d,h]*white[h]
    end
    return center
end

function _posterior_lattice_collect!(points::Vector{NTuple{NW,Int}},scores,g,y,mu,white,ns,z,scratch,
                                     c,normalizer,L,d,budget) where {NW}
    center=_posterior_lattice_center(g,mu,white,d)
    j=g.slots[d]; T=g.periods[d]; sd=g.L[d,d]
    width=sqrt(max(0.,budget))*sd
    lo=ceil(Int,(center-y[j]-width)/T)
    hi=floor(Int,(center-y[j]+width)/T)
    for n in lo:hi
        white[d]=(y[j]+T*n-center)/sd
        remaining=budget-white[d]^2
        remaining>=0 || continue
        ns[g.positions[d]]=n
        z[j]=y[j]+T*n
        if d==length(white)
            # A cap bounds scratch even for very broad/high-dimensional fits.
            # The unchanged dense algorithm remains the fallback.
            length(points)<100_000 || return false
            push!(points,ntuple(i->ns[i],Val(NW)))
            push!(scores,_posterior_gaussian_logpdf!(scratch,z,c,normalizer,L))
        else
            _posterior_lattice_collect!(points,scores,g,y,mu,white,ns,z,scratch,
                c,normalizer,L,d+1,remaining) || return false
        end
    end
    return true
end

_posterior_lattice_ranges(y,W,mu,periods,sigma,radius)=
    [floor(Int,(mu[j]-y[j]-radius*sigma)/T):ceil(Int,(mu[j]-y[j]+radius*sigma)/T)
     for (j,T) in zip(W,periods)]

function _posterior_lattice_count(ranges,limit)
    count=1
    for r in ranges
        n=length(r)
        n==0 && return 0
        (n<0 || count>div(limit,n)) && return nothing
        count*=n
    end
    return count
end

# A function barrier gives the Cartesian iterator a concrete tuple length.
function _posterior_lattice_rectangle!(terms,z,scratch,c,normalizer,L,y,W,periods,points)
    for (i,point) in enumerate(points)
        for (h,j) in enumerate(W)
            z[j]=y[j]+periods[h]*point[h]
        end
        terms[i]=_posterior_gaussian_logpdf!(scratch,z,c,normalizer,L)
    end
    return LogExpFunctions.logsumexp(terms)
end

# The explicit initial state makes LogExpFunctions' array reduction sequential.
# Stream that same fold when a rectangle is too large to retain in scratch.
function _posterior_lattice_stream!(z,scratch,c,normalizer,L,y,W,periods,points)
    state=(-Inf,0.)
    op=LogExpFunctions._logsumexp_onepass_op
    for point in points
        for (h,j) in enumerate(W)
            z[j]=y[j]+periods[h]*point[h]
        end
        state=op(state,_posterior_gaussian_logpdf!(scratch,z,c,normalizer,L))
    end
    return state[1]+log1p(state[2])
end

function _posterior_lattice_tail_bound(logpeak,y,W,mu,periods,sigma,ranges)
    total=Float64[]; tail=Float64[]
    for (h,j) in enumerate(W)
        T=periods[h]; r=ranges[h]
        inside=LogExpFunctions.logsumexp(-0.5*((y[j]+T*n-mu[j])/sigma)^2 for n in r)
        gaps=((mu[j]-y[j]-T*(first(r)-1))/sigma,
              (y[j]+T*(last(r)+1)-mu[j])/sigma)
        outside=LogExpFunctions.logsumexp(LogExpFunctions.logaddexp(-0.5*g^2,
            log(sigma/T)+0.5log(2π)+logccdf(Normal(),g)) for g in gaps)
        push!(tail,outside)
        push!(total,LogExpFunctions.logaddexp(inside,outside))
    end
    return logpeak+LogExpFunctions.logsumexp(tail[h]+sum(total)-total[h] for h in eachindex(W))
end

function _posterior_lattice_streaming_logpdf(c,y,W,mu,periods,sigma,normalizer)
    F=cholesky(c.Σ)
    L=F.uplo==='L' ? LowerTriangular(F.factors) : LowerTriangular(F.factors')
    z=copy(y); scratch=similar(y)
    peak=copy(y); peak[W].=mu[W]
    logpeak=_posterior_gaussian_logpdf!(scratch,peak,c,normalizer,L)
    radius=10.
    while true
        ranges=_posterior_lattice_ranges(y,W,mu,periods,sigma,radius)
        value=_posterior_lattice_stream!(z,scratch,c,normalizer,L,y,W,periods,
            Iterators.product(ranges...))
        bound=_posterior_lattice_tail_bound(logpeak,y,W,mu,periods,sigma,ranges)
        bound<=value+log(eps(Float64)/8) && return value
        radius*=2
        isfinite(radius) || error("wrapped Gaussian image sum did not converge")
    end
end

# LogExpFunctions uses a sequential fold with an explicit (-Inf, 0) initial
# state. Bound the unscored prefixes/gaps in that same floating-point fold.
# Return a value only when both endpoints round to the very same density.
function _posterior_lattice_fold(indices,scores,count,cut)
    isempty(indices) && return nothing
    count<2^48 || return nothing
    op=LogExpFunctions._logsumexp_onepass_op
    m=first(scores)
    prefix=first(indices)-1
    low=0.
    high=prefix==0 ? 0. : nextfloat(prefix*exp(cut-m))
    previous=first(indices)
    for k in 2:length(indices)
        gap=indices[k]-previous-1
        if gap>0
            term=exp(cut-m)
            if term>0
                # A conservative bound for repeated rounded positive additions.
                gamma=(gap+2)*eps(Float64)
                high=nextfloat(nextfloat((high+gap*term)/(1-gamma)))
            end
        end
        slo=op((m,low),scores[k]); shi=op((m,high),scores[k])
        m=slo[1]; low=slo[2]; high=shi[2]
        previous=indices[k]
    end
    # The global maximum is retained, so trailing unscored terms underflow.
    exp(cut-m)==0 || return nothing
    lower=m+log1p(low); upper=m+log1p(high)
    return isequal(lower,upper) ? lower : nothing
end

_posterior_sparse_lattice_logpdf(c,y,W,mu,periods,sigma,g,normalizer)=
    _posterior_sparse_lattice_logpdf(c,y,W,mu,periods,sigma,g,normalizer,Val(length(W)))

function _posterior_sparse_lattice_logpdf(c,y,W,mu,periods,sigma,g,normalizer,::Val{NW}) where {NW}
    # PDMat returns the stored factor here; no Cholesky is recomputed.
    F=cholesky(c.Σ)
    L=F.uplo==='L' ? LowerTriangular(F.factors) : LowerTriangular(F.factors')
    z=copy(y); scratch=similar(y); white=zeros(length(W)); ns=zeros(Int,length(W))
    peak=copy(y); peak[W].=mu[W]
    logpeak=_posterior_gaussian_logpdf!(scratch,peak,c,normalizer,L)
    # Most proposals need only the first, small rectangle. Avoid an ellipsoid
    # search in this case, while keeping its terms and reduction bitwise equal.
    ranges=_posterior_lattice_ranges(y,W,mu,periods,sigma,10.)
    count=_posterior_lattice_count(ranges,4096)
    initial=nothing
    if count!==nothing
        terms=Vector{Float64}(undef,count)
        value=_posterior_lattice_rectangle!(terms,z,scratch,c,normalizer,L,y,W,periods,
            Iterators.product(ranges...))
        initial=value
        bound=_posterior_lattice_tail_bound(logpeak,y,W,mu,periods,sigma,ranges)
        bound<=value+log(eps(Float64)/8) && return value
    end
    # A nearby image supplies a lower bound on the lattice maximum.
    for d in eachindex(white)
        center=_posterior_lattice_center(g,mu,white,d)
        j=g.slots[d]; T=g.periods[d]
        n=round(Int,(center-y[j])/T)
        z[j]=y[j]+T*n
        white[d]=(z[j]-center)/g.L[d,d]
    end
    best=_posterior_gaussian_logpdf!(scratch,z,c,normalizer,L)
    loss=logpeak-best
    # Leave a wide rounding margin between the ellipsoid search and the
    # underflow cutoff. Fall back for inputs outside ordinary Float64 accuracy.
    isfinite(loss) && 0<=loss<1e12 ||
        return _posterior_lattice_streaming_logpdf(c,y,W,mu,periods,sigma,normalizer)
    budget=2*(loss+2048.)+max(1.,loss*1e-8)
    points=NTuple{NW,Int}[]; scores=Float64[]
    _posterior_lattice_collect!(points,scores,g,y,mu,white,ns,z,scratch,c,
        normalizer,L,1,budget) ||
        return _posterior_lattice_streaming_logpdf(c,y,W,mu,periods,sigma,normalizer)
    isempty(scores) && return _posterior_lattice_streaming_logpdf(c,y,W,mu,periods,sigma,normalizer)
    best=maximum(scores)
    cut=best-1024.
    # All images outside the search ellipsoid are below this conservative cut.
    # Retain the original radius progression and tail certification verbatim.
    radius=10.
    while true
        ranges=_posterior_lattice_ranges(y,W,mu,periods,sigma,radius)
        count=_posterior_lattice_count(ranges,2^48-1)
        if radius==10. && initial!==nothing
            value=initial
        elseif count===nothing
            value=_posterior_lattice_stream!(z,scratch,c,normalizer,L,y,W,periods,
                Iterators.product(ranges...))
        else
            indices=Int[]; retained=Float64[]
            for (point,score) in zip(points,scores)
                score>=cut || continue
                inside=true
                for h in eachindex(W)
                    if !(point[h] in ranges[h])
                        inside=false
                        break
                    end
                end
                inside || continue
                index=1; stride=1
                for h in eachindex(W)
                    index+=(point[h]-first(ranges[h]))*stride
                    stride*=length(ranges[h])
                end
                push!(indices,index); push!(retained,score)
            end
            order=sortperm(indices); indices=indices[order]; retained=retained[order]
            value=_posterior_lattice_fold(indices,retained,count,cut)
            if value===nothing
                # If rounding intervals do not coincide, evaluate the original
                # rectangle exactly rather than accepting a changed density bit.
                value=_posterior_lattice_stream!(z,scratch,c,normalizer,L,y,W,periods,
                    Iterators.product(ranges...))
            end
        end
        bound=_posterior_lattice_tail_bound(logpeak,y,W,mu,periods,sigma,ranges)
        bound<=value+log(eps(Float64)/8) && return value
        radius*=2
        isfinite(radius) || error("wrapped Gaussian image sum did not converge")
    end
end
