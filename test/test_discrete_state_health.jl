using Test, Nereus, Random, MCMCChains

function _discrete_fixture(start, winner; cold=0, hot=3, swaps=20, left=true, key="noise_switch")
    Dict(key => Dict{String,Any}("cold_proposed"=>4000,"cold_accepted"=>cold,
        "proposed_per_rung"=>[4000,4000],"accepted_per_rung"=>[cold,hot],
        "start_states"=>[fill(start,4),fill(start,4)],"final_states"=>fill(winner,4),
        "occupancy"=>Dict(winner=>1.0),"n_samples"=>4000,
        "left_start"=>left,"swap_arrivals"=>Dict(winner=>swaps)))
end

@testset "legacy summary evidence is conservative" begin
    summary=Dict{String,Any}("n_draws_kept"=>4000,
        "diagnostics"=>Dict("k_transitions"=>Dict("noise_switch"=>Dict("cold_proposed"=>4000,"cold_accepted"=>0)),
            "noise_swaps"=>Dict("state_proposed"=>[4000,4000],"state_accepted"=>[0,0],
                "stale_proposed"=>[4000,4000],"stale_accepted"=>[0,2]),"acceptance_swap"=>[.8]),
        "model_selection"=>Dict("noise_models"=>Dict("A"=>Dict("occupancy"=>1.0),"B"=>Dict("occupancy"=>0.0))))
    cfg=Dict("transdim"=>Dict("noise_init_state"=>"B","toggleable"=>["A","B"],"noise_exclusion_groups"=>[["A","B"]]))
    @test discrete_state_health(summary;config=cfg)["verdict"]=="decisive"
    @test isempty(discrete_state_health(summary;config=cfg)["states"]["noise_switch"]["final_states"])
    cfg["transdim"]["noise_init_state"]=Dict("1"=>"B")
    @test discrete_state_health(summary;config=cfg)["verdict"]=="decisive"
    cfg["transdim"]["noise_init_state"]="B"
    mktempdir() do dir
        mkpath(joinpath(dir,"out"))
        write(joinpath(dir,"out","summary.json"),Nereus.JSON3.write(summary))
        write(joinpath(dir,"config.json"),Nereus.JSON3.write(cfg))
        @test discrete_state_health(dir)["verdict"]=="decisive"
        @test discrete_state_health(joinpath(dir,"out"))["verdict"]=="decisive"
        @test discrete_state_health(joinpath(dir,"out","summary.json"))["verdict"]=="decisive"
    end
    cfg["transdim"]["noise_init_state"]="A"
    @test discrete_state_health(summary;config=cfg)["verdict"]=="unverified"
    cfg["transdim"]["noise_init_state"]="B"
    cfg["transdim"]["toggleable"]=["A","B","C","D"]
    cfg["transdim"]["noise_exclusion_groups"]=[["A","B"],["C","D"]]
    @test discrete_state_health(summary;config=cfg)["verdict"]=="unverified"
end

@testset "discrete state verdicts" begin
    for key in ("noise_switch","planet_switch")
        stuck=_discrete_fixture("A","A";hot=0,swaps=0,left=false,key)
        decisive=_discrete_fixture("B","A";key)
        unverified=_discrete_fixture("A","A";key)
        mixing=_discrete_fixture("A","A";cold=2,key)
        @test Nereus._check_discrete_transitions(decisive).status==:ok
        for (counts,verdict,status) in ((stuck,"stuck",:fail),(decisive,"decisive",:ok),
                                       (unverified,"unverified",:fail),(mixing,"mixing",:ok))
            report=Nereus._discrete_transition_report(counts)
            @test report["states"][key]["verdict"]==verdict
            @test Nereus._check_discrete_transitions(counts).status==status
        end
        @test occursin("noise_init_state", Nereus._check_discrete_transitions(unverified).message) || key=="planet_switch"
        # Hot acceptance cannot certify a run that demonstrably never departed.
        @test Nereus._check_discrete_transitions(_discrete_fixture("A","A";left=false,key)).status==:fail
    end
    # Swap connectivity alone does not prove a state reached the cold chain.
    d=_discrete_fixture("B","A";swaps=0)
    @test Nereus._check_discrete_transitions(d).status==:fail
end

function _seed_fixture(start,winner;hot=3)
    Dict{String,Any}("diagnostics"=>Dict("k_transitions"=>_discrete_fixture(start,winner;hot)),
        "n_draws_kept"=>4000)
end

@testset "cross-seed occupancy agreement" begin
    a=_seed_fixture("A","A"); b=_seed_fixture("B","A")
    agreement=cross_seed_agreement([a,b])
    @test agreement["pass"]
    @test agreement["runs"][1]["states"]["noise_switch"]["status"]=="ok"
    @test agreement["runs"][1]["states"]["noise_switch"]["verdict"]=="decisive"
    @test agreement["comparisons"][1]["difference"]==0
    @test !cross_seed_agreement([a,_seed_fixture("B","B")])["pass"]
    @test !cross_seed_agreement([a,deepcopy(a)])["pass"]
    @test !cross_seed_agreement([_seed_fixture("A","A";hot=0),b])["pass"]
    drifting=deepcopy(b)
    drifting["fit_health"]=Dict("checks"=>Dict("occupancy_stationarity"=>
        Dict("status"=>"fail","message"=>"walkers disagree")))
    @test !cross_seed_agreement([a,drifting])["pass"]
    @test cross_seed_agreement([a,drifting])["runs"][1]["states"]["noise_switch"]["verdict"]=="unverified"
    # A healthy variable need not have a different start merely to compare noise.
    for s in (a,b)
        merge!(s["diagnostics"]["k_transitions"],_discrete_fixture("2","2";cold=20,key="planet_switch"))
    end
    @test cross_seed_agreement([a,b])["pass"]
end

@testset "server-built noise_menu legacy summaries compare across seeds" begin
    # A server-built menu writes no transdim groups to config.json; its members
    # are one exclusive group (HD 18599 kxnX s1/s2 shape, both mixing).
    function menu_run(start; occ_ad=0.998)
        summary=Dict{String,Any}("n_draws_kept"=>4000,
            "diagnostics"=>Dict("k_transitions"=>Dict("noise_switch"=>Dict("cold_proposed"=>4000,"cold_accepted"=>30)),
                "noise_swaps"=>Dict("state_proposed"=>[4000,4000],"state_accepted"=>[30,60]),"acceptance_swap"=>[.8]),
            "model_selection"=>Dict("noise_models"=>Dict("AD"=>Dict("occupancy"=>occ_ad),
                "GP-Rot"=>Dict("occupancy"=>1-occ_ad),"ErrorScale"=>Dict("occupancy"=>0.0))))
        cfg=Dict{String,Any}("transdim"=>Dict{String,Any}(),"noise_menu"=>Dict{String,Any}("init_state"=>start))
        summary,cfg
    end
    runs=Any[]
    mktempdir() do dir
        for (i,start) in enumerate(("AD","GP-Rot"))
            s,c=menu_run(start)
            d=joinpath(dir,"s$i"); mkpath(joinpath(d,"out"))
            write(joinpath(d,"out","summary.json"),Nereus.JSON3.write(s))
            write(joinpath(d,"config.json"),Nereus.JSON3.write(c))
            push!(runs,d)
        end
        h=discrete_state_health(runs[1])["states"]["noise_switch"]
        @test h["start_states"]==[["AD"]]
        @test h["occupancy"]["AD"]≈0.998
        agreement=cross_seed_agreement(runs)
        @test agreement["pass"]
        @test !isempty(agreement["comparisons"]) && all(c->c["pass"],agreement["comparisons"])
        # include_nightly puts NightlyOffset in groups of its own: not one group.
        for d in runs
            c=Nereus.JSON3.read(read(joinpath(d,"config.json"),String),Dict{String,Any})
            c["noise_menu"]["include_nightly"]=true
            write(joinpath(d,"config.json"),Nereus.JSON3.write(c))
        end
        @test isempty(cross_seed_agreement(runs)["comparisons"])
    end
end

@testset "resumed run without recorded starts uses the configured init state" begin
    # Resuming a checkpoint that predates the start record leaves recorded
    # counts without start_states; config.json still fixes the start.
    function recorded(start; with_start=true)
        c=_discrete_fixture(start,"A";cold=20)["noise_switch"]
        with_start || delete!(c,"start_states")
        Dict{String,Any}("n_draws_kept"=>4000,
            "diagnostics"=>Dict("noise_swaps"=>Dict("discrete_counts"=>Dict("noise_switch"=>c))),
            "model_selection"=>Dict("noise_models"=>Dict("A"=>Dict("occupancy"=>1.0),"B"=>Dict("occupancy"=>0.0))))
    end
    mktempdir() do dir
        runs=String[]
        for (i,(start,keep)) in enumerate((("A",true),("B",false)))
            d=joinpath(dir,"s$i"); mkpath(joinpath(d,"out")); push!(runs,d)
            write(joinpath(d,"out","summary.json"),Nereus.JSON3.write(recorded(start;with_start=keep)))
            write(joinpath(d,"config.json"),Nereus.JSON3.write(Dict("transdim"=>Dict("noise_init_state"=>start,
                "toggleable"=>["A","B"],"noise_exclusion_groups"=>[["A","B"]]))))
        end
        @test discrete_state_health(runs[2])["states"]["noise_switch"]["initial_states"]==["B"]
        agreement=cross_seed_agreement(runs)
        @test agreement["pass"]
        @test !isempty(agreement["comparisons"])
        # Without a configured init state the start stays unknown: no comparison.
        write(joinpath(runs[2],"config.json"),Nereus.JSON3.write(Dict("transdim"=>Dict(
            "toggleable"=>["A","B"],"noise_exclusion_groups"=>[["A","B"]]))))
        @test isempty(cross_seed_agreement(runs)["comparisons"])
    end
end

@testset "discrete verdicts share the parameter convergence gate" begin
    rng=MersenneTwister(339)
    ch=Chains(reshape(randn(rng,4000),1000,1,4),[:x])
    for (counts,status) in ((_discrete_fixture("B","A"),:ok),
                            (_discrete_fixture("A","A"),:fail),
                            (_discrete_fixture("A","A";hot=0,left=false),:fail))
        h=assess_fit(ch;ess_min=10,move_counts=counts)
        @test only(c for c in h.checks if c.name==:convergence).status==status
        gate=Nereus._check_convergence(ch,[:x];ess_min=10,rhat_max=1.05,
                                      ensemble=true,move_counts=counts)
        @test gate.status==status
    end
end

@testset "recorded flat walkers supply cold occupancy and errors" begin
    counts=Dict{String,Any}(_discrete_fixture("B","A"))
    counts["planet_switch"]=Dict("cold_proposed"=>0,"cold_accepted"=>0)
    ch=Chains(hcat(repeat([1.,0.,0.,0.],1000),repeat([0.,1.,1.,1.],1000),ones(4000)),
        [:noise_active_1,:noise_active_2,:n_planets])
    ch=MCMCChains.setinfo(ch,(;n_walkers=4,discrete_counts=counts,discrete_noise_labels=["A","B"]))
    evidence=Nereus._discrete_chain_counts(nothing,ch)["noise_switch"]
    @test evidence["occupancy"]==Dict("A"=>.25,"B"=>.75)
    @test evidence["n_samples"]==1000
    @test evidence["occupancy_se"]["A"]>0
end
