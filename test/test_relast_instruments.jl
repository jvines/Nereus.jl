using Nereus, Test, JSON3, MCMCChains

@testset "Relative astrometry instrument metadata" begin
    epochs = (t = [55_000.0, 55_090.0], ra_off = [10.0, 8.0], dec_off = [0.0, 6.0],
              ra_err = [1.0, 1.0], dec_err = [1.0, 1.0], corr = [0.1, -0.2])
    keys = ["cao/SPHERE", "GPI"]
    block = Dict{String, Any}("values" => Dict{String, Any}(
        string(k) => v for (k, v) in pairs(epochs)))
    named_block = deepcopy(block)
    named_block["values"]["instrument"] = keys
    data, _, _, as_names = Nereus._build_data(
        JSON3.read(JSON3.write(Dict("relastrom" => named_block))))
    rel = data.relastrom

    @testset "Config and API parsing" begin
        @test hasproperty(rel, :instrument)
        @test rel.instrument == keys
        @test Nereus._as_relast(block).instrument == ["", ""]
        @test Nereus._as_relast(named_block).instrument == keys
        rv = Dict("source" => "RV", "data" => Dict("X" =>
            (t = [2_455_000.5, 2_455_100.5], rv = [0.0, 0.0], rv_err = [1.0, 1.0])))
        ch = Dict("source" => "AS", "relast" =>
                  JSON3.read(JSON3.write(named_block)))
        priors = Dict("plx" => Dict("type" => "normal", "mu" => 25.0, "sigma" => 0.1),
                      "M_pri" => Dict("type" => "normal", "mu" => 1.0, "sigma" => 0.04))
        tgt = Nereus._target_from([rv, ch], 1; priors)
        @test tgt.data.relastrom.instrument == keys
        @test rel.t == epochs.t .+ 2_400_000.5

        jitter_block = deepcopy(named_block)
        jitter_block["instrument"] = "imager"
        _, _, _, jitter_names = Nereus._build_data(Dict("relastrom" => jitter_block))
        @test jitter_names == ["imager"]
        jitter_block["values"]["inst"] = [1, 2]
        @test Nereus._as_relast(jitter_block).inst == [1, 1]
        @test rel.inst == [1, 1]
        @test isempty(as_names)
    end

    @testset "CSV and legacy orvara input" begin
        mktempdir() do dir
            csv = joinpath(dir, "relastrom.csv")
            write(csv, "t,ra_off,dec_off,ra_err,dec_err,corr,planet_idx,inst,instrument\n" *
                       "55000,10,0,1,1,0.1,1,1,\"Keck,NIRC2\"\n" *
                       "55090,8,6,1,1,-0.2,2,2,007\n" *
                       "55180,-5,9,1,1,0,2,2,\n")
            d = Nereus._parse_relastrom_block(Dict("csv" => csv))
            @test d.instrument == ["Keck,NIRC2", "007", ""]
            @test d.planet_idx == [1, 2, 2]
            @test d.inst == [1, 1, 1]
            @test d.corr == [0.1, -0.2, 0.0]

            blocks = [Dict("csv" => csv, "instrument" => "imagerA"), named_block]
            merged, _, _, jitter_names = Nereus._build_data(Dict("relastrom" => blocks))
            @test merged.relastrom.instrument == ["Keck,NIRC2", "007", "", keys...]
            @test merged.relastrom.inst == [1, 1, 1, 2, 2]
            @test jitter_names == ["imagerA", "AS2"]

            write(csv, "t,ra_off,dec_off,ra_err,dec_err\n55000,10,0,1,1\n")
            @test Nereus._parse_relastrom_block(Dict("csv" => csv)).instrument == [""]
            legacy = joinpath(dir, "orvara.txt")
            write(legacy, "# Year Sep SepErr PA PAErr Corr Planet\n2012.48 2.594 0.014 298.6 0.1 0 0\n")
            d = Nereus._parse_relastrom_block(Dict("csv" => legacy))
            @test d.ra_off == load_orvara_relast(legacy).ra_off
            @test d.instrument == [""]
        end
    end

    @testset "Constructor, merge, and checkpoint fingerprint" begin
        @test_throws ArgumentError RelAstromData(; epochs..., instrument = ["SPHERE"])
        @test_throws ArgumentError RelAstromData(; epochs..., instrument = Any["SPHERE", 2])
        @test_throws ArgumentError RelAstromData(; epochs..., instrument = "SPHERE")
        unnamed = RelAstromData(; epochs..., inst = [1, 2])
        old_fields = (:t, :ra_off, :dec_off, :ra_err, :dec_err, :corr, :planet_idx, :inst)
        old_args = map(f -> getproperty(unnamed, f), old_fields)
        legacy = RelAstromData(old_args...)
        @test legacy.instrument == ["", ""]
        named = RelAstromData(; epochs..., inst = [1, 2], instrument = keys)
        merged = merge_relast(unnamed, named)
        @test merged.instrument == ["", "", keys...]
        @test merged.inst == [1, 2, 3, 4]
        @test Nereus.astrom_to_bjd(merged).instrument == merged.instrument

        # Original fingerprint algorithm for this specific struct, before
        # the instrument field, so unnamed legacy checkpoints still match.
        seen = IdDict{Any, Nothing}()
        legacy_hash = foldl(old_fields; init = hash("RelAstromData", zero(UInt))) do h, f
            Nereus._content_hash(getproperty(unnamed, f), hash(f, h), seen)
        end
        @test Nereus.content_hash(unnamed) == legacy_hash
        @test Nereus.content_hash(named) != legacy_hash
        renamed = RelAstromData(; epochs..., inst = [1, 2], instrument = reverse(keys))
        @test Nereus.content_hash(named) != Nereus.content_hash(renamed)
    end

    @testset "Likelihood and saved outputs" begin
        unnamed = RelAstromData(; epochs..., inst = [1, 2])
        named = RelAstromData(; epochs..., inst = [1, 2], instrument = keys)
        obs(relast) = Data(t_rv = [2_455_000.5, 2_455_100.5], rv = [0.0, 0.0],
                           rv_err = [1.0, 1.0], relastrom = relast)
        dp = obs(unnamed)
        dn = obs(named)
        params = Params(parametrization = ParametrizationConfig(time = :Mo),
                        max_kplanet = 1, planet_modes = [RVAS], data = dp,
                        instruments = InstrumentConfig(rv = ["X"], as = ["A", "B"]),
                        stability = :none, M_s = 1.0)
        th = Theta(params)
        for (k, v) in ("n_p" => 1, "P_k1" => 365.25, "K_k1" => 50.0,
                       "sesinw_k1" => 0.0, "secosw_k1" => 0.0, "Mo_k1" => 0.3,
                       "inc_k1" => deg2rad(60), "Omega_k1" => 0.5, "plx" => 25.0,
                       "sigma_as_A" => 0.3, "sigma_as_B" => 0.8)
            set_param!(th, k, v)
        end
        ll = relastrom_log_likelihood(th, dp)
        @test isfinite(ll)
        @test reinterpret(UInt64, relastrom_log_likelihood(th, dn)) ==
              reinterpret(UInt64, ll)
        @test Nereus.run_fingerprint(params, dn).data != Nereus.run_fingerprint(params, dp).data

        prov = Nereus._provenance(dn, params)
        @test prov["relastrom"]["n_per_instrument"] == Dict(keys[1] => 1, keys[2] => 1)
        @test !haskey(Nereus._provenance(dp, params), "relastrom")

        mktempdir() do dir
            path = joinpath(dir, "chains.nc")
            syms = Symbol.(params.layout.unfrozen_names)
            chains = Chains(zeros(2, length(syms), 1), syms)
            save_chains(path, chains, params; data = dn)
            _, meta = load_chains(path)
            @test meta["relastrom_instrument"] == keys
            save_chains(path, chains, params; data = dp)
            _, meta = load_chains(path)
            @test !haskey(meta, "relastrom_instrument")
        end
    end
end

@testset "Instrument column in orvara files" begin
    mktemp() do path, io
        print(io, "# Date Sep Err_sep PA Err_PA Corr_Sep_PA PlanetID instrument\n",
              "2012.48 2.594 0.014 298.6 0.1 0 0 NACO\n",
              "2013.48 2.594 0.014 298.6 0.1 0 0\n",
              "2014.48 2.594 0.014 298.6 0.1 0 0 # unnamed\n")
        flush(io)
        @test load_orvara_relast(path).instrument == ["NACO", "", ""]
        @test Nereus._parse_relastrom_block(Dict("csv" => path)).instrument == ["NACO", "", ""]
    end
end
