
using Random, MLUtils, YAXArrays, Zarr, HDF5

function read_data_global_unnormalized(;sub_dataset::String = "WoSIS")
    local filepath, esalcpath

    if "STEADY_STATE_DATA_PATH" in keys(ENV)
        prefix = ENV["STEADY_STATE_DATA_PATH"]
        filepath = prefix * "world_grid_envinfo_present.mat"
        esalcpath = prefix * "ESACCI_landcover_fraction.percent.360.180.2015.nc"
    else
        filepath = "/Net/Groups/BGI/scratch/HYCO/data_Feng_Tao/world_grid_envinfo_present.mat"
        esalcpath = "/Net/Groups/BGI/data/DataStructureMDI/DATA/grid/Global/1d00_annual/ESACCI/LC_v2_0_7/Data/ESACCI_landcover_fraction.percent.360.180.2015.nc"
        bnpppath = "/Net/Groups/BGI/scratch/HYCO/bnpp.zarr"
    end

    # Read covariate information from MAT file
    covariates = matread(filepath)["EnvInfo"]

    covnames = get_global_names()

    # Preprocess inputs
    all_data = DataFrame(covariates, covnames)
    transform!(all_data, names(all_data) .=> ByRow(x -> isnan(x) ? missing : x), renamecols = false)

    select!(all_data, Not([:Koppen_Climate_2018,
	:cesm2_npp, :cesm2_npp_std,
	:cesm2_gpp, :cesm2_gpp_std,
	:cesm2_vegc,
        :nbedrock]))
    select!(all_data, Not([:Date, :Rmean, :Rmax, :Rmin, :ET, :IGBP, :Soil_Type, :Veg_Cover, :Drought, :Depth_Bedrock_R, :NPPmin, :NPPmax, :ESA_Land_Cover]))
    dropmissing!(all_data)
    mapcols!(x -> Float32.(x), all_data)
    filter!(row -> row.NPPmean != 0, all_data)

    esadata = Raster(esalcpath)

    for i = 1:37
        vec = zeros(Float32, size(all_data, 1))
        for (ind,row) in enumerate(eachrow(all_data))
           lon = row.Lon
           lat = row.Lat
           val = esadata[X=Near(lon), Y=Near(lat), classes = At(i)]
           vec[ind] = ismissing(val) ? 0.0f0 : val
        end
        all_data[!, "ESALC_$i"] = vec         
    end

    # Add bnpp
    # Depth interp
    @info "Adding BNPP"
    bnppdata = YAXArrays.open_dataset(bnpppath)
    bnppcube = Cube(bnppdata)
    bnpprow_temp = zeros(Union{Float32, Missing}, 5)
    bnpprow1 = zeros(Union{Float32, Missing}, size(all_data, 1))
    bnpprow2 = zeros(Union{Float32, Missing}, size(all_data, 1))
    bnpprow3 = zeros(Union{Float32, Missing}, size(all_data, 1))
    bnpprow4 = zeros(Union{Float32, Missing}, size(all_data, 1))
    bnpprow5 = zeros(Union{Float32, Missing}, size(all_data, 1))
    for (ind,row) in enumerate(eachrow(all_data))
        lon = row.Lon
        lat = row.Lat
        bnpprow_temp .= bnppcube[X=Near(lon), Y=Near(lat)].data.v[1:5]
        for i = 1:5
            bnpprow1[ind] = bnpprow_temp[i]
        end
    end
    all_data[!, :bnpp1] = bnpprow1
    all_data[!, :bnpp2] = bnpprow2
    all_data[!, :bnpp3] = bnpprow3
    all_data[!, :bnpp4] = bnpprow4
    all_data[!, :bnpp5] = bnpprow5
    categorical_cols = add_categorical_columns!(all_data; sub_dataset)
    return all_data, categorical_cols
end