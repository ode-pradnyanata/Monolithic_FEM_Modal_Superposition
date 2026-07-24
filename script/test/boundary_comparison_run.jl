include("0_beam_params.jl")
include("5_test_full_solution.jl")
include("5_test_full_solution_somerfield.jl")


import .Beam_parameters: Beam_params, Modal_params
import .Hydroelastic_Beam: run_hydroelastic_beam 
import .Hydroelastic_Beam_som: run_hydroelastic_beam_som

using Plots
using Parameters
using DrWatson
using JLD2
using DataFrames
using CSV
using Roots
using Statistics

Karperaki_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Karperaki","Karperaki_w2_38.csv"); header=false))
Zhao_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Zhao","Zhao_fig5b_tp=0.038.csv"); header=false))
x_karperaki = Karperaki_5b_38[:,1]
η_karperaki = Karperaki_5b_38[:,2]
x_zhao = Zhao_5b_38[:,1]
η_zhao = Zhao_5b_38[:,2]

name = "Comparison_Boundary"
datafile = "data/$name/" 
isdir(datafile) || mkpath(datafile)
FIGSfile = "$datafile/Figs/Modal_Superposition/"
isdir(FIGSfile) || mkpath(FIGSfile)

warmup_beam = Beam_params(name="Comparison_Boundary" , Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, order=2, h=0.5)
t1_full_wu     = @elapsed warmup_full_int = run_hydroelastic_beam(warmup_beam) 
t1_full_wu_som = @elapsed warmup_full_int = run_hydroelastic_beam_som(warmup_beam)


case1_beam = Beam_params(name="Comparison_Boundary", Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, order=4, h=0.2)

# -------------------------------------------------------------------------------
# [A] FULL SOLUTION
# -------------------------------------------------------------------------------
t1_full_int     = @elapsed full_solution = run_hydroelastic_beam(case1_beam) 
t1_full_int_som = @elapsed full_solution_som = run_hydroelastic_beam_som(case1_beam) 

η_full_int  = full_solution[:η_abs]
xs_full_int = full_solution[:xs]

η_full_som  = full_solution_som[:η_abs]
xs_full_som = full_solution_som[:xs]

# norm_xs_full = xs_full .- minimum(xs_full)  # Normalize xs to start from 0

# Sum over chosen number of modes — change n_modes to truncate
for i = 1:1
    p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
    plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,4))
    plot!(xs_full_int, η_full_int , label="ηₕ - Integration ", line=(:red, 3))
    plot!(xs_full_som, η_full_som , label="ηₕ - Matrix ", line=(:grey, :dash, 3))
    xlabel!("x")
    ylabel!("|η|/κ₀")
    title!("Surface elevation - FEM full solution")
    ylims!(0,1.5)
    display(p)
end
