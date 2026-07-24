#=
CASE 6: Beam_model_1: Beam with no Joint
        Low frequency - Agarwal (2024) and Trivedi (2023)
        ω_opt = 2.400 rad/s, 
        H = 10 m, hₚ = 0.001 m, Lb = 10 m
        cλ =  (for lower frequency)
        Membrane model
=#
# ---------------------------------------------------------------
case_name = "Case_5"
structure_model = "Beam_model_1_membrane_sw"  
# sw = seawater

include("..\\src\\0_parameters.jl")
include("..\\src\\" * structure_model * "/1_modal_analysis.jl")
include("..\\src\\" * structure_model * "/2a_modal_matrices_construction.jl")
include("..\\src\\" * structure_model * "/2b_modal_superposition_matrix.jl")
include("..\\src\\" * structure_model * "/3_modal_superposition_integration.jl")
include("..\\src\\" * structure_model * "/4_Hydroelastic_FEM.jl")

# .module name: imported functions
import .Beam_parameters: Beam_params, Modal_params
import .Modal_Analysis: run_modal_analysis
import .Modal_Matrices: run_modal_matrices
import .Modal_Superposition_Matrix: run_modal_superposition_matrix
import .Modal_Superposition_Integration: run_modal_superposition_integration
import .Hydroelastic_Beam: run_hydroelastic_beam 

using Plots
using DrWatson
using DataFrames
using CSV

# using Parameters
# using JLD2
# using Roots
# using Statistics

# ======================================================================================================
# INPUT PARAMETERS
κ₀ = 0.01
H_depth = 10; hp = 0.001
warmup_beam = Beam_params(name=case_name, Lb=20, ω_opt=2.400, H=H_depth, hₚ=hp, ny = 5, h=1, order=2,   
                            T₀=(0.1*1025*9.81*H_depth^2), ρ₀=(0.9*1025/hp), E=1e-32, J=1e-32, ε=1e32)
warmup_modal = Modal_params(αRelax=0.8, nωₙ=15)
case_beam = Beam_params(name=case_name, Lb=20, ω_opt=2.400, H=H_depth, hₚ=hp, ny = 10, h=0.4, order=4,   
                            T₀=(0.1*1025*9.81*H_depth^2), ρ₀=(0.9*1025/hp), E=1e-32, J=1e-32, ε=1e32)
case_modal = Modal_params(αRelax=0.8, nωₙ=15)

Agarwal_24 = DataFrame(CSV.File(datadir("Ref_data/$case_name","Agarwal_2024.csv"); header=false))
x_Agarwal = Agarwal_24[:,1]
η_Agarwal = Agarwal_24[:,2]

Trivedi_23 = DataFrame(CSV.File(datadir("Ref_data/$case_name","Trivedi_2023.csv"); header=false))
x_Trivedi = Trivedi_23[:,1]
η_Trivedi = Trivedi_23[:,2]

datafile = "data/$case_name/" 
isdir(datafile) || mkpath(datafile)
FIGSfile = "$datafile/Figs/Modal_Superposition/"
isdir(FIGSfile) || mkpath(FIGSfile)


# #
# -------------------------------------------------------------------------------
# WARM-UP CASE
# -------------------------------------------------------------------------------
# WARMUP for full solution
t1_full_int_wu = @elapsed warmup_full_int = run_hydroelastic_beam(warmup_beam) 

# The warmup case does not affect a lot to the actual modal analysis since it will calculate the nonlinear case 
# separatedly. It is needed for the warm up of the modal superposition 
# "MODAL" or "WARMUP
case = "WARMUP"
t3_modal_analysis_wu = @elapsed warmup_modal_analysis = run_modal_analysis(warmup_beam, warmup_modal, case)
t4_modal_matrices_wu = @elapsed warmup_modal_matrices = run_modal_matrices(warmup_beam, warmup_modal, case) 
t5_superposition_mat_wu = @elapsed warmup_superposition_mat = run_modal_superposition_matrix(warmup_beam, warmup_modal, case) 
t6_superposition_int_wu = @elapsed warmup_superposition_int = run_modal_superposition_integration(warmup_beam, warmup_modal, case)

# -------------------------------------------------------------------------------
# RUNNING CASE
# -------------------------------------------------------------------------------
nωₙ = case_modal.nωₙ
nModes = 1:1:nωₙ

# -------------------------------------------------------------------------------
# [A] FULL SOLUTION
# -------------------------------------------------------------------------------
t1_full_int = @elapsed full_solution = run_hydroelastic_beam(case_beam) 

η_full_int  = full_solution[:η_abs]
xs_full_int = full_solution[:xs]

# Check the full solution accuracy to the existing literature 
# for i = 1:1
#     p = plot(x_Agarwal, η_Agarwal, label="Agarwal (2024)", line=(:blue, :dash, 2))
#     # plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,4))
#     plot!(xs_full_int, η_full_int , label="ηₕ - full solution", line=(:red, 3))
#     xlabel!("x")
#     ylabel!("|η|/κ₀")
#     title!("Surface elevation - FEM full solution")
#     ylims!(0,1.5)
#     display(p)
# end
# η_full_int_re  = full_solution[:η_real]
# for i = 1:1
#     p = plot(x_Trivedi, η_Trivedi, label="Trivedi (2024)", line=(:blue, :dash, 2))
#     # plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,4))
#     plot!(xs_full_int, η_full_int_re , label="ηₕ - full solution", line=(:red, 3))
#     xlabel!("x")
#     ylabel!("|η|/κ₀")
#     title!("Surface elevation - FEM full solution")
#     # ylims!(0,1.5)
#     display(p)
# end

# -------------------------------------------------------------------------------
# [B] MODAL SUPERPOSITION METHOD
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------
# [1] MODAL ANALYSIS
# -------------------------------------------------------------------------------
#
case = "MODAL"
t3_modal_analysis = @elapsed case_modal_analysis = run_modal_analysis(case_beam, case_modal, case)

Dry_solution = case_modal_analysis[:dfDry]
Wet_solution = case_modal_analysis[:dfWet]
ωn_Dry = Dry_solution[:,1]; ωn_Wet = Wet_solution[:,1]

# -------------------------------------------------------------------------------
# [2] MODAL SUPERPOSITION - MATRIX APPROACH
# -------------------------------------------------------------------------------
#
# 84.4sec vs 9.0 and 9.4 sec
case = "DRY"
t4_modal_matrices_dry = @elapsed modal_matrices_dry = run_modal_matrices(case_beam, case_modal, case)
t4_superposition_mat_dry = @elapsed superposition_mat_dry = run_modal_superposition_matrix(case_beam, case_modal, case)

case = "WET"
t5_modal_matrices_wet = @elapsed modal_matrices_wet = run_modal_matrices(case_beam, case_modal, case)
t5_superposition_mat_wet = @elapsed superposition_mat_wet = run_modal_superposition_matrix(case_beam, case_modal, case)

xs_mat_dry = superposition_mat_dry[:xs]
η_modes_mat_dry = superposition_mat_dry[:η_mode]
p_sol_mat_dry = superposition_mat_dry[:p]

xs_mat_wet = superposition_mat_wet[:xs]
η_modes_mat_wet = superposition_mat_wet[:η_mode]
p_sol_mat_wet = superposition_mat_wet[:p]

for i = 1:nωₙ
    n_modes = i
    η_sum_dry = sum(η_modes_mat_dry[1:n_modes])
    η_sum_wet = sum(η_modes_mat_wet[1:n_modes])
    p = plot(x_Agarwal, η_Agarwal, label="Agarwal (2024)", line=(:blue, :dash, 2))
    # plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
    plot!(xs_full_int, η_full_int , label="ηₕ - full solution", line=(:red, :dashdot, 3))
    plot!(xs_mat_dry, abs.(η_sum_dry)./κ₀, label="ηₕ from dry superposition", line=(:black, :solid, 4))
    plot!(xs_mat_wet, abs.(η_sum_wet)./κ₀, label="ηₕ from wet superposition", line=(:gray, :solid, 4))
    xlabel!("x")
    ylabel!("|η|/κ₀")
    title!("Surface elevation with $n_modes modes contribution
    Matrix method")
    ylims!(0,1.5)
    display(p)
    savefig(FIGSfile*"Superposition_MAT_$(lpad(n_modes, 3, '0')).png")
end

for i=1:1
  p2 = plot(nModes, abs.(p_sol_mat_wet), label="Wet solution", marker=(4))
  plot!(nModes, abs.(p_sol_mat_dry), label="Dry solution", marker=(4))
  xticks!(nModes)
  yticks!(0:0.5:5)
  xlabel!("Mode number")
  ylabel!("|pₙ|")
  title!("Modal Amplitudes Solution
  Matrix method")
  xlims!(1,nωₙ); ylims!(-0.1, 4.1)
  display(p2)
  savefig(FIGSfile*"ModalAmplitude_MAT.png")
end


# -------------------------------------------------------------------------------
# [3] MODAL SUPERPOSITION - INTEGRATION APPROACH
# -------------------------------------------------------------------------------
#
# Working only with the same number of mode between warmup and the dry/wet case. If not, it needs to re-assemble the operator
# 1246.7sec vs 9.4 and 8.5 sec
t6_superposition_int_dry = @elapsed begin
    case = "DRY"
    case_superposition_int_dry = run_modal_superposition_integration(case_beam, case_modal,case)
end
t7_superposition_int_wet = @elapsed begin
    case = "WET"
    case_superposition_int_wet = run_modal_superposition_integration(case_beam, case_modal,case)
end

xs_int_dry = case_superposition_int_dry[:xs]
η_modes_int_dry = case_superposition_int_dry[:η_mode]
p_sol_int_dry = case_superposition_int_dry[:p]

xs_int_wet = case_superposition_int_wet[:xs]
η_modes_int_wet = case_superposition_int_wet[:η_mode]
p_sol_int_wet = case_superposition_int_wet[:p]

for i = 1:nωₙ
    n_modes = i
    η_sum_dry = sum(η_modes_int_dry[1:n_modes])
    η_sum_wet = sum(η_modes_int_wet[1:n_modes])
    p = plot(x_Agarwal, η_Agarwal, label="Agarwal (2024)", line=(:blue, :dash, 2))
    # plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
    plot!(xs_full_int, η_full_int , label="ηₕ - full solution", line=(:red, :dashdot, 3))
    plot!(xs_int_dry.-xs_int_dry[1], abs.(η_sum_dry)./κ₀, label="ηₕ from dry superposition", line=(:black, :solid, 4))
    plot!(xs_int_wet.-xs_int_wet[1], abs.(η_sum_wet)./κ₀, label="ηₕ from wet superposition", line=(:gray, :solid, 4))
    xlabel!("x")
    ylabel!("|η|/κ₀")
    title!("Surface elevation with $n_modes modes contribution
    Integration method")
    ylims!(0,1.5)
    display(p)
    savefig(FIGSfile*"Superposition_INT_$(lpad(n_modes, 3, '0')).png")
end

for i=1:1
  p2 = plot(nModes, abs.(p_sol_int_wet), label="Wet solution", marker=(4))
  plot!(nModes, abs.(p_sol_int_dry), label="Dry solution", marker=(4))
  xticks!(nModes)
  yticks!(0:0.5:5.0)
  xlabel!("Mode number")
  ylabel!("|pₙ|")
  title!("Modal Amplitudes Solution
  Integration method")
  xlims!(1,nωₙ); ylims!(-0.1, 4.1)
  display(p2)
  savefig(FIGSfile*"ModalAmplitude_INT.png")
end

# -------------------------------------------------------------------------------
# [4] ERROR COMPARISON TO FULL ANALYSIS
# -------------------------------------------------------------------------------
#
nNodes = length(xs_full_int)
RMSE_dry_mat = zeros(nωₙ); RMSE_wet_mat = zeros(nωₙ)
RMSE_dry_int = zeros(nωₙ); RMSE_wet_int = zeros(nωₙ)
for i=1:nωₙ
    n_modes = i
    η_sum_dry_mat = sum(η_modes_mat_dry[1:n_modes])./κ₀
    η_sum_wet_mat = sum(η_modes_mat_wet[1:n_modes])./κ₀
    η_sum_dry_int = sum(η_modes_int_dry[1:n_modes])./κ₀
    η_sum_wet_int = sum(η_modes_int_wet[1:n_modes])./κ₀
    
    e_dry_mat = η_full_int .- abs.(η_sum_dry_mat)
    e_wet_mat = η_full_int .- abs.(η_sum_wet_mat)
    e_dry_int = η_full_int .- abs.(η_sum_dry_int)
    e_wet_int = η_full_int .- abs.(η_sum_wet_int)

    RMSE_dry_mat[i] = sqrt(sum((e_dry_mat).^2)/nNodes)
    RMSE_wet_mat[i] = sqrt(sum((e_wet_mat).^2)/nNodes)
    RMSE_dry_int[i] = sqrt(sum((e_dry_int).^2)/nNodes)
    RMSE_wet_int[i] = sqrt(sum((e_wet_int).^2)/nNodes)
end

for i=1:1
  p1 = plot(nModes, RMSE_dry_mat, label="Error dry solution - matrix method", marker=(5),line=(3), legend=:bottomleft)
    plot!(nModes, RMSE_dry_int, label="Error dry solution - integration method", marker=(:utriangle,4),line=(2,:dash))
    plot!(nModes, RMSE_wet_mat, label="Error wet solution - matrix method", marker=(5),line=(3))
    plot!(nModes, RMSE_wet_int, label="Error wet solution - integration method", marker=(:utriangle, 4),line=(2,:dash))

    yticks!(10.0 .^ (-7:2))
    ylabel!("RMSE")
    xticks!(nModes)
    yaxis!(:log10)
    xlabel!("N-th Mode Superposition")
    xlims!(1,nωₙ)
    ylims!(1e-5, 1e0)
    display(p1)
    savefig(FIGSfile*"RMS_Error_Rate.png")
end


Analysis_list =[
    "Full solution - Integration ",                 # 1
    "Modal analysis ",                              # 3
    "Modal matrices construction ",                 # 4
    "Modal superposition - Matrix approach ",       # 5
    "Modal superposition - Integration approach "   # 6
    ]
Warmup_time = [t1_full_int_wu, t3_modal_analysis_wu, t4_modal_matrices_wu, t5_superposition_mat_wu, t6_superposition_int_wu]
Dry_time = ["~", "~", t4_modal_matrices_dry, t4_superposition_mat_dry, t6_superposition_int_dry]
Wet_time = ["~", t3_modal_analysis, t5_modal_matrices_wet, t5_superposition_mat_wet, t7_superposition_int_wet]
Full_time = [t1_full_int, "~", "~", "~", "~"]
time_data = DataFrame(
    :Analysis_list => Analysis_list,
    :Warmup => Warmup_time,
    :Dry => Dry_time,
    :Wet => Wet_time,
    :Full => Full_time
)

DataFrame(ωn_Dry=ωn_Dry, ωn_Wet=ωn_Wet)


#   println("[MSG] Extracting Modal Solution...")
#   path_modes = datadir(name)
#   if case == "WARMUP"
#     file_modes = "$name"*"_modesdata_"*"$case"*".jld2"
#   else 
#     file_modes = "$name"*"_modesdata.jld2"
#   end
#   isfile(joinpath(path_modes, file_modes)) || error("File is not available, run modal analysis first!")    
#   obj = load("data//Case_5/Case_5_modesdata.jld2")  
#   df1 = DataFrame(obj)

#   # Extracting modal analysis result
#   result_dry = df1.dfDry
#   result_wet = df1.dfWet