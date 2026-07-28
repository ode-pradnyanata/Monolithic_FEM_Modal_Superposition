#= 
CASE 4: Beam_model_3: Beam with Joint @ 0.65L - hinged
        Medium frequency - Zhao(2015) and Khabakpasehav(2002)
        T = 1.429 → ω_opt = ~ rad/s, 
        H = 1.10 m, hₚ = 0.038 m, Lb = 10 m
        E = 103*1e6 Pa, ρ₀ = 220, kr2 = 0 Nm  /m
        cλ = 2, h = 0.1 because of the joint loc. 
        Mindlin Beam model (Zhao used mindlin)
=#
# ---------------------------------------------------------------
case_name = "Case_4"
structure_model = "Beam_model_3"  

include("..\\src\\0_parameters.jl")
include("..\\src\\" * structure_model * "/1_modal_analysis.jl") 
include("..\\src\\" * structure_model * "/2a_modal_matrices_construction.jl")
include("..\\src\\" * structure_model * "/2b_modal_superposition_matrix.jl")
include("..\\src\\" * structure_model * "/3_modal_superposition_integration.jl")
include("..\\src\\" * structure_model * "/4_Hydroelastic_FEM.jl")

# .module name: imported functions
import .Beam_parameters: Beam_params, Modal_params
import .Modal_Analysis: run_modal_analysis
import .Modal_Matrices: run_physical_matrices, run_modal_matrices
import .Modal_Superposition_Matrix: run_modal_superposition_matrix 
import .Modal_Superposition_Integration: run_modal_superposition_integration
import .Hydroelastic_Beam: run_hydroelastic_beam 

using Plots
using DrWatson
using DataFrames
using CSV

# ======================================================================================================
# INPUT PARAMETERS
T_wave = 1.429; ω_wave = 2π/T_wave
H0 = 1.1; kr_j = 0

κ₀ = 0.01
warmup_beam = Beam_params(name=case_name, Lb=10, ω_opt=ω_wave, H=H0, hₚ=0.038, order=2, h=0.5, kr2=kr_j)
warmup_modal = Modal_params(αRelax=0.8, nωₙ=15)
case_beam = Beam_params(name=case_name, Lb=10, ω_opt=ω_wave, H=H0, hₚ=0.038, order=4, h=0.1, kr2=kr_j, cλ=2)      # Mindlin beam
case_modal = Modal_params(αRelax=0.8, nωₙ=15)

Zhao_2015 = DataFrame(CSV.File(datadir("Ref_data/Zhao (2015)","Zhao C_2015_fig8.csv"); header=false))
Khabakhpasheva_2002 = DataFrame(CSV.File(datadir("Ref_data/Khabakhpasheva (2002)","Khabakhpasheva_2002_fig7.csv"); header=false))
x_zhao = Zhao_2015[:,1]
η_zhao = Zhao_2015[:,2]
x_khabakhpasheva = Khabakhpasheva_2002[:,1]
η_khabakhpasheva = Khabakhpasheva_2002[:,2]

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
ω_range_wu = warmup_beam.ω_opt
t3_modal_analysis_wu = @elapsed warmup_modal_analysis = run_modal_analysis(warmup_beam, warmup_modal, case)
t4_modal_matrices_wu = @elapsed begin
    warmup_phys_matrices = run_physical_matrices(warmup_beam, case) 
    warmup_modal_matrices = run_modal_matrices(warmup_beam, case, ω_range_wu) end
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
#     p = plot(x_zhao, η_zhao, label="Zhao (2015)", line=(:blue, :dash, 2))
#     plot!(x_khabakhpasheva, η_khabakhpasheva, label="Khabakhpasheva (2002)", line=(:false), marker=(:green,:circle,4))
#     plot!(xs_full_int, η_full_int , label="ηₕ - full solution", line=(:red, 3))
#     xlabel!("x")
#     ylabel!("|η|/κ₀")
#     title!("Surface elevation - FEM full solution")
#     ylims!(0,1.5)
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
 
Dry_solution = case_modal_analysis["dfDry"] 
Wet_solution = case_modal_analysis["dfWet"] 
ωn_Dry = Dry_solution[:,1]; ωn_Wet = Wet_solution[:,1] 

# -------------------------------------------------------------------------------
# [2] MODAL SUPERPOSITION - MATRIX APPROACH
# -------------------------------------------------------------------------------
#
#= 
    For saving the computational time in this stage, the extracted wave frequency 
    is only taken around the evaluated cases. Modal matrices for wider range of 
    frequency with higher resolution can be run later on
    Average added mass and force calculation per wave frequency ~ 51 sec
=#
# ω_range = 0.5:0.1:9.0
ω_range1 = (ceil(ω_range_wu)-1):0.1:(ceil(ω_range_wu)+1)
ω_range2 = ω_range_wu
ω_range = sort(unique(vcat(collect(ω_range1), ω_range2))) 
phy_matrices = run_physical_matrices(case_beam, "~")

begin
case = "DRY"
t4_modal_matrices_dry = @elapsed begin
    for ω_eval in ω_range
        modal_matrices_dry = run_modal_matrices(case_beam, case, ω_eval) end
    end
t4_superposition_mat_dry = @elapsed superposition_mat_dry = run_modal_superposition_matrix(case_beam, case_modal, case)
end

begin
case = "WET"
t5_modal_matrices_wet = @elapsed begin
    for ω_eval in ω_range 
        modal_matrices_wet = run_modal_matrices(case_beam, case, ω_eval) end 
    end
t5_superposition_mat_wet = @elapsed superposition_mat_wet = run_modal_superposition_matrix(case_beam, case_modal, case)
end

xs_mat_dry = superposition_mat_dry["xs"][1,:][1]
η_modes_mat_dry = superposition_mat_dry["η_mode"]
p_sol_mat_dry = superposition_mat_dry["p"]

xs_mat_wet = superposition_mat_wet["xs"][1,:][1]
η_modes_mat_wet = superposition_mat_wet["η_mode"]
p_sol_mat_wet = superposition_mat_wet["p"]

for i = 1:nωₙ
    n_modes = i
    η_sum_dry = sum(η_modes_mat_dry[1:n_modes])
    η_sum_wet = sum(η_modes_mat_wet[1:n_modes])
    p = plot(x_zhao, η_zhao, label="Zhao (2015)", line=(:blue, :dash, 2))
    plot!(x_khabakhpasheva, η_khabakhpasheva, label="Khabakhpasheva (2002)", line=(:false), marker=(:green,:circle,4))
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
t6_superposition_int_dry = @elapsed begin
    case = "DRY"
    case_superposition_int_dry = run_modal_superposition_integration(case_beam, case_modal,case)
end
t7_superposition_int_wet = @elapsed begin
    case = "WET"
    case_superposition_int_wet = run_modal_superposition_integration(case_beam, case_modal,case)
end

xs_int_dry = case_superposition_int_dry["xs"][1,:][1]
η_modes_int_dry = case_superposition_int_dry["η_mode"]
p_sol_int_dry = case_superposition_int_dry["p"]

xs_int_wet = case_superposition_int_wet["xs"][1,:][1]
η_modes_int_wet = case_superposition_int_wet["η_mode"]
p_sol_int_wet = case_superposition_int_wet["p"]

for i = 1:nωₙ
    n_modes = i
    η_sum_dry = sum(η_modes_int_dry[1:n_modes])
    η_sum_wet = sum(η_modes_int_wet[1:n_modes])
    p = plot(x_zhao, η_zhao, label="Zhao (2015)", line=(:blue, :dash, 2))
    plot!(x_khabakhpasheva, η_khabakhpasheva, label="Khabakhpasheva (2002)", line=(:false), marker=(:green,:circle,4))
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
  p1 = plot(nModes, RMSE_dry_mat, label="Error dry solution - matrix method", marker=(5),line=(3))
    plot!(nModes, RMSE_dry_int, label="Error dry solution - integration method", marker=(:utriangle,4),line=(2,:dash))
    plot!(nModes, RMSE_wet_mat, label="Error wet solution - matrix method", marker=(5),line=(3))
    plot!(nModes, RMSE_wet_int, label="Error wet solution - integration method", marker=(:utriangle, 4),line=(2,:dash))

    yticks!(10.0 .^ (-7:2))
    ylabel!("RMSE")
    xticks!(nModes)
    yaxis!(:log10)
    xlabel!("N-th Mode Superposition")
    xlims!(1,nωₙ)
    ylims!(1e-4, 1e0)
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


