#=
WHEN PLOTTING THE VTK, TRY TO COMPARE THE NUMBER OF FACETS Λb
BETWEEN SOLUTION WITH THE SAME NX BUT r = 2,3,4
check if the number are different or not
=#

include("0_beam_params.jl")
include("1c_test_modal_analysis.jl")
include("4c_test_matrices_construction.jl")
include("4c_test_modal_superposition_matrix.jl")
include("2_test_modal_superposition_integration.jl")  
# include("2_test_modal_superposition_dry_integration.jl")  
# include("3_test_modal_superposition_wet_integration.jl")  
# include("4_test_modal_superposition_matrix_noModal.jl")  

include("5_test_full_solution.jl")
include("6_test_full_solution_matrices.jl")

# .module name: imported functions
import .Beam_parameters: Beam_params, Modal_params
import .Modal_Analysis: run_modal_analysis
import .Modal_Matrices: run_modal_matrices
import .Modal_Superposition_Matrix: run_modal_superposition_matrix
import .Modal_Superposition_Integration: run_modal_superposition_integration
# import .Modal_Superposition_Dry: run_modal_superposition_dry
# import .Modal_Superposition_Wet: run_modal_superposition_wet
# import .Modal_Superposition_Matrix: run_modal_superposition_matrix
import .Hydroelastic_Beam: run_hydroelastic_beam 
import .Hydroelastic_Beam_Matrix: run_hydroelastic_beam_mat 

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

name = Beam_params().name
datafile = "data/$name/" 
isdir(datafile) || mkpath(datafile)
FIGSfile = "$datafile/Figs/Modal_Superposition/"
isdir(FIGSfile) || mkpath(FIGSfile)


# #
# -------------------------------------------------------------------------------
# WARM-UP CASE
# -------------------------------------------------------------------------------
warmup_beam = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, order=2, h=0.5)
warmup_modal = Modal_params(αRelax=0.8, nωₙ=10)

# WARMUP for full solution
t1_full_int_wu = @elapsed warmup_full_int = run_hydroelastic_beam(warmup_beam) 
t2_full_mat_wu = @elapsed warmup_full_mat = run_hydroelastic_beam_mat(warmup_beam) 

# FOR MODAL ANALYSIS, JUST DIVIDE BETWEEN NORMAL MODAL ANALYSIS AND WARMUP
# The warmup case does not affect a lot to the actual modal analysis since it will calculate the nonlinear case 
# separatedly. It is needed for the warm up of the modal superposition 
# "MODAL" or "WARMUP
case = "WARMUP"
t3_modal_analysis_wu = @elapsed warmup_modal_analysis = run_modal_analysis(warmup_beam, warmup_modal, case)
t4_modal_matrices_wu = @elapsed warmup_modal_matrices = run_modal_matrices(warmup_beam, warmup_modal, case) 
t5_superposition_mat_wu = @elapsed warmup_superposition_mat = run_modal_superposition_matrix(warmup_beam, warmup_modal, case) 
t6_superposition_int_wu = @elapsed warmup_superposition_int = run_modal_superposition_integration(warmup_beam, warmup_modal, case)


# #
# -------------------------------------------------------------------------------
# RUNNING CASE
# -------------------------------------------------------------------------------
case1_beam = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, order=4, h=0.2)
case1_modal = Modal_params(αRelax=0.8, nωₙ=10)
nωₙ = case1_modal.nωₙ
η₀ = 0.01
nModes = 1:1:nωₙ

# -------------------------------------------------------------------------------
# [A] FULL SOLUTION
# -------------------------------------------------------------------------------
t1_full_int = @elapsed full_solution = run_hydroelastic_beam(case1_beam) 
t2_full_mat = @elapsed full_solution_mat = run_hydroelastic_beam_mat(case1_beam) 

η_full_int  = full_solution[:η_abs]
xs_full_int = full_solution[:xs]

η_full_mat  = full_solution_mat[:η_abs]
xs_full_mat = full_solution_mat[:xs]

# norm_xs_full = xs_full .- minimum(xs_full)  # Normalize xs to start from 0

# Sum over chosen number of modes — change n_modes to truncate
for i = 1:1
    p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
    plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,4))
    plot!(xs_full_int, η_full_int , label="ηₕ - Integration ", line=(:red, 3))
    plot!(xs_full_mat, η_full_mat , label="ηₕ - Matrix ", line=(:grey, :dash, 3))
    xlabel!("x")
    ylabel!("|η|/κ₀")
    title!("Surface elevation - FEM full solution")
    ylims!(0,1.5)
    display(p)
end

# -------------------------------------------------------------------------------
# [B] MODAL SUPERPOSITION METHOD
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------
# [1] MODAL ANALYSIS
# -------------------------------------------------------------------------------
#
# WARMUP DOESN'T WORK!!!
# The non-linear modal analysis for finer mesh require longer time to compute. The difference is significant
# XX sec vs YY sec 
case = "MODAL"
t3_modal_analysis = @elapsed case1_modal_analysis = run_modal_analysis(case1_beam, case1_modal, case)

Dry_solution = case1_modal_analysis[:dfDry]
Wet_solution = case1_modal_analysis[:dfWet]
ωn_Dry = Dry_solution[:,1]; ωn_Wet = Wet_solution[:,1]
DataFrame(ωn_Dry=ωn_Dry, ωn_Wet=ωn_Wet)


#=
 Run the warm up first, since all function depends on the modal solution, the size of mode shapes
 must match. Therefore, when planning to run coarser cases, it must be done from the modal analysis
 then followed by the modal superposition
=#

# -------------------------------------------------------------------------------
# [2] MODAL SUPERPOSITION - MATRIX APPROACH
# -------------------------------------------------------------------------------
#
# 84.4sec vs 9.0 and 9.4 sec
case = "DRY"
t4_modal_matrices_dry = @elapsed modal_matrices_dry = run_modal_matrices(case1_beam, case1_modal, case)
t4_superposition_mat_dry = @elapsed superposition_mat_dry = run_modal_superposition_matrix(case1_beam, case1_modal, case)

case = "WET"
t5_modal_matrices_wet = @elapsed modal_matrices_wet = run_modal_matrices(case1_beam, case1_modal, case)
t5_superposition_mat_wet = @elapsed superposition_mat_wet = run_modal_superposition_matrix(case1_beam, case1_modal, case)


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
    p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
    plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
    plot!(xs_mat_wet, abs.(η_sum_wet)./η₀, label="ηₕ from wet superposition", line=(:red, :solid, 4))
    plot!(xs_mat_dry, abs.(η_sum_dry)./η₀, label="ηₕ from dry superposition", line=(:gray, :solid, 4))
    xlabel!("x")
    ylabel!("|η|/κ₀")
    title!("Surface elevation with $n_modes modes contribution
    Matrix method")
    ylims!(0,1.5)
    display(p)
    savefig(FIGSfile*"Superposition_MAT_$(lpad(n_modes, 3, '0')).png")
end

for i=1:1
  p2 = plot(nModes, abs.(p_sol_mat_wet), label="Wet solution", marker=(3))
  plot!(nModes, abs.(p_sol_mat_dry), label="Dry solution", marker=(3))
  xticks!(nModes)
  yticks!(0:0.02:0.10)
  xlabel!("Mode number")
  ylabel!("|pₙ|")
  title!("Modal Amplitudes Solution
  Matrix method")
  xlims!(1,nωₙ); ylims!(0, 0.1)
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
    case1_superposition_int_dry = run_modal_superposition_integration(case1_beam, case1_modal,case)
end
t7_superposition_int_wet = @elapsed begin
    case = "WET"
    case1_superposition_int_wet = run_modal_superposition_integration(case1_beam, case1_modal,case)
end

xs_int_dry = case1_superposition_int_dry[:xs]
η_modes_int_dry = case1_superposition_int_dry[:η_mode]
p_sol_int_dry = case1_superposition_int_dry[:p]

xs_int_wet = case1_superposition_int_wet[:xs]
η_modes_int_wet = case1_superposition_int_wet[:η_mode]
p_sol_int_wet = case1_superposition_int_wet[:p]

for i = 1:nωₙ
    n_modes = i
    η_sum_dry = sum(η_modes_int_dry[1:n_modes])
    η_sum_wet = sum(η_modes_int_wet[1:n_modes])
    p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
    plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
    plot!(xs_int_wet.-15, abs.(η_sum_wet)./η₀, label="ηₕ from wet superposition", line=(:red, :solid, 4))
    plot!(xs_int_dry.-15, abs.(η_sum_dry)./η₀, label="ηₕ from dry superposition", line=(:gray, :solid, 4))
    xlabel!("x")
    ylabel!("|η|/κ₀")
    title!("Surface elevation with $n_modes modes contribution
    Integration method")
    ylims!(0,1.5)
    display(p)
    savefig(FIGSfile*"Superposition_INT_$(lpad(n_modes, 3, '0')).png")
end

for i=1:1
  p2 = plot(nModes, abs.(p_sol_int_wet), label="Wet solution", marker=(3))
  plot!(nModes, abs.(p_sol_int_dry), label="Dry solution", marker=(3))
  xticks!(nModes)
  yticks!(0:0.02:0.10)
  xlabel!("Mode number")
  ylabel!("|pₙ|")
  title!("Modal Amplitudes Solution
  Integration method")
  xlims!(1,nωₙ); ylims!(0, 0.1)
  display(p2)
  savefig(FIGSfile*"ModalAmplitude_INT.png")
end


Analysis_list =[
    "Full solution - Integration ",                 # 1
    "Full solution - Matrix ",                      # 2
    "Modal analysis ",                              # 3
    "Modal matrices construction ",                 # 4
    "Modal superposition - Matrix approach ",       # 5
    "Modal superposition - Integration approach "   # 6
    ]
Warmup_time = [t1_full_int_wu, t2_full_mat_wu, t3_modal_analysis_wu, t4_modal_matrices_wu, t5_superposition_mat_wu, t6_superposition_int_wu]
Dry_time = ["~", "~", "~", t4_modal_matrices_dry, t4_superposition_mat_dry, t6_superposition_int_dry]
Wet_time = ["~", "~", t3_modal_analysis, t5_modal_matrices_wet, t5_superposition_mat_wet, t7_superposition_int_wet]
Full_time = [t1_full_int, t2_full_mat, "~", "~", "~", "~"]
time_data = DataFrame(
    :Analysis_list => Analysis_list,
    :Warmup => Warmup_time,
    :Dry => Dry_time,
    :Wet => Wet_time,
    :Full => Full_time
)


#=
nωₙ=10
[MSG] Constructing the FE operator for the modal superposition problem...
Warning: detected a stack overflow; program state may be corrupted, so further execution might be unreliable.
ERROR: StackOverflowError:
=#

# ==================================================
# [1] Plotting results from FEM full solution - Integration
# ADD full solution with matrix assembly approach 
# -------------------------------------------------------------------------------
#





