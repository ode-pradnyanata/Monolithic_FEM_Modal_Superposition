
case_name = "3-6_Convergence_Study"

include("..\\src\\0_parameters.jl")
include("..\\src\\" * case_name * "/1_Hydroelastic_FEM_Convergence.jl")

import .Beam_parameters: Beam_params, Modal_params
import .Hydroelastic_Beam: run_hydroelastic_beam 

using Plots
using Roots
using LaTeXStrings
using Gridap
using Gridap.CellData

# -------------------------------------------------------------
#   1  RUN CASE  ----------------------------------------------
# -------------------------------------------------------------
datafile = "data/$case_name/" 
isdir(datafile) || mkpath(datafile)
FIGSfile = "$datafile/Figs/Error/"
isdir(FIGSfile) || mkpath(FIGSfile)

# Warm-up
time_init = @elapsed begin
case =  Beam_params(
  name="Warm-up",
  h=0.5, # mesh size
  order=2, ω_opt=2, ks=0, cλ=2, Lb=10, vtk_output=false)
~, ~, ~, ~ = run_hydroelastic_beam(case)
end

# #
function run_convergence_L2(element_order)
  # Initialize bins
  L2_err_bin = zeros(ComplexF64, n_mesh_size) 
  Linf_err_bin = zeros(ComplexF64, n_mesh_size)
  time_bin = zeros(n_mesh_size)

  for i = 1:(n_mesh_size)
  # for i = 1:1
    # 1. Running the case for each mesh size
    time_init = @elapsed begin
      case = Beam_params(name="Convergence-Study-coarse-$element_order-$i", hₚ = hp, H=water_depth, Lb=beam_length, cλ=4,
             order=element_order, h=mesh_size_var[i], ny=ny_data[i], k_opt=k_check, ω_opt=ω_check, vtk_output=false) 
      ~, ηH, ~, ~ = run_hydroelastic_beam(case) 
    end

  # Method 2: coarse to fine
    interp_ηH = Interpolable(ηH; tol=1e-12)                        # wrap coarser solution
    ηH_on_h = interpolate_everywhere(interp_ηH, U_Γη_f)
    e = (ηH_on_h - ηₕ_f)
    degree = 2 * r_ref
    dΓbf  = Measure(Γb_f, degree)
    L2_error = sqrt(real(sum( ∫( e ⊙ conj(e) )dΓbf )))
    Linf_error = maximum(abs.(get_free_dof_values(ηₕ_f) .- get_free_dof_values(ηH_on_h)))

  # 3. Store the 
    L2_err_bin[i] = L2_error
    Linf_err_bin[i] = Linf_error  
    time_bin[i] = time_init
  end

  return L2_err_bin, Linf_err_bin, time_bin
end

# # STUDY
# Run convergence cases
function solve_dispersion(ω, H0)
    f(k) = ω^2 - 9.81 * k * tanh(k * H0)
    k_initial = ω^2 / 9.81       # Initial guess for k - Deep water approximation plus small offset
    k_solution = find_zero(f, k_initial, Order2())
    return k_solution
end

# -------------------------------------------------------------------------------
# PARAMETERS:
 
# 1 - Wave parameters
water_depth = 2 
ω_check = 8.976
k_check =solve_dispersion(ω_check, water_depth) 
λ_check = 2π/k_check

# 2 - Beam parameters
hp = 0.038;  beam_length = 6
ratio_beam2wave = beam_length/λ_check

# 3 - Mesh parameters
# a - element order
r2 = 2; r3 = 3; r4 = 4

# b - nx data
nx_element = [16, 24, 32, 48, 64, 128]
mesh_size_var = [beam_length/nx_elem for nx_elem in nx_element] 
@show mesh_size_var
n_mesh_size = length(mesh_size_var)

# c - ny data 
ny_data = [i/4 for i in nx_element]

# d - Reference data
r_ref  = 4
nx_ref = 256
mesh_ref = beam_length/nx_ref
ny_ref = 64                            # Squared (keep the ratio with nx)
ratio_wave2mesh_eval = λ_check / mesh_size_var[end]
ratio_wave2mesh_ref  = λ_check / mesh_ref

# 2. Running the reference - finest mesh (f - fine reference)
case_ref = Beam_params(name="Convergence-Study-fine", hₚ = hp, H=water_depth, Lb=beam_length, cλ=4,
           order=r_ref, h=mesh_ref, ny=ny_ref, k_opt=k_check, ω_opt=ω_check, vtk_output=false) 
Γb_f, ηₕ_f, U_Γη_f, V_Γη_f = run_hydroelastic_beam(case_ref) 

# For ω = 8.976 rad/s
h3_rate = mesh_size_var.^(r2+1)*0.8
h4_rate = mesh_size_var.^(r3+1)*0.3
h5_rate = mesh_size_var.^(r4+1)*0.1

L2_10m_r2, Linf_10m_r2, ~ = run_convergence_L2(r2) 
L2_10m_r3, Linf_10m_r3, ~ = run_convergence_L2(r3) 
L2_10m_r4, Linf_10m_r4, ~ = run_convergence_L2(r4)

for i=1:1
default(
  tickfontsize=13,
  legendfontsize=13,
  labelfontsize=16,
  titlefontsize=16)
color_scale = palette(:rainbow,5)

p1 = plot(nx_element, real.(L2_10m_r2), label="L2 error, r = $(r2)", lw=2, marker=(:square,4), color=color_scale[1], 
    yscale=:log10, xscale=:log10)
plot!(nx_element, real.(L2_10m_r3), label="L2 error, r = $(r3)", lw=2, marker=(:o,4),  color=color_scale[2], 
    yscale=:log10, xscale=:log10)
plot!(nx_element, real.(L2_10m_r4), label="L2 error, r = $(r4)", lw=2, marker=(:utriangle,4),  color=color_scale[3], 
    yscale=:log10, xscale=:log10)
  
plot!(nx_element, h3_rate, label="h³ reference", linestyle=:dash, color=:black)
plot!(nx_element, h4_rate, label="h⁴ reference", linestyle=:dashdot, color=:black)
plot!(nx_element, h5_rate, label="h⁵ reference", linestyle=:dot, color=:black)


plot!(p1, size = (700,600), grid=true, gridlinewidth=1, gridalpha=0.2)
plot!(p1, legend=:bottomleft)
yticks!(10.0 .^ (-15:0))
ylabel!("Error")
xticks!(nx_element, string.((nx_element)))
xlabel!("Number of beam elements, " * L"n_x = L_b/h")
title!("ω = $(round(ω_check, digits=3)) rad/s - $(beam_length)m beam
hₚ = $(hp), ny = $(ny_data[1:n_mesh_size])")
display(p1)
fig_title1 = "L2_conv_10m"
savefig(p1, FIGSfile*fig_title1*".png")

end
