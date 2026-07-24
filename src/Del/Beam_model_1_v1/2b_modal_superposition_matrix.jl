#=
    Assemble the modal matrices and
    solving the solution
=#
 

module Modal_Superposition_Matrix
# include("0_beam_params.jl")
# case = "WET"
import Main.Beam_parameters: Beam_params, Modal_params

using DrWatson
using JLD2
using DataFrames
using CSV
using Plots

function run_modal_superposition_matrix(params::Beam_params, params_mod::Modal_params, case) 
  @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = params        # for running
  @unpack nωₙ, αRelax, maxIter, ωn_guess = params_mod

  # @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="Mindlin_Check", ε = 1e32, J = 0.0)        # for debugging
  # @unpack nωₙ, αRelax, maxIter, ωn_guess = Modal_params(nωₙ=10) # for debugging

  case_type = ["DRY", "WET", "WARMUP"]
  if case in case_type
    println("[MSG] "*case*" case is selected")
  else
    error("Case input is invalid. 
       Type => \"DRY\", \"WET\" or \"WARMUP\"")
  end

  # if case == "WARMUP"       # Overwrite for coarser analysis
  #   order = 2,              
  #   h = 0.5                 # mesh size
  # end

  println("[MSG] Extracting Modal Matrices...")
  path_modes = datadir(name)
  file_modes = "$name"*"_ModalMatrices_"*"$case"*".jld2"
  isfile(joinpath(path_modes, file_modes)) || error("File is not available, construct modal matrices first!")    
  df = JLD2.load(joinpath(path_modes, file_modes))      # loads dictionary saved by DrWatson.save;

  M_mod  = df["M_mod"]
  S_mod  = df["S_mod"]
  A_mod  = df["A_mod"]
  K_mod  = df["K_mod"]
  F_mod  = df["F_mod"]
  Φ      = df["Φ"]
  Φ_sort = df["Φ_sort"]
  xs     = df["xs"]

  x_modes = range(1, size(Φ[:,1])[1], step=1)
  nx_modeshape = length(x_modes)

  Aᵣ_mod = real.(A_mod) 
  Aᵢ_mod = imag.(A_mod)

  LHS = (-ω_opt^2).*(M_mod + Aᵣ_mod + im.*Aᵢ_mod) + K_mod + (ω_opt^4).*S_mod
  # LHS = (-ω_opt^2).*(M_mod + A_mod) + K_mod

  p_amplitudes = LHS \ F_mod

  η_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
  for i = 1:nωₙ
    η_modes[:,i] = p_amplitudes[i] .* hcat(Φ_sort...)[:,i]
  end
  η_vect =  collect(eachcol(η_modes))

  data_superposition = Dict(
    :p      => p_amplitudes,
    :η_mode => η_vect,   # per-mode; sum subset outside to truncate
    :xs     => xs,
    :mat_op => LHS,
    :vec_op => F_mod
  )

  datafile = "data/$name/" 
  isdir(datafile) || mkpath(datafile)
  save(datafile*name*"_superposition_MAT_"*case*".jld2", data_superposition)

  println("[MSG] Done!")
  println("[MSG] Results saved to ", datafile*name*"_superposition_MAT_"*case*".jld2") 
  return data_superposition
end

end


  # Karperaki_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Karperaki","Karperaki_w2_38.csv"); header=false))
  # Zhao_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Zhao","Zhao_fig5b_tp=0.038.csv"); header=false))
  # x_karperaki = Karperaki_5b_38[:,1]
  # η_karperaki = Karperaki_5b_38[:,2]
  # x_zhao = Zhao_5b_38[:,1]
  # η_zhao = Zhao_5b_38[:,2]

  # plot((1:1:nωₙ), abs.(p_amplitude))

  # κ₀ = 0.01
  # for i = 1:nωₙ
  #   n_modes = i
  #   η_sum = sum(η_vect[1:n_modes])
  #   p = plot(xs, abs.(η_sum)./κ₀ , label="ηₕ from superposition", line=(:red, :solid, 3))
  #   plot!(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
  #   plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
  #   xlabel!("x")
  #   ylabel!("|η|/κ₀")
  #   title!("Surface elevation with $n_modes $case modes contribution
  #   Matrix Assembly")
  #   ylims!(0,1.5)
  #   display(p)
  # end