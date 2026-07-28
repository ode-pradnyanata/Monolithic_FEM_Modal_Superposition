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
using Printf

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
  
  function select_modal_file(freq, path_modes, case)
    for digits in (3, 2, 1, 0)
      freq_r = round(freq, digits=digits)
      candidate = "Modal Matrices "*case*"/"*name*"_Modal_Mat_f$(@sprintf("%.3f", freq_r)).jld2"
      if isfile(joinpath(path_modes, candidate))
        println(
        "[MSG] Modal matrices selection
        Input frequency = $freq rad/sec
        Available frequency = $freq_r rad/sec")
        return candidate, freq_r
      elseif digits == 0
        error("Run the modal matrices for frequency = $(@sprintf("%.3f", freq)) rad/sec")
      end
    end
  end

  datafile = "data/$name/" 
  isdir(datafile) || mkpath(datafile)
  path_modes = datadir(name)
  file_modes, freq_selected = select_modal_file(ω_opt, path_modes, case)
  println("[MSG] Extract modal matrices for ω = $freq_selected rad/sec")
  
  println("[MSG] Extracting Modal Matrices...")
  matrices = load(joinpath(path_modes, file_modes))
  Mmod = matrices["M_mod"]
  Amod = matrices["A_mod"]
  Smod = matrices["S_mod"]
  Kmod = matrices["K_mod"]
  Fmod = matrices["F_mod"]
  Aᵣ_mod = real.(Amod) 
  Aᵢ_mod = imag.(Amod)

  println("[MSG] Extracting mode shapes ...")
  path_modes = datadir(name)
  if case == "WARMUP"
    file_modes = name*"_modesdata_WARMUP"*".jld2"
  else
    file_modes = name*"_modesdata"*".jld2"
  end
  isfile(joinpath(path_modes, file_modes)) || error("File is not available, construct modal matrices first!")    
  obj = load(joinpath(path_modes, file_modes))
  df = DataFrame(obj)
  if case == "DRY"
    Φ_sort = hcat(df.V_sort_dry[1][:,1]...)
  elseif case == "WET"
    Φ_sort = hcat(df.V_sort_wet[1][:,1]...)
  elseif case == "WARMUP"       # Use dry mode for warmup
    Φ_sort = hcat(df.V_sort_dry[1][:,1]...)
  end
  xs = df.xs[1,:][1]
  x_modes = range(1, Int(size(Φ_sort[:,1])[1]), step=1)
  nx_modeshape = length(x_modes)

  println("[MSG] Calculating modal amplitude p ...")
  op =  (-ω_opt^2).*(Mmod + Aᵣ_mod + im.*Aᵢ_mod) + Kmod + (ω_opt^4).*Smod
  p_amplitudes = op \ Fmod
  nmodes = 1:1:15
  
  println("[MSG] Calculating deflection for all modes ...")
  η_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
  for i = 1:nωₙ
    η_modes[:,i] = p_amplitudes[i] .* Φ_sort[:,i]
  end
  η_vect =  collect(eachcol(η_modes))

  data_superposition = Dict(
    "p"      => p_amplitudes,
    "η_mode" => η_vect,   # per-mode; sum subset outside to truncate
    "xs"     => xs,
  )

  save(datafile*name*"_superposition_MAT_"*case*".jld2", data_superposition)

  println("[MSG] Done!")
  println("[MSG] Results saved to ", datafile*name*"_superposition_MAT_"*case*".jld2") 
  return data_superposition
end

end

# #
# [FUNCTION TEST]
# warmup_beam = Beam_params(name=case_name, Lb=10, ω_opt=8.976, H=1.1, hₚ=0.038, order=2, h=0.5)
# warmup_modal = Modal_params(αRelax=0.8, nωₙ=15)
# ω_eval = warmup_beam.ω_opt

# @elapsed run_modal_superposition_matrix(warmup_beam, warmup_modal, "WARMUP")
