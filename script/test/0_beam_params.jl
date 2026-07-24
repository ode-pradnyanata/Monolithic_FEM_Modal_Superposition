module Beam_parameters

using Parameters
using Roots

function solve_dispersion(ω, H0)
    f(k) = ω^2 - 9.81 * k * tanh(k * H0)
    k_initial = ω^2 / 9.81       # Initial guess for k - Deep water approximation plus small offset
    k_solution = find_zero(f, k_initial, Order2())
    return k_solution
end

@with_kw struct Beam_params
    name::String = "ModalCase"
    # nx::Int = 20
    ny::Int = 5
    order::Int  = 4          
    kr::Float64 = 0             # rotational springs
    ks::Float64 = 0             # translational springs
    ks2:: Float64 = 0           # internal springs
    v_pto::Float64 = 0.0        # PTO damping 
    T₀::Float64 = 0.0           # Pre-tensioned [Agarwal]

    vtk_output::Bool = true
    hₚ::Float64 = 0.1            # [C. Zhao] plate thickness
    H::Float64 = 10.0           # [Michele] water depth
    ω_opt::Float64 = 2.0
    k_opt::Float64 = solve_dispersion(ω_opt, H) # wave number corresponding to ω_opt
    h::Float64 = 0.2            # grid size
    cλ::Float64 = 2             # wave damping domain length coefficient
    Lb:: Float64 = 10           # [Michele] plate length   
    ε::Float64 = π^2/12         # coefficient for shear rigidity, used to switch between EB and Timoshenko beam theories (EB, ε → ∞)
    J::Float64 = hₚ^3 / 12       # Angular moment of inertia for torsion, for EB beam ~ 0
end


@with_kw struct Modal_params
  # Number of natural frequencies
  nωₙ = 6

  # Iterative solution for wet natural frequencies
  αRelax = 0.8
  maxIter = 20
  
  # initial guess for natural frequencies
  ωn_guess = zeros(ComplexF64, nωₙ) .+ 1.0
end

export Beam_params, Modal_params, solve_dispersion

end 