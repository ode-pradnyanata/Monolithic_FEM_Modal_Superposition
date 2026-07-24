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
    vtk_output::Bool = false

    # Wave parameters:
    H::Float64      = 1.1                           # [Michele] water depth [m]
    ω_opt::Float64  = 2.0                           # wave frequency [rad/s]
    k_opt::Float64  = solve_dispersion(ω_opt, H)    # wave number corresponding to ω_opt [rad/m]
    cλ::Float64     = 2                             # wave damping domain length coefficient [-]

    # Structural geometry parameters:
    order::Int  = 4             
    h::Float64 = 0.2            # grid size [m]
    ny::Int = 5
    Lb:: Float64 = 10            # [C. Zhao] plate length [m]   
    hₚ::Float64 = 0.1            # [C. Zhao] plate thickness [m]   

    # Structural properties:
    ρ₀::Float64 = 220           # [C. Zhao] density of plate [kg/m³]
    E ::Float64 = 103 * 1e6     # [C. Zhao] young modulus [Pa]          
    J::Float64 = hₚ^3 / 12       # Angular moment of inertia for torsion, for EB beam ~ 0 [m⁴/m]
    ε::Float64 = π^2/12         # coefficient for shear rigidity, used to recover EB beam theories (EB, ε → ∞)
    T₀::Float64 = 0.0           # Pre-tensioned [Agarwal] [N  /m ~ kg/s²]
    kr::Float64 = 0.0           # rotational springs [Nm  /m ~ kg m/s²] 
    kr2::Float64 = 0.0          # internal rotational springs
    ks::Float64 = 0.0           # translational springs [N/m  /m ~ kg/m/s²]
    ks2:: Float64 = 0.0         # internal translational springs 
    v_pto::Float64 = 0.0        # PTO damping  [Ns  /m  ~ kg/s]
    # nx::Int = 20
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


# name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto
    