#=
  This script will simplify the Mindlin beam model 
  without joint and spring attachment
=#

# module Modal_Analysis 
include("beam_params.jl")
import Main.Beam_parameters: Beam_params, Modal_params

using Gridap
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.CellData
using Plots
using Parameters
using DrWatson
using JLD2
using DataFrames
using CSV
using Roots

using LinearAlgebra

export collect_results, solve_dispersion, Modal_params, run_modal_analysis
# export run_Modal

# -------------------------------------------------------------
#   1  --------------------------------------------------------
# -------------------------------------------------------------

function collect_results(path::AbstractString)
  files = filter(f->endswith(f, ".jld2"), readdir(path))
  results = Vector{Dict{Symbol,Any}}()
  for f in sort(files)
    file = joinpath(path, f)
    obj = JLD2.load(file)      # loads dictionary saved by DrWatson.save
    dict_sym = Dict(Symbol(k) => v for (k,v) in obj)   # convert keys to Symbols
    dict_sym[:__file__] = f
    push!(results, dict_sym)
  end
  return results
end

# -------------------------------------------------------------
#   2  --------------------------------------------------------
# -------------------------------------------------------------
function solve_dispersion(ω, H0)
    f(k) = ω^2 - 9.81 * k * tanh(k * H0)
    k_initial = ω^2 / 9.81       # Initial guess for k - Deep water approximation plus small offset
    k_solution = find_zero(f, k_initial, Order2())
    return k_solution
end

# @with_kw struct Modal_params
#   # Number of natural frequencies
#   nωₙ = 6

#   # Iterative solution for wet natural frequencies
#   αRelax = 0.8
#   maxIter = 20
  
#   # initial guess for natural frequencies
#   ωn_guess = zeros(ComplexF64, nωₙ) .+ 1.0
# end


# -------------------------------------------------------------
#   4  --------------------------------------------------------
# -------------------------------------------------------------

### The function is disabled for debuging, [FIXED] later
# function run_modal_analysis(params::Beam_params, params_mod::Modal_params) 
  # Unpack input parameters
  # @unpack name, ny, order, vtk_output, kr, ks, ks2, hₚ, H, k_opt, ω_opt, v_pto, T₀, h, cλ, Lb, ε, J = params        # for running
  # @unpack nωₙ, αRelax, maxIter, ωn_guess = params_mod

  @unpack name, ny, order, vtk_output, kr, ks, ks2, hₚ, H, k_opt, ω_opt, v_pto, T₀, h, cλ, Lb, ε, J = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="WetModes")        # for debugging
  @unpack nωₙ, αRelax, maxIter, ωn_guess = Modal_params(nωₙ=10) # for debugging

  # case_beam = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038)
  # Fixed parameters
  # Lb = 40                     # [Michele] plate length 
  E  = 103 * 1e6                # [C. Zhao] young modulus [Pa]
  νₚ = 0.3                       # [C. Zhao] poisson ratio
  G  =  E / (2*(1+νₚ))  
  # EI = 6.9 * 10^4               # [Michele] flexural rigidity
  EI = E * hₚ^3 / (12*(1-νₚ^2))   # [C. Zhao] flexural rigidity
  C = ε * G * hₚ                 # [C. Zhao] shear rigidity - c⋅GA, → ∞ for EB beam theory
  β = 0.2
  α = 0.249
   
  # Physics
  g = 9.81
  ρ = 1000                     # [C. Zhao / Michele] water density
  ρ_ratio = 4.5455             # ρ/ρ₀ (water/plate density)
  # mass = 44.0                  # [Michele] plate mass (kg/m)
  # ρ₀ = mass/hₚ                  # [Michele] plate density
  ρ₀ = ρ/ρ_ratio               # [C. Zhao] plate density
  mass = hₚ * ρ₀             # [C. Zhao] plate mass (kg/m)
  d₀ = mass / ρ
  Dᵨ = EI/ρ
  ksᵨ = ks / ρ                 # Mooring stiffness
  ks2ᵨ = ks2 / ρ 
  krᵨ = kr / ρ
  vᵨ = v_pto/ρ                 # PTO damping coefficient 
  Tᵨ = T₀/ρ

  # wave properties
  k = k_opt
  λ = 2π / k
  ω = ω_opt
  η₀ = 1.0                  # [Michele] wave amplitude
  # η₀ = 0.01                  # [Zhao] wave amplitude  
  ηᵢₙ(x) = η₀*exp(im*k*x[1])
  ϕᵢₙ(x) = -im*(η₀*ω/k)*(cosh(k*x[2]) / sinh(k*H))*exp(im*k*x[1])
  vᵢₙ(x) = (η₀*ω)*(cosh(k*x[2]) / sinh(k*H))*exp(im*k*x[1])
  vzᵢₙ(x) = -im*ω*η₀*exp(im*k*x[1])

  # Domain size
  if cλ*λ < Lb
    Ld = Lb
  else
    Ld = ceil(cλ*λ)
  end
  LΩ = 2Ld + 2Lb
  x₀ = 0.0
  xdᵢₙ = x₀ + Ld
  xb₀ = xdᵢₙ + Lb/2
  xb₁ = xb₀ + Lb
  xdₒᵤₜ = LΩ - Ld

  #=
  nSegments = 3
  nJoints = nSegments - 1
  segment_length = Lb / nSegments
  # digits and base are used to ensure that the joint location is approximated to the nearest nodes location
  xbⱼ₁ = round(xb₀ + segment_length, digits = 1, base = Int(1/h))
  xbⱼ₂ = round(xb₀ + 2*segment_length, digits = 1, base = Int(1/h))
  =#


  # Numerics constants
  nx_total = Int(ceil(LΩ/h))   # recompute nx_total based on h
  γ = 1.0*order*(order-1)/h
  βₕ = 0.5
  αₕ = -im*ω/g * (1-βₕ)/βₕ
  # @show Ld
  # @show LΩ
  # @show nx_total
  # @show h

  # Damping
  μ₀ = 2.5
  μ₁ᵢₙ(x) = μ₀*(1.0 - sin(π/2*(x[1])/Ld))
  μ₁ₒᵤₜ(x) = μ₀*(1.0 - cos(π/2*(x[1]-xdₒᵤₜ)/Ld))
  μ₂ᵢₙ(x) = μ₁ᵢₙ(x)*k
  μ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)*k
  ηd(x) = μ₂ᵢₙ(x)*ηᵢₙ(x)
  ∇ₙϕd(x) = μ₁ᵢₙ(x)*vzᵢₙ(x)

  # Fluid model
  domain = (x₀, LΩ, 0.0, H)
  partition = (nx_total,ny)
  function f_y(x)
    if x == H
        return H
    end
    i = x / (H/ny)
    # return H-H/(1.75^i)
    return H-H/(2.5^i)
  end
  map(x) = VectorValue(x[1], f_y(x[2]))
  𝒯_Ω = CartesianDiscreteModel(domain,partition,map=map)

  # Labelling
  labels_Ω = get_face_labeling(𝒯_Ω)
  add_tag_from_tags!(labels_Ω,"surface",[3,4,6])   # assign the label "surface" to the entity 3,4 and 6 (top corners and top side)
  add_tag_from_tags!(labels_Ω,"bottom",[1,2,5])    # assign the label "bottom" to the entity 1,2 and 5 (bottom corners and bottom side)
  add_tag_from_tags!(labels_Ω,"inlet",[7])         # assign the label "inlet" to the entity 7 (left side)
  add_tag_from_tags!(labels_Ω,"outlet",[8])        # assign the label "outlet" to the entity 8 (right side)
  add_tag_from_tags!(labels_Ω, "water", [9])       # assign the label "water" to the entity 9 (interior)

  # Triangulations
  Ω = Interior(𝒯_Ω)
  Γ = Boundary(𝒯_Ω,tags="surface")
  Γin = Boundary(𝒯_Ω,tags="inlet")
  Γot = Boundary(𝒯_Ω,tags="outlet")

  # Auxiliar functions
  function is_beam1(xs) # Check if an element is inside the beam1
    n = length(xs)
    x = (1/n)*sum(xs)
    (xb₀ <= x[1] <= xbⱼ₁ ) * ( x[2] ≈ H)
  end
  function is_beam2(xs) # Check if an element is inside the beam2
    n = length(xs)
    x = (1/n)*sum(xs)
    (xbⱼ₁ <= x[1] <= xbⱼ₂ ) * ( x[2] ≈ H)
  end
  function is_beam3(xs) # Check if an element is inside the beam3
    n = length(xs)
    x = (1/n)*sum(xs)
    (xbⱼ₂ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
  end
  function is_damping1(xs) # Check if an element is inside the damping zone 1
    n = length(xs)
    x = (1/n)*sum(xs)
    (x₀ <= x[1] <= xdᵢₙ ) * ( x[2] ≈ H)
  end
  function is_damping2(xs) # Check if an element is inside the damping zone 2
    n = length(xs)
    x = (1/n)*sum(xs)
    (xdₒᵤₜ <= x[1] ) * ( x[2] ≈ H)
  end
  function is_joint1(xs) # Check if an element is a joint
    is_on_xbⱼ₁ = [x[1]≈xbⱼ₁ && x[2]≈H for x in xs] 
    element_on_xbⱼ₁ = minimum(is_on_xbⱼ₁) 
    element_on_xbⱼ₁
  end
  function is_joint2(xs) # Check if an element is a joint
    is_on_xbⱼ₂ = [x[1]≈xbⱼ₂ && x[2]≈H for x in xs] 
    element_on_xbⱼ₂ = minimum(is_on_xbⱼ₂) 
    element_on_xbⱼ₂
  end
  function is_beam(xs) # Check if an element is inside the beam1
    n = length(xs)
    x = (1/n)*sum(xs)
    (xb₀ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
  end  


  # Beam triangulations
  xΓ = get_cell_coordinates(Γ)
  
  Γb_to_Γ_mask = lazy_map(is_beam,xΓ)
  # Γb1_to_Γ_mask = lazy_map(is_beam1,xΓ)
  # Γb2_to_Γ_mask = lazy_map(is_beam2,xΓ) 
  # Γb3_to_Γ_mask = lazy_map(is_beam3,xΓ)
  
  Γd1_to_Γ_mask = lazy_map(is_damping1,xΓ)
  Γd2_to_Γ_mask = lazy_map(is_damping2,xΓ)

  Γb_to_Γ = findall(Γb_to_Γ_mask)
  # Γb1_to_Γ = findall(Γb1_to_Γ_mask)
  # Γb2_to_Γ = findall(Γb2_to_Γ_mask)
  # Γb3_to_Γ = findall(Γb3_to_Γ_mask)
  
  Γd1_to_Γ = findall(Γd1_to_Γ_mask)
  Γd2_to_Γ = findall(Γd2_to_Γ_mask)

  # Γf_to_Γ = findall(!,Γb_to_Γ_mask .| Γd1_to_Γ_mask .| Γd2_to_Γ_mask)     #[CHECK!]
  Γf_to_Γ = findall(!,Γb_to_Γ_mask .| Γd1_to_Γ_mask) #.| Γd2_to_Γ_mask)
  Γη_to_Γ = findall(Γb_to_Γ_mask)
  Γκ_to_Γ = findall(!,Γb_to_Γ_mask)
  # Γf_to_Γ = findall(!,Γb1_to_Γ_mask .| Γb2_to_Γ_mask .| Γb3_to_Γ_mask .| Γd1_to_Γ_mask .| Γd2_to_Γ_mask)
  # Γη_to_Γ = findall(Γb1_to_Γ_mask .| Γb2_to_Γ_mask .| Γb3_to_Γ_mask )
  # Γκ_to_Γ = findall(!,Γb1_to_Γ_mask .| Γb2_to_Γ_mask .| Γb3_to_Γ_mask )

  Γb = Triangulation(Γ,Γb_to_Γ)
  # Γb1 = Triangulation(Γ,Γb1_to_Γ)
  # Γb2 = Triangulation(Γ,Γb2_to_Γ)
  # Γb3 = Triangulation(Γ,Γb3_to_Γ)

  Γd1 = Triangulation(Γ,Γd1_to_Γ)
  Γd2 = Triangulation(Γ,Γd2_to_Γ)
  Γfs = Triangulation(Γ,Γf_to_Γ)
  Γη = Triangulation(Γ,Γη_to_Γ)
  Γκ = Triangulation(Γ,Γκ_to_Γ)

  Λb = Skeleton(Γb)
  # Λb1 = Skeleton(Γb1)
  # Λb2 = Skeleton(Γb2)
  # Λb3 = Skeleton(Γb3)

  Γ_mask_in_Ω_dim_0 = get_face_mask(labels_Ω,"surface",0)
  grid_dim_0_Γ = GridPortion(Grid(ReferenceFE{0},𝒯_Ω),Γ_mask_in_Ω_dim_0)
  xΓ_dim_0 = get_cell_coordinates(grid_dim_0_Γ)

  # --------------------------------------------------------
  # --------------------------------------------------------
  # 1 Beam joints
  # Λj1_to_Γ_mask = lazy_map(is_joint1,xΓ_dim_0)
  # Λj2_to_Γ_mask = lazy_map(is_joint2,xΓ_dim_0)
  # Λj1_to_Γ = findall(Λj1_to_Γ_mask)
  # Λj2_to_Γ = findall(Λj2_to_Γ_mask)  
  # Λj1 = Skeleton(Γ,Λj1_to_Γ_mask)
  # Λj2 = Skeleton(Γ,Λj2_to_Γ_mask)

  # println("Sanity check for the joints")
  # @show num_dims(Λj1)
  # @show num_cells(Λj1)
  # println("Node Λj1 = ",Λj1_to_Γ)
  # println("located at ", get_cell_coordinates(Λj1))
  # @show num_dims(Λj2)
  # @show num_cells(Λj2)
  # println("Node Λj2 = ",Λj2_to_Γ)
  # println("located at ", get_cell_coordinates(Λj2))

  # --------------------------------------------------------
  # --------------------------------------------------------
  # 2 Beam boundary conditions, left-right ends

  Γb_cells_coords = get_cell_coordinates(Γb)
  

  # Γb1_cells_coords = get_cell_coordinates(Γb1)
  # Γb2_cells_coords = get_cell_coordinates(Γb2)
  # Γb3_cells_coords = get_cell_coordinates(Γb3)

  function is_at_left_end(xs)
    return any(x -> x[1] ≈ xb₀ && x[2] ≈ H, xs)
  end
  function is_at_right_end(xs)
    is_on_xbᵣ = [x[1]≈xb₁ && x[2]≈H for x in xs] 
    element_on_xbᵣ = minimum(is_on_xbᵣ) 
    element_on_xbᵣ
  end

  Λm_to_Γb_mask = lazy_map(is_at_left_end, Γb_cells_coords)
  # Λm1_to_Γb_mask = lazy_map(is_at_left_end, Γb1_cells_coords)
  Λm2_to_Γ_mask = lazy_map(is_at_right_end, xΓ_dim_0)
 
  Γₗ_to_Γ = findall(Λm_to_Γb_mask)
  # Γₗ_to_Γ = findall(Λm1_to_Γb_mask)
 
  Γᵣ_to_Γ = findall(Λm2_to_Γ_mask)

  Γₗ = Boundary(Γb, Λm_to_Γb_mask)
  loc_Γₗ = get_cell_coordinates(Γₗ)[1][1]
  # Γₗ = Boundary(Γb1, Λm1_to_Γb_mask)

  Γᵣ = Boundary(Γ, Λm2_to_Γ_mask)
  loc_Γᵣ= get_cell_coordinates(Γᵣ)[1][1]

  println("Sanity check for the mooring nodes")
  @show num_dims(Γₗ)                      # Expected to be 0 for node boundary
  @show num_cells(Γₗ)                     # Expected to be 0 for node boundary  
  println("Node Γₗ = ",Γₗ_to_Γ)
  println("located at ", loc_Γₗ)        # Expected to have a coordinate equal to (xb₀, H)
  @show num_dims(Γᵣ)
  @show num_cells(Γᵣ)
  println("Node Γᵣ = ",Γᵣ_to_Γ)
  println("located at ", loc_Γᵣ)        # Expected to have a coordinate equal to (xb₁, H)
  
  # Data storage setup
  datafile = "data/$name/" 
  isdir(datafile) || mkpath(datafile)

  if vtk_output == true
    VTKfile = "$datafile/VTKOutput/"
    isdir(VTKfile) || mkpath(VTKfile)
    VTKname = VTKfile*name

    writevtk(𝒯_Ω,VTKname*"_model")
    writevtk(Ω,VTKname*"_Ω")
    writevtk(Γ,VTKname*"_Γ")

    writevtk(Γb,VTKname*"_Γb")
    # writevtk(Γb1,VTKname*"_Γb1")
    # writevtk(Γb2,VTKname*"_Γb2")
    # writevtk(Γb3,VTKname*"_Γb3")    

    writevtk(Γd1,VTKname*"_Γd1")
    writevtk(Γd2,VTKname*"_Γd2")
    writevtk(Γfs,VTKname*"_Γfs")

    writevtk(Λb,VTKname*"_Λb")
    # writevtk(Λb1,VTKname*"_Λb1")
    # writevtk(Λb2,VTKname*"_Λb2")
    # writevtk(Λb3,VTKname*"_Λb3")
    # writevtk(Λj1,VTKname*"_Λj1")
    # writevtk(Λj2,VTKname*"_Λj2")

    writevtk(Γₗ,VTKname*"_ΓbLeft")
    writevtk(Γᵣ,VTKname*"_ΓbRight")
  end

  # Measures
  degree = 2*order        
  dΩ = Measure(Ω,degree)

  dΓb = Measure(Γb,degree)
  # dΓb1 = Measure(Γb1,degree)
  # dΓb2 = Measure(Γb2,degree)
  # dΓb3 = Measure(Γb3,degree)
  dΓd1 = Measure(Γd1,degree)
  dΓd2 = Measure(Γd2,degree)
  dΓfs = Measure(Γfs,degree)
  dΓin = Measure(Γin,degree)
  dΓot = Measure(Γot,degree)
  dΓκ  = Measure(Γκ,degree)

  dΛb = Measure(Λb,degree)
  # dΛb1 = Measure(Λb1,degree)
  # dΛb2 = Measure(Λb2,degree)
  # dΛb3 = Measure(Λb3,degree)
  # dΛj1 = Measure(Λj1,degree)
  # dΛj2 = Measure(Λj2,degree)

  dΓₗ = Measure(Γₗ,degree)
  dΓᵣ = Measure(Γᵣ,degree)

  # Normals
  nΓₗ = get_normal_vector(Γₗ)
  nΓᵣ = get_normal_vector(Γᵣ)

  nΛb = get_normal_vector(Λb)
  # nΛb1 = get_normal_vector(Λb1)
  # nΛb2 = get_normal_vector(Λb2)
  # nΛb3 = get_normal_vector(Λb3)
  # nΛj1 = get_normal_vector(Λj1)
  # nΛj2 = get_normal_vector(Λj2)

  # FE spaces
  reffe = ReferenceFE(lagrangian,Float64,order)
  reffeᵩ= ReferenceFE(lagrangian,VectorValue{1,Float64},order-1)
  V_Ω = TestFESpace(Ω, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γκ = TestFESpace(Γκ, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γη = TestFESpace(Γη, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γηᵩ = TestFESpace(Γη, reffeᵩ, conformity=:H1, vector_type=Vector{ComplexF64})
  U_Ω = TrialFESpace(V_Ω)
  U_Γκ = TrialFESpace(V_Γκ)
  U_Γη = TrialFESpace(V_Γη)
  U_Γηᵩ = TrialFESpace(V_Γηᵩ)

  X = MultiFieldFESpace([U_Ω, U_Γκ, U_Γη])
  Y = MultiFieldFESpace([V_Ω, V_Γκ, V_Γη])

  A2 = ρ₀*J*ω^2/ρ + d₀*ρ*Dᵨ*ω^2/C - ρ*g*Dᵨ/C
  A3 = d₀*ρ₀*J*ω^4/C - d₀*ω^2 + g - ρ₀*g*J*ω^2/C
  A4 = im*ρ*Dᵨ*ω/C
  A5 = im*ρ₀*J*ω^3/C - im*ω
 
  @show Dᵨ
  @show Tᵨ
  @show vᵨ
  @show A2
  @show A3
  @show A4
  @show A5
# #
  # Weak form
  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)
  ∇ₓ(ϕ) = ∇(ϕ)⋅VectorValue(1.0,0.0)
  # 
  # ==============================================
  # ==============================================
  # STEP 1: MODAL ANALYSIS
  ## Weak form: Constant matrices
  # --------------------Start--------------------

  # m11(η,v) = ∫( m_ρ*v*η )dΓb
  m11(η,v) = ∫( d₀*v*η )dΓb
  c12(ϕ,v) = ∫( v*ϕ )dΓb
  c21(η,w) = ∫(-w*η )dΓb

  c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot

  # c23(κ,w) = ∫( -w*κ )dΓfs 
  # c32(ϕ,u) = ∫( u*ϕ )dΓfs 
  c23(κ,w) = ∫( -w*κ )dΓκ 
  c32(ϕ,u) = ∫( u*ϕ )dΓκ 


  k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
             ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
                γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
                ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
                   γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ

  # k33(κ,u) = ∫( u*g*κ )dΓfs  
  k33(κ,u) = ∫( u*g*κ )dΓκ
  
  l1(v) = ∫( 0*v )dΓb
  l2(w) = ∫( 0*w )dΩ
  # l3(u) = ∫( 0*u )dΓfs 
  l3(u) = ∫( 0*u )dΓκ

  #= 
  NOTES:
    The weak form for the free surface domain is initially defined on all surface Γκ, for the modal analysis.
    Later for the modal superposition, it will be split into the free surface and damping zones parts
  =#
  println("[MSG] Done Weak form")

  M11 = get_matrix(AffineFEOperator( m11, l1, U_Γη, V_Γη ))
  
  C12 = get_matrix(AffineFEOperator( c12, l1, U_Ω, V_Γη ))
  C21 = get_matrix(AffineFEOperator( c21, l2, U_Γη, V_Ω ))
  C22_tmp = get_matrix(AffineFEOperator( c22_tmp, l2, U_Ω, V_Ω ))
  C23 = get_matrix(AffineFEOperator( c23, l2, U_Γκ, V_Ω ))
  C32 = get_matrix(AffineFEOperator( c32, l3, U_Ω, V_Γκ ))

  K11 = get_matrix(AffineFEOperator( k11, l1, U_Γη, V_Γη ))
  K11Dry = get_matrix(AffineFEOperator( k11Dry, l1, U_Γη, V_Γη ))
  K22 = get_matrix(AffineFEOperator( k22, l2, U_Ω, V_Ω ))
  K33 = get_matrix(AffineFEOperator( k33, l3, U_Γκ, V_Γκ ))  
 
  
  # Eliminate η equation
  M22 = - C23 * (Matrix(K33) \ C32)
  println("[MSG] Done Global matrices")  

  # ----------------------End---------------------
# #
  ## Weak form: Constant matrices with damping
# --------------------Start--------------------

  # m11(η,v) = ∫( d₀*v*η )dΓb
  # k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
  #            ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #               γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
  #               ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #                  γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # c12(ϕ,v) = ∫( v*ϕ )dΓb

  # c21(η,w) = ∫( w*η )dΓb
  # k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓfs + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓd1 + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓd2	 
  # c23(κ,w) = ∫( im*ω*w*κ )dΓfs + ∫( im*ω*w*κ )dΓd1 + ∫(μ₂ᵢₙ*w*κ*(-1) )dΓd1 +
  #            ∫( im*ω*w*κ )dΓd2 + ∫(μ₂ₒᵤₜ*w*κ*(-1) )dΓd2 + ∫( βₕ*(αₕ*w)*g*κ)dΓfs + 
  #            ∫( βₕ*(αₕ*w)*g*κ )dΓd1 + ∫( βₕ*(αₕ*w)*g*κ )dΓd2
  # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot


  # c32(ϕ,u) = ∫( -im*ω*βₕ*(u)*ϕ )dΓfs + ∫( -im*ω*βₕ*(u)*ϕ )dΓd1 + ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1 +
  #            ∫( -im*ω*βₕ*(u)*ϕ )dΓd2 + ∫( μ₁ₒᵤₜ*(u)*∇ₙ(ϕ) )dΓd2 
  # k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1 + ∫( βₕ*(u)*g*κ )dΓd2  
 
 

  # M11 = assemble_matrix(m11, U_Γη, V_Γη)
  # K11 = assemble_matrix(k11, U_Γη, V_Γη )
  # K11Dry = assemble_matrix(k11Dry, U_Γη, V_Γη )
  # C12 = assemble_matrix(c12, U_Ω, V_Γη )

  # C21 = assemble_matrix(c21, U_Γη, V_Ω )
  # K22 = assemble_matrix(k22, U_Ω, V_Ω )
  # C23 = assemble_matrix(c23, U_Γκ, V_Ω )
  # C22_tmp = assemble_matrix(c22_tmp, U_Ω, V_Ω )

  # C32 = assemble_matrix(c32, U_Ω, V_Γκ )
  # K33 = assemble_matrix(k33, U_Γκ, V_Γκ )  

  # M22 = - C23 * (Matrix(K33) \ C32)
  # println("[MSG] Done Global matrices")  

# ----------------------End---------------------

# #  
# Using sommerfield BC, without dΓd2
# --------------------Start--------------------
  
  # m11(η,v) = ∫( d₀*v*η )dΓb
  # k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
  #            ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #               γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
  #               ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #                  γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # c12(ϕ,v) = ∫( v*ϕ )dΓb

  # c21(η,w) = ∫( w*η )dΓb
  # k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓfs + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓd1 + ∫( -w*im*k*ϕ )dΓot	 
  # c23(κ,w) = ∫( im*ω*w*κ )dΓfs + ∫( im*ω*w*κ )dΓd1 + ∫(μ₂ᵢₙ*w*κ*(-1) )dΓd1 +
  #            ∫( βₕ*(αₕ*w)*g*κ)dΓfs + 
  #            ∫( βₕ*(αₕ*w)*g*κ )dΓd1 
  # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot


  # c32(ϕ,u) = ∫( -im*ω*βₕ*(u)*ϕ )dΓfs + ∫( -im*ω*βₕ*(u)*ϕ )dΓd1 + ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1
  # k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1
 

  # M11 = assemble_matrix(m11, U_Γη, V_Γη)
  # K11 = assemble_matrix(k11, U_Γη, V_Γη )
  # K11Dry = assemble_matrix(k11Dry, U_Γη, V_Γη )
  # C12 = assemble_matrix(c12, U_Ω, V_Γη )

  # C21 = assemble_matrix(c21, U_Γη, V_Ω )
  # K22 = assemble_matrix(k22, U_Ω, V_Ω )
  # C23 = assemble_matrix(c23, U_Γκ, V_Ω )
  # C22_tmp = assemble_matrix(c22_tmp, U_Ω, V_Ω )

  # C32 = assemble_matrix(c32, U_Ω, V_Γκ )
  # K33 = assemble_matrix(k33, U_Γκ, V_Γκ )  
  # M22 = - C23 * (Matrix(K33) \ C32)
  # println("[MSG] Done Global matrices")  

# ----------------------End---------------------

  ## DRY NATURAL FREQUENCIES
  # --------------------Start--------------------
  function run_dry_analysis()

    λDry, VDry = LinearAlgebra.eigen(M11\Matrix(K11Dry))
    ωn_dry = sqrt.(λDry[1:nωₙ])
    da_V_dry = [ VDry[:,i] for i in [1:nωₙ;] ]

    idx = sortperm(real.(ωn_dry))
    ωn_dry = ωn_dry[idx]
    da_V_dry = da_V_dry[idx]

    meffDry = 
      diag( transpose(VDry[:,1:nωₙ]) * M11 * VDry[:,1:nωₙ] )

    modal_mass_matrix_dry      = transpose(VDry[:,1:nωₙ]) * M11 * VDry[:,1:nωₙ]
    modal_stiffness_matrix_dry = transpose(VDry[:,1:nωₙ]) * K11Dry * VDry[:,1:nωₙ]

    cache = (ωn_dry, da_V_dry, meffDry, 
              modal_mass_matrix_dry, 
              modal_stiffness_matrix_dry)
  end

  cache = run_dry_analysis()
  dfDry = DataFrame(
    ωn = cache[1],
    V = cache[2],
    meff = cache[3]
  )
  modal_mass = cache[4]
  modal_stiffness = cache[5]
  re_mod_mass = real.(modal_mass)
  re_mod_stiff = real.(modal_stiffness)
  @show spy(round.(re_mod_mass, digits=5) .!= 0, legend=false, markersize=10)
  @show spy(round.(re_mod_stiff, digits=5) .!= 0, legend=false, markersize=10)
  @show dfDry.ωn
  # ---------------------End---------------------
# #

  ## WET NATURAL FREQUENCIES - Original formulation (Agarwal, 2024) 
  # ===================================================
  # --------------------Start--------------------
  # [Updated] Add dispersion function since dispersionRelAng is not found
  function solve_dispersion(H0, ω)
    if ω < 0
      msg = error("solve_dispersion: ω must be non-negative, ω = ", ω)
    end

    if ω == 0
      msg = "solve_dispersion: ω=0 returns k=0\n"
      return 0.0, msg
    end

    if ω > 0
      f(k) = ω^2 - g * k * tanh(k * H0)
      k_initial = ω^2 / g       # Initial guess for k - Deep water approximation plus small offset
      k_solution = find_zero(f, k_initial, Order2())
      msg = "solve_dispersion: ω=$(ω), H0=$(H0) => k=$(k_solution)\n"
    return k_solution, msg
    end
  end
  
  ## Nonlinear System 
  function run_freq(ω)
    """
    Run one iteration of the frequency calculation
    Here ω is Real
    """
    H0 = H              # water depth
    if (ω isa Complex)
      error("ω should be Real, but got Complex ω = ", ω)    
    end

    # k = dispersionRelAng(H0, ω; msg=false)
    k = solve_dispersion(H0, ω)[1]      # [Update]
    println(k)
    @show k
    
    # # Easy implementation : Very slow 3s per call
    # Mϕ = -ω^2 * M22 - im*k*C22_tmp + K22
    # Sol = C12 * (Mϕ \ C21)  # This is the slow step

    # Faster implementation : 0.5s per call
    α = ComplexF64(-ω^2)
    # α = 1.0                    # The constant has been included in the integration 
    β = ComplexF64(-im*k)
    Mϕ = (α .* M22) .+ (β .* C22_tmp) .+ K22
    Sol = C12 * (Mϕ \ Matrix(C21))

    # Version 1: Works, Complex Valued
    MTot = M11 - Sol
    KTot = K11

    AFull = MTot \ KTot
    
    λ, V = LinearAlgebra.eigen(AFull)

    ω_tmp = real.(sqrt.(λ))
    λ_idx = sortperm(abs.(ω_tmp))
    λ = λ[λ_idx]
    V = V[:,λ_idx]
    @show ω_tmp[1:nωₙ]

    cache = (MTot = MTot, K11 = K11)

    return λ, V, cache    
  end
  # ---------------------End---------------------
# #

  ## Iterative Solution for each mode
  # --------------------Start--------------------
  da_ωₙ = zeros(ComplexF64, nωₙ) 
  println("[MSG] Starting iterative solution for wet natural frequencies")    
  da_V = []
  da_meff=[]
  da_keff = []
  da_iter = zeros(Int, nωₙ)
  startIndex = 1

  # if(bndType == BeamNoJoints.Free())
  #   startIndex = 2  # Skip first mode for free membrane
  
  #   # Push zeros in first mode for free membrane
  #   push!(da_V, zeros(ComplexF64,size(M11,1)))
  #   push!(da_meff, 0.0*im)
  # end

  for i in startIndex:nωₙ
  # for i in startIndex:1
  local lIter, λ, VMode, ωc, meff, runTime, keff
    lIter = 0    
    Δω = 1 
    ω = real.(dfDry.ωn[i])
    ωₒ = ω 
    while ((Δω > 1e-5) && (lIter < maxIter))
    # while ((Δω > 1e-3) && (lIter < maxIter))      
      runTime = time_ns()
      ωᵣ = αRelax * ω + (1 - αRelax) * ωₒ # Here ωᵣ is Real already
      ωᵣ = real(ωᵣ)

      λ, V, cache = run_freq(ωᵣ)
      ωₒ = ω      

      # Version 1: Works, Complex Valued
      ωc = sqrt(λ[i])
      ω = real(ωc)      

      VMode = V[:,i]
      @show size(cache.MTot)
      meff = transpose(VMode) * cache.MTot * VMode          # [will be DELETED]
      keff = transpose(VMode) * cache.K11 * VMode       

      Δω = abs((ω - ωₒ)/ωₒ)
      lIter += 1
      runTime = (time_ns() - runTime)/1e9
      # @show ωₙ
      @show i, lIter, ω, Δω, runTime
      println()
    end        

    # Store results
    da_ωₙ[i] = ωc
    da_iter[i] = lIter
    push!(da_V, VMode) 
    push!(da_meff, meff)
    push!(da_keff, keff)

    # Plot the eigenvalues for this mode iteration
    scatter(real.(λ), imag.(λ), label = "All Eigenvalues",
      title="Eigenvalues Mode $(i)", xlabel="Real(λ)", ylabel="Imag(λ)")
    scatter!([real.(λ[i])], [imag.(λ[i])], label = "Mode $(i)", 
      markersize=5, color=:red)    
    # plot!(xlim = (-5,5))
    
    FIGSfile = "$datafile/Figs/"
    isdir(FIGSfile) || mkpath(FIGSfile)
    
    # isdir(filename*"_figs") || mkpath(filename*"_figs")
    savefig(FIGSfile*"Eigenvalues_mode_$(lpad(i, 3, '0')).png")
  end 
  closeall() #close plots
  # 14.12 - 
  # [Update again the data frame []]
  dfWet = DataFrame(
    ωn = da_ωₙ,
    V = da_V,             # Check this size
    meff = da_meff,
    keff = da_keff,
    iter = da_iter
  ) 
  # ---------------------End---------------------
  
  ## Print and Save Output
  # --------------------Start--------------------  
  function plot_mode(V, evec, x_start, x_end, value; n_pts=nx_modeshape, normalize=false)
    # the number of n_pts can be increased for smoother plot.
    # It's only for plotting, the calculation uses the original raw order
    η_mode = FEFunction(V, evec)
    x_plot = LinRange(x_start, x_end, n_pts)
    pts    = [Point(x, 0.0) for x in x_plot]
    
    
    if value == ("real")
      η_vals = real.(η_mode.(pts))
    elseif value == ("imag")
      η_vals = imag.(η_mode.(pts))
    elseif value == ("abs")
      η_vals = abs.(η_mode.(pts))
    else
      println("[ERROR] VALUE TYPE ERROR!!!")
      println("Choose (real / imag / abs)")
    end

    if normalize
        η_vals ./= maximum(abs.(η_vals))
    end
    
    x_plot_norm = LinRange(0, 1, n_pts)

    return x_plot, η_vals, x_plot_norm
  end

  # # Plot all mode shapes
  FIGSfile = "$datafile/Figs/"
  isdir(FIGSfile) || mkpath(FIGSfile)
  V_Dry = dfDry.V
  V_Wet = dfWet.V
  x_modes = range(1, size(V_Dry[1],1), step=1)
  value_type = ["real", "imag", "abs"]
  n_valtype = length(value_type)

  nx_modeshape = length(x_modes)
  V_dry_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
  for j = 1:n_valtype
    type = value_type[j]
    for i = 1:nωₙ
      n_mode = i
      x, η, x_norm = plot_mode(V_Γη, V_Dry[n_mode], loc_Γₗ[1], loc_Γᵣ[1], type)
      p1 = plot(x_norm, η, xlabel="x/Lb", ylabel="η", title="Dry Mode Shape $n_mode - $type", legend=false)
      ylims!(-1,1)
      savefig(FIGSfile*"Dry_mode_shape_$(lpad(n_mode, 3, '0'))-$type.png")
      display(p1)
      V_dry_modes[:,i] = η 
    end
  end

  V_wet_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
  for j = 1:n_valtype
    type = value_type[j]
    for i = 1:nωₙ
      n_mode = i
      x, η, x_norm = plot_mode(V_Γη, V_Wet[n_mode], loc_Γₗ[1], loc_Γᵣ[1], type)
      p1 = plot(x_norm, η, xlabel="x/Lb", ylabel="η", title="Wet Mode Shape $n_mode - $type", legend=false)
      ylims!(-1,1)
      savefig(FIGSfile*"Wet_mode_shape_$(lpad(n_mode, 3, '0'))-$type.png")
      display(p1)
      V_wet_modes[:,i] = η 
    end
  end
  # ---------------------End---------------------


  ## WET MODAL SUPERPOSITION - MATRIX FORMULATION 
  # ===================================================
  # --------------------Start--------------------
# #
  # Re-construct matrices
# --------------------Start--------------------

  # m11(η,v) = ∫( d₀*v*η )dΓb
  # k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
  #            ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #               γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
  #               ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #                  γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # c12(ϕ,v) = ∫( v*ϕ )dΓb

  # c21(η,w) = ∫( w*η )dΓb
  # k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓfs + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓd1 + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓd2	 
  # c23(κ,w) = ∫( im*ω*w*κ )dΓfs + ∫( im*ω*w*κ )dΓd1 + ∫(μ₂ᵢₙ*w*κ*(-1) )dΓd1 +
  #            ∫( im*ω*w*κ )dΓd2 + ∫(μ₂ₒᵤₜ*w*κ*(-1) )dΓd2 + ∫( βₕ*(αₕ*w)*g*κ)dΓfs + 
  #            ∫( βₕ*(αₕ*w)*g*κ )dΓd1 + ∫( βₕ*(αₕ*w)*g*κ )dΓd2
  # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot


  # c32(ϕ,u) = ∫( -im*ω*βₕ*(u)*ϕ )dΓfs + ∫( -im*ω*βₕ*(u)*ϕ )dΓd1 + ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1 +
  #            ∫( -im*ω*βₕ*(u)*ϕ )dΓd2 + ∫( μ₁ₒᵤₜ*(u)*∇ₙ(ϕ) )dΓd2 
  # k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1 + ∫( βₕ*(u)*g*κ )dΓd2  
 

  # M11 = assemble_matrix(m11, U_Γη, V_Γη)
  # K11 = assemble_matrix(k11, U_Γη, V_Γη )
  # K11Dry = assemble_matrix(k11Dry, U_Γη, V_Γη )
  # C12 = assemble_matrix(c12, U_Ω, V_Γη )

  # C21 = assemble_matrix(c21, U_Γη, V_Ω )
  # K22 = assemble_matrix(k22, U_Ω, V_Ω )
  # C23 = assemble_matrix(c23, U_Γκ, V_Ω )
  # C22_tmp = assemble_matrix(c22_tmp, U_Ω, V_Ω )

  # C32 = assemble_matrix(c32, U_Ω, V_Γκ )
  # K33 = assemble_matrix(k33, U_Γκ, V_Γκ )  
  # M22 = - C23 * (Matrix(K33) \ C32)

# ----------------------End---------------------

# =============================================================
# Using sommerfield BC, without dΓd2
# --------------------Start--------------------

  # m11(η,v) = ∫( d₀*v*η )dΓb
  # k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
  #            ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #               γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
  #               ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #                  γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # c12(ϕ,v) = ∫( v*ϕ )dΓb

  # c21(η,w) = ∫( w*η )dΓb
  # k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓfs + ∫( (-1)*im*ω*βₕ*(αₕ*w)*ϕ )dΓd1 + ∫( -w*im*k*ϕ )dΓot	 
  # c23(κ,w) = ∫( im*ω*w*κ )dΓfs + ∫( im*ω*w*κ )dΓd1 + ∫(μ₂ᵢₙ*w*κ*(-1) )dΓd1 +
  #            ∫( βₕ*(αₕ*w)*g*κ)dΓfs + 
  #            ∫( βₕ*(αₕ*w)*g*κ )dΓd1 
  # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot


  # c32(ϕ,u) = ∫( -im*ω*βₕ*(u)*ϕ )dΓfs + ∫( -im*ω*βₕ*(u)*ϕ )dΓd1 + ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1
  # k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1
 

  # M11 = assemble_matrix(m11, U_Γη, V_Γη)
  # K11 = assemble_matrix(k11, U_Γη, V_Γη )
  # K11Dry = assemble_matrix(k11Dry, U_Γη, V_Γη )
  # C12 = assemble_matrix(c12, U_Ω, V_Γη )

  # C21 = assemble_matrix(c21, U_Γη, V_Ω )
  # K22 = assemble_matrix(k22, U_Ω, V_Ω )
  # C23 = assemble_matrix(c23, U_Γκ, V_Ω )
  # C22_tmp = assemble_matrix(c22_tmp, U_Ω, V_Ω )

  # C32 = assemble_matrix(c32, U_Ω, V_Γκ )
  # K33 = assemble_matrix(k33, U_Γκ, V_Γκ )  
  # M22 = - C23 * (Matrix(K33) \ C32)

# ----------------------End---------------------

  function mat_LHS(ω_wave)
    """
    Run one iteration of the frequency calculation
    Here ω is Real
    """
    H0 = H              # water depth
    ω = ω_wave
    k = solve_dispersion(H0, ω)[1]      # [Update]
    println(k)
    @show k
    
    # # Easy implementation : Very slow 3s per call
    # Mϕ = -ω^2 * M22 - im*k*C22_tmp + K22
    # Sol = C12 * (Mϕ \ C21)  # This is the slow step

    # Faster implementation : 0.5s per call
    # α = ComplexF64(-ω^2)
    α = 1.0                    # The constant has been included in the integration 
    # β = ComplexF64(-im*k)
    # mϕ = (α .* M22) .+ (β .* C22_tmp) .+ K22    # From modal analysis
    mϕ = (α .* M22) .+ K22                        # From derivation
    Sol = C12 * (mϕ \ Matrix(C21))
    println("[MSG] Computed Sol for ω = ", ω)
    # Version 1: Works, Complex Valued
    MTot = M11 - Sol
    KTot = K11

    mat_LHS = -ω^2 * MTot + KTot
    println("[MSG] Computed mat_LHS for ω = ", ω)

    return (MTot, KTot, mϕ)    
  end
  # ---------------------End---------------------

  # Right hand side
# #
# ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(u + αₕ*w) )dΓd1
  fϕ(w) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(αₕ*w) )dΓd1 
  # fϕ(w) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w )dΓd1 
  # fϕ(w) = ∫( w*vᵢₙ )dΓin  
  Fϕ = assemble_vector(fϕ, V_Ω)

  # fκ(w) = ∫( ηd*w - ∇ₙϕd*(αₕ*w) )dΓd1 
  fκ(u) = ∫( ∇ₙϕd*(u))dΓd1 
  # fκ(u) = ∫( 0*(u))dΓd1 
  Fκ = assemble_vector(fκ, V_Γκ)
  
   
  M_wet, K_wet, Mϕ = mat_LHS(ω_opt)
  F1 = im .* ω_opt .* C12 * (Mϕ \ Fϕ)
  F2 = -im .* ω_opt .* (C12 * (Mϕ \ (C23*(K33 \ Fκ))))
  # F2_2 = -im .* ω_opt .* (C12 * (Mϕ \ (C23*(K33 \ Fκ2))))
  Φ = hcat(dfWet.V...)
  
  M_mod_wet = Φ' * (-ω_opt^2 .* M_wet) * Φ
  K_mod_wet = Φ' * K_wet * Φ
  mod_F = Φ' * (F1 + F2)
  # mod_F = Φ' * (F1)
  mod_sol = (M_mod_wet + K_mod_wet) \ mod_F
  @show mod_sol

  Karperaki_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Karperaki","Karperaki_w2_38.csv"); header=false))
  Zhao_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Zhao","Zhao_fig5b_tp=0.038.csv"); header=false))
  x_karperaki = Karperaki_5b_38[:,1]
  η_karperaki = Karperaki_5b_38[:,2]
  x_zhao = Zhao_5b_38[:,1]
  η_zhao = Zhao_5b_38[:,2]

  nx_modeshape = size(M_wet,1)
    
  # η_sum_test = sum(mod_sol[j] * dfWet.V[j] for j in 1:5)


  for i = 1:10
    n_modes = i
    η_sum = sum(mod_sol[j] * dfWet.V[j] for j in 1:n_modes)
    for k = 1:n_valtype
      type = value_type[k]

      x, η, x_norm = plot_mode(V_Γη, η_sum, loc_Γₗ[1], loc_Γᵣ[1],type)
      xs = x .- loc_Γₗ[1]  # Shift x to start from 0
      p=plot(xs, (η)./η₀ , label="ηₕ from wet superposition", line=(:red, :solid, 3))
      # p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
      # plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
      # plot!(xs, abs.(η)./η₀ , label="ηₕ from wet superposition", line=(:red, :solid, 3))
      xlabel!("x")
      ylabel!("|η|/κ₀")
      title!("Surface elevation with $n_modes wet modes contribution
      - $type solution")
      # ylims!(0,1.5)
      display(p)
    end
  end
  plot()

  nModes = 1:1:nωₙ
  plot(nModes, abs.(mod_sol), xticks=nModes, xlabel="Mode number", ylabel="|pₙ|", title="Modal amplitudes solution")

  ## Print and Save Output
  # --------------------Start--------------------
  # @show dfDry  
  # @show dfWet

  # data_modal = Dict(
  #   "Beam_params" => Beam_params,
  #   "dfDry" => dfDry,
  #   "dfWet" => dfWet,
  #   "M_mod_dry" => modal_mass,
  #   "K_mod_dry" => modal_stiffness,
  #   "mod_F" => mod_F,
  #   "M11" => M11,
  #   "K11" => K11,
  #   "K11Dry" => K11Dry
  # )
  # # data_symbolic = Dict(Symbol(k) => v for (k, v) in data_modal)
  
  # save(datafile*name*"_wetmodes.jld2", data_modal)
#   # ---------------------End---------------------
 
#  return (data_modal)
# end  

# end
