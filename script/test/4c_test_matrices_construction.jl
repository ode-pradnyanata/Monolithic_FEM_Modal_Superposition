#=
    - EXTRACT THE OUTPUT FROM MODAL ANALYSIS (ωn and Φn) 
    - CONSTRUCT THE PHYSICAL MATRICES
    - CONVERT INTO MODAL MATRICES 
=#

#=
  This script will simplify the Mindlin beam model 
  without joint and spring attachment
=#

module Modal_Matrices 

# include("0_beam_params.jl")
# case = "DRY"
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
using DataFrames

export solve_dispersion, Modal_params, run_modal_matrices
# export run_Modal, collect_results

# -------------------------------------------------------------
#   1  --------------------------------------------------------
# -------------------------------------------------------------

# function collect_results(path::AbstractString)
#   files = filter(f->endswith(f, ".jld2"), readdir(path))
#   results = Vector{Dict{Symbol,Any}}()
#   for f in sort(files)
#     file = joinpath(path, f)
#     obj = JLD2.load(file)      # loads dictionary saved by DrWatson.save
#     dict_sym = Dict(Symbol(k) => v for (k,v) in obj)   # convert keys to Symbols
#     dict_sym[:__file__] = f
#     push!(results, dict_sym)
#   end
#   return results
# end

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
function run_modal_matrices(params::Beam_params, params_mod::Modal_params, case) 
  # Unpack input parameters
  @unpack name, ny, order, vtk_output, kr, ks, ks2, hₚ, H, k_opt, ω_opt, v_pto, T₀, h, cλ, Lb, ε, J = params        # for running
  @unpack nωₙ, αRelax, maxIter, ωn_guess = params_mod

  # @unpack name, ny, order, vtk_output, kr, ks, ks2, hₚ, H, k_opt, ω_opt, v_pto, T₀, h, cλ, Lb, ε, J = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="ModalCase")        # for debugging
  # @unpack nωₙ, αRelax, maxIter, ωn_guess = Modal_params(nωₙ=10) # for debugging

  case_type = ["DRY", "WET", "WARMUP"]
  if case in case_type
    println("[MSG] "*case*" case is selected")
  else
    error("Case input is invalid. 
       Type => \"DRY\", \"WET\" or \"WARMUP\"")
  end

  # if case == "WARMUP"       # Overwrite for coarser analysis
  #   order = 2              
  #   h = 0.5                 # mesh size
  # end

  # Fixed parameters
  # Lb = 40                     # [Michele] plate length 
  E  = 103 * 1e6                # [C. Zhao] young modulus [Pa]
  νₚ = 0.3                       # [C. Zhao] poisson ratio
  G  =  E / (2*(1+νₚ))  
  # EI = 6.9 * 10^4               # [Michele] flexural rigidity
  EI = E * hₚ^3 / (12*(1-νₚ^2))   # [C. Zhao] flexural rigidity
  C = ε * G * hₚ                 # [C. Zhao] shear rigidity - c⋅GA, → ∞ for EB beam theory
  # β = 0.2
  # α = 0.249
   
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
  # η₀ = 1.0                  # [Michele] wave amplitude
  η₀ = 0.01                  # [Zhao] wave amplitude  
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
 
  Γf_to_Γ = findall(!,Γb_to_Γ_mask .| Γd1_to_Γ_mask .| Γd2_to_Γ_mask)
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
  
  # Weak form
  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)
  ∇ₓ(ϕ) = ∇(ϕ)⋅VectorValue(1.0,0.0)
  # 
  # ==============================================
  # ==============================================
  # STEP 1: MODAL ANALYSIS
  ## Weak form: Constant matrices

  # From git repository
  # --------------------Start--------------------

  # # m11(η,v) = ∫( m_ρ*v*η )dΓb
  # m11(η,v) = ∫( d₀*v*η )dΓb
  # c12(ϕ,v) = ∫( v*ϕ )dΓb
  # c21(η,w) = ∫(-w*η )dΓb

  # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot

  # # c23(κ,w) = ∫( -w*κ )dΓfs 
  # # c32(ϕ,u) = ∫( u*ϕ )dΓfs 
  # c23(κ,w) = ∫( -w*κ )dΓκ 
  # c32(ϕ,u) = ∫( u*ϕ )dΓκ 


  # k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
  #            ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #               γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
  #               ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
  #                  γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  # k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ

  # # k33(κ,u) = ∫( u*g*κ )dΓfs  
  # k33(κ,u) = ∫( u*g*κ )dΓκ
  
  # l1(v) = ∫( 0*v )dΓb
  # l2(w) = ∫( 0*w )dΩ
  # # l3(u) = ∫( 0*u )dΓfs 
  # l3(u) = ∫( 0*u )dΓκ

  # println("[MSG] Done Weak form")

  # M11 = get_matrix(AffineFEOperator( m11, l1, U_Γη, V_Γη ))
  
  # C12 = get_matrix(AffineFEOperator( c12, l1, U_Ω, V_Γη ))
  # C21 = get_matrix(AffineFEOperator( c21, l2, U_Γη, V_Ω ))
  # C22_tmp = get_matrix(AffineFEOperator( c22_tmp, l2, U_Ω, V_Ω ))
  # C23 = get_matrix(AffineFEOperator( c23, l2, U_Γκ, V_Ω ))
  # C32 = get_matrix(AffineFEOperator( c32, l3, U_Ω, V_Γκ ))

  # K11 = get_matrix(AffineFEOperator( k11, l1, U_Γη, V_Γη ))
  # K11Dry = get_matrix(AffineFEOperator( k11Dry, l1, U_Γη, V_Γη ))
  # K22 = get_matrix(AffineFEOperator( k22, l2, U_Ω, V_Ω ))
  # K33 = get_matrix(AffineFEOperator( k33, l3, U_Γκ, V_Γκ ))  
 
  
  # # Eliminate η equation
  # (Matrix(K33) \ C32)
  # M22 = - C23 * (Matrix(K33) \ C32)
  # println("[MSG] Done Global matrices")  

  # ----------------------End---------------------


  # ==============================================
  # [Updated] formulation based on beam weak form  
  # --------------------Start--------------------
  println("[MSG] Weak formulation...")
  t0 = @elapsed begin
  # m11(η,v) = ∫( m_ρ*v*η )dΓb
  m11(η,v) = ∫( d₀*v*η )dΓb
  k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
             ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
                γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
                ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
                   γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
  c12(ϕ,v) = ∫( v*ϕ )dΓb

  #=
    αₕ = -im*ω/g * (1-βₕ)/βₕ
    αf = 1/g * (1-βₕ)/βₕ

    μ₂ᵢₙ(x) = μ₁ᵢₙ(x)*k
    μ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)*k
    kμ₂ᵢₙ(x) = μ₁ᵢₙ(x)
    kμ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)
    

    xXXf -> function of wave frequency ω ( divided by -im*ω )
    xXXk -> function of wave number k
    These are separated for non-linear eigenvalue analysis
    ~ ONLY FOR MODAL ANALYSIS ~ 
  =#

  # Overwriting the coefficient to eliminate wave frequency ω and number k
  αf = ( 1/g * (1-βₕ)/βₕ )
  kμ₂ᵢₙ(x) = μ₁ᵢₙ(x)
  kμ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)
  
  # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot
  c21(η,w) = ∫( w*η )dΓb
  k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ 
  k22f1(ϕ,w) = ∫( μ₁ᵢₙ*(αf*w)*∇ₙ(ϕ) )dΓd1 + ∫( μ₁ₒᵤₜ*(αf*w)*∇ₙ(ϕ) )dΓd2            # _ * (-im*ω)
  k22f2(ϕ,w) = ∫( βₕ*(αf*w)*ϕ )dΓfs + ∫( βₕ*(αf*w)*ϕ )dΓd1 + ∫( βₕ*(αf*w)*ϕ )dΓd2  # _ * (-im*ω)²
             
  c23f(κ,w) = ∫( (-1)*w*κ )dΓfs + ∫( (-1)*w*κ )dΓd1 + ∫( (-1)*w*κ )dΓd2 +
              ∫( βₕ*(αf*w)*g*κ)dΓfs + ∫( βₕ*(αf*w)*g*κ )dΓd1 + ∫( βₕ*(αf*w)*g*κ )dΓd2
  c23k(κ,w) =  ∫( kμ₂ᵢₙ*w*κ*(-1) )dΓd1 + ∫( kμ₂ₒᵤₜ*w*κ*(-1) )dΓd2

  c32(ϕ,u) = ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1 + ∫( μ₁ₒᵤₜ*(u)*∇ₙ(ϕ) )dΓd2 
  c32f(ϕ,u)= ∫( βₕ*(u)*ϕ )dΓfs + ∫( βₕ*(u)*ϕ )dΓd1 + ∫( βₕ*(u)*ϕ )dΓd2  
  k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1 + ∫( βₕ*(u)*g*κ )dΓd2  
  
  l1(v) = ∫( 0*v )dΓb
  l2(w) = ∫( 0*w )dΩ
  # l3(u) = ∫( 0*u )dΓfs 
  l3(u) = ∫( 0*u )dΓκ

  fη(v) = ∫( 0*v )dΓb
  fϕ(w) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(αₕ*w) )dΓd1   
  fκ(u) = ∫( ∇ₙϕd*(u)*(1))dΓd1 
  

  end
  
  println("[MSG] Done weak form - computed time $(round(t0, digits=2)) sec")
  println("[MSG] Matrices assembly...")
  t1 = @elapsed begin
#   M11 = get_matrix(AffineFEOperator( m11, l1, U_Γη, V_Γη ))
#   K11 = get_matrix(AffineFEOperator( k11, l1, U_Γη, V_Γη ))
#   K11Dry = get_matrix(AffineFEOperator( k11Dry, l1, U_Γη, V_Γη ))  
#   C12 = get_matrix(AffineFEOperator( c12, l1, U_Ω, V_Γη ))

#   C21 = get_matrix(AffineFEOperator( c21, l2, U_Γη, V_Ω ))
#   K22 = get_matrix(AffineFEOperator( k22, l2, U_Ω, V_Ω ))
#   K22f= get_matrix(AffineFEOperator( k22f, l2, U_Ω, V_Ω ))
#   C23 = get_matrix(AffineFEOperator( c23, l2, U_Γκ, V_Ω ))
#   C23f= get_matrix(AffineFEOperator( c23f, l2, U_Γκ, V_Ω ))

#   C32 = get_matrix(AffineFEOperator( c32, l3, U_Ω, V_Γκ ))
#   C32f= get_matrix(AffineFEOperator( c32f, l3, U_Ω, V_Γκ ))
#   K33 = get_matrix(AffineFEOperator( k33, l3, U_Γκ, V_Γκ ))  
  
  M11 = assemble_matrix( m11, U_Γη, V_Γη )
  K11 = assemble_matrix( k11, U_Γη, V_Γη )
  K11Dry = assemble_matrix( k11Dry, U_Γη, V_Γη )  
  C12 = assemble_matrix( c12, U_Ω, V_Γη )

  C21  = assemble_matrix( c21, U_Γη, V_Ω )
  K22  = assemble_matrix( k22, U_Ω, V_Ω )
  K22f1= assemble_matrix( k22f1, U_Ω, V_Ω )
  K22f2= assemble_matrix( k22f2, U_Ω, V_Ω )
  C23f = assemble_matrix( c23f, U_Γκ, V_Ω )
  C23k = assemble_matrix( c23k, U_Γκ, V_Ω )

  C32 = assemble_matrix( c32,  U_Ω, V_Γκ )
  C32f= assemble_matrix( c32f, U_Ω, V_Γκ )
  K33 = assemble_matrix( k33, U_Γκ, V_Γκ ) 

  Fη = assemble_vector(fη, V_Γη)
  Fϕ = assemble_vector(fϕ, V_Ω)
  Fκ = assemble_vector(fκ, V_Γκ)
 
  # Eliminate η equation
#   M22 = - C23 * (Matrix(K33) \ C32)
  end
  println("[MSG] Done Global matrices - computed time $(round(t1, digits=2)) sec")
  
  # ----------------------End---------------------
##
  ## EXTRACT MODAL ANALYSIS SOLUTIONS
  println("[MSG] Extracting Modal Solution...")
  path_modes = datadir(name)
  if case == "WARMUP"
    file_modes = "$name"*"_modesdata_"*"$case"*".jld2"
  else 
    file_modes = "$name"*"_modesdata.jld2"
  end
  isfile(joinpath(path_modes, file_modes)) || error("File is not available, run modal analysis first!")    
  obj = JLD2.load(joinpath(path_modes, file_modes))      # loads dictionary saved by DrWatson.save;
  df = DataFrame(obj)

  # Extracting modal analysis result
  result_dry = df.dfDry
  result_wet = df.dfWet
  # ω_Wet = (result_wet[1][:,1])
  # ω_Dry = (result_dry[1][:,1])
  V_Dry = (result_dry[1][:,2])
  V_Wet = (result_wet[1][:,2])
  x_modes = range(1, size(V_Dry[1],1), step=1)
  nx_modeshape = length(x_modes)

  # [Updated] formulation based on matrix derivation 
  function Added_Mass(ω_wave, k_wave)
    # H0 = H              # water depth
    ω = ω_wave
    k = k_wave
    # k = solve_dispersion(H0, ω)[1]      # [Update]
    λ = 2π/k
    @show λ
    println("[MSG] Caclulating added mass for wave with ω = ", ω)
    
    # # Easy implementation : Very slow 3s per call
    # Mϕ = -ω^2 * M22 - im*k*C22_tmp + K22
    # Sol = C12 * (Mϕ \ C21)  # This is the slow step

    # Faster implementation : 0.5s per call
    # α = ComplexF64(-ω^2)
    # α = 1.0                    # The constant has been included in the integration 
    α = ComplexF64(-im*ω)
    # β = ComplexF64(-im*k)
    β = ComplexF64(k)

    # Mϕ = (α .* M22) .+ (β .* C22_tmp) .+ K22
    # M22 = - (C23 + α.*C23f) * (Matrix(K33 + α.*K33f) \ (C32 + α.*C32f))
    C23_total = α.*C23f .+ β.*C23k
    C32_total = C32 + α.*C32f
    M22 = - (C23_total) * ( Matrix(K33) \ (C32_total))
    K22_total = K22 + α.*K22f1 + (α^2).*K22f2

    # Mϕ = (α .* M22) .+ K22
    Mϕ = M22 .+ K22_total
    Sol = C12 * (Mϕ \ Matrix(C21))

    println("[MSG] Added Mass [A] Computed")
    # Version 1: Works, Complex Valued
    MTot = M11 + Sol
    A_ω = Sol 
    # KTot = K11
    return (MTot, A_ω, Mϕ)    
  end
  
  # ---------------------End---------------------
# #

  ## Modal Matrices Assembly
  # --------------------Start--------------------
  println("[MSG] Assembly Modal Matrices...")    
  t2 = @elapsed begin
  Φw = hcat(V_Wet...)
  Φd = hcat(V_Dry...)
  
  ~, A_ω, Mϕ = Added_Mass(ω_opt, k_opt)
  
  C23_tot = (-im*ω).*C23f .+ (k).*C23k
  F1 = Fη 
  F2 = im .* ω_opt .* C12 * (Mϕ \ Fϕ)
  F3 = -im .* ω_opt .* (C12 * (Mϕ \ ( C23_tot * (K33 \ Fκ))))
  Ftot = F1 + F2 + F3

#   case = "DRY"
  if case == "DRY"
    Φ = Φd
    # K_mat = K11Dry
    K_mat = K11                 # This is to keep the full weak formulation
  elseif case == "WET"
    Φ = Φw
    K_mat = K11
  elseif case == "WARMUP"       # Use dry mode for warmup
    Φ = Φd
    K_mat = K11    
  end
  
  M_mod = Φ' * M11 * Φ
  A_mod = Φ' * A_ω * Φ
  A_mod_re = real.(A_mod)
  A_mod_im = imag(A_mod)
  K_mod = Φ' * K_mat * Φ
  F_mod = Φ' * Ftot 
  end
# #
  println("[MSG] Done Modal matrices assembly - computed time $(round(t2, digits=2)) sec")
  # ---------------------End---------------------

  

  # --------------------Start--------------------
  # Reconstruct physical mode shape Φ coordinate from DOF-level (DOF → Phys)
  # probe_points = [VectorValue(x, H) for x in range(xb₀, xb₁, length=5)]
  xs = (range(xb₀, xb₁, length=nx_modeshape)) 
  pts = [VectorValue(x, H) for x in xs]
  

  # Evaluate each mode individually at pts → Vector{Vector{ComplexF64}}, one per mode
  Φ_interp = [(FEFunction(V_Γη, Φ[:,n])) for n in 1:nωₙ]
  Φ_sorted = [[Φ_interp[n](pt) for pt in pts] for n in 1:nωₙ]   # nωₙ × length(pts)
  xs_norm  = xs .- xb₀

  # η_interp = [(FEFunction(V_Γη, η_modes[:,n])) for n in 1:nωₙ]
  # η_sorted = [[Φ_interp[n](pt) for pt in pts] for n in 1:nωₙ]   # nωₙ × length(pts)
  # plot(xs, real.(Φ_sorted[10]), ylims=(-1,1))

  
  #----------------------------------

  # abs.(η_modes[:,1])

  # Φ_sort = zeros(nx_modeshape, nωₙ)
  # η_sort = zeros(nx_modeshape, nωₙ)
  # x_beam = LinRange(xb₀, xb₁, nx_modeshape)
  # pts    = [Point(x, 0.0) for x in x_beam]
  # for i = 1:nωₙ
  #   # Φ_mode = FEFunction(V_Γη, Φ[:,i])
  #   # Φ_sort[:,i] =  Φ_mode.(pts)
    
  #   η_modes_func = FEFunction(V_Γη, (η_modes[:,i]))
  #   η_sort[:,i] =  abs.(η_modes_func.(pts))
  # end
  
  # ---------------------End---------------------

  ## Print and Save Output
  # --------------------Start--------------------

  modal_matrices = Dict(
    :M_mod => M_mod,
    :A_mod => A_mod,
    :K_mod => K_mod,
    :F_mod => F_mod,
    :Φ => Φ,
    :xs => xs_norm,
    :Φ_sort => Φ_sorted
  )
  # data_symbolic = Dict(Symbol(k) => v for (k, v) in data_modal)
  
  save(datafile*name*"_ModalMatrices_"*case*".jld2", modal_matrices)
  # ---------------------End---------------------
  
  println("[MSG] Done!")
  println("[MSG] Results saved to ", datafile*name*"_ModalMatrices_"*case*".jld2")    

  return (modal_matrices)

end  

end

# ---------------------------------------------
# [A1] MODAL SUPERPOSITION MATRICES
# ---------------------------------------------
# --------------------Start--------------------

  # LHS = (-ω_opt^2).*(M_mod + A_mod) + K_mod
  # LHS_phy = (-ω_opt^2).*(M11 + A_ω) + K11

  # η_phy = LHS_phy \ Ftot
  # p_amplitude = LHS \ F_mod
  # # η_modes = p_amplitude' .* hcat(Φ_sort...)

  # η_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
  # for i = 1:nωₙ
  #   # η_modes[:,i] = p_amplitude[i] .* Φ[:,i]
  #   η_modes[:,i] = p_amplitude[i] .* hcat(Φ_sorted...)[:,i]
  # end
  
  # η_vect =  collect(eachcol(η_modes))

  # # η_interp = [(FEFunction(V_Γη, η_modes[:,n])) for n in 1:nωₙ]
  # # η_sorted = [[η_interp[n](pt) for pt in pts] for n in 1:nωₙ]  
  # # η_vect =  η_sorted

  # η_phy_interp = FEFunction(V_Γη, η_phy)
  # η_phy_sorted = η_phy_interp(pts)  

  # Karperaki_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Karperaki","Karperaki_w2_38.csv"); header=false))
  # Zhao_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Zhao","Zhao_fig5b_tp=0.038.csv"); header=false))
  # x_karperaki = Karperaki_5b_38[:,1]
  # η_karperaki = Karperaki_5b_38[:,2]
  # x_zhao = Zhao_5b_38[:,1]
  # η_zhao = Zhao_5b_38[:,2]

  # plot((1:1:nωₙ), abs.(p_amplitude))
  
  # for i = 1:nωₙ
  #   n_modes = i
  #   η_sum = sum(η_vect[1:n_modes])
  #   p = plot(xs_norm, abs.(η_sum)./η₀ , label="ηₕ from superposition", line=(:red, :solid, 3))
  #   plot!(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
  #   plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
  #   plot!(xs_norm, abs.(η_phy_sorted)./η₀, line=(:magenta, :dash, 3) )
  #   xlabel!("x")
  #   ylabel!("|η|/κ₀")
  #   title!("Surface elevation with $n_modes dry modes contribution
  #   Integration method")
  #   ylims!(0,1.5)
  #   display(p)
  # end

# ---------------------End---------------------

# #
# ---------------------------------------------
# [A2] ADDED MASS CONTRIBUTION EFFECT - STUDY
# ---------------------------------------------
# --------------------Start--------------------
# We evaluate the added mass effect start from the low frequency wave
# with wavelength ~ 4 Lb

# contr_λ = 4*Lb
# contr_k = 2π/cont_λ
# contr_ω = round(sqrt(g*cont_k*tanh(cont_k*H)), digits=1)

# ω_range1 = contr_ω:0.05:2
# ω_range2 = 2.1:0.1:6
# ω_range = vcat(collect(ω_range1), collect(ω_range2))

# nω_range = length(ω_range)
# Added_mass_mod_amp = zeros(ComplexF64, nω_range, nωₙ)
# Total_mass_mod_amp = zeros(ComplexF64, nω_range, nωₙ)
# Mass_mod_amp = zeros(ComplexF64, nω_range, nωₙ)
# for i = 1:nω_range
#   k_tmp = solve_dispersion(ω_range[i], H)
#   Mtot, A, ~ = Added_Mass(ω_range[i], k_tmp)
#   for j = 1:nωₙ 
#       # Mass_mod_amp[i,j]       = Φd[:,j]' * (-ω_opt^2 .* M11)  * Φd[:,j]  
#       # Added_mass_mod_amp[i,j] = Φd[:,j]' * (-ω_opt^2 .* A)    * Φd[:,j]
#       # Total_mass_mod_amp[i,j] = Φd[:,j]' * (-ω_opt^2 .* Mtot) * Φd[:,j]             

#       Mass_mod_amp[i,j]       = Φw[:,j]' * (M11)  * Φw[:,j]  
#       Added_mass_mod_amp[i,j] = Φw[:,j]' * (A)    * Φw[:,j]
#       Total_mass_mod_amp[i,j] = Φw[:,j]' * (Mtot) * Φw[:,j]             
#     end
# end
# @show (Added_mass_mod_amp)
  
# for i =1:nωₙ
#   p = plot()
#   # for i = 1:nωₙ
#   A_mod_amp_re = real.(Added_mass_mod_amp[:,i])
#   A_mod_amp_im = imag.(Added_mass_mod_amp[:,i])
#   Mtot_mod_amp = Total_mass_mod_amp[:,i]
#   M_mod_amp_re = real.(Mass_mod_amp[:,i])
#   M_mod_amp_im = imag.(Mass_mod_amp[:,i])
#   plot!(ω_range, A_mod_amp_re, label="Added Mass contribution - real part", marker=(2))
#   plot!(ω_range, A_mod_amp_im, label="Added Mass contribution - imaginary part", marker=(2))
#   plot!(ω_range, M_mod_amp_re, label="Mass contribution - real part")
#   plot!(ω_range, M_mod_amp_im, label="Mass contribution - imaginary part")
#   title!("Added Mass Contribution Wet Modes
#   Mode $i")
#   ylims!(-0.4,2.2)
#   yticks!(-0.2:0.2:2.2)
#   display(p)
# end

# --------------------End--------------------


# #
# ---------------------------------------------
# [A3] MASS PARTICIPATION FACTOR (MPF) - STUDY
# ---------------------------------------------
# --------------------Start--------------------
# Mtot, ~, ~ = Added_Mass(ω_opt, k_opt)

# D_mat = ones(nx_modeshape,1)
# cumulative_Meff_ratio = zeros(ComplexF64,nωₙ)

# MPF        = vcat([ Φ[:,i]' * M11 * D_mat  for i = 1:nωₙ ]...)
# Modal_mass = [ Φ[:,i]' * M11 * Φ[:,i] for i = 1:nωₙ ]
# Mass_Eff   = [ MPF[i]^2/Modal_mass[i] for i = 1:nωₙ ]

# Meff_total = sum(Mass_Eff)
# M_total    = (hₚ * Lb * ρ₀) / ρ
# ratio_Meff = Mass_Eff./Meff_total
# ratio_Meff_to_Mtot = [Mass_Eff[i]/M_total for i = 1:nωₙ]
# total_involved_mass = sum(ratio_Meff_to_Mtot)

# for i=1:nωₙ
#   if i == 1
#     cumulative_Meff_ratio[i] = ratio_Meff[i]
#   else
#     cumulative_Meff_ratio[i] = ratio_Meff[i] + cumulative_Meff_ratio[i-1] 
#   end
# end

# @show ratio_Meff
# @show cumulative_Meff_ratio
# plot(1:1:nωₙ, real.(MPF), marker=(2))

# MPF_data = DataFrame(
#   :Participation_Factors => real.(vec(MPF)),
#   :Effective_Mass => real.(Mass_Eff),
#   :Cumulative_Effective_Mass_Ratio => real.(cumulative_Meff_ratio),
#   :Ratio_Meff_to_Mtot => real.(ratio_Meff_to_Mtot)
# )

# --------------------End--------------------