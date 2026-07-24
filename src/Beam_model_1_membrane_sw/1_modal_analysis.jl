#=
  MINDLIN BEAM THEORY 
  without joint and spring attachments
=#

module Modal_Analysis 

# include("..//0_parameters.jl")
# case = "MODAL"

import Main.Beam_parameters: Beam_params, Modal_params

using Gridap
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.CellData
using Plots
using Parameters
using DataFrames
using Roots
using LinearAlgebra
using DrWatson

# using JLD2
# using CSV


export run_modal_analysis
# export run_Modal, collect_results, solve_dispersion,

# -------------------------------------------------------------
#   1  --------------------------------------------------------
# -------------------------------------------------------------


# -------------------------------------------------------------
#   2  --------------------------------------------------------
# -------------------------------------------------------------


# -------------------------------------------------------------
#   4  --------------------------------------------------------
# -------------------------------------------------------------

### The function is disabled for debuging, [FIXED] later
function run_modal_analysis(params::Beam_params, params_mod::Modal_params, case) 
  # Unpack input parameters
  @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = params        # for running
  @unpack nωₙ, αRelax, maxIter, ωn_guess = params_mod

  # @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto  = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="Check", ε = 1e32, J = 0.0)        # for debugging
  # @unpack nωₙ, αRelax, maxIter, ωn_guess = Modal_params(nωₙ=5) # for debugging

  case_type = ["MODAL", "WARMUP"]
  if case in case_type
    println("[MSG] "*case*" case is selected")
  else
    error("Case input is invalid. 
       Type => \"MODAL\" or \"WARMUP\"")
  end

  # Fixed parameters
  # Lb = 40                     # [Michele] plate length 
  # E  = 103 * 1e6                # [C. Zhao] young modulus [Pa]
  νₚ = 0.3                       # [C. Zhao] poisson ratio
  G  =  E / (2*(1+νₚ))  
  # EI = 6.9 * 10^4               # [Michele] flexural rigidity
  EI = E * hₚ^3 / (12*(1-νₚ^2))   # [C. Zhao] flexural rigidity
  C = ε * G * hₚ                 # [C. Zhao] shear rigidity - c⋅GA, → ∞ for EB beam theory
  # β = 0.2
  # α = 0.249
   
  # Physics
  g = 9.81
  ρw = 1025                     # seawater density
  ρ_ratio = 4.5455             # ρw/ρ₀ (water/plate density)
  # mass = 44.0                  # [Michele] plate mass (kg/m)
  # ρ₀ = mass/hₚ                  # [Michele] plate density
  # ρ₀ = ρw/ρ_ratio               # [C. Zhao] plate density
  mass = hₚ * ρ₀             # [C. Zhao] plate mass (kg/m)
  d₀ = mass / ρw
  Dᵨ = EI/ρw
  ksᵨ = ks / ρw                 # Mooring stiffness
  ks2ᵨ = ks2 / ρw 
  krᵨ = kr / ρw
  kr2ᵨ = kr2 / ρw
  vᵨ = v_pto/ρw                 # PTO damping coefficient 
  Tᵨ = T₀/ρw

  # wave properties
  k = k_opt
  λ = 2π / k
  ω = ω_opt
  # κ₀ = 1.0                  # [Michele] wave amplitude
  κ₀ = 0.01                  # [Zhao] wave amplitude  
  κᵢₙ(x) = κ₀*exp(im*k*x[1])
  ϕᵢₙ(x) = -im*(κ₀*ω/k)*(cosh(k*x[2]) / sinh(k*H))*exp(im*k*x[1])
  vᵢₙ(x) = (κ₀*ω)*(cosh(k*x[2]) / sinh(k*H))*exp(im*k*x[1])
  vzᵢₙ(x) = -im*ω*κ₀*exp(im*k*x[1])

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

  # Damping
  μ₀ = 2.5
  μ₁ᵢₙ(x) = μ₀*(1.0 - sin(π/2*(x[1])/Ld))
  μ₁ₒᵤₜ(x) = μ₀*(1.0 - cos(π/2*(x[1]-xdₒᵤₜ)/Ld))
  μ₂ᵢₙ(x) = μ₁ᵢₙ(x)*k
  μ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)*k
  ηd(x) = μ₂ᵢₙ(x)*κᵢₙ(x)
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
  # reffeᵩ= ReferenceFE(lagrangian,VectorValue{1,Float64},order-1)
  V_Ω = TestFESpace(Ω, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γκ = TestFESpace(Γκ, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γη = TestFESpace(Γη, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  # V_Γηᵩ = TestFESpace(Γη, reffeᵩ, conformity=:H1, vector_type=Vector{ComplexF64})
  U_Ω = TrialFESpace(V_Ω)
  U_Γκ = TrialFESpace(V_Γκ)
  U_Γη = TrialFESpace(V_Γη)
  # U_Γηᵩ = TrialFESpace(V_Γηᵩ)

  X = MultiFieldFESpace([U_Ω, U_Γκ, U_Γη])
  Y = MultiFieldFESpace([V_Ω, V_Γκ, V_Γη])

  A1 = Dᵨ
  A2 = (ρ₀*J*ω^2/ρw + Dᵨ*ρ₀*hₚ*ω^2/C - Dᵨ*ρw*g/C - Tᵨ) * (-1)
  A3 = ρ₀^2*J*hₚ*ω^4/(ρw*C) - ρ₀*hₚ*ω^2/ρw - ρ₀*g*J*ω^2/C + g
  A4 = (im*Dᵨ*ρw*ω/C) * (-1)
  A5 = im*ρ₀*J*ω^3/C - im*ω
 
  @show A1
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
  println("[MSG] Weak formulation...")
  t0 = @elapsed begin
  # m11(η,v) = ∫( m_ρ*v*η )dΓb
  m11(η,v) = ∫( (ρ₀*J/ρw + Dᵨ*ρ₀*hₚ/C) * (∇(v)⋅∇(η)))dΓb +    # _ * -ω^2 
             ∫( (ρ₀*hₚ/ρw + ρ₀*g*J/C) * (v*η))dΓb 
  s11(η,v) = ∫( (ρ₀^2*J*hₚ/(ρw*C)) * (v*η))dΓb                # _ * ω^4
  c12(ϕ,v) = ∫( v*ϕ )dΓb +                                    # _ * -im*ω
             ∫( ((Dᵨ*ρw/C) * ∇(v)⋅∇(ϕ)))dΓb 
  c12f2(ϕ,v)=  ∫( (ρ₀*J/C) * v*ϕ )dΓb                         # _ * (-im*ω)² = -ω^2 
  c21(η,w) = ∫( w*η )dΓb                                      # _ * im*ω

  k11w(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
              ∫( (Dᵨ*ρw*g/C + Tᵨ) * (∇(v)⋅∇(η)) )dΓb +
              ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
                γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb +
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓₗ  + 
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓᵣ
  k11d(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
              ∫( (Dᵨ*ρw*g/C + Tᵨ) * (∇(v)⋅∇(η)) )dΓb +
              ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
                γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb +
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓₗ  + 
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓᵣ
  
  k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ
  c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot
  # c23(κ,w) = ∫( -w*κ )dΓfs 
  # c32(ϕ,u) = ∫( u*ϕ )dΓfs 
  c23(κ,w) = ∫( -w*κ )dΓκ 
  c32(ϕ,u) = ∫( u*ϕ )dΓκ 

  # k33(κ,u) = ∫( u*g*κ )dΓfs  
  k33(κ,u) = ∫( u*g*κ )dΓκ
  
  l1(v) = ∫( 0*v )dΓb
  l2(w) = ∫( 0*w )dΩ
  # l3(u) = ∫( 0*u )dΓfs 
  l3(u) = ∫( 0*u )dΓκ
  end
  println("[MSG] Done weak form - computed time $(round(t0, digits=2)) sec")

  println("[MSG] Matrices assembly...")
  t1 = @elapsed begin
  M11 = get_matrix(AffineFEOperator( m11, l1, U_Γη, V_Γη ))
  S11 = get_matrix(AffineFEOperator( s11, l1, U_Γη, V_Γη ))

  C12 = get_matrix(AffineFEOperator( c12, l1, U_Ω, V_Γη ))
  C12f2= get_matrix(AffineFEOperator( c12f2, l1, U_Ω, V_Γη ))
  C21 = get_matrix(AffineFEOperator( c21, l2, U_Γη, V_Ω ))
  C22_tmp = get_matrix(AffineFEOperator( c22_tmp, l2, U_Ω, V_Ω ))
  C23 = get_matrix(AffineFEOperator( c23, l2, U_Γκ, V_Ω ))
  C32 = get_matrix(AffineFEOperator( c32, l3, U_Ω, V_Γκ ))

  K11w = get_matrix(AffineFEOperator( k11w, l1, U_Γη, V_Γη ))
  K11d = get_matrix(AffineFEOperator( k11d, l1, U_Γη, V_Γη ))
  K22 = get_matrix(AffineFEOperator( k22, l2, U_Ω, V_Ω ))
  K33 = get_matrix(AffineFEOperator( k33, l3, U_Γκ, V_Γκ ))  
 
  # Eliminate η equation
  M22 = - C23 * (Matrix(K33) \ C32)
  end
  println("[MSG] Done Global matrices - computed time $(round(t1, digits=2)) sec")

  # ----------------------End---------------------

# #
  # ==============================================
  # [Updated] formulation based on beam weak form  
  # --------------------Start--------------------
#   println("[MSG] Weak formulation...")
#   t0 = @elapsed begin
#   # m11(η,v) = ∫( m_ρ*v*η )dΓb
#   m11(η,v) = ∫( d₀*v*η )dΓb
#   k11(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb +
#              ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
#                 γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
#   k11Dry(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb +
#                 ∫( Dᵨ * (-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + 
#                    γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) )))dΛb
#   c12(ϕ,v) = ∫( v*ϕ )dΓb

#   #=
#     αₕ = -im*ω/g * (1-βₕ)/βₕ
#     αf = 1/g * (1-βₕ)/βₕ

#     μ₂ᵢₙ(x) = μ₁ᵢₙ(x)*k
#     μ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)*k
#     kμ₂ᵢₙ(x) = μ₁ᵢₙ(x)
#     kμ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)
    

#     xXXf -> function of wave frequency ω ( divided by -im*ω )
#     xXXk -> function of wave number k
#     These are separated for non-linear eigenvalue analysis
#     ~ ONLY FOR MODAL ANALYSIS ~ 
#   =#

#   # Overwriting the coefficient to eliminate wave frequency ω and number k
#   αf = ( 1/g * (1-βₕ)/βₕ )
#   kμ₂ᵢₙ(x) = μ₁ᵢₙ(x)
#   kμ₂ₒᵤₜ(x) = μ₁ₒᵤₜ(x)
  
#   # c22_tmp(ϕ,w) =  ∫( w * ϕ )dΓin + ∫( w * ϕ )dΓot
#   c21(η,w) = ∫( w*η )dΓb
#   k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ 
#   k22f1(ϕ,w) = ∫( μ₁ᵢₙ*(αf*w)*∇ₙ(ϕ) )dΓd1 + ∫( μ₁ₒᵤₜ*(αf*w)*∇ₙ(ϕ) )dΓd2            # _ * (-im*ω)
#   k22f2(ϕ,w) = ∫( βₕ*(αf*w)*ϕ )dΓfs + ∫( βₕ*(αf*w)*ϕ )dΓd1 + ∫( βₕ*(αf*w)*ϕ )dΓd2  # _ * (-im*ω)²
             
#   c23f(κ,w) = ∫( (-1)*w*κ )dΓfs + ∫( (-1)*w*κ )dΓd1 + ∫( (-1)*w*κ )dΓd2 +
#               ∫( βₕ*(αf*w)*g*κ)dΓfs + ∫( βₕ*(αf*w)*g*κ )dΓd1 + ∫( βₕ*(αf*w)*g*κ )dΓd2
#   c23k(κ,w) =  ∫( kμ₂ᵢₙ*w*κ*(-1) )dΓd1 + ∫( kμ₂ₒᵤₜ*w*κ*(-1) )dΓd2

#   c32(ϕ,u) = ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1 + ∫( μ₁ₒᵤₜ*(u)*∇ₙ(ϕ) )dΓd2 
#   c32f(ϕ,u)= ∫( βₕ*(u)*ϕ )dΓfs + ∫( βₕ*(u)*ϕ )dΓd1 + ∫( βₕ*(u)*ϕ )dΓd2  
#   k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1 + ∫( βₕ*(u)*g*κ )dΓd2  
  
#   l1(v) = ∫( 0*v )dΓb
#   l2(w) = ∫( 0*w )dΩ
#   # l3(u) = ∫( 0*u )dΓfs 
#   l3(u) = ∫( 0*u )dΓκ

#   end

#   println("[MSG] Done weak form - computed time $(round(t0, digits=2)) sec")
#   println("[MSG] Matrices assembly...")
#   t1 = @elapsed begin

#   # M11 = get_matrix(AffineFEOperator( m11, l1, U_Γη, V_Γη ))
#   # K11 = get_matrix(AffineFEOperator( k11, l1, U_Γη, V_Γη ))
#   # K11Dry = get_matrix(AffineFEOperator( k11Dry, l1, U_Γη, V_Γη ))  
#   # C12 = get_matrix(AffineFEOperator( c12, l1, U_Ω, V_Γη ))

#   # C21 = get_matrix(AffineFEOperator( c21, l2, U_Γη, V_Ω ))
#   # K22 = get_matrix(AffineFEOperator( k22, l2, U_Ω, V_Ω ))
#   # K22f= get_matrix(AffineFEOperator( k22f, l2, U_Ω, V_Ω ))
#   # C23 = get_matrix(AffineFEOperator( c23, l2, U_Γκ, V_Ω ))
#   # C23f= get_matrix(AffineFEOperator( c23f, l2, U_Γκ, V_Ω ))

#   # C32 = get_matrix(AffineFEOperator( c32, l3, U_Ω, V_Γκ ))
#   # C32f= get_matrix(AffineFEOperator( c32f, l3, U_Ω, V_Γκ ))
#   # K33 = get_matrix(AffineFEOperator( k33, l3, U_Γκ, V_Γκ ))  

#   M11 = assemble_matrix( m11, U_Γη, V_Γη )
#   K11 = assemble_matrix( k11, U_Γη, V_Γη )
#   K11Dry = assemble_matrix( k11Dry, U_Γη, V_Γη )  
#   C12 = assemble_matrix( c12, U_Ω, V_Γη )

#   C21  = assemble_matrix( c21, U_Γη, V_Ω )
#   K22  = assemble_matrix( k22, U_Ω, V_Ω )
#   K22f1= assemble_matrix( k22f1, U_Ω, V_Ω )
#   K22f2= assemble_matrix( k22f2, U_Ω, V_Ω )
#   C23f = assemble_matrix( c23f, U_Γκ, V_Ω )
#   C23k = assemble_matrix( c23k, U_Γκ, V_Ω )

#   C32 = assemble_matrix( c32,  U_Ω, V_Γκ )
#   C32f= assemble_matrix( c32f, U_Ω, V_Γκ )
#   K33 = assemble_matrix( k33, U_Γκ, V_Γκ ) 
 
#   # Eliminate η equation
# #   M22 = - C23 * (Matrix(K33) \ C32)
#   end
#   println("[MSG] Done Global matrices - computed time $(round(t1, digits=2)) sec")
  
  # ----------------------End---------------------

  ## DRY NATURAL FREQUENCIES
  # --------------------Start--------------------
  println("[MSG] Run DRY eigenvalue analysis...")
  t2 = @elapsed begin
  function run_dry_analysis_QEP()
  # Solved using generalised eigenvalue problem
    sz = size(M11,1)

    # S11 is the coefficient of the ω⁴ (quadratic) term. For near-membrane
    # cases (E, J ≈ 0) it is analytically ~0, which makes the (2,2) block of
    # BFull below numerically singular and the 2n×2n linearised pencil
    # (AFull,BFull) catastrophically ill-conditioned (cond ~1e24), producing
    # garbage eigenpairs for every mode - not just the ω⁴ one. When S11 is
    # negligible, solve the true (linear) generalised eigenproblem
    # K11d*Φ = λ*M11*Φ directly on the well-conditioned n×n matrices instead.
    if norm(S11) < 1e-6 * max(norm(M11), 1.0)
      λDry, VDry = LinearAlgebra.eigen(Matrix(K11d), Matrix(M11))

      idx_all = sortperm(real.(λDry))
      λDry = λDry[idx_all]
      VDry = VDry[:, idx_all]

      # K11d,M11 are numerically Hermitian, so eigen returns real λ - the
      # rigid-body mode lands at a tiny negative value (roundoff around the
      # true λ=0) rather than exactly 0, so sqrt must accept complex input
      ωn_dry = sqrt.(Complex.(λDry[1:nωₙ]))
      da_V_dry = [ ComplexF64.(VDry[:,i]) for i in [1:nωₙ;] ]
    else
      AFull = [ zeros(sz, sz)  I(sz);
                -K11d          M11 ]
      BFull = [ I(sz)          zeros(sz, sz);
                zeros(sz, sz)  S11 ]

      AFull = Matrix(AFull)
      BFull = Matrix(BFull)
      λDry, VDry = LinearAlgebra.eigen(AFull, BFull)

      # eigen(A,B) on a non-symmetric pencil (LAPACK ggev/QZ) does NOT return
      # eigenvalues in sorted order - sort the FULL spectrum before truncating,
      # otherwise the first nωₙ entries can be arbitrary (including spurious
      # near-infinite eigenvalues from the near-singular S11 block)
      idx_all = sortperm(real.(λDry))
      λDry = λDry[idx_all]
      VDry = VDry[:, idx_all]

      ωn_dry = sqrt.(λDry[1:nωₙ])
      da_V_dry = [ VDry[1:sz,i] for i in [1:nωₙ;] ]         # sort the first half of the eigenvector, which is the Φ component
    end

    idx = sortperm(real.(ωn_dry))
    ωn_dry = ωn_dry[idx]
    da_V_dry = da_V_dry[idx]

    # QEP validation
    maxval = zeros(nωₙ)
    for i in 1:nωₙ
      Φd = da_V_dry[i]
      val = (-ωn_dry[i]^2 * (M11) + K11d + ωn_dry[i]^4 * S11) * Φd
      maxval[i] = maximum(abs.(val)) 
    end
    @show maxval
    @show maximum(abs.(maxval))  
    if maximum(abs.(maxval)) > 1e-6
      error("Dry eigenvalue analysis failed, maxval = ", maximum(abs.(maxval)))
    else
      println("[MSG] Dry eigenvalue analysis passed, maxval = ", maximum(abs.(maxval)))
    end

    cache = (ωn_dry, da_V_dry) 
    # return ωn_dry, da_V_dry 
  end

  function run_dry_analysis() # XX XX
    λDry, VDry = LinearAlgebra.eigen(M11\Matrix(K11Dry))
    ωn_dry = sqrt.(λDry[1:nωₙ])
    da_V_dry = [ VDry[:,i] for i in [1:nωₙ;] ]

    idx = sortperm(real.(ωn_dry))
    ωn_dry = ωn_dry[idx]
    da_V_dry = da_V_dry[idx]

    cache = (ωn_dry, da_V_dry) 
  end

  cache = run_dry_analysis_QEP();
  dfDry = DataFrame(
    ωn = cache[1],
    V = cache[2]
  )
  # modal_mass = cache[4]
  # modal_stiffness = cache[5]
  # @show modal_mass
  # @show modal_stiffness
  # @show dfDry
  end
  println("[MSG] Done Dry eigenvalue analysis - computed time $(round(t2, digits=2)) sec")
  # ---------------------End---------------------
  

  ## WET NATURAL FREQUENCIES  
  # ===================================================
  # [Updated] Add dispersion function since dispersionRelAng is not found\
  println("[MSG] Run WET eigenvalue analysis - Non linear problem...")
  function solve_dispersion(H0, ω)
    if ω < 0
      msg = error("solve_dispersion: ω must be non-negative, ω = ", ω)
    end
    if ω == 0
      # msg = "solve_dispersion: ω=0 returns k=0\n"
      return 0.0
    end
    if ω > 0
      f(k) = ω^2 - g * k * tanh(k * H0)
      k_initial = ω^2 / g       # Initial guess for k - Deep water approximation plus small offset
      k_solution = find_zero(f, k_initial, Order2())
      # msg = "solve_dispersion: ω=$(ω), H0=$(H0) => k=$(k_solution)\n"
      return k_solution
    end
  end
  
  ## Nonlinear System
  # --------------------Start--------------------

  function run_wet_freq(ω)
    """
    Run one iteration of the frequency calculation
    Here ω is Real
    """
    H0 = H              # water depth
    if (ω isa Complex)
      error("ω should be Real, but got Complex ω = ", ω)    
    end

    # k = dispersionRelAng(H0, ω; msg=false)
    k = solve_dispersion(H0, ω)      # [Update]
    
    # # Easy implementation : Very slow 3s per call
    # Mϕ = -ω^2 * M22 - im*k*C22_tmp + K22
    # Sol = C12 * (Mϕ \ C21)  # This is the slow step

    # Faster implementation : 0.5s per call
    α = ComplexF64(-ω^2)
    β = ComplexF64(-im*k)
    Mϕ = (α .* M22) .+ (β .* C22_tmp) .+ K22
    C12_tot = C12 + α .* C12f2
    Sol = C12_tot * (Mϕ \ Matrix(C21))

    MTot = M11 + Sol
    KTot = K11w
    STot = S11
  
    # Version 1: Works, Complex Valued    
    # AFull = MTot \ KTot    
    # λ, V = LinearAlgebra.eigen(AFull)

    
    # Version 2: QEP formulation    
    sz = size(M11,1)
    AFull = [ zeros(sz, sz)  I(sz);
              -KTot          MTot ]
    BFull = [ I(sz)          zeros(sz, sz);
              zeros(sz, sz)  STot ]

    AFull = Matrix(AFull)    
    BFull = Matrix(BFull)         
    λ, V = LinearAlgebra.eigen(AFull, BFull)

    ω_tmp = real.(sqrt.(λ))
    λ_idx = sortperm(abs.(ω_tmp))
    λ = λ[λ_idx]
    V = V[1:sz,λ_idx]
    @show ω_tmp[1:nωₙ]

    # cache = (MTot = MTot, K11 = K11)
    # return λ, V, cache    
    return λ, V
  end


  # [Updated] formulation based on matrix derivation 
  # function run_freq(ω)
  #   """
  #   Run one iteration of the frequency calculation
  #   Here ω is Real
  #   """
  #   H0 = H              # water depth
  #   if (ω isa Complex)
  #     error("ω should be Real, but got Complex ω = ", ω)    
  #   end

  #   # k = dispersionRelAng(H0, ω; msg=false)
  #   k = solve_dispersion(H0, ω)      # [Update]
  #   λ = 2π/k
  #   @show λ
    
  #   # # Easy implementation : Very slow 3s per call
  #   # Mϕ = -ω^2 * M22 - im*k*C22_tmp + K22
  #   # Sol = C12 * (Mϕ \ C21)  # This is the slow step

  #   # Faster implementation : 0.5s per call
  #   # α = ComplexF64(-ω^2)
  #   # α = 1.0                    # The constant has been included in the integration 
  #   α = ComplexF64(-im*ω)
  #   # β = ComplexF64(-im*k)
  #   β = ComplexF64(k)

  #   # Mϕ = (α .* M22) .+ (β .* C22_tmp) .+ K22
  #   # M22 = - (C23 + α.*C23f) * (Matrix(K33 + α.*K33f) \ (C32 + α.*C32f))
  #   C23_total = α.*C23f .+ β.*C23k
  #   C32_total = C32 + α.*C32f
  #   M22 = - (C23_total) * ( Matrix(K33) \ (C32_total))
  #   K22_total = K22 + α.*K22f1 + (α^2).*K22f2

  #   # Mϕ = (α .* M22) .+ K22
  #   Mϕ = M22 .+ K22_total
  #   Sol = C12 * (Mϕ \ Matrix(C21))

  #   # Version 1: Works, Complex Valued
  #   MTot = M11 + Sol
  #   KTot = K11

  #   AFull = MTot \ KTot
    
  #   λ, V = LinearAlgebra.eigen(AFull)

  #   ω_tmp = real.(sqrt.(λ))
  #   λ_idx = sortperm(abs.(ω_tmp))
  #   λ = λ[λ_idx]
  #   V = V[:,λ_idx]
  #   @show ω_tmp[1:nωₙ]

  #   cache = (MTot = MTot, K11 = K11)

  #   return λ, V, cache    
  # end
  # ---------------------End---------------------
# #

  ## Iterative Solution for each mode
  # --------------------Start--------------------
  println("[MSG] Starting iterative solution for wet natural frequencies")    
  t3 = @elapsed begin
  da_ωₙ = zeros(ComplexF64, nωₙ) 
  da_V = []
  # da_meff=[]
  # da_keff = []
  da_iter = zeros(Int, nωₙ)
  startIndex = 1


  for i in startIndex:nωₙ
  # for i in 3:3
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
      @show ωᵣ
      # λ, V, cache = run_wet_freq(ωᵣ)
      λ, V = run_wet_freq(ωᵣ)
      ωₒ = ω      

      # Version 1: Works, Complex Valued
      ωc = sqrt(λ[i])
      ω = real(ωc)      

      VMode = V[:,i]
      @show length(VMode)
  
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
  
    # Plot the eigenvalues for this mode iteration
    scatter(real.(λ), imag.(λ), label = "All Eigenvalues",
      title="Eigenvalues Mode $(i)", xlabel="Real(λ)", ylabel="Imag(λ)")
    scatter!([real.(λ[i])], [imag.(λ[i])], label = "Mode $(i)", 
      markersize=5, color=:red)    
    FIGSfile = "$datafile/Figs/"
    isdir(FIGSfile) || mkpath(FIGSfile)
    # isdir(filename*"_figs") || mkpath(filename*"_figs")
    savefig(FIGSfile*"Eigenvalues_mode_$(lpad(i, 3, '0')).png")

  end 
  closeall() #close plots
  dfWet = DataFrame(
    ωn = da_ωₙ,
    V = da_V,
    iter = da_iter
  ) 

  end
  println("[MSG] Done Wet eigenvalue analysis - computed time $(round(t3, digits=2)) sec")
  # ---------------------End---------------------
  
  ## Print and Save Output
  # --------------------Start--------------------  
  println("[MSG] Plotting mode shapes...")
  function plot_mode(V, evec, x_start, x_end; n_pts=nx_modeshape, normalize=false)
    # the number of n_pts can be increased for smoother plot.
    # It's only for plotting, the calculation uses the original raw order
    η_mode = FEFunction(V, evec)
    x_plot = LinRange(x_start, x_end, n_pts)
    pts    = [Point(x, H) for x in x_plot]
    η_vals = η_mode.(pts)
    
    if normalize
        η_vals ./= maximum(real.(η_vals))
    end
    
    x_plot_norm = LinRange(0, 1, n_pts)

    return x_plot, η_vals, x_plot_norm
  end

  # Plot all mode shapes
  FIGSfile = "$datafile/Figs/"
  isdir(FIGSfile) || mkpath(FIGSfile)
  V_Dry = dfDry.V
  V_Wet = dfWet.V
  x_modes = range(1, size(V_Dry[1],1), step=1)

  nx_modeshape = length(x_modes)
  V_dry_modes = zeros(ComplexF64, nx_modeshape, nωₙ)  
  for i = 1:nωₙ
    n_mode = i
    x, η, x_norm = plot_mode(V_Γη, V_Dry[n_mode], loc_Γₗ[1], loc_Γᵣ[1])
    p1 = plot(size=(600,400))
    plot!(x_norm, real.(η), xlabel="x/Lb", ylabel="η", title="Dry Mode Shape $n_mode",  line=(4), legend=false)
    # ylims!(-1.1,1.1)
    savefig(FIGSfile*"Dry_mode_shape_$(lpad(n_mode, 3, '0')).png")
    display(p1)
    V_dry_modes[:,i] = η 
  end
  V_dry_sorted = DataFrame(Φd_sort = collect(eachcol(V_dry_modes)))         # Turn into vector   

  V_wet_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
  xs = zeros(nx_modeshape)
  for i = 1:nωₙ
    n_mode = i
    x, η, x_norm = plot_mode(V_Γη, V_Wet[n_mode], loc_Γₗ[1], loc_Γᵣ[1])
    p1 = plot(size=(600,400))
    plot!(x_norm, real.(η), xlabel="x/Lb", ylabel="η", title="Wet Mode Shape $n_mode", line=(4), legend=false)
    # ylims!(-1.1,1.1)
    savefig(FIGSfile*"Wet_mode_shape_$(lpad(n_mode, 3, '0')).png")
    display(p1)
    V_wet_modes[:,i] = η 
    xs = x 
  end
  V_wet_sorted = DataFrame(Φw_sort = collect(eachcol(V_wet_modes)))
  xs = xs.- loc_Γₗ[1]
  x_coord = DataFrame(x_coord = collect(eachcol(xs)))
  # ---------------------End---------------------

  ## Print and Save Output
  # --------------------Start--------------------
  @show dfDry  
  @show dfWet

  data_modal = Dict(
    # "Beam_params" => Beam_params,
    "dfDry" => dfDry,
    "dfWet" => dfWet,
    "V_sort_dry" => V_dry_sorted,
    "V_sort_wet" => V_wet_sorted,
    "xs" => x_coord
  )
  
  if case == "WARMUP"
    filename = datafile*name*"_modesdata_"*case*".jld2" 
    save(filename, data_modal)
  elseif case =="MODAL"
    filename = datafile*name*"_modesdata.jld2"  
    save(filename, data_modal)
  else
    filename = datafile*name*"_modesdata.jld2"  
    save(filename, data_modal)
  end
  
  # ---------------------End---------------------
  
  println("[MSG] Done weak form - computed time $(round(t0, digits=2)) sec")
  println("[MSG] Done Global matrices - computed time $(round(t1, digits=2)) sec")
  println("[MSG] Done Dry eigenvalue analysis - computed time $(round(t2, digits=2)) sec")
  println("[MSG] Done Wet eigenvalue analysis - computed time $(round(t3, digits=2)) sec")
  println("[MSG] Results saved to ", filename)    
  return (data_modal)

end  

end
