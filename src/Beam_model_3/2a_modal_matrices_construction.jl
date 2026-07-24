#=
    - EXTRACT THE OUTPUT FROM MODAL ANALYSIS (ωn and Φn) 
    - CONSTRUCT THE PHYSICAL MATRICES
    - CONVERT INTO MODAL MATRICES 
=#

#=
  MODEL 3
  MINDLIN BEAM THEORY 
  with joint and spring attachments
=#

module Modal_Matrices 

# include("..//0_parameters.jl")
# case = "DRY"
import Main.Beam_parameters: Beam_params, Modal_params

using Gridap
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.CellData
using DrWatson
using DataFrames
using Printf
using Roots
using JLD2
# using Plots

# using Parameters
# using CSV
# using Roots
# using LinearAlgebra

export run_physical_matrices, run_modal_matrices
# export run_Modal, collect_results,  solve_dispersion, Modal_params, 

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
# function run_physical_matrices(params::Beam_params, params_mod::Modal_params, case) 
function run_physical_matrices(params::Beam_params, case) 
  # Unpack input parameters
  @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = params        # for running

  # @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="Check", ε = 1e32, J = 0.0)        # for debugging

  # Fixed parameters
  # Lb = 40                     # [Michele] plate length 
  # E  = 103 * 1e6                # [C. Zhao] young modulus [Pa]
  νₚ = 0.3                       # [C. Zhao] poisson ratio
  G  =  E / (2*(1+νₚ))  
  # EI = 6.9 * 10^4               # [Michele] flexural rigidity
  EI = E * hₚ^3 / (12*(1-νₚ^2))   # [C. Zhao] flexural rigidity
  C = ε * G * hₚ                 # [C. Zhao] shear rigidity - c⋅GA, → ∞ for EB beam theory
  βc = 0.65                       # The first beam length ratio
  # α = 0.249
   
  # Physics
  g = 9.81
  ρw = 1000                     # [C. Zhao / Michele] water density
  ρ_ratio = 4.5455             # ρw/ρ₀ (water/plate density)
  # mass = 44.0                  # [Michele] plate mass (kg/m)
  # ρ₀ = mass/hₚ                  # [Michele] plate density
  # ρ₀ = ρw/ρ_ratio               # [C. Zhao] plate density
  mass = hₚ * ρ₀             # [C. Zhao] plate mass (kg/m)
  d₀ = mass / ρw
  Dᵨ = EI/ρw
  Dᵨ_2= 1 * Dᵨ
  ksᵨ = ks / ρw                 # Mooring stiffness
  ks2ᵨ = ks2 / ρw 
  krᵨ = kr / ρw
  kr2ᵨ = kr2 / ρw
  vᵨ = v_pto/ρw                # PTO damping coefficient 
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
  segment_length = βc * Lb
  # digits and base are used to ensure that the joint location is approximated to the nearest nodes location
  xbⱼ₁ = round(xb₀ + segment_length, digits = 1, base = Int(1/h))

  #=
  # For uniform distributed joints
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
    # (xbⱼ₁ <= x[1] <= xbⱼ₂ ) * ( x[2] ≈ H)
    (xbⱼ₁ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
  end
  # function is_beam3(xs) # Check if an element is inside the beam3
  #   n = length(xs)
  #   x = (1/n)*sum(xs)
  #   (xbⱼ₂ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
  # end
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
  Γb1_to_Γ_mask = lazy_map(is_beam1,xΓ)
  Γb2_to_Γ_mask = lazy_map(is_beam2,xΓ) 
  Γd1_to_Γ_mask = lazy_map(is_damping1,xΓ)
  Γd2_to_Γ_mask = lazy_map(is_damping2,xΓ)
  Γb1_to_Γ = findall(Γb1_to_Γ_mask)
  Γb2_to_Γ = findall(Γb2_to_Γ_mask)
  Γd1_to_Γ = findall(Γd1_to_Γ_mask)
  Γd2_to_Γ = findall(Γd2_to_Γ_mask) 
  Γf_to_Γ = findall(!,Γb1_to_Γ_mask .| Γb2_to_Γ_mask .| Γd1_to_Γ_mask .| Γd2_to_Γ_mask)
  Γη_to_Γ = findall(Γb1_to_Γ_mask .| Γb2_to_Γ_mask)
  Γκ_to_Γ = findall(!,Γb1_to_Γ_mask .| Γb2_to_Γ_mask)

  Γb1 = Triangulation(Γ,Γb1_to_Γ)
  Γb2 = Triangulation(Γ,Γb2_to_Γ)
  Γd1 = Triangulation(Γ,Γd1_to_Γ)
  Γd2 = Triangulation(Γ,Γd2_to_Γ)
  Γfs = Triangulation(Γ,Γf_to_Γ)
  Γη = Triangulation(Γ,Γη_to_Γ)
  Γκ = Triangulation(Γ,Γκ_to_Γ)
  Λb1 = Skeleton(Γb1)
  Λb2 = Skeleton(Γb2)

  Γ_mask_in_Ω_dim_0 = get_face_mask(labels_Ω,"surface",0)
  grid_dim_0_Γ = GridPortion(Grid(ReferenceFE{0},𝒯_Ω),Γ_mask_in_Ω_dim_0)
  xΓ_dim_0 = get_cell_coordinates(grid_dim_0_Γ)

  # --------------------------------------------------------
  # --------------------------------------------------------
  # 1 Beam joints
  Λj1_to_Γ_mask = lazy_map(is_joint1,xΓ_dim_0)
  Λj1_to_Γ = findall(Λj1_to_Γ_mask)
  Λj1 = Skeleton(Γ,Λj1_to_Γ_mask)

  println("Sanity check for the joints")
  @show num_dims(Λj1)
  @show num_cells(Λj1)
  println("Node Λj1 = ",Λj1_to_Γ)
  println("located at ", get_cell_coordinates(Λj1))


  # --------------------------------------------------------
  # --------------------------------------------------------
  # 2 Beam boundary conditions, left-right ends
  Γb1_cells_coords = get_cell_coordinates(Γb1)
  Γb2_cells_coords = get_cell_coordinates(Γb2)

  function is_at_left_end(xs)
    return any(x -> x[1] ≈ xb₀ && x[2] ≈ H, xs)
  end
  function is_at_right_end(xs)
    is_on_xbᵣ = [x[1]≈xb₁ && x[2]≈H for x in xs] 
    element_on_xbᵣ = minimum(is_on_xbᵣ) 
    element_on_xbᵣ
  end

  Λm_to_Γb_mask = lazy_map(is_at_left_end, Γb1_cells_coords)
  Λm2_to_Γ_mask = lazy_map(is_at_right_end, xΓ_dim_0) 
  Γₗ_to_Γ = findall(Λm_to_Γb_mask) 
  Γᵣ_to_Γ = findall(Λm2_to_Γ_mask)
  Γₗ = Boundary(Γb1, Λm_to_Γb_mask)
  loc_Γₗ = get_cell_coordinates(Γₗ)[1][1]
  Γᵣ = Boundary(Γ, Λm2_to_Γ_mask)
  loc_Γᵣ= get_cell_coordinates(Γᵣ)[1][1]

  # println("Sanity check for the mooring nodes")
  # @show num_dims(Γₗ)                      # Expected to be 0 for node boundary
  # @show num_cells(Γₗ)                     # Expected to be 0 for node boundary  
  # println("Node Γₗ = ",Γₗ_to_Γ)
  # println("located at ", loc_Γₗ)        # Expected to have a coordinate equal to (xb₀, H)
  # @show num_dims(Γᵣ)
  # @show num_cells(Γᵣ)
  # println("Node Γᵣ = ",Γᵣ_to_Γ)
  # println("located at ", loc_Γᵣ)        # Expected to have a coordinate equal to (xb₁, H)
  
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
    writevtk(Γb1,filename*"_Γb1")
    writevtk(Γb2,filename*"_Γb2")
    writevtk(Γd1,VTKname*"_Γd1")
    writevtk(Γd2,VTKname*"_Γd2")
    writevtk(Γfs,VTKname*"_Γfs")
    writevtk(Λb1,filename*"_Λb1")
    writevtk(Λb2,filename*"_Λb2")
    writevtk(Λj1,filename*"_Λj1")
    writevtk(Γₗ,VTKname*"_ΓbLeft")
    writevtk(Γᵣ,VTKname*"_ΓbRight")
  end

  # Measures
  degree = 2*order        
  degree = 2*order        
  dΩ = Measure(Ω,degree)
  dΓb1 = Measure(Γb1,degree)
  dΓb2 = Measure(Γb2,degree)
  dΓd1 = Measure(Γd1,degree)
  dΓd2 = Measure(Γd2,degree)
  dΓfs = Measure(Γfs,degree)
  dΓin = Measure(Γin,degree)
  dΓot = Measure(Γot,degree)
  dΓκ  = Measure(Γκ,degree)
  dΛb1 = Measure(Λb1,degree)
  dΛb2 = Measure(Λb2,degree)
  dΛj1 = Measure(Λj1,degree)
  dΓₗ = Measure(Γₗ,degree)
  dΓᵣ = Measure(Γᵣ,degree)

  # Normals
  nΓₗ = get_normal_vector(Γₗ)
  nΓᵣ = get_normal_vector(Γᵣ)
  nΛb1 = get_normal_vector(Λb1)
  nΛb2 = get_normal_vector(Λb2)      
  nΛj1 = get_normal_vector(Λj1)
  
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

  # X = MultiFieldFESpace([U_Ω, U_Γκ, U_Γη])
  # Y = MultiFieldFESpace([V_Ω, V_Γκ, V_Γη])
  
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
  # ----------------------End---------------------


  # ==============================================
  # [Updated] formulation based on beam weak form  
  # --------------------Start--------------------
  println("[MSG] Weak formulation...")
  t0 = @elapsed begin
  # m11(η,v) = ∫( m_ρ*v*η )dΓb
  m11(η,v) = ∫( (ρ₀*J/ρw + Dᵨ*ρ₀*hₚ/C) * (∇(v)⋅∇(η)))dΓb1 +    # _ * -ω^2 
             ∫( (ρ₀*hₚ/ρw + ρ₀*g*J/C) * (v*η))dΓb1 +
             ∫( (ρ₀*J/ρw + Dᵨ_2*ρ₀*hₚ/C) * (∇(v)⋅∇(η)))dΓb2 +    # _ * -ω^2 
             ∫( (ρ₀*hₚ/ρw + ρ₀*g*J/C) * (v*η))dΓb2 
  s11(η,v) = ∫( (ρ₀^2*J*hₚ/(ρw*C)) * (v*η))dΓb1 +              # _ * ω^4
             ∫( (ρ₀^2*J*hₚ/(ρw*C)) * (v*η))dΓb2
  c12(ϕ,v) = ∫( v*ϕ )dΓb1 +                                    # _ * -im*ω
             ∫( ((Dᵨ*ρw/C) * ∇(v)⋅∇(ϕ)))dΓb1 +
             ∫( v*ϕ )dΓb2 +                                    # _ * -im*ω
             ∫( ((Dᵨ_2*ρw/C) * ∇(v)⋅∇(ϕ)))dΓb2 
  c12f2(ϕ,v)=∫( (ρ₀*J/C) * v*ϕ )dΓb1 +                         # _ * (-im*ω)² = -ω^2 
             ∫( (ρ₀*J/C) * v*ϕ )dΓb2
  c21(η,w) = ∫( w*η )dΓb1 + ∫( w*η )dΓb2                       # _ * im*ω

  k11w(η,v) = ∫( v*g*η + Dᵨ*Δ(v)*Δ(η) )dΓb1 +
              ∫( (Dᵨ*ρw*g/C + Tᵨ) * (∇(v)⋅∇(η)) )dΓb1 +
              ∫( Dᵨ * (-jump(∇(v)⋅nΛb1)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb1) + 
                γ*( jump(∇(v)⋅nΛb1) * jump(∇(η)⋅nΛb1) )))dΛb1 +              
              ∫( v*g*η + Dᵨ_2*Δ(v)*Δ(η) )dΓb2 +
              ∫( (Dᵨ_2*ρw*g/C + Tᵨ) * (∇(v)⋅∇(η)) )dΓb2 +
              ∫( Dᵨ_2 * (-jump(∇(v)⋅nΛb2)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb2) + 
                γ*( jump(∇(v)⋅nΛb2) * jump(∇(η)⋅nΛb2) )))dΛb2 +  
              ∫(  (mean(v) * ks2ᵨ * mean(η)) + ( jump(∇(v)⋅nΛj1) * kr2ᵨ * jump(∇(η)⋅nΛj1) ) )dΛj1  +   
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓₗ +
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓᵣ

  k11d(η,v) = ∫( Dᵨ*Δ(v)*Δ(η) )dΓb1 +
              ∫( (Dᵨ*ρw*g/C + Tᵨ) * (∇(v)⋅∇(η)) )dΓb1 +
              ∫( Dᵨ * (-jump(∇(v)⋅nΛb1)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb1) + 
                γ*( jump(∇(v)⋅nΛb1) * jump(∇(η)⋅nΛb1) )))dΛb1 +              
              ∫( Dᵨ_2*Δ(v)*Δ(η) )dΓb2 +
              ∫( (Dᵨ_2*ρw*g/C + Tᵨ) * (∇(v)⋅∇(η)) )dΓb2 +
              ∫( Dᵨ_2 * (-jump(∇(v)⋅nΛb2)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb2) + 
                γ*( jump(∇(v)⋅nΛb2) * jump(∇(η)⋅nΛb2) )))dΛb2 +
              ∫(  (mean(v) * ks2ᵨ * mean(η)) + ( jump(∇(v)⋅nΛj1) * kr2ᵨ * jump(∇(η)⋅nΛj1) ) )dΛj1  +                                   
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓₗ +  
              ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓᵣ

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

  k22(ϕ,w) = ∫( ∇(w)⋅∇(ϕ) )dΩ 
  k22f1(ϕ,w) = ∫( μ₁ᵢₙ*(αf*w)*∇ₙ(ϕ) )dΓd1 + ∫( μ₁ₒᵤₜ*(αf*w)*∇ₙ(ϕ) )dΓd2                # _ * (-im*ω)
  k22f2(ϕ,w) = ∫( βₕ*(αf*w)*ϕ )dΓfs + ∫( βₕ*(αf*w)*ϕ )dΓd1 + ∫( βₕ*(αf*w)*ϕ )dΓd2     # _ * (-im*ω)²
             
  c23f(κ,w) = ∫( (-1)*w*κ )dΓfs + ∫( (-1)*w*κ )dΓd1 + ∫( (-1)*w*κ )dΓd2 +             # _ * (-im*ω)
              ∫( βₕ*(αf*w)*g*κ)dΓfs + ∫( βₕ*(αf*w)*g*κ )dΓd1 + ∫( βₕ*(αf*w)*g*κ )dΓd2
  c23k(κ,w) =  ∫( kμ₂ᵢₙ*w*κ*(-1) )dΓd1 + ∫( kμ₂ₒᵤₜ*w*κ*(-1) )dΓd2                       # _ * (k)

  c32(ϕ,u) = ∫( μ₁ᵢₙ*(u)*∇ₙ(ϕ) )dΓd1 + ∫( μ₁ₒᵤₜ*(u)*∇ₙ(ϕ) )dΓd2 
  c32f(ϕ,u)= ∫( βₕ*(u)*ϕ )dΓfs + ∫( βₕ*(u)*ϕ )dΓd1 + ∫( βₕ*(u)*ϕ )dΓd2                    # _ * (-im*ω)
  k33(κ,u) = ∫( βₕ*(u)*g*κ )dΓfs + ∫( βₕ*(u)*g*κ )dΓd1 + ∫( βₕ*(u)*g*κ )dΓd2  
  
  # l1(v) = ∫( 0*v )dΓb1 + ∫( 0*v )dΓb2
  # l2(w) = ∫( 0*w )dΩ
  # l3(u) = ∫( 0*u )dΓκ

  fη(v) = ∫( 0*v )dΓb1 + ∫( 0*v )dΓb2
  fϕ(w) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(αₕ*w) )dΓd1   
  fκ(u) = ∫( ∇ₙϕd*(u)*(1))dΓd1 
  

  end
  
  println("[MSG] Done weak form - computed time $(round(t0, digits=2)) sec")
  println("[MSG] Matrices assembly...")

  t1 = @elapsed begin
  
  M11 = assemble_matrix( m11, U_Γη, V_Γη )
  S11 = assemble_matrix( s11, U_Γη, V_Γη )

  K11w = assemble_matrix( k11w, U_Γη, V_Γη )
  K11d = assemble_matrix( k11d, U_Γη, V_Γη )
  C12 = assemble_matrix( c12, U_Ω, V_Γη )
  C12f2= assemble_matrix( c12f2, U_Ω, V_Γη )
  C21  = assemble_matrix( c21, U_Γη, V_Ω )
  
  K22  = assemble_matrix( k22, U_Ω, V_Ω )
  K22f1= assemble_matrix( k22f1, U_Ω, V_Ω )
  K22f2= assemble_matrix( k22f2, U_Ω, V_Ω )
  C23f = assemble_matrix( c23f, U_Γκ, V_Ω )
  C23k = assemble_matrix( c23k, U_Γκ, V_Ω )

  C32 = assemble_matrix( c32,  U_Ω, V_Γκ )
  C32f= assemble_matrix( c32f, U_Ω, V_Γκ )
  K33 = assemble_matrix( k33, U_Γκ, V_Γκ ) 

  # Fη = assemble_vector(fη, V_Γη)
  # Fϕ = assemble_vector(fϕ, V_Ω)
  # Fκ = assemble_vector(fκ, V_Γκ)
 
  # Eliminate η equation
#   M22 = - C23 * (Matrix(K33) \ C32)
  end
  println("[MSG] Done Global matrices - computed time $(round(t1, digits=2)) sec")
  
  # ----------------------End---------------------
  ## Print and Save Output
  # --------------------Start--------------------

  physical_matrices = Dict(
    "M11" => M11,
    "S11" => S11,

    "K11w" => K11w,
    "K11d" => K11d,
    "C12" => C12,
    "C12f2" => C12f2,
    "C21" => C21, 
  
    "K22" => K22, 
    "K22f1" => K22f1,
    "K22f2" => K22f2,
    "C23f" => C23f,
    "C23k" => C23k,

    "C32" => C32,
    "C32f" => C32f,
    "K33" => K33
  )

  if case == "WARMUP"
    namefile = datafile*name*"_PhysMatrices_WARMUP.jld2" 
    save(namefile, physical_matrices)
  else
    namefile = datafile*name*"_PhysMatrices.jld2" 
    save(namefile, physical_matrices)
  end
  # ---------------------End---------------------
  
  println("[MSG] Done!")
  println("[MSG] Results saved to ", namefile)    

  # return (physical_matrices)
end  

function run_freq_dependent_matrices(params::Beam_params, case, ω_evaluate) 
  # Unpack input parameters
  @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = params        # for running
  
  # @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="Check", ε = 1e32, J = 0.0)        # for debugging

  function solve_dispersion(H0, ω)
    g = 9.81
    f(k) = ω^2 - g * k * tanh(k * H0)
    k_initial = ω^2 / g       # Initial guess for k - Deep water approximation plus small offset
    k_solution = find_zero(f, k_initial, Order2())
    # return λ_sol
    return k_solution  
  end

  # Fixed parameters
  # Lb = 40                     # [Michele] plate length 
  # E  = 103 * 1e6                # [C. Zhao] young modulus [Pa]
  νₚ = 0.3                       # [C. Zhao] poisson ratio
  G  =  E / (2*(1+νₚ))  
  # EI = 6.9 * 10^4               # [Michele] flexural rigidity
  EI = E * hₚ^3 / (12*(1-νₚ^2))   # [C. Zhao] flexural rigidity
  C = ε * G * hₚ                 # [C. Zhao] shear rigidity - c⋅GA, → ∞ for EB beam theory
  βc = 0.65                       # The first beam length ratio
  # α = 0.249
   
  # Physics
  g = 9.81
  ρw = 1000                     # [C. Zhao / Michele] water density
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
  vᵨ = v_pto/ρw                # PTO damping coefficient 
  Tᵨ = T₀/ρw

  λ_beamparams = 2π / solve_dispersion(H,ω_opt)
  # Domain size
  if cλ*λ_beamparams < Lb
    Ld = Lb
  else
    Ld = ceil(cλ*λ_beamparams)
  end
  LΩ = 2Ld + 2Lb
  x₀ = 0.0
  xdᵢₙ = x₀ + Ld
  xb₀ = xdᵢₙ + Lb/2
  xb₁ = xb₀ + Lb
  xdₒᵤₜ = LΩ - Ld
  segment_length = βc * Lb
  # digits and base are used to ensure that the joint location is approximated to the nearest nodes location
  xbⱼ₁ = round(xb₀ + segment_length, digits = 1, base = Int(1/h))

  # wave properties
  # Use the evaluated frequency
  k = solve_dispersion(H, ω_evaluate)
  λ = 2π / k
  ω = ω_evaluate
  # κ₀ = 1.0                  # [Michele] wave amplitude
  κ₀ = 0.01                  # [Zhao] wave amplitude  
  κᵢₙ(x) = κ₀*exp(im*k*x[1])
  ϕᵢₙ(x) = -im*(κ₀*ω/k)*(cosh(k*x[2]) / sinh(k*H))*exp(im*k*x[1])
  vᵢₙ(x) = (κ₀*ω)*(cosh(k*x[2]) / sinh(k*H))*exp(im*k*x[1])
  vzᵢₙ(x) = -im*ω*κ₀*exp(im*k*x[1])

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
    # (xbⱼ₁ <= x[1] <= xbⱼ₂ ) * ( x[2] ≈ H)
    (xbⱼ₁ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
  end
  # function is_beam3(xs) # Check if an element is inside the beam3
  #   n = length(xs)
  #   x = (1/n)*sum(xs)
  #   (xbⱼ₂ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
  # end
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
  Γb1_to_Γ_mask = lazy_map(is_beam1,xΓ)
  Γb2_to_Γ_mask = lazy_map(is_beam2,xΓ) 
  Γd1_to_Γ_mask = lazy_map(is_damping1,xΓ)
  Γd2_to_Γ_mask = lazy_map(is_damping2,xΓ)
  Γb1_to_Γ = findall(Γb1_to_Γ_mask)
  Γb2_to_Γ = findall(Γb2_to_Γ_mask)
  Γd1_to_Γ = findall(Γd1_to_Γ_mask)
  Γd2_to_Γ = findall(Γd2_to_Γ_mask) 
  Γf_to_Γ = findall(!,Γb1_to_Γ_mask .| Γb2_to_Γ_mask .| Γd1_to_Γ_mask .| Γd2_to_Γ_mask)
  Γη_to_Γ = findall(Γb1_to_Γ_mask .| Γb2_to_Γ_mask)
  Γκ_to_Γ = findall(!,Γb1_to_Γ_mask .| Γb2_to_Γ_mask)

  Γb1 = Triangulation(Γ,Γb1_to_Γ)
  Γb2 = Triangulation(Γ,Γb2_to_Γ)
  Γd1 = Triangulation(Γ,Γd1_to_Γ)
  Γd2 = Triangulation(Γ,Γd2_to_Γ)
  Γfs = Triangulation(Γ,Γf_to_Γ)
  Γη = Triangulation(Γ,Γη_to_Γ)
  Γκ = Triangulation(Γ,Γκ_to_Γ)
  Λb1 = Skeleton(Γb1)
  Λb2 = Skeleton(Γb2)

  Γ_mask_in_Ω_dim_0 = get_face_mask(labels_Ω,"surface",0)
  grid_dim_0_Γ = GridPortion(Grid(ReferenceFE{0},𝒯_Ω),Γ_mask_in_Ω_dim_0)
  xΓ_dim_0 = get_cell_coordinates(grid_dim_0_Γ)

  # --------------------------------------------------------
  # --------------------------------------------------------
  # 1 Beam joints
  Λj1_to_Γ_mask = lazy_map(is_joint1,xΓ_dim_0)
  Λj1_to_Γ = findall(Λj1_to_Γ_mask)
  Λj1 = Skeleton(Γ,Λj1_to_Γ_mask)

  println("Sanity check for the joints")
  @show num_dims(Λj1)
  @show num_cells(Λj1)
  println("Node Λj1 = ",Λj1_to_Γ)
  println("located at ", get_cell_coordinates(Λj1))


  # --------------------------------------------------------
  # --------------------------------------------------------
  # 2 Beam boundary conditions, left-right ends
  Γb1_cells_coords = get_cell_coordinates(Γb1)
  Γb2_cells_coords = get_cell_coordinates(Γb2)

  function is_at_left_end(xs)
    return any(x -> x[1] ≈ xb₀ && x[2] ≈ H, xs)
  end
  function is_at_right_end(xs)
    is_on_xbᵣ = [x[1]≈xb₁ && x[2]≈H for x in xs] 
    element_on_xbᵣ = minimum(is_on_xbᵣ) 
    element_on_xbᵣ
  end

  Λm_to_Γb_mask = lazy_map(is_at_left_end, Γb1_cells_coords)
  Λm2_to_Γ_mask = lazy_map(is_at_right_end, xΓ_dim_0) 
  Γₗ = Boundary(Γb1, Λm_to_Γb_mask)
  Γᵣ = Boundary(Γ, Λm2_to_Γ_mask)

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
    writevtk(Γb1,filename*"_Γb1")
    writevtk(Γb2,filename*"_Γb2")
    writevtk(Γd1,VTKname*"_Γd1")
    writevtk(Γd2,VTKname*"_Γd2")
    writevtk(Γfs,VTKname*"_Γfs")
    writevtk(Λb1,filename*"_Λb1")
    writevtk(Λb2,filename*"_Λb2")
    writevtk(Λj1,filename*"_Λj1")
    writevtk(Γₗ,VTKname*"_ΓbLeft")
    writevtk(Γᵣ,VTKname*"_ΓbRight")
  end

  # Measures
  degree = 2*order        
  dΩ = Measure(Ω,degree)
  dΓb1 = Measure(Γb1,degree)
  dΓb2 = Measure(Γb2,degree)
  dΓd1 = Measure(Γd1,degree)
  dΓd2 = Measure(Γd2,degree)
  dΓfs = Measure(Γfs,degree)
  dΓin = Measure(Γin,degree)
  dΓot = Measure(Γot,degree)
  dΓκ  = Measure(Γκ,degree)
  dΛb1 = Measure(Λb1,degree)
  dΛb2 = Measure(Λb2,degree)
  dΛj1 = Measure(Λj1,degree)
  dΓₗ = Measure(Γₗ,degree)
  dΓᵣ = Measure(Γᵣ,degree)

  # Normals
  nΓₗ = get_normal_vector(Γₗ)
  nΓᵣ = get_normal_vector(Γᵣ)
  nΛb1 = get_normal_vector(Λb1)
  nΛb2 = get_normal_vector(Λb2)      
  nΛj1 = get_normal_vector(Λj1)

  # FE spaces
  reffe = ReferenceFE(lagrangian,Float64,order)
  V_Ω = TestFESpace(Ω, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γκ = TestFESpace(Γκ, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  V_Γη = TestFESpace(Γη, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
  # U_Ω = TrialFESpace(V_Ω)
  # U_Γκ = TrialFESpace(V_Γκ)
  # U_Γη = TrialFESpace(V_Γη)

  # X = MultiFieldFESpace([U_Ω, U_Γκ, U_Γη])
  # Y = MultiFieldFESpace([V_Ω, V_Γκ, V_Γη])
  
  # Weak form
  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)
  ∇ₓ(ϕ) = ∇(ϕ)⋅VectorValue(1.0,0.0)
  # 

  # ==============================================
  # [Updated] formulation based on beam weak form  
  # --------------------Start--------------------
  println("[MSG] Weak formulation...")
  t0 = @elapsed begin
  fη(v) = ∫( 0*v )dΓb1 + ∫( 0*v )dΓb2
  fϕ(w) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(αₕ*w) )dΓd1   
  fκ(u) = ∫( ∇ₙϕd*(u)*(1))dΓd1 
  
  end
  
  println("[MSG] Done weak form - computed time $(round(t0, digits=2)) sec")
  println("[MSG] Matrices assembly...")

  t1 = @elapsed begin
  Fη = assemble_vector(fη, V_Γη)
  Fϕ = assemble_vector(fϕ, V_Ω)
  Fκ = assemble_vector(fκ, V_Γκ)
  end
  println("[MSG] Done Global matrices - computed time $(round(t1, digits=2)) sec")
  
  # ----------------------End---------------------

  # --------------------Start--------------------
  println("[MSG] Extracting Physical Matrices...")
  path_modes = datadir(name)
  if case == "WARMUP"
    file_modes = "$name"*"_PhysMatrices_WARMUP.jld2"
  else
    file_modes = "$name"*"_PhysMatrices.jld2"
  end
  isfile(joinpath(path_modes, file_modes)) || error("File is not available, construct modal matrices first!")    
  df = JLD2.load(joinpath(path_modes, file_modes))      # loads dictionary saved by DrWatson.save;

  M11 = df["M11"]
  S11 = df["S11"]

  K11w = df["K11w"]
  K11d = df["K11d"]
  C12 = df["C12"]
  C12f2 = df["C12f2"]
  C21  = df["C21"]
  
  K22 = df["K22"]
  K22f1  = df["K22f1"]
  K22f2 = df["K22f2"]
  C23f = df["C23f"]
  C23k  = df["C23k"]

  C32 = df["C32"]
  C32f = df["C32f"]
  K33 = df["K33"]

  function Added_Mass(ω_wave, k_wave)
    ω = ω_wave
    k = k_wave
    println("[MSG] Caclulating added mass for wave with ω = ", ω)
    
    # Faster implementation : 0.5s per call
    α = ComplexF64(-im*ω)
    # β = ComplexF64(-im*k)
    β = ComplexF64(k)

    # Mϕ = (α .* M22) .+ (β .* C22_tmp) .+ K22
    # M22 = - (C23 + α.*C23f) * (Matrix(K33 + α.*K33f) \ (C32 + α.*C32f))
    C23_total = α.*C23f .+ β.*C23k
    C32_total = C32 + α.*C32f
    M22 = - (C23_total) * ( Matrix(K33) \ (C32_total))
    K22_total = K22 + α.*K22f1 + (α^2).*K22f2
    C12_total = C12 + (α^2) .* C12f2

    # Mϕ = (α .* M22) .+ K22
    Mϕ = M22 .+ K22_total
    Sol = C12_total * (Mϕ \ Matrix(C21))

    println("[MSG] Added Mass [A] Computed")
    # Version 1: Works, Complex Valued
    MTot = M11 + Sol
    A_ω = Sol 
    return (MTot, A_ω, Mϕ, C12_total, C23_total)    
  end

  # --------------------Start--------------------
  println("[MSG] Assembly Modal Matrices...")    

  ~, A_ω, Mϕ, C12_tot, C23_tot = Added_Mass(ω, k)
  F1 = Fη 
  F2 = im .* ω_evaluate .* C12_tot * (Mϕ \ Fϕ)
  F3 = -im .* ω_evaluate .* (C12_tot * (Mϕ \ ( C23_tot * (K33 \ Fκ))))
  Ftot = F1 + F2 + F3

  # ---------------------End---------------------
  println("[MSG] Done!")

  return (M11, S11, K11w, A_ω, Ftot)
end



function run_modal_matrices(params::Beam_params, case, ω_evaluate)
t5 = @elapsed begin  
  case_type = ["DRY", "WET", "WARMUP"]
  if case in case_type
    println("[MSG] "*case*" case is selected")
  else
    error("Case input is invalid. 
       Type => \"DRY\", \"WET\" or \"WARMUP\"")
  end

  @unpack name = params       
  datafile = "data/$name/" 
  isdir(datafile) || mkpath(datafile)

  println("[MSG] Extracting Modal Analysis Result...")
  path_modes = datadir(name)
  if case == "WARMUP"
    file_modes = name*"_modesdata_WARMUP"*".jld2"
  else
    file_modes = name*"_modesdata"*".jld2"
  end
  isfile(joinpath(path_modes, file_modes)) || error("File is not available, construct modal matrices first!")    
  obj = load(joinpath(path_modes, file_modes))
  df = DataFrame(obj)

  # Extracting modal analysis result
  result_dry = df.dfDry
  result_wet = df.dfWet
  V_Dry = (result_dry[1][:,2])
  V_Wet = (result_wet[1][:,2])
  # V_Dry_sorted = df.V_sort_dry[:,1]
  # V_Wet_sorted = df.V_sort_wet[:,1]

  Φw = hcat(V_Wet...)
  Φd = hcat(V_Dry...)

  t4 = @elapsed begin
  M11, S11, K11w, A_ω, Ftot = run_freq_dependent_matrices(params, case, ω_evaluate) end
  println("[MSG] Done Added Mass - computed time $(round(t4, digits=2)) sec") 

  #   case = "DRY"
  if case == "DRY"
    Φ = Φd
    # Φ_sorted = V_Dry_sorted
    # K_mat = K11Dry
    K_mat = K11w                 # use wet stiffness to keep the full weak formulation
  elseif case == "WET"
    Φ = Φw
    # Φ_sorted = V_Wet_sorted
    K_mat = K11w
  elseif case == "WARMUP"       # Use dry mode for warmup
    Φ = Φd
    # Φ_sorted = V_Dry_sorted
    K_mat = K11w
  end

  M_mod = Φ' * M11 * Φ
  A_mod = Φ' * A_ω * Φ
  S_mod = Φ' * S11 * Φ
  K_mod = Φ' * K_mat * Φ
  F_mod = Φ' * Ftot 
  
  modal_matrices = Dict(
    "M_mod" => M_mod,
    "A_mod" => A_mod,
    "S_mod" => S_mod,
    "K_mod" => K_mod,
    "F_mod" => F_mod,
    )
  save(datafile*"Modal Matrices "*case*"/"*name*"_Modal_Mat_f$(@sprintf("%.3f", ω_evaluate)).jld2", modal_matrices)
  end
  println("[MSG] Done Modal matrices for ω = $ω_evaluate rad/sec 
      total computed time $(round(t5, digits=2)) sec
      ") 
  # ---------------------End---------------------
end


end
  

# warmup_beam = Beam_params(name=case_name, Lb=10, ω_opt=8.976, H=1.1, hₚ=0.038, order=2, h=0.5)
# warmup_modal = Modal_params(αRelax=0.8, nωₙ=15)
# ω_eval = warmup_beam.ω_opt

# run_physical_matrices(warmup_beam, "WARMUP")
# run_modal_matrices(warmup_beam, "WARMUP", ω_eval)

# ================================================================================================
# ================================================================================================
# ================================================================================================
# CONSTRUCT THE FE SPACES BASED ON THIS PARAMETER - USE LOW FREQUENCY FOR THE DAMPING 
# OR TRY TO RUN SEGMENTEDLY

# case_name = "Case_1_update"
# case_beam = Beam_params(name=case_name, Lb=10, ω_opt=8.976, H=1.1, hₚ=0.038, order=4, h=0.2)
# case_modal = Modal_params(αRelax=0.8, nωₙ=15)
# nωₙ = case_modal.nωₙ

# t0 = @elapsed begin
#   PhyMatrices = run_physical_matrices(case_beam)
# end
# println("[MSG] Done Physical matrix assembly (Frequency independent) 
#       computed time $(round(t0, digits=2)) sec")


# CALCULATING ADDED MASS, ADDED DAMPING (FREQ DEPENDENT)
# CALCULATING FORCES (FREQ DEPENDENT)
# EXTRACTING MODAL MATRICES
# ω_range = 9:0.1:9.2

# for ω_eval in ω_range
#   t5 = @elapsed begin run_modal_matrices(case_beam, "DRY", ω_eval) end
#   println("[MSG] Done Modal matrices for ω = $ω_eval rad/sec 
#       total computed time $(round(t5, digits=2)) sec
#       ") 
# end  

# #
  # name = params       
#   case = "DRY"
#   datafile = "data/$name/" 
#   isdir(datafile) || mkpath(datafile)

#   # CHECK LATER - USED THE SAME DATADIR AS THE FILE NAME
#   # CALCULATING
# @elapsed begin
#   name = case_beam.name
#   freq = 8.976
#   path_modes = datadir(name)

#   function select_modal_file(freq, path_modes, case)
#     for digits in (3, 2, 1, 0)
#       freq_r = round(freq, digits=digits)
#       candidate = "Modal Matrices "*case*"/"*name*"_Modal_Mat_f$(@sprintf("%.3f", freq_r)).jld2"
#       if isfile(joinpath(path_modes, candidate))
#         println(
#         "[MSG] Modal matrices selection
#         Input frequency = $freq rad/sec
#         Available frequency = $freq_r rad/sec")
#         return candidate, freq_r
#       elseif digits == 0
#         error("Run the modal matrices for freq = $(@sprintf("%.3f", freq)) rad/sec")
#       end
#     end
#   end
#   file_modes, freq_selected = select_modal_file(freq, path_modes, case)
#   println("[MSG] Extract modal matrices for ω = $freq_selected rad/sec")
#   matrices = load(joinpath(path_modes, file_modes))
#   Mmod = matrices["M_mod"]
#   Amod = matrices["A_mod"]
#   Smod = matrices["S_mod"]
#   Kmod = matrices["K_mod"]
#   Fmod = matrices["F_mod"]
#   Aᵣ_mod = real.(Amod) 
#   Aᵢ_mod = imag.(Amod)
#   println("[MSG] Extract mode shapes")
#   path_modes = datadir(name)
#   file_modes = name*"_modesdata"*".jld2"
#   isfile(joinpath(path_modes, file_modes)) || error("File is not available, construct modal matrices first!")    
#   obj = load(joinpath(path_modes, file_modes))
#   df = DataFrame(obj)
#   if case == "DRY"
#     Φ_sort = hcat(df.V_sort_dry[1][:,1]...)
#   elseif case == "WET"
#     Φ_sort = hcat(df.V_sort_wet[1][:,1]...)
#   elseif case == "WARMUP"       # Use dry mode for warmup
#     Φ_sort = hcat(df.V_sort_dry[1][:,1]...)
#   end
#   x_modes = range(1, Int(size(Φ_sort[:,1])[1]), step=1)
#   nx_modeshape = length(x_modes)

#   println("[MSG] Calculating modal amplitude p ...")
#   op =  (-freq^2).*(Mmod + Aᵣ_mod + im.*Aᵢ_mod) + Kmod + (freq^4).*Smod
#   p_amplitudes = op \ Fmod
#   nmodes = 1:1:15
  
#   println("[MSG] Calculating deflection for all modes ...")
#   η_modes = zeros(ComplexF64, nx_modeshape, nωₙ)
#   for i = 1:nωₙ
#     η_modes[:,i] = p_amplitudes[i] .* Φ_sort[:,i]
#   end
#   η_vect =  collect(eachcol(η_modes))
#   println("[MSG] Done!")
# end

# xs_mat_dry = 0:10/200:10
# Karperaki_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Karperaki","Karperaki_w3_38.csv"); header=false))
# Zhao_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Zhao (2008)","Zhao_fig5c_tp=0.038.csv"); header=false))
# x_karperaki = Karperaki_5b_38[:,1]
# η_karperaki = Karperaki_5b_38[:,2]
# x_zhao = Zhao_5b_38[:,1]
# η_zhao = Zhao_5b_38[:,2]
# κ₀ = 0.01

# for i = 1:nωₙ
#     n_modes = i
#     η_sum_dry = sum(η_vect[1:n_modes])
#     # η_sum_wet = sum(η_modes_mat_wet[1:n_modes])
#     p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
#     plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
#     # plot!(xs_full_int, η_full_int , label="ηₕ - full solution", line=(:red, :dashdot, 3))
#     plot!(xs_mat_dry, abs.(η_sum_dry)./κ₀, label="ηₕ from dry superposition", line=(:black, :solid, 4))
#     # plot!(xs_mat_wet, abs.(η_sum_wet)./κ₀, label="ηₕ from wet superposition", line=(:gray, :solid, 4))
#     xlabel!("x")
#     ylabel!("|η|/κ₀")
#     title!("Surface elevation with $n_modes modes contribution
#     Matrix method")
#     ylims!(0,1.5)
#     display(p)
#     # savefig(FIGSfile*"Superposition_MAT_$(lpad(n_modes, 3, '0')).png")
# end






