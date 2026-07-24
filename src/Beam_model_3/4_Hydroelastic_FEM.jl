# BEAM 3

module Hydroelastic_Beam

import Main.Beam_parameters: Beam_params, solve_dispersion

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

# using Gridap.Algebra
# using LinearAlgebra
export run_hydroelastic_beam
# collect_results, 

function run_hydroelastic_beam(params::Beam_params) 
  # Unpack input parameters
  @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = params        # for running

  # @unpack name, vtk_output, H, ω_opt, k_opt, cλ, order, h, ny, Lb, hₚ, ρ₀,E, J, ε,  T₀,  kr, kr2, ks, ks2, v_pto = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038, name="Mindlin_Check", ε = 1e32, J = 0.0)        # for debugging

  # Fixed parameters
  # Lb = 40                     # [Michele] plate length 
  # E  = 103 * 1e6                # [C. Zhao] young modulus [Pa]
  νₚ = 0.3                       # [C. Zhao] poisson ratio
  G  =  E / (2*(1+νₚ))           
  # EI = 6.9 * 10^4               # [Michele] flexural rigidity
  EI = E * hₚ^3 / (12*(1-νₚ^2))   # [C. Zhao] flexural rigidity
  C  = ε * G * hₚ                 # [C. Zhao] shear rigidity - c⋅GA, → ∞ for EB beam theory
  βc = 0.65                       # The first beam length ratio
  α  = 0.249
   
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

  A1 = Dᵨ
  A2 = (ρ₀*J*ω^2/ρw + Dᵨ*ρ₀*hₚ*ω^2/C - Dᵨ*ρw*g/C - Tᵨ) * (-1)
  A3 = ρ₀^2*J*hₚ*ω^4/(ρw*C) - ρ₀*hₚ*ω^2/ρw - ρ₀*g*J*ω^2/C + g
  A4 = (im*Dᵨ*ρw*ω/C) * (-1)
  A5 = im*ρ₀*J*ω^3/C - im*ω

  A1_2 = Dᵨ_2
  A2_2 = (ρ₀*J*ω^2/ρw +  Dᵨ_2*ρ₀*hₚ*ω^2/C -  Dᵨ_2*ρw*g/C - Tᵨ) * (-1)
  A3_2 = ρ₀^2*J*hₚ*ω^4/(ρw*C) - ρ₀*hₚ*ω^2/ρw - ρ₀*g*J*ω^2/C + g
  A4_2 = (im* Dᵨ_2*ρw*ω/C) * (-1)
  A5_2 = im*ρ₀*J*ω^3/C - im*ω
 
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
  # ==============================================

  # a((ϕ,κ,η),(w,u,v)) =      ∫(  ∇(w)⋅∇(ϕ) )dΩ   +
  #   ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ )dΓfs   +
  #   ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ᵢₙ*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
  #   ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ₒᵤₜ*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
  #   # ∫( -w*im*k*ϕ )dΓot +
  #   ∫(  ( v*((-ω^2*d₀ + g)*η - im*ω*ϕ) + Dᵨ*Δ(v)*Δ(η) ) +  im*ω*w*η  )dΓb  +
  #   ∫(  Dᵨ * ( - jump(∇(v)⋅nΛb) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb) + γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) ) ) )dΛb 
  # l((w, u, v)) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(u + αₕ*w) )dΓd1
          
  # ~
  # ---------------------End----------------------
 
  a((ϕ,κ,η),(w,u,v)) = (∫(  ∇(w)⋅∇(ϕ) )dΩ   +
    ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ )dΓfs   +
    ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ᵢₙ*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
    ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ₒᵤₜ*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
    ∫(  ( Dᵨ*Δ(v)*Δ(η) + A2*(∇(v)⋅∇(η)) + A3*v*η + A4*(∇(v)⋅∇(ϕ)) + A5*v*ϕ ) +  im*ω*w*η )dΓb1 +
    ∫(  ( Dᵨ_2*Δ(v)*Δ(η) + A2_2*(∇(v)⋅∇(η)) + A3_2*v*η + A4_2*(∇(v)⋅∇(ϕ)) + A5_2*v*ϕ ) +  im*ω*w*η )dΓb2 +
    ∫(  (Dᵨ) * ( - jump(∇(v)⋅nΛb1) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb1) + γ*( jump(∇(v)⋅nΛb1) * jump(∇(η)⋅nΛb1) ) ) )dΛb1 +
    ∫(  (Dᵨ_2) * ( - jump(∇(v)⋅nΛb2) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb2) + γ*( jump(∇(v)⋅nΛb2) * jump(∇(η)⋅nΛb2) ) ) )dΛb2 +
    ∫(  (mean(v) * ks2ᵨ * mean(η)) + ( jump(∇(v)⋅nΛj1) * kr2ᵨ * jump(∇(η)⋅nΛj1) ) )dΛj1  + 
    ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓₗ +
    ∫(  (ksᵨ*(v*η) + krᵨ*(∇(v)⋅∇(η)) ) )dΓᵣ) 
    # (-Dᵨ*jump(∇(v)⋅nΛj1)*mean(Δ(η))) + (-Dᵨ*jump(∇(η)⋅nΛj1)*mean(Δ(v)))  - (-Dᵨ*γ*(jump(∇(v)⋅nΛj1) * jump(∇(η)⋅nΛj1)))  )dΛj1  +
  l((w,u,v)) =  ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(u + αₕ*w) )dΓd1


  println("[MSG] Constructing the FE operator for hydroelastic problem...")  
  op = AffineFEOperator(a, l, X, Y)
  # mat_op = get_matrix(op)
  # println("[MSG] FE operator matrix constructed. Size: ", size(mat_op))
  # vec_op = get_vector(op)
  # println("[MSG] FE operator vector (RHS) constructed. Size: ", length(vec_op))

  println("[MSG] Solving problem...")  
  (ϕₕ,κₕ,ηₕ) = Gridap.solve(op)
 
  if vtk_output == true
    writevtk(Ω,VTKname*"_Ω_solution.vtu",cellfields = ["phi_re" => real(ϕₕ),"phi_im" => imag(ϕₕ),"phi_abs"=>abs(ϕₕ)],nsubcells=10)
    writevtk(Γκ,VTKname*"_Γκ_solution.vtu",cellfields = ["kappa_re" => real(κₕ),"kappa_im" => imag(κₕ),"kappa_abs"=>abs(κₕ)],nsubcells=10)
    writevtk(Γη,VTKname*"_Γη_solution.vtu",cellfields = ["eta_re" => real(ηₕ),"eta_im" => imag(ηₕ),"eta_abs"=>abs(ηₕ)],nsubcells=10)
  end

# -------------------------------------------------------
  # Postprocess
  # [1] Beam Deflection Solutions
  xy_cp = get_cell_points(get_fe_dof_basis(V_Γη)).cell_phys_point
  x_cp = [[xy_ij[1] for xy_ij in xy_i] for xy_i in xy_cp]
  η_cdv = get_cell_dof_values(ηₕ)

  p = sortperm(x_cp[1])
  x_cp_sorted = [x_i[p] for x_i in x_cp]
  η_cdv_sorted = [η_i[p] for η_i in η_cdv]

  xs_raw = [x_i-xb₀ for x_i in vcat(x_cp_sorted...)]
  η_abs_raw = [abs(η_i)/κ₀ for η_i in vcat(η_cdv_sorted...)]
  η_real_raw = [real(η_i)/κ₀ for η_i in vcat(η_cdv_sorted...)]
  η_imag_raw = [imag(η_i)/κ₀ for η_i in vcat(η_cdv_sorted...)]

  # Cell dof values/points are per-cell, so nodes shared between adjacent
  # cells (interior element interfaces) appear twice after vcat. Remove
  # the duplicates by collapsing coincident x-coordinates.
  gp = sortperm(xs_raw)
  xs_sorted = xs_raw[gp]
  η_abs_sorted = η_abs_raw[gp]
  η_real_sorted = η_real_raw[gp]
  η_imag_sorted = η_imag_raw[gp]

  keep = [1; findall(diff(xs_sorted) .> 1e-8) .+ 1]
  xs = xs_sorted[keep]
  η_rel_xs = η_abs_sorted[keep]
  η_rel_xs_real = η_real_sorted[keep]
  η_rel_xs_imag = η_imag_sorted[keep]

  data_full_solution = Dict(
    :xs         => xs,
    :η_real     => η_rel_xs_real,
    :η_imag     => η_rel_xs_imag,
    :η_abs      => η_rel_xs
    # :mat_op     => mat_op,
    # :vec_op     => vec_op
   )
  save(datafile*name*"_full_solution.jld2", data_full_solution)

  println("[MSG] Done!")
  println("[MSG] Results saved to ", datafile*name*"_full_solution.jld2")    
  return data_full_solution
end

end

##
# case_beam = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038)
# case1_superposition = run_modal_superposition(case_beam) 

# η_modes = case1_superposition[:η_mode_vals]   # Vector{Vector{ComplexF64}}, one per mode
# p_sol = case1_superposition[:p]
# xs    = case1_superposition[:xs]
# κ₀ = 1.0 
# # Sum over chosen number of modes — change n_modes to truncate
# for i = 1:1
#     n_modes = 6
#     η_sum = sum(η_modes[1:n_modes])
#     p = plot(xs, abs.(η_sum)./κ₀ , label="ηₕ from superposition", xlabel="x", ylabel="ηₕ(x, H)", title="Surface elevation at the beam location")
#     ylims!(0,1.5)
#     display(p)
# end
# plot()


# path_modes = datadir(name) 
# filename = (path_modes*"/$name"*"_superposition.jld2")
  
# η_sol = case1_superposition[:ηₕ]
# p_sol = case1_superposition[:pₕ]
# Φ_sol = case1_superposition[:Φ]

# x = range(0, 10, length=201)
# plot(x, real(η_dofs), label="ηₕ from superposition", xlabel="x", ylabel="ηₕ(x, H)", title="Surface elevation at the beam location")
