# BEAM 3

module Modal_Superposition_Integration
# include("beam_params.jl")
import Main.Beam_parameters: Beam_params, solve_dispersion, Modal_params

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
export collect_results, run_modal_superposition_dry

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

# @unpack name = Beam_params() 
# Collecting modal data
# path_modes = datadir(name)
# file_modes = "$name"*"_modesdata.jld2" 
# obj = JLD2.load(joinpath(path_modes, file_modes))      # loads dictionary saved by DrWatson.save;
# dict_sym = Dict(Symbol(k) => v for (k,v) in obj)   # convert keys to Symbols
# dict_sym[:__file__] = file_modes 
# df = DataFrame([dict_sym])

# # Extracting modal analysis result
# res_dry = df.dfDry
# res_wet = df.dfWet
# Wet_freq = (res_wet[1][:,1])
# Dry_freq  = (res_dry[1][:,1])
# V_Dry = real.(res_dry[1][:,2])
# nωₙ = 10
# mat_Kmod = real.(df.K_mod_dry[1])
# mat_Mmod = real.(df.M_mod_dry[1])

function run_modal_superposition_integration(params::Beam_params, params_mod::Modal_params, case) 
  # Unpack input parameters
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

  if case == "WARMUP"       # Overwrite for coarser analysis
    order = 2              
    h = 0.5                 # mesh size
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
  α  = 0.249
   
  # Physics
  g = 9.81
  ρw = 1000                     # [C. Zhao / Michele] water density
  ρ_ratio = 4.5455             # ρ/ρ₀ (water/plate density)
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
  # Γf_to_Γ = findall(!,Γb_to_Γ_mask .| Γd1_to_Γ_mask) #.| Γd2_to_Γ_mask)     # for implementing radiation boundary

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

  # X = MultiFieldFESpace([U_Ω, U_Γκ, U_Γη])
  # Y = MultiFieldFESpace([V_Ω, V_Γκ, V_Γη])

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
  res_dry = df.dfDry
  res_wet = df.dfWet
  # Wet_freq = (res_wet[1][:,1])
  # Dry_freq  = (res_dry[1][:,1])
  V_Dry = (res_dry[1][:,2])
  V_Wet = (res_wet[1][:,2])
  # mat_Kmod = (df.K_mod_dry[1])
  # mat_Mmod = (df.M_mod_dry[1])


  # ==============================================
  #   # STEP 2: MODAL SUPERPOSITION
  # ==============================================
  
  if case == "DRY"
    Φ = [FEFunction(V_Γη, ComplexF64.(V_Dry[i])) for i in 1:nωₙ]
  elseif case == "WET" 
    Φ = [FEFunction(V_Γη, ComplexF64.(V_Wet[i])) for i in 1:nωₙ]
  elseif case == "WARMUP"
    Φ = [FEFunction(V_Γη, ComplexF64.(V_Dry[i])) for i in 1:nωₙ]       # Use dry mode for warmup
  end
  

  # ==============================================
  # Method 1: 
  # ==============================================
  # --------------------Start---------------------
  # ~

  î1 = VectorValue(1.0)

  V_p_Arr = [ ConstantFESpace(Ω,
    vector_type=Vector{ComplexF64},
    field_type=VectorValue{1,ComplexF64})
    for _ in 1:nωₙ ]    
  U_p_Arr = [ TrialFESpace(Vp) for Vp in V_p_Arr ]

  # MultiField — NO η (replaced by modal amplitudes)
  X = MultiFieldFESpace([U_Ω, U_Γκ, U_p_Arr...])
  Y = MultiFieldFESpace([V_Ω, V_Γκ, V_p_Arr...])

  # use p now as the superposition amplitude solution. 
  # We work in modal domain, so the solution must be converted back to physical domain by multiplying with the mode shapes Φ.
  # Modal to physical domain conversion functions
  η_modal(p)  = sum((pm⋅î1)*Φ[m] for (m,pm) in enumerate(p))
  v_modal(q)  = sum((qn⋅î1)*Φ[n] for (n,qn) in enumerate(q))
  
  ΔΦ = [Δ(Φ[m]) for m in 1:nωₙ]
  ∇Φ = [∇(Φ[m]) for m in 1:nωₙ]
  Δη_modal(p) = sum((pm⋅î1)*ΔΦ[m] for (m,pm) in enumerate(p))
  Δv_modal(q) = sum((qn⋅î1)*ΔΦ[n] for (n,qn) in enumerate(q))
  ∇η_modal(p) = sum((pm⋅î1)*∇Φ[m] for (m,pm) in enumerate(p))
  ∇v_modal(q) = sum((qn⋅î1)*∇Φ[n] for (n,qn) in enumerate(q))

  # a((ϕ, κ, p...), (w, u, q...)) = ∫( (1.0+0.0im)*∇(w)⋅∇(ϕ) )dΩ +
  #         ∫( βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ )dΓfs   +
  #         ∫( βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ᵢₙ*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
  #         ∫( βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ₒᵤₜ*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +    
  #         ∫(  im*ω*w*η_modal(p)  )dΓb  +
  #         ∫(  -ω^2*d₀*v_modal(q)*η_modal(p) )dΓb  +
  #         ∫(  g*v_modal(q)*η_modal(p) - im*ω*v_modal(q)*ϕ )dΓb  +
  #         ∫(  Dᵨ*Δv_modal(q)*Δη_modal(p)  )dΓb  +
  #         ∫(  Dᵨ * ( - jump(∇v_modal(q)⋅nΛb) * mean(Δη_modal(p)) - mean(Δv_modal(q)) * jump(∇η_modal(p)⋅nΛb)
  #                    + γ*( jump(∇v_modal(q)⋅nΛb) * jump(∇η_modal(p)⋅nΛb) ) ) )dΛb

  # l((w, u, q...)) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(u + αₕ*w) )dΓd1 



    a((ϕ,κ,p...),(w,u,q...)) = (∫( (1.0+0.0im)*∇(w)⋅∇(ϕ) )dΩ + 
    ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ )dΓfs   +
    ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ᵢₙ*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
    ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ₒᵤₜ*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
    ∫(  im*ω*w*η_modal(p)  )dΓb1  +
    ∫(  im*ω*w*η_modal(p)  )dΓb2  +
    ∫(  ( Dᵨ*Δv_modal(q)*Δη_modal(p) + A2*(∇v_modal(q)⋅∇η_modal(p)) + A3*v_modal(q)*η_modal(p) + A4*(∇v_modal(q)⋅∇(ϕ)) + A5*v_modal(q)*ϕ ) )dΓb1 +
    ∫(  ( Dᵨ_2*Δv_modal(q)*Δη_modal(p) + A2_2*(∇v_modal(q)⋅∇η_modal(p)) + A3_2*v_modal(q)*η_modal(p) + A4_2*(∇v_modal(q)⋅∇(ϕ)) + A5_2*v_modal(q)*ϕ ) )dΓb2 +
    ∫(  (Dᵨ) * ( - jump(∇v_modal(q)⋅nΛb1) * mean(Δη_modal(p)) - mean(Δv_modal(q)) * jump(∇η_modal(p)⋅nΛb1) + γ*( jump(∇v_modal(q)⋅nΛb1) * jump(∇η_modal(p)⋅nΛb1) ) ) )dΛb1 +
    ∫(  (Dᵨ_2) * ( - jump(∇v_modal(q)⋅nΛb2) * mean(Δη_modal(p)) - mean(Δv_modal(q)) * jump(∇η_modal(p)⋅nΛb2) + γ*( jump(∇v_modal(q)⋅nΛb2) * jump(∇η_modal(p)⋅nΛb2) ) ) )dΛb2 +
    ∫(  (mean(v_modal(q)) * ks2ᵨ * mean(η_modal(p))) + ( jump(∇v_modal(q)⋅nΛj1) * kr2ᵨ * jump(∇η_modal(p)⋅nΛj1) ) )dΛj1  + 
    ∫(  (ksᵨ*(v_modal(q)*η_modal(p)) + krᵨ*(∇v_modal(q)⋅∇η_modal(p))) )dΓₗ )
    # ∫(  (ksᵨ*(v_modal(q)*η_modal(p)) + krᵨ*(∇v_modal(q)⋅∇η_modal(p))) )dΓᵣ) 

  l((w,u,v)) =  ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(u + αₕ*w) )dΓd1
  # ~
  # ---------------------End----------------------


  # ==============================================
  # Method 2: For higher modes inclusion
  # ==============================================
  # --------------------Start---------------------
  # ~

  # # Unit vectors for extracting the m-th component of the VectorValue{nωₙ} modal field
  # e = [VectorValue(ntuple(j -> ComplexF64(j==m), nωₙ)...) for m in 1:nωₙ]

  # # Single VectorValue{nωₙ} constant field replaces nωₙ separate fields,
  # # reducing MultiFieldFESpace from (2+nωₙ) fields to 3 — avoids type-level stack overflow.
  # V_p = ConstantFESpace(Ω, vector_type=Vector{ComplexF64}, field_type=VectorValue{nωₙ,ComplexF64})
  # U_p = TrialFESpace(V_p)

  # X = MultiFieldFESpace([U_Ω, U_Γκ, U_p])
  # Y = MultiFieldFESpace([V_Ω, V_Γκ, V_p])
  # η_modal(p_tup) = sum((first(p_tup)⋅e[m])*Φ[m] for m in 1:nωₙ)
  # v_modal(q_tup) = sum((first(q_tup)⋅e[n])*Φ[n] for n in 1:nωₙ)

  # # Pre-compute beam length once, outside the bilinear form
  # area_Γb = sum(∫(1.0)dΓb)    # = Lb
  # S_mod = mat_Kmod .- ω^2 .* mat_Mmod

  # a((ϕ, κ, p...), (w, u, q...)) = ∫( (1.0+0.0im)*∇(w)⋅∇(ϕ) )dΩ +
  #         ∫( βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ )dΓfs +
  #         ∫( βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ
  #            - μ₂ᵢₙ*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
  #         ∫( βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ                  # [CHECK!]
  #            - μ₂ₒᵤₜ*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
  #         # ∫( -w*im*k*ϕ )dΓot +
  #         ∫( im*ω*w*η_modal(p) )dΓb +
  #         sum(∫( (first(q)⋅e[n])*Φ[n]*(g*η_modal(p) - im*ω*ϕ) )dΓb for n in 1:nωₙ) +
  #         sum(∫( (S_mod[n,m]/area_Γb) * (first(q)⋅e[n]) * (first(p)⋅e[m]) )dΓb for n in 1:nωₙ for m in 1:nωₙ)
  # l((w, u, q...)) = ∫( w*vᵢₙ )dΓin - ∫( ηd*w - ∇ₙϕd*(u + αₕ*w) )dΓd1
          
  # ~
  # ---------------------End----------------------

  #   a((ϕ,κ,η),(w,u,v)) =      ∫(  ∇(w)⋅∇(ϕ) )dΩ   +
  #   ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ )dΓfs   +
  #   ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ᵢₙ*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
  #   ∫(  βₕ*(u + αₕ*w)*(g*κ - im*ω*ϕ) + im*ω*w*κ - μ₂ₒᵤₜ*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
  #   ∫(  ( v*((-ω^2*d₀ + g)*η - im*ω*ϕ) + Dᵨ*Δ(v)*Δ(η) ) +  im*ω*w*η  )dΓb  +
  #   ∫(  Dᵨ * ( - jump(∇(v)⋅nΛb) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb) + γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) ) ) )dΛb 

          # ∫(  im*ω*w*η_modal(p)  )dΓb  +
          # ∫(  -ω^2*d₀*v*η )dΓb  +
          # ∫(  g*v*η_modal(p) - im*ω*v*ϕ )dΓb  +
          # ∫(  Dᵨ*Δ(v)*Δ(η)  )dΓb  +
          # ∫(  Dᵨ * ( - jump(∇(v)⋅nΛb) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb) + γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) ) ) )dΛb 




  println("[MSG] Constructing the FE operator for the modal superposition problem...")  
  op = AffineFEOperator(a, l, X, Y)
  mat_op = get_matrix(op)
  println("[MSG] FE operator constructed. Size: ", size(mat_op))
  vec_op = get_vector(op)
  println("[MSG] FE operator vector (RHS) constructed. Size: ", length(vec_op))

  println("[MSG] Solving modal superposition problem...")  
  # ϕₕ, κₕ, pₕ... = Gridap.solve(op)
  # ----------------------------------------
  ϕₕ, κₕ, pₕ... = Gridap.solve(op)

  # Reconstruct physical η from modal amplitudes
  println("[MSG] Reconstructing physical η solution from modal amplitudes...")  
  pₕ = collect(pₕ) 
  p_amplitudes = [get_free_dof_values(pₕ[n])[1] for n in 1:nωₙ]   # Vector{ComplexF64}
  # ----------------------------------------
  # p_dofs = get_free_dof_values(first(pₕ))  # Vector of length nωₙ
  # p_amplitudes = [p_dofs[n] for n in 1:nωₙ]

  # Reconstruct physical η from modal amplitudes (DOF-level)
  η_dofs_modes = [p_amplitudes[n] .* get_free_dof_values(Φ[n]) for n in 1:nωₙ]  # Vector of nωₙ DOF vectors

  # probe_points = [VectorValue(x, H) for x in range(xb₀, xb₁, length=5)]
  # xs = sort(unique([range(xb₀, xb₁, length=500); [p[1] for p in probe_points]]))
  # pts = [VectorValue(x, H) for x in xs]

  xs = range(xb₀, xb₁, length=length(V_Dry[1]))
  pts = [VectorValue(x, H) for x in xs]

  # Evaluate each mode individually at pts → Vector{Vector{ComplexF64}}, one per mode
  η_interp = [Interpolable(FEFunction(V_Γη, η_dofs_modes[n])) for n in 1:nωₙ]
  η_modes = [[η_interp[n](pt) for pt in pts] for n in 1:nωₙ]   # nωₙ × length(pts)

  data_superposition = Dict(
    :p      => p_amplitudes,
    :η_mode => η_modes,   # per-mode; sum subset outside to truncate
    :xs     => xs,
    :mat_op => mat_op,
    :vec_op => vec_op
   )
  save(datafile*name*"_superposition_INT_"*case*".jld2", data_superposition)

  println("[MSG] Done!")
  println("[MSG] Results saved to ", datafile*name*"_superposition_INT_"*case*".jld2")    
  return data_superposition
end

end


##

# include("test_modal_analysis.jl")

# import .Modal_Analysis: collect_results, solve_dispersion, run_modal_analysis

# case_beam = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038)
# case_modal = Modal_params(αRelax=0.8, nωₙ=10)
# time_modal = @elapsed begin
#   case1_modal = run_modal_analysis(case_beam, case_modal)
# end
# time_dry_superposition = @elapsed begin
#   case1_superposition = run_modal_superposition(case_beam, case_modal)
# end

# case_beam = Beam_params(Lb=10, ω_opt=4.397, H=1.1, hₚ=0.038)
# case_modal = Modal_params(αRelax=0.8, nωₙ=10)
# time_wet_superposition = @elapsed begin
#   case2_superposition = run_modal_superposition(case_beam, case_modal)
# end

# Karperaki_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Karperaki","Karperaki_w2_38.csv"); header=false))
# Zhao_5b_38 = DataFrame(CSV.File(datadir("Ref_data/Zhao","Zhao_fig5b_tp=0.038.csv"); header=false))
# x_karperaki = Karperaki_5b_38[:,1]
# η_karperaki = Karperaki_5b_38[:,2]
# x_zhao = Zhao_5b_38[:,1]
# η_zhao = Zhao_5b_38[:,2]

# η_modes = case2_superposition[:η_mode_vals]   # Vector{Vector{ComplexF64}}, one per mode
# p_sol = case2_superposition[:p]
# xs    = case2_superposition[:xs]
# mat_op = case2_superposition[:mat_op]
# vec_op = case2_superposition[:vec_op]
# norm_xs = xs .- minimum(xs)  # Normalize xs to start from 0
# κ₀ = 1.0 

# for i = 1:10
#     n_modes = i
#     η_sum = sum(η_modes[1:n_modes])
#     p = plot(x_zhao, η_zhao, label="Zhao", line=(:blue, :dash, 2))
#     plot!(x_karperaki, η_karperaki, label="Karperaki", line=(:green, 2), marker=(:green,:circle,3))
#     plot!(norm_xs, abs.(η_sum)./κ₀ , label="ηₕ from superposition", line=(:red, :solid, 3))
#     xlabel!("x")
#     ylabel!("|η|/κ₀")
#     title!("Surface elevation with $n_modes modes contribution")
#     ylims!(0,1.5)
#     display(p)
# end
  
# p_sol = case2_superposition[:p]
# nModes = 1:1:10
# plot(nModes, abs.(p_sol), xticks=nModes, xlabel="Mode number", ylabel="|pₙ|", title="Modal amplitudes solution")

