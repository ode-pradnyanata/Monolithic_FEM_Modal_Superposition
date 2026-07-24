using Parameters
using Gridap
using Printf
using WaveSpec
# using WaveSpec.Constants
using HydroElasticFEM: print_properties,  Resonator, BeamNoJoints
using HydroElasticFEM: PKG_ROOT
using HydroElasticFEM

bndType = "free" # "free" or "fixed"
analysisType = "complexMass" 
include("..\\src\\modes_beamNoJoints_ComplexMass.jl")       # [Update] Did not find PKG ROOT option
# include(joinpath(PKG_ROOT,
#   "src","Beam2D","Modal","modes_beamNoJoints_complexMass.jl"))


# Directory for results
resDir::String = "data/beam_modes_free/"


H0 = 25
ρw = BeamModes.Beam_params().ρw

# Define beam parameters
# ---------------------Start---------------------
beam2D = BeamNoJoints.Beam2D()
let
  global beam2D
  E = 250e6 #Pa
  ρ = 910 #kg/m3

  Lb = 40 #m
  h_outer = 0.25 #m
  h_inner = 0.05 #m 
  I = 1/12*(h_outer^3 - h_inner^3) #m4/m

  m = ρ*(h_outer - h_inner) #Mass per unit length unit width

  beam2D = BeamNoJoints.Beam2D(
    Lb,   # L
    m,   # m
    E,    # E
    I,    # I 
    0.0,    # τ
    BeamNoJoints.Free()
  )
  print_properties(beam2D)

  # Sanity check
  @printf(
    "[IMP] Total possible displaced water mass: %0.2f kg per unit width \n", 
    ρw * beam2D.L * h_outer)
end

beamName = "beam_mrho=" * @sprintf("%0.2f", beam2D.m/ρw) *
  "_EIrho=" * @sprintf("%0.0f", beam2D.EI/ρw)

# Domain positions
x0 = 0.0
xb0 = 0.0 + beam2D.L
xb1 = xb0 + beam2D.L
LΩ = beam2D.L + beam2D.L + beam2D.L
nx = 120
ny = 10
mesh_ry = 1.2 #Ratio for Geometric progression of eleSize
# ----------------------End----------------------


# Common parameters for all runs
paramsBase = BeamModes.Beam_params(

  order = 4,
  vtk_output = true,

  H0 = H0, #m #still-water depth
  
  nωₙ = 6, #number of natural frequencies to compute

  # Iterative solution for wet natural frequencies
  αRelax = 0.5,
  maxIter = 20  
)


caseDir = resDir*beamName
isdir(caseDir) || mkpath(caseDir)
# if( isdir(caseDir) )
#   rm(caseDir, recursive=true) #remove old data
#   @printf("Removed old data in %s\n", caseDir)
#   # return
# end
# mkdir(caseDir)    


# Update paramsBase for each run
params = BeamModes.Beam_params(
  paramsBase;

  resDir = caseDir,
  fileName = "beam",

  beam2D = beam2D,  

  # Domain 
  nx = nx,
  ny = ny,
  mesh_ry = mesh_ry, #Ratio for Geometric progression of eleSize
  LΩ = LΩ, 
  x0 = x0,
  xb0 = xb0,
  xb1 = xb1  
)

# Run case
xx = BeamModes.run_case(params)

xx_symbolic = Dict(Symbol(k) => v for (k, v) in xx)
using SparseArrays, Plots


mat_mass_mod = round.(xx_symbolic[:M_mod], digits=4)
@show mat_mass_mod
spy(mat_mass_mod .!= 0, legend=false, markersize=10)

mat_stiff_mod = round.(xx_symbolic[:K_mod], digits=8)
@show mat_stiff_mod
spy(mat_stiff_mod .!= 0, legend=false, markersize=10)

df_Dry = xx_symbolic[:dfDry]
df_Wet = xx_symbolic[:dfWet]

ωn_Dry = df_Dry[:,1]
ωn_Wet = df_Wet[:,1]
@show(ωn_Dry)

V_Dry = df_Dry[:,2]
V_Wet = df_Wet[:,2]

meff_Dry = df_Dry[:,3]
meff_Wet = df_Wet[:,3]

x = collect(range(1, size(V_Dry[1],1), step=1))

for i=1:1
  n=1
  Dry_abs = abs.(V_Wet[n])
  Dry_real = real.(V_Wet[n])
  Dry_imag = imag.(V_Wet[n])

  p = plot(x, Dry_abs, label="Wet")
  #  ylims=(0, 0.1)
  display(p)
end