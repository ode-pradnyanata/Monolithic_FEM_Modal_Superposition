#=
    READ THE OUTPUT DATA FROM THE ANALYSIS
=#

using Printf
using LinearAlgebra

case_name = "Case_5"
datafile = "data/$case_name/" 
isdir(datafile) || error("No folder is detected") 
path_modes = datadir(case_name)

# ================================================================
# [1] Extracting modal solution
# ================================================================
# -------------------------- start -------------------------------
begin
println("[MSG] Extracting Modal Solution...")
file_1 = "$case_name"*"_modesdata.jld2"
isfile(joinpath(path_modes, file_1)) || error("File is not available, check the directory!")    
obj1 = load(joinpath(path_modes, file_1))  
df1 = DataFrame(obj1)

# Extracting modal analysis result
result_dry = df1.dfDry
result_wet = df1.dfWet
ω_Wet = (result_wet[1][:,1])
ω_Dry = (result_dry[1][:,1])
V_Dry = (result_dry[1][:,2])
V_Wet = (result_wet[1][:,2])
x_modes = range(1, Int(size(V_Dry[1],1)), step=1)
nx_modeshape = length(x_modes)
Φw = hcat(V_Wet...)
Φd = hcat(V_Dry...)
println("[MSG] Extracted")
end
# --------------------------- end --------------------------------
# ================================================================


# ================================================================
# [2] Extracting modal matrices
# ================================================================
# -------------------------- start -------------------------------
begin
# INPUT
case = "DRY"
ω_opt = 2.5

println("[MSG] Extracting Modal Matrices...")
function select_modal_file(freq, path_modes, case)
  for digits in (3, 2, 1, 0)
    freq_r = round(freq, digits=digits)
    candidate = "Modal Matrices "*case*"/"*case_name*"_Modal_Mat_f$(@sprintf("%.3f", freq_r)).jld2"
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
isdir(datafile) || error("No folder is detected")
# path_modes = datadir(case_name)
file_2, freq_selected = select_modal_file(ω_opt, path_modes, case)

matrices = load(joinpath(path_modes, file_2))
Mmod = matrices["M_mod"]
Amod = matrices["A_mod"]
Smod = matrices["S_mod"]
Kmod = matrices["K_mod"]
Fmod = matrices["F_mod"]
Aᵣ_mod = real.(Amod) 
Aᵢ_mod = imag.(Amod)

# Differences of added mass to mass modal amplitude 
diff = diag(Aᵣ_mod).-diag(Mmod)
println("Difference between the modal amplitude of added mass (real) and mass:
[$case CONDITION]")
diff
end
# --------------------------- end --------------------------------
# ================================================================



# ================================================================
# -------------------------- start -------------------------------
begin
println("[MSG] Extracting Physical Matrices...")
# path_modes = datadir(case_name)
file_3 = "$case_name"*"_PhysMatrices.jld2"
isfile(joinpath(path_modes, file_3)) || error("File is not available, check the directory!")    
df = load(joinpath(path_modes, file_3))      # loads dictionary saved by DrWatson.save;

M11 = df["M11"]; S11 = df["S11"]
# K11w = df["K11w"]; K11d = df["K11d"]
# C12 = df["C12"]; C12f2 = df["C12f2"]
# C21  = df["C21"]
  
# K22 = df["K22"]; K22f1  = df["K22f1"]; K22f2 = df["K22f2"]
# C23f = df["C23f"]; C23k  = df["C23k"]

# C32 = df["C32"]; C32f = df["C32f"]
# K33 = df["K33"]

mass_total = sum(M11); sec_mass_total = sum(S11); 
println("Total mass, M11 = ", mass_total)
println("Total secondary mass, S11 =", sec_mass_total)
end
# --------------------------- end --------------------------------
# ================================================================


# ================================================================
# DISPERSION CALCULATION
# ================================================================
# function solve_dispersion(ω, H0)
#     f(k) = ω^2 - 9.81 * k * tanh(k * H0)
#     k_initial = ω^2 / 9.81       # Initial guess for k - Deep water approximation plus small offset
#     k_solution = find_zero(f, k_initial, Order2())
#     return k_solution
# end
# L = 2π/solve_dispersion(0.5, 1.1)