using CairoMakie, Enzyme, LinearAlgebra, Statistics, Random
using Parameters, UnPack, LaTeXStrings
using DSP, FFTW, JLD2
using NLPModels, MadNLP

# Chosen random seed 649, will be used for all experiments 
Random.seed!(649)

include("adjoint_rossby_stuff.jl")
include("dyn_system_julia.jl")