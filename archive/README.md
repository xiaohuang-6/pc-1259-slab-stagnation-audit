# PC-1259. Slab stagnation and exchange across the transition zone in a hotter early Earth

Stochastic reduced slab passage model with viscous speedup, thinning and rollback over a localized endothermic barrier. Paired control and hotter cases report heating coordinate, fraction stalled at the time horizon, downward and upward transport proxies. Vertical fluxes are diagnostic scores and do not enforce global return flow. Model coefficients are exploratory scenario ranges. No observational likelihood, posterior probability or real-world threshold is claimed. Array tasks repeat the uncertainty study with a different control parameter.

Dimensions and model parameters are recorded with the independent replicas. The small-grid execution check is available in continuation/glass/1259.json. Compile with g++ -O3 -march=znver3 -std=c++17 -fopenmp solve.cpp -o solve.

See run.sbatch for all parameters. Each task writes results_<index>.json with separate Slurm logs. Check convergence and run length before using any estimates. These are exploratory calculations.
