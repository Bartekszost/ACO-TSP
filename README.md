# Ant Colony Optimization for the Travelling Salesman Problem

## 1. Problem statement

The **Traveling Salesman Problem (TSP)** is a classical NP-hard optimization problem where a salesman must visit each city exactly once and return to the starting point, minimizing the total travel distance. Even small instances of TSP can be computationally challenging, making it an excellent target for parallel and GPU-based computation.

One popular metaheuristic to solve TSP is **Ant Colony Optimization (ACO)**. It simulates a swarm of artificial ants that explore paths through the graph using both random exploration and accumulated pheromone trails to reinforce better solutions. Over many iterations, ants collectively converge toward near-optimal solutions. 

Our task was to implement the **Worker Ant baseline version** and the **Queen Ant version** based on this paper:

**Enhancing Data Parallelism for Ant Colony Optimisation on GPUs**  
Jose M. Cecilia, Jose M. Garcıa  
https://doi.org/10.1016/j.jpdc.2012.01.002

## 2. Implementation

My implementation consists of $3$ main stages.

### 2.1 Tour Construction

Tour construction phase consists of $2$ kernels:

- `compute_choice_info<<<num_cities, num_cities>>>`

It computes the `choice_info` matrix described in the paper based on `pheromone_value`, `alpha` constant and precomputed `heuristic` which is equal to $\frac{1}{\eta^{\beta}}$.

#### Tour contruction kernel

The tour contruction kenel depends on type argument of algorithm we choose.
S
For `WORKER` we have:

- `worker_tour_construction<<<num_ants, 1>>>`

Here I launch `num_ants` thread blocks and heavily rely on the constraint that `num_ants = num_cities` to utilize `shared memory` for optimization.

The kernel constructs the tours just like in the paper with the only optimization being storing the `visited` and `probs` arrays in shared memory.

For `QUEEN` we have:

- `queen_tour_construction<<<num_ants, num_cities>>>`

I launch `num_cities` threads for each block letting each one of them compute one of the `probs` in every iteration.

I then perform the Blelloch algorithm (https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda) to compute a prefix sum on the `probs` array.

And at the end of each iteration i use the prefix sum array with binary search to perform a optimized roulette, to choose a city.

In both versions at the end I update the `dev_tours` and `dev_tour_lengths` arrays.

### 2.2 Pheromone Update

In this phase I have $2$ kernels:

- `evaporate_pheromone<<<num_cities, num_cities>>>`

It evaporates the pheromone using the `EVAPORATE` parameter, each thread is responsible for one entry in the `pheromone` matrix.

- `update_pheromone<<<num_ants, num_cities>>>`

It uses the naive `atomic` approach described in the paper. I launch one thread for each edge in the `dev_tours` array and then I atomically add `1.0 / dev_tour_lengths[ant_id]` to the edge and it's reverse.

### 2.3 Best path reduction

I divided this part into $2$ kernels as well.

- `reduce_min<<<1, MAX_ANTS>>>`

It performs parallel reduction of `dev_tour_lengths` in shared memory to update `dev_best_tour_length` and `dev_best_tour_ant_id`, it uses naive parallel min reduction (similar to naive parallel scan described here: https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda).

- `copy_min_tour<<<1, num_cities>>>`

It just copies the route of `dev_best_route_ant_id` ant to `dev_best_route`.

At the end of the implementation i just copy `best_tour_length` and `best_tour_ant_id` back to the host and save them to the output file.

## 3. Optimizations

In both versions i store all constants (`alpha`, `evaportate`, `num_cities`, `num_ants`) in `constant memory`.

In both versions i use parallel instead of sequential min reduction.

In both versions I use the atomic version of `pheromone_update` instead of updating it on the host side or in a less parallelized manner.

In both versions I precompute the `choice_info` matrix every iteration.

I actually tried using scatter to gather algorithm described in the paper, but it performed a bit worse than the naive one.

In worker ant as descibed above i follow the paper with the only optimization being storing `visited` and `probs` arrays in the shared memory.

In queen ant I use binary search algorithm for the roulette and Blelloch algorithm for the prefix sum computation on the `probs` array.

I chose Blelloch algorithm, because it provided better numerical stability than the naive one, naive was up to `2-3` times faster than Blelloch, but it yielded much less accurate results.

## 4. Benchmarks

### 4.1 CUDA graphs

I only use the version with CUDA graphs, when compared to before I started utilizing them, it only yielded about `0-5%` speedup.

### 4.2 Runtime

All experiments were performed on the `entropy` cluster on the `gpu1` computation node with `8` NVIDIA Titan V GPUs all experiments were run with `NUM_ITER=NUM_CITIES` and the default parameters.

| Version / Dataset | d198   | a280   | lin318 | pcb442 | rat783  | pr1002 |
|-------------------|--------|--------|--------|--------|---------|--|
| Worker Ant        | 648ms  | 1794ms | 2615ms | 7221ms | 41497ms | 86722ms |
| Queen Ant         | 178ms  | 485ms  | 649ms  | 2492ms | 17654ms | 46497ms |

Averaged results over 10 benchmarks per dataset

![](execution_time_comparison.png)

### 4.3 Accuracies

In this table I present the average accuracies of the benchmarks


| Version / Dataset | d198   | a280   | lin318 | pcb442 | rat783  | pr1002 |
|-------------------|--------|--------|--------|--------|---------|--|
| Worker Ant        | 1.11  | 1.19 | 1.14 | 1.21 | 1.23 | 1.27 |
| Queen Ant         | 1.13  | 1.23  | 1.17  | 1.23 | 1.25 | 1.29 |

## 5. CUDA features

CUDA Graphs and `curand` are the only features that were not shown in the lab sessions that I used, I read: https://developer.nvidia.com/blog/cuda-graphs/ for the graphs. 