#include "./common/errors.h"
#include "./tsp_parser.h"
#include <iostream>
#include <fstream>
#include <string>
#include <unordered_set>
#include <curand_kernel.h>
#include <cfloat>
#include <iomanip>

#define MAX_CITIES 1024
#define MAX_ANTS 1024

// Constants for CUDA kernels
__constant__ int dev_num_ants;
__constant__ int dev_num_cities;
__constant__ float dev_alpha;
__constant__ float dev_evaporate;

// Random state init for each thread

__global__ void init_random_state(int seed, curandState *state)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    curand_init(seed, idx, 0, &state[idx]);
}

// Choice info kernel
__global__ void compute_choice_info(float *pheromone, float *heuristic, float *choice_info)
{
    int i = blockIdx.x;
    int j = threadIdx.x;

    if (i < dev_num_cities && j < dev_num_cities)
    {
        float pheromone_value = pheromone[i * dev_num_cities + j];
        float heuristic_value = heuristic[i * dev_num_cities + j];
        choice_info[i * dev_num_cities + j] = __powf(pheromone_value, dev_alpha) * heuristic_value;
    }
}

// Worker tour construction kernel
__global__ void worker_tour_construction(float *choice_info, float *distances, curandState *state, int *tours, float *tour_lengths)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= dev_num_ants)
        return;

    float tour_length = 0;
    int starting_city = curand(&state[tid]) % dev_num_cities;
    int current_city = starting_city;

    __shared__ bool visited[MAX_CITIES];
    __shared__ float probs[MAX_CITIES];

    for (int i = 0; i < dev_num_cities; i++)
        visited[i] = false;

    tours[tid * (dev_num_cities + 1)] = current_city;
    visited[current_city] = true;
    int tour_index = 1;

    while (tour_index < dev_num_cities)
    {
        float sum_probs = 0.0;
        for (int j = 0; j < dev_num_cities; j++)
        {
            if (!visited[j])
            {
                probs[j] = choice_info[current_city * dev_num_cities + j];
                sum_probs += probs[j];
            }
            else
                probs[j] = 0.0;
        }

        float r = curand_uniform(&state[tid]) * sum_probs;
        int j = 0;
        float p = probs[0];

        while (p < r && j < dev_num_cities)
        {
            j++;
            p += probs[j];
        }

        tours[tid * (dev_num_cities + 1) + tour_index] = j;
        visited[j] = true;
        tour_length += distances[current_city * dev_num_cities + j];
        current_city = j;
        tour_index++;
    }

    tours[tid * (dev_num_cities + 1) + dev_num_cities] = starting_city;
    tour_length += distances[current_city * dev_num_cities + starting_city];
    tour_lengths[tid] = tour_length;
}

__global__ void queen_tour_construction(float *choice_info, float *distances, curandState *states, int *tours, float *tour_lengths)
{
    int local_tid = threadIdx.x;
    int block_id = blockIdx.x;

    float tour_length = 0;
    __shared__ int current_city;

    __shared__ bool visited[MAX_CITIES];
    __shared__ float probs[MAX_CITIES];
    __shared__ float sdata[MAX_CITIES];

    int starting_city = 0;

    visited[local_tid] = false;

    __syncthreads();

    if (local_tid == 0)
    {
        starting_city = curand(&states[block_id]) % dev_num_cities;
        current_city = starting_city;
        tours[block_id * (dev_num_cities + 1)] = current_city;
        visited[current_city] = true;
    }

    int tour_index = 1;

    __syncthreads();

    while (tour_index < dev_num_cities)
    {
        if (!visited[local_tid])
        {
            probs[local_tid] = choice_info[current_city * dev_num_cities + local_tid];
        }
        else
        {
            probs[local_tid] = 0.0;
        }

        // I utilized Blelloch algorithm for parallel prefix sum
        // https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda

        sdata[local_tid] = probs[local_tid];

        __syncthreads();

        // Upsweep:

        for (int d = 1; d < MAX_CITIES; d <<= 1)
        {
            int idx = (local_tid + 1) * (d << 1) - 1;
            if (idx < MAX_CITIES)
            {
                sdata[idx] += sdata[idx - d];
            }
            __syncthreads();
        }

        // Downsweep:

        if (local_tid == 0)
            sdata[MAX_CITIES - 1] = 0.0f;

        __syncthreads();

        for (int d = (MAX_CITIES >> 1); d > 0; d >>= 1)
        {
            int idx = (local_tid + 1) * (d << 1) - 1;
            if (idx < MAX_CITIES)
            {
                float c = sdata[idx - d];
                sdata[idx - d] = sdata[idx];
                sdata[idx] += c;
            }
            __syncthreads();
        }

        probs[local_tid] = sdata[local_tid] + probs[local_tid];
        __syncthreads();

        if (local_tid == 0)
        {
            float sum_probs = probs[dev_num_cities - 1];
            float rnd = curand_uniform(&states[block_id]) * sum_probs;

            int l = 0, r = dev_num_cities - 1;
            while (l < r)
            {
                int mid = (l + r) >> 1;
                if (probs[mid] < rnd)
                    l = mid + 1;
                else
                    r = mid;
            }
            tour_length += distances[current_city * dev_num_cities + l];
            current_city = l;
            tours[block_id * (dev_num_cities + 1) + tour_index] = current_city;
            visited[current_city] = true;
        }

        __syncthreads();
        tour_index++;
    }

    if (local_tid == 0)
    {
        tours[block_id * (dev_num_cities + 1) + dev_num_cities] = starting_city;
        tour_length += distances[current_city * dev_num_cities + starting_city];
        tour_lengths[block_id] = tour_length;
    }
}

__global__ void evaporate_pheromone(float *pheromone)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dev_num_cities * dev_num_cities)
        return;

    pheromone[tid] *= (1.0f - dev_evaporate);
}

__global__ void update_pheromone(float *pheromone, int *dev_tours, float *dev_tour_lengths)
{
    int ant = blockIdx.x;
    int routeIdx = threadIdx.x;

    float tour_length = dev_tour_lengths[ant];
    float delta = 1.0 / tour_length;

    int idx = ant * (dev_num_cities + 1) + routeIdx;
    int city1 = dev_tours[idx];
    int city2 = dev_tours[idx + 1];

    atomicAdd(&pheromone[dev_num_cities * city1 + city2], delta);
    atomicAdd(&pheromone[dev_num_cities * city2 + city1], delta);
}

__global__ void reduce_min(float *dev_tour_lengths, float *dev_best_tour_length, int *dev_best_tour_ant_id)
{
    __shared__ float shared_min[MAX_CITIES];
    __shared__ int shared_min_id[MAX_CITIES];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int local_tid = threadIdx.x;

    if (tid < dev_num_ants)
    {
        shared_min[local_tid] = dev_tour_lengths[tid];
        shared_min_id[local_tid] = tid;
    }
    else
    {
        shared_min[local_tid] = FLT_MAX;
        shared_min_id[local_tid] = -1;
    }
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1)
    {
        if (local_tid < i && shared_min[local_tid] > shared_min[local_tid + i])
        {
            shared_min[local_tid] = shared_min[local_tid + i];
            shared_min_id[local_tid] = shared_min_id[local_tid + i];
        }
        __syncthreads();
    }

    if (local_tid == 0)
    {
        if (shared_min[0] < *dev_best_tour_length)
        {
            *dev_best_tour_length = shared_min[0];
            *dev_best_tour_ant_id = shared_min_id[0];
        }
        else
            *dev_best_tour_ant_id = -1;
    }
}

__global__ void copy_min_tour(int *dev_tours, int *dev_best_tour_ant_id, int *dev_best_tour)
{
    if (*dev_best_tour_ant_id == -1)
        return;

    int tid = threadIdx.x;
    int idx = *dev_best_tour_ant_id * (dev_num_cities + 1);

    dev_best_tour[tid] = dev_tours[idx + tid];
}

void save_to_output_file(const char *output_file, int *best_tour, float best_tour_length, int num_cities)
{
    std::ofstream out(output_file);
    if (!out)
    {
        std::cerr << "Error opening output file." << std::endl;
        return;
    }

    out << best_tour_length << std::endl;

    int idx = 0;
    for (int i = 0; i < num_cities; ++i)
    {
        if (best_tour[i] == 0)
        {
            idx = i;
            break;
        }
    }

    for (int i = 0; i < num_cities; ++i)
    {
        out << best_tour[(idx + i) % num_cities] + 1 << " ";
    }
    out << std::endl;

    out.close();
}

int main(int argc, char *argv[])
{
    if (argc != 9)
    {
        std::cout << "Usage: " << argv[0] << " <input_file> <output_file> <TYPE> <NUM_ITER> <ALPHA> <BETA> <EVAPORATE> <SEED>" << std::endl;
        return 1;
    }

    char *input_file = argv[1];
    int num_cities;
    float *distances = nullptr;

    parse_input_file(input_file, &num_cities, &distances);
    int num_ants = num_cities;

    if (distances == nullptr)
    {
        std::cerr << "Failed to parse input file." << std::endl;
        return 1;
    }

    char *output_file = argv[2];
    std::string type = argv[3];
    int num_iter = std::stoi(argv[4]);
    float alpha = std::stof(argv[5]);
    float beta = std::stof(argv[6]);
    float evaporate = std::stof(argv[7]);
    int seed = std::stoi(argv[8]);

    // Calculate heuristic values
    float *heuristic = new float[num_cities * num_cities];
    for (int i = 0; i < num_cities; ++i)
        for (int j = 0; j < num_cities; ++j)
        {
            if (i == j)
                heuristic[i * num_cities + j] = 0.0;
            else
                heuristic[i * num_cities + j] = pow(1.0f / distances[i * num_cities + j], beta);
        }

    // Initialize pheromone matrix
    float *pheromone = new float[num_cities * num_cities];
    for (int i = 0; i < num_cities; ++i)
        for (int j = 0; j < num_cities; ++j)
        {
            if (i == j)
                pheromone[i * num_cities + j] = 0.0f;
            else
                pheromone[i * num_cities + j] = 1.0f / num_cities;
        }

    // Copy parsed arguments to constants in device code
    HANDLE_ERROR(cudaMemcpyToSymbol(dev_num_cities, &num_cities, sizeof(int)));
    HANDLE_ERROR(cudaMemcpyToSymbol(dev_alpha, &alpha, sizeof(float)));
    HANDLE_ERROR(cudaMemcpyToSymbol(dev_evaporate, &evaporate, sizeof(float)));
    HANDLE_ERROR(cudaMemcpyToSymbol(dev_num_ants, &num_ants, sizeof(int)));

    float *dev_pheromone;
    HANDLE_ERROR(cudaMalloc((void **)&dev_pheromone, num_cities * num_cities * sizeof(float)));
    HANDLE_ERROR(cudaMemcpy(dev_pheromone, pheromone, num_cities * num_cities * sizeof(float), cudaMemcpyHostToDevice));

    float *dev_heuristic;
    HANDLE_ERROR(cudaMalloc((void **)&dev_heuristic, num_cities * num_cities * sizeof(float)));
    HANDLE_ERROR(cudaMemcpy(dev_heuristic, heuristic, num_cities * num_cities * sizeof(float), cudaMemcpyHostToDevice));

    float *dev_distances;
    HANDLE_ERROR(cudaMalloc((void **)&dev_distances, num_cities * num_cities * sizeof(float)));
    HANDLE_ERROR(cudaMemcpy(dev_distances, distances, num_cities * num_cities * sizeof(float), cudaMemcpyHostToDevice));

    float *dev_choice_info;
    HANDLE_ERROR(cudaMalloc((void **)&dev_choice_info, num_cities * num_cities * sizeof(float)));

    int *dev_tours;
    HANDLE_ERROR(cudaMalloc((void **)&dev_tours, num_ants * (num_cities + 1) * sizeof(int)));

    float *dev_tour_lengths;
    HANDLE_ERROR(cudaMalloc((void **)&dev_tour_lengths, num_cities * sizeof(float)));

    float *dev_best_tour_length;
    HANDLE_ERROR(cudaMalloc((void **)&dev_best_tour_length, sizeof(float)));
    float best_tour_length = FLT_MAX;
    HANDLE_ERROR(cudaMemcpy(dev_best_tour_length, &best_tour_length, sizeof(float), cudaMemcpyHostToDevice));

    int *dev_best_tour_ant_id;
    HANDLE_ERROR(cudaMalloc((void **)&dev_best_tour_ant_id, sizeof(int)));

    int *dev_best_tour;
    HANDLE_ERROR(cudaMalloc((void **)&dev_best_tour, num_cities * sizeof(int)));

    cudaEvent_t start, stop;
    HANDLE_ERROR(cudaEventCreate(&start));
    HANDLE_ERROR(cudaEventCreate(&stop));

    HANDLE_ERROR(cudaEventRecord(start));

    // Initialize random seed
    curandState *dev_random_state;

    HANDLE_ERROR(cudaMalloc((void **)&dev_random_state, num_ants * sizeof(curandState)));
    init_random_state<<<1, num_ants>>>(seed, dev_random_state);
    HANDLE_ERROR(cudaDeviceSynchronize());

    // Capture the graph
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaGraph_t graph;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    compute_choice_info<<<num_cities, num_cities, 0, stream>>>(dev_pheromone, dev_heuristic, dev_choice_info);

    if (type == "WORKER")
        worker_tour_construction<<<num_ants, 1, 0, stream>>>(dev_choice_info, dev_distances, dev_random_state, dev_tours, dev_tour_lengths);
    else if (type == "QUEEN")
        queen_tour_construction<<<num_ants, num_cities, 0, stream>>>(dev_choice_info, dev_distances, dev_random_state, dev_tours, dev_tour_lengths);

    evaporate_pheromone<<<num_cities, num_cities, 0, stream>>>(dev_pheromone);

    update_pheromone<<<num_ants, num_cities, 0, stream>>>(dev_pheromone, dev_tours, dev_tour_lengths);

    reduce_min<<<1, MAX_ANTS, 0, stream>>>(dev_tour_lengths, dev_best_tour_length, dev_best_tour_ant_id);
    copy_min_tour<<<1, num_cities, 0, stream>>>(dev_tours, dev_best_tour_ant_id, dev_best_tour);

    cudaStreamEndCapture(stream, &graph);

    cudaGraphExec_t graphExec;
    HANDLE_ERROR(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // Main loop for the ACO algorithm
    for (int iter = 0; iter < num_iter; ++iter)
    {
        HANDLE_ERROR(cudaGraphLaunch(graphExec, stream));
        HANDLE_ERROR(cudaStreamSynchronize(stream));
    }

    HANDLE_ERROR(cudaEventRecord(stop, stream));
    HANDLE_ERROR(cudaEventSynchronize(stop));

    float *best_tour_length_host = new float;
    HANDLE_ERROR(cudaMemcpy(best_tour_length_host, dev_best_tour_length, sizeof(float), cudaMemcpyDeviceToHost));
    int *best_tour_host = new int[num_cities];
    HANDLE_ERROR(cudaMemcpy(best_tour_host, dev_best_tour, num_cities * sizeof(int), cudaMemcpyDeviceToHost));

    float milliseconds = 0;
    HANDLE_ERROR(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "Execution time: " << milliseconds << " miliseconds" << std::endl;

    HANDLE_ERROR(cudaFree(dev_heuristic));
    HANDLE_ERROR(cudaFree(dev_pheromone));
    HANDLE_ERROR(cudaFree(dev_distances));
    HANDLE_ERROR(cudaFree(dev_choice_info));
    HANDLE_ERROR(cudaFree(dev_tours));
    HANDLE_ERROR(cudaFree(dev_tour_lengths));
    HANDLE_ERROR(cudaFree(dev_best_tour_length));
    HANDLE_ERROR(cudaFree(dev_best_tour_ant_id));
    HANDLE_ERROR(cudaFree(dev_best_tour));
    HANDLE_ERROR(cudaFree(dev_random_state));
    HANDLE_ERROR(cudaGraphDestroy(graph));
    HANDLE_ERROR(cudaGraphExecDestroy(graphExec));
    HANDLE_ERROR(cudaStreamDestroy(stream));
    HANDLE_ERROR(cudaEventDestroy(start));
    HANDLE_ERROR(cudaEventDestroy(stop));
    HANDLE_ERROR(cudaDeviceReset());

    std::cout << "Best tour length: " << *best_tour_length_host << std::endl;

    float length = 0.0f;

    for (int i = 0; i < num_cities; i++)
    {
        length += distances[best_tour_host[i] * num_cities + best_tour_host[(i + 1) % num_cities]];
    }

    // Sanity check
    std::cout << "Tour length: " << length << std::endl;

    save_to_output_file(output_file, best_tour_host, *best_tour_length_host, num_cities);

    delete[] heuristic;
    delete[] pheromone;
    delete[] distances;
    delete[] best_tour_host;
    delete[] best_tour_length_host;

    return 0;
}