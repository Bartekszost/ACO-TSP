#ifndef TSP_PARSER_H
#define TSP_PARSER_H

#include <string>
#include "tsp_parser.h"
#include <vector>
#include <sstream>
#include <iostream>
#include <fstream>
#include <cmath>

enum WeightType
{
    EUC_2D,
    CEIL_2D,
    GEO,
};

long int nint(double x)
{
    if (x >= 0)
        return (long int)(x + 0.5);
    else
        return (long int)(x - 0.5);
}

std::pair<double, double> get_lat_lon(const std::pair<double, double> &coord)
{
    double PI = 3.141592;
    int deg = (int)coord.first;
    double min = coord.first - deg;
    double lat = PI * (deg + 5.0 * min / 3.0) / 180.0;
    deg = (int)coord.second;
    min = coord.second - deg;
    double lon = PI * (deg + 5.0 * min / 3.0) / 180.0;
    return std::make_pair(lat, lon);
}

int geo_distance(const std::pair<double, double> &coord1, const std::pair<double, double> &coord2)
{
    std::pair<double, double> lat_lon_1 = get_lat_lon(coord1);
    std::pair<double, double> lat_lon_2 = get_lat_lon(coord2);

    double lat1 = lat_lon_1.first;
    double lon1 = lat_lon_1.second;
    double lat2 = lat_lon_2.first;
    double lon2 = lat_lon_2.second;

    double RRR = 6378.388;
    double q1 = std::cos(lon1 - lon2);
    double q2 = std::cos(lat1 - lat2);
    double q3 = std::cos(lat1 + lat2);

    return (int)(RRR * std::acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0);
}

void compute_distances(const std::vector<std::pair<double, double>> &coordinates, int num_cities, float *distances, WeightType weight_type)
{
    for (int i = 0; i < num_cities; i++)
    {
        for (int j = 0; j < num_cities; j++)
        {
            if (i == j)
            {
                distances[i * num_cities + j] = 0.0;
            }
            else
            {
                double dx = coordinates[i].first - coordinates[j].first;
                double dy = coordinates[i].second - coordinates[j].second;

                switch (weight_type)
                {
                case EUC_2D:
                    distances[i * num_cities + j] = (float)nint(std::sqrt(dx * dx + dy * dy));
                    break;
                case CEIL_2D:
                    distances[i * num_cities + j] = (float)std::ceil(std::sqrt(dx * dx + dy * dy));
                    break;
                case GEO:
                    distances[i * num_cities + j] = (float)geo_distance(coordinates[i], coordinates[j]);
                    break;
                default:
                    throw std::invalid_argument("Unsupported weight type");
                }
            }
        }
    }
}

void parse_input_file(const std::string &filename, int *num_cities, float **distances)
{
    WeightType weight_type;
    std::ifstream file(filename);
    if (!file.is_open())
    {
        throw std::runtime_error("Error opening file: " + filename);
    }

    std::string line;
    std::vector<std::pair<double, double>> coordinates;

    while (std::getline(file, line))
    {
        if (line.find("EDGE_WEIGHT_TYPE") != std::string::npos)
        {
            if (line.find("EUC_2D") != std::string::npos)
                weight_type = EUC_2D;
            else if (line.find("CEIL_2D") != std::string::npos)
                weight_type = CEIL_2D;
            else if (line.find("GEO") != std::string::npos)
                weight_type = GEO;
            else
                throw std::invalid_argument("Unsupported EDGE_WEIGHT_TYPE");
        }
        else if (line == "NODE_COORD_SECTION")
        {
            break;
        }
    }

    while (std::getline(file, line))
    {
        if (line == "EOF")
            break;

        std::istringstream iss(line);
        int id;
        double x, y;

        if (!(iss >> id >> x >> y))
            continue;

        coordinates.emplace_back(x, y);
    }

    *num_cities = coordinates.size();
    *distances = new float[*num_cities * *num_cities];

    compute_distances(coordinates, *num_cities, *distances, weight_type);

    file.close();
}

#endif // TSP_PARSER_H