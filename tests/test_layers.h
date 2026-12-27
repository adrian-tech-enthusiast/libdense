/**
 * @file test_layers.h
 * @brief Layers with known parameters, for the tests.
 */
#ifndef TEST_LAYERS_H
#define TEST_LAYERS_H

#include "../include/dense.h"

/**
 * Create a layer with these parameters.
 *
 * @param int in_features
 *   The number of inputs.
 * @param int out_features
 *   The number of outputs.
 * @param const double *weights
 *   The weights, out_features x in_features values, row-major.
 * @param const double *bias
 *   The bias, out_features values.
 *
 * @return struct dense_layer*
 *   The layer, which dense_layer_destroy() frees. NULL when the memory is missing, and a
 *   failed check says so.
 */
struct dense_layer *create_test_layer(int in_features, int out_features, const double *weights, const double *bias);

#endif // TEST_LAYERS_H
