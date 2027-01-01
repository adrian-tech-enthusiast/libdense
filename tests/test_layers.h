/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file test_layers.h
 * @brief Layers with known parameters, for the tests.
 */

#ifndef TEST_LAYERS_H
#define TEST_LAYERS_H

#include <stddef.h>
#include "../include/dense.h"

/**
 * The arrays of a layer, as a program finds them: in the list of its parameters.
 */
struct layer_arrays {

  /**
   * The weights.
   *
   * @var double *weights.
   */
  double *weights;

  /**
   * The bias.
   *
   * @var double *bias.
   */
  double *bias;

  /**
   * The gradient of the weights.
   *
   * @var double *d_weight.
   */
  double *d_weight;

  /**
   * The gradient of the bias.
   *
   * @var double *d_bias.
   */
  double *d_bias;
};

/**
 * Find the arrays of a layer in the list of its parameters.
 *
 * @param struct dense_layer *layer
 *   The layer.
 *
 * @return struct layer_arrays
 *   The arrays. All of them are NULL when the layer doesn't list two blocks.
 */
struct layer_arrays find_arrays(struct dense_layer *layer);

/**
 * Create a layer whose parameters are all 0, and look at its arrays: a test that writes to them
 * doesn't have to ask again.
 *
 * @param size_t in_features
 *   The number of inputs.
 * @param size_t out_features
 *   The number of outputs.
 *
 * @return struct dense_layer*
 *   The layer, which dense_layer_destroy() frees. NULL when the memory or an array is missing, and
 *   a failed check says so.
 */
struct dense_layer* create_zero_layer(size_t in_features, size_t out_features);

/**
 * Create a layer with these parameters.
 *
 * @param size_t in_features
 *   The number of inputs.
 * @param size_t out_features
 *   The number of outputs.
 * @param const double *weights
 *   The weights: out_features rows with in_features values each.
 * @param const double *bias
 *   The bias, out_features values.
 *
 * @return struct dense_layer*
 *   The layer, as create_zero_layer() gives it.
 */
struct dense_layer* create_test_layer(size_t in_features, size_t out_features, const double *weights, const double *bias);

#endif // TEST_LAYERS_H
