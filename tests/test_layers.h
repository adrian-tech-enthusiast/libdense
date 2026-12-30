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

#include "../include/dense.h"

/**
 * Create a layer whose parameters are all 0, and look at the places of its parameters: a test
 * that writes to them doesn't have to ask again.
 *
 * @param int in_features
 *   The number of inputs.
 * @param int out_features
 *   The number of outputs.
 *
 * @return struct dense_layer*
 *   The layer, which dense_layer_destroy() frees. NULL when the memory or a place is missing,
 *   and a failed check says so.
 */
struct dense_layer* create_zero_layer(int in_features, int out_features);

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
 *   The layer, as create_zero_layer() gives it.
 */
struct dense_layer* create_test_layer(int in_features, int out_features, const double *weights, const double *bias);

#endif // TEST_LAYERS_H
