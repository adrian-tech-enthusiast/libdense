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
 * @file test_layers.c
 * @brief Layers with known parameters, for the tests.
 */

#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <parameter.h>
#include <test.h>
#include "test_layers.h"

/** {@inheritdoc} */
struct layer_arrays find_arrays(struct dense_layer *layer) {
  struct parameter_block blocks[2];
  size_t block_count = dense_layer_list_parameters(layer, blocks, 2);
  if (block_count != 2) {
    return (struct layer_arrays){.weights = NULL, .bias = NULL, .d_weight = NULL, .d_bias = NULL};
  }
  return (struct layer_arrays){.weights = blocks[0].values, .bias = blocks[1].values, .d_weight = blocks[0].gradient, .d_bias = blocks[1].gradient};
}

/** {@inheritdoc} */
struct dense_layer* create_zero_layer(size_t in_features, size_t out_features) {
  const struct dense_shape shape = {.in_features = in_features, .out_features = out_features};
  struct dense_layer *layer = NULL;
  enum dense_status status = dense_layer_create(&shape, &layer);
  struct layer_arrays arrays = find_arrays(layer);
  if (status != DENSE_OK || arrays.weights == NULL) {
    dense_layer_destroy(&layer);
    (void)unit_test_report("dense_layer_create()", "gives a small layer with two blocks of parameters", false); // The caller counts it: it gets no layer.
  }
  return layer;
}

/** {@inheritdoc} */
struct dense_layer* create_test_layer(size_t in_features, size_t out_features, const double *weights, const double *bias) {
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return NULL;
  }
  struct layer_arrays arrays = find_arrays(layer);
  memcpy(arrays.weights, weights, in_features * out_features * sizeof(double));
  memcpy(arrays.bias, bias, out_features * sizeof(double));
  return layer;
}
