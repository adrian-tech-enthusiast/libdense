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

#include <stddef.h>
#include <string.h>
#include <test.h>
#include "test_layers.h"

/** {@inheritdoc} */
struct dense_layer* create_zero_layer(int in_features, int out_features) {
  struct dense_layer *layer = dense_layer_create(in_features, out_features);
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  if (weights == NULL || bias == NULL) {
    dense_layer_destroy(layer);
    (void)unit_test_report("dense_layer_create()", 0, "gives a small layer with weights and a bias"); // The caller counts it: it gets no layer.
    return NULL;
  }
  return layer;
}

/** {@inheritdoc} */
struct dense_layer* create_test_layer(int in_features, int out_features, const double *weights, const double *bias) {
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return NULL;
  }
  size_t bias_size = (size_t)out_features * sizeof(double);
  double *layer_weights = dense_layer_weights(layer);
  double *layer_bias = dense_layer_bias(layer);
  memcpy(layer_weights, weights, (size_t)in_features * bias_size);
  memcpy(layer_bias, bias, bias_size);
  return layer;
}
