/**
 * @file test_layers.c
 * @brief Layers with known parameters, for the tests.
 */

#include <stddef.h>
#include <string.h>
#include <test.h>
#include "test_layers.h"

/** {@inheritdoc} */
struct dense_layer *create_test_layer(int in_features, int out_features, const double *weights, const double *bias) {
  struct dense_layer *layer = dense_layer_create(in_features, out_features);
  if (layer == NULL) {
    (void)unit_test_report("dense_layer_create()", 0, "has memory for a small layer");  // The caller counts it: it gets no layer.
    return NULL;
  }
  size_t bias_size = (size_t)out_features * sizeof(double);
  double *layer_weights = dense_layer_weights(layer);
  double *layer_bias = dense_layer_bias(layer);
  memcpy(layer_weights, weights, (size_t)in_features * bias_size);
  memcpy(layer_bias, bias, bias_size);
  return layer;
}
