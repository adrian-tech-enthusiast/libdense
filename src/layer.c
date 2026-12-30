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
 * @file layer.c
 * @brief A layer: its memory, and the way to its shape, its weights and its bias.
 */

#include <float.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator.h>
#include <num.h>
#include "../include/dense.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libdense needs an int of 32 bits: it counts the features and the rows");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdense needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * The largest number of values that an array can have: a size_t holds its size.
 */
#define MOST_VALUES (SIZE_MAX / sizeof(double))

/** {@inheritdoc} */
size_t dense_internal_weight_count(const struct dense_layer *layer) {
  return (size_t)layer->out_features * (size_t)layer->in_features;
}

/** {@inheritdoc} */
size_t dense_internal_find_most_rows(size_t in_features, size_t out_features) {
  size_t longest_row = num_larger_size(in_features, out_features);
  return MOST_VALUES / longest_row;
}

/** {@inheritdoc} */
int dense_internal_can_take_rows(const struct dense_layer *layer, int rows) {
  return rows >= 1 && (size_t)rows <= layer->most_rows;
}

/**
 * Tell whether a layer can have this shape: both numbers are positive, and a size_t can hold
 * the size of the weights.
 *
 * @param int in_features
 *   The number of input features.
 * @param int out_features
 *   The number of output features.
 *
 * @return int
 *   1 when it can; otherwise 0.
 */
static int is_shape_allowed(int in_features, int out_features) {
  if (in_features <= 0 || out_features <= 0) {
    return 0;
  }

  // It divides, because with a size_t of 32 bits the product could wrap around.
  return (size_t)in_features <= MOST_VALUES / (size_t)out_features;
}

/** {@inheritdoc} */
struct dense_layer* dense_layer_create(int in_features, int out_features) {
  if (!is_shape_allowed(in_features, out_features)) {
    return NULL;
  }
  struct dense_layer *layer = allocator_allocate(1, sizeof(*layer));
  if (layer == NULL) {
    return NULL;
  }
  layer->in_features = in_features;
  layer->out_features = out_features;
  layer->most_rows = dense_internal_find_most_rows((size_t)in_features, (size_t)out_features);
  size_t weight_count = dense_internal_weight_count(layer);

  // The parameters are 0, so a layer that nobody initialized computes nothing by accident.
  layer->weights = allocator_allocate_zeroed(weight_count, sizeof(double));
  layer->bias = allocator_allocate_zeroed((size_t)out_features, sizeof(double));
  if (layer->weights == NULL || layer->bias == NULL) {
    dense_layer_destroy(layer);
    return NULL;
  }
  return layer;
}

/** {@inheritdoc} */
void dense_layer_destroy(struct dense_layer *layer) {
  if (layer == NULL) {
    return;
  }
  allocator_free(layer->weights);
  allocator_free(layer->bias);
  allocator_free(layer);
}

/** {@inheritdoc} */
int dense_layer_in_features(const struct dense_layer *layer) {
  return (layer == NULL) ? 0 : layer->in_features;
}

/** {@inheritdoc} */
int dense_layer_out_features(const struct dense_layer *layer) {
  return (layer == NULL) ? 0 : layer->out_features;
}

/** {@inheritdoc} */
double* dense_layer_weights(struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->weights;
}

/** {@inheritdoc} */
double* dense_layer_bias(struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->bias;
}
