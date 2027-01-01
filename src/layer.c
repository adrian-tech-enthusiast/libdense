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
 * @brief The life of a layer, its first values, and the way to its parameters.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator.h>
#include <num.h>
#include <parameter.h>
#include "../include/dense.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise stops here with the
 * message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdense needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * The most numbers that an array can have.
 */
#define MOST_VALUES (SIZE_MAX / sizeof(double))

/** {@inheritdoc} */
enum dense_status dense_internal_check_rows(const struct dense_layer *layer, size_t row_count) {
  if (row_count == 0) {
    return DENSE_BAD_ARGUMENT;
  }
  return (row_count <= layer->most_rows) ? DENSE_OK : DENSE_TOO_LARGE;
}

/**
 * Tell whether a layer can have these sizes.
 *
 * @param const struct dense_shape *shape
 *   The sizes.
 *
 * @return enum dense_status
 *   DENSE_OK, DENSE_BAD_ARGUMENT for a size of 0, or DENSE_TOO_LARGE.
 */
static enum dense_status check_shape(const struct dense_shape *shape) {
  if (shape->in_features == 0 || shape->out_features == 0) {
    return DENSE_BAD_ARGUMENT;
  }

  // It divides, because the product could wrap around.
  return (shape->in_features <= MOST_VALUES / shape->out_features) ? DENSE_OK : DENSE_TOO_LARGE;
}

/**
 * Get the memory of a layer, with every number 0.
 *
 * @param const struct dense_shape *shape
 *   The sizes, which were checked.
 *
 * @return struct dense_layer*
 *   The layer, or NULL when there is no memory.
 */
static struct dense_layer* get_memory(const struct dense_shape *shape) {
  struct dense_layer *layer = allocator_allocate_zeroed(1, sizeof(*layer));
  if (layer == NULL) {
    return NULL;
  }
  layer->shape = *shape;
  layer->weight_count = shape->in_features * shape->out_features;
  layer->most_rows = MOST_VALUES / num_larger_size(shape->in_features, shape->out_features);
  layer->weights = allocator_allocate_zeroed(layer->weight_count, sizeof(double));
  layer->bias = allocator_allocate_zeroed(shape->out_features, sizeof(double));
  layer->weight_gradient = allocator_allocate_zeroed(layer->weight_count, sizeof(double));
  layer->bias_gradient = allocator_allocate_zeroed(shape->out_features, sizeof(double));

  // The parameters are 0, so a layer that nobody gave weights computes nothing by accident.
  bool has_values = (layer->weights != NULL && layer->bias != NULL);
  bool has_gradient = (layer->weight_gradient != NULL && layer->bias_gradient != NULL);
  if (!has_values || !has_gradient) {
    dense_layer_destroy(&layer);
  }
  return layer;
}

/** {@inheritdoc} */
enum dense_status dense_layer_create(const struct dense_shape *shape, struct dense_layer **layer_out) {
  if (layer_out == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  *layer_out = NULL;
  if (shape == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  enum dense_status status = check_shape(shape);
  if (status != DENSE_OK) {
    return status;
  }
  *layer_out = get_memory(shape);
  return (*layer_out == NULL) ? DENSE_NO_MEMORY : DENSE_OK;
}

/** {@inheritdoc} */
void dense_layer_destroy(struct dense_layer **layer) {
  if (layer == NULL || *layer == NULL) {
    return;
  }
  allocator_free((*layer)->weights);
  allocator_free((*layer)->bias);
  allocator_free((*layer)->weight_gradient);
  allocator_free((*layer)->bias_gradient);
  allocator_free(*layer);
  *layer = NULL;
}

/**
 * Set the parameters of a layer and their gradient to 0.
 *
 * @param struct dense_layer *layer
 *   The layer.
 */
static void clear_layer(struct dense_layer *layer) {
  num_clear(layer->weights, layer->weight_count);
  num_clear(layer->bias, layer->shape.out_features);
  num_clear(layer->weight_gradient, layer->weight_count);
  num_clear(layer->bias_gradient, layer->shape.out_features);
}

/** {@inheritdoc} */
enum dense_status dense_layer_reset(struct dense_layer *layer) {
  if (layer == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  clear_layer(layer);
  return DENSE_OK;
}

/**
 * Draw every weight uniform in [-bound, bound], where bound is one over the square root of the
 * number of inputs: Glorot and Bengio, formula 1.
 *
 * @param struct dense_layer *layer
 *   The layer.
 * @param dense_uniform_function uniform
 *   The generator of the program.
 * @param void *context
 *   What the generator gets.
 *
 * @return bool
 *   true when every weight is drawn; false when the generator gives a number outside of [0, 1).
 *   The weights before it are drawn then.
 */
static bool draw_weights(struct dense_layer *layer, dense_uniform_function uniform, void *context) {
  double bound = 1.0 / sqrt((double)layer->shape.in_features);
  for (size_t i = 0; i < layer->weight_count; i++) {
    double draw = uniform(context);
    if (!num_is_probability_below_one(draw)) {
      return false;
    }
    layer->weights[i] = -bound + (draw * 2.0 * bound);
  }
  return true;
}

/** {@inheritdoc} */
enum dense_status dense_layer_init(struct dense_layer *layer, dense_uniform_function uniform, void *context) {
  if (layer == NULL || uniform == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  clear_layer(layer);
  bool are_drawn = draw_weights(layer, uniform, context);
  if (!are_drawn) {
    // No layer is left with a part of its weights drawn.
    num_clear(layer->weights, layer->weight_count);
    return DENSE_CALLBACK_FAILED;
  }
  return DENSE_OK;
}

/** {@inheritdoc} */
void dense_internal_collect_parameters(struct parameter_collector *collector, void *context) {
  const struct dense_layer *layer = context;
  const struct parameter_block weight = {.name = "weight", .values = layer->weights, .gradient = layer->weight_gradient, .count = layer->weight_count, .takes_decay = true};
  const struct parameter_block bias = {.name = "bias", .values = layer->bias, .gradient = layer->bias_gradient, .count = layer->shape.out_features};
  parameter_collect_block(collector, &weight);
  parameter_collect_block(collector, &bias);
}

/** {@inheritdoc} */
size_t dense_layer_list_parameters(struct dense_layer *layer, struct parameter_block *blocks_out, size_t room) {
  return parameter_fill_list(dense_internal_collect_parameters, layer, blocks_out, room);
}

/** {@inheritdoc} */
struct dense_shape dense_layer_shape(const struct dense_layer *layer) {
  const struct dense_shape no_shape = {.in_features = 0, .out_features = 0};
  return (layer == NULL) ? no_shape : layer->shape;
}

/** {@inheritdoc} */
const double* dense_layer_weights(const struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->weights;
}

/** {@inheritdoc} */
const double* dense_layer_bias(const struct dense_layer *layer) {
  return (layer == NULL) ? NULL : layer->bias;
}
