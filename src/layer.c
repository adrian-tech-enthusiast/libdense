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
#include <allocator_arrays.h>
#include <allocator_size.h>
#include <num.h>
#include <parameter.h>
#include <prng.h>
#include "../include/dense.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise stops here with the
 * message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdense needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * The most numbers that an array can have. Each pass asks for its rows, so their limit is
 * calculated once, when the layer is made.
 */
#define MOST_VALUES ((size_t)PTRDIFF_MAX / sizeof(double))

/**
 * How many arrays a layer has.
 */
#define ARRAY_COUNT 4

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
  size_t weight_count = allocator_size_multiply(shape->in_features, shape->out_features);
  return allocator_is_possible(weight_count, sizeof(double)) ? DENSE_OK : DENSE_TOO_LARGE;
}

/**
 * List the arrays of a layer with their sizes. Whatever is done with all of them goes through this
 * list, so another array needs one line here.
 *
 * @param struct dense_layer *layer
 *   The layer, whose sizes are set.
 * @param struct allocator_array arrays_out[static ARRAY_COUNT]
 *   Receives the list.
 */
static void list_arrays(struct dense_layer *layer, struct allocator_array arrays_out[static ARRAY_COUNT]) {
  size_t out_features = layer->shape.out_features;
  arrays_out[0] = (struct allocator_array){.doubles = &layer->weights, .count = layer->weight_count};
  arrays_out[1] = (struct allocator_array){.doubles = &layer->bias, .count = out_features};
  arrays_out[2] = (struct allocator_array){.doubles = &layer->weight_gradient, .count = layer->weight_count};
  arrays_out[3] = (struct allocator_array){.doubles = &layer->bias_gradient, .count = out_features};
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

  // The parameters are 0, so a layer that nobody gave weights computes nothing by accident.
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(layer, arrays);
  enum allocator_status status = allocator_create_arrays(arrays, ARRAY_COUNT);
  if (status != ALLOCATOR_OK) {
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
enum dense_status dense_layer_create_drawn(const struct dense_shape *shape, prng_uniform_function uniform, void *context, struct dense_layer **layer_out) {
  enum dense_status status = dense_layer_create(shape, layer_out);
  if (status != DENSE_OK) {
    return status;
  }
  status = dense_layer_init(*layer_out, uniform, context);
  if (status != DENSE_OK) {
    dense_layer_destroy(layer_out);
  }
  return status;
}

/** {@inheritdoc} */
void dense_layer_destroy(struct dense_layer **layer) {
  if (layer == NULL || *layer == NULL) {
    return;
  }
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(*layer, arrays);
  allocator_free_arrays(arrays, ARRAY_COUNT);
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
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(layer, arrays);
  for (size_t i = 0; i < ARRAY_COUNT; i++) {
    num_clear(*arrays[i].doubles, arrays[i].count);
  }
}

/** {@inheritdoc} */
enum dense_status dense_layer_reset(struct dense_layer *layer) {
  if (layer == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  clear_layer(layer);
  return DENSE_OK;
}

/** {@inheritdoc} */
enum dense_status dense_layer_init(struct dense_layer *layer, prng_uniform_function uniform, void *context) {
  if (layer == NULL || uniform == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  clear_layer(layer);
  double bound = 1.0 / sqrt((double)layer->shape.in_features);
  enum prng_status status = prng_fill_between(uniform, context, -bound, bound, layer->weights, layer->weight_count);
  if (status != PRNG_OK) {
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
