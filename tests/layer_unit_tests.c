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
 * @file layer_unit_tests.c
 * @brief The tests of a layer's shape, and of its first weights.
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "layer_unit_tests.h"
#include "test_layers.h"

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 80

/**
 * A shape that no layer can have.
 */
struct refused_shape {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * The number of inputs.
   *
   * @var int in_features.
   */
  int in_features;

  /**
   * The number of outputs.
   *
   * @var int out_features.
   */
  int out_features;
};

/**
 * The shapes. A size_t can't hold the size of the weights of the last one.
 */
static const struct refused_shape refused_shapes[] = {
  {"no inputs", 0, 2},
  {"no outputs", 2, 0},
  {"-3 inputs", -3, 2},
  {"-3 outputs", 2, -3},
  {"more weights than there can be", INT_MAX, INT_MAX},
};

/**
 * Check the shapes that are refused.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_shapes(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_shapes) / sizeof(refused_shapes[0]); i++) {
    struct dense_layer *layer = dense_layer_create(refused_shapes[i].in_features, refused_shapes[i].out_features);
    failure_count += unit_test_report("dense_layer_create() refuses", layer == NULL, refused_shapes[i].reason);
    dense_layer_destroy(layer);
  }

  // Nothing happens for NULL.
  dense_layer_destroy(NULL);
  return failure_count;
}

/**
 * A shape, and the largest number of rows that a layer with it takes.
 */
struct row_limit {

  /**
   * The number of inputs.
   *
   * @var size_t in_features.
   */
  size_t in_features;

  /**
   * The number of outputs.
   *
   * @var size_t out_features.
   */
  size_t out_features;

  /**
   * The largest number of rows.
   *
   * @var size_t most_rows.
   */
  size_t most_rows;
};

/**
 * Check the largest number of rows: 2^64 bytes less one hold 2^61 values less one, and the rows of
 * the input and those of the output have to fit into that.
 *
 * @return int
 *   How many checks failed.
 */
static int check_row_limits(void) {
  static const struct row_limit limits[] = {
    {1, 1, 2305843009213693951U},
    {2, 3, 768614336404564650U},
    {3, 2, 768614336404564650U},
    {2147483647, 1, 1073741824U},
    {1, 2147483647, 1073741824U},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++) {
    size_t most_rows = dense_internal_find_most_rows(limits[i].in_features, limits[i].out_features);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%zu inputs, %zu outputs: %zu", limits[i].in_features, limits[i].out_features, limits[i].most_rows); // The room is enough for each number.
    failure_count += unit_test_report("the largest number of rows", most_rows == limits[i].most_rows, name);
  }
  return failure_count;
}

/**
 * Check the shape of a new layer, its parameters, and how many rows it takes.
 *
 * @param int in_features
 *   The number of inputs.
 * @param int out_features
 *   The number of outputs.
 * @param size_t most_rows
 *   The largest number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_new_layer(int in_features, int out_features, size_t most_rows) {
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return 1;
  }
  static const double zeros[20] = {0.0};
  size_t weight_count = (size_t)in_features * (size_t)out_features;
  int given_inputs = dense_layer_in_features(layer);
  int given_outputs = dense_layer_out_features(layer);
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a new layer with %d inputs and %d outputs", in_features, out_features); // The room is enough for each number.
  int failure_count = unit_test_report(name, given_inputs == in_features, "gives the number of its inputs");
  failure_count += unit_test_report(name, given_outputs == out_features, "gives the number of its outputs");
  failure_count += unit_test_report(name, layer->most_rows == most_rows, "knows how many rows it takes");
  (void)snprintf(name, sizeof(name), "the weights of %d inputs and %d outputs", in_features, out_features); // The room is enough for each number.
  failure_count += unit_test_array(name, weights, zeros, weight_count, 0.0);
  (void)snprintf(name, sizeof(name), "the bias of %d inputs and %d outputs", in_features, out_features); // The room is enough for each number.
  failure_count += unit_test_array(name, bias, zeros, (size_t)out_features, 0.0);
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Four numbers that a generator gives. For the last three and 2 inputs, other forms of the formula,
 * such as bound * (u * 2 - 1), round to another number.
 */
static const double draws[] = {0.0, 0.15, 0.36, 0.52};

/**
 * Check the first weights of a layer, bit for bit, and that its generator is asked once for each.
 * The header promises the formula -bound + u * 2 * bound for each number u, calculated from left to
 * right.
 *
 * @param int in_features
 *   The number of inputs. The layer has 4 weights.
 * @param double bound
 *   The end of the range: 1 / sqrt(in_features).
 *
 * @return int
 *   How many checks failed.
 */
static int check_first_weights(int in_features, double bound) {
  int out_features = 4 / in_features;
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return 1;
  }
  double expected[4];
  for (int i = 0; i < 4; i++) {
    double width = draws[i] * 2.0 * bound;
    expected[i] = -bound + width;
  }
  static const double zeros[4] = {0.0};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = 4, .given_count = 0};
  int status = dense_layer_init(layer, unit_test_next_number, &planned);
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the first weights of %d inputs and %d outputs", in_features, out_features); // The room is enough for each number.
  int failure_count = unit_test_report(name, status == 0 && planned.given_count == 4, "take one number each");
  failure_count += unit_test_identical(name, weights, expected, 4);
  (void)snprintf(name, sizeof(name), "the bias beside the first weights of %d inputs", in_features); // The room is enough for each number.
  failure_count += unit_test_array(name, bias, zeros, (size_t)out_features, 0.0);
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Check that the same numbers give the same weights, bit for bit, also in a layer that had other
 * weights before.
 *
 * @return int
 *   How many checks failed.
 */
static int check_same_numbers(void) {
  struct dense_layer *layer = create_zero_layer(2, 3);
  if (layer == NULL) {
    return 1;
  }
  static const double numbers[] = {0.2, 0.4, 0.6, 0.8, 0.1, 0.9};
  struct unit_test_planned_numbers planned = {.numbers = numbers, .count = 6, .given_count = 0};
  double first_weights[6];
  int status = dense_layer_init(layer, unit_test_next_number, &planned);
  double *weights = dense_layer_weights(layer);
  for (int i = 0; i < 6; i++) {
    first_weights[i] = weights[i];
    weights[i] = 7.0;
  }

  // The six numbers begin again.
  status += dense_layer_init(layer, unit_test_next_number, &planned);
  int failure_count = unit_test_report("dense_layer_init()", status == 0, "can be called again");
  failure_count += unit_test_identical("the weights of the same numbers", weights, first_weights, 6);
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Check that the weights and the bias can be written, and that the passes use the new ones.
 *
 * @return int
 *   How many checks failed.
 */
static int check_new_parameters(void) {
  static const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  static const double bias[] = {7.0, 8.0, 9.0};
  static const double input[] = {1.0, 1.0};
  static const double expected[] = {10.0, 23.0, 21.0};
  struct dense_layer *layer = create_test_layer(2, 3, weights, bias);
  if (layer == NULL) {
    return 1;
  }
  double *layer_weights = dense_layer_weights(layer);
  double *layer_bias = dense_layer_bias(layer);
  int failure_count = unit_test_array("the weights that a test wrote", layer_weights, weights, 6, 0.0);
  failure_count += unit_test_array("the bias that a test wrote", layer_bias, bias, 3, 0.0);
  layer_weights[3] = 12.0;
  layer_bias[2] = 10.0;
  double output[3];
  int status = dense_layer_forward(layer, input, output);
  failure_count += unit_test_report("dense_layer_forward()", status == 0, "takes a layer with a new weight and a new bias");
  failure_count += unit_test_array("the output with a new weight and a new bias", output, expected, 3, 0.0);
  dense_layer_destroy(layer);
  return failure_count;
}

/** {@inheritdoc} */
int run_layer_unit_tests(void) {
  int failure_count = check_refused_shapes();
  failure_count += check_row_limits();
  failure_count += check_new_layer(2, 3, 768614336404564650U);
  failure_count += check_new_layer(5, 4, 461168601842738790U);
  double bound = 1.0 / sqrt(2.0);
  failure_count += check_first_weights(2, bound);

  // The outputs would give a range up to 1.
  failure_count += check_first_weights(4, 0.5);
  failure_count += check_same_numbers();
  failure_count += check_new_parameters();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
