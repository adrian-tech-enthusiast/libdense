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

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <test.h>
#include <test_arrays.h>
#include <test_numbers.h>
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
   * The shape.
   *
   * @var struct dense_shape shape.
   */
  struct dense_shape shape;

  /**
   * What dense_layer_create() says.
   *
   * @var enum dense_status expected.
   */
  enum dense_status expected;
};

/**
 * The shapes. No array can hold the weights of the last five: there are more than PTRDIFF_MAX bytes
 * have room for, or the product of the two sizes wraps around and looks small.
 */
static const struct refused_shape refused_shapes[] = {
  {"no inputs", {.in_features = 0, .out_features = 2}, DENSE_BAD_ARGUMENT},
  {"no outputs", {.in_features = 2, .out_features = 0}, DENSE_BAD_ARGUMENT},
  {"one input more than an array can have", {.in_features = ((size_t)PTRDIFF_MAX / sizeof(double)) + 1, .out_features = 1}, DENSE_TOO_LARGE},
  {"one output more than an array can have", {.in_features = 1, .out_features = ((size_t)PTRDIFF_MAX / sizeof(double)) + 1}, DENSE_TOO_LARGE},
  {"inputs that went below 0", {.in_features = (size_t)(3 - 4), .out_features = 2}, DENSE_TOO_LARGE},
  {"outputs that went below 0", {.in_features = 2, .out_features = (size_t)(3 - 4)}, DENSE_TOO_LARGE},
  {"two sizes whose product wraps around to 0", {.in_features = (SIZE_MAX / 2) + 1, .out_features = 2}, DENSE_TOO_LARGE},
};

/**
 * Check the shapes that are refused.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_refused_shapes(void) {
  struct dense_layer *other = create_zero_layer(1, 1);
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_shapes) / sizeof(refused_shapes[0]); i++) {
    struct dense_layer *layer = other;
    enum dense_status status = dense_layer_create(&refused_shapes[i].shape, &layer);
    failure_count += unit_test_report("dense_layer_create() refuses", refused_shapes[i].reason, status == refused_shapes[i].expected && layer == NULL);
  }
  struct dense_layer *layer = other;
  enum dense_status status = dense_layer_create(NULL, &layer);
  failure_count += unit_test_report("dense_layer_create() refuses", "no shape", status == DENSE_BAD_ARGUMENT && layer == NULL);
  static const struct dense_shape shape = {.in_features = 1, .out_features = 1};
  status = dense_layer_create(&shape, NULL);
  failure_count += unit_test_report("dense_layer_create() refuses", "no place for the layer", status == DENSE_BAD_ARGUMENT);
  dense_layer_destroy(&other);
  return failure_count;
}

/**
 * Check that the pointer of a layer that is gone is NULL, and that nothing happens for NULL.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_destroyed_layer(void) {
  struct dense_layer *layer = create_zero_layer(2, 3);
  dense_layer_destroy(&layer);
  size_t failure_count = unit_test_report("dense_layer_destroy()", "sets the pointer to NULL", layer == NULL);
  dense_layer_destroy(&layer);
  dense_layer_destroy(NULL);
  return failure_count + unit_test_report("dense_layer_destroy()", "takes a layer that is gone, and no address", layer == NULL);
}

/**
 * Check the shape of a new layer, its parameters, and how many rows it takes: 2^63 bytes less one
 * hold 2^60 values less one, and the rows of the input and those of the output have to fit into
 * that.
 *
 * @param const struct dense_shape *shape
 *   The shape.
 * @param size_t most_rows
 *   The largest number of rows.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_new_layer(const struct dense_shape *shape, size_t most_rows) {
  struct dense_layer *layer = create_zero_layer(shape->in_features, shape->out_features);
  if (layer == NULL) {
    return 1;
  }
  static const double zeros[20] = {0.0};
  struct dense_shape given = dense_layer_shape(layer);
  struct layer_arrays arrays = find_arrays(layer);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a new layer with %zu inputs and %zu outputs", shape->in_features, shape->out_features); // The room is enough for each number.
  size_t failure_count = unit_test_report(name, "gives the number of its inputs", given.in_features == shape->in_features);
  failure_count += unit_test_report(name, "gives the number of its outputs", given.out_features == shape->out_features);
  failure_count += unit_test_report(name, "knows how many rows it takes", layer->most_rows == most_rows);
  size_t weight_count = shape->in_features * shape->out_features;
  bool are_weights_zero = unit_test_are_same_numbers(arrays.weights, zeros, weight_count);
  bool is_bias_zero = unit_test_are_same_numbers(arrays.bias, zeros, shape->out_features);
  bool is_d_weight_zero = unit_test_are_same_numbers(arrays.d_weight, zeros, weight_count);
  bool is_d_bias_zero = unit_test_are_same_numbers(arrays.d_bias, zeros, shape->out_features);
  failure_count += unit_test_report(name, "has parameters of 0", are_weights_zero && is_bias_zero);
  failure_count += unit_test_report(name, "has a gradient of 0", is_d_weight_zero && is_d_bias_zero);
  dense_layer_destroy(&layer);
  return failure_count;
}

/**
 * Check new layers of several shapes.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_new_layers(void) {
  static const struct dense_shape smallest = {.in_features = 1, .out_features = 1};
  static const struct dense_shape wide = {.in_features = 2, .out_features = 3};
  static const struct dense_shape narrow = {.in_features = 5, .out_features = 4};
  size_t failure_count = check_new_layer(&smallest, 1152921504606846975U);
  failure_count += check_new_layer(&wide, 384307168202282325U);
  return failure_count + check_new_layer(&narrow, 230584300921369395U);
}

/**
 * Four numbers that a generator gives. For the last three and 2 inputs, other forms of the formula,
 * such as bound * (u * 2 - 1), round to another number.
 */
static const double draws[] = {0.0, 0.15, 0.36, 0.52};

/**
 * Check the first weights of a layer, bit for bit, and that its generator is asked once for each.
 * The formula is -bound + u * 2 * bound for each number u, calculated from left to right.
 *
 * @param size_t in_features
 *   The number of inputs. The layer has 4 weights.
 * @param double bound
 *   The end of the range: 1 / sqrt(in_features).
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_first_weights(size_t in_features, double bound) {
  size_t out_features = 4 / in_features;
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return 1;
  }
  double expected[4];
  for (size_t i = 0; i < 4; i++) {
    double width = draws[i] * 2.0 * bound;
    expected[i] = -bound + width;
  }
  static const double zeros[4] = {0.0};
  struct layer_arrays arrays = find_arrays(layer);
  unit_test_mark_doubles(arrays.bias, out_features);
  unit_test_mark_doubles(arrays.d_weight, 4);
  unit_test_mark_doubles(arrays.d_bias, out_features);
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = 4, .given_count = 0};
  enum dense_status status = dense_layer_init(layer, unit_test_next_number, &planned);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the first weights of %zu inputs and %zu outputs", in_features, out_features); // The room is enough for each number.
  size_t failure_count = unit_test_report(name, "take one number each", status == DENSE_OK && planned.given_count == 4);
  failure_count += unit_test_identical(name, arrays.weights, expected, 4);
  (void)snprintf(name, sizeof(name), "the bias beside the first weights of %zu inputs", in_features); // The room is enough for each number.
  failure_count += unit_test_identical(name, arrays.bias, zeros, out_features);
  bool is_d_weight_zero = unit_test_are_same_numbers(arrays.d_weight, zeros, 4);
  bool is_d_bias_zero = unit_test_are_same_numbers(arrays.d_bias, zeros, out_features);
  failure_count += unit_test_report(name, "the gradient is 0 too", is_d_weight_zero && is_d_bias_zero);
  dense_layer_destroy(&layer);
  return failure_count;
}

/**
 * Check that the same numbers give the same weights, bit for bit, also in a layer that had other
 * weights before.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_same_numbers(void) {
  struct dense_layer *layer = create_zero_layer(2, 3);
  if (layer == NULL) {
    return 1;
  }
  static const double numbers[] = {0.2, 0.4, 0.6, 0.8, 0.1, 0.9};
  struct unit_test_planned_numbers planned = {.numbers = numbers, .count = 6, .given_count = 0};
  double first_weights[6];
  enum dense_status status = dense_layer_init(layer, unit_test_next_number, &planned);
  struct layer_arrays arrays = find_arrays(layer);
  for (size_t i = 0; i < 6; i++) {
    first_weights[i] = arrays.weights[i];
    arrays.weights[i] = 7.0;
  }

  // The six numbers begin again.
  enum dense_status second_status = dense_layer_init(layer, unit_test_next_number, &planned);
  size_t failure_count = unit_test_report("dense_layer_init()", "can be called again", status == DENSE_OK && second_status == DENSE_OK);
  failure_count += unit_test_identical("the weights of the same numbers", arrays.weights, first_weights, 6);
  dense_layer_destroy(&layer);
  return failure_count;
}

/**
 * Check that a layer that is created with its weights has those that dense_layer_init() gives, bit
 * for bit, and that its bias and its gradient are 0.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_drawn_layer(void) {
  struct dense_layer *expected = create_zero_layer(2, 3);
  if (expected == NULL) {
    return 1;
  }
  static const double numbers[] = {0.2, 0.4, 0.6, 0.8, 0.1, 0.9};
  struct unit_test_planned_numbers planned = {.numbers = numbers, .count = 6, .given_count = 0};
  enum dense_status init_status = dense_layer_init(expected, unit_test_next_number, &planned);

  // The six numbers begin again.
  const struct dense_shape shape = {.in_features = 2, .out_features = 3};
  struct dense_layer *drawn = NULL;
  enum dense_status status = dense_layer_create_drawn(&shape, unit_test_next_number, &planned, &drawn);
  size_t failure_count = unit_test_report("dense_layer_create_drawn()", "takes one number for each weight", init_status == DENSE_OK && status == DENSE_OK && planned.given_count == 12);
  if (status == DENSE_OK) {
    static const double zeros[6] = {0.0};
    struct layer_arrays arrays = find_arrays(drawn);
    const double *expected_weights = dense_layer_weights(expected);
    failure_count += unit_test_identical("the weights of a layer that is created with them", arrays.weights, expected_weights, 6);
    failure_count += unit_test_identical("the bias beside them", arrays.bias, zeros, 3);
    failure_count += unit_test_identical("the gradient of the weights beside them", arrays.d_weight, zeros, 6);
    failure_count += unit_test_identical("the gradient of the bias beside them", arrays.d_bias, zeros, 3);
  }
  dense_layer_destroy(&expected);
  dense_layer_destroy(&drawn);
  return failure_count;
}

/**
 * Check that the weights and the bias of the list can be written, and that the passes use the new
 * ones.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_new_parameters(void) {
  static const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  static const double bias[] = {7.0, 8.0, 9.0};
  static const double input[] = {1.0, 1.0};
  static const double expected[] = {10.0, 23.0, 21.0};
  struct dense_layer *layer = create_test_layer(2, 3, weights, bias);
  if (layer == NULL) {
    return 1;
  }
  struct layer_arrays arrays = find_arrays(layer);
  const double *weights_to_read = dense_layer_weights(layer);
  const double *bias_to_read = dense_layer_bias(layer);
  size_t failure_count = unit_test_array("the weights that a test wrote", weights_to_read, weights, 6);
  failure_count += unit_test_array("the bias that a test wrote", bias_to_read, bias, 3);
  arrays.weights[3] = 12.0;
  arrays.bias[2] = 10.0;
  double output[3];
  const struct dense_forward_pass pass = {.input = input, .output = output, .row_count = 1};
  enum dense_status status = dense_layer_forward(layer, &pass);
  failure_count += unit_test_report("dense_layer_forward()", "takes a layer with a new weight and a new bias", status == DENSE_OK);
  failure_count += unit_test_array("the output with a new weight and a new bias", output, expected, 3);
  dense_layer_destroy(&layer);
  return failure_count;
}

/** {@inheritdoc} */
size_t run_layer_unit_tests(void) {
  size_t failure_count = check_refused_shapes();
  failure_count += check_destroyed_layer();
  failure_count += check_new_layers();
  double bound = 1.0 / sqrt(2.0);
  failure_count += check_first_weights(2, bound);

  // The outputs would give a range up to 1.
  failure_count += check_first_weights(4, 0.5);
  failure_count += check_same_numbers();
  failure_count += check_drawn_layer();
  failure_count += check_new_parameters();
  return failure_count;
}
