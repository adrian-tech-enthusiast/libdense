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
 * @file special_number_unit_tests.c
 * @brief The tests of passes with NaN, with infinities and with zeros of both signs.
 *
 * Each case runs with one row and with several rows, and with a narrow and a wide layer: the
 * library calculates a wide block in another way than a narrow one.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "special_number_unit_tests.h"
#include "test_layers.h"

/**
 * The largest shape of a layer here, and the most rows.
 */
#define MOST_FEATURES 9
#define MOST_ROWS 5

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * A weight and an input that every place of a layer has, and what they give.
 */
struct special_case {

  /**
   * What the numbers are.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Each weight.
   *
   * @var double weight.
   */
  double weight;

  /**
   * Each value of the input, or of the output's gradient.
   *
   * @var double value.
   */
  double value;

  /**
   * Each result: a sum that starts at 0.0.
   *
   * @var double expected.
   */
  double expected;
};

/**
 * The cases. The last ones have products of -0.0.
 */
static const struct special_case special_cases[] = {
  {"NaN", 1.0, NAN, NAN},
  {"a weight of NaN", NAN, 1.0, NAN},
  {"infinity", 1.0, INFINITY, INFINITY},
  {"-infinity", 1.0, -INFINITY, -INFINITY},
  {"a weight of 0 and infinity", 0.0, INFINITY, NAN},
  {"a weight of 0 and a negative number", 0.0, -1.0, 0.0},
  {"-0.0", 1.0, -0.0, 0.0},
};

/**
 * Write one number to every place of an array.
 *
 * @param double *values
 *   The array.
 * @param size_t count
 *   The number of its values.
 * @param double value
 *   The number.
 */
static void fill(double *values, size_t count, double value) {
  for (size_t i = 0; i < count; i++) {
    values[i] = value;
  }
}

/**
 * Count the values that aren't the expected number. A 0.0 isn't a -0.0, and each NaN is like each
 * other one.
 *
 * @param const double *values
 *   The values.
 * @param size_t count
 *   How many there are.
 * @param double expected
 *   The number.
 *
 * @return size_t
 *   How many are another number.
 */
static size_t count_others(const double *values, size_t count, double expected) {
  size_t other_count = 0;
  for (size_t i = 0; i < count; i++) {
    bool is_same = unit_test_is_same_number(values[i], expected);
    other_count += (size_t)(!is_same);
  }
  return other_count;
}

/**
 * Check a case with the forward pass.
 *
 * @param const struct special_case *test
 *   The case.
 * @param const struct dense_layer *layer
 *   The layer, with the weight of the case and a bias of 0.0.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward(const struct special_case *test, const struct dense_layer *layer, size_t row_count) {
  double input[MOST_ROWS * MOST_FEATURES];
  double output[MOST_ROWS * MOST_FEATURES];
  struct dense_shape shape = dense_layer_shape(layer);
  fill(input, MOST_ROWS * MOST_FEATURES, test->value);
  const struct dense_forward_pass pass = {.input = input, .output = output, .row_count = row_count};
  enum dense_status status = dense_layer_forward(layer, &pass);
  size_t other_count = count_others(output, row_count * shape.out_features, test->expected);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s, %zu outputs, %zu rows", test->name, shape.out_features, row_count); // The room is enough for each name.
  return unit_test_report("the forward pass with", status == DENSE_OK && other_count == 0, name);
}

/**
 * Check a case with the backward pass: the output's gradient has the value of the case, and the
 * input its weight, so all three gradients get the numbers of the case.
 *
 * @param const struct special_case *test
 *   The case.
 * @param struct dense_layer *layer
 *   The layer, with the weight of the case. It has as many inputs as outputs.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward(const struct special_case *test, struct dense_layer *layer, size_t row_count) {
  double input[MOST_ROWS * MOST_FEATURES];
  double d_output[MOST_ROWS * MOST_FEATURES];
  double d_input[MOST_ROWS * MOST_FEATURES];
  fill(input, MOST_ROWS * MOST_FEATURES, test->weight);
  fill(d_output, MOST_ROWS * MOST_FEATURES, test->value);
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .row_count = row_count};
  enum dense_status status = dense_layer_backward(layer, &pass);
  struct dense_shape shape = dense_layer_shape(layer);
  struct layer_arrays arrays = find_arrays(layer);
  size_t features = shape.out_features;
  size_t other_count = count_others(d_input, row_count * features, test->expected);
  other_count += count_others(arrays.d_weight, features * features, test->expected);

  // The sums of the bias have no factor: they are the values themselves.
  double bias_sum = 0.0;
  for (size_t t = 0; t < row_count; t++) {
    bias_sum = bias_sum + test->value;
  }
  other_count += count_others(arrays.d_bias, features, bias_sum);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s, %zu outputs, %zu rows", test->name, features, row_count); // The room is enough for each name.
  return unit_test_report("the backward pass with", status == DENSE_OK && other_count == 0, name);
}

/**
 * Check all cases with a square layer.
 *
 * @param size_t features
 *   The number of its inputs, and of its outputs.
 *
 * @return int
 *   How many checks failed.
 */
static int check_layer(size_t features) {
  struct dense_layer *layer = create_zero_layer(features, features);
  if (layer == NULL) {
    return 1;
  }
  struct layer_arrays arrays = find_arrays(layer);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(special_cases) / sizeof(special_cases[0]); i++) {
    fill(arrays.weights, features * features, special_cases[i].weight);
    failure_count += check_forward(&special_cases[i], layer, 1);
    failure_count += check_forward(&special_cases[i], layer, MOST_ROWS);
    failure_count += check_backward(&special_cases[i], layer, 1);
    failure_count += check_backward(&special_cases[i], layer, MOST_ROWS);
  }
  dense_layer_destroy(&layer);
  return failure_count;
}

/**
 * Check a single row with a gradient of -0.0: its products are -0.0, and each gradient is 0.0.
 *
 * @return int
 *   How many checks failed.
 */
static int check_one_row(void) {
  struct dense_layer *layer = create_zero_layer(2, 1);
  if (layer == NULL) {
    return 1;
  }
  const double input[] = {3.0, 4.0};
  const double d_output[] = {-0.0};
  double d_input[2];
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .row_count = 1};
  struct layer_arrays arrays = find_arrays(layer);
  fill(arrays.d_weight, 2, -0.0);
  fill(arrays.d_bias, 1, -0.0);
  enum dense_status status = dense_layer_backward(layer, &pass);
  size_t other_count = count_others(d_input, 2, 0.0);
  other_count += count_others(arrays.d_weight, 2, 0.0);
  other_count += count_others(arrays.d_bias, 1, 0.0);
  dense_layer_destroy(&layer);
  return unit_test_report("dense_layer_backward()", status == DENSE_OK && other_count == 0, "gives 0.0 and not -0.0");
}

/**
 * Check that an output is -0.0 when its bias and all of its products are: the sum starts at the
 * bias, and not at 0.0. One product of 0.0 makes it 0.0.
 *
 * @param size_t features
 *   The number of inputs, and of outputs.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_negative_zeros(size_t features, size_t row_count) {
  double input[MOST_ROWS * MOST_FEATURES];
  double output[MOST_ROWS * MOST_FEATURES];
  struct dense_layer *layer = create_zero_layer(features, features);
  if (layer == NULL) {
    return 1;
  }
  size_t output_count = row_count * features;
  struct layer_arrays arrays = find_arrays(layer);
  fill(arrays.weights, features * features, 1.0);
  fill(arrays.bias, features, -0.0);
  fill(input, MOST_ROWS * MOST_FEATURES, -0.0);
  const struct dense_forward_pass pass = {.input = input, .output = output, .row_count = row_count};
  enum dense_status status = dense_layer_forward(layer, &pass);
  size_t other_count = count_others(output, output_count, -0.0);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%zu inputs and outputs, %zu rows", features, row_count); // The room is enough for each number.
  int failure_count = unit_test_report("a bias of -0.0 and products of -0.0 give -0.0:", status == DENSE_OK && other_count == 0, name);

  // The last input of each row.
  for (size_t t = 1; t <= row_count; t++) {
    input[(t * features) - 1] = 0.0;
  }
  status = dense_layer_forward(layer, &pass);
  other_count = count_others(output, output_count, 0.0);
  dense_layer_destroy(&layer);
  return failure_count + unit_test_report("a bias of -0.0 and one product of 0.0 give 0.0:", status == DENSE_OK && other_count == 0, name);
}

/** {@inheritdoc} */
int run_special_number_unit_tests(void) {
  int failure_count = check_layer(2);
  failure_count += check_layer(MOST_FEATURES);
  failure_count += check_one_row();
  failure_count += check_negative_zeros(2, 1);
  failure_count += check_negative_zeros(MOST_FEATURES, 1);
  failure_count += check_negative_zeros(2, 4);
  failure_count += check_negative_zeros(MOST_FEATURES, 4);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
