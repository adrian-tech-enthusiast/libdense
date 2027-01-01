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
 * @file known_answer_unit_tests.c
 * @brief The tests of both passes with numbers that were calculated by hand.
 *
 * The layer has 3 inputs and 2 outputs, W = [[1, 2, 3], [4, 5, 6]] and b = [0.5, -1.5]:
 *
 * Formula: y0 =  0.5 + 1 * x0 + 2 * x1 + 3 * x2
 * Formula: y1 = -1.5 + 4 * x0 + 5 * x1 + 6 * x2
 */

#include <stddef.h>
#include <stdio.h>
#include <test.h>
#include "../include/dense.h"
#include "known_answer_unit_tests.h"
#include "test_layers.h"

/**
 * How far a result may be from the one that was calculated by hand.
 */
#define TOLERANCE 1e-13

/**
 * The shape of the layer, and the most rows here.
 */
#define INPUTS 3
#define OUTPUTS 2
#define MOST_ROWS 4

/**
 * What stands in the place of a gradient before the pass: no gradient here is so large, so a
 * pass that adds to it is seen.
 */
#define OLD_VALUE 99.0

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 80

/**
 * The parameters of the layer.
 */
static const double weights[OUTPUTS * INPUTS] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
static const double bias[OUTPUTS] = {0.5, -1.5};

/**
 * Four rows of inputs, and their outputs. For the row of zeros, the output is the bias.
 */
static const double input[MOST_ROWS * INPUTS] = {1.0, 2.0, 3.0, -1.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0};
static const double output[MOST_ROWS * OUTPUTS] = {14.5, 30.5, 6.5, 9.0, 0.5, -1.5, -1.5, -3.5};

/**
 * Check the output of the rows: each row alone, and all of them in one call.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_forward(const struct dense_layer *layer) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  double actual[MOST_ROWS * OUTPUTS];
  size_t failure_count = 0;
  for (size_t t = 0; t < MOST_ROWS; t++) {
    const struct dense_forward_pass single_row = {.input = &input[t * INPUTS], .output = &actual[t * OUTPUTS], .row_count = 1};
    enum dense_status status = dense_layer_forward(layer, &single_row);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "takes row %zu alone", t); // The room is enough for each number.
    failure_count += unit_test_report("dense_layer_forward()", name, status == DENSE_OK);
  }
  failure_count += unit_test_close_array("the output of each row alone", tolerance, actual, output, MOST_ROWS * OUTPUTS);
  double actual_rows[MOST_ROWS * OUTPUTS];
  const struct dense_forward_pass all_rows = {.input = input, .output = actual_rows, .row_count = MOST_ROWS};
  enum dense_status status = dense_layer_forward(layer, &all_rows);
  failure_count += unit_test_report("dense_layer_forward()", "takes the four rows", status == DENSE_OK);
  return failure_count + unit_test_close_array("the output of four rows", tolerance, actual_rows, output, MOST_ROWS * OUTPUTS);
}

/**
 * The gradients of a pass, for at most 2 rows.
 */
struct gradients {

  /**
   * The gradient of the input.
   *
   * @var double d_input[2 * INPUTS].
   */
  double d_input[2 * INPUTS];

  /**
   * The gradient of the weights.
   *
   * @var double d_weight[OUTPUTS * INPUTS].
   */
  double d_weight[OUTPUTS * INPUTS];

  /**
   * The gradient of the bias.
   *
   * @var double d_bias[OUTPUTS].
   */
  double d_bias[OUTPUTS];
};

/**
 * The gradient of the output of the first two rows.
 */
static const double d_output[2 * OUTPUTS] = {1.0, 2.0, 0.5, -1.0};

/**
 * The gradients of the first row alone. That of the bias is d_output. That of the weights is
 * d_output times the input, 1 * (1, 2, 3) and 2 * (1, 2, 3). That of the input is
 * (1 * 1 + 4 * 2, 2 * 1 + 5 * 2, 3 * 1 + 6 * 2).
 */
static const struct gradients one_row = {.d_input = {9.0, 12.0, 15.0}, .d_weight = {1.0, 2.0, 3.0, 2.0, 4.0, 6.0}, .d_bias = {1.0, 2.0}};

/**
 * The gradients of both rows. Those of the weights are the sums
 * 1 * (1, 2, 3) + 0.5 * (-1, 0.5, 2) and 2 * (1, 2, 3) - 1 * (-1, 0.5, 2).
 */
static const struct gradients two_rows = {.d_input = {9.0, 12.0, 15.0, -3.5, -4.0, -4.5}, .d_weight = {0.5, 2.25, 4.0, 3.0, 3.5, 4.0}, .d_bias = {1.5, 1.0}};

/**
 * Write OLD_VALUE to every place of an array.
 *
 * @param double *values
 *   The array.
 * @param size_t count
 *   How many values it has.
 */
static void fill_with_old_value(double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] = OLD_VALUE;
  }
}

/**
 * Check the gradients of one row or of two rows.
 *
 * @param struct dense_layer *layer
 *   The layer.
 * @param size_t row_count
 *   The number of rows.
 * @param const struct gradients *expected
 *   The right gradients.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_backward(struct dense_layer *layer, size_t row_count, const struct gradients *expected) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  struct layer_arrays arrays = find_arrays(layer);
  double d_input[2 * INPUTS];
  fill_with_old_value(d_input, 2 * INPUTS);
  fill_with_old_value(arrays.d_weight, OUTPUTS * INPUTS);
  fill_with_old_value(arrays.d_bias, OUTPUTS);
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .row_count = row_count};
  enum dense_status status = dense_layer_backward(layer, &pass);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "takes a block of %zu", row_count); // The room is enough for each number.
  size_t failure_count = unit_test_report("dense_layer_backward()", name, status == DENSE_OK);
  (void)snprintf(name, sizeof(name), "the gradient of the input, for a block of %zu", row_count); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, d_input, expected->d_input, row_count * INPUTS);
  (void)snprintf(name, sizeof(name), "the gradient of the weights, for a block of %zu", row_count); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, arrays.d_weight, expected->d_weight, OUTPUTS * INPUTS);
  (void)snprintf(name, sizeof(name), "the gradient of the bias, for a block of %zu", row_count); // The room is enough for each number.
  return failure_count + unit_test_close_array(name, tolerance, arrays.d_bias, expected->d_bias, OUTPUTS);
}

/**
 * Check the two rows in two calls: the first one writes its gradient over what is there, and the
 * second one adds to it. So the sums are those of both rows, and each row has its own d_input.
 *
 * @param struct dense_layer *layer
 *   The layer.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_added_row(struct dense_layer *layer) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  struct layer_arrays arrays = find_arrays(layer);
  double d_input[2 * INPUTS];
  fill_with_old_value(d_input, 2 * INPUTS);
  fill_with_old_value(arrays.d_weight, OUTPUTS * INPUTS);
  fill_with_old_value(arrays.d_bias, OUTPUTS);
  const struct dense_backward_pass first = {.input = input, .d_output = d_output, .d_input = d_input, .row_count = 1};
  const struct dense_backward_pass second = {.input = &input[INPUTS], .d_output = &d_output[OUTPUTS], .d_input = &d_input[INPUTS], .row_count = 1};
  enum dense_status first_status = dense_layer_backward(layer, &first);
  enum dense_status second_status = dense_layer_add_backward(layer, &second);
  size_t failure_count = unit_test_report("dense_layer_add_backward()", "takes a second row", first_status == DENSE_OK && second_status == DENSE_OK);
  failure_count += unit_test_close_array("the gradient of the input, for a second row that is added", tolerance, d_input, two_rows.d_input, 2 * INPUTS);
  failure_count += unit_test_close_array("the gradient of the weights, for a second row that is added", tolerance, arrays.d_weight, two_rows.d_weight, OUTPUTS * INPUTS);
  return failure_count + unit_test_close_array("the gradient of the bias, for a second row that is added", tolerance, arrays.d_bias, two_rows.d_bias, OUTPUTS);
}

/**
 * Check the smallest layer, with one input and one output.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_smallest_layer(void) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  static const double one_weight = 0.7;
  static const double no_bias = 0.0;
  struct dense_layer *layer = create_test_layer(1, 1, &one_weight, &no_bias);
  if (layer == NULL) {
    return 1;
  }
  static const double one_input = -2.0;
  double one_output = OLD_VALUE;
  const struct dense_forward_pass pass = {.input = &one_input, .output = &one_output, .row_count = 1};
  enum dense_status status = dense_layer_forward(layer, &pass);
  dense_layer_destroy(&layer);
  size_t failure_count = unit_test_report("dense_layer_forward()", "takes the smallest layer", status == DENSE_OK);
  return failure_count + unit_test_close_value("the output of the smallest layer", tolerance, one_output, -1.4);
}

/** {@inheritdoc} */
size_t run_known_answer_unit_tests(void) {
  struct dense_layer *layer = create_test_layer(INPUTS, OUTPUTS, weights, bias);
  if (layer == NULL) {
    return 1;
  }
  size_t failure_count = check_forward(layer);
  failure_count += check_backward(layer, 1, &one_row);
  failure_count += check_backward(layer, 2, &two_rows);
  failure_count += check_added_row(layer);
  dense_layer_destroy(&layer);
  failure_count += check_smallest_layer();
  return failure_count;
}
