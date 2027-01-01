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
 * @file difference_unit_tests.c
 * @brief The tests that compare the gradients with finite differences.
 *
 * The loss is the sum of all outputs, so its gradient with respect to each output is 1. When a
 * number of the layer or of the input changes a little, the change of the loss says what its
 * gradient is.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <gradient_check.h>
#include <parameter.h>
#include <test.h>
#include "../include/dense.h"
#include "difference_unit_tests.h"
#include "test_layers.h"

/**
 * How far a number is moved. The loss is a straight line for each number alone, so a large step has
 * no error, and a power of 2 is moved without rounding.
 */
#define STEP 0.125

/**
 * The error of a right gradient is below it, as a part of the largest slope. Only the rounding
 * errors of the loss are left, which are about 1e-15.
 */
#define ERROR_LIMIT 1e-13

/**
 * The shape of the layer, and the most rows.
 */
#define INPUTS 4
#define OUTPUTS 3
#define MOST_ROWS 3

/**
 * How many blocks are checked: the input, the weights and the bias.
 */
#define BLOCK_COUNT 3

/**
 * The factors of the outputs in the loss. They all differ, so a gradient that takes the one of
 * another output is wrong.
 */
static const double loss_factors[MOST_ROWS * OUTPUTS] = {1.0, -2.0, 0.5, 1.5, 3.0, -1.0, 0.25, -0.5, 2.0};

/**
 * A layer, and the input of some rows.
 */
struct loss_case {

  /**
   * The layer.
   *
   * @var struct dense_layer *layer.
   */
  struct dense_layer *layer;

  /**
   * The input.
   *
   * @var double input[MOST_ROWS * INPUTS].
   */
  double input[MOST_ROWS * INPUTS];

  /**
   * The number of rows.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Calculate the loss: the sum of the outputs of all rows, each with its factor.
 *
 * @param void *context
 *   The struct loss_case: the layer and the input.
 *
 * @return double
 *   The loss; NaN when the forward pass fails, so that the check fails too.
 */
static double calculate_loss(void *context) {
  const struct loss_case *test = context;
  double output[MOST_ROWS * OUTPUTS];
  const struct dense_forward_pass pass = {.input = test->input, .output = output, .row_count = test->row_count};
  enum dense_status status = dense_layer_forward(test->layer, &pass);
  if (status != DENSE_OK) {
    return NAN;
  }
  double loss = 0.0;
  for (size_t i = 0; i < test->row_count * OUTPUTS; i++) {
    loss += loss_factors[i] * output[i];
  }
  return loss;
}

/**
 * Check the three gradients of some rows.
 *
 * @param struct loss_case *test
 *   The layer and the input.
 * @param const char *rows_name
 *   How many rows there are, in words.
 *
 * @return int
 *   How many checks failed.
 */
static int check_gradients(struct loss_case *test, const char *rows_name) {
  double d_input[MOST_ROWS * INPUTS];
  const struct dense_backward_pass pass = {.input = test->input, .d_output = loss_factors, .d_input = d_input, .row_count = test->row_count};
  enum dense_status pass_status = dense_layer_backward(test->layer, &pass);
  int failure_count = unit_test_report("dense_layer_backward()", pass_status == DENSE_OK, rows_name);

  // The layer lists its two parameters, and the input is one block more.
  size_t input_count = test->row_count * INPUTS;
  struct parameter_block blocks[BLOCK_COUNT] = {{.name = "input", .values = test->input, .gradient = d_input, .count = input_count}};
  size_t listed_count = dense_layer_list_parameters(test->layer, &blocks[1], BLOCK_COUNT - 1);
  const struct gradient_check_loss loss = {.calculate = calculate_loss, .context = test, .formula = GRADIENT_CHECK_TWO_LOSSES, .step = STEP, .error_limit = ERROR_LIMIT};
  struct gradient_check_result result;
  enum gradient_check_status status = gradient_check_list(blocks, BLOCK_COUNT, &loss, &result);
  size_t value_count = input_count + (OUTPUTS * INPUTS) + OUTPUTS;
  bool is_complete = (listed_count == BLOCK_COUNT - 1 && result.value_count == value_count);
  failure_count += unit_test_report(rows_name, is_complete, "the input, each weight and each bias are compared");
  const char *sentence = gradient_check_status_text(status);
  return failure_count + unit_test_report(rows_name, status == GRADIENT_CHECK_OK, sentence);
}

/** {@inheritdoc} */
int run_difference_unit_tests(void) {
  static const double draws[OUTPUTS * INPUTS] = {0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.85, 0.35, 0.65};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = OUTPUTS * INPUTS, .given_count = 0};
  struct dense_layer *layer = create_zero_layer(INPUTS, OUTPUTS);
  enum dense_status status = dense_layer_init(layer, unit_test_next_number, &planned);
  if (status != DENSE_OK) {
    dense_layer_destroy(&layer);
    (void)unit_test_report("dense_layer_init()", 0, "gives a small layer its weights"); // The group fails anyway.
    return EXIT_FAILURE;
  }
  struct loss_case test = {.layer = layer, .input = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2}, .row_count = 1};
  int failure_count = check_gradients(&test, "one row");
  test.row_count = MOST_ROWS;
  failure_count += check_gradients(&test, "three rows");
  dense_layer_destroy(&layer);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
