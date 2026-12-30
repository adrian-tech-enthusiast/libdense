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
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "difference_unit_tests.h"
#include "test_layers.h"

/**
 * How far a gradient may be from the slope that is measured.
 */
#define TOLERANCE 1e-9

/**
 * How far a number is moved to measure a slope: a good step for numbers around 1.
 */
#define STEP 1e-4

/**
 * The shape of the layer, and the most rows.
 */
#define INPUTS 4
#define OUTPUTS 3
#define MOST_ROWS 3

/**
 * The most numbers that one gradient is of: those of the input.
 */
#define MOST_VALUES (MOST_ROWS * INPUTS)

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 80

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
   * @var int rows.
   */
  int rows;
};

/**
 * Calculate the loss: the sum of the outputs of all rows.
 *
 * @param void *context
 *   The struct loss_case: the layer and the input.
 *
 * @return double
 *   The loss; NaN when the forward pass fails, so that each check with it fails too.
 */
static double calculate_loss(void *context) {
  const struct loss_case *test = context;
  double output[MOST_ROWS * OUTPUTS];
  int status = dense_layer_forward_rows(test->layer, test->input, output, test->rows);
  if (status != 0) {
    return NAN;
  }
  double loss = 0.0;
  for (int i = 0; i < test->rows * OUTPUTS; i++) {
    loss = loss + output[i];
  }
  return loss;
}

/**
 * A gradient, and what it is of.
 */
struct gradient_check {

  /**
   * What the gradient is of.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The numbers that it is of. Each one is moved and put back.
   *
   * @var double *values.
   */
  double *values;

  /**
   * The gradient.
   *
   * @var const double *gradient.
   */
  const double *gradient;

  /**
   * How many numbers there are, at most MOST_VALUES.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Check the three gradients of some rows.
 *
 * @param struct loss_case *test
 *   The layer and the input. One row goes to dense_layer_backward().
 * @param const char *function_name
 *   The function.
 *
 * @return int
 *   How many checks failed.
 */
static int check_gradients(struct loss_case *test, const char *function_name) {
  static const double d_output[MOST_ROWS * OUTPUTS] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  double d_input[MOST_ROWS * INPUTS];
  double d_weight[OUTPUTS * INPUTS];
  double d_bias[OUTPUTS];
  const struct dense_backward_pass pass = {.input = test->input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  int status = (test->rows == 1) ? dense_layer_backward(test->layer, &pass) : dense_layer_backward_rows(test->layer, &pass, test->rows);
  if (status != 0) {
    return unit_test_report(function_name, 0, "takes the arrays");
  }
  double *weights = dense_layer_weights(test->layer);
  double *bias = dense_layer_bias(test->layer);
  const struct gradient_check checks[] = {
    {"input", test->input, d_input, (size_t)test->rows * INPUTS},
    {"weights", weights, d_weight, OUTPUTS * INPUTS},
    {"bias", bias, d_bias, OUTPUTS},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++) {
    double slopes[MOST_VALUES] = {0.0};
    int slope_status = unit_test_measure_slopes(checks[i].values, checks[i].count, STEP, calculate_loss, test, slopes);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s, the gradient of the %s", function_name, checks[i].name); // The room is enough for each name.
    failure_count += unit_test_report(name, slope_status == 0, "the loss has a slope for each number");
    failure_count += unit_test_array(name, checks[i].gradient, slopes, checks[i].count, TOLERANCE);
  }
  return failure_count;
}

/** {@inheritdoc} */
int run_difference_unit_tests(void) {
  static const double draws[OUTPUTS * INPUTS] = {0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.85, 0.35, 0.65};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = OUTPUTS * INPUTS, .given_count = 0};
  struct dense_layer *layer = create_zero_layer(INPUTS, OUTPUTS);
  if (layer == NULL || dense_layer_init(layer, unit_test_next_number, &planned) != 0) {
    dense_layer_destroy(layer);
    (void)unit_test_report("dense_layer_init()", 0, "gives a small layer its weights"); // The group fails anyway.
    return EXIT_FAILURE;
  }
  struct loss_case test = {.layer = layer, .input = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2}, .rows = 1};
  int failure_count = check_gradients(&test, "dense_layer_backward()");
  test.rows = MOST_ROWS;
  failure_count += check_gradients(&test, "dense_layer_backward_rows()");
  dense_layer_destroy(layer);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
