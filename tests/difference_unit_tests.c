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
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "difference_unit_tests.h"
#include "test_layers.h"

/**
 * How far a gradient may be from the finite difference.
 */
#define TOLERANCE 1e-6

/**
 * How far a number is moved to each side: so little that the loss is nearly a line there, and
 * so much that the rounding of the loss is far below the tolerance.
 */
#define STEP 1e-6

/**
 * The shape of the layer, and the most rows.
 */
#define INPUTS 4
#define OUTPUTS 3
#define MOST_ROWS 3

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
 * @param const struct loss_case *test
 *   The layer and the input.
 *
 * @return double
 *   The loss; NaN when the forward pass fails, so that each check with it fails too.
 */
static double calculate_loss(const struct loss_case *test) {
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
 * Compare a gradient with the finite differences.
 *
 * @param const struct loss_case *test
 *   The layer and the input.
 * @param double *values
 *   The numbers that the gradient is of: a part of the layer or of the input. Each one is moved
 *   and put back.
 * @param const double *gradient
 *   The gradient.
 * @param size_t count
 *   How many values there are.
 *
 * @return int
 *   How many are wrong.
 */
static int count_wrong_slopes(const struct loss_case *test, double *values, const double *gradient, size_t count) {
  int wrong_count = 0;
  for (size_t i = 0; i < count; i++) {
    double original = values[i];
    values[i] = original + STEP;
    double loss_above = calculate_loss(test);
    values[i] = original - STEP;
    double loss_below = calculate_loss(test);
    values[i] = original;
    double slope = (loss_above - loss_below) / (2.0 * STEP);
    double difference = fabs(gradient[i] - slope);
    // NaN is no small difference.
    wrong_count += (difference <= TOLERANCE) ? 0 : 1;
  }
  return wrong_count;
}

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
  int wrong_count = count_wrong_slopes(test, test->input, d_input, (size_t)test->rows * INPUTS);
  int failure_count = unit_test_report(function_name, wrong_count == 0, "gives the slope of the loss for each input");
  wrong_count = count_wrong_slopes(test, weights, d_weight, OUTPUTS * INPUTS);
  failure_count += unit_test_report(function_name, wrong_count == 0, "gives the slope of the loss for each weight");
  wrong_count = count_wrong_slopes(test, bias, d_bias, OUTPUTS);
  return failure_count + unit_test_report(function_name, wrong_count == 0, "gives the slope of the loss for each bias");
}

/** {@inheritdoc} */
int run_difference_unit_tests(void) {
  static const double draws[OUTPUTS * INPUTS] = {0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.85, 0.35, 0.65};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = OUTPUTS * INPUTS, .given_count = 0};
  struct dense_layer *layer = create_zero_layer(INPUTS, OUTPUTS);
  if (layer == NULL || dense_layer_init(layer, unit_test_next_number, &planned) != 0) {
    dense_layer_destroy(layer);
    (void)unit_test_report("dense_layer_init()", 0, "gives a small layer its weights");  // The group fails anyway.
    return EXIT_FAILURE;
  }
  struct loss_case test = {.layer = layer, .input = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2}, .rows = 1};
  int failure_count = check_gradients(&test, "dense_layer_backward()");
  test.rows = MOST_ROWS;
  failure_count += check_gradients(&test, "dense_layer_backward_rows()");
  dense_layer_destroy(layer);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
