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
 * @file refusal_unit_tests.c
 * @brief The tests of the calls that the library refuses.
 *
 * Arrays that share memory have a file of their own, shared_memory_unit_tests.c.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <prng.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "refusal_unit_tests.h"
#include "test_layers.h"

/**
 * The shape of the layer.
 */
#define INPUTS 2
#define OUTPUTS 3

/**
 * The largest number of rows of a layer whose limit is set by hand.
 */
#define ROWS_SET_BY_HAND 2

/**
 * The rows for which the arrays have values: one more than that limit. So a pass that should be
 * refused for its rows has no other reason.
 */
#define ARRAY_ROWS 3

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * The parameters of a layer, and the gradient of one that is made by hand.
 */
static double layer_weights[OUTPUTS * INPUTS] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
static double layer_bias[OUTPUTS] = {0.5, -0.5, 0.25};
static double layer_d_weight[OUTPUTS * INPUTS];
static double layer_d_bias[OUTPUTS];

/**
 * A layer whose largest number of rows is set by hand. One from dense_layer_create() takes more
 * rows than any computer has memory for.
 */
static struct dense_layer layer_set_by_hand = {
  .shape = {.in_features = INPUTS, .out_features = OUTPUTS},
  .weight_count = OUTPUTS * INPUTS,
  .most_rows = ROWS_SET_BY_HAND,
  .weights = layer_weights,
  .bias = layer_bias,
  .weight_gradient = layer_d_weight,
  .bias_gradient = layer_d_bias,
};

/**
 * The input and the output's gradient for ARRAY_ROWS rows.
 */
static const double rows_input[ARRAY_ROWS * INPUTS] = {1.0, -1.0, 2.0, 0.5, 3.0, 4.0};
static const double rows_d_output[ARRAY_ROWS * OUTPUTS] = {1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0};

/**
 * A forward pass that leaves something out, or has too few or too many rows.
 */
struct refused_pass {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * Whether there is a layer.
   *
   * @var bool has_layer.
   */
  bool has_layer;

  /**
   * The input.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * Whether there is a place for the output.
   *
   * @var bool has_place.
   */
  bool has_place;

  /**
   * The number of rows.
   *
   * @var size_t row_count.
   */
  size_t row_count;

  /**
   * What the function says.
   *
   * @var enum dense_status expected.
   */
  enum dense_status expected;
};

/**
 * The passes, for the layer whose limit is set by hand.
 */
static const struct refused_pass refused_passes[] = {
  {"no layer", false, rows_input, true, 1, DENSE_BAD_ARGUMENT},
  {"no input", true, NULL, true, 1, DENSE_BAD_ARGUMENT},
  {"no output", true, rows_input, false, 1, DENSE_BAD_ARGUMENT},
  {"no rows", true, rows_input, true, 0, DENSE_BAD_ARGUMENT},
  {"one row more than the limit that is set by hand", true, rows_input, true, ROWS_SET_BY_HAND + 1, DENSE_TOO_LARGE},
  {"the largest number for the rows", true, rows_input, true, SIZE_MAX, DENSE_TOO_LARGE},
};

/**
 * Check the forward passes that are refused, and the largest number of rows, which isn't.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward_passes(void) {
  double output[ARRAY_ROWS * OUTPUTS];
  unit_test_mark_values(output, ARRAY_ROWS * OUTPUTS, sizeof(double));
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_passes) / sizeof(refused_passes[0]); i++) {
    const struct refused_pass *test = &refused_passes[i];
    const struct dense_layer *layer = test->has_layer ? &layer_set_by_hand : NULL;
    const struct dense_forward_pass pass = {.input = test->input, .output = test->has_place ? output : NULL, .row_count = test->row_count};
    enum dense_status status = dense_layer_forward(layer, &pass);
    size_t change_count = unit_test_count_changes(output, ARRAY_ROWS * OUTPUTS, sizeof(double));
    failure_count += unit_test_report("dense_layer_forward() refuses", status == test->expected && change_count == 0, test->reason);
  }
  enum dense_status status = dense_layer_forward(&layer_set_by_hand, NULL);
  failure_count += unit_test_report("dense_layer_forward() refuses", status == DENSE_BAD_ARGUMENT, "no arrays");
  const struct dense_forward_pass empty = {.input = NULL};
  status = dense_layer_forward(&layer_set_by_hand, &empty);
  failure_count += unit_test_report("dense_layer_forward() refuses", status == DENSE_BAD_ARGUMENT, "a pass of nothing but zeros");
  const struct dense_forward_pass largest = {.input = rows_input, .output = output, .row_count = ROWS_SET_BY_HAND};
  status = dense_layer_forward(&layer_set_by_hand, &largest);
  size_t change_count = unit_test_count_changes(&output[ROWS_SET_BY_HAND * OUTPUTS], OUTPUTS, sizeof(double));
  return failure_count + unit_test_report("dense_layer_forward()", status == DENSE_OK && change_count == 0, "takes the largest number of rows, and writes nothing behind them");
}

/**
 * Mark the gradient of the layer that is made by hand, and the place for the one of the input, and
 * give a pass that has everything.
 *
 * @param double *d_input
 *   The place for the gradient of the input, for ARRAY_ROWS rows.
 *
 * @return struct dense_backward_pass
 *   The pass, with one row.
 */
static struct dense_backward_pass start_pass(double *d_input) {
  unit_test_mark_values(d_input, ARRAY_ROWS * INPUTS, sizeof(double));
  unit_test_mark_values(layer_d_weight, OUTPUTS * INPUTS, sizeof(double));
  unit_test_mark_values(layer_d_bias, OUTPUTS, sizeof(double));
  return (struct dense_backward_pass){.input = rows_input, .d_output = rows_d_output, .d_input = d_input, .row_count = 1};
}

/**
 * Check that a backward pass was refused, and that no gradient has changed.
 *
 * @param const char *reason
 *   The reason.
 * @param bool is_refused
 *   Whether the function gave the right status.
 * @param const double *d_input
 *   The place for the gradient of the input.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_pass(const char *reason, bool is_refused, const double *d_input) {
  size_t change_count = unit_test_count_changes(d_input, ARRAY_ROWS * INPUTS, sizeof(double));
  change_count += unit_test_count_changes(layer_d_weight, OUTPUTS * INPUTS, sizeof(double));
  change_count += unit_test_count_changes(layer_d_bias, OUTPUTS, sizeof(double));
  return unit_test_report("dense_layer_backward() refuses", is_refused && change_count == 0, reason);
}

/**
 * Check a backward pass without each of the things that it needs.
 *
 * @return int
 *   How many checks failed.
 */
static int check_incomplete_passes(void) {
  double d_input[ARRAY_ROWS * INPUTS];
  struct dense_backward_pass pass = start_pass(d_input);
  enum dense_status status = dense_layer_backward(NULL, &pass);
  int failure_count = check_refused_pass("no layer", status == DENSE_BAD_ARGUMENT, d_input);
  status = dense_layer_backward(&layer_set_by_hand, NULL);
  failure_count += check_refused_pass("no arrays", status == DENSE_BAD_ARGUMENT, d_input);
  pass.input = NULL;
  status = dense_layer_backward(&layer_set_by_hand, &pass);
  failure_count += check_refused_pass("no input", status == DENSE_BAD_ARGUMENT, d_input);
  pass = start_pass(d_input);
  pass.d_output = NULL;
  status = dense_layer_backward(&layer_set_by_hand, &pass);
  return failure_count + check_refused_pass("no gradient of the output", status == DENSE_BAD_ARGUMENT, d_input);
}

/**
 * Check a backward pass for numbers of rows that the layer doesn't take, and for the largest one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward_rows(void) {
  double d_input[ARRAY_ROWS * INPUTS];
  struct dense_backward_pass pass = start_pass(d_input);
  pass.row_count = 0;
  enum dense_status status = dense_layer_backward(&layer_set_by_hand, &pass);
  int failure_count = check_refused_pass("no rows", status == DENSE_BAD_ARGUMENT, d_input);
  pass.row_count = ROWS_SET_BY_HAND + 1;
  status = dense_layer_backward(&layer_set_by_hand, &pass);
  failure_count += check_refused_pass("one row more than the limit that is set by hand", status == DENSE_TOO_LARGE, d_input);
  pass.row_count = SIZE_MAX;
  status = dense_layer_backward(&layer_set_by_hand, &pass);
  failure_count += check_refused_pass("the largest number for the rows", status == DENSE_TOO_LARGE, d_input);
  pass.row_count = ROWS_SET_BY_HAND;
  status = dense_layer_backward(&layer_set_by_hand, &pass);
  size_t change_count = unit_test_count_changes(&d_input[ROWS_SET_BY_HAND * INPUTS], INPUTS, sizeof(double));
  return failure_count + unit_test_report("dense_layer_backward()", status == DENSE_OK && change_count == 0, "takes the largest number of rows, and writes nothing behind them");
}

/**
 * Check which status an array gives that is one of the layer's weights too.
 * shared_memory_unit_tests.c tries every place for each array.
 *
 * @return int
 *   How many checks failed.
 */
static int check_shared_weights(void) {
  const struct dense_forward_pass forward = {.input = rows_input, .output = layer_weights, .row_count = 1};
  const struct dense_backward_pass backward = {.input = rows_input, .d_output = rows_d_output, .d_input = layer_weights, .row_count = 1};
  enum dense_status forward_status = dense_layer_forward(&layer_set_by_hand, &forward);
  enum dense_status backward_status = dense_layer_backward(&layer_set_by_hand, &backward);
  int failure_count = unit_test_report("dense_layer_forward() refuses", forward_status == DENSE_BAD_ARGUMENT, "the weights as the output");
  return failure_count + unit_test_report("dense_layer_backward() refuses", backward_status == DENSE_BAD_ARGUMENT, "the weights as the gradient of the input");
}

/**
 * Check a backward pass without a place for the gradient of the input: it is skipped, and the other
 * two are the same.
 *
 * @return int
 *   How many checks failed.
 */
static int check_skipped_gradient(void) {
  double d_input[ARRAY_ROWS * INPUTS];
  struct dense_backward_pass pass = start_pass(d_input);
  enum dense_status status = dense_layer_backward(&layer_set_by_hand, &pass);
  double d_weight[OUTPUTS * INPUTS];
  double d_bias[OUTPUTS];
  memcpy(d_weight, layer_d_weight, sizeof(d_weight));
  memcpy(d_bias, layer_d_bias, sizeof(d_bias));
  pass = start_pass(d_input);
  pass.d_input = NULL;
  enum dense_status status_without = dense_layer_backward(&layer_set_by_hand, &pass);
  int failure_count = unit_test_report("dense_layer_backward()", status == DENSE_OK && status_without == DENSE_OK, "takes no place for the gradient of the input");
  failure_count += unit_test_array("the gradient of the weights beside a skipped one", layer_d_weight, d_weight, OUTPUTS * INPUTS, 0.0);
  return failure_count + unit_test_array("the gradient of the bias beside a skipped one", layer_d_bias, d_bias, OUTPUTS, 0.0);
}

/**
 * The third number of a generator that gives 0.25 before, and whether it is allowed.
 */
struct draw_case {

  /**
   * What the number is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number.
   *
   * @var double draw.
   */
  double draw;

  /**
   * 1 when it is in [0, 1); otherwise 0.
   *
   * @var bool is_allowed.
   */
  bool is_allowed;
};

/**
 * The numbers: both ends of the range, and beside them.
 */
static const struct draw_case draw_cases[] = {
  {"0", 0.0, true},
  {"-0", -0.0, true},
  {"the largest number below 1", 1.0 - 0x1p-53, true},
  {"1", 1.0, false},
  {"the largest number below 0", -0x1p-1074, false},
  {"57", 57.0, false},
  {"infinity", INFINITY, false},
  {"-infinity", -INFINITY, false},
  {"NaN", NAN, false},
};

/**
 * Check a generator whose third number may be outside of [0, 1). The layer had other parameters
 * before. After a refusal all of them are 0, and otherwise the bias is.
 *
 * @param const struct draw_case *test
 *   The number.
 *
 * @return int
 *   How many checks failed.
 */
static int check_draw(const struct draw_case *test) {
  struct dense_layer *layer = create_test_layer(INPUTS, OUTPUTS, layer_weights, layer_bias);
  if (layer == NULL) {
    return 1;
  }
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  const double numbers[OUTPUTS * INPUTS] = {0.25, 0.25, test->draw, 0.25, 0.25, 0.25};
  struct unit_test_planned_numbers planned = {.numbers = numbers, .count = OUTPUTS * INPUTS, .given_count = 0};
  enum dense_status status = dense_layer_init(layer, unit_test_next_number, &planned);
  enum dense_status expected_status = test->is_allowed ? DENSE_OK : DENSE_CALLBACK_FAILED;
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s a generator that gives %s", test->is_allowed ? "takes" : "refuses", test->name); // The room is enough for each name.
  int failure_count = unit_test_report("dense_layer_init()", status == expected_status, name);

  // After a refused number, all parameters are 0.
  double range = 1.0 / sqrt(INPUTS);
  double expected[OUTPUTS * INPUTS] = {0.0};
  for (size_t i = 0; test->is_allowed && i < OUTPUTS * INPUTS; i++) {
    expected[i] = -range + (numbers[i] * 2.0 * range);
  }
  static const double zeros[OUTPUTS] = {0.0};
  (void)snprintf(name, sizeof(name), "the weights from a generator that gives %s", test->name); // The room is enough for each name.
  failure_count += unit_test_array(name, weights, expected, OUTPUTS * INPUTS, 1e-15);
  (void)snprintf(name, sizeof(name), "the bias from a generator that gives %s", test->name); // The room is enough for each name.
  failure_count += unit_test_array(name, bias, zeros, OUTPUTS, 0.0);
  static const double good_numbers[OUTPUTS * INPUTS] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
  struct unit_test_planned_numbers good_planned = {.numbers = good_numbers, .count = OUTPUTS * INPUTS, .given_count = 0};
  status = dense_layer_init(layer, unit_test_next_number, &good_planned);
  dense_layer_destroy(&layer);
  (void)snprintf(name, sizeof(name), "takes the same layer again after %s", test->name); // The room is enough for each name.
  return failure_count + unit_test_report("dense_layer_init()", status == DENSE_OK && good_planned.given_count == OUTPUTS * INPUTS, name);
}

/**
 * Check prng_uniform() without the generator that it needs: it gives NaN, and the layer no weights.
 *
 * @return int
 *   How many checks failed.
 */
static int check_missing_generator(void) {
  struct dense_layer *layer = create_test_layer(INPUTS, OUTPUTS, layer_weights, layer_bias);
  if (layer == NULL) {
    return 1;
  }
  enum dense_status status = dense_layer_init(layer, prng_uniform, NULL);
  static const double zeros[OUTPUTS * INPUTS] = {0.0};
  const double *weights = dense_layer_weights(layer);
  bool is_zero = unit_test_are_same_numbers(weights, zeros, OUTPUTS * INPUTS);
  dense_layer_destroy(&layer);
  return unit_test_report("dense_layer_init()", status == DENSE_CALLBACK_FAILED && is_zero, "refuses prng_uniform() without a generator");
}

/**
 * Check what dense_layer_init() refuses.
 *
 * @return int
 *   How many checks failed.
 */
static int check_init(void) {
  struct dense_layer *layer = create_zero_layer(INPUTS, OUTPUTS);
  if (layer == NULL) {
    return 1;
  }
  struct layer_arrays arrays = find_arrays(layer);
  unit_test_mark_values(arrays.weights, OUTPUTS * INPUTS, sizeof(double));
  unit_test_mark_values(arrays.bias, OUTPUTS, sizeof(double));
  enum dense_status status = dense_layer_init(layer, NULL, NULL);
  size_t change_count = unit_test_count_changes(arrays.weights, OUTPUTS * INPUTS, sizeof(double));
  change_count += unit_test_count_changes(arrays.bias, OUTPUTS, sizeof(double));
  dense_layer_destroy(&layer);
  int failure_count = unit_test_report("dense_layer_init()", status == DENSE_BAD_ARGUMENT && change_count == 0, "refuses no generator");
  struct unit_test_planned_numbers planned = {.numbers = layer_bias, .count = OUTPUTS, .given_count = 0};
  status = dense_layer_init(NULL, unit_test_next_number, &planned);
  failure_count += unit_test_report("dense_layer_init()", status == DENSE_BAD_ARGUMENT && planned.given_count == 0, "refuses no layer");
  failure_count += check_missing_generator();
  for (size_t i = 0; i < sizeof(draw_cases) / sizeof(draw_cases[0]); i++) {
    failure_count += check_draw(&draw_cases[i]);
  }
  return failure_count;
}

/**
 * Check what the functions that give a part of a layer say without a layer.
 *
 * @return int
 *   How many checks failed.
 */
static int check_missing_layer(void) {
  const double *weights = dense_layer_weights(NULL);
  const double *bias = dense_layer_bias(NULL);
  struct dense_shape shape = dense_layer_shape(NULL);
  int failure_count = unit_test_report("dense_layer_weights()", weights == NULL, "gives NULL for no layer");
  failure_count += unit_test_report("dense_layer_bias()", bias == NULL, "gives NULL for no layer");
  return failure_count + unit_test_report("dense_layer_shape()", shape.in_features == 0 && shape.out_features == 0, "gives two zeros for no layer");
}

/** {@inheritdoc} */
int run_refusal_unit_tests(void) {
  int failure_count = check_forward_passes();
  failure_count += check_incomplete_passes();
  failure_count += check_backward_rows();
  failure_count += check_skipped_gradient();
  failure_count += check_shared_weights();
  failure_count += check_init();
  failure_count += check_missing_layer();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
