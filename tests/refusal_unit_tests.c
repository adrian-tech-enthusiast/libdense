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

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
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
 * The parameters of a layer.
 */
static double layer_weights[OUTPUTS * INPUTS] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
static double layer_bias[OUTPUTS] = {0.5, -0.5, 0.25};

/**
 * A layer whose largest number of rows is set by hand. One from dense_layer_create() refuses a
 * number that an int can hold only with a billion features.
 */
static const struct dense_layer layer_set_by_hand = {.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = ROWS_SET_BY_HAND, .weights = layer_weights, .bias = layer_bias};

/**
 * The input and the output's gradient for ARRAY_ROWS rows.
 */
static const double rows_input[ARRAY_ROWS * INPUTS] = {1.0, -1.0, 2.0, 0.5, 3.0, 4.0};
static const double rows_d_output[ARRAY_ROWS * OUTPUTS] = {1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0};

/**
 * What a call leaves out, or its number of rows.
 */
struct refused_pass {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * 1 when there is a layer.
   *
   * @var int has_layer.
   */
  int has_layer;

  /**
   * The input.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * 1 when there is a place for the results.
   *
   * @var int has_place.
   */
  int has_place;

  /**
   * The number of rows.
   *
   * @var int rows.
   */
  int rows;
};

/**
 * The forward passes that each layer refuses.
 */
static const struct refused_pass refused_forward_passes[] = {
  {"no layer", 0, rows_input, 1, 1},
  {"no input", 1, NULL, 1, 1},
  {"no output", 1, rows_input, 0, 1},
  {"no rows", 1, rows_input, 1, 0},
  {"-1 rows", 1, rows_input, 1, -1},
  {"the smallest number for the rows", 1, rows_input, 1, INT_MIN},
};

/**
 * The ones that only a layer with a limit set by hand refuses.
 */
static const struct refused_pass refused_large_passes[] = {
  {"one row more than the limit that is set by hand", 1, rows_input, 1, ROWS_SET_BY_HAND + 1},
  {"the largest number for the rows", 1, rows_input, 1, INT_MAX},
};

/**
 * Check a forward pass that is refused. One with one row goes to both functions.
 *
 * @param const struct refused_pass *test
 *   The pass.
 * @param const struct dense_layer *layer
 *   The layer.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward_pass(const struct refused_pass *test, const struct dense_layer *layer) {
  const struct dense_layer *used_layer = (test->has_layer != 0) ? layer : NULL;
  double output[ARRAY_ROWS * OUTPUTS];
  unit_test_mark_values(output, ARRAY_ROWS * OUTPUTS, sizeof(double));
  double *place = (test->has_place != 0) ? output : NULL;
  int status = dense_layer_forward_rows(used_layer, test->input, place, test->rows);
  size_t change_count = unit_test_count_changes(output, ARRAY_ROWS * OUTPUTS, sizeof(double));
  int failure_count = unit_test_report("dense_layer_forward_rows() refuses", status == 1 && change_count == 0, test->reason);
  if (test->rows == 1) {
    status = dense_layer_forward(used_layer, test->input, place);
    change_count = unit_test_count_changes(output, ARRAY_ROWS * OUTPUTS, sizeof(double));
    failure_count += unit_test_report("dense_layer_forward() refuses", status == 1 && change_count == 0, test->reason);
  }
  return failure_count;
}

/**
 * Check the forward passes that are refused, and the largest number of rows, which isn't.
 *
 * @param const struct dense_layer *layer
 *   A layer from dense_layer_create().
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward_passes(const struct dense_layer *layer) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_forward_passes) / sizeof(refused_forward_passes[0]); i++) {
    failure_count += check_forward_pass(&refused_forward_passes[i], layer);
  }
  for (size_t i = 0; i < sizeof(refused_large_passes) / sizeof(refused_large_passes[0]); i++) {
    failure_count += check_forward_pass(&refused_large_passes[i], &layer_set_by_hand);
  }
  double output[ROWS_SET_BY_HAND * OUTPUTS];
  int status = dense_layer_forward_rows(&layer_set_by_hand, rows_input, output, ROWS_SET_BY_HAND);
  return failure_count + unit_test_report("dense_layer_forward_rows()", status == 0, "takes the largest number of rows");
}

/**
 * The places of the gradients, with the size for ARRAY_ROWS rows.
 */
struct gradient_places {

  /**
   * The gradient of the input.
   *
   * @var double d_input[ARRAY_ROWS * INPUTS].
   */
  double d_input[ARRAY_ROWS * INPUTS];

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
 * Mark the places of the gradients, and give a pass that has everything.
 *
 * @param struct gradient_places *places
 *   The places.
 *
 * @return struct dense_backward_pass
 *   The pass.
 */
static struct dense_backward_pass start_pass(struct gradient_places *places) {
  unit_test_mark_values(places->d_input, ARRAY_ROWS * INPUTS, sizeof(double));
  unit_test_mark_values(places->d_weight, OUTPUTS * INPUTS, sizeof(double));
  unit_test_mark_values(places->d_bias, OUTPUTS, sizeof(double));
  return (struct dense_backward_pass){.input = rows_input, .d_output = rows_d_output, .d_input = places->d_input, .d_weight = places->d_weight, .d_bias = places->d_bias};
}

/**
 * Check that a backward pass is refused by both functions, and that no gradient changes.
 *
 * @param const char *reason
 *   The reason.
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_backward_pass *pass
 *   The pass.
 * @param const struct gradient_places *places
 *   The places of the gradients.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_pass(const char *reason, const struct dense_layer *layer, const struct dense_backward_pass *pass, const struct gradient_places *places) {
  int status = dense_layer_backward(layer, pass);
  int status_of_rows = dense_layer_backward_rows(layer, pass, ARRAY_ROWS);
  size_t change_count = unit_test_count_changes(places->d_input, ARRAY_ROWS * INPUTS, sizeof(double));
  change_count += unit_test_count_changes(places->d_weight, OUTPUTS * INPUTS, sizeof(double));
  change_count += unit_test_count_changes(places->d_bias, OUTPUTS, sizeof(double));
  int failure_count = unit_test_report("dense_layer_backward() refuses", status == 1 && change_count == 0, reason);
  return failure_count + unit_test_report("dense_layer_backward_rows() refuses", status_of_rows == 1 && change_count == 0, reason);
}

/**
 * Check a backward pass without each of the things that it needs.
 *
 * @param const struct dense_layer *layer
 *   A layer from dense_layer_create().
 *
 * @return int
 *   How many checks failed.
 */
static int check_incomplete_passes(const struct dense_layer *layer) {
  struct gradient_places places;
  struct dense_backward_pass pass = start_pass(&places);
  int failure_count = check_refused_pass("no layer", NULL, &pass, &places);
  failure_count += check_refused_pass("no arrays", layer, NULL, &places);
  pass.input = NULL;
  failure_count += check_refused_pass("no input", layer, &pass, &places);
  pass = start_pass(&places);
  pass.d_output = NULL;
  failure_count += check_refused_pass("no gradient of the output", layer, &pass, &places);
  pass = start_pass(&places);
  pass.d_weight = NULL;
  failure_count += check_refused_pass("no place for the gradient of the weights", layer, &pass, &places);
  pass = start_pass(&places);
  pass.d_bias = NULL;
  return failure_count + check_refused_pass("no place for the gradient of the bias", layer, &pass, &places);
}

/**
 * Check a backward pass for numbers of rows that no pass can have, and for the largest one. The
 * limit is set by hand here.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward_rows(void) {
  static const int refused_rows[] = {0, -1, INT_MIN, ROWS_SET_BY_HAND + 1, INT_MAX};
  struct gradient_places places;
  struct dense_backward_pass pass = start_pass(&places);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_rows) / sizeof(refused_rows[0]); i++) {
    int status = dense_layer_backward_rows(&layer_set_by_hand, &pass, refused_rows[i]);
    size_t change_count = unit_test_count_changes(places.d_bias, OUTPUTS, sizeof(double));
    char reason[NAME_SIZE];
    (void)snprintf(reason, sizeof(reason), "%d rows", refused_rows[i]); // The room is enough for each number.
    failure_count += unit_test_report("dense_layer_backward_rows() refuses", status == 1 && change_count == 0, reason);
  }
  int status = dense_layer_backward_rows(&layer_set_by_hand, &pass, ROWS_SET_BY_HAND);
  return failure_count + unit_test_report("dense_layer_backward_rows()", status == 0, "takes the largest number of rows");
}

/**
 * Check a backward pass without a place for the gradient of the input: it is skipped, and the
 * other two are the same.
 *
 * @param const struct dense_layer *layer
 *   A layer from dense_layer_create().
 *
 * @return int
 *   How many checks failed.
 */
static int check_skipped_gradient(const struct dense_layer *layer) {
  struct gradient_places all;
  struct gradient_places places;
  struct dense_backward_pass pass = start_pass(&all);
  int status = dense_layer_backward(layer, &pass);
  pass = start_pass(&places);
  pass.d_input = NULL;
  int status_without = dense_layer_backward(layer, &pass);
  int failure_count = unit_test_report("dense_layer_backward()", status == 0 && status_without == 0, "takes no place for the gradient of the input");
  failure_count += unit_test_array("the gradient of the weights beside a skipped one", places.d_weight, all.d_weight, OUTPUTS * INPUTS, 0.0);
  return failure_count + unit_test_array("the gradient of the bias beside a skipped one", places.d_bias, all.d_bias, OUTPUTS, 0.0);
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
   * @var int is_allowed.
   */
  int is_allowed;
};

/**
 * The numbers: both ends of the range, and beside them.
 */
static const struct draw_case draw_cases[] = {
  {"0", 0.0, 1},
  {"-0", -0.0, 1},
  {"the largest number below 1", 1.0 - 0x1p-53, 1},
  {"1", 1.0, 0},
  {"the largest number below 0", -0x1p-1074, 0},
  {"57", 57.0, 0},
  {"infinity", INFINITY, 0},
  {"-infinity", -INFINITY, 0},
  {"NaN", NAN, 0},
};

/**
 * Check a generator whose third number may be outside of [0, 1). The layer had other
 * parameters before. After a refusal all of them are 0, and otherwise the bias is.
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
  int status = dense_layer_init(layer, unit_test_next_number, &planned);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s a generator that gives %s", (test->is_allowed != 0) ? "takes" : "refuses", test->name); // The room is enough for each name.
  int failure_count = unit_test_report("dense_layer_init()", status == 1 - test->is_allowed, name);

  // After a refused number, all parameters are 0.
  double range = 1.0 / sqrt(INPUTS);
  double expected[OUTPUTS * INPUTS] = {0.0};
  for (size_t i = 0; test->is_allowed != 0 && i < OUTPUTS * INPUTS; i++) {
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
  dense_layer_destroy(layer);
  (void)snprintf(name, sizeof(name), "takes the same layer again after %s", test->name); // The room is enough for each name.
  return failure_count + unit_test_report("dense_layer_init()", status == 0 && good_planned.given_count == OUTPUTS * INPUTS, name);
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
  double *weights = dense_layer_weights(layer);
  double *bias = dense_layer_bias(layer);
  unit_test_mark_values(weights, OUTPUTS * INPUTS, sizeof(double));
  unit_test_mark_values(bias, OUTPUTS, sizeof(double));
  int status = dense_layer_init(layer, NULL, NULL);
  size_t change_count = unit_test_count_changes(weights, OUTPUTS * INPUTS, sizeof(double)) + unit_test_count_changes(bias, OUTPUTS, sizeof(double));
  dense_layer_destroy(layer);
  int failure_count = unit_test_report("dense_layer_init()", status == 1 && change_count == 0, "refuses no generator");
  struct unit_test_planned_numbers planned = {.numbers = layer_bias, .count = OUTPUTS, .given_count = 0};
  status = dense_layer_init(NULL, unit_test_next_number, &planned);
  failure_count += unit_test_report("dense_layer_init()", status == 1 && planned.given_count == 0, "refuses no layer");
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
  int in_features = dense_layer_in_features(NULL);
  int out_features = dense_layer_out_features(NULL);
  int failure_count = unit_test_report("dense_layer_weights()", weights == NULL, "gives NULL for no layer");
  failure_count += unit_test_report("dense_layer_bias()", bias == NULL, "gives NULL for no layer");
  failure_count += unit_test_report("dense_layer_in_features()", in_features == 0, "gives 0 for no layer");
  return failure_count + unit_test_report("dense_layer_out_features()", out_features == 0, "gives 0 for no layer");
}

/** {@inheritdoc} */
int run_refusal_unit_tests(void) {
  struct dense_layer *layer = create_test_layer(INPUTS, OUTPUTS, layer_weights, layer_bias);
  if (layer == NULL) {
    return EXIT_FAILURE;
  }
  int failure_count = check_forward_passes(layer);
  failure_count += check_incomplete_passes(layer);
  failure_count += check_backward_rows();
  failure_count += check_skipped_gradient(layer);
  dense_layer_destroy(layer);
  failure_count += check_init();
  failure_count += check_missing_layer();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
