/**
 * @file refusal_unit_tests.c
 * @brief The tests of the calls that the library refuses.
 *
 * Arrays that share memory have a file of their own, shared_memory_unit_tests.c.
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "refusal_unit_tests.h"

/**
 * The shape of the layer, and the largest number of rows here.
 */
#define INPUTS 2
#define OUTPUTS 3
#define MOST_ROWS 2

/**
 * The rows for which the arrays have values: one more than the layer takes. So a pass that
 * should be refused for its rows has no other reason.
 */
#define ARRAY_ROWS 3

/**
 * What the place for a result holds before a call: no result is so large.
 */
#define UNTOUCHED 12345.0

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * The parameters of the layer.
 */
static double layer_weights[OUTPUTS * INPUTS] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
static double layer_bias[OUTPUTS] = {0.5, -0.5, 0.25};

/**
 * The layer. Only on a machine with addresses of 32 bits is a number of rows too large that an
 * int can hold, so this layer says itself how many it takes.
 */
static const struct dense_layer small_layer = {.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = MOST_ROWS, .weights = layer_weights, .bias = layer_bias};

/**
 * The input and the output's gradient for ARRAY_ROWS rows.
 */
static const double rows_input[ARRAY_ROWS * INPUTS] = {1.0, -1.0, 2.0, 0.5, 3.0, 4.0};
static const double rows_d_output[ARRAY_ROWS * OUTPUTS] = {1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0};

/**
 * Count the values of an array that a call has changed.
 *
 * @param const double *values
 *   The array.
 * @param size_t count
 *   The number of its values. Each one was UNTOUCHED.
 *
 * @return int
 *   How many have another value now.
 */
static int count_changes(const double *values, size_t count) {
  int change_count = 0;
  for (size_t i = 0; i < count; i++) {
    change_count += values[i] != UNTOUCHED;
  }
  return change_count;
}

/**
 * Write UNTOUCHED to an array.
 *
 * @param double *values
 *   The array.
 * @param size_t count
 *   The number of its values.
 */
static void mark_values(double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] = UNTOUCHED;
  }
}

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
   * The layer.
   *
   * @var const struct dense_layer *layer.
   */
  const struct dense_layer *layer;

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
 * The forward passes that are refused.
 */
static const struct refused_pass refused_forward_passes[] = {
  {"no layer", NULL, rows_input, 1, 1},
  {"no input", &small_layer, NULL, 1, 1},
  {"no output", &small_layer, rows_input, 0, 1},
  {"no rows", &small_layer, rows_input, 1, 0},
  {"-1 rows", &small_layer, rows_input, 1, -1},
  {"the smallest number for the rows", &small_layer, rows_input, 1, INT_MIN},
  {"one row more than the layer takes", &small_layer, rows_input, 1, MOST_ROWS + 1},
  {"the largest number for the rows", &small_layer, rows_input, 1, INT_MAX},
};

/**
 * Check the forward passes that are refused. The ones with one row go to both functions.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward_passes(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_forward_passes) / sizeof(refused_forward_passes[0]); i++) {
    const struct refused_pass *test = &refused_forward_passes[i];
    double output[ARRAY_ROWS * OUTPUTS];
    mark_values(output, ARRAY_ROWS * OUTPUTS);
    double *place = (test->has_place == 1) ? output : NULL;
    int status = dense_layer_forward_rows(test->layer, test->input, place, test->rows);
    int change_count = count_changes(output, ARRAY_ROWS * OUTPUTS);
    failure_count += unit_test_report("dense_layer_forward_rows() refuses", status == 1 && change_count == 0, test->reason);
    if (test->rows == 1) {
      status = dense_layer_forward(test->layer, test->input, place);
      change_count = count_changes(output, ARRAY_ROWS * OUTPUTS);
      failure_count += unit_test_report("dense_layer_forward() refuses", status == 1 && change_count == 0, test->reason);
    }
  }
  return failure_count;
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
 * Write UNTOUCHED to the places of the gradients, and give a pass that has everything.
 *
 * @param struct gradient_places *places
 *   The places.
 *
 * @return struct dense_backward_pass
 *   The pass.
 */
static struct dense_backward_pass start_pass(struct gradient_places *places) {
  mark_values(places->d_input, ARRAY_ROWS * INPUTS);
  mark_values(places->d_weight, OUTPUTS * INPUTS);
  mark_values(places->d_bias, OUTPUTS);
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
  int status_of_rows = dense_layer_backward_rows(layer, pass, MOST_ROWS);
  int change_count = count_changes(places->d_input, ARRAY_ROWS * INPUTS);
  change_count += count_changes(places->d_weight, OUTPUTS * INPUTS);
  change_count += count_changes(places->d_bias, OUTPUTS);
  int failure_count = unit_test_report("dense_layer_backward() refuses", status == 1 && change_count == 0, reason);
  return failure_count + unit_test_report("dense_layer_backward_rows() refuses", status_of_rows == 1 && change_count == 0, reason);
}

/**
 * Check a backward pass without each of the things that it needs.
 *
 * @return int
 *   How many checks failed.
 */
static int check_incomplete_passes(void) {
  struct gradient_places places;
  struct dense_backward_pass pass = start_pass(&places);
  int failure_count = check_refused_pass("no layer", NULL, &pass, &places);
  failure_count += check_refused_pass("no arrays", &small_layer, NULL, &places);
  pass.input = NULL;
  failure_count += check_refused_pass("no input", &small_layer, &pass, &places);
  pass = start_pass(&places);
  pass.d_output = NULL;
  failure_count += check_refused_pass("no gradient of the output", &small_layer, &pass, &places);
  pass = start_pass(&places);
  pass.d_weight = NULL;
  failure_count += check_refused_pass("no place for the gradient of the weights", &small_layer, &pass, &places);
  pass = start_pass(&places);
  pass.d_bias = NULL;
  return failure_count + check_refused_pass("no place for the gradient of the bias", &small_layer, &pass, &places);
}

/**
 * Check a backward pass for numbers of rows that no pass can have, and for the largest one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward_rows(void) {
  static const int refused_rows[] = {0, -1, INT_MIN, MOST_ROWS + 1, INT_MAX};
  struct gradient_places places;
  struct dense_backward_pass pass = start_pass(&places);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_rows) / sizeof(refused_rows[0]); i++) {
    int status = dense_layer_backward_rows(&small_layer, &pass, refused_rows[i]);
    int change_count = count_changes(places.d_bias, OUTPUTS);
    char reason[NAME_SIZE];
    (void)snprintf(reason, sizeof(reason), "%d rows", refused_rows[i]);  // The room is enough for each number.
    failure_count += unit_test_report("dense_layer_backward_rows() refuses", status == 1 && change_count == 0, reason);
  }
  int status = dense_layer_backward_rows(&small_layer, &pass, MOST_ROWS);
  return failure_count + unit_test_report("dense_layer_backward_rows()", status == 0, "takes the largest number of rows");
}

/**
 * Check a backward pass without a place for the gradient of the input: it is skipped, and the
 * other two are the same.
 *
 * @return int
 *   How many checks failed.
 */
static int check_skipped_gradient(void) {
  struct gradient_places all;
  struct gradient_places places;
  struct dense_backward_pass pass = start_pass(&all);
  int status = dense_layer_backward(&small_layer, &pass);
  pass = start_pass(&places);
  pass.d_input = NULL;
  int status_without = dense_layer_backward(&small_layer, &pass);
  int failure_count = unit_test_report("dense_layer_backward()", status == 0 && status_without == 0, "takes no place for the gradient of the input");
  failure_count += unit_test_array("the gradient of the weights beside a skipped one", places.d_weight, all.d_weight, OUTPUTS * INPUTS, 0.0);
  return failure_count + unit_test_array("the gradient of the bias beside a skipped one", places.d_bias, all.d_bias, OUTPUTS, 0.0);
}

/**
 * Numbers that a generator gives one after the other.
 */
struct number_series {

  /**
   * The numbers.
   *
   * @var const double *numbers.
   */
  const double *numbers;

  /**
   * How many were given.
   *
   * @var size_t given_count.
   */
  size_t given_count;
};

/**
 * Give the next number of a series.
 *
 * @param void *state
 *   The series.
 *
 * @return double
 *   The number.
 */
static double give_next(void *state) {
  struct number_series *series = state;
  double number = series->numbers[series->given_count];
  series->given_count++;
  return number;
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
  double weights[OUTPUTS * INPUTS] = {9.0, 9.0, 9.0, 9.0, 9.0, 9.0};
  double bias[OUTPUTS] = {9.0, 9.0, 9.0};
  struct dense_layer layer = {.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = MOST_ROWS, .weights = weights, .bias = bias};
  const double numbers[OUTPUTS * INPUTS] = {0.25, 0.25, test->draw, 0.25, 0.25, 0.25};
  struct number_series series = {.numbers = numbers, .given_count = 0};
  int status = dense_layer_init(&layer, give_next, &series);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s a generator that gives %s", (test->is_allowed == 1) ? "takes" : "refuses", test->name);  // The room is enough for each name.
  int failure_count = unit_test_report("dense_layer_init()", status == 1 - test->is_allowed, name);
  double range = 1.0 / sqrt(INPUTS);
  double expected[OUTPUTS * INPUTS] = {0.0};
  for (size_t i = 0; test->is_allowed == 1 && i < OUTPUTS * INPUTS; i++) {
    expected[i] = -range + (numbers[i] * 2.0 * range);
  }
  static const double zeros[OUTPUTS] = {0.0};
  failure_count += unit_test_array("the weights after it", weights, expected, OUTPUTS * INPUTS, 1e-15);
  failure_count += unit_test_array("the bias after it", bias, zeros, OUTPUTS, 0.0);
  static const double good_numbers[OUTPUTS * INPUTS] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
  struct number_series good_series = {.numbers = good_numbers, .given_count = 0};
  status = dense_layer_init(&layer, give_next, &good_series);
  return failure_count + unit_test_report("dense_layer_init()", status == 0 && good_series.given_count == OUTPUTS * INPUTS, "takes the same layer again");
}

/**
 * Check what dense_layer_init() refuses.
 *
 * @return int
 *   How many checks failed.
 */
static int check_init(void) {
  double weights[OUTPUTS * INPUTS];
  double bias[OUTPUTS];
  mark_values(weights, OUTPUTS * INPUTS);
  mark_values(bias, OUTPUTS);
  struct dense_layer layer = {.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = MOST_ROWS, .weights = weights, .bias = bias};
  int status = dense_layer_init(&layer, NULL, NULL);
  int change_count = count_changes(weights, OUTPUTS * INPUTS) + count_changes(bias, OUTPUTS);
  int failure_count = unit_test_report("dense_layer_init()", status == 1 && change_count == 0, "refuses no generator");
  struct number_series series = {.numbers = layer_bias, .given_count = 0};
  status = dense_layer_init(NULL, give_next, &series);
  failure_count += unit_test_report("dense_layer_init()", status == 1 && series.given_count == 0, "refuses no layer");
  for (size_t i = 0; i < sizeof(draw_cases) / sizeof(draw_cases[0]); i++) {
    failure_count += check_draw(&draw_cases[i]);
  }
  return failure_count;
}

/**
 * Two rows and their factors for dense_add_products().
 */
static const double product_factors[] = {1.0, 10.0};
static const double product_rows[] = {1.0, 2.0, 3.0, 4.0};

/**
 * A call of dense_add_products() that is refused.
 */
struct refused_products {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * The rows and their factors.
   *
   * @var struct dense_products products.
   */
  struct dense_products products;

  /**
   * The number of sums.
   *
   * @var size_t width.
   */
  size_t width;
};

/**
 * The calls. For the last ones, a size_t can't hold where the last value stands, or its size.
 */
static const struct refused_products refused_products[] = {
  {"no factors", {.factors = NULL, .factor_step = 1, .rows = product_rows, .row_step = 2, .count = 2}, 2},
  {"no rows", {.factors = product_factors, .factor_step = 1, .rows = NULL, .row_step = 2, .count = 2}, 2},
  {"a step of 0 for the factors", {.factors = product_factors, .factor_step = 0, .rows = product_rows, .row_step = 2, .count = 2}, 2},
  {"a step of 0 for the rows", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 0, .count = 2}, 2},
  {"a step of 0 for one row", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 0, .count = 1}, 2},
  {"the largest number of rows", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 1, .count = SIZE_MAX}, 2},
  {"a number of rows whose size wraps around", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 1, .count = (SIZE_MAX / sizeof(double)) + 2}, 2},
  {"the largest step for the factors", {.factors = product_factors, .factor_step = SIZE_MAX, .rows = product_rows, .row_step = 2, .count = 2}, 2},
  {"the largest step for the rows", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = SIZE_MAX, .count = 2}, 2},
  {"a step for the rows whose double wraps around to 0", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = (SIZE_MAX / 2) + 1, .count = 3}, 2},
  {"the largest number of sums", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 2, .count = 2}, SIZE_MAX},
  {"a number of sums whose size wraps around", {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 2, .count = 1}, (SIZE_MAX / sizeof(double)) + 1},
};

/**
 * Check what dense_add_products() refuses, and that the sums stay as they are.
 *
 * @return int
 *   How many checks failed.
 */
static int check_products(void) {
  double sums[2];
  mark_values(sums, 2);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_products) / sizeof(refused_products[0]); i++) {
    const struct refused_products *test = &refused_products[i];
    int status = dense_add_products(&test->products, sums, test->width);
    int change_count = count_changes(sums, 2);
    failure_count += unit_test_report("dense_add_products() refuses", status == 1 && change_count == 0, test->reason);
  }
  const struct dense_products products = {.factors = product_factors, .factor_step = 1, .rows = product_rows, .row_step = 2, .count = 2};
  int status = dense_add_products(NULL, sums, 2);
  int change_count = count_changes(sums, 2);
  failure_count += unit_test_report("dense_add_products() refuses", status == 1 && change_count == 0, "no products");
  status = dense_add_products(&products, NULL, 2);
  return failure_count + unit_test_report("dense_add_products() refuses", status == 1, "no sums");
}

/**
 * Check that a single row can have the largest step: nothing stands one step behind it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_step_of_one_row(void) {
  const struct dense_products products = {.factors = &product_factors[1], .factor_step = SIZE_MAX, .rows = product_rows, .row_step = SIZE_MAX, .count = 1};
  double sums[] = {0.5, 0.25};
  static const double expected[] = {10.5, 20.25};
  int status = dense_add_products(&products, sums, 2);
  int failure_count = unit_test_report("dense_add_products()", status == 0, "takes the largest step for a single row");
  return failure_count + unit_test_array("the sums of a single row", sums, expected, 2, 0.0);
}

/**
 * Check the shape that a new layer gives, and how many rows it takes: a size_t can hold the
 * size of the longer ones, those of the input or of the output.
 *
 * @param int in_features
 *   The number of input features.
 * @param int out_features
 *   The number of output features.
 * @param size_t longer
 *   The larger one of the two.
 *
 * @return int
 *   How many checks failed.
 */
static int check_shape_of_layer(int in_features, int out_features, size_t longer) {
  struct dense_layer *layer = dense_layer_create(in_features, out_features);
  if (layer == NULL) {
    return unit_test_report("dense_layer_create()", 0, "has memory for a small layer");
  }
  int given_inputs = dense_layer_in_features(layer);
  int given_outputs = dense_layer_out_features(layer);
  size_t most_rows = layer->most_rows;
  dense_layer_destroy(layer);
  int failure_count = unit_test_report("dense_layer_in_features()", given_inputs == in_features, "gives the number of the input features");
  failure_count += unit_test_report("dense_layer_out_features()", given_outputs == out_features, "gives the number of the output features");
  return failure_count + unit_test_report("dense_layer_create()", most_rows == SIZE_MAX / sizeof(double) / longer, "finds how many rows the layer takes");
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
  int failure_count = check_forward_passes();
  failure_count += check_incomplete_passes();
  failure_count += check_backward_rows();
  failure_count += check_skipped_gradient();
  failure_count += check_init();
  failure_count += check_products();
  failure_count += check_step_of_one_row();
  failure_count += check_shape_of_layer(2, 3, 3);
  failure_count += check_shape_of_layer(5, 4, 5);
  failure_count += check_missing_layer();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
