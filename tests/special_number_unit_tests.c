/**
 * @file special_number_unit_tests.c
 * @brief The tests of passes with NaN, with infinities and with zeros of both signs.
 *
 * Each case runs with one row and with several rows, and with a narrow and a wide layer: the
 * library calculates a wide block in another way than a narrow one.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "special_number_unit_tests.h"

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
 * Count the values that aren't the expected number. A 0.0 isn't a -0.0, and each NaN is
 * like each other one.
 *
 * @param const double *values
 *   The values.
 * @param size_t count
 *   How many there are.
 * @param double expected
 *   The number.
 *
 * @return int
 *   How many are another number.
 */
static int count_others(const double *values, size_t count, double expected) {
  int other_count = 0;
  for (size_t i = 0; i < count; i++) {
    int is_same = unit_test_is_same_number(values[i], expected);
    other_count += is_same == 0;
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
 * @param int rows
 *   The number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward(const struct special_case *test, const struct dense_layer *layer, int rows) {
  double input[MOST_ROWS * MOST_FEATURES];
  double output[MOST_ROWS * MOST_FEATURES];
  size_t output_count = (size_t)rows * (size_t)layer->out_features;
  fill(input, MOST_ROWS * MOST_FEATURES, test->value);
  int status = dense_layer_forward_rows(layer, input, output, rows);
  int other_count = count_others(output, output_count, test->expected);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s, %d outputs, %d rows", test->name, layer->out_features, rows);  // The room is enough for each name.
  return unit_test_report("the forward pass with", status == 0 && other_count == 0, name);
}

/**
 * Check a case with the backward pass: the output's gradient has the value of the case, and the
 * input its weight, so all three gradients get the numbers of the case.
 *
 * @param const struct special_case *test
 *   The case.
 * @param const struct dense_layer *layer
 *   The layer, with the weight of the case.
 * @param int rows
 *   The number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward(const struct special_case *test, const struct dense_layer *layer, int rows) {
  double input[MOST_ROWS * MOST_FEATURES];
  double d_output[MOST_ROWS * MOST_FEATURES];
  double d_input[MOST_ROWS * MOST_FEATURES];
  double d_weight[MOST_FEATURES * MOST_FEATURES];
  double d_bias[MOST_FEATURES];
  fill(input, MOST_ROWS * MOST_FEATURES, test->weight);
  fill(d_output, MOST_ROWS * MOST_FEATURES, test->value);
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  int status = dense_layer_backward_rows(layer, &pass, rows);
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  int other_count = count_others(d_input, (size_t)rows * in_features, test->expected);
  other_count += count_others(d_weight, out_features * in_features, test->expected);
  // The sums of the bias have no factor: they are the values themselves.
  double bias_sum = 0.0;
  for (int t = 0; t < rows; t++) {
    bias_sum = bias_sum + test->value;
  }
  other_count += count_others(d_bias, out_features, bias_sum);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s, %d outputs, %d rows", test->name, layer->out_features, rows);  // The room is enough for each name.
  return unit_test_report("the backward pass with", status == 0 && other_count == 0, name);
}

/**
 * Check all cases with a square layer.
 *
 * @param int features
 *   The number of its inputs, and of its outputs.
 *
 * @return int
 *   How many checks failed.
 */
static int check_layer(int features) {
  struct dense_layer *layer = dense_layer_create(features, features);
  if (layer == NULL) {
    return unit_test_report("dense_layer_create()", 0, "has memory for a small layer");
  }
  size_t weight_count = (size_t)features * (size_t)features;
  double *weights = dense_layer_weights(layer);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(special_cases) / sizeof(special_cases[0]); i++) {
    fill(weights, weight_count, special_cases[i].weight);
    failure_count += check_forward(&special_cases[i], layer, 1);
    failure_count += check_forward(&special_cases[i], layer, MOST_ROWS);
    failure_count += check_backward(&special_cases[i], layer, 1);
    failure_count += check_backward(&special_cases[i], layer, MOST_ROWS);
  }
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Check the function for one row: a product of -0.0, and a gradient of -0.0, give 0.0.
 *
 * @return int
 *   How many checks failed.
 */
static int check_one_row(void) {
  double weights[] = {0.0, 0.0};
  double bias[] = {0.0};
  const struct dense_layer layer = {.in_features = 2, .out_features = 1, .most_rows = MOST_ROWS, .weights = weights, .bias = bias};
  const double input[] = {3.0, 4.0};
  const double d_output[] = {-0.0};
  double d_input[2];
  double d_weight[2];
  double d_bias[1];
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  int status = dense_layer_backward(&layer, &pass);
  int other_count = count_others(d_input, 2, 0.0);
  other_count += count_others(d_weight, 2, 0.0);
  other_count += count_others(d_bias, 1, 0.0);
  return unit_test_report("dense_layer_backward()", status == 0 && other_count == 0, "gives 0.0 and not -0.0");
}

/** {@inheritdoc} */
int run_special_number_unit_tests(void) {
  int failure_count = check_layer(2);
  failure_count += check_layer(MOST_FEATURES);
  failure_count += check_one_row();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
