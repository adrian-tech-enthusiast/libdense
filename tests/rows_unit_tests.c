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
 * @file rows_unit_tests.c
 * @brief The tests that compare the passes with plain loops, bit for bit: every way that a pass can
 *   take has to give the same.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <prng.h>
#include <test.h>
#include "../include/dense.h"
#include "rows_unit_tests.h"
#include "test_layers.h"

/**
 * The largest shape of the tests. Blocks of 32 inputs and 16 outputs, and passes of 4 rows,
 * fit into it more than once, with some left over.
 */
#define MAX_INPUTS 70
#define MAX_OUTPUTS 35
#define MAX_ROWS 9

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 140

/**
 * What a pass over some rows gets.
 */
struct rows_input {

  /**
   * The input of the rows.
   *
   * @var double input[MAX_ROWS * MAX_INPUTS].
   */
  double input[MAX_ROWS * MAX_INPUTS];

  /**
   * The gradient of the rows' output.
   *
   * @var double d_output[MAX_ROWS * MAX_OUTPUTS].
   */
  double d_output[MAX_ROWS * MAX_OUTPUTS];
};

/**
 * What both passes give for some rows.
 */
struct rows_results {

  /**
   * The output.
   *
   * @var double output[MAX_ROWS * MAX_OUTPUTS].
   */
  double output[MAX_ROWS * MAX_OUTPUTS];

  /**
   * The gradient of the input.
   *
   * @var double d_input[MAX_ROWS * MAX_INPUTS].
   */
  double d_input[MAX_ROWS * MAX_INPUTS];

  /**
   * The gradient of the weights.
   *
   * @var double d_weight[MAX_OUTPUTS * MAX_INPUTS].
   */
  double d_weight[MAX_OUTPUTS * MAX_INPUTS];

  /**
   * The gradient of the bias.
   *
   * @var double d_bias[MAX_OUTPUTS].
   */
  double d_bias[MAX_OUTPUTS];
};

/**
 * Draw a value. The values are positive and negative, and some are a million times as large as
 * others: with such values, another order of the additions changes a sum's last digits.
 *
 * @param struct prng *prng
 *   The generator.
 *
 * @return double
 *   The value.
 */
static double draw_value(struct prng *prng) {
  static const double scales[] = {1000.0, 0.001, 1.0, 1.0};
  uint64_t kind = prng_next_below(prng, 4);
  double number = prng_next_double(prng);
  return (number - 0.5) * scales[kind];
}

/**
 * Fill an array with values of draw_value().
 *
 * @param double *values
 *   The array.
 * @param size_t count
 *   The number of values.
 * @param struct prng *prng
 *   The generator.
 */
static void fill_values(double *values, size_t count, struct prng *prng) {
  for (size_t i = 0; i < count; i++) {
    values[i] = draw_value(prng);
  }
}

/**
 * Calculate the output of the rows with plain loops.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const double *input
 *   The input of the rows.
 * @param size_t row_count
 *   The number of rows.
 * @param double *output
 *   The place for the output.
 */
static void expect_output(const struct dense_layer *layer, const double *input, size_t row_count, double *output) {
  struct dense_shape shape = dense_layer_shape(layer);
  size_t inputs = shape.in_features;
  size_t outputs = shape.out_features;
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  for (size_t t = 0; t < row_count; t++) {
    for (size_t j = 0; j < outputs; j++) {
      double sum = bias[j];
      for (size_t i = 0; i < inputs; i++) {
        sum = sum + (weights[(j * inputs) + i] * input[(t * inputs) + i]);
      }
      output[(t * outputs) + j] = sum;
    }
  }
}

/**
 * Calculate the gradients of the weights and of the bias with plain loops: each is a sum over
 * the rows.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct rows_input *data
 *   The input, and the output's gradient.
 * @param size_t row_count
 *   The number of rows.
 * @param struct rows_results *results
 *   The place for the gradients.
 */
static void expect_parameter_gradients(const struct dense_layer *layer, const struct rows_input *data, size_t row_count, struct rows_results *results) {
  struct dense_shape shape = dense_layer_shape(layer);
  size_t inputs = shape.in_features;
  size_t outputs = shape.out_features;
  for (size_t j = 0; j < outputs; j++) {
    results->d_bias[j] = 0.0;
    for (size_t i = 0; i < inputs; i++) {
      results->d_weight[(j * inputs) + i] = 0.0;
    }
    for (size_t t = 0; t < row_count; t++) {
      double factor = data->d_output[(t * outputs) + j];
      results->d_bias[j] = results->d_bias[j] + factor;
      for (size_t i = 0; i < inputs; i++) {
        results->d_weight[(j * inputs) + i] = results->d_weight[(j * inputs) + i] + (factor * data->input[(t * inputs) + i]);
      }
    }
  }
}

/**
 * Calculate the gradient of the input with plain loops: each value is a sum over the outputs of
 * its row.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const double *d_output
 *   The gradient of the output.
 * @param size_t row_count
 *   The number of rows.
 * @param double *d_input
 *   The place for the gradient.
 */
static void expect_input_gradient(const struct dense_layer *layer, const double *d_output, size_t row_count, double *d_input) {
  struct dense_shape shape = dense_layer_shape(layer);
  size_t inputs = shape.in_features;
  size_t outputs = shape.out_features;
  const double *weights = dense_layer_weights(layer);
  for (size_t t = 0; t < row_count; t++) {
    for (size_t i = 0; i < inputs; i++) {
      double sum = 0.0;
      for (size_t j = 0; j < outputs; j++) {
        sum = sum + (weights[(j * inputs) + i] * d_output[(t * outputs) + j]);
      }
      d_input[(t * inputs) + i] = sum;
    }
  }
}

/**
 * Compare all results of one shape with the plain loops.
 *
 * @param const struct dense_shape *shape
 *   The shape.
 * @param size_t row_count
 *   The number of rows.
 * @param const struct rows_results *actual
 *   The library's results.
 * @param const struct rows_results *expected
 *   Those of the plain loops.
 *
 * @return size_t
 *   How many checks failed. Only those have a line, because there are hundreds of shapes.
 */
static size_t compare_results(const struct dense_shape *shape, size_t row_count, const struct rows_results *actual, const struct rows_results *expected) {
  size_t inputs = shape->in_features;
  size_t outputs = shape->out_features;
  bool is_output_same = unit_test_are_same_numbers(actual->output, expected->output, row_count * outputs);
  bool is_d_input_same = unit_test_are_same_numbers(actual->d_input, expected->d_input, row_count * inputs);
  bool is_d_weight_same = unit_test_are_same_numbers(actual->d_weight, expected->d_weight, outputs * inputs);
  bool is_d_bias_same = unit_test_are_same_numbers(actual->d_bias, expected->d_bias, outputs);
  bool are_rows_same = (is_output_same && is_d_input_same);
  bool are_sums_same = (is_d_weight_same && is_d_bias_same);
  if (are_rows_same && are_sums_same) {
    return 0;
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%zu inputs, %zu outputs, %zu rows; the output, d_input, d_weight, d_bias: %d%d%d%d", inputs, outputs, row_count, is_output_same, is_d_input_same, is_d_weight_same, is_d_bias_same); // The room is enough for each number.
  return unit_test_report("the bits of the plain loops for", name, false);
}

/**
 * Run both passes for one shape, and compare every result with the plain loops.
 *
 * @param const struct dense_shape *shape
 *   The shape.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_shape(const struct dense_shape *shape, size_t row_count) {
  static struct rows_input data;
  static struct rows_results actual;
  static struct rows_results expected;
  size_t inputs = shape->in_features;
  size_t outputs = shape->out_features;
  struct dense_layer *layer = create_zero_layer(inputs, outputs);
  if (layer == NULL) {
    return 1;
  }

  // Each shape has values of its own.
  struct prng prng = prng_start((inputs * 1000000U) + (outputs * 1000U) + row_count);
  struct layer_arrays arrays = find_arrays(layer);
  fill_values(arrays.weights, inputs * outputs, &prng);
  fill_values(arrays.bias, outputs, &prng);
  fill_values(data.input, row_count * inputs, &prng);
  fill_values(data.d_output, row_count * outputs, &prng);
  expect_output(layer, data.input, row_count, expected.output);
  expect_parameter_gradients(layer, &data, row_count, &expected);
  expect_input_gradient(layer, data.d_output, row_count, expected.d_input);
  const struct dense_forward_pass forward = {.input = data.input, .output = actual.output, .row_count = row_count};
  const struct dense_backward_pass backward = {.input = data.input, .d_output = data.d_output, .d_input = actual.d_input, .row_count = row_count};
  enum dense_status forward_status = dense_layer_forward(layer, &forward);
  enum dense_status backward_status = dense_layer_backward(layer, &backward);
  memcpy(actual.d_weight, arrays.d_weight, outputs * inputs * sizeof(double));
  memcpy(actual.d_bias, arrays.d_bias, outputs * sizeof(double));
  dense_layer_destroy(&layer);
  size_t failure_count = compare_results(shape, row_count, &actual, &expected);
  if (forward_status != DENSE_OK || backward_status != DENSE_OK) {
    failure_count += unit_test_report("both passes", "take every shape", false);
  }
  return failure_count;
}

/**
 * Send the rows of a batch back in two calls, of which the second one adds, and compare the
 * gradients with those of plain loops over the whole batch.
 *
 * @param struct dense_layer *layer
 *   The layer.
 * @param const struct rows_input *data
 *   The rows.
 * @param size_t row_count
 *   How many rows the batch has.
 * @param size_t first_count
 *   How many of them go back in the first call.
 *
 * @return bool
 *   true when every bit is the same; otherwise false.
 */
static bool has_bits_of_whole_batch(struct dense_layer *layer, const struct rows_input *data, size_t row_count, size_t first_count) {
  static struct rows_results expected;
  double d_input[MAX_ROWS * MAX_INPUTS];
  struct dense_shape shape = dense_layer_shape(layer);
  size_t inputs = shape.in_features;
  size_t outputs = shape.out_features;
  expect_parameter_gradients(layer, data, row_count, &expected);
  expect_input_gradient(layer, data->d_output, row_count, expected.d_input);
  const struct dense_backward_pass first = {.input = data->input, .d_output = data->d_output, .d_input = d_input, .row_count = first_count};
  const struct dense_backward_pass rest = {
    .input = &data->input[first_count * inputs],
    .d_output = &data->d_output[first_count * outputs],
    .d_input = &d_input[first_count * inputs],
    .row_count = row_count - first_count,
  };
  enum dense_status first_status = dense_layer_backward(layer, &first);
  enum dense_status rest_status = dense_layer_add_backward(layer, &rest);
  struct layer_arrays arrays = find_arrays(layer);
  bool is_d_input_same = unit_test_are_same_numbers(d_input, expected.d_input, row_count * inputs);
  bool is_d_weight_same = unit_test_are_same_numbers(arrays.d_weight, expected.d_weight, outputs * inputs);
  bool is_d_bias_same = unit_test_are_same_numbers(arrays.d_bias, expected.d_bias, outputs);
  bool are_taken = (first_status == DENSE_OK && rest_status == DENSE_OK);
  bool are_sums_same = (is_d_weight_same && is_d_bias_same);
  return are_taken && is_d_input_same && are_sums_same;
}

/**
 * Check batches that go back in two calls: few and many inputs, and every place for the cut.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_batches_in_two_calls(void) {
  static const size_t input_sizes[] = {1, 3, 7, 8, 16, 33, MAX_INPUTS};
  static struct rows_input data;
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(input_sizes) / sizeof(input_sizes[0]); i++) {
    struct dense_layer *layer = create_zero_layer(input_sizes[i], 3);
    if (layer == NULL) {
      return failure_count + 1;
    }
    struct prng prng = prng_start(input_sizes[i]);
    struct layer_arrays arrays = find_arrays(layer);
    fill_values(arrays.weights, input_sizes[i] * 3, &prng);
    fill_values(data.input, MAX_ROWS * input_sizes[i], &prng);
    fill_values(data.d_output, MAX_ROWS * 3, &prng);
    int wrong_count = 0;
    for (size_t first_count = 1; first_count < MAX_ROWS; first_count++) {
      wrong_count += (has_bits_of_whole_batch(layer, &data, MAX_ROWS, first_count)) ? 0 : 1;
    }
    dense_layer_destroy(&layer);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "gives the bits of one call, with %zu inputs", input_sizes[i]); // The room is enough for each number.
    failure_count += unit_test_report("a batch in two calls", name, wrong_count == 0);
  }
  return failure_count;
}

/**
 * What a pass that adds finds in the gradient, and the gradient of the output that it gets.
 */
struct addition_case {

  /**
   * What the two are.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Every number of the gradient before the call.
   *
   * @var double start.
   */
  double start;

  /**
   * The gradient of the output.
   *
   * @var double d_output.
   */
  double d_output;
};

/**
 * Add a row to a gradient, and compare each number with the sum of the one before and its product.
 *
 * @param const struct addition_case *test
 *   The gradient before, and the gradient of the output.
 * @param size_t inputs
 *   The number of inputs, at most MAX_INPUTS.
 *
 * @return bool
 *   true when every bit is the same; otherwise false.
 */
static bool has_bits_of_plain_addition(const struct addition_case *test, size_t inputs) {
  static const double numbers[] = {1.5, -0.0, INFINITY, -3e-5, 0.0, NAN, -2e3};
  double input[MAX_INPUTS];
  double expected[MAX_INPUTS];
  struct dense_layer *layer = create_zero_layer(inputs, 1);
  if (layer == NULL) {
    return false;
  }
  struct layer_arrays arrays = find_arrays(layer);
  arrays.d_bias[0] = test->start;
  double expected_bias = test->start + test->d_output;
  for (size_t i = 0; i < inputs; i++) {
    input[i] = numbers[i % (sizeof(numbers) / sizeof(numbers[0]))];
    arrays.d_weight[i] = test->start;
    double product = test->d_output * input[i];
    expected[i] = test->start + product;
  }
  const struct dense_backward_pass pass = {.input = input, .d_output = &test->d_output, .row_count = 1};
  enum dense_status status = dense_layer_add_backward(layer, &pass);
  bool is_weight_same = unit_test_are_same_numbers(arrays.d_weight, expected, inputs);
  bool is_bias_same = unit_test_are_same_numbers(arrays.d_bias, &expected_bias, 1);
  dense_layer_destroy(&layer);
  return status == DENSE_OK && is_weight_same && is_bias_same;
}

/**
 * Check what a pass that adds does with the zeros of both signs, and with other numbers that stand
 * in the gradient before.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_additions(void) {
  static const struct addition_case cases[] = {
    {"a gradient of 0.0", 0.0, 0.75},
    {"a gradient of 0.0, for an output's gradient of -0.0", 0.0, -0.0},
    {"a gradient of -0.0", -0.0, 0.75},
    {"a gradient of -0.0, for an output's gradient of -0.0", -0.0, -0.0},
    {"a gradient that isn't 0", 0.1, 0.7},
    {"an infinite gradient", INFINITY, 0.75},
  };
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    size_t right_count = 0;
    for (size_t inputs = 1; inputs <= MAX_INPUTS; inputs++) {
      right_count += has_bits_of_plain_addition(&cases[i], inputs);
    }
    failure_count += unit_test_report("a row is added one number at a time to", cases[i].name, right_count == MAX_INPUTS);
  }
  return failure_count;
}

/**
 * Check every shape: sizes around those of the blocks and the passes, and sizes that they
 * don't divide.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_shapes(void) {
  static const size_t input_sizes[] = {1, 2, 3, 4, 5, 16, 31, 32, 33, 64, MAX_INPUTS};
  static const size_t output_sizes[] = {1, 3, 8, 15, 16, 17, 32, MAX_OUTPUTS};
  size_t failure_count = 0;
  int shape_count = 0;
  for (size_t i = 0; i < sizeof(input_sizes) / sizeof(input_sizes[0]); i++) {
    for (size_t j = 0; j < sizeof(output_sizes) / sizeof(output_sizes[0]); j++) {
      const struct dense_shape shape = {.in_features = input_sizes[i], .out_features = output_sizes[j]};
      for (size_t row_count = 1; row_count <= MAX_ROWS; row_count++) {
        failure_count += check_shape(&shape, row_count);
        shape_count++;
      }
    }
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%d shapes give the same bits as plain loops", shape_count); // The room is enough for each number.
  return failure_count + unit_test_report("both passes", name, failure_count == 0);
}

/**
 * A gradient of the output, for the tests of a single row.
 */
struct single_row_case {

  /**
   * What it is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The gradient.
   *
   * @var double d_output.
   */
  double d_output;
};

/**
 * Compare the gradients of a layer with one output for a single row, whose sums have a single
 * product each, with a sum that starts at 0.0. The input has zeros of both signs, an infinity and
 * NaN.
 *
 * @param size_t inputs
 *   The number of inputs, at most MAX_INPUTS.
 * @param double d_output
 *   The gradient of the output.
 *
 * @return int
 *   0 when every bit is the same; otherwise 1.
 */
static int compare_single_row(size_t inputs, double d_output) {
  static const double numbers[] = {1.5, -0.0, INFINITY, -3e-5, 0.0, NAN, -2e3};
  double d_input[MAX_INPUTS];
  double input[MAX_INPUTS];
  double expected[MAX_INPUTS];
  struct dense_layer *layer = create_zero_layer(inputs, 1);
  if (layer == NULL) {
    return 1;
  }

  // The weights are the input too, so that both gradients have the same products.
  struct layer_arrays arrays = find_arrays(layer);
  for (size_t i = 0; i < inputs; i++) {
    input[i] = numbers[i % (sizeof(numbers) / sizeof(numbers[0]))];
    arrays.weights[i] = input[i];
    double product = d_output * input[i];
    expected[i] = 0.0 + product;
  }
  const struct dense_backward_pass pass = {.input = input, .d_output = &d_output, .d_input = d_input, .row_count = 1};
  enum dense_status status = dense_layer_backward(layer, &pass);
  bool is_d_input_same = unit_test_are_same_numbers(d_input, expected, inputs);
  bool is_d_weight_same = unit_test_are_same_numbers(arrays.d_weight, expected, inputs);
  dense_layer_destroy(&layer);
  return (status == DENSE_OK && is_d_input_same && is_d_weight_same) ? 0 : 1;
}

/**
 * Check the gradients of a single row: every number of inputs, with gradients of each kind.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_single_rows(void) {
  static const struct single_row_case cases[] = {
    {"gives the bits of a sum", 0.75},
    {"gives the bits of a sum for a gradient of -0.0", -0.0},
    {"gives the bits of a sum for an infinite gradient", -INFINITY},
    {"gives the bits of a sum for a gradient of NaN", NAN},
  };
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    int wrong_count = 0;
    for (size_t inputs = 1; inputs <= MAX_INPUTS; inputs++) {
      wrong_count += compare_single_row(inputs, cases[i].d_output);
    }
    failure_count += unit_test_report("a single row", cases[i].name, wrong_count == 0);
  }
  return failure_count;
}

/** {@inheritdoc} */
size_t run_rows_unit_tests(void) {
  size_t failure_count = check_shapes();
  failure_count += check_single_rows();
  failure_count += check_batches_in_two_calls();
  failure_count += check_additions();
  return failure_count;
}
