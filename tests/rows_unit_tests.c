/**
 * @file rows_unit_tests.c
 * @brief The tests that compare the functions for several rows with plain loops, and the loop for
 *   a single row with the blocks, bit for bit.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <prng.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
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
 * The number of values from one row to the next for dense_add_products().
 */
#define ROW_STEP (MAX_OUTPUTS + 2)

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * What the sums' neighbours hold, so that a write beside the sums is seen.
 */
#define UNTOUCHED 12345.0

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
 * @param size_t rows
 *   The number of rows.
 * @param double *output
 *   The place for the output.
 */
static void expect_output(const struct dense_layer *layer, const double *input, size_t rows, double *output) {
  size_t inputs = (size_t)layer->in_features;
  size_t outputs = (size_t)layer->out_features;
  for (size_t t = 0; t < rows; t++) {
    for (size_t j = 0; j < outputs; j++) {
      double sum = layer->bias[j];
      for (size_t i = 0; i < inputs; i++) {
        sum = sum + (layer->weights[(j * inputs) + i] * input[(t * inputs) + i]);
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
 * @param size_t rows
 *   The number of rows.
 * @param struct rows_results *results
 *   The place for the gradients.
 */
static void expect_parameter_gradients(const struct dense_layer *layer, const struct rows_input *data, size_t rows, struct rows_results *results) {
  size_t inputs = (size_t)layer->in_features;
  size_t outputs = (size_t)layer->out_features;
  for (size_t j = 0; j < outputs; j++) {
    results->d_bias[j] = 0.0;
    for (size_t i = 0; i < inputs; i++) {
      results->d_weight[(j * inputs) + i] = 0.0;
    }
    for (size_t t = 0; t < rows; t++) {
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
 * @param size_t rows
 *   The number of rows.
 * @param double *d_input
 *   The place for the gradient.
 */
static void expect_input_gradient(const struct dense_layer *layer, const double *d_output, size_t rows, double *d_input) {
  size_t inputs = (size_t)layer->in_features;
  size_t outputs = (size_t)layer->out_features;
  for (size_t t = 0; t < rows; t++) {
    for (size_t i = 0; i < inputs; i++) {
      double sum = 0.0;
      for (size_t j = 0; j < outputs; j++) {
        sum = sum + (layer->weights[(j * inputs) + i] * d_output[(t * outputs) + j]);
      }
      d_input[(t * inputs) + i] = sum;
    }
  }
}

/**
 * Tell whether two results have the same bits.
 *
 * @param const double *actual
 *   The library's values.
 * @param const double *expected
 *   The values of the plain loops.
 * @param size_t count
 *   The number of values.
 *
 * @return int
 *   1 when they do; otherwise 0.
 */
static int have_same_bits(const double *actual, const double *expected, size_t count) {
  for (size_t i = 0; i < count; i++) {
    if (!unit_test_is_same_number(actual[i], expected[i])) {
      return 0;
    }
  }
  return 1;
}

/**
 * Compare all results of one shape with the plain loops.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param int rows
 *   The number of rows.
 * @param const struct rows_results *actual
 *   The library's results.
 * @param const struct rows_results *expected
 *   Those of the plain loops.
 *
 * @return int
 *   How many checks failed. Only those have a line, because there are hundreds of shapes.
 */
static int compare_results(const struct dense_layer *layer, int rows, const struct rows_results *actual, const struct rows_results *expected) {
  size_t inputs = (size_t)layer->in_features;
  size_t outputs = (size_t)layer->out_features;
  int is_output_same = have_same_bits(actual->output, expected->output, (size_t)rows * outputs);
  int is_d_input_same = have_same_bits(actual->d_input, expected->d_input, (size_t)rows * inputs);
  int is_d_weight_same = have_same_bits(actual->d_weight, expected->d_weight, outputs * inputs);
  int is_d_bias_same = have_same_bits(actual->d_bias, expected->d_bias, outputs);
  if (is_output_same + is_d_input_same + is_d_weight_same + is_d_bias_same == 4) {
    return 0;
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%d inputs, %d outputs, %d rows; the output, d_input, d_weight, d_bias: %d%d%d%d", layer->in_features, layer->out_features, rows, is_output_same, is_d_input_same, is_d_weight_same, is_d_bias_same);  // The room is enough for each number.
  return unit_test_report("the bits of the plain loops for", 0, name);
}

/**
 * Run both passes for one shape, and compare every result with the plain loops.
 *
 * @param int inputs
 *   The number of inputs.
 * @param int outputs
 *   The number of outputs.
 * @param int rows
 *   The number of rows.
 *
 * @return int
 *   How many checks failed.
 */
static int check_shape(int inputs, int outputs, int rows) {
  static struct rows_input data;
  static struct rows_results actual;
  static struct rows_results expected;
  struct dense_layer *layer = create_zero_layer(inputs, outputs);
  if (layer == NULL) {
    return 1;
  }
  // Each shape has values of its own.
  uint64_t seed = ((uint64_t)inputs * 1000000U) + ((uint64_t)outputs * 1000U) + (uint64_t)rows;
  struct prng *prng = prng_create(seed);
  if (prng == NULL) {
    dense_layer_destroy(layer);
    return unit_test_report("prng_create()", 0, "has memory for a generator");
  }
  fill_values(layer->weights, (size_t)inputs * (size_t)outputs, prng);
  fill_values(layer->bias, (size_t)outputs, prng);
  fill_values(data.input, (size_t)rows * (size_t)inputs, prng);
  fill_values(data.d_output, (size_t)rows * (size_t)outputs, prng);
  prng_destroy(prng);
  expect_output(layer, data.input, (size_t)rows, expected.output);
  expect_parameter_gradients(layer, &data, (size_t)rows, &expected);
  expect_input_gradient(layer, data.d_output, (size_t)rows, expected.d_input);
  const struct dense_backward_pass pass = {.input = data.input, .d_output = data.d_output, .d_input = actual.d_input, .d_weight = actual.d_weight, .d_bias = actual.d_bias};
  int forward_status = dense_layer_forward_rows(layer, data.input, actual.output, rows);
  int backward_status = dense_layer_backward_rows(layer, &pass, rows);
  int failure_count = compare_results(layer, rows, &actual, &expected);
  if (forward_status != 0 || backward_status != 0) {
    failure_count += unit_test_report("the functions for several rows", 0, "take every shape");
  }
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Check every shape: sizes around those of the blocks and the passes, and sizes that they
 * don't divide.
 *
 * @return int
 *   How many checks failed.
 */
static int check_shapes(void) {
  static const int input_sizes[] = {1, 2, 3, 4, 5, 16, 31, 32, 33, 64, MAX_INPUTS};
  static const int output_sizes[] = {1, 3, 8, 15, 16, 17, 32, MAX_OUTPUTS};
  int failure_count = 0;
  int shape_count = 0;
  for (size_t i = 0; i < sizeof(input_sizes) / sizeof(input_sizes[0]); i++) {
    for (size_t j = 0; j < sizeof(output_sizes) / sizeof(output_sizes[0]); j++) {
      for (int rows = 1; rows <= MAX_ROWS; rows++) {
        failure_count += check_shape(input_sizes[i], output_sizes[j], rows);
        shape_count++;
      }
    }
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%d shapes give the same bits as plain loops", shape_count);  // The room is enough for each number.
  return failure_count + unit_test_report("the functions for several rows", failure_count == 0, name);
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
 * Compare the gradients of a layer with one output for a single row, which has a loop of its own,
 * with the sums of dense_add_products(), which goes through the blocks. The input has zeros of
 * both signs, an infinity and NaN.
 *
 * @param int inputs
 *   The number of inputs, at most MAX_INPUTS.
 * @param double d_output
 *   The gradient of the output.
 *
 * @return int
 *   0 when every bit is the same; otherwise 1.
 */
static int compare_single_row(int inputs, double d_output) {
  static const double numbers[] = {1.5, -0.0, INFINITY, -3e-5, 0.0, NAN, -2e3};
  double d_input[MAX_INPUTS];
  double d_weight[MAX_INPUTS];
  double d_bias[1];
  double expected[MAX_INPUTS] = {0.0};
  struct dense_layer *layer = create_zero_layer(inputs, 1);
  if (layer == NULL) {
    return 1;
  }
  for (int i = 0; i < inputs; i++) {
    layer->weights[i] = numbers[(size_t)i % (sizeof(numbers) / sizeof(numbers[0]))];
  }
  // The weights are the input too, so that both gradients have the same products.
  const struct dense_backward_pass pass = {.input = layer->weights, .d_output = &d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  const struct dense_products products = {.factors = &d_output, .factor_step = 1, .rows = layer->weights, .row_step = (size_t)inputs, .count = 1};
  int status = dense_layer_backward_rows(layer, &pass, 1);
  status += dense_add_products(&products, expected, (size_t)inputs);
  int is_d_input_same = have_same_bits(d_input, expected, (size_t)inputs);
  int is_d_weight_same = have_same_bits(d_weight, expected, (size_t)inputs);
  dense_layer_destroy(layer);
  return (status == 0 && is_d_input_same != 0 && is_d_weight_same != 0) ? 0 : 1;
}

/**
 * Check the loop for a single row: every number of inputs, with gradients of each kind.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_single_rows(void) {
  static const struct single_row_case cases[] = {
    {"gives the bits of the blocks", 0.75},
    {"gives the bits of the blocks for a gradient of -0.0", -0.0},
    {"gives the bits of the blocks for an infinite gradient", -INFINITY},
    {"gives the bits of the blocks for a gradient of NaN", NAN},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    int wrong_count = 0;
    for (int inputs = 1; inputs <= MAX_INPUTS; inputs++) {
      wrong_count += compare_single_row(inputs, cases[i].d_output);
    }
    failure_count += unit_test_report("a single row", wrong_count == 0, cases[i].name);
  }
  return failure_count;
}

/**
 * Call dense_add_products() for rows and factors that stand apart, and compare the sums with
 * plain loops. Nothing beside the sums may change.
 *
 * @param size_t count
 *   The number of rows.
 * @param size_t width
 *   The number of sums.
 *
 * @return int
 *   How many checks failed.
 */
static int check_sums(size_t count, size_t width) {
  double factors[MAX_ROWS * 3];
  double rows[MAX_ROWS * ROW_STEP];
  double sums[MAX_OUTPUTS + 1];
  double expected[MAX_OUTPUTS + 1];
  struct prng *prng = prng_create((count * 1000U) + width);
  if (prng == NULL) {
    return unit_test_report("prng_create()", 0, "has memory for a generator");
  }
  fill_values(factors, sizeof(factors) / sizeof(factors[0]), prng);
  fill_values(rows, sizeof(rows) / sizeof(rows[0]), prng);
  fill_values(sums, width, prng);
  prng_destroy(prng);
  for (size_t i = width; i <= MAX_OUTPUTS; i++) {
    sums[i] = UNTOUCHED;
  }
  memcpy(expected, sums, sizeof(expected));
  for (size_t r = 0; r < count; r++) {
    for (size_t i = 0; i < width; i++) {
      expected[i] = expected[i] + (factors[r * 3] * rows[(r * ROW_STEP) + i]);
    }
  }
  const struct dense_products products = {.factors = factors, .factor_step = 3, .rows = rows, .row_step = ROW_STEP, .count = count};
  int status = dense_add_products(&products, sums, width);
  if (status == 0 && have_same_bits(sums, expected, MAX_OUTPUTS + 1)) {
    return 0;
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%zu sums over %zu rows, with the status %d", width, count, status);  // The room is enough for each number.
  return unit_test_report("dense_add_products() with", 0, name);
}

/**
 * Check dense_add_products() for each number of rows and sums, also none.
 *
 * @return int
 *   How many checks failed.
 */
static int check_add_products(void) {
  int failure_count = 0;
  for (size_t count = 0; count <= MAX_ROWS; count++) {
    for (size_t width = 0; width <= MAX_OUTPUTS; width++) {
      failure_count += check_sums(count, width);
    }
  }
  return failure_count + unit_test_report("dense_add_products()", failure_count == 0, "gives the same bits as plain loops for every number of rows and sums");
}

/** {@inheritdoc} */
int run_rows_unit_tests(void) {
  int failure_count = check_shapes();
  failure_count += check_single_rows();
  failure_count += check_add_products();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
