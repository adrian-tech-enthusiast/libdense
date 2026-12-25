#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <test.h>
#include "../include/dense.h"
#include "rows_unit_tests.h"

/**
 * The largest shape of the tests. Blocks of 32 inputs and 16 outputs, and passes of 4 rows,
 * fit into it more than once, with some left over.
 */
#define MAX_INPUTS 70
#define MAX_OUTPUTS 35
#define MAX_ROWS 9

/**
 * The room for the name of a case.
 */
#define NAME_SIZE 96

/**
 * What the sums' neighbours hold, so that a write beside the sums is seen.
 */
#define UNTOUCHED 12345.0

/**
 * The buffers of one shape: what goes in, and each result twice, from the library and from
 * the plain loops.
 */
struct rows_case {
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

  /**
   * The output: the library's and the expected one.
   *
   * @var double output[2][MAX_ROWS * MAX_OUTPUTS].
   */
  double output[2][MAX_ROWS * MAX_OUTPUTS];

  /**
   * The gradient of the input: the library's and the expected one.
   *
   * @var double d_input[2][MAX_ROWS * MAX_INPUTS].
   */
  double d_input[2][MAX_ROWS * MAX_INPUTS];

  /**
   * The gradient of the weights: the library's and the expected one.
   *
   * @var double d_weight[2][MAX_OUTPUTS * MAX_INPUTS].
   */
  double d_weight[2][MAX_OUTPUTS * MAX_INPUTS];

  /**
   * The gradient of the bias: the library's and the expected one.
   *
   * @var double d_bias[2][MAX_OUTPUTS].
   */
  double d_bias[2][MAX_OUTPUTS];
};

/**
 * Gives the next value of a fixed sequence. The values are positive and negative, and some
 * are a million times as large as others: with such values, another order of the additions
 * changes a sum's last digits.
 *
 * @param uint64_t *state
 *   The place in the sequence.
 *
 * @return double
 *   The value.
 */
static double draw_value(uint64_t *state) {
  // The numbers of Knuth's linear congruential generator MMIX.
  *state = (*state * 6364136223846793005U) + 1442695040888963407U;
  uint64_t high_bits = *state >> 32;
  double value = ((double)high_bits / 4294967296.0) - 0.5;
  uint64_t kind = (*state >> 29) & 3U;
  if (kind == 0U) {
    value = value * 1000.0;
  } else if (kind == 1U) {
    value = value * 0.001;
  } else {
    value = value * 1.0;
  }
  return value;
}

/**
 * Fills a buffer with values of draw_value().
 *
 * @param double *values
 *   The buffer.
 * @param size_t count
 *   The number of values.
 * @param uint64_t *state
 *   The place in the sequence.
 */
static void fill_values(double *values, size_t count, uint64_t *state) {
  for (size_t i = 0; i < count; i++) {
    values[i] = draw_value(state);
  }
}

/**
 * Calculates the output of the rows with plain loops.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param struct rows_case *rows_case
 *   The buffers: the input, and the place of the expected output.
 * @param size_t rows
 *   The number of rows.
 */
static void expect_forward(const struct dense_layer *layer, struct rows_case *rows_case, size_t rows) {
  size_t inputs = (size_t)layer->in_features;
  size_t outputs = (size_t)layer->out_features;
  for (size_t t = 0; t < rows; t++) {
    for (size_t j = 0; j < outputs; j++) {
      double sum = layer->bias[j];
      for (size_t i = 0; i < inputs; i++) {
        sum = sum + (layer->weights[(j * inputs) + i] * rows_case->input[(t * inputs) + i]);
      }
      rows_case->output[1][(t * outputs) + j] = sum;
    }
  }
}

/**
 * Calculates the gradients of the rows with plain loops.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param struct rows_case *rows_case
 *   The buffers: the input, the output's gradient, and the places of the expected gradients.
 * @param size_t rows
 *   The number of rows.
 */
static void expect_backward(const struct dense_layer *layer, struct rows_case *rows_case, size_t rows) {
  size_t inputs = (size_t)layer->in_features;
  size_t outputs = (size_t)layer->out_features;
  for (size_t j = 0; j < outputs; j++) {
    double bias_sum = 0.0;
    for (size_t t = 0; t < rows; t++) {
      bias_sum = bias_sum + rows_case->d_output[(t * outputs) + j];
    }
    rows_case->d_bias[1][j] = bias_sum;
    for (size_t i = 0; i < inputs; i++) {
      double sum = 0.0;
      for (size_t t = 0; t < rows; t++) {
        sum = sum + (rows_case->d_output[(t * outputs) + j] * rows_case->input[(t * inputs) + i]);
      }
      rows_case->d_weight[1][(j * inputs) + i] = sum;
    }
  }
  for (size_t t = 0; t < rows; t++) {
    for (size_t i = 0; i < inputs; i++) {
      double sum = 0.0;
      for (size_t j = 0; j < outputs; j++) {
        sum = sum + (layer->weights[(j * inputs) + i] * rows_case->d_output[(t * outputs) + j]);
      }
      rows_case->d_input[1][(t * inputs) + i] = sum;
    }
  }
}

/**
 * Compares two results bit for bit, and prints the name of a result that is different.
 *
 * @param const char *name
 *   What the result is.
 * @param const double *values
 *   The library's values.
 * @param const double *expected
 *   The plain loops' values.
 * @param size_t count
 *   The number of values.
 *
 * @return int
 *   0 when they are the same, otherwise 1.
 */
static int compare_bits(const char *name, const double *values, const double *expected, size_t count) {
  if (memcmp(values, expected, count * sizeof(*values)) == 0) {
    return 0;
  }
  printf("  %s: other values than the plain loops give\n", name);
  return 1;
}

/**
 * Runs the forward and the backward pass of one shape, and compares every result with the
 * plain loops.
 *
 * @param int inputs
 *   The number of inputs.
 * @param int outputs
 *   The number of outputs.
 * @param int rows
 *   The number of rows.
 *
 * @return int
 *   0 when every result is the same, otherwise 1.
 */
static int check_shape(int inputs, int outputs, int rows) {
  static struct rows_case rows_case;
  struct dense_layer *layer = dense_layer_create(inputs, outputs);
  if (layer == NULL) {
    return 1;
  }
  size_t row_count = (size_t)rows;
  size_t input_count = row_count * (size_t)inputs;
  size_t output_count = row_count * (size_t)outputs;
  size_t weight_count = (size_t)inputs * (size_t)outputs;
  uint64_t state = ((uint64_t)inputs * 1000000U) + ((uint64_t)outputs * 1000U) + (uint64_t)rows;
  fill_values(layer->weights, weight_count, &state);
  fill_values(layer->bias, (size_t)outputs, &state);
  fill_values(rows_case.input, input_count, &state);
  fill_values(rows_case.d_output, output_count, &state);

  int status = dense_layer_forward_rows(layer, rows_case.input, rows_case.output[0], rows);
  status += dense_layer_backward_rows(layer, rows_case.input, rows_case.d_output, rows_case.d_input[0], rows_case.d_weight[0], rows_case.d_bias[0], rows);
  expect_forward(layer, &rows_case, row_count);
  expect_backward(layer, &rows_case, row_count);
  dense_layer_destroy(layer);

  int differences = compare_bits("the output", rows_case.output[0], rows_case.output[1], output_count);
  differences += compare_bits("the input's gradient", rows_case.d_input[0], rows_case.d_input[1], input_count);
  differences += compare_bits("the weights' gradient", rows_case.d_weight[0], rows_case.d_weight[1], weight_count);
  differences += compare_bits("the bias' gradient", rows_case.d_bias[0], rows_case.d_bias[1], (size_t)outputs);
  if ((status == 0) && (differences == 0)) {
    return 0;
  }
  printf("  This was a layer of %d inputs and %d outputs, for %d rows; the status is %d.\n", inputs, outputs, rows, status);
  return 1;
}

/**
 * Checks every shape: sizes around those of the blocks and the passes, and sizes that they
 * don't divide.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_shapes(void) {
  static const int input_sizes[] = {1, 2, 3, 4, 5, 16, 31, 32, 33, 64, MAX_INPUTS};
  static const int output_sizes[] = {1, 3, 8, 15, 16, 17, 32, MAX_OUTPUTS};
  int failed_shapes = 0;
  int shape_count = 0;
  for (size_t i = 0; i < (sizeof(input_sizes) / sizeof(input_sizes[0])); i++) {
    for (size_t j = 0; j < (sizeof(output_sizes) / sizeof(output_sizes[0])); j++) {
      for (int rows = 1; rows <= MAX_ROWS; rows++) {
        failed_shapes += check_shape(input_sizes[i], output_sizes[j], rows);
        shape_count++;
      }
    }
  }
  char name[NAME_SIZE];
  snprintf(name, sizeof(name), "%d shapes give the same bits as plain loops", shape_count);
  return unit_test_report("the functions for several rows", failed_shapes == 0, name);
}

/**
 * Calls dense_add_products() for rows and factors that stand apart, and compares the sums
 * with plain loops. Nothing beside the sums may change.
 *
 * @param size_t count
 *   The number of rows.
 * @param size_t width
 *   The number of sums.
 *
 * @return int
 *   0 when the sums are the same, otherwise 1.
 */
static int check_sums(size_t count, size_t width) {
  double factors[MAX_ROWS * 3];
  double rows[MAX_ROWS * (MAX_OUTPUTS + 2)];
  double sums[MAX_OUTPUTS + 1];
  double expected[MAX_OUTPUTS + 1];
  uint64_t state = (count * 1000U) + width;
  fill_values(factors, sizeof(factors) / sizeof(factors[0]), &state);
  fill_values(rows, sizeof(rows) / sizeof(rows[0]), &state);
  fill_values(sums, width, &state);
  for (size_t i = width; i <= MAX_OUTPUTS; i++) {
    sums[i] = UNTOUCHED;
  }
  memcpy(expected, sums, sizeof(expected));
  for (size_t r = 0; r < count; r++) {
    for (size_t i = 0; i < width; i++) {
      expected[i] = expected[i] + (factors[r * 3] * rows[(r * (MAX_OUTPUTS + 2)) + i]);
    }
  }
  const struct dense_products products = {.factors = factors, .factor_step = 3, .rows = rows, .row_step = MAX_OUTPUTS + 2, .count = count};
  int status = dense_add_products(&products, sums, width);
  int differences = compare_bits("the sums", sums, expected, MAX_OUTPUTS + 1);
  if ((status == 0) && (differences == 0)) {
    return 0;
  }
  printf("  These were %zu sums over %zu rows; the status is %d.\n", width, count, status);
  return 1;
}

/**
 * Checks dense_add_products() for each number of rows and sums, also none, and what it
 * refuses.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_add_products(void) {
  int failed_sizes = 0;
  for (size_t count = 0; count <= MAX_ROWS; count++) {
    for (size_t width = 0; width <= MAX_OUTPUTS; width++) {
      failed_sizes += check_sums(count, width);
    }
  }
  int failures = unit_test_report("dense_add_products()", failed_sizes == 0, "every number of rows and sums gives the same bits as plain loops");

  // A refused call leaves the sums as they are.
  const double factor = 2.0;
  const double row = 3.0;
  double sum = UNTOUCHED;
  const struct dense_products complete = {.factors = &factor, .factor_step = 1, .rows = &row, .row_step = 1, .count = 1};
  struct dense_products without_factors = complete;
  without_factors.factors = NULL;
  struct dense_products without_rows = complete;
  without_rows.rows = NULL;
  int refused_count = dense_add_products(NULL, &sum, 1);
  refused_count += dense_add_products(&complete, NULL, 1);
  refused_count += dense_add_products(&without_factors, &sum, 1);
  refused_count += dense_add_products(&without_rows, &sum, 1);
  return failures + unit_test_report("dense_add_products()", (refused_count == 4) && (sum == UNTOUCHED), "it refuses each NULL pointer");
}

/** {@inheritdoc} */
int run_rows_unit_tests(void) {
  printf("------------------- several sums at once -------------------\n");
  int failures = check_shapes();
  failures += check_add_products();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
