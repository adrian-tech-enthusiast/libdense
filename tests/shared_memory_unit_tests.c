/**
 * @file shared_memory_unit_tests.c
 * @brief The tests of calls whose arrays share memory.
 *
 * An array that a call writes may not share a value with another one: a result would be
 * written over a number that is still needed. The weights and the bias of the layer are such
 * arrays too, so each test makes a layer whose values stand where the check wants them.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "shared_memory_unit_tests.h"

/**
 * The shape of the layer, and the number of rows. No two of them, of their products and of
 * their sums are the same, so that no size is right by accident.
 */
#define INPUTS 3
#define OUTPUTS 5
#define ROWS 4

/**
 * The arrays of the forward pass for one row.
 */
static const struct unit_test_shared_array forward_arrays[] = {
  {.name = "the input", .count = INPUTS},
  {.name = "the weights", .count = OUTPUTS * INPUTS},
  {.name = "the bias", .count = OUTPUTS},
  {.name = "the output", .count = OUTPUTS, .is_written = 1},
};

/**
 * The arrays of the forward pass for several rows.
 */
static const struct unit_test_shared_array forward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * INPUTS},
  {.name = "the weights", .count = OUTPUTS * INPUTS},
  {.name = "the bias", .count = OUTPUTS},
  {.name = "the output", .count = ROWS * OUTPUTS, .is_written = 1},
};

/**
 * The arrays of the backward pass for one row.
 */
static const struct unit_test_shared_array backward_arrays[] = {
  {.name = "the input", .count = INPUTS},
  {.name = "d_output", .count = OUTPUTS},
  {.name = "the weights", .count = OUTPUTS * INPUTS},
  {.name = "the bias", .count = OUTPUTS},
  {.name = "d_input", .count = INPUTS, .is_written = 1},
  {.name = "d_weight", .count = OUTPUTS * INPUTS, .is_written = 1},
  {.name = "d_bias", .count = OUTPUTS, .is_written = 1},
};

/**
 * The arrays of the backward pass for several rows.
 */
static const struct unit_test_shared_array backward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * INPUTS},
  {.name = "d_output", .count = ROWS * OUTPUTS},
  {.name = "the weights", .count = OUTPUTS * INPUTS},
  {.name = "the bias", .count = OUTPUTS},
  {.name = "d_input", .count = ROWS * INPUTS, .is_written = 1},
  {.name = "d_weight", .count = OUTPUTS * INPUTS, .is_written = 1},
  {.name = "d_bias", .count = OUTPUTS, .is_written = 1},
};

/**
 * The arrays of dense_add_products(), as run_add_products() calls it: 3 rows with 5 values from
 * one to the next, with 3 from one factor to the next, and 4 sums. The last row and the last
 * factor end where their last value stands, and not a whole step behind their start.
 */
static const struct unit_test_shared_array products_arrays[] = {
  {.name = "the factors", .count = 7},
  {.name = "the rows", .count = 14},
  {.name = "the sums", .count = 4, .is_written = 1},
};

/**
 * Run the forward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the weights, the bias and the output.
 * @param void *context
 *   The number of rows, an int.
 *
 * @return int
 *   What the function returned.
 */
static int run_forward(void *const *arrays, void *context) {
  const int *rows = context;
  const struct dense_layer layer = {.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = ROWS, .weights = arrays[1], .bias = arrays[2]};
  return (*rows == 1) ? dense_layer_forward(&layer, arrays[0], arrays[3]) : dense_layer_forward_rows(&layer, arrays[0], arrays[3], *rows);
}

/**
 * Run the backward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the gradient of the output, the weights, the bias, and the three
 *   gradients.
 * @param void *context
 *   The number of rows, an int.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(void *const *arrays, void *context) {
  const int *rows = context;
  const struct dense_layer layer = {.in_features = INPUTS, .out_features = OUTPUTS, .most_rows = ROWS, .weights = arrays[2], .bias = arrays[3]};
  const struct dense_backward_pass pass = {.input = arrays[0], .d_output = arrays[1], .d_input = arrays[4], .d_weight = arrays[5], .d_bias = arrays[6]};
  return (*rows == 1) ? dense_layer_backward(&layer, &pass) : dense_layer_backward_rows(&layer, &pass, *rows);
}

/**
 * Add products to a row of sums.
 *
 * @param void *const *arrays
 *   The places of the factors, the rows and the sums.
 * @param void *context
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_add_products(void *const *arrays, void *context) {
  (void)context;
  const struct dense_products products = {.factors = arrays[0], .factor_step = 3, .rows = arrays[1], .row_step = 5, .count = 3};
  return dense_add_products(&products, arrays[2], 4);
}

/**
 * Check that dense_add_products() refuses sums between two rows or between two factors: it asks
 * for all the memory from the first value to the last one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_gaps(void) {
  double factors[11];
  double rows[14];
  for (int i = 0; i < 11; i++) {
    factors[i] = 2.0;
  }
  for (int i = 0; i < 14; i++) {
    rows[i] = 3.0;
  }
  const struct dense_products products = {.factors = factors, .factor_step = 10, .rows = rows, .row_step = 10, .count = 2};
  int status = dense_add_products(&products, &rows[4], 4);
  int failure_count = unit_test_report("dense_add_products()", status == 1 && rows[4] == 3.0, "refuses sums that stand between two rows");
  status = dense_add_products(&products, &factors[1], 4);
  return failure_count + unit_test_report("dense_add_products()", status == 1 && factors[1] == 2.0, "refuses sums that stand between two factors");
}

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  int one_row = 1;
  int several_rows = ROWS;
  const struct unit_test_shared_call calls[] = {
    {.name = "dense_layer_forward()", .run = run_forward, .context = &one_row, .arrays = forward_arrays, .array_count = 4},
    {.name = "dense_layer_forward_rows()", .run = run_forward, .context = &several_rows, .arrays = forward_rows_arrays, .array_count = 4},
    {.name = "dense_layer_backward()", .run = run_backward, .context = &one_row, .arrays = backward_arrays, .array_count = 7},
    {.name = "dense_layer_backward_rows()", .run = run_backward, .context = &several_rows, .arrays = backward_rows_arrays, .array_count = 7},
    {.name = "dense_add_products()", .run = run_add_products, .arrays = products_arrays, .array_count = 3},
  };
  int failure_count = check_gaps();
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    failure_count += unit_test_shared_memory(&calls[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
