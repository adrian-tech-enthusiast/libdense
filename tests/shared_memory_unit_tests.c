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
 * @file shared_memory_unit_tests.c
 * @brief The tests of calls whose arrays share memory.
 *
 * An array that a call writes may not share a value with another one: a result would be
 * written over a number that is still needed. The weights and the bias of the layer are such
 * arrays too, so each test makes a layer by hand, whose values stand where the check wants them.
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
  {.name = "the gradient of the weights", .count = OUTPUTS * INPUTS},
  {.name = "the gradient of the bias", .count = OUTPUTS},
  {.name = "the output", .count = OUTPUTS, .is_written = 1},
};

/**
 * The arrays of the forward pass for several rows.
 */
static const struct unit_test_shared_array forward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * INPUTS},
  {.name = "the weights", .count = OUTPUTS * INPUTS},
  {.name = "the bias", .count = OUTPUTS},
  {.name = "the gradient of the weights", .count = OUTPUTS * INPUTS},
  {.name = "the gradient of the bias", .count = OUTPUTS},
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
  {.name = "the gradient of the weights", .count = OUTPUTS * INPUTS, .is_written = 1},
  {.name = "the gradient of the bias", .count = OUTPUTS, .is_written = 1},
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
  {.name = "the gradient of the weights", .count = OUTPUTS * INPUTS, .is_written = 1},
  {.name = "the gradient of the bias", .count = OUTPUTS, .is_written = 1},
};

/**
 * Make a layer by hand, whose arrays stand where a check wants them.
 *
 * @param void *const *values
 *   The places of the weights and of the bias.
 * @param void *const *gradient
 *   The places of their gradients.
 *
 * @return struct dense_layer
 *   The layer.
 */
static struct dense_layer make_layer(void *const *values, void *const *gradient) {
  return (struct dense_layer){
    .shape = {.in_features = INPUTS, .out_features = OUTPUTS},
    .weight_count = OUTPUTS * INPUTS,
    .most_rows = ROWS,
    .weights = values[0],
    .bias = values[1],
    .weight_gradient = gradient[0],
    .bias_gradient = gradient[1],
  };
}

/**
 * Run the forward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the weights, the bias, their gradients and the output.
 * @param void *context
 *   The number of rows, a size_t.
 *
 * @return int
 *   0 when it was taken; otherwise 1.
 */
static int run_forward(void *const *arrays, void *context) {
  const size_t *row_count = context;
  const struct dense_layer layer = make_layer(&arrays[1], &arrays[3]);
  const struct dense_forward_pass pass = {.input = arrays[0], .output = arrays[5], .row_count = *row_count};
  enum dense_status status = dense_layer_forward(&layer, &pass);
  return (status == DENSE_OK) ? 0 : 1;
}

/**
 * Run the backward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the gradient of the output, the weights, the bias, and the three
 *   gradients.
 * @param void *context
 *   The number of rows, a size_t.
 *
 * @return int
 *   0 when it was taken; otherwise 1.
 */
static int run_backward(void *const *arrays, void *context) {
  const size_t *row_count = context;
  struct dense_layer layer = make_layer(&arrays[2], &arrays[5]);
  const struct dense_backward_pass pass = {.input = arrays[0], .d_output = arrays[1], .d_input = arrays[4], .row_count = *row_count};
  enum dense_status status = dense_layer_backward(&layer, &pass);
  return (status == DENSE_OK) ? 0 : 1;
}

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  size_t one_row = 1;
  size_t several_rows = ROWS;
  const struct unit_test_shared_call calls[] = {
    {.name = "dense_layer_forward() with one row", .run = run_forward, .context = &one_row, .arrays = forward_arrays, .array_count = 6},
    {.name = "dense_layer_forward() with several rows", .run = run_forward, .context = &several_rows, .arrays = forward_rows_arrays, .array_count = 6},
    {.name = "dense_layer_backward() with one row", .run = run_backward, .context = &one_row, .arrays = backward_arrays, .array_count = 7},
    {.name = "dense_layer_backward() with several rows", .run = run_backward, .context = &several_rows, .arrays = backward_rows_arrays, .array_count = 7},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    failure_count += unit_test_shared_memory(&calls[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
