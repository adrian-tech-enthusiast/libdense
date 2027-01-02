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
 * @file allocation_unit_tests.c
 * @brief The tests in which memory is missing.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <test.h>
#include <test_numbers.h>
#include "../include/dense.h"
#include "allocation_unit_tests.h"

/**
 * How often a new layer asks for memory: for itself, and for its four arrays.
 */
#define REQUEST_COUNT 5

/**
 * Create a layer, and look at its weights and its bias.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result create_layer(void *context) {
  (void)context;
  const struct dense_shape shape = {.in_features = 2, .out_features = 1};
  struct dense_layer *layer = NULL;
  enum dense_status status = dense_layer_create(&shape, &layer);
  if (status == DENSE_NO_MEMORY && layer == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  bool has_arrays = (status == DENSE_OK && weights != NULL && bias != NULL);
  static const double zeros[2] = {0.0, 0.0};
  bool are_weights_zero = (has_arrays && unit_test_are_same_numbers(weights, zeros, 2));
  bool is_bias_zero = (has_arrays && unit_test_are_same_numbers(bias, zeros, 1));
  dense_layer_destroy(&layer);
  return (are_weights_zero && is_bias_zero) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Create a layer with its first weights, which need no memory of their own.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result create_drawn_layer(void *context) {
  (void)context;
  const struct dense_shape shape = {.in_features = 2, .out_features = 1};
  static const double draw = 0.75;
  struct unit_test_planned_numbers planned = {.numbers = &draw, .count = 1, .given_count = 0};
  struct dense_layer *layer = NULL;
  enum dense_status status = dense_layer_create_drawn(&shape, unit_test_next_number, &planned, &layer);
  if (status == DENSE_NO_MEMORY && layer == NULL && planned.given_count == 0) {
    return ALLOCATOR_JOB_FAILED;
  }
  dense_layer_destroy(&layer);
  return (status == DENSE_OK && planned.given_count == 2) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Create a layer, draw its weights, run both passes and set it back, which need no memory: 0.75
 * becomes a weight of 0.25 * sqrt(2), so the output is 3 times as much.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_passes(void *context) {
  (void)context;
  const struct dense_shape shape = {.in_features = 2, .out_features = 1};
  struct dense_layer *layer = NULL;
  enum dense_status status = dense_layer_create(&shape, &layer);
  if (status == DENSE_NO_MEMORY) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double draw = 0.75;
  static const double input[] = {1.0, 2.0};
  static const double d_output[] = {1.0};
  struct unit_test_planned_numbers planned = {.numbers = &draw, .count = 1, .given_count = 0};
  double output[1] = {0.0};
  double d_input[2];
  const struct dense_forward_pass forward = {.input = input, .output = output, .row_count = 1};
  const struct dense_backward_pass backward = {.input = input, .d_output = d_output, .d_input = d_input, .row_count = 1};
  enum dense_status init_status = dense_layer_init(layer, unit_test_next_number, &planned);
  enum dense_status forward_status = dense_layer_forward(layer, &forward);
  enum dense_status backward_status = dense_layer_backward(layer, &backward);
  enum dense_status reset_status = dense_layer_reset(layer);
  dense_layer_destroy(&layer);
  bool are_taken = (init_status == DENSE_OK && forward_status == DENSE_OK && backward_status == DENSE_OK);
  bool is_right = (output[0] > 1.06 && output[0] < 1.07);
  return (are_taken && is_right && reset_status == DENSE_OK) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request of a job fail in turn: once alone, and once with all requests after it.
 *
 * @param const char *subject
 *   What the job is.
 * @param allocator_job_function job
 *   The job.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_job(const char *subject, allocator_job_function job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = job, .request_count = REQUEST_COUNT};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &counted_job);
  return unit_test_report(subject, result.text, result.is_right);
}

/**
 * Create the largest layers that can exist. Nobody has the memory for one, so the first request
 * fails here: the layer is not too large, and there is no memory.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_largest_layers(void) {
  size_t most_values = (size_t)PTRDIFF_MAX / sizeof(double);
  const struct dense_shape shapes[] = {
    {.in_features = most_values, .out_features = 1},
    {.in_features = 1, .out_features = most_values},
    {.in_features = most_values / 5, .out_features = 5},
  };
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t right_count = 0;
  for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
    struct dense_layer *layer = NULL;
    allocator_counter_fail_once(counter, 1);
    enum dense_status status = dense_layer_create(&shapes[i], &layer);
    allocator_counter_fail_none(counter);
    right_count += (status == DENSE_NO_MEMORY && layer == NULL) ? 1 : 0;
    dense_layer_destroy(&layer);
  }
  return unit_test_size("dense_layer_create(): the largest layers that aren't too large", right_count, sizeof(shapes) / sizeof(shapes[0]));
}

/** {@inheritdoc} */
size_t run_allocation_unit_tests(void) {
  size_t failure_count = check_job("dense_layer_create()", create_layer);
  failure_count += check_job("dense_layer_create_drawn()", create_drawn_layer);
  failure_count += check_job("dense_layer_create() and all passes", run_passes);
  failure_count += check_largest_layers();
  return failure_count;
}
