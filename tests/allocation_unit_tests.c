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

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/dense.h"
#include "allocation_unit_tests.h"

/**
 * How often a new layer asks for memory: for itself, for its weights and for its bias.
 */
#define REQUEST_COUNT 3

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
  struct dense_layer *layer = dense_layer_create(2, 1);
  if (layer == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  if (weights == NULL || bias == NULL) {
    dense_layer_destroy(layer);
    return ALLOCATOR_JOB_WRONG;
  }
  int is_zero = weights[0] == 0.0 && weights[1] == 0.0 && bias[0] == 0.0;
  dense_layer_destroy(layer);
  return (is_zero != 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Create a layer, draw its weights and run all passes, which need no memory: 0.75 becomes a
 * weight of 0.25 * sqrt(2), so the output is 3 times as much.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_passes(void *context) {
  (void)context;
  struct dense_layer *layer = dense_layer_create(2, 1);
  if (layer == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double draw = 0.75;
  static const double input[] = {1.0, 2.0};
  static const double d_output[] = {1.0};
  struct unit_test_planned_numbers planned = {.numbers = &draw, .count = 1, .given_count = 0};
  double output[1];
  double d_input[2];
  double d_weight[2];
  double d_bias[1];
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  int status = dense_layer_init(layer, unit_test_next_number, &planned);
  status += dense_layer_forward(layer, input, output);
  status += dense_layer_forward_rows(layer, input, output, 1);
  status += dense_layer_backward(layer, &pass);
  status += dense_layer_backward_rows(layer, &pass, 1);
  dense_layer_destroy(layer);
  return (status == 0 && output[0] > 1.06 && output[0] < 1.07) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request of a job fail in turn: once alone, and once with all requests after it.
 *
 * @param const char *subject
 *   What the job is.
 * @param allocator_job_function job
 *   The job.
 *
 * @return int
 *   How many checks failed.
 */
static int check_job(const char *subject, allocator_job_function job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = job, .request_count = REQUEST_COUNT};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  return unit_test_report(subject, is_right, text);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  int failure_count = check_job("dense_layer_create()", create_layer);
  failure_count += check_job("dense_layer_create() and all passes", run_passes);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
