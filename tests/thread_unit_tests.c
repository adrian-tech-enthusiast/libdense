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
 * @file thread_unit_tests.c
 * @brief The test of two threads that go forward through one layer, and train one of their own.
 *
 * A forward pass only reads the layer, and keeps what it works on in memory of its own. A block
 * that all calls share would mix the numbers of two threads. A backward pass writes the gradient of
 * its layer, so each thread has a second layer for it.
 */

#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <test.h>
#include <test_threads.h>
#include "../include/dense.h"
#include "test_layers.h"
#include "thread_unit_tests.h"

/**
 * The shape of the layer: two blocks of inputs and two of outputs, so that a thread works with one
 * block of the weights while the other thread works with another one.
 */
#define INPUTS 40
#define OUTPUTS 20

/**
 * The rows of the first and of the second thread. Both transpose the weights, and one takes longer
 * than the other, so they don't stay at the same place of their passes.
 */
#define FIRST_ROWS 5
#define SECOND_ROWS 9
#define MOST_ROWS SECOND_ROWS

/**
 * How often each thread does both passes. One pass takes a few microseconds, so that the two meet
 * many times, and not once by luck.
 */
#define ROUND_COUNT 2000

/**
 * What both passes give for the rows of a thread.
 */
struct thread_results {

  /**
   * The output.
   *
   * @var double output[MOST_ROWS * OUTPUTS].
   */
  double output[MOST_ROWS * OUTPUTS];

  /**
   * The gradient of the input.
   *
   * @var double d_input[MOST_ROWS * INPUTS].
   */
  double d_input[MOST_ROWS * INPUTS];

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
 * The work of one thread.
 */
struct thread_work {

  /**
   * The layer that both threads read.
   *
   * @var const struct dense_layer *layer.
   */
  const struct dense_layer *layer;

  /**
   * The layer of this thread alone, which gets the gradient.
   *
   * @var struct dense_layer *own_layer.
   */
  struct dense_layer *own_layer;

  /**
   * The number of rows.
   *
   * @var size_t row_count.
   */
  size_t row_count;

  /**
   * The input of the rows.
   *
   * @var double input[MOST_ROWS * INPUTS].
   */
  double input[MOST_ROWS * INPUTS];

  /**
   * The gradient of the output.
   *
   * @var double d_output[MOST_ROWS * OUTPUTS].
   */
  double d_output[MOST_ROWS * OUTPUTS];

  /**
   * What the passes gave while no other thread was there.
   *
   * @var struct thread_results expected.
   */
  struct thread_results expected;

  /**
   * What they give in the thread.
   *
   * @var struct thread_results results.
   */
  struct thread_results results;
};

/**
 * Do both passes.
 *
 * @param const struct thread_work *work
 *   The layers and the rows.
 * @param struct thread_results *results
 *   The place for the results.
 *
 * @return bool
 *   true when both passes are taken; otherwise false.
 */
static bool run_passes(const struct thread_work *work, struct thread_results *results) {
  const struct dense_forward_pass forward = {.input = work->input, .output = results->output, .row_count = work->row_count};
  const struct dense_backward_pass backward = {.input = work->input, .d_output = work->d_output, .d_input = results->d_input, .row_count = work->row_count};
  enum dense_status forward_status = dense_layer_forward(work->layer, &forward);
  enum dense_status backward_status = dense_layer_backward(work->own_layer, &backward);
  struct layer_arrays arrays = find_arrays(work->own_layer);
  if (forward_status != DENSE_OK || backward_status != DENSE_OK || arrays.d_weight == NULL) {
    return false;
  }
  memcpy(results->d_weight, arrays.d_weight, sizeof(results->d_weight));
  memcpy(results->d_bias, arrays.d_bias, sizeof(results->d_bias));
  return true;
}

/**
 * Tell whether both passes gave the same numbers as before, bit for bit.
 *
 * @param const struct thread_results *results
 *   What the passes gave.
 * @param const struct thread_results *expected
 *   What they gave before.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return bool
 *   true when all four arrays are the same; otherwise false.
 */
static bool has_same_results(const struct thread_results *results, const struct thread_results *expected, size_t row_count) {
  if (!unit_test_are_same_numbers(results->output, expected->output, row_count * OUTPUTS)) {
    return false;
  }
  if (!unit_test_are_same_numbers(results->d_input, expected->d_input, row_count * INPUTS)) {
    return false;
  }
  if (!unit_test_are_same_numbers(results->d_weight, expected->d_weight, OUTPUTS * INPUTS)) {
    return false;
  }
  return unit_test_are_same_numbers(results->d_bias, expected->d_bias, OUTPUTS);
}

/**
 * Do both passes again and again, and compare each result with the expected one.
 *
 * @param void *argument
 *   The struct thread_work of this thread.
 *
 * @return size_t
 *   0 when every result was right; otherwise 1.
 */
static size_t repeat_passes(void *argument) {
  struct thread_work *work = argument;
  const struct thread_results *expected = &work->expected;
  const struct thread_results *results = &work->results;
  for (size_t i = 0; i < ROUND_COUNT; i++) {
    bool are_taken = run_passes(work, &work->results);
    if (!are_taken || !has_same_results(results, expected, work->row_count)) {
      return 1;
    }
  }
  return 0;
}

/**
 * Create a layer in which each weight has a value of its own, so that a block of other weights
 * gives other sums.
 *
 * @return struct dense_layer*
 *   The layer, or NULL.
 */
static struct dense_layer* create_layer(void) {
  double weights[OUTPUTS * INPUTS];
  for (size_t i = 0; i < OUTPUTS * INPUTS; i++) {
    weights[i] = 0.1 + (0.01 * (double)i);
  }
  static const double bias[OUTPUTS] = {0.0};
  return create_test_layer(INPUTS, OUTPUTS, weights, bias);
}

/**
 * Prepare the work of a thread: its layer, its rows, and what the passes give for them while no
 * other thread is there. The other tests compare these results with plain loops.
 *
 * @param struct thread_work *work
 *   The work, with the number of its rows.
 * @param const struct dense_layer *layer
 *   The layer that both threads read.
 * @param double scale
 *   A factor for all numbers, which is another one for each thread.
 *
 * @return bool
 *   true when both passes are taken; otherwise false.
 */
static bool prepare_work(struct thread_work *work, const struct dense_layer *layer, double scale) {
  work->layer = layer;
  work->own_layer = create_layer();
  for (size_t i = 0; i < MOST_ROWS * INPUTS; i++) {
    work->input[i] = scale * (0.3 + (0.7 * (double)i));
  }
  for (size_t i = 0; i < MOST_ROWS * OUTPUTS; i++) {
    work->d_output[i] = scale * (0.9 - (0.1 * (double)i));
  }
  return run_passes(work, &work->expected);
}

/** {@inheritdoc} */
size_t run_thread_unit_tests(void) {
  static struct thread_work first = {.row_count = FIRST_ROWS};
  static struct thread_work second = {.row_count = SECOND_ROWS};
  struct dense_layer *layer = create_layer();
  bool is_first_ready = prepare_work(&first, layer, 1.0);
  bool is_second_ready = prepare_work(&second, layer, -3.0);
  size_t failure_count = unit_test_report("two threads with one layer", "both have rows that the layer takes", is_first_ready && is_second_ready);
  void *const arguments[] = {&first, &second};
  size_t failed_count = unit_test_run_threads(repeat_passes, arguments, 2);
  failure_count += unit_test_report("two threads with one layer", "each gets the bits that it gets alone", failed_count == 0);
  dense_layer_destroy(&layer);
  dense_layer_destroy(&first.own_layer);
  dense_layer_destroy(&second.own_layer);
  return failure_count;
}
