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
 * @brief The test of several threads with one layer.
 *
 * A pass only reads the layer, and keeps what it works on in memory of its own. A block that all
 * calls share would mix the numbers of two threads.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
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
   * The layer that both threads use.
   *
   * @var const struct dense_layer *layer.
   */
  const struct dense_layer *layer;

  /**
   * The number of rows.
   *
   * @var int rows.
   */
  int rows;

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
 *   The layer and the rows.
 * @param struct thread_results *results
 *   The place for the results.
 *
 * @return int
 *   0 on success; another number when a pass is refused.
 */
static int run_passes(const struct thread_work *work, struct thread_results *results) {
  const struct dense_backward_pass pass = {.input = work->input, .d_output = work->d_output, .d_input = results->d_input, .d_weight = results->d_weight, .d_bias = results->d_bias};
  int status = dense_layer_forward_rows(work->layer, work->input, results->output, work->rows);
  return status + dense_layer_backward_rows(work->layer, &pass, work->rows);
}

/**
 * Do both passes again and again, and compare each result with the expected one.
 *
 * @param void *argument
 *   The struct thread_work of this thread.
 *
 * @return int
 *   0 when every result was right; otherwise 1.
 */
static int repeat_passes(void *argument) {
  struct thread_work *work = argument;
  const struct thread_results *expected = &work->expected;
  const struct thread_results *results = &work->results;
  size_t rows = (size_t)work->rows;
  for (int i = 0; i < ROUND_COUNT; i++) {
    int status = run_passes(work, &work->results);
    int same_count = unit_test_are_same_numbers(results->output, expected->output, rows * OUTPUTS);
    same_count += unit_test_are_same_numbers(results->d_input, expected->d_input, rows * INPUTS);
    same_count += unit_test_are_same_numbers(results->d_weight, expected->d_weight, OUTPUTS * INPUTS);
    same_count += unit_test_are_same_numbers(results->d_bias, expected->d_bias, OUTPUTS);
    if (status != 0 || same_count != 4) {
      return 1;
    }
  }
  return 0;
}

/**
 * Prepare the work of a thread: its rows, and what the passes give for them while no other thread
 * is there. The other tests compare these results with plain loops.
 *
 * @param struct thread_work *work
 *   The work.
 * @param const struct dense_layer *layer
 *   The layer.
 * @param int rows
 *   The number of rows.
 * @param double scale
 *   A factor for all numbers, which is another one for each thread.
 *
 * @return int
 *   0 on success; another number when a pass is refused.
 */
static int prepare_work(struct thread_work *work, const struct dense_layer *layer, int rows, double scale) {
  work->layer = layer;
  work->rows = rows;
  for (int i = 0; i < MOST_ROWS * INPUTS; i++) {
    work->input[i] = scale * (0.3 + (0.7 * i));
  }
  for (int i = 0; i < MOST_ROWS * OUTPUTS; i++) {
    work->d_output[i] = scale * (0.9 - (0.1 * i));
  }
  return run_passes(work, &work->expected);
}

/** {@inheritdoc} */
int run_thread_unit_tests(void) {
  static struct thread_work first;
  static struct thread_work second;
  struct dense_layer *layer = create_zero_layer(INPUTS, OUTPUTS);
  if (layer == NULL) {
    return EXIT_FAILURE;
  }

  // Each weight has a value of its own, so a block of other weights gives other sums.
  double *weights = dense_layer_weights(layer);
  for (int i = 0; i < OUTPUTS * INPUTS; i++) {
    weights[i] = 0.1 + (0.01 * i);
  }
  int status = prepare_work(&first, layer, FIRST_ROWS, 1.0);
  status += prepare_work(&second, layer, SECOND_ROWS, -3.0);
  int failure_count = unit_test_report("two threads with one layer", status == 0, "both have rows that the layer takes");
  void *const arguments[] = {&first, &second};
  size_t failed_count = unit_test_run_threads(repeat_passes, arguments, 2);
  failure_count += unit_test_report("two threads with one layer", failed_count == 0, "each gets the bits that it gets alone");
  dense_layer_destroy(layer);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
