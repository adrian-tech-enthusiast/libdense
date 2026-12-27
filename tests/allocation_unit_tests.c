#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "allocation_unit_tests.h"

/**
 * Room for the name of a check: its text, and two numbers of up to 20 digits.
 */
#define NAME_SIZE 128

/**
 * How a job can end.
 */
enum job_result {
  JOB_DONE,
  JOB_REFUSED,
  JOB_WRONG
};

/**
 * One job that allocates.
 */
struct allocating_job {
  /**
   * What the job is, for the pass or fail line.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Does the job, and frees everything. JOB_REFUSED says that memory was missing
   * and that the library reported it as its header says.
   *
   * @var enum job_result (*run)(void).
   */
  enum job_result (*run)(void);

  /**
   * How often the job asks for memory.
   *
   * @var size_t call_count.
   */
  size_t call_count;
};

/**
 * A generator that always draws the same number.
 *
 * @param void *state
 *   The number, a double.
 *
 * @return double
 *   The number.
 */
static double draw_constant(void *state) {
  const double *number = state;
  return *number;
}

/**
 * Creates a layer, and looks at the start of its weights and its bias.
 *
 * @return enum job_result
 *   How the job ended.
 */
static enum job_result create_layer(void) {
  struct dense_layer *layer = dense_layer_create(2, 1);
  if (layer == NULL) {
    return JOB_REFUSED;
  }
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  const double sum = weights[0] + weights[1] + bias[0];
  dense_layer_destroy(layer);
  return (sum == 0.0) ? JOB_DONE : JOB_WRONG;
}

/**
 * Creates a layer, draws its weights, and makes the passes, which need no memory.
 *
 * @return enum job_result
 *   How the job ended.
 */
static enum job_result make_passes(void) {
  struct dense_layer *layer = dense_layer_create(2, 1);
  if (layer == NULL) {
    return JOB_REFUSED;
  }
  const double input[] = {1.0, 2.0};
  const double d_output[] = {1.0};
  double output[] = {0.0};
  double d_input[] = {0.0, 0.0};
  double d_weight[] = {0.0, 0.0};
  double d_bias[] = {0.0};
  double draw = 0.75;
  int status = dense_layer_init(layer, draw_constant, &draw);
  status += dense_layer_forward(layer, input, output);
  status += dense_layer_forward_rows(layer, input, output, 1);
  const struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  status += dense_layer_backward(layer, &pass);
  status += dense_layer_backward_rows(layer, &pass, 1);
  dense_layer_destroy(layer);
  return (status == 0) ? JOB_DONE : JOB_WRONG;
}

/**
 * Does one job with enough memory, and then with each of its allocations failing:
 * first only that one, and then all from that one on.
 *
 * @param const struct allocating_job *job
 *   The job.
 * @param struct allocator_counter *counter
 *   The counter behind the allocator. It has no block now.
 *
 * @return int
 *   The number of failures: 0 or 1.
 */
static int check_job(const struct allocating_job *job, struct allocator_counter *counter) {
  const size_t earlier_call_count = allocator_counter_calls(counter);
  const enum job_result result = job->run();
  const size_t call_count = allocator_counter_calls(counter) - earlier_call_count;
  int is_right = (result == JOB_DONE && call_count == job->call_count);
  for (size_t i = 1; i <= call_count; i++) {
    allocator_counter_fail_once(counter, i);
    const enum job_result result_of_one = job->run();
    allocator_counter_fail_from(counter, i);
    const enum job_result result_of_all = job->run();
    allocator_counter_fail_none(counter);
    const size_t block_count = allocator_counter_blocks(counter);
    if (result_of_one != JOB_REFUSED || result_of_all != JOB_REFUSED || block_count != 0) {
      printf("  Allocation %zu fails: results %d and %d, and %zu blocks are left.\n", i, (int)result_of_one, (int)result_of_all, block_count);
      is_right = 0;
    }
  }
  char name[NAME_SIZE];
  snprintf(name, sizeof(name), "it asks for memory %zu times (%zu), and reports each failure", job->call_count, call_count);
  return unit_test_report(job->name, is_right, name);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(struct allocator_counter *counter) {
  const struct allocating_job jobs[] = {
    {"dense_layer_create()", create_layer, 3},
    {"dense_layer_create() and all passes", make_passes, 3}
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(jobs) / sizeof(jobs[0]); i++) {
    failure_count += check_job(&jobs[i], counter);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
