#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <allocator_counter.h>
#include "../include/dense.h"

/**
 * Prints whether the library refused a call.
 *
 * The line goes to the standard error, where the messages of a library go too. On
 * the standard output it could be written over one of them, because each stream
 * has its own place in the file.
 *
 * @param const char *name
 *   What the call is.
 * @param int is_refused
 *   1 when it was refused, otherwise 0.
 */
static void print_refusal(const char *name, int is_refused) {
  fprintf(stderr, "%s: %s\n", name, (is_refused == 1) ? "refused" : "accepted");
}

/**
 * Prints whether the library refused to create a layer, and frees one that it
 * created.
 *
 * @param const char *name
 *   What the call is.
 * @param struct dense_layer *layer
 *   What the call gave.
 */
static void print_creation(const char *name, struct dense_layer *layer) {
  print_refusal(name, layer == NULL);
  dense_layer_destroy(layer);
}

/**
 * Asks for a layer with each argument that is refused, and then without memory.
 *
 * @param struct allocator_counter *counter
 *   The counter behind the allocator.
 */
static void refuse_creation(struct allocator_counter *counter) {
  struct dense_layer *layer = dense_layer_create(0, 1);
  print_creation("dense_layer_create() for no inputs", layer);
  layer = dense_layer_create(2, 0);
  print_creation("dense_layer_create() for no outputs", layer);
  layer = dense_layer_create(INT_MAX, INT_MAX);
  print_creation("dense_layer_create() for more weights than there can be", layer);

  // The first allocation fails with all that follow, and then only the last one.
  allocator_counter_fail_from(counter, 1);
  layer = dense_layer_create(2, 1);
  allocator_counter_fail_none(counter);
  print_creation("dense_layer_create() without any memory", layer);
  allocator_counter_fail_once(counter, 3);
  layer = dense_layer_create(2, 1);
  allocator_counter_fail_none(counter);
  print_creation("dense_layer_create() without memory for the last block", layer);
}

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
 * Calls both forward functions with each argument that is refused.
 *
 * @param const struct dense_layer *layer
 *   A layer of two inputs and one output.
 */
static void refuse_forward(const struct dense_layer *layer) {
  const double input[] = {1.0, 2.0};
  double output[] = {0.0};
  int status = dense_layer_forward(NULL, input, output);
  print_refusal("dense_layer_forward() without a layer", status);
  status = dense_layer_forward(layer, NULL, output);
  print_refusal("dense_layer_forward() without an input", status);
  status = dense_layer_forward(layer, input, NULL);
  print_refusal("dense_layer_forward() without an output", status);
  status = dense_layer_forward_rows(NULL, input, output, 1);
  print_refusal("dense_layer_forward_rows() without a layer", status);
  status = dense_layer_forward_rows(layer, NULL, output, 1);
  print_refusal("dense_layer_forward_rows() without an input", status);
  status = dense_layer_forward_rows(layer, input, NULL, 1);
  print_refusal("dense_layer_forward_rows() without an output", status);
  status = dense_layer_forward_rows(layer, input, output, 0);
  print_refusal("dense_layer_forward_rows() for no rows", status);
}

/**
 * Calls dense_layer_backward() without each of its arguments.
 *
 * @param const struct dense_layer *layer
 *   A layer of two inputs and one output.
 */
static void refuse_backward(const struct dense_layer *layer) {
  const double input[] = {1.0, 2.0};
  const double d_output[] = {1.0};
  double d_input[] = {0.0, 0.0};
  double d_weight[] = {0.0, 0.0};
  double d_bias[] = {0.0};
  const struct dense_backward_pass complete = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  int status = dense_layer_backward(NULL, &complete);
  print_refusal("dense_layer_backward() without a layer", status);
  struct dense_backward_pass without_input = complete;
  without_input.input = NULL;
  status = dense_layer_backward(layer, &without_input);
  print_refusal("dense_layer_backward() without an input", status);
  struct dense_backward_pass without_d_output = complete;
  without_d_output.d_output = NULL;
  status = dense_layer_backward(layer, &without_d_output);
  print_refusal("dense_layer_backward() without the output's gradient", status);
  struct dense_backward_pass without_d_weight = complete;
  without_d_weight.d_weight = NULL;
  status = dense_layer_backward(layer, &without_d_weight);
  print_refusal("dense_layer_backward() without a place for the weights' gradient", status);
  struct dense_backward_pass without_d_bias = complete;
  without_d_bias.d_bias = NULL;
  status = dense_layer_backward(layer, &without_d_bias);
  print_refusal("dense_layer_backward() without a place for the bias' gradient", status);
  status = dense_layer_backward(layer, NULL);
  print_refusal("dense_layer_backward() without the arrays", status);
}

/**
 * Calls dense_layer_backward_rows() with each argument that is refused.
 *
 * @param const struct dense_layer *layer
 *   A layer of two inputs and one output.
 */
static void refuse_backward_rows(const struct dense_layer *layer) {
  const double input[] = {1.0, 2.0};
  const double d_output[] = {1.0};
  double d_input[] = {0.0, 0.0};
  double d_weight[] = {0.0, 0.0};
  double d_bias[] = {0.0};
  const struct dense_backward_pass complete = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};
  int status = dense_layer_backward_rows(NULL, &complete, 1);
  print_refusal("dense_layer_backward_rows() without a layer", status);
  struct dense_backward_pass without_input = complete;
  without_input.input = NULL;
  status = dense_layer_backward_rows(layer, &without_input, 1);
  print_refusal("dense_layer_backward_rows() without an input", status);
  struct dense_backward_pass without_d_output = complete;
  without_d_output.d_output = NULL;
  status = dense_layer_backward_rows(layer, &without_d_output, 1);
  print_refusal("dense_layer_backward_rows() without the output's gradient", status);
  struct dense_backward_pass without_d_weight = complete;
  without_d_weight.d_weight = NULL;
  status = dense_layer_backward_rows(layer, &without_d_weight, 1);
  print_refusal("dense_layer_backward_rows() without a place for the weights' gradient", status);
  struct dense_backward_pass without_d_bias = complete;
  without_d_bias.d_bias = NULL;
  status = dense_layer_backward_rows(layer, &without_d_bias, 1);
  print_refusal("dense_layer_backward_rows() without a place for the bias' gradient", status);
  status = dense_layer_backward_rows(layer, NULL, 1);
  print_refusal("dense_layer_backward_rows() without the arrays", status);
  status = dense_layer_backward_rows(layer, &complete, 0);
  print_refusal("dense_layer_backward_rows() for no rows", status);
}

/**
 * Calls dense_add_products() with each argument that is refused.
 */
static void refuse_add_products(void) {
  const double factor = 2.0;
  const double row = 3.0;
  double sum = 1.0;
  const struct dense_products complete = {.factors = &factor, .factor_step = 1, .rows = &row, .row_step = 1, .count = 1};
  int status = dense_add_products(NULL, &sum, 1);
  print_refusal("dense_add_products() without the products", status);
  status = dense_add_products(&complete, NULL, 1);
  print_refusal("dense_add_products() without the sums", status);
  struct dense_products without_factors = complete;
  without_factors.factors = NULL;
  status = dense_add_products(&without_factors, &sum, 1);
  print_refusal("dense_add_products() without the factors", status);
  struct dense_products without_rows = complete;
  without_rows.rows = NULL;
  status = dense_add_products(&without_rows, &sum, 1);
  print_refusal("dense_add_products() without the rows", status);
}

/**
 * Calls every other function with each argument that is refused.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when there is no layer to call them with.
 */
static int refuse_calls(void) {
  struct dense_layer *layer = dense_layer_create(2, 1);
  if (layer == NULL) {
    return EXIT_FAILURE;
  }
  double draw = 0.75;
  int status = dense_layer_init(NULL, draw_constant, &draw);
  print_refusal("dense_layer_init() without a layer", status);
  status = dense_layer_init(layer, NULL, &draw);
  print_refusal("dense_layer_init() without a generator", status);
  refuse_forward(layer);
  refuse_backward(layer);
  refuse_backward_rows(layer);
  refuse_add_products();
  dense_layer_destroy(layer);

  const double *values = dense_layer_weights(NULL);
  print_refusal("dense_layer_weights() without a layer", values == NULL);
  values = dense_layer_bias(NULL);
  print_refusal("dense_layer_bias() without a layer", values == NULL);
  return EXIT_SUCCESS;
}

/**
 * Makes every call that the library must refuse, and prints whether it was
 * refused.
 *
 * The standard error goes where the standard output goes, and what comes there is
 * compared with tests/expected/refusals.txt. So a message of the library is seen,
 * wherever it was printed.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when the test can't start.
 */
int main(void) {
  static struct allocator_counter counter;
  const FILE *errors = freopen("/dev/stdout", "a", stderr);
  if (errors == NULL || allocator_counter_start(&counter, NULL) != 0) {
    return EXIT_FAILURE;
  }
  const struct allocator counting_allocator = allocator_counter_functions(&counter);
  if (allocator_set(&counting_allocator) != 0) {
    return EXIT_FAILURE;
  }
  refuse_creation(&counter);
  return refuse_calls();
}
