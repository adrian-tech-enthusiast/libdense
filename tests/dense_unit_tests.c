#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <test.h>
#include "../include/dense.h"
#include "unit_test_generators.h"
#include "dense_unit_tests.h"

/**
 * The tolerances of the checks: known answers agree to the last bits the
 * hand-computed expression and the code can, finite differences carry their
 * own step error.
 */
#define DENSE_TEST_TOLERANCE_KNOWN 1e-13
#define DENSE_TEST_TOLERANCE_FD 1e-6

/**
 * The central-difference step of the finite-difference gradient check: small
 * enough that the step error (O(step^2)) stays far below the tolerance, large
 * enough that rounding (O(machine epsilon / step)) stays below it too.
 */
#define DENSE_TEST_FD_STEP 1e-6

/**
 * The largest output the finite-difference helper buffers; every shape the
 * checks use stays far below it.
 */
#define DENSE_TEST_MAX_OUTPUT 16

/**
 * Sums the layer's outputs: the objective the finite-difference gradient
 * check differentiates, so its gradient with respect to the output is one
 * everywhere.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector.
 *
 * @return double
 *   The sum of the layer's outputs; NAN when the forward pass fails.
 */
static double dense_sum_objective(struct dense_layer *layer, const double *input) {
  // Run the forward pass into the fixed buffer. When it fails there is no sum,
  // and "not a number" fails every check that uses it.
  double output[DENSE_TEST_MAX_OUTPUT];
  if (dense_layer_forward(layer, input, output) != 0) {
    return NAN;
  }

  // Sum the outputs.
  double sum = 0.0;
  for (int j = 0; j < layer->out_features; j++) {
    sum = sum + output[j];
  }
  return sum;
}

/**
 * Sums the layer's rows outputs: the objective the finite-difference
 * gradient check differentiates, so its gradient with respect to every
 * output is one everywhere.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input block of the rows, rows x in_features, row-major.
 * @param int rows
 *   The number of rows.
 *
 * @return double
 *   The sum of the rows' outputs; NAN when the forward pass fails.
 */
static double dense_rows_sum_objective(struct dense_layer *layer, const double *input, int rows) {
  // Run the rows' forward pass into the fixed buffer. When it fails there is
  // no sum, and "not a number" fails every check that uses it.
  double output[DENSE_TEST_MAX_OUTPUT];
  if (dense_layer_forward_rows(layer, input, output, rows) != 0) {
    return NAN;
  }

  // Sum the outputs.
  double sum = 0.0;
  size_t output_count = (size_t)rows * (size_t)layer->out_features;
  for (size_t i = 0; i < output_count; i++) {
    sum = sum + output[i];
  }
  return sum;
}

/**
 * Checks that one rows call failed as it should: the call must return 1.
 *
 * @param int result
 *   The value the call returned.
 * @param const char *what
 *   The refused call, said in plain words.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_dense_rows_call_refused(int result, const char *what) {
  return unit_test_report("the refused call", result == 1, what);
}

/**
 * Checks that a create call rejects invalid dimensions.
 *
 * @param int in_features
 *   The in_features to pass to create.
 * @param int out_features
 *   The out_features to pass to create.
 * @param const char *what
 *   The invalid shape, said in plain words.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_dense_create_rejected(int in_features, int out_features, const char *what) {
  // Create must return NULL for the invalid shape.
  struct dense_layer *layer = dense_layer_create(in_features, out_features);
  const int is_refused = (layer == NULL);
  dense_layer_destroy(layer);
  return unit_test_report("dense_layer_create() refuses", is_refused, what);
}

/**
 * Checks the create validation and the zero-filled storage.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_create_validation(void) {
  int failures = 0;

  // Invalid dimensions give no layer.
  failures += check_dense_create_rejected(0, 2, "a zero in_features");
  failures += check_dense_create_rejected(2, 0, "a zero out_features");
  failures += check_dense_create_rejected(-3, 2, "a negative in_features");

  // A layer too large to address is refused before any allocation.
  failures += check_dense_create_rejected(INT_MAX, INT_MAX, "a layer too large to address");

  // Destroying NULL does nothing and must not crash.
  dense_layer_destroy(NULL);

  // A created layer is zero-filled: with zero weights and bias every output
  // is zero, whatever the input.
  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 1.0};
  double output[2];
  if (dense_layer_forward(layer, input, output) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }
  const double expected[] = {0.0, 0.0};
  failures += unit_test_array("dense: a created layer is zero-filled", output, expected, 2, DENSE_TEST_TOLERANCE_KNOWN);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the forward pass against hand-computed known answers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_forward_known_answer(void) {
  // A 3-input, 2-output layer with hand-picked parameters:
  //   W = [[1, 2, 3], [4, 5, 6]], b = [0.5, -1.5].
  struct dense_layer *layer = dense_layer_create(3, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }

  // Set the weights and the bias through the accessors.
  const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  const double bias[] = {0.5, -1.5};
  double *layer_weights = dense_layer_weights(layer);
  double *layer_bias = dense_layer_bias(layer);
  for (int i = 0; i < 6; i++) {
    layer_weights[i] = weights[i];
  }
  for (int j = 0; j < 2; j++) {
    layer_bias[j] = bias[j];
  }

  // Hand-computed rows. With y0 = 0.5 + 1*x0 + 2*x1 + 3*x2 and
  // y1 = -1.5 + 4*x0 + 5*x1 + 6*x2:
  //   x = (1, 2, 3): y0 = 0.5 + 1 + 4 + 9 = 14.5; y1 = -1.5 + 4 + 10 + 18 = 30.5
  //   x = (0, 0, 0): the bias alone: 0.5 and -1.5
  //   x = (1, 0, -1): y0 = 0.5 + 1 - 3 = -1.5; y1 = -1.5 + 4 - 6 = -3.5
  const double inputs[3][3] = {
    {1.0, 2.0, 3.0},
    {0.0, 0.0, 0.0},
    {1.0, 0.0, -1.0},
  };
  const double expected[3][2] = {
    {14.5, 30.5},
    {0.5, -1.5},
    {-1.5, -3.5},
  };

  int failures = 0;
  double output[2];
  for (int row = 0; row < 3; row++) {
    printf("dense: forward known answer, row %d\n", row);
    if (dense_layer_forward(layer, inputs[row], output) != 0) {
      fprintf(stderr, "Error: the forward pass failed in the test.\n");
      failures = failures + 1;
      continue;
    }
    failures += unit_test_array("dense: forward known answer", output, expected[row], 2, DENSE_TEST_TOLERANCE_KNOWN);
  }

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the init against hand-computed draws from a stub generator.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_init_known_answer(void) {
  // A 2x2 layer draws four weights; the stub returns this fixed sequence.
  const double draws[] = {0.0, 0.25, 0.5, 0.75};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 4);

  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }

  int failures = 0;
  if (dense_layer_init(layer, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the init failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // The bound is 1/sqrt(fan_in) = 1/sqrt(2), and each draw u becomes
  // -bound + u * 2 * bound:
  //   u = 0    -> -bound
  //   u = 0.25 -> -bound + 0.5 * bound = -0.5 * bound
  //   u = 0.5  -> -bound + bound = 0
  //   u = 0.75 -> -bound + 1.5 * bound = 0.5 * bound
  double bound = 1.0 / sqrt(2.0);
  const double expected[] = {-bound, -0.5 * bound, 0.0, 0.5 * bound};
  double *layer_weights = dense_layer_weights(layer);
  failures += unit_test_array("dense: init draws the weights uniform in +/-1/sqrt(fan_in)", layer_weights, expected, 4, DENSE_TEST_TOLERANCE_KNOWN);

  // The bias starts at zero.
  const double zero_bias[] = {0.0, 0.0};
  double *layer_bias = dense_layer_bias(layer);
  failures += unit_test_array("dense: init zeroes the bias", layer_bias, zero_bias, 2, DENSE_TEST_TOLERANCE_KNOWN);

  // The library drew exactly one value per weight, and only from the
  // caller's generator: four draws for four weights.
  failures += unit_test_value("dense: init drew one value per weight", (double)generator.draw_count, 4.0, 0.0);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that the inputs, and not the outputs, set the range of the init.
 *
 * With as many inputs as outputs both give the same range.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_init_uses_the_inputs(void) {
  // Hand-computed for 4 inputs and 1 output: the bound is 1/sqrt(4) = 0.5, so
  // each draw u becomes u - 0.5. The outputs would give a bound of 1.
  const double draws[] = {0.0, 0.25, 0.5, 0.75};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 4);

  struct dense_layer *layer = dense_layer_create(4, 1);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  if (dense_layer_init(layer, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the init failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }
  const double expected[] = {-0.5, -0.25, 0.0, 0.25};
  const double *layer_weights = dense_layer_weights(layer);
  int failures = unit_test_array("dense: the number of inputs sets the range of the init", layer_weights, expected, 4, DENSE_TEST_TOLERANCE_KNOWN);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the backward pass against hand-computed gradients.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_backward_known_answer(void) {
  // The same hand-picked layer as the forward test:
  //   W = [[1, 2, 3], [4, 5, 6]], b = [0.5, -1.5], x = (1, 2, 3),
  //   d_output = (1, 2).
  struct dense_layer *layer = dense_layer_create(3, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  double *layer_weights = dense_layer_weights(layer);
  for (int i = 0; i < 6; i++) {
    layer_weights[i] = weights[i];
  }

  const double input[] = {1.0, 2.0, 3.0};
  const double d_output[] = {1.0, 2.0};
  double d_input[3];
  double d_weight[6];
  double d_bias[2];
  // The gradient buffers start at 99.0, a value no expected result can take, so a pass that added to them instead of overwriting them would fail.
  for (int i = 0; i < 3; i++) {
    d_input[i] = 99.0;
  }
  for (int i = 0; i < 6; i++) {
    d_weight[i] = 99.0;
  }
  for (int i = 0; i < 2; i++) {
    d_bias[i] = 99.0;
  }
  if (dense_layer_backward(layer, input, d_output, d_input, d_weight, d_bias) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // Hand-computed:
  //   d_bias = d_output = (1, 2)
  //   d_weight = d_output outer x: row 0 = 1 * (1, 2, 3); row 1 = 2 * (1, 2, 3)
  //   d_input[0] = 1*1 + 4*2 = 9
  //   d_input[1] = 2*1 + 5*2 = 12
  //   d_input[2] = 3*1 + 6*2 = 15
  const double expected_d_input[] = {9.0, 12.0, 15.0};
  const double expected_d_weight[] = {1.0, 2.0, 3.0, 2.0, 4.0, 6.0};
  const double expected_d_bias[] = {1.0, 2.0};

  int failures = 0;
  failures += unit_test_array("dense: backward d_input", d_input, expected_d_input, 3, DENSE_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("dense: backward d_weight", d_weight, expected_d_weight, 6, DENSE_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("dense: backward d_bias", d_bias, expected_d_bias, 2, DENSE_TEST_TOLERANCE_KNOWN);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Computes, by central differences, the gradient of the sum of the outputs
 * over each value of the input; the layer is the test's fixed 4-input,
 * 3-output layer.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector, four features.
 * @param double *numeric_d_input
 *   The output, four gradient values.
 */
static void dense_numeric_d_input(struct dense_layer *layer, const double *input, double *numeric_d_input) {
  for (int i = 0; i < 4; i++) {
    double perturbed_input[4];
    for (int k = 0; k < 4; k++) {
      perturbed_input[k] = input[k];
    }
    perturbed_input[i] = input[i] + DENSE_TEST_FD_STEP;
    double above = dense_sum_objective(layer, perturbed_input);
    perturbed_input[i] = input[i] - DENSE_TEST_FD_STEP;
    double below = dense_sum_objective(layer, perturbed_input);
    numeric_d_input[i] = (above - below) / (2.0 * DENSE_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the outputs
 * over each weight, perturbing and restoring it; the layer is the test's
 * fixed 4-input, 3-output layer.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector, four features.
 * @param double *numeric_d_weight
 *   The output, twelve gradient values.
 */
static void dense_numeric_d_weight(struct dense_layer *layer, const double *input, double *numeric_d_weight) {
  double *weights = dense_layer_weights(layer);
  for (int k = 0; k < 12; k++) {
    double original = weights[k];
    weights[k] = original + DENSE_TEST_FD_STEP;
    double above = dense_sum_objective(layer, input);
    weights[k] = original - DENSE_TEST_FD_STEP;
    double below = dense_sum_objective(layer, input);
    weights[k] = original;
    numeric_d_weight[k] = (above - below) / (2.0 * DENSE_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the outputs
 * over each bias value, perturbing and restoring it; the layer is the
 * test's fixed 4-input, 3-output layer.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The input vector, four features.
 * @param double *numeric_d_bias
 *   The output, three gradient values.
 */
static void dense_numeric_d_bias(struct dense_layer *layer, const double *input, double *numeric_d_bias) {
  double *bias = dense_layer_bias(layer);
  for (int j = 0; j < 3; j++) {
    double original = bias[j];
    bias[j] = original + DENSE_TEST_FD_STEP;
    double above = dense_sum_objective(layer, input);
    bias[j] = original - DENSE_TEST_FD_STEP;
    double below = dense_sum_objective(layer, input);
    bias[j] = original;
    numeric_d_bias[j] = (above - below) / (2.0 * DENSE_TEST_FD_STEP);
  }
}

/**
 * Checks the backward pass against finite differences of the sum of the
 * outputs, on a layer whose weights come from a stub generator.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_backward_finite_difference(void) {
  // A 4-input, 3-output layer; the twelve draws set its weights.
  const double draws[] = {0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.85, 0.35, 0.65};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 12);

  struct dense_layer *layer = dense_layer_create(4, 3);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  if (dense_layer_init(layer, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the init failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  const double input[] = {0.5, -1.5, 2.0, 0.25};
  // The objective sums the outputs, so the output gradient is one everywhere.
  const double d_output[] = {1.0, 1.0, 1.0};
  double d_input[4];
  double d_weight[12];
  double d_bias[3];
  if (dense_layer_backward(layer, input, d_output, d_input, d_weight, d_bias) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  int failures = 0;

  // Central differences of the objective over each input value.
  double numeric_d_input[4];
  dense_numeric_d_input(layer, input, numeric_d_input);
  failures += unit_test_array("dense: d_input matches finite differences", d_input, numeric_d_input, 4, DENSE_TEST_TOLERANCE_FD);

  // Central differences over each weight, perturbing and restoring it.
  double numeric_d_weight[12];
  dense_numeric_d_weight(layer, input, numeric_d_weight);
  failures += unit_test_array("dense: d_weight matches finite differences", d_weight, numeric_d_weight, 12, DENSE_TEST_TOLERANCE_FD);

  // Central differences over each bias value.
  double numeric_d_bias[3];
  dense_numeric_d_bias(layer, input, numeric_d_bias);
  failures += unit_test_array("dense: d_bias matches finite differences", d_bias, numeric_d_bias, 3, DENSE_TEST_TOLERANCE_FD);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the rows forward pass against hand-computed known answers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_forward_rows_known_answer(void) {
  // The same hand-picked layer as the forward test, over a two-row block:
  //   W = [[1, 2, 3], [4, 5, 6]], b = [0.5, -1.5],
  //   x = ((1, 2, 3), (-1, 0.5, 2)).
  struct dense_layer *layer = dense_layer_create(3, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  const double bias[] = {0.5, -1.5};
  double *layer_weights = dense_layer_weights(layer);
  double *layer_bias = dense_layer_bias(layer);
  for (int i = 0; i < 6; i++) {
    layer_weights[i] = weights[i];
  }
  for (int j = 0; j < 2; j++) {
    layer_bias[j] = bias[j];
  }

  const double input[] = {1.0, 2.0, 3.0, -1.0, 0.5, 2.0};
  double output[4];
  if (dense_layer_forward_rows(layer, input, output, 2) != 0) {
    fprintf(stderr, "Error: the rows forward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // Hand-computed, the forward test's answers per row:
  //   row 0: (14.5, 30.5); row 1: (6.5, 9.0).
  const double expected[] = {14.5, 30.5, 6.5, 9.0};
  int failures = unit_test_array("dense: rows forward known answer", output, expected, 4, DENSE_TEST_TOLERANCE_KNOWN);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the rows backward pass against hand-computed known answers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_backward_rows_known_answer(void) {
  // The same hand-picked layer and block as the rows forward test, with a
  // per-row output gradient: d_output = ((1, 2), (0.5, -1)).
  struct dense_layer *layer = dense_layer_create(3, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  double *layer_weights = dense_layer_weights(layer);
  for (int i = 0; i < 6; i++) {
    layer_weights[i] = weights[i];
  }

  const double input[] = {1.0, 2.0, 3.0, -1.0, 0.5, 2.0};
  const double d_output[] = {1.0, 2.0, 0.5, -1.0};
  double d_input[6];
  double d_weight[6];
  double d_bias[2];
  // The gradient buffers start at 99.0, a value no expected result can take, so a pass that added to them instead of overwriting them would fail.
  for (int i = 0; i < 6; i++) {
    d_input[i] = 99.0;
  }
  for (int i = 0; i < 6; i++) {
    d_weight[i] = 99.0;
  }
  for (int i = 0; i < 2; i++) {
    d_bias[i] = 99.0;
  }
  if (dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, 2) != 0) {
    fprintf(stderr, "Error: the rows backward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // Hand-computed, the backward test's answers summed over the rows:
  //   d_bias = (1 + 0.5, 2 - 1) = (1.5, 1)
  //   d_weight row 0 = 1 * (1, 2, 3) + 0.5 * (-1, 0.5, 2) = (0.5, 2.25, 4)
  //   d_weight row 1 = 2 * (1, 2, 3) - 1 * (-1, 0.5, 2) = (3, 3.5, 4)
  //   d_input row 0 = (9, 12, 15); row 1 = (-3.5, -4, -4.5)
  const double expected_d_input[] = {9.0, 12.0, 15.0, -3.5, -4.0, -4.5};
  const double expected_d_weight[] = {0.5, 2.25, 4.0, 3.0, 3.5, 4.0};
  const double expected_d_bias[] = {1.5, 1.0};

  int failures = 0;
  failures += unit_test_array("dense: rows backward d_input", d_input, expected_d_input, 6, DENSE_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("dense: rows backward d_weight", d_weight, expected_d_weight, 6, DENSE_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("dense: rows backward d_bias", d_bias, expected_d_bias, 2, DENSE_TEST_TOLERANCE_KNOWN);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Computes, by central differences, the gradient of the sum of the rows'
 * outputs over each value of the rows' input; the block is the test's fixed
 * three rows of a 4-input, 3-output layer.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The rows' input, three rows of four features, row-major.
 * @param double *numeric_d_input
 *   The output, twelve gradient values.
 */
static void dense_rows_numeric_d_input(struct dense_layer *layer, const double *input, double *numeric_d_input) {
  for (int i = 0; i < 12; i++) {
    double perturbed_input[12];
    for (int k = 0; k < 12; k++) {
      perturbed_input[k] = input[k];
    }
    perturbed_input[i] = input[i] + DENSE_TEST_FD_STEP;
    double above = dense_rows_sum_objective(layer, perturbed_input, 3);
    perturbed_input[i] = input[i] - DENSE_TEST_FD_STEP;
    double below = dense_rows_sum_objective(layer, perturbed_input, 3);
    numeric_d_input[i] = (above - below) / (2.0 * DENSE_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the rows'
 * outputs over each weight, perturbing and restoring it; the block is the
 * test's fixed three rows of a 4-input, 3-output layer.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The rows' input, three rows of four features, row-major.
 * @param double *numeric_d_weight
 *   The output, twelve gradient values.
 */
static void dense_rows_numeric_d_weight(struct dense_layer *layer, const double *input, double *numeric_d_weight) {
  double *weights = dense_layer_weights(layer);
  for (int k = 0; k < 12; k++) {
    double original = weights[k];
    weights[k] = original + DENSE_TEST_FD_STEP;
    double above = dense_rows_sum_objective(layer, input, 3);
    weights[k] = original - DENSE_TEST_FD_STEP;
    double below = dense_rows_sum_objective(layer, input, 3);
    weights[k] = original;
    numeric_d_weight[k] = (above - below) / (2.0 * DENSE_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the rows'
 * outputs over each bias value, perturbing and restoring it; the block is
 * the test's fixed three rows of a 4-input, 3-output layer.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The rows' input, three rows of four features, row-major.
 * @param double *numeric_d_bias
 *   The output, three gradient values.
 */
static void dense_rows_numeric_d_bias(struct dense_layer *layer, const double *input, double *numeric_d_bias) {
  double *bias = dense_layer_bias(layer);
  for (int j = 0; j < 3; j++) {
    double original = bias[j];
    bias[j] = original + DENSE_TEST_FD_STEP;
    double above = dense_rows_sum_objective(layer, input, 3);
    bias[j] = original - DENSE_TEST_FD_STEP;
    double below = dense_rows_sum_objective(layer, input, 3);
    bias[j] = original;
    numeric_d_bias[j] = (above - below) / (2.0 * DENSE_TEST_FD_STEP);
  }
}

/**
 * Checks the rows backward pass against finite differences of the sum of
 * the rows' outputs, on a layer whose weights come from a stub generator.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_backward_rows_finite_difference(void) {
  // The same 4-input, 3-output layer as the backward FD test, over a
  // three-row block; the twelve draws set its weights.
  const double draws[] = {0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.85, 0.35, 0.65};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 12);

  struct dense_layer *layer = dense_layer_create(4, 3);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  if (dense_layer_init(layer, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the init failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // The three-row block's input, one row per row of the block.
  const double input[] = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2};
  // The objective sums the rows' outputs, so the output gradient is one
  // everywhere.
  const double d_output[] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  double d_input[12];
  double d_weight[12];
  double d_bias[3];
  if (dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, 3) != 0) {
    fprintf(stderr, "Error: the rows backward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  int failures = 0;

  // Central differences of the objective over each input value.
  double numeric_d_input[12];
  dense_rows_numeric_d_input(layer, input, numeric_d_input);
  failures += unit_test_array("dense: rows d_input matches finite differences", d_input, numeric_d_input, 12, DENSE_TEST_TOLERANCE_FD);

  // Central differences over each weight, perturbing and restoring it.
  double numeric_d_weight[12];
  dense_rows_numeric_d_weight(layer, input, numeric_d_weight);
  failures += unit_test_array("dense: rows d_weight matches finite differences", d_weight, numeric_d_weight, 12, DENSE_TEST_TOLERANCE_FD);

  // Central differences over each bias value.
  double numeric_d_bias[3];
  dense_rows_numeric_d_bias(layer, input, numeric_d_bias);
  failures += unit_test_array("dense: rows d_bias matches finite differences", d_bias, numeric_d_bias, 3, DENSE_TEST_TOLERANCE_FD);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that the weight and bias gradients are the same with and without
 * the input gradient: a NULL d_input skips the input gradient and changes
 * nothing else, for a layer whose input is the data and needs none.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_backward_rows_without_d_input(void) {
  // The same hand-picked layer and block as the rows backward test:
  //   W = [[1, 2, 3], [4, 5, 6]], b = [0.5, -1.5],
  //   x = ((1, 2, 3), (-1, 0.5, 2)), d_output = ((1, 2), (0.5, -1)).
  struct dense_layer *layer = dense_layer_create(3, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  double *layer_weights = dense_layer_weights(layer);
  for (int i = 0; i < 6; i++) {
    layer_weights[i] = weights[i];
  }

  const double input[] = {1.0, 2.0, 3.0, -1.0, 0.5, 2.0};
  const double d_output[] = {1.0, 2.0, 0.5, -1.0};
  double d_input[6];
  double d_weight[6];
  double d_bias[2];
  if (dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, 2) != 0) {
    fprintf(stderr, "Error: the rows backward pass failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // The same pass with a NULL d_input: the input gradient is skipped.
  double d_weight_without[6];
  double d_bias_without[2];
  if (dense_layer_backward_rows(layer, input, d_output, NULL, d_weight_without, d_bias_without, 2) != 0) {
    fprintf(stderr, "Error: the rows backward pass with a NULL d_input failed in the test.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // The weight and bias gradients are the same either way, bit-identical:
  // the skipped input gradient changes nothing else.
  int failures = 0;
  failures += unit_test_identical("dense: the weight gradients are the same with and without d_input", d_weight, d_weight_without, 6);
  failures += unit_test_identical("dense: the bias gradients are the same with and without d_input", d_bias, d_bias_without, 2);

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the rows functions' argument validation: a NULL argument or a
 * row count below 1 anywhere in the arguments. A NULL d_input is not a
 * refusal: it skips the input gradient, which the test above checks.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_rows_argument_validation(void) {
  // A real layer refuses a NULL argument or a row count below 1 in either
  // rows function.
  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 1.0};
  const double d_output[] = {1.0, 1.0};
  double output[2];
  double d_input[2];
  double d_weight[4];
  double d_bias[2];

  int failures = 0;
  int result = dense_layer_forward_rows(NULL, input, output, 2);
  failures += check_dense_rows_call_refused(result, "forward_rows with a NULL layer");
  result = dense_layer_forward_rows(layer, NULL, output, 2);
  failures += check_dense_rows_call_refused(result, "forward_rows with a NULL input");
  result = dense_layer_forward_rows(layer, input, NULL, 2);
  failures += check_dense_rows_call_refused(result, "forward_rows with a NULL output");
  result = dense_layer_forward_rows(layer, input, output, 0);
  failures += check_dense_rows_call_refused(result, "forward_rows with zero rows");
  result = dense_layer_forward_rows(layer, input, output, -1);
  failures += check_dense_rows_call_refused(result, "forward_rows with a negative row count");
  result = dense_layer_backward_rows(NULL, input, d_output, d_input, d_weight, d_bias, 2);
  failures += check_dense_rows_call_refused(result, "backward_rows with a NULL layer");
  result = dense_layer_backward_rows(layer, NULL, d_output, d_input, d_weight, d_bias, 2);
  failures += check_dense_rows_call_refused(result, "backward_rows with a NULL input");
  result = dense_layer_backward_rows(layer, input, NULL, d_input, d_weight, d_bias, 2);
  failures += check_dense_rows_call_refused(result, "backward_rows with a NULL output gradient");
  result = dense_layer_backward_rows(layer, input, d_output, d_input, NULL, d_bias, 2);
  failures += check_dense_rows_call_refused(result, "backward_rows with a NULL weight gradient");
  result = dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, NULL, 2);
  failures += check_dense_rows_call_refused(result, "backward_rows with a NULL bias gradient");
  result = dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, 0);
  failures += check_dense_rows_call_refused(result, "backward_rows with zero rows");
  result = dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, -1);
  failures += check_dense_rows_call_refused(result, "backward_rows with a negative row count");

  dense_layer_destroy(layer);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that every function that takes pointers refuses each NULL argument
 * in turn: the three forward calls, the init call and the six backward calls.
 * It stops at the first call that does not refuse, as the joined condition
 * it replaces did.
 *
 * @param struct dense_layer *layer
 *   The real layer the calls run on.
 * @param const double *input
 *   The input vector.
 * @param const double *d_output
 *   The output gradient.
 * @param double *d_input
 *   The input gradient buffer.
 * @param double *d_weight
 *   The weight gradient buffer.
 * @param double *d_bias
 *   The bias gradient buffer.
 * @param double *output
 *   The output buffer.
 *
 * @return int
 *   Returns 1 when every call refused its NULL argument, otherwise 0.
 */
static int dense_functions_refuse_every_null_argument(struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, double *output) {
  // The forward pass refuses a NULL layer, a NULL input or a NULL output.
  if (dense_layer_forward(NULL, input, output) != 1) {
    return 0;
  }
  if (dense_layer_forward(layer, NULL, output) != 1) {
    return 0;
  }
  if (dense_layer_forward(layer, input, NULL) != 1) {
    return 0;
  }

  // The init refuses a NULL generator.
  if (dense_layer_init(layer, NULL, NULL) != 1) {
    return 0;
  }

  // The backward pass refuses a NULL layer, input, output gradient, input
  // gradient, weight gradient or bias gradient.
  if (dense_layer_backward(NULL, input, d_output, d_input, d_weight, d_bias) != 1) {
    return 0;
  }
  if (dense_layer_backward(layer, NULL, d_output, d_input, d_weight, d_bias) != 1) {
    return 0;
  }
  if (dense_layer_backward(layer, input, NULL, d_input, d_weight, d_bias) != 1) {
    return 0;
  }
  if (dense_layer_backward(layer, input, d_output, NULL, d_weight, d_bias) != 1) {
    return 0;
  }
  if (dense_layer_backward(layer, input, d_output, d_input, NULL, d_bias) != 1) {
    return 0;
  }
  if (dense_layer_backward(layer, input, d_output, d_input, d_weight, NULL) != 1) {
    return 0;
  }

  // Every call refused its NULL argument.
  return 1;
}

/**
 * Checks that the same generator sequence gives bit-identical weights and
 * outputs.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_determinism(void) {
  // Two generators holding the same sequence.
  const double sequence[] = {0.2, 0.4, 0.6, 0.8, 0.1, 0.9};
  struct unit_test_generator first_generator;
  struct unit_test_generator second_generator;
  unit_test_generator_init(&first_generator, sequence, 6);
  unit_test_generator_init(&second_generator, sequence, 6);

  struct dense_layer *first = dense_layer_create(2, 3);
  struct dense_layer *second = dense_layer_create(2, 3);
  if (first == NULL || second == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layers.\n");
    dense_layer_destroy(first);
    dense_layer_destroy(second);
    return EXIT_FAILURE;
  }
  int first_init = dense_layer_init(first, unit_test_stub_uniform, &first_generator);
  int second_init = dense_layer_init(second, unit_test_stub_uniform, &second_generator);
  if (first_init != 0 || second_init != 0) {
    fprintf(stderr, "Error: the init failed in the test.\n");
    dense_layer_destroy(first);
    dense_layer_destroy(second);
    return EXIT_FAILURE;
  }

  // The same sequence gives the same weights, bit-identical.
  double *first_weights = dense_layer_weights(first);
  double *second_weights = dense_layer_weights(second);
  int failures = unit_test_identical("dense: the same generator sequence gives the same weights", first_weights, second_weights, 6);

  // And the same input gives the same outputs, bit-identical.
  const double input[] = {1.5, -0.5};
  double first_output[3];
  double second_output[3];
  int first_forward = dense_layer_forward(first, input, first_output);
  int second_forward = dense_layer_forward(second, input, second_output);
  if (first_forward != 0 || second_forward != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    failures = failures + 1;
  } else {
    failures += unit_test_identical("dense: the same input gives the same outputs", first_output, second_output, 3);
  }

  dense_layer_destroy(first);
  dense_layer_destroy(second);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that a NULL layer has no storage, and that the functions that take
 * a layer refuse it: the weights and bias accessors give no storage, and
 * the init fails.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_null_layer(void) {
  int failures = 0;

  // The weights accessor gives no storage for a NULL layer.
  const double *storage = dense_layer_weights(NULL);
  failures += unit_test_report("dense_layer_weights()", storage == NULL, "no layer has no weights");

  // The bias accessor gives no storage for a NULL layer.
  storage = dense_layer_bias(NULL);
  failures += unit_test_report("dense_layer_bias()", storage == NULL, "no layer has no bias");

  // The init refuses a NULL layer.
  const int status = dense_layer_init(NULL, unit_test_stub_uniform, NULL);
  failures += unit_test_report("dense_layer_init()", status == 1, "it refuses no layer");

  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that the 1x1 layer, the smallest shape, computes its one value.
 *
 * @return int
 *   Returns EXIT_SUCCESS if the check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_smallest_layer(void) {
  // The 1x1 layer, the smallest shape, computes one value.
  struct dense_layer *smallest = dense_layer_create(1, 1);
  if (smallest == NULL) {
    fprintf(stderr, "Error: the test could not create the 1x1 dense layer.\n");
    return EXIT_FAILURE;
  }
  double *smallest_weights = dense_layer_weights(smallest);
  smallest_weights[0] = 0.7;
  const double smallest_input[] = {-2.0};
  double smallest_output[1];
  if (dense_layer_forward(smallest, smallest_input, smallest_output) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dense_layer_destroy(smallest);
    return EXIT_FAILURE;
  }
  // Hand-computed: y = 0.7 * (-2) = -1.4, the bias being zero.
  const double expected_smallest[] = {-1.4};
  int failures = unit_test_array("dense: the 1x1 layer computes its one value", smallest_output, expected_smallest, 1, DENSE_TEST_TOLERANCE_KNOWN);

  dense_layer_destroy(smallest);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the argument validation of the functions that take pointers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dense_argument_validation(void) {
  int failures = 0;

  // A NULL layer has no storage, and no function works on it.
  failures += check_dense_null_layer();

  // A real layer refuses a NULL argument anywhere.
  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Error: the test could not create the dense layer.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 1.0};
  double output[2];
  double d_output[2] = {1.0, 1.0};
  double d_input[2];
  double d_weight[4];
  double d_bias[2];
  const int refuses_all = dense_functions_refuse_every_null_argument(layer, input, d_output, d_input, d_weight, d_bias, output);
  failures += unit_test_report("dense", refuses_all, "the functions refuse each NULL argument");

  dense_layer_destroy(layer);

  // A 1x1 layer, the smallest shape, computes one value.
  failures += check_dense_smallest_layer();

  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int run_dense_unit_tests(void) {
  // Show friendly message.
  printf("------------------- dense layer -------------------\n");

  // Run every check; one failure does not stop the rest.
  int failures = 0;
  if (check_dense_create_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_forward_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_init_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_init_uses_the_inputs() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_backward_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_backward_finite_difference() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_forward_rows_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_backward_rows_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_backward_rows_finite_difference() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_backward_rows_without_d_input() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_rows_argument_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_determinism() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dense_argument_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }

  // The tests failed or succeeded.
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
