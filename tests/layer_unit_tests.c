/**
 * @file layer_unit_tests.c
 * @brief The tests of a layer's shape, and of its first weights.
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "layer_unit_tests.h"
#include "test_layers.h"

/**
 * How far a weight may be from the one that was calculated by hand.
 */
#define TOLERANCE 1e-13

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 80

/**
 * A shape that no layer can have.
 */
struct refused_shape {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * The number of inputs.
   *
   * @var int in_features.
   */
  int in_features;

  /**
   * The number of outputs.
   *
   * @var int out_features.
   */
  int out_features;
};

/**
 * The shapes. A size_t can't hold the size of the weights of the last one.
 */
static const struct refused_shape refused_shapes[] = {
  {"no inputs", 0, 2},
  {"no outputs", 2, 0},
  {"-3 inputs", -3, 2},
  {"-3 outputs", 2, -3},
  {"more weights than there can be", INT_MAX, INT_MAX},
};

/**
 * Check the shapes that are refused.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_shapes(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_shapes) / sizeof(refused_shapes[0]); i++) {
    struct dense_layer *layer = dense_layer_create(refused_shapes[i].in_features, refused_shapes[i].out_features);
    failure_count += unit_test_report("dense_layer_create() refuses", layer == NULL, refused_shapes[i].reason);
    dense_layer_destroy(layer);
  }
  // Nothing happens for NULL.
  dense_layer_destroy(NULL);
  return failure_count;
}

/**
 * Check the shape of a new layer, its parameters, and how many rows it takes: a size_t can hold
 * the size of the longer ones, those of the input or of the output.
 *
 * @param int in_features
 *   The number of inputs.
 * @param int out_features
 *   The number of outputs.
 * @param size_t longer
 *   The larger one of the two.
 *
 * @return int
 *   How many checks failed.
 */
static int check_new_layer(int in_features, int out_features, size_t longer) {
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return 1;
  }
  static const double zeros[20] = {0.0};
  size_t weight_count = (size_t)in_features * (size_t)out_features;
  int given_inputs = dense_layer_in_features(layer);
  int given_outputs = dense_layer_out_features(layer);
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a new layer with %d inputs and %d outputs", in_features, out_features);  // The room is enough for each number.
  int failure_count = unit_test_report(name, given_inputs == in_features, "gives the number of its inputs");
  failure_count += unit_test_report(name, given_outputs == out_features, "gives the number of its outputs");
  failure_count += unit_test_report(name, layer->most_rows == SIZE_MAX / sizeof(double) / longer, "knows how many rows it takes");
  (void)snprintf(name, sizeof(name), "the weights of %d inputs and %d outputs", in_features, out_features);  // The room is enough for each number.
  failure_count += unit_test_array(name, weights, zeros, weight_count, 0.0);
  (void)snprintf(name, sizeof(name), "the bias of %d inputs and %d outputs", in_features, out_features);  // The room is enough for each number.
  failure_count += unit_test_array(name, bias, zeros, (size_t)out_features, 0.0);
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Four numbers that a generator gives, and the weights of a layer that has four of them. Each
 * number u becomes -bound + (u * 2 * bound).
 */
static const double draws[] = {0.0, 0.25, 0.5, 0.75};

/**
 * Check the first weights of a layer, and that its generator is asked once for each.
 *
 * @param int in_features
 *   The number of inputs. The layer has 4 weights.
 * @param double bound
 *   The end of the range: 1 / sqrt(in_features).
 *
 * @return int
 *   How many checks failed.
 */
static int check_first_weights(int in_features, double bound) {
  int out_features = 4 / in_features;
  struct dense_layer *layer = create_zero_layer(in_features, out_features);
  if (layer == NULL) {
    return 1;
  }
  const double expected[] = {-bound, -0.5 * bound, 0.0, 0.5 * bound};
  static const double zeros[4] = {0.0};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = 4, .given_count = 0};
  int status = dense_layer_init(layer, unit_test_next_number, &planned);
  const double *weights = dense_layer_weights(layer);
  const double *bias = dense_layer_bias(layer);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the first weights of %d inputs and %d outputs", in_features, out_features);  // The room is enough for each number.
  int failure_count = unit_test_report(name, status == 0 && planned.given_count == 4, "take one number each");
  failure_count += unit_test_array(name, weights, expected, 4, TOLERANCE);
  (void)snprintf(name, sizeof(name), "the bias beside the first weights of %d inputs", in_features);  // The room is enough for each number.
  failure_count += unit_test_array(name, bias, zeros, (size_t)out_features, 0.0);
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Check that the same numbers give the same weights, bit for bit, also in a layer that had other
 * weights before.
 *
 * @return int
 *   How many checks failed.
 */
static int check_same_numbers(void) {
  struct dense_layer *layer = create_zero_layer(2, 3);
  if (layer == NULL) {
    return 1;
  }
  static const double numbers[] = {0.2, 0.4, 0.6, 0.8, 0.1, 0.9};
  struct unit_test_planned_numbers planned = {.numbers = numbers, .count = 6, .given_count = 0};
  double first_weights[6];
  int status = dense_layer_init(layer, unit_test_next_number, &planned);
  double *weights = dense_layer_weights(layer);
  for (int i = 0; i < 6; i++) {
    first_weights[i] = weights[i];
    weights[i] = 7.0;
  }
  // The six numbers begin again.
  status += dense_layer_init(layer, unit_test_next_number, &planned);
  int failure_count = unit_test_report("dense_layer_init()", status == 0, "can be called again");
  failure_count += unit_test_identical("the weights of the same numbers", weights, first_weights, 6);
  dense_layer_destroy(layer);
  return failure_count;
}

/**
 * Check that a program can save the parameters of a layer that it only has as const, and
 * change them all the same: they are values of the layer, and no part of it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_const_layer(void) {
  static const double weights[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  static const double bias[] = {7.0, 8.0, 9.0};
  static const double input[] = {1.0, 1.0};
  static const double expected[] = {10.0, 23.0, 21.0};
  struct dense_layer *layer = create_test_layer(2, 3, weights, bias);
  if (layer == NULL) {
    return 1;
  }
  const struct dense_layer *const_layer = layer;
  double *layer_weights = dense_layer_weights(const_layer);
  double *layer_bias = dense_layer_bias(const_layer);
  int failure_count = unit_test_array("the weights of a const layer", layer_weights, weights, 6, 0.0);
  failure_count += unit_test_array("the bias of a const layer", layer_bias, bias, 3, 0.0);
  layer_weights[3] = 12.0;
  layer_bias[2] = 10.0;
  double output[3];
  int status = dense_layer_forward(const_layer, input, output);
  failure_count += unit_test_report("dense_layer_forward()", status == 0, "takes a const layer");
  failure_count += unit_test_array("the output of a const layer with a new weight and a new bias", output, expected, 3, 0.0);
  dense_layer_destroy(layer);
  return failure_count;
}

/** {@inheritdoc} */
int run_layer_unit_tests(void) {
  int failure_count = check_refused_shapes();
  failure_count += check_new_layer(2, 3, 3);
  failure_count += check_new_layer(5, 4, 5);
  double bound = 1.0 / sqrt(2.0);
  failure_count += check_first_weights(2, bound);
  // The outputs would give a range up to 1.
  failure_count += check_first_weights(4, 0.5);
  failure_count += check_same_numbers();
  failure_count += check_const_layer();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
