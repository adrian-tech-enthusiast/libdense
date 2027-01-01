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
 * @file parameter_unit_tests.c
 * @brief The tests of the list of a layer's parameters, and of setting the layer back.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <parameter.h>
#include <test.h>
#include "../include/dense.h"
#include "../src/layer.h"
#include "parameter_unit_tests.h"
#include "test_layers.h"

/**
 * The shape of the layer.
 */
#define INPUTS 2
#define OUTPUTS 3

/**
 * Check the function that collects the parameters: what it does wrong shows here, because
 * dense_layer_list_parameters() only gives a list without a block then.
 *
 * @param struct dense_layer *layer
 *   The layer.
 *
 * @return int
 *   How many checks failed.
 */
static int check_collection(struct dense_layer *layer) {
  struct parameter_block blocks[2];
  enum parameter_status collection_status = parameter_check_collection(dense_internal_collect_parameters, layer, blocks, 2);
  enum parameter_status list_status = parameter_check(blocks, 2);
  int failure_count = unit_test_report("the parameters", collection_status == PARAMETER_OK, "can be collected");
  return failure_count + unit_test_report("the parameters", list_status == PARAMETER_OK, "make a complete list");
}

/**
 * Check what the two blocks say, and that they are the arrays that the layer gives to read.
 *
 * @param struct dense_layer *layer
 *   The layer.
 *
 * @return int
 *   How many checks failed.
 */
static int check_blocks(struct dense_layer *layer) {
  struct parameter_block blocks[2];
  size_t block_count = dense_layer_list_parameters(layer, blocks, 2);
  if (block_count != 2) {
    return unit_test_report("dense_layer_list_parameters()", 0, "gives two blocks");
  }
  const struct parameter_block *weight = &blocks[0];
  const struct parameter_block *bias = &blocks[1];
  const struct dense_layer *reader = layer;
  const double *weights_to_read = dense_layer_weights(reader);
  const double *bias_to_read = dense_layer_bias(reader);
  int failure_count = unit_test_text("the name of the first block", weight->name, "weight");
  failure_count += unit_test_text("the name of the second block", bias->name, "bias");
  failure_count += unit_test_report("the weights", weight->count == OUTPUTS * INPUTS && weight->takes_decay, "are six, and take the weight decay");
  failure_count += unit_test_report("the bias", bias->count == OUTPUTS && !bias->takes_decay, "has three numbers, and takes no weight decay");
  failure_count += unit_test_report("dense_layer_weights()", weights_to_read == weight->values, "gives the array of the first block");
  failure_count += unit_test_report("dense_layer_bias()", bias_to_read == bias->values, "gives the array of the second block");
  return failure_count + unit_test_report("the two blocks", !weight->is_without_effect && !bias->is_without_effect, "both have an effect on the loss");
}

/**
 * Check how many blocks there are for no array, for one that is too small, and for no layer.
 *
 * @param struct dense_layer *layer
 *   The layer.
 *
 * @return int
 *   How many checks failed.
 */
static int check_rooms(struct dense_layer *layer) {
  size_t needed_count = dense_layer_list_parameters(layer, NULL, 0);
  struct parameter_block blocks[3];
  memset(blocks, '#', sizeof(blocks));
  size_t small_count = dense_layer_list_parameters(layer, blocks, 1);
  size_t missing_count = dense_layer_list_parameters(NULL, blocks, 3);
  bool is_untouched = (blocks[0].name[0] == '#' && blocks[1].name[0] == '#');
  size_t large_count = dense_layer_list_parameters(layer, blocks, 3);
  int failure_count = unit_test_report("dense_layer_list_parameters()", needed_count == 2, "says for no array how many blocks it needs");
  failure_count += unit_test_report("dense_layer_list_parameters()", small_count == 0, "refuses an array for one block");
  failure_count += unit_test_report("dense_layer_list_parameters()", missing_count == 0, "gives 0 for no layer");
  failure_count += unit_test_report("dense_layer_list_parameters()", is_untouched, "leaves the array as it is then");
  return failure_count + unit_test_report("dense_layer_list_parameters()", large_count == 2 && blocks[2].name[0] == '#', "takes an array with more room");
}

/**
 * Check that a layer is set back to zeros, with its gradient.
 *
 * @param struct dense_layer *layer
 *   The layer, whose numbers are lost.
 *
 * @return int
 *   How many checks failed.
 */
static int check_reset(struct dense_layer *layer) {
  static const double zeros[OUTPUTS * INPUTS] = {0.0};
  struct layer_arrays arrays = find_arrays(layer);
  unit_test_mark_values(arrays.weights, OUTPUTS * INPUTS, sizeof(double));
  unit_test_mark_values(arrays.bias, OUTPUTS, sizeof(double));
  unit_test_mark_values(arrays.d_weight, OUTPUTS * INPUTS, sizeof(double));
  unit_test_mark_values(arrays.d_bias, OUTPUTS, sizeof(double));
  enum dense_status status = dense_layer_reset(layer);
  enum dense_status missing_status = dense_layer_reset(NULL);
  int failure_count = unit_test_report("dense_layer_reset()", status == DENSE_OK, "takes a layer");
  failure_count += unit_test_report("dense_layer_reset()", missing_status == DENSE_BAD_ARGUMENT, "refuses no layer");
  failure_count += unit_test_identical("the weights of a layer that is set back", arrays.weights, zeros, OUTPUTS * INPUTS);
  failure_count += unit_test_identical("the bias of a layer that is set back", arrays.bias, zeros, OUTPUTS);
  failure_count += unit_test_identical("the gradient of its weights", arrays.d_weight, zeros, OUTPUTS * INPUTS);
  return failure_count + unit_test_identical("the gradient of its bias", arrays.d_bias, zeros, OUTPUTS);
}

/** {@inheritdoc} */
int run_parameter_unit_tests(void) {
  struct dense_layer *layer = create_zero_layer(INPUTS, OUTPUTS);
  if (layer == NULL) {
    return EXIT_FAILURE;
  }
  int failure_count = check_collection(layer);
  failure_count += check_blocks(layer);
  failure_count += check_rooms(layer);
  failure_count += check_reset(layer);
  dense_layer_destroy(&layer);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
