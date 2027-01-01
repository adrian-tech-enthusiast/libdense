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
 * @file forward.c
 * @brief The forward pass: the output of a layer, for one row of inputs and for many.
 *
 * For a few rows, or for a narrow layer, it calculates one output after the other. For more, it
 * transposes the weights block by block, so that num_add_multiples() can calculate many sums side
 * by side. way.c chooses.
 */

#include <stdbool.h>
#include <stddef.h>
#include <allocator_overlap.h>
#include <num.h>
#include "../include/dense.h"
#include "layer.h"
#include "way.h"

/**
 * The size of a block of weights, which is transposed: the weights of one input to all outputs of
 * the block stand side by side then. The outputs are one block of num_add_multiples(). With these
 * inputs, the block takes 4 KB on the stack.
 */
#define BLOCK_INPUTS 32
#define BLOCK_OUTPUTS NUM_SUMS_PER_BLOCK

/**
 * Tell whether the place for the output shares no memory with what the pass reads.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The rows.
 *
 * @return bool
 *   true when it shares none; otherwise false.
 */
static bool is_output_apart(const struct dense_layer *layer, const struct dense_forward_pass *pass) {
  const struct allocator_block blocks[] = {
    allocator_read_doubles(pass->input, pass->row_count * layer->shape.in_features),
    allocator_read_doubles(layer->weights, layer->weight_count),
    allocator_read_doubles(layer->bias, layer->shape.out_features),
    allocator_read_doubles(layer->weight_gradient, layer->weight_count),
    allocator_read_doubles(layer->bias_gradient, layer->shape.out_features),
    allocator_written_doubles(pass->output, pass->row_count * layer->shape.out_features),
  };
  return allocator_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
}

/**
 * Compute the output of one row: for each output its bias, plus its weights times the
 * input. Rumelhart, Hinton and Williams, formula 1.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param const double *input
 *   The row's input, one value per input feature.
 * @param double *output
 *   The row's output, one value per output feature.
 */
static void compute_row(const struct dense_layer *layer, const double *input, double *output) {
  size_t in_features = layer->shape.in_features;
  size_t out_features = layer->shape.out_features;
  for (size_t j = 0; j < out_features; j++) {
    const double *weights = &layer->weights[j * in_features];
    output[j] = num_sum_products(layer->bias[j], weights, input, in_features);
  }
}

/**
 * Compute the output of one row after the other.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The rows.
 */
static void compute_each_row(const struct dense_layer *layer, const struct dense_forward_pass *pass) {
  size_t in_features = layer->shape.in_features;
  size_t out_features = layer->shape.out_features;
  for (size_t t = 0; t < pass->row_count; t++) {
    compute_row(layer, &pass->input[t * in_features], &pass->output[t * out_features]);
  }
}

/**
 * A block of a layer's weights, transposed: one row for each input.
 */
struct transposed_weights {

  /**
   * The block's first input.
   *
   * @var size_t first_input.
   */
  size_t first_input;

  /**
   * The number of its inputs, at most BLOCK_INPUTS.
   *
   * @var size_t input_count.
   */
  size_t input_count;

  /**
   * The block's first output.
   *
   * @var size_t first_output.
   */
  size_t first_output;

  /**
   * The number of its outputs, at most BLOCK_OUTPUTS.
   *
   * @var size_t output_count.
   */
  size_t output_count;

  /**
   * The weights, input_count x output_count, row-major.
   *
   * @var double values[BLOCK_INPUTS * BLOCK_OUTPUTS].
   */
  double values[BLOCK_INPUTS * BLOCK_OUTPUTS];
};

/**
 * Write the bias to the output of every row: what each sum starts with.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The rows.
 */
static void start_with_bias(const struct dense_layer *layer, const struct dense_forward_pass *pass) {
  size_t out_features = layer->shape.out_features;
  for (size_t t = 0; t < pass->row_count; t++) {
    num_copy(layer->bias, &pass->output[t * out_features], out_features);
  }
}

/**
 * Transpose a block of the weights: the weights of one input to all outputs of the block then
 * stand side by side, as num_add_multiples() needs them.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param struct transposed_weights *block
 *   The block. Its first input and its first output are set, and the rest is written here.
 */
static void transpose_weights(const struct dense_layer *layer, struct transposed_weights *block) {
  size_t in_features = layer->shape.in_features;
  size_t inputs_left = in_features - block->first_input;
  size_t outputs_left = layer->shape.out_features - block->first_output;
  block->input_count = num_smaller_size(inputs_left, BLOCK_INPUTS);
  block->output_count = num_smaller_size(outputs_left, BLOCK_OUTPUTS);
  for (size_t j = 0; j < block->output_count; j++) {
    size_t output = block->first_output + j;
    const double *weights = &layer->weights[(output * in_features) + block->first_input];
    for (size_t i = 0; i < block->input_count; i++) {
      block->values[(i * block->output_count) + j] = weights[i];
    }
  }
}

/**
 * Add the products of a transposed block with the inputs to the output of every row. A row's
 * inputs are the factors of the block's rows.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The rows. The output has the sums so far.
 * @param const struct transposed_weights *block
 *   The block.
 */
static void add_transposed_weights(const struct dense_layer *layer, const struct dense_forward_pass *pass, const struct transposed_weights *block) {
  size_t in_features = layer->shape.in_features;
  size_t out_features = layer->shape.out_features;
  struct num_multiples multiples = {.factor_step = 1, .rows = block->values, .row_step = block->output_count, .row_count = block->input_count};
  for (size_t t = 0; t < pass->row_count; t++) {
    multiples.factors = &pass->input[(t * in_features) + block->first_input];
    double *sums = &pass->output[(t * out_features) + block->first_output];
    dense_internal_add_side_by_side(&multiples, sums, block->output_count);
  }
}

/**
 * Add the products of all weights with the inputs to the output of every row. The blocks of
 * an output come in the order of its inputs, so each sum adds its products in this order.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The rows. The output has the bias.
 */
static void add_all_weights(const struct dense_layer *layer, const struct dense_forward_pass *pass) {
  struct transposed_weights block;
  for (size_t j = 0; j < layer->shape.out_features; j += BLOCK_OUTPUTS) {
    for (size_t i = 0; i < layer->shape.in_features; i += BLOCK_INPUTS) {
      block.first_output = j;
      block.first_input = i;
      transpose_weights(layer, &block);
      add_transposed_weights(layer, pass, &block);
    }
  }
}

/**
 * Compute the output of all rows, in the way that is the fastest for them.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The rows.
 */
static void compute_rows(const struct dense_layer *layer, const struct dense_forward_pass *pass) {
  const struct dense_sums_shape shape = {.sum_count = layer->shape.out_features, .product_count = layer->shape.in_features, .transposed_row_count = pass->row_count};
  if (dense_internal_choose_way(&shape) != DENSE_WAY_SIDE_BY_SIDE) {
    compute_each_row(layer, pass);
    return;
  }
  start_with_bias(layer, pass);
  add_all_weights(layer, pass);
}

/** {@inheritdoc} */
enum dense_status dense_layer_forward(const struct dense_layer *layer, const struct dense_forward_pass *pass) {
  if (layer == NULL || pass == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  if (pass->input == NULL || pass->output == NULL) {
    return DENSE_BAD_ARGUMENT;
  }
  enum dense_status status = dense_internal_check_rows(layer, pass->row_count);
  if (status != DENSE_OK) {
    return status;
  }
  if (!is_output_apart(layer, pass)) {
    return DENSE_BAD_ARGUMENT;
  }
  compute_rows(layer, pass);
  return DENSE_OK;
}
