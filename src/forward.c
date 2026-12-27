/**
 * @file forward.c
 * @brief The forward pass: the output of a layer, for one row of inputs and for many.
 *
 * For a few rows, or for a narrow layer, it calculates one output after the other. For more, it
 * turns the weights block by block, so that products.c can calculate many sums side by side. Both
 * ways give the same bits.
 */

#include <stddef.h>
#include <allocator.h>
#include "../include/dense.h"
#include "layer.h"
#include "products.h"

/**
 * The size of a block of weights, which is turned, so that the weights of one input stand
 * side by side. It is on the stack, 4 KB.
 */
#define BLOCK_INPUTS 32
#define BLOCK_OUTPUTS 16

/**
 * The fewest rows for which the turned weights are faster than one row after the other:
 * they are turned once for all rows.
 */
#define MIN_BLOCK_ROWS 4

/**
 * What one forward pass works on.
 */
struct forward_pass {

  /**
   * The dense layer.
   *
   * @var const struct dense_layer *layer.
   */
  const struct dense_layer *layer;

  /**
   * The input of the rows, rows x in_features, row-major.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The place for the output of the rows, rows x out_features, row-major.
   *
   * @var double *output.
   */
  double *output;

  /**
   * The number of rows.
   *
   * @var size_t rows.
   */
  size_t rows;
};

/**
 * Tell whether the place for the output shares no memory with what the pass reads.
 *
 * @param const struct forward_pass *pass
 *   The layer and the rows.
 *
 * @return int
 *   1 when it shares none; otherwise 0.
 */
static int is_output_apart(const struct forward_pass *pass) {
  const struct dense_layer *layer = pass->layer;
  size_t input_size = (size_t)layer->in_features * sizeof(double);
  size_t output_size = (size_t)layer->out_features * sizeof(double);
  const struct allocator_block blocks[] = {
    {.start = pass->input, .size = pass->rows * input_size, .is_written = 0},
    {.start = layer->weights, .size = dense_internal_weight_count(layer) * sizeof(double), .is_written = 0},
    {.start = layer->bias, .size = output_size, .is_written = 0},
    {.start = pass->output, .size = pass->rows * output_size, .is_written = 1},
  };
  return allocator_blocks_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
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
  size_t in_features = (size_t)layer->in_features;
  size_t out_features = (size_t)layer->out_features;
  for (size_t j = 0; j < out_features; j++) {
    const double *weights = &layer->weights[j * in_features];
    double sum = layer->bias[j];
    for (size_t i = 0; i < in_features; i++) {
      sum = sum + (weights[i] * input[i]);
    }
    output[j] = sum;
  }
}

/**
 * Compute the output of one row after the other.
 *
 * @param const struct forward_pass *pass
 *   The layer and the rows.
 */
static void compute_each_row(const struct forward_pass *pass) {
  size_t in_features = (size_t)pass->layer->in_features;
  size_t out_features = (size_t)pass->layer->out_features;
  for (size_t t = 0; t < pass->rows; t++) {
    compute_row(pass->layer, &pass->input[t * in_features], &pass->output[t * out_features]);
  }
}

/**
 * A block of a layer's weights, turned: one row for each input.
 */
struct turned_weights {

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
 * @param const struct forward_pass *pass
 *   The layer and the rows.
 */
static void start_with_bias(const struct forward_pass *pass) {
  size_t out_features = (size_t)pass->layer->out_features;
  for (size_t t = 0; t < pass->rows; t++) {
    for (size_t j = 0; j < out_features; j++) {
      pass->output[(t * out_features) + j] = pass->layer->bias[j];
    }
  }
}

/**
 * Turn a block of the weights: the weights of one input to all outputs of the block then
 * stand side by side, as dense_internal_add_products() needs them.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param struct turned_weights *block
 *   The block. Its first input and its first output are set, and the rest is written here.
 */
static void turn_weights(const struct dense_layer *layer, struct turned_weights *block) {
  size_t in_features = (size_t)layer->in_features;
  size_t inputs_left = in_features - block->first_input;
  size_t outputs_left = (size_t)layer->out_features - block->first_output;
  block->input_count = (inputs_left < BLOCK_INPUTS) ? inputs_left : BLOCK_INPUTS;
  block->output_count = (outputs_left < BLOCK_OUTPUTS) ? outputs_left : BLOCK_OUTPUTS;
  for (size_t j = 0; j < block->output_count; j++) {
    size_t output = block->first_output + j;
    const double *weights = &layer->weights[(output * in_features) + block->first_input];
    for (size_t i = 0; i < block->input_count; i++) {
      block->values[(i * block->output_count) + j] = weights[i];
    }
  }
}

/**
 * Add the products of a turned block with the inputs to the output of every row. A row's
 * inputs are the factors of the block's rows.
 *
 * @param const struct forward_pass *pass
 *   The layer and the rows. The output has the sums so far.
 * @param const struct turned_weights *block
 *   The block.
 */
static void add_turned_weights(const struct forward_pass *pass, const struct turned_weights *block) {
  size_t in_features = (size_t)pass->layer->in_features;
  size_t out_features = (size_t)pass->layer->out_features;
  struct dense_products products = {.factor_step = 1, .rows = block->values, .row_step = block->output_count, .count = block->input_count};
  for (size_t t = 0; t < pass->rows; t++) {
    products.factors = &pass->input[(t * in_features) + block->first_input];
    double *sums = &pass->output[(t * out_features) + block->first_output];
    dense_internal_add_products(&products, sums, block->output_count);
  }
}

/**
 * Add the products of all weights with the inputs to the output of every row. The blocks of
 * an output come in the order of its inputs, so each sum adds its products in this order.
 *
 * @param const struct forward_pass *pass
 *   The layer and the rows. The output has the bias.
 */
static void add_all_weights(const struct forward_pass *pass) {
  struct turned_weights block;
  for (size_t j = 0; j < (size_t)pass->layer->out_features; j += BLOCK_OUTPUTS) {
    for (size_t i = 0; i < (size_t)pass->layer->in_features; i += BLOCK_INPUTS) {
      block.first_output = j;
      block.first_input = i;
      turn_weights(pass->layer, &block);
      add_turned_weights(pass, &block);
    }
  }
}

/** {@inheritdoc} */
int dense_layer_forward_rows(const struct dense_layer *layer, const double *input, double *output, int rows) {
  if (layer == NULL || input == NULL || output == NULL) {
    return 1;
  }
  if (!dense_internal_can_take_rows(layer, rows)) {
    return 1;
  }
  const struct forward_pass pass = {.layer = layer, .input = input, .output = output, .rows = (size_t)rows};
  if (!is_output_apart(&pass)) {
    return 1;
  }
  if (rows < MIN_BLOCK_ROWS || layer->out_features < DENSE_MIN_SUMS) {
    compute_each_row(&pass);
    return 0;
  }
  start_with_bias(&pass);
  add_all_weights(&pass);
  return 0;
}

/** {@inheritdoc} */
int dense_layer_forward(const struct dense_layer *layer, const double *input, double *output) {
  return dense_layer_forward_rows(layer, input, output, 1);
}
