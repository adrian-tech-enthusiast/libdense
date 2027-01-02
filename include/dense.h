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
 * @file dense.h
 * @brief The fully connected layer of neural networks: its output, and the gradients for training.
 *
 * A program creates a layer with its first weights, and lets rows of numbers go through it: forward
 * for the output, and backward for the gradients:
 *
 *   struct dense_shape shape = {.in_features = 3, .out_features = 2};
 *   struct dense_layer *layer = NULL;
 *   enum dense_status status = dense_layer_create_drawn(&shape, prng_uniform, &generator, &layer);
 *   ...
 *   struct dense_forward_pass forward = {.input = input, .output = output, .row_count = 4};
 *   status = dense_layer_forward(layer, &forward);
 *   ...
 *   struct dense_backward_pass backward = {.input = input, .d_output = d_output, .row_count = 4};
 *   status = dense_layer_backward(layer, &backward);
 *   ...
 *   dense_layer_destroy(&layer);
 *
 * The layer has the gradient of its weights and of its bias itself. dense_layer_list_parameters()
 * lists the parameters with their gradients, and an optimizer changes the ones by the others.
 *
 * The range of the first weights is formula 1 of Glorot and Bengio. The output and the gradients
 * are formulas 1, 6 and 7 of Rumelhart, Hinton and Williams. Each function names its own.
 *
 * NaN and the infinities go through the passes by the rules of the numbers, and the status is
 * DENSE_OK. A weight of 0 and an input of infinity give NaN. So a program that has to notice them
 * looks at the results.
 *
 * Several threads can send rows forward through one layer at the same time, each with its own
 * arrays. Every function that takes a layer without const changes it: one thread at a time then,
 * and no other one that uses the layer. Two threads that train need two layers.
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot, X. and Bengio, Y. (2010). Understanding the difficulty of training deep feedforward
 *   neural networks. Proceedings of Machine Learning Research, 9, 249-256.
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, D. E., Hinton, G. E. and Williams, R. J. (1986). Learning representations by
 *   back-propagating errors. Nature, 323, 533-536.
 */

#ifndef DENSE_H
#define DENSE_H

#include <stddef.h>
#include <parameter.h>
#include <prng.h>
#include "dense_status_codes.h"

/**
 * A dense (fully connected) layer.
 *
 * It turns a row of in_features numbers into a row of out_features numbers:
 *
 * Formula: y = W * x + b
 *
 * W has out_features rows with in_features weights each, one row after the other: the weight from
 * input i to output j is weights[j * in_features + i]. x is the input, b the bias and y the output.
 *
 * The layer owns its weights, its bias and the gradient of both. dense_layer_destroy() frees them.
 */
struct dense_layer;

/**
 * The two sizes of a layer. They have names, because two numbers side by side could change places.
 */
struct dense_shape {

  /**
   * How many numbers a row of the input has, at least 1.
   *
   * @var size_t in_features.
   */
  size_t in_features;

  /**
   * How many numbers a row of the output has, at least 1.
   *
   * @var size_t out_features.
   */
  size_t out_features;
};

/**
 * Create a layer with its first weights, ready for a training.
 *
 * It does what dense_layer_create() and dense_layer_init() do.
 *
 * @param const struct dense_shape *shape
 *   The two sizes.
 * @param prng_uniform_function uniform
 *   The generator of the program, which gives numbers of 0 or more and less than 1. prng_uniform()
 *   of libprng is one. It is called once for each weight, from the first one on.
 * @param void *context
 *   What the generator gets. It may be NULL when the generator needs nothing.
 * @param struct dense_layer **layer_out
 *   Receives the layer, which dense_layer_destroy() frees, or NULL after a refusal.
 *
 * @return enum dense_status
 *   DENSE_OK, or the answer of one of the two functions.
 */
enum dense_status dense_layer_create_drawn(const struct dense_shape *shape, prng_uniform_function uniform, void *context, struct dense_layer **layer_out);

/**
 * Create a layer whose weights, bias and gradient are all 0, for weights that come from somewhere
 * else.
 *
 * It gives 0 everywhere. Between other layers, a training can't start from here: the weights before
 * it have a gradient of 0. dense_layer_create_drawn() gives a layer for that.
 *
 * @param const struct dense_shape *shape
 *   The two sizes.
 * @param struct dense_layer **layer_out
 *   Receives the layer, which dense_layer_destroy() frees, or NULL after a refusal.
 *
 * @return enum dense_status
 *   DENSE_OK, or why there is no layer: DENSE_BAD_ARGUMENT for a NULL pointer and for a size of 0,
 *   DENSE_TOO_LARGE, or DENSE_NO_MEMORY.
 */
enum dense_status dense_layer_create(const struct dense_shape *shape, struct dense_layer **layer_out);

/**
 * Free a layer, and set the pointer of the program to NULL.
 *
 * @param struct dense_layer **layer
 *   The address of the pointer. NULL is allowed, and so is a pointer that is NULL: nothing happens
 *   then.
 */
void dense_layer_destroy(struct dense_layer **layer);

/**
 * Draw new first weights, and set the bias and the gradient to 0: for another training with the
 * same layer.
 *
 * The weights are uniform in [-1/sqrt(in_features), 1/sqrt(in_features)). This is formula 1 of
 * Glorot and Bengio, which they call a commonly used heuristic. It is not the initialization that
 * they propose, formula 16.
 *
 * @param struct dense_layer *layer
 *   The layer.
 * @param prng_uniform_function uniform
 *   The generator of the program, which gives numbers of 0 or more and less than 1. prng_uniform()
 *   of libprng is one. It is called once for each weight, from the first one on.
 * @param void *context
 *   What the generator gets. It may be NULL when the generator needs nothing.
 *
 * @return enum dense_status
 *   DENSE_OK, DENSE_BAD_ARGUMENT for no layer or no generator, or DENSE_CALLBACK_FAILED. After
 *   that one the weights are 0 too, so no layer has only a part of them.
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot and Bengio, 2010, formula 1.
 */
enum dense_status dense_layer_init(struct dense_layer *layer, prng_uniform_function uniform, void *context);

/**
 * Set a layer back to what dense_layer_create() gave: its weights, its bias and the gradient are 0.
 *
 * @param struct dense_layer *layer
 *   The layer.
 *
 * @return enum dense_status
 *   DENSE_OK, or DENSE_BAD_ARGUMENT for no layer.
 */
enum dense_status dense_layer_reset(struct dense_layer *layer);

/**
 * The arrays of a forward pass, each of them row after row.
 */
struct dense_forward_pass {

  /**
   * The input: row_count rows with in_features numbers each.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * Receives the output: row_count rows with out_features numbers each. It shares no memory with
   * the input.
   *
   * @var double *output.
   */
  double *output;

  /**
   * How many rows there are, at least 1.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Send rows forward through the layer: y = W * x + b for each of them.
 *
 * Formula: output[t][j] = b[j] + sum_i W[j][i] * input[t][i]
 *
 * This is formula 1 of Rumelhart, Hinton and Williams. The bias is there the weight of an extra
 * input that is always 1. Their formula 2, which each output then goes through, isn't part of this
 * layer.
 *
 * Each sum starts at the bias and adds its products one at a time, in the order of the inputs. So a
 * row gives the same bits alone and beside others. An output is -0.0 when its bias and all of its
 * products are.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param const struct dense_forward_pass *pass
 *   The arrays.
 *
 * @return enum dense_status
 *   DENSE_OK, DENSE_BAD_ARGUMENT, or DENSE_TOO_LARGE for a number of rows.
 *
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, Hinton and Williams, 1986, formula 1.
 */
enum dense_status dense_layer_forward(const struct dense_layer *layer, const struct dense_forward_pass *pass);

/**
 * The arrays of a backward pass, each of them row after row.
 */
struct dense_backward_pass {

  /**
   * The input that the forward pass had: row_count rows with in_features numbers each.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The gradient of the loss with respect to the output: row_count rows with out_features numbers
   * each.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * Receives the gradient of the loss with respect to the input: row_count rows with in_features
   * numbers each. NULL skips it, for the first layer of a network, where nobody needs it.
   *
   * @var double *d_input.
   */
  double *d_input;

  /**
   * How many rows there are, at least 1.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Send the gradient of the loss back through the layer, for the rows of a forward pass.
 *
 * Formula: d_b[j] = sum_t d_output[t][j]
 * Formula: d_W[j][i] = sum_t d_output[t][j] * input[t][i]
 * Formula: d_input[t][i] = sum_j W[j][i] * d_output[t][j]
 *
 * The gradient of the weights is formula 6 of Rumelhart, Hinton and Williams, and that of the input
 * is formula 7. The bias has formula 6 with an input of 1.
 *
 * The layer keeps the gradient of its weights and of its bias. They are sums over the rows of this
 * call: what was there before is lost, so nobody has to set it to 0. dense_layer_list_parameters()
 * gives the way to them.
 *
 * Each sum starts at 0.0 and adds its products one at a time, in the order of the rows or of the
 * outputs. So none is -0.0, with the usual rounding to the nearest number.
 *
 * @param struct dense_layer *layer
 *   The layer, which receives the gradient of its parameters.
 * @param const struct dense_backward_pass *pass
 *   The arrays.
 *
 * @return enum dense_status
 *   DENSE_OK, DENSE_BAD_ARGUMENT, or DENSE_TOO_LARGE for a number of rows. After a refusal, the
 *   gradient of the layer is as it was.
 *
 * @see dense_layer_add_backward()
 * @see dense_layer_forward()
 * @see https://doi.org/10.1038/323533a0
 *   Rumelhart, Hinton and Williams, 1986, formulas 6 and 7.
 */
enum dense_status dense_layer_backward(struct dense_layer *layer, const struct dense_backward_pass *pass);

/**
 * Do what dense_layer_backward() does, but add to the gradient of the weights and of the bias that
 * is there, in place of writing a new one.
 *
 * It is for a batch whose rows come in several calls: dense_layer_backward() takes the first rows,
 * and this function each of the later ones. Or this function takes all of them, and
 * parameter_clear_gradient() of libparameter sets the gradient to 0 before. In a new layer it is 0
 * already.
 *
 * Each sum starts at the number that is there. So a batch in several calls gives the same bits as
 * in one, when its rows come in the same order. d_input is written, because each call has rows of
 * its own.
 *
 * @param struct dense_layer *layer
 *   The layer, which receives the gradient of its parameters.
 * @param const struct dense_backward_pass *pass
 *   The arrays.
 *
 * @return enum dense_status
 *   What dense_layer_backward() gives. After a refusal, the gradient of the layer is as it was.
 *
 * @see dense_layer_backward()
 */
enum dense_status dense_layer_add_backward(struct dense_layer *layer, const struct dense_backward_pass *pass);

/**
 * List the parameters of a layer, each with its gradient: "weight", which takes the weight decay,
 * and "bias", which doesn't.
 *
 * @param struct dense_layer *layer
 *   The layer. It isn't const, because whoever has the list can change its values.
 * @param struct parameter_block *blocks_out
 *   Receives the two blocks. NULL, with the room 0, asks only how many there are.
 * @param size_t room
 *   How many blocks the array has room for.
 *
 * @return size_t
 *   How many blocks the list has: 2. It is 0, and the array stays as it is, without a layer and for
 *   an array that is too small.
 */
size_t dense_layer_list_parameters(struct dense_layer *layer, struct parameter_block *blocks_out, size_t room);

/**
 * Give the two sizes of a layer.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 *
 * @return struct dense_shape
 *   The sizes. Both are 0 without a layer.
 */
struct dense_shape dense_layer_shape(const struct dense_layer *layer);

/**
 * Give the weights of a layer, to read them. dense_layer_list_parameters() gives the way to change
 * them, as the block "weight".
 *
 * @param const struct dense_layer *layer
 *   The layer.
 *
 * @return const double*
 *   The weights, out_features rows with in_features numbers each. They belong to the layer. NULL
 *   without a layer.
 */
const double* dense_layer_weights(const struct dense_layer *layer);

/**
 * Give the bias of a layer, to read it. dense_layer_list_parameters() gives the way to change it,
 * as the block "bias".
 *
 * @param const struct dense_layer *layer
 *   The layer.
 *
 * @return const double*
 *   The out_features numbers. They belong to the layer. NULL without a layer.
 */
const double* dense_layer_bias(const struct dense_layer *layer);

#endif // DENSE_H
