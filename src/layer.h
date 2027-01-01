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
 * @file layer.h
 * @brief What a layer consists of, how many rows it takes, and which parameters it has.
 *
 * Only the library itself and its tests see it.
 */

#ifndef LAYER_H
#define LAYER_H

#include <stddef.h>
#include <parameter.h>
#include "../include/dense.h"

/**
 * A layer. It owns its four arrays.
 */
struct dense_layer {

  /**
   * The two sizes, both at least 1.
   *
   * @var struct dense_shape shape.
   */
  struct dense_shape shape;

  /**
   * How many weights there are: in_features * out_features.
   *
   * @var size_t weight_count.
   */
  size_t weight_count;

  /**
   * The largest number of rows for one pass. It is kept, because a division in each call would take
   * longer than a small pass.
   *
   * @var size_t most_rows.
   */
  size_t most_rows;

  /**
   * The weights, out_features rows with in_features numbers each.
   *
   * @var double *weights.
   */
  double *weights;

  /**
   * The bias, one number for each output.
   *
   * @var double *bias.
   */
  double *bias;

  /**
   * The gradient of the weights, in the order of the weights.
   *
   * @var double *weight_gradient.
   */
  double *weight_gradient;

  /**
   * The gradient of the bias.
   *
   * @var double *bias_gradient.
   */
  double *bias_gradient;
};

/**
 * Tell whether a pass can have so many rows.
 *
 * @param const struct dense_layer *layer
 *   The layer.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return enum dense_status
 *   DENSE_OK, DENSE_BAD_ARGUMENT for no row, or DENSE_TOO_LARGE.
 */
enum dense_status dense_internal_check_rows(const struct dense_layer *layer, size_t row_count);

/**
 * Add the parameters of a layer to a list. The test of the library gives this function to
 * parameter_check_collection().
 *
 * @param struct parameter_collector *collector
 *   Receives the two blocks.
 * @param void *context
 *   The layer.
 */
void dense_internal_collect_parameters(struct parameter_collector *collector, void *context);

#endif // LAYER_H
