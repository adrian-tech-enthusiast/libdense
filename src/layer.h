/**
 * @file layer.h
 * @brief What a layer holds, and what the other files ask about its size.
 *
 * Only the library itself sees it.
 */

#ifndef LAYER_H
#define LAYER_H

#include <stddef.h>
#include <stdint.h>
#include "../include/dense.h"

/**
 * The largest number of values that an array can have: a size_t holds its size.
 */
#define DENSE_MOST_VALUES (SIZE_MAX / sizeof(double))

/**
 * A dense layer.
 */
struct dense_layer {

  /**
   * The number of input features.
   *
   * @var int in_features.
   */
  int in_features;

  /**
   * The number of output features.
   *
   * @var int out_features.
   */
  int out_features;

  /**
   * The largest number of rows for one pass: a size_t can hold the size of their inputs and
   * of their outputs.
   *
   * @var size_t most_rows.
   */
  size_t most_rows;

  /**
   * The weights, out_features x in_features, row-major.
   *
   * @var double *weights.
   */
  double *weights;

  /**
   * The bias, one value per output feature.
   *
   * @var double *bias.
   */
  double *bias;
};

/**
 * Tell whether a pass over this number of rows is possible.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 * @param int rows
 *   The number of rows.
 *
 * @return int
 *   1 when it is from 1 to the largest number of the layer; otherwise 0.
 */
int dense_internal_can_take_rows(const struct dense_layer *layer, int rows);

/**
 * Count the weights of a layer.
 *
 * @param const struct dense_layer *layer
 *   The dense layer.
 *
 * @return size_t
 *   One weight for each pair of an input and an output.
 */
size_t dense_internal_weight_count(const struct dense_layer *layer);

#endif // LAYER_H
