/**
 * @file layer_init.c
 * @brief The first weights of a layer, from the random numbers of the program.
 */

#include <math.h>
#include <stddef.h>
#include "../include/dense.h"
#include "layer.h"

/**
 * Draw every weight uniform in [-bound, bound], where bound is one over the square root of
 * the fan-in, the number of input features: Glorot and Bengio, formula 1.
 *
 * @param struct dense_layer *layer
 *   The dense layer.
 * @param dense_uniform_function uniform
 *   The caller's generator, with numbers in [0, 1).
 * @param void *state
 *   What the generator gets.
 *
 * @return int
 *   0 when every weight is drawn; 1 when the generator gives another number. The weights
 *   before it are drawn then.
 */
static int draw_weights(struct dense_layer *layer, dense_uniform_function uniform, void *state) {
  double bound = 1.0 / sqrt((double)layer->in_features);
  size_t weight_count = dense_internal_weight_count(layer);
  for (size_t i = 0; i < weight_count; i++) {
    double draw = uniform(state);
    // It asks what is right, so NaN is refused too.
    int is_draw_allowed = draw >= 0.0 && draw < 1.0;
    if (is_draw_allowed == 0) {
      return 1;
    }
    layer->weights[i] = -bound + draw * 2.0 * bound;
  }
  return 0;
}

/**
 * Set some values to 0.
 *
 * @param double *values
 *   The values.
 * @param size_t count
 *   The number of values.
 */
static void set_to_zero(double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] = 0.0;
  }
}

/** {@inheritdoc} */
int dense_layer_init(struct dense_layer *layer, dense_uniform_function uniform, void *state) {
  if (layer == NULL || uniform == NULL) {
    return 1;
  }
  set_to_zero(layer->bias, (size_t)layer->out_features);
  int status = draw_weights(layer, uniform, state);
  if (status != 0) {
    // No layer is left with a part of its weights drawn.
    size_t weight_count = dense_internal_weight_count(layer);
    set_to_zero(layer->weights, weight_count);
  }
  return status;
}
