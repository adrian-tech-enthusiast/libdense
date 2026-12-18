#ifndef DENSE_UNIT_TESTS_H
#define DENSE_UNIT_TESTS_H

/**
 * Runs the unit tests of the dense layer.
 *
 * The tests cover the layer's create and validation, the forward pass with
 * hand-computed known answers, the init drawing from the caller's generator,
 * the backward pass with hand-computed gradients and with finite differences
 * of the sum of the outputs, the rows forward and backward with
 * hand-computed known answers, finite differences, the weight and bias
 * gradients with and without the input gradient, their argument validation,
 * and the determinism of the same generator sequence.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
int run_dense_unit_tests(void);

#endif // DENSE_UNIT_TESTS_H
