#ifndef UNIT_TEST_GENERATORS_H
#define UNIT_TEST_GENERATORS_H

/**
 * A deterministic stand-in for the caller's generator.
 *
 * It returns the fixed sequence of values it holds, in order, wrapping
 * around when the sequence runs out, and counts how many draws were made,
 * so a test can assert the library drew exactly what it should, and only
 * from the generator the caller passed.
 */
struct unit_test_generator {

  /**
   * The fixed sequence of values in [0, 1).
   *
   * @var const double *values.
   */
  const double *values;

  /**
   * The number of values in the sequence.
   *
   * @var int value_count.
   */
  int value_count;

  /**
   * How many draws were made from the generator.
   *
   * @var int draw_count.
   */
  int draw_count;
};

/**
 * Set a generator up with the fixed sequence to return.
 *
 * @param struct unit_test_generator *generator
 *   The generator to set up.
 * @param const double *values
 *   The fixed sequence of values in [0, 1).
 * @param int value_count
 *   The number of values in the sequence; must be positive.
 */
void unit_test_generator_init(struct unit_test_generator *generator, const double *values, int value_count);

/**
 * The generator's uniform function: the next value of the fixed sequence.
 *
 * It returns values[draw_count % value_count] and counts the draw, so the
 * sequence wraps around when it runs out. It is the function the tests pass
 * to the library's init functions in place of a real generator.
 *
 * @param void *state
 *   The generator itself, cast to void*.
 *
 * @return double
 *   The next value of the fixed sequence, in [0, 1).
 */
double unit_test_stub_uniform(void *state);

#endif // UNIT_TEST_GENERATORS_H
