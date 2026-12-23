#ifndef UNIT_TEST_CALLBACKS_H
#define UNIT_TEST_CALLBACKS_H

/**
 * Compares one computed value with its expected value and prints the result.
 *
 * The comparison passes when the absolute difference is below the tolerance;
 * it prints the name of the check, the expected value, the computed value and
 * whether it passed, and returns the test exit status.
 *
 * @param const char *name
 *   The name of the check, said in plain words.
 * @param double actual
 *   The computed value.
 * @param double expected
 *   The expected value.
 * @param double tolerance
 *   The largest absolute difference that still passes.
 *
 * @return int
 *   Returns EXIT_SUCCESS when the check passes, otherwise EXIT_FAILURE.
 */
int unit_test_value(const char *name, double actual, double expected, double tolerance);

/**
 * Compares every value of two arrays and prints the first failure.
 *
 * The check passes when every pair of values agrees within the tolerance, so
 * a value that is "not a number" fails. On failure it prints the index, the
 * expected value and the computed value of the first pair that disagrees, and
 * returns the test exit status.
 *
 * @param const char *name
 *   The name of the check, said in plain words.
 * @param const double *actual
 *   The computed values.
 * @param const double *expected
 *   The expected values.
 * @param int count
 *   The number of values in both arrays.
 * @param double tolerance
 *   The largest absolute difference that still passes.
 *
 * @return int
 *   Returns EXIT_SUCCESS when every pair passes, otherwise EXIT_FAILURE.
 */
int unit_test_array(const char *name, const double *actual, const double *expected, int count, double tolerance);

/**
 * Compares the bytes of every value of two arrays and prints the result.
 *
 * The check passes only when every pair of values is bit-identical, which is
 * what the library's determinism needs: the same generator sequence and the
 * same input must give the same bytes. So 0.0 and -0.0 are different here. On
 * failure it prints the index, the two values and returns the test exit
 * status.
 *
 * @param const char *name
 *   The name of the check, said in plain words.
 * @param const double *first
 *   The first set of values.
 * @param const double *second
 *   The second set of values.
 * @param int count
 *   The number of values in both arrays.
 *
 * @return int
 *   Returns EXIT_SUCCESS when every pair is identical, otherwise
 *   EXIT_FAILURE.
 */
int unit_test_identical(const char *name, const double *first, const double *second, int count);

#endif // UNIT_TEST_CALLBACKS_H
