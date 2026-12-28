/**
 * @file rows_unit_tests.h
 * @brief The tests that compare the functions for several rows with plain loops, bit for bit.
 */

#ifndef ROWS_UNIT_TESTS_H
#define ROWS_UNIT_TESTS_H

/**
 * Check the functions that calculate several sums at once: every result must be the same,
 * bit for bit, as that of plain loops that calculate one sum after the other.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_rows_unit_tests(void);

#endif // ROWS_UNIT_TESTS_H
