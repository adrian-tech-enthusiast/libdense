#ifndef ROWS_UNIT_TESTS_H
#define ROWS_UNIT_TESTS_H

/**
 * Checks the functions that calculate several sums at once: every result must be the same,
 * bit for bit, as that of plain loops that calculate one sum after the other.
 *
 * @return int
 *   EXIT_SUCCESS when every check passes, otherwise EXIT_FAILURE.
 */
int run_rows_unit_tests(void);

#endif // ROWS_UNIT_TESTS_H
