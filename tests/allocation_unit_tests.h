/**
 * @file allocation_unit_tests.h
 * @brief The tests in which memory is missing.
 */

#ifndef ALLOCATION_UNIT_TESTS_H
#define ALLOCATION_UNIT_TESTS_H

/**
 * Let each request for memory of a layer fail.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_allocation_unit_tests(void);

#endif // ALLOCATION_UNIT_TESTS_H
