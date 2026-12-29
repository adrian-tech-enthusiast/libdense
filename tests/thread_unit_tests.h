/**
 * @file thread_unit_tests.h
 * @brief The test of several threads with one layer.
 */

#ifndef THREAD_UNIT_TESTS_H
#define THREAD_UNIT_TESTS_H

/**
 * Let two threads use one layer at the same time.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_thread_unit_tests(void);

#endif // THREAD_UNIT_TESTS_H
