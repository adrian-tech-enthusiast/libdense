# Upgrading libdense

What a program has to change for each new major version of libdense, with the newest first.

## From version 3 to version 4

The compiler reports both changes. No result has changed.

| Version 3 | Version 4 |
|---|---|
| `dense_add_products(&products, sums, width)`, with `struct dense_products` | `num_add_multiples(&multiples, sums, width)` from libnum 1.8.0, with `struct num_multiples`. It has the same fields, and `row_count` in place of `count` |
| `dense_layer_weights()` and `dense_layer_bias()` take a `const` layer | they take a layer that isn't `const`, because a program can change its weights through the result |

`num_add_multiples()` doesn't check its arguments. What `dense_add_products()` refused is now up to
the program: a missing array, sums that share memory with the rows or the factors, a distance of 0
that somebody forgot to set, and more rows than a `size_t` can hold the size of.

## From version 2 to version 3

The compiler reports each use of a name that is gone, and each call with other arguments.

| Version 2 | Version 3 |
|---|---|
| `dense_layer_backward(layer, input, d_output, d_input, d_weight, d_bias)` | `dense_layer_backward(layer, &pass)`, with `struct dense_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_weight = d_weight, .d_bias = d_bias};` |
| `dense_layer_backward_rows(layer, input, d_output, d_input, d_weight, d_bias, rows)` | `dense_layer_backward_rows(layer, &pass, rows)`, with the same struct |
| `layer->in_features`, `layer->out_features` | `dense_layer_in_features(layer)`, `dense_layer_out_features(layer)` |
| `layer->weights`, `layer->bias` | `dense_layer_weights(layer)`, `dense_layer_bias(layer)` |

These calls compile as before, and answer otherwise:

| Call | Version 2 | Version 3 |
|---|---|---|
| a pass, or `dense_add_products()`, that writes an array which shares memory with another one | returned 0, mostly with wrong numbers | returns 1, and writes nothing |
| `dense_add_products()` with sums that stand between two rows or between two factors | returned 0, with the right sums | returns 1, and writes nothing |
| `dense_add_products()` with a step of 0 | took the first row or the first factor again and again | returns 1, and writes nothing |
| `dense_layer_init()` with a generator that gives 1, NaN, or another number outside of `[0, 1)` | wrote what came of it | returns 1, and all parameters are 0 |
| `dense_layer_backward()` with `NULL` for `d_input` | returned 1 | skips this gradient, as `dense_layer_backward_rows()` does |
| `dense_layer_backward()` where a gradient was `-0.0` | gave `-0.0` | gives `0.0`. All other results have the same bits |

**One row at a time takes longer in a small layer,** because each call looks at its arrays first.
Give many rows to one call of `dense_layer_forward_rows()` or `dense_layer_backward_rows()`.

Version 3 needs liballocator 3.2.1 or later.
