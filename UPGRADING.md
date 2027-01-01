# Upgrading libdense

What a program has to change for each new major version of libdense, with the newest first.

## From version 4 to version 5

The compiler reports each call that has to change, apart from the ones in the next table. The
weights, the outputs and the gradients have the same bits as before.

| Version 4 | Version 5 |
|---|---|
| `layer = dense_layer_create(in, out);`, and the look at `NULL` | `status = dense_layer_create(&shape, &layer);`, with `struct dense_shape shape = {.in_features = in, .out_features = out};` |
| `dense_layer_destroy(layer);` | `dense_layer_destroy(&layer);`, which sets `layer` to `NULL` |
| `dense_layer_forward(layer, input, output)` | `dense_layer_forward(layer, &pass)`, with `struct dense_forward_pass pass = {.input = input, .output = output, .row_count = 1};` |
| `dense_layer_forward_rows(layer, input, output, rows)` | the same, with `.row_count = rows` |
| `dense_layer_backward_rows(layer, &pass, rows)` | `dense_layer_backward(layer, &pass)`, with `.row_count = rows` in the pass |
| `.d_weight` and `.d_bias` in the pass | nothing: the layer has both arrays itself, and the list of its parameters gives them |
| `dense_layer_weights(layer)` and `dense_layer_bias(layer)`, to change them | the block `weight` and the block `bias` of `dense_layer_list_parameters(layer, blocks, 2)`. The two functions give a `const double *` now, also for a layer that is `const` |
| `dense_layer_in_features(layer)` and `dense_layer_out_features(layer)` | `dense_layer_shape(layer)`, with both as a `size_t` |
| a generator that always gives 0.5, to set the weights to 0 | `dense_layer_reset(layer)` |
| `dense_uniform_function` | `prng_uniform_function` of libprng, which is the same type. With a generator of libprng, `prng_uniform` and `&prng` are enough |
| `-ldense -lallocator -lm` | `-ldense -lparameter -lprng -lallocator -lm` |

**Look at these yourself,** because the compiler says nothing:

| Call | Version 4 | Version 5 |
|---|---|---|
| `dense_layer_backward(layer, &pass)` for a single row | had no number of rows | needs `.row_count = 1`; without it, the status is `DENSE_BAD_ARGUMENT` |
| a comparison of an answer with 1 | found each refusal | finds only `DENSE_BAD_ARGUMENT`. Compare with `DENSE_OK` |
| two threads that train one layer | worked, each with gradients of its own | mix their gradients, which stand in the layer now. Give each thread a layer |
| `dense_layer_init()` | left the gradients alone, which were the program's | sets the gradient of the layer to 0 too |

`-Wmissing-field-initializers`, which is part of `-Wextra`, doesn't report a pass without its
`.row_count` either, because its fields have names. The first call does, with its status.

Build your program again, also when it calls nothing that has changed: it asks for the file
`libdense.so.5` then, and one that was built with version 5 never starts with another main version.

Version 5 needs version 4 of [liballocator](https://github.com/adrian-tech-enthusiast/liballocator),
version 4 of [libprng](https://github.com/adrian-tech-enthusiast/libprng) and
version 1 of [libparameter](https://github.com/adrian-tech-enthusiast/libparameter).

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
