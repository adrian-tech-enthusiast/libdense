## LibDense: A Small C Library for the Fully Connected (Dense) Layer.

`LibDense` gives neural networks the fully connected layer: an output vector `y = W x + b` from the layer's weights and bias, with the gradients of the input, the weights and the bias for training. The layer is a small library of its own, with known values and gradient checks: its tests pin the forward and backward passes against hand-computed answers and against finite differences.

### Key Features

- **Double precision**: the canonical numeric type is `double` throughout.
- **Known values and gradient checks**: the forward pass has hand-computed known answers, and the backward pass is checked against central finite differences of the sum of the outputs.
- **Caller-supplied randomness**: `dense_layer_init` draws the weights from the caller's uniform function; the library keeps no global state, so the same generator sequence gives the same weights, bit-identical.
- **Row passes**: `dense_layer_forward_rows` and `dense_layer_backward_rows` run the layer over each row of a row-major block; the backward rows overwrite the weight and bias gradients with the sums over the rows, and a NULL input-gradient buffer skips the input gradient.

### Prerequisites

Ensure you have a C compiler installed on your system, such as `gcc` or `clang`.

### Installation

To make sure you obtain the most updated stable version of the
[shared library](https://en.wikipedia.org/wiki/Library_(computing)#Shared_libraries)
(a .so in Unix/Linux), download it from its
[official GitHub repository](https://github.com/adrian-tech-enthusiast/libdense).

First, confirm the latest version available in its
[releases page](https://github.com/adrian-tech-enthusiast/libdense/releases). At
the time of this writing, the most current stable version is `1.0.0`, the first
release.

1. The following command will download the `1.0.0` release and save the shared
   library file at /usr/local/lib/libdense.so, which will make this library
   globally accessible to clients:

    ```bash
    sudo curl -L "https://github.com/adrian-tech-enthusiast/libdense/releases/download/v1.0.0/libdense.so" -o /usr/local/lib/libdense.so
    ```

2. Next, we need to tell the loader it is available for use, so let us update
   the cache, invoking the `ldconfig` utility, which configures the system's
   dynamic loader. This configuration ensures that the loader will find the
   newly published library:

    ```bash
    sudo ldconfig;
    ```

   That should create a link to our shared library and update the cache so it
   is available for immediate use. To verify you can run:

    ```bash
    ldconfig -p | grep dense
    ```

3. Copy the library header file (`dense.h`) to where it can be included in one
   of the C compiler's search paths. Typical locations are `/usr/include` and
   `/usr/local/include`:

    ```bash
    sudo curl -L "https://raw.githubusercontent.com/adrian-tech-enthusiast/libdense/v1.0.0/include/dense.h" -o /usr/local/include/dense.h;
    ```

   This allows the library header file to be included in your C project as
   follows:

    ```c
    #include <dense.h> /* LibDense functions */
    ```

   Without this `#include`, the compiler would complain about missing
   declarations for the functions LibDense provides.

4. Finally, in order to compile your code with the library, add the link flag
   to the library during the compilation of your C project:

    ```bash
    gcc -o my_program my_program.c -ldense
    ```

The release also attaches the static library `libdense.a`, built for the same
portable CPU target; link it directly if you prefer static linking:

```bash
gcc -o my_program my_program.c libdense.a
```

### Example Usage

##### A Layer, Its Initialization, and One Row Through It

```c
#include <dense.h>
#include <stdio.h>
#include <stdlib.h>

// The example's uniform source: a small deterministic generator, so the
// example prints the same numbers on every machine.
struct example_state {
  unsigned long long state;
};

// The example's uniform function, the caller-supplied source the layer's
// init draws from.
double example_uniform(void *user_state);

double example_uniform(void *user_state) {
  struct example_state *state = (struct example_state *)user_state;
  state->state = state->state * 6364136223846793005ULL + 1442695040888963407ULL;
  double mantissa = (double)(state->state >> 11);
  return mantissa / 9007199254740992.0;
}

int main(void) {
  // A layer with two inputs and two outputs.
  struct dense_layer *layer = dense_layer_create(2, 2);
  if (layer == NULL) {
    fprintf(stderr, "Failed to create the dense layer.\n");
    return EXIT_FAILURE;
  }

  // Initialize its weights from the example's generator; the bias starts
  // at zero.
  struct example_state state;
  state.state = 42;
  if (dense_layer_init(layer, example_uniform, &state) != 0) {
    fprintf(stderr, "Failed to initialize the dense layer.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }

  // Run one row through the layer: y = W x + b.
  const double input[] = {1.0, 2.0};
  double output[2];
  if (dense_layer_forward(layer, input, output) != 0) {
    fprintf(stderr, "Failed to run the forward pass.\n");
    dense_layer_destroy(layer);
    return EXIT_FAILURE;
  }
  printf("output: %.6f %.6f\n", output[0], output[1]);

  // The layer is no longer needed.
  dense_layer_destroy(layer);
  return EXIT_SUCCESS;
}
```

##### Compiling the Code

To compile your program, you might use a command like this, depending on your
setup:

```bash
gcc -o my_program my_program.c -ldense
```

Replace `my_program.c` with the name of your source file. Make sure that
libdense is correctly linked (see Installation).

### API

| Function | Description |
|---|---|
| `struct dense_layer *dense_layer_create(int in_features, int out_features)` | Creates a layer with the given shape, weights and bias zero-filled; NULL on failure. |
| `void dense_layer_destroy(struct dense_layer *layer)` | Frees a layer; NULL does nothing. |
| `int dense_layer_init(struct dense_layer *layer, double (*uniform)(void *state), void *state)` | Draws the weights uniform in `[-1/sqrt(in_features), 1/sqrt(in_features)]` from the caller's generator and zeroes the bias; 0 on success, 1 on error. |
| `int dense_layer_forward(struct dense_layer *layer, const double *input, double *output)` | The forward pass `y = W x + b`; 0 on success, 1 on error. |
| `int dense_layer_backward(struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias)` | The gradients of the input, the weights and the bias; 0 on success, 1 on error. |
| `int dense_layer_forward_rows(struct dense_layer *layer, const double *input, double *output, int rows)` | The forward pass over each of the `rows` rows of a row-major block; 0 on success, 1 on error. |
| `int dense_layer_backward_rows(struct dense_layer *layer, const double *input, const double *d_output, double *d_input, double *d_weight, double *d_bias, int rows)` | The gradients summed over the rows, each sum starting at 0.0; a NULL `d_input` skips the input gradient; 0 on success, 1 on error. |
| `double *dense_layer_weights(struct dense_layer *layer)` | The `out_features x in_features` row-major weights; NULL for a NULL layer. |
| `double *dense_layer_bias(struct dense_layer *layer)` | The `out_features` bias values; NULL for a NULL layer. |

The layer's shape and parameters are public: `struct dense_layer` holds
`in_features`, `out_features`, the `out_features x in_features` row-major
`weights` and the `bias`. Dependents read and write the parameter values
through the accessors above.

### Contributions

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any
contributions you make are greatly appreciated.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### License

This library is under all rights reserved: no license to use, copy, modify,
merge, publish or distribute it, in whole or in part, is granted, except under
a separate written agreement with the copyright holder. See the LICENSE file
for details.

### Contact

Mr. Adrián Morelos - adrian.tech.enthusiast@gmail.com
