# Why we changed the multiplication setting before testing

Our first arithmetic check stopped before any candidate read a passage. A `float32` output did not guarantee a full-precision multiplication. On this Mac, MLX 0.33.0 reported NAX support. With the default setting, multiplying a row containing one `1` and otherwise zeros by a matrix containing `1 + 2⁻¹²` returned `1 + 2⁻¹²` for one row and `1` for seven identical rows. Setting `MLX_ENABLE_TF32=0` in a fresh process preserved that increment for both shapes. See [MLX on precision](https://github.com/ml-explore/mlx/blob/v0.33.0/docs/src/usage/precision.rst).

We measured the differences against the mean of the three original products calculated by direct summation in float64. The seven inputs were two coordinate vectors and five dense vectors. The factors, input, scale and tolerances stayed the same in every run. An element failed if its absolute error exceeded 0.000002 plus 0.00002 times the absolute reference value.

| Multiplication | Query values over tolerance /57,344 | Value entries over tolerance /7,168 |
| --- | ---: | ---: |
| GPU, TF32 enabled | 55,876 | 6,846 |
| GPU, TF32 disabled | 0 | 0 |
| MLX CPU, float32 | 45 | 4 |
| GPU, explicit multiply and sum | 0 | 0 |
| Combined factors in float64 | 0 | 0 |

NumPy 2.2.6 with Accelerate also warned about division by zero, overflow and invalid values. This happened even on finite all-ones inputs whose products were exact. For these matrices, a second float64 calculation without BLAS and direct scalar sums confirmed the references. The maximum absolute errors in full-precision GPU multiplication were 0.000001863 for queries and 0.000001531 for values. Deliberately swapping the right factors between replicas still failed the check.

The same GPU multiplication still missed tolerance on four of 3,465,216 query values from a real 423-token prompt. Before scoring the candidate, we switched only the adapter’s two small products to CPU float64 accumulation. The factors and returned update remain float32. The layer still casts the update to the input precision before adding it to the frozen projection. Reference checks now sum the three products independently with NumPy `einsum`. This implementation passed the original seven-row check and the full-prompt and single-token checks on two different input lengths. We never changed a tolerance or chose arithmetic based on task scores.

Set `MLX_ENABLE_TF32=0` for the combined reader. The original reader under this setting reproduced all 96 saved development responses exactly. The three source fits keep their original arithmetic. The CPU accumulation can cost extra work. This experiment doesn't measure speed or guarantee identical logits across machines.
