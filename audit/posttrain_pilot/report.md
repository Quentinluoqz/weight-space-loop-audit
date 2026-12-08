# From pretraining to post-training: how does the L15/L19 repetition-direction write change?

The hand-derived directions `u15` and `u19`, estimated on math-practice samples from the post-trained model, are held fixed, and the official pretrained base and the post-trained model are compared along the same coordinates. The two endpoints already have highly similar MLP write weights: the full-MLP projection vectors of L15 and L19 both have cosine about 0.997, and all 64 hand_a6 columns are above 0.9997. The data support that these layers already had the weight structure to write along this direction when pretraining ended. At which training stage the looping behaviour first appears remains open. [Pretrained base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) · [Post-trained weights](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

## Comparing the two endpoints

For each matrix W that writes back to the residual stream, compute the row vector p = uᵀW. The table gives the L2 norm of p, the norm of the displacement, and the cosine between the two endpoints' p. MLP column indices are fixed across endpoints; Astra's 64 columns and hand_a6's 64 columns are listed separately. The L15 attention output has 8 heads; Head 7 is the last head (0-based), using columns 1792–2047 of the output projection.

| Matrix and direction | Pretrained ‖p‖ | Post-trained ‖p‖ | ‖p_post − p_pre‖ | Endpoint cosine |
|---|---:|---:|---:|---:|
| L15 MLP, all 3584 columns, u15 | 0.64338 | 0.64196 | 0.04909 | 0.99708 |
| L15 MLP, Astra 64 columns, u15 | 0.30320 | 0.30135 | 0.00789 | 0.99968 |
| L15 MLP, hand_a6 64 columns, u15 | 0.28398 | 0.28230 | 0.00620 | 0.99978 |
| L19 MLP, all 3584 columns, u19 | 0.70595 | 0.70514 | 0.05333 | 0.99714 |
| L19 MLP, Astra 64 columns, u19 | 0.27488 | 0.27520 | 0.00626 | 0.99974 |
| L19 MLP, hand_a6 64 columns, u19 | 0.33024 | 0.33050 | 0.00705 | 0.99977 |
| L15 Head 7, u15 | 0.30386 | 0.30151 | 0.01568 | 0.99869 |
| L15 Head 7, u19 | 0.35691 | 0.35340 | 0.01623 | 0.99900 |

64 columns are only 1.79% of the MLP width. With the whole layer's squared projection norm as the denominator, the hand_a6 columns already account for 19.48% (L15) and 21.88% (L19) at the pretrained endpoint, and 19.34% and 21.97% at the post-trained endpoint. Astra's 64 columns account for 22.21% and 15.16% at the pretrained endpoint. These shares measure how concentrated the static weights are on particular columns; the actual write to the residual stream still depends on the input activations.

A streaming per-tensor subtraction covers the 488 tensors whose names, shapes and dtypes match one-to-one across the two checkpoints. 318 tensors changed, and over all tensors flattened, ‖ΔW‖ / ‖W_pre‖ is 2.832%. For the MLP and attention residual-write matrices of all 24 language layers, projections along both directions were also computed. Relative to the theoretical RMS for random unit directions in 1024 dimensions, the post-training displacement of the L15/L19 full MLP along its own hand-derived direction is 1.06× and 1.07×, and L15 Head 7 along the two directions is 1.24× and 1.28×. These are normalized magnitudes; both the directions and the column sets were chosen using the post-trained model, so no significance claim can be made from them. [Per-tensor displacement](tensor_norms.csv) · [All write matrices and attention heads](projections.csv) · [Per-column signed projections](mlp_columns.csv)

## Signed displacement at fixed activations

Both endpoints' weights are applied to the same MLP inputs cached from the **post-trained model**, measuring uᵀ(W_post − W_pre)ā. On 71 held-out rep windows, the full-MLP means are +0.00080 (L15) and +0.01088 (L19). Restricted to hand_a6's 64 columns they are −0.00183 and +0.00118. This substitution only estimates the direct contribution of the weight change at fixed inputs. Whether the pretrained model's own neurons fire on the same prefixes, and when during training a representation separating rep from prod forms, still require context-matched forward measurements or intermediate checkpoints. [Grouped measurements](fixed_activation.csv) · [Versions and hashes](sources.json) · [Script](analyze.py)

## Empirical percentiles in three null distributions

Random directions also show very high endpoint cosines for the full MLP. The random medians for L15 and L19 are 0.995924 and 0.995722; the measured hand-derived directions exceed all 1,000 random directions in both layers. Head 7's cosine along u15 is at the 98.9th percentile, and along u19 it exceeds every draw.

| Matrix and direction | Measured cosine | Middle 95% of random directions | Measured percentile | Random ≥ measured |
|---|---:|---:|---:|---:|
| L15 full MLP, u15 | 0.997085 | 0.995514–0.996295 | 100.0 | 0/1,000 |
| L19 full MLP, u19 | 0.997144 | 0.995275–0.996091 | 100.0 | 0/1,000 |
| L15 Head 7, u15 | 0.998689 | 0.997380–0.998581 | 98.9 | 11/1,000 |
| L15 Head 7, u19 | 0.999004 | 0.997380–0.998581 | 100.0 | 0/1,000 |

For DM-Edit's 64 columns, both controls below use the sum of squared projections over all 3,584 columns of the same layer as the energy denominator at each endpoint. With u fixed and columns chosen at random, the median pretrained energy share per layer is about 1.6%. Letting each random direction pick its own 64 largest |p_post| raises the median to 14.72% (L15) and 13.70% (L19). This control explains a sizeable part of the energy concentration; DM-Edit's 19.48% and 21.88% still exceed all 1,000 draws.

| Layer | DM-Edit metric | Measured | Fixed u, random 64 columns: percentile | Random u, own top-64: percentile | Own top-64 null median |
|---|---|---:|---:|---:|---:|
| L15 | Cosine | 0.999778 | 100.0 | 99.9 | 0.999540 |
| L19 | Cosine | 0.999772 | 100.0 | 100.0 | 0.999463 |
| L15 | Pretrained energy share | 19.48% | 100.0 | 100.0 | 14.72% |
| L19 | Pretrained energy share | 21.88% | 100.0 | 100.0 | 13.70% |
| L15 | Post-trained energy share | 19.34% | 100.0 | 100.0 | 14.76% |
| L19 | Post-trained energy share | 21.97% | 100.0 | 100.0 | 13.83% |

DM-Edit's actual column-selection rule also uses rep activations. To align the selection rule exactly, the measured u also re-selects 64 columns by the same |p_post| criterion. The L15/L19 pretrained energy shares are then 35.00% and 29.38%, both above every matched draw, with cosines at the 99.1st and 100.0th percentiles. Astra's original 64 columns behave differently under the matched control: cosines at the 92.9th and 100.0th percentiles, pretrained energy shares at the 100.0th and 98.4th.

Each of the three controls uses 1,000 draws with NumPy seed 0. Random directions are 1,024-dimensional standard Gaussian vectors normalized row by row; each draw uses the same direction and column set at both training endpoints. Random column sets for a fixed direction are drawn uniformly without replacement within each draw. Matched selection ranks columns by the absolute post-trained projection of that draw's random direction. The empirical percentile is the share of the null distribution less than or equal to the measured value. The 100th percentile means no draw reached the measured value; the add-one one-sided Monte Carlo tail probability is then 1/1,001. These percentiles locate the static weights against these references; when the looping behaviour appears still needs behavioural evidence. [All measured values, percentiles and tail counts](null_percentiles.csv) · [Per-draw values](null_draws.csv)
