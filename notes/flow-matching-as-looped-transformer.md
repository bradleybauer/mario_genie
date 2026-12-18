# Flow Matching as a Looped Transformer

With a fixed iteration count, an Euler ODE sampler for a flow-matching model can be viewed as an unrolled recurrent transformer. The hidden state of the loop is the current latent sample, and the transformer supplies the learned vector field used by the solver update.


## 1. Linear Flow Matching

For the linear flow-matching setup used by the latent DiT, the noisy point is sampled along the straight path between clean latent data and Gaussian noise:

$$
x_t = (1 - t)x_0 + t\epsilon
$$

The target velocity along this path is:

$$
v^*(x_t, t) = \frac{d x_t}{d t} = \epsilon - x_0
$$

A transformer is trained to predict the conditional velocity field:

$$
v_\theta(x_t, t, c)
$$

where $c$ is the conditioning context, such as past latents, actions, memory tokens, RAM tokens, or other state information.


## 2. Euler Sampling

Sampling backward from noise to data with an explicit Euler step gives:

$$
x_{k-1} = x_k - \Delta t_k\, v_\theta(x_k, t_k, c)
$$

For a fixed number of steps $N$, the sampler is:

```text
x_N = noise

for k = N, N - 1, ..., 1:
    velocity_k = Transformer_theta(x_k, timestep=t_k, context=c)
    x_{k-1} = x_k - dt_k * velocity_k

return x_0
```

This is already a looped transformer. The transformer is called repeatedly with shared weights, the timestep embedding tells it which solver iteration it is performing, and the latent state is updated by a residual rule supplied by the ODE solver.


## 3. Recurrent Transformer Form

Define the loop hidden state as:

$$
h_k = x_k
$$

Let the transformer output be the state update direction:

$$
\Delta h_k = T_\theta(h_k, t_k, c)
$$

Then Euler sampling is exactly:

$$
h_{k-1} = h_k - \Delta t_k\, \Delta h_k
$$

or equivalently:

$$
h_{k-1} = h_k - \Delta t_k\, T_\theta(h_k, t_k, c)
$$

So the ODE sampler is a recurrent residual transformer block whose residual scale is controlled by the numerical step size.


## 4. Fixed-Step Unrolled Network

If $N$ is fixed, the loop can be unrolled into a finite-depth network:

$$
h_0 =
\left(I - \Delta t_1 T_\theta(\cdot, t_1, c)\right)
\circ
\left(I - \Delta t_2 T_\theta(\cdot, t_2, c)\right)
\circ
\cdots
\circ
\left(I - \Delta t_N T_\theta(\cdot, t_N, c)\right)
(h_N)
$$

This makes the relationship to a transformer stack explicit. A normal transformer stack applies a sequence of residual blocks. The Euler sampler applies the same transformer repeatedly as a residual block, with different timestep embeddings and solver step sizes.


## 5. Training Loss With Per-Iteration Regularization

The usual flow-matching objective samples a random timestep and trains the velocity field directly:

$$
\mathcal{L}_{FM}
=
\mathbb{E}_{x_0, \epsilon, t}
\left[
\left\|
v_\theta(x_t, t, c) - (\epsilon - x_0)
\right\|^2
\right]
$$

For a fixed $N$-step loop, the same idea can be written as an unrolled objective with losses and regularization at each iteration:

$$
\mathcal{L}
=
\sum_{k=1}^{N}
\lambda_k
\left\|
v_\theta(x_k, t_k, c) - v_k^*
\right\|^2
+
\sum_{k=1}^{N}
\beta_k R_k
$$

The regularization terms $R_k$ are training-only. At inference time, the sampler keeps only the Euler update.


## 6. Example Regularizers

A velocity norm penalty discourages extreme update directions:

$$
R_k^{\mathrm{norm}} = \left\|v_\theta(x_k, t_k, c)\right\|^2
$$

A trajectory smoothness penalty encourages neighboring solver steps to predict compatible vector fields:

$$
R_k^{\mathrm{smooth}}
=
\left\|
v_\theta(x_k, t_k, c)
-
v_\theta(x_{k+1}, t_{k+1}, c)
\right\|^2
$$

For the linear path, a predicted clean latent can be recovered from the current point and predicted velocity:

$$
\hat{x}_0^{(k)} = x_k - t_k v_\theta(x_k, t_k, c)
$$

because if $v = \epsilon - x_0$, then $x_t - t v = x_0$. This gives a clean-latent reconstruction regularizer:

$$
R_k^{x_0}
=
\left\|
\hat{x}_0^{(k)} - x_0
\right\|^2
$$


## 7. Summary

The equivalence is:

```text
flow-matching transformer = learned vector-field network
Euler sampler = recurrent residual loop over that network
fixed-step sampler = finite-depth looped transformer
per-step regularization = auxiliary training losses on the unrolled trajectory
```

The ODE view says that sampling integrates a continuous vector field. The looped-transformer view says that sampling repeatedly applies the same conditional residual block to a latent state. With a fixed iteration count, these are two descriptions of the same computation.