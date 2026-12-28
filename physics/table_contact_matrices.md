# Table contact model: residual correction matrices

This file gives the values of the residual correction matrices of the proposed
table contact model (Sec. III-C of the paper).
The values are rounded to four significant digits. Full-precision values are
listed at the end of this file.

## Model summary

Pre- and post-contact quantities are marked with superscripts $^-$ and $^+$.
The table frame has $z$ along the table normal, $x$ along the direction of play
and $y$ along the net. Velocities are in m/s, angular velocities in rad/s, and
$v_z^- < 0$ at impact.

The base model is the model of Nakashima et al. with the matrices
$\mathbf{A}_{vv}$, $\mathbf{A}_{v\omega}$, $\mathbf{A}_{\omega v}$ and
$\mathbf{A}_{\omega\omega}$ (Eqs. 6–8 in the paper). It uses these parameters:

| Parameter | Value |
|---|---|
| Ball radius $r$ | 0.02 m |
| Inertia ratio $\kappa = mr^2/I$ (thin spherical shell) | 3/2 |
| Dynamic friction coefficient $\mu$ | 0.25 |
| Upper bound of $\alpha$ (rolling) | 2/5 |
| Coefficient of restitution $e_n = e_0 + e_1 v_z^-$ | $e_0 = 0.9799$, $e_1 = 0.007654$ s/m |

The correction matrices $\Delta\mathbf{A}^{\text{loc}}_{\star}$ are defined in a
local frame. Its first axis is the pre-contact velocity projected on the table
plane, its second axis is perpendicular to the first axis in the table plane,
and its third axis is the table normal:

$$
\mathbf{R} = \begin{pmatrix}
v_x / v_{xy} & v_y / v_{xy} & 0 \\
-v_y / v_{xy} & v_x / v_{xy} & 0 \\
0 & 0 & 1
\end{pmatrix},
\qquad v_{xy} = \sqrt{v_x^2 + v_y^2}.
$$

The corrected matrices and the post-contact state are

$$
\tilde{\mathbf{A}}_{\star} = \mathbf{A}_{\star} - \mathbf{R}^\top \Delta\mathbf{A}_{\star}^{\text{loc}}\mathbf{R},
\quad \star\in\{vv,\ v\omega,\ \omega v,\ \omega\omega\},
$$

$$
\mathbf{v}^+ = \tilde{\mathbf{A}}_{vv}\,\mathbf{v}^- + \tilde{\mathbf{A}}_{v\omega}\,\boldsymbol{\omega}^-,
\qquad
\boldsymbol{\omega}^+ = \tilde{\mathbf{A}}_{\omega v}\,\mathbf{v}^- + \tilde{\mathbf{A}}_{\omega\omega}\,\boldsymbol{\omega}^-.
$$

In the local frame, the pre-contact velocity is $\mathbf{R}\mathbf{v}^- = (v_{xy}, 0, v_z)^\top$.
Its second component is always zero, so the second column of
$\Delta\mathbf{A}^{\text{loc}}_{vv}$ and $\Delta\mathbf{A}^{\text{loc}}_{\omega v}$
has no effect and is set to zero.

## Identification

- Data: 19,655 table contacts from the dev recording dates (the train/test split
  by recording date is given in `code/splits/dev_test_split.json`). No test-date
  contact is used.
- Coefficient of restitution: robust least squares (soft-L1 loss) of
  $v_z^+ = -(e_0 + e_1 v_z^-)\,v_z^-$.
- Correction matrices: the target is the error of the base model
  (base-model prediction minus measured post-contact state) in the local frame.
  We fit one Lasso regression (L1-regularized least squares, no intercept) for
  each of the six output components ($v_x, v_y, v_z, \omega_x, \omega_y, \omega_z$).
  The inputs are $\mathbf{R}\mathbf{v}^-$ and $\mathbf{R}\boldsymbol{\omega}^-$,
  each standardized before the fit. The regularization strength is chosen by
  5-fold cross-validation, with folds grouped by recording date. The L1 penalty
  sets many entries exactly to zero.

## Correction matrices (local frame)

Rows are the output components and columns are the input components, both in
the local frame (first axis, second axis, normal).

### $\Delta\mathbf{A}^{\text{loc}}_{vv}$ (velocity → velocity, dimensionless)

$$
\Delta\mathbf{A}^{\text{loc}}_{vv} =
\begin{pmatrix}
-0.01228 & 0 & -0.02102 \\
-1.014{\times}10^{-3} & 0 & 7.774{\times}10^{-4} \\
-0.01397 & 0 & -0.03645
\end{pmatrix}
$$

### $\Delta\mathbf{A}^{\text{loc}}_{v\omega}$ (angular velocity → velocity, m)

$$
\Delta\mathbf{A}^{\text{loc}}_{v\omega} =
\begin{pmatrix}
7.746{\times}10^{-5} & 4.169{\times}10^{-4} & 3.001{\times}10^{-5} \\
-6.409{\times}10^{-4} & -5.234{\times}10^{-5} & -1.924{\times}10^{-4} \\
5.985{\times}10^{-5} & 1.728{\times}10^{-5} & 0
\end{pmatrix}
$$

### $\Delta\mathbf{A}^{\text{loc}}_{\omega v}$ (velocity → angular velocity, 1/m)

$$
\Delta\mathbf{A}^{\text{loc}}_{\omega v} =
\begin{pmatrix}
-0.9076 & 0 & -1.624 \\
1.961 & 0 & 3.017 \\
0.3421 & 0 & 0
\end{pmatrix}
$$

### $\Delta\mathbf{A}^{\text{loc}}_{\omega\omega}$ (angular velocity → angular velocity, dimensionless)

$$
\Delta\mathbf{A}^{\text{loc}}_{\omega\omega} =
\begin{pmatrix}
0.02326 & 7.703{\times}10^{-4} & 8.121{\times}10^{-3} \\
-9.944{\times}10^{-4} & -9.760{\times}10^{-3} & 4.507{\times}10^{-3} \\
-2.474{\times}10^{-3} & 2.710{\times}10^{-3} & 0.02394
\end{pmatrix}
$$

## Full-precision values

These are the values used in all evaluations of the paper:

```yaml
table:
  proposed:
    e0: 0.97989315905015
    e1: 0.007653755388695218
    mu: 0.25
    alpha_max: 0.4
    correction:            # a_u = ΔA_vv, b_u = ΔA_vω, a_o = ΔA_ωv, b_o = ΔA_ωω (local frame, row-major)
      a_u: [[-0.012283773569324325, 0.0, -0.021019597371599304],
            [-0.0010139282375718655, 0.0, 0.0007774094714375999],
            [-0.013968381887340902, 0.0, -0.03644747517667]]
      b_u: [[7.745533403553573e-05, 0.0004168857157636701, 3.001483246641008e-05],
            [-0.0006408561205011451, -5.234049575315641e-05, -0.0001923978432620413],
            [5.984860679895008e-05, 1.7279687543519952e-05, 0.0]]
      a_o: [[-0.9076283200849986, 0.0, -1.6241320306961986],
            [1.960560749729457, 0.0, 3.016640780157099],
            [0.3421449184737641, 0.0, 0.0]]
      b_o: [[0.023261389865980822, 0.0007702974605124675, 0.008121324958427188],
            [-0.0009944160340875938, -0.009760248103317243, 0.00450661453941517],
            [-0.0024742286768439487, 0.0027103024114896387, 0.023942262967027176]]
```

## Reference implementation

```python
import numpy as np

KAPPA = 1.5  # m r^2 / I, thin spherical shell

def table_contact(v, w, p, r=0.02):
    """Post-contact (v, w) of the proposed table model. v, w: arrays of shape (3,)."""
    e_n = p["e0"] + p["e1"] * v[2]
    # base model (Nakashima et al.)
    ub = np.hypot(v[0] - r * w[1], v[1] + r * w[0])   # surface velocity |v_T|
    a = p["alpha_max"] if ub == 0 else min(p["mu"] * (1 + e_n) * (-v[2]) / ub, p["alpha_max"])
    v_post = np.array([(1 - a) * v[0] + a * r * w[1],
                       (1 - a) * v[1] - a * r * w[0],
                       -e_n * v[2]])
    w_post = np.array([-KAPPA * a / r * v[1] + (1 - KAPPA * a) * w[0],
                       KAPPA * a / r * v[0] + (1 - KAPPA * a) * w[1],
                       w[2]])
    # residual correction in the local frame
    n = np.hypot(v[0], v[1])
    c, s = (1.0, 0.0) if n == 0 else (v[0] / n, v[1] / n)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    k = p["correction"]
    dv = np.asarray(k["a_u"]) @ (R @ v) + np.asarray(k["b_u"]) @ (R @ w)
    dw = np.asarray(k["a_o"]) @ (R @ v) + np.asarray(k["b_o"]) @ (R @ w)
    return v_post - R.T @ dv, w_post - R.T @ dw
```
