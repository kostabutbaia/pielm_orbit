we have
$$
t=\begin{pmatrix}
t_1 \\
t_2 \\
\vdots \\
t_N
\end{pmatrix}_{N\times 1}
$$
and weights
$$
W = \begin{pmatrix}
w_1 & w_2 & \dots & w_L
\end{pmatrix}_{1\times L}
$$
$$
H=[\tanh(t\cdot W+b)]_{N\times L}
$$
and let
$$
\beta = \begin{pmatrix}
\beta_{11} & \beta_{12}  & \beta_{13} \\
\beta_{21} & \beta_{22}  & \beta_{23} \\
\vdots & \vdots & \vdots  \\
\beta_{L1} & \beta_{L2} & \beta_{L3}

\end{pmatrix}
$$
then
$$
R(t)=H(t)\beta
$$
and $R$ is $N\times 3$ the problem we solve is with data loss and physics loss, the problem we tackle has the form:
$$
\frac{d^2r}{dt^2}=f(r,t)
$$
so the physics residual is

$$
R_p(t; \beta) = \ddot{R}(t) - f(R(t), t)=c^2\ddot{H}(t)\beta - f(R(t), t)
$$
the data residual is
$$
R_d(t; \beta) = R(t) - R_{obs}(t)=H(t)\beta - R_{obs}(t)
$$
their gradients are:

$$
\nabla_\beta R_d(t; \beta) =I_3\otimes H(t)
$$

and for physics residual
$$
\nabla_\beta R_p(t; \beta) = \left( I_3 \otimes c^2\ddot{H}(t) \right) - \nabla_R f(R, t) \cdot \left( I_3 \otimes H(t) \right)
$$

-------
let 

$$
t_d=\begin{pmatrix}t_d^1 & t_d^2 & \dots & t_d^N\end{pmatrix}^T
$$
be time vector of data points $R_d=R(t_d)$ and
$$
t_c=\begin{pmatrix}t_c^1 & t_c^2 & \dots & t_c^M\end{pmatrix}^T
$$
be collocation points where we predict $R_p=R(t_c)$. 

### 1. Grad data loss
$$
L_{d} = \frac{1}{3N}\text{Tr}(R_d^T R_d)
$$
$$
\nabla_\beta L_d = \frac{2}{3N} H^T R_d
$$
$$
\nabla_\beta L_d = \frac{2}{3N} H^T (H\beta - R_{obs})
$$
$$
\nabla_\beta L_d = \frac{2}{3N} H^T H\beta - \frac{2}{3N} H^T R_{obs}
$$
### 1. Grad physics loss
#### When f=f(t)
$$
L_{p} = \frac{1}{3N}\text{Tr}(R_p^T R_p)
$$
where
$$
R_p = c^2\ddot{H}(t)\beta - f(t)
$$
here $H$ is $N\times L$ and $\beta$ is $L\times 3$ and $f(R)$ is $N\times 3$ then
$$
\nabla_\beta L_p=\frac{2}{3M}\left[c^4\ddot{H}(t)^T\ddot{H}(t)\beta-c^2\ddot{H}^T(t)f(t)\right]
$$
$$
\nabla_\beta L_d = \frac{2}{3N} H^T H\beta - \frac{2}{3N} H^T R_{obs}
$$



$$
\left[\frac{1}{M}c^4\ddot{H}(t)^T\ddot{H}(t)+\frac{1}{N} H^T H\right]\beta =\frac{1}{M}c^2\ddot{H}^T(t)f(t) + \frac{1}{N} H^T R_{obs}
$$

#### when $f(R, t)=H_f\beta+F$
$$
\nabla_\beta L_p=\frac{2}{3M}\left[(c^2 \ddot{H} - H_f)^T(c^2 \ddot{H} - H_f)\beta-(c^2 \ddot{H} - H_f)^TF\right]
$$
$$
\nabla_\beta L_d = \frac{2}{3N} H^T H\beta - \frac{2}{3N} H^T R_{obs}
$$

$$
\boxed{
    \left[\frac{1}{M}(c^2 \ddot{H} - H_f)^T(c^2 \ddot{H} - H_f) + \frac{1}{N}H^T H\right]\beta=\frac{1}{M}(c^2 \ddot{H} - H_f)^TF + \frac{1}{N}H^T R_{obs}
}
$$







-------
but we had
$$
f(r)=-\mu\frac{\bold{r}}{r^3}
$$
so if $f$ is linear then we get a linear equation for best $\beta$, if not we can just fit the data and then train for physics? add regularization of $\partial_x u$ or for $u$?
ok then maybe we linearize it and use it as a first guess for $\beta$

$$
A = -\mu \left( \frac{I}{r_0^3} - \frac{3\mathbf{r}_0 \mathbf{r}_0^T}{r_0^5} \right)
$$

$$
C = -\frac{3\mu}{r_0^3} \mathbf{r}_0
$$

$$
f_l(\bold{r})=A\bold{r}+C
$$




------
for data only:
$$
H\beta = R_{obs}
$$
$$
\beta = H^{-1} R_{obs}
$$