import math
import numpy as np
from scipy.optimize import minimize


def compute_Loss(u, l_i, a, b, fc, xi_LoS, xi_NLoS):
    x_u, y_u = u
    z_u = 100.0
    x_i, y_i, z_i = l_i

    D = math.sqrt((x_u - x_i) ** 2 + (y_u - y_i) ** 2 + (z_u - z_i) ** 2)
    if D < 1e-3:
        D = 1e-3

    delta_z = abs(z_u - z_i)
    theta = math.asin(delta_z / D)

    exponent = -b * (theta - a)
    p_LoS = 1 / (1 + a*math.exp(exponent))
    p_NLoS = 1 - p_LoS

    c = 3e8
    L_LoS = 20 *math.log10(4*math.pi * fc * D / c)+ 10*math.log10(xi_LoS)
    L_NLoS = 20 * math.log10(4 * math.pi * fc * D / c) + 10 * math.log10(xi_NLoS)
    Loss = p_LoS * L_LoS + p_NLoS * L_NLoS
    return Loss


def _linearize(u_prev, sensor, a, b, fc, xi_LoS, xi_NLoS, h=1e-3):
    x, y = u_prev
    params = sensor, a, b, fc, xi_LoS, xi_NLoS
    loss = compute_Loss(u_prev, *params)
    dx = (compute_Loss((x + h, y), *params) - loss) / h
    dy = (compute_Loss((x, y + h), *params) - loss) / h
    return loss, dx, dy


def convex_approx_Loss(u, u_prev, l_i, a, b, fc, xi_LoS, xi_NLoS, h=1e-3):
    loss, gx, gy = _linearize(u_prev, l_i, a, b, fc, xi_LoS, xi_NLoS, h)
    return loss + gx * (u[0] - u_prev[0]) + gy * (u[1] - u_prev[1])


def _weights(data):
    if np.max(data) - np.min(data) < 1e-9:
        return [1.0 / len(data)] * len(data)
    return data / np.sum(data)


def _subproblem(u_prev, sensors, weights, params, rho):
    bandwidth, power, sigma_sq, channels, *propagation = params
    width = bandwidth / channels
    noise = sigma_sq * width
    x0, y0 = u_prev
    terms = [(weight, *_linearize(u_prev, sensor, *propagation))
             for sensor, weight in zip(sensors, weights, strict=True)]

    def value(x, y):
        dx, dy = x - x0, y - y0
        total = 0.0
        for weight, loss, gx, gy in terms:
            approx = loss + gx * dx + gy * dy
            received = power * (10 ** (-approx / 10))
            total += weight * (width * math.log2(1 + received / noise))
        return -total + rho * (dx ** 2 + dy ** 2)

    return value


def sca_objective(u, u_prev, sensors, D_list, params, rho=1e-3):
    weights = _weights(np.asarray(D_list, dtype=float))
    return _subproblem(u_prev, sensors, weights, params, rho)(*u)


def _value_and_gradient(u, value, bounds):
    x, y = u
    xp = x + 1e-8 if x + 1e-8 <= bounds[0][1] else x - 1e-8
    yp = y + 1e-8 if y + 1e-8 <= bounds[1][1] else y - 1e-8
    f = value(x, y)
    return f, ((value(xp, y) - f) / (xp - x), (value(x, yp) - f) / (yp - y))


def sca_optimize_uav(sensors, D_list, params, bounds, max_iter=50, tol=1e-2, rho=1e-3, alpha=0.99):
    positions = np.asarray(sensors, dtype=float)
    data = np.asarray(D_list, dtype=float)
    total = np.sum(data)
    if total < 1e-9:
        total = 1.0
    u_prev = [np.sum(data * positions[:, i]) / total for i in (0, 1)]
    weights = _weights(data)
    value = _subproblem(u_prev, sensors, weights, params, rho)
    prev_rate = best_rate = -value(*u_prev)
    best_u = [*u_prev, 100]
    fast_bounds = isinstance(bounds, (list, tuple, np.ndarray)) and all(
        lo is not None and hi is not None and -1e6 <= lo <= hi <= 1e6 and hi - lo > 2e-8
        for lo, hi in bounds
    )
    for _ in range(max_iter):
        if fast_bounds:
            result = minimize(_value_and_gradient, u_prev, args=(value, bounds), jac=True,
                              method="L-BFGS-B", bounds=bounds, options={"maxiter": 100})
        else:
            result = minimize(lambda point: value(*point), u_prev, method="L-BFGS-B",
                              bounds=bounds, options={"maxiter": 100})
        current = u_prev + alpha * (result.x - u_prev)
        value = _subproblem(current, sensors, weights, params, rho)
        rate = -value(*current)
        if rate > best_rate:
            best_u, best_rate = [*current, 100.0], rate
        if abs(rate - prev_rate) < tol:
            break
        u_prev, prev_rate = current, rate

    return best_u, best_rate
