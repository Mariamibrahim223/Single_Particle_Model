"""Boris integrator and particle constants for the single-particle notebooks.

The code is identical to the cells in 01_boris_method.ipynb."""
import numpy as np

def boris_method(v, E, B, dt, q, m):
    t_vec = (q * B / m) * (dt / 2)
    s_vec = 2 * t_vec / (1 + np.dot(t_vec, t_vec) + 1e-10)
    v_minus = v + (q * E / m) * (dt / 2)
    v_prime = v_minus + np.cross(v_minus, t_vec)
    v_plus = v_minus + np.cross(v_prime, s_vec)
    return v_plus + (q * E / m) * (dt / 2)

def time_setup(q, m, x0, v0, E=None, E_func=None, B=None, B_func=None):
    if E is not None and E_func is not None:
        raise ValueError("Provide either a constant E or E_func.")
    if B is not None and B_func is not None:
        raise ValueError("Provide either a constant B or B_func.")

    # Determine a suitable dt
    if B_func is not None:
        B_initial = B_func(x0, 0)
    elif B is not None:
        B_initial = B
    else:
        B_initial = np.array([0, 0, 0])

    B_norm = np.linalg.norm(B_initial)
    if B_norm == 0:
        dt = 1e-12
    else:
        w = q * B_norm / (2 * np.pi * m)
        T = 1 / w
        dt = abs(T / 1000)

    T_total = 10 * dt * 1000
    times = np.arange(0, T_total, dt)

    x = np.zeros((len(times), 3))
    v = np.zeros((len(times), 3))
    x[0] = x0
    v[0] = v0

    for i in range(1, len(times)):
        t = times[i-1]
        E_current = E if E is not None else E_func(x[i-1], t)
        B_current = B if B is not None else B_func(x[i-1], t)

        v[i] = boris_method(v[i-1], E_current, B_current, dt, q, m)
        x[i] = x[i-1] + v[i] * dt

    return x, v, times


q_e = -1.6e-19
m_e = 9.11e-31
q_i = 1.6e-19
m_i = 1.67e-27
