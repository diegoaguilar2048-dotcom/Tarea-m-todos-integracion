import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss

# ==========================
# Datos experimentales
# ==========================

V = np.array([
    1, 1.25, 1.5, 1.75, 2,
    2.25, 2.5, 2.75, 3,
    3.25, 3.5, 3.75, 4
], dtype=float)

P = np.array([
    300.2, 242.1, 201.5, 169.8, 151,
    134.3, 120.8, 107.9, 99.1,
    93.4, 86.2, 79.5, 75.1
], dtype=float)

h = V[1] - V[0]
n = len(V) - 1

# ==========================
# Trapecio compuesto
# ==========================

def trapecio_compuesto(x, y):
    h = x[1] - x[0]

    suma = 0.0

    for i in range(1, len(y)-1):
        suma += y[i]

    return h * (0.5*y[0] + suma + 0.5*y[-1])


# ==========================
# Simpson 1/3 compuesto
# ==========================

def simpson_13_compuesto(x, y):

    n = len(x) - 1

    if n % 2 != 0:
        raise ValueError(
            "Simpson 1/3 requiere número par de subintervalos"
        )

    h = x[1] - x[0]

    suma_impares = 0.0
    suma_pares = 0.0

    for i in range(1, n):
        if i % 2 == 0:
            suma_pares += y[i]
        else:
            suma_impares += y[i]

    return (h/3) * (
        y[0]
        + y[-1]
        + 4*suma_impares
        + 2*suma_pares
    )


# ==========================
# Simpson 3/8 compuesto
# ==========================

def simpson_38_compuesto(x, y):

    n = len(x) - 1

    if n % 3 != 0:
        raise ValueError(
            "Simpson 3/8 requiere n múltiplo de 3"
        )

    h = x[1] - x[0]

    suma = y[0] + y[-1]

    for i in range(1, n):

        if i % 3 == 0:
            suma += 2*y[i]
        else:
            suma += 3*y[i]

    return (3*h/8) * suma


# ==========================
# Interpolación spline
# ==========================

spline = CubicSpline(V, P)

# ==========================
# Gauss-Legendre 3 puntos
# ==========================

def gauss_legendre_3p(f, a, b):

    xi, wi = leggauss(3)

    suma = 0.0

    for i in range(3):

        x_transformado = (
            (b-a)/2 * xi[i]
            + (a+b)/2
        )

        suma += wi[i] * f(x_transformado)

    return (b-a)/2 * suma


# ==========================
# Cálculos
# ==========================

trap = trapecio_compuesto(V, P)

simp13 = simpson_13_compuesto(V, P)

simp38 = simpson_38_compuesto(V, P)

gauss = gauss_legendre_3p(
    spline,
    V[0],
    V[-1]
)

# Valor de referencia:
# integral exacta del spline
valor_ref = spline.integrate(V[0], V[-1])

# ==========================
# Errores relativos
# ==========================

def error_relativo(valor, referencia):
    return abs(
        (valor - referencia)/referencia
    ) * 100

err_trap = error_relativo(trap, valor_ref)
err_s13 = error_relativo(simp13, valor_ref)
err_s38 = error_relativo(simp38, valor_ref)
err_gauss = error_relativo(gauss, valor_ref)

# ==========================
# Tabla de resultados
# ==========================

print("\nValor de referencia (Spline) =", valor_ref)

print("\n{:15s} {:18s} {:18s}".format(
    "METODO",
    "VALOR APROX.",
    "ERROR (%)"
))

print("-"*55)

print("{:15s} {:18.6f} {:18.6f}".format(
    "Trapecio",
    trap,
    err_trap
))

print("{:15s} {:18.6f} {:18.6f}".format(
    "Simpson 1/3",
    simp13,
    err_s13
))

print("{:15s} {:18.6f} {:18.6f}".format(
    "Simpson 3/8",
    simp38,
    err_s38
))

print("{:15s} {:18.6f} {:18.6f}".format(
    "Gauss-Legendre",
    gauss,
    err_gauss
))
