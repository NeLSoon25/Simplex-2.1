#en math solo se usaron funciones basicas como isfinite, etc
#usamos List y Tuple del módulo typing para anotar tipos en las firmas de funciones
from typing import List, Tuple
import math                 

#Importamos numpy y matplot para trazar y graficar la region factible cuando hay 2 variables
import numpy as np            
import matplotlib.pyplot as plt 

#funcion que le da formato a la entrada de la consola al momento de pedir los datos del problema
def leer_vector(mensaje: str, cantidad: int) -> List[float]:
    """
    Lee la cantidad de valores desde una cadena que acepta comas o espacios,
    se añadió un manejo de error explícito para valores no numéricos
    """
    partes = mensaje.replace(",", " ").split()  
    #Conversión directa, si falla se detalla el error 
    try:
        valores = [float(x) for x in partes]     
    except ValueError as e:
        raise ValueError("Hay un dato no numérico") from e
    if len(valores) != cantidad:                 
        raise ValueError(
            f"revisa espacios/comas."
        )
    return valores
#función para darle formato a los simbolos de restriccion que se introduzcam
def col(n, w: int = 9, p: int = 4) -> str:
    #Formatea 'n' para tabla con un ancho fijo 'w' y las decimales 'p'
    #redondeo y 'cero numérico' para evitar 1e-16 en pantalla.
    if abs(n) < 1e-12:
        n = 0.0
    plantilla = "{0:>" + str(w) + "." + str(p) + "f}"
    return plantilla.format(n)

def inv_signo(signo: str) -> str:    
    #invierte <= <-> >= y el '=' se queda igual
    return {"<=": ">=", ">=": "<=", "=": "="}[signo]

# Preparación del modelo y de la tabla inicial
def preparar_modelo(n_vars: int, R: List[dict], c: List[float], M: float = 1e6):

     #estructuras utilizadas para el simplex:
      #mat: matriz (X,S/A)
      #ld : lado derecho que son los resultados(b) 
      #basicas_idx : índices de basicas
      #c_totales   : costos por columna
      #c_basicas   : costos de las basicas actuales
      #etiquetas   : nombres de columnas

    # nos aseguramos que LD >= 0
    for fila in R:
        if fila["b"] < 0:
            fila["a"] = [-v for v in fila["a"]]
            fila["b"] = -fila["b"]
            fila["signo"] = inv_signo(fila["signo"])

    # identificamos el signo de las restricciones
    #Le asignamos S cuando la restriccion es menor o igual
    nS = sum(1 for r in R if r["signo"] in ("<=", ">="))
    #Le asignamos A en el caso de ser mayor o igual
    nA = sum(1 for r in R if r["signo"] in (">=", "="))   

    #Mapeamos indices por cada restriccion ingresada
    s_map, a_map = {}, {}
    s_idx = a_idx = 0
    for i, r in enumerate(R):
        s_map[i] = None
        a_map[i] = None
        if r["signo"] in ("<=", ">="):
            s_map[i] = s_idx; s_idx += 1   
        if r["signo"] in (">=", "="):
            a_map[i] = a_idx; a_idx += 1

    total_cols = n_vars + nS + nA
    # Creamos etiquetas de columnas para imprimir/identificar variables:
    # primero las X (variables de decisión), luego las S (holguras)
    # y al final las A. El orden coincide con como se arma la matriz.
    etiquetas = [f"X{j+1}" for j in range(n_vars)] + [f"S{k+1}" for k in range(nS)] + [f"A{t+1}" for t in range(nA)]

    # Construimos la matriz y la de soluciones
    mat: List[List[float]] = []
    ld:  List[float] = []
    basicas_idx: List[int] = []

    for i, r in enumerate(R):
        fila = [0.0] * total_cols
        # Copiamos los coeficientes de las variables originales (X1..Xn)
        # a las primeras columnas de la fila de la restriccion i.
        for j, val in enumerate(r["a"]):
            fila[j] = val
        # Insertamos la columna de holgura(S): si la restricción es
        # <= agregamos +1; si es >= agregamos -1, para convertirla en igualdad.
        if s_map[i] is not None:
            pos = n_vars + s_map[i]
            fila[pos] = 1.0 if r["signo"] == "<=" else -1.0
        # Insertamos la columna de artificial (A): colocamos un 1 en su posición
        # para obtener una base inicial cuando la restricción es >= o =.
        if a_map[i] is not None:
            pos = n_vars + nS + a_map[i]
            fila[pos] = 1.0

        mat.append(fila)
        ld.append(r["b"])

        # Base inicial se asigna S si es <= y A si es >=
        if r["signo"] == "<=" and s_map[i] is not None:
            basicas_idx.append(n_vars + s_map[i])
        else:
            basicas_idx.append(n_vars + nS + (a_map[i] if a_map[i] is not None else 0))

    # Costos por columna: X=c ; S=0 ; A=-M
    c_totales = [0.0] * total_cols
    for l in range(n_vars):
        c_totales[l] = c[l]
    t = 0
    while t < nA:
        c_totales[n_vars + nS + t] = -M 
        t += 1
    # Construimos el vector de costos básicos C(B): para cada variable básica
    # tomamos su costo desde 'c_totales' usando el índice en 'basicas_idx'.
    c_basicas = [c_totales[idx] for idx in basicas_idx]

    return mat, ld, basicas_idx, c_basicas, c_totales, etiquetas, nS, nA

# Impresión de tablas
def imprimir_tabla(paso: int, mat: List[List[float]], ld: List[float],
                   basicas_idx: List[int], c_basicas: List[float],
                   c_totales: List[float], etiquetas: List[str]):

    #Muestra la tabla del símplex en el formato especificado en donde VB (variable básica), C(B), LD (lado derecho o soluciones) y Δj (reducciones = Cj − Zj) va antes que Zj de forma deliberada

    m = len(mat)
    # Si hay filas (m>0), tomamos el número de columnas de la primera fila.
    # Si no hay filas (m=0), definimos n=0 para evitar errores de índice.
    n = len(mat[0]) if m else 0

    # Zj, Δj y Z
    zj_col = [sum(c_basicas[i]*mat[i][j] for i in range(m)) for j in range(n)]  
    reducciones = [c_totales[j] - zj_col[j] for j in range(n)]                  
    valor_Z = sum(c_basicas[i]*ld[i] for i in range(m))                         

    # Encabezado
    cab = "VB │    C(B)  │ " + " ".join(e.rjust(9) for e in etiquetas) + " │       LD"
    print("\n" + "═"*len(cab))
    print(f"Iteración {paso}  ·  Simplex (MAX)")
    print(cab)
    print("─"*len(cab))

    # Fila Δj primero
    print("Δj │          │ " + " ".join(col(x) for x in reducciones) + " │")
    # Luego Zj con Z al final
    print("Zj │          │ " + " ".join(col(x) for x in zj_col) + f" │ {col(valor_Z)}")

    # Cuerpo de la tabla
    for i in range(m):
        fila_txt = f"{etiquetas[basicas_idx[i]]:>2} │ {col(c_basicas[i])} │ " \
                 + " ".join(col(mat[i][j]) for j in range(n)) \
                 + f" │ {col(ld[i])}"
        print(fila_txt)

    print("═"*len(cab))

#  Sección de reglas de selección y pivoteo
def elegir_columna_entrante(reducciones: List[float], eps: float = 1e-9):
    
    #tomamos la primera columna j con Δj > eps    
    for j, dj in enumerate(reducciones):
        if dj > eps:
            return j
    return None  # No hay Δj positivas que es optimo

def elegir_fila_saliente(mat: List[List[float]], ld: List[float], j_ent: int, eps: float = 1e-9):

    #Test de razon minima: min { ld[i] / a_ij | a_ij > eps }
    #En caso de empate el indice toma el mas pequeño 

    candidatos = []
    for i in range(len(mat)):
        aij = mat[i][j_ent]
        if aij > eps:
            candidatos.append((ld[i]/aij, i))  #(ratio, fila).
    if not candidatos:
        return None  # no acotado: no hay quien salga.
    candidatos.sort()
    return candidatos[0][1]

def aplicar_pivote(mat: List[List[float]], ld: List[float],
                   basicas_idx: List[int], c_basicas: List[float],
                   c_totales: List[float], i_sal: int, j_ent: int):

    #Ejecutamos Gauss–Jordan en el pivote (i_sal, j_ent) y se actualiza la base.    
    
    # Normalizamos la fila pivote
    piv = mat[i_sal][j_ent]
    mat[i_sal] = [v/piv for v in mat[i_sal]]
    ld[i_sal] /= piv

    # Anulamos la columna en las otras filas
    ncols = len(mat[0])
    # Recorremos todas las filas para introducir ceros en la columna entrante,
    # excepto la fila pivote (que ya quedó normalizada a 1 en esa columna).
    for i in range(len(mat)):
        # Saltamos la fila pivote: no se elimina contra si misma.
        if i == i_sal:
            continue
        # El factor es el valor actual de la columna entrante en la fila i;
        # se usa para restar (factor * fila_pivote) y anular esa posición.
        factor = mat[i][j_ent]
        if abs(factor) > 1e-12:
            mat[i] = [mat[i][c] - factor*mat[i_sal][c] for c in range(ncols)]
            ld[i] -= factor*ld[i_sal]

    # Actualizamos la base y el costo basico correspondiente
    basicas_idx[i_sal] = j_ent
    c_basicas[i_sal] = c_totales[j_ent]

#  funcion principal de Simplex
def resolver_max(n_vars: int, R: List[dict], c: List[float], M: float = 1e6, mostrar: bool = True):

    #construye tableau, itera con Bland y reporta solución.
    #Además, etiqueta ‘infactible’ si alguna artificial queda básica con LD>0.

    mat, ld, basicas_idx, c_basicas, c_totales, etiquetas, nS, nA = preparar_modelo(n_vars, R, c[:], M)

    paso = 0
    if mostrar:
        imprimir_tabla(paso, mat, ld, basicas_idx, c_basicas, c_totales, etiquetas)

    no_acotado = False
    while True:
        # Recalculamos para cada columna j el valor Zj = Σ_i cB_i * a_ij (producto
        # fila de costos básicos por columna j) y luego las reducciones Δj = Cj − Zj.
        zj_col = [sum(c_basicas[i]*mat[i][j] for i in range(len(mat))) for j in range(len(mat[0]))]
        reducciones = [c_totales[j] - zj_col[j] for j in range(len(mat[0]))]
        # Elegimos la columna entrante mediante la primera Δj positiva,
        # lo que evita ciclos y define un criterio determinista de avance.
        j_ent = elegir_columna_entrante(reducciones)
        if j_ent is None:
            break  # encontró un optimo
        # Elegimos la fila saliente con el test de razón mínima
        # Si no hay a_ij positivos, el problema es no acotado en esa dirección
        i_sal = elegir_fila_saliente(mat, ld, j_ent)
        if i_sal is None:
            no_acotado = True
            break
        # Aplicamos el pivote Gauss–Jordn en (i_sal, j_ent) normalizando la fila pivote
        # y anulamos la columna en el resto, también actualizamos la base y los costos básicos
        aplicar_pivote(mat, ld, basicas_idx, c_basicas, c_totales, i_sal, j_ent)
        paso += 1
        if mostrar:
            imprimir_tabla(paso, mat, ld, basicas_idx, c_basicas, c_totales, etiquetas)

    # Recuperar valores de las variables (X/S/A) desde LD
    valores = [0.0] * len(c_totales)
    for i, bv in enumerate(basicas_idx):
        valores[bv] = ld[i]

    # Infactibilidad, nos aseguramos si alguna A_k quedó básica con valor positivo
    infactible = any(valores[n_vars + nS + t] > 1e-7 for t in range(nA))

    # Objetivo final
    Z = sum(c_basicas[i]*ld[i] for i in range(len(ld)))
    # Regresamos un diccionario con toda la información de la solución:
    # - 'x_opt' son las primeras n_vars (variables de decisión),
    # - 'Z' es el valor óptimo,
    # - 'no_acotado' / 'infactible' indican estados especiales,
    # - 'nombres' permite identificar columnas (X/S/A).
    return {
        "nombres": etiquetas,
        "x_todas": valores,
        "x_opt": valores[:n_vars],
        "Z": Z,
        "base": basicas_idx,
        "no_acotado": no_acotado,
        "infactible": infactible,
        "restricciones": R
    }

# Grafica cuando n=2 
def graficar_region_factible_2d(R: List[dict], optimo: Tuple[float, float]):

    #Dibuja region factible y rectas de restricción.
    #Definimos la tolerancia
    tol = 1e-6

    def cotas():
        pts = []
        # intersecciones recta-recta
        for i in range(len(R)):
          # Para cada pareja de restricciones (j>i) calculamos el punto de cruce
          # de las rectas asociadas (si no son paralelas)
            for j in range(i+1, len(R)):
                a1, a2, b1 = R[i]["a"][0], R[i]["a"][1], R[i]["b"]
                c1, c2, b2 = R[j]["a"][0], R[j]["a"][1], R[j]["b"]
                det = a1*c2 - a2*c1
                # Si el determinante es ~0, las rectas son paralelas y no hay intersección única.
                if abs(det) > 1e-12:
                    # Usamos la regla de Cramer para obtener la intersección x,y
                    x = (b1*c2 - a2*b2)/det
                    y = (a1*b2 - b1*c1)/det
                    if math.isfinite(x) and math.isfinite(y):
                        pts.append((x, y))
        # intersecciones con ejes
        for r in R:
            a1, a2, bb = r["a"][0], r["a"][1], r["b"]
            if abs(a1) > 1e-12:
                xx = bb/a1
                if xx >= 0: pts.append((xx, 0.0))
            if abs(a2) > 1e-12:
                yy = bb/a2
                if yy >= 0: pts.append((0.0, yy))
        # añadimos el óptimo al cuadro si es valido
        if optimo and all(math.isfinite(v) for v in optimo):
            pts.append(optimo)
        # Tomamos las componentes no negativas para acotar el área que dibujaremos;
        # añadimos '1.0' como respaldo por si la lista queda vacía.
        xs = [p[0] for p in pts if p[0] >= -1e-9] + [1.0]
        ys = [p[1] for p in pts if p[1] >= -1e-9] + [1.0]
        # Los máximos de esas listas serán el marco (Xmax, Ymax) de la grafica
        Xmax, Ymax = max(xs), max(ys)
        # Damos un margen del 10% para que se aprecien las fronteras sin quedar pegadas
        if Xmax > 0: Xmax *= 1.1
        if Ymax > 0: Ymax *= 1.1
        return (Xmax if Xmax > 0 else 1.0), (Ymax if Ymax > 0 else 1.0)

    Xmax, Ymax = cotas()

    # sombreado de región factible con malla regular
    H = W = 420
    # Generamos una rejilla regular: 'xs' y 'ys' son puntos de muestreo en cada eje,
    # y con 'meshgrid' construimos matrices X,Y para evaluar las restricciones en bloque
    xs = np.linspace(0.0, Xmax, W)
    ys = np.linspace(0.0, Ymax, H)
    X, Y = np.meshgrid(xs, ys)

    mascara = np.ones_like(X, dtype=bool)
    for r in R:
        a1, a2, bb = r["a"][0], r["a"][1], r["b"]
        L = a1*X + a2*Y  #evaluacion vectorizada de la LHS
        if r["signo"] == "<=":
            mascara &= (L <= bb + tol)
        elif r["signo"] == ">=":
            mascara &= (L >= bb - tol)
        else:
            banda = max(1.0, abs(bb))*0.01
            mascara &= (np.abs(L - bb) <= banda)

    plt.figure()
    plt.imshow(mascara.astype(float), extent=[0, Xmax, 0, Ymax],
               origin="lower", alpha=0.35, aspect="auto")

    # Rectas de restriccion con leyenda distintiva
    for idx, r in enumerate(R, 1):
        a1, a2, bb = r["a"][0], r["a"][1], r["b"]
        etiqueta = f"R{idx}: {a1}·x1 + {a2}·x2 {r['signo']} {bb}"
        if abs(a2) > 1e-12:
            xline = np.array([0.0, Xmax])
            yline = (bb - a1*xline)/a2
            plt.plot(xline, yline, label=etiqueta)
        elif abs(a1) > 1e-12:
            xvert = bb/a1
            plt.plot([xvert, xvert], [0.0, Ymax], label=etiqueta)

    # Punto optimo
    # Si recibimos un óptimo válido (x*, y*), lo marcamos en el plano como un punto.
    if optimo and all(math.isfinite(v) for v in optimo):
        plt.scatter([optimo[0]], [optimo[1]], s=70, marker="o", label="Óptimo")
    # Configuramos límites, etiquetas y estilo general del gráfico para su lectura
    plt.xlim(0, Xmax); plt.ylim(0, Ymax)
    plt.xlabel("x1"); plt.ylabel("x2")
    plt.title("Solucion optima y area de soluciones")
    plt.legend(loc="best"); plt.grid(True); plt.tight_layout()
    plt.show()

# interfaz de linea de comandos para introducir y visualizar los datos
def simplex():
    n_vars = int(input("Introduce el numero de variables: "))
    m_cons = int(input("Introduce el numero de restricciones: "))

    # Coeficientes de la funcion objetivo - Z 
    c = leer_vector(input(f"Coeficientes de Z (x1..x{n_vars}): "), n_vars)

    # captura de restricciones y sus coeficientes
    R = []
    for k in range(m_cons):
        a = leer_vector(input(f"[R{k+1}] Coefs (a1..a{n_vars}): "), n_vars)
        signo = input("[R{0}] Tipo (<=, >=, =): ".format(k+1)).strip()
        while signo not in ("<=", ">=", "="):
            print("Tipo no válido. Vuelve a escribirlo tal cual (<=, >= o =).")
            signo = input("[R{0}] Tipo (<=, >=, =): ".format(k+1)).strip()
        rhs = float(input(f"[R{k+1}] Sol (b): "))
        R.append({"a": a, "signo": signo, "b": rhs})

    
    res = resolver_max(n_vars, R, c, M=1e6, mostrar=True)

    if res["no_acotado"]:
        print("\nResultado: PROBLEMA NO ACOTADO.")
        return
    if res["infactible"]:
        print("\nResultado: no existe solución factible).")
        return

    print("\n SOLUCIÓN ÓPTIMA ")
    for j, etiqueta in enumerate(res["nombres"][:n_vars]):
        print(f"{etiqueta} = {res['x_opt'][j]:.6f}")
    print(f"Z* = {res['Z']:.6f}")

    if n_vars == 2:
        graficar_region_factible_2d(res["restricciones"], (res["x_opt"][0], res["x_opt"][1]))

simplex()
