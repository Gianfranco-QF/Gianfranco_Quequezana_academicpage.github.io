---
title: "Guía Completa: Estimación de Modelos MS-VAR (Markov-Switching Vector Autoregression)"
date: 2026-05-26
permalink: /posts/2026/05/ms-var-estimation/
tags:
  - Econometría
  - Series de Tiempo
  - VAR
  - Modelos de Cambio de Régimen
  - Python
categories:
  - Métodos Econométricos
excerpt: "Una guía detallada para estimar modelos Markov-Switching VAR desde cero"
---

## Tabla de Contenidos

1. [Introducción](#introducción)
2. [Fundamentos Conceptuales](#fundamentos-conceptuales)
3. [Marco Matemático](#marco-matemático)
4. [Procedimiento de Estimación](#procedimiento-de-estimación)
5. [Implementación en Python](#implementación-en-python)
6. [Interpretación de Resultados](#interpretación-de-resultados)
7. [Consideraciones Prácticas](#consideraciones-prácticas)

---

## Introducción

Un **modelo Markov-Switching VAR (MS-VAR)** combina dos elementos fundamentales:

- **Modelos VAR (Vector Autoregression)**: Sistemas de ecuaciones para múltiples series de tiempo endógenas
- **Cadenas de Markov**: Procesos estocásticos que permiten cambios entre diferentes regímenes o estados

Los MS-VAR son particularmente útiles para modelar datos macroeconómicos que exhiben cambios estructurales, como ciclos económicos, períodos de crisis, o cambios en política monetaria.

### ¿Por qué usar MS-VAR?

1. **Captura de cambios de régimen**: Los parámetros del modelo pueden cambiar en el tiempo
2. **Dinámicas no lineales**: Permite relaciones diferentes entre variables en distintos estados
3. **Análisis de ciclos**: Ideal para estudiar expansiones y recesiones económicas
4. **Flexibilidad**: Más realista que modelos VAR lineales estándar

---

## Fundamentos Conceptuales

### Regímenes y Cadenas de Markov

Una cadena de Markov es un proceso estocástico donde la probabilidad de transición de un estado a otro depende únicamente del estado actual, no del historial pasado.

**Matriz de transición (2 regímenes):**

$$P = \begin{pmatrix} p_{11} & p_{12} \\ p_{21} & p_{22} \end{pmatrix}$$

Donde:
- $p_{ij}$ = probabilidad de transición del régimen $i$ al régimen $j$
- $p_{11} + p_{12} = 1$ y $p_{21} + p_{22} = 1$

### Estructura de un MS-VAR(p)

El modelo MS-VAR con $k$ variables, $p$ rezagos y $M$ regímenes se especifica como:

$$\mathbf{y}_t = \mathbf{c}_{s_t} + \sum_{i=1}^{p} \mathbf{A}_{i,s_t} \mathbf{y}_{t-i} + \boldsymbol{\varepsilon}_{t}$$

Donde:
- $\mathbf{y}_t$ es un vector $k \times 1$ de variables endógenas
- $s_t \in \{1, 2, ..., M\}$ es el régimen en el período $t$
- $\mathbf{c}_{s_t}$ es el vector de constantes específicas del régimen
- $\mathbf{A}_{i,s_t}$ son las matrices de coeficientes específicas del régimen
- $\boldsymbol{\varepsilon}_{t}$ es el vector de innovaciones: $\boldsymbol{\varepsilon}_{t} \sim N(\mathbf{0}, \boldsymbol{\Sigma}_{s_t})$

### Especificación de Volatilidad

La matriz de covarianza también puede depender del régimen:

$$\boldsymbol{\Sigma}_{s_t} = \begin{cases} 
\boldsymbol{\Sigma}_1 & \text{si } s_t = 1 \\
\boldsymbol{\Sigma}_2 & \text{si } s_t = 2 \\
\vdots & \vdots
\end{cases}$$

---

## Marco Matemático

### Función de Verosimilitud

La estimación se realiza por **Máxima Verosimilitud (MLE)** utilizando el algoritmo de **filtrado de Hamilton**.

Para una observación en el período $t$, la densidad condicional es:

$$f(\mathbf{y}_t | \mathcal{I}_{t-1}, \theta) = \sum_{s_t=1}^{M} f(\mathbf{y}_t | s_t, \mathcal{I}_{t-1}, \theta) \cdot P(s_t | \mathcal{I}_{t-1}, \theta)$$

Donde:
- $\mathcal{I}_{t-1}$ es el conjunto de información disponible hasta $t-1$
- $\theta$ es el vector de parámetros a estimar

### Algoritmo de Filtrado de Hamilton

El filtrado secuencial actualiza probabilidades infiero (filtered probabilities) de estar en cada régimen:

**Predicción (predicting regime probability):**
$$P(s_t = j | \mathcal{I}_{t-1}) = \sum_{i=1}^{M} P(s_t = j | s_{t-1} = i) \cdot P(s_{t-1} = i | \mathcal{I}_{t-1})$$

**Actualización (filtering):**
$$P(s_t = j | \mathcal{I}_t) = \frac{f(\mathbf{y}_t | s_t = j, \mathcal{I}_{t-1}) \cdot P(s_t = j | \mathcal{I}_{t-1})}{\sum_{i=1}^{M} f(\mathbf{y}_t | s_t = i, \mathcal{I}_{t-1}) \cdot P(s_t = i | \mathcal{I}_{t-1})}$$

### Suavizado de Probabilidades

Después de la estimación, se pueden obtener probabilidades suavizadas (smoothed probabilities) que incorporan toda la información de la muestra:

$$P(s_t = j | \mathcal{I}_T) \text{ para } t = 1, 2, ..., T$$

---

## Procedimiento de Estimación

### Paso 1: Preparación de Datos

1. **Recolección y limpieza**: Obtén datos de las variables de interés
2. **Verificación de estacionariedad**: Las variables deben ser estacionarias (aplicar diferencias si es necesario)
3. **Normalización**: Considera demerir o estandarizar las series
4. **Selección del período**: Define el período de análisis

```python
import pandas as pd
import numpy as np

# Cargar datos
data = pd.read_csv('datos.csv', index_col='Fecha', parse_dates=True)

# Verificar estacionariedad (test ADF)
from statsmodels.tsa.stattools import adfuller

for col in data.columns:
    adf_result = adfuller(data[col].dropna())
    print(f"{col}: p-value = {adf_result[1]:.4f}")
    if adf_result[1] > 0.05:
        print(f"  → No estacionaria, aplicar diferencias")
        data[col] = data[col].diff()
```

### Paso 2: Determinación de la Especificación

1. **Número de regímenes**: Usualmente 2 o 3. Prueba diferentes especificaciones
2. **Número de rezagos (p)**: Usa criterios como AIC, BIC
3. **Tipo de cambio de régimen**: 
   - Cambio en media (constante y coeficientes VAR)
   - Cambio en volatilidad (matriz de covarianza)
   - Cambio en ambos

```python
# Selección de rezagos con VAR lineal como referencia
from statsmodels.tsa.api import VAR

model_var = VAR(data)
lag_order = model_var.select_lags(maxlags=8)
print(lag_order.summary())

# Usar el orden sugerido por AIC o BIC
p_opt = lag_order.aic  # o lag_order.bic
```

### Paso 3: Estimación

El procedimiento estándar es:

1. **Selecciona especificación (M regímenes, p rezagos)**
2. **Inicializa parámetros**: Estima VAR lineal, usa matriz de covarianza para inicializar
3. **Optimización numérica**: Maximiza la log-verosimilitud mediante algoritmos como BFGS o Nelder-Mead
4. **Extrae probabilidades**: Calcula probabilidades filtradas y suavizadas

### Paso 4: Validación del Modelo

1. **Criterios de información**: AIC, BIC
2. **Test de razón de verosimilitud**: Comparar modelos anidados
3. **Análisis de residuos**: Verificar que sean ruido blanco
4. **Estabilidad**: Verificar que las raíces del sistema están fuera del círculo unitario

---

## Implementación en Python

### Opción 1: Usando la librería `statsmodels`

La librería `statsmodels` ofrece modelos Markov-Switching a través del módulo `markov_regression`.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.markov_regression import MarkovRegression

# Asumamos que 'data' es un DataFrame con variables y está estacionario
# y = data[['Variable1', 'Variable2', 'Variable3']].values

# Especificar modelo MS-VAR(2) con 2 regímenes
# Para MS-VAR completo, necesitamos usar una versión extendida

# Ejemplo con una variable dependiente y variables explicativas
y = data['Variable_Principal'].values
X = data[['Variable_Exogena1', 'Variable_Exogena2']].values

# Crear modelo Markov-Switching
model = MarkovRegression(
    endog=y,
    exog=X,
    k_regimes=2,  # Número de regímenes
    trend='c',     # Incluir constante
    switching_variance=True  # Varianza específica del régimen
)

# Estimar por máxima verosimilitud
results = model.fit(disp=False)

print(results.summary())
```

### Opción 2: Implementación Manual (MS-VAR Completo)

Para un MS-VAR más flexible, aquí mostramos una implementación educativa:

```python
import numpy as np
from scipy.optimize import minimize
from scipy.stats import multivariate_normal
from itertools import product

class MSVAR:
    """
    Implementación de Markov-Switching VAR(p)
    
    Parámetros:
    -----------
    data : ndarray, shape (T, k)
        Series de tiempo multivariada
    p : int
        Número de rezagos
    M : int
        Número de regímenes
    """
    
    def __init__(self, data, p, M):
        self.data = data
        self.p = p
        self.M = M
        self.T, self.k = data.shape
        
        # Crear matriz de datos retrasados
        self.X = self._create_lag_matrix()
        
        # Inicializar parámetros
        self._init_parameters()
    
    def _create_lag_matrix(self):
        """Construir matriz de variables retrasadas"""
        X = np.ones((self.T - self.p, 1))  # Columna de constantes
        
        for i in range(1, self.p + 1):
            X = np.column_stack([X, self.data[self.p-i:-i, :]])
        
        self.y = self.data[self.p:, :]  # Variable dependiente
        return X
    
    def _init_parameters(self):
        """Inicializar estimaciones de parámetros"""
        # Estimar VAR simple por MCO como inicialización
        self.beta = np.linalg.lstsq(self.X, self.y, rcond=None)[0]
        
        # Residuos del VAR simple
        residuals = self.y - self.X @ self.beta
        self.sigma = np.cov(residuals.T)
        
        # Matriz de transición: probabilidades iguales iniciales
        self.P = np.ones((self.M, self.M)) / self.M
        
        # Distribución inicial de regímenes
        self.pi_0 = np.ones(self.M) / self.M
    
    def _reshape_beta(self, beta_vec):
        """Remodelar vector de parámetros en coeficientes por régimen"""
        # beta_vec contiene [beta_1, beta_2, ..., beta_M]
        # Cada beta_j tiene dimensión (1 + k*p,)
        
        beta_regime = {}
        idx = 0
        param_per_regime = 1 + self.k * self.p  # constante + coeficientes
        
        for j in range(self.M):
            beta_regime[j] = beta_vec[idx:idx + param_per_regime]
            idx += param_per_regime
        
        return beta_regime
    
    def _gaussian_density(self, y, X, beta, sigma):
        """Calcular densidad normal multivariada"""
        residual = y - X @ beta
        return multivariate_normal.pdf(residual, mean=np.zeros(self.k), 
                                       cov=sigma)
    
    def filter_hamilton(self, params):
        """
        Algoritmo de filtrado de Hamilton
        
        Calcula las probabilidades filtradas (filtered probabilities)
        de estar en cada régimen en cada período
        """
        # Extraer parámetros
        beta_vec = params[:self.M * (1 + self.k * self.p)]
        sigma_vec = params[self.M * (1 + self.k * self.p):]
        P_vec = params[-self.M**2:]  # Matriz de transición
        
        beta_regime = self._reshape_beta(beta_vec)
        
        # Remodelar covarianzas
        sigma_regime = {}
        idx = 0
        for j in range(self.M):
            n_params = self.k * (self.k + 1) // 2
            # Asumir matriz diagonal para simplificar
            sigma_diag = sigma_vec[j * self.k:(j + 1) * self.k]
            sigma_regime[j] = np.diag(np.exp(sigma_diag))
            idx += n_params
        
        # Remodelar matriz de transición
        P = np.reshape(P_vec[:self.M**2], (self.M, self.M))
        P = np.exp(P) / np.sum(np.exp(P), axis=1, keepdims=True)
        
        # Variables para el filtrado
        eta = np.zeros((self.T - self.p, self.M))  # Densidades condicionales
        xi = np.zeros((self.T - self.p, self.M))   # Probabilidades predecidas
        xi_filtered = np.zeros((self.T - self.p, self.M))  # Probabilidades filtradas
        
        # Período inicial
        xi[0, :] = self.pi_0
        for j in range(self.M):
            eta[0, j] = self._gaussian_density(
                self.y[0, :], 
                self.X[0, :], 
                beta_regime[j], 
                sigma_regime[j]
            )
        
        xi_filtered[0, :] = (eta[0, :] * xi[0, :]) / np.sum(eta[0, :] * xi[0, :])
        
        # Forward iteration
        for t in range(1, self.T - self.p):
            # Predicción
            xi[t, :] = P.T @ xi_filtered[t-1, :]
            
            # Densidad
            for j in range(self.M):
                eta[t, j] = self._gaussian_density(
                    self.y[t, :],
                    self.X[t, :],
                    beta_regime[j],
                    sigma_regime[j]
                )
            
            # Actualización (filtrado)
            xi_filtered[t, :] = (eta[t, :] * xi[t, :]) / np.sum(eta[t, :] * xi[t, :])
        
        return xi_filtered, eta, P
    
    def log_likelihood(self, params):
        """Calcular log-verosimilitud"""
        try:
            xi_filtered, eta, P = self.filter_hamilton(params)
            
            # Log-verosimilitud
            likelihood = np.sum(eta * xi_filtered)
            ll = np.sum(np.log(likelihood + 1e-10))  # Evitar log(0)
            
            return -ll  # Retornar negativo para minimizar
        except:
            return 1e10  # Penalizar parámetros inválidos
    
    def fit(self, method='BFGS'):
        """
        Estimar modelo por máxima verosimilitud
        
        Parámetros:
        -----------
        method : str
            Método de optimización ('BFGS', 'Nelder-Mead', etc.)
        """
        # Inicializar vector de parámetros
        n_params = self.M * (1 + self.k * self.p) + self.M * self.k + self.M**2
        params_0 = np.random.randn(n_params) * 0.1
        
        # Optimización
        result = minimize(
            self.log_likelihood,
            params_0,
            method=method,
            options={'maxiter': 1000, 'disp': True}
        )
        
        self.params_opt = result.x
        self.ll_opt = -result.fun
        
        # Obtener probabilidades filtradas finales
        xi_filtered, eta, P = self.filter_hamilton(self.params_opt)
        self.filtered_probs = xi_filtered
        self.transition_matrix = P
        
        return result
    
    def smoothed_probabilities(self):
        """
        Calcular probabilidades suavizadas usando Rauch smoother
        
        Retorna:
        --------
        smoothed_probs : ndarray, shape (T-p, M)
            Probabilidades suavizadas de cada régimen
        """
        xi_filtered = self.filtered_probs
        P = self.transition_matrix
        
        T = xi_filtered.shape[0]
        smoothed = np.zeros_like(xi_filtered)
        smoothed[-1, :] = xi_filtered[-1, :]
        
        # Backward iteration
        for t in range(T - 2, -1, -1):
            for j in range(self.M):
                for i in range(self.M):
                    smoothed[t, j] += (P[j, i] * smoothed[t+1, i] / 
                                       (P[j, :] @ xi_filtered[t+1, :] + 1e-10) 
                                       * xi_filtered[t, j])
        
        return smoothed
```

### Ejemplo de Uso Completo

```python
# Generar datos simulados para demostración
np.random.seed(42)
T = 500

# Régimen 1: Media baja, baja volatilidad
# Régimen 2: Media alta, alta volatilidad
s_true = np.random.choice([0, 1], size=T, p=[0.7, 0.3])

# Parámetros por régimen
y = np.zeros((T, 2))
y[0, :] = np.random.randn(2)

for t in range(1, T):
    if s_true[t] == 0:
        y[t, :] = 0.5 + 0.5 * y[t-1, :] + np.random.randn(2) * 0.5
    else:
        y[t, :] = 2.0 + 0.3 * y[t-1, :] + np.random.randn(2) * 1.5

# Estimar modelo MS-VAR(1) con 2 regímenes
ms_var = MSVAR(y, p=1, M=2)
result = ms_var.fit(method='BFGS')

print(f"Log-verosimilitud: {ms_var.ll_opt:.4f}")

# Obtener probabilidades
filtered_probs = ms_var.filtered_probs
smoothed_probs = ms_var.smoothed_probabilities()

# Visualizar resultados
fig, axes = plt.subplots(3, 1, figsize=(12, 8))

# Serie original
axes[0].plot(y, label=['Var1', 'Var2'], alpha=0.7)
axes[0].set_title('Series Originales')
axes[0].legend()
axes[0].grid(True)

# Probabilidades filtradas
axes[1].plot(filtered_probs[:, 0], label='P(Régimen 1 | t)', alpha=0.7)
axes[1].plot(filtered_probs[:, 1], label='P(Régimen 2 | t)', alpha=0.7)
axes[1].fill_between(range(len(filtered_probs)), 0, filtered_probs[:, 1], 
                      alpha=0.3, color='orange')
axes[1].set_title('Probabilidades Filtradas')
axes[1].set_ylim([0, 1])
axes[1].legend()
axes[1].grid(True)

# Probabilidades suavizadas
axes[2].plot(smoothed_probs[:, 0], label='P(Régimen 1 | T)', alpha=0.7)
axes[2].plot(smoothed_probs[:, 1], label='P(Régimen 2 | T)', alpha=0.7)
axes[2].fill_between(range(len(smoothed_probs)), 0, smoothed_probs[:, 1],
                      alpha=0.3, color='orange')
axes[2].set_title('Probabilidades Suavizadas')
axes[2].set_ylim([0, 1])
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()
```

---

## Interpretación de Resultados

### 1. Matriz de Transición

La matriz de transición $P$ describe las probabilidades de cambio entre regímenes:

$$P = \begin{pmatrix} 0.95 & 0.05 \\ 0.20 & 0.80 \end{pmatrix}$$

**Interpretación**:
- Probabilidad de permanecer en régimen 1: 95%
- Probabilidad de cambiar de régimen 1 a 2: 5%
- Probabilidad de cambiar de régimen 2 a 1: 20%
- Probabilidad de permanecer en régimen 2: 80%

**Duración esperada** en cada régimen:

$$E[\text{duración}_i] = \frac{1}{1 - p_{ii}}$$

Para nuestro ejemplo:
- Régimen 1: $1/(1-0.95) = 20$ períodos
- Régimen 2: $1/(1-0.80) = 5$ períodos

### 2. Parámetros por Régimen

Los coeficientes VAR pueden variar significativamente entre regímenes:

```
Régimen 1 (Expansión):
y_1,t = 0.5 + 0.6 * y_{1,t-1} + 0.1 * y_{2,t-1} + ε_1,t
y_2,t = 0.3 + 0.2 * y_{1,t-1} + 0.7 * y_{2,t-1} + ε_2,t

Régimen 2 (Recesión):
y_1,t = -1.0 + 0.3 * y_{1,t-1} + 0.3 * y_{2,t-1} + ε_1,t
y_2,t = -0.5 + 0.5 * y_{1,t-1} + 0.4 * y_{2,t-1} + ε_2,t
```

**Análisis**:
- La constante es más baja en el régimen 2 (recesión)
- La persistencia ($\sum A_i$) puede variar entre regímenes
- Las interacciones cruzadas entre variables pueden cambiar

### 3. Probabilidades Filtradas vs. Suavizadas

- **Filtradas**: $P(s_t = j | \mathcal{I}_t)$ - Probabilidad usando información hasta periodo $t$
  - Se actualizan secuencialmente
  - Útiles para análisis en tiempo real

- **Suavizadas**: $P(s_t = j | \mathcal{I}_T)$ - Probabilidad usando toda la muestra
  - Generalmente más precisas y menos ruidosas
  - Ideales para análisis retrospectivo

### 4. Log-Verosimilitud y Criterios de Información

**Comparación de modelos**:
- Modelo 1: MS-VAR(2, 2) - Log-LL: -1543.2, AIC: 3124.4, BIC: 3298.7
- Modelo 2: MS-VAR(2, 3) - Log-LL: -1501.5, AIC: 3041.0, BIC: 3287.8
- Modelo 3: VAR(2) lineal - Log-LL: -1823.4, AIC: 3664.8, BIC: 3856.2

**Test de razón de verosimilitud**: Comparar modelos anidados
$$LR = -2(LL_{restringido} - LL_{irrestringido}) \sim \chi^2_{gl}$$

---

## Consideraciones Prácticas

### 1. Selección del Número de Regímenes

**Métodos**:
- Estima modelos con $M = 1, 2, 3, ..., 5$ regímenes
- Compara mediante AIC/BIC
- El modelo con mayor log-LL no siempre es el mejor (problema de sobreparametrización)

**Regla práctica**:
- 2-3 regímenes son típicos en aplicaciones macroeconómicas
- Más de 4 regímenes raramente añaden información

### 2. Identificación de Regímenes

El modelo MS-VAR es invariante a permutaciones de regímenes:
- El régimen 1 en una estimación podría ser el régimen 2 en otra
- Importante: Relabel los regímenes para interpretación consistente

```python
# Si el régimen con media más alta debería ser "Expansión"
if np.mean(smoothed_probs[np.mean(y[filtered_probs[:, 0] > 0.5], axis=0)]) < \
   np.mean(y[filtered_probs[:, 1] > 0.5], axis=0):
    # Intercambiar regímenes
    filtered_probs = filtered_probs[:, [1, 0]]
    smoothed_probs = smoothed_probs[:, [1, 0]]
```

### 3. Diagnósticos de Residuos

Después de estimar el modelo:

```python
# Extraer residuos de cada régimen
residuals_regime1 = y[filtered_probs[:, 0] > 0.5] - predictions_regime1
residuals_regime2 = y[filtered_probs[:, 1] > 0.5] - predictions_regime2

# Test de normalidad
from scipy.stats import shapiro
for i, resid in enumerate([residuals_regime1, residuals_regime2]):
    stat, p = shapiro(resid)
    print(f"Régimen {i+1} Shapiro-Wilk: p-value = {p:.4f}")

# Test de autocorrelación
from statsmodels.stats.diagnostic import acorr_ljungbox
for i, resid in enumerate([residuals_regime1, residuals_regime2]):
    lb_test = acorr_ljungbox(resid, nlags=10, return_df=True)
    print(f"Régimen {i+1} Ljung-Box: p-values = {lb_test['lb_pvalue'].values}")
```

### 4. Análisis de Impulso-Respuesta (IRF)

Las funciones impulso-respuesta pueden variar según el régimen:

```python
# IRF en régimen 1
A_lag1_reg1 = beta_regime[1][:k, :]  # Matriz de coeficientes
irf_reg1 = compute_irf(A_lag1_reg1, periods=20)

# IRF en régimen 2
A_lag1_reg2 = beta_regime[2][:k, :]
irf_reg2 = compute_irf(A_lag1_reg2, periods=20)

# Graficar comparación
plt.figure(figsize=(12, 5))
plt.plot(irf_reg1[:, 0, 1], label='Régimen 1: Shock en Var2 → Var1')
plt.plot(irf_reg2[:, 0, 1], label='Régimen 2: Shock en Var2 → Var1')
plt.legend()
plt.grid(True)
plt.show()
```

### 5. Forecast con Cambio de Régimen

**Predicción de una serie de tiempo MS-VAR**:

Para una predicción condicional en el régimen:
$$\hat{\mathbf{y}}_{t+h} = \mathbf{c}_j + \mathbf{A}_j \hat{\mathbf{y}}_{t+h-1} + ...$$

Para predicción incondicional (ponderada por probabilidades):
$$\mathbb{E}[\mathbf{y}_{t+h}] = \sum_{j=1}^{M} P(s_{t+h} = j) \hat{\mathbf{y}}_{t+h|j}$$

---

## Conclusión

Los modelos MS-VAR ofrecen una herramienta poderosa para capturar:
- **Dinámicas no lineales** en series macroeconómicas
- **Cambios estructurales** en la economía
- **Diferentes comportamientos** en expansiones y recesiones

La estimación requiere:
1. **Datos limpios y estacionarios**
2. **Selección cuidadosa** de especificación
3. **Validación exhaustiva** del modelo
4. **Interpretación económica** coherente de resultados

Para aplicaciones avanzadas, considera extensiones como:
- **TVTP-VAR**: Probabilidades de transición tiempo-variante
- **Factor Models MS-VAR**: Incorporar factores latentes
- **Asymmetric MS-VAR**: Dinámicas asimétricas entre regímenes

---

## Referencias

- Hamilton, J. D. (1989). "A New Approach to the Economic Analysis of Nonstationarity." Econometrica, 57(2), 357-384.
- Krolzig, H. M. (1997). "Markov-Switching Vector Autoregressions: Modelling, Statistical Inference and Application to Business Cycle Analysis." Springer.
- Kim, C. J., & Nelson, C. R. (1999). "State-Space Models with Regime Switching: Classical and Gibbs-Sampling Approaches with Applications." MIT Press.
- Guidolin, M., Pedio, M., & Timmermann, A. (2018). "Optimal Portfolio Choice with Regime-Switching, Skew and Switching Costs." Journal of Economic Dynamics and Control, 92, 115-142.
