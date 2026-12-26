# Reglas operativas del proyecto `tess-gaia-attribution`

Lee estas reglas antes de editar cualquier archivo del repositorio.

## 1. Fuente de verdad tecnica

- El contrato matematico vigente de la Compuerta C1 esta en la carpeta puente de Google Drive (`_puente_codigo/CONTRATO_C1_ACTIVO.md`, ruta exacta registrada en `.bridge_config.json`).
- No inventes formulas ni constantes que contradigan la Especificacion C1 ni las Decisiones 001 a 004.

## 2. Prohibiciones estrictas (Decision 002 y 004)

- **Prohibido** usar jitter intra-sector como interferometro sub-pixel.
- **Prohibido** usar fotometria o colores Gaia `BP/RP` en pares con separacion `< 3.5"` o exceso fotometrico `|C*| > 3 * sigma_C*(G)`.
- **Prohibido** asumir garantias de prediccion conforme fuera de distribucion; usar calibracion empirica estratificada.
- **Prohibido** estimar `sigma_jit,k` a priori mediante MAD/IQR sobre la serie completa de la candidata.
- **Prohibido** estimar covarianza espacial placebo sobre el propio recorte variable.
- **Prohibido** usar `rejected_by_variability` para descartar epocas de Gaia DR4 (solo `rejected_by_photometry` o `sigma <= 0`).
- **Prohibido** pasar flujos `f_{k,i}` a la Pre-prueba S0 (`diagnostics/pretest_s0.py`).
- **Nivel 2 (aprendizaje residual)** permanece congelado y podado por defecto hasta superar la compuerta de la Seccion 7.5.

## 3. Arquitectura de modulos (`src/tess_gaia_attribution/`)

- `config.py`: constantes congeladas [VERIFICADO] y contenedores de calibracion [VACIO / PENDIENTE de S_cal].
- `types.py`: estructuras de entrada/salida con unidades explicitas (`e- s-1`, `px`, `arcsec`, `d` BTJD, `rad`, `mag`, `nats`).
- `level0/`: diferencial TESS (3.1), techos fisicos y membresia K (3.2), covarianza y GH 2D 3x3 (3.3), verosimilitud y protocolo `PRFModel`.
- `level1/`: conversion `TCB -> TDB -> BTJD` (4.1), mascara AF por angulo de barrido `< 2.5"` y umbral `0.80"` (4.1), plantillas (4.2), prior de profundidad (4.2), grilla de efemerides `(T_mid, P)` y regimenes B1/B2/B3 (4.3), verosimilitud en flujo bruto (4.2-4.3), potencia MC (4.4).
- `fusion/`: fusion bayesiana acoplada en `alpha_k` (5.1), compuerta de mundo abierto `model_rejected` (5.1), residuo `R1` (ZCA, mezcla, PIT, Q1, H1) (5.2).
- `diagnostics/`: tests de escala Hausman/`D^2_jk` (3.4) y Pre-prueba S0 (7.2).

## 4. Disciplina de cierre de cada tarea

1. Manten los datos sinteticos de prueba etiquetados explicitamente como sinteticos; nunca los disfraces de resultados reales.
2. Nunca silencies errores con `try/except` genericos.
3. Antes de finalizar cualquier cambio en el repositorio, ejecuta unicamente la prueba puntual del archivo modificado (p. ej. `.\.venv\Scripts\python.exe -m pytest tests/test_smoke_setup.py -q`).
4. NO ejecutes `pytest -q` completo ni `tools/export_snapshot.py`; ambos los corre el usuario desde PowerShell local al cerrar cada hito.
