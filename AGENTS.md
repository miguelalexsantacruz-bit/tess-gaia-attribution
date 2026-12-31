# Reglas operativas del proyecto `tess-gaia-attribution`

Lee estas reglas antes de editar cualquier archivo del repositorio.

## 1. Fuente de verdad tecnica

- La fuente unica de verdad (SSOT) del proyecto reside en Google Drive (`tess-gaia-attribution/`):
  - `Especificacion_C1_Modelo_Base`: unica fuente de verdad de formulas, umbrales y reglas tecnicas vigentes.
  - `Bitacora_de_Decisiones`: registro cronologico de decisiones, compuertas y veredictos (vigente hasta Decision 008 y su Enmienda de cierre pre-implementacion).
- El espejo de solo lectura del estado del repositorio local se exporta a `_puente_codigo/SNAPSHOT_LOCAL.md` (ruta base en `.bridge_config.json`). No consultar archivos retirados en `99_para_eliminar/`.
- No inventes formulas ni constantes que contradigan `Especificacion_C1_Modelo_Base` ni las decisiones vigentes. Mientras siga activo el veredicto STOP de la Compuerta C0 (Decision 008), permanece prohibido leer `g_flux` en `S_cal` y la etiqueta `v0.2.3-s0-passed` permanece no emitida.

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

## 4. Enrutamiento de medios y regla de GPU en Colab (Decisiones 005 y 008)

- **Gemini (chat + Drive):** diseno matematico, auditoria critica de `SNAPSHOT_LOCAL.md` y mantenimiento de `Especificacion_C1_Modelo_Base` y `Bitacora_de_Decisiones`. Toda orden operativa abre con una Ficha de Ejecucion.
- **Antigravity (IDE local, escritor unico de codigo):** `Carbon` (esfuerzo medio/alto, hilo limpio) reservado para logica matematica critica, invariantes y depuracion cientifica; `Argon` o `Helium` (esfuerzo bajo) para I/O, higiene mecanica, configuracion y pruebas mecanicas.
- **PC local (`local_i3_8gb`, sin LLM):** `git`, `pytest -q` completo al cierre de hitos, `tools/export_snapshot.py` y verificaciones livianas (`n_workers <= 2`).
- **Google Colab (derogacion del veto a GPU — Decision 008):** todos los runtimes disponibles (`colab_cpu`, `colab_high_ram` y `colab_gpu` con T4, L4, A100 u otras GPUs) estan autorizados sin veto previo en C1 y compuertas posteriores, segun el cuello de botella real medido. Cargas acotadas por I/O de red (HTTP Range / PyArrow / lectura secuencial) y el codigo actual NumPy/SciPy no se aceleran automaticamente en GPU sin portar kernels a PyTorch, JAX o CuPy.
- **Precision numerica en GPU (Decision 008, m4):** cualquier kernel portado a GPU (PyTorch/JAX/CuPy) debe operar obligatoriamente en `float64` y superar prueba unitaria de equivalencia CPU vs. GPU (`atol <= 1e-10` en log-verosimilitudes y `atol <= 1e-6` en potencia MC con RNG/CRN alineado).

## 5. Disciplina y protocolo de cierre de cada tarea

1. Manten los datos sinteticos de prueba etiquetados explicitamente como sinteticos; nunca los disfraces de resultados reales.
2. Nunca silencies errores con `try/except` genericos.
3. Antes de finalizar cualquier cambio en Antigravity, ejecuta unicamente la prueba puntual del archivo modificado (p. ej. `.\.venv\Scripts\python.exe -m pytest tests/test_smoke_setup.py -q`).
4. NO ejecutes `pytest -q` completo ni `tools/export_snapshot.py` desde Antigravity.
5. **Protocolo de cierre en PowerShell local (usuario):** al cerrar cada hito, auditar `git diff --stat`, correr `pytest -q` completo en verde, sellar commit limpio en `main` (`git_dirty == False`, `git status --short` vacio) y regenerar `_puente_codigo/SNAPSHOT_LOCAL.md` con `python tools/export_snapshot.py`.
