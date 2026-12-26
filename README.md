# tess-gaia-attribution

Paquete replicable de codigo para la Compuerta C1 (Nivel 0 TESS + Nivel 1 Gaia DR4 banda G, fusion acoplada, residuo R1 y Pre-prueba S0).

## Regla de entornos (Decision 003 actualizada)

- **Disco local (`D:\Proyectos\tess-gaia-attribution`)**: codigo fuente (`src/`, `tests/`, `tools/`, `notebooks/`), `.venv/` y `.git/`. Nunca mover `.git/` ni `.venv/` a Google Drive.
- **Google Drive (`tess-gaia-attribution/`)**: `Especificacion_C1_Modelo_Base`, `Bitacora_de_Decisiones`, `datos_pesados/` y la carpeta puente `_puente_codigo/`.
- **Puente automatico (`_puente_codigo/`)**:
  - `CONTRATO_C1_ACTIVO.md`: espejo en texto plano del contrato vigente para que Antigravity lo lea directo desde disco.
  - `SNAPSHOT_LOCAL.md`: espejo automatico del arbol, codigo fuente y salida real de `pytest` generado por `tools/export_snapshot.py`.

## Comandos minimos

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools\export_snapshot.py
```
