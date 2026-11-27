> 🇬🇧 [English](../local_ci.md) · 🇪🇸 Español

# Calificación local y selección de pruebas afectadas

`puremacro` incluye herramientas ligeras bajo `tools/` para reproducir localmente
la matriz de integración continua de GitHub Actions y ejecutar verificaciones
rápidas y focalizadas antes de subir cambios.

---

## Calificación local

`tools/local_ci.py` ejecuta perfiles de CI estandarizados usando únicamente la
biblioteca estándar de Python y guarda reportes estructurados (`report.json`,
`report.md` y archivos `.log` por paso) en `reviews/local-ci/<marca UTC>/`:

- **`quick`**: selecciona pruebas afectadas mediante `tools/affected_tests.py` y
  asegura la inclusión de `tests/test_public_api.py`.
- **`track --paths ...`**: ejecuta `pytest` sobre rutas o nodeids explícitos.
- **`full`**: ejecuta la matriz completa de calificación:
  1. `pytest -n 10 --dist loadfile --no-loadscope-reorder` en `.venv311` (o `--python`) con `PUREMACRO_TIMING_SCALE=3`, `PUREMACRO_LLM_MODE=cache` y variables BLAS de un solo hilo (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`);
  2. la misma suite `pytest` en `.venv` (Python 3.14), salvo que se pase `--single-python` (con respaldo secuencial si `pytest-xdist` no está instalado);
  3. `mypy puremacro --ignore-missing-imports` de forma nativa y con `--platform win32 --no-incremental`;
  4. `python tools/release_check.py --no-tests`;
  5. `mkdocs build --strict --site-dir <tmpdir>/pm-site`;
  6. `python -m build --wheel` en un directorio temporal seguido de `tools/check_installed_examples.py <whl>`;
  7. paso opcional `--opt-in`: `pytest -m "slow or reference or replication"`.

Todo paso cuya herramienta o entorno virtual falte (`mkdocs`, el módulo `build`,
`.venv`) se marca como **omitido** (`skipped`) con su motivo explícito y nunca
instala paquetes. `PYTHONPATH` apunta a la raíz del repositorio evaluado en
los subprocesos de Python para que un *worktree* pruebe siempre su propio árbol.

```bash
# Simulación en seco y resumen JSON del plan de pasos
python tools/local_ci.py full --report-only

# Verificación rápida según archivos modificados
python tools/local_ci.py quick

# Pruebas focalizadas para una rama de trabajo
python tools/local_ci.py track --paths tests/test_tools_local_ci.py tests/test_public_api.py

# Matriz completa en un solo Python o incluyendo marcadores opt-in
python tools/local_ci.py full --single-python
python tools/local_ci.py full --opt-in
```

Opciones principales disponibles en los perfiles:

- `--python <ruta>`: especifica el intérprete Python principal (por defecto `.venv311/bin/python`, con respaldo al `.venv311` del checkout principal desde un *worktree* o `sys.executable`).
- `--workers <n>`: número de trabajadores `pytest-xdist` (por defecto `10`).
- `--report-only`: escribe `report.json` / `report.md` e imprime el plan JSON sin ejecutar los comandos.
- `--repo <ruta>` / `--report-dir <ruta>`: sobrescribe el repositorio objetivo o la carpeta de salida del reporte.

---

## Selección de pruebas afectadas (`tools/affected_tests.py`)

`tools/affected_tests.py` analiza `puremacro/` con el módulo `ast` de Python
(resolviendo importaciones absolutas y relativas), recopila los archivos
cambiados en git (`<base>...HEAD`, cambios sin confirmar, preparados y sin
seguimiento), calcula la clausura transitiva inversa y selecciona los archivos
de prueba en `tests/` y `puremacro/tests/` cuyas importaciones tocan la clausura.

- `tests/test_public_api.py` y `tests/test_bilingual_docs.py` se incluyen siempre que existan.
- `tests/test_docs_code_blocks.py` se añade cuando cambia algún archivo en `docs/`.
- Los archivos de prueba modificados o nuevos se incluyen siempre.

```bash
python tools/affected_tests.py --print
python tools/affected_tests.py --explain --base main
```

---

## Carga perezosa en el paquete principal

`puremacro/__init__.py` usa `__getattr__` de PEP 562 (junto con
`TYPE_CHECKING` y `__dir__`) para cargar `build_climate_panel` y
`build_financial_panel` en el primer acceso al atributo, evitando importar
`numpy`, `pandas` y `pyarrow` de manera anticipada al ejecutar `import puremacro`.

```python
import os
import subprocess
import sys
from pathlib import Path
import puremacro

repo_root = str(Path(puremacro.__file__).resolve().parents[1])
env = dict(os.environ, PYTHONPATH=repo_root)
subprocess.run(
    [sys.executable, "-c", "import sys, puremacro; assert 'pandas' not in sys.modules"],
    env=env,
    check=True,
)
assert "build_climate_panel" in dir(puremacro)
assert puremacro.__version__
```
