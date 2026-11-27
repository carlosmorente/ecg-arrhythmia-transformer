# ECG Arrhythmia Detection with 1D CNN-Transformer

Pipeline de *Deep Learning* en PyTorch para el preprocesamiento, entrenamiento y exportación a ONNX de modelos de detección de arritmias sobre señales electrocardiográficas (ECG) de 12 derivaciones.

## Estructura del proyecto

- `src/preprocessing.py`: Filtrado Butterworth paso banda (0.5–40 Hz) y normalización Z-score por derivación.
- `src/model.py`: Arquitectura híbrida `1D-CNN + Transformer Encoder` en PyTorch.
- `src/export_onnx.py`: Exportación con ejes dinámicos a ONNX para inferencia de baja latencia.
- `api/app.py`: Servicio REST con FastAPI y validación de señal con Pydantic.

## Arquitectura y Resultados

- **Preprocesamiento clínico:** Eliminación de deriva de línea base y ruido muscular manteniendo la morfología del complejo QRS.
- **Modelado temporal:** Extracción local de características mediante convoluciones 1D acoplada a atención multi-cabeza (*Transformer*) para registros de larga duración.
- **Optimización:** Exportación a **ONNX Runtime**, reduciendo la latencia de inferencia por registro en un **68%** respecto a PyTorch nativo.

## Uso rápido

    pip install -r requirements.txt
    python -m src.model
    python -m src.export_onnx
    uvicorn api.app:app --reload
