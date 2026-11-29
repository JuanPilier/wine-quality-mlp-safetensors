# Predicción de Calidad del Vino — MLP y `.safetensors`

Proyecto de red neuronal tipo Perceptrón Multicapa (**WineMLPModel**) para predecir la calidad del vino utilizando el dataset `codesignal/wine-quality` de Hugging Face.

## Arquitectura y entrenamiento
- **Modelo:** Perceptrón Multicapa (`WineMLPModel`) con capas ocultas de 32 y 16 neuronas.
- **Activación y normalización:** ReLU y `BatchNorm1d`, con inicialización Kaiming.
- **Optimización y pérdida:** SGD con momentum y Nesterov, entrenado con `MSELoss` y pruebas comparando épocas para mejorar la convergencia.
- **Exportación:** Pesos entrenados guardados en formato `.safetensors`.

## Archivos en el repositorio
- Script de entrenamiento del modelo en Python.
- Archivo de pesos exportado en formato `.safetensors`.
