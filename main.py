from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="API de riesgo crediticio")

RUTA_MODELO = Path(__file__).parent / "modelo_riesgo.pkl"
artefactos = joblib.load(RUTA_MODELO)
modelo = artefactos["modelo"]
scaler = artefactos["scaler"]
encoder = artefactos["encoder"]
columnas_numericas = list(artefactos["columnas_numericas"])
columnas_categoricas = list(artefactos["columnas_categoricas"])

# Solo se usa si las clases del modelo son numéricas (0, 1, 2)
NIVELES = {0: "Bajo", 1: "Medio", 2: "Alto"}


# ----------------------------------------------------------------------
# Esquemas de la API
# ----------------------------------------------------------------------
class SolicitudCredito(BaseModel):
    edad: int = Field(ge=18, le=100)
    ingreso_mensual_HNL: float = Field(gt=0)
    antiguedad_laboral_anios: float = Field(ge=0)
    monto_prestamo_HNL: float = Field(gt=0)
    plazo_meses: int = Field(gt=0)
    tasa_interes_anual_pct: float = Field(gt=0)
    historial_crediticio: Literal["Bueno", "Regular", "Malo", "Sin historial"]
    creditos_activos: int = Field(ge=0)
    pagos_atrasados_12m: int = Field(ge=0)
    relacion_deuda_ingreso: float = Field(ge=0)
    tiene_hipoteca: Literal["Sí", "No"]
    tipo_empleo: Literal["Permanente", "Independiente", "Temporal", "Público"]
    estado_civil: Literal["Soltero", "Casado", "Divorciado", "Unión libre"]
    nivel_educativo: Literal["Primaria", "Secundaria", "Universitaria", "Posgrado"]


class RespuestaPrediccion(BaseModel):
    riesgo_crediticio: Literal["Bajo", "Medio", "Alto"]
    confianza: float = Field(ge=0, le=1)
    probabilidades: dict[str, float]


# ----------------------------------------------------------------------
# Lógica de predicción
# ----------------------------------------------------------------------
def nombre_clase(clase) -> str:
    """Soporta clases de texto ("Bajo") o numéricas (0, 1, 2)."""
    if isinstance(clase, str):
        return clase.capitalize()
    return NIVELES[int(clase)]


def predecir(datos: dict) -> dict:
    df = pd.DataFrame([datos])

    X_num = scaler.transform(df[columnas_numericas])
    X_cat = encoder.transform(df[columnas_categoricas])
    X = np.hstack((X_num, X_cat))

    probabilidades = modelo.predict_proba(X)[0]
    indice = int(np.argmax(probabilidades))

    return {
        "riesgo_crediticio": nombre_clase(modelo.classes_[indice]),
        "confianza": round(float(probabilidades[indice]), 4),
        "probabilidades": {
            nombre_clase(c): float(p)
            for c, p in zip(modelo.classes_, probabilidades)
        },
    }


# ----------------------------------------------------------------------
# Endpoints de la API
# ----------------------------------------------------------------------
@app.get("/")
def inicio():
    return {"estado": "API funcionando", "documentacion": "/docs"}


@app.post("/predict", response_model=RespuestaPrediccion)
def predict(solicitud: SolicitudCredito):
    try:
        return predecir(solicitud.model_dump())
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error al predecir: {error}")

