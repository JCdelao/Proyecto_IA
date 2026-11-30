import os

import gradio as gr
import requests


# ----------------------------------------------------------------------
# Conexión con la API
# ----------------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")
TIMEOUT_SEGUNDOS = 10
PUERTO_AGENTE = int(os.getenv("PUERTO_AGENTE", "7860"))


# ----------------------------------------------------------------------
# Reglas de decisión del agente (enunciado)
# ----------------------------------------------------------------------
DECISIONES = {
    "Bajo": "Aprobar solicitud con condiciones estándar.",
    "Medio": "Solicitar documentación adicional y evaluar nuevamente.",
    "Alto": "Rechazar solicitud y recomendar educación financiera.",
}

# Por debajo de esta confianza, el agente sugiere revisión manual.
CONFIANZA_MINIMA = 0.5

# Capacidad de pago: si la cuota mensual del préstamo supera esta proporción
# del ingreso, el agente rechaza la solicitud sin importar lo que diga el modelo.
# 1.0 = la cuota no puede superar el 100 % del ingreso. Un banco suele usar 0.4 o 0.5.
LIMITE_CUOTA_INGRESO = 1.0

# Relación deuda/ingreso más alta que existe en el dataset (el modelo no conoce valores mayores).
RELACION_MAXIMA_MODELO = 1.2


# ----------------------------------------------------------------------
# Interfaz Gradio con validación campo por campo
# ----------------------------------------------------------------------
# clave: (etiqueta, debe_ser_entero, minimo, minimo_incluido, maximo)
REGLAS_NUMERICAS = {
    "edad": ("Edad", True, 18, True, 100),
    "ingreso_mensual_HNL": ("Ingreso mensual", False, 0, False, None),
    "antiguedad_laboral_anios": ("Antigüedad laboral", False, 0, True, None),
    "monto_prestamo_HNL": ("Monto del préstamo", False, 0, False, None),
    "plazo_meses": ("Plazo", True, 0, False, None),
    "tasa_interes_anual_pct": ("Tasa de interés", False, 0, False, None),
    "creditos_activos": ("Créditos activos", True, 0, True, None),
    "pagos_atrasados_12m": ("Pagos atrasados", True, 0, True, None),
}

# Orden en que se reciben los campos en las funciones de Gradio
ORDEN = [
    "edad", "estado_civil", "nivel_educativo", "tipo_empleo",
    "antiguedad_laboral_anios", "ingreso_mensual_HNL",
    "monto_prestamo_HNL", "plazo_meses", "tasa_interes_anual_pct",
    "historial_crediticio", "creditos_activos", "pagos_atrasados_12m",
    "tiene_hipoteca",
]
CLAVES_NUMERICAS = [k for k in ORDEN if k in REGLAS_NUMERICAS]


def error_numero(clave: str, valor) -> str:
    """Devuelve el mensaje de error de un campo numérico ('' si es válido)."""
    etiqueta, entero, minimo, incluido, maximo = REGLAS_NUMERICAS[clave]
    if entero and float(valor) != int(valor):
        return f"{etiqueta} debe ser un número entero (sin decimales)."
    if incluido and valor < minimo:
        return f"{etiqueta} no puede ser menor que {minimo}."
    if not incluido and valor <= minimo:
        return f"{etiqueta} debe ser mayor que {minimo}."
    if maximo is not None and valor > maximo:
        return f"{etiqueta} no puede ser mayor que {maximo}."
    return ""


def vacio(valor) -> bool:
    return valor is None or valor == ""


def revisar(*valores):
    """Se ejecuta cada vez que cambia un campo: marca errores y
    activa o desactiva el botón Evaluar."""
    datos = dict(zip(ORDEN, valores))
    errores, faltantes = {}, 0

    for clave in ORDEN:
        valor = datos[clave]
        if vacio(valor):
            faltantes += 1
        elif clave in REGLAS_NUMERICAS:
            mensaje = error_numero(clave, valor)
            if mensaje:
                errores[clave] = mensaje

    mensajes = [
        gr.Markdown(value=f"**{errores[k]}**", visible=True)
        if k in errores
        else gr.Markdown(value="", visible=False)
        for k in CLAVES_NUMERICAS
    ]

    if errores:
        estado = "Corrige los campos marcados para poder continuar."
    elif faltantes:
        estado = f"Faltan **{faltantes}** campo(s) por completar."
    else:
        estado = "Todo correcto. Ya puedes presionar **Evaluar**."

    calculo = calcular_relacion(datos)
    if calculo:
        cuota, relacion = calculo
        texto_calculo = (f"**Cuota mensual estimada:** L {cuota:,.2f} &nbsp;·&nbsp; "
                         f"**Relación deuda/ingreso (calculada):** {relacion:.2f}")
        if cuota > datos["ingreso_mensual_HNL"]:
            texto_calculo += (f"\n\n**Advertencia:** la cuota mensual (L {cuota:,.2f}) supera "
                              f"el ingreso mensual (L {datos['ingreso_mensual_HNL']:,.2f}). "
                              "El préstamo no se podría pagar con este ingreso.")
    else:
        texto_calculo = TEXTO_CALCULO_PENDIENTE

    listo = not errores and faltantes == 0
    return [*mensajes, texto_calculo, estado, gr.Button(interactive=listo)]


# ----------------------------------------------------------------------
# Consulta a la API (/predict) con manejo de errores
# ----------------------------------------------------------------------
def consultar_api(datos: dict) -> dict:
    """Envía la solicitud a /predict y devuelve su respuesta.
    Si algo falla, lanza gr.Error con un mensaje claro para el usuario."""
    try:
        respuesta = requests.post(API_URL, json=datos, timeout=TIMEOUT_SEGUNDOS)
    except requests.exceptions.ConnectionError:
        raise gr.Error(f"No se pudo conectar con la API en {API_URL}. "
                       "Verifique que esté en ejecución.")
    except requests.exceptions.Timeout:
        raise gr.Error(f"La API no respondió en {TIMEOUT_SEGUNDOS} segundos.")
    except requests.exceptions.RequestException as error:
        raise gr.Error(f"Error de comunicación con la API: {error}")

    if respuesta.status_code == 422:
        try:
            campos = ", ".join(str(e["loc"][-1]) for e in respuesta.json()["detail"])
        except (ValueError, KeyError, TypeError):
            campos = "no especificados"
        raise gr.Error(f"La API rechazó los datos. Campos inválidos: {campos}")
    if respuesta.status_code != 200:
        raise gr.Error(f"La API respondió con un error (código {respuesta.status_code}).")

    try:
        resultado = respuesta.json()
    except ValueError:
        raise gr.Error("La API respondió en un formato que no es JSON.")

    if resultado.get("riesgo_crediticio") not in DECISIONES:
        raise gr.Error("La respuesta de la API no trae un nivel de riesgo válido.")
    return resultado


# ----------------------------------------------------------------------
# Justificación de la decisión
# ----------------------------------------------------------------------
# Umbrales tomados del dataset: en esos rangos el riesgo promedio sube o baja.
def factores_de_riesgo(datos: dict) -> list[str]:
    factores = []
    if datos["relacion_deuda_ingreso"] >= 0.8:
        factores.append(f"relación deuda/ingreso alta ({datos['relacion_deuda_ingreso']:.2f})")
    if datos["pagos_atrasados_12m"] >= 2:
        factores.append(f"{datos['pagos_atrasados_12m']} pagos atrasados en los últimos 12 meses")
    if datos["historial_crediticio"] in ("Malo", "Regular"):
        factores.append(f"historial crediticio {datos['historial_crediticio'].lower()}")
    if datos["plazo_meses"] <= 12:
        factores.append(f"plazo corto ({datos['plazo_meses']} meses), con cuotas más altas")
    if datos["tipo_empleo"] == "Temporal":
        factores.append("empleo temporal")
    if datos["antiguedad_laboral_anios"] < 1:
        factores.append("menos de un año de antigüedad laboral")
    return factores


def factores_favorables(datos: dict) -> list[str]:
    factores = []
    if datos["relacion_deuda_ingreso"] <= 0.4:
        factores.append(f"relación deuda/ingreso baja ({datos['relacion_deuda_ingreso']:.2f})")
    if datos["pagos_atrasados_12m"] == 0:
        factores.append("sin pagos atrasados en los últimos 12 meses")
    if datos["historial_crediticio"] == "Bueno":
        factores.append("buen historial crediticio")
    if datos["ingreso_mensual_HNL"] > 40000:
        factores.append(f"ingreso mensual alto (L {datos['ingreso_mensual_HNL']:,.2f})")
    if datos["plazo_meses"] > 24:
        factores.append(f"plazo largo ({datos['plazo_meses']} meses), con cuotas más bajas")
    return factores


# ----------------------------------------------------------------------
# Capacidad de pago
# ----------------------------------------------------------------------
TEXTO_CALCULO_PENDIENTE = ("La relación deuda/ingreso se calcula sola al completar "
                           "ingreso, monto, plazo y tasa.")


def calcular_cuota(monto: float, plazo_meses: int, tasa_anual_pct: float) -> float:
    """Cuota mensual fija del préstamo (sistema francés de amortización)."""
    r = tasa_anual_pct / 100 / 12
    return monto * r / (1 - (1 + r) ** -plazo_meses)


def calcular_relacion(datos: dict):
    """Devuelve (cuota, relacion_deuda_ingreso), o None si todavía
    faltan datos válidos para calcularla."""
    claves = ["ingreso_mensual_HNL", "monto_prestamo_HNL", "plazo_meses",
              "tasa_interes_anual_pct"]
    if any(vacio(datos[k]) or error_numero(k, datos[k]) for k in claves):
        return None
    cuota = calcular_cuota(datos["monto_prestamo_HNL"], datos["plazo_meses"],
                           datos["tasa_interes_anual_pct"])
    return cuota, cuota / datos["ingreso_mensual_HNL"]


def justificar(datos: dict, nivel: str, confianza: float, pago: dict) -> list[str]:
    puntos = [
        f"El modelo clasificó la solicitud como riesgo **{nivel.lower()}** "
        f"con {confianza * 100:.1f}% de confianza.",
        f"Cuota mensual estimada del préstamo: L {pago['cuota']:,.2f}.",
    ]

    texto = (f"Relación deuda/ingreso calculada: {pago['relacion_real']:.2f} "
             f"({pago['relacion_real'] * 100:.0f}% del ingreso mensual)")
    if pago["relacion_real"] > RELACION_MAXIMA_MODELO:
        texto += (f"; el modelo evaluó con {RELACION_MAXIMA_MODELO:.2f}, "
                  "el valor más alto que conoce")
    puntos.append(texto + ".")

    limite = f"{LIMITE_CUOTA_INGRESO * 100:.0f}%"
    if pago["rechazo_por_capacidad"] and nivel != "Alto":
        puntos.append(f"Regla de capacidad de pago: la cuota mensual supera el {limite} del ingreso, "
                      f"por lo que la solicitud se rechaza aunque el modelo indique riesgo "
                      f"{nivel.lower()}.")
    else:
        puntos.append(f"Regla aplicada: riesgo {nivel.lower()} → {DECISIONES[nivel]}")
        if pago["rechazo_por_capacidad"]:
            puntos.append(f"Además, la cuota mensual supera el {limite} del ingreso.")

    # Los factores se describen con la relación real, no con el tope del modelo
    datos = {**datos, "relacion_deuda_ingreso": pago["relacion_real"]}
    riesgos = factores_de_riesgo(datos)
    favorables = factores_favorables(datos)

    if nivel == "Bajo":
        if favorables:
            puntos.append("Aspectos favorables: " + "; ".join(favorables) + ".")
        if riesgos:
            puntos.append("Aspectos a vigilar: " + "; ".join(riesgos) + ".")
    else:
        if riesgos:
            puntos.append("Factores de riesgo: " + "; ".join(riesgos) + ".")
        else:
            puntos.append("No hay un factor aislado que destaque; el nivel surge de "
                          "la combinación de variables que evalúa el modelo.")
        if favorables:
            puntos.append("Aspectos a favor: " + "; ".join(favorables) + ".")

    if confianza < CONFIANZA_MINIMA:
        puntos.append("La confianza del modelo es baja: se recomienda una revisión manual "
                      "antes de comunicar la decisión.")
    return puntos


# ----------------------------------------------------------------------
# Agente: valida, consulta la API, decide y justifica
# ----------------------------------------------------------------------
def evaluar(*valores):
    datos = dict(zip(ORDEN, valores))

    # Segunda validación antes de llamar a la API (por seguridad)
    for clave in ORDEN:
        if vacio(datos[clave]):
            raise gr.Error("Faltan campos por completar.")
    for clave in CLAVES_NUMERICAS:
        mensaje = error_numero(clave, datos[clave])
        if mensaje:
            raise gr.Error(mensaje)
        if REGLAS_NUMERICAS[clave][1]:
            datos[clave] = int(datos[clave])

    # 1. Calcular la relación deuda/ingreso: cuota del préstamo / ingreso.
    #    Se limita al máximo del dataset, porque el modelo no conoce valores mayores.
    cuota, relacion_real = calcular_relacion(datos)
    datos["relacion_deuda_ingreso"] = round(min(relacion_real, RELACION_MAXIMA_MODELO), 3)

    # 2. Consultar el modelo a través de la API
    resultado = consultar_api(datos)

    # 3. Decidir según las reglas
    nivel = resultado["riesgo_crediticio"]
    confianza = resultado["confianza"]
    rechazo_por_capacidad = relacion_real > LIMITE_CUOTA_INGRESO

    # Si la cuota supera el ingreso, el riesgo final es Alto aunque el modelo diga otra cosa
    nivel_final = "Alto" if rechazo_por_capacidad else nivel
    decision = DECISIONES[nivel_final]

    # 4. Justificar
    pago = {
        "cuota": cuota,
        "relacion_real": relacion_real,
        "rechazo_por_capacidad": rechazo_por_capacidad,
    }
    puntos = justificar(datos, nivel, confianza, pago)

    if nivel_final != nivel:
        encabezado = (f"**Riesgo final:** {nivel_final} (por capacidad de pago) &nbsp;·&nbsp; "
                      f"**Según el modelo:** {nivel}, {confianza * 100:.1f}% de confianza")
    else:
        encabezado = (f"**Riesgo crediticio:** {nivel_final} &nbsp;·&nbsp; "
                      f"**Confianza del modelo:** {confianza * 100:.1f}%")

    resumen = (
        f"## {decision}\n\n"
        f"{encabezado}\n\n"
        "### Justificación\n"
        + "\n".join(f"- {p}" for p in puntos)
    )
    return resumen, resultado.get("probabilidades", {})


def campo_numerico(clave: str, placeholder: str, valor=None):
    """Crea un campo numérico con su espacio para el mensaje de error."""
    etiqueta = REGLAS_NUMERICAS[clave][0]
    campo = gr.Number(label=etiqueta, value=valor, placeholder=placeholder)
    mensaje = gr.Markdown(visible=False)
    return campo, mensaje


with gr.Blocks(title="Riesgo crediticio") as demo:
    gr.Markdown(
        "# Evaluación de riesgo crediticio\n"
        "Completa todos los campos. El botón **Evaluar** se activa "
        "cuando todos los datos son válidos."
    )

    componentes, mensajes = {}, {}

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Datos personales")
            componentes["edad"], mensajes["edad"] = campo_numerico("edad", "Entre 18 y 100")
            componentes["estado_civil"] = gr.Dropdown(
                ["Soltero", "Casado", "Divorciado", "Unión libre"],
                value=None, label="Estado civil")
            componentes["nivel_educativo"] = gr.Dropdown(
                ["Primaria", "Secundaria", "Universitaria", "Posgrado"],
                value=None, label="Nivel educativo")
            componentes["tipo_empleo"] = gr.Dropdown(
                ["Permanente", "Independiente", "Temporal", "Público"],
                value=None, label="Tipo de empleo")
            componentes["antiguedad_laboral_anios"], mensajes["antiguedad_laboral_anios"] = campo_numerico("antiguedad_laboral_anios", "Años, ej. 5")
            componentes["ingreso_mensual_HNL"], mensajes["ingreso_mensual_HNL"] = campo_numerico("ingreso_mensual_HNL", "En lempiras, ej. 25000")

        with gr.Column():
            gr.Markdown("### Datos del préstamo")
            componentes["monto_prestamo_HNL"], mensajes["monto_prestamo_HNL"] = campo_numerico("monto_prestamo_HNL", "En lempiras, ej. 150000")
            componentes["plazo_meses"], mensajes["plazo_meses"] = campo_numerico("plazo_meses", "Meses, ej. 36")
            componentes["tasa_interes_anual_pct"], mensajes["tasa_interes_anual_pct"] = campo_numerico("tasa_interes_anual_pct", "Porcentaje, ej. 18.5")
            calculo = gr.Markdown(TEXTO_CALCULO_PENDIENTE)

        with gr.Column():
            gr.Markdown("### Historial crediticio")
            componentes["historial_crediticio"] = gr.Dropdown(
                ["Bueno", "Regular", "Malo", "Sin historial"],
                value=None, label="Historial crediticio")
            componentes["creditos_activos"], mensajes["creditos_activos"] = campo_numerico("creditos_activos", "Cantidad, ej. 1")
            componentes["pagos_atrasados_12m"], mensajes["pagos_atrasados_12m"] = campo_numerico("pagos_atrasados_12m", "Últimos 12 meses, ej. 0")
            componentes["tiene_hipoteca"] = gr.Radio(
                ["Sí", "No"], value=None, label="¿Tiene hipoteca?")

    estado = gr.Markdown("Faltan **13** campo(s) por completar.")
    boton = gr.Button("Evaluar", variant="primary", interactive=False)

    with gr.Row():
        salida_texto = gr.Markdown()
        salida_probs = gr.Label(label="Probabilidad por nivel de riesgo", num_top_classes=3)

    entradas = [componentes[k] for k in ORDEN]
    salidas_validacion = [mensajes[k] for k in CLAVES_NUMERICAS] + [calculo, estado, boton]

    # Cada cambio en cualquier campo vuelve a validar todo el formulario
    for campo in entradas:
        campo.change(revisar, inputs=entradas, outputs=salidas_validacion, show_progress="hidden")

    boton.click(evaluar, inputs=entradas, outputs=[salida_texto, salida_probs])


if __name__ == "__main__":
    demo.launch(server_port=PUERTO_AGENTE)
