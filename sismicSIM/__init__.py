print("ATENCIÓN!! \n CONVERSADO CON EL PROFE, ESTOY UNSANDO LIBRERIAS FUERA DEL REPO, POR FAVOR: \n uv add obspy \n uv add scipy")

from pathlib import Path


import numpy as np
import pyglet
import pyglet.gl as GL
from pyglet.window import key
import click

import obspy
from obspy.clients.fdsn import Client

import grafica.transformations as tr
from grafica.scenegraph import Scenegraph
from grafica.utils import load_pipeline

from scipy.fft import rfft, rfftfreq
from scipy.integrate import solve_ivp
from scipy.signal import cont2discrete, lfilter

# ---------------- parámetros ----------------
G = 9.81
carpeta_actual = Path(__file__).parent
SAC = carpeta_actual / "IU.LVC.00.BH2.M.2010.058.063627.SAC"
SACZ = carpeta_actual / "IU.LVC.00.BHZ.M.2010.058.063627.SAC"


VENTANA_S = 400              # p. ej. 1200 para usar solo los primeros 20 min de la traza
BANDA_HZ = (0.02, 5.0)        # banda donde se busca la frecuencia dominante
ZETA = 0.02                   # amortiguamiento supuesto del péndulo
# ---------------- parámetros visuales ----------------
ANCHO, ALTO = 1280, 720
AMPLIFICACION = None          # None = automática (el máximo se dibuja a ANGULO_MAX_AUTO); o un número
ANGULO_MAX_AUTO = 30          # grados, solo si AMPLIFICACION es None
VELOCIDAD_INICIAL = 1.0       # 1.0 = tiempo real del sismo

# habitación (medias dimensiones; eje Y hacia arriba, cámara mirando hacia -Z)
MEDIO_ANCHO = 3.5             # x
MEDIO_ALTO = 2.5              # y: techo en +y, piso en -y
MEDIO_FONDO = 3.0             # z: pared del fondo en -z, frente abierto en +z
GROSOR_PARED = 0.05

# péndulo
LARGO_CABLE = 1.5             # largo dibujado (el largo real solo afecta a los ángulos)
GROSOR_CABLE = 0.04
RADIO_FOCO = 0.3

COLOR_FOCO = np.array([1.0, 0.90, 0.65], dtype=np.float32)    # luz cálida
POSICION_CAMARA = np.array([0.0, 0.0, 7.0], dtype=np.float32)

PASO_MAX_WH = 0.1   # máximo paso de integración (s) para el RK4, en función de la frecuencia natural del péndulo

# ---------------- péndulo doble ----------------
L2 = 0.7                      # largo fijo del péndulo visible [m]
M1, M2 = 1.0, 0.01            # razón de masas (edificio >> lámpara)
# ---------------- edificio (espectro de respuesta) ----------------
ZETA_EDIFICIO = 0.05          # amortiguamiento típico de un edificio
PERIODOS_S = (0.2, 10.0)      # rango de periodos que se prueba
N_PERIODOS = 80
DESPLAZ_MAX_AUTO = 0.8        # desplazamiento máximo dibujado de la habitación (unidades de escena)
MOSTRAR_GRAFICOS = False      # True: muestra los gráficos de matplotlib antes de la animación

ZETA1, ZETA2 = ZETA_EDIFICIO, 0.01    # reemplaza la línea anterior de ZETA1, ZETA2

# Materiales de Phong (mismos coeficientes que el ejemplo disco_bunny)
MATERIALES = {
    "pared": {
        "material_ambient": np.array([0.30, 0.30, 0.34], dtype=np.float32),
        "material_diffuse": np.array([0.75, 0.75, 0.80], dtype=np.float32),
        "material_specular": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "material_shininess": 1.0,
    },
    "techo": {
        "material_ambient": np.array([0.35, 0.35, 0.35], dtype=np.float32),
        "material_diffuse": np.array([0.85, 0.85, 0.85], dtype=np.float32),
        "material_specular": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "material_shininess": 1.0,
    },
    "piso": {       # barnizado: deja ver el reflejo del foco moviéndose
        "material_ambient": np.array([0.20, 0.13, 0.08], dtype=np.float32),
        "material_diffuse": np.array([0.60, 0.40, 0.25], dtype=np.float32),
        "material_specular": np.array([0.30, 0.30, 0.30], dtype=np.float32),
        "material_shininess": 32.0,
    },
    "metal": {
        "material_ambient": np.array([0.15, 0.15, 0.15], dtype=np.float32),
        "material_diffuse": np.array([0.30, 0.30, 0.30], dtype=np.float32),
        "material_specular": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "material_shininess": 200.0,
    },
    "cable": {
        "material_ambient": np.array([0.05, 0.05, 0.05], dtype=np.float32),
        "material_diffuse": np.array([0.12, 0.12, 0.12], dtype=np.float32),
        "material_specular": np.array([0.30, 0.30, 0.30], dtype=np.float32),
        "material_shininess": 30.0,
    },
}

# ----------------------------------------------------------------------------
# 1) Datos: traza en aceleración
# ----------------------------------------------------------------------------
def cargar_aceleracion(ruta_sac):
    st = obspy.read(ruta_sac)
    traza = st[0]
    print(traza.id, traza.stats.starttime, traza.stats.endtime)

    if VENTANA_S is not None:
        st.trim(traza.stats.starttime, traza.stats.starttime + VENTANA_S)

    # Respuesta instrumental: se descarga una vez y luego se lee del disco
    archivo_inv = Path(f"{traza.id}.xml")
    if archivo_inv.exists():
        inv = obspy.read_inventory(str(archivo_inv))
    else:
        client = Client("IRIS")
        inv = client.get_stations(
            network=traza.stats.network,
            station=traza.stats.station,
            location=traza.stats.location,
            channel=traza.stats.channel,
            starttime=traza.stats.starttime,
            endtime=traza.stats.endtime,
            level="response",
        )
        inv.write(str(archivo_inv), format="STATIONXML")

    st.detrend("linear")
    st.detrend("demean")
    st.taper(max_percentage=0.05, type="hann")

    nyq = traza.stats.sampling_rate / 2.0
    pre_filt = (0.005, 0.01, 0.8 * nyq, 0.9 * nyq)

    st.remove_response(
        inventory=inv,
        output="ACC",             # el péndulo se fuerza con aceleración, no con desplazamiento
        pre_filt=pre_filt,
        zero_mean=True,
        taper=False,
    )
    return traza


# ----------------------------------------------------------------------------
# 2) Frecuencia dominante y péndulo resonante
# ----------------------------------------------------------------------------
def frecuencia_dominante(a, dt, banda):
    n = len(a)
    f = rfftfreq(n, dt)
    amp = np.abs(rfft(a * np.hanning(n))) * dt
    mask = (f >= banda[0]) & (f <= banda[1])
    return f[mask][np.argmax(amp[mask])]


def rk4(func, t, y, h):
    """
    Un paso de Runge-Kutta de orden 4 para dy/dt = func(t, y).
    Retorna y_{n+1} y el paso usado.
    """
    k1 = func(t, y)
    k2 = func(t + h / 2, y + k1 * h / 2)
    k3 = func(t + h / 2, y + k2 * h / 2)
    k4 = func(t + h, y + k3 * h)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) * h / 6, h


def simular_doble(t, a, f_res):
    """
    Péndulo 1: edificio, con L1 tal que su frecuencia natural es f_res.
    Péndulo 2: largo fijo L2, colgando del primero.
    Devuelve (theta1, theta2, L1), con los ángulos medidos desde la vertical.
    """
    m1, m2 = M1, M2
    L1 = G / (2 * np.pi * f_res) ** 2
    w1, w2 = np.sqrt(G / L1), np.sqrt(G / L2)
    dt = t[1] - t[0]

    # Modos normales (pequeñas oscilaciones)
    M = np.array([[(m1 + m2) * L1, m2 * L2], [L1, L2]])
    K = np.diag([(m1 + m2) * G, G])
    w2_modos = np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real)
    print("Frecuencias de los modos normales [Hz]:", np.sqrt(w2_modos) / (2 * np.pi))

    def doble(ti, y):
        th1, om1, th2, om2 = y
        ag = np.interp(ti, t, a)               # aceleración del suelo en el instante ti
        d = th1 - th2
        c, s = np.cos(d), np.sin(d)
        M11, M12 = (m1 + m2) * L1, m2 * L2 * c
        M21, M22 = L1 * c, L2
        r1 = (-(m1 + m2) * ag * np.cos(th1) - (m1 + m2) * G * np.sin(th1)
              - m2 * L2 * om2**2 * s
              - 2 * ZETA1 * w1 * (m1 + m2) * L1 * om1)
        r2 = (-ag * np.cos(th2) - G * np.sin(th2)
              + L1 * om1**2 * s
              - 2 * ZETA2 * w2 * L2 * om2)
        det = M11 * M22 - M12 * M21
        return np.array([om1, (r1 * M22 - M12 * r2) / det,
                         om2, (M11 * r2 - M21 * r1) / det])

    # RK4 de paso fijo: cada intervalo de muestreo se divide en n_sub subpasos
    n_sub = max(1, int(np.ceil(max(w1, w2) * dt / PASO_MAX_WH)))
    h = dt / n_sub
    print(f"RK4: {n_sub} subpaso(s) por muestra, h = {h:.4f} s")

    n = len(t)
    th1 = np.zeros(n)
    th2 = np.zeros(n)
    y = np.zeros(4)                            # [th1, om1, th2, om2], parte en reposo
    for i in range(n - 1):
        for k in range(n_sub):
            y, _ = rk4(doble, t[i] + k * h, y, h)
        th1[i + 1], th2[i + 1] = y[0], y[2]

    if not (np.all(np.isfinite(th1)) and np.all(np.isfinite(th2))):
        raise RuntimeError("RK4 divergió: reduce PASO_MAX_WH o revisa los parámetros")
    return th1, th2, L1

    def ode(ti, y):
        th, om = y
        ag = np.interp(ti, t, a)
        return [om, -2 * zeta * w0 * om - (G / L) * np.sin(th) - (ag / L) * np.cos(th)]

    sol = solve_ivp(ode, (t[0], t[-1]), [0.0, 0.0],
                    t_eval=t, max_step=dt, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[0], L

def periodo_edificio(t, a, dt, zeta=ZETA_EDIFICIO):
    """Espectro de respuesta: periodo del oscilador (edificio) con máxima pseudo-aceleración."""
    periodos = np.logspace(np.log10(PERIODOS_S[0]), np.log10(PERIODOS_S[1]), N_PERIODOS)
    Sa = []
    for T in periodos:
        w = 2 * np.pi / T
        # x'' + 2*zeta*w*x' + w^2*x = -a_g   ->   X/Ag = -1 / (s^2 + 2*zeta*w*s + w^2)
        numd, dend, _ = cont2discrete(([-1.0], [1.0, 2 * zeta * w, w**2]), dt, method="zoh")
        x = lfilter(numd.ravel(), dend, a)          # desplazamiento relativo [m]
        Sa.append(w**2 * np.max(np.abs(x)))         # pseudo-aceleración [m/s^2]
    Sa = np.array(Sa)
    return periodos[np.argmax(Sa)], periodos, Sa


def graficar(t, periodos, Sa, T_b, th1, th2):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    ax[0].semilogx(periodos, Sa / G)
    ax[0].axvline(T_b, color="r", ls="--", label=f"T máx = {T_b:.2f} s")
    ax[0].set_xlabel("Periodo [s]"); ax[0].set_ylabel("Sa [g]")
    ax[0].set_title("Espectro de respuesta"); ax[0].legend()
    ax[1].plot(t, np.degrees(th1), lw=0.7); ax[1].set_ylabel("Edificio: theta1 [°]")
    ax[2].plot(t, np.degrees(th2), lw=0.7, color="C1")
    ax[2].set_ylabel("Lámpara: theta2 [°]"); ax[2].set_xlabel("Tiempo [s]")
    plt.tight_layout()
    plt.show()

# ----------------------------------------------------------------------------
# 3) Animación con el grafo de escena
# ----------------------------------------------------------------------------
def animar(t_sim, theta_sim, x_edif, y_edif, info, width, height):
    window = pyglet.window.Window(width, height, caption="Edificio y sismo")
    carpeta = Path(__file__).parent
    duracion = t_sim[-1] - t_sim[0]

    # un mismo factor para el ángulo de la lámpara y el desplazamiento del edificio,
    # así se conserva el movimiento relativo entre ambos
    if AMPLIFICACION is not None:
        amp = AMPLIFICACION
    else:
        max_mov = max(np.abs(x_edif).max(), np.abs(y_edif).max(), 1e-12)
        amp = min(np.radians(ANGULO_MAX_AUTO) / max(np.abs(theta_sim).max(), 1e-12),
                DESPLAZ_MAX_AUTO / max_mov)

    graph = Scenegraph("mundo")
    graph.load_and_register_mesh("cubo", "assets/cube.off", rezero=False, normalize=False)
    graph.load_and_register_mesh("cilindro", "assets/cylinder.off", rezero=False, normalize=False)
    graph.load_and_register_mesh("esfera", "assets/sphere.off", rezero=False, normalize=False)

    graph.register_pipeline(
        "phong",
        load_pipeline(carpeta / "bunny_vertex_program.glsl",
                      carpeta / "bunny_fragment_program.glsl"),
    )
    graph.register_pipeline(
        "pipeline_foco",
        load_pipeline(carpeta / "bulb_vertex_program.glsl",
                      carpeta / "bulb_fragment_program.glsl"),
    )

    def agregar(nombre, malla, padre, transform, material):
        graph.add_object(nombre, malla, "phong", parent=padre,
                         transform=transform, **MATERIALES[material])

    # mundo
    # └── edificio (se desplaza en X con el edificio)
    #     ├── piso, techo, paredes
    #     └── soporte ── roseta
    #         └── pivote (gira con theta2) ── cable
    #             └── pivote_foco ── casquillo, foco
    graph.add_transform("edificio", tr.identity())
    graph.add_edge("mundo", "edificio")

    W, H, D, e = MEDIO_ANCHO, MEDIO_ALTO, MEDIO_FONDO, GROSOR_PARED
    agregar("piso", "cubo", "edificio", tr.translate(0, -(H + e), 0) @ tr.scale(W + 2 * e, e, D), "piso")
    agregar("techo", "cubo", "edificio", tr.translate(0, H + e, 0) @ tr.scale(W + 2 * e, e, D), "techo")
    agregar("pared_fondo", "cubo", "edificio", tr.translate(0, 0, -(D + e)) @ tr.scale(W + 2 * e, H, e), "pared")
    agregar("pared_izq", "cubo", "edificio", tr.translate(-(W + e), 0, 0) @ tr.scale(e, H, D), "pared")
    agregar("pared_der", "cubo", "edificio", tr.translate(W + e, 0, 0) @ tr.scale(e, H, D), "pared")

    graph.add_transform("soporte", tr.translate(0, H, 0))
    graph.add_edge("edificio", "soporte")

    agregar("roseta", "cilindro", "soporte",
            tr.translate(0, -0.03, 0) @ tr.scale(0.18, 0.03, 0.18), "metal")

    graph.add_transform("pivote", tr.identity())
    graph.add_edge("soporte", "pivote")

    agregar("cable", "cubo", "pivote",
            tr.translate(0, -LARGO_CABLE / 2, 0)
            @ tr.scale(GROSOR_CABLE / 2, LARGO_CABLE / 2, GROSOR_CABLE / 2), "cable")

    graph.add_transform("pivote_foco", tr.translate(0, -LARGO_CABLE, 0))
    graph.add_edge("pivote", "pivote_foco")

    agregar("casquillo", "cilindro", "pivote_foco",
            tr.translate(0, RADIO_FOCO + 0.08, 0) @ tr.scale(0.12, 0.14, 0.12), "metal")

    graph.add_object(
        "foco", "esfera", "pipeline_foco",
        parent="pivote_foco",
        transform=tr.uniformScale(RADIO_FOCO),
        bulb_color=COLOR_FOCO,
    )

    graph.register_view_transform(
        tr.lookAt(POSICION_CAMARA, np.array([0.0, 0.0, 0.0], dtype=np.float32),
                  np.array([0.0, 1.0, 0.0], dtype=np.float32))
    )
    graph.set_global_attributes(
        projection=tr.perspective(45, width / height, 0.1, 40.0),
        view_position=POSICION_CAMARA,
        light_1_color=COLOR_FOCO,
        light_2_color=np.zeros(3, dtype=np.float32),
        light_2_position=np.zeros(3, dtype=np.float32),
        ambient_light=np.array([0.25, 0.25, 0.25], dtype=np.float32),
    )
    graph.calculate_global_transforms()

    estado = {"t": 315.0, "pausa": False, "vel": VELOCIDAD_INICIAL}

    def muestra(serie, t):
        return np.interp(t_sim[0] + (t % duracion), t_sim, serie)

    @window.event
    def on_draw():
        GL.glClearColor(0.02, 0.02, 0.04, 1.0)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
        GL.glEnable(GL.GL_DEPTH_TEST)
        window.clear()
        graph.set_global_attributes(
            light_1_position=graph.get_global_position("foco").astype(np.float32),
        )
        graph.render(recalculate_transforms=False)

    @window.event
    def on_key_press(simbolo, _modificadores):
        if simbolo == key.SPACE:
            estado["pausa"] = not estado["pausa"]
        elif simbolo == key.UP:
            estado["vel"] *= 2
        elif simbolo == key.DOWN:
            estado["vel"] /= 2
        elif simbolo == key.R:
            estado["t"] = 315.0

    def update_world(dt, _):
        if not estado["pausa"]:
            estado["t"] += dt * estado["vel"]

        theta = muestra(theta_sim, estado["t"])
        x = muestra(x_edif, estado["t"])
        y = muestra(y_edif, estado["t"])
        theta_visual = np.clip(amp * theta, -np.pi / 2, np.pi / 2)

        # la habitación (y todo lo que cuelga de ella) se desplaza con el edificio;
        # la lámpara gira respecto a su pivote, que va pegado al techo
        graph.nodes["edificio"]["transform"] = tr.translate( amp *5* x, amp *5* y, 0)
        graph.nodes["pivote"]["transform"] = tr.rotationZ(theta_visual)
        graph.calculate_global_transforms()

        window.set_caption(
            f"{info} | t = {estado['t'] % duracion:6.1f} s | "
            f"edificio x = {x * 100:6.2f} cm | lámpara = {np.degrees(theta):6.2f}° | "
            f"dibujado x{amp:.1f} | velocidad x{estado['vel']:g}"
        )

    pyglet.clock.schedule_interval(update_world, 1 / 60.0, window)
    pyglet.app.run(1 / 60.0)

    pyglet.clock.schedule_interval(update_world, 1 / 60.0, window)
    pyglet.app.run(1 / 60.0)# ----------------------------------------------------------------------------
# 4) Programa principal
# ----------------------------------------------------------------------------

@click.command("tarea", short_help="Edificio y lámpara con el sismo del 27-F")
@click.option("--width", type=int, default=ANCHO)
@click.option("--height", type=int, default=ALTO)
def tarea(width, height):
    traza = cargar_aceleracion(SAC)
    trazaz = cargar_aceleracion(SACZ)
    a = traza.data.astype(float)           # [m/s^2]
    t = traza.times()                      # [s] desde el inicio de la traza
    dt = traza.stats.delta
    az = trazaz.data.astype(float)         # [m/s^2]
    tz = trazaz.times()                    # [s] desde el inicio de la traza
    dtz = trazaz.stats.delta

    # edificio: periodo de máxima respuesta -> largo equivalente L1
    T_b, periodos, Sa = periodo_edificio(t, a, dt)
    th1, th2, L1 = simular_doble(t, a, 1.0 / T_b)
    th1z, th2z, L1z = simular_doble(tz, az, 1.0 / T_b)
    x_edif = L1 * np.sin(th1)              # desplazamiento horizontal del edificio [m]
    y_edif = L1 * np.sin(th1z)             # desplazamiento horizontal del edificio [m]
    print(f"Periodo de máxima respuesta: {T_b:.2f} s (≈ {T_b / 0.1:.0f} pisos, regla T ≈ 0.1 s por piso)")
    print(f"L1 = {L1:.3f} m   L2 = {L2:.2f} m (periodo de la lámpara: {2 * np.pi * np.sqrt(L2 / G):.2f} s)")
    print(f"Máx |theta1| = {np.degrees(np.abs(th1).max()):.2f}°   "
          f"Máx |theta2| = {np.degrees(np.abs(th2).max()):.2f}°   "
          f"Desplazamiento máx. del edificio = {np.abs(x_edif).max() * 100:.2f} cm")

    if MOSTRAR_GRAFICOS:
        graficar(t, periodos, Sa, T_b, th1, th2)

    info = f"Edificio T = {T_b:.2f} s | lámpara L2 = {L2:.1f} m"
    animar(t, th2, x_edif, y_edif, info, width, height)