# Modos de control articular: position, interp, velocity y vtrack

La política (y GELLO) siempre entrega **posiciones articulares objetivo**, a 10 Hz. El modo de control decide
**cómo se recorre el camino entre un objetivo y el siguiente**. La misma ley está en
[`splatsim/robots/joint_controller.py`](../../splatsim/robots/joint_controller.py) y la usan tanto el servidor de
simulación como el driver real del xArm5, así ambos se comportan igual.

Los gráficos salen de [figures.py](figures.py), que usa esa misma clase `JointController` sobre una planta simple
de una articulación:

```bash
~/miniconda3/envs/fork-splatsim/bin/python docs/control_modes/figures.py
```

## Supuestos de la planta (solo para comparar modos)

| Parámetro | Valor | Significado |
|---|---|---|
| Objetivos | 10 Hz | Frecuencia de la política |
| Lazo del controlador | 30 Hz | Frecuencia de `step()` en el servidor |
| Servo de posición | primer orden, τ = 20 ms | Cómo responde el brazo a un comando de posición |
| Servo de velocidad | ideal | El brazo sigue la velocidad ordenada |
| Base flexible | 4.5 Hz, ζ = 0.03 | Modo medido con el IMU de la D435i en el robot real (4-dic), excitado por la aceleración articular |

Los milímetros de la base flexible son **ilustrativos**: el brazo de palanca es arbitrario. Sirven para comparar
modos, no como predicción del temblor real.

## Resumen

| Modo | Tipo de comando | Qué hace entre objetivos | Retraso | Problema |
|---|---|---|---|---|
| **position** | posición | Salta hacia el objetivo (paso ≤ `max_delta`) y espera | ~0 | Escalones de posición: picos de velocidad y aceleración que hacen temblar al brazo real |
| **interp** | posición | Perfil de mínimo *jerk* desde el comando anterior al nuevo objetivo | 1 periodo | Sigue habiendo un arranque y una parada por objetivo |
| **velocity** | velocidad | `v = feedforward + kp·error`; el *feedforward* es la velocidad implícita entre dos objetivos | bajo | Pequeños escalones de velocidad en cada objetivo nuevo |
| **vtrack** | velocidad | Sigue una referencia continua (recta del punto actual de la referencia al nuevo objetivo) | 1 periodo (~100 ms) | El más suave, pero el más lento en reaccionar |
| **vtrack + ZV** | velocidad | Igual que vtrack, con la referencia pasada por un *input shaper* ZV | 1 periodo + ~110 ms | Cancela el modo de 4.5 Hz de la base a costa de más retraso |

Medido en la trayectoria de la figura 1 ([tabla.md](tabla.md), generada por el script):

| Modo | Error máx. (rad) | Retraso (ms) | Base flexible máx. (mm, ilustr.) | Aceleración máx. (rad/s²) |
|---|---|---|---|---|
| position | 0.062 | 32 | 0.18 | 2486 |
| interp | 0.072 | 62 | 0.11 | 1816 |
| velocity | 0.056 | 33 | 0.04 | 167 |
| vtrack | 0.102 | 103 | 0.06 | 88 |
| vtrack+ZV | 0.122 | 142 | 0.05 | 88 |

La aceleración máxima resume la diferencia: **position** exige ~28 veces más que **vtrack**, y esa aceleración es
lo que excita la base flexible.

## 1. Seguimiento de una trayectoria

![Seguimiento de una trayectoria](seguimiento_trayectoria.png)

- **Arriba:** todos llegan; vtrack y vtrack+ZV van detrás de los objetivos (retraso de un periodo y medio periodo
  de oscilación más).
- **Al medio:** position e interp generan **picos de velocidad** en cada objetivo (avanzan y se detienen 10 veces
  por segundo). velocity y vtrack mantienen una velocidad casi constante, con escalones pequeños.
- **Abajo:** los picos se ven como oscilación de la base. position es el peor. Al detenerse (t ≈ 2.4 s), vtrack
  sin shaper deja una oscilación residual que el ZV elimina.

## 2. Detalle entre dos objetivos

![Detalle entre objetivos](detalle_entre_objetivos.png)

- **position:** curva en escalera; cada objetivo nuevo produce un salto de velocidad hasta el tope y luego decae.
- **interp:** la escalera se suaviza, pero cada tramo sigue empezando y terminando con velocidad baja.
- **velocity:** recta casi continua gracias al *feedforward*.
- **vtrack:** recta continua y desplazada un periodo: la referencia nunca salta, solo cambia de pendiente.

## 3. Respuesta a un escalón

![Respuesta a un escalón](respuesta_escalon.png)

Un solo objetivo nuevo de 0.3 rad. Es el peor caso para position (salto inmediato) y muestra los límites de
velocidad (`v_max`) y aceleración (`a_max`) de los modos de velocidad. velocity, sin un segundo objetivo, no tiene
*feedforward* y llega solo con `kp`.

## 4. El input shaper ZV

![Input shaper ZV](shaper_zv.png)

Cada cambio de la referencia se divide en dos impulsos: una fracción `a1 = 1/(1+K)` ahora y `a2 = K/(1+K)` medio
periodo de oscilación después, con `K = exp(−ζπ/√(1−ζ²))`. La oscilación que deja el primero llega en contrafase con
la del segundo y se cancelan (Singer y Seering, 1990). Con 4.5 Hz, el retraso es de 0.5/4.5 ≈ 111 ms.

## 5. Código

La ley de cada modo, tal como está en `JointController.step()` (simplificada):

```python
# position: un paso acotado hacia el objetivo
q_cmd = q + clip_norm(target - q, max_delta)

# interp: dónde debería estar al final de este tick según un perfil de mínimo jerk
s = min_jerk((now + dt - t_target) / period)          # 0 → 1 en un periodo
q_cmd = q + clip_norm(start + s * (target - start) - q, max_delta)

# velocity: feedforward (velocidad entre dos objetivos) + proporcional
v_ff = (target - previous_target) / period
v = clip(v_ff + kp * (target - q), -v_max, v_max)     # luego límite de aceleración

# vtrack: referencia continua (recta) + proporcional sobre la referencia
ref, v_ref = start + tau * (target - start), (target - start) / period
v = clip(v_ref + kp_track * (ref - q), -v_max, v_max) # luego límite de aceleración y pasa-bajos
```

Usar el controlador desde un script:

```python
import numpy as np
from splatsim.robots.joint_controller import ControllerGains, JointController

ctl = JointController("vtrack", command_period=0.1,
                      gains=ControllerGains(shaper_hz=4.5, shaper_zeta=0.03))
ctl.reset(q_now, now)
ctl.set_target(q_policy, now)                 # cada vez que llega un objetivo (10 Hz)
kind, cmd = ctl.step(q_now, now, dt=1 / 30)   # cada tick del lazo (30 Hz)
# kind == "position" → cmd es q; kind == "velocity" → cmd es v (modo 4 del xArm real)
```

Ganancias por defecto (`ControllerGains`): `max_delta` 0.05 rad, `kp` 3 1/s, `v_max` 1 rad/s, `a_max` 5 rad/s²,
`kp_track` 8 1/s, `lp_tau` 30 ms.

## Relación con los experimentos

- En la simulación, **pos8** (modo position, DDIM 8) corta bastante más que **vel** (modo velocity, DDIM 16): por
  ejemplo, A4-RS-CDM s1 corta 43 contra 19 de 64 ensayos
  ([../experiments/2026-12-02/resultados.md](../experiments/2026-12-02/resultados.md)).
- En el robot real, position tiembla por la base flexible. Por eso el robot real corre en velocity, y vtrack
  (+ZV) es el intento de tener movimiento continuo sin escalones ni oscilación.
