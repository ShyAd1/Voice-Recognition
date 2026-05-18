import parselmouth
import numpy as np
import matplotlib.pyplot as plt
import csv
import os

SELECCION = "dataset/vocal_audio"
SALIDA_ESPECTROGRAMAS = "dataset/espectrogramas"
SALIDA_CSV = "dataset/vocales_dataset.csv"

ETIQUETAS = {
    "ae": "voice",
    "aa": "voice",
    "e": "voice",
    "eh": "voice",
    "ii": "voice",
    "i": "voice",
    "oh": "voice",
    "uu": "voice",
    "u": "voice",
    "ah": "voice",
}

os.makedirs(SALIDA_ESPECTROGRAMAS, exist_ok=True)

filas = []

for archivo in sorted(os.listdir(SELECCION)):
    if not archivo.endswith(".wav"):
        continue

    vocal = archivo.replace(".wav", "")
    ruta = os.path.join(SELECCION, archivo)

    snd = parselmouth.Sound(ruta)
    duracion = snd.duration

    formantes = snd.to_formant_burg(
        time_step=0.01, max_number_of_formants=5, maximum_formant=5500
    )

    t_medio = duracion / 2
    F1 = formantes.get_value_at_time(1, t_medio)
    F2 = formantes.get_value_at_time(2, t_medio)
    F3 = formantes.get_value_at_time(3, t_medio)

    intensidad = snd.to_intensity()
    tiempos = intensidad.xs()
    valores = intensidad.values.T.flatten()
    umbral = np.max(valores) - 20

    segmento = tiempos[valores >= umbral]
    inicio_seg = round(segmento[0], 4) if len(segmento) > 0 else 0.0
    fin_seg = round(segmento[-1], 4) if len(segmento) > 0 else round(duracion, 4)

    etiqueta = ETIQUETAS.get(vocal, "voice")

    filas.append(
        {
            "nombre_audio": archivo,
            "etiqueta": etiqueta,
            "duracion": round(duracion, 4),
            "F1": round(F1, 2) if F1 and not np.isnan(F1) else "",
            "F2": round(F2, 2) if F2 and not np.isnan(F2) else "",
            "F3": round(F3, 2) if F3 and not np.isnan(F3) else "",
            "inicio_segmento": inicio_seg,
            "fin_segmento": fin_seg,
        }
    )

    print(f"{archivo} -> F1={F1:.0f} F2={F2:.0f} F3={F3:.0f} dur={duracion:.2f}s")

    fig, ax = plt.subplots(figsize=(10, 4))
    spectrogram = snd.to_spectrogram()
    X, Y = spectrogram.x_grid(), spectrogram.y_grid()
    sg_db = 10 * np.log10(spectrogram.values)
    ax.pcolormesh(X, Y, sg_db, vmin=sg_db.max() - 70, cmap="inferno")
    ax.set_ylim([0, 5000])
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Frecuencia (Hz)")
    ax.set_title(f"Espectrograma - /{vocal}/")
    plt.colorbar(ax.collections[0], ax=ax, label="dB")
    plt.tight_layout()
    ruta_img = os.path.join(SALIDA_ESPECTROGRAMAS, f"{vocal}.png")
    plt.savefig(ruta_img, dpi=150)
    plt.close()
    print(f"-> Espectrograma guardado: {ruta_img}")

with open(SALIDA_CSV, "w", newline="", encoding="utf-8") as f:
    campos = [
        "nombre_audio",
        "etiqueta",
        "duracion",
        "F1",
        "F2",
        "F3",
        "inicio_segmento",
        "fin_segmento",
    ]
    writer = csv.DictWriter(f, fieldnames=campos)
    writer.writeheader()
    writer.writerows(filas)

print(f"CSV guardado: {SALIDA_CSV}")
print(f"Espectrogramas guardados en: {SALIDA_ESPECTROGRAMAS}/")
