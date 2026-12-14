# Atribución de las fotos

Las fotos de `img/` proceden del dataset **VisA** (Visual Anomaly), publicado por Amazon bajo la
licencia [Creative Commons Atribución 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

- Dataset y código: <https://github.com/amazon-science/spot-diff>
- Artículo: Zou, Y., Jeong, J., Pemula, L., Zhang, D., Dabeer, O. *SPot-the-Difference
  Self-Supervised Pre-training for Anomaly Detection and Segmentation*. ECCV 2022.

**Cambios realizados:** se seleccionaron 60 fotos al azar (semilla fija, 15 por tipo de objeto), se
redujeron a un máximo de 560 píxeles de lado y se recomprimieron en JPEG. No se ha usado ninguna
máscara ni anotación más allá de la etiqueta normal/defectuosa.

Los autores no avalan este proyecto. El resto de las 10.821 imágenes del dataset no se
redistribuyen aquí: se descargan con `data/download_visa.py`.
