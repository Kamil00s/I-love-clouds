# Beste Abgabe (Stand 12.12.2026, 18:22): Validierung 97.72 Macro-F1

`beste_abgabe.csv`, Rezept (Code: experiments/kombinationen.py, Funktionen mean und chain):
1. Mittel der Wahrscheinlichkeiten aus 11 Stimmen: DINOv2-ViT-S-Proben (RGB 448, RGB 224, Kontrast 224),
   ConvNeXt-S je Filter (RGB, Kontrast, Blau-Rot, 384 px), ConvNeXt-S RGB 448 Seed 1, Swin-T 448 RGB,
   DINOv2-ViT-B-Proben 448 (RGB, Kontrast), fine-tuntes DINOv2-B aus runs/ft_dinov2b.
2. Liegen die zwei besten Klassen der Mischung näher als 0.28 beieinander, entscheidet der Reihe nach das erste
   sichere Modell aus: CNN Blau-Rot, ViT-B-Probe RGB, CNN RGB.

Die Kette wurde anhand der Val-Rangliste unter echten Modellkombinationen ausgewählt; der Testwert kann darunter liegen.
